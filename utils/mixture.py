"""Cache image features once per split. Supervision stays separate from inference."""
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from nets.losses import pair_iou
from nets.temporal import motion_paths
from .data import dataset_for
from .parallel import parallel, gpu_count
from .proposals import ProposalBank, build_bank
from .recovery import recover, recovery_inputs, reference_features


def image_loader(args, device, split, *, train=False, shuffle=False):
    ds, collate = dataset_for(args.dataset, split)
    inputs = copy(ds)
    if not train:
        inputs.anno_idx = [np.empty((0, 5), np.float32)] * len(ds)
    return DataLoader(inputs, batch_size=args.global_batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=args.num_workers, pin_memory=device.type == "cuda",
                      prefetch_factor=1 if args.num_workers else None)


def candidate_features(ref, raw, search, signal):
    parts = recovery_inputs(ref, raw, search, signal)
    boxes, anchor = recover(ref, parts, 1.)
    _, _, present, before, after, _, _, response = parts
    n = ref.size(1)
    extra = boxes.size(1) - n
    # Keep motion peaks before the final NMS so they can recover a missing detection.
    extended = F.pad(ref, (0, 0, 0, extra))
    native, track, prior, rival, rolling, support, reflected = extended[..., 4:].unbind(-1)
    source = torch.zeros_like(anchor)
    source[:, n:] = 1
    rolling = rolling[:, :1].expand_as(anchor)
    # Agreement between distinct sources, normalised by object size.
    offset = boxes[:, :n, None, :2] - boxes[:, None, n:, :2]
    radius = boxes[:, :n, 2:].mean(-1, keepdim=True).clamp_min(3)
    affinity = (-2 * offset.square().sum(-1) / radius.square()).exp()
    agree = torch.cat(((affinity * response[:, None, n:]).amax(-1),
                       (affinity * native[:, :n, None]).amax(1)), 1)
    features = torch.stack((anchor, native, prior, track.sigmoid(), reflected, response,
                            present, before, after, support, rival.log1p(), rolling.log1p(),
                            source, agree), -1)
    # Aligned contrast, three temporal residuals and the external motion prior.
    b, _, h, w = signal.shape
    axis = torch.linspace(-1, 1, 5, device=boxes.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = boxes[:, :, None, None, :2] + torch.stack((x, y), -1) * boxes[:, :, None, None, 2:].clamp(4, 14)
    grid = grid * grid.new_tensor([2/w, 2/h]) - 1
    samples = F.grid_sample(signal[:, :5], grid.flatten(1, 2), padding_mode="border", align_corners=False)
    patches = samples.view(b, 5, boxes.size(1), 5, 5).transpose(1, 2)
    # Keep single-pixel spacing here. The context grid above can skip several
    # pixels between samples, even for targets only a few pixels wide.
    axis = torch.arange(-5, 6, device=boxes.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    fine_grid = boxes[:, :, None, None, :2] + torch.stack((x, y), -1)
    fine_grid = fine_grid * boxes.new_tensor([2/w, 2/h]) - 1
    detail = F.grid_sample(signal[:, [0, 6]], fine_grid.flatten(1, 2),
                           padding_mode="border", align_corners=False)
    detail = detail.view(b, 2, boxes.size(1), 11, 11).transpose(1, 2)
    return boxes, features, patches, detail


def match(boxes, labels):
    quality = boxes.new_zeros(boxes.shape[:2])
    target = torch.zeros_like(boxes)
    for i, gt in enumerate(labels):
        if len(gt):
            truth = gt[:, :4].to(boxes)
            value, idx = pair_iou(truth, boxes[i]).max(0)
            target[i] = truth[idx]
            quality[i] = value
    return quality, target


class MotionCandidates(torch.nn.Module):
    """Keep the full-resolution motion maps local to each device."""
    def __init__(self, search):
        super().__init__()
        self.search = search

    def forward(self, images, motion, reference):
        raw, signal = self.search(images, motion)
        return candidate_features(reference, raw, self.search, signal)


class MotionPaths(torch.nn.Module):
    def forward(self, current, past, drift, available, appearance):
        return motion_paths(current, past, drift, available, appearance)


class CandidateBank:
    def __init__(self, paths, boxes, features, patches, detail, shifts, device, labels=None):
        self.boxes, self.features, self.patches = boxes, features, patches
        self.detail = detail
        # Use both sources in temporal links. Only compare to earlier consecutive frames.
        p = torch.cat((boxes, features[..., :1]), -1)
        bank = ProposalBank(paths, p, patches, shifts, None, pool=1)
        chunks = []
        forward = parallel(MotionPaths(), device)
        cap = max(1, 100000 // p.size(1)**2) * max(1, gpu_count(device))
        for rows in torch.arange(len(paths)).split(cap):
            current, _, past, drift, available, appearance = bank.batch(rows, "cpu")
            chunks.append(forward(current, past, drift, available, appearance).cpu())
        self.paths = torch.cat(chunks)
        ids = {}
        self.groups = torch.tensor([ids.setdefault(Path(path).parent, len(ids)) for path in paths])
        if labels is not None:
            self.quality, self.target = match(boxes, labels)

    def batch(self, rows, device):
        return tuple(x[rows].to(device, dtype=torch.float32) for x in
                     (self.boxes, self.features, self.patches, self.paths, self.detail))

    def batches(self, size, train=False):
        rows = torch.arange(len(self.boxes))
        if train:
            frequency = self.groups.bincount()[self.groups].float()
            rows = torch.multinomial(frequency.rsqrt(), len(rows), replacement=True)
        return rows.split(size)


@torch.no_grad()
def build_candidates(model, args, split, device, train_bank=None):
    model.eval()
    source, ds = train_bank if train_bank is not None else build_bank(model.reference, args, split, device)
    ref = reference_features(model.reference, source, ds.img_idx, args.global_rank_batch, device)
    # Retain the original drift via adjacent-frame entries in the bank.
    shifts = source.drift[:, 0].clone()
    del source
    loader = image_loader(args, device, split, train=split == "train")
    if loader.dataset.img_idx != ds.img_idx:
        raise ValueError("Proposal and motion image order differs")
    boxes, features, patches, details, labels = [], [], [], [], []
    forward = parallel(MotionCandidates(model.search), device)
    cursor = 0
    for step, (x, targets, _, _, _, motion) in enumerate(loader, 1):
        b, f, crops, detail = forward(x, motion, ref[cursor:cursor + len(x)])
        boxes.append(b.cpu())
        features.append(f.cpu())
        patches.append(crops.half().cpu())
        details.append(detail.half().cpu())
        if split == "train":
            labels.extend(targets)
        cursor += len(x)
        if step == 1 or step % 200 == 0 or step == len(loader):
            print(f"Motion and visual evidence {split} {step}/{len(loader)}")
    if cursor != len(ds):
        raise ValueError("Incomplete motion extraction")
    return CandidateBank(ds.img_idx, torch.cat(boxes), torch.cat(features), torch.cat(patches),
                         torch.cat(details), shifts, device, labels if split == "train" else None), ds
