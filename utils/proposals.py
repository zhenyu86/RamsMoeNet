"""One-pass proposal extraction. Cache only small patches and geometry in RAM."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou
from nets.reference import LAGS, corners
from .data import dataset_for
from .parallel import parallel


def history_indices(paths, shifts):
    """Map exact frame offsets to rows, restarting at every missing frame."""
    by_file = {}
    for i, path in enumerate(map(Path, paths)):
        key = (str(path.parent), int(path.stem))
        if key in by_file:
            raise ValueError(f"Duplicate frame {path}")
        by_file[key] = i
    lookup = torch.full((len(paths), len(LAGS)), -1, dtype=torch.long)
    for (seq, frame), i in by_file.items():
        for t in range(1, max(LAGS) + 1):
            j = by_file.get((seq, frame - t))
            if j is None:
                break
            if t in LAGS:
                lookup[i, LAGS.index(t)] = j
    available = lookup >= 0
    lookup.clamp_min_(0)
    # Sum adjacent displacements only inside complete temporal windows.
    offset = torch.zeros(len(paths), 2)
    for (seq, frame), i in sorted(by_file.items()):
        j = by_file.get((seq, frame - 1))
        if j is not None:
            offset[i] = offset[j] + shifts[i]
    drift = (offset[:, None] - offset[lookup]) * available[..., None]
    return lookup, drift, available


class ProposalBank:
    def __init__(self, paths, proposals, patches, shifts, quality, pool=3):
        self.p = proposals
        self.patches = patches
        # Compute once. Cosine and relative energy are invariant to reflecting
        # both crops, so augmentation need not copy whole historical patches.
        descriptors = []
        for chunk in patches.split(256):
            pooled = torch.nn.functional.avg_pool2d(chunk[:, :, 0].float(), pool)
            descriptors.append(pooled.flatten(2))
        self.appearance = torch.cat(descriptors)
        self.quality = quality
        self.idx, self.drift, self.valid = history_indices(paths, shifts)

    def __len__(self):
        return len(self.p)

    def batch(self, rows, device):
        valid = self.valid[rows]
        history = self.p[self.idx[rows]] * valid[..., None, None]
        descriptor = self.appearance[rows]
        past_descriptor = self.appearance[self.idx[rows]]
        sim = torch.einsum("bkd,btjd->btkj", descriptor, past_descriptor).transpose(1, 2)
        energy = descriptor.norm(dim=-1)[:, :, None, None] + .01
        previous = past_descriptor.norm(dim=-1)[:, None] + .01
        appearance = torch.stack([sim / (energy * previous), (energy / previous).log()], -1)
        return (self.p[rows].to(device), self.patches[rows].to(device, dtype=torch.float32),
                history.to(device), self.drift[rows].to(device), valid.to(device), appearance.to(device))


class ExtractProposals(torch.nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.reference = reference

    def forward(self, images, motion):
        return self.reference.extract(images, motion)


def pad_slots(x, width):
    if x.size(1) == width:
        return x
    extra = x.new_zeros((len(x), width - x.size(1), *x.shape[2:]))
    return torch.cat((x, extra), dim=1)


class ProposalParallel(torch.nn.DataParallel):
    def gather(self, outputs, output_device):
        # NMS can produce more than 32 native slots on only one replica.
        width = max(boxes.size(1) for boxes, _, _ in outputs)
        aligned = [(pad_slots(boxes, width), pad_slots(crops, width), shift)
                   for boxes, crops, shift in outputs]
        return super().gather(aligned, output_device)


@torch.no_grad()
def extract_bank(model, dataset, collate, split, batch_size, workers, device):
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda",
                        prefetch_factor=1 if workers else None)
    model.eval()
    extract = parallel(ExtractProposals(model), device, ProposalParallel)
    proposals, patches, shifts, quality = [], [], [], []
    for step, (x, targets, _, _, _, motion) in enumerate(loader, 1):
        if split == "train" and getattr(dataset, "train_paths", None) is not None:
            # The supplied maps may use t+1 as well as t-1.
            start = (step - 1) * batch_size
            for row, path in enumerate(dataset.img_idx[start:start + len(x)]):
                p = Path(path)
                if str(p.with_name(f"{int(p.stem)+1:08d}{p.suffix}")) not in dataset.train_paths:
                    motion[row, :, -1].fill_(128/255)
        boxes, crops, shift = extract(x, motion)
        boxes = boxes.cpu()
        proposals.append(boxes)
        patches.append(crops.half().cpu())
        shifts.append(shift.cpu())
        if split == "train":
            for row, gt in zip(boxes, targets):
                if len(gt):
                    ious = box_iou(corners(row[:, :4]), corners(gt[:, :4]))
                    quality.append(ious.amax(1))
                else:
                    quality.append(torch.zeros(len(row)))
        if step == 1 or step % 100 == 0 or step == len(loader):
            print(f"Extract {split}: {step}/{len(loader)}")
    width = max(x.size(1) for x in proposals)

    def join(chunks):
        return torch.cat([pad_slots(x, width) for x in chunks])

    bank = ProposalBank(dataset.img_idx, join(proposals), join(patches), torch.cat(shifts),
                        join([q[None] for q in quality]) if quality else None)
    return bank


def build_bank(model, args, split, device):
    dataset, collate = dataset_for(args.dataset, split)
    if split != "train":
        # Keep targets separate from the extraction inputs for validation/test.
        annotations = dataset.anno_idx
        dataset.anno_idx = [np.empty((0, 5), np.float32)] * len(annotations)
    bank = extract_bank(model, dataset, collate, split, args.global_batch_size, args.num_workers, device)
    if split != "train":
        dataset.anno_idx = annotations
    return bank, dataset
