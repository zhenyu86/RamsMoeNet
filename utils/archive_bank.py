"""Historical proposal cache and reference scores for v7 and v8."""
import numpy as np
import torch
from torchvision.ops import nms

from nets.archive_reference import corners
from .proposals import dataset_for, extract_bank


def build_bank(model, args, split, device):
    dataset, collate = dataset_for(args.dataset, split)
    if split != "train":
        # Keep targets separate from the extraction inputs for validation/test.
        annotations = dataset.anno_idx
        dataset.anno_idx = [np.empty((0, 5), np.float32)] * len(annotations)
    bank = extract_bank(model, dataset, collate, split, args.batch_size, args.num_workers, device)
    if split != "train":
        dataset.anno_idx = annotations
    return bank, dataset


@torch.no_grad()
def predict(model, bank, batch, device):
    model.eval()
    scores, refined = [], []
    for rows in torch.arange(len(bank)).split(batch):
        features = bank.batch(rows, device)
        logits, boxes, _ = model(*features)
        scores.append(logits.sigmoid().cpu())
        refined.append(boxes.cpu())
    return torch.cat(scores), torch.cat(refined)


def outputs(bank, learned, policy):
    p = bank.p
    if policy == 0:
        return p, p[..., 4]
    scores, boxes = learned
    if policy == 1:
        return p, scores
    if policy != 2:
        raise ValueError("Invalid checkpoint policy")
    # Only the refined boxes can introduce new overlaps.
    refined = p.clone()
    refined[..., :4] = boxes
    kept = torch.zeros_like(scores)
    for j, (b, s) in enumerate(zip(boxes, scores)):
        keep = nms(corners(b), s, .65)
        kept[j, keep] = s[keep]
    return refined, kept
