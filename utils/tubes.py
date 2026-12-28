"""Precompute only frozen features. Never carry a temporal window across a gap."""
from pathlib import Path

import torch
from torchvision.ops import nms

from nets.archive_reference import corners
from nets.rams_v7 import crowding, motion_paths


def trailing_mean(paths, values, window=32):
    result = torch.zeros_like(values)
    keys = [(str(p.parent), int(p.stem), i) for i, p in enumerate(map(Path, paths))]
    ordered = sorted(keys)
    starts = [0]
    for idx, (prev, cur) in enumerate(zip(ordered, ordered[1:]), 1):
        if prev[0] != cur[0] or prev[1] + 1 != cur[1]:
            starts.append(idx)
    starts.append(len(ordered))
    for a, b in zip(starts, starts[1:]):
        rows = [x[2] for x in ordered[a:b]]
        end = torch.arange(1, len(rows) + 1)
        begin = (end-window).clamp_min(0)
        cs = torch.cat([values.new_zeros(1), values[rows].double().cumsum(0)])
        result[rows] = ((cs[end] - cs[begin]) / (end-begin)).to(values)
    return result


class TubeBank:
    @torch.no_grad()
    def __init__(self, base, bank, paths, batch_size, device):
        self.p, self.crops = bank.p, bank.patches
        self.quality, self.matched = bank.quality, bank.matched
        ids = {}
        self.groups = torch.tensor([ids.setdefault(Path(p).parent, len(ids)) for p in paths])
        tracks, priors, rivals, masses = [], [], [], []
        base.eval()
        # Keep the quadratic relation tensors bounded for unusually busy scenes.
        cap = max(1, 128000 // self.p.size(1)**2)
        for rows in torch.arange(len(bank)).split(min(batch_size, cap)):
            p, x, past, drift, available, appearance = bank.batch(rows, device)
            score = base.prior_scores(p, x, past, drift, available, appearance)
            score = score.masked_fill(p[..., 4] <= 0, 0.)
            tracks.append(motion_paths(p, past, drift, available, appearance).cpu())
            rival, clutter = crowding(p, score)
            priors.append(score.cpu())
            rivals.append(rival.cpu())
            masses.append(clutter.cpu())
        self.tracks = torch.cat(tracks)
        self.prior = torch.cat(priors)
        rolling = trailing_mean(paths, torch.cat(masses))
        self.scene = torch.stack([torch.cat(rivals), rolling[:, None].expand_as(self.prior)], -1)

    def __len__(self):
        return len(self.p)

    def batch(self, rows, device):
        return tuple(x[rows].to(device, dtype=torch.float32) for x in
                     (self.p, self.crops, self.tracks, self.prior, self.scene))

    def samples(self, batch_size):
        # Moderate inverse-frequency weighting so one long easy video cannot
        # supply the majority of every batch. IDs never enter the model.
        freq = self.groups.bincount()[self.groups].float()
        balanced = torch.multinomial(freq.rsqrt(), len(self), replacement=True)
        return balanced.split(batch_size)


@torch.no_grad()
def predict_tubes(model, bank, batch_size, device):
    model.eval()
    output, confidence = [], []
    for rows in torch.arange(len(bank)).split(batch_size):
        features = bank.batch(rows, device)
        boxes, logits, _, _ = model(*features)
        scores = logits.sigmoid().cpu()
        proposals = bank.p[rows].clone()
        proposals[..., :4] = boxes.cpu()
        keep = torch.zeros_like(scores)
        for i, (row, score) in enumerate(zip(proposals, scores)):
            valid = torch.where((row[:, 4] > 0) & (score >= .001))[0]
            idx = valid[nms(corners(row[valid, :4]), score[valid], .65)]
            keep[i, idx] = score[idx]
        output.append(proposals)
        confidence.append(keep)
    return torch.cat(output), torch.cat(confidence)
