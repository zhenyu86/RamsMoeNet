"""Precompute only frozen features. Never carry a temporal window across a gap."""
from pathlib import Path

import torch

from .parallel import parallel, gpu_count
from nets.temporal import crowding, motion_paths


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


class TrackFeatures(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, p, x, past, drift, available, appearance):
        score = self.base.prior_scores(p, x, past, drift, available, appearance)
        score = score.masked_fill(p[..., 4] <= 0, 0.)
        tracks = motion_paths(p, past, drift, available, appearance)
        rival, clutter = crowding(p, score)
        return tracks, score, rival, clutter


class TubeBank:
    @torch.no_grad()
    def __init__(self, base, bank, paths, batch_size, device):
        self.p, self.crops = bank.p, bank.patches
        ids = {}
        self.groups = torch.tensor([ids.setdefault(Path(p).parent, len(ids)) for p in paths])
        tracks, priors, rivals, masses = [], [], [], []
        base.eval()
        # Keep the quadratic relation tensors bounded for unusually busy scenes.
        forward = parallel(TrackFeatures(base), device)
        cap = max(1, 128000 // self.p.size(1)**2) * max(1, gpu_count(device))
        for rows in torch.arange(len(bank)).split(min(batch_size, cap)):
            track, score, rival, clutter = forward(*bank.batch(rows, "cpu"))
            tracks.append(track.cpu())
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
