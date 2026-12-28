"""RAMS v7. A sparse four-frame tube detector with long-range motion hypotheses."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, nms

from .archive_reference import (FrozenProposals, FrozenReference, LAGS, SIDE, candidates,
                                corners, sample_patches, translation, native_proposals)
from .motion import align_history


def expand_views(raw, mirror, shape, limit, extra=8):
    """Keep native proposals and recover isolated peaks seen only after reflection."""
    native = native_proposals(raw, mirror, shape, limit)
    rescued = []
    for p, boxes, scores in zip(native, *mirror):
        valid = scores >= .001
        b, s = boxes[valid], scores[valid]
        iou = box_iou(corners(b), corners(p[:, :4])).nan_to_num()
        support = (iou * p[:, 4]).amax(1)
        agree = (iou * (p[:, 4] >= .001)).amax(1)
        use = agree < .35
        b, s, support, agree = b[use], s[use], support[use], agree[use]
        idx = nms(corners(b), s, .5)[:extra]
        meta = torch.stack([s, support, agree, (s-support).abs(), torch.ones_like(s)], -1)
        row = torch.cat([b, meta], 1)[idx]
        rescued.append(F.pad(row, (0, 0, 0, extra - len(row))))
    return torch.cat([F.pad(native, (0, 1)), torch.stack(rescued)], 1)


def tube_crops(gray, motion, proposals):
    # The first three channels preserve the original subpixel representation.
    current = sample_patches(gray, motion, proposals)
    old = align_history(gray.float())
    detail = old - F.avg_pool2d(old, 9, 1, 4, count_include_pad=False)
    b, _, h, w = detail.shape
    axis = torch.linspace(-10, 10, SIDE, device=gray.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = proposals[:, :, None, None, :2] + torch.stack([x, y], -1)
    grid = grid * grid.new_tensor([2/w, 2/h]) - 1
    past = F.grid_sample(detail, grid.flatten(1, 2), align_corners=False, padding_mode="border")
    past = past.reshape(b, 3, proposals.size(1), SIDE, SIDE).transpose(1, 2)
    return torch.cat([current, torch.asinh(10 * past).clamp(-5, 5)], 2)


def motion_paths(p, past, drift, available, appearance):
    """Compare a camera-locked path with constant-velocity hypotheses at five lags."""
    lag = p.new_tensor(LAGS)[None, None, :, None]
    delta = p[:, :, None, None, :2] - past[:, None, :, :, :2] - drift[:, None, :, None]
    radius = p[..., 2:4].mean(-1).clamp(3, 14)[:, :, None, None] * .55 + lag * .55
    shape = (p[:, :, None, None, 2:4].clamp_min(1) /
             past[:, None, :, :, 2:4].clamp_min(1)).log().abs().sum(-1)
    strength = past[:, None, :, :, 4].sqrt() * available[:, None, :, None]
    match = strength * (-.55 * shape + .65 * (appearance[..., 0].clamp(-1, 1) - 1)).exp()
    distance = delta.norm(dim=-1)
    # Two velocities predicted independently at t-2 and t-4. Score each
    # over the entire history so one bright neighbour cannot define a track.
    static = (match * (-.5 * (distance / radius).square()).exp()).amax(-1)
    paths, speeds = [static], [torch.zeros_like(static[..., 0])]
    for t in (1, 2):
        affinity = match[:, :, t] * (-distance[:, :, t] / (8 * LAGS[t])).exp()
        weight, index = affinity.max(-1)
        v = delta[:, :, t].gather(2, index[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        v = v / LAGS[t] * (weight > 0)[..., None]
        error = (delta - lag[..., None] * v[:, :, None, None]).norm(dim=-1)
        paths.append((match * (-.5 * (error / radius).square()).exp()).amax(-1))
        speeds.append(v.norm(dim=-1))
    evidence = torch.stack(paths, -1)
    best = evidence.sum(-2).argmax(-1)
    track = evidence.gather(-1, best[..., None, None].expand(-1, -1, len(LAGS), 1)).squeeze(-1)
    speed = torch.stack(speeds, -1).gather(-1, best[..., None]).log1p().expand_as(track)
    valid = available[:, None].expand_as(track).float()
    return torch.stack([track, static, track-static, speed * valid, valid], -1)


def crowding(p, scores):
    """Distinct competing peaks, discounting multiple anchors on the same object."""
    xy = p[..., :2]
    d = (xy[:, :, None] - xy[:, None]).norm(dim=-1)
    scale = p[..., 2:4].mean(-1).clamp_min(3)
    apart = d > torch.maximum(scale[:, :, None], scale[:, None])
    stronger = scores[:, None] > scores[:, :, None]
    order = torch.arange(scores.size(1), device=scores.device)
    stronger |= (scores[:, None] == scores[:, :, None]) & (order[None, :] < order[:, None])
    peak = ~((~apart) & stronger).any(-1)
    mass = scores.clamp_min(0).pow(.65) * peak
    rivals = (mass[:, None] * apart).sum(-1)
    clutter = (mass.sum(-1) - mass.amax(-1)).clamp_min(0)
    return rivals, clutter


class TubeHead(nn.Module):
    """Jointly detect, classify and localise from aligned high-resolution image tubes."""
    def __init__(self, ranker):
        super().__init__()
        self.volume = nn.Sequential(
            nn.Conv3d(2, 12, (3, 3, 3), padding=1, bias=False), nn.GroupNorm(3, 12), nn.SiLU(),
            nn.Conv3d(12, 16, (2, 3, 3), stride=2, padding=(0, 1, 1), bias=False),
            nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv3d(16, 24, (2, 3, 3), padding=(0, 1, 1), bias=False),
            nn.GroupNorm(4, 24), nn.SiLU(), nn.Flatten(1, 2))
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False), nn.GroupNorm(4, 24), nn.SiLU())
        self.fuse = nn.Sequential(nn.Conv2d(48, 32, 3, padding=1, bias=False),
                                  nn.GroupNorm(4, 32), nn.SiLU(), nn.AdaptiveAvgPool2d(3),
                                  nn.Flatten(), nn.Linear(288, 48), nn.LayerNorm(48), nn.SiLU())
        self.path = nn.GRU(5, 16, batch_first=True)
        self.prototypes = nn.Parameter(torch.randn(2, 4, 64))
        self.score = nn.Sequential(nn.Linear(64 + 8, 48), nn.LayerNorm(48), nn.SiLU(),
                                   nn.Dropout(.1), nn.Linear(48, 2))
        self.shift = nn.Linear(48, 4)
        for layer in (self.score[-1], self.shift):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.local = deepcopy(ranker.local)
        self.refine = deepcopy(ranker.refine)

    def forward(self, p, crops, paths, prior, scene):
        # Skip padding before the expensive 3D convolutions.
        valid = p[..., 4] > 0
        roi, x = p[valid], crops[valid]
        if len(roi) == 0:
            empty = prior.new_full(prior.shape, -30.) + self.prototypes.sum() * 0
            return p[..., :4], empty, empty, empty
        history = paths[valid]
        clip = torch.cat([x[:, 3:], x[:, :1]], 1)
        volume = self.volume(torch.stack([clip, clip[:, -1:] - clip], 1))
        visual = self.fuse(torch.cat([volume, self.spatial(x[:, :3])], 1))
        _, memory = self.path(history.flip(1))
        z = torch.cat([visual, memory[0]], -1)
        sim = F.normalize(z, dim=-1) @ F.normalize(self.prototypes.flatten(0, 1), dim=-1).T
        evidence = (sim.view(-1, 2, 4) * 8).logsumexp(-1)
        contrast = evidence[:, 1] - evidence[:, 0]
        wh = roi[:, 2:4].clamp_min(1.)
        local = self.local(x[:, :3])
        loc = self.refine(torch.cat([local, (wh / 6).log()], -1))
        delta = (loc + .45 * self.shift(visual).tanh()).tanh()
        xy = roi[:, :2] + delta[:, :2] * (wh * .2).clamp(max=1.5)
        size = roi[:, 2:4] * (delta[:, 2:] * .2).exp()
        boxes = p[..., :4].clone()
        boxes[valid] = torch.cat([xy, size], -1)

        base = torch.logit(prior[valid].clamp(1e-6, 1-1e-6))
        rival, rolling = scene[valid].unbind(-1)
        meta = torch.cat([roi[:, 4:7], roi[:, 8:9], (wh / 6).log(),
                          rival.log1p()[:, None], rolling.log1p()[:, None]], -1)
        correction, quality = self.score(torch.cat([z, meta], -1)).unbind(-1)
        # Temper saturated positives. Multiple spatially separated responses
        # across many frames make the scene's raw confidence less reliable.
        support = history[..., 0].sum(-1) / history[..., 4].sum(-1).clamp_min(1)
        uncertainty = 2.2 * (2 * rolling).log1p() + .8 * rival.log1p()
        penalty = uncertainty * (1 - .35 * support) * torch.sigmoid(base + 4)
        logits = base - .4 * base.relu() - penalty - 1.25 * roi[:, 8]
        logits = logits + 2 * (correction / 2).tanh() + .55 * contrast + .35 * quality.tanh()

        def scatter(values):
            return prior.new_full(prior.shape, -30.).masked_scatter(valid, values)
        return boxes, scatter(logits), scatter(contrast), scatter(quality)


class RAMSv7(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.tubes = TubeHead(base.ranker).requires_grad_(True)
        self.register_buffer("trained_epoch", torch.tensor(0))

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def extract(self, images, motion):
        shape = images.shape[-2:]
        raw = self.base.detector(images, motion)
        flip = candidates(self.base.detector(images.flip(-1), motion.flip(-1)), shape, True)
        p = expand_views(raw, flip, shape, int(self.base.limit))
        gray = images.mean(1)
        return p, tube_crops(gray, motion, p), translation(gray)

    def forward(self, *features):
        return self.tubes(*features)


def load_v7(path, *, init=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return v7_from_state(state, init=init)


def v7_from_state(state, *, init=False):
    """Read a complete v7 state. For a new v7 run reuse only the embedded frozen base."""
    if "base.policy" not in state or int(state.get("trained_epoch", 0)) < 1:
        raise ValueError("A trained v7 checkpoint is required")
    base = FrozenReference(FrozenProposals(any(k.startswith("base.detector.verifier.") for k in state)))
    if init:
        base.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("base.")})
    model = RAMSv7(base)
    if not init:
        model.load_state_dict(state)
    return model
