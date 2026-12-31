"""A fixed detector, independent motion search and candidate-wise mixture of experts."""
from hashlib import sha256

import torch
from torch import nn

from .reference import FrozenProposals, QualityHead
from .motion import MotionSearch
from .temporal import TemporalReference


class SharedPrior(nn.Module):
    """Always execute the two-scale verifier and the temporal graph."""
    def __init__(self):
        super().__init__()
        self.detector = FrozenProposals(verified=True)
        self.ranker = QualityHead()
        self.limit = 32

    def prior_scores(self, p, x, past, drift, available, appearance):
        logits, _, _ = self.ranker(p[..., :8], x[:, :, :3], past[..., :8],
                                   drift, available, appearance)
        return logits.sigmoid()


def expert(inputs):
    return nn.Sequential(nn.Linear(inputs, 64), nn.LayerNorm(64), nn.SiLU(),
                         nn.Dropout(.1), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))


class LocalAlignment(nn.Module):
    """Estimate subpixel offsets and the IoU of the corrected candidate."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, bias=False), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, bias=False), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Flatten())
        self.predict = nn.Sequential(nn.Linear(24 * 4 * 4 + 2, 64), nn.SiLU(), nn.Linear(64, 5))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, boxes, detail):
        wh = boxes[..., 2:].clamp_min(1)
        # Mirror each crop independently during training, then undo the
        # reflection on the predicted offsets in the original image frame.
        if self.training:
            flips = torch.rand_like(wh) < .5
            for axis in range(2):
                mask = flips[..., axis, None, None, None]
                detail = torch.where(mask, detail.flip(-1 - axis), detail)
        spatial = self.encoder(detail.flatten(0, 1)).view(*boxes.shape[:2], -1)
        values = self.predict(torch.cat((spatial, (wh / 8).log()), -1))
        offset = values[..., :4].tanh()
        shift = offset[..., :2]
        if self.training:
            shift = torch.where(flips, -shift, shift)
        center = boxes[..., :2] + (.22 * wh).clamp(max=1.5) * shift
        size = boxes[..., 2:] * (.22 * offset[..., 2:]).exp()
        return torch.cat((center, size), -1), values[..., 4]


class CandidateMoE(nn.Module):
    """Route confidence evidence independently of spatial refinement."""
    def __init__(self):
        super().__init__()
        self.appearance = expert(25 + 5)
        self.motion = expert(100 + 6)
        self.memory = nn.GRU(5, 16, batch_first=True)
        self.track = expert(16 + 6)
        self.router = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 3))
        for head in (self.appearance, self.motion, self.track, self.router):
            nn.init.normal_(head[-1].weight, std=.01)
            nn.init.zeros_(head[-1].bias)

        self.alignment = LocalAlignment()

    def forward(self, boxes, evidence, patches, paths, detail):
        # Absolute position, frame number, sequence and dataset ID never enter the gate.
        anchor, raw, prior, tube, flip, heat, present, before, after, support, rival, scene, extra, agree = evidence.unbind(-1)
        valid = anchor > 0
        size = (boxes[..., 2:].clamp_min(1) / 8).log()
        visual = torch.cat((patches[..., 0, :, :].flatten(2), size,
                            torch.stack((raw, prior, flip), -1)), -1)
        movement = torch.cat((patches[..., 1:, :, :].flatten(2),
                              torch.stack((heat, present, before, after, agree, extra), -1)), -1)
        _, memory = self.memory(paths.flip(2).flatten(0, 1))
        temporal = torch.cat((memory[0].reshape(*anchor.shape, -1),
                              torch.stack((tube, support, rival, scene, raw, extra), -1)), -1)
        outputs = torch.stack((self.appearance(visual), self.motion(movement), self.track(temporal)), -2)
        coverage = paths[..., 4].mean(2)
        consistency = paths[..., 0].sum(2) / paths[..., 4].sum(2).clamp_min(1)
        reliability = torch.stack((coverage, consistency, (heat - prior).abs(), after - before), -1)
        gate = self.router(torch.cat((evidence, reliability, size), -1)).softmax(-1)
        # Protect strong detections when the two sources agree, but allow
        # corrections for isolated false positives even at high confidence.
        certainty = anchor * present * agree.clamp(0, 1)
        scale = 2.5 * (1 - .8 * certainty)
        base = torch.logit(anchor.clamp(1e-8, 1 - 1e-6))
        residuals = scale.unsqueeze(-1) * outputs.squeeze(-1).tanh()
        refined, quality = self.alignment(boxes, detail)
        # Supervise the quality estimate separately. Ranking cannot inflate it.
        adjustment = (quality.detach().sigmoid() - .5) * (1 - certainty)
        logits = base + (gate * residuals).sum(-1) + adjustment
        return refined, logits.masked_fill(~valid, -30), gate, residuals, quality


class MixtureRAMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.reference = TemporalReference(SharedPrior()).requires_grad_(False)
        self.search = MotionSearch().requires_grad_(False)
        self.mixture = CandidateMoE()

    def forward(self, boxes, evidence, patches, paths, detail):
        return self.mixture(boxes, evidence, patches, paths, detail)

    def warm_start(self, path):
        """Copy tensors by name. No archived model, policy or dataset-specific graph is loaded."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        if int(state.get("trained_epoch", 0)) < 1 or int(state["reference.base.limit"]) != 32:
            raise ValueError("Expected trained v8 weights with 32 native slots")
        keys = set(self.state_dict())
        verifier = {k for k in keys if k.startswith("reference.base.detector.verifier.")}
        missing = {k for k in keys - set(state) if not k.startswith("mixture.")}
        ignored = {"reference.base.limit", "reference.base.policy", "refine_weight", "trained_epoch"}
        if missing not in (set(), verifier) or set(state) - keys != ignored:
            raise ValueError("Unexpected v8 checkpoint layout")
        tensors = self.state_dict()
        tensors.update({k: state[k] for k in keys & state.keys()})
        self.load_state_dict(tensors, strict=True)
        return len(missing)

    def identity(self):
        arch = sha256(repr(self).encode())
        fresh, initial = sha256(), sha256()
        for name, t in self.state_dict().items():
            arch.update(f"{name} {t.dtype} {tuple(t.shape)}".encode())
            data = t.detach().cpu().contiguous().numpy().tobytes()
            initial.update(data)
            if name.startswith("mixture."):
                fresh.update(data)
        return dict(architecture=arch.hexdigest(), expert_init=fresh.hexdigest(),
                    initial_weights=initial.hexdigest(), parameters=sum(p.numel() for p in self.parameters()))
