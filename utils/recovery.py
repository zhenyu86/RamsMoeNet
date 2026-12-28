"""Combine the frozen track evidence and independent full-frame motion search."""
import torch
from torch.nn import functional as F
from .data import suppress


from nets.rams_v8 import peaks
from .tubes import TubeBank


@torch.no_grad()
def reference_features(reference, bank, paths, batch, device):
    """Cache geometry and evidence in frame order, discarding the large v7 image tubes."""
    tubes = TubeBank(reference.base, bank, paths, batch, device)
    reference.eval()
    rows = []
    for ix in torch.arange(len(tubes)).split(batch):
        features = tubes.batch(ix, device)
        p, _, tracks, prior, scene = features
        box, logits, _, _ = reference(*features)
        support = tracks[..., 0].sum(-1) / tracks[..., 4].sum(-1).clamp_min(1)
        rows.append(torch.cat([box, p[..., 4:5], logits[..., None], prior[..., None],
                               scene, support[..., None], p[..., 8:9]], -1).cpu())
    return torch.cat(rows)


def frozen_predictions(ref):
    return suppress(ref[..., :4], ref[..., 5].sigmoid().masked_fill(ref[..., 4] <= 0, 0))


def recovery_inputs(ref, raw, search, signal):
    """Pre-NMS evidence for native and motion-only hypotheses."""
    extra, heat = peaks(raw)
    n = ref.shape[1]
    boxes = torch.cat([ref[..., :4], extra], 1)
    refined, quality = search.refine(signal, boxes)
    present, before, after = quality.sigmoid().unbind(-1)
    # Interpolate the centre heat at native proposals with one cell of tolerance.
    h, w = signal.shape[-2:]
    uv = ref[..., :2] * ref.new_tensor([2/w, 2/h]) - 1
    pooled = F.max_pool2d(raw[:, :1].sigmoid(), 3, 1, 1)
    near = F.grid_sample(pooled, uv[:, :, None], align_corners=False)[:, 0, :, 0]
    track, prior, rival, rolling, support, reflected = ref[..., 5:].unbind(-1)
    clutter = 1 - (-(rival + rolling)).exp()
    # Trust the calibrated v7 ranking in clutter. In quiet scenes preserve
    # native objectness and let corroborated weak peaks recover confidence.
    trust = .35 + .65 * clutter
    native = torch.logit(prior.clamp(1e-6, 1-1e-6)) - 1.25 * reflected
    score = trust * track + (1-trust) * native
    verify = present[:, :n] * near
    score = score + (1-clutter) * (1-score.sigmoid()) * (2.5 * verify + support)
    score = score + 1.6 * (present[:, :n] - .75)
    # Independent centres are permitted even if the reference has no candidate.
    # Reduce unsupported peaks in dense clutter without imposing a top-1 limit.
    scene = rolling[:, :1]
    independent = heat.square() * present[:, n:] / (1 + scene)
    return boxes, refined, present, before, after, score, independent, torch.cat([near, heat], 1)


def recover(ref, evidence, weight):
    boxes, refined, present, before, after, score, independent, _ = evidence
    n = ref.size(1)
    # Move well-localised native boxes less. Predicted improvement is
    # supervised on both tight boxes and deliberately shifted noisy crops.
    gain = torch.sigmoid(10 * (after - before) + .25)
    alpha = weight * gain * present
    corrected = torch.lerp(boxes, refined, alpha[..., None])
    q = torch.lerp(before, after, alpha)
    known = (score + 4 * (q[:, :n] - .7)).sigmoid()
    known = known.masked_fill(ref[..., 4] <= 0, 0.)
    new = independent * q[:, n:]
    return corrected, torch.cat([known, new], 1)


def combine(ref, raw, search, signal, weights):
    """Evaluate alternative refinement strengths on the same learned detections."""
    evidence = recovery_inputs(ref, raw, search, signal)
    return [suppress(*recover(ref, evidence, weight)) for weight in weights]
