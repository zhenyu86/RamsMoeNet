"""Quality-aware ranking, local box correction and dense expert supervision."""
import torch
from torch.nn import functional as F

from .losses import bbox_iou_xywh


def mean_masked(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def verify_loss(logits, quality, valid):
    # Avoid pushing ambiguous offsets or unmatched low-confidence locations down.
    pos = valid & (quality >= .5)
    neg = valid & (quality < .15)
    hard = logits.masked_fill(~neg, -40).topk(min(6, logits.size(1)), 1).indices
    use = torch.zeros_like(neg).scatter_(1, hard, True) & neg
    return mean_masked(F.softplus(-logits), pos) + mean_masked(F.softplus(logits), use)


def perturb(inputs, quality):
    """Train on occasional overconfident clutter and underconfident true detections."""
    boxes, features, patches, paths, detail = inputs
    anchor = features[..., 0]
    valid = anchor > 0
    negative = valid & (quality < .1)
    idx = anchor.masked_fill(~negative, -1).argmax(1)
    hard = F.one_hot(idx, anchor.shape[1]).bool() & negative
    promote = hard & (torch.rand_like(anchor) < .2)
    weaken = valid & (quality >= .55) & (torch.rand_like(anchor) < .15)
    # Keep visual and historical inputs intact so they can contradict a noisy score.
    features = features.clone()
    high = .5 + .45 * torch.rand_like(anchor)
    low = .05 + .35 * torch.rand_like(anchor)
    for channel in (0, 1, 2, 3):
        value = features[..., channel]
        change = (channel == 0) | (features[..., 12] == 0)
        features[..., channel] = torch.where(promote & change, torch.maximum(value, high),
                                             torch.where(weaken & change, torch.minimum(value, low), value))
    gain = .85 + .3 * torch.rand_like(patches[:, :1, :1, :1, :1])
    return boxes, features, patches * gain, paths, detail * gain


def mixture_loss(prediction, inputs, quality, target, groups):
    boxes, logits, weights, residuals, predicted_quality = prediction
    features = inputs[1]
    anchor = features[..., 0]
    valid = anchor > 0
    neg = valid & (quality < .15)
    pos = valid & (quality >= .5)
    strongest = logits.masked_fill(~neg, -40)
    index = strongest.topk(min(6, logits.size(1)), dim=1).indices
    hard = torch.zeros_like(neg).scatter_(1, index, True) & neg
    use = hard | (valid & (quality >= .15))
    # Penalise high-confidence clutter both within a frame and across videos.
    winner = strongest.amax(1)
    other = groups[:, None] != groups[None, :]
    rival = winner[None].expand_as(other).masked_fill(~other, -40).amax(1)
    order = mean_masked(F.softplus(.6 + winner[:, None] - logits) +
                        .6 * F.softplus(.6 + rival[:, None] - logits), pos)
    iou = bbox_iou_xywh(boxes.flatten(0, 1), target.flatten(0, 1)).view_as(quality)
    # Keep a steep decision boundary at IoU .5 while ranking tight matches
    # above borderline positives competing for the same target.
    overlap = iou.detach()
    confidence = ((overlap - .32) / .26).clamp(0, 1) * (.75 + .25 * overlap)
    calibration = F.binary_cross_entropy_with_logits(predicted_quality, overlap, reduction="none")
    bce = F.binary_cross_entropy_with_logits(logits, confidence, reduction="none")
    error = F.smooth_l1_loss(boxes, target, beta=.5, reduction="none").mean(-1)
    # Weight corrections near both evaluation thresholds, penalizing regressions.
    focus = 1 + torch.exp(-((quality - .5) / .12).square()) + torch.exp(-((quality - .75) / .1).square())
    local = mean_masked(focus * (1 - iou + .2 * error + (quality - iou).relu()),
                        valid & (quality >= .25))
    # Auxiliary losses keep every expert useful. Only the aggregate load is regularised.
    base = torch.logit(anchor.clamp(1e-8, 1 - 1e-6))
    expert_logits = base[..., None] + residuals
    individual = F.binary_cross_entropy_with_logits(
        expert_logits, confidence[..., None].expand_as(expert_logits), reduction="none")
    # Route towards the more accurate specialist without differentiating through
    # the target. Symmetric supervision alone can leave all gates near one third.
    responsibility = (-individual.detach() / .6).softmax(-1)
    routing = -(responsibility * weights.clamp_min(1e-7).log()).sum(-1)
    load = (weights * use[..., None]).sum((0, 1)) / use.sum().clamp_min(1)
    balance = (load - 1/3).square().sum()
    # Constrain large residuals on an already well-localised starting box.
    drift = mean_masked((logits - base).square(), use)
    return (mean_masked(bce + .25 * individual.mean(-1) + .1 * routing, use) + .4 * order +
            2 * local + .25 * mean_masked(calibration, use) + .05 * balance + .035 * drift)
