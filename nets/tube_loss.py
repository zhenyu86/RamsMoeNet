"""Spatial and cross-video ranking, visual prototypes and subpixel regression."""
import torch
from torch.nn import functional as F
from .losses import bbox_iou_xywh


def augment(features, quality, matched):
    p, crops, paths, prior, scene = features
    flip = torch.rand(len(p), device=p.device) < .5
    sign = 1 - 2 * flip.float()
    p = p.clone()
    p[..., 0] *= sign[:, None]
    matched = matched.clone()
    matched[..., 0] *= sign[:, None]
    crops = torch.where(flip[:, None, None, None, None], crops.flip(-1), crops)
    crops = crops * (.8 + .4 * torch.rand_like(crops[:, :1, :1, :1, :1]))
    paths = paths * (torch.rand_like(paths[..., :1]) > .10)
    # Promote a real background tube occasionally. Both the prototype loss
    # and detector must recognise it even with a high initial confidence.
    negative = (p[..., 4] > 0) & (quality < .10)
    hard = prior.masked_fill(~negative, -1).argmax(1)
    chosen = F.one_hot(hard, p.shape[1]).bool() & negative
    chosen &= torch.rand_like(prior[:, :1]) < .4
    boost = .55 + .44 * torch.rand_like(prior)
    prior = torch.where(chosen, torch.maximum(prior, boost), prior)
    p[..., 4] = torch.where(chosen, boost, p[..., 4])
    p[..., 5] = torch.where(chosen, boost * p[..., 6], p[..., 5])
    return (p, crops, paths, prior, scene), matched


def tube_loss(outputs, features, quality, matched, groups):
    boxes, logits, proto, calibration = outputs
    p, _, _, prior, _ = features
    valid = p[..., 4] > 0
    pos = valid & (quality >= .50)
    neg = valid & (quality < .20)
    # Every foreground and actual hard negatives, independent of padding count.
    ranking = torch.maximum(logits.detach().sigmoid(), prior)
    idx = ranking.masked_fill(~neg, -1).topk(min(4, p.shape[1]), dim=1).indices
    hard = torch.zeros_like(neg).scatter_(1, idx, True) & neg

    def mean(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)

    iou = bbox_iou_xywh(boxes.flatten(0, 1), matched.flatten(0, 1)).view_as(quality)
    target = ((iou.detach() - .35) / .25).clamp(0, 1)
    use = hard | (valid & (quality >= .2))
    calibrated = F.binary_cross_entropy_with_logits(calibration, target, reduction="none")
    confidence = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    visual = mean(F.softplus(-proto), pos) + mean(F.softplus(proto), hard)
    strongest = logits.masked_fill(~hard, -30).amax(1)
    local = mean(F.softplus(.7 + strongest[:, None] - logits), pos)
    # Pairs with negatives from other videos, excluding batches without any.
    other = groups[:, None] != groups[None, :]
    cross = strongest[None, :].expand(len(groups), -1).masked_fill(~other, -30).amax(1)
    global_rank = mean(F.softplus(.5 + cross[:, None] - logits), pos)
    error = F.smooth_l1_loss(boxes, matched, beta=.5, reduction="none").mean(-1)
    loc = mean(1 - iou + .2 * error + (quality - iou).relu(), valid & (quality >= .35))
    return (mean(confidence + .35 * calibrated, use) + .45 * visual +
            .6 * local + .35 * global_rank + 2 * loc)
