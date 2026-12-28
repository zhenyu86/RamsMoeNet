"""Supervise full-frame centres and teach the local head to undo box noise."""
import torch
from torch.nn import functional as F

from .losses import bbox_iou_xywh, pair_iou
from .motion import decode_dense, peaks


def center_loss(raw, labels):
    heat = raw[:, 0]
    h, w = heat.shape[-2:]
    boxes = decode_dense(raw)
    target = torch.zeros_like(heat)
    weights = torch.ones_like(heat)
    reg = heat.sum() * 0
    count = 0
    for i, gt in enumerate(labels):
        if not len(gt):
            continue
        truth = gt[:, :4].float()
        x, y = (truth[:, :2] / 4).long().unbind(1)
        x, y = x.clamp(0, w-1), y.clamp(0, h-1)
        target[i, y, x] = 1
        small = (10 / truth[:, 2:4].mean(-1).clamp_min(3)).clamp(1, 2)
        weights[i, y, x] = small
        pred = boxes[i, y, x]
        iou = bbox_iou_xywh(pred, truth)
        offset = F.smooth_l1_loss((pred[:, :2]-truth[:, :2])/4, torch.zeros_like(pred[:, :2]),
                                  reduction="none", beta=.25).mean(-1)
        size = F.smooth_l1_loss((pred[:, 2:]/truth[:, 2:].clamp_min(1)).log(),
                                torch.zeros_like(pred[:, 2:]), reduction="none", beta=.2).mean(-1)
        reg = reg + (small * (1-iou + offset + size)).sum()
        count += len(truth)
    # Ignore near-centre negatives less aggressively than exact positive cells.
    near = F.max_pool2d(target[:, None], 3, 1, 1)[:, 0]
    prob = heat.sigmoid()
    pos = F.softplus(-heat) * (1-prob).square() * target * weights
    neg = F.softplus(heat) * prob.square() * (1-target) * (1 - .8 * near)
    return (pos.sum() + neg.sum() + 2 * reg) / max(count, len(labels))


@torch.no_grad()
def noisy_boxes(raw, labels, copies=6, auxiliary=None):
    # Include hard peaks from the current detector even if the centre was missed.
    detected, _ = peaks(raw, 8 if auxiliary is None else 16)
    if auxiliary is not None:
        detected = torch.cat((detected, peaks(auxiliary, 8)[0]), 1)
    slots = max(1, max(map(len, labels))) * copies
    boxes = F.pad(detected, (0, 0, 0, slots))
    valid = torch.ones_like(boxes[..., 0], dtype=torch.bool)
    valid[:, detected.shape[1]:] = False
    refs, qualities = [], []
    for i, gt in enumerate(labels):
        if not len(gt):
            refs.append(torch.zeros_like(boxes[i]))
            qualities.append(torch.zeros_like(boxes[i, :, 0]))
            continue
        truth = gt[:, :4].float()
        repeated = truth.repeat_interleave(copies, dim=0)
        noise = torch.rand_like(repeated) * 2 - 1
        # Tight boxes and scale-biased or displaced boxes share the same crop head.
        noise[::2] *= .35
        xy, wh = repeated[:, :2], repeated[:, 2:]
        loc = xy + noise[:, :2] * (wh * .28).clamp(max=2.5)
        size = wh * (.4 * noise[:, 2:]).exp()
        boxes[i, -len(repeated):] = torch.cat([loc, size], -1)
        valid[i, -len(repeated):] = True
        value, index = pair_iou(truth, boxes[i]).max(0)
        refs.append(truth[index])
        qualities.append(value)
    return boxes, valid, torch.stack(refs), torch.stack(qualities)


def search_loss(model, images, motion, labels):
    raw, signal = model(images, motion)
    dense = center_loss(raw, labels)
    boxes, valid, matched, initial = noisy_boxes(raw, labels)
    refined, logits = model.search.refine(signal, boxes)
    return dense + local_loss(refined, logits, valid, matched, initial)


def local_loss(refined, logits, valid, matched, initial):
    new = bbox_iou_xywh(refined.flatten(0, 1), matched.flatten(0, 1)).view_as(initial)
    # Separate object presence, original localisation quality and corrected quality.
    target = torch.stack([((initial - .1) / .25).clamp(0, 1), initial, new.detach()], -1)
    calibration = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(-1)
    calibration = (calibration * valid).sum() / valid.sum().clamp_min(1)
    error = F.smooth_l1_loss(refined, matched, beta=.5, reduction="none").mean(-1)
    positive = valid & (initial > .25)
    loc = 1 - new + .2 * error + 1.5 * (initial - new).relu()
    loc = (loc * positive).sum() / positive.sum().clamp_min(1)
    return 2 * loc + calibration


def unified_loss(model, images, motion, labels):
    raw, auxiliary, signal, joint = model(images, motion)
    dense = center_loss(raw, labels) + .5 * center_loss(auxiliary, labels)
    boxes, valid, matched, initial = noisy_boxes(raw, labels, auxiliary=auxiliary)
    refined, logits = model.refine(signal, joint, boxes)
    local = local_loss(refined, logits, valid, matched, initial)
    # Compete against the three hardest unambiguous false alarms, never other objects.
    presence = logits[..., 0]
    positive = valid & (initial >= .5)
    negative = valid & (initial < .05)
    worst = presence.masked_fill(~negative, -torch.inf).flatten().topk(3).values
    pairs = positive.unsqueeze(-1) & worst.isfinite()
    ranking = F.softplus(.5 + worst - presence.unsqueeze(-1))
    ranking = (ranking * pairs).sum() / pairs.sum().clamp_min(1)
    return dense + local + .25 * ranking
