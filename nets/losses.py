"""Box geometry for dense and local detection losses."""
import torch


def bbox_iou_xywh(a, b, eps=1e-7):
    a_xy1, b_xy1 = a[:, :2] - a[:, 2:] * 0.5, b[:, :2] - b[:, 2:] * 0.5
    a_xy2, b_xy2 = a[:, :2] + a[:, 2:] * 0.5, b[:, :2] + b[:, 2:] * 0.5
    tl = torch.max(a_xy1, b_xy1)
    br = torch.min(a_xy2, b_xy2)
    inter = (br - tl).clamp_min(0).prod(1)
    union = a[:, 2:].prod(1) + b[:, 2:].prod(1) - inter
    return inter / union.clamp_min(eps)


def pair_iou(gt, pred, eps=1e-7):
    g1, g2 = gt[:, :2] - gt[:, 2:] * 0.5, gt[:, :2] + gt[:, 2:] * 0.5
    p1, p2 = pred[:, :2] - pred[:, 2:] * 0.5, pred[:, :2] + pred[:, 2:] * 0.5
    tl = torch.max(g1[:, None], p1[None])
    br = torch.min(g2[:, None], p2[None])
    inter = (br - tl).clamp_min(0).prod(-1)
    union = gt[:, 2:].prod(1)[:, None] + pred[:, 2:].prod(1)[None] - inter
    return inter / union.clamp_min(eps)
