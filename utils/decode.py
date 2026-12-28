"""Two-scale YOLOX decoding shared by training diagnostics and evaluation."""

import numpy as np
import torch
from torchvision.ops import batched_nms


def decode(outputs, input_shape, strides=(4, 8)):
    outs = []
    for stride, o in zip(strides, outputs):
        h, w = o.shape[-2:]
        y, x = torch.meshgrid(torch.arange(h, device=o.device),
                              torch.arange(w, device=o.device), indexing="ij")
        grid = torch.stack([x, y], -1).view(1, -1, 2).to(o.dtype)
        flat = o.flatten(2).permute(0, 2, 1)
        flat = torch.cat([(flat[..., :2] + grid) * stride,
                          torch.exp(flat[..., 2:4].clamp(-8, 8)) * stride,
                          flat[..., 4:]], -1)
        flat[..., [0, 2]] /= input_shape[1]
        flat[..., [1, 3]] /= input_shape[0]
        outs.append(flat)
    return torch.cat(outs, 1)


def correct_boxes(xywh, input_shape, image_shape):
    scale = min(input_shape[0] / image_shape[0], input_shape[1] / image_shape[1])
    nw, nh = int(image_shape[1] * scale), int(image_shape[0] * scale)
    sx, sy = nw / image_shape[1], nh / image_shape[0]
    dx, dy = (input_shape[1] - nw) // 2, (input_shape[0] - nh) // 2
    out = xywh.clone()
    out[:, 0] = (out[:, 0] * input_shape[1] - dx) / sx
    out[:, 1] = (out[:, 1] * input_shape[0] - dy) / sy
    out[:, 2] = out[:, 2] * input_shape[1] / sx
    out[:, 3] = out[:, 3] * input_shape[0] / sy
    return out


def nms_predictions(pred, image_shape, input_shape, conf=0.001, iou=0.65):
    pred = pred[pred[:, 4].sigmoid() * pred[:, 5].sigmoid() >= conf]
    if pred.numel() == 0:
        return None
    boxes = correct_boxes(pred[:, :4], input_shape, image_shape)
    scores = pred[:, 4].sigmoid() * pred[:, 5].sigmoid()
    cls = torch.zeros(len(pred), dtype=torch.long, device=pred.device)
    boxes = torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1)
    keep = batched_nms(boxes, scores, cls, iou)
    out = torch.cat([boxes[keep], pred[keep, 4:6].sigmoid(), cls[keep, None].float()], 1)
    return out.cpu().numpy()
