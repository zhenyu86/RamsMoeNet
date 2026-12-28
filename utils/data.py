"""Dataset adapters and output coordinates. Model construction is dataset-independent."""
from .paths import DATA_ROOT
import torch
from torchvision.ops import box_convert, nms

from .decode import correct_boxes


def dataset_for(tag, split):
    root = DATA_ROOT / tag
    if tag == "IRDST-H":
        from .dataloader_for_IRDSTH import seqDataset, dataset_collate
        images, shape = root, [512, 512]
    elif tag == "IRSTD-UAV":
        from .dataloader_for_IRSTD_UAV import seqDataset, dataset_collate
        images, shape = root / "images", [512, 640]
    else:
        raise ValueError(f"Unknown dataset {tag}")
    ds = seqDataset(str(root / (split + ".txt")), shape, 4, "val",
                    motion_diff_root=str(root.parent / ("motion_difference_map_" + tag)),
                    images_root=str(images))
    if split == "train" and tag == "IRSTD-UAV":
        ds.train_paths = set(ds.img_idx)
    return ds, dataset_collate


def detections(proposals, scores, images, shape, confidence=.001):
    """Return standard COCO detections. NMS has already been applied."""
    results = []
    for row, score, image in zip(proposals, scores, images, strict=True):
        keep = (row[:, 4] > 0) & (score >= confidence)
        if not keep.any():
            continue
        xywh = row[keep, :4] / row.new_tensor([shape[1], shape[0], shape[1], shape[0]])
        boxes = correct_boxes(xywh, shape, (image["height"], image["width"]))
        boxes[:, :2] -= boxes[:, 2:] / 2
        for box, val in zip(boxes.tolist(), score[keep].tolist()):
            results.append(dict(image_id=image["id"], category_id=0, bbox=box, score=val))
    return results


def suppress(boxes, scores):
    """Use the same 0.001 cutoff and 0.65 NMS for all branches."""
    p = torch.cat([boxes, scores[..., None]], -1).cpu()
    keep = torch.zeros_like(p[..., 4])
    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite boxes or scores")
    for i, row in enumerate(p):
        valid = torch.where(row[:, 4] >= .001)[0]
        idx = valid[nms(box_convert(row[valid, :4], "cxcywh", "xyxy"), row[valid, 4], .65)]
        keep[i, idx] = row[idx, 4]
    return p, keep
