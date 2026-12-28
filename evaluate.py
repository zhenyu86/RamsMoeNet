"""Compute the shared COCO metrics from saved detections."""
import argparse
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate_results(weights, coco_json, out_dir):
    out = Path(out_dir)
    gt = COCO(str(coco_json))
    gt.dataset.setdefault("info", {})
    results = json.loads((out / "eval_results.json").read_text())
    if results:
        ev = COCOeval(gt, gt.loadRes(results), "bbox")
        ev.params.imgIds = sorted(set(gt.getImgIds()) & set(gt.imgToAnns))
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        ap, ap50, ap75 = ev.stats[:3]
        curve = ev.eval["precision"][0, :, 0, 0, -1]
        recall = float(ev.eval["recall"][0, 0, 0, -1])
        valid = curve[:int(recall * 100)]
        precision = float(np.mean(valid)) if len(valid) else 0.
        f1 = 2 * recall * precision / (recall + precision + 1e-12)
    else:
        curve = np.zeros(101)
        ap = ap50 = ap75 = precision = recall = f1 = 0.
    np.savetxt(out / "pr_curve_iou50.txt", curve, fmt="%.6f")
    metrics = (f"weights: {weights}\nmAP50: {ap50:.4f}\nPrecision: {precision:.4f}\n"
               f"Recall: {recall:.4f}\nF1: {f1:.4f}\nAP: {ap:.4f}\nAP75: {ap75:.4f}\n")
    (out / "metrics.txt").write_text(metrics)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map_mode", type=int, choices=(2,), default=2)
    for name in ("weights", "coco_json", "out_dir"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    evaluate_results(args.weights, args.coco_json, args.out_dir)
