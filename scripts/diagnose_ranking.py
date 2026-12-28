"""Break down saved detections by sequence. Does not run model inference."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def report(gt_path, predictions_path):
    data = json.loads(Path(gt_path).read_text())
    targets, predictions = defaultdict(list), defaultdict(list)
    for a in data["annotations"]:
        targets[a["image_id"]].append(a["bbox"])
    for p in json.loads(Path(predictions_path).read_text()):
        predictions[p["image_id"]].append(p)
    if set(predictions) - set(targets):
        raise ValueError("Found prediction image ids outside annotated split")
    stats = defaultdict(list)
    for image in data["images"]:
        i = image["id"]
        if i not in targets:
            continue
        seq = Path(image["file_name"]).parent.name
        ordered = sorted(predictions[i], key=lambda p: -p["score"])
        best, any_hit, far = False, False, 0
        x, y, w, h = np.array(targets[i]).T
        for rank, pred in enumerate(ordered):
            a, b, u, v = pred["bbox"]
            ix = (np.minimum(x + w, a + u) - np.maximum(x, a)).clip(min=0)
            iy = (np.minimum(y + h, b + v) - np.maximum(y, b)).clip(min=0)
            hit = (ix * iy / (w * h + u * v - ix * iy)).max() >= .5
            if rank == 0:
                best = hit
            any_hit |= hit
            distance = np.hypot(a + u / 2 - x - w / 2, b + v / 2 - y - h / 2)
            far += int(distance.min() > 10 and pred["score"] > .5)
        stats[seq].append((best, any_hit, far))
    print("sequence,frames,top1_hit_pct,any_hit_pct,far_per_frame")
    for seq, rows in list(stats.items()) + [("all", sum(stats.values(), []))]:
        best, any_hit, far = np.mean(rows, axis=0)
        print(f"{seq},{len(rows)},{best * 100:.2f},{any_hit * 100:.2f},{far:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth")
    parser.add_argument("predictions")
    args = parser.parse_args()
    report(args.ground_truth, args.predictions)
