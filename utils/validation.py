"""Single-class COCO validation using the predictions already computed for loss."""
import contextlib
import io
from collections import defaultdict
from pathlib import Path

import numpy as np

from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


class ValidationAP:
    def __init__(self, dataset):
        self.shape = (dataset.input_h, dataset.input_w)
        self.images, annotations = [], []
        for i, (path, boxes) in enumerate(zip(dataset.img_idx, dataset.anno_idx)):
            with Image.open(path) as image:
                w, h = image.size
            self.images.append(dict(id=i, width=w, height=h))
            for x1, y1, x2, y2, _ in boxes.tolist():
                bw, bh = x2 - x1, y2 - y1
                annotations.append(dict(id=len(annotations) + 1, image_id=i, category_id=0,
                                        bbox=[x1, y1, bw, bh], area=bw * bh, iscrowd=0))
        self.gt = COCO()
        self.gt.dataset = dict(info={}, images=self.images, annotations=annotations,
                               categories=[dict(id=0, name="target")])
        self.gt.createIndex()
        self.best = (-1., -1.)
        self.reset()

    def reset(self):
        self.cursor = 0
        self.detections = []

    def compute(self):
        if self.cursor != len(self.images):
            raise RuntimeError(f"Validation covered {self.cursor}/{len(self.images)} images")
        if not self.detections:
            return 0., 0., 0.
        with contextlib.redirect_stdout(io.StringIO()):
            evaluation = COCOeval(self.gt, self.gt.loadRes(self.detections), "bbox")
            evaluation.evaluate()
            evaluation.accumulate()
            evaluation.summarize()
        return tuple(evaluation.stats[:3])


class VideoValidation:
    def __init__(self, dataset, root):
        self.ev = ValidationAP(dataset)
        self.root = Path(root)
        self.groups = defaultdict(list)
        for idx, path in enumerate(dataset.img_idx):
            self.groups[str(Path(path).parent)].append(idx)
        self.best = None
        self.csv = self.root / "logs/val_ap.csv"
        self.csv.write_text("epoch,AP50,AP75,AP,macro_AP50,selection_score\n")
        self.per_video = self.root / "logs/val_videos.csv"
        self.per_video.write_text("epoch,sequence,frames,AP50\n")

    def by_video(self, results):
        if not results:
            return {name: 0. for name in self.groups}
        scores = {}
        with contextlib.redirect_stdout(io.StringIO()):
            dt = self.ev.gt.loadRes(results)
            for name, ids in self.groups.items():
                ev = COCOeval(self.ev.gt, dt, "bbox")
                ev.params.imgIds = ids
                ev.params.iouThrs = np.array([.5])
                ev.params.areaRng = ev.params.areaRng[:1]
                ev.params.areaRngLbl = ["all"]
                ev.params.maxDets = [100]
                ev.evaluate()
                ev.accumulate()
                precision = ev.eval["precision"][0, :, 0, 0, 0]
                if np.any(precision >= 0):
                    scores[name] = float(precision[precision >= 0].mean())
        return scores
