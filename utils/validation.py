"""Single-class COCO validation using the predictions already computed for loss."""
import contextlib
import io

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
