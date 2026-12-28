"""Apply identical geometry and radiometry across causal frames."""
import cv2
import numpy as np


def augment_clip(images, boxes, motion, pad):
    # images: C,T,H,W, standardised RGB. boxes: cx,cy,w,h,cls.
    _, _, h, w = images.shape
    if np.random.rand() < .55:
        scale = np.random.uniform(.74, 1.)
        nh, nw = round(h * scale), round(w * scale)
        dy, dx = np.random.randint(h - nh + 1), np.random.randint(w - nw + 1)

        def shrink(clip, fill):
            out = np.empty_like(clip)
            out[...] = fill
            for i in range(clip.shape[1]):
                src = clip[:, i].transpose(1, 2, 0)
                resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LINEAR)
                out[:, i, dy:dy + nh, dx:dx + nw] = resized.transpose(2, 0, 1)
            return out

        mean = np.array([.485, .456, .406])
        std = np.array([.229, .224, .225])
        images = shrink(images, ((128 / 255 - mean) / std)[:, None, None, None])
        if motion is not None:
            motion = shrink(motion, pad)
        boxes[:, :4] *= [nw / w, nh / h, nw / w, nh / h]
        boxes[:, :2] += [dx, dy]

    if np.random.rand() < .6:
        # A shared gain avoids inventing inter-frame flicker.
        images *= np.random.uniform(.65, 1.25)
        images += np.random.uniform(-.3, .3)
    if motion is not None and np.random.rand() < .12:
        motion.fill(pad)
    return images, boxes, motion
