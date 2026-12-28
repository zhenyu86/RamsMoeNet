#!/usr/bin/env python3
"""Cheap integrity check for the two RAMS-Net dataset pairs."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.paths import DATA_ROOT as ROOT


def check_pairs(image_root, motion_root, image_ext, motion_patterns, max_missing=5):
    missing, total = [], 0
    for seq in sorted(os.listdir(image_root)):
        seq_dir = os.path.join(image_root, seq)
        motion_dir = os.path.join(motion_root, seq)
        if not os.path.isdir(seq_dir):
            continue
        for filename in sorted(os.listdir(seq_dir)):
            if not filename.endswith(image_ext):
                continue
            total += 1
            fid = int(os.path.splitext(filename)[0])
            found = any(os.path.exists(os.path.join(motion_dir, pattern.format(fid))) for pattern in motion_patterns)
            if not found:
                missing.append(f"{seq}/{filename}")
                if len(missing) >= max_missing:
                    return total, missing
    return total, missing


def main():
    h_total, h_missing = check_pairs(
        os.path.join(ROOT, "IRDST-H"),
        os.path.join(ROOT, "motion_difference_map_IRDST-H"),
        ".bmp",
        ["{0:04d}.bmp", "{0}.bmp"],
    )
    u_total, u_missing = check_pairs(
        os.path.join(ROOT, "IRSTD-UAV", "images"),
        os.path.join(ROOT, "motion_difference_map_IRSTD-UAV"),
        ".png",
        ["{0:08d}.png", "{0:04d}.png", "{0}.png"],
    )
    print(f"IRDST-H: {h_total} images, missing motion maps: {len(h_missing)} {h_missing}")
    print(f"IRSTD-UAV: {u_total} images, missing motion maps: {len(u_missing)} {u_missing}")
    return 1 if h_missing or u_missing else 0


if __name__ == "__main__":
    sys.exit(main())
