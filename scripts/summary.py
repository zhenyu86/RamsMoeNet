#!/usr/bin/env python3
"""Report RAMS-Net parameter count and estimated MACs for the unified inference path."""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nets.rams import UnifiedRAMS


class Predictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = UnifiedRAMS()

    def forward(self, x, motion):
        return self.net.predict(x, motion)



def parse_args():
    p = argparse.ArgumentParser(description="RAMS-Net complexity summary")
    p.add_argument("--input_shape", type=int, nargs=2, default=[512, 512], metavar=("H", "W"))
    return p.parse_args()


def main():
    args = parse_args()
    model = Predictor().eval()
    h, w = args.input_shape
    images = torch.randn(1, 3, 4, h, w)
    motion = torch.randn(1, 3, 4, h, w)
    params = sum(p.numel() for p in model.parameters())
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(images, motion), verbose=False)
    except ImportError:
        macs = None
    with torch.no_grad():
        model(images, motion)
    print(f"input: {h}x{w}")
    print(f"params: {params / 1e6:.3f} M")
    print(f"THOP estimated MACs: {macs / 1e9:.2f} G" if macs is not None else "THOP estimated MACs: unavailable (pip install thop)")
    print("Heatmap stride 4, up to 24 proposals before NMS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
