"""Joint appearance, aligned motion search and temporal candidate verification."""
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .darknet import BaseConv, CSPLayer, Focus
from .motion import MotionSearch, block, motion_input, peaks


class Encoder(nn.Module):
    """Four early YOLOX-S stages, retaining the high-resolution spatial features."""
    def __init__(self):
        super().__init__()
        self.stem = Focus(3, 32, ksize=3)
        self.dark2 = nn.Sequential(BaseConv(32, 64, 3, 2), CSPLayer(64, 64, n=1))
        self.dark3 = nn.Sequential(BaseConv(64, 128, 3, 2), CSPLayer(128, 128, n=3))
        self.dark4 = nn.Sequential(BaseConv(128, 256, 3, 2), CSPLayer(256, 256, n=3))

    def forward(self, image):
        c2 = self.dark2(self.stem(image))
        c3 = self.dark3(c2)
        return c2, c3, self.dark4(c3)


class UnifiedRAMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.lateral = nn.ModuleList([block(c, 48, 1) for c in (64, 128, 256)])
        self.top = block(48, 48)
        self.search = MotionSearch()
        self.project = block(80, 48, 1)
        # Per-pixel channel gates depend only on the observed clip.
        self.gate = nn.Sequential(block(96, 32, 1), nn.Conv2d(32, 48, 1), nn.Sigmoid())
        self.fuse = nn.Sequential(block(96, 64), block(64, 48))
        self.dense = nn.Conv2d(48, 5, 1)
        # Start with near-centred boxes even on very high-contrast residuals.
        for head in (self.dense, self.search.decoder[-1]):
            nn.init.normal_(head.weight, std=.01)
        nn.init.constant_(self.dense.bias[0], -4.)
        nn.init.zeros_(self.dense.bias[1:])
        # Shared encoder for three ordered residual patches around each candidate.
        self.history = nn.Sequential(block(1, 12), block(12, 16, stride=2),
                                     nn.AdaptiveAvgPool2d(2), nn.Flatten())
        self.verify = nn.Sequential(nn.Linear(3 * 64 + 48, 64), nn.SiLU(), nn.Linear(64, 1))

    def initialise(self):
        path = Path(__file__).resolve().parents[1] / "model_data/pretrained/yolox_s/pre_trained_backbone.pth"
        weights = torch.load(path, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict({k: weights["backbone.backbone." + k]
                                      for k in self.encoder.state_dict()}, strict=True)

    def identity(self):
        """Record structure and exact initial tensors independently of the dataset."""
        arch = sha256(repr(self).encode())
        tensors = sha256()
        for name, t in self.state_dict().items():
            arch.update(f"{name} {t.dtype} {tuple(t.shape)}".encode())
            tensors.update(t.detach().cpu().contiguous().numpy().tobytes())
        return dict(architecture=arch.hexdigest(), initial_weights=tensors.hexdigest(),
                    parameters=sum(t.numel() for t in self.parameters()))

    def forward(self, images, motion):
        if images.ndim != 5 or images.shape[1:3] != (3, 4) or motion.shape != images.shape:
            raise ValueError("Expected matching image and motion clips [B,3,4,H,W]")
        signal = motion_input(images, motion)
        features = self.search.encode(signal)
        motion_raw = self.search.decoder(features)
        temporal = self.project(features)
        levels = self.encoder(images[:, :, -1])
        c2, c3, c4 = [layer(x) for layer, x in zip(self.lateral, levels, strict=True)]
        c3 = self.top(c3 + F.interpolate(c4, size=c3.shape[-2:], mode="nearest"))
        spatial = c2 + F.interpolate(c3, size=c2.shape[-2:], mode="nearest")
        gate = self.gate(torch.cat((spatial, temporal), 1))
        joint = self.fuse(torch.cat((spatial * (1 - gate), temporal * gate), 1))
        return self.dense(joint), motion_raw, signal, joint

    def refine(self, signal, joint, boxes):
        refined, logits = self.search.refine(signal, boxes)
        b, _, h, w = signal.shape
        # Sample the same region at all three lags after background registration.
        scale = boxes.new_tensor([2 / w, 2 / h])
        centres = boxes[..., :2] * scale - 1
        visual = F.grid_sample(joint, centres[:, :, None], align_corners=False)
        axis = torch.linspace(-1, 1, 11, device=boxes.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        extent = boxes[..., 2:].clamp(6, 20) * scale
        grid = centres[:, :, None, None] + torch.stack((x, y), -1) * extent[:, :, None, None]
        patches = F.grid_sample(signal[:, 1:4], grid.flatten(1, 2), align_corners=False)
        patches = patches.reshape(b, 3, -1, 11, 11).transpose(1, 2)
        track = self.history(patches.reshape(-1, 1, 11, 11)).view(b, boxes.size(1), -1)
        evidence = torch.cat((visual.squeeze(-1).transpose(1, 2), track), -1)
        presence = logits[..., :1] + self.verify(evidence)
        return refined, torch.cat((presence, logits[..., 1:]), -1)

    def predict(self, images, motion):
        raw, auxiliary, signal, joint = self(images, motion)
        # Recover motion-only peaks while sharing the verifier and box regressor.
        main, heat = peaks(raw, 16)
        extra, support = peaks(auxiliary, 8)
        boxes = torch.cat((main, extra), 1)
        refined, logits = self.refine(signal, joint, boxes)
        present, before, after = logits.sigmoid().unbind(-1)
        alpha = torch.sigmoid(10 * (after - before) + .25) * present
        corrected = torch.lerp(boxes, refined, alpha[..., None])
        quality = torch.lerp(before, after, alpha)
        scores = torch.cat((heat, support), 1).square() * present * quality
        return corrected, scores
