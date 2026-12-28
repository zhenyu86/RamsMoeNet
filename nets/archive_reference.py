"""Shared detector and trajectory layers, plus historical checkpoint compatibility."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou, box_convert, nms

from .darknet import BaseConv, CSPDarknet, CSPLayer
from .motion import align_history
from utils.decode import decode


@torch.no_grad()
def temporal_evidence(frames):
    # FFT on non-power-of-two image sizes requires float32 under CUDA AMP.
    with torch.autocast(device_type=frames.device.type, enabled=False):
        gray = frames.float().mean(1)
        past = align_history(gray)
        now = gray[:, -1:]
        contrast = now - F.avg_pool2d(now, 9, 1, 4, count_include_pad=False)
        energy = F.avg_pool2d(contrast.square(), 11, 1, 5, count_include_pad=False)
        local = contrast * torch.rsqrt(energy + .0025)
        # A 3x3 interval tolerates one pixel of residual registration error.
        upper = F.max_pool2d(past, 3, 1, 1)
        lower = -F.max_pool2d(-past, 3, 1, 1)
        change = (now - upper).relu() - (lower - now).relu()
        return torch.cat([local.clamp(-5, 5), (now - past).clamp(-1, 1),
                          change.clamp(-1, 1), past.std(1, keepdim=True, unbiased=False)], 1)


class TemporalVerifier(nn.Module):
    """Correct confidence at both scales while keeping the box path separate."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.PixelUnshuffle(4), BaseConv(128, 48, 1, 1),
                                     BaseConv(48, 48, 3, 1), BaseConv(48, 32, 3, 1))
        self.project = nn.ModuleList([BaseConv(128, 24, 1, 1) for _ in range(2)])
        self.score = nn.ModuleList([
            nn.Sequential(BaseConv(56, 32, 3, 1), nn.Conv2d(32, 1, 1))
            for _ in range(2)])
        self.reset_output()

    def reset_output(self):
        for layer in self.score:
            nn.init.zeros_(layer[-1].weight)
            nn.init.zeros_(layer[-1].bias)

    def forward(self, frames, features):
        encoded = self.encoder(temporal_evidence(frames))
        corrections = []
        for i, feat in enumerate(features):
            temporal = F.avg_pool2d(encoded, 2) if i else encoded
            # Keep the verifier's auxiliary gradient out of the localisation path.
            inputs = torch.cat([self.project[i](feat.detach()), temporal], 1)
            corrections.append(self.score[i](inputs))
        return corrections


class FeatureExtractor(nn.Module):
    """CSPDarknet + PAFPN producing stride 4 and stride 8."""

    def __init__(self, depth=0.33, width=0.50):
        super().__init__()
        self.backbone = CSPDarknet(depth, width, in_channels=3, enable_motion_branch=False)
        c2 = int(64 * width) * 2
        c3 = int(64 * width) * 4
        c4 = int(64 * width) * 8
        c5 = int(64 * width) * 16
        self.lateral2 = BaseConv(c2, c3, 1, 1)
        self.lateral5 = BaseConv(c5, c4, 1, 1)
        self.c3_p4 = CSPLayer(c4 * 2, c4, round(3 * depth), False)
        self.reduce4 = BaseConv(c4, c3, 1, 1)
        self.c3_p3 = CSPLayer(c3 * 2, c3, round(3 * depth), False)
        self.p4_cat = CSPLayer(c3 * 2, c3, round(3 * depth), False)

    def _features(self, x):
        out = self.backbone(x)
        return out["dark2"], out["dark3"], out["dark4"], out["dark5"]

    def forward(self, rgb):
        f2, f3, f4, f5 = self._features(rgb)
        p5 = self.lateral5(f5)
        p4 = self.c3_p4(torch.cat([F.interpolate(p5, size=f4.shape[-2:], mode="nearest"), f4], 1))
        p3 = self.c3_p3(torch.cat([F.interpolate(self.reduce4(p4), size=f3.shape[-2:], mode="nearest"), f3], 1))
        # Build a real stride-4 feature from dark2 instead of only upsampling
        # the stride-8 feature.  This is important for 5-9 px infrared targets.
        p4 = self.p4_cat(torch.cat([
            F.interpolate(p3, size=f2.shape[-2:], mode="nearest"),
            self.lateral2(f2),
        ], 1))
        p8 = p3
        return p4, p8


class DetectionHead(nn.Module):
    def __init__(self, in_channels, num_classes, width=1.0):
        super().__init__()
        self.stems = nn.ModuleList([BaseConv(ch, int(128 * width), 1, 1) for ch in in_channels])
        self.cls = nn.ModuleList()
        self.reg = nn.ModuleList()
        self.obj = nn.ModuleList()
        for _ in in_channels:
            ch = int(128 * width)
            self.cls.append(nn.Sequential(BaseConv(ch, ch, 3, 1), BaseConv(ch, ch, 3, 1), nn.Conv2d(ch, num_classes, 1)))
            self.reg.append(nn.Sequential(BaseConv(ch, ch, 3, 1), BaseConv(ch, ch, 3, 1), nn.Conv2d(ch, 4, 1)))
            self.obj.append(nn.Sequential(BaseConv(ch, ch, 3, 1), nn.Conv2d(ch, 1, 1)))
            # YOLOX prior: only ~1% of anchors are foreground at initialisation.
            # Without this bias the objectness BCE dominates the first epochs.
            # NOTE: train.py calls weights_init(model) after construction, so
            # these values are re-applied there as well.
            nn.init.constant_(self.obj[-1][-1].bias, -4.595)
            nn.init.constant_(self.cls[-1][-1].bias, -4.0)

    def forward(self, feats):
        out = []
        for i, x in enumerate(feats):
            x = self.stems[i](x)
            out.append(torch.cat([self.reg[i](x), self.obj[i](x), self.cls[i](x)], 1))
        return out


class FrozenProposals(nn.Module):
    def __init__(self, verified):
        super().__init__()
        self.extractor = FeatureExtractor()
        self.detail = nn.Sequential(nn.PixelUnshuffle(4), BaseConv(48, 64, 3, 1),
                                    BaseConv(64, 64, 3, 1))
        self.fine = BaseConv(192, 128, 1, 1)
        self.coarse = BaseConv(64, 128, 3, 2)
        self.phase = nn.Conv2d(128, 16, 1)
        self.head = DetectionHead([128, 128], 1)
        points = torch.arange(16)
        self.register_buffer("centres", (torch.stack([points % 4, points // 4]) + .5) / 4)

        self.verifier = TemporalVerifier() if verified else None

    def forward(self, inputs, motion_diffs):
        rgb, prev = inputs[:, :, -1], inputs[:, :, -2]
        p4, p8 = self.extractor(rgb)
        gray = rgb.mean(1, keepdim=True)
        contrast = gray - F.avg_pool2d(gray, 9, 1, 4, count_include_pad=False)
        delta = gray - prev.mean(1, keepdim=True)
        prior = (motion_diffs[:, :, -1].mean(1, keepdim=True)
                 if motion_diffs is not None else torch.zeros_like(gray))
        detail = self.detail(torch.cat([contrast, delta, prior], 1))
        fine = self.fine(torch.cat([p4, detail], 1))
        logits = self.phase(fine)
        offset = torch.einsum("bkhw,dk->bdhw", logits.softmax(1), self.centres)
        features = [fine, p8 + self.coarse(detail)]
        small, large = self.head(features)
        # The regression tower can correct the expectation across cell boundaries.
        small = torch.cat([small[:, :2] + offset, small[:, 2:]], 1)
        large = torch.cat([large[:, :2] + .5, large[:, 2:]], 1)
        outputs = [small, large]
        if self.verifier is None:
            return outputs
        corrections = self.verifier(inputs, features)
        return [torch.cat([o[:, :4], o[:, 4:5] + 5 * torch.tanh(c / 5), o[:, 5:]], 1)
                for o, c in zip(outputs, corrections)]


LAGS = (1, 2, 4, 8, 16)
SIDE = 15


def corners(boxes):
    return box_convert(boxes, "cxcywh", "xyxy")


def translation(gray):
    """Estimate translation from the previous frame into the current one."""
    x = F.avg_pool2d(gray[:, -2:].float(), 2)
    h, w = x.shape[-2:]
    x = (x - F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)).clamp(-.4, .4)
    win = torch.hann_window(h, device=x.device)[:, None] * torch.hann_window(w, device=x.device)
    z = torch.fft.rfft2(x * win)
    phase = z[:, 1] * z[:, 0].conj()
    corr = torch.fft.irfft2(phase / phase.abs().clamp_min(1e-5), s=(h, w))
    peak, i = corr.flatten(1).max(1)
    delta = torch.stack([(i % w + w//2) % w - w//2, (i//w + h//2) % h - h//2], 1)
    reliable = (peak > .035) & (delta.abs().amax(1) <= 24)
    return 2 * delta.float() * reliable[:, None]


def candidates(outputs, shape, flip=False):
    """Keep high scoring anchors, in input pixels, before merging views."""
    h, w = shape
    flat = decode(outputs, shape)
    score = flat[..., 4].sigmoid() * flat[..., 5].sigmoid()
    values, idx = score.topk(min(256, score.size(1)), dim=1)
    boxes = flat[..., :4].gather(1, idx[..., None].expand(-1, -1, 4))
    if flip:
        boxes[..., 0] = 1 - boxes[..., 0]
    return boxes * boxes.new_tensor([w, h, w, h]), values


def sample_patches(gray, motion, proposals):
    """Fixed field of view keeps point spread and nearby clutter visible."""
    b, _, h, w = gray.shape
    now = gray[:, -1:]
    residual = now - F.avg_pool2d(now, 9, 1, 4, count_include_pad=False)
    change = now - gray[:, :-1].mean(1, keepdim=True)
    prior = motion[:, :1, -1]
    prior = prior - F.avg_pool2d(prior, 9, 1, 4, count_include_pad=False)
    image = torch.cat([residual, change, prior], 1)
    axis = torch.linspace(-10, 10, SIDE, device=gray.device)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    grid = proposals[:, :, None, None, :2] + torch.stack([x, y], -1)
    grid = grid * grid.new_tensor([2/w, 2/h]) - 1
    sampled = F.grid_sample(image, grid.flatten(1, 2), align_corners=False, padding_mode="border")
    sampled = sampled.view(b, 3, proposals.size(1), SIDE, SIDE).transpose(1, 2)
    return torch.asinh(sampled * 10).clamp(-5, 5)


class TrajectoryHead(nn.Module):
    """Link each proposal to optional neighbours at five time scales."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(96, 32))
        self.embed = nn.Sequential(nn.Linear(32 + 6, 48), nn.LayerNorm(48), nn.SiLU())
        self.edge = nn.Sequential(nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, 13))
        # Make epoch-zero association fully deterministic before training.
        nn.init.zeros_(self.edge[-1].weight[0])
        nn.init.zeros_(self.edge[-1].bias[0:1])
        self.time = nn.GRU(12 + 1, 32, batch_first=True)
        self.context = nn.MultiheadAttention(48, 4, dropout=.1, batch_first=True)
        self.out = nn.Sequential(nn.Linear(48 + 48 + 32 + 2, 64), nn.SiLU(),
                                 nn.Dropout(.15), nn.Linear(64, 1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer("lags", torch.tensor(LAGS, dtype=torch.float32))

    def encode(self, p, crops, past, drift, available, appearance):
        # past [B,T,K,8]. Never feed absolute image coordinates or sequence IDs
        # to the trainable layers. The centre is used only for relative motion.
        b, k, _ = p.shape
        raw = p[..., 4]
        valid = raw > 0
        scale = p[..., 2:4].clamp_min(1)
        visual = self.patch(crops.flatten(0, 1)).reshape(b, k, -1)
        feat = self.embed(torch.cat([visual, (scale / 6).log(), p[..., 4:]], -1))
        mask = ~valid.clone()
        mask[:, 0] = False  # finite attention even on an empty frame
        scene = self.context(feat, feat, feat, key_padding_mask=mask, need_weights=False)[0]

        # Treat candidates moving with the background differently from those
        # persisting along an independent trajectory.
        dxy = p[:, :, None, None, :2] - past[:, None, :, :, :2]
        lag = self.lags[None, None, :, None]
        motion = dxy - drift[:, None, :, None, :]
        distance = motion.norm(dim=-1) / (4 + 3 * lag)
        shape = (scale[:, :, None, None] / past[:, None, :, :, 2:4].clamp_min(1)).log()
        old = past[:, None, :, :, 4].expand_as(distance)
        support = past[:, None, :, :, 5].expand_as(distance)
        edge = torch.cat([appearance, motion / (6 * lag[..., None]), shape,
                          torch.stack([distance, dxy.norm(dim=-1) / (6 * lag), old, support], -1)], -1)
        e = self.edge(edge.clamp(-5, 5))
        affinity = e[..., 0] - distance + (old + .0001).log() + appearance[..., 0]
        affinity = affinity.masked_fill((old <= 0) | ~available[:, None, :, None], -1e4)
        # Extra null edge permits occlusion and missing frames.
        prob = F.pad(affinity, (0, 1), value=-1.).softmax(-1)[..., :-1]
        links = (prob[..., None] * e[..., 1:]).sum(-2)
        track = torch.cat([links, prob.sum(-1, keepdim=True)], -1)
        _, memory = self.time(track.flip(2).flatten(0, 1))
        memory = memory[0].view(b, k, -1)

        # Soft competition only from spatially distinct proposals. Multiple
        # targets remain valid. Do not force one detection per frame.
        sep = (p[:, :, None, :2] - p[:, None, :, :2]).norm(dim=-1)
        rivals = (sep > scale.mean(-1, keepdim=True)).float()
        crowd = (rivals * raw[:, None].square()).sum(-1).log1p()
        consistency = (prob * old).sum(-1).sum(-1) / available.sum(-1, keepdim=True).clamp_min(1)
        joint = torch.cat([feat, scene, memory, crowd[..., None], consistency[..., None]], -1)
        return joint, crowd, consistency


def native_proposals(raw, mirror, shape, limit=32):
    """The second view can neither suppress nor replace an original detection."""
    h, w = shape
    pred = decode(raw, shape)
    boxes = pred[..., :4] * pred.new_tensor([w, h, w, h])
    scores = pred[..., 4].sigmoid() * pred[..., 5].sigmoid()
    result = []
    for b, s, mb, ms in zip(boxes, scores, *mirror):
        keep = s >= .00005
        b, s = b[keep], s[keep]
        idx = nms(corners(b), s, .65)
        b, s = b[idx], s[idx]
        count = int((s >= .001).sum())
        # Preserve every native box above the evaluation cutoff, even in
        # frames with more detections than the normal candidate budget.
        width = max(limit, count)
        b, s = b[:width], s[:width]
        overlap = box_iou(corners(b), corners(mb))
        support = (overlap * ms).amax(1)
        agree = overlap.amax(1)
        # Absolute disagreement is useful when the flipped view is unstable.
        meta = torch.stack([s, support, agree, (s - support).abs()], -1)
        result.append(torch.cat([b, meta], 1))
    width = max([limit] + [len(row) for row in result])
    return torch.stack([F.pad(row, (0, 0, 0, width - len(row))) for row in result])


class QualityHead(TrajectoryHead):
    """Keep localisation independent of the GRU and cross-frame ranking loss."""

    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(3, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 16, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.refine = nn.Sequential(nn.Linear(258, 64), nn.SiLU(), nn.Linear(64, 4))
        self.quality = nn.Sequential(nn.Linear(258, 48), nn.SiLU(), nn.Linear(48, 2))
        for branch in (self.refine, self.quality):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)
        # Learn the strength of competition instead of applying a fixed
        # penalty to every frame, including frames containing several targets.
        self.competition = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.competition.weight)

    def local_predictions(self, p, crops):
        loc = self.local(crops.flatten(0, 1)).view(*p.shape[:2], -1)
        wh = p[..., 2:4].clamp_min(1.)
        loc = torch.cat([loc, (wh / 6.).log()], -1)
        quality = self.quality(loc)
        delta = self.refine(loc).tanh()
        # Bound movement in network pixels and avoid unbounded width growth.
        xy = p[..., :2] + delta[..., :2] * (wh * .2).clamp(max=1.5)
        size = p[..., 2:4] * (delta[..., 2:] * .2).exp()
        corrected = torch.cat([xy, size], -1)
        return corrected, quality

    def forward(self, p, crops, past, drift, available, appearance):
        joint, crowd, consistency = self.encode(p, crops, past, drift, available, appearance)
        residual = self.out(joint).squeeze(-1)
        corrected, quality = self.local_predictions(p, crops)
        competition = self.competition(torch.stack([crowd, consistency], -1)).squeeze(-1)
        base = torch.logit(p[..., 4].clamp(.000001, .999999))
        # Only direct IoU supervision updates the local quality and box heads.
        local_score = (.35 * quality[..., 0] + .15 * quality[..., 1]).detach()
        update = residual + competition + local_score
        logits = base + 4 * torch.tanh(update / 4)
        return logits.masked_fill(p[..., 4] <= 0, -30), corrected, quality


class FrozenReference(nn.Module):
    def __init__(self, detector, limit=32):
        super().__init__()
        self.detector = detector.eval().requires_grad_(False)
        self.ranker = QualityHead()
        self.register_buffer("limit", torch.tensor(limit))
        # 0 = original, 1 = score only, 2 = score and refine.
        self.register_buffer("policy", torch.tensor(0))

    def train(self, mode=True):
        super().train(mode)
        self.detector.eval()
        return self

    def forward(self, *features):
        return self.ranker(*features)

    def prior_scores(self, p, x, past, drift, available, appearance):
        if not int(self.policy):
            return p[..., 4]
        return self(p[..., :8], x[:, :, :3], past[..., :8], drift, available, appearance)[0].sigmoid()
