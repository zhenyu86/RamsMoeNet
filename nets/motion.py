"""Aligned four-frame motion features and subpixel search shared by RAMS models."""
import torch
from torch import nn
from torch.nn import functional as F

@torch.no_grad()
def align_history(gray):
    """Register historical frames to the last frame. Input [B,T,H,W].

    Estimate translation by phase correlation on windowed high-pass images.
    Ignore the letterbox discontinuity by tapering the spatial derivatives.
    Reject ambiguous peaks and large shifts. Never wrap image content.
    """
    b, t, h, w = gray.shape
    small = F.avg_pool2d(gray, 2)
    sh, sw = small.shape[-2:]
    high = small - F.avg_pool2d(small, 5, 1, 2, count_include_pad=False)
    window = (torch.hann_window(sh, device=gray.device, periodic=False)[:, None] *
              torch.hann_window(sw, device=gray.device, periodic=False))
    spec = torch.fft.rfft2(high.clamp(-.5, .5) * window)
    phase = spec[:, -1:] * spec[:, :-1].conj()
    corr = torch.fft.irfft2(phase / phase.abs().clamp_min(1e-5), s=(sh, sw))
    peaks, idx = corr.flatten(2).max(-1)
    shift = torch.stack([idx % sw, idx // sw], -1)
    dims = shift.new_tensor([sw, sh])
    shift = (shift + dims // 2) % dims - dims // 2
    reliable = (peaks > .035) & (shift.abs().amax(-1) <= 20)
    shift = shift * reliable.unsqueeze(-1) * 2
    y, x = torch.meshgrid(torch.arange(h, device=gray.device),
                          torch.arange(w, device=gray.device), indexing="ij")
    xy = torch.stack([x, y], -1).float()
    grid = (xy - shift[..., None, None, :] + .5) * xy.new_tensor([2 / w, 2 / h]) - 1
    history = gray[:, :-1].reshape(-1, 1, h, w)
    registered = F.grid_sample(history, grid.flatten(0, 1), padding_mode="border",
                               align_corners=False, mode="nearest")
    return registered.reshape(b, t - 1, h, w)


def block(cin, cout, kernel=3, dilation=1, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, kernel, stride, kernel//2 * dilation,
                                   dilation=dilation, bias=False),
                         nn.GroupNorm(4, cout), nn.SiLU())


def residual_motion(now, past):
    """Remove residual translation and illumination changes in overlapping image regions."""
    # After coarse registration, fit temporal differences to the spatial
    # derivatives of the background. Small independent objects remain outliers.
    pad = F.pad(past, (1, 1, 1, 1), mode="replicate")
    gx = .5 * (pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2])
    gy = .5 * (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1])
    diff = now - past
    terms = torch.cat([gx*gx, gx*gy, gy*gy, gx*diff, gy*diff, diff], 1)
    a, b, c, u, v, dc = F.avg_pool2d(terms, 16, 16).chunk(6, 1)
    a, c = a + .0008, c + .0008
    det = (a*c - b*b).clamp_min(1e-7)
    dx, dy = (c*u - b*v) / det, (a*v - b*u) / det
    flow = torch.cat([dx.clamp(-1.5, 1.5), dy.clamp(-1.5, 1.5), dc], 1)
    dx, dy, dc = F.interpolate(flow, size=now.shape[-2:], mode="bilinear",
                               align_corners=False).chunk(3, 1)
    return diff - dc - gx*dx - gy*dy


@torch.no_grad()
def motion_input(images, motion):
    gray = images.float().mean(1)
    now = gray[:, -1:]
    past = align_history(gray)
    delta = residual_motion(now, past)
    high = now - F.avg_pool2d(now, 9, 1, 4, count_include_pad=False)
    prior = motion[:, 0, -1:].float()
    prior = prior - F.avg_pool2d(prior, 9, 1, 4, count_include_pad=False)
    # Local gain reveals faint changes without amplifying uniform regions.
    signal = torch.cat([high, delta, prior], 1)
    rms = F.avg_pool2d(signal.square(), 16, 16)
    floor = signal.new_tensor([.06, .025, .025, .025, .006])[None, :, None, None]
    gain = F.interpolate((rms + floor.square()).rsqrt(), size=now.shape[-2:],
                         mode="bilinear", align_corners=False)
    norm = (signal * gain).clamp(-6, 6)
    return torch.cat([norm, torch.asinh(high * 8), torch.asinh(delta.mean(1, True) * 16),
                      torch.asinh(prior * 64)], 1)


def decode_dense(raw):
    h, w = raw.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=raw.device), torch.arange(w, device=raw.device),
                          indexing="ij")
    grid = torch.stack([x, y], -1).float() + .5
    delta = raw[:, 1:].permute(0, 2, 3, 1)
    xy = (grid + delta[..., :2]) * 4
    wh = 8 * delta[..., 2:].clamp(-2, 2).exp()
    return torch.cat([xy, wh], -1)


def peaks(raw, count=12):
    """Find local maxima on the stride-four heatmap."""
    heat = raw[:, 0].sigmoid()
    maximum = F.max_pool2d(heat[:, None], 5, 1, 2)[:, 0]
    score = heat.masked_fill(heat < maximum, 0.).flatten(1)
    values, index = score.topk(min(count, score.shape[1]), dim=1)
    boxes = decode_dense(raw).flatten(1, 2)
    return boxes.gather(1, index[..., None].expand(-1, -1, 4)), values


class MotionSearch(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.PixelUnshuffle(2), block(32, 24), block(24, 40, stride=2))
        self.fine = nn.Sequential(block(40, 48), block(48, 48))
        self.context = nn.Sequential(block(48, 48, stride=2), block(48, 48, dilation=2),
                                     block(48, 32))
        self.decoder = nn.Sequential(block(80, 48), block(48, 32), nn.Conv2d(32, 5, 1))
        nn.init.constant_(self.decoder[-1].bias[0], -4.)
        nn.init.zeros_(self.decoder[-1].bias[1:])
        self.patch = nn.Sequential(block(8, 24), block(24, 24), block(24, 32, stride=2),
                                   block(32, 32), nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.loc = nn.Sequential(nn.Linear(514, 96), nn.SiLU(), nn.Linear(96, 4))
        self.quality = nn.Sequential(nn.Linear(514, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.loc[-1].weight)
        nn.init.zeros_(self.loc[-1].bias)

    def encode(self, signal):
        detail = self.fine(self.detail(signal))
        context = F.interpolate(self.context(detail), size=detail.shape[-2:],
                                mode="bilinear", align_corners=False)
        return torch.cat([detail, context], 1)

    def forward(self, images, motion):
        signal = motion_input(images, motion)
        return self.decoder(self.encode(signal)), signal

    def refine(self, signal, boxes):
        """Fractional ROI sampling and bounded updates in input pixel coordinates."""
        b, _, h, w = signal.shape
        wh = boxes[..., 2:].clamp_min(1)
        axis = torch.linspace(-1, 1, 17, device=boxes.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        extent = (wh * 1.15).clamp(8, 18)
        grid = boxes[:, :, None, None, :2] + torch.stack([x, y], -1) * extent[:, :, None, None]
        grid = grid * grid.new_tensor([2/w, 2/h]) - 1
        sampled = F.grid_sample(signal, grid.flatten(1, 2), padding_mode="border", align_corners=False)
        patch = sampled.reshape(b, 8, boxes.size(1), 17, 17).transpose(1, 2)
        feat = self.patch(patch.flatten(0, 1)).view(b, boxes.size(1), -1)
        features = torch.cat([feat, (wh / 8).log()], -1)
        delta = self.loc(features).tanh()
        xy = boxes[..., :2] + (wh * .35).clamp(max=3.) * delta[..., :2]
        size = wh * (.48 * delta[..., 2:]).exp()
        return torch.cat([xy, size], -1), self.quality(features)
