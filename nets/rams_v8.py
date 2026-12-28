"""RAMS v8: independent motion search and proposal-conditioned localisation."""
import torch
from torch import nn

from .rams_v7 import v7_from_state


from .motion import MotionSearch, peaks, motion_input, decode_dense


class RAMSv8(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.reference = reference.eval().requires_grad_(False)
        self.search = MotionSearch()
        self.register_buffer("trained_epoch", torch.tensor(0))
        self.register_buffer("refine_weight", torch.tensor(.5))

    def train(self, mode=True):
        super().train(mode)
        self.reference.eval()
        return self

    def forward(self, images, motion):
        return self.search(images, motion)


def load_v8(path, *, init=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    prefix = "reference."
    ref = state if init else {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    if "trained_epoch" not in ref or "base.policy" not in ref:
        raise ValueError("Expected a trained v7 initialiser or a complete v8 checkpoint")
    model = RAMSv8(v7_from_state(ref))
    if not init:
        model.load_state_dict(state)
        if int(model.trained_epoch) < 1:
            raise ValueError("Untrained v8 checkpoint")
    return model
