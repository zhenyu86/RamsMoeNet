"""Resolve and load the frozen OpenAI CLIP text tower.

The official ``clip.load("ViT-B/32")`` downloads to ``~/.cache/clip`` and ignores
``MPR_CLIP_WEIGHTS``. This helper prefers an explicit local checkpoint so the
experiments stay reproducible and work on machines with a read-only HOME.
"""
import os

import clip


def resolve_clip_checkpoint():
    """Return a local ViT-B/32 checkpoint path, or None to use CLIP's default."""
    candidates = []
    env_path = os.environ.get("MPR_CLIP_WEIGHTS", "")
    if env_path:
        candidates.append(env_path)

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates.extend([
        os.path.join(here, "model_data", "pretrained", "clip", "ViT-B-32.pt"),
        os.path.join(here, "model_data", "ViT-B-32.pt"),
    ])

    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


def load_clip_text_tower(device=None):
    """Load the CLIP model, preferring the local checkpoint when present."""
    checkpoint = resolve_clip_checkpoint()
    name = checkpoint if checkpoint is not None else "ViT-B/32"
    kwargs = {}
    if device is not None:
        kwargs["device"] = device
    model = clip.load(name, **kwargs)[0]
    return model
