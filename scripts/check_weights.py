"""Validate the four distributed files on CPU without benchmark data."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from nets.mixture import MixtureRAMS
from scripts.sync_results import SPLITS
from utils.paper import verify_digest, load_paper


def check():
    torch.set_num_threads(2)
    for tag in SPLITS:
        torch.manual_seed(2023)
        model = MixtureRAMS()
        init = ROOT / "model_data" / (tag + ".pth")
        verify_digest(init, json.loads((ROOT / "model_data/sha256.json").read_text())[init.name])
        model.warm_start(init)
        report = json.loads((ROOT / "docs/results" / tag / "RamsMoeNet/training.json").read_text())
        identity = model.identity()
        for key in ("initial_weights", "expert_init"):
            if identity[key] != report["model"][key]:
                raise ValueError(f"{tag} 初始化不一致 {key}")
        state = load_paper(ROOT, tag, model)
        print(tag, "初始化校验通过，正式权重匹配第", state["epoch"], "轮")


if __name__ == "__main__":
    check()
