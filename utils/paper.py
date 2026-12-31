"""Read the verified paper archive directly from a fresh checkout."""
import hashlib
import json
from pathlib import Path

import torch


def verify_digest(path, expected):
    if not path.is_file() or path.resolve() != path:
        raise ValueError(f"缺少文件或路径含链接 {path}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA256 校验失败 {path}")


def load_paper(root, tag, model):
    reports = root / "docs/results"
    base = reports / tag / "RamsMoeNet"
    manifest = reports / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError("请先在训练机执行 python scripts/archive_paper.py 并同步 main")
    hashes = json.loads(manifest.read_text())["sha256"]
    weights = base / "weights/best.pth"
    report = base / "training.json"
    for path in (weights, report):
        verify_digest(path, hashes[path.relative_to(root).as_posix()])
    data = json.loads(report.read_text())
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if (state.get("method") != "moe" or state["dataset"] != tag
            or state["identity"] != data["model"] or state["epoch"] != data["summary"]["best_epoch"]):
        raise ValueError(f"{tag} 归档权重与论文报告不一致")
    model.load_state_dict(state["model"], strict=True)
    return state
