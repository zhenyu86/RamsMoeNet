"""One experiment per directory, with atomic replacement of checkpoints."""
import json
import os
from pathlib import Path
import sys
import tempfile

import torch


def prepare_run(args, dataset):
    root = Path(args.save_dir)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "weights").exists() or (root / "logs").exists():
        raise FileExistsError(f"Existing experiment at {root}. Choose a new --save_dir.")
    args.save_dir = str(root)
    with (root / "config.json").open("x", encoding="utf-8") as f:
        json.dump(dict(dataset=dataset, version="moe", command=sys.argv, settings=vars(args)),
                  f, indent=2, ensure_ascii=False)
        f.write("\n")
    (root / "weights").mkdir()
    (root / "logs").mkdir()
    print(f"Experiment: {root.resolve()}\nBest weights: {root / 'weights/best.pth'}", flush=True)
    return str(root / "logs")


def atomic_save(dest, write):
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        write(tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def save_epoch(root, state, epoch, improved):
    root = Path(root)
    summary = root / "summary.json"
    info = json.loads(summary.read_text()) if summary.exists() else {}
    if improved:
        best = root / "weights/best.pth"
        atomic_save(best, lambda path: torch.save(state, path))
        row = (root / "logs/val_ap.csv").read_text().splitlines()[-1].split(",")
        info.update(best_epoch=epoch, selection="validation AP50, ties by AP75, macro AP50 and AP",
                    best_ap50=float(row[1]), best_ap75=float(row[2]), best_ap=float(row[3]),
                    best_macro_ap50=float(row[4]), best_score=float(row[5]),
                    pre_moe_ap50=state["anchor_ap50"])
        print(f"Best epoch {epoch} -> {best}", flush=True)
    info["epochs"] = epoch
    atomic_save(summary, lambda path: path.write_text(json.dumps(info, indent=2) + "\n"))
