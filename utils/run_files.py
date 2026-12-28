"""One experiment per directory, with atomic replacement of checkpoints."""
import json
import os
from pathlib import Path
import sys
import tempfile

import torch


def prepare_run(args, dataset):
    version = next(name for name in ("moe", "unified", "v8", "v7") if getattr(args, name, False))
    root = Path(args.save_dir or f"runs/{dataset}/{version}-01")
    if args.save_period < 0:
        raise ValueError("--save_period must be 0 (disabled) or a positive interval")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "weights").exists() or (root / "logs").exists():
        raise FileExistsError(f"Existing experiment at {root}. Choose a new --save_dir.")
    args.save_dir = str(root)
    with (root / "config.json").open("x", encoding="utf-8") as f:
        json.dump(dict(dataset=dataset, version=version, command=sys.argv, settings=vars(args)),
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


def save_epoch(root, state, epoch, improved, period=0, ap=False, val_loss=None):
    root = Path(root)
    weights = root / "weights"
    summary = root / "summary.json"
    info = json.loads(summary.read_text()) if summary.exists() else {}
    if improved:
        atomic_save(weights / "best.pth", lambda path: torch.save(state, path))
        info.update(best_epoch=epoch, selection="maximum validation AP50" if ap else "minimum validation loss")
        if ap:
            row = (root / "logs/val_ap.csv").read_text().splitlines()[-1].split(",")
            info.update(best_ap50=float(row[1]), best_ap75=float(row[2]), best_ap=float(row[3]))
            if state.get("method") == "moe":
                info.update(selection="0.90 global AP50 + 0.10 mean video AP50 (trained epochs only)",
                            best_macro_ap50=float(row[4]), best_score=float(row[5]),
                            pre_moe_ap50=state["anchor_ap50"])
            elif state.get("method") == "unified":
                info.update(selection="validation AP50, ties by AP75 then AP")
            elif "refine_weight" in state:
                info.update(selection="AP50 + 0.03 AP75 + 0.02 AP with v7 AP75 regression penalty",
                            best_macro_ap50=float(row[4]), best_score=float(row[5]),
                            refine_weight=float(state["refine_weight"]))
            elif "trained_epoch" in state:
                info.update(selection="0.75 global AP50 + 0.25 mean video AP50 (trained epochs only)",
                            best_macro_ap50=float(row[4]), best_score=float(row[5]))
        else:
            info.update(best_val_loss=val_loss)
        print(f"Best epoch {epoch} -> {weights / 'best.pth'}", flush=True)
    if epoch:
        atomic_save(weights / "last.pth", lambda path: torch.save(state, path))
        if period and epoch % period == 0:
            atomic_save(weights / f"epoch_{epoch:03d}.pth", lambda path: torch.save(state, path))
    info.update(epochs=epoch)
    atomic_save(summary, lambda path: path.write_text(json.dumps(info, indent=2) + "\n"))
