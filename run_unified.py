"""One architecture, optimiser, validation rule and decoder for both RAMS datasets."""
import argparse
from collections import Counter
from copy import copy, deepcopy
import json
import math
from pathlib import Path
from utils.paths import DATA_ROOT
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from evaluate import evaluate_results
from nets.rams import UnifiedRAMS
from nets.search_loss import unified_loss
from utils.benchmark import comparison, image_order, report_targets
from utils.data import dataset_for, detections, suppress
from utils.run_files import prepare_run, save_epoch
from utils.validation import ValidationAP


def parse():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("train", "val", "eval"))
    p.add_argument("dataset", choices=("IRDST-H", "IRSTD-UAV"))
    p.add_argument("--save_dir", required=True)
    p.add_argument("--match_config", help="Require the same initialisation and settings as this run")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--batch_size", type=int, default=6)
    p.add_argument("--num_workers", type=int, default=4 if torch.cuda.is_available() else 0)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=2023)
    p.set_defaults(unified=True, save_period=0)
    args = p.parse_args()
    if min(args.epochs, args.batch_size, args.lr) <= 0 or args.num_workers < 0:
        p.error("invalid training settings")
    return args


def loader_for(args, split, device):
    dataset, collate = dataset_for(args.dataset, split)
    inputs = copy(dataset)
    sampler = None
    if split == "train":
        inputs.aug = True
        groups = [Path(path).parent for path in inputs.img_idx]
        sizes = Counter(groups)
        sampler = WeightedRandomSampler([sizes[g] ** -.5 for g in groups], len(groups))
    else:
        inputs.anno_idx = [np.empty((0, 5), np.float32)] * len(inputs)
    loader = DataLoader(inputs, batch_size=args.batch_size, sampler=sampler, collate_fn=collate,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)
    return dataset, loader


@torch.inference_mode()
def predict(model, loader, images, device):
    model.eval()
    results = []
    cursor = 0
    shape = (loader.dataset.input_h, loader.dataset.input_w)
    for step, (x, _, _, _, _, motion) in enumerate(loader, 1):
        pred = model.predict(x.to(device, non_blocking=True), motion.to(device, non_blocking=True))
        results.extend(detections(*suppress(*pred), images[cursor:cursor + len(x)], shape))
        cursor += len(x)
        if step == 1 or step % 200 == 0 or step == len(loader):
            print(f"Predict {step}/{len(loader)}")
    if cursor != len(images):
        raise RuntimeError(f"Covered {cursor}/{len(images)} images")
    return results


@torch.no_grad()
def update_ema(ema, model, step):
    rate = max(.01, 1 / step)
    for dest, src in zip(ema.parameters(), model.parameters(), strict=True):
        dest.lerp_(src, rate)
    for dest, src in zip(ema.buffers(), model.buffers(), strict=True):
        if dest.is_floating_point():
            dest.lerp_(src, rate)
        else:
            dest.copy_(src)


def train(args, device):
    model = UnifiedRAMS()
    model.initialise()
    args.model = model.identity()
    print("UnifiedRAMS", args.model)
    if args.match_config:
        other = json.loads(Path(args.match_config).read_text())
        for key in ("model", "seed", "lr", "batch_size", "epochs", "num_workers"):
            if other["settings"][key] != getattr(args, key):
                raise ValueError(f"Paired run differs in {key}")
        print("Matched architecture, initial tensors and training settings", args.match_config)
    logs = Path(prepare_run(args, args.dataset))
    csv = logs / "val_ap.csv"
    csv.write_text("epoch,AP50,AP75,AP\n")
    model.to(device)
    ema = deepcopy(model).requires_grad_(False).eval()
    _, loader = loader_for(args, "train", device)
    ds, val = loader_for(args, "val", device)
    ev = ValidationAP(ds)
    groups = [{"params": model.encoder.parameters(), "lr": .2 * args.lr},
              {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")]}]
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=.01)
    steps = args.epochs * len(loader)
    warmup = min(len(loader), max(1, steps // 10))

    def multiplier(step):
        if step < warmup:
            return .1 + .9 * (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return .05 + .475 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.
        for step, (x, labels, _, _, _, motion) in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            loss = unified_loss(model, x.to(device, non_blocking=True), motion.to(device, non_blocking=True),
                                [target.to(device) for target in labels])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            update_ema(ema, model, (epoch - 1) * len(loader) + step)
            total += loss.item()
            if step == 1 or step % 100 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{args.epochs} batch {step}/{len(loader)} loss={total/step:.5f}")
        with (logs / "epoch_loss.txt").open("a") as f:
            print(total / len(loader), file=f)
        ev.detections = predict(ema, val, ev.images, device)
        ev.cursor = len(ev.images)
        ap, ap50, ap75 = ev.compute()
        ev.reset()
        key = (ap50, ap75, ap)
        if not np.isfinite(key).all():
            raise ValueError("Nonfinite validation metrics")
        print(f"Epoch {epoch} AP50={ap50:.5f} AP75={ap75:.5f} AP={ap:.5f}")
        with csv.open("a") as f:
            print(f"{epoch},{ap50:.8f},{ap75:.8f},{ap:.8f}", file=f)
        improved = best is None or key > best
        if improved:
            best = key
        state = dict(method="unified", dataset=args.dataset, epoch=epoch, identity=args.model,
                     model=ema.state_dict())
        save_epoch(args.save_dir, state, epoch, improved, ap=True)
    print("Training finished", Path(args.save_dir, "summary.json").read_text())


def evaluate(args, device):
    split = "test" if args.action == "eval" and args.dataset == "IRDST-H" else "val"
    gt = DATA_ROOT / args.dataset / ("val_coco.json" if args.dataset == "IRSTD-UAV" else split + ".json")
    root = Path(args.save_dir)
    weights = root / "weights/best.pth"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    config = json.loads((root / "config.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    model = UnifiedRAMS()
    if (state.get("method") != "unified" or state["dataset"] != args.dataset
            or state["identity"] != config["settings"]["model"]
            or state["identity"]["architecture"] != model.identity()["architecture"]
            or state["epoch"] != summary["best_epoch"]):
        raise ValueError("Checkpoint, architecture, run or dataset mismatch")
    model.load_state_dict(state["model"], strict=True)
    print(f"Using UnifiedRAMS epoch {state['epoch']} from {weights}")
    ds, loader = loader_for(args, split, device)
    results = predict(model.to(device), loader, image_order(ds, gt), device)
    out = root / "eval" / split
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_results.json").write_text(json.dumps(results))
    evaluate_results(weights, gt, out)
    if split == "test" or args.dataset == "IRSTD-UAV":
        report_targets(out, args.dataset, "unified")
        comparison(out, args.dataset, state["epoch"], "unified")


if __name__ == "__main__":
    args = parse()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device {device}, dataset {args.dataset}, run {args.save_dir}")
    (train if args.action == "train" else evaluate)(args, device)
