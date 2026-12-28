"""Dense motion search alongside frozen RAMS v7. No test data during training."""
import argparse
from collections import Counter
from copy import copy, deepcopy
import json
from pathlib import Path
from utils.paths import DATA_ROOT
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from nets.rams_v8 import load_v8
from nets.search_loss import search_loss
from utils.archive_bank import build_bank
from utils.benchmark import image_order, report_targets, comparison
from run_v7 import Selection as VideoValidation
from utils.proposals import dataset_for, detections
from utils.recovery import combine, frozen_predictions, reference_features
from utils.run_files import prepare_run, save_epoch

STRENGTHS = (.25, 1.)


def parse():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("train", "val", "eval"))
    parser.add_argument("dataset", choices=("IRDST-H", "IRSTD-UAV"))
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--init")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=6)
    parser.add_argument("--rank_batch", type=int, default=24)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=2023)
    parser.set_defaults(v8=True, save_period=0)
    args = parser.parse_args()
    if args.action == "train" and not args.init:
        parser.error("training requires --init pointing to a trained v7 checkpoint")
    if min(args.epochs, args.batch_size, args.rank_batch, args.lr) <= 0 or args.num_workers < 0:
        parser.error("invalid training settings")
    return args


def training_loader(args, device):
    data, collate = dataset_for(args.dataset, "train")
    data.aug = True
    groups = [Path(p).parent for p in data.img_idx]
    sizes = Counter(groups)
    weights = [sizes[group] ** -.5 for group in groups]
    sampler = WeightedRandomSampler(weights, len(data), replacement=True)
    return DataLoader(data, batch_size=args.batch_size, sampler=sampler, collate_fn=collate,
                      num_workers=args.num_workers, pin_memory=device.type == "cuda",
                      persistent_workers=args.num_workers > 0)


@torch.no_grad()
def reference_data(model, args, split, device):
    bank, ds = build_bank(model.reference, args, split, device)
    ref = reference_features(model.reference, bank, ds.img_idx, args.rank_batch, device)
    # No boxes go into either prediction pathway, including on validation.
    unlabelled = copy(ds)
    unlabelled.anno_idx = [np.empty((0, 5), np.float32)] * len(ds)
    if args.dataset == "IRDST-H":
        from utils.dataloader_for_IRDSTH import dataset_collate
    else:
        from utils.dataloader_for_IRSTD_UAV import dataset_collate
    loader = DataLoader(unlabelled, batch_size=args.batch_size, collate_fn=dataset_collate,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)
    return ref, loader, ds


@torch.no_grad()
def predict(search, ref, loader, device, strengths):
    search.eval()
    results = [[] for _ in strengths]
    start = 0
    for step, (x, _, _, _, _, motion) in enumerate(loader, 1):
        raw, signal = search(x.to(device), motion.to(device))
        reference = ref[start:start+len(x)].to(device)
        preds = combine(reference, raw, search, signal, strengths)
        for chunks, pred in zip(results, preds, strict=True):
            chunks.append(pred)
        start += len(x)
        if step == 1 or step % 200 == 0 or step == len(loader):
            print(f"Motion search {step}/{len(loader)}")
    if start != len(ref):
        raise ValueError("Image order or frame count changed between reference and search")
    return [(torch.cat(boxes), torch.cat(scores)) for boxes, scores in map(zip_chunks, results)]


def zip_chunks(chunks):
    boxes, scores = zip(*chunks)
    return boxes, scores


class Selection(VideoValidation):
    def __init__(self, ds, root):
        super().__init__(ds, root)
        self.policies = self.root / "logs/policies.csv"
        self.policies.write_text("epoch,refine_weight,AP50,AP75,AP,macro_AP50,selection_score\n")

    def measure(self, predictions):
        ev = self.ev
        ev.detections = detections(*predictions, ev.images, ev.shape)
        ev.cursor = len(ev.images)
        ap, ap50, ap75 = ev.compute()
        videos = self.by_video(ev.detections)
        ev.reset()
        macro = float(np.mean(list(videos.values()))) if videos else 0.
        if not np.isfinite([ap, ap50, ap75, macro]).all():
            raise ValueError("Nonfinite validation metrics")
        return ap50, ap75, ap, macro, videos

    def record(self, model, epoch, predictions):
        choices = []
        for weight, preds in zip(STRENGTHS if epoch else (0.,), predictions, strict=True):
            ap50, ap75, ap, macro, videos = self.measure(preds)
            if epoch == 0:
                self.baseline75 = ap75
            score = ap50 + .03 * ap75 + .02 * ap - .1 * max(0., self.baseline75 - ap75)
            row = f"{ap50:.8f},{ap75:.8f},{ap:.8f},{macro:.8f},{score:.8f}"
            print(f"Epoch {epoch} refine={weight} AP50={ap50:.5f} AP75={ap75:.5f} "
                  f"AP={ap:.5f} macro_AP50={macro:.5f} selection={score:.5f}")
            with self.policies.open("a") as f:
                print(f"{epoch},{weight},{row}", file=f)
            choices.append(((score, ap50, macro), weight, row, videos))
        key, weight, row, videos = max(choices, key=lambda c: c[0])
        with self.csv.open("a") as f:
            print(f"{epoch},{row}", file=f)
        with self.per_video.open("a") as f:
            for name, value in videos.items():
                print(f"{epoch},{Path(name).name},{len(self.groups[name])},{value:.8f}", file=f)
        if not epoch:
            print("v7 reference only. No epoch-zero checkpoint saved.")
            return
        model.trained_epoch.fill_(epoch)
        model.refine_weight.fill_(weight)
        improved = self.best is None or key > self.best
        if improved:
            self.best = key
        save_epoch(self.root, model.state_dict(), epoch, improved, ap=True)


def train(args, device):
    model = load_v8(args.init, init=True).to(device)
    logs = Path(prepare_run(args, args.dataset))
    ref, val, ds = reference_data(model, args, "val", device)
    selection = Selection(ds, args.save_dir)
    selection.record(model, 0, [frozen_predictions(ref)])
    # Only the v8 weights are trainable. Keep the original v7 network in the checkpoint.
    model.reference.cpu()
    loader = training_loader(args, device)
    print("Trainable parameters:", sum(p.numel() for p in model.search.parameters()))
    net = model.search
    ema = deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.05*args.lr)
    updates = 0
    for epoch in range(1, args.epochs+1):
        model.train()
        total = 0.
        for step, (x, labels, _, _, _, motion) in enumerate(loader, 1):
            x, motion = x.to(device, non_blocking=True), motion.to(device, non_blocking=True)
            labels = [t.to(device) for t in labels]
            opt.zero_grad(set_to_none=True)
            loss = search_loss(model, x, motion, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            updates += 1
            with torch.no_grad():
                for a, p in zip(ema.parameters(), net.parameters(), strict=True):
                    a.lerp_(p, max(.01, 1/updates))
            total += loss.item()
            if step == 1 or step % 100 == 0:
                print(f"Epoch {epoch}/{args.epochs} batch {step}/{len(loader)} loss={total/step:.5f}")
        schedule.step()
        with (logs / "epoch_loss.txt").open("a") as f:
            print(total / len(loader), file=f)
        preds = predict(ema, ref, val, device, STRENGTHS)
        model.search = ema
        try:
            selection.record(model, epoch, preds)
        finally:
            model.search = net
    print("Training finished", Path(args.save_dir, "summary.json").read_text())


@torch.no_grad()
def evaluate(args, device):
    split = "test" if args.action == "eval" and args.dataset == "IRDST-H" else "val"
    gt = DATA_ROOT / args.dataset / (split + ".json" if args.dataset == "IRDST-H" else "val_coco.json")
    weights = Path(args.save_dir, "weights/best.pth")
    out = Path(args.save_dir, "eval", split)
    out.mkdir(parents=True, exist_ok=True)
    model = load_v8(weights).to(device).eval()
    summary = json.loads(Path(args.save_dir, "summary.json").read_text())
    epoch, weight = int(model.trained_epoch), float(model.refine_weight)
    if epoch != summary["best_epoch"] or weight != summary["refine_weight"]:
        raise ValueError("Checkpoint epoch or refinement setting differs from summary.json")
    print(f"Using trained v8 epoch {epoch} refine={weight} from {weights}")
    ref, loader, ds = reference_data(model, args, split, device)
    boxes, scores = predict(model.search, ref, loader, device, (weight,))[0]
    results = detections(boxes, scores, image_order(ds, gt), (ds.input_h, ds.input_w))
    (out / "eval_results.json").write_text(json.dumps(results))
    subprocess.run(["bash", "scripts/eval.sh", args.dataset.lower(), "--map_mode", "2",
                    "--weights", str(weights), "--coco_json", str(gt), "--out_dir", str(out)], check=True)
    if args.dataset == "IRSTD-UAV" or split == "test":
        report_targets(out, args.dataset, "v8")
        comparison(out, args.dataset, epoch, "v8")


if __name__ == "__main__":
    args = parse()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device {device}, dataset {args.dataset}, run {args.save_dir}")
    (train if args.action == "train" else evaluate)(args, device)
