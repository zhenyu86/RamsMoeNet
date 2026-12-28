"""Train RAMS v7 on video-balanced tube batches. Test only after model selection."""
import argparse
from collections import defaultdict
import contextlib
import io
import json
from pathlib import Path
from utils.paths import DATA_ROOT
import subprocess

import numpy as np
import torch
from pycocotools.cocoeval import COCOeval

from nets.rams_v7 import load_v7
from nets.tube_loss import augment, tube_loss
from utils.archive_bank import build_bank, outputs, predict
from utils.benchmark import image_order, report_targets, comparison
from utils.proposals import detections
from utils.run_files import prepare_run, save_epoch
from utils.tubes import TubeBank, predict_tubes
from utils.validation import ValidationAP


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "val", "eval"))
    parser.add_argument("dataset", choices=("IRDST-H", "IRSTD-UAV"))
    parser.add_argument("--save_dir", required=True)
    parser.add_argument("--init")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=6, help="image batch size")
    parser.add_argument("--rank_batch", type=int, default=24, help="frames per tube batch")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2023)
    parser.set_defaults(v7=True, save_period=0)
    args = parser.parse_args()
    if args.action == "train" and not args.init:
        parser.error("training requires --init")
    if min(args.epochs, args.batch_size, args.rank_batch, args.lr) <= 0 or args.num_workers < 0:
        parser.error("invalid training settings")
    return args


class Selection:
    def __init__(self, dataset, root):
        self.ev = ValidationAP(dataset)
        self.root = Path(root)
        self.groups = defaultdict(list)
        for idx, path in enumerate(dataset.img_idx):
            self.groups[str(Path(path).parent)].append(idx)
        self.best = None
        self.csv = self.root / "logs/val_ap.csv"
        self.csv.write_text("epoch,AP50,AP75,AP,macro_AP50,selection_score\n")
        self.per_video = self.root / "logs/val_videos.csv"
        self.per_video.write_text("epoch,sequence,frames,AP50\n")

    def by_video(self, results):
        if not results:
            return {name: 0. for name in self.groups}
        scores = {}
        with contextlib.redirect_stdout(io.StringIO()):
            dt = self.ev.gt.loadRes(results)
            for name, ids in self.groups.items():
                ev = COCOeval(self.ev.gt, dt, "bbox")
                ev.params.imgIds = ids
                ev.params.iouThrs = np.array([.5])
                ev.params.areaRng = ev.params.areaRng[:1]
                ev.params.areaRngLbl = ["all"]
                ev.params.maxDets = [100]
                ev.evaluate()
                ev.accumulate()
                precision = ev.eval["precision"][0, :, 0, 0, 0]
                if np.any(precision >= 0):
                    scores[name] = float(precision[precision >= 0].mean())
        return scores

    def record(self, model, epoch, predictions):
        ev = self.ev
        ev.detections = detections(*predictions, ev.images, ev.shape)
        ev.cursor = len(ev.images)
        ap, ap50, ap75 = ev.compute()
        by_video = self.by_video(ev.detections)
        ev.reset()
        macro = float(np.mean(list(by_video.values()))) if by_video else 0.
        score = .75 * ap50 + .25 * macro
        if not np.isfinite([ap, ap50, ap75, macro]).all():
            raise ValueError("Nonfinite validation metrics")
        with self.per_video.open("a") as f:
            for key, value in by_video.items():
                print(f"{epoch},{Path(key).name},{len(self.groups[key])},{value:.8f}", file=f)
        with self.csv.open("a") as f:
            print(f"{epoch},{ap50:.8f},{ap75:.8f},{ap:.8f},{macro:.8f},{score:.8f}", file=f)
        print(f"Epoch {epoch} AP50={ap50:.4f} AP75={ap75:.4f} AP={ap:.4f} "
              f"macro_AP50={macro:.4f} selection={score:.4f}")
        if epoch == 0:
            print("Initial RAMS reference only. No epoch-zero weights saved.")
            return
        key = (score, ap50, ap)
        improved = self.best is None or key > self.best
        if improved:
            self.best = key
        model.trained_epoch.fill_(epoch)
        save_epoch(self.root, model.state_dict(), epoch, improved, ap=True)


@torch.no_grad()
def baseline(base, bank, batch_size, device):
    # Undo view expansion for the archived reference.
    original, tubes = bank.p, bank.patches
    try:
        bank.p = original[..., :8].clone().masked_fill(original[..., 8:] > 0, 0.)
        bank.patches = tubes[:, :, :3]
        policy = int(base.policy)
        ranked = predict(base, bank, batch_size, device) if policy else None
        return outputs(bank, ranked, policy)
    finally:
        bank.p, bank.patches = original, tubes


def train(args, device):
    model = load_v7(args.init, init=True).to(device)
    logs = Path(prepare_run(args, args.dataset))
    raw, dataset = build_bank(model, args, "val", device)
    selector = Selection(dataset, args.save_dir)
    selector.record(model, 0, baseline(model.base, raw, args.rank_batch, device))
    val = TubeBank(model.base, raw, dataset.img_idx, args.rank_batch, device)
    del raw
    raw, dataset = build_bank(model, args, "train", device)
    train_bank = TubeBank(model.base, raw, dataset.img_idx, args.rank_batch, device)
    del raw
    if not ((train_bank.quality >= .5) & (train_bank.p[..., 4] > 0)).any():
        raise RuntimeError("No positive training proposals. Check initial weights and dataset paths.")
    # Warm up the new image and motion branches before fine-tuning localisation.
    local, fresh = [], []
    for name, param in model.tubes.named_parameters():
        (local if name.startswith(("local.", "refine.")) else fresh).append(param)
    print("Tube parameters:", sum(p.numel() for p in fresh + local))
    opt = torch.optim.AdamW([dict(params=fresh), dict(params=local, lr=.1 * args.lr)],
                            lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=args.lr * .01)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for param in local:
            param.requires_grad_(epoch > min(2, args.epochs-1))
        batches = train_bank.samples(args.rank_batch)
        total = 0.
        for step, rows in enumerate(batches, 1):
            features = train_bank.batch(rows, device)
            q = train_bank.quality[rows].to(device)
            matched = train_bank.matched[rows].to(device)
            groups = train_bank.groups[rows].to(device)
            features, matched = augment(features, q, matched)
            opt.zero_grad(set_to_none=True)
            loss = tube_loss(model(*features), features, q, matched, groups)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.tubes.parameters(), 3., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(rows)
            if step == 1 or step % 100 == 0:
                print(f"Epoch {epoch}/{args.epochs} batch {step}/{len(batches)} loss={loss.item():.4f}")
        schedule.step()
        with (logs / "epoch_loss.txt").open("a") as f:
            print(total / len(train_bank), file=f)
        selector.record(model, epoch, predict_tubes(model, val, args.rank_batch, device))
    print("Training finished", Path(args.save_dir, "summary.json").read_text())


@torch.no_grad()
def evaluate(args, device):
    split = "test" if args.action == "eval" and args.dataset == "IRDST-H" else "val"
    gt = DATA_ROOT / args.dataset / (split + ".json" if args.dataset == "IRDST-H" else "val_coco.json")
    weights = Path(args.save_dir, "weights/best.pth")
    out = Path(args.save_dir, "eval", split)
    out.mkdir(parents=True, exist_ok=True)
    model = load_v7(weights).to(device).eval()
    summary = json.loads(Path(args.save_dir, "summary.json").read_text())
    if int(model.trained_epoch) != summary["best_epoch"]:
        raise ValueError("Checkpoint epoch differs from summary.json")
    print(f"Using trained v7 epoch {int(model.trained_epoch)} from {weights}")
    raw, dataset = build_bank(model, args, split, device)
    bank = TubeBank(model.base, raw, dataset.img_idx, args.rank_batch, device)
    del raw
    boxes, scores = predict_tubes(model, bank, args.rank_batch, device)
    results = detections(boxes, scores, image_order(dataset, gt), (dataset.input_h, dataset.input_w))
    (out / "eval_results.json").write_text(json.dumps(results))
    subprocess.run(["bash", "scripts/eval.sh", args.dataset.lower(), "--map_mode", "2",
                    "--weights", str(weights), "--coco_json", str(gt), "--out_dir", str(out)], check=True)
    if args.dataset == "IRSTD-UAV" or split == "test":
        report_targets(out, args.dataset, "v7")
        comparison(out, args.dataset, int(model.trained_epoch))


if __name__ == "__main__":
    args = parse()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device {device}, dataset {args.dataset}, run {args.save_dir}")
    (train if args.action == "train" else evaluate)(args, device)
