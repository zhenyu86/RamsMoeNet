"""Train the same candidate-level mixture on each dataset, using its own v8 weights."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
from utils.paths import DATA_ROOT
from utils.parallel import configure_batches, parallel
import random

import numpy as np
import torch

from evaluate import evaluate_results
from utils.decode import decode
from nets.mixture import MixtureRAMS
from nets.mixture_loss import mixture_loss, perturb, verify_loss
from utils.validation import VideoValidation
from utils.proposals import build_bank
from utils.benchmark import image_order, comparison, report_targets
from utils.data import detections, suppress
from utils.mixture import build_candidates, image_loader, match
from utils.run_files import prepare_run, save_epoch


def parse():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=["train", "eval", "val"])
    p.add_argument("dataset", choices=["IRDST-H", "IRSTD-UAV"])
    p.add_argument("--save_dir", required=True)
    p.add_argument("--match_config")
    p.add_argument("--batch_size", type=int, default=128, help="image clips per GPU")
    p.add_argument("--rank_batch", type=int, default=128, help="graph and expert frames per GPU")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num_workers", type=int, default=2 if torch.cuda.is_available() else 0)
    p.add_argument("--seed", type=int, default=2023)
    args = p.parse_args()
    if min(args.batch_size, args.rank_batch, args.epochs, args.lr) <= 0 or args.num_workers < 0:
        p.error("invalid training settings")
    return args


def initial_weights(dataset):
    path = Path("model_data", dataset + ".pth")
    if path.is_file():
        return path
    # Existing training machines keep their local initializers in the original layout.
    return Path("runs", dataset, "v8-01", "weights", "best.pth")


def initialise(args):
    args.source = str(initial_weights(args.dataset))
    model = MixtureRAMS()
    args.fresh_verifier_tensors = model.warm_start(args.source)
    args.model = model.identity()
    print("MixtureRAMS", args.model, "source", args.source,
          "new verifier tensors", args.fresh_verifier_tensors)
    if args.match_config:
        other = json.loads(Path(args.match_config).read_text())["settings"]
        for key in ("seed", "lr", "batch_size", "rank_batch", "epochs", "num_workers"):
            if other[key] != getattr(args, key):
                raise ValueError(f"Paired run differs in {key}")
        for key in ("architecture", "expert_init", "parameters"):
            if other["model"][key] != args.model[key]:
                raise ValueError(f"Paired run differs in {key}")
        if other.get("gpu_count", 0) != args.gpu_count:
            raise ValueError("Paired run differs in visible GPU count")
        print("Matched structure, initial experts, router and training settings")
    return model


def adapt(layers, batches, objective, lr, title):
    # Keep BN statistics and dropout fixed while learning small changes to pre-trained scores.
    parameters = [p for layer in layers for p in layer.parameters()]
    initial = [p.detach().clone() for p in parameters]
    for p in parameters:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(parameters, lr=lr, weight_decay=0.)
    total = 0.
    for step, batch in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        loss = objective(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 3., error_if_nonfinite=True)
        opt.step()
        total += loss.item()
        if step == 1 or step % 200 == 0 or step == len(batches):
            print(f"{title} {step}/{len(batches)} loss={total/step:.6f}")
    with torch.no_grad():
        for param, original in zip(parameters, initial, strict=True):
            param.lerp_(original, .85)
            param.requires_grad_(False)


def multiscale_loss(outputs, shape, labels):
    """Mine each stride separately so one head cannot starve the other of gradients."""
    h, w = shape
    losses = []
    for level, stride in zip(outputs, (4, 8), strict=True):
        # Stable logit of sigmoid(objectness) * sigmoid(class) even for weak peaks.
        obj, cls = level[:, 4].flatten(1), level[:, 5].flatten(1)
        logits = -torch.logsumexp(torch.stack((-obj, -cls, -obj - cls)), dim=0)
        scores, idx = logits.topk(min(128, logits.size(1)), dim=1)
        with torch.no_grad():
            flat = decode([level], shape, strides=(stride,))
            boxes = flat[..., :4].gather(1, idx[..., None].expand(-1, -1, 4))
            quality, _ = match(boxes * boxes.new_tensor([w, h, w, h]), labels)
        losses.append(verify_loss(scores, quality, torch.ones_like(scores, dtype=torch.bool)))
    return torch.stack(losses).mean()


def adapt_detector(model, args, device):
    detector = model.reference.base.detector
    forward = parallel(detector, device)

    def objective(batch):
        x, gt, _, _, _, motion = batch
        raw = forward(x, motion)
        return multiscale_loss(raw, x.shape[-2:], gt)

    loader = image_loader(args, device, "train", train=True, shuffle=True)
    adapt([detector.verifier], loader, objective, .15 * args.lr, "Verifier")


def adapt_graph(model, args, bank, device):
    ranker = model.reference.base.ranker
    forward = parallel(ranker, device)

    # Chunk only the quadratic graph activations. Compute one global loss and
    # optimizer update per requested batch, including the final partial batch.
    cap = max(1, 128000 // bank.p.size(1)**2) * max(1, args.gpu_count)

    def objective(rows):
        scores = []
        for chunk in rows.split(cap):
            p, x, past, drift, valid, appearance = bank.batch(chunk, "cpu")
            logits, _, _ = forward(p[..., :8], x[:, :, :3], past[..., :8], drift, valid, appearance)
            scores.append(logits)
        return verify_loss(torch.cat(scores), bank.quality[rows].to(device),
                           (bank.p[rows, :, 4] > 0).to(device))

    batches = torch.randperm(len(bank)).split(args.global_rank_batch)
    adapt([ranker.out, ranker.competition], batches, objective, args.lr, "Trajectory graph")


@torch.no_grad()
def predict(model, bank, args, device, *, baseline=False, report=None):
    model.eval()
    forward = parallel(model.mixture, device) if not baseline else None
    boxes, scores, gates = [], [], []
    for rows in bank.batches(args.global_rank_batch):
        inputs = bank.batch(rows, device)
        if baseline:
            boxes.append(inputs[0].cpu())
            scores.append(inputs[1][..., 0].cpu())
        else:
            b, logits, gate, _, _ = forward(*inputs)
            boxes.append(b.cpu())
            scores.append(logits.sigmoid().masked_fill(inputs[1][..., 0] <= 0, 0.).cpu())
            gates.append(gate.cpu())
    p, kept = suppress(torch.cat(boxes), torch.cat(scores))
    if not gates:
        return (p, kept), None
    routing = torch.cat(gates)
    # Track gate usage on surviving detections separately from all valid candidates.
    usage = []
    for mask in (bank.features[..., 0] > 0, kept > 0):
        active = routing[mask]
        usage.extend(active.sum(0).div(max(len(active), 1)).tolist())
    if report is not None:
        paths, out = report
        with (out / "experts_by_video.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(("video", "frames", "kept", "appearance", "motion", "track"))
            for group in bank.groups.unique():
                rows = bank.groups == group
                index = int(rows.nonzero()[0, 0])
                active = routing[rows][kept[rows] > 0]
                means = active.mean(0).tolist() if len(active) else [""] * 3
                writer.writerow((Path(paths[index]).parent.name, int(rows.sum()), len(active), *means))
    return (p, kept), usage


class Selection(VideoValidation):
    def __init__(self, ds, root):
        super().__init__(ds, root)
        self.gates = self.root / "logs/expert_usage.csv"
        self.gates.write_text("epoch,appearance,motion,track,kept_appearance,kept_motion,kept_track\n")

    def record(self, model, args, epoch, predictions, usage):
        ev = self.ev
        ev.detections = detections(*predictions, ev.images, ev.shape)
        ev.cursor = len(ev.images)
        ap, ap50, ap75 = ev.compute()
        videos = self.by_video(ev.detections)
        ev.reset()
        macro = float(np.mean(list(videos.values()))) if videos else 0.
        score = ap50
        if not np.isfinite([ap, ap50, ap75, macro]).all():
            raise ValueError("Nonfinite validation metrics")
        print(f"Epoch {epoch} AP50={ap50:.5f} AP75={ap75:.5f} AP={ap:.5f} "
              f"macro_AP50={macro:.5f} selection={score:.5f}")
        with self.csv.open("a") as f:
            print(f"{epoch},{ap50:.8f},{ap75:.8f},{ap:.8f},{macro:.8f},{score:.8f}", file=f)
        with self.per_video.open("a") as f:
            for key, value in videos.items():
                print(f"{epoch},{Path(key).name},{len(self.groups[key])},{value:.8f}", file=f)
        if epoch == 0:
            self.anchor = ap50
            print("Adapted detector before the MoE stage. Diagnostic only.")
            return
        with self.gates.open("a") as f:
            print(epoch, *usage, sep=",", file=f)
        print("Mean expert weights on retained boxes", usage[3:])
        key = (ap50, ap75, macro, ap)
        improved = self.best is None or key > self.best
        if improved:
            self.best = key
        state = dict(method="moe", identity=args.model, dataset=args.dataset, epoch=epoch,
                     model=model.state_dict(), anchor_ap50=float(self.anchor))
        save_epoch(self.root, state, epoch, improved)


def train(args, device):
    configure_batches(args, device)
    model = initialise(args).to(device).eval()
    logs = Path(prepare_run(args, args.dataset))
    adapt_detector(model, args, device)
    source = build_bank(model.reference, args, "train", device)
    adapt_graph(model, args, source[0], device)
    training, _ = build_candidates(model, args, "train", device, source)
    del source
    val, ds = build_candidates(model, args, "val", device)
    selection = Selection(ds, args.save_dir)
    selection.record(model, args, 0, *predict(model, val, args, device, baseline=True))
    opt = torch.optim.AdamW(model.mixture.parameters(), lr=args.lr, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.05 * args.lr)
    forward = parallel(model.mixture, device)
    ema = deepcopy(model.mixture).requires_grad_(False)
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.mixture.train()
        total = 0.
        batches = training.batches(args.global_rank_batch, train=True)
        for rows in batches:
            quality = training.quality[rows].to(device)
            features = perturb(training.batch(rows, device), quality)
            opt.zero_grad(set_to_none=True)
            # Ranking compares clips across GPUs. Reduce once after gathering.
            loss = mixture_loss(forward(*features), features, quality,
                                training.target[rows].to(device), training.groups[rows].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.mixture.parameters(), 3., error_if_nonfinite=True)
            opt.step()
            step += 1
            with torch.no_grad():
                for dest, src in zip(ema.parameters(), model.mixture.parameters(), strict=True):
                    dest.lerp_(src, max(.03, 1 / step))
            total += loss.item()
        scheduler.step()
        print(f"Expert training {epoch}/{args.epochs} loss={total / len(batches):.6f}")
        with (logs / "epoch_loss.txt").open("a") as f:
            print(total / len(batches), file=f)
        active = model.mixture
        model.mixture = ema
        try:
            selection.record(model, args, epoch, *predict(model, val, args, device))
        finally:
            model.mixture = active
    summary = json.loads((logs.parent / "summary.json").read_text())
    print("Training finished", summary)
    if summary["best_ap50"] < selection.anchor:
        print("Warning: validation AP50 fell below the pre-MoE detector")


def evaluate(args, device):
    configure_batches(args, device)
    root = Path(args.save_dir)
    weights = root / "weights/best.pth"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    summary = json.loads((root / "summary.json").read_text())
    config = json.loads((root / "config.json").read_text())
    model = MixtureRAMS()
    if (state.get("method") != "moe" or state["dataset"] != args.dataset
            or state["identity"] != config["settings"]["model"]
            or state["identity"]["architecture"] != model.identity()["architecture"]
            or state["epoch"] != summary["best_epoch"]):
        raise ValueError("Model, dataset or best epoch mismatch")
    model.load_state_dict(state["model"], strict=True)
    print(f"Using MixtureRAMS epoch {state['epoch']} from {weights}")
    model.to(device).eval()
    split = "test" if args.dataset == "IRDST-H" and args.action == "eval" else "val"
    gt = DATA_ROOT / args.dataset / ("val_coco.json" if args.dataset == "IRSTD-UAV" else split + ".json")
    bank, ds = build_candidates(model, args, split, device)
    out = root / "eval" / split
    out.mkdir(parents=True, exist_ok=True)
    predictions, usage = predict(model, bank, args, device, report=(ds.img_idx, out))
    results = detections(*predictions, image_order(ds, gt), (ds.input_h, ds.input_w))
    (out / "eval_results.json").write_text(json.dumps(results))
    (out / "expert_usage.json").write_text(json.dumps(dict(
        order=["appearance", "motion", "track"], candidates=usage[:3], retained=usage[3:]), indent=2))
    evaluate_results(weights, gt, out)
    if split == "test" or args.dataset == "IRSTD-UAV":
        report_targets(out, args.dataset, "moe")
        comparison(out, args.dataset, state["epoch"], "moe")


if __name__ == "__main__":
    args = parse()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("MixtureRAMS", args.dataset, args.save_dir, device)
    (train if args.action == "train" else evaluate)(args, device)
