"""Publish MoE reports from a clean checkout, never from the training machine's index."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "git@github.com:zhenyu86/RamsMoeNet.git"
SPLITS = {"IRDST-H": ("test", "val"), "IRSTD-UAV": ("val",)}
SETTINGS = ("epochs", "lr", "batch_size", "rank_batch", "num_workers", "seed",
            "gpu_count", "global_batch_size", "global_rank_batch")
SUMMARY = ("best_epoch", "best_ap50", "best_ap75", "best_ap", "best_macro_ap50",
           "best_score", "pre_moe_ap50", "epochs")
METRICS = ("mAP50", "Precision", "Recall", "F1", "AP", "AP75")


def read(run, name):
    path = run / name
    if path.resolve() != path:
        raise ValueError(f"Refusing linked result: {path}")
    return path.read_text(encoding="utf-8") if path.is_file() else ""


def numbers(data, keys):
    return {key: data[key] for key in keys if type(data.get(key)) in (float, int)}


def training(run, settings):
    model = settings.get("model", {})
    report = dict(settings=numbers(settings, SETTINGS),
                  model={k: model[k] for k in ("architecture", "expert_init", "initial_weights")
                         if re.fullmatch("[a-f0-9]{64}", str(model.get(k, "")))},
                  summary=numbers(json.loads(read(run, "summary.json") or "{}"), SUMMARY))
    report["loss"] = [float(v) for v in read(run, "logs/epoch_loss.txt").split()]
    for key in ("val_ap", "val_videos", "expert_usage"):
        rows = csv.DictReader(read(run, f"logs/{key}.csv").splitlines())
        report[key] = [{k: v if k == "sequence" else float(v) for k, v in row.items()}
                       for row in rows]
    return report


def evaluation(run, split):
    prefix = f"eval/{split}/"
    files = {}
    text = read(run, prefix + "metrics.txt")
    if text:
        values = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
        files["metrics.txt"] = "".join(f"{k}: {float(values[k])}\n" for k in METRICS)
    for name in ("comparison.csv", "vs_mpr.csv", "pr_curve_iou50.txt",
                 "expert_usage.json", "experts_by_video.csv"):
        content = read(run, prefix + name)
        if content:
            files[name] = content
    # Only COCO predictions are allowed, never the annotation file or images.
    name = "eval_results.json"
    content = read(run, prefix + name)
    if content:
        predictions = json.loads(content)
        if not isinstance(predictions, list):
            raise ValueError(f"Expected prediction list in {run}/{prefix}{name}")
        for p in predictions:
            if (set(p) != {"image_id", "category_id", "bbox", "score"}
                    or not isinstance(p["bbox"], list) or len(p["bbox"]) != 4
                    or not all(type(v) in (int, float) for v in
                               (p["image_id"], p["category_id"], p["score"], *p["bbox"]))):
                raise ValueError(f"Unexpected prediction in {run}/{prefix}{name}")
        files[name] = content
    return files


def collect(root, experiment):
    files = {}
    for dataset, splits in SPLITS.items():
        folder = root / "runs" / dataset
        if not folder.is_dir():
            continue
        for run in sorted(folder.iterdir()):
            if not run.is_dir() or (experiment and run.name != experiment):
                continue
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run.name):
                continue
            try:
                cfg = json.loads(read(run, "config.json") or "{}")
            except json.JSONDecodeError:
                print(f"{dataset}/{run.name} 跳过，config.json 不完整")
                continue
            if cfg.get("version") != "moe" or cfg.get("dataset") != dataset:
                continue
            base = Path("docs/results") / dataset / run.name
            try:
                report = training(run, cfg["settings"])
            except (KeyError, TypeError, ValueError) as error:
                print(f"{dataset}/{run.name} 训练记录不完整，仅检查评测文件 ({error})")
                report = dict(settings=numbers(cfg.get("settings", {}), SETTINGS), model={},
                              summary={}, loss=[], val_ap=[], val_videos=[], expert_usage=[])
            report["evaluation"] = {}
            for split in splits:
                try:
                    results = evaluation(run, split)
                except (KeyError, TypeError, ValueError) as error:
                    print(f"{dataset}/{run.name} 跳过损坏的 {split} 评测 ({error})")
                    continue
                if results:
                    report["evaluation"][split] = sorted(results)
                    files.update({base / "eval" / split / k: v for k, v in results.items()})
            if not any(report[k] for k in ("loss", "summary", "val_ap", "evaluation")):
                print(f"{dataset}/{run.name} 跳过，无可用结果")
                continue
            primary = splits[0]
            complete = "metrics.txt" in report["evaluation"].get(primary, [])
            print(f"{dataset}/{run.name} 已保存 {len(report['loss'])} 轮损失，"
                  f"{primary} {'有评测指标' if complete else '缺少评测指标'}")
            files[base / "training.json"] = json.dumps(report, indent=2, allow_nan=False) + "\n"
    return files


def publish(files, remote=REMOTE):
    with TemporaryDirectory() as tmp:
        dest = Path(tmp).resolve()

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=dest, text=True).strip()

        git("clone", "--quiet", "--depth=1", "--branch=main", "--single-branch", remote, ".")
        for rel, content in files.items():
            path = dest / rel
            if path.resolve() != path:
                raise ValueError(f"Refusing linked destination: {rel}")
            if path.exists():
                if path.read_text(encoding="utf-8") == content:
                    continue
                if path.name != "training.json":
                    raise ValueError(f"已有不同评测结果，拒绝覆盖 {rel}")
                old, new = json.loads(path.read_text(encoding="utf-8")), json.loads(content)
                # An interrupted run may later gain epochs or evaluation files.
                if (any(old[k] != new[k] for k in ("settings", "model"))
                        or any(new[k][:len(old[k])] != old[k]
                               for k in ("loss", "val_ap", "val_videos", "expert_usage"))
                        or any(not set(names) <= set(new["evaluation"].get(split, []))
                               for split, names in old["evaluation"].items())
                        or old["summary"].get("epochs", 0) > new["summary"].get("epochs", 0)):
                    raise ValueError(f"已有不同或更完整的训练记录，拒绝覆盖 {rel}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        git("add", "--", *map(str, files))
        if not git("diff", "--cached", "--name-only"):
            print("远端已包含这些结果")
            return
        identity = []
        for key, value in (("user.name", "RamsMoeNet Reports"), ("user.email", "reports@localhost")):
            if subprocess.call(["git", "config", "--get", key], cwd=dest, stdout=subprocess.DEVNULL):
                identity.extend(["-c", f"{key}={value}"])
        git(*identity, "commit", "-m", "Sync RamsMoeNet training metrics and evaluation reports")
        git("push", "origin", "HEAD:refs/heads/main")
        if git("ls-remote", "origin", "refs/heads/main").split()[0] != git("rev-parse", "HEAD"):
            raise RuntimeError("远端提交已变化，请重新核对 main")
        print("已同步并核对 main", git("rev-parse", "--short", "HEAD"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", help="例如 moe-03，默认收集所有 MoE 实验")
    parser.add_argument("--push", action="store_true", help="推送到私有仓库 main，默认只预览")
    args = parser.parse_args()
    files = collect(ROOT, args.experiment)
    if not files:
        parser.error("没有找到包含训练或评测结果的 MoE 实验，请检查 runs/ 和实验名")
    print(f"共 {len(files)} 个报告文件，{sum(len(v.encode()) for v in files.values()) / 2**20:.2f} MiB")
    if args.push:
        publish(files)
