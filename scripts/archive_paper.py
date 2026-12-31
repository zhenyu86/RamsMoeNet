"""Verify, publish and consolidate the two paper experiments. Run after training stops."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.paper import verify_digest

from sync_results import ROOT, REMOTE, SPLITS, training, evaluation, read

NAME = "RamsMoeNet"
SOURCE = {"IRDST-H": "moe-b256finall2", "IRSTD-UAV": "moe-b128finall2"}
REPORTS = Path("docs/results")
BEST = Path("weights/best.pth")
LOCAL = [Path(x) for x in ("config.json", "summary.json", "logs/epoch_loss.txt",
                            "logs/val_ap.csv", "logs/val_videos.csv", "logs/expert_usage.csv")]
MANIFEST = REPORTS / "manifest.json"


def git(folder, *args):
    return subprocess.check_output(["git", *args], cwd=folder, text=True).strip()


def digest(path):
    if path.resolve() != path or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"文件缺失、为空或含链接 {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_verified(source, dest):
    expected = digest(source)
    if dest.resolve() != dest:
        raise ValueError(f"拒绝链接 {dest}")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            shutil.copyfile(source, temp)
            if digest(temp) != expected:
                raise ValueError(f"复制校验失败 {source}")
            os.link(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
    if digest(dest) != expected:
        raise ValueError(f"同名文件不同，已停止 {dest}")


def validate(run, tag, report):
    import torch

    cfg = json.loads(read(run, "config.json"))
    if cfg["dataset"] != tag or cfg["version"] != "moe":
        raise ValueError(f"数据集或模型不匹配 {run}")
    actual = training(run, cfg["settings"])
    for key, value in actual.items():
        if value != report[key]:
            raise ValueError(f"训练记录与论文实验不符 {run}/{key}")
    for split, names in report["evaluation"].items():
        if split not in SPLITS[tag]:
            raise ValueError(split)
        values = evaluation(run, split)
        for name in names:
            if values[name] != read(ROOT / REPORTS / tag / NAME, f"eval/{split}/{name}"):
                raise ValueError(f"评测记录不一致 {run}/{split}/{name}")
    digest(run / BEST)
    state = torch.load(run / BEST, map_location="cpu", weights_only=True)
    from nets.mixture import MixtureRAMS
    MixtureRAMS().load_state_dict(state["model"], strict=True)
    if (state["dataset"] != tag or state["method"] != "moe" or
            state["epoch"] != report["summary"]["best_epoch"] or
            state["identity"] != cfg["settings"]["model"] or not state["model"]):
        raise ValueError(f"最优权重身份或轮次错误 {run}")


def check_idle(folder):
    if folder.resolve() != folder or not folder.is_dir():
        raise ValueError(f"拒绝链接或非目录 {folder}")
    for pid in folder.rglob("*.pid"):
        value = pid.read_text().strip()
        if value.isdigit() and Path("/proc", value).exists():
            raise RuntimeError(f"进程 {value} 仍在运行，请检查 {pid}")


def plan():
    runs, archive, obsolete = {}, {}, {}
    initializers = json.loads(read(ROOT / "model_data", "sha256.json"))
    for tag, old in SOURCE.items():
        initializer = Path("model_data", tag + ".pth")
        verify_digest(ROOT / initializer, initializers[initializer.name])
        archive[initializer] = ROOT / initializer
        folder = ROOT / "runs" / tag
        run = folder / old
        if not run.exists():
            run = folder / NAME
        check_idle(run)
        if run.name != NAME and (folder / NAME).exists():
            raise ValueError(f"正式目录已存在 {folder / NAME}")
        base = REPORTS / tag / NAME
        report = json.loads(read(ROOT / base, "training.json"))
        validate(run, tag, report)
        runs[tag] = run
        archive[base / BEST] = run / BEST
        print(tag, run.name, "最佳轮次", report["summary"]["best_epoch"],
              "权重 SHA256", digest(run / BEST))
        # Archive structured values only. Raw commands and absolute paths stay local.
        for rel in LOCAL[1:]:
            archive[base / rel] = run / rel
        for split, names in report["evaluation"].items():
            for name in names:
                rel = base / "eval" / split / name
                archive[rel] = ROOT / rel
        archive[base / "training.json"] = ROOT / base / "training.json"
        for item in folder.iterdir():
            if item == run or not re.fullmatch(r"(?:moe|mode|v[1-8]|unified|rams)[_-][a-zA-Z0-9_.-]+", item.name):
                continue
            check_idle(item)
            if not any((item / name).is_file() for name in
                       ("config.json", "train.log", "train.pid", BEST)):
                print("保留无法识别的目录", item)
                continue
            if item.name == "v8-01" and (item / BEST).exists():
                init = ROOT / "model_data" / (tag + ".pth")
                if not init.exists():
                    copy_verified(item / BEST, init)
                if digest(init) != digest(item / BEST):
                    raise ValueError(f"初始化文件冲突 {init}")
            # Never remove a second copy of the paper checkpoint.
            if (item / BEST).exists() and digest(item / BEST) == digest(run / BEST):
                print("保留同权重副本", item)
                continue
            obsolete[item] = snapshot(item)
            print("待删除", item)
    return runs, archive, obsolete


def snapshot(path):
    result = {}
    for entry in [path, *path.rglob("*")]:
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise ValueError(f"实验中存在链接或特殊文件 {entry}")
        stat = entry.stat()
        result[entry] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return result


def publish(files, remote=REMOTE):
    hashes = {str(k): digest(v) for k, v in files.items()}
    manifest = json.dumps(dict(source=SOURCE, sha256=hashes), indent=2, sort_keys=True) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp).resolve()

        def clone(where):
            # Both checkouts start from the original training checkout. The
            # verifier must fetch the new checkpoint blobs from the remote.
            folder = dest / where
            git(dest, "clone", "--quiet", "--no-local", "--depth=1", "--branch=main",
                ROOT.as_uri(), where)
            git(folder, "remote", "set-url", "origin", remote)
            print("核对远端 main" if where == "publish" else "从远端下载并校验正式权重", flush=True)
            subprocess.run(["git", "fetch", "--progress", "origin", "main"], cwd=folder, check=True)
            git(folder, "merge", "--ff-only", "FETCH_HEAD")
            return folder

        work = clone("publish")
        for rel, src in files.items():
            if src.stat().st_size >= 95 * 1024**2:
                raise ValueError(f"文件过大 {src}")
            copy_verified(src, work / rel)
        target = work / MANIFEST
        if target.resolve() != target or (target.exists() and target.read_text() != manifest):
            raise ValueError("远端已有不同的论文归档")
        target.write_text(manifest)
        git(work, "add", "-f", "--", *map(str, files), str(MANIFEST))
        staged = set(git(work, "diff", "--cached", "--name-only").splitlines())
        if staged - set(hashes) - {str(MANIFEST)}:
            raise ValueError("提交中有额外文件")
        if staged:
            git(work, "-c", "user.name=RamsMoeNet Archive", "-c", "user.email=archive@localhost",
                "commit", "-m", "Archive verified RamsMoeNet paper checkpoints and experiment records")
            print("正在上传最佳权重和实验记录", flush=True)
            subprocess.run(["git", "push", "--progress", "origin", "HEAD:refs/heads/main"],
                           cwd=work, check=True)
        verify = clone("verify")
        if git(verify, "rev-parse", "HEAD") != git(work, "rev-parse", "HEAD"):
            raise RuntimeError("远端 main 发生变化")
        if (verify / MANIFEST).read_text() != manifest:
            raise ValueError("远端清单不一致")
        for rel, src in files.items():
            if digest(verify / rel) != hashes[str(rel)] or digest(src) != hashes[str(rel)]:
                raise ValueError(f"同步校验失败 {rel}")
        print("已重新下载并校验", git(verify, "rev-parse", "--short", "HEAD"))


def restore():
    hashes = json.loads((ROOT / MANIFEST).read_text())["sha256"]
    for tag in SOURCE:
        base = REPORTS / tag / NAME
        run = ROOT / "runs" / tag / NAME
        report = json.loads(read(ROOT / base, "training.json"))
        for rel in [BEST, *LOCAL[1:]]:
            if digest(ROOT / base / rel) != hashes[str(base / rel)]:
                raise ValueError(rel)
            copy_verified(ROOT / base / rel, run / rel)
        for split, names in report["evaluation"].items():
            for name in names:
                rel = Path("eval", split, name)
                if digest(ROOT / base / rel) != hashes[str(base / rel)]:
                    raise ValueError(rel)
                copy_verified(ROOT / base / rel, run / rel)
        cfg = dict(dataset=tag, version="moe", settings=dict(report["settings"], model=report["model"]))
        if not (run / "config.json").exists():
            (run / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        validate(run, tag, report)
        print("已恢复", run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    if args.restore:
        restore()
        return
    if git(ROOT, "config", "--get", "remote.origin.url") != REMOTE:
        raise ValueError("origin 与私有仓库地址不一致，请检查 git remote -v")
    if git(ROOT, "symbolic-ref", "HEAD") != "refs/heads/main" or git(ROOT, "status", "--porcelain"):
        raise ValueError("请先检查 main 分支和工作区改动")
    runs, files, obsolete = plan()
    print("核验两份初始化权重，上传两份最佳权重、训练统计和预测报告。确认旧实验目录可永久删除后输入 ARCHIVE。")
    if input("> ").strip() != "ARCHIVE":
        return
    publish(files)
    git(ROOT, "pull", "--ff-only", "origin", "main")
    if not (ROOT / MANIFEST).is_file():
        raise RuntimeError("本地同步失败，已停止清理")
    for tag, run in runs.items():
        check_idle(run)
        if run.name != NAME:
            run.rename(run.parent / NAME)
    for item, before in obsolete.items():
        check_idle(item)
        if snapshot(item) != before:
            raise RuntimeError(f"目录发生变化，暂停清理 {item}")
    for item in obsolete:
        shutil.rmtree(item)
    print("整理完成。已同步本机正式归档。")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"整理中止，请检查提示后重试：{exc}")
