"""Offline result sync test with generated files and a temporary Git remote."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from scripts.sync_results import collect, publish


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def check(root):
    origin = root / "origin.git"
    client = root / "client"
    git(root, "init", "--bare", "-q", str(origin))
    git(origin, "symbolic-ref", "HEAD", "refs/heads/main")
    git(root, "clone", "-q", str(origin), str(client))
    git(client, "-c", "user.name=Test", "-c", "user.email=test@localhost",
        "commit", "--allow-empty", "-m", "Initial")
    git(client, "push", "-q", "origin", "HEAD:main")
    for tag in ("IRDST-H", "IRSTD-UAV"):
        run = root / "runs" / tag / "moe-03"
        (run / "logs").mkdir(parents=True)
        (run / "config.json").write_text(json.dumps(dict(
            version="moe", dataset=tag, settings=dict(batch_size=8, token="PRIVATE"))))
        (run / "logs/epoch_loss.txt").write_text("0.25\n")
        (run / "logs/val_ap.csv").write_text("epoch,AP50\n1,0.65\n")
        (run / "weights").mkdir()
        (run / "weights/best.pth").write_text("PRIVATE")
        (run / "train.log").write_text("PRIVATE")
    publish(collect(root, None), origin.as_uri())
    for tag, split in (("IRDST-H", "test"), ("IRSTD-UAV", "val")):
        out = root / "runs" / tag / "moe-03" / "eval" / split
        out.mkdir(parents=True)
        (out / "metrics.txt").write_text(
            "weights: PRIVATE\nmAP50: 0.7\nPrecision: 0.8\nRecall: 0.8\nF1: 0.8\nAP: 0.5\nAP75: 0.4\n")
        (out / "eval_results.json").write_text(json.dumps([
            dict(image_id=1, category_id=0, bbox=[1, 2, 3, 4], score=.85)]))
        (out / "annotations.json").write_text("PRIVATE")
    files = collect(root, "moe-03")
    publish(files, origin.as_uri())
    head = git(origin, "rev-parse", "main")
    publish(files, origin.as_uri())
    assert git(origin, "rev-parse", "main") == head
    git(client, "pull", "--ff-only", "origin", "main")
    assert len(files) == 6
    assert set(git(client, "ls-files").splitlines()) == set(map(str, files))
    for rel in files:
        assert "PRIVATE" not in (client / rel).read_text()
    (out / "eval_results.json").write_text("[]")
    try:
        publish(collect(root, None), origin.as_uri())
    except ValueError:
        assert git(origin, "rev-parse", "main") == head
    else:
        raise AssertionError("Unexpected overwrite")
    print("Result sync checks passed")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp).resolve())
