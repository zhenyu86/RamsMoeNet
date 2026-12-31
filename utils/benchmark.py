"""COCO image IDs and comparisons to published and locally measured metrics."""
import csv
import json
from pathlib import Path


def image_order(dataset, gt_path):
    # COCO IDs need not match annotation file order.
    key = lambda name: tuple(Path(name).parts[-2:])
    entries = json.loads(gt_path.read_text())["images"]
    images = {key(x["file_name"]): x for x in entries}
    names = [key(p) for p in dataset.img_idx]
    if set(names) != set(images) or len(set(names)) != len(names) or len(images) != len(entries):
        raise ValueError("Image lists differ between split TXT and COCO JSON")
    return [images[k] for k in names]


def report_targets(out, tag, version):
    # Reference values from MPR-Net/README.md, in percentage points.
    reference = (63.50, 77.03, 83.70, 80.22) if tag == "IRDST-H" else (95.20, 99.52, 96.36, 97.91)
    metrics = dict(line.split(": ", 1) for line in (out / "metrics.txt").read_text().splitlines())
    rows = [f"metric,{version}_percent,mpr_paper_percent,delta_pp"]
    for key, target in zip(("mAP50", "Precision", "Recall", "F1"), reference):
        value = float(metrics[key]) * 100
        rows.append(f"{key},{value:.2f},{target:.2f},{value - target:+.2f}")
    text = "\n".join(rows)
    print(text)
    (out / "vs_mpr.csv").write_text(text + "\n")


def comparison(out, dataset, epoch, version_name="moe"):
    """Read past results only after evaluation. Empty cells denote unavailable metrics."""
    cols = ("mAP50", "AP75", "AP", "Precision", "Recall", "F1")
    with (out / "vs_mpr.csv").open() as f:
        paper = {row["metric"]: row["mpr_paper_percent"] for row in csv.DictReader(f)}
    rows = [["model", *cols, "delta_AP50_vs_paper_pp"],
            ["MPR-Net paper", *(paper.get(k, "") for k in cols), "0.00"]]
    sources = [("MPR-Net official", Path("../MPR-Net/results", f"official_{dataset}_seed1"))]
    previous = {"IRDST-H": "moe-b256finall2", "IRSTD-UAV": "moe-b128finall2"}[dataset]
    reports = Path(__file__).resolve().parents[1] / "docs/results"
    sources.append((previous, reports / dataset / previous / "eval" / out.name))
    sources.append((f"{version_name} epoch {epoch}", out))
    for label, folder in sources:
        path = folder / "metrics.txt"
        if label == "MPR-Net official" and not path.is_file():
            path = Path(__file__).resolve().parents[1] / "docs" / "benchmarks" / f"{dataset}.txt"
        if not path.exists():
            continue
        metrics = dict(line.split(": ", 1) for line in path.read_text().splitlines() if ": " in line)
        if "mAP50" not in metrics:
            continue
        values = [f"{100 * float(metrics[k]):.2f}" if k in metrics else "" for k in cols]
        rows.append([label, *values, f"{float(values[0]) - float(paper['mAP50']):+.2f}"])
    with (out / "comparison.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    print("\n".join(",".join(row) for row in rows))
