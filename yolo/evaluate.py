"""Evaluate a fine-tuned YOLO (optionally against a baseline) on every test set,
and measure inference speed at several input sizes.

Usage:
    python yolo/evaluate.py --weights runs/yolo/v1/weights/best.pt \
        --dataset /path/to/yolo_dataset_v1 [--out runs/yolo/v1_eval]

Test sets are found from the data*.yaml files in --dataset:
    data.yaml -> test, data_test_distorted.yaml -> test_distorted, data_test_unseen.yaml -> test_unseen

Writes <out>/results.md and <out>/results.csv.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from device import pick_device

REPO = Path(__file__).resolve().parent.parent


def test_sets(dataset):
    sets = []
    for yaml_name, label in (("data.yaml", "test"),
                             ("data_test_distorted.yaml", "test_distorted"),
                             ("data_test_unseen.yaml", "test_unseen"),
                             ("data_test_real.yaml", "test_real")):
        p = dataset / yaml_name
        if p.exists():
            sets.append((label, p))
    return sets


def run_val(weights, data_yaml, imgsz, device, out, name):
    m = YOLO(str(weights)).val(data=str(data_yaml), split="test", imgsz=imgsz, device=device,
                              project=str(out), name=name, exist_ok=True, plots=True, verbose=False)
    return {"P": m.box.mp, "R": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map}


def speed(weights, images, imgsz, device, n=100):
    """Per-frame latency, batch 1 (what the PPO loop sees)."""
    model = YOLO(str(weights))
    imgs = images[:n]
    for p in imgs[:10]:  # warm-up
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    times = []
    for p in imgs:
        t = time.perf_counter()
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", required=True, help="folder holding data*.yaml")
    ap.add_argument("--baseline", default="none",
                    help="weights to compare against, or 'none'. Note: COCO yolov8n.pt is NOT a valid "
                         "baseline, its class 0 is 'person', so its mAP on our 1-class data is meaningless.")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--speed-sizes", type=int, nargs="+", default=[320, 256, 160])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None, help="default: CUDA if available, else CPU")
    args = ap.parse_args()

    weights = Path(args.weights).resolve()
    dataset = Path(args.dataset).expanduser().resolve()
    out = (Path(args.out) if args.out else weights.parent.parent.with_name(weights.parent.parent.name + "_eval")).resolve()  # absolute, else ultralytics nests it under runs/detect/
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    sets = test_sets(dataset)
    print("test sets:", [s for s, _ in sets], "| device:", device)

    rows = []
    for label, yaml_path in sets:
        models = [("fine-tuned", weights, "ft")]
        if args.baseline.lower() != "none":
            models.insert(0, ("baseline", args.baseline, "base"))
        for tag, w, short in models:
            r = run_val(w, yaml_path, args.imgsz, device, out, f"{label}_{short}")
            rows.append({"test set": label, "model": tag, "imgsz": args.imgsz, **r})

    test_imgs = sorted((dataset / "images" / "test").glob("*.png")) + sorted((dataset / "images" / "test").glob("*.jpg"))
    test_yaml = dataset / "data.yaml"
    speed_rows = []
    for s in args.speed_sizes:
        ms = speed(weights, test_imgs, s, device)
        m = run_val(weights, test_yaml, s, device, out, f"speed_{s}")
        speed_rows.append({"imgsz": s, "ms/frame (median, batch 1)": ms, "fps": 1000 / ms,
                           "mAP50 (test)": m["mAP50"], "mAP50-95 (test)": m["mAP50-95"]})

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    def table(rs):
        keys = list(rs[0].keys())
        lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        lines += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rs]
        return "\n".join(lines)

    md = (f"# YOLO evaluation\n\nweights: `{weights}`\ndataset: `{dataset}`\ndevice: `{device}`\n\n"
          f"## Accuracy\n\n{table(rows)}\n\n## Speed vs input size\n\n{table(speed_rows)}\n")
    (out / "results.md").write_text(md)
    print(md)
    print(f"saved {out / 'results.md'}")


if __name__ == "__main__":
    main()
