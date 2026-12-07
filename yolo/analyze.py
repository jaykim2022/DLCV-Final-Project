"""Per-frame analysis of a trained detector: misses, false alarms, and confidence vs. visibility.

Usage:
    python yolo/analyze.py --weights runs/yolo/full_v1_gpu/weights/best.pt \
        --dataset /path/to/yolo_dataset_v1 --out runs/yolo/full_v1_gpu_analysis

Visibility = `visible_frac` from the dataset's split_meta.csv (share of sampled points on the
extinguisher that the camera can see, measured in Unity). test_distorted frames share their id with
the clean test frame they came from. test_unseen comes from a separate capture and has no meta, so it
gets hit/miss counts but no visibility bins.

Writes per_frame.csv, conf_vs_visibility.md, and image grids of misses and false alarms.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from device import pick_device  # noqa: E402

SPLITS = ["test", "test_distorted", "test_unseen"]
META_SOURCE = {"test": "test", "test_distorted": "test"}  # split -> split_meta.csv split holding its frames
BINS = [(0.0, 0.1), (0.1, 0.3), (0.3, 0.6), (0.6, 1.01)]


def load_visibility(dataset):
    meta = dataset / "split_meta.csv"
    if not meta.exists():
        print("no split_meta.csv: visibility bins skipped")
        return {}
    with open(meta) as f:
        return {(r["split"], r["id"]): float(r["visible_frac"]) for r in csv.DictReader(f)}


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def load_gt(lbl, W, H):
    if not lbl.exists():
        return []
    out = []
    for l in lbl.read_text().splitlines():
        if l.strip():
            _, cx, cy, w, h = map(float, l.split()[:5])
            out.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    return out


def tile(img, gt, pred, text):
    im = img.copy()
    for b in gt:
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 1)
    for b, c in pred:
        cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 0, 255), 1)
        cv2.putText(im, f"{c:.2f}", (int(b[0]), max(10, int(b[1]) - 2)), 0, 0.4, (0, 0, 255), 1)
    cv2.putText(im, text, (4, 14), 0, 0.45, (0, 255, 255), 1)
    return im


def grid(tiles, path, cols=6):
    if not tiles:
        return
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % cols)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--device", default=None, help="default: CUDA if available, else CPU")
    args = ap.parse_args()
    device = pick_device(args.device)
    ds = Path(args.dataset).expanduser().resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    vis = load_visibility(ds)

    rows, fails = [], {}
    for split in SPLITS:
        idir = ds / "images" / split
        if not idir.exists():
            continue
        for img_path in sorted(p for p in idir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
            img = cv2.imread(str(img_path))
            H, W = img.shape[:2]
            gt = load_gt(ds / "labels" / split / (img_path.stem + ".txt"), W, H)
            res = model.predict(img, imgsz=args.imgsz, conf=0.001, device=device, verbose=False)[0]
            preds = [(b.tolist(), float(c)) for b, c in zip(res.boxes.xyxy.cpu(), res.boxes.conf.cpu())]
            top = max(preds, key=lambda p: p[1]) if preds else None
            kept = [p for p in preds if p[1] >= args.conf]
            if gt:
                status = "hit" if any(iou(p[0], g) >= 0.5 for p in kept for g in gt) else "miss"
            else:
                status = "false_alarm" if kept else "correct_negative"
            v = vis.get((META_SOURCE.get(split), img_path.stem)) if split in META_SOURCE else None
            rows.append({"split": split, "image": img_path.name, "has_target": bool(gt),
                         "visible_frac": "" if v is None else v, "top_conf": top[1] if top else 0.0,
                         "status": status})
            if status in ("miss", "false_alarm"):
                text = f"{split[:9]} {img_path.stem}" + ("" if v is None else f" vis={v:.2f}")
                fails.setdefault((split, status), []).append(tile(img, gt, kept, text))

    with open(out / "per_frame.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = ["# Confidence vs. visibility\n",
             "visible_frac = share of the extinguisher the camera can see (Unity, split_meta.csv).",
             f"Hit = a box with conf >= {args.conf} and IoU >= 0.5. Top conf = highest-confidence box in the frame "
             "(what a confidence-based PPO reward would read).\n"]
    for split in SPLITS:
        sr = [r for r in rows if r["split"] == split]
        if not sr:
            continue
        pos = [r for r in sr if r["has_target"]]
        lines += [f"\n## {split}\n", "| visible_frac | frames | hit rate | mean top conf |", "|---|---|---|---|"]
        lines.append(f"| all with target | {len(pos)} | {np.mean([r['status'] == 'hit' for r in pos]):.3f} | "
                     f"{np.mean([r['top_conf'] for r in pos]):.3f} |")
        for lo, hi in BINS:
            b = [r for r in pos if r["visible_frac"] != "" and lo <= r["visible_frac"] < hi]
            if b:
                lines.append(f"| {lo:.1f}-{min(hi, 1):.1f} | {len(b)} | {np.mean([r['status'] == 'hit' for r in b]):.3f} | "
                             f"{np.mean([r['top_conf'] for r in b]):.3f} |")
        neg = [r for r in sr if not r["has_target"]]
        if neg:
            lines.append(f"| no target | {len(neg)} | false alarms: {sum(r['status'] == 'false_alarm' for r in neg)} | "
                         f"{np.mean([r['top_conf'] for r in neg]):.3f} |")
    (out / "conf_vs_visibility.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    for (split, status), tiles in fails.items():
        grid(tiles[:24], out / f"fail_{split}_{status}.jpg")
        print(f"{split} {status}: {len(tiles)} frames -> fail_{split}_{status}.jpg")


if __name__ == "__main__":
    main()
