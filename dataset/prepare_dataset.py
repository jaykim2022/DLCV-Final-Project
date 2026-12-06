"""Split Unity frames into train/val/test, add distortions, write YOLO yaml files.

Usage:
    python prepare_dataset.py --pool ~/dataset_out/pool --out ~/yolo_dataset \
        [--unseen ~/dataset_out/unseen] [--real ~/real_photos]

What it produces in --out:
    images/train, images/val, images/test      split BY LAYOUT SEED (70/15/15)
    images/train also gets distorted copies    of --aug-frac of the training frames
    images/test_distorted                      every test frame with a distortion
    images/test_unseen                         frames made with Heldout Mode (if --unseen)
    images/test_real                           hand-labeled real photos (if --real)
    labels/...                                 matching YOLO label files
    data.yaml                                  for training (train/val/test)
    data_<testset>.yaml                        one per extra test set, for evaluation
    split_meta.csv                             meta.csv rows + which split each frame went to

Evaluate a test set with Ultralytics:
    model.val(data="data_test_distorted.yaml", split="test")
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

import albumentations as A
import numpy as np
from PIL import Image


def mild_noise(p):
    # albumentations 2.x and 1.x name the noise strength differently.
    try:
        return A.GaussNoise(std_range=(0.03, 0.10), p=p)
    except TypeError:
        return A.GaussNoise(var_limit=(10.0, 60.0), p=p)


def distortion_pipeline():
    return A.Compose(
        [
            A.OneOf([A.GaussianBlur(), A.MotionBlur(), A.Defocus()], p=0.6),
            mild_noise(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.35, p=0.7),
            A.HueSaturationValue(p=0.4),
            A.ImageCompression(p=0.4),
            A.Perspective(scale=(0.02, 0.05), p=0.3),
        ],
        bbox_params=A.BboxParams(format="yolo", label_fields=["cls"], min_visibility=0.3),
    )


def read_label(path):
    boxes, cls = [], []
    if path.exists():
        for line in path.read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = line.split()
                cx, cy, w, h = map(float, (cx, cy, w, h))
                # Clip the box CORNERS to [0, 1] (boxes touching the image edge can come out
                # as -0.0000005 from rounding), then convert back to center format.
                x0, x1 = max(0.0, cx - w / 2), min(1.0, cx + w / 2)
                y0, y1 = max(0.0, cy - h / 2), min(1.0, cy + h / 2)
                if x1 - x0 > 1e-4 and y1 - y0 > 1e-4:
                    boxes.append([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
                    cls.append(int(c))
    return boxes, cls


def write_label(path, boxes, cls):
    path.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, (x, y, w, h) in zip(cls, boxes)))


def copy_pair(img, lbl, out, split, new_stem=None):
    stem = new_stem or img.stem
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy(img, out / "images" / split / (stem + img.suffix))
    if lbl.exists():
        shutil.copy(lbl, out / "labels" / split / (stem + ".txt"))
    else:
        (out / "labels" / split / (stem + ".txt")).write_text("")


def distort_pair(img, lbl, out, split, tf, new_stem):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    image = np.array(Image.open(img).convert("RGB"))
    boxes, cls = read_label(lbl)
    r = tf(image=image, bboxes=boxes, cls=cls)
    Image.fromarray(r["image"]).save(out / "images" / split / (new_stem + ".jpg"), quality=95)
    write_label(out / "labels" / split / (new_stem + ".txt"), r["bboxes"], r["cls"])


def find_images(folder):
    folder = Path(folder).expanduser()
    return sorted(list((folder / "images").glob("*.png")) + list((folder / "images").glob("*.jpg")))


def write_yaml(path, out, train, val, test):
    path.write_text(
        f"path: {out}\ntrain: images/{train}\nval: images/{val}\ntest: images/{test}\n"
        "names:\n  0: target\n"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="capture output with images/, labels/, meta.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--unseen", help="capture output made with Heldout Mode on")
    ap.add_argument("--real", help="folder with images/ and labels/ of hand-labeled real photos")
    ap.add_argument("--aug-frac", type=float, default=0.4, help="share of train frames to also add distorted")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.15, 0.15])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pool = Path(args.pool).expanduser()
    out = Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f"{out} already exists; pick a new --out or delete it first.")
    random.seed(args.seed)
    np.random.seed(args.seed)

    with open(pool / "meta.csv") as f:
        rows = list(csv.DictReader(f))
    seeds = sorted({r["layout_seed"] for r in rows}, key=int)
    random.shuffle(seeds)
    n_tr = round(len(seeds) * args.ratios[0])
    n_va = round(len(seeds) * args.ratios[1])
    split_of_seed = {s: "train" for s in seeds[:n_tr]}
    split_of_seed.update({s: "val" for s in seeds[n_tr:n_tr + n_va]})
    split_of_seed.update({s: "test" for s in seeds[n_tr + n_va:]})

    tf = distortion_pipeline()
    counts = {}
    for r in rows:
        split = split_of_seed[r["layout_seed"]]
        r["split"] = split
        img = next((pool / "images" / (r["id"] + ext) for ext in (".png", ".jpg")
                    if (pool / "images" / (r["id"] + ext)).exists()), None)
        if img is None:
            continue
        lbl = pool / "labels" / (r["id"] + ".txt")
        copy_pair(img, lbl, out, split)
        counts[split] = counts.get(split, 0) + 1
        if split == "train" and random.random() < args.aug_frac:
            distort_pair(img, lbl, out, "train", tf, r["id"] + "_aug")
            counts["train (distorted copies)"] = counts.get("train (distorted copies)", 0) + 1
        if split == "test":
            distort_pair(img, lbl, out, "test_distorted", tf, r["id"])
            counts["test_distorted"] = counts.get("test_distorted", 0) + 1

    with open(out / "split_meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    write_yaml(out / "data.yaml", out, "train", "val", "test")
    write_yaml(out / "data_test_distorted.yaml", out, "train", "val", "test_distorted")

    for name, folder in (("test_unseen", args.unseen), ("test_real", args.real)):
        if not folder:
            continue
        imgs = find_images(folder)
        for img in imgs:
            copy_pair(img, Path(folder).expanduser() / "labels" / (img.stem + ".txt"), out, name)
        counts[name] = len(imgs)
        write_yaml(out / f"data_{name}.yaml", out, "train", "val", name)

    print("Layouts per split:", {s: sum(v == s for v in split_of_seed.values()) for s in ("train", "val", "test")})
    print("Images:", counts)
    print(f"Wrote {out/'data.yaml'} and test-set yaml files.")


if __name__ == "__main__":
    main()
