"""Draw YOLO boxes on random frames and print dataset stats.

Usage:
    python check_labels.py ~/dataset_out/pool --n 24 --out check_grid.jpg

Open check_grid.jpg and make sure every green box sits tightly on the target.
Common problems: boxes flipped vertically (y not flipped), shifted (wrong camera
resolution), or much bigger than the object.
"""
import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw


def draw(img_path, label_path, title=""):
    img = Image.open(img_path).convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    text = label_path.read_text().strip() if label_path.exists() else ""
    for line in text.splitlines():
        _, cx, cy, w, h = map(float, line.split())
        x0, y0 = (cx - w / 2) * W, (cy - h / 2) * H
        x1, y1 = (cx + w / 2) * W, (cy + h / 2) * H
        d.rectangle([x0, y0, x1, y1], outline=(0, 255, 0), width=3)
    d.rectangle([0, 0, W, 18], fill=(0, 0, 0))
    d.text((4, 3), title or ("no target" if not text else ""), fill=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder with images/, labels/ and (optionally) meta.csv")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--out", default="check_grid.jpg")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    imgs = sorted((root / "images").glob("*.png")) + sorted((root / "images").glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"No images found in {root/'images'}")

    meta = {}
    meta_path = root / "meta.csv"
    if meta_path.exists():
        with open(meta_path) as f:
            for row in csv.DictReader(f):
                meta[row["id"]] = row
        bins = Counter(r["occl_bin_target"] for r in meta.values())
        print(f"{len(meta)} frames, {len({r['layout_seed'] for r in meta.values()})} layouts")
        print("Frames per occlusion bin:", dict(bins))
        neg = sum(r["negative"] == "1" for r in meta.values())
        print(f"Negatives: {neg} ({neg / len(meta):.0%})")

    random.seed(args.seed)
    pick = random.sample(imgs, min(args.n, len(imgs)))
    tiles = []
    for p in pick:
        m = meta.get(p.stem)
        title = f"{p.stem} {m['occl_bin_target']} occl={m['occlusion']}" if m else p.stem
        tiles.append(draw(p, root / "labels" / (p.stem + ".txt"), title))

    tw, th = 320, int(320 * tiles[0].height / tiles[0].width)
    rows = (len(tiles) + args.cols - 1) // args.cols
    grid = Image.new("RGB", (tw * args.cols, th * rows), "white")
    for i, t in enumerate(tiles):
        grid.paste(t.resize((tw, th)), ((i % args.cols) * tw, (i // args.cols) * th))
    grid.save(args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
