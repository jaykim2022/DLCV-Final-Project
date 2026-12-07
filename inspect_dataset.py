"""Usage: python inspect_dataset.py C:\\data\\yolo_dataset"""
import sys, glob, os, collections
from PIL import Image

root = sys.argv[1]
imgs = [p for e in ("jpg", "jpeg", "png") for p in glob.glob(os.path.join(root, "**", "*." + e), recursive=True)]
print("total images:", len(imgs))

sizes = collections.Counter()
by_dir = collections.defaultdict(lambda: [0, 0, 0])  # n, empty labels, missing labels
for p in imgs:
    with Image.open(p) as im:
        sizes[im.size] += 1
    lbl = os.path.splitext(p.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep))[0] + ".txt"
    d = os.path.dirname(p)
    by_dir[d][0] += 1
    if not os.path.exists(lbl):
        by_dir[d][2] += 1
    elif os.path.getsize(lbl) == 0:
        by_dir[d][1] += 1

print("image sizes (w, h):", dict(sizes))
for d, (n, neg, miss) in sorted(by_dir.items()):
    print(f"{d}: {n} images | {neg} empty-label (negatives) | {miss} missing label file")