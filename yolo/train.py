"""Fine-tune YOLOv8n (COCO-pretrained) on the Unity fire-extinguisher dataset.

Usage:
    python yolo/train.py --data /path/to/yolo_dataset_v1/data.yaml [--epochs 50] [--name full_v1_gpu]

Output: runs/yolo/<name>/ (curves, prediction samples, weights/best.pt).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

from device import pick_device

REPO = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset data.yaml")
    ap.add_argument("--model", default="yolov8n.pt", help="starting weights (COCO-pretrained)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=320, help="dataset frames are 320x320")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--name", default="full_v1", help="run folder under runs/yolo/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--patience", type=int, default=100, help="stop if val fitness does not improve for N epochs")
    ap.add_argument("--device", default=None, help="default: CUDA if available, else CPU (MPS skipped, see yolo/device.py)")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=pick_device(args.device),
        project=str(REPO / "runs" / "yolo"),
        name=args.name,
        exist_ok=False,
        seed=args.seed,
        patience=args.patience,
        plots=True,
    )
    print(f"best weights: {REPO / 'runs' / 'yolo' / args.name / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
