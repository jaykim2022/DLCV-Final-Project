"""Frozen YOLO detector for the PPO loop: takes a Unity camera frame, returns [conf, x, y, w, h].

    from yolo.detector import Detector
    det = Detector()                     # loads yolo/weights/yolo_full_v1_best.pt
    feats = det(frame)                   # np.float32 [conf, cx, cy, w, h], all in 0-1
    conf = feats[0]                      # 0.0 when nothing is detected

`frame` can be what ML-Agents gives (CHW or HWC, float 0-1 or uint8, RGB). It is converted to the
HWC uint8 BGR array ultralytics expects. Passing RGB unconverted lowers confidence (0.886 -> 0.844
on 100 test frames), which would bias reward B.
"""
from pathlib import Path

import numpy as np
from ultralytics import YOLO

try:
    from .device import pick_device
except ImportError:  # run as a script from inside yolo/
    from device import pick_device

DEFAULT_WEIGHTS = Path(__file__).resolve().parent / "weights" / "yolo_full_v1_best.pt"


def to_bgr_uint8(frame, rgb=True):
    """CHW/HWC, float 0-1 or uint8, RGB -> HWC uint8 BGR (contiguous)."""
    a = np.asarray(frame)
    if a.ndim == 4 and a.shape[0] == 1:  # drop a batch dimension of 1
        a = a[0]
    if a.ndim != 3:
        raise ValueError(f"expected a 3-D image, got shape {a.shape}")
    if a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):  # CHW -> HWC
        a = a.transpose(1, 2, 0)
    if a.dtype != np.uint8:
        a = np.clip(a * 255.0 if a.max() <= 1.0 else a, 0, 255).astype(np.uint8)
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    if rgb:
        a = a[..., ::-1]
    return np.ascontiguousarray(a)


class Detector:
    def __init__(self, weights=DEFAULT_WEIGHTS, imgsz=320, conf=0.25, device=None):
        self.model = YOLO(str(weights))
        self.imgsz, self.conf = imgsz, conf
        self.device = pick_device(device)

    def __call__(self, frame, rgb=True):
        """Highest-confidence box as np.float32 [conf, cx, cy, w, h] (normalized); zeros if none."""
        img = to_bgr_uint8(frame, rgb=rgb)
        r = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        if len(r.boxes) == 0:
            return np.zeros(5, dtype=np.float32)
        i = int(r.boxes.conf.argmax())
        return np.concatenate([[float(r.boxes.conf[i])], r.boxes.xywhn[i].cpu().numpy()]).astype(np.float32)
