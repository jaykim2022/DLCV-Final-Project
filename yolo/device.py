"""Pick the compute device for every YOLO script (train, evaluate, analyze).

Order: CUDA GPU (GCP T4 VM, Jay's RTX 3060) -> CPU.
Apple MPS is skipped on purpose: with torch 2.2.1 + ultralytics 8.4.225, training on MPS made the
loss rise and val mAP50 swing (0.43 after 5 epochs) while CPU on the same data and seed reached 0.99.
Pass --device to a script to override (e.g. --device mps, --device cpu, --device 0).
"""
import torch


def pick_device(override=None):
    if override is not None:
        return override
    if torch.cuda.is_available():
        return 0
    return "cpu"
