"""
yolo_timing.py -- measure steps/sec with YOLO in the loop (Seeker project).

Run from the repo root (same folder as seeker_env.py), venv active:
    python yolo_timing.py
Then press Play in the Unity editor when you see "Waiting for Unity...".

What it measures (random actions, no learning):
  A) Unity only:   env step + read observations
  B) YOLO only:    inference latency on one captured 320x320 frame
  C) Combined:     env step + YOLO on the agent's camera frame

It uses the low-level mlagents-envs API directly (not seeker_env.py),
because the wrapper ignores the camera image.
"""
import argparse
import time

import cv2
import numpy as np
import torch
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel,
)
from ultralytics import YOLO

N_ACTIONS = 5  # 0 stay, 1 forward, 2 back, 3 left, 4 right


def get_decision(env, name):
    """Return decision_steps with >=1 agent; step past episode ends if needed."""
    ds, _ = env.get_steps(name)
    while len(ds) == 0:
        env.step()
        ds, _ = env.get_steps(name)
    return ds


def frame_bgr(ds):
    """Agent camera frame -> HWC uint8 BGR (the format Ultralytics expects
    for numpy arrays). Unity gives CHW float 0-1 in RGB."""
    for o in ds.obs:
        if o.ndim == 4:  # the camera sensor, shape (n_agents, 3, H, W)
            rgb = (np.clip(o[0].transpose(1, 2, 0), 0.0, 1.0) * 255).astype(np.uint8)
            return np.ascontiguousarray(rgb[:, :, ::-1])
    raise RuntimeError("No image observation found (is the camera sensor on the agent?)")


def random_step(env, name, rng):
    a = int(rng.integers(0, N_ACTIONS))
    env.set_actions(name, ActionTuple(discrete=np.array([[a]], dtype=np.int32)))
    env.step()
    return get_decision(env, name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolov8n.pt", help="path to YOLO .pt file")
    p.add_argument("--steps", type=int, default=500, help="steps per phase")
    p.add_argument("--time-scale", type=float, default=5.0)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.05, help="low, for sanity checks only")
    p.add_argument("--yolo-every", type=int, default=1, help="run YOLO every k steps in phase C")
    p.add_argument("--half", action="store_true", help="FP16 inference")
    args = p.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"YOLO device: {device} | weights: {args.weights} | imgsz: {args.imgsz}")
    model = YOLO(args.weights)
    rng = np.random.default_rng(0)

    extra = {"quantize": 16} if (args.half and device != "cpu") else {}

    def detect(img):
        return model.predict(
            img, imgsz=args.imgsz, conf=args.conf, device=device,
            verbose=False, **extra,
        )[0]

    print("Waiting for Unity: press Play in the editor now...")
    channel = EngineConfigurationChannel()
    env = UnityEnvironment(file_name=None, side_channels=[channel], timeout_wait=180)
    try:
        channel.set_configuration_parameters(time_scale=args.time_scale)
        env.reset()
        name = [n for n in env.behavior_specs if n.startswith("Seeker")][0]
        print("Behavior:", name, "| obs shapes:", [s.shape for s in env.behavior_specs[name].observation_specs])
        ds = get_decision(env, name)

        # ---- save one frame + annotated version for a visual sanity check
        img = frame_bgr(ds)
        print("Frame shape (H, W, C):", img.shape, "dtype:", img.dtype)
        cv2.imwrite("yolo_timing_frame.png", img)
        cv2.imwrite("yolo_timing_frame_annotated.png", detect(img).plot())

        # ---- warm up YOLO (first calls are slow: CUDA init, kernel selection)
        for _ in range(10):
            detect(img)

        # ---- A) Unity only
        t0 = time.perf_counter()
        for _ in range(args.steps):
            ds = random_step(env, name, rng)
            _ = frame_bgr(ds)
        t_a = time.perf_counter() - t0

        # ---- B) YOLO only (same frame, repeated)
        t0 = time.perf_counter()
        for _ in range(args.steps):
            detect(img)
        t_b = time.perf_counter() - t0

        # ---- C) Combined
        n_det, max_conf, last = 0, 0.0, None
        t0 = time.perf_counter()
        for i in range(args.steps):
            ds = random_step(env, name, rng)
            im = frame_bgr(ds)
            if i % args.yolo_every == 0:
                last = detect(im)
                if len(last.boxes) > 0:
                    n_det += 1
                    max_conf = max(max_conf, float(last.boxes.conf.max()))
        t_c = time.perf_counter() - t0

        n = args.steps
        print("\n===== RESULTS =====")
        print(f"A) Unity only        : {n / t_a:7.1f} steps/s")
        print(f"B) YOLO only         : {n / t_b:7.1f} inferences/s ({1000 * t_b / n:.1f} ms each)")
        print(f"C) Combined (every {args.yolo_every}) : {n / t_c:7.1f} steps/s")
        print(f"Frames with any detection (conf>={args.conf}): {n_det} | max conf: {max_conf:.2f}")
        print(f"100k PPO steps would take about {100000 / (n / t_c) / 60:.0f} min at the combined speed")
        print("(Stock yolov8n.pt knows COCO classes only, so few/no detections of the red cylinder is expected.)")
    finally:
        env.close()


if __name__ == "__main__":
    main()