"""Measure steps/sec with and without YOLO in the loop, and save a few frames.

Run from the repo root (so `yolo` is importable), venv active:
    python yolo_in_loop_test.py
    python yolo_in_loop_test.py --steps 300 --conf 0.001

Press Play in Unity after "Waiting for Unity" prints. Press Stop when done.
NOTE: while the Seeker target is still the red cylinder, the detector will
(correctly) find nothing. The timing is still valid; confidences are not.
"""
import argparse
import os
import time
import numpy as np
from PIL import Image, ImageDraw
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from yolo.detector import Detector


def split_obs(obs_list):
    """Return (image CHW float 0-1, vector 6 floats) for agent 0."""
    img, vec = None, None
    for o in obs_list:
        if o.ndim == 4:
            img = o[0]
        elif o.ndim == 2:
            vec = o[0]
    return img, vec


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--time-scale", type=float, default=5.0)
    p.add_argument("--conf", type=float, default=0.25, help="Detector confidence floor")
    p.add_argument("--save", type=int, default=6, help="annotated frames to save")
    args = p.parse_args()

    det = Detector(conf=args.conf)
    det(np.zeros((3, 320, 320), dtype=np.float32))  # warm-up (CUDA init)

    ch = EngineConfigurationChannel()
    print("Waiting for Unity: press Play in the editor now...", flush=True)
    env = UnityEnvironment(file_name=None, side_channels=[ch], timeout_wait=180)
    ch.set_configuration_parameters(time_scale=args.time_scale)
    env.reset()
    name = [n for n in env.behavior_specs if n.startswith("Seeker")][0]

    os.makedirs("yolo_test_frames", exist_ok=True)
    rng = np.random.default_rng()

    def run(n, use_yolo):
        saved, confs, vis_flags, det_times = 0, [], [], []
        t0 = time.perf_counter()
        done_steps = 0
        while done_steps < n:
            ds, ts = env.get_steps(name)
            if len(ds) == 0:           # episode just ended; let Unity reset
                env.step()
                continue
            img, vec = split_obs(ds.obs)
            if use_yolo and img is not None:
                d0 = time.perf_counter()
                feats = det(img)
                det_times.append(time.perf_counter() - d0)
                confs.append(float(feats[0]))
                vis_flags.append(float(vec[0]) if vec is not None else np.nan)
                if saved < args.save and (feats[0] > 0 or done_steps % 50 == 0):
                    im = Image.fromarray((np.transpose(img, (1, 2, 0)) * 255).astype(np.uint8))
                    if feats[0] > 0:
                        cx, cy, w, h = feats[1:] * 320
                        ImageDraw.Draw(im).rectangle(
                            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=(0, 255, 0), width=2)
                    im.save(f"yolo_test_frames/frame_{saved:02d}_conf{feats[0]:.2f}_vis{int(vis_flags[-1])}.png")
                    saved += 1
            a = int(rng.integers(0, 5))
            env.set_actions(name, ActionTuple(discrete=np.array([[a]], dtype=np.int32)))
            env.step()
            done_steps += 1
        return time.perf_counter() - t0, confs, vis_flags, det_times

    dt0, _, _, _ = run(args.steps, use_yolo=False)
    dt1, confs, vis, dts = run(args.steps, use_yolo=True)
    env.close()

    print(f"\nno YOLO  : {args.steps / dt0:6.1f} steps/s")
    print(f"with YOLO: {args.steps / dt1:6.1f} steps/s  "
          f"(detector call: mean {1000 * np.mean(dts):.1f} ms, p95 {1000 * np.percentile(dts, 95):.1f} ms)")
    confs, vis = np.array(confs), np.array(vis)
    print(f"detections > 0: {(confs > 0).mean():.1%} of frames | "
          f"mean conf when target visible (ground truth): {confs[vis == 1].mean() if (vis == 1).any() else float('nan'):.3f} | "
          f"when not visible: {confs[vis == 0].mean() if (vis == 0).any() else float('nan'):.3f}")
    print("Saved sample frames to yolo_test_frames/")


if __name__ == "__main__":
    main()