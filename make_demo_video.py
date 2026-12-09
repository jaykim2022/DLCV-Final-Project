"""Record demo videos from a saved policy (or random actions). Frame rate is set by --fps and is
independent of how fast Unity runs live.

  python make_demo_video.py --model models\\ppo_b1_final.zip --episodes 3 --out demo_ppo_b.mp4
  python make_demo_video.py --random --episodes 3 --out demo_random.mp4

Each frame: the agent's 320x320 camera view (scaled up) with the YOLO box + confidence, a status
line, and a strip below showing YOLO confidence over the episode (white line = 0.5 threshold,
green ticks = target truly visible per Unity ground truth).
Run from the repo root. Press Play in Unity when "Waiting for Unity" appears; press Stop afterwards.
"""
import argparse
import os
import cv2
import numpy as np
from stable_baselines3 import PPO
from seeker_env_b import SeekerEnvB

ACTIONS = ["stay", "forward", "back", "turn left", "turn right"]
SCALE = 2
STRIP_H = 120


def compose(frame_chw, feats, conf_hist, gt_hist, ep, step, action, thr, max_steps):
    size = 320 * SCALE
    img = (np.transpose(frame_chw, (1, 2, 0)) * 255).clip(0, 255).astype(np.uint8)  # RGB
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)

    conf, cx, cy, w, h = [float(v) for v in feats]
    if conf > 0:
        x1, y1 = int((cx - w / 2) * size), int((cy - h / 2) * size)
        x2, y2 = int((cx + w / 2) * size), int((cy + h / 2) * size)
        col = (0, 200, 0) if conf >= thr else (0, 165, 255)   # green = confident, orange = weak
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 3)
        cv2.putText(img, f"extinguisher {conf:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)

    cv2.rectangle(img, (0, 0), (size, 30), (0, 0, 0), -1)
    gt_txt = "yes" if (gt_hist and gt_hist[-1]) else "no"
    cv2.putText(img, f"episode {ep}  step {step}  action: {ACTIONS[action] if action is not None else '-'}"
                     f"  target truly visible: {gt_txt}",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    strip = np.full((STRIP_H, size, 3), 30, dtype=np.uint8)
    y_thr = int(STRIP_H - 20 - thr * (STRIP_H - 30))
    cv2.line(strip, (0, y_thr), (size, y_thr), (255, 255, 255), 1)
    pts = [(int(i * size / max_steps), int(STRIP_H - 20 - c * (STRIP_H - 30))) for i, c in enumerate(conf_hist)]
    if len(pts) > 1:
        cv2.polylines(strip, [np.array(pts, dtype=np.int32)], False, (0, 200, 255), 2)
    for i, v in enumerate(gt_hist):
        if v:
            x = int(i * size / max_steps)
            cv2.rectangle(strip, (x, STRIP_H - 14), (x + 3, STRIP_H - 4), (0, 200, 0), -1)
    cv2.putText(strip, "YOLO confidence over time (white line = 0.5, green ticks = target truly visible)",
                (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([img, strip])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--random", action="store_true")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--out", default="demo.mp4")
    p.add_argument("--thr", type=float, default=0.5)
    args = p.parse_args()
    if not args.random and not args.model:
        p.error("give --model or --random")

    os.makedirs("demo_videos", exist_ok=True)
    out_path = os.path.join("demo_videos", args.out)
    model = None if args.random else PPO.load(args.model)

    env = SeekerEnvB()
    writer = None
    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        conf_hist, gt_hist, action, step, done = [info["conf"]], [info["visible"]], None, 0, False
        frames = [compose(env.last_frame, env.last_feats, conf_hist, gt_hist, ep, 0, None, args.thr, env.max_steps)]
        while not done:
            action = env.action_space.sample() if model is None else int(model.predict(obs, deterministic=True)[0])
            obs, r, term, trunc, info = env.step(action)
            step += 1
            conf_hist.append(info["conf"])
            gt_hist.append(info["visible"])
            frames.append(compose(env.last_frame, env.last_feats, conf_hist, gt_hist, ep, step, action,
                                  args.thr, env.max_steps))
            done = term or trunc
        frames += [frames[-1]] * (args.fps // 2)     # short hold at the end of each episode
        if writer is None:
            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        for fr in frames:
            writer.write(fr)
        print(f"episode {ep}/{args.episodes}: {step} steps, detected {np.mean(np.array(conf_hist) >= args.thr):.0%}, "
              f"GT visible {np.mean(gt_hist):.0%}", flush=True)
    writer.release()
    env.close()
    print("Saved", out_path)


if __name__ == "__main__":
    main()
