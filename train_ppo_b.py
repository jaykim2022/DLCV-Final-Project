"""Stage 2: PPO on YOLO features (reward B or C) + a shared evaluation harness.

Train (then evaluates the trained policy):
  python train_ppo_b.py --steps 100000 --tag b1                    # reward B
  python train_ppo_b.py --steps 100000 --tag c1 --w-center 0.05    # reward C
Evaluate only (50 episodes, same metrics for every policy):
  python train_ppo_b.py --eval-only --policy random --tag random
  python train_ppo_b.py --eval-only --policy static --tag static
  python train_ppo_b.py --eval-only --policy ppo_a --model models/ppo_a_v4_approach.zip --tag a_v4
  python train_ppo_b.py --eval-only --policy ppo_b --model models/ppo_b1_final.zip --tag b1

Per-episode results go to logs/evalB_<tag>.csv. Run from the repo root.
"""
import argparse
import csv
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from seeker_env_b import SeekerEnvB

COLS = ["return", "gt_visible_frac", "detected_frac", "mean_conf", "mean_conf_when_gt_visible",
        "false_hit_frac", "success", "steps_to_first_detection"]


def evaluate(env, act_fn, n, name, thr=0.5):
    rows = []
    for ep in range(1, n + 1):
        obs, info = env.reset()
        ret, done, gt, conf = 0.0, False, [], []
        while not done:
            obs, r, term, trunc, info = env.step(act_fn(obs, info))
            ret += r
            gt.append(float(info["visible"]))
            conf.append(info["conf"])
            done = term or trunc
        gt, conf = np.array(gt), np.array(conf)
        det = conf >= thr
        first = float(np.argmax(det) + 1) if det.any() else np.nan
        rows.append([ret, gt.mean(), det.mean(), conf.mean(),
                     conf[gt == 1].mean() if (gt == 1).any() else np.nan,
                     (det & (gt == 0)).mean(), float(info["success"]), first])
        print(f"episode {ep}/{n}: return {ret:.2f}, GT visible {gt.mean():.0%}, "
              f"detected {det.mean():.0%}, success {bool(info['success'])}", flush=True)

    a = np.array(rows, dtype=float)
    os.makedirs("logs", exist_ok=True)
    with open(f"logs/evalB_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)
    m = np.nanmean
    print(f"\n{name}: n={n} | return {m(a[:, 0]):.2f} | GT visible {m(a[:, 1]):.1%} | "
          f"detected(conf>={thr}) {m(a[:, 2]):.1%} | mean conf {m(a[:, 3]):.3f} | "
          f"conf when GT visible {m(a[:, 4]):.3f} | false hits (conf>={thr}, GT not visible) {m(a[:, 5]):.1%} | "
          f"success {m(a[:, 6]):.0%} | steps to first detection {m(a[:, 7]):.1f} "
          f"(detected episodes only, {np.sum(~np.isnan(a[:, 7]))}/{n})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--tag", default="b1")
    p.add_argument("--w-conf", type=float, default=0.0, help="bonus per step for holding high confidence")
    p.add_argument("--w-center", type=float, default=0.0, help=">0 turns reward B into reward C")
    p.add_argument("--eval-episodes", type=int, default=50)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--policy", choices=["random", "static", "ppo_a", "ppo_b"], default="ppo_b")
    p.add_argument("--model", default=None)
    p.add_argument("--stochastic", action="store_true")
    args = p.parse_args()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    if args.eval_only:
        env = SeekerEnvB(w_conf=args.w_conf, w_center=args.w_center)
        if args.policy == "random":
            act = lambda o, i: env.action_space.sample()
        elif args.policy == "static":
            act = lambda o, i: 0
        else:
            model = PPO.load(args.model)
            det = not args.stochastic
            if args.policy == "ppo_a":     # reward-A policy: feed it the ground-truth 6 floats
                act = lambda o, i: int(model.predict(i["gt_obs"], deterministic=det)[0])
            else:
                act = lambda o, i: int(model.predict(o, deterministic=det)[0])
        evaluate(env, act, args.eval_episodes, args.tag)
        env.close()
        return

    env = Monitor(SeekerEnvB(w_conf=args.w_conf, w_center=args.w_center), f"logs/ppo_{args.tag}_monitor")
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=128, n_epochs=10,
                gamma=0.99, ent_coef=0.01, learning_rate=3e-4, verbose=1)
    model.set_logger(configure(f"logs/ppo_{args.tag}", ["stdout", "csv"]))
    ckpt = CheckpointCallback(save_freq=20_000, save_path="models", name_prefix=f"ppo_{args.tag}")
    try:
        model.learn(total_timesteps=args.steps, callback=ckpt)
    except KeyboardInterrupt:
        print("Interrupted, saving and evaluating what we have.")
    model.save(f"models/ppo_{args.tag}_final")
    evaluate(env, lambda o, i: int(model.predict(o, deterministic=True)[0]), args.eval_episodes, args.tag)
    env.close()


if __name__ == "__main__":
    main()
