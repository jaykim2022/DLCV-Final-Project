"""Evaluate policies without retraining. Saves per-episode rows to logs/eval_<name>.csv

  python eval_policies.py --policy random --episodes 50
  python eval_policies.py --policy static --episodes 50
  python eval_policies.py --policy ppo --model models/ppo_a_final.zip --episodes 50
"""
import argparse
import csv
import os
import numpy as np
from seeker_env import SeekerEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", choices=["random", "static", "ppo"], required=True)
    p.add_argument("--model", default="models/ppo_a_final.zip")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--tag", default="")
    args = p.parse_args()

    env = SeekerEnv()
    if args.policy == "ppo":
        from stable_baselines3 import PPO
        model = PPO.load(args.model)
        act = lambda o: int(model.predict(o, deterministic=not args.stochastic)[0])
    elif args.policy == "random":
        act = lambda o: env.action_space.sample()
    else:
        act = lambda o: 0  # static camera: always "stay"

    rows = []
    for ep in range(1, args.episodes + 1):
        obs, info = env.reset()
        ret, vis, first, t, done = 0.0, 0, None, 0, False
        while not done:
            obs, r, term, trunc, info = env.step(act(obs))
            t += 1
            ret += r
            vis += int(info["visible"])
            if first is None and info["visible"]:
                first = t
            done = term or trunc
        rows.append((ret, vis / t, first if first is not None else float("nan"), first is not None))
        print(f"episode {ep}/{args.episodes}: return {ret:.2f}, visible {vis / t:.0%}", flush=True)
    env.close()

    a = np.array(rows, dtype=float)
    os.makedirs("logs", exist_ok=True)
    name = args.policy + (("_" + args.tag) if args.tag else "")
    with open(f"logs/eval_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["return", "visible_frac", "steps_to_first_visible", "any_sighting"])
        w.writerows(rows)

    print(f"\n{name}: n={len(a)} | return {a[:,0].mean():.2f} | visible {a[:,1].mean():.1%} "
          f"(std {a[:,1].std():.1%}) | steps to first visible {np.nanmean(a[:,2]):.1f} "
          f"(sighted episodes only) | episodes with sighting {a[:,3].mean():.0%}")


if __name__ == "__main__":
    main()