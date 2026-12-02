"""PPO with reward A (ground-truth visibility/area) on the 6-float observation.

  python train_ppo_a.py --baseline          # random policy only (quick pipeline check)
  python train_ppo_a.py --steps 100000      # train, then compare PPO vs random in the same session
"""
import argparse
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from seeker_env import SeekerEnv


def run_episodes(env, act_fn, n):
    rows = []
    for _ in range(n):
        obs, info = env.reset()
        ret, vis, first, t, done = 0.0, 0, None, 0, False
        while not done:
            obs, r, term, trunc, info = env.step(act_fn(obs))
            t += 1
            ret += r
            vis += int(info["visible"])
            if first is None and info["visible"]:
                first = t
            done = term or trunc
        rows.append((ret, vis / t, first if first is not None else t, first is not None))
        print(f"episode {len(rows) + 1}/{n}: return {ret:.2f}, visible {vis / t:.0%}", flush=True)
    return np.array(rows, dtype=float)


def report(name, rows):
    print(f"{name:>7}: return {rows[:, 0].mean():7.2f} | visible {rows[:, 1].mean():6.1%} of steps | "
          f"steps to first visible {rows[:, 2].mean():6.1f} | episodes with any sighting {rows[:, 3].mean():5.0%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--eval-episodes", type=int, default=20)
    args = p.parse_args()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    if args.baseline:
        env = SeekerEnv()
        report("random", run_episodes(env, lambda o: env.action_space.sample(), args.eval_episodes))
        env.close()
        return

    env = Monitor(SeekerEnv(), "logs/ppo_a_monitor")
    model = PPO("MlpPolicy", env, n_steps=1024, batch_size=128, n_epochs=10,
                gamma=0.99, ent_coef=0.01, learning_rate=3e-4, verbose=1)
    model.set_logger(configure("logs/ppo_a", ["stdout", "csv"]))  # CSV, no tensorboard needed
    ckpt = CheckpointCallback(save_freq=20_000, save_path="models", name_prefix="ppo_a")
    try:
        model.learn(total_timesteps=args.steps, callback=ckpt)
    except KeyboardInterrupt:
        print("Interrupted, saving and evaluating what we have.")
    model.save("models/ppo_a_final")

    ppo = run_episodes(env, lambda o: int(model.predict(o, deterministic=True)[0]), args.eval_episodes)
    rnd = run_episodes(env, lambda o: env.action_space.sample(), args.eval_episodes)
    print(f"\n--- {args.eval_episodes} eval episodes each ---")
    report("PPO", ppo)
    report("random", rnd)
    env.close()


if __name__ == "__main__":
    main()
