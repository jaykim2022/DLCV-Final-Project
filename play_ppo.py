"""Watch a trained policy in the Unity editor (frozen weights, no learning).

Setup: SpectatorView.startOn ON (TopDownCam and AgentPipCam enabled). Scene loaded and NOT playing.
Run in cmd with the venv active, press Play when Python prints "Waiting for Unity", press Stop afterwards.

  python play_ppo.py                                   # 10 episodes, models/ppo_a_final
  python play_ppo.py --model models/ppo_a_v1 --episodes 5
  python play_ppo.py --stochastic                      # sample actions instead of argmax
  python play_ppo.py --random                          # random policy, for side-by-side footage
  python play_ppo.py --delay 0.1                       # slower playback (seconds per step)
"""
import argparse
import time
from stable_baselines3 import PPO
from seeker_env import SeekerEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ppo_a_final")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--delay", type=float, default=0.05, help="extra seconds per step (0 = no delay)")
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--random", action="store_true")
    args = p.parse_args()

    model = None if args.random else PPO.load(args.model)  # loading never trains
    env = SeekerEnv(time_scale=1.0)
    try:
        for ep in range(1, args.episodes + 1):
            obs, info = env.reset()
            ret, vis, t, done = 0.0, 0, 0, False
            while not done:
                if model is None:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(obs, deterministic=not args.stochastic)
                obs, r, term, trunc, info = env.step(int(action))
                t += 1
                ret += r
                vis += int(info["visible"])
                done = term or trunc
                if args.delay > 0:
                    time.sleep(args.delay)
            print(f"episode {ep}/{args.episodes}: return {ret:.2f}, visible {vis / t:.0%}", flush=True)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
