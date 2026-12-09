"""Stage 2 environment: YOLO features + previous action in the observation, reward B (or C).

Observation (per frame, 10 floats): [conf, cx, cy, w, h] from the frozen detector (zeros if
nothing found) + one-hot of the previous action. The last `stack` frames are concatenated
(default 4 -> 40 floats). No ground-truth target information is given to the policy.
Ground truth (visible, area, dist, gt_obs) is only returned in `info`, for evaluation.

Reward B = -step_penalty + w_delta * (conf_t - conf_{t-1}) + w_conf * conf_t
Reward C = B + w_center * conf_t * (1 - 2*|cx - 0.5|)

Run from the repo root so `yolo` is importable. Smoke test:  python seeker_env_b.py
"""
from collections import deque
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from seeker_env import SeekerEnv
from yolo.detector import Detector


class SeekerEnvB(SeekerEnv):
    def __init__(self, w_delta=1.0, w_conf=0.0, w_center=0.0, step_penalty=0.01,
                 conf_floor=0.001, success_conf=0.5, success_steps=3, stack=4, **kw):
        super().__init__(step_penalty=step_penalty, **kw)
        self.w_delta, self.w_conf, self.w_center = w_delta, w_conf, w_center
        self.success_conf, self.success_steps = success_conf, success_steps

        img = [i for i, o in enumerate(self._spec.observation_specs) if len(o.shape) == 3]
        if len(img) != 1:
            raise RuntimeError(f"Expected one image observation, got: {self._spec.observation_specs}")
        self._img_idx = img[0]

        self.det = Detector(conf=conf_floor)
        self.det(np.zeros((3, 320, 320), dtype=np.float32))  # warm-up

        self._k = stack
        self.observation_space = spaces.Box(0.0, 1.0, shape=(stack * 10,), dtype=np.float32)
        self._stack = deque(maxlen=stack)
        self._conf_prev, self._streak, self._success = 0.0, 0, False

    def _process(self, steps, prev_action):
        img = np.asarray(steps.obs[self._img_idx][0], dtype=np.float32)   # CHW, 0-1
        f = np.clip(np.asarray(self.det(img), dtype=np.float32), 0.0, 1.0)
        self.last_frame, self.last_feats = img, f     # used by make_demo_video.py
        oh = np.zeros(5, dtype=np.float32)
        if prev_action is not None:
            oh[prev_action] = 1.0
        vec = self._vec(steps)
        info = self._info(vec)       # ground truth: visible, area, dist
        info["gt_obs"] = vec
        return f, oh, info

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        self._unity.reset()
        steps, _ = self._get()
        self._t = 0
        f, oh, info = self._process(steps, None)
        self._conf_prev, self._streak, self._success = float(f[0]), 0, False
        first = np.concatenate([f, oh])
        self._stack.clear()
        for _ in range(self._k):
            self._stack.append(first)
        info.update(conf=float(f[0]), success=False)
        return np.concatenate(list(self._stack)), info

    def step(self, action):
        act = self._spec.action_spec.empty_action(1)
        act.add_discrete(np.array([[int(action)]], dtype=np.int32))
        self._unity.set_actions(self.name, act)
        self._unity.step()
        steps, unity_done = self._get()
        self._t += 1

        f, oh, info = self._process(steps, int(action))
        conf = float(f[0])
        r = -self.step_penalty + self.w_delta * (conf - self._conf_prev) + self.w_conf * conf
        if self.w_center > 0 and conf > 0:
            r += self.w_center * conf * (1.0 - 2.0 * abs(float(f[1]) - 0.5))
        self._conf_prev = conf
        self._streak = self._streak + 1 if conf >= self.success_conf else 0
        self._success = self._success or self._streak >= self.success_steps
        info.update(conf=conf, success=self._success)

        self._stack.append(np.concatenate([f, oh]))
        truncated = unity_done or self._t >= self.max_steps
        return np.concatenate(list(self._stack)), r, False, truncated, info


if __name__ == "__main__":
    import time
    env = SeekerEnvB()
    obs, info = env.reset()
    print("obs shape", obs.shape, "| conf at reset", info["conf"])
    n, t0, confs, vis = 200, time.time(), [], []
    for _ in range(n):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        confs.append(info["conf"]); vis.append(info["visible"])
        if term or trunc:
            env.reset()
    dt = time.time() - t0
    confs, vis = np.array(confs), np.array(vis)
    print(f"{n / dt:.1f} steps/s | detections>0: {(confs > 0).mean():.1%} | "
          f"mean conf when GT visible: {confs[vis].mean() if vis.any() else float('nan'):.3f}")
    env.close()