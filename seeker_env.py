"""Gymnasium wrapper for the Unity "Seeker" scene (Stage 1: 6-float ground-truth observation, reward A).

Run procedure: Unity scene loaded and NOT playing; run this in cmd with the venv active;
press Play in Unity when Python prints "Waiting for Unity".
Turn SpectatorView.startOn OFF for training / timing runs.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel


class SeekerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, behavior_name="Seeker", max_steps=200, time_scale=5.0,
                 step_penalty=0.01, w_visible=0.05, w_area=1.0,
                 file_name=None, worker_id=0):
        super().__init__()
        self.max_steps = max_steps
        self.step_penalty = step_penalty
        self.w_visible = w_visible
        self.w_area = w_area
        self._t = 0

        self._channel = EngineConfigurationChannel()
        self._unity = UnityEnvironment(file_name=file_name, worker_id=worker_id,
                                       side_channels=[self._channel])
        self._channel.set_configuration_parameters(
            time_scale=time_scale, quality_level=0, target_frame_rate=-1)
        self._unity.reset()

        specs = self._unity.behavior_specs
        matches = [k for k in specs.keys() if k == behavior_name or k.startswith(behavior_name + "?")]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one behavior matching '{behavior_name}', found: {list(specs.keys())}")
        self.name = matches[0]
        self._spec = specs[self.name]

        # Pick the vector observation by shape (works with or without the camera sensor).
        vec = [i for i, o in enumerate(self._spec.observation_specs) if len(o.shape) == 1]
        if len(vec) != 1 or self._spec.observation_specs[vec[0]].shape[0] != 6:
            raise RuntimeError(f"Expected exactly one 6-float vector obs, got specs: {self._spec.observation_specs}")
        self._vec_idx = vec[0]

        branches = self._spec.action_spec.discrete_branches
        if tuple(branches) != (5,) or self._spec.action_spec.continuous_size != 0:
            raise RuntimeError(f"Expected one discrete branch of size 5, got {self._spec.action_spec}")

        self.observation_space = spaces.Box(0.0, 1.0, shape=(6,), dtype=np.float32)
        self.action_space = spaces.Discrete(5)

    # ---- helpers ----
    def _get(self):
        """Return (steps, unity_done). Steps the sim with 'stay' if no agent is waiting for a decision."""
        for _ in range(10):
            ds, ts = self._unity.get_steps(self.name)
            if len(ts) > 0:
                return ts, True
            if len(ds) > 0:
                return ds, False
            self._unity.step()
        raise RuntimeError("No agent found in decision or terminal steps.")

    def _vec(self, steps):
        v = np.asarray(steps.obs[self._vec_idx][0], dtype=np.float32)
        return np.clip(v, 0.0, 1.0)

    def _info(self, obs):
        visible = bool(obs[0] > 0.5)
        area = float(max(0.0, obs[3] - obs[1]) * max(0.0, obs[4] - obs[2])) if visible else 0.0
        return {"visible": visible, "area": area, "dist": float(obs[5])}

    def _reward_a(self, info):
        r = -self.step_penalty
        if info["visible"]:
            r += self.w_visible + self.w_area * info["area"]
        return r

    # ---- gym API ----
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # Unity's own RNG is NOT seeded by this
        self._unity.reset()
        steps, _ = self._get()
        self._t = 0
        obs = self._vec(steps)
        return obs, self._info(obs)

    def step(self, action):
        act = self._spec.action_spec.empty_action(1)
        act.add_discrete(np.array([[int(action)]], dtype=np.int32))
        self._unity.set_actions(self.name, act)
        self._unity.step()
        steps, unity_done = self._get()
        self._t += 1

        obs = self._vec(steps)
        info = self._info(obs)
        reward = self._reward_a(info)
        terminated = False  # no success termination in reward A
        truncated = unity_done or self._t >= self.max_steps  # Unity Max Step or our cap
        return obs, reward, terminated, truncated, info

    def close(self):
        self._unity.close()


if __name__ == "__main__":
    import time
    from stable_baselines3.common.env_checker import check_env

    env = SeekerEnv()
    check_env(env, warn=True)
    print("check_env passed")

    obs, info = env.reset()
    n, t0, vis, eps = 500, time.time(), 0, 0
    for _ in range(n):
        obs, r, term, trunc, info = env.step(env.action_space.sample())
        vis += info["visible"]
        if term or trunc:
            eps += 1
            env.reset()
    dt = time.time() - t0
    print(f"{n / dt:.1f} steps/s | visible {vis / n:.1%} of steps | {eps} episode ends in {n} steps")
    env.close()
