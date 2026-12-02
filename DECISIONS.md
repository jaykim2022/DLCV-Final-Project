# DECISIONS (append-only dated log; format: decision, then reason)

## 2026-12-01

**D-001: Compress the plan to 7 days with an end-to-end pipeline by day 3.**
Reason: one week total. Cut from the end (ablations) if slipping, never from the start.

**D-002: Use the local RTX 3060 for everything.**
Reason: YOLOv8n fine-tuning on a few thousand images and PPO with a small CNN fit easily. The real constraints are simulator throughput and time. Measure steps/sec on day 1.

**D-003: De-risk in layers; run PPO first with a ground-truth reward and low-dimensional observation.**
Reason: if that run fails, the bug is in the environment or PPO setup, not the detector. Only then swap in YOLO confidence and the CNN observation.

**D-004: Target object is a fire extinguisher.**
Reason: strong safety-robotics motivation; distinctive shape; naturally occluded/wall-mounted. Trade-offs: not a COCO class (less head start, plan 1,500-2,000 frames); red color may become a shortcut, so include red distractors.

**D-005: Build the target and scene in Unity and auto-label; do not recreate objects from an existing dataset for training.**
Reason: Unity gives exact boxes for free; existing photos do not match the agent's low camera viewpoints; one pipeline is faster. Pretrained COCO weights are still used as the fine-tuning starting point.

**D-006: Do not mix COCO images into detector training (scope change from the proposal).**
Reason: adds complexity for little benefit in a 1-week window. Mention as a scope change in the writeup.

**D-007: Scene realism is not a goal; use domain randomization (lighting, textures, clutter, poses) and distractors.**
Reason: the core question is about agent behavior with a detector fine-tuned on our own renders. Realism only matters for the secondary real-image test.

**D-008: Real-image evaluation uses an existing labeled fire-extinguisher dataset (spot-check labels first); fallback is 30-50 hallway photos labeled by a teammate. Skipping it entirely is the last resort.**
Reason: quickest option within the time frame. The proposal promised real photos of the target, so this is a documented change. Specific dataset not yet chosen or verified.

**D-009: Use `mlagents-envs` (low-level Python API) with our own thin Gymnasium wrapper, not the full `mlagents` trainer stack.**
Reason: SB3 handles PPO, so trainers are unneeded; fewer dependency conflicts; the old gym wrapper targets an older Gym API than current SB3 (Gymnasium). Pin versions on day 1 and do not upgrade.

**D-010: Compare three reward variants (A: ground-truth visibility/area, B: YOLO confidence delta, C: B + centering bonus).**
Reason: a confidence-increase reward can be noisy and exploitable; decide empirically instead of by argument. Variant A doubles as a debug reward and as the reference for the reward-hacking analysis.

**D-011: Low resolution for speed (policy about 84x84; YOLO 320 or 416).**
Reason: Unity-to-Python throughput with YOLO in the loop is the main performance risk.

**D-012: Provisional success definition: YOLO confidence >= 0.5 for 3 consecutive steps; episode cap about 200 steps.**
Reason: need a concrete headline metric. Revisit after seeing detector confidence behavior.

**D-013: Team split: primary developer does all software; teammates handle dataset sourcing/labeling, assets, figures, and writeup draft.**
Reason: keeps developer time on the simulator, pipeline, and PPO.

## Day 1 (environment setup)

**D-014: Use a Python venv (Python 3.10.x) on Windows instead of conda.**
Reason: already working in cmd/VSCode; the ML-Agents docs accept virtual environments. Activate with `.venv\Scripts\activate.bat` in cmd (the PowerShell script opens in Notepad from cmd).

**D-015: Install only `mlagents-envs` from the `release_23` clone, not the full `mlagents` trainer package.**
Reason: SB3 does the PPO; fewer pinned dependencies to conflict with Ultralytics/SB3. Unity package and Python envs come from the same clone so versions match.

**D-016: Pin NumPy to 1.23.5.**
Reason: `mlagents-envs` requires numpy < 1.24; pip had pulled NumPy 2.2.6.

**D-017: Pin opencv-python to 4.9.0.80.**
Reason: the newest OpenCV (5.x) requires NumPy 2, conflicting with D-016. Ultralytics only needs a reasonably recent OpenCV.

**D-018: Use torch 2.2.1+cu121 with torchvision 0.17.1 from the PyTorch cu121 index.**
Reason: the default Windows pip wheel was CPU-only (torch 2.14.1+cpu), which would make YOLO and PPO far too slow; 2.2.1 is the version in the ML-Agents install docs. Driver CUDA 13.3 runs cu121 builds fine.

**D-019: Pin stable-baselines3 to 2.3.2 (with Gymnasium 0.29.1).**
Reason: SB3 2.9.2 requires torch >= 2.8, which conflicts with D-018. If a newer torch is ever needed, revisit D-016 to D-019 together.

**D-020: Ignore the "Gym has been unmaintained" warning.**
Reason: it comes from the old `gym` package used by mlagents-envs; our wrapper will use `import gymnasium as gym`.

**D-021: Use Unity 6000.3.29f1 (latest LTS offered) instead of the example project's 6000.0.40f1.**
Reason: Unity flagged 6000.0.40f1 as having a known security flaw. The ML-Agents install docs only require 6000.0 or later. Upgrade the cloned example project when prompted; create our own project directly on 6000.3.29f1. If the example scripts fail to compile, revert the clone with `git checkout .` and report the first Console errors.

## Day 2 (scene + Python link verified)

**D-022: Python-to-Unity link verified with `scene_test.py` (`UnityEnvironment(file_name=None)`, press Play after Python prints "Waiting for Unity").**
Reason: the 3DBall check was ambiguous because that example balances by itself. The custom `Seeker` scene delivered a 320x320 RGB camera observation plus a 6-float vector observation, random actions moved the agent, and the observations changed in 412 of 499 step pairs.

**D-023: Camera sensor runs with "Runtime Camera Enable" OFF.**
Reason: the sensor still renders on demand for Python (confirmed: a 4D obs arrives and frames differ). With it on, the Game view shows the sensor camera at a very low frame rate under `time_scale=20`. That is a display artifact, not a data problem.

**D-024: Agent vector observation is 6 floats: `[visible, xMin, yMin, xMax, yMax, dist/(3*roomHalf)]`.**
Reason: ground-truth debug input for Stage 1. Bbox is the screen-space AABB of the target renderer's bounds corners (viewport coords, y=0 at the bottom). `visible` = target bbox in frame AND a single raycast from the camera to the bounds center hits the target.
Known caveats: (1) the bbox is slightly loose; (2) visibility is a single ray, so partial occlusion with a blocked center counts as not visible; (3) Unity viewport y is bottom-up while YOLO labels are top-down, so dataset export needs `y_yolo = 1 - y_unity` (yMin and yMax swap).

**D-025: No reward logic in C#. All reward variants (A, B, C) are computed in Python.**
Reason: B and C need YOLO anyway, and keeping A/B/C in one Python place makes the reward comparison and the reward-hacking analysis easier. Unity only supplies observations and applies actions.

**D-026: Throughput baseline is about 80 steps/sec (79 to 85) with the 320x320 camera, no YOLO, `time_scale=20`, decision period 1.**
Reason: measured on 500 random-action steps. Setting `quality_level=0` and `target_frame_rate=-1` did not change it, so the limit is the Python-Unity round trip rather than rendering/vsync. Next speed levers if needed: smaller camera (84x84), parallel Unity instances, YOLO every few steps. Roughly 1 hour per 300k steps at this speed.

**D-027: Spectator view (top-down camera plus agent-view picture-in-picture) is an optional debug/presentation tool, in its own script `SpectatorView.cs`, toggled by the `startOn` checkbox or the T key.**
Reason: useful for benchmarking, demos, and screen recordings for the course writeup. It must not interfere with training, so it uses separate cameras and never touches the agent's sensor camera (changing the sensor camera's Viewport Rect would corrupt the sensor image). Leave it OFF during timed runs and training, because extra cameras cost rendering time.

**D-028: Spectator overlays (marker, path trail, view funnel) are built at runtime by `SpectatorView.cs` and live on a dedicated "Spectator" layer that the agent's sensor camera and the PiP camera exclude from their Culling Mask.**
Reason: overlays visible to the sensor camera would leak into the agent's observations and into any exported YOLO dataset. The script checks the layer and culling mask at startup and refuses to draw overlays if the sensor could see them. The overlay objects have no colliders, so they do not affect `FreeSpot` (`CheckSphere`) or the visibility raycast. Funnel is approximate: a horizontal slice of the sensor camera's field of view, clipped by raycasts at camera height.

## Day 3 (Gymnasium wrapper + reward-A PPO)

**D-029: `seeker_env.py` provides `SeekerEnv`, a thin Gymnasium wrapper over `UnityEnvironment` using only the 6-float vector observation, Discrete(5) actions, and truncation-only episode ends.**
Reason: Stage 1 (D-003) needs the simplest possible loop. The vector observation is located by shape, so the wrapper keeps working if the camera sensor is removed or resized. Episodes end by truncation: Unity's Max Step or our own 200-step cap, whichever comes first. Unity's reward channel is unused (D-025). The Unity RNG is not seeded by `reset(seed=...)`.

**D-030: Reward A = -0.01 + visible * (0.05 + 1.0 * bbox_area), computed from the observation; no success termination.**
Reason: dense signal that pays for seeing the target and more for getting close (larger bbox). No early success termination, so keeping the target in view keeps paying. Weights are constructor arguments (`step_penalty`, `w_visible`, `w_area`) for later tuning. Reward A is also the reference for the reward-hacking analysis.

**D-031: Match the Unity behavior name by prefix (`Seeker` matches `Seeker?team=0`).**
Reason: ML-Agents appends `?team=<Team ID>` to the behavior name as seen from Python; the first run failed with "Available: ['Seeker?team=0']".

**D-032: The wrapper prints "Waiting for Unity: press Play in the editor now..." and uses `timeout_wait=180`.**
Reason: `mlagents-envs` prints no prompt at default log level, and the default 60 s timeout expired before Play was pressed.

**D-033: Use `time_scale=5` (not 20) for training, benchmarks and evaluation.**
Reason: at `time_scale=20` Unity froze or stopped responding twice, after about 3,400 steps (episode 17 of the random baseline): first `UnityCommunicatorStoppedException`, then `UnityTimeOutException`. Lowering the time scale fixed it. The speed cost is small because throughput is limited by the Python-Unity round trip (~80-95 steps/s), not simulation speed. Root cause not diagnosed. If freezes return, build a standalone Windows executable (also needed for parallel instances) and pass its path as `file_name`.

**D-034: PPO setup for reward A: SB3 PPO with MlpPolicy, n_steps 1024, batch_size 128, n_epochs 10, gamma 0.99, ent_coef 0.01, learning rate 3e-4. CSV logging instead of tensorboard; checkpoint every 20k steps; final model saved to `models/ppo_a_final.zip`.**
Reason: small starting config for a 6-float observation; avoids adding a tensorboard dependency to the pinned set (D-016 to D-019); checkpoints limit the loss from a Unity crash.

**D-035: Provisional evaluation protocol: 20 episodes, deterministic policy, PPO compared with a random policy in the same session.**
Result: PPO return 14.81, visible 71.9% of steps, 53.4 steps to first sighting, 80% of episodes with a sighting; random 0.42, 15.7%, 121.4, 50%. Four of 20 PPO episodes had no sighting at all.
Caveat: the random policy's visible fraction varied from 15.7% to 25.3% across 20-episode runs, so reported tables need at least 50 episodes and several training seeds. This run proves the environment and PPO loop work (the D-003 goal); it is not the research result, since the observation is ground truth.

**D-036: Visualize learned behavior with `play_ppo.py`: load the saved SB3 model in Python and drive Unity with SpectatorView ON at `time_scale=1` and a small per-step delay.**
Reason: the policy lives entirely in Python; Unity only receives actions. Loading the model is frozen inference (no learning, no reset). Flags allow stochastic actions and a random-policy mode for side-by-side demo footage. Re-running `train_ppo_a.py` creates a new model and overwrites `models/ppo_a_final.zip`, so copy a good model first.

**D-037: One git repository containing the Python code, docs and the Unity project; commit `Assets/`, `Packages/`, `ProjectSettings/` (including all `.meta` files); ignore `Library/`, `Temp/`, `Logs/`, `UserSettings/`, `.venv/`, checkpoints and IDE files.**
Reason: Unity regenerates the ignored folders; `.meta` files must travel with their assets or references break. Use Git LFS if large assets (models, textures) arrive; GitHub rejects files over 100 MB. The `com.unity.ml-agents` entry in `Packages/manifest.json` may be a local `file:` path to the ML-Agents clone, which will not resolve on another machine; record the exact line in STATE.md instead of changing it now.