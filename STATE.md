# STATE (update at the end of every session)

**Last updated:** Day 3 (Gymnasium wrapper + reward-A PPO done; PPO clearly beats random with the ground-truth observation)
**Current phase:** Phase 1 (simulator only). Environment, Python-to-Unity link, Gymnasium wrapper and reward-A PPO are DONE. Next: watch the learned policy (`play_ppo.py`), then dataset collection + YOLO fine-tune (now the critical path), then reward B + image observation.
**Repo / last commit:** 0147992 (add hash after the first push: `git rev-parse --short HEAD`)

## Quick summary for a new Claude session
Unity scene "Seeker": a room with a CharacterController agent carrying a 320x320 RGB camera sensor, three cube obstacles, and a red cylinder placeholder target. Python (`mlagents-envs`, low-level API) drives it through our Gymnasium wrapper `seeker_env.py` (`SeekerEnv`). Rewards are computed in Python. PPO (SB3, MlpPolicy) trained on the 6-float ground-truth observation with reward A reaches ~72% visible steps vs ~16% for a random policy (20 eval episodes each). No YOLO, CNN observation, or reward B/C yet.

## Locked decisions (details in DECISIONS.md)
- Target: fire extinguisher; indoor room scene; low-poly style with heavy randomization
- 5 discrete actions; PPO via Stable-Baselines3; YOLOv8n frozen during PPO
- Rewards (A ground truth, B YOLO confidence delta, C B + centering) all computed in Python (D-025)
- Reward A = -0.01 + visible * (0.05 + 1.0 * bbox_area), no success termination (D-030)
- Real-image eval: existing labeled dataset (to be chosen); fallback 30-50 hallway photos
- Start with a small dataset (1,500-2,000 frames), single scene type
- Python env: venv (not conda), Windows, cmd; only `mlagents-envs` installed from the ML-Agents clone
- Training/benchmark `time_scale` is 5, not 20 (D-033)

## Environment / versions (KNOWN-GOOD, do not upgrade)
| Component | Version |
|---|---|
| OS / shell | Windows, cmd (activate with `.venv\Scripts\activate.bat`) |
| GPU | RTX 3060 12 GB, driver shows CUDA 13.3 (fine for cu121 wheels) |
| Python | 3.10.x (confirm exact patch with `python --version`) |
| torch | 2.2.1+cu121 (`torch.cuda.is_available()` is True) |
| torchvision | 0.17.1 (cu121) |
| numpy | 1.23.5 (pinned; mlagents-envs requires <1.24) |
| opencv-python | 4.9.0.80 (pinned; newest OpenCV requires numpy 2) |
| stable-baselines3 | 2.3.2 (pinned; 2.9.2 requires torch >= 2.8) |
| gymnasium | 0.29.1 |
| mlagents-envs | 1.2.0.dev0 (installed from the `release_23` clone) |
| Pillow | installed (used by `scene_test.py`; confirm with `pip show pillow`) |
| ultralytics | 8.4.225 (pinned in `constraints.txt`; confirmed in `requirements.txt` and on Joon's Mac env) |
| Unity editor | 6000.3.29f1 (D-021) |
| com.unity.ml-agents (C#) | ____ (added from the same clone; paste the exact line from `Packages/manifest.json`, it may be a local `file:` path) |

Snapshot of the full set: `requirements.txt` in the repo root (made with `pip freeze`). Restore with `pip install -r requirements.txt` (torch needs `--index-url https://download.pytorch.org/whl/cu121`).

## Known harmless warnings
- A "Gym has been unmaintained since 2022 ..." message on import. Old `gym` comes in with mlagents-envs. Ignore it; our own code uses `import gymnasium as gym`.
- "Heuristic method called but not implemented" spam in the Unity Console when pressing Play WITHOUT Python. Expected: no Python connection, so the agent falls back to heuristic mode. `Heuristic()` is now implemented (arrow keys), so manual driving works in plain Play.
- Install every package with the shared pins: `pip install -c constraints.txt <package>` (e.g. `pip install -c constraints.txt ultralytics`). A plain `pip install` of ultralytics, stable-baselines3, or opencv-python pulls NumPy 2 / CPU-only torch / newer SB3 and breaks the set. On Windows, torch must also come from the cu121 index (see `constraints.txt`). Check with `pip check` and `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` after any install.

## Gotchas learned (read before running anything)
- YOLO: never train on Apple MPS (loss rises, mAP stays ~0.4); the `yolo/` scripts use CUDA, else CPU. Full-dataset training runs on a GCP T4 VM. Steps in `yolo/README.md`.
- Python sees the behavior as `Seeker?team=0` (ML-Agents appends `?team=<Team ID>`); `seeker_env.py` matches by prefix (D-031).
- The wrapper waits up to 180 s for Unity and prints "Waiting for Unity: press Play in the editor now..." (D-032). Default timeout (60 s) is too short.
- Press STOP in Unity between Python runs. Start Python first, press Play once after the "Waiting" line.
- `time_scale=20` made Unity freeze/time out after ~3,400 steps, twice (Day 3). Use 5. If freezes return, build a standalone Windows executable (see D-033).
- Don't edit scripts or touch the editor during a run (recompile kills Play mode).
- Re-running `train_ppo_a.py` creates a NEW untrained model and OVERWRITES `models/ppo_a_final.zip`. Copy it first (e.g. `copy models\ppo_a_final.zip models\ppo_a_v1.zip`).
- The Unity RNG is not seeded by `reset(seed=...)`, so runs are not reproducible by seed (matters for multi-seed evaluation later).
- The `Agent` object is an EMPTY object with no mesh. The yellow sphere in the top-down view is the SpectatorView marker; the red cylinder is the target (which jumps every episode by design).

## Unity scene and agent (as of Day 3)
- Behavior name `Seeker` (Behavior Type Default). Decision Requester period 1.
- **Actions:** 1 discrete branch of size 5: 0 stay, 1 forward (0.2 m), 2 back (0.2 m), 3 turn left (15 deg), 4 turn right (15 deg). Movement via `CharacterController.Move` (no Rigidbody).
- **Heuristic (manual control, plain Play only):** arrow keys (up/down = forward/back, left/right = turn), via the Input System inside `#if ENABLE_INPUT_SYSTEM`.
- **Vector observation (6 floats):** `[visible, xMin, yMin, xMax, yMax, dist/(3*roomHalf)]`.
  - bbox = screen-space AABB (viewport coords, y=0 at the BOTTOM) of the target renderer's bounds corners; zeros when the target is out of frame.
  - `visible` = bbox in frame AND one raycast from the camera to the bounds center hits the target.
  - dist = camera to bounds center, divided by `roomHalf * 3` (roomHalf = 4, so 0.087 is about 1 m). It is always reported, even when the target is not visible.
- **Camera sensor:** 320x320, RGB (not grayscale), "Runtime Camera Enable" OFF (D-023). Python receives obs shapes `[(1, 3, 320, 320), (1, 6)]` (CHW, floats 0-1). The wrapper currently ignores the image.
- **Episode:** `OnEpisodeBegin` randomizes target position (free spot via `CheckSphere`) and agent pose. Nothing in C# calls `EndEpisode()` or `AddReward()`. About 2 episode ends per 500 random steps were observed, consistent with a 200-step cap (from Unity Max Step or the wrapper's cap; the wrapper handles either; Max Step value still UNVERIFIED, low priority).
- **Not yet randomized:** lighting, textures, clutter, distractors, target variants. The target is still a placeholder red cylinder.
- Optional `SpectatorView.cs` (top-down camera + agent-view picture-in-picture, toggle with T key or `startOn` checkbox). See D-027, D-028. Draws a marker, path trail and view funnel on a "Spectator" layer (must be excluded from the sensor camera's and PiP camera's Culling Mask). Keep OFF for training and timing runs; ON for `play_ppo.py` and video.

## Python side (as of Day 3)
- `seeker_env.py`: `SeekerEnv(gym.Env)`. Observation: Box(6,) float32 clipped to [0,1] (the vector obs, found by shape). Action: Discrete(5). Reward A computed in Python from the observation. `terminated` is always False; `truncated` when Unity ends the episode or 200 steps pass. Info dict: `visible`, `area`, `dist`. Constructor args: `max_steps`, `time_scale`, `step_penalty`, `w_visible`, `w_area`. Running it directly does `check_env` (passes) plus 500 random steps.
- `train_ppo_a.py`: PPO MlpPolicy (n_steps 1024, batch 128, 10 epochs, gamma 0.99, ent_coef 0.01, lr 3e-4). `--baseline` = random policy only. Default run = train (`--steps`, default 100,000), save checkpoints every 20k to `models/`, save `models/ppo_a_final.zip`, then evaluate PPO vs random in the same session. Logs: `logs/ppo_a/progress.csv`, `logs/ppo_a_monitor.monitor.csv`. (Cosmetic: episode counter in the progress print may read "21/20".)
- `play_ppo.py`: loads a saved model (frozen, no learning) and runs it with real-time pacing for viewing/recording. Flags: `--model`, `--episodes`, `--delay`, `--stochastic`, `--random`. UNTESTED as of this update.

## Files in the project
- `seeker_env.py`, `train_ppo_a.py`, `play_ppo.py` (above).
- `scene_test.py`: Python-side sanity test (random actions, steps/sec, saves `frame_XXXX.png`). `smoke_test.py`: earlier 3DBall connection test.
- `SeekerAgent.cs` (Unity agent), `SpectatorView.cs` (optional debug cameras).
- `requirements.txt`, `.gitignore`, `PROJECT_BRIEF.md`, `STATE.md`, `DECISIONS.md`.
- `logs/`, `models/` (checkpoints ignored by git except `ppo_a_final.zip`).
- Run procedure: Unity scene loaded and NOT playing; in cmd with the venv active run `python <script>`; press Play when Python prints "Waiting for Unity"; press Stop in Unity when it finishes.

## What works
- venv, GPU torch, all pinned imports; `pip check` clean (re-confirm after any install).
- Python-to-Unity link, `check_env` passes on `SeekerEnv`.
- Reward-A PPO learns: see Measurements log. With the 6-float ground-truth observation the agent finds the target and keeps it in view in most episodes.
- Manual driving and SpectatorView overlays are consistent (yellow funnel matches the PiP camera; the earlier "mismatch" was a confusion between the target cylinder and the agent marker).

## What's broken / open issues
- In the PPO evaluation, 4 of 20 episodes had 0% visible steps (deterministic policy). Hypotheses: the policy gets stuck in a loop when the target is out of view (observation only changes via `dist`; no memory or direction), or the target is hidden behind an obstacle. Check with `play_ppo.py` (try `--stochastic` too).
- Evaluation is noisy: random-policy visible fraction measured 15.7% to 25.3% across 20-episode runs. Use at least 50 episodes (and several training seeds) for any reported table.
- Unity froze at `time_scale=20` (see Gotchas). Root cause not diagnosed; time_scale 5 avoids it.
- Caveats from D-024: bbox is loose (renderer bounds, not tight); visibility is a single center ray; bbox y-axis must be flipped when exporting YOLO labels (`y_yolo = 1 - y_unity`).

## Next tasks
1. Run `play_ppo.py` with SpectatorView ON; look at the 0%-visible episodes; record a short random-vs-PPO video for the writeup.
2. Dataset collection + YOLO fine-tune (CRITICAL PATH; the brief scheduled this for Day 2): per-episode randomization (light, textures, clutter, red distractors, target pose, extinguisher asset replacing the cylinder), export frames + YOLO labels (apply the y flip), split by scene, train in the background.
3. Measure steps/sec with YOLO inference per frame.
4. Reward B (YOLO confidence delta) + CNN/image observation (Stage 2). Consider frame stacking or previous-action input if PPO stalls on search behavior.
5. Proper reward-A evaluation: at least 50 episodes, a few training seeds, deterministic and stochastic; keep as the reference for the reward-hacking analysis.
6. If more speed is needed: 84x84 camera, parallel Unity instances (needs a built executable), YOLO every few steps.
7. Low priority: confirm Max Step on the Seeker component.

## Open questions
- Exact deadline date?
- Which fire-extinguisher dataset for the real-image eval (teammate to find and spot-check labels)?
- Which Unity asset for the extinguisher: free asset or built from primitives?
- Success thresholds (confidence 0.5 for 3 steps are provisional).
- Exact `time_scale` and steps/sec used for the Day 3 runs (fill in the Measurements log).

## Measurements log
| Date | Item | Result |
|---|---|---|
| Day 2 | steps/sec (no YOLO, 320x320 camera, time_scale 20, decision period 1) | 79 to 85 (unchanged with quality_level=0 and target_frame_rate=-1, so the limit is the Python-Unity round trip) |
| Day 3 | steps/sec via `seeker_env.py` (random, 500 steps, time_scale 20) | 94.5 |
| Day 3 | steps/sec at time_scale 5 | ____ |
| Day 3 | random policy, 500 steps: fraction visible; episode ends | 20.4%; 2 |
| Day 3 | random policy, 20 episodes (baseline run): return / visible / steps to first visible / episodes with a sighting | 1.41 / 25.3% / 75.1 / 75% |
| Day 3 | PPO reward A, ____ steps (default 100,000; confirm), 20 eval episodes, deterministic: return / visible / steps to first visible / episodes with a sighting | 14.81 / 71.9% / 53.4 / 80% |
| Day 3 | random policy, same session, 20 episodes: same four metrics | 0.42 / 15.7% / 121.4 / 50% |
| | steps/sec (with YOLO) | |
| | detector mAP@0.5 (synthetic held-out) | |
| | detector mAP@0.5 (unseen light/background) | |
| | detector mAP@0.5 (real images) | |

## Session log
- Planning session: compressed 7-day schedule, target object, reward variants, scope cuts. Drafted PROJECT_BRIEF.md, STATE.md, DECISIONS.md.
- Day 1: set up Python environment with venv on Windows. Hit and fixed dependency conflicts (NumPy 2 vs mlagents-envs, OpenCV 5 vs NumPy 1.23, CPU-only torch replacing the CUDA build, then SB3 2.9.2 vs torch 2.2.1). Switched to Unity 6000.3.29f1. 3DBall opened and ran.
- Day 2: built the Seeker scene (room, agent with camera sensor, obstacles, placeholder target). Confirmed the Python link with `scene_test.py`; verified observations change, measured ~80 steps/sec. Clarified that "Runtime Camera Enable" is a stock ML-Agents option and that the low Game-view frame rate is a display artifact. Reviewed `SeekerAgent.cs` (see D-024, D-025). Added optional `SpectatorView.cs` for benchmarking/demos (D-027).
- Day 3: debugged the SpectatorView "mismatch" (no bug: the red cylinder is the target, the yellow sphere is the agent marker, the Agent object has no mesh). Added `Heuristic()` for arrow-key driving (first attempt failed with CS0115 because the method was outside the class). Wrote `seeker_env.py` and `train_ppo_a.py`. Errors hit and fixed: no "Waiting for Unity" text and 60 s timeout (added print and `timeout_wait=180`); `RuntimeError: Behavior 'Seeker' not found. Available: ['Seeker?team=0']` (prefix match); `UnityCommunicatorStoppedException: Communicator has exited` and `UnityTimeOutException` around episode 17 of the random baseline at `time_scale=20` (lowering the time scale fixed it). `check_env` passed. Reward-A PPO run: 71.9% visible vs 15.7% for random. Wrote `play_ppo.py` (untested), set up git (D-037), updated docs.