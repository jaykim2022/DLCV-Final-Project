# STATE (update at the end of every session)

**Last updated:** 2026-12-09. Stage 2 is DONE: reward B (YOLO-only observation) trained and evaluated; it beats random/static and matches or beats the ground-truth reward-A policy. Remaining work is presentation prep (videos, table, slides) plus optional extras.
**Presentation:** about 2026-12-10 per earlier notes (confirm with the user). Priority now: commit, record demo videos, build the results table, assemble slides. Optional, in this order: demo-room generalization test, reward C, extra seeds.
**Repo:** `main`. Last confirmed commit `baa728a`; many later changes are probably UNCOMMITTED (new `SeekerAgent.cs`, `seeker_env_b.py`, `train_ppo_b.py`, `yolo_in_loop_test.py`, demo scripts, models, logs, scene edits, docs). Run `git status`, then commit and push. Add `yolo_test_frames/`, `demo_videos/`, `*.mp4` to `.gitignore`.

## Division of labor (important for a new Claude session)
- **User (Jay):** Unity scene, ML-Agents link, Gymnasium wrappers, PPO/agent, YOLO-in-the-loop integration, evaluation, demo.
- **Teammates:** dataset kit (`DatasetCapture.cs`, `check_labels.py`, `prepare_dataset.py`), the 4,800-frame dataset, YOLO training/evaluation (`yolo/` folder), real-image eval set (pending), figures, writeup.
- **Interface:** `yolo/detector.py` (`Detector`) returns `[conf, cx, cy, w, h]` (normalized, zeros if nothing). Weights: `yolo/weights/yolo_full_v1_best.pt`.

## Working preferences (follow these)
- Every code change: say exactly which file, what to replace (or "replace the whole file"), and give exact cmd commands. Windows, cmd, venv active, run from the repo root.
- RTX 3060 12 GB: mind training time. User pastes trimmed logs.
- Never run a plain `pip install` of ultralytics/opencv/stable-baselines3; never `pip install -r` a teammate's requirements. After any install: `pip check` and `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## Quick summary for a new Claude session
Unity (URP, 6000.3.29f1) scene "Seeker" (`unity/Assets/Scenes/SampleScene.unity`): CharacterController agent with a 320x320 camera, 3 cube obstacles, real extinguisher target. Each episode randomizes obstacles, light and target yaw (mirrors the dataset kit); the agent cannot move closer than 0.8 m to the target. Python drives it via `mlagents-envs`. Two environments: `SeekerEnv` (Stage 1: 6-float ground-truth observation, reward A) and `SeekerEnvB` (Stage 2: frozen-YOLO features + previous action, 4 stacked frames = 40 floats, reward B/C; ground truth only in `info`). PPO (SB3 MlpPolicy, 100k steps) results over 50 eval episodes: random 15% of steps detected, static 12%, PPO-A 94.3%, **PPO-B 95.9% (GT visible 92.0%, mean conf 0.879, false hits 4.0%)**.

## Locked decisions (details in DECISIONS.md)
- Target: fire extinguisher, floor-standing only (D-045). 5 discrete actions; PPO via SB3; YOLOv8n frozen.
- Reward A (D-030) = -0.01 + visible * (0.05 + 1.0 * bbox_area). Reward B (D-052) = conf_t - conf_{t-1} - 0.01 (+ optional `w_conf`, `w_center`).
- `time_scale` 5 (D-033). Spawning/bounds (D-038). Randomization (D-047). Min approach distance 0.8 m (D-051).
- Headline metrics: fraction of steps detected and GT visible, mean conf, false hits, steps to first detection (D-053). The 3-step "success" metric is too lenient and is not the headline.
- Dataset not in git (D-043).

## Environment / versions (KNOWN-GOOD, do not upgrade)
| Component | Version |
|---|---|
| OS / shell | Windows, cmd (`.venv\Scripts\activate.bat`) |
| GPU | RTX 3060 12 GB |
| Python | 3.10.x |
| torch / torchvision | 2.2.1+cu121 / 0.17.1 |
| numpy / opencv-python | 1.23.5 / 4.9.0.80 |
| stable-baselines3 / gymnasium | 2.3.2 / 0.29.1 |
| mlagents-envs | 1.2.0.dev0 (`release_23` clone) |
| ultralytics | 8.4.225 (`pip check` clean) |
| protobuf | 3.20.3 (teammate's `constraints.txt`) |
| Unity | 6000.3.29f1, URP |
| com.unity.ml-agents (C#) | ____ (GitHub link in `unity/Packages/manifest.json`; paste exact line) |

`constraints.txt` (teammate) = shared pins; `requirements.txt` = freeze snapshot. matplotlib and pandas are available (used by `make_results_table.py`).

## Known harmless warnings
"Gym has been unmaintained" on import; Heuristic spam when pressing Play without Python.

## Gotchas learned
- Behavior name appears as `Seeker?team=0` (prefix match). Press Play only after "Waiting for Unity..." prints; press Stop between runs. `time_scale=20` froze Unity; use 5.
- Don't edit scripts or the editor during a run.
- `train_ppo_a.py` overwrites `models/ppo_a_final.zip`; copy first. `train_ppo_b.py --tag X` writes `models/ppo_X_final.zip` (tag in filename, so runs don't collide).
- Unity RNG is not seeded; runs are not reproducible by seed.
- Inspector wiring on the Agent's Seeker Agent: Obstacle Mask = `Obstacle` layer; Target = extinguisher; Obstacles = the 3 cubes (on the `Obstacle` layer); Floor, Walls, Main Light assigned; Distractors and Train Materials EMPTY; Min Approach Dist 0.8.
- **Culling masks:** the sensor camera, the PiP camera and the top-down camera must all render the `Obstacle` layer; only the sensor and PiP cameras must NOT render the `Spectator` layer. The user fixed the top-down view (cubes were invisible there). It is UNVERIFIED whether the sensor camera ever lacked `Obstacle`; the data suggest it did not (random policy: YOLO-detected 15.0% vs GT visible 12.1%). Confirm by viewing a saved sensor frame.
- Do NOT edit `DatasetCapture.unity`; copy/paste objects between scenes and choose "Don't Save" for her scene. Do NOT use "Convert All Built-in Materials". Datasets stay out of git and out of `Assets/`.
- Scripts using `yolo` must run from the repo root. Detector default `conf=0.25` is overridden to 0.001 in `SeekerEnvB`. ultralytics treats numpy frames as BGR; `Detector` handles it.
- Metric caveats: `train_ppo_a.py`'s built-in eval counts non-sighted episodes differently for "steps to first visible"; use `eval_policies.py` or `train_ppo_b.py --eval-only` numbers. Reward-B returns are not comparable across policies (they telescope to final conf minus start conf minus step cost).

## Repo layout
- Root: `seeker_env.py`, `seeker_env_b.py`, `train_ppo_a.py`, `train_ppo_b.py`, `eval_policies.py`, `inspect_dataset.py`, `yolo_in_loop_test.py`, `make_demo_video.py`, `make_results_table.py`, `play_ppo.py` (works for reward-A models only; reported to run with SpectatorView), `scene_test.py`, `smoke_test.py`, `constraints.txt`, `requirements.txt`, the three MD files, `PRESENTATION_OUTLINE.md`, `models/`, `logs/`, `demo_videos/`.
- `yolo/` (teammate): `train.py`, `evaluate.py`, `analyze.py`, `detector.py`, `device.py`, `weights/yolo_full_v1_best.pt`, `README.md`. `dataset/` (teammate; exact path UNVERIFIED).
- Unity project in `unity/`: `Assets/Scenes/SampleScene.unity` (Seeker), `Assets/Scripts/SeekerAgent.cs`, `SpectatorView.cs`, `Assets/DatasetCapture/DatasetCapture.cs`, `Assets/Scenes/DatasetCapture.unity` (teammate), `Assets/AK STUDIO ART/Fire Extinguisher/`, `Assets/Materials/Extinguisher.mat`.

## Unity scene and agent
- Behavior `Seeker`, Decision Requester period 1. Actions (1 discrete branch of 5): stay, forward 0.2 m, back 0.2 m, turn left 15 deg, turn right 15 deg.
- Vector obs (6 floats): `[visible, xMin, yMin, xMax, yMax, dist/(3*roomHalf)]` (bbox = union of all target renderers' bounds; `visible` = in frame AND center ray hits the target). Image obs `(3,320,320)` CHW float 0-1.
- Camera: local pos (0, 0.4, 0.2), FOV 60 (vertical), near 0.3. `minApproachDist` 0.8 m blocks forward/back moves that bring the camera closer to the target (moving away always allowed; turning can still shave about 0.2 m).
- Per-episode randomization (toggles in Inspector): obstacle scale 0.6-1.8, height 0.8-2.5, yaw, color; light intensity 0.3-1.6, low-saturation color, pitch 20-80, yaw 0-360; target yaw; materials (pool empty = off); distractors moved, never recolored (list empty). Order: obstacles, light, materials, target (rejected if overlapping `Obstacle` layer), agent (rejected if overlapping or within 1.0 m of target).
- Episode cap 200 steps. `SpectatorView.cs`: top-down + PiP + marker/trail/funnel; `Start On` checkbox or T key; keep OFF for training/timing.

## Python side
- `seeker_env.py` (`SeekerEnv`, Stage 1). `train_ppo_a.py`: PPO MlpPolicy (n_steps 1024, batch 128, 10 epochs, gamma 0.99, ent_coef 0.01, lr 3e-4), `--steps`, `--baseline`, `--eval-episodes`.
- `seeker_env_b.py` (`SeekerEnvB`, Stage 2): obs = last 4 frames x [conf, cx, cy, w, h, previous-action one-hot(5)] = 40 floats; `info` carries ground truth (`visible`, `area`, `dist`, `gt_obs`) plus `conf`, `success`; exposes `last_frame`, `last_feats`. Args: `w_delta`, `w_conf`, `w_center`, `step_penalty`, `conf_floor` 0.001, `success_conf` 0.5, `success_steps` 3, `stack` 4. Smoke test: `python seeker_env_b.py`.
- `train_ppo_b.py`: train (`--steps`, `--tag`, `--w-conf`, `--w-center` >0 = reward C) or `--eval-only --policy random|static|ppo_a|ppo_b --model ... --tag ...` (writes `logs/evalB_<tag>.csv`; metrics: return, gt_visible_frac, detected_frac, mean_conf, mean_conf_when_gt_visible, false_hit_frac, success, steps_to_first_detection).
- `eval_policies.py` (Stage 1 env, ground-truth metrics only), `yolo_in_loop_test.py` (speed + confidence check), `inspect_dataset.py`.
- `make_demo_video.py`: records mp4s to `demo_videos/` (agent POV + YOLO box + confidence strip); `--model` or `--random`, `--episodes`, `--fps`, `--out`. `make_results_table.py`: reads `logs/evalB_<tag>.csv` (default tags random, static, a_v4, b1) and writes `results_table.md` and `results_bars.png`.

## Detector (teammate's README)
YOLOv8n, single class, 4,622 train / 713 val at 320x320, `imgsz=320`, 50 epochs. mAP50: 1.000 (test), 0.985 (distorted), 0.999 (unseen dark); mAP50-95: 0.880 / 0.742 / 0.825. All in-domain (same simulated room). Labels are amodal; high confidence on heavily occluded targets (reward-hacking risk). Training views covered 0.8-5 m, aimed within +/-25 deg of the target.

## What works
Spawn fix, extinguisher swap, randomization, min approach distance, YOLO in the loop (about 51 steps/s with YOLO every step), reward A and reward B training, a shared evaluation harness, and the Stage 2 results below.

## Open issues / caveats
- One training seed, 50 eval episodes, one world. Differences between A and B are suggestive only. B > A is unexpected; untested hypothesis: B's observation has memory (stack + previous action) and A's does not.
- GT "visible" is a single center ray, so "false hits" (conf >= 0.5 while GT not visible) are partly a ground-truth artifact.
- Detector evaluated only in-domain; real-image eval pending (teammates). Material pool and red distractors not matched to the dataset (teammate input pending).
- The "success" metric (conf >= 0.5 for 3 steps) is too easy (random policy 70%). Not used as headline.
- Reward C, extra seeds and the detector-data ablation were not done.
- Unity froze at `time_scale=20` (undiagnosed).

## Next tasks (in order)
1. Commit and push; update `.gitignore`.
2. Confirm cubes appear in a sensor frame (view a frame from the demo video).
3. Record `demo_ppo_b.mp4` and `demo_random.mp4`; run `python make_results_table.py`; build slides from `PRESENTATION_OUTLINE.md`.
4. Optional: demo-room generalization test (duplicate the scene, add red distractors on the `Obstacle` layer and in the Distractors array, evaluate with `--tag b1_demoroom`); reward C run (`--tag c1 --w-center 0.05`, about 37 min); extra seeds for B; stricter success metric flag.
5. Teammates: real-image eval numbers, `trainMaterials`, distractor list.

## Measurements log
| Date | Item | Result |
|---|---|---|
| Day 2-3 | steps/sec, no YOLO, time_scale 20 | 79 to 95 |
| 2026-12-07 | PPO training speed (100k steps, no YOLO) | 72 fps, 1375 s |
| 2026-12-07 | fixed-world refs, 50 eps, GT visible: random / static / PPO-A (`ppo_a_v2_fixedspawn`) | 11.0% / 18.0% / 91.4% (superseded) |
| 2026-12-08 | steps/sec randomized world: no YOLO / YOLO every step (detector mean 9.9 ms, p95 15.3 ms) | 84.4 / 51.2 |
| 2026-12-08 | YOLO on agent frames, conf floor 0.001 (300 random steps) | detections 15.3% of frames; mean conf 0.741 when GT visible; 0.000 when not |
| 2026-12-08 | randomized world (no approach limit), PPO-A `ppo_a_v3_randworld`, 50 eps: GT visible, sighting | 82.0% (std 33%), 90% (agent hugged the target; superseded) |
| 2026-12-09 | **Stage 2 evaluation, 50 eps, deterministic, randomized world + 0.8 m approach limit** | see next rows |
| | Random (`logs/evalB_random.csv`) | return -1.97, GT visible 12.1%, detected 15.0%, mean conf 0.134, conf when GT visible 0.681, false hits 5.0%, success 70%, first detection 55.0 (35/50 eps) |
| | Static (`evalB_static.csv`) | return -2.00, GT visible 10.0%, detected 12.0%, mean conf 0.109, 0.547, false hits 6.0%, success 12%, first detection 1.0 (6/50) |
| | PPO-A (`ppo_a_v4_approach.zip`, `evalB_a_v4.csv`; 20-ep built-in eval: PPO return 60.93, visible 78.1%, sighting 85%) | return -1.31, GT visible 83.5%, detected 94.3%, mean conf 0.781, 0.800, false hits 12.7%, success 100%, first detection 8.8 (50/50) |
| | **PPO-B (`ppo_b1_final.zip`, `evalB_b1.csv`)** | return -1.215, GT visible 92.0%, detected 95.9%, mean conf 0.879, 0.916, false hits 4.0%, success 100%, first detection 9.28 (50/50) |
| | detector mAP50 (teammate): test / distorted / unseen dark | 1.000 / 0.985 / 0.999 |
| | detector mAP50 (real images) | pending |

## Session log
- Planning; Day 1 environment; Day 2 Seeker scene and Python link; Day 3 wrapper, reward-A PPO, git.
- 2026-12-07: spawn-bug fix, evaluation harness, dataset kit review (640x480 vs 320x320 mismatch resolved), merged `yolo-training` PR.
- 2026-12-08: extinguisher swap, randomization, YOLO in the loop (51 steps/s), randomized-world reference.
- 2026-12-09: found the reward-A "hugging" behavior (min approach distance), Stage 2 env/training/eval harness, reward-B results, spectator culling-mask fix, demo/video/table scripts, presentation outline, docs update.