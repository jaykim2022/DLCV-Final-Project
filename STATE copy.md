# STATE (update at the end of every session)

**Last updated:** 2026-12-07. Reward-A PPO is DONE and re-validated after the spawn fix. Teammates delivered a labeled dataset (4,800 images) and are working on the YOLO model. A camera-resolution mismatch between the dataset (640x480) and the agent (320x320) was found and a fix requested (see "Dataset" below).
**Presentation:** in about 3 days from 2026-12-07 (about 2026-12-10). Deadline otherwise flexible. Priority is a working end-to-end result, not polish. Cut order if short on time: ablations, then reward C, then extra seeds.
**Current phase:** Phase 1 (simulator + reward A) DONE. Next: align Seeker scene with the dataset (extinguisher asset, randomization, matching camera), YOLO-in-the-loop plumbing, reward B + image observation.
**Repo / last commit:** 0147992 plus one later commit that replaced the local ML-Agents path i| 2026-12-07 | steps/sec with YOLO (stock yolov8n.pt, imgsz 320, default flags, random actions, `yolo_timing.py`) | Unity only 87.3; YOLO only 125.1 inf/s (8.0 ms); combined, YOLO every step, 52.4 (100k steps about 32 min, before PPO update cost) |n `Packages/manifest.json` with a GitHub link (so teammates can open the project). Hash: run `git rev-parse --short HEAD`. UNCOMMITTED at time of writing: the new `SeekerAgent.cs` (spawn fix), `eval_policies.py`, `inspect_dataset.py`, the cosmetic counter fix in `train_ppo_a.py`, updated MD files. Commit them.

## UPDATE 2026-12-07 (later session): dataset checked, YOLO timing done
(Supersedes conflicting lines above and below until this file is next consolidated.)

**Dataset (inspect_dataset.py on `C:\Users\user\Desktop\yolo_dataset_v1`):** 7,243 images, ALL 320x320, 0 missing label files. The 640x480 mismatch (D-042) is resolved on image size.
| Folder | Images | Empty-label (negatives) |
|---|---|---|
| train | 4,622 | 557 |
| val | 713 | 79 |
| test | 717 | 97 |
| test_distorted | 717 | 97 |
| test_unseen | 474 | 50 |
Still UNVERIFIED: that the capture camera is 60 deg vertical FOV and height 0.4 m (only the size was checked); whether YOLO training has started and when weights arrive; why train (4,622) exceeds 70% of about 4,800 base frames (probably distorted copies mixed in; ask).

**YOLO plumbing (D-046, D-047):** ultralytics 8.4.225 is installed. New standalone script `yolo_timing.py` (repo root) uses the low-level `mlagents-envs` API, not `seeker_env.py`. Flags: `--weights`, `--steps`, `--time-scale`, `--imgsz`, `--conf`, `--yolo-every`, `--half`. Results are in the Measurements log: combined 52.4 steps/s with YOLO every step (100k steps about 32 min before PPO update cost). The stock `yolov8n.pt` found COCO objects in 226 of 500 frames (conf >= 0.05, max 0.63); this is meaningless for the extinguisher. Saved `yolo_timing_frame.png` and `yolo_timing_frame_annotated.png` in the repo root; visual check of colors/orientation not yet reported.

**New gotchas:**
- Ultralytics treats numpy frames as BGR. Unity gives CHW float 0-1 RGB, so convert to HWC uint8 AND reverse the channels. This corrects "RGB" in Next task 3 below.
- Do not pass `half=...` to `model.predict` (deprecated, prints a warning on every call). Use `quantize=16` only if FP16 is ever wanted.
- The first run of `yolo_timing.py` downloaded `yolov8n.pt` into the repo root; do not commit it (add to `.gitignore`, along with the two `yolo_timing_frame*.png` files).

**Requested from teammates (team meeting):** interim `best.pt` (YOLOv8n, single class, imgsz 320, plain `.pt`) plus their Ultralytics version; confirmation of camera FOV/height/pitch; extinguisher prefab (name, renderer count, scale, pivot, committed with `.meta`) and `DatasetCapture.cs`; randomization ranges and held-out materials; mAP on test/test_distorted/test_unseen, per-occlusion accuracy, typical true-positive confidence and false-positive rate on negatives; what the distortions are; real-image eval set choice.

**Next tasks (supersedes the list further down):**
1. Commit current code and docs (add `yolo_timing.py`; ignore `yolov8n.pt` and the two PNGs). Run `pip check` and confirm numpy 1.23.5 and opencv 4.9.0.80.
2. Stage 2 wrapper per D-048 (needs `seeker_env.py` and `train_ppo_a.py` shared with Claude).
3. Port the randomization and extinguisher prefab into the Seeker scene once the teammates' info arrives.
4. Swap in the teammates' weights (one path); set thresholds from their confidence stats (D-012 is still provisional).
5. Evaluation: PPO vs random vs static, 50+ episodes, logging ground-truth visibility next to YOLO confidence.
6. Presentation video with `play_ppo.py` (untested).

## Division of labor (important for a new Claude session)
- **User (Jay):** Unity scene, ML-Agents link, Gymnasium wrapper, PPO/agent, YOLO-in-the-loop integration, evaluation harness.
- **Teammates:** dataset generation kit (Unity), labeled dataset, YOLO fine-tuning and detector evaluation, real-image eval set, figures/writeup. Jay does NOT yet have the trained YOLO weights.
- **Interface contract with the YOLO owner (proposed, confirm):** single class (fire extinguisher), trained and run at `imgsz=320`, weights delivered as one `.pt` file, path configurable in our code. Until the weights arrive, use stock `yolov8n.pt` as a placeholder for plumbing and speed tests only (it will not detect extinguishers well).

## Working preferences (follow these)
- For every code change: say exactly which file, what to replace (or "replace the whole file"), and give exact cmd commands to run. Windows, cmd, venv.
- RTX 3060 12 GB: be mindful of training time. Paste trimmed logs (last ~30 lines).
- Do not run a plain `pip install` of ultralytics/opencv/stable-baselines3 (breaks pins). Give a safe sequence and re-check `pip check` + `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## Quick summary for a new Claude session
Unity scene "Seeker": a room with a CharacterController agent (camera sensor 320x320 RGB), three cube obstacles (now on an `Obstacle` layer), and a red cylinder placeholder target. Python (`mlagents-envs`, low-level API) drives it through our Gymnasium wrapper `seeker_env.py` (`SeekerEnv`). Rewards are computed in Python. PPO (SB3 MlpPolicy) trained on the 6-float ground-truth observation with reward A reaches ~91% visible steps vs ~11% random and ~18% static (50 eval episodes each) after fixing a spawn bug. No YOLO, CNN observation, or reward B/C yet. The detector dataset exists (teammates) but was rendered at 640x480 from a separate capture scene; a 320x320 regeneration was requested.

## Locked decisions (details in DECISIONS.md)
- Target: fire extinguisher; indoor room; low-poly with heavy randomization
- 5 discrete actions; PPO via Stable-Baselines3; YOLOv8n frozen during PPO
- Rewards A/B/C all computed in Python (D-025). Reward A = -0.01 + visible * (0.05 + 1.0 * bbox_area), no success termination (D-030)
- Python env: venv, Windows, cmd; only `mlagents-envs` from the ML-Agents clone
- `time_scale` 5, not 20 (D-033)
- Spawn logic uses an `Obstacle` layer mask and multi-renderer bounds (D-038)
- Dataset kept OUT of git, outside the Unity `Assets/` folder (D-043)
- Detector/agent camera must match: 320x320, 60 deg vertical FOV, height 0.4 (D-042)

## Environment / versions (KNOWN-GOOD, do not upgrade)
| Component | Version |
|---|---|
| OS / shell | Windows, cmd (activate with `.venv\Scripts\activate.bat`) |
| GPU | RTX 3060 12 GB, driver shows CUDA 13.3 (fine for cu121 wheels) |
| Python | 3.10.x (confirm patch with `python --version`) |
| torch | 2.2.1+cu121 (`torch.cuda.is_available()` True) |
| torchvision | 0.17.1 (cu121) |
| numpy | 1.23.5 (pinned; mlagents-envs requires <1.24) |
| opencv-python | 4.9.0.80 (pinned) |
| stable-baselines3 | 2.3.2 (pinned; 2.9.2 requires torch >= 2.8) |
| gymnasium | 0.29.1 |
| mlagents-envs | 1.2.0.dev0 (from the `release_23` clone) |
| Pillow | installed (confirm with `pip show pillow`) |
| ultralytics | 8.4.225 (already installed in the venv; numpy/opencv pins not re-checked with `pip check` since) |
| Unity editor | 6000.3.29f1 (D-021) |
| com.unity.ml-agents (C#) | ____ (now a GitHub link in `Packages/manifest.json`; paste the exact line) |

Snapshot: `requirements.txt` (made with `pip freeze`). Restore with `pip install -r requirements.txt` (torch needs `--index-url https://download.pytorch.org/whl/cu121`).

## Known harmless warnings
- "Gym has been unmaintained since 2022 ..." on import (old `gym` via mlagents-envs). Ignore.
- "Heuristic method called but not implemented" spam when pressing Play without Python (older message; `Heuristic()` is implemented now with arrow keys).

## Gotchas learned (read before running anything)
- Python sees the behavior as `Seeker?team=0`; `seeker_env.py` matches by prefix (D-031).
- The wrapper waits up to 180 s and prints "Waiting for Unity: press Play in the editor now..." Press Play only after that line; press Stop in Unity between runs.
- `time_scale=20` froze Unity after ~3,400 steps (twice). Use 5. If freezes return, build a standalone Windows executable (D-033).
- Don't edit scripts or touch the editor during a run (recompile kills Play mode).
- Re-running `train_ppo_a.py` creates a NEW model and OVERWRITES `models/ppo_a_final.zip`. Copy first. Current good model is backed up as `models/ppo_a_v2_fixedspawn.zip` (trained after the spawn fix). `models/ppo_a_v1_oldspawn.zip` (if it exists) is from before the fix; do not use it for reported results.
- Unity RNG is not seeded by `reset(seed=...)`, so runs are not reproducible by seed.
- The `Agent` object is an EMPTY object (no mesh). The yellow sphere in the top-down view is the SpectatorView marker; the red cylinder is the target.
- After changing `SeekerAgent.cs`, set **Obstacle Mask** on the Agent's Seeker Agent component to the `Obstacle` layer (Inspector). If it is empty, the script logs a warning and spawning ignores obstacles.
- Do NOT put the dataset inside Unity's `Assets/` folder (Unity would import every image and become very slow). See D-043.

## Unity scene and agent (as of 2026-12-07)
- Behavior name `Seeker`. Decision Requester period 1.
- **Actions:** 1 discrete branch of size 5: 0 stay, 1 forward (0.2 m), 2 back (0.2 m), 3 turn left (15 deg), 4 turn right (15 deg). `CharacterController.Move`.
- **Vector observation (6 floats):** `[visible, xMin, yMin, xMax, yMax, dist/(3*roomHalf)]`. bbox = screen-space AABB (viewport coords, y=0 at BOTTOM) of the **union of all target renderers' bounds** (changed from first renderer only, D-038). `visible` = bbox in frame AND one raycast from camera to bounds center hits the target. `dist` always reported.
- **Spawning (D-038):** `PlaceTarget` samples up to 50 positions and rejects any where `Physics.CheckBox` on the target bounds (+0.1 m) overlaps the `Obstacle` layer; `FreeAgentSpot` rejects positions overlapping obstacles (sphere radius `agentRadius` 0.4) or closer than `minStartDist` (1.0 m) to the target. `Physics.SyncTransforms()` is called after moves. Warnings "could not find a free target spot" are logged if placement fails. Target is floor-only; wall-mounted placement not implemented.
- **Agent camera (verified from Inspector):** local position (0, 0.4, 0.2), rotation 0, FOV 60 (vertical, Physical Camera OFF), near 0.3, far 1000. Camera Sensor: 320x320, RGB, no grayscale. (User reported Scale as 0 for all; that is probably a typo for 1; UNVERIFIED.) The dataset script reads the agent camera's world-space Y for height.
- **Camera sensor:** "Runtime Camera Enable" OFF (D-023). Python gets obs shapes `[(1,3,320,320), (1,6)]`. Wrapper ignores the image for now.
- **Episode:** 200-step cap. Nothing in C# calls `EndEpisode()` or `AddReward()`.
- **Not yet in the Seeker scene:** lighting randomization, textures/materials, obstacle resizing/recoloring, distractors, extinguisher asset, target rotation, wall-mounted variant. (Teammate's capture script does these for the dataset; the agent's world should be brought in line, see Next tasks.)
- Optional `SpectatorView.cs` (T key or `startOn`); keep OFF for training/timing (D-027, D-028).

## Python side
- `seeker_env.py`: `SeekerEnv(gym.Env)`. Obs Box(6,) float32; Discrete(5); reward A in Python; truncation-only episode ends; info: `visible`, `area`, `dist`. Constructor args: `max_steps`, `time_scale`, `step_penalty`, `w_visible`, `w_area`. Running directly does `check_env` + 500 random steps.
- `train_ppo_a.py`: PPO MlpPolicy (n_steps 1024, batch 128, 10 epochs, gamma 0.99, ent_coef 0.01, lr 3e-4); `--steps` (default 100,000), `--baseline`, `--eval-episodes` (default 20). Checkpoints every 20k to `models/`; final `models/ppo_a_final.zip`; logs `logs/ppo_a/progress.csv`. Episode counter cosmetic fix: print `len(rows)` not `len(rows)+1` (apply if not already).
- `eval_policies.py` (NEW): `--policy random|static|ppo`, `--model`, `--episodes` (default 50), `--stochastic`, `--tag`. Writes `logs/eval_<name>.csv` (return, visible_frac, steps_to_first_visible, any_sighting) and prints a summary line. Static = always action 0.
- `inspect_dataset.py` (NEW): `python inspect_dataset.py <dataset_root>`; prints image count, size histogram, and per-folder counts of empty/missing labels.
- `play_ppo.py`: loads a saved model and runs it with pacing for viewing/recording; flags `--model`, `--episodes`, `--delay`, `--stochastic`, `--random`. UNTESTED.
- `scene_test.py` (random actions, steps/sec, saves `frame_XXXX.png`), `smoke_test.py` (old 3DBall test).

## Dataset (teammates' kit; Jay has the dataset via Google Drive link and the kit via GitHub)
- Kit (per teammate README): `DatasetCapture.cs` (Unity; copy at `Assets/DatasetCapture/DatasetCapture.cs`, used in a separate scene `Assets/Scenes/DatasetCapture.unity` with a `CaptureCamera`), `check_labels.py`, `prepare_dataset.py`. Exact repo paths UNVERIFIED (README says `unity/` and `python/` folders; Jay said they are in a "dataset folder").
- Generation plan from README: main set 400 layouts x 12 views = about 4,800 frames; unseen-conditions set 40 layouts (seed 100000, held-out materials); split by layout 70/15/15 with distortions added by `prepare_dataset.py`; optional real-photo set. Frames with under 5% visible are saved as negatives. Labels cover the target's full extent clipped to image edges, even when occluded. `split_meta.csv` has per-frame occlusion level for per-occlusion accuracy. The README states `DatasetCapture.cs` was not compiled when written; whether it ran as-is is UNVERIFIED.
- The script's capture settings (from Jay's grep): `width=640`, `height=480`, FOV copied from the agent camera (60), camera height from the agent camera, pitch jitter +/-5 deg, random yaw offsets, target random position and yaw on the floor, obstacles resized (height 0.8 to 2.5 default) and recolored, light direction randomized (pitch 20 to 80, yaw 0 to 360), plus an occlusion-bin sampler that places a box in front of the target.
- **MISMATCH FOUND:** dataset images are 640x480 (4:3) with 60 deg vertical FOV (about 75 deg horizontal); the agent sees 320x320 (1:1) at 60 deg vertical. Different framing and target scale. Requested fix (D-042): teammate sets `CaptureCamera` Width=320, Height=320 in the Inspector, regenerates main + unseen sets, reruns `prepare_dataset.py`, trains YOLO with `imgsz=320`. STATUS: requested/proposed; whether done is UNKNOWN. Whether YOLO training has started is UNKNOWN.
- Jay should run `inspect_dataset.py` on the downloaded dataset (output not yet seen).
- Jay's local dataset path is NOT in git (D-043); suggested location `C:\data\yolo_dataset`.

## What works
- venv, GPU torch, pinned imports; Python-to-Unity link; `check_env` passes.
- Reward-A PPO learns and is validated after the spawn fix (table below). Training took about 23 min for 100k steps (72 fps).
- Evaluation harness (`eval_policies.py`) works for random/static/ppo.

## What's broken / open issues
- Resolved: the old 4-of-20 zero-visibility PPO episodes were mostly caused by targets spawning inside obstacles (fixed in D-038). After the fix, 100% of PPO eval episodes have a sighting; the weakest episode was 12% visible. Memory/recurrent policy is not needed for reward A with ground-truth observations.
- Detector/agent distribution gap: the Seeker scene still has a fixed 3-cube layout, no lighting/material randomization, no distractors, and a cylinder target.
- Unity froze at `time_scale=20` (root cause undiagnosed; time_scale 5 avoids it).
- D-024 caveats: bbox is loose (renderer bounds); visibility is one center ray; y-axis flip for YOLO labels (`y_yolo = 1 - y_unity`) if we ever export labels from the Seeker scene.
- No YOLO in the loop; throughput with YOLO unknown.
- Unity RNG unseeded: multi-seed evaluation is not reproducible by seed. (Optional fix: pass a seed via EnvironmentParameters and call `Random.InitState`.)

## Next tasks (in order)
1. Commit current code and docs. Download the dataset to a folder OUTSIDE the repo (or an ignored `data/` folder), run `inspect_dataset.py`, confirm the image size (target 320x320) with the teammates.
2. Upload/read `DatasetCapture.cs` and port the randomization into the Seeker scene: extinguisher prefab (needs: prefab name, renderer count), light randomization, obstacle size/color, materials, red distractors, target yaw, optional wall-mounted variant. Keep the `Obstacle` layer logic. Make the agent's rendered world match the detector's training world.
3. YOLO-in-the-loop plumbing with stock `yolov8n.pt` as placeholder: frame conversion (CHW float 0-1 to HWC uint8 RGB), inference at 320, measure steps/sec. Swap in teammates' weights later (one path).
4. Stage 2 wrapper: Dict observation (84x84 image + YOLO features `[conf, x, y, w, h]`), SB3 `MultiInputPolicy`, reward B (confidence delta minus step penalty), then reward C if time.
5. Evaluation: PPO vs random vs static, 50+ episodes, log ground-truth visibility next to YOLO confidence (needed for the reward-hacking analysis). Reward A numbers below are the reference.
6. Presentation material: run `play_ppo.py` with SpectatorView ON for a random-vs-PPO video (untested script).
7. Low priority: seeded runs; confirm Max Step on the Seeker component; fill the ultralytics and ml-agents versions above.

## Open questions
- Extinguisher prefab name and renderer count?
- Has the teammate regenerated at 320x320 and started YOLO training?
- Is ultralytics installed in the venv (`pip show ultralytics`)?
- Which real-image eval set (teammates)?
- Success thresholds (confidence 0.5 for 3 steps) are provisional; revisit once the detector exists.
- Exact repo paths of the teammate's dataset kit files.

## Measurements log
| Date | Item | Result |
|---|---|---|
| Day 2 | steps/sec (no YOLO, 320x320 camera, time_scale 20) | 79 to 85 |
| Day 3 | steps/sec via `seeker_env.py` (time_scale 20) | 94.5 |
| 2026-12-07 | steps/sec via `seeker_env.py` after spawn fix (believed time_scale 5) | 102.4 |
| 2026-12-07 | PPO training speed (100k steps) | 72 fps, 1375 s |
| Day 3 (BEFORE spawn fix; not comparable) | PPO reward A, 20 eval eps | 71.9% visible, 53.4 steps to first, 80% sighting; random 15.7% |
| 2026-12-07 | random, 20 eps, after spawn fix | return -0.90 / visible 8.8% / 113.0 steps to first / 55% sighting |
| 2026-12-07 | PPO reward A (100k steps), 20 eps, after spawn fix | return 20.79 / visible 87.6% / 9.6 / 100% |
| 2026-12-07 | **random, 50 eps** | return -0.36 / visible 11.0% (std 17.1%) / 70.6 steps to first (sighted eps only) / 56% sighting |
| 2026-12-07 | **static (action 0), 50 eps** | return 0.15 / visible 18.0% (std 38.4%) / 1.0 / 18% sighting |
| 2026-12-07 | **PPO reward A (`ppo_a_v2_fixedspawn`), 50 eps, deterministic** | return 21.09 / visible 91.4% (std 8.1%) / 15.4 / 100% sighting |
| 2026-12-07 | steps/sec with YOLO (stock yolov8n.pt, imgsz 320, default flags, random actions, `yolo_timing.py`) | Unity only 87.3; YOLO only 125.1 inf/s (8.0 ms); combined, YOLO every step, 52.4 (100k steps about 32 min, before PPO update cost) |
| | detector mAP@0.5 (synthetic held-out) | |
| | detector mAP@0.5 (unseen light/background) | |
| | detector mAP@0.5 (real images) | |

Per-episode CSVs: `logs/eval_random.csv`, `logs/eval_static.csv`, `logs/eval_a_v2.csv` (name may be `eval_ppo_a_v2.csv`; check `logs/`). Note: "steps to first visible" averages only episodes with a sighting, so it is not comparable across policies with different sighting rates.

## Session log
- Planning session: compressed 7-day schedule, target object, reward variants, scope cuts. Drafted PROJECT_BRIEF.md, STATE.md, DECISIONS.md.
- Day 1: venv on Windows; fixed dependency conflicts (NumPy 2, OpenCV 5, CPU-only torch, SB3 vs torch). Switched to Unity 6000.3.29f1.
- Day 2: built Seeker scene; confirmed Python link; ~80 steps/s; reviewed `SeekerAgent.cs`; added `SpectatorView.cs`.
- Day 3: debugged SpectatorView "mismatch" (no bug); added `Heuristic()`; wrote `seeker_env.py`, `train_ppo_a.py`; fixed behavior-name and timeout errors; Unity froze at time_scale 20, so use 5; reward-A PPO run; wrote `play_ppo.py` (untested); set up git.
- 2026-12-07 session: reviewed repo state; teammates delivered a labeled dataset kit and 4,800 images; user noted targets might spawn inside obstacles. Reviewed `SeekerAgent.cs`, found the `CheckSphere` spawn bug and first-renderer-only bounds; wrote the new `SeekerAgent.cs` (Obstacle layer, `CheckBox`, bounds union). Retrained reward A: visible 87.6% (20 eps), 100% episodes with a sighting. Wrote `eval_policies.py`; 50-episode references: random 11.0%, static 18.0%, PPO 91.4%. Reviewed teammate's README and grep of `DatasetCapture.cs`; found the 640x480 vs 320x320 mismatch; wrote `inspect_dataset.py`; decided to keep the dataset out of git. Updated MD files.
- 2026-12-07 (later): ran `inspect_dataset.py` (7,243 images, all 320x320); confirmed ultralytics 8.4.225 installed; wrote and ran `yolo_timing.py` (combined 52.4 steps/s); removed the `half` deprecation warning by not passing `half`; prepared a teammate request list; proposed the Stage 2 design (D-048). Stage 2 code not written yet.