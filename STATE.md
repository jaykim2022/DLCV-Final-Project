# STATE (update at the end of every session)

**Last updated:** 2026-12-08. Real extinguisher is in the Seeker scene, scene randomization added, the teammate's fine-tuned YOLO is merged and runs on agent frames (about 51 steps/s with YOLO on every step), and reward A was retrained in the randomized world (new reference). Next: Stage 2 (YOLO features in the observation, reward B).
**Presentation:** about 2026-12-10 (roughly 2 days left). Deadline otherwise flexible. Priority is a working end-to-end result. Cut order if short on time: ablations, then reward C, then extra seeds, then CNN observation (see Next tasks, fast path).
**Repo:** `main`, up to date with `origin/main` at commit `baa728a` ("Spawn fix, eval harness, dataset notes, docs update"), which already includes the merged `yolo-training` PR #2. Commits made after that (extinguisher in scene, new `SeekerAgent.cs`, `yolo_in_loop_test.py`, URP material fixes, new model/eval files) may be UNCOMMITTED: run `git status`, then commit and push.

## Division of labor (important for a new Claude session)
- **User (Jay):** Unity scene, ML-Agents link, Gymnasium wrapper, PPO/agent, YOLO-in-the-loop integration, evaluation harness.
- **Teammates:** dataset kit (Unity `DatasetCapture.cs`, `check_labels.py`, `prepare_dataset.py`), the 4,800-frame dataset, YOLO training/evaluation (`yolo/` folder), real-image eval set, figures, writeup.
- **Interface:** `yolo/detector.py` (`Detector`) takes the Unity frame and returns `[conf, cx, cy, w, h]`. Weights: `yolo/weights/yolo_full_v1_best.pt`.

## Working preferences (follow these)
- For every code change: say exactly which file, what to replace (or "replace the whole file"), and give exact cmd commands. Windows, cmd, venv active, run from the repo root.
- RTX 3060 12 GB: be mindful of training time. User pastes trimmed logs (last ~30 lines).
- Never run a plain `pip install` of ultralytics/opencv/stable-baselines3 and never `pip install -r` a teammate's requirements file (breaks pins). After any install: `pip check` and `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## Quick summary for a new Claude session
Unity (URP project, Unity 6000.3.29f1) scene "Seeker" (file `unity/Assets/Scenes/SampleScene.unity`): a room with a CharacterController agent (320x320 RGB camera sensor), three cube obstacles, and the **real extinguisher** (AK STUDIO ART prefab) as target. Each episode randomizes obstacles (size, position, rotation, color), light (intensity, color, direction), and target yaw, mirroring the teammate's dataset kit. Python (`mlagents-envs`, low-level API) drives it through `seeker_env.py` (`SeekerEnv`, 6-float ground-truth observation, reward A in Python). PPO (SB3 MlpPolicy) on reward A reaches 82% visible steps vs 18% random/static in the randomized world (50 eval episodes). The teammate's YOLOv8n (320x320, mAP50 about 1.0 on in-domain tests) runs at about 10 ms/frame on agent frames. No YOLO in the training loop yet; no reward B/C yet.

## Locked decisions (details in DECISIONS.md)
- Target: fire extinguisher, **floor-standing only** (D-045). Indoor room, domain randomization.
- 5 discrete actions; PPO via SB3; YOLOv8n frozen during PPO.
- Rewards A/B/C computed in Python (D-025). Reward A = -0.01 + visible * (0.05 + 1.0 * bbox_area), no success termination (D-030).
- Python env pinned (below); `time_scale` 5 (D-033).
- Spawning via `Obstacle` layer + multi-renderer bounds (D-038); scene randomization in `SeekerAgent.cs` (D-047).
- Detector/agent camera match: 320x320, 60 deg vertical FOV, height 0.4 (D-042, resolved).
- Dataset not in git (D-043).

## Environment / versions (KNOWN-GOOD, do not upgrade)
| Component | Version |
|---|---|
| OS / shell | Windows, cmd (activate with `.venv\Scripts\activate.bat`) |
| GPU | RTX 3060 12 GB, driver CUDA 13.3 (fine for cu121 wheels) |
| Python | 3.10.x |
| torch / torchvision | 2.2.1+cu121 / 0.17.1 (`torch.cuda.is_available()` True) |
| numpy | 1.23.5 |
| opencv-python | 4.9.0.80 |
| stable-baselines3 | 2.3.2 |
| gymnasium | 0.29.1 |
| mlagents-envs | 1.2.0.dev0 (`release_23` clone) |
| ultralytics | 8.4.225 (installed; matches teammate's pin; `pip check` clean) |
| protobuf | 3.20.3 (in teammate's `constraints.txt`; verify with `pip show protobuf`) |
| Unity editor | 6000.3.29f1; project uses URP |
| com.unity.ml-agents (C#) | ____ (now a GitHub link in `unity/Packages/manifest.json`; paste the exact line) |

`constraints.txt` (repo root, from teammate) holds the shared pins. `requirements.txt` is the freeze snapshot.

## Known harmless warnings
- "Gym has been unmaintained since 2022 ..." on import. Ignore.
- Heuristic spam in the Unity Console when pressing Play without Python (expected).

## Gotchas learned (read before running anything)
- Python sees the behavior as `Seeker?team=0` (prefix match, D-031). The wrapper waits up to 180 s and prints "Waiting for Unity: press Play in the editor now..."; press Play only after that line; press Stop between runs.
- `time_scale=20` froze Unity; use 5 (D-033).
- Don't edit scripts or touch the editor during a run (recompile kills Play mode).
- `train_ppo_a.py` OVERWRITES `models/ppo_a_final.zip` each run. Copy it first.
- Unity RNG is not seeded by `reset(seed=...)`, so runs are not reproducible by seed.
- After editing `SeekerAgent.cs`, wait for the compile spinner to finish and check for red Console errors. On the Agent's Seeker Agent component: **Obstacle Mask** = `Obstacle` layer; **Target** = the extinguisher object (not the old cylinder, which is deactivated); **Obstacles** = the 3 cubes (on the `Obstacle` layer); **Floor**, **Walls**, **Main Light** assigned; **Distractors** and **Train Materials** currently empty. (Assigned as instructed; not independently verified.)
- Do NOT edit the teammate's `DatasetCapture.unity` scene. To reuse objects, copy/paste between scenes and choose "Don't Save" for her scene.
- Do NOT put datasets under Unity `Assets/` (D-043). Do NOT use "Convert All Built-in Materials" (changes materials the dataset depended on); convert only the extinguisher's materials if they render pink.
- `yolo_in_loop_test.py` and `eval_policies.py` must run from the repo root so `import yolo` works.
- Detector default `conf=0.25` returns zeros below that; pass `conf=0.001` for a dense reward signal.
- ultralytics treats numpy frames as BGR; `Detector` converts RGB to BGR for us. Do not call ultralytics directly with RGB.
- Eval metric caveat: `train_ppo_a.py`'s built-in eval counts "steps to first visible" as the episode length when there was no sighting; `eval_policies.py` excludes those episodes (NaN). The two are not comparable. Use `eval_policies.py` numbers for tables.

## Repo layout (as far as known)
- Repo root: `seeker_env.py`, `train_ppo_a.py`, `eval_policies.py`, `inspect_dataset.py`, `yolo_in_loop_test.py`, `play_ppo.py` (untested), `scene_test.py`, `smoke_test.py`, `constraints.txt`, `requirements.txt`, `PROJECT_BRIEF.md`, `STATE.md`, `DECISIONS.md`, `models/`, `logs/`, `yolo_test_frames/` (git-ignore it).
- `yolo/` (teammate): `train.py`, `evaluate.py`, `analyze.py`, `detector.py`, `device.py`, `weights/yolo_full_v1_best.pt` (6.5 MB), `README.md`.
- `dataset/` (teammate, exact path UNVERIFIED): `prepare_dataset.py`, `check_labels.py`, kit README.
- Unity project in `unity/`: `Assets/Scenes/SampleScene.unity` (Seeker scene), `Assets/Scripts/SeekerAgent.cs`, `SpectatorView.cs`, `Assets/DatasetCapture/DatasetCapture.cs` + `Assets/Scenes/DatasetCapture.unity` (teammate), `Assets/AK STUDIO ART/Fire Extinguisher/` (prefab at `Prefabs/Fire Extinguisher.prefab`, FBX, 1 material), `Assets/Materials/Extinguisher.mat` (likely the URP material used in the dataset scene; which material the Seeker target uses is UNVERIFIED).

## Unity scene and agent (as of 2026-12-08)
- Behavior `Seeker`, Decision Requester period 1. Actions: 1 discrete branch of 5 (0 stay, 1 forward 0.2 m, 2 back 0.2 m, 3 turn left 15 deg, 4 turn right 15 deg), `CharacterController.Move`. Heuristic: arrow keys.
- **Vector observation (6 floats):** `[visible, xMin, yMin, xMax, yMax, dist/(3*roomHalf)]`; bbox = AABB of the union of all target renderers' bounds in viewport coords (y=0 at BOTTOM); `visible` = bbox in frame AND center raycast hits the target. Image obs `(1,3,320,320)` float 0-1 CHW also delivered (wrapper ignores it so far).
- **Agent camera:** local pos (0, 0.4, 0.2), rot 0, FOV 60 (vertical), near 0.3, far 1000, sensor 320x320 RGB.
- **Randomization per episode (`SeekerAgent.cs`, each with an Inspector toggle):** obstacles (scale 0.6-1.8, height 0.8-2.5, random yaw and color via MaterialPropertyBlock, placed within +/-(roomHalf - wallMargin), wallMargin 0.6); light (intensity 0.3-1.6, low-saturation color, pitch 20-80, yaw 0-360); target yaw `Euler(0, yaw, 0)` (same as dataset kit); floor/wall materials from `trainMaterials` (EMPTY, so off in effect); distractors moved but not recolored (list EMPTY). Order: obstacles, light, materials, target (rejected if bounds overlap the `Obstacle` layer), agent (rejected if overlapping obstacles or within 1.0 m of the target).
- Episode cap 200 steps (wrapper). Nothing in C# calls `EndEpisode()`/`AddReward()`.
- `SpectatorView.cs`: top-down camera + agent-view picture-in-picture; toggle with the `Start On` checkbox on the component or the T key in Play. Keep OFF for training/timing; ON for `play_ppo.py` and video. Overlays live on a "Spectator" layer excluded from the sensor camera's Culling Mask (D-028).

## Python side
- `seeker_env.py`: `SeekerEnv(gym.Env)`, Obs Box(6,), Discrete(5), reward A in Python, truncation-only episode ends, info: `visible`, `area`, `dist`. Constructor: `max_steps`, `time_scale`, `step_penalty`, `w_visible`, `w_area`.
- `train_ppo_a.py`: PPO MlpPolicy (n_steps 1024, batch 128, 10 epochs, gamma 0.99, ent_coef 0.01, lr 3e-4); `--steps` (default 100,000), `--baseline`, `--eval-episodes` (default 20). 100k steps takes about 23 min (72 fps).
- `eval_policies.py`: `--policy random|static|ppo`, `--model`, `--episodes` (default 50), `--stochastic`, `--tag`. Writes `logs/eval_<policy>[_<tag>].csv` (return, visible_frac, steps_to_first_visible, any_sighting).
- `yolo_in_loop_test.py`: talks to Unity directly; `--steps`, `--time-scale`, `--conf`, `--save`. Measures steps/sec without/with YOLO and detector time, prints mean YOLO confidence when ground-truth visible vs not, saves annotated frames to `yolo_test_frames/`.
- `inspect_dataset.py <root>`: image count, size histogram, empty/missing labels.
- `play_ppo.py`: loads a saved model; flags `--model`, `--episodes`, `--delay`, `--stochastic`, `--random`. UNTESTED.
- `yolo/detector.py`: `Detector(weights=DEFAULT, imgsz=320, conf=0.25, device=None)`; `det(frame, rgb=True)` returns float32 `[conf, cx, cy, w, h]` normalized, zeros if nothing; accepts CHW/HWC, float 0-1 or uint8.

## Detector (teammate's README, trust but verify)
YOLOv8n (COCO-pretrained), single class, trained on 4,622 train / 713 val images at 320x320, `imgsz=320`, 50 epochs, seed 0, GCP T4. Test mAP50: 1.000 (test), 0.985 (distorted), 0.999 (unseen dark lighting). mAP50-95 0.880 / 0.742 / 0.825. All test sets are from the same simulated room, so these say little about new scenes or real photos. Labels are **amodal** (box covers the full extinguisher even when up to 95% hidden), and the model gives high confidence on heavily occluded targets (mean top conf 0.82 when <10% visible, 0.89 when >60% visible), so reward B alone may reward hiding behind occluders; consider adding ground-truth visibility or box size.
Dataset views covered **0.8-5 m** from the target, aimed within +/-25 deg yaw, pitch jitter +/-5 deg, camera height 0.4; the agent can be up to about 11 m away and at any angle. Distance extremes (far and very close) are outside the training distribution.

## What works
- All pinned imports, `pip check` clean; Python-to-Unity link; `check_env`.
- Spawn fix, extinguisher swap, randomization, YOLO on agent frames, evaluation harness, reward-A PPO in the randomized world.

## What's broken / open issues
- **Reward A return jumped** from about 21 (fixed 3-cube world, cylinder target) to about 131 (randomized world, extinguisher) while visible fraction stayed similar (82-91%). Since reward A pays `1.0 * bbox_area`, the bbox area per step is much larger now: either the extinguisher's renderer bounds are large in the viewport, or the agent learned to walk right up to the target. Unverified. If the agent hugs the target, it will be at distances the detector never saw (<0.8 m), which would break reward B transfer. Check with `play_ppo.py` + SpectatorView and by logging `info["dist"]` and `info["area"]` per step.
- 5 of 50 PPO episodes (10%) never saw the target (memoryless policy with only distance as a search cue, or target boxed in by obstacles). Std of visible fraction is 33%.
- Material pool and distractors not yet matched to the dataset (need the teammate's `trainMaterials` list and whether red distractors were in the data).
- Unity froze at `time_scale=20` (undiagnosed; use 5).
- D-024 caveats: loose bbox, single-ray visibility, y-flip for any label export.
- Unity RNG unseeded (multi-seed evaluation not reproducible by seed).

## Next tasks (in order)
1. Commit and push everything (`git status`). Add `yolo_test_frames/` to `.gitignore`.
2. Look at the learned policy with SpectatorView (`play_ppo.py`) and check the open issue above (distance/area). Record a short random-vs-PPO video for the presentation.
3. Upload/paste `seeker_env.py`; write the Stage 2 wrapper: add the YOLO features `[conf, cx, cy, w, h]` (use `Detector(conf=0.001)`) to the observation and compute reward B (confidence delta minus step penalty), logging ground-truth visibility and YOLO confidence side by side for the reward-hacking analysis.
   - **Fast path given ~2 days left:** YOLO-features-only observation (plus previous action) with MlpPolicy, no CNN. Add the 84x84 CNN branch (SB3 `MultiInputPolicy`) only if time allows.
4. Train reward B (about 100k steps, about 33 min at 51 steps/s), evaluate with the `eval_policies.py` harness: PPO-B vs PPO-A vs random vs static, 50+ episodes, report ground-truth visible fraction AND YOLO confidence AND the success metric (confidence >= 0.5 for 3 steps; thresholds provisional).
5. Teammate follow-ups: `trainMaterials` list and distractors; whether scale/material of the extinguisher in the dataset scene matches ours; real-image eval results.
6. If time: reward C (centering bonus), reward-hacking comparison (B/C confidence vs ground-truth visibility), multiple training seeds.
7. Low priority: seeded runs; confirm Max Step; fill in the ml-agents C# version.

## Open questions
- Did the dataset contain red distractors? Which?
- Teammate's room bounds, obstacle count, `trainMaterials`, extinguisher scale (to match our scene).
- Which extinguisher material does the Seeker target use (`Extinguisher.mat` vs the asset's own)?
- Success thresholds (confidence 0.5 for 3 steps) are provisional until we see detector confidence in the loop.
- Real-image eval set status (teammates).

## Measurements log
| Date | Item | Result |
|---|---|---|
| Day 2-3 | steps/sec, no YOLO, time_scale 20 | 79 to 95 |
| 2026-12-07 | steps/sec via `seeker_env.py` after spawn fix | 102.4 |
| 2026-12-07 | PPO training speed, 100k steps | 72 fps, 1375 s |
| Day 3 (old buggy spawns; superseded) | PPO reward A, 20 eps | 71.9% visible, 80% sighting |
| 2026-12-07 | FIXED-WORLD references, 50 eps (cylinder target, 3 fixed cubes, `ppo_a_v2_fixedspawn`): random / static / PPO | visible 11.0% / 18.0% / 91.4%; sighting 56% / 18% / 100%; return -0.36 / 0.15 / 21.09 |
| 2026-12-08 | steps/sec, no YOLO, randomized world, extinguisher (`yolo_in_loop_test.py`, 300 steps, random actions) | 84.4 |
| 2026-12-08 | steps/sec, YOLO every step | 51.2 (detector mean 9.9 ms, p95 15.3 ms) |
| 2026-12-08 | YOLO on agent frames, conf floor 0.001, 300 random steps | detections on 15.3% of frames; mean conf 0.741 when target truly visible; 0.000 when not visible (small sample) |
| 2026-12-08 | **RANDOMIZED-WORLD references, 50 eps, deterministic PPO**: random | return 1.91, visible 18.4% (std 17.3%), steps to first visible 56.4 (sighted eps only), sighting 78% |
| 2026-12-08 | static (always action 0) | return 3.75, visible 18.0% (std 38.4%), 1.0, sighting 18% |
| 2026-12-08 | **PPO reward A, 100k steps (`models/ppo_a_v3_randworld.zip`)** | return 131.19, visible 82.0% (std 33.0%), 11.0, sighting 90% |
| 2026-12-08 | same PPO run's built-in 20-episode eval (not comparable, see Gotchas) | PPO return 125.98 / visible 80.1% / 40.5 / 85%; random 3.33 / 20.0% / 84.0 / 80% |
| | detector mAP50 (teammate's README): test / distorted / unseen dark | 1.000 / 0.985 / 0.999 |
| | detector mAP50 (real images) | pending (teammates) |

Per-episode CSVs in `logs/`: `eval_random.csv`, `eval_static.csv`, `eval_ppo_a_v2.csv` (fixed world); `eval_random_rand_world.csv`, `eval_static_rand_world.csv`, `eval_ppo_a_v3.csv` (randomized world). Models: `models/ppo_a_v3_randworld.zip` (current), `models/ppo_a_v2_fixedspawn.zip` (fixed world), `models/ppo_a_final.zip` (same as v3 right now; will be overwritten by the next training run).

## Session log
- Planning session: compressed 7-day schedule, target object, reward variants, scope cuts. Drafted the three MD files.
- Day 1: venv on Windows; fixed dependency conflicts. Unity 6000.3.29f1.
- Day 2: built Seeker scene; Python link verified; `SpectatorView.cs`.
- Day 3: `seeker_env.py`, `train_ppo_a.py`; time_scale 5; first reward-A PPO; git set up.
- 2026-12-07: spawn-bug diagnosis and fix; `eval_policies.py`; fixed-world references; reviewed the teammate's dataset kit and found the 640x480 vs 320x320 camera mismatch (resolved by her 320x320 regeneration and `imgsz=320` weights); updated docs; merged the `yolo-training` PR (weights + `detector.py`).
- 2026-12-08: checked repo state after branch confusion (nothing lost); wrote `yolo_in_loop_test.py`; reviewed `DatasetCapture.cs` (randomization, 0.8-5 m views, floor-only target, optional distractors); wrote the new `SeekerAgent.cs` with randomization; handled the URP question; measured YOLO in the loop (51 steps/s); re-ran baselines and retrained reward A in the randomized world (PPO 82.0% visible vs 18% random/static); updated docs.