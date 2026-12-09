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

2026-12-07 (spawn fix, reference evaluation, dataset alignment)

D-038: Fix spawning in SeekerAgent.cs: put obstacles on an Obstacle layer; place the target with Physics.CheckBox on its full bounds (plus 0.1 m) against that layer; place the agent with CheckSphere (radius 0.4) against that layer and at least 1.0 m from the target; call Physics.SyncTransforms() after moves; compute target bounds as the union of ALL child renderers. Reason: the old FreeSpot used CheckSphere(p + up, 0.5) against everything, which tests only a ball at y 0.5 to 1.5, so targets could spawn inside or under obstacle cubes and be permanently hidden. It also used only the first child renderer for bounds, which breaks for multi-part assets such as the extinguisher. Result after the fix (20 eval episodes): PPO visible 71.9% to 87.6%, episodes with a sighting 80% to 100%, steps to first sighting 53.4 to 9.6. The old Day 3 numbers are not comparable to new ones. Setup requirement: set the Agent's Obstacle Mask to the Obstacle layer in the Inspector. Any new clutter or distractor that should block placement must also be on that layer; the floor, walls, target and agent must not be.

D-039: Reward A is complete; reference evaluation uses eval_policies.py with 50 episodes per policy. Reason: the evaluation harness evaluates random, static (always action 0) and PPO without retraining and writes per-episode CSVs. Reference results (50 episodes, deterministic PPO models/ppo_a_v2_fixedspawn.zip, 100k steps): PPO visible 91.4% (std 8.1%), 100% of episodes with a sighting; random 11.0% (std 17.1%), 56% sighting; static 18.0% (std 38.4%), 18% sighting. Static's large std is because it only succeeds when the random start pose already faces the target. These are the ground-truth reference for the reward-hacking analysis. No further reward-A tuning planned. A recurrent policy is not needed at this stage.

D-040: Presentation is in about 3 days (about 2026-12-10); deadline is otherwise flexible. Cut order: ablations, then reward C, then extra seeds. Target deliverable: fixed scene, reward-A reference, YOLO-in-the-loop with reward B, results table with random/static/PPO baselines. Reason: user-stated time frame on 2026-12-07; supersedes the 7-day schedule in PROJECT_BRIEF section 9.

D-041: Teammates own the detector pipeline: dataset generation (DatasetCapture.cs kit: Unity capture script, check_labels.py, prepare_dataset.py), YOLO fine-tuning and detector evaluation. Jay owns the Unity agent, PPO and integration. Interface: single-class YOLOv8n weights file at imgsz=320, path configurable in our code; stock yolov8n.pt is a placeholder for plumbing and timing only. Reason: parallelizes the work; Jay does not yet have trained weights. Dataset facts (from the teammate's README): about 4,800 frames (400 layouts x 12 views), unseen-conditions set of 40 layouts with held-out materials, split by layout 70/15/15, distortions added, negatives for under 5% visibility, split_meta.csv with occlusion level. Supersedes the plan in PROJECT_BRIEF section 5 of 1,500 to 2,000 frames.

D-042: The detector's training images must match the agent's view: 320x320, 60 deg vertical FOV, camera height 0.4 m. Requested change: teammate sets the capture camera to Width=320, Height=320 and regenerates the main and unseen sets, reruns prepare_dataset.py, and trains with imgsz=320. Reason: Jay's grep of DatasetCapture.cs showed width=640, height=480 (4:3) with the FOV copied from the agent camera. Unity fieldOfView is vertical, so the dataset covers about 75 deg horizontal while the agent covers 60 deg in a square frame: different framing and target scale, which would depress YOLO confidence and add noise to reward B. Pitch jitter of +/-5 deg in the dataset versus 0 for the agent was judged harmless. Cropping the 640x480 images to a centered square was rejected (labels would need recomputing; discards a third of the data). Status: requested; confirm completion.

D-043: The dataset is NOT committed to git and NOT placed under Unity's Assets/. Keep it outside the repo (suggested C:\data\yolo_dataset) or in an ignored data/ folder at the repo root. Scripts take the dataset path as an argument, so no code paths change. Teammates share it through Google Drive. Reason: thousands of images (plus distorted copies) can reach hundreds of MB; GitHub warns at 50 MB per file and rejects over 100 MB, and repo history never shrinks. Files under Assets/ get imported by Unity, slowing the editor. Only the agent side needs the dataset for inspection (inspect_dataset.py), not for training. If the dataset must be versioned, use Git LFS or a release asset instead (see D-037).

D-044: Next integration steps: (1) port the capture script's randomization into the Seeker scene so the agent trains in the world the detector learned (extinguisher prefab, light, obstacle size/color, materials, red distractors, target yaw, optional wall-mounted placement); (2) YOLO-in-the-loop plumbing with yolov8n.pt as placeholder and a steps/sec measurement; (3) Stage 2 wrapper: Dict observation (84x84 image + YOLO [conf, x, y, w, h]) with SB3 MultiInputPolicy, reward B, then C. Reason: closes the detector/agent distribution gap and removes the dependency on teammates' weights timing. Keep 320 for YOLO input and downsample separately for the CNN observation.

2026-12-07 (later: dataset check, YOLO timing)

D-045: Dataset size mismatch resolved. `inspect_dataset.py` on `C:\Users\user\Desktop\yolo_dataset_v1` shows 7,243 images, all 320x320, 0 missing labels, negatives 10 to 14% per split (train 4,622 / val 713 / test 717 / test_distorted 717 / test_unseen 474). Reason: this was the size part of D-042. Not yet confirmed: that FOV (60 deg vertical) and camera height (0.4 m) also match, whether YOLO training has started, and why train exceeds 70% of about 4,800 base frames (probably distorted copies). Asked the teammates to confirm.

D-046: Ultralytics 8.4.225 is the version in use (already installed; pins for numpy/opencv still to be re-checked with `pip check`). Numpy frames passed to Ultralytics must be HWC uint8 BGR, so frames from Unity (CHW float 0-1, RGB) are converted and channel-reversed; this corrects the "RGB" wording in STATE.md Next task 3. Do not pass `half` to predict (deprecated warning on every call); use `quantize=16` if FP16 is ever wanted. Reason: Ultralytics treats numpy input as BGR, and the red-color shortcut risk (brief section 11) makes a channel swap especially harmful.

D-047: Run YOLO on every step; no `--yolo-every` skipping and no parallel Unity instances for now. Run the speed test before porting the scene, which reorders D-044. Reason: `yolo_timing.py` measured Unity only 87.3 steps/s, YOLO only 125.1 inf/s (8.0 ms), combined 52.4 steps/s with stock `yolov8n.pt` at imgsz 320 (100k steps about 32 min). That is affordable, and per-step YOLO keeps reward B clean. Expected PPO training time is about 45 to 60 min per 100k steps (estimate from reward A's about 30% PPO overhead; not measured).

D-048 (PROPOSED, not confirmed): Stage 2 environment goes in a new file `seeker_env_b.py`, leaving `SeekerEnv` and reward A untouched so the reference numbers stay valid. Dict observation {84x84 image, YOLO `[conf, x, y, w, h]`}, SB3 `MultiInputPolicy`, reward B = YOLO confidence delta minus a step penalty. The 6 ground-truth floats go into `info` so evaluation can compare YOLO confidence with true visibility (reward-hacking analysis). Reason: preserves the validated baseline and keeps the ground truth available for analysis. Details to decide when writing the code: what the YOLO features are when nothing is detected, and how the 84x84 image is downsampled from 320x320. Code not yet written; needs `seeker_env.py` and `train_ppo_a.py`.

2026-12-08 (extinguisher, randomization, YOLO in the loop, randomized-world references)

D-045: Target placement is floor-standing only; the wall-mounted variant in PROJECT_BRIEF section 4 is dropped. Reason: the teammate's DatasetCapture.cs places the target on the floor with a random yaw, so the detector never saw wall-mounted extinguishers. Adding them would put the agent in a distribution the detector was not trained on, and time is short.

D-046: Use the free Asset Store model "Fire Extinguisher Realistic" (AK STUDIO ART) as the target, taken from the project copy the teammate already imported (unity/Assets/AK STUDIO ART/Fire Extinguisher/Prefabs/Fire Extinguisher.prefab), and copy her target object (same scale, material) into the Seeker scene by copy/paste across scenes. The project uses URP; the asset is Built-in-only, so only the extinguisher's own materials are converted if they render pink (never "Convert All"). Reason: the detector was trained on renders of this model in this project, so using the same prefab, scale and material keeps the agent's view matching the training images. The teammate's URP-ready Assets/Materials/Extinguisher.mat exists; which material the Seeker target uses is unverified. Detection on agent frames works (mean conf 0.741 when visible), so rendering is acceptable.

D-047: Port the dataset kit's scene randomization into SeekerAgent.cs (per-episode obstacle scale 0.6-1.8, height 0.8-2.5, yaw, color; light intensity 0.3-1.6, low-saturation color, pitch 20-80, yaw 0-360; target yaw Euler(0, yaw, 0); floor/wall materials from a pool; optional distractors that are moved but never recolored), each behind an Inspector toggle. Obstacles are randomized first, then the target is placed with the bounds-overlap check from D-038, then the agent. wallMargin 0.6 keeps spawns off the edges. Reason: the agent should train in the world the detector learned. Material pool (trainMaterials) and distractors are left empty until the teammate's pool and distractor list are known; distractors are not recolored so red ones stay red (color-shortcut mitigation).

D-048: Use the teammate's yolo/detector.py (Detector) with yolo/weights/yolo_full_v1_best.pt, run on every PPO step. For reward B use a low confidence floor (conf=0.001) instead of the default 0.25. Reason: measured cost is acceptable: 84.4 steps/s without YOLO, 51.2 with it (detector mean 9.9 ms, p95 15.3 ms), so no need to run YOLO every few steps (about 33 min per 100k steps). The default floor returns zeros below 0.25, which leaves no reward gradient at low confidence. The detector converts RGB to BGR itself; direct ultralytics calls on RGB arrays lower confidence (teammate measured 0.886 to 0.844).

D-049: Camera mismatch (D-042) is resolved: the teammate's README states the dataset and weights are 320x320 / imgsz=320. Remaining known gap: the dataset covers target distances of 0.8-5 m (views aimed within +/-25 deg of the target), whereas the agent can be up to about 11 m away at any angle, and can approach closer than 0.8 m. Reason: far and very-close views are outside the detector's training distribution, so detections may drop out there, giving sparse reward B at long range and unreliable reward B at very short range. Measure rather than retrain: first check where detection starts and stops using logged dist and YOLO confidence. A reward-A policy that hugs the target would sit in the unseen near range (see STATE open issues).

D-050: The fixed-world reference evaluations (D-039) are superseded. New references use the randomized world with the extinguisher, 50 episodes each via eval_policies.py, deterministic PPO models/ppo_a_v3_randworld.zip (reward A, 100k steps). Results: random return 1.91, visible 18.4% (std 17.3%), 78% of episodes with a sighting; static return 3.75, visible 18.0% (std 38.4%), 18% sighting; PPO reward A return 131.19, visible 82.0% (std 33.0%), steps to first visible 11.0 (sighted episodes only), 90% sighting. Reason: the world changed (extinguisher, obstacle/light randomization), so earlier numbers are not comparable. Caveats: the built-in 20-episode eval in train_ppo_a.py counts non-sighted episodes differently for "steps to first visible", so do not mix it with eval_policies.py numbers; reward-A return rose from about 21 to about 131 at similar visible fractions, which suggests a much larger bbox area term (large target bounds or the agent hugging the target) and should be checked before trusting reward A as the "good behavior" reference for the reward-hacking analysis.

## 2026-12-09 (approach limit, Stage 2, evaluation protocol, demo plan)

**D-051: Add `minApproachDist = 0.8` m to `SeekerAgent.cs`: forward/back moves that would bring the camera closer than this to the target's bounds center (horizontal distance) are ignored; moving away is always allowed.**
Reason: reward A pays `1.0 * bbox_area`, so the policy learned to walk right up to the extinguisher (return jumped from about 21 to about 131 at a similar visible fraction), clipping into its geometry (camera near plane 0.3 m, camera 0.2 m ahead of the body) and sitting outside the detector's training range (0.8 to 5 m). Turning in place can still shave about 0.2 m off. Consequence: reward A had to be retrained (`ppo_a_v4_approach.zip`; 20-episode in-session eval: return 60.93, visible 78.1%).

**D-052: Stage 2 design: `SeekerEnvB` observation = last 4 frames of [YOLO conf, cx, cy, w, h] + one-hot previous action (40 floats), with no ground truth; MlpPolicy, same PPO hyperparameters as D-034. Reward B = (conf_t - conf_{t-1}) - 0.01, with optional `w_conf` (hold bonus) and `w_center` (reward C centering bonus). YOLO runs on every step with `conf_floor` 0.001.**
Reason: stacking and the previous action give the policy memory, to avoid the loop where it faces a wall with an unchanging observation; no CNN was needed, saving time. Ground truth stays in `info` (`visible`, `area`, `dist`, `gt_obs`) for evaluation and the reward-hacking analysis. Because confidence deltas telescope, the episode return is roughly final conf minus start conf minus 2.0, so returns are not a comparison metric. Reward C and `w_conf` were not run.

**D-053: Evaluation protocol: 50 episodes per policy, deterministic, same harness (`train_ppo_b.py --eval-only`) and same metrics for every policy: GT visible fraction, YOLO-detected fraction (conf >= 0.5), mean conf, mean conf when GT visible, false hits (conf >= 0.5 while GT not visible), steps to first detection (detected episodes only), success. The 3-step success metric is demoted: a random policy scores 70%.**
Results (randomized world + approach limit, one training seed): random GT 12.1% / detected 15.0% / conf 0.134 / false hits 5.0%; static 10.0% / 12.0% / 0.109 / 6.0%; PPO-A 83.5% / 94.3% / 0.781 / 12.7%; PPO-B 92.0% / 95.9% / 0.879 / 4.0%, first detection 9.28 steps, detected in 50/50 episodes.
Reason and caveats: B matching or beating A is unexpected; a possible (untested) explanation is that B's observation has memory and A's has none. "False hits" depend on a one-ray ground truth, so they are not a clean measure of reward hacking. One seed and one world: treat differences between A and B as suggestive.

**D-054: Spectator and sensor cameras must all render the `Obstacle` layer; the sensor and PiP cameras must not render the `Spectator` layer (top-down camera may).**
Reason: moving the cubes to the new `Obstacle` layer left them out of the top-down camera's Culling Mask, so obstacles were invisible in spectator view. The sensor camera's mask is the critical one (what YOLO sees); the evidence (random policy: detected 15.0% vs GT visible 12.1%) suggests it was fine, but verify on a saved frame.

**D-055: Demo plan: record offline videos from saved policies (`make_demo_video.py`: agent POV with YOLO box and confidence, confidence-over-time strip, GT marker) instead of improving live frame rate; build the results table and chart from the CSVs (`make_results_table.py`); optionally build a "demo room" scene (duplicate of the Seeker scene with red distractors and extra furniture) used only as a zero-shot generalization test of the trained policy and detector; do not train in it.**
Reason: live choppiness comes from the Unity-Python round trip and the 15 degree / 0.2 m action granularity, and cannot be fixed cheaply; a Unity-side replay with interpolation was judged not worth the time. A different scene is a legitimate generalization test and also probes the red-object color shortcut, so any drop is a reportable finding.