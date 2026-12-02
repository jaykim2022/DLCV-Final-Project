# PROJECT_BRIEF: Vision-Guided Active Camera Control (Unity + YOLO + PPO)

> Stable reference. Attach this file at the start of every Claude session, together with STATE.md.
> Only edit it when a core design decision changes (and log that change in DECISIONS.md).

## 1. One-paragraph summary
Train an agent in a simulated Unity 3D scene to move a camera so that a frozen, fine-tuned YOLOv8n detector sees and detects a target object (a **fire extinguisher**) as confidently as possible. This is *active perception*: instead of a passive detector working with whatever image it is given, the agent learns to turn, approach, and move around obstacles. Reward is based on detector confidence. Everything runs in simulation on a local RTX 3060. No real robot.

## 2. Timeline
- Total time: about 1 week from 2026-12-01 (exact deadline: ____ ).
- Principle: **a complete end-to-end pipeline by day 3, then improve.** If time slips, cut from the end (ablations first), never from the start.
- Primary developer: me. Teammates handle non-software tasks (see section 10).

## 3. Compute and stack
- Hardware: local RTX 3060 (12 GB). Unity renderer, YOLO inference, and PPO share one GPU.
- Frameworks: PyTorch, Ultralytics YOLOv8n, Stable-Baselines3 (PPO), Unity ML-Agents (use the low-level Python API, `mlagents-envs`), Gymnasium wrapper written by us.
- **Versions: pin on day 1 and do not change.** Record the working combination in STATE.md (Unity editor, `com.unity.ml-agents` package, `mlagents-envs`, Python, torch, SB3, Gymnasium, ultralytics). The Unity package and Python package versions must come from the same ML-Agents release (check the release table on the ML-Agents GitHub releases page).
- Python venv (3.10.x) on Windows. Known-good pinned versions (torch 2.2.1+cu121, numpy 1.23.5, opencv-python 4.9.0.80, stable-baselines3 2.3.2, gymnasium 0.29.1, mlagents-envs from the `release_23` clone) are listed in STATE.md; see D-014 to D-020 in DECISIONS.md. Do not upgrade packages without re-checking `pip check` and `torch.cuda.is_available()`.

## 4. Environment (Unity)
- Simple indoor room (low-poly is fine; realism is not required). Randomization matters more than realism.
- Contents: target (fire extinguisher), obstacles/clutter that can occlude it, and **distractors** including red non-target objects (red backpack, box, sign) so the detector cannot rely on "red blob".
- Per-episode randomization: light direction/intensity/color, floor/wall textures, clutter placement, target position/rotation (wall-mounted and floor-standing variants), agent start pose.
- Ground truth logged every frame: target bounding box, visibility (is it actually visible/unoccluded), distance to target.

## 4b. Agent and RL spec (draft; confirm in Phase 0)
- **Action space (discrete, 5):** forward, back, turn left, turn right, stay.
- **Observation:**
  - Stage 1 (debug): low-dimensional ground truth only (target visible flag, bbox center, bbox area). No CNN.
  - Stage 2 (real): small camera image (about 84x84) + YOLO box and confidence.
- **Policy network (from proposal):** CNN encoder (two conv layers with ReLU and max pooling, then a fully connected layer; YOLO outputs concatenated at the FC layer), then actor head (action logits) and critic head (value). Trained with PPO + Adam.
- **Reward variants (compare empirically):**
  - A: ground-truth visibility / bbox area (debug reward, proves the environment and PPO loop work)
  - B: increase in YOLO target confidence, minus a small per-step penalty (proposal's main reward)
  - C: B plus a small centering bonus
- **Episode:** random start pose, max about 200 steps. Success = YOLO confidence above a threshold (proposed: 0.5) for N consecutive steps (proposed: 3). *Thresholds are provisional; confirm after seeing detector behavior.*
- **YOLO is frozen during PPO.** Its output feeds both the policy input and the reward.
- Image sizes for speed: policy input about 84x84; YOLO input 320 or 416.

## 5. Detector and data plan
- Fine-tune pretrained YOLOv8n on synthetic Unity renders, single class (fire extinguisher). It is not a COCO class, so budget more data than for a COCO class.
- Dataset: start with 1,500 to 2,000 auto-labeled frames (Unity gives exact boxes). Split **by scene**: 70% train / 15% val / 15% test, so no test scene appears in training.
- Extra synthetic test set with lighting and backgrounds never seen in training (measures the generalization drop).
- No COCO images mixed into training for now (pretrained COCO weights only). Logged as a scope change.
- **Real-image evaluation:** use an existing labeled fire-extinguisher dataset (for example from Roboflow Universe; a specific dataset is not yet chosen or verified). Spot-check labels before trusting it. Fallback: 30 to 50 hallway photos, hand-labeled by a teammate.
- Expected (from proposal): mAP@0.5 about 0.85 to 0.95 on held-out synthetic scenes; about 0.5 to 0.7 on unseen lighting/backgrounds and real images.

## 6. Evaluation
Compare **PPO vs. random policy vs. static camera**, multiple seeds each, on held-out scenes:
- Fraction of frames where the target is detected
- Mean YOLO confidence on the target
- Steps to first detection
- Episode success rate (see section 4b)
Also report the detector mAP table (synthetic held-out, unseen lighting/background, real images).

## 7. Analysis / ablations (cut first if short on time)
- Reward hacking: does the agent find views where YOLO is confident but the target is not truly visible? Compare reward B/C against the ground-truth reward A using ground-truth visibility.
- Detector-data ablation: effect of training the detector with vs. without clutter/distractors on the learned policy.

## 8. Fallback (from proposal)
If PPO does not learn, the fine-tuned detector, the synthetic dataset, the sim-to-real evaluation, and the baselines plus an analysis of why RL failed still form a complete project. Keep the detector deliverable moving in parallel.

## 9. Schedule
| Day | Goal |
|---|---|
| 1 | Pin versions, run an ML-Agents example from Python, build simple scene + controllable agent, ground-truth logging, **measure steps/sec** |
| 2 | Data collection script, generate dataset, start YOLO fine-tune |
| 3 | Gymnasium wrapper + PPO with ground-truth reward and low-dim observation; first learning curve |
| 4 | YOLO-confidence reward + CNN image observation |
| 5 | Baselines (random, static), multiple seeds, main results table |
| 6 | One or two ablations (reward hacking check first) |
| 7 | Writeup, figures, buffer |

## 10. Team split
- Me: Unity scene, ML-Agents link, data generation, Gym wrapper, PPO, detector training.
- Teammates: find/verify the real fire-extinguisher dataset (or take and label photos with Roboflow/CVAT/labelImg), source Unity assets, draft figures, results table layout, and writeup.

## 11. Known risks
1. **Unity-to-Python speed.** If steps/sec is low with YOLO in the loop, PPO becomes too slow. Measure on day 1; options: lower resolution, parallel Unity instances, run YOLO every few steps.
2. **Version incompatibilities** between ML-Agents, Gym/Gymnasium, SB3, and Ultralytics.
3. **PPO not learning in time.** Mitigated by the ground-truth-reward run first.
4. **Color shortcut** in the detector (red = extinguisher). Mitigated with red distractors.
5. **Reward hacking** by the agent exploiting detector errors (this is also a research question).

## 12. How to use these files with Claude
- One chat per phase or sub-task. Start by attaching PROJECT_BRIEF.md + STATE.md + only the files relevant to the task, and state the session goal in one line.
- Paste trimmed error logs (last ~30 lines), not full outputs.
- End each session with: "Update STATE.md and DECISIONS.md with everything we did, including exact error messages, versions, and file names." Paste the results into the repo and commit.
- To switch accounts or chats, attach the same files. Nothing else needs to carry over.
