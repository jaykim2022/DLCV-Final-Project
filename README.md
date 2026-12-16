# Vision-Guided Active Camera Control

*A reinforcement learning agent that moves a camera to help an object detector find a fire extinguisher.*

DLCV final project. Everything runs in simulation (Unity) on the Columbia VM and a single RTX 3060.

## Overview

A normal object detector works with whatever image it is given. A robot can do better: it can turn, step closer, or move around a box to get a clearer view. In this project we train an agent to do exactly that. The agent steers a camera through a simulated room, and a frozen, fine-tuned YOLOv8n detector looks at each camera frame. The agent is rewarded when the detector becomes more confident that a fire extinguisher is in view.

The project has three parts:

- **Simulator.** A Unity room with obstacles that block the view, a floor-standing fire extinguisher, and a camera the agent controls. Every episode randomizes the obstacles, the lighting and the starting position.
- **Detector.** A YOLOv8n model fine-tuned on about 4,800 automatically labeled frames rendered in the same simulator, then kept frozen.
- **Agent.** A PPO policy (Stable-Baselines3) that chooses one of five actions each step: move forward, move back, turn left, turn right, or stay.

```
camera frame (320x320) -> frozen YOLOv8n -> [confidence, box]
        ^                                          |
        |                                          v
  camera moves  <-------------  PPO policy picks an action
```

## Two agents, two rewards

We trained two agents to separate "does the setup work" from "does it work with a real detector".

| | Reward A (reference) | Reward B (main) |
|---|---|---|
| What the agent is paid for | Seeing the target, and more when it looks larger | Increases in the detector's confidence |
| What the agent sees | Six numbers from the simulator (ground truth) | Only the detector's output and its own last actions |
| Needs the simulator's inside knowledge | Yes | No |

Reward A proves that the environment and PPO loop work. Reward B is the version that could run on a real robot.

## Results

Each policy was tested for 50 episodes in randomized rooms. "Detected" means the detector's confidence was at least 0.5.

| Policy | Target truly visible | Detected by YOLO | Mean confidence | Confident but target not visible |
|---|---|---|---|---|
| Random actions | 12.1% | 15.0% | 0.134 | 5.0% |
| Static camera | 10.0% | 12.0% | 0.109 | 6.0% |
| PPO, reward A | 83.5% | 94.3% | 0.781 | 12.7% |
| **PPO, reward B** | **92.0%** | **95.9%** | **0.879** | **4.0%** |

The percentages are shares of steps. Both learned agents find the target in about nine steps on average, in every episode.

The detector itself reaches mAP@0.5 of 1.00 on held-out room layouts, 0.985 on blurred or noisy images and 0.999 under darker lighting. It takes about 10 ms per frame, so it runs on every step of training. These test sets all come from the same simulated room, so they say little about new scenes or real photos.

## What we learned

- **Moving matters.** Random and static cameras see the target on 12 to 15% of steps. The learned agents reach about 95%.
- **A detector-only agent was enough.** The agent that only sees the detector's output did at least as well as the one given ground truth. With a single training run each, we treat the small gap as suggestive, not proven.
- **Detector confidence follows the label style.** Our labels cover the whole extinguisher even when most of it is hidden, so the detector stays fairly confident on barely visible targets (mean 0.82 when under 10% is visible, 0.89 above 60%). That could let an agent collect reward without a clear view. We saw no sign of this in our results, and we retrained the detector on visibility-aware labels as a test (see `yolo/README.md`). Training an agent with that variant is future work.
- **Bugs and surprises shaped the setup.** Targets sometimes spawned inside obstacles. The ground-truth reward taught the agent to press the camera into the target, so the camera is now kept at least 0.8 m away, matching the distances the detector was trained on. Some episodes had the agent stuck facing a wall, so the second agent also sees its recent history.

## Limitations

- One training run per agent and 50 test episodes per policy.
- Everything is simulated, in a single type of room. Real-photo evaluation and new-scene testing were not done.
- The proposal described a convolutional policy that looks at the image. We used a smaller network on the detector's output instead, to finish the pipeline in time.
- A third reward variant (with a bonus for centering the target) is implemented but was not trained, and the planned ablation studies were not run.

## Repository layout

| Path | What it is |
|---|---|
| `unity/` | The Unity project (scene `Assets/Scenes/SampleScene.unity`, agent script `Assets/Scripts/SeekerAgent.cs`) |
| `seeker_env.py`, `seeker_env_b.py` | Python environments for the reward A and reward B agents |
| `train_ppo_a.py`, `train_ppo_b.py` | PPO training and evaluation |
| `eval_policies.py` | Evaluation for the reward A setup |
| `make_demo_video.py`, `make_results_table.py`, `make_learning_curves.py` | Demo videos, results table and chart, training curves |
| `yolo/` | Detector training, evaluation and the trained weights (see `yolo/README.md`) |
| `dataset/` | Scripts that turn raw Unity renders into the labeled, split dataset |
| `PROJECT_BRIEF.md`, `STATE.md`, `DECISIONS.md` | Project plan, current status with exact versions, and a log of design decisions |

## Running it

The setup is Windows with Unity 6000.3.29f1 and Python 3.10. The exact package versions are pinned in `STATE.md` and `constraints.txt`, and installing newer versions of some packages breaks the setup, so install with the pins.

1. Open the `unity/` folder in Unity and load `Assets/Scenes/SampleScene.unity`, but do not press Play yet.
2. In a terminal with the Python environment active, run a script. When it prints "Waiting for Unity", press Play in the editor. Press Stop when it finishes.

```
python seeker_env_b.py                                   # quick check
python train_ppo_b.py --steps 100000 --tag b1            # train the reward B agent (under an hour)
python train_ppo_b.py --eval-only --policy ppo_b --model models/ppo_b1_final.zip --tag b1
python make_demo_video.py --model models/ppo_b1_final.zip --episodes 3 --out demo_ppo_b.mp4
```

## Further reading

- `yolo/README.md` for the detector's training, accuracy and the label experiments.
- `STATE.md` for the current state of the code, exact versions and known gotchas.
- `DECISIONS.md` for why things were built the way they were.

## Team

- Unity dataset collection: Gyuri Hwang
- YOLO Fine-Tuning: Joon Ahn
- Simulator, agent: Jay Kim
