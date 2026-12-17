# Vision-Guided Active Camera Control

*A reinforcement learning agent that moves a camera to help an object detector find a fire extinguisher.*

DLCV final project. Everything runs in simulation (Unity). The simulator and agent run on a Windows PC with a single RTX 3060; the detector was fine-tuned on a Google Cloud VM with a T4 GPU.

## Overview

A normal object detector works with whatever image it is given. A robot can do better: it can turn, step closer, or move around a box to get a clearer view. In this project we train an agent to do exactly that. The agent steers a camera through a simulated room, and a frozen, fine-tuned YOLOv8n detector looks at each camera frame. The agent is rewarded when the detector becomes more confident that a fire extinguisher is in view.

The project has three parts:

- **Simulator.** A Unity room with obstacles that block the view, a floor-standing fire extinguisher, and a camera the agent controls. Every episode randomizes the obstacles, the lighting and the starting position.
- **Detector.** A YOLOv8n model fine-tuned on automatically labeled frames rendered in the same simulator (about 4,800 frames across training, validation and test), then kept frozen.
- **Agent.** A PPO policy (Stable-Baselines3) that chooses one of five actions each step: move forward, move back, turn left, turn right, or stay.

```
camera frame (320x320) -> frozen YOLOv8n -> [confidence, box]
        ^                                          |
        |                                          v
  camera moves  <-------------  PPO policy picks an action
```

The parts were built in this order, and each has its own instructions:

1. **Dataset:** a Unity capture scene renders and auto-labels camera frames, and Python scripts split and distort them (`dataset/README.md`).
2. **Detector:** YOLOv8n is fine-tuned on that dataset and then frozen (`yolo/README.md`).
3. **Agent:** the frozen detector runs on every frame inside the PPO training loop (this README, "Running it").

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

The percentages are shares of steps. Both learned agents found the target in all 50 test episodes, after about nine steps on average.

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

## Data

The final YOLO dataset used to train and test the detector is on Google Drive: [yolo_dataset_v1_final.zip](https://drive.google.com/file/d/176xVTN_HusRaqHnqmytFPDzXKb9LDHdM/view?usp=drive_link).

It holds the train, validation and test images and labels, the distorted and unseen-conditions test sets, the `data*.yaml` files, and `split_meta.csv` (per-frame metadata such as occlusion level and split). After unzipping, set the `path:` line in each `data*.yaml` file to the unzipped folder; `yolo/README.md` shows a one-line command for this. The dataset can also be rebuilt from scratch in Unity by following `dataset/README.md`.

## Repository layout

| Path | What it is |
|---|---|
| `unity/` | The Unity project. Agent scene `Assets/Scenes/SampleScene.unity`, agent script `Assets/Scripts/SeekerAgent.cs`, spectator camera `Assets/Scripts/SpectatorView.cs` |
| `unity/Assets/DataCapture.unity`, `unity/Assets/DatasetCapture/` | Scene and script that render and auto-label the detector's training images (see `dataset/README.md`) |
| `dataset/` | Scripts that check the labels and turn the Unity renders into the split, distorted YOLO dataset |
| `yolo/` | Detector training, evaluation and the trained weights (see `yolo/README.md`) |
| `seeker_env.py`, `seeker_env_b.py` | Python environments for the reward A and reward B agents |
| `train_ppo_a.py`, `train_ppo_b.py` | PPO training. `train_ppo_b.py --eval-only` is also the shared evaluation used for the results table |
| `eval_policies.py` | Evaluation for the reward A setup |
| `play_ppo.py` | Watch a trained policy in the Unity editor |
| `make_demo_video.py`, `make_results_table.py` | Demo videos; results table and bar chart |
| `smoke_test.py`, `scene_test.py`, `inspect_dataset.py`, `yolo_timing.py`, `yolo_in_loop_test.py` | Setup checks: Unity connection, scene, dataset contents, and detector speed in the loop |
| `models/` | Trained agents. Results above use `ppo_a_v4_approach.zip` (reward A) and `ppo_b1_final.zip` (reward B); the other files are earlier versions |
| `constraints.txt` | Pinned package versions for every Python environment |

## Running it

The setup is Windows with Unity 6000.3.29f1 and Python 3.10. The exact package versions are pinned in `constraints.txt`. Installing newer versions of some packages breaks the setup, so always install with the pins (`-c constraints.txt`) and do not use `pip install -r requirements.txt`, which points to a local folder.

**Install (once):**

```
python -m venv .venv
.venv\Scripts\activate
pip install -c constraints.txt torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -c constraints.txt numpy opencv-python stable-baselines3 gymnasium protobuf ultralytics
git clone --branch release_23 https://github.com/Unity-Technologies/ml-agents.git
pip install -c constraints.txt -e ./ml-agents/ml-agents-envs
pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `2.2.1+cu121 True`. The Unity side gets the matching ML-Agents package (`release_23`) automatically from `unity/Packages/manifest.json`.

**Run:**

1. Open the `unity/` folder in Unity and load `Assets/Scenes/SampleScene.unity`, but do not press Play yet.
2. In a terminal with the Python environment active, run a script. When it prints "Waiting for Unity", press Play in the editor. Press Stop when it finishes.

```
python seeker_env_b.py                                   # quick check
python train_ppo_b.py --steps 100000 --tag b1            # train the reward B agent (under an hour)
python train_ppo_b.py --eval-only --policy ppo_b --model models/ppo_b1_final.zip --tag b1
python make_demo_video.py --model models/ppo_b1_final.zip --episodes 3 --out demo_ppo_b.mp4
```

To train the reward A agent, run `python train_ppo_a.py --steps 100000`. It overwrites `models/ppo_a_final.zip`, so copy any model to keep first.

To reproduce the results table, evaluate each policy (press Play in Unity for each run), then build the table:

```
python train_ppo_b.py --eval-only --policy random --tag random
python train_ppo_b.py --eval-only --policy static --tag static
python train_ppo_b.py --eval-only --policy ppo_a --model models/ppo_a_v4_approach.zip --tag a_v4
python train_ppo_b.py --eval-only --policy ppo_b --model models/ppo_b1_final.zip --tag b1
python make_results_table.py
```

Each run writes `logs/evalB_<tag>.csv`; `make_results_table.py` reads them and writes `results_table.md` and `results_bars.png`.

## Further reading

- `dataset/README.md` for how the training images were rendered, labeled, split and distorted in Unity.
- `yolo/README.md` for the detector's training, accuracy and the label experiments.

## Team

- Unity dataset collection: Gyuri Hwang
- YOLO Fine-Tuning: Joon Ahn
- Simulator, agent: Jay Kim
