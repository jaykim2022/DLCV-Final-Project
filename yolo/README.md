# YOLO fine-tuning (fire extinguisher detector)

A YOLOv8n detector, fine-tuned from COCO-pretrained weights on the synthetic Unity dataset made by
`dataset/prepare_dataset.py`. It has one class, `target` (the fire extinguisher). The PPO loop uses it
frozen: on every step it turns the camera frame into the agent's observation, and reward B is computed
from its confidence. COCO has no fire extinguisher class, so pretraining gives general visual features
but not a detector for our target.

**Dataset:** the final dataset is on Google Drive as
[yolo_dataset_v1_final.zip](https://drive.google.com/file/d/176xVTN_HusRaqHnqmytFPDzXKb9LDHdM/view?usp=drive_link). It unzips to a `yolo_dataset_v1/` folder. Before training or
evaluating, set the `path:` line in every `data*.yaml` file in that folder to the folder's location
(the GCP steps below show a one-line command for Linux). The dataset can also be rebuilt from scratch
by following `dataset/README.md`.

| script | what it does |
|---|---|
| `train.py` | fine-tunes the model; writes to `runs/yolo/<name>/` (`weights/best.pt`, curves, sample predictions) |
| `evaluate.py` | runs mAP on every test set it finds (`data.yaml`, `data_test_distorted.yaml`, `data_test_unseen.yaml`), measures latency at several input sizes, and writes `results.md` |
| `analyze.py` | lists misses and false alarms per frame, compares confidence with `visible_frac` from `split_meta.csv`, and saves image grids of failures |
| `detector.py` | **used by the PPO loop:** takes a Unity frame and returns `[conf, x, y, w, h]` (handles CHW, float and RGB conversion) |
| `device.py` | picks the device for every script: **CUDA if available, else CPU. Never MPS** (see below) |

## Trained model: `weights/yolo_full_v1_best.pt` (v1)

These are the weights the PPO agents use (6.5 MB).

- **Data:** 4,622 training images (3,329 rendered frames and 1,293 distorted copies) and 713 validation images.
  All images are 320×320. The data is split by room layout, so no test layout appears in training.
- **Training:** 50 epochs, batch 16, `imgsz=320`, seed 0. All layers are fine-tuned.
  - **Optimizer:** AdamW at lr 0.002 with 3 warm-up epochs, then a linear decay to 1% of that rate.
    Weight decay is 5·10⁻⁴. Ultralytics' `optimizer=auto` picked these values.
  - **Augmentation:** the Ultralytics defaults. Mosaic (off for the last 10 epochs), translation, scaling,
    horizontal flips, and HSV jitter.
- **Hardware:** one NVIDIA Tesla T4 on GCP, Ultralytics 8.4.225 (the version pinned in `constraints.txt`).
- **Curves:** validation mAP50-95 rose from 0.59 after the first epoch to 0.88. Validation losses fell
  through the last epoch. The last epoch was also the best by Ultralytics fitness. We saw no overfitting.

The frame size is 320 in the dataset, the agent's camera and the detector, so frames are never rescaled.

### Accuracy on the held-out sets

| test set | frames (no target) | precision | recall | mAP50 | mAP50-95 | false alarms |
|---|---|---|---|---|---|---|
| test (unseen layouts) | 717 (97) | 1.000 | 1.000 | 1.000 | 0.880 | 0 / 97 |
| distorted | 717 (97) | 0.980 | 0.945 | 0.985 | 0.742 | 3 / 97 |
| unseen conditions (darker light) | 474 (50) | 0.993 | 0.993 | 0.999 | 0.825 | 0 / 50 |

Precision and recall are taken at the confidence threshold that maximizes F1. A false alarm is a box
with confidence 0.25 or higher (the default threshold) on a frame without the target.

- **Test set:** the top box is on the target in all 620 frames that contain it. No box appears on any
  of the 97 empty frames.
- **Metadata breakdown:** no effect of light intensity, distance or edge truncation.
  - Every distance bin from 0.8 to 5 m is fully correct. Mean confidence falls from 0.89 to 0.84 at the far end.
  - All 14 frames with the target cut off by the image edge are correct.
- **Distorted set:** mAP50 drops by 1.5 points but mAP50-95 by 14 points, so boxes mostly get less
  precise. Of the 620 target frames, 16 get no box and 11 have the top box off the target.
  - Errors gather where the target is small or hidden: the top box is correct on 89% of frames at
    4–5 m, against 99% at 0.8–2 m.
  - Only 86% of targets with under 10% visible are found.
  - The training set has distorted copies made the same way. This set therefore measures robustness to
    familiar distortions, not to new ones.
- **Edge crop test:** clean test frames with at least 90% of the target visible were cropped so that a
  quarter, half or three quarters of the box fell outside the image. The top box stayed correct every
  time. Mean confidence fell from 0.92 to 0.71.

### Speed

Median 10.8 ms per frame at `imgsz=320` on the T4 (batch 1). Inputs of 256 and 160 were not faster and
lowered test mAP50-95 to 0.857 and 0.733, so we kept 320. In the agent's loop on the RTX 3060, the
detector takes 9.9 ms per step on average, so it runs on every PPO step.

## Confidence vs. visibility (matters for reward B)

Reward B depends on whether confidence follows how well the camera can see the target. Mean top
confidence on the test set, grouped by the share of the extinguisher visible to the camera (Unity
`visible_frac`):

| visible fraction | frames | mean confidence |
|---|---|---|
| under 10% | 145 | 0.82 |
| 10–60% | 160 | 0.87 |
| over 60% | 315 | 0.89 |
| no target | 97 | 0.004 |

- The rank correlation between confidence and visible fraction is 0.64.
- A frame with at least 30% visible gets higher confidence than a frame with under 10% visible only 85%
  of the time.
- **Why:** the labels are amodal. The dataset generator projects the whole 3D model into the label box,
  so a target that is 95% hidden still gets a full-size box, and the detector learns to report such
  targets with high confidence.
- **Effect:** confidence separates frames with and without the target well, but separates good views
  from poor ones only weakly. A confidence-based reward could exploit this gap.

Note: `visible_frac` counts all 128 sample points on the model. The dataset's occlusion bins count only
the points on screen. This is why only 6 test frames fall between 10% and 30% visible.

## Label and epoch variants (v1–v6)

To test whether the labels cause this, we retrained with the same settings on changed training and
validation labels. Every variant is scored on the **original** test labels.

- **Conf. columns:** mean confidence of the top box.
- **Ranking:** the share of frame pairs in which a frame with at least 30% visible gets higher
  confidence than one with under 10% visible.

| variant | training labels | epochs | mAP50 | mAP50-95 | conf. <10% visible | conf. >60% visible | ranking |
|---|---|---|---|---|---|---|---|
| **v1 (used)** | original | 50 | 1.000 | 0.880 | 0.82 | 0.89 | 0.85 |
| v2 | frames <10% visible removed | 50 | 0.978 | 0.830 | 0.64 | 0.89 | 0.94 |
| v3 | frames <10% visible as negatives | 50 | 0.889 | 0.761 | 0.07 | 0.89 | 0.99 |
| v4 | frames <30% visible as negatives | 50 | 0.801 | 0.704 | 0.04 | 0.89 | 1.00 |
| v5 | original | 100 | 1.000 | 0.892 | 0.83 | 0.90 | 0.86 |
| v6 | original | 25 | 1.000 | 0.861 | 0.80 | 0.88 | 0.82 |

- **v3 makes confidence follow visibility:** confidence on barely visible targets drops to 0.07 while
  clear targets stay at 0.89. Its mAP50 falls to 0.889 because the original test labels still count
  barely visible targets, which v3 now deliberately does not report.
- **v4** goes further and lowers mAP50 to 0.801.
- **Epochs (v5, v6)** leave the confidence pattern unchanged.

mAP on the distorted and unseen sets:

| variant | mAP50 test / distorted / unseen | mAP50-95 test / distorted / unseen |
|---|---|---|
| v1 | 1.000 / 0.985 / 0.999 | 0.880 / 0.742 / 0.825 |
| v2 | 0.978 / 0.940 / 0.960 | 0.830 / 0.682 / 0.769 |
| v3 | 0.889 / 0.862 / 0.867 | 0.761 / 0.641 / 0.701 |
| v4 | 0.801 / 0.789 / 0.782 | 0.704 / 0.607 / 0.656 |
| v5 | 1.000 / 0.986 / 1.000 | 0.892 / 0.753 / 0.843 |
| v6 | 1.000 / 0.979 / 0.990 | 0.861 / 0.723 / 0.800 |

The agents use v1. The reward B agent trained with it already finds the target reliably, and shows no
sign of exploiting the detector's confidence: its false-hit rate is 4.0%, against 5.0% for a random
policy. But because v1 is confident on heavily occluded targets, reward B gives little extra reward
for turning an occluded view into a clear one. The agents therefore mainly learn to search. Training
an agent with a visibility-aware detector (v3) is future work.

## Limitations

- **Test sets:** all three come from the same simulated room and the same extinguisher model. They
  measure generalization to new layouts, lighting and image distortions, not to new scenes or real
  photographs. The real-image evaluation from the proposal was not done.
- **Views:** training views cover 0.8 to 5 m and are aimed within 25° of the target. This is why the
  agent's forward and backward moves that would bring the camera within 0.8 m are ignored.
- **Amodal labels:** mAP and recall here count a barely visible target as one to find. For active
  perception, labels that follow visibility may be the better choice, as v3 suggests.

## Where to train
- **GCP T4 VM (used for v1–v6):** about 30–45 min for 50 epochs, under $1.
- **Windows PC with an RTX 3060 (the machine that runs the agent):** the same commands work;
  activate the project's `.venv` first.
- **Mac:** no CUDA, so training runs on the CPU only, about 6 min per epoch on the full dataset (about 5 h for 50 epochs). Too slow;
  use it only for evaluation and analysis.
- **Never train on Apple MPS.** With torch 2.2.1 and Ultralytics 8.4.225, MPS made the training box loss
  rise and kept validation mAP50 near 0.4, while the CPU reached 0.99 within five epochs on the same
  data and seed. The scripts skip MPS by default; the plain `yolo` CLI does not, so add `device=cpu`
  (Mac) or `device=0` (GPU) when using it.

## Install (any machine)
Always install with the shared pins so `best.pt` loads in the PPO environment (same Ultralytics version):
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate.bat
pip install -c constraints.txt ultralytics
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```
Expect `2.2.1 True 8.4.225` on a GPU machine. Python 3.12 or newer cannot install these pins; use 3.9–3.11.
On Linux, the PyPI torch 2.2.1 wheel already includes CUDA 12.1. On Windows, install torch first from
`https://download.pytorch.org/whl/cu121` (see `constraints.txt`).

## Train and evaluate (any machine)
Run from the repo root with the environment active. `<DATASET>` is the unzipped `yolo_dataset_v1`
folder, with the `path:` lines already set:
```
python yolo/train.py    --data <DATASET>/data.yaml --epochs 50 --name full_v1
python yolo/evaluate.py --weights runs/yolo/full_v1/weights/best.pt --dataset <DATASET>
python yolo/analyze.py  --weights runs/yolo/full_v1/weights/best.pt --dataset <DATASET> --out runs/yolo/full_v1_analysis
```
To evaluate the trained model without retraining, pass `--weights yolo/weights/yolo_full_v1_best.pt`.

## GCP T4 run, step by step
VM: `us-central1-a` (else -b, -c, -f), `n1-standard-4` with 1 NVIDIA T4, Deep Learning VM image
(PyTorch, CUDA 12, **Python 3.10**), 50 GB disk. Quotas: GPUS_ALL_REGIONS = 1 and T4 in us-central1 = 1.

```
# on the local machine: download yolo_dataset_v1_final.zip from the Drive link above, then upload it
gcloud compute scp <path to>/yolo_dataset_v1_final.zip <VM>:~ --zone=us-central1-a

# on the VM
git clone https://github.com/jaykim2022/DLCV-Final-Project.git && cd DLCV-Final-Project
unzip -q ~/yolo_dataset_v1_final.zip -d ~ && rm -rf ~/__MACOSX     # gives ~/yolo_dataset_v1
sed -i "s|^path: .*|path: $HOME/yolo_dataset_v1|" ~/yolo_dataset_v1/data*.yaml
python3 -m venv .venv && source .venv/bin/activate && pip install -U pip
pip install -c constraints.txt ultralytics
nvidia-smi && python -c "import torch; assert torch.cuda.is_available()"
nohup python yolo/train.py --data ~/yolo_dataset_v1/data.yaml --epochs 50 --name full_v1_gpu > train.log 2>&1 &
tail -f train.log            # Ctrl+C stops watching, not training

# when done, still on the VM: evaluate and analyze on the GPU
python yolo/evaluate.py --weights runs/yolo/full_v1_gpu/weights/best.pt --dataset ~/yolo_dataset_v1 --speed-sizes 320 256 160
python yolo/analyze.py  --weights runs/yolo/full_v1_gpu/weights/best.pt --dataset ~/yolo_dataset_v1 --out runs/yolo/full_v1_gpu_analysis

# on the local machine: bring the results back, then STOP the VM (it bills by the hour)
cd <local DLCV-Final-Project folder> && mkdir -p runs/yolo
gcloud compute scp --recurse <VM>:~/DLCV-Final-Project/runs/yolo/full_v1_gpu "runs/yolo/" --zone=us-central1-a
gcloud compute scp --recurse <VM>:~/DLCV-Final-Project/runs/yolo/full_v1_gpu_eval "runs/yolo/" --zone=us-central1-a
gcloud compute scp --recurse <VM>:~/DLCV-Final-Project/runs/yolo/full_v1_gpu_analysis "runs/yolo/" --zone=us-central1-a
gcloud compute instances stop <VM> --zone=us-central1-a
```
`nohup ... &` keeps training running if the SSH window closes.

## Using the model in the PPO loop
Use `yolo/detector.py`, run from the repo root. It takes the Unity camera frame as ML-Agents gives it
(CHW or HWC, float 0–1 or uint8, RGB) and converts it automatically:
```python
from yolo.detector import Detector
det = Detector()                  # loads yolo/weights/yolo_full_v1_best.pt, imgsz 320, CUDA if available
feats = det(frame)                # np.float32 [conf, cx, cy, w, h], normalized 0-1; zeros if nothing found
conf = feats[0]                   # for reward B
```
The PPO environment (`seeker_env_b.py`) builds it with `Detector(conf=0.001)`. The default floor of
0.25 returns zeros for weak detections, which leaves reward B no signal at low confidence.

When calling Ultralytics directly instead, pass an **HWC uint8 BGR** array: Ultralytics treats numpy
arrays as BGR. An RGB array still gets detections, but at lower confidence (mean 0.886 → 0.844 on 100
test frames), which would bias reward B. Convert with `frame_rgb[..., ::-1]`.
