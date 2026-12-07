# YOLO fine-tuning (fire extinguisher detector)

YOLOv8n, COCO-pretrained, fine-tuned on the Unity dataset from `dataset/prepare_dataset.py`
(class 0 = `target`). The resulting `best.pt` is used frozen in the PPO loop (reward B/C).

| script | what it does |
|---|---|
| `train.py` | fine-tune; output in `runs/yolo/<name>/` (`weights/best.pt`, curves, sample predictions) |
| `evaluate.py` | mAP on every test set it finds (`data.yaml`, `data_test_distorted.yaml`, `data_test_unseen.yaml`) + latency vs input size; writes `results.md` |
| `analyze.py` | per-frame misses / false alarms and confidence vs. `visible_frac` from `split_meta.csv`; image grids of failures |
| `detector.py` | **for the PPO loop:** Unity frame in, `[conf, x, y, w, h]` out (handles CHW/float/RGB conversion) |
| `device.py` | device choice shared by all scripts: **CUDA if available, else CPU. Never MPS** (see below) |

## Trained model: `weights/yolo_full_v1_best.pt`
The weights to use in the PPO loop (6.5 MB). YOLOv8n from COCO-pretrained weights, trained on the full
dataset (train 4,622 / val 713 images, 320x320), `imgsz=320`, 50 epochs, batch 16, seed 0, on a GCP
Tesla T4, ultralytics 8.4.225 (same as `constraints.txt`). Best epoch by val fitness.

| test set | images | mAP50 | mAP50-95 | hit rate | false alarms |
|---|---|---|---|---|---|
| test | 717 | 1.000 | 0.880 | 100% | 0 / 97 |
| test_distorted (blur/noise) | 717 | 0.985 | 0.742 | 95.6% | 3 / 97 |
| test_unseen (dark lighting) | 474 | 0.999 | 0.825 | 99.5% | 0 / 50 |

Latency on the T4: about 11 ms/frame at imgsz 320 (batch 1); smaller inputs were not faster.
All test sets come from the same simulated room, so these scores say little about new scenes or real photos.

## Where to train
- **GCP T4 VM (recommended for the full dataset):** about 30-45 min for 50 epochs, under $1.
- **Jay's Windows PC (RTX 3060):** same commands; activate the existing `.venv` first.
- **Mac:** CPU only, about 6 min/epoch on the full dataset (about 5 h for 50 epochs). Too slow; use it only for evaluation/analysis.
- **Never train on Apple MPS.** With torch 2.2.1 + ultralytics 8.4.225 the loss went up and val mAP50
  stayed around 0.4, while CPU on the same data and seed reached 0.99. The scripts skip MPS by default;
  the plain `yolo` CLI does not, so add `device=cpu` (Mac) or `device=0` (GPU) when you use it.

## Install (any machine)
Always install with the shared pins so `best.pt` loads in Jay's PPO env (same ultralytics version):
```
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate.bat
pip install -c constraints.txt ultralytics
python -c "import torch, ultralytics; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__)"
```
Expect `2.2.1 True 8.4.225` on a GPU machine. Python 3.12+ cannot install these pins; use 3.9-3.11.
On Linux the PyPI torch 2.2.1 wheel already bundles CUDA 12.1. On Windows, install torch first from
`https://download.pytorch.org/whl/cu121` (see `constraints.txt`).

## GCP T4 run, step by step
VM: `us-central1-a` (else -b, -c, -f), `n1-standard-4` + 1x NVIDIA T4, Deep Learning VM image
(PyTorch, CUDA 12, **Python 3.10**), 50 GB disk. Quota GPUS_ALL_REGIONS = 1 and T4 in us-central1 = 1.

```
# local Mac: upload the dataset zip
gcloud compute scp ~/Downloads/yolo_dataset_v1_final.zip <VM>:~ --zone=us-central1-a

# on the VM
git clone -b yolo-training https://github.com/jaykim2022/DLCV-Final-Project.git && cd DLCV-Final-Project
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

# local Mac: bring results back, then STOP the VM (it bills by the hour)
cd <your local DLCV-Final-Project> && mkdir -p runs/yolo
gcloud compute scp --recurse <VM>:~/DLCV-Final-Project/runs/yolo/full_v1_gpu "runs/yolo/" --zone=us-central1-a
gcloud compute scp --recurse <VM>:~/DLCV-Final-Project/runs/yolo/full_v1_gpu_eval "runs/yolo/" --zone=us-central1-a
gcloud compute scp --recurse <VM>:~/DLCV-Final-Project/runs/yolo/full_v1_gpu_analysis "runs/yolo/" --zone=us-central1-a
gcloud compute instances stop <VM> --zone=us-central1-a
```
`nohup ... &` keeps training running if the SSH window closes.

## Using the model in the PPO loop
Use `yolo/detector.py` (run from the repo root). It takes the Unity camera frame as ML-Agents gives it
(CHW or HWC, float 0-1 or uint8, RGB) and does the conversion for you:
```python
from yolo.detector import Detector
det = Detector()                  # loads yolo/weights/yolo_full_v1_best.pt, imgsz 320, CUDA if available
feats = det(frame)                # np.float32 [conf, cx, cy, w, h], normalized 0-1; zeros if nothing found
conf = feats[0]                   # for reward B
```
If you call ultralytics directly instead, pass an **HWC uint8 BGR** array: ultralytics treats numpy
arrays as BGR. An RGB array still detects but lowers confidence (mean 0.886 -> 0.844 on 100 test
frames), which would bias reward B. Convert with `frame_rgb[..., ::-1]`.
At about 11 ms/frame, YOLO can run every PPO step.
Things to watch: labels are amodal (the box covers the whole extinguisher even when up to 95% of it is
hidden), and this model does report high confidence for a barely visible target. On the test set, mean
top confidence is 0.82 when less than 10% of the extinguisher is visible and 0.89 when more than 60% is.
A confidence-only reward (B) may therefore pay the agent for standing next to the occluding box and gives
little push toward clearer views; consider combining it with ground-truth visibility or box size.
