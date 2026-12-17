# Unity → YOLO dataset kit

This kit generates a balanced, auto-labeled image dataset from the agent's camera view in Unity,
then splits it into train/validation/test sets and adds distortions for YOLO training.

## What's in the kit

| File | Purpose |
|------|---------|
| `unity/Assets/DatasetCapture/DatasetCapture.cs` | Unity script. Randomizes the scene, captures images, and writes YOLO labels plus a `meta.csv` file. |
| `unity/Assets/DataCapture.unity` | The capture scene: a copy of the original scene with the capture camera and script already set up. |
| `dataset/check_labels.py` | Draws the bounding boxes on a random sample of frames for a visual check. |
| `dataset/prepare_dataset.py` | Splits the data by layout (70/15/15), adds distortions, and writes the `data.yaml` files. |

All paths are relative to the repo root. The repo already contains the finished capture scene,
so Parts A–C describe how it was built. To regenerate the dataset with the existing scene,
complete steps 1–2, open `unity/Assets/DataCapture.unity`, and skip to step 11 to check the
Inspector settings.

## Before starting

- **Data folder:** all commands below use `<DATA_DIR>` as a placeholder for the folder where
  generated data is stored (for example, a `data/` folder next to the repo). Replace it with a
  real path before running anything, and use the same path in every step.
- **Python packages:** `pip install pillow numpy albumentations`
- **Time:** Part A takes 30–60 minutes the first time (mostly installing Unity). Generating the
  full dataset in Part D can take a while depending on the machine.

---

## Part A — Set up Unity (one time only)

1. Clone the repo. The Unity project is the `unity/` folder. Find its required Unity version
   in `unity/ProjectSettings/ProjectVersion.txt` (Unity 6000.3.29f1).
2. Install Unity Hub, then install that exact editor version through Unity Hub. Open the
   `unity/` folder as a project from Unity Hub. The first open can take 10–30 minutes while Unity imports assets.
3. In the **Project** window, open the original scene, `Assets/Scenes/SampleScene.unity`.
   Then choose **File → Save As** and save a copy as `Assets/DataCapture.unity`.
   **From this point on, work only in the `DataCapture` copy** so the original scene stays
   unchanged.
4. In the copy, disable the agent's ML-Agents components so the agent does not try to connect
   to Python: select the agent, then uncheck the **Agent** script and **Behavior Parameters**
   (or **Decision Requester**) in the Inspector.

## Part B — Prepare the scene

5. **Colliders:** select the target and each obstacle, and confirm each one has a Collider
   (Box Collider or Mesh Collider). The script uses raycasts to measure occlusion, and raycasts
   only detect objects with colliders.
6. **Obstacles:** add more boxes if needed, for 4–8 obstacles in total. The script resizes and
   recolors them automatically. It assumes each obstacle is a standard Unity cube (pivot in the
   center, height 1).
7. **Materials (optional):** the script can also randomize the wall and floor materials. To use
   this, create 10–20 materials (different colors, or photo textures dragged onto a material)
   and set 3–5 of them aside as **held-out** materials for the "unseen conditions" test set.
   This project left both material lists empty, so the floor and wall textures stay fixed, and
   the unseen-conditions set differs from training by much darker lighting only.
8. **Target:** use the fire extinguisher model (from `Assets/AK STUDIO ART/Fire Extinguisher/`)
   as the target, in place of any placeholder shape, before generating any data.

## Part C — Add the capture script

9. Place `DatasetCapture.cs` in the Unity project at `Assets/DatasetCapture/` (already there
   in the repo).
10. Choose **GameObject → Camera** to create a new camera and name it `CaptureCamera`.
    Drag `DatasetCapture.cs` onto it. If Unity warns about two Audio Listeners, uncheck
    **Audio Listener** on `CaptureCamera`.
11. Select `CaptureCamera` and fill in these fields in the Inspector:

    | Field | What to assign |
    |-------|----------------|
    | **Target** | The target object |
    | **Obstacles** | All obstacle boxes |
    | **Distractors** | Optional: non-target objects that could be confused with the target |
    | **Floor**, **Walls** | The floor and wall objects |
    | **Main Light** | The Directional Light |
    | **Agent Camera** | The agent's camera (the script copies its field of view and height) |
    | **Room Min / Max** | The X and Z coordinates of the room's corners (select the floor and read its Position and Scale) |
    | **Train Materials** | Optional: the training materials from step 7 (empty in this project) |
    | **Heldout Materials** | Optional: the held-out materials from step 7 (empty in this project) |

12. **Test run:** set *Num Layouts* = 5, *Views Per Layout* = 12, and
    *Output Dir* = `<DATA_DIR>/dataset_out/test`. Press **Play**. The capture stops on its own
    when finished (about 60 frames).
13. **Check the labels:**
    ```
    python dataset/check_labels.py <DATA_DIR>/dataset_out/test --out check_grid.jpg
    ```
    Open `check_grid.jpg`. Every green box should fit tightly around the target.
    If something looks wrong:

    | Symptom | Likely cause |
    |---------|--------------|
    | Boxes are upside down | The y-flip in the script is wrong; report it to the script's author. |
    | Boxes are slightly shifted | The capture camera's resolution or FOV does not match the agent camera. |
    | Frames labeled "heavy" show no blocking | Obstacles are too short; raise *Obstacle Height Range*. |

    Do not continue to Part D until the boxes look correct.

## Part D — Generate the full dataset

14. **Main set:** set *Num Layouts* = 400, *Views Per Layout* = 12 (≈ 4,800 frames),
    *Start Seed* = 0, *Heldout Mode* **off**, and
    *Output Dir* = `<DATA_DIR>/dataset_out/pool`. Press **Play**.
15. **Unseen-conditions set:** set *Num Layouts* = 40, *Start Seed* = 100000,
    *Heldout Mode* **on**, and *Output Dir* = `<DATA_DIR>/dataset_out/unseen`. Press **Play**.
    The different start seed gives new room layouts, and Heldout Mode renders them with much
    darker direct, ambient and sky lighting than any used in training (and with the held-out
    materials, if any were assigned).
16. Run `check_labels.py` on both folders and read the printed frame counts for each
    occlusion bin. The bins should be roughly balanced:
    ```
    python dataset/check_labels.py <DATA_DIR>/dataset_out/pool --out check_pool.jpg
    python dataset/check_labels.py <DATA_DIR>/dataset_out/unseen --out check_unseen.jpg
    ```

## Part E — Split and distort

17. Build the final YOLO dataset:
    ```
    python dataset/prepare_dataset.py \
        --pool   <DATA_DIR>/dataset_out/pool \
        --out    <DATA_DIR>/yolo_dataset \
        --unseen <DATA_DIR>/dataset_out/unseen
    ```
    An optional `--real <folder>` flag adds a test set of hand-labeled real photos (a folder with
    `images/` and `labels/` subfolders). It was not used in this project.
18. The output folder `<DATA_DIR>/yolo_dataset` contains:
    - `data.yaml` for training (train, validation and test splits).
    - `data_test_distorted.yaml` and `data_test_unseen.yaml`, one per extra test set. Evaluate each
      one separately, for example `model.val(data="data_test_distorted.yaml", split="test")`.
    - `split_meta.csv`, which records each frame's metadata and split, for computing accuracy per
      occlusion level.

    The finished dataset used in this project is on Google Drive:
    [yolo_dataset_v1_final.zip](https://drive.google.com/file/d/176xVTN_HusRaqHnqmytFPDzXKb9LDHdM/view?usp=drive_link). Training and evaluation are covered in `yolo/README.md`.

---

## How the dataset is defined

- **Labels:** each box covers the target's full extent in the image (clipped to the image
  edges), even when the target is partly hidden. Frames where less than 5% of the target is
  visible are saved as negatives (no label).
- **Splits:** data is split by layout seed, so no test layout ever appears in training.
- **Occlusion:** measured as the share of the target's on-screen sample points that are
  blocked by other objects, using raycasts from the camera.
