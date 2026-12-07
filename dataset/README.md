# Unity → YOLO dataset kit

Generates a balanced, auto-labeled dataset from the agent's camera view in Unity,
then splits it and adds distortions for YOLO training.

```
unity/DatasetCapture.cs      Unity script: randomizes the scene, takes pictures, writes labels + meta.csv
python/check_labels.py       draws the boxes on random frames so you can check them
python/prepare_dataset.py    splits by layout (70/15/15), adds distortions, writes data.yaml files
```

The Unity script has not been compiled yet, so expect a small fix or two when you first add it.
The Python scripts were tested on fake data.

---

## Part A — Set up Unity (once)

1. Clone the repo. Check Jay's Unity version in `ProjectSettings/ProjectVersion.txt`.
2. Install Unity Hub, then that exact editor version. Open the project from Unity Hub
   (first open can take 10–30 min).
3. In the **Project** window, open Jay's scene. Then **File → Save As** →
   `Assets/Scenes/DatasetCapture.unity`. From now on, only work in this copy.
4. In your copy, disable the agent's ML-Agents components (select the agent →
   uncheck **Agent** script and **Behavior Parameters**, or **Decision Requester**)
   so it doesn't try to connect to Python.

## Part B — Prepare the scene

5. **Colliders:** select the target and each obstacle; make sure each has a Collider
   (Box Collider / Mesh Collider). Raycasts need them to measure occlusion.
6. **Obstacles:** add more boxes if needed (4–8 total). They are resized and recolored
   automatically. The script assumes a standard Unity cube (pivot in the center, height 1).
7. **Materials (optional but recommended):** create 10–20 materials for walls/floor
   (different colors, or photo textures dragged onto a material). Put 3–5 aside as
   **held-out** materials that training never sees.
8. **Target:** if you have a model of the real object, replace the red cylinder now.

## Part C — Add the capture script

9. Copy `DatasetCapture.cs` into `Assets/DatasetCapture/`.
10. **GameObject → Camera** to create a new camera; name it `CaptureCamera`.
    Drag `DatasetCapture.cs` onto it. Uncheck **Audio Listener** if Unity complains about two.
11. In the Inspector, fill in:
    - **Target**: the target object
    - **Obstacles**: drag in all obstacle boxes
    - **Floor**, **Walls**, **Main Light** (the Directional Light)
    - **Agent Camera**: the agent's camera (copies its field of view and height)
    - **Room Min / Max**: X and Z of the room's corners (select the floor and read its
      position and scale)
    - **Train Materials**, **Heldout Materials**
12. **Test run:** set *Num Layouts* = 5, *Views Per Layout* = 12, *Output Dir* =
    `~/dataset_out/test`. Press **Play**. It stops on its own.
13. Check it:
    ```
    pip install pillow numpy albumentations
    python python/check_labels.py ~/dataset_out/test --out check_grid.jpg
    ```
    Open `check_grid.jpg`. Every green box should sit tightly on the target.
    - Boxes upside down → the y-flip is wrong; tell Claude/whoever wrote it.
    - Boxes slightly shifted → the capture camera's resolution or FOV doesn't match.
    - "heavy" frames show no blocking → obstacles too short; raise *Obstacle Height Range*.

## Part D — Generate the real dataset

14. Main set: *Num Layouts* = 400, *Views Per Layout* = 12 (≈ 4,800 frames),
    *Start Seed* = 0, *Heldout Mode* off, *Output Dir* = `~/dataset_out/pool`. Press Play.
15. Unseen-conditions set: *Num Layouts* = 40, *Start Seed* = 100000,
    *Heldout Mode* **on**, *Output Dir* = `~/dataset_out/unseen`. Press Play.
16. Run `check_labels.py` on both and look at the printed counts per occlusion bin.
    They should be roughly balanced.

## Part E — Split, distort, and hand off

17. ```
    python python/prepare_dataset.py --pool ~/dataset_out/pool --out ~/yolo_dataset \
        --unseen ~/dataset_out/unseen --real ~/real_photos
    ```
    (`--real` is optional: a folder with `images/` and `labels/` of hand-labeled phone photos.)
18. Zip `~/yolo_dataset` and upload it to the shared Drive. Send the YOLO owner:
    - train with `data.yaml`
    - evaluate each test set with `model.val(data="data_test_distorted.yaml", split="test")`
      (same for `data_test_unseen.yaml`, `data_test_real.yaml`)
    - `split_meta.csv` lets them compute accuracy per occlusion level.

## Notes for the report
- Labels cover the target's full extent in the image (clipped to the edges), even when
  partly hidden. Frames with less than 5% visible are saved as negatives.
- Splits are by layout seed, so no test layout appears in training.
- Occlusion is the share of the target's on-screen sample points blocked by other objects
  (raycasts from the camera).
