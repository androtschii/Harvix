# Harvix synthetic dataset

Synthetic training data for the Harvix dual-arm tomato-harvesting robot, rendered headless from the provided
Venlo glasshouse scene with Blender. Each sample is a 640x480 image from a camera on the robot's arm. Its
labels describe tomato trusses: instance masks, ripeness, the 3D cut point on the peduncle (2 cm from the stem),
and depth. Scenes vary robot position, arm pose, daylight and, in 30 % of samples, night work under sodium or LED
grow lights.

- **Write-up (2 pages):** [`docs/WRITEUP.md`](docs/WRITEUP.md)
- **Decisions and assumptions:** [`docs/DECISIONS.md`](docs/DECISIONS.md)
- **Scene findings:** [`docs/SCENE_NOTES.md`](docs/SCENE_NOTES.md)
- **Timings:** [`docs/benchmark.md`](docs/benchmark.md)
- **Sample dataset (30 samples, validated):** [`dataset_sample/`](dataset_sample/), with its
  [`report.md`](dataset_sample/report.md) and label overlays in `dataset_sample/overlays/`
- **Full dataset (976 samples, 28,587 trusses, validated):** [`harvix_dataset.tar.gz`](https://drive.google.com/drive/folders/1h5DweQ4uJiW9IWOuNY0QDUGZtRYM2gOS), 1.0 GB, on Google Drive
  because it is too large for git. Same layout as `dataset_sample/`.
  SHA-256 `176bfe9ccd14e3db193a2d7275c18d99701b6b06cfb371c766d1e2e582d32b86`.

## Requirements

- Blender 5.2 or newer (tested with 5.3.0). It is called as `blender`, or pass `--blender <path>`.
- Python 3.11+ with `numpy` and `pillow`. Add `pytest` and `ruff` for the checks.

## Setup from a clean checkout

```bash
git clone https://github.com/androtschii/Harvix.git && cd Harvix
# copy Harvix_Greenhouse.blend (and Harvix_Robot.blend) from the take-home package into assets/
pip install numpy pillow pytest ruff
python -m pytest -q          # pure-Python checks, no Blender needed
```

The `.blend` files are 90–145 MB and are not stored in git. `assets/robot_spec.json` is.

## Generate and check a dataset

```bash
python src/generate.py --seeds 0:30 --out out/dataset          # ~95 s per sample on a laptop CPU
python src/validate.py out/dataset --overlays 8                  # exit code 1 if any check fails
```

- One seed gives one reproducible sample.
- A re-run skips seeds that are already done, and a failed or hung seed (`--timeout`, default 30 min) does
  not stop the batch.
- Useful flags:
  - `--side left|right|alternate` — which arm's camera;
  - `--radius 2.0` — label range in metres;
  - `--samples 32` — Cycles samples;
  - `--device CPU|CUDA|OPTIX`.

On a Linux GPU machine (the full set was made on an Nvidia Brev T4), copy the repo with `assets/*.blend`
and use [`brev/brev_run.sh`](brev/brev_run.sh):

```bash
bash brev/brev_run.sh setup        # Blender 5.3 and system libraries
bash brev/brev_run.sh test         # 3 samples, about 21 s each on a T4
bash brev/brev_run.sh run 240 2    # 2 workers in the background for 4 hours: ~245 samples per hour
bash brev/brev_run.sh status
bash brev/brev_run.sh pack         # merge, validate, harvix_dataset.tar.gz
```

[`kaggle/render_gpu.py`](kaggle/render_gpu.py) does the same as a Kaggle kernel (`kaggle kernels push -p
kaggle`), but the free GPU queue was not reliable.

One sample can also be rendered directly in Blender:
`blender -b assets/Harvix_Greenhouse.blend --python src/annotate.py -- --seed 7 --out out/s7`.

## Output format

| Path | Content |
|---|---|
| `images/000007.png` | RGB, 640x480 |
| `masks/000007.png` | truss instance ids as colours (`annotate.decode_ids`), 0 = background |
| `depth/000007.png` | uint16 depth in millimetres along the camera axis, 0 = no hit |
| `labels/000007.json` | COCO for that one sample |
| `annotations.json` | merged COCO, category `truss` |
| `metadata.jsonl` | one line per sample: camera K and pose, joints, robot pose, random draws, all trusses |

Each COCO annotation has:

- standard fields: `segmentation` (RLE), `bbox`, `area`;
- `truss_id`;
- `ripeness` (0–1) and `ripe` (≥ 0.8);
- `cut_point_px` and `cut_point_visible`;
- `cut_point_cam` and `center_cam` — OpenCV camera frame, metres;
- `cut_point_tcp` — the arm's cut-TCP frame.

**Two camera conventions.** `K` and the `*_cam` labels use the OpenCV frame: x right, y down, z forward.
`metadata.camera.world_from_cam` is the Blender camera pose: the camera looks down −Z and +Y is up. To map
an OpenCV-frame point to world, use `world_from_cam @ diag(1, −1, −1, 1)`.

## Layout

| Path | Purpose |
|---|---|
| `src/robot_control.py` | pose the robot through `q_<joint>` on the root, within spec limits |
| `src/robot_camera.py` | camera on the arm's camera link, intrinsics, projection |
| `src/randomize.py` | seeded robot, arm, light and ripeness randomization |
| `src/annotate.py` | one sample: realize near trusses, render RGB + depth + ID mask, write labels |
| `src/generate.py` | batch driver (plain Python, one Blender process per seed) |
| `src/validate.py` | consistency checks, statistics, overlays (plain Python) |
| `src/bench_render.py`, `kaggle/` | render timing, Kaggle GPU runner |
| `brev/brev_run.sh` | GPU batch on a Linux machine: setup, parallel workers, pack |
| `src/inspect_scene.py` | read-only scene inventory used for `docs/SCENE_NOTES.md` |
| `tests/` | unit tests for everything that does not need Blender |
| `ai_logs/` | raw, unedited AI session exports |
