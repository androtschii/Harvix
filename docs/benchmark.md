# Render benchmark

Blender 5.3.0 throughout. Laptop: Ryzen 7 3700U (4C/8T), Vega 10 iGPU (no CUDA or OptiX), 22 GB RAM.

## Scene camera (`src/bench_render.py`)

Cycles, camera `CAM_In_Row`, 640x480, 32 samples + denoiser, 3 frames.

| Host | Device | First frame, s | Steady frame, s | Peak RAM, GB |
|---|---|---|---|---|
| Laptop | CPU | 120.4 | 123.3 | 3.2 |
| Kaggle, 2x Tesla T4 16 GB | CUDA | 15.1 | not measured | not measured |

Kaggle cancelled that session about a minute after the first CUDA frame: status `CANCEL_ACKNOWLEDGED`,
no failure message, nothing in the log. Later sessions stayed queued, most likely because the weekly GPU
quota was used up. The first frame includes kernel loading and the BVH build, so the steady frame should
be faster still.

## Full pipeline on the laptop (`src/generate.py`, one sample)

| Stage | Time | Notes |
|---|---|---|
| Open the greenhouse | ~12 s | 0.6 GB |
| Randomize, realize near trusses, labels (`annotate.py --no-rgb`) | ~8 s | includes opening |
| Cycles RGB from the arm camera, 32 spp + denoiser, depth pass | ~80 s | near LOD everywhere around the camera |
| Workbench instance-ID mask | ~3 s | flat colours, no AA |
| **Whole sample** | **90–98 s** | 3.1 GB peak |

The arm camera frame at the scene's own render settings took 459 s. The pipeline sets 32 samples with
denoising, which brings it to about 80 s.

## Consequence

At about 95 s per sample on the laptop, 1,000 samples take about 26 hours, which is too slow to iterate on.
On a T4 the render part should take roughly a tenth of that (15 s vs 123 s for the first frame), so
1,000 samples would fit in a few hours. The pipeline does not change: `kaggle/render_gpu.py` runs
`generate.py --device CUDA` and `validate.py` on Kaggle. The sample dataset in this repository was rendered
on the laptop CPU.
