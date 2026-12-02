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

## Full batch on Nvidia Brev (`brev/brev_run.sh`)

AWS g4dn.xlarge through Brev: Tesla T4 16 GB, 4 vCPU, 15 GB RAM, $0.63 per hour. Same `generate.py`, with
`--device CUDA`.

| Setup | Per sample | Throughput |
|---|---|---|
| 1 worker (`test`, 3 samples) | ~21 s | ~170 per hour |
| 2 workers in parallel, 4 h batch | 29–35 s each | ~245 per hour |

- With one worker the GPU waits while Blender opens the scene and builds labels on the CPU. A second worker
  fills that gap. A third would not help on 4 vCPU.
- The batch ran 240 minutes and gave 977 samples. Seed 1237 failed: the posing check found stale joints and
  stopped it, and the batch went on.
- `validate.py` flagged one more sample (seed 1240): labels off by (−6, +14) px, the same driver race at a
  smaller scale. I dropped it. The final set has 976 samples.
- Machine time, setup included: 4 h 25 min, about **$2.80**, so roughly **$2.70 per 1,000 samples**.
- `download.blender.org` answered 403 from the AWS address. The script downloads Blender from a mirror.

## Consequence

At about 95 s per sample on the laptop, 1,000 samples take about 26 hours. On one T4 with two workers they
take about 4 hours for under $3. The pipeline is the same in both cases. The 30-sample set in this
repository was rendered on the laptop CPU, and the 976-sample set on Brev.
