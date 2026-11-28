# Sample dataset (30 samples)

Seeds 0–29 from `src/generate.py`, rendered on a laptop CPU (Ryzen 7 3700U), about 100 s per sample. Every
sample passed `src/validate.py`. Statistics are in [`report.md`](report.md), and label overlays for seeds
0–7 are in `overlays/`: green outline = ripe, red = not ripe, cyan dot = cut point, number = ripeness.

| | |
|---|---|
| Samples | 30 (15 left arm, 15 right arm, 25 different rail lanes) |
| Labelled trusses | 946, 11–56 per image (mean 31.5) |
| Ripe (≥ 0.8) | 5 % |
| Cut point itself visible | 69 % |
| Median truss area | 981 px |

Layout and fields are described in the main [README](../README.md#output-format).

## How it was made

Rendered at commit `4edbf64`:

```bash
python src/generate.py --seeds 0:30 --out out/dataset
python src/validate.py out/dataset --overlays 8
```

The current `main` has two later changes. Running the same command there gives a dataset with the same images
and masks, and these differences:

- **Ripeness** is now the mean of per-vertex clamped values, as the shader paints them, not the clamped mean
  (#12). This changes the float only for the few trusses whose colour sits at the very end of the scale; no
  `ripe` flag changes.
- **Metadata** also records the render device (#11).

## Known limits, visible in the overlays

- **Unlabelled background trusses.** Only trusses within 2 m of the camera are labelled
  (`label_radius_m`), so trusses further back stay unlabelled.
- **Few ripe trusses.** The ripeness shift range leans unripe, so only 5 % of trusses are ripe. It is one
  constant in `src/randomize.py` (`RIPE_SHIFT`) and should be set from real harvest data.
- **Wasted frame area.** When the arm is low and tilted down (seed 7), the camera sees mostly the gutter.
