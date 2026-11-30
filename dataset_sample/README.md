# Sample dataset (30 samples)

Seeds 0–29 from `src/generate.py`, rendered on a laptop CPU (Ryzen 7 3700U), about 2 minutes per sample. Every
sample passed `src/validate.py`. Statistics are in [`report.md`](report.md), and label overlays for seeds 0–9
are in `overlays/`: green outline = ripe, red = not ripe, cyan dot = cut point, number = ripeness.

| | |
|---|---|
| Samples | 30 (15 left arm, 15 right arm, 25 different rail lanes) |
| Night samples (sodium or LED grow lights) | 7 (seeds 0, 10, 14, 15, 16, 20, 22) |
| Labelled trusses | 946, 11–56 per image (mean 31.5) |
| Ripe (≥ 0.8) | 5 % |
| Cut point (2 cm from the stem) itself visible | 68 % |
| Median truss area | 981 px |

Layout and fields are described in the main [README](../README.md#output-format).

## How it was made

Rendered at commit `69be2cc`, the code on `main`:

```bash
python src/generate.py --seeds 0:30 --out out/dataset
python src/validate.py out/dataset --overlays 10
```

The batch was interrupted once by a shutdown after seed 13. Re-running the same command rendered only the
missing seeds.

## Known limits, visible in the overlays

- **Unlabelled background trusses.** Only trusses within 2 m of the camera are labelled
  (`label_radius_m`); Harvix filters out anything further away.
- **Few ripe trusses.** The ripeness shift range leans unripe, so only 5 % of trusses are ripe. It is one
  constant in `src/randomize.py` (`RIPE_SHIFT`) and should be set from real harvest data.
- **Wasted frame area.** When the arm is low and tilted down (seed 7), the camera sees mostly the gutter.
