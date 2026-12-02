# Write-up: synthetic truss data for the Harvix harvesting arm

## What I built and who it is for

A headless Blender pipeline that turns the provided glasshouse and robot into labelled training images for
the **perception team building the model that tells an arm where to cut**. The robot cuts the peduncle and
grips the truss, so the unit of work is the **truss**, not the single fruit.

Each sample is one image from a camera mounted on the arm's camera link (`H01_DESIGN_J_<side>_camera`),
640x480, 70° horizontal FOV, with:

- **RGB** (Cycles, 32 spp + denoiser) and **depth** (16-bit PNG, mm, planar);
- per visible truss: **instance mask** (COCO RLE), box, **ripeness** (float 0–1 plus a `ripe` flag at 0.8,
  where the scene's fruit colour ramp turns red), the **3D cut point** (on the peduncle, 2 cm from the stem)
  in the camera and cut-TCP frames, its pixel and whether it is itself visible, and the truss centre;
- `metadata.jsonl`: camera intrinsics and pose, all 21 joint values, robot lane and position, every random
  draw, render settings.

`generate.py` renders a batch (one Blender process per seed, resumable, one seed = one reproducible sample),
`validate.py` checks it and writes statistics and overlays. A 30-sample set is in the repository. A
976-sample set (28,587 labelled trusses, 1.0 GB) was rendered on an Nvidia Brev T4 with `brev/brev_run.sh`
and is on [Google Drive](https://drive.google.com/drive/folders/1h5DweQ4uJiW9IWOuNY0QDUGZtRYM2gOS).

I asked Harvix about the open points mid-way. The answers confirmed most assumptions (camera, 2 m working
range, both arms reaching both sides, a grower-set ripeness threshold such as 80 %) and changed two things:
the cut point moved to 2 cm from the stem, and night lighting was added.

## Decisions and trade-offs

Full log in [`DECISIONS.md`](DECISIONS.md). The main ones:

- **The camera is on the arm.** That is the viewpoint the deployed model sees. I assumed a RealSense-class
  RGB-D sensor, and Harvix confirmed it. All camera numbers are flags and stored per sample.
- **Labels come from realized trusses.** The crop is Geometry Nodes instances, so object IDs cannot separate
  trusses. Near the camera (default 2 m) I turn each truss of an affected plant into a linked duplicate
  (shared mesh, no copy) and hide that plant in the instancer. **Trade-off:** trusses beyond the radius are
  rendered but unlabelled. Harvix filters out everything beyond 2 m anyway.
- **Masks from a second Workbench pass.** It uses a flat colour per truss, black elsewhere and no
  anti-aliasing, so masks are exact, respect occlusion and take ~3 s. That is simpler and faster than a
  compositor ID pass.
- **Realistic randomization only:**
  - rail lane and position along the row (root only);
  - arm pose in a working envelope facing a crop wall;
  - sun, sky and exposure;
  - night work in 30 % of samples, under sodium or LED fixtures;
  - a ripeness shift per sample plus an offset per truss. The offset feeds the shader and the label from
    the same sum, so colour and label agree.
- **The robot stays as built.** Poses go only through `q_<joint>` on the root, within `robot_spec.json`
  limits.
- **Compute.** The laptop has no usable GPU: about 95 s per sample. Kaggle's free T4 queue was not
  reliable, so the large set ran on Nvidia Brev, which Harvix offered. A T4 with two parallel workers
  gives about 245 samples per hour, roughly $2.70 per 1,000. The code is the same as on CPU, only with
  `--device CUDA`. See [`benchmark.md`](benchmark.md).

**Left out on purpose:**

- single-fruit labels;
- amodal masks (Harvix: nice to have, not required);
- grasp or trajectory labels;
- video;
- physics (leaves pushed by the arm);
- pests and diseases.

Each needs assets, rendering budget or a model target that the brief did not ask for first. Collision
checks between arm and canopy are also not done.

## How I would know the data is any good

1. **Internal consistency (done, automated).** `validate.py` checks every label against the rendered mask,
   box and depth, the ripe flag against the threshold, and the poses against the joint limits.
   - It also checks that projected 3D truss centres land on their masks. This caught a real bug:
     about one run in four, some joint drivers stayed stale, so labels described a different arm pose than
     the render (113 px off).
   - The fix verifies every joint after posing, and the check now guards every batch. In the 977-sample
     Brev run one sample still slipped through with a smaller offset (−6, +14 px). The check caught it and
     I dropped it. The fix makes the race rare but does not remove it.
2. **Visual review (done).** Overlays show mask outlines, cut points and ripeness on the image. Trusses
   labelled 0.0–0.1 look green, 0.5–0.7 orange, 0.83–0.98 red.
3. **Distribution checks (in the report).** Trusses per image, ripe share, size, cut-point visibility, and
   lane, side and light coverage. In the 976-sample set (28,587 trusses, 29 per image, 30 % night,
   42 lanes, both arms equally):
   - only 8 % of trusses are ripe, set by the ripeness shift range;
   - 69 % of cut points are visible;
   - frames with a low, down-tilted arm show mostly the gutter.
   All three should be matched to real harvest conditions.
4. **The test that matters: sim-to-real.**
   - Train a small segmentation model (for example YOLO-seg) on the synthetic set.
   - Evaluate it on real tomato peduncle images (a public Roboflow set) and on a few hundred labelled Harvix
     frames. A synthetic-only model that finds trusses and cut points on real images is the signal.
   - Ablate randomization factors to see which ones close the gap.

## What I would do with another month

- **Scale further on GPU.** Tens of thousands of samples cost tens of dollars on Brev. Then run the
  sim-to-real loop above, with the real-data score as the number to improve.
- **Remove the driver race at its source,** for example by setting joint matrices directly instead of
  relying on driver evaluation, so no sample has to be dropped.
- **Match the class balance to the field.** The share of ripe trusses on a real harvest pass sets the
  ripeness shift range.
- **Label what the robot needs next:**
  - far trusses as "ignore" instead of background;
  - amodal masks;
  - per-fruit masks;
  - peduncle segmentation.
- **Close realism gaps:**
  - collision-free arm poses from a planner;
  - lamp layouts and spectra measured in a real greenhouse;
  - camera noise, motion blur and exposure from the real sensor;
  - ripeness distribution from field data.
- **Stereo or both-arm views,** if the robot uses them.

## Time and AI usage

About 15 hours of my time over the week, plus about 4.5 unattended GPU hours on Brev ($2.80).

- **Claude Code** (Claude) did the planning, wrote the code, ran Blender and drove the Brev batch.
- **Google Antigravity CLI** wrote step 3 (`robot_control.py`) under review. After that its headless mode
  could not write files, so later steps were written in Claude Code after a short write test each time.

All sessions, dead ends included, are in `ai_logs/`.
