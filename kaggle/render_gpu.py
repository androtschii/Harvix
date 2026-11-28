"""Kaggle GPU runner: fetch Blender, clone the repo, time the GPU, then build a dataset.

Edit RUNS (timing) and SEEDS (dataset). Outputs land in /kaggle/working/.
Push with:  kaggle kernels push -p kaggle
"""

import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

BLENDER_URL = "https://download.blender.org/release/Blender5.3/blender-5.3.0-linux-x64.tar.xz"
REPO = "https://github.com/androtschii/Harvix.git"
BRANCH = "main"
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/harvix")

RUNS = {
    "bench_cuda": ["src/bench_render.py", "--device", "CUDA", "--frames", "3"],
}
# Every Kaggle run starts with an empty /kaggle/working, so a re-run renders all seeds again.
SEEDS = "0:200"
DEVICE = "CUDA"
# A hung render otherwise burns the whole 12 h GPU session (seen three times).
RUN_TIMEOUT_S = 20 * 60
SAMPLE_TIMEOUT_S = 600  # a GPU sample takes well under a minute; the first one compiles kernels
DATASET_BUDGET_MIN = 600  # stop starting seeds after 10 h, leaving time to merge and validate


def sh(cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    TMP.mkdir(parents=True, exist_ok=True)
    sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"])

    blender_dir = TMP / "blender"
    if not blender_dir.exists():
        sh(["wget", "-q", "-O", str(TMP / "blender.tar.xz"), BLENDER_URL])
        sh(["tar", "-xf", str(TMP / "blender.tar.xz"), "-C", str(TMP)])
        next(TMP.glob("blender-*-linux-x64")).rename(blender_dir)
    blender = blender_dir / "blender"
    sh([str(blender), "--version"])

    repo = TMP / "repo"
    shutil.rmtree(repo, ignore_errors=True)
    sh(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, REPO, str(repo)])
    # The mount path of attached datasets differs between Kaggle versions; locate by file name.
    assets = next(INPUT.rglob("Harvix_Greenhouse.blend")).parent
    print(f"[runner] assets at {assets}", flush=True)
    for f in assets.iterdir():
        target = repo / "assets" / f.name
        if not target.exists():
            target.symlink_to(f)

    failed_runs = []
    for name, (script, *args) in RUNS.items():
        out = WORK / name
        cmd = [str(blender), "-b", "assets/Harvix_Greenhouse.blend", "--python-exit-code", "1"]
        cmd += ["--python", script, "--"]
        cmd += [*args, "--out-dir", str(out)]
        print("$", " ".join(cmd), flush=True)
        # Stream Blender's output into the kernel log: a cancelled kernel keeps no output files.
        with (WORK / f"{name}.log").open("w") as log:
            proc = subprocess.Popen(
                cmd,
                cwd=repo,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",  # a stray non-UTF-8 byte must not kill the runner
            )
            timer = threading.Timer(RUN_TIMEOUT_S, proc.kill)
            timer.start()
            try:
                for line in proc.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
            code = proc.wait()
        if code != 0:
            failed_runs.append(name)
            print(
                f"[runner] {name} exited with {code} (killed after {RUN_TIMEOUT_S} s if -9)",
                flush=True,
            )

    # Dataset: generate.py runs one Blender process per seed (its own per-sample timeout).
    ds = WORK / "dataset"
    gen = [sys.executable, "src/generate.py", "--seeds", SEEDS, "--out", str(ds)]
    gen += ["--device", DEVICE, "--blender", str(blender)]
    gen += ["--timeout", str(SAMPLE_TIMEOUT_S), "--budget-min", str(DATASET_BUDGET_MIN)]
    print("$", " ".join(gen), flush=True)
    gen_code = subprocess.run(gen, cwd=repo).returncode
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy", "pillow"])
    val = [sys.executable, "src/validate.py", str(ds), "--overlays", "16"]
    val_code = (
        subprocess.run(val, cwd=repo).returncode if (ds / "annotations.json").exists() else None
    )

    images = len(list((ds / "images").glob("*.png"))) if (ds / "images").exists() else 0
    status = {
        "timing_runs_failed": failed_runs,
        "generate_exit": gen_code,  # 1 when any seed failed; the rest of the batch is still kept
        "validate_exit": val_code,
        "images": images,
    }
    (WORK / "run_status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(f"[runner] {json.dumps(status)}", flush=True)
    # A partial dataset is still worth keeping, so only an empty one fails the kernel.
    if images == 0:
        sys.exit("[runner] no samples were produced")


if __name__ == "__main__":
    main()
