"""Kaggle GPU runner: fetch Blender, clone the repo, time the GPU, then build a dataset.

Edit RUNS (timing) and SEEDS (dataset). Outputs land in /kaggle/working/.
Push with:  kaggle kernels push -p kaggle
"""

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
SEEDS = "0:200"  # dataset seeds; generate.py skips seeds already done if the kernel is re-run
DEVICE = "CUDA"
# A hung render otherwise burns the whole 12 h GPU session (seen three times).
RUN_TIMEOUT_S = 20 * 60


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

    for name, (script, *args) in RUNS.items():
        out = WORK / name
        cmd = [str(blender), "-b", "assets/Harvix_Greenhouse.blend", "--python", script, "--"]
        cmd += [*args, "--out-dir", str(out)]
        print("$", " ".join(cmd), flush=True)
        # Stream Blender's output into the kernel log: a cancelled kernel keeps no output files.
        with (WORK / f"{name}.log").open("w") as log:
            proc = subprocess.Popen(
                cmd, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            timer = threading.Timer(RUN_TIMEOUT_S, proc.kill)
            timer.start()
            for line in proc.stdout:
                log.write(line)
                print(line, end="", flush=True)
            timer.cancel()
            code = proc.wait()
        if code != 0:
            print(
                f"[runner] {name} exited with {code} (killed after {RUN_TIMEOUT_S} s if -9)",
                flush=True,
            )

    # Dataset: generate.py runs one Blender process per seed (its own per-sample timeout).
    ds = WORK / "dataset"
    gen = [sys.executable, "src/generate.py", "--seeds", SEEDS, "--out", str(ds)]
    gen += ["--device", DEVICE, "--blender", str(blender)]
    print("$", " ".join(gen), flush=True)
    subprocess.run(gen, cwd=repo)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numpy", "pillow"])
    subprocess.run([sys.executable, "src/validate.py", str(ds), "--overlays", "16"], cwd=repo)


if __name__ == "__main__":
    main()
