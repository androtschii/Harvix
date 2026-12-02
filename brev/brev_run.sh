#!/usr/bin/env bash
# Harvix dataset on a Brev GPU machine. Copy the repo with assets/*.blend to the machine, then from its root:
#   bash brev/brev_run.sh setup               once: Blender 5.3 + system libraries, shows the GPU
#   bash brev/brev_run.sh test                3 samples on the GPU, prints seconds per sample
#   bash brev/brev_run.sh run MINUTES [N]     N parallel workers (default 1) in the background; each stops
#                                        starting new seeds after MINUTES. Worker k renders seeds
#                                        k*1000 .. k*1000+999 into out/part_k.
#   bash brev/brev_run.sh status              progress of the batch
#   bash brev/brev_run.sh pack                merge parts into out/dataset, validate, make harvix_dataset.tar.gz
set -euo pipefail
cd "$(dirname "$0")/.."
B="$HOME/blender/blender"

case "${1:-}" in
setup)
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-numpy python3-pil wget xz-utils unzip \
    libxrender1 libxi6 libxkbcommon0 libsm6 libgl1 libegl1 libxxf86vm1 libxfixes3
  if [ ! -x "$B" ]; then
    # download.blender.org answers 403 to some cloud IPs, so a mirror is tried first
    F=Blender5.3/blender-5.3.0-linux-x64.tar.xz
    wget -nv -O /tmp/blender.tar.xz "https://mirrors.ocf.berkeley.edu/blender/release/$F" ||
      wget -nv -O /tmp/blender.tar.xz "https://download.blender.org/release/$F"
    mkdir -p "$HOME/blender"
    tar -xf /tmp/blender.tar.xz -C "$HOME/blender" --strip-components=1
  fi
  nvidia-smi --query-gpu=name,memory.total --format=csv
  "$B" --version | head -1
  nproc; free -g | head -2
  echo "SETUP OK"
  ;;
test)
  rm -rf out/test
  python3 src/generate.py --seeds 0:3 --out out/test --device CUDA --blender "$B" --timeout 600
  python3 src/validate.py out/test --overlays 3 | tail -1
  ;;
run)
  MIN="${2:?give the time budget in minutes, e.g. bash brev/brev_run.sh run 300 3}"
  N="${3:-1}"
  for k in $(seq 0 $((N - 1))); do
    nohup python3 src/generate.py --seeds "$((k * 1000)):$((k * 1000 + 1000))" --out "out/part_$k" \
      --device CUDA --blender "$B" --timeout 600 --budget-min "$MIN" > "run_$k.log" 2>&1 &
    echo "worker $k started (pid $!)"
  done
  echo "each worker stops starting new seeds after $MIN min. Check: bash brev/brev_run.sh status"
  ;;
status)
  for f in run_*.log; do echo "== $f: $(tail -n 1 "$f")"; done
  echo "images so far: $(ls out/part_*/images 2>/dev/null | grep -c png || true)"
  if pgrep -f "src/generate.py" > /dev/null; then echo "STILL RUNNING"; else echo "FINISHED"; fi
  ;;
pack)
  rm -rf out/dataset && mkdir -p out/dataset
  for p in out/part_*; do
    for d in images masks depth labels; do
      if [ -d "$p/$d" ]; then mkdir -p "out/dataset/$d" && cp "$p/$d"/* "out/dataset/$d/"; fi
    done
    cat "$p/metadata.jsonl" >> out/dataset/metadata.jsonl
  done
  python3 -c "import sys; sys.path.insert(0, 'src'); from pathlib import Path; import generate as g; \
d = Path('out/dataset'); g.rewrite_metadata(d / 'metadata.jsonl'); print('merged images:', g.write_merged(d))"
  # pack even if a check fails, so the data can be downloaded and the bad samples dropped
  python3 src/validate.py out/dataset --overlays 20 | tail -32 || echo "VALIDATION FAILED, see above"
  tar -czf harvix_dataset.tar.gz -C out dataset
  ls -lh harvix_dataset.tar.gz
  echo "PACK OK"
  ;;
*)
  sed -n '2,9p' "$0"
  ;;
esac
