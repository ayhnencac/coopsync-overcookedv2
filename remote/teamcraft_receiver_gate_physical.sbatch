#!/bin/bash
#SBATCH --job-name=teamcraft-receiver-gate
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:25:00
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/teamcraft/runtime/receiver-gate-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
source_root="$root/benchmark_sources/teamcraft"
run_root="$source_root/runtime"
manifest="$run_root/visual_pair_manifest.json"
test "$(findmnt -T "$run_root" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$manifest" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$run_root" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$run_root/.receiver-write-$SLURM_JOB_ID"
rm "$run_root/.receiver-write-$SLURM_JOB_ID"
df -h "$run_root" /
export TMPDIR="$root/tmp" JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$root/tmp"
export XDG_CACHE_HOME="$root/cache" npm_config_cache="$root/cache/npm"
export npm_config_devdir="$root/cache/node-gyp"
export PYTHONPATH="$source_root"
export PATH="$source_root/runtime-env/bin:$root/tools/node-v20.19.5-linux-x64/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export TEAMCRAFT_OUTPUT="$run_root/output-$SLURM_JOB_ID"
export TEAMCRAFT_MANIFEST="$manifest" RECEIVER_MODE="$1"
export RECEIVER_SEED="${2:-96}" RECEIVER_INDEX="${3:-6}"
export RECEIVER_BANK="${4:-train}"
export TEAMCRAFT_TEXTURE_DIR="$source_root/teamcraft/env/mineflayer/node_modules/prismarine-viewer/public/textures/1.20.1/blocks"
export TEAMCRAFT_CROP_PREDICTIONS="${5:-}"
if test "$RECEIVER_BANK" != train; then
    test "$(findmnt -T "$TEAMCRAFT_TEXTURE_DIR" -n -o FSTYPE)" = ceph
fi
if [[ "$RECEIVER_MODE" == model* ]]; then
    test "$(findmnt -T "$TEAMCRAFT_CROP_PREDICTIONS" -n -o FSTYPE)" = ceph
    test -r "$TEAMCRAFT_CROP_PREDICTIONS"
fi
export MC_PORT="$((20000 + SLURM_JOB_ID % 20000))"
export MINEFLAYER_PORT="$((40000 + SLURM_JOB_ID % 20000))"
mkdir -p "$TEAMCRAFT_OUTPUT"
prefix="$root/benchmark_sources/combo/runtime/xserver/prefix"
canvas_lib="$source_root/teamcraft/env/mineflayer/node_modules/canvas/build/Release"
webgl_canvas_lib="$source_root/teamcraft/env/mineflayer/node_modules/node-canvas-webgl/node_modules/canvas/build/Release"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:$webgl_canvas_lib:$canvas_lib:$prefix/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export XDG_RUNTIME_DIR="$run_root/xruntime-$SLURM_JOB_ID"
mkdir -pm 700 "$XDG_RUNTIME_DIR"
display_file="$XDG_RUNTIME_DIR/display"
"$prefix/usr/bin/proot" -b "$prefix/usr/bin/xkbcomp:/usr/bin/xkbcomp" "$prefix/usr/bin/Xvfb" -displayfd 1 -screen 0 640x480x24 -nolisten tcp > "$display_file" &
server=$!
trap 'kill "$server" 2>/dev/null || true; df -h "$run_root" /' EXIT
for attempt in {1..50}; do
    test -s "$display_file" && break
    kill -0 "$server"
    sleep 0.1
done
export DISPLAY=":$(cat "$display_file")"
cd "$run_root"
timeout 1100 "$source_root/runtime-env/bin/python" -u \
  "$source_root/experiments/teamcraft_receiver_gate_physical.py"
