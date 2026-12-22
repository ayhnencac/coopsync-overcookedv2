#!/bin/bash
#SBATCH --job-name=teamcraft-visual-request
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/teamcraft/runtime/visual-request-%j.log
set -eu
root=/home/hjh/interactive-ai-comm
source_root="$root/benchmark_sources/teamcraft"
run_root="$source_root/runtime"
cd "$run_root"
test "$(findmnt -T "$run_root" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$run_root" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
df -h "$run_root" /
touch "$run_root/.writeprobe-$SLURM_JOB_ID"
rm "$run_root/.writeprobe-$SLURM_JOB_ID"
export TMPDIR="$root/tmp"
export JAVA_TOOL_OPTIONS="-Djava.io.tmpdir=$root/tmp"
export XDG_CACHE_HOME="$root/cache"
export npm_config_cache="$root/cache/npm"
export npm_config_devdir="$root/cache/node-gyp"
export PYTHONPATH="$source_root"
export PATH="$source_root/runtime-env/bin:$root/tools/node-v20.19.5-linux-x64/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export TEAMCRAFT_OUTPUT="$run_root/output-$SLURM_JOB_ID"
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
trap 'kill "$server" 2>/dev/null || true' EXIT
for attempt in {1..50}; do
    test -s "$display_file" && break
    kill -0 "$server"
    sleep 0.1
done
export DISPLAY=":$(cat "$display_file")"
if [ "${TEAMCRAFT_VISUAL_MODE:-single}" = dataset ]; then
  if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
    if [ "${TEAMCRAFT_DATASET_SPLIT:-train}" = test ]; then
      seeds=(96 111 138 145 146)
    else
      seeds=(1 3 11 25 38 46 61 88)
    fi
    export TEAMCRAFT_SEED="${seeds[$SLURM_ARRAY_TASK_ID]}"
  fi
  timeout 2300 "$source_root/runtime-env/bin/python" -u "$source_root/experiments/teamcraft_visual_pair_dataset.py"
elif [ "${TEAMCRAFT_VISUAL_MODE:-single}" = multi ]; then
  timeout 1100 "$source_root/runtime-env/bin/python" -u "$source_root/experiments/teamcraft_two_turn_visual.py"
else
  timeout 1100 "$source_root/runtime-env/bin/python" -u "$source_root/experiments/teamcraft_visual_request.py"
fi
