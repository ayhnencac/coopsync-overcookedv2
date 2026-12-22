#!/bin/bash
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/combo/runtime/adaloop-game-onewait-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
runtime="$root/benchmark_sources/combo/runtime"
test "$(findmnt -T "$runtime" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$runtime" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$runtime/.write-probe-$SLURM_JOB_ID"
rm "$runtime/.write-probe-$SLURM_JOB_ID"
df -h "$runtime" /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" XDG_CONFIG_HOME="$runtime/config"
export XDG_DATA_HOME="$runtime/config/data" XDG_RUNTIME_DIR="$runtime/config/runtime-$SLURM_JOB_ID"
export HF_HOME="$root/hf" HF_HUB_OFFLINE=1 CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 COMBO_LOW_QUALITY=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_RUNTIME_DIR" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
chmod 700 "$XDG_RUNTIME_DIR"
prefix="$runtime/xserver/prefix"
export LD_LIBRARY_PATH="$prefix/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
display_file="$XDG_RUNTIME_DIR/display"
"$prefix/usr/bin/proot" -b "$prefix/usr/bin/xkbcomp:/usr/bin/xkbcomp" "$prefix/usr/bin/Xvfb" -displayfd 1 -screen 0 640x480x24 -nolisten tcp > "$display_file" &
server=$!
trap 'kill "$server" 2>/dev/null || true; df -h "$runtime" /' EXIT
for attempt in {1..50}; do
    test -s "$display_file" && break
    kill -0 "$server"
    sleep 0.1
done
export DISPLAY=":$(cat "$display_file")"
export COMBO_VOTE_MODEL="$(cat "$root/model_path.txt")" COMBO_VOTE_PYTHON="$root/venv/bin/python"
export COMBO_CROP_PYTHON="$root/venv/bin/python" COMBO_CROP_BASE="$(cat "$root/model_path.txt")"
export COMBO_CROP_CHECKPOINT="$root/benchmark_sources/adaloop/teamcraft-crop-exp-43515.pt"
export PYTHONPATH="$root/benchmark_sources/adaloop/adaloop/qwen:${PYTHONPATH:-}"
cd "$runtime/rgb-task"
timeout 1100 ../env/bin/python -u ../combo_episode.py game_2 .. \
    --episode-index "$1" --steps "${3:-2}" --planner --reroute "${2:-adaloop_one_wait}"
