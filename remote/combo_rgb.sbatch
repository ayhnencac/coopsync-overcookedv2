#!/bin/bash
#SBATCH --time=00:04:00
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=5G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/combo/runtime/rgb-%j.log
set -eu
root=/home/hjh/interactive-ai-comm
cd "$root/benchmark_sources/combo/runtime"
test "$(findmnt -T . -n -o FSTYPE)" = ceph
df -h . /
touch .unityprobe-$SLURM_JOB_ID && rm .unityprobe-$SLURM_JOB_ID
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" XDG_CONFIG_HOME="$PWD/config" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$XDG_CONFIG_HOME"
prefix="$PWD/xserver/prefix"
export LD_LIBRARY_PATH="$prefix/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export XDG_DATA_HOME="$PWD/config/data" XDG_RUNTIME_DIR="$PWD/config/runtime-$SLURM_JOB_ID"
mkdir -pm 700 "$XDG_RUNTIME_DIR" "$XDG_DATA_HOME"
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
timeout 190 env/bin/python combo_rgb_check.py
