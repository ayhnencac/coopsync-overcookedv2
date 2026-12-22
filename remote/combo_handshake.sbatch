#!/bin/bash
#SBATCH --time=00:04:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=5G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/combo/runtime/handshake-%j.log
set -eu
root=/home/hjh/interactive-ai-comm
cd "$root/benchmark_sources/combo/runtime"
test "$(findmnt -T . -n -o FSTYPE)" = ceph
df -h . /
touch .unityprobe-$SLURM_JOB_ID && rm .unityprobe-$SLURM_JOB_ID
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" XDG_CONFIG_HOME="$PWD/config" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$XDG_CONFIG_HOME"
timeout 150 env/bin/python combo_handshake.py
