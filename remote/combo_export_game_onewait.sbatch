#!/bin/bash
#SBATCH --time=00:05:00
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/combo/runtime/export-game-onewait-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
runtime="$root/benchmark_sources/combo/runtime"
test "$(findmnt -T "$runtime" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$runtime" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$runtime/.export-write-$SLURM_JOB_ID"
rm "$runtime/.export-write-$SLURM_JOB_ID"
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" PYTHONDONTWRITEBYTECODE=1
df -h "$runtime" /
"$runtime/env/bin/python" "$runtime/combo_export_completed.py" "$runtime" \
  --task game_2 --source logged_peer_rgb_onewait_behavior \
  --log-glob 'peer-rgb-game-onewait-*.log'
df -h "$runtime" /
