#!/bin/bash
#SBATCH --time=00:25:00
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/teamcraft/runtime/receiver-margin-labels-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
tc="$root/benchmark_sources/teamcraft"
run="$tc/runtime"
texture="$tc/teamcraft/env/mineflayer/node_modules/prismarine-viewer/public/textures/1.20.1/blocks"
for path in "$run" "$texture" "$root/tmp"; do
    test "$(findmnt -T "$path" -n -o FSTYPE)" = ceph
done
test "$(df -PB1 "$run" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$run/.margin-write-$SLURM_JOB_ID"
test -w "$run/.margin-write-$SLURM_JOB_ID"
rm "$run/.margin-write-$SLURM_JOB_ID"
df -h "$run" /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" PYTHONDONTWRITEBYTECODE=1
"$tc/runtime-env/bin/python" -u "$tc/experiments/teamcraft_receiver_margin_labels.py" \
    "$run/visual_pair_manifest.json" "$tc/teamcraft/tasks/task_build/configure" \
    "$texture" "$run/receiver_margin_labels.json"
df -h "$run" /
