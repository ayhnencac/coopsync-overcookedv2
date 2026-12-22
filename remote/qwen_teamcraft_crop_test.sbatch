#!/bin/bash
#SBATCH --time=00:15:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/teamcraft-crop-test-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
out="$root/benchmark_sources/adaloop"
data="$root/benchmark_sources/teamcraft/runtime/visual_pair_manifest.json"
checkpoint="$out/teamcraft-crop-exp-$1.pt"
test "$(findmnt -T "$out" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$data" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$checkpoint" -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 "$out" | awk 'NR==2 {print $4}')" -gt 10737418240
test "$(df -PB1 / | awk 'NR==2 {print $4}')" -gt 10737418240
touch "$out/.write-probe-$SLURM_JOB_ID" && rm "$out/.write-probe-$SLURM_JOB_ID"
df -h "$out" /
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache" HF_HOME="$root/hf"
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$out/adaloop/qwen:${PYTHONPATH:-}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"
"$root/venv/bin/python" "$root/benchmark_sources/teamcraft/runtime/teamcraft_visual_pairs_manifest.py" \
  "$root/benchmark_sources/teamcraft/runtime"
jq -e '(.missing.test | length) == 0' "$data" >/dev/null
cd "$out"
"$root/venv/bin/python" -u qwen_teamcraft_crop_test.py \
  "$(cat "$root/model_path.txt")" "$data" "$checkpoint" \
  "$out/teamcraft-crop-test-$SLURM_JOB_ID.json"
df -h "$out" /
