#!/bin/bash
#SBATCH --time=00:03:00
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/home/hjh/interactive-ai-comm/benchmark_sources/adaloop/qwen-import-%j.log
set -euo pipefail
root=/home/hjh/interactive-ai-comm
cd "$root/benchmark_sources/adaloop"
test "$(findmnt -T . -n -o FSTYPE)" = ceph
test "$(findmnt -T "$root/tmp" -n -o FSTYPE)" = ceph
test "$(df -PB1 . | awk 'NR==2 {print $4}')" -gt 10737418240
export TMPDIR="$root/tmp" HF_HOME="$root/hf" XDG_CACHE_HOME="$root/cache" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/benchmark_sources/adaloop/adaloop/qwen:$root/benchmark_sources/adaloop/adaloop/common:$root/benchmark_sources/visro:${PYTHONPATH:-}"
"$root/venv/bin/python" -c 'from adaloop_qwen.model.modeling import AdaptiveQwen2_5_VLForConditionalGeneration; from partner_visual_conditioner import PartnerVisualConditioner; print("IMPORT_OK", AdaptiveQwen2_5_VLForConditionalGeneration.__name__, PartnerVisualConditioner.__name__)'
