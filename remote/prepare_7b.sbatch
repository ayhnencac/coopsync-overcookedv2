#!/bin/bash
#SBATCH --job-name=iai-prepare-7b
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --output=/home/hjh/interactive-ai-comm/logs/prepare-7b-%j.log
set -euo pipefail
ROOT=/home/hjh/interactive-ai-comm
[[ $(findmnt -T "$ROOT" -n -o FSTYPE) == ceph ]]
export TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache" PYTHONPYCACHEPREFIX="$ROOT/cache/pycache"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY="$ROOT/venv/bin/python"
"$PY" - <<'PY'
import os
p='/home/hjh/interactive-ai-comm';s=os.statvfs(p);assert s.f_bavail*s.f_frsize>20*1024**3
f=p+'/.audit-writecheck-'+os.environ['SLURM_JOB_ID'];open(f,'w').write('ok');os.unlink(f)
PY
(for ((i=0;i<50;i++)); do date -Is; df -k "$ROOT" / /tmp; sleep 30; done) > "$ROOT/logs/audit-storage-$SLURM_JOB_ID.log" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT
cd "$SLURM_SUBMIT_DIR"
sha256sum -c source.sha256
timeout 1400 "$PY" remote/prepare_7b.py
