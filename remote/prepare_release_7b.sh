#!/bin/bash
set -euo pipefail
JOB=$1
[[ "$JOB" =~ ^[0-9]+$ ]]
ROOT=/home/hjh/interactive-ai-comm
[[ $(findmnt -T "$ROOT" -n -o FSTYPE) == ceph ]]
export TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache" HF_HOME="$ROOT/hf" PYTHONPYCACHEPREFIX="$ROOT/cache/pycache"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
RELEASED=0
trap 'if [[ "$RELEASED" == 0 ]]; then echo PREPARATION_FAILED_CANCEL_OWN_JOB=$JOB; scancel "$JOB"; fi' EXIT
cd "$ROOT/releases/receiver-7b-20261203"
timeout 1400 "$ROOT/venv/bin/python" remote/prepare_7b.py
scontrol release "$JOB"
RELEASED=1
printf 'VERIFIED_MODEL_RELEASED_JOB=%s\n' "$JOB"
