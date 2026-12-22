#!/bin/bash
set -euo pipefail
ROOT=/home/hjh/interactive-ai-comm
mkdir "$ROOT/submit-once.lock" || exit 0
for ((i=0;i<120;i++)); do
  if [[ -s "$ROOT/model_path.txt" ]]; then
    MODEL=$(cat "$ROOT/model_path.txt")
    [[ -f "$MODEL/config.json" ]]
    cd "$ROOT/src"
    sbatch --parsable smoke.sbatch > "$ROOT/job_id.txt"
    printf 'SUBMITTED_JOB='; cat "$ROOT/job_id.txt"
    exit 0
  fi
  sleep 10
done
printf 'Model preparation did not finish; no GPU job submitted.\n'
exit 1
