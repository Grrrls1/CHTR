#!/bin/bash
set -euo pipefail
run="$(realpath "$1")"; art="$(realpath "$2")"; scripts="$(realpath models/scripts/paper64)"
exec 9>"$run/P6/.lock"
flock -n 9
date -Is
hostname
lscpu | grep -E 'Model name|CPU\(s\)|Thread'
nvidia-smi --query-gpu=name,driver_version --format=csv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ ${3:-both} != T ]]; then
 (source ../CalliRewrite/scripts/env_seq.sh
 export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
 "$CALLIREWRITE_PYTHON" "$scripts/time_cr.py" "$run/P6" "$art/P6/manifest.json") || echo "CR failed; retain log and continue T"
fi
if [[ ${3:-both} != CR ]]; then
 third_party/StrokeExtraction/.venv/bin/python "$scripts/time_t.py"
fi
date -Is
