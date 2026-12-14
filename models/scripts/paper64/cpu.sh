#!/bin/bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export MPLCONFIGDIR="${PAPER_RUN:-models/runs/paper_r4/20261214_2144}/mpl-$SLURM_JOB_ID"
exec 8<data/.chtr_mmah_lmdb.lock
flock -s 8
script="$1"; shift; exec third_party/StrokeExtraction/.venv/bin/python -u "models/scripts/paper64/$script" "$@"
