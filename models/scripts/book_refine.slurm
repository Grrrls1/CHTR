#!/bin/bash
#SBATCH --job-name=book-refine
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=06:30:00
set -euo pipefail
out=${1:?new run directory}
exec 9>"$out/.lock"
flock -n 9
exec 8<data/.chtr_mmah_lmdb.lock
flock -s 8
export CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=third_party/StrokeExtraction/.venv/bin/python
date -Is
"$py" -m unittest models.tests.test_book_refine
"$py" -u models/scripts/book_refine.py "$out"
date -Is
