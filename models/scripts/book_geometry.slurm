#!/bin/bash
#SBATCH --job-name=book-geometry
#SBATCH --cpus-per-task=6
#SBATCH --mem=20G
#SBATCH --time=01:30:00
set -euo pipefail
out=${1:?new run directory}
exec 9>"$out/.lock"
flock -n 9
exec 8<data/.chtr_mmah_lmdb.lock
flock -s 8
export PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES="" MPLCONFIGDIR="$out/mpl"
py=third_party/StrokeExtraction/.venv/bin/python
date -Is
"$py" -m unittest models.tests.test_book_geometry
if [[ ${2:-val} == sensitivity ]]; then
    "$py" -u models/scripts/book_geometry_sensitivity.py "$out"
else
    "$py" -u models/scripts/evaluate_book_geometry.py "$out" "${2:-val}"
fi
date -Is
