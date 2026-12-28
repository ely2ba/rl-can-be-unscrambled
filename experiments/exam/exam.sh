#!/bin/bash
# THE FINAL EXAM, one command:   bash exam.sh            (stopped? start it again, it goes on where it was; it takes hours, so better:  nohup bash exam.sh > /dev/null 2>&1 &   and look into <EXAM_WORK>/exam.log)
# only look whether the package is the sealed one and whether this machine has what it needs:   bash exam.sh check
# EXAM_PYTHON: the Python to use.  EXAM_WORK: folder for downloads and results (650 MB, not inside this one).  EXAM_SUMS: sums.c compiled again, only for a processor without AVX2
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=/nonexistent          # compiled leftovers are neither written nor read
PY=${EXAM_PYTHON:-/tmp/claude-0/s/625040582971/scratchpad/gvenv/bin/python}
sealed=$(grep -E '^[0-9a-f]{64}  ' SEAL.txt)
[ -n "$sealed" ] && echo "$sealed" | sha256sum -c --quiet - || { echo "A FILE OF THE PACKAGE IS NOT THE SEALED ONE. Nothing is run."; exit 1; }
strange=$(comm -13 <(echo "$sealed" | cut -c67- | sort) <(find . -type f ! -name SEAL.txt ! -path '*/__pycache__/*' | sed 's|^\./||' | sort))
[ -z "$strange" ] || { echo "THERE ARE FILES THAT DO NOT BELONG TO THE PACKAGE: $strange. Nothing is run."; exit 1; }
echo "the package is the sealed one: $(echo "$sealed" | wc -l) files"
"$PY" -B ready.py || { echo "THIS MACHINE CANNOT RUN THE EXAM AS IT IS (no reason given above? then its processor cannot run _sums.so: compile sums.c as its first lines say and name the file in EXAM_SUMS). Nothing is fetched."; exit 1; }
[ "$1" = check ] && exit 0
exec "$PY" -B exam.py
