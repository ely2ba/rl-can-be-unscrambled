#!/bin/bash
# The whole recount from the two archives in data/one_log. Needs numpy; PYTHON=... chooses another Python.
cd "$(dirname "$0")" && mkdir -p runs work || exit 1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for a in packed truth; do tar xf ../../../data/one_log/$a.tar -C runs || exit 1; done
cp ../readings.json ../audit.json runs/
run() { echo; echo "== $*"; "${PYTHON:-python}" -B "$@" || exit 1; }
for p in p1_log p2_prep p2_mine p3_control p4_judges p4_weights p4_better p4_drift words_tab; do run $p.py; done
for k in 5 10 15 20; do run p4_vote.py $k; done
for p in p5_finished p5b p6_hidden p6b_strength p6c_direct p6d_search p6e_count p6f_search2 p6g_eps; do run $p.py; done
