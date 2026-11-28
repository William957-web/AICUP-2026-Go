#!/bin/bash
# The two all-player recognisers behind the opponent-identity rank expert (idrankh): seqa and seqa3.  They are models of
# our rank-prediction entry (the other task of this competition, ../chal1 in this repository) trained on that task's
# official training games; the commands below are the ones in ../chal1/scripts/train_identifiers.sh, and the three files
# of chal1_identity/ are identical to the files of the same name in ../chal1/identity/.  Each run also writes the read-out
# tables ev_<tag>.npz and bank_<tag>.npz that work/chal1id/ holds.  DATA = the per-move arrays made by the data
# preparation of ../chal1 (identity/pack_moves.py); trained on a Colab A100 (seqa: about 53 minutes).
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}
DATA=${CHAL1_DATA:?folder with moves_train.npz, moves_eval.npz, aux.npz}; OUT=${CHAL1_OUT:-work/chal1id}
$PY chal1_identity/seq_id.py --data "$DATA" --out "$OUT" --tag seqa  --held none --epochs 10 --save-model
$PY chal1_identity/seq_id.py --data "$DATA" --out "$OUT" --tag seqa3 --held none --epochs 12 --drop 0.25 --splice 0.5 --seed 1 --save-model
