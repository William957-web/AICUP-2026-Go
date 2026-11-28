#!/bin/bash
# Training commands of the 15 identifiers of the final submission (14 read-out members + the n-gram model ngc), exactly
# as they were run (GPU: Colab A100 for seqa, seqa3, seqc, seqc3, seqda; one RTX 4090 for the others; ngc on CPU).
# GPU training is not bit-reproducible, so a rerun gives slightly different weights; the released weights are the ones
# the final submission used (README, "Artifacts").
# Each model writes model_<tag>.pt (and, for seq_id.py / seq_id2.py, ev_<tag>.npz + bank_<tag>.npz) to --out.
# The read-out stage expects the weights in artifacts/20261112-identity/models/.
# --board models: seqboard.py uses numba when installed; without numba, precompute the tactical codes with
# identity/bcode_pre.py and put identity/remote/shim/seqboard.py in front of identity/ on PYTHONPATH.
set -eu
ROOT=${CHAL1_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}
DATA=${DATA:-artifacts/20261112-identity/data}; OUT=${OUT:-artifacts/20261112-identity/out}; EMB=${EMB:-work/emb}
mkdir -p "$OUT" "$EMB"
BOARD="--board --mask-prob 0.15 --drop 0.05"          # tactical codes + masked-move auxiliary loss
BIG="--d 384 --layers 8"                              # large version (default d 256, 6 layers)

# ---- round 1 (2026-11-12 .. 11-16) --------------------------------------------------------------------------------------
# --held calib = the 2,463 calibration players are left out (conservative models, honest CV); --held none = all players
$PY identity/seq_id.py  --data $DATA --out $OUT --tag seqc  --held calib --epochs 10 --save-model
$PY identity/seq_id.py  --data $DATA --out $OUT --tag seqa  --held none  --epochs 10 --save-model
$PY identity/seq_id.py  --data $DATA --out $OUT --tag seqc3 --held calib --epochs 12 --drop 0.25 --splice 0.5 --seed 1 --save-model
$PY identity/seq_id.py  --data $DATA --out $OUT --tag seqa3 --held none  --epochs 12 --drop 0.25 --splice 0.5 --seed 1 --save-model
$PY identity/seq_id2.py --data $DATA --out $OUT --tag seqda --held none  --epochs 10 $BOARD --seed 4 --save-model

# ---- cached CV questions and player folds ---------------------------------------------------------------------------------
# qcache.py also stores the evidence of an older recipe (ev_seqc, ev_seqc3 and ev_seqd of the gate model seqd, not used by
# the final submission; ev_seqd.npz is in the released artifacts). Needs the HumanSL scans (dense/).
$PY identity/qcache.py 2 2
$PY identity/make_folds.py

# ---- round 2 (2026-11-16 .. 11-18), seq_id3.py; --emb-out writes the vectors used by mlread.py --------------------------
E="--save-model --no-bank --emb-out $EMB"
$PY identity/seq_id3.py --data $DATA --out $OUT --tag seqd5 --held calib $BOARD --epochs 12 --seed 5 $E
$PY identity/seq_id3.py --data $DATA --out $OUT --tag seqe5 --held calib $BOARD $BIG --epochs 14 --seed 6 $E
# seqea was started with --epochs 14 and continued by the training queue (--resume) with --epochs 12; the released weights
# are that run
$PY identity/seq_id3.py --data $DATA --out $OUT --tag seqea --held none $BOARD $BIG --epochs 12 --seed 8 --bucket --lean --bs 320 $E
$PY identity/seq_id3.py --data $DATA --out $OUT --tag seqga --held none $BOARD --splice 0.5 $BIG --epochs 12 --seed 9 --bucket --lean --gpu-frac 0.55 --bs 320 $E
# fold models: each leaves out one fold of calibration players (official-like CV) and joins the final read-out
for f in 0 1 2 3 4; do
  extra=""; [ $((f % 2)) -eq 1 ] && extra="--splice 0.5"
  $PY identity/seq_id3.py --data $DATA --out $OUT --tag seqf$f --held-file artifacts/20261117-direct/folds/fold$f.npy $BOARD $extra $BIG \
    --epochs 12 --seed $((30 + f)) --bucket --lean --gpu-frac 0.55 --bs 320 $E
done
# n-gram bag-of-terms identifier (CPU, about 15-20 minutes with 8 threads); only used by the style tilt
$PY identity/ngram_id.py --data $DATA --emb artifacts/20261119-emb --models artifacts/20261112-identity/models --tag ngc --held calib \
  --epochs 3 --tokdrop 0.4 --threads 8 --scratch work/ngc_tmp
