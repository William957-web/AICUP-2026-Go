#!/bin/bash
# Colab job (2026-11-24): refit the three read-outs of v9k (14 identifiers, winner-proxy types: all games / half 0 / half 1).
# Their fitted states (mlstate_*.pt) existed only on the training workstation, which was no longer reachable. Same commands as on the workstation:
#   vectors   emb_all_gpu.py for the four old models (as for v9c), seq_id3.py --init ... --epochs 0 --emb-out for the board
#             models (chain0.sh); the held-out sets must match the training run (class layout)
#   read-outs mlread.py with the arguments of chainW4.sh (_ow) and of the 11-19 fits (_h0_ow, _h1_ow, dbcpu=1)
# Layout under /content/rk: code/ (goseq.c goseq.py seq_net.py seq_id3.py seqboard.py mlread.py emb_all_gpu.py),
# data/ (aux.npz moves_train.npz moves_eval.npz), models/ (model_<tag>.pt), emb/ (lastown.npz fold0-4.npy classes_*.npy).
# Every step is skipped when its output exists, so the script can be started again after an interruption.
set -u; cd "${WORK:-/content/rk}" || exit 1      # WORK: work folder with code/ data/ models/ emb/
mkdir -p idout emb
log() { echo "$(date +%m-%d_%H:%M:%S) $*" >> idout/refit.log; }
log "start"
[ -s emb/aux.npz ] || cp data/aux.npz emb/
[ -s emb/half.npy ] || python3 -c "import numpy as np; a = np.load('data/aux.npz'); np.save('emb/half.npy', np.random.default_rng(2026).integers(0, 2, len(a['player'])).astype(np.int8))"
for t in seqa seqa3 seqc seqc3; do
  [ -s emb/train_opp_$t.npy ] || { log "vectors $t"; python3 -u code/emb_all_gpu.py $t 0 data models emb > idout/emb_$t.log 2>&1; log "vectors $t exit $?"; }
done
emb3() { local t=$1; shift
  [ -s emb/train_opp_$t.npy ] || { log "vectors $t"; python3 -u code/seq_id3.py --data data --out idout/tmp_$t --tag $t "$@" --board --mask-prob 0.15 --init models/model_$t.pt --epochs 0 --no-bank --emb-out emb > idout/emb_$t.log 2>&1; log "vectors $t exit $?"; }; }
emb3 seqda --held none
emb3 seqd5 --held calib
emb3 seqe5 --held calib --d 384 --layers 8
emb3 seqea --held none --d 384 --layers 8
emb3 seqga --held none --d 384 --layers 8
for f in 0 1 2 3 4; do emb3 seqf$f --held-file emb/fold$f.npy --d 384 --layers 8; done
ALL="seqa+seqa3+seqda+seqea+seqga+seqf0+seqf1+seqf2+seqf3+seqf4+seqc+seqc3+seqd5+seqe5"; AN=$(echo $ALL | tr + -)
fit() { local out=$1 lg=$2; shift 2
  [ -s emb/$out ] || { log "fit $out"; python3 -u code/mlread.py emb "$@" > idout/$lg 2>&1; log "fit $out exit $?"; }
  # a 24 GB card (L4) may not hold the vectors of all 14 models: same fit with the vectors in host memory (dbcpu=1, same numbers)
  [ -s emb/$out ] || { log "fit $out again with dbcpu=1"; python3 -u code/mlread.py emb "$@" dbcpu=1 > idout/${lg%.log}_dbcpu.log 2>&1; log "fit $out exit $?"; }; }
fit terms_ml_${AN}_l3_ow.npz ml_off14_ow.log $ALL cuda:0 3 bs=2048 ow=1 suffix=_ow
fit terms_ml_${AN}_l3_h0_ow.npz ml_off14_h0_ow.log $ALL cuda:0 3 half=0 bs=2048 ow=1 dbcpu=1 suffix=_h0_ow
fit terms_ml_${AN}_l3_h1_ow.npz ml_off14_h1_ow.log $ALL cuda:0 3 half=1 bs=2048 ow=1 dbcpu=1 suffix=_h1_ow
log "all done"
