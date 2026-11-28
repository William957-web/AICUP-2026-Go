#!/bin/bash
# Colab job, part 2 (2026-11-24): after refit_v9k.sh, recompute on the same VM (the vectors of all 14 models are in emb/)
# everything else of v9k that only the workstation had produced, with the commands used there:
#   reverse lookup   rev_cv4.py emb seqe5 ; rev_official2.py emb seqe5                 -> matches_seqe5.npz, official_matches_seqe5.npz
#   verifier inputs  rev_feats.py (CV, official) ; sp_feats2.py emb data seqe5 100 4  -> rev_feats_*seqe5.npz, sp2_feats_*seqe5.npz
#   CV read-outs     mlread.py seqf<f>+seqc+seqc3+seqd5+seqe5 exclude=emb/fold<f>.npy ow=1 suffix=_cv_ow (chainW4.sh)
#                    -> terms_ml_seqf<f>-seqc-seqc3-seqd5-seqe5_l3_cv_ow.npz (style tilt, prior shift, official-like CV)
# The CPU steps (features) run while the GPU fits the CV read-outs. Needs emb/qcache_r2k2.npz (uploaded) and
# code/{rev_cv4,rev_official2,rev_feats,sp_feats2,seq_id}.py. Every step is skipped when its output exists.
# Last: ev_/bank_ of seqc and seqa (inputs of the reverse lookup table, verifier and style tilt) from the saved weights.
set -u; cd "${WORK:-/content/rk}" || exit 1      # WORK: work folder with code/ data/ models/ emb/
log() { echo "$(date +%m-%d_%H:%M:%S) $*" >> idout/refit.log; }
log "part 2 start"
run() { local out=$1 lg=$2; shift 2
  [ -s emb/$out ] || { log "$out"; "$@" > idout/$lg 2>&1; log "$out exit $?"; }; }
run matches_seqe5.npz rev_cv4.log python3 -u code/rev_cv4.py emb seqe5
run official_matches_seqe5.npz rev_official2.log python3 -u code/rev_official2.py emb seqe5
cpu() {
  run rev_feats_seqe5.npz rev_feats.log python3 -u code/rev_feats.py emb seqe5 matches_seqe5.npz 100
  run rev_feats_official_seqe5.npz rev_feats_official.log env OFFICIAL=official_matches_seqe5.npz python3 -u code/rev_feats.py emb seqe5 x 100
  run sp2_feats_official_seqe5.npz sp_feats2.log python3 -u code/sp_feats2.py emb data seqe5 100 4
}
cpu & CPID=$!
P="seqc+seqc3+seqd5+seqe5"
for f in 0 1 2 3 4; do
  run terms_ml_seqf$f-seqc-seqc3-seqd5-seqe5_l3_cv_ow.npz ml_f${f}p_ow.log python3 -u code/mlread.py emb seqf$f+$P cuda:0 3 exclude=emb/fold$f.npy bs=2048 ow=1 suffix=_cv_ow
done
# evaluation outputs of the first identifiers (ev_*: posteriors of every scanned game side, bank_*: top classes of every
# training game), written by seq_id.py at the end of training; --epochs 0 writes them from the saved weights
mkdir -p idout/regen
for th in seqc:calib seqa:none; do t=${th%%:*}; h=${th##*:}
  [ -s idout/regen/bank_$t.npz ] || { log "ev/bank $t"; python3 -u code/seq_id.py --data data --out idout/regen --tag $t --held $h --init models/model_$t.pt --epochs 0 > idout/regen_$t.log 2>&1; log "ev/bank $t exit $?"; }
done
wait $CPID
log "part 2 done"
