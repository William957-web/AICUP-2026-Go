#!/bin/bash
# Final CPU stage: from the outputs of the GPU stage to the submission file. These are the steps (and arguments) that
# produced the final submission (sha256 33d7c4cf...); rerunning them on the released intermediate files gives the
# identical file (checked with Python 3.14.8 / numpy 2.5.5 and Python 3.13.3 / numpy 2.2.6).
#
# Inputs
#   $CHAL1_W   (default artifacts/20261117-direct): qcache_r2k2.npz, matches_seqe5.npz, official_matches_seqe5.npz,
#              rev_feats_seqe5.npz, rev_feats_official_seqe5.npz, sp2_feats_seqe5.npz, sp2_feats_official_seqe5.npz,
#              terms_ml_seqc-seqc3-seqd5-seqe5_l3.npz, terms_ml_<14 identifiers>_l3{_ow,_h0_ow,_h1_ow}.npz,
#              terms_ml_seqf<f>-seqc-seqc3-seqd5-seqe5_l3_cv_ow.npz (f = 0..4)
#   $CHAL1_EMB (default artifacts/20261119-emb): e_seqe5.npz, e_ngc.npz (style vectors)
#   $CHAL1_OUT (default artifacts/20261112-identity/out): ev_seqa.npz, bank_seqa.npz, ev_seqc.npz, bank_seqc.npz
#   artifacts/20261112-identity/data/aux.npz, artifacts/20261111-dense/submissions/v3_probabilities.csv (HumanSL base),
#   tests/sample_submission_rank.csv
# Outputs in $CHAL1_W: rev_verify_logit_sp2c.npy, official_rev_verify_seqe5_sp2c.npz, official_style_tilt.npz,
#   v9i_{submission,probabilities}.csv, prior_shift.npz, cv_posterior_v9i.npy, v9k_{submission,probabilities}.csv
# The two verifier steps use scikit-learn's HistGradientBoosting (OpenMP): under a minute each on a 12-core server. On a
# hybrid CPU (performance + efficiency cores) set OMP_NUM_THREADS to the number of performance cores: on an Intel Core
# Ultra 7 255H the default 16 threads took 48 minutes per step, OMP_NUM_THREADS=6 took 30 seconds.
set -eu
ROOT=${CHAL1_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}
export CHAL1_ROOT=$ROOT CHAL1_W=${CHAL1_W:-$ROOT/artifacts/20261117-direct}; W=$CHAL1_W
N=seqa-seqa3-seqda-seqea-seqga-seqf0-seqf1-seqf2-seqf3-seqf4-seqc-seqc3-seqd5-seqe5
T="$W/terms_ml_${N}_l3_ow.npz+$W/terms_ml_${N}_l3_h0_ow.npz+$W/terms_ml_${N}_l3_h1_ow.npz"   # the three identity read-outs
COLS=$($PY -c "print(','.join(str(7*k+j) for k in range(8) for j in (0,1,5,6)))")          # sparse features used (32 of 56)
log() { echo "$(date +%H:%M:%S) $*"; }

# 1. reverse-lookup verifier: CV logits (training data of the official verifier), then the official candidates (5 seeds)
log "verifier (CV)";       F2=sp2_feats_seqe5.npz F2COLS=$COLS OUTSUF=_sp2c $PY identity/rev_verify.py > $W/log_rev_verify.txt
log "verifier (official)"; F2=sp2_feats_seqe5.npz F2OFF=sp2_feats_official_seqe5.npz F2COLS=$COLS OUTSUF=_sp2c $PY identity/rev_verify_official.py seqe5 5 > $W/log_rev_verify_official.txt
# 2. style tilt: ridge from the mean own-side style vector (seqe5 + ngc) to the residual of the fused CV posterior
log "style tilt";          $PY identity/style_tilt.py seqe5+ngc 0.03 > $W/log_style_tilt.txt
# 3. v9i = fusion without the prior shift (its official probabilities feed the estimate of the official rank mix)
FUSE="REV=$W/official_matches_seqe5.npz REV_VERIFY=$W/official_rev_verify_seqe5_sp2c.npz REV_A=1.5 REV_B=-4 TILT=$W/official_style_tilt.npz TILT_BETA=6"
log "v9i";                 env $FUSE $PY identity/ml_submit.py "$T" 0.03 0.85 0.5 "$W/v9i" > $W/log_ml_submit_v9i.txt
# 4. prior shift: rank mix of the official questions (EM) versus the calibration questions (250 players per rank)
log "prior shift";         V9I_PROBS=$W/v9i_probabilities.csv $PY identity/prior_shift.py > $W/log_prior_shift.txt
# 5. final fusion with the size-dependent prior shift
log "v9k";                 env $FUSE PRIOR_LAM="5:1.0,10:0.78,15:0.46,20:0.15" $PY identity/ml_submit.py "$T" 0.03 0.85 0.5 "$W/v9k" ${REF:-} > $W/log_ml_submit.txt
grep -E "differs from|self-estimated" $W/log_ml_submit.txt || true
sha256sum $W/v9k_submission.csv
