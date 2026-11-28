#!/bin/bash
# Final CPU stage: from the released intermediate files to the submission file.  These are the steps (and arguments) that
# produced the final submission (sha256 c37e4844...); on the released files they give the identical file (checked on a
# Colab VM with torch 2.14.1 and on a laptop with Python 3.13.3 / torch 2.12.1 / numpy 2.2.6; about half a minute).
#
# Inputs (all listed in ARTIFACTS.sha256 unless marked "official")
#   data/official_tests.zip                                official: aicup2026_player_identification_v2_tests_20261108_fix_readme.zip
#   aicup2026_player_identification_tests_20261030.zip     official: the first test archive (only for the check of the 800 old rows)
#   data/dev.npz, chal2/artifacts/v2-20261111/seq-data/pools.{npz,json}      parsed game records (scripts/prepare_data.sh)
#   recovered_v14d/stack_root/harness/pop*-r*.json          the eight lists of development questions
#   work/stack/branches/<expert>-pop<p>-r<r>.npz            development score matrices of the 12 encoders (scripts/run_inference.sh)
#   work/official_matrices/<pool>/<expert>.npz              official score matrices of the 12 encoders
#   work/{models,seq}/<expert>/{dev,pools}_embeddings.npy, pools_export.json, pools_rows.npy, final.pt | best.pt
#                                                            (the matrices are tied to these files by sha256)
#   work/idrankh/{branches,official}/                       opponent-identity rank expert
#   reference_submission_v14l.csv                           row order and the 800 rows of the first-format pools
#   chal2/artifacts/ensemble/                               four-branch score matrices of the first-format pools
# Outputs: out/$TAG/{gate.npz, manifest.json, dev/, official_*/, submission_clean_K13.csv}, out/$TAG/oldpool/
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}; TAG=${TAG:-rebuild}
export CHAL2_ROOT=$ROOT CHAL2_WORK=${CHAL2_WORK:-$ROOT/work} CHAL2_OUT=${CHAL2_OUT:-$ROOT/out}
OLD_TESTS=${CHAL2_OLD_TESTS:-$ROOT/aicup2026_player_identification_tests_20261030.zip}
log() { echo "$(date +%H:%M:%S) $*"; }

# 1. new-format pools: fit the gate on the development questions (13 experts, no base score, L2 0.0003), score the two
#    official pools, decode with beta 8, write the 1,600-row file (the 800 old rows are copied from the reference file)
log "fusion, decoding, submission file"
mkdir -p "$CHAL2_OUT/$TAG"
$PY work/clean_stack.py final --config K13 --reg 0.0003 --tag "$TAG" > "$CHAL2_OUT/$TAG/clean_final.log" 2>&1 || { tail -5 "$CHAL2_OUT/$TAG/clean_final.log"; exit 1; }
grep -E "^FINAL_NUMBERS" "$CHAL2_OUT/$TAG/clean_final.log"

# 2. first-format pools: the global one-to-one assignment on the saved four-branch scores; its 800 rows must equal the
#    800 old rows of the file written in step 1
if [ -s "$OLD_TESTS" ]; then
  log "first-format pools: assignment"
  $PY chal2/assignment_model.py --ensemble chal2/artifacts/ensemble --output "$CHAL2_OUT/$TAG/oldpool/assignment" \
      --submission "$CHAL2_OUT/$TAG/oldpool/submission_assignment.csv" --archive "$OLD_TESTS" > "$CHAL2_OUT/$TAG/oldpool.log"
  $PY - "$CHAL2_OUT/$TAG/oldpool/submission_assignment.csv" "$CHAL2_OUT/$TAG/submission_clean_K13.csv" <<'PY'
import csv, sys
old = {r[0]: r for r in csv.reader(open(sys.argv[1]))}; new = {r[0]: r for r in csv.reader(open(sys.argv[2]))}
ids = [q for q in new if q.startswith(('pub_q_', 'priv_q_'))]
assert len(ids) == 800 and all(old[q] == new[q] for q in ids), 'the old rows differ from the assignment result'
print('800 old rows equal the assignment result')
PY
else
  log "first test archive not found ($OLD_TESTS): the check of the 800 old rows is skipped"
fi
log "done"; sha256sum "$CHAL2_OUT/$TAG/submission_clean_K13.csv"
