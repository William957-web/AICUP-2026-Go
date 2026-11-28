#!/bin/bash
# Clean line, the whole inference pipeline in one script (2026-11-24, Colab): game records + saved weights -> CSV.
# Inputs that must be in place (staged by the commands recorded in AUDIT, every file sha256-checked):
#   $CHAL2_ROOT            restored working root: parsed game records (data/dev.npz, seq-data/pools.npz + pools.json),
#                                     the official KataGo source (official_main/), models/main.ckpt, the harness question lists,
#                                     the code of chal2/ and chal2/review/
#   $CHAL2_WORK/models/<R>/    final.pt + complete.json of R384_96, R512_96, R384_48
#   $CHAL2_WORK/seq/<M>/       best.pt of the nine sequence encoders (+ clean_seq_models.txt with their sha256)
#   $CHAL2_WORK/chal1id/       model_seqa(3).pt, bank_seqa(3).npz, ev_seqa(3).npz, idread.py, seq_id.py
# Steps: native feature library -> 96-position features (official, development) -> embeddings of the three hybrids and
# the nine sequence encoders -> development branch matrices -> opponent-identity rank expert -> official matrices ->
# fusion from zero, decoding, CSV.  Every step is skipped when its output exists, so the script can be restarted.
# CONFIG and REG come from the declared study (clean_stack.py study): K13, 0.0003.
#   setsid nohup bash clean_pipeline.sh K13 0.0003 [WORKERS [TAG]] > $CHAL2_WORK/pipeline.log 2>&1 < /dev/null &
# TAG names the output folder $CHAL2_OUT/TAG (default run1); a repeat run in an emptied work folder uses another tag.
set -u
CONFIG=${1:?config}; REG=${2:?reg}; WORKERS=${3:-8}; TAG=${4:-run1}
R=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; O=${CHAL2_WORK:-$R/work}; export CHAL2_ROOT=$R CHAL2_WORK=$O
umask 077; cd "$R" || exit 1
export NUMPY_MADVISE_HUGEPAGE=0
step() { echo "$(date +%T) $*"; }
if [ ! -s "$R/native_backend/libchal2_inputs.so" ]; then
  step "build native feature library"
  python3 "$R/build_native_katago_inputs.py" --root "$R" --wrapper "$R/native_katago_inputs.cpp" --output "$R/native_backend" > "$O/native_build.log" 2>&1 || { step "native build FAILED"; exit 1; }
fi
if [ ! -s "$O/official_rows.npy" ]; then      # the rows of the two official pools inside pools.npz (also written by clean_extract_chain.sh)
  python3 - <<'PY' || exit 1
import json, os, numpy as np
from pathlib import Path
data = Path(os.environ['CHAL2_ROOT']) / 'chal2/artifacts/v2-20261111/seq-data/pools.npz'
layout = json.loads(data.with_suffix('.json').read_text())
with np.load(data) as z:
    rows = np.flatnonzero(np.isin(z['pool'], [layout[k]['index'] for k in ('official_public2', 'official_private2')]))
assert len(rows) == 14200
np.save(Path(os.environ['CHAL2_WORK']) / 'official_rows.npy', rows)
PY
fi
step "sequence encoders (token input only)"
bash "$O/clean_seq_chain.sh" >> "$O/seq_chain.log" 2>&1 || { step "sequence encoders FAILED"; exit 1; }
if [ ! -s "$O/idrankh/report.json" ]; then
  step "opponent-identity rank expert"
  IDRANK_GPU_FRACTION=.3 python3 -u "$O/idrank_channel.py" --name idrankh --hide-dev-classes > "$O/idrankh.log" 2>&1 || { step "idrankh FAILED"; exit 1; }
fi
if [ ! -s "$O/features_official/complete.json" ] || [ ! -s "$O/features_dev/complete.json" ]; then
  step "96-position features"
  bash "$O/clean_extract_chain.sh" "$WORKERS" >> "$O/extract_chain.log" 2>&1 || { step "extraction FAILED"; exit 1; }
fi
for m in R384_96 R512_96 R384_48; do for s in pools dev; do
  [ -s "$O/models/$m/${s}_export.json" ] && continue
  python3 -u "$O/rebuild96_train.py" embed --name "$m" --set "$s" >> "$O/embed_$m.log" 2>&1 || { step "embed $m $s FAILED"; exit 1; }
  step "embedded $m $s"
done; done
step "development branch matrices"
python3 -u "$O/clean_stack.py" branches > "$O/clean_branches.log" 2>&1 || { step "branches FAILED"; exit 1; }
step "official matrices"
python3 -u "$O/clean_stack.py" official > "$O/clean_official.log" 2>&1 || { step "official matrices FAILED"; exit 1; }
step "fusion and submission file ($CONFIG, reg $REG)"
python3 -u "$O/clean_stack.py" final --config "$CONFIG" --reg "$REG" --tag "$TAG" > "$O/clean_final.log" 2>&1 || { step "final FAILED"; tail -5 "$O/clean_final.log"; exit 1; }
grep -E "^(FINAL_FOUR|CLEAN_BUILD)" "$O/clean_final.log" | cut -c1-1200
step "CLEAN_PIPELINE_COMPLETE"
