#!/bin/bash
# The declared cross-validation that fixed the fusion (2026-11-24, before any number was seen):
#   configurations  K4  = R384_96, R512_96, R384_48, idrankh
#                   K13 = K4 + the nine sequence encoders
#                   K26 = K13 + 11 pattern tables + two sparse branches of the earlier stack
#   gate L2         0.0003 / 0.001
#   rule            the SMALLEST configuration whose inner out-of-fold score is within 0.002 of the best one
# Only the 600 "inner" development players choose (four player-grouped folds); the other three numbers are read once
# afterwards.  Recorded result (records/selection_study/): K4 0.78645, K13 0.79411, K26 0.79503 -> K13, L2 0.0003.
# K4 and K13 can be recomputed from the released development matrices with the command below.  K26 additionally needs
# the score matrices of the earlier stack (not released: they cannot be recomputed from the game records, which is why
# that configuration was the largest candidate and not the chosen one); `clean_stack.py study` is the original command.
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}
export CHAL2_ROOT=$ROOT CHAL2_WORK=${CHAL2_WORK:-$ROOT/work} CHAL2_OUT=${CHAL2_OUT:-$ROOT/out}
$PY - <<'PY'
import json, sys
from pathlib import Path
import os
sys.path.insert(0, os.environ['CHAL2_WORK']); import clean_stack as cs
from evaluate_decision_recovery import grouped_oof, value
base = cs.dev_questions(); out = cs.OUT / 'select'; trials = []
for name in ('K4', 'K13'):
    d1 = cs.dev_data(base, 1, cs.CONFIGS[name], cs.NEW, recomputed=True)
    for reg in cs.REGS:
        s = grouped_oof(d1, reg, out / f'{name}_reg{reg}' / 'inner')
        trials.append({'configuration': name, 'experts': len(cs.CONFIGS[name]), 'reg': reg, 'inner_oof': float(value(d1, s))}); print(json.dumps(trials[-1]), flush=True)
(out / 'inner_trials.json').write_text(json.dumps(trials, indent=1) + '\n')
PY
