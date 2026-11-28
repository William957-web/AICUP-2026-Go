#!/bin/bash
# First-format pools (400 candidates with 100 reference games, questions of 5/10/15/20 games; the 800 rows that have not
# changed since 2026-11-04): four branches fitted per pool on the candidates' reference games, fixed-weight fusion, and
# a one-to-one assignment.  The programs' defaults are the settings that were used (they are recorded in the manifest of
# every output folder); all read aicup2026_player_identification_tests_20261030.zip from the repository root.
# Only the frozen-network features need a GPU (460 s on a Colab A100); the rest runs on a CPU.
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}; A=chal2/artifacts
$PY chal2/style_baseline.py                                   # 80/20 game split per candidate (seed 20261104), Dirichlet-multinomial style scores
$PY chal2/style_infer.py                                      # the same model on all 100 reference games -> $A/style-official
$PY chal2/linear_style.py                                     # TF-IDF + one-vs-rest LinearSVC (C = 1) on the split
$PY chal2/linear_style_official.py                            # refit on 100 games -> $A/linear-official
for pool in public private; do $PY chal2/local_patterns.py --pool $pool; done      # 3x3 patterns around the move
$PY chal2/pattern_infer.py                                    # -> $A/pattern-official
OLD_POOLS=1 bash scripts/prepare_data.sh                      # 16 positions per game for the frozen network
$PY chal2/extract_se.py --input $A/20261104-neural-data-aligned --output $A/se-features --checkpoint chal2/models/se_infty_go.pt   # GPU
$PY chal2/neural_head.py --features $A/se-features --data-dir $A/20261104-neural-data-aligned --output $A/neural-heads            # identity head, epoch chosen on the split
$PY chal2/neural_infer.py --features $A/se-features --data-dir $A/20261104-neural-data-aligned --selection $A/neural-heads --output $A/neural-official
$PY chal2/ensemble.py select --include-neural --include-patterns --output-dir $A/ensemble      # weights 1 / 0.25 / 0.25 / 1 (style / linear / patterns / network)
$PY chal2/ensemble.py infer --config $A/ensemble/config.json --output-dir $A/ensemble/official --submission out/submission_ensemble.csv
$PY chal2/assignment_model.py --ensemble $A/ensemble --output out/oldpool/assignment --submission out/oldpool/submission_assignment.csv
