#!/bin/bash
# Data preparation: every output below was rebuilt on 2026-11-24 and compared with the files used by the final submission
# (identical; game lists compared on their decompressed content).
# Needs: the official training CSVs (train_<rank>.csv from aicup2026_go_training_v1.1.tar.xz; scripts/fetch_official_data.sh)
# in $TRAIN_CSV, the test files in $TESTS, and the player-level split manifest of the first baseline (see README, "Artifacts").
set -eu
ROOT=${CHAL1_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}
TRAIN_CSV=${TRAIN_CSV:-artifacts/20261111-humansl-full-budget/source/training}
TRAIN_TAR=${TRAIN_TAR:-artifacts/20261111-humansl-full-budget/source/aicup2026_go_training_v1.1.tar.xz}
TESTS=${TESTS:-tests}
SPLIT_ROOT=${SPLIT_ROOT:-artifacts/20260930-003853/export-unpacked}      # holds manifests/split_manifest.csv.gz

# 1. official questions -> one record per game (colour of the question's player, SGF moves)
$PY data_prep/official_se_human_infer.py prepare --tests-dir "$TESTS" --output-dir artifacts/20261104-official-se-human
# 2. calibration cohort 1: 500 players x 20 games, balanced by rank (400 train + 100 sealed players of the split manifest)
$PY data_prep/official_20game_cohort.py --artifact-root "$SPLIT_ROOT" --v11-csv-dir "$TRAIN_CSV" --v11-archive "$TRAIN_TAR" \
  --output-dir artifacts/20261104-cohort20
# 3. calibration players 2-5 (calib0..3): about 2,000 more labelled players, games of cohort 1 excluded
$PY data_prep/dense_prepare_calib.py --csv-dir "$TRAIN_CSV" --exclude-games artifacts/20261104-cohort20/games.jsonl.gz \
  --out artifacts/20261111-dense/calib_games
# 4. pack every training game and every scanned game into move arrays (identity models, read-outs)
$PY identity/pack_moves.py artifacts/20261112-identity/data
# 5. winner proxy (did the owner play the last move) -> lastown.npz, used by mlread.py ow=1
$PY identity/lastown.py artifacts/20261112-identity/data artifacts/20261117-direct
# The cached cross-validation questions (identity/qcache.py) and the player folds (identity/make_folds.py) need the HumanSL
# scans and the first identifiers; they are made in scripts/train_identifiers.sh, between the two training rounds.
