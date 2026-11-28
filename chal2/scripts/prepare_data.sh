#!/bin/bash
# Data preparation.  The commands are the ones that were run; the files they wrote are also distributed (ARTIFACTS.sha256),
# so this script is only needed to start again from the official files.
#   TRAIN_DIR=<folder with the official train_*.csv> bash scripts/prepare_data.sh
# Official inputs (not distributed):
#   $TRAIN_DIR/train_*.csv                                    official training data (aicup2026-go-dataset v1.1, 1,000,000 rows)
#   data/official_tests.zip                                   aicup2026_player_identification_v2_tests_20261108_fix_readme.zip
#   aicup2026_player_identification_tests_20261030.zip        first test archive (first-format pools), in the repository root
# Distributed inputs: the player split lists chal2/artifacts/v2-20261111/token-pretrain-700k/{source/classes.json,
#   inner/source_players.json, excluded_benchmark_players.json} and the two local benchmark pools in
#   chal2/artifacts/v2-20261111/benchmark-disjoint/ (drawn on 2026-11-11, seed 20261111).
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}
A=chal2/artifacts/v2-20261111; SEQ=${SEQ_DATA:-$A/seq-data}
log() { echo "$(date +%H:%M:%S) $*"; }

# 1. game records -> token arrays (CPU, about one minute).  train.npz: 770,355 games of 6,153 training players;
#    dev.npz: 50,993 games of 1,200 held-out players (600 "discovery" + 600 "inner", at most 84 games each, seed 20261112);
#    pools.npz / pools.json: the two official pools and the two local benchmark pools (28,400 games).
#    Only handicap 0/1 games are kept; a token is point + 361 * (stone is White).  The output folder must be empty.
if [ ! -s "$SEQ/pools.npz" ]; then
  log "parse game records -> $SEQ"
  mkdir -p "$SEQ"
  $PY chal2/player_v2_seq_data.py --training "${TRAIN_DIR:?folder with train_*.csv}" --official data/official_tests.zip --artifacts $A --output "$SEQ"
fi
sha256sum "$SEQ/train.npz" "$SEQ/dev.npz" "$SEQ/pools.npz"
# expected: 1345eecd210b2fb782cc426a92cb6d5c4416adcf945f99050e709452bc1c5bd4  train.npz
#           a14e56d2a557dbb7f0d2265d436bcf01d7805a51800c5e50385473559e2188d9  dev.npz
#           ae889dfce88151ab7ff245fded31383061cb0ecebf0568e65fcfe0c6bc83b380  pools.npz
mkdir -p data; [ -s data/dev.npz ] || cp "$SEQ/dev.npz" data/dev.npz; [ -s data/train.npz ] || ln -f "$SEQ/train.npz" data/train.npz 2>/dev/null || cp "$SEQ/train.npz" data/train.npz

# 2. development questions.  make_pools draws, for each of the two player populations, four pools of 600 candidates with
#    ten reference games and questions of 1 / 2 / 3 / 5 games (pool seed 20261112); 100 questions per size are kept per
#    pool (seed 7), in the order below.  Existing lists must be reproduced exactly.
log "development question lists"
$PY - <<'PY'
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, 'chal2')
from player_v2_seq_train import SIZES, make_pools
dev = np.load('data/dev.npz'); out = Path('recovered_v14d/stack_root/harness'); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
for pool in make_pools(dev['player'], dev['population'], 4, 20261112):
    chosen = np.concatenate([rng.choice(np.flatnonzero(pool['q_size'] == size), 100, replace=False) for size in SIZES])
    chosen = chosen[rng.permutation(len(chosen))]
    path = out / f"pop{pool['population']}-r{pool['resample']}.json"
    if path.exists(): assert json.loads(path.read_text())['harness_question_index'] == chosen.tolist(), path
    else: path.write_text(json.dumps({'population': pool['population'], 'resample': pool['resample'], 'harness_question_index': chosen.tolist()}) + '\n')
print('8 lists of 400 questions')
PY

# 3. board-aware move features of the "x" sequence encoders (numba, under a minute): <name>_board.npz next to the token files.
#    Needed for training only (inference recomputes them through chal2/player_v2_legacy_sequence_embed.py).
if [ "${BOARD:-0}" = 1 ]; then log "board features"; $PY chal2/player_v2_seq_board.py --data "$SEQ"; fi

# 4. first-format pools: 16 sampled positions per game for the frozen SE network (80 reference + 20 held-out games per
#    candidate, seed 20261104).  The style / pattern branches read the test archive directly.
if [ "${OLD_POOLS:-0}" = 1 ]; then
  log "first-format pools: network inputs"
  $PY chal2/neural_data.py prepare --archive aicup2026_player_identification_tests_20261030.zip --output chal2/artifacts/20261104-neural-data-aligned \
      --moves-per-game 16 --holdout-games 20 --seed 20261104 --partition-dir chal2/artifacts/style-baseline
fi
log "done"
