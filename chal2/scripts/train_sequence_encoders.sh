#!/bin/bash
# Training commands of the nine sequence encoders of the final fusion, with the arguments stored in each checkpoint
# (work/seq/<name>/best.pt, key "config").  They were trained on Colab (A100 or L4, torch 2.14) on 2026-11-12 ... 11-16.
# Training data: chal2/artifacts/v2-20261111/seq-data (train.npz = 770,355 games of 6,153 players; dev.npz = the 1,200
# held-out players that choose the checkpoint (inner) and report it (discovery)).  GPU training is not bit-reproducible:
# the released weights are the ones the submission uses.
#   BOARD=1 bash scripts/prepare_data.sh        first: <name>_board.npz for --board / --board2
#   bash scripts/train_sequence_encoders.sh [name ...]
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"; PY=${PY:-python3}
DATA=${SEQ_DATA:-chal2/artifacts/v2-20261111/seq-data}; OUT=${SEQ_OUT:-out/train/seq}
want() { [ $# -eq 0 ] && return 0; local n=$1; shift; for x in "$@"; do [ "$x" = "$n" ] && return 0; done; return 1; }
A="$PY chal2/player_v2_seq_train.py --data $DATA"      # whole-game encoder (both players' moves), cosine softmax + supervised contrastive
B="$PY chal2/player_v2_famb_train.py --data $DATA"     # one-side encoder (the target player's moves with local pattern features)
run() { local name=$1; shift; want "$name" "${SELECT[@]}" || return 0; echo "$(date +%H:%M:%S) $name"; "$@" --output "$OUT/$name"; }
SELECT=("$@")

# whole-game family: board-aware move codes, rank auxiliary loss 0.2, masked-move auxiliary loss; the last step is kept
run x2_mask          $A --steps 12000 --board  --rank-weight 0.2 --mask-prob 0.15 --eval-every 2000 --max-minutes 85
run x3_mask_b2       $A --steps 14000 --board2 --rank-weight 0.2 --mask-prob 0.2  --eval-every 2000 --max-minutes 100
run x4_big_mask      $A --steps 20000 --board2 --rank-weight 0.2 --mask-prob 0.2  --width 320 --layers 8 --hidden 1280 --identities 192 \
                        --warmup 1000 --ema 0.999 --eval-every 2000 --max-minutes 200
run x6_mask30_b2     $A --steps 14000 --board2 --rank-weight 0.2 --mask-prob 0.3  --eval-every 2000 --max-minutes 45
run x8_mask_b2_seed2 $A --steps 14000 --board2 --rank-weight 0.2 --mask-prob 0.2  --seed 2 --eval-every 2000 --max-minutes 100
# one-side family: 10 epochs, batch 512; the epoch with the best inner-player score is kept (fb1: 7, fb3: 8, fb5: 7, fb7: 8)
run fb1              $B --max-minutes 240
run fb3_mask         $B --mask-prob 0.15 --drop 0.05 --seed 2  --max-minutes 240
run fb5_hyb_mask     $B --board --mask-prob 0.15 --drop 0.05 --seed 4  --max-minutes 240
run fb7_hyb_mask_s2  $B --board --mask-prob 0.15 --drop 0.05 --seed 21 --max-minutes 120
