#!/bin/bash
# Training of the three KataGo-feature hybrid encoders (R384_96, R512_96, R384_48) in four stages, with the arguments that
# were used (queue log and checkpoint "config" of every stage; the stage weights are distributed under lineage/).
# Stages 1-3 ran on a lab workstation (one RTX 4090, torch 2.15) on 2026-11-18/19, stage 4 on a Colab A100 on 2026-11-24.
# GPU training is not bit-reproducible; the released weights are the ones the submission uses.  The script prints the
# commands of the requested stage; run them one by one (several take hours).   bash scripts/train_hybrids.sh STAGE
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"
SEQ=chal2/artifacts/v2-20261111/seq-data; L=${LINEAGE:-lineage}; W=${CHAL2_WORK:-work}
case "${1:-help}" in
0) cat <<TXT
# Stage 0  outside data for pretraining: Fox Go Server games (github.com/featurecat/go-dataset), accounts stored as hashes
bash chal2/external/fox_fetch_scan.sh fox 8 4                       # download (10.6 GB) and scan: 15,785,910 games kept
python3 chal2/external/fox_to_npz.py select --parts fox/parts --output fox/fox_m100_c100.npz --min-games 100 --cap 100 --max-games-seen 3000
#   -> 69,401 accounts with at least 100 games, 100 games each (seed 20261118): 6,940,100 rows
python3 chal2/external/merge_train_sets.py --first $SEQ/train.npz --second fox/fox_m100_c100.npz --output joint69k_c100/train.npz
#   -> 7,710,455 games of 75,554 identities (the 6,153 official players keep labels 0..6152); copy dev.npz next to it
TXT
;;
1) cat <<TXT
# Stage 1  identity pretraining on official + outside games (one-side encoder, masked-move loss; 4 epochs)
python3 chal2/player_v2_famb_train.py --data joint69k_c100 --output $L/runs/big384_c100   --cpu-threads 4 --width 384 --batch 384 --epochs 4 \\
    --mask-prob 0.15 --drop 0.05 --seed 4 --stream --skip-pools --memory-fraction 0.58 --max-minutes 900          # 217 min, epoch 4 kept
python3 chal2/player_v2_famb_train.py --data joint69k_c100 --output $L/runs/big512x8_c100 --cpu-threads 4 --width 512 --layers 8 --batch 384 --epochs 4 \\
    --mask-prob 0.15 --drop 0.05 --seed 4 --stream --skip-pools --memory-fraction 0.9 --max-minutes 900           # 327 min, epoch 3 kept
TXT
;;
2) cat <<TXT
# Stage 2  fine-tuning on the official training players only (the classifier is re-initialised)
python3 chal2/player_v2_famb_train.py --data $SEQ --output $L/runs/ft_big384_c100   --cpu-threads 4 --width 384 --epochs 7 --mask-prob 0.15 --drop 0.05 \\
    --seed 4 --memory-fraction 0.75 --skip-pools --max-minutes 300 --init-reset-mismatched --init-checkpoint $L/runs/big384_c100/best.pt      # epoch 4 kept
python3 chal2/player_v2_famb_train.py --data $SEQ --output $L/runs/ft_big512x8_c100 --cpu-threads 4 --width 512 --layers 8 --epochs 7 --mask-prob 0.15 --drop 0.05 \\
    --seed 4 --memory-fraction 0.9 --skip-pools --max-minutes 400 --init-reset-mismatched --init-checkpoint $L/runs/big512x8_c100/best.pt     # epoch 5 kept
TXT
;;
3) cat <<TXT
# Stage 3  KataGo features at 16 own-move positions of 411,290 training games are added to the encoder (classification +
# 0.5 masked move + leave-one-game-out episodic loss, lr 1e-4, 8 games per player in a batch, 5 epochs, inner players
# choose the epoch: 4 for both).  F0 = the feature folder of the first 159,788 games, F1 = the later tranches; both were
# written by chal2/review/extract_transformer_decisions.py (16 positions, chal2/hybrid/extract_chain.sh) and no longer
# exist - stage 4 re-extracts all positions with extract_native_main_views.py instead.
# (the trainer imports the encoder modules from the current module path, hence PYTHONPATH=chal2)
PYTHONPATH=chal2 python3 chal2/hybrid/hybrid_full_train.py --data $SEQ --initial $L/runs/ft_big384_c100/best.pt --features train=F0 train2=F1 train3=F1 \\
    --dev-features F0 --normalization F0/train_normalization.npz --goseq chal2/famb/goseq.c --output $L/hybrid/hyb_big384_a128 \\
    --epochs 5 --memory-fraction 0.8 --cpu-data
PYTHONPATH=chal2 python3 chal2/hybrid/hybrid_full_train.py --data $SEQ --initial $L/runs/ft_big512x8_c100/best.pt --features train=F0 train2=F1 train3=F1 \\
    --dev-features F0 --normalization F0/train_normalization.npz --goseq chal2/famb/goseq.c --output $L/hybrid/hyb_big512x8_a128 \\
    --epochs 5 --memory-fraction 0.9 --cpu-data --batch 512
TXT
;;
4) cat <<TXT
# Stage 4  the same 411,290 games (rows in data/human_full_union_rows.npy) with 96 KataGo positions per game (the first
# 4 own moves + evenly spaced ones within the first 160), 3 epochs, lr 1e-4, batch 512, 8 games per player, seed 20261124;
# the last epoch is kept and the development players are not read during training.
python3 build_native_katago_inputs.py --root . --wrapper native_katago_inputs.cpp --output native_backend
bash $W/rebuild96_extract_chain.sh 8        # 96-position features of the training rows (about 105 GB, 5 h on an A100), dev and official games
python3 $W/rebuild96_train.py train --name R512_96 --parent $L/hybrid/hyb_big512x8_a128/best.pt --slots 96     # 29 min
python3 $W/rebuild96_train.py train --name R384_48 --parent $L/hybrid/hyb_big384_a128/best.pt   --slots 48     # 27 min
python3 $W/rebuild96_train.py train --name R384_96 --parent $L/hybrid/hyb_big384_a128/best.pt   --slots 96     # 13 min
TXT
;;
*) echo "usage: bash scripts/train_hybrids.sh 0|1|2|3|4"; sed -n 2,7p "$0";;
esac
