#!/bin/bash
# Clean line (2026-11-24, Colab): development and official embeddings of the nine original sequence encoders, recomputed
# from the game records with the saved checkpoints (teammate's exporter player_v2_legacy_sequence_embed.py, whose output
# he checked against the archived embeddings on 11-23).  Checkpoint sha256 values come from that parity report.
#   setsid nohup bash clean_seq_chain.sh > $CHAL2_WORK/seq_chain.log 2>&1 < /dev/null &
set -u
R=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; O=${CHAL2_WORK:-$R/work}; export CHAL2_ROOT=$R CHAL2_WORK=$O
umask 077; cd "$R" || exit 1
export NUMPY_MADVISE_HUGEPAGE=0
while read -r name checksum family; do
  [ -z "$name" ] && continue
  for part in pools dev; do
    [ -s "$O/seq/$name/${part}_export.json" ] && continue
    if [ "$part" = pools ]; then data="$R/chal2/artifacts/v2-20261111/seq-data/pools.npz"; rows="--rows $O/official_rows.npy"; else data="$R/data/dev.npz"; rows=""; fi
    rm -f "$O/seq/$name/${part}_embeddings.npy" "$O/seq/$name/${part}_temporary_input.npz"
    nice -n 5 python3 -u "$R/chal2/player_v2_legacy_sequence_embed.py" --checkpoint "$O/seq/$name/best.pt" --checkpoint-sha256 "$checksum" \
        --data "$data" $rows --goseq "$R/chal2/famb/goseq.c" --output "$O/seq/$name" --name "$part" > "$O/seq/$name/${part}.log" 2>&1 \
        || { echo "$(date +%T) $name $part FAILED: $(tail -2 "$O/seq/$name/${part}.log" | cut -c1-300)"; exit 1; }
    echo "$(date +%T) embedded $name $part"
  done
done < "$O/clean_seq_models.txt"
echo "$(date +%T) CLEAN_SEQ_COMPLETE"
