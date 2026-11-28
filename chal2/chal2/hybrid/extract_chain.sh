#!/usr/bin/env bash
# KataGo-teacher features for further splits, one after another (teammate's extractor, unchanged).
#   nohup setsid bash extract_chain.sh WORK WAIT_SPLIT name1 [name2 ...] &
# Each name needs WORK/troot/rows_<name>.npy (rows of data/train.npz) unless WORK/troot/prepared/<name> already exists.
WORK=${1:?}; WAIT=${2:?}; shift 2; W=$(dirname "$WORK"); umask 077
echo 800 > /proc/$$/oom_score_adj
while [ ! -s "$WORK/troot/nn_inputs/$WAIT/complete.json" ]; do sleep 20; done
for name in "$@"; do
  if [ ! -d "$WORK/troot/prepared/$name" ]; then
    python3 "$WORK/code3/prepare_teacher_split.py" --source "$W" --root "$WORK/troot" --name "$name" --input "$W/data/train.npz" --rows "$WORK/troot/rows_$name.npy" || exit 1
  fi
  gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
  mine=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | while IFS=, read -r pid uuid; do [ "$(ps -o user= -p "$pid" 2>/dev/null)" = "$(id -un)" ] && echo "$uuid"; done | head -1)
  if [ -n "$mine" ]; then gpu=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | grep "$mine" | cut -d, -f1); fi   # stay on the card I already use
  echo "$(date +%T) extracting $name on GPU $gpu"
  (cd "$W" && CUDA_VISIBLE_DEVICES=$gpu nice -n 12 python3 -u review/extract_transformer_decisions.py --root "$WORK/troot" --output "$WORK/troot/features" \
      --names "$name" --batch-games 16 --workers 8 > "$WORK/troot/extract_$name.log" 2>&1)
  echo "$(date +%T) $name exit $?"
done
