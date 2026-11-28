#!/bin/bash
# v14l hybrid rebuild on Colab (2026-11-23).
# Step 1: canonical C++ Main-teacher features at 96 own-move positions (first 4 + evenly spaced within own moves 0..159,
# the same coverage as the original views A..F) for: source rows (411,290 games, same rows as the running experiment),
# all 50,993 development games, and the 14,200 Public2+Private2 games.  Output lives OUTSIDE $CHAL2_ROOT so
# the running final archiver never tries to pack the ~105 GB cache.  Resumable: rerunning continues every part.
#   nohup setsid bash rebuild96_extract_chain.sh WORKERS > $CHAL2_WORK/extract_chain.log 2>&1 &
set -u
R=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; O=${CHAL2_WORK:-$R/work}; export CHAL2_ROOT=$R CHAL2_WORK=$O; WORKERS=${1:-3}
umask 077; mkdir -p "$O"
cd "$R" || exit 1
export NUMPY_MADVISE_HUGEPAGE=0
if [ ! -s "$O/official_rows.npy" ]; then
  python3 - <<'PY' || exit 1
import json, os, numpy as np
from pathlib import Path
data = Path(os.environ['CHAL2_ROOT']) / 'chal2/artifacts/v2-20261111/seq-data/pools.npz'
layout = json.loads(data.with_suffix('.json').read_text())
with np.load(data) as z:
    rows = np.flatnonzero(np.isin(z['pool'], [layout[k]['index'] for k in ('official_public2', 'official_private2')]))
assert len(rows) == 14200
np.save(Path(os.environ['CHAL2_WORK']) / 'official_rows.npy', rows)
print('official rows', len(rows))
PY
fi
part() {   # NAME DATA OUTPUT [ROWS]
  local name=$1 data=$2 out=$3 rows=${4:-}
  if [ -s "$out/complete.json" ]; then echo "$(date +%T) $name already complete"; return 0; fi
  echo "$(date +%T) start $name"
  nice -n 5 python3 -u "$R/extract_native_main_views.py" --root "$R" --data "$data" --library "$R/native_backend/libchal2_inputs.so" \
      --output "$out" --name "$name" --slots 96 --own-cap 160 --batch-games 8 --workers "$WORKERS" --checkpoint-games 4096 \
      ${rows:+--rows "$rows"} || { echo "$(date +%T) $name FAILED"; exit 1; }
  echo "$(date +%T) $name complete"
}
part train "$R/data/train.npz" "$O/features_train" "$R/data/human_full_union_rows.npy"
part dev "$R/data/dev.npz" "$O/features_dev"
part pools "$R/chal2/artifacts/v2-20261111/seq-data/pools.npz" "$O/features_official" "$O/official_rows.npy"
echo "$(date +%T) REBUILD96_EXTRACT_COMPLETE"
