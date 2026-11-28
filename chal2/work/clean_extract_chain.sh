#!/bin/bash
# Clean line (2026-11-24): 96-position Main-teacher features for the 14,200 official games and the 50,993 development
# games only - the same extractor and settings as rebuild96_extract_chain.sh, without the training rows (inference needs
# no training features).  Official pools first.  Resumable.
#   setsid nohup bash clean_extract_chain.sh WORKERS > $CHAL2_WORK/extract_chain.log 2>&1 < /dev/null &
set -u
R=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; O=${CHAL2_WORK:-$R/work}; export CHAL2_ROOT=$R CHAL2_WORK=$O; WORKERS=${1:-8}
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
part pools "$R/chal2/artifacts/v2-20261111/seq-data/pools.npz" "$O/features_official" "$O/official_rows.npy"
part dev "$R/data/dev.npz" "$O/features_dev"
echo "$(date +%T) CLEAN_EXTRACT_COMPLETE"
