#!/usr/bin/env bash
# Fetch the Fox Go collection (github.com/featurecat/go-dataset, about 10.6 GB of 7z volumes) and scan every archive
# into compact arrays (fox_to_npz.py scan). CPU and network only; restartable (finished
# downloads and finished scans are skipped).   bash fox_fetch_scan.sh WORK_DIR [download jobs] [scan jobs]
set -uo pipefail
WORK=${1:?work folder}; DJ=${2:-8}; SJ=${3:-4}; CODE=$(cd "$(dirname "$0")" && pwd); umask 077
mkdir -p "$WORK/raw" "$WORK/parts"; cd "$WORK"
if [ ! -s files.tsv ]; then
  curl -s -m 60 "https://api.github.com/repos/featurecat/go-dataset/git/trees/master?recursive=1" | python3 -c "
import json, sys
tree = json.load(sys.stdin)
assert not tree.get('truncated'), 'file list truncated'
for item in tree['tree']:
    if item['type'] == 'blob' and '.7z' in item['path']:
        print(item['path'], item['size'], sep='\t')" > files.tsv
fi
echo "$(date +%H:%M:%S) $(wc -l < files.tsv) archive files, $(awk -F'\t' '{s+=$2} END {printf "%.2f", s/1e9}' files.tsv) GB"
fetch() {  # path size
  local path=$1 size=$2 out="raw/$1"
  [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ] && return 0
  mkdir -p "$(dirname "$out")"
  for attempt in 1 2 3 4 5 6; do
    curl -s -L --retry 3 -m 900 -o "$out" "https://raw.githubusercontent.com/featurecat/go-dataset/master/$path"
    [ "$(stat -c %s "$out" 2>/dev/null)" = "$size" ] && return 0
    sleep 10
  done
  echo "FAILED $path"; return 1
}
export -f fetch
tr '\t' ' ' < files.tsv | xargs -P "$DJ" -n 2 bash -c 'fetch "$0" "$1"' | tee -a fetch_failures.log
if grep -q FAILED fetch_failures.log 2>/dev/null; then echo "$(date +%H:%M:%S) some downloads failed; run again"; exit 1; fi
echo "$(date +%H:%M:%S) downloads complete: $(du -sh raw | cut -f1)"
# one scan per archive set: X.7z or the first volume X.7z.001
find raw -name '*.7z' -o -name '*.7z.001' | sort > sets.txt
scan() {
  local archive=$1; local name; name=$(basename "$archive" | sed 's/\.7z.*//')
  [ -s "parts/$name.json" ] && return 0
  nice -n 10 python3 "$CODE/fox_to_npz.py" scan --archive "$archive" --output "parts/$name" > "parts/$name.log" 2>&1 || echo "SCAN FAILED $archive"
}
export -f scan; export CODE
xargs -P "$SJ" -n 1 bash -c 'scan "$0"' < sets.txt | tee -a scan_failures.log
echo "$(date +%H:%M:%S) scans complete: $(ls parts/*.json | wc -l) of $(wc -l < sets.txt) sets"
python3 - <<'PY'
import glob, json
total = kept = 0
for f in sorted(glob.glob("parts/*.json")):
    r = json.load(open(f)); total += r["records"]; kept += r["kept"]
print("records", total, "kept", kept)
PY
