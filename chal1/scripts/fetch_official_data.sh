#!/bin/bash
# Official data for the data preparation (scripts/prepare_data.sh); the final step alone (scripts/rebuild_submission.sh)
# needs only the test files.
#   training data v1.1: downloaded here from the organizer's GitHub release and checked against the sha256 that the
#                       organizer publishes (https://github.com/AILAB-NDHU/aicup2026-go-dataset)
#   test files:         distributed on the competition page only (login required); put rank_prediction_test_public.csv,
#                       rank_prediction_test_private.csv and sample_submission_rank.csv into tests/
set -eu
ROOT=${CHAL1_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"
DEST=${DEST:-artifacts/20261111-humansl-full-budget/source}
URL=https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.1/aicup2026_go_training_v1.1.tar.xz
SHA=e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e
TAR=$DEST/aicup2026_go_training_v1.1.tar.xz
mkdir -p "$DEST"
if ! { [ -f "$TAR" ] && echo "$SHA  $TAR" | sha256sum -c --quiet - 2>/dev/null; }; then
  curl -fL --retry 3 -o "$TAR.part" "$URL" && mv "$TAR.part" "$TAR"
fi
echo "$SHA  $TAR" | sha256sum -c -
tar -xJf "$TAR" -C "$DEST"                      # -> $DEST/training/train_<rank>.csv (10 files, 100,000 games each)
ls "$DEST/training"
missing=0
for f in rank_prediction_test_public.csv rank_prediction_test_private.csv sample_submission_rank.csv; do
  [ -f "tests/$f" ] || { echo "missing tests/$f (official test file from the competition page)"; missing=1; }
done
exit $missing
