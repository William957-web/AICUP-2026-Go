#!/bin/bash
# GPU stage for the new-format pools: game records + saved weights -> embeddings, score matrices, submission file.
# This is work/clean_pipeline.sh with the declared configuration (K13, gate L2 0.0003).  On a Colab A100 (torch
# 2.14.1+cu130) it takes about 61 minutes and gave the same file (sha256 c37e4844...) in four runs; on another GPU model
# the embeddings differ in the last digits and a few questions change the order of ranks 2-5 (an L4 run: 18 of 800 rows,
# no first choice changed).
#   bash scripts/run_inference.sh [WORKERS [TAG]]      WORKERS = feature-extraction worker processes (default 8)
# Needs: g++/gcc (the KataGo feature library and goseq.c are compiled on first use), official_main/ (KataGo source,
# commit 5246793f), models/main.ckpt, the 12 encoder weights, work/chal1id/, the parsed game records, data/official_tests.zip.
# Every step is skipped when its output exists; run it in an empty work folder (weights only) for a full recomputation.
set -eu
ROOT=${CHAL2_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}; cd "$ROOT"
export CHAL2_ROOT=$ROOT CHAL2_WORK=${CHAL2_WORK:-$ROOT/work} CHAL2_OUT=${CHAL2_OUT:-$ROOT/out}
bash "$CHAL2_WORK/clean_pipeline.sh" K13 0.0003 "${1:-8}" "${2:-run1}" 2>&1 | tee "$CHAL2_WORK/pipeline.log"
sha256sum "$CHAL2_OUT/${2:-run1}/submission_clean_K13.csv"
