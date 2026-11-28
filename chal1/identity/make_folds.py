#!/usr/bin/env python3
"""Player folds of the official-like cross-validation: fold<f>.npy = the calibration players whose questions are in
fold f of repeat 0 of the question cache (qcache.py). The fold identifiers seqf<f> are trained with --held-file fold<f>.npy
and their read-outs fitted with exclude=fold<f>.npy, so for the questions of fold f they are in the situation of the
official questions (player never seen).

Usage: make_folds.py [question cache = artifacts/20261117-direct/qcache_r2k2.npz] [out dir = artifacts/20261117-direct/folds]"""
import os, sys
import numpy as np
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
qc = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/artifacts/20261117-direct/qcache_r2k2.npz"
out = sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/artifacts/20261117-direct/folds"
q = np.load(qc); os.makedirs(out, exist_ok=True)
for f in range(5):
    players = np.unique(q["players"][q["who"][(q["rep"] == 0) & (q["fold"] == f)]])
    np.save(f"{out}/fold{f}.npy", players); print(f"fold {f}: {len(players)} players -> {out}/fold{f}.npy")
