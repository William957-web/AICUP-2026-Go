#!/usr/bin/env python3
"""Precompute the tactical board codes of seqboard.py (needs numba) for the training games and every scanned set, so
that a machine without numba can train / embed the board-feature identifiers (seq_id2.py --board).
Output dir: bcode_<total moves>.npy = uint16 [2, total moves] (code, code2), one file per move array.
Usage: PYTHONPATH=identity/_vendor python3 identity/bcode_pre.py <out dir>"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import seqboard
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = f"{ROOT}/artifacts/20261112-identity/data"; out = sys.argv[1]; os.makedirs(out, exist_ok=True); t0 = time.time()
def run(moves, lens):
    offs = np.concatenate([[0], np.cumsum(lens.astype(np.int64))]); tok = (moves & 0x1ff).astype(np.int32) + 361 * (moves >> 15).astype(np.int32)
    code, _, code2, _, bad = seqboard.board_features(tok, offs); assert int(bad.sum()) == 0; np.save(f"{out}/bcode_{len(tok)}.npy", np.stack([code, code2])); print(len(lens), "games", len(tok), "moves", f"{time.time()-t0:.0f}s", flush=True)
ze = np.load(f"{D}/moves_eval.npz")
for s in ("cohort20", "calib0", "calib1", "calib2", "calib3", "official"): run(ze[f"{s}_moves"], ze[f"{s}_lens"])
z = np.load(f"{D}/moves_train.npz"); run(z["moves"], z["lens"])
