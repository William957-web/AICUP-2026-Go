#!/usr/bin/env python3
"""Winner proxy: did the owner of a game make its last recorded move?

The game records contain no result and no passes; a game that ends by resignation or on time ends with a move of the
winner. Measured on training games with a confidently recognised opponent (even games): owner label minus opponent label
is +0.105 on average when the owner moved last and -0.004 when not (P(+1)/P(-1) = 1.28 vs 0.92).
Writes lastown.npz: train [963579] bool, and one array per scanned set (cohort20, calib0-3, official) in aux.npz order.
Usage: lastown.py <data dir with moves_train.npz, moves_eval.npz, aux.npz> <out dir>"""
import sys, numpy as np
D, OUT = sys.argv[1], sys.argv[2]; aux = np.load(f"{D}/aux.npz"); mt = np.load(f"{D}/moves_train.npz"); me = np.load(f"{D}/moves_eval.npz"); out = {}
def last_white(mv, ln): return (mv[np.cumsum(ln.astype(np.int64)) - 1] >> 15).astype(bool)
out["train"] = last_white(mt["moves"], mt["lens"]) == (aux["color"] == "W")
for s in ("cohort20", "calib0", "calib1", "calib2", "calib3", "official"): out[s] = last_white(me[f"{s}_moves"], me[f"{s}_lens"]) == (aux[f"{s}_color"] == "W")
np.savez(f"{OUT}/lastown.npz", **out); print({k: (len(v), round(float(v.mean()), 4)) for k, v in out.items()})
