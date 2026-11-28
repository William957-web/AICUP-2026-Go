#!/usr/bin/env python3
"""Compare recomputed files with the originals (2026-11-24 reproducibility check of v9k).

For .npz: every array key by key (same keys, shapes, dtypes; exact equality, else max |difference| for numbers).
For .npy: the same for the one array. Anything else: bytes.
Usage: repro_compare.py <original> <recomputed> [<original> <recomputed> ...]"""
import sys
import numpy as np

def arrays(path):
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=True); return {k: z[k] for k in z.files}
    if path.endswith(".npy"):
        return {"": np.load(path, allow_pickle=True)}
    return None

def compare(a_path, b_path):
    a, b = arrays(a_path), arrays(b_path)
    if a is None:
        same = open(a_path, "rb").read() == open(b_path, "rb").read(); return same, "bytes identical" if same else "bytes differ"
    notes, same = [], True
    if sorted(a) != sorted(b):
        return False, f"keys differ: only original {sorted(set(a) - set(b))}, only recomputed {sorted(set(b) - set(a))}"
    for k in sorted(a):
        x, y = a[k], b[k]
        if x.shape != y.shape or x.dtype != y.dtype:
            same = False; notes.append(f"{k}: shape/dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}"); continue
        if np.array_equal(x, y, equal_nan=x.dtype.kind == "f"): continue
        same = False
        if x.dtype.kind in "fiub":
            d = np.abs(x.astype(np.float64) - y.astype(np.float64)); notes.append(f"{k}: {int((d > 0).sum())} of {d.size} differ, max |diff| {np.nanmax(d):.3g}")
        else:
            notes.append(f"{k}: {int((x != y).sum())} of {x.size} differ")
    return same, "all arrays identical" if same else "; ".join(notes)

ok = True
for a_path, b_path in zip(sys.argv[1::2], sys.argv[2::2]):
    same, msg = compare(a_path, b_path); ok &= same
    print(f"{'SAME' if same else 'DIFF'}  {b_path.split('/')[-1]}: {msg}", flush=True)
sys.exit(0 if ok else 1)
