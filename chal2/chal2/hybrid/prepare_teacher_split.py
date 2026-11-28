#!/usr/bin/env python3
"""A `prepared/<name>` folder for the teammate's KataGo-teacher extractor (review/extract_transformer_decisions.py),
built from any data set in the seq-data layout (tokens, offsets, color, hd) - e.g. the fixed pools or more training rows.

The extractor is used unchanged; it only needs a root folder with teacher.ckpt, official/, profile/, plan.json (linked
from the teammate's folder) and prepared/<name>/{tokens.npy, offsets.npy, metadata.npz, manifest.json}.

  python3 prepare_teacher_split.py --source TEAMMATE_ROOT --root MY_ROOT --name pools --input data/pools.npz [--rows rows.npy]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(a):
    os.umask(0o077)
    a.root.mkdir(parents=True, exist_ok=True)
    for item in ("teacher.ckpt", "official", "profile", "plan.json"):
        link = a.root / item
        if not link.exists():
            link.symlink_to(a.source / item)
    out = a.root / "prepared" / a.name
    out.mkdir(parents=True, exist_ok=False)
    data = np.load(a.input)
    offsets = data["offsets"].astype(np.int64); tokens = data["tokens"]
    rows = np.load(a.rows).astype(np.int64) if a.rows else np.arange(len(offsets) - 1, dtype=np.int64)
    length = offsets[rows + 1] - offsets[rows]
    new_offsets = np.r_[0, np.cumsum(length)].astype(np.int64)
    packed = np.empty(int(new_offsets[-1]), np.uint16)
    for i, row in enumerate(rows):
        original = tokens[offsets[row]:offsets[row + 1]]
        packed[new_offsets[i]:new_offsets[i + 1]] = (original % 361) | ((original >= 361).astype(np.uint16) << 15)
    np.save(out / "tokens.npy", packed); np.save(out / "offsets.npy", new_offsets)
    np.savez(out / "metadata.npz", rows=rows, color=data["color"][rows].astype(np.uint8), hd=np.minimum(data["hd"][rows], 1).astype(np.uint8))
    manifest = {"games": int(len(rows)), "full_history_moves": int(new_offsets[-1]), "passes": 0, "input_sha256": sha(a.input),
                "rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(), "teacher_inputs_contain_identity_or_rank": False,
                "files": {f: {"bytes": (out / f).stat().st_size, "sha256": sha(out / f)} for f in ("offsets.npy", "metadata.npz", "tokens.npy")}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("games", "full_history_moves", "input_sha256")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True); p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", required=True); p.add_argument("--input", type=Path, required=True); p.add_argument("--rows", type=Path)
    main(p.parse_args())
