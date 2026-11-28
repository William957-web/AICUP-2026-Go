#!/usr/bin/env python3
"""Embeddings from a KataGo-feature hybrid checkpoint (teammate's HybridNet) for any split with extracted teacher features.

Run from the teammate's folder so that his modules are imported unchanged:
  cd $W && python3 $K/code3/hybrid_embed.py --checkpoint $K/hybrid/X/transformer_augmented/final.pt --normalization $W/features/train_normalization.npz \
      --goseq $W/famb/goseq.c --output $K/runs/X --set dev=$W/data/dev.npz=$W/features --set pools=$W/data/pools.npz=$K/troot/features
Each --set is NAME=DATA.npz=FEATURE_DIR; FEATURE_DIR holds NAME_values.npy / NAME_meta.npz covering every game of DATA.npz in order.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, ".")
import player_v2_famb_train as fb  # noqa: E402
import player_v2_transformer_famb_hybrid as hy  # noqa: E402


def take(side, index):
    result = {k: v[index] for k, v in side.items() if k != "teacher_values"}
    result["teacher_values"] = side["teacher_values"][index.cpu()].to(index.device)
    return result


def main(a):
    torch.cuda.set_per_process_memory_fraction(a.memory_fraction, 0)
    norm = np.load(a.normalization); hy.TEACHER_STATS = (norm["mean"], norm["sd"])
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    classes, width = saved["model"]["out.weight"].shape
    config = saved.get("config", {})
    net = hy.HybridNet(width, int(config.get("layers", 6)), int(config.get("heads", 8)), classes, 160, mask_head=True, episodic_scale=30.).cuda()
    net.load_state_dict(saved["model"]); net.eval()
    lib = fb.load_library(a.goseq); fb.take = take
    a.output.mkdir(parents=True, exist_ok=True)
    for item in a.set:
        name, data, features = item.split("=")
        raw, _, total = fb.side_features(lib, Path(data), 160, torch.device("cpu"), chunk=10000)
        meta = np.load(Path(features) / f"{name}_meta.npz")
        assert np.array_equal(meta["rows"], np.arange(total)), "features must cover every game in order"
        loc, n, where = raw["loc"].numpy(), raw["n"].numpy(), meta["idx"].astype(np.int64)
        valid = (np.arange(where.shape[1])[None] < meta["n"][:, None]) & (where < n[:, None])
        expected = (meta["loc"] % 19) * 19 + 18 - meta["loc"] // 19
        actual = loc[np.arange(total)[:, None], where.clip(max=159)]
        assert np.array_equal(actual[valid], expected[valid]), "teacher positions do not match the move sequence"
        side = {k: v.cuda() for k, v in raw.items()}
        values = np.load(Path(features) / f"{name}_values.npy", mmap_mode="c")
        side.update(teacher_values=torch.from_numpy(values), teacher_idx=torch.from_numpy(meta["idx"]).cuda(), teacher_n=torch.from_numpy(meta["n"]).cuda())
        emb = fb.embed_all(net, side, total, True, batch_size=512)
        assert np.isfinite(emb).all()
        np.save(a.output / f"{name}_embeddings.npy", emb.astype(np.float16))
        print(name, emb.shape, "teacher tokens used", int(valid.sum()), flush=True)
        del side
        torch.cuda.empty_cache()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True); p.add_argument("--normalization", type=Path, required=True)
    p.add_argument("--goseq", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--set", action="append", required=True); p.add_argument("--memory-fraction", type=float, default=0.25)
    main(p.parse_args())
