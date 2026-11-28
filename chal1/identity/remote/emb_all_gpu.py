#!/usr/bin/env python3
"""Embeddings of BOTH sides of every game (identifier output before the class layer), self-contained for a remote GPU.

  emb_all_gpu.py <tag> <gpu index> [data dir] [model dir] [out dir]
Needs goseq.c/goseq.py/seq_net.py next to this file; aux.npz, moves_train.npz, moves_eval.npz in the data dir.
Writes  e_<tag>.npz        scanned sets (cohort20, calib0-3, official): <set>_own, <set>_opp float16 [games, 256], <set>_row_id
        train_own_<tag>.npy, train_opp_<tag>.npy   every training game in file order, float16 [963579, 256]"""
import os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import goseq
from seq_net import Net
tag = sys.argv[1]; dev = torch.device(f"cuda:{sys.argv[2]}"); DATA = sys.argv[3] if len(sys.argv) > 3 else HERE; MODELS = sys.argv[4] if len(sys.argv) > 4 else HERE; OUT = sys.argv[5] if len(sys.argv) > 5 else HERE
t0 = time.time(); torch.set_num_threads(4); SETS = ["cohort20", "calib0", "calib1", "calib2", "calib3", "official"]
aux = np.load(f"{DATA}/aux.npz"); sd = torch.load(f"{MODELS}/model_{tag}.pt", map_location="cpu")
net = Net(256, 6, 8, sd["out.weight"].shape[0]); net.load_state_dict(sd); net = net.to(dev).eval()

def embed(mv, lens, owner_black, hd, bs=1024):
    """(own side, opponent side) embeddings of every game"""
    of = np.concatenate([[0], np.cumsum(lens.astype(np.int64))]); fb, fw, nb, nw = goseq.features(mv, of, 160); res = []
    for pick in (owner_black, ~owner_black):
        f = np.where(pick[:, None], fb, fw); n = np.where(pick, nb, nw)
        T = {"loc": f["loc"], "c8": f["c8"], "c12": f["c12"] % 131071, "misc": f["misc"], "ro": f["relopp"], "rw": f["relown"], "idx": f["idx"], "ploc": f["ploc"]}
        T = {k: torch.from_numpy(v.astype(np.int32)) for k, v in T.items()}; T["n"] = torch.from_numpy(n.astype(np.int64)); T["black"] = torch.from_numpy(pick); T["hd"] = torch.from_numpy(hd.astype(np.int64))
        order = np.argsort(n); out = np.zeros((len(n), 256), np.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i0 in range(0, len(n), bs):
                ix = torch.from_numpy(order[i0:i0 + bs]); out[order[i0:i0 + bs]] = net.embed({k: v[ix].to(dev) for k, v in T.items()}).float().cpu().numpy()
        res.append(out.astype(np.float16))
    return res

ze = np.load(f"{DATA}/moves_eval.npz"); q = {}
for s in SETS:
    q[f"{s}_own"], q[f"{s}_opp"] = embed(ze[f"{s}_moves"], ze[f"{s}_lens"], aux[f"{s}_color"] == "B", aux[f"{s}_hd"]); q[f"{s}_row_id"] = aux[f"{s}_row_id"]
    print(f"[{tag}] {s}: {len(q[f'{s}_own'])} games {time.time()-t0:.0f}s", flush=True)
np.savez(f"{OUT}/e_{tag}.npz", **q)
z = np.load(f"{DATA}/moves_train.npz"); lens = z["lens"]; offs = np.concatenate([[0], np.cumsum(lens.astype(np.int64))]); moves = z["moves"]; G = len(lens)
own = np.lib.format.open_memmap(f"{OUT}/train_own_{tag}.npy", mode="w+", dtype=np.float16, shape=(G, 256)); opp = np.lib.format.open_memmap(f"{OUT}/train_opp_{tag}.npy", mode="w+", dtype=np.float16, shape=(G, 256))
CH = 50000; ob = aux["color"] == "B"
for c0 in range(0, G, CH):
    c1 = min(c0 + CH, G); own[c0:c1], opp[c0:c1] = embed(moves[offs[c0]:offs[c1]], lens[c0:c1], ob[c0:c1], aux["hd"][c0:c1]); own.flush(); opp.flush()
    print(f"[{tag}] training games {c1}/{G} {time.time()-t0:.0f}s", flush=True)
print(f"[{tag}] done {time.time()-t0:.0f}s", flush=True)
