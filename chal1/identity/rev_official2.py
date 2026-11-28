#!/usr/bin/env python3
"""Reverse-lookup matches for the OFFICIAL questions with any conservative identifier embedding (GPU, self-contained).

Successor of reverse_official.py (which was tied to seqc): same matcher ("asq200"), same honest calibration.
  reference players A   60% of the calibration players: 10-game centroids for the database-side normalisation
  calibration players B the other 40%: their cached CV questions give the thresholds t_m (score exceeded by m database
                        games per question on average) and the width w = (t_0.3 - t_3) / 4
  official questions    scored with exactly the same normalisation; Public and Private are not distinguished
The identifier must be a conservative one (it knows neither the calibration players nor the official players), so
that calibration questions and official questions are in the same situation.
Output official_matches_<tags>.npz: qu, zO, rowsO (training-game rows), zB, rowsB, yB, sizeB, thresholds, w.
Usage: rev_official2.py <dir> <tag[+tag...]> [device]"""
import sys, time, numpy as np, torch
W = sys.argv[1]; tags = sys.argv[2].split("+"); dev = torch.device(sys.argv[3] if len(sys.argv) > 3 else "cuda:0"); t0 = time.time(); K = 300; KN = 200; rng = np.random.default_rng(0)
def l2(x): return x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; games = qc["games"]; job = qc["row_job"]; rid = qc["row_id"]; row_player = qc["row_player"]; players = qc["players"]; y = qc["y"]; size = qc["size"]
aux = np.load(f"{W}/aux.npz"); owner = aux["player"]; sd = torch.load(f"{W}/../models/model_seqc.pt", map_location="cpu"); Wc = sd["out.weight"].float().to(dev); bc = sd["out.bias"].float().to(dev)
Dc = torch.from_numpy(np.load(f"{W}/train_opp_seqc.npy")).to(dev); p1 = torch.cat([torch.softmax(Dc[i:i + 32768].float() @ Wc.T + bc, 1).max(1).values for i in range(0, len(Dc), 32768)]); pidx = torch.nonzero(p1 < 0.5)[:, 0]; del Dc, p1; pidx_np = pidx.cpu().numpy()
D = torch.cat([l2(torch.from_numpy(np.load(f"{W}/train_opp_{t}.npy", mmap_mode="r")[pidx_np].astype(np.float32)).to(dev)) for t in tags], 1) / np.sqrt(len(tags))
CAL = ["cohort20", "calib0", "calib1", "calib2", "calib3"]; Q, O = [], []
for t in tags:
    e = np.load(f"{W}/e_{t}.npz"); pos = {}; blocks = []; off = 0
    for s in CAL:
        blocks.append(e[f"{s}_own"].astype(np.float32)); pos.update({(s, int(r)): off + i for i, r in enumerate(e[f"{s}_row_id"])}); off += len(blocks[-1])
    Q.append(l2(torch.from_numpy(np.vstack(blocks)[np.array([pos[(j, int(r))] for j, r in zip(job, rid)])]).to(dev))); O.append(l2(torch.from_numpy(e["official_own"].astype(np.float32)).to(dev)))
Q = torch.cat(Q, 1) / np.sqrt(len(tags)); O = torch.cat(O, 1) / np.sqrt(len(tags)); qid = aux["official_player"]
perm = rng.permutation(len(players)); PA = perm[:int(0.6 * len(players))]; PB = set(perm[int(0.6 * len(players)):].tolist()); rows_of_player = [np.flatnonzero(row_player == p) for p in range(len(players))]
Cc = l2(torch.stack([Q[torch.from_numpy(rng.choice(rows_of_player[p], min(10, len(rows_of_player[p])), replace=False)).to(dev)].mean(0) for p in PA if len(rows_of_player[p])])); mk, sk = [], []
for c0 in range(0, len(D), 65536):
    tk = (D[c0:c0 + 65536] @ Cc.T).topk(KN, dim=1).values; mk.append(tk.mean(1)); sk.append(tk.std(1))
mk = torch.cat(mk); sk = torch.cat(sk).clamp(min=1e-6); qs = torch.from_numpy(rng.choice(len(D), 20000, replace=False)).to(dev)
own_pool = owner[pidx_np]; order = np.argsort(own_pool, kind="stable"); so = own_pool[order]
def search(C, exclude):
    vals, idx = [], []
    for b0 in range(0, len(C), 128):
        S = C[b0:b0 + 128] @ D.T; tq = S[:, qs].topk(KN, dim=1).values; V = 0.5 * ((S - tq.mean(1, keepdim=True)) / tq.std(1, keepdim=True) + (S - mk) / sk)
        if exclude is not None:
            for j in range(V.shape[0]):
                a, b = np.searchsorted(so, exclude[b0 + j], "left"), np.searchsorted(so, exclude[b0 + j], "right")
                if b > a: V[j, torch.from_numpy(order[a:b]).to(dev)] = -1e9
        tk = V.topk(K, dim=1); vals.append(tk.values.cpu().numpy()); idx.append(pidx_np[tk.indices.cpu().numpy()])
    return np.vstack(vals), np.vstack(idx)
qB = np.flatnonzero(np.array([w_ in PB for w_ in who])); zB, rB = search(l2(torch.stack([Q[torch.from_numpy(g[g >= 0]).to(dev)].mean(0) for g in games[qB]])), players[who[qB]])
qu = np.array(sorted(set(qid.tolist()))); og = [np.flatnonzero(qid == u) for u in qu]; zO, rO = search(l2(torch.stack([O[torch.from_numpy(g).to(dev)].mean(0) for g in og])), None); sizeO = np.array([len(g) for g in og])
flat = np.sort(zB.ravel())[::-1]; tm = {m: float(flat[int(m * len(zB))]) for m in (0.1, 0.3, 1.0, 3.0, 10.0)}; w = (tm[0.3] - tm[3.0]) / 4; pub = np.char.startswith(qu.astype(str), "pub")
print(f"[{'+'.join(tags)}] database {tuple(D.shape)}; calibration B questions {len(qB)}; official {len(qu)}; thresholds " + ", ".join(f"m={k}: {v:.2f}" for k, v in tm.items()) + f"; width {w:.2f} [{time.time()-t0:.0f}s]")
for name, z in (("calibration B", zB), ("official", zO), ("official Public", zO[pub]), ("official Private", zO[~pub])):
    print(f"   {name:18s} database games per question above the threshold: " + "  ".join(f"m={k}: {(z >= t).sum(1).mean():.3f}" for k, t in tm.items()) + f" | questions with at least one above m=3: {(z >= tm[3.0]).any(1).mean():.3f}")
np.savez(f"{W}/official_matches_{'-'.join(tags)}.npz", qu=qu, zO=zO.astype(np.float32), rowsO=rO.astype(np.int32), zB=zB.astype(np.float32), rowsB=rB.astype(np.int32), yB=y[qB], sizeB=size[qB], sizeO=sizeO, tm_keys=np.array(list(tm.keys())), tm_vals=np.array(list(tm.values())), w=w)
