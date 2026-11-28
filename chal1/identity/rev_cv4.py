#!/usr/bin/env python3
"""Reverse-lookup matches for the cached CV questions with ANY identifier embedding (GPU, self-contained).

Same matcher as reverse_cv3.py ("asq200": cosine of the question centroid with every database game, standardised on
both sides against the 200 most similar references), but driven by the question cache (qcache.py), so that new
embeddings (other identifiers, several concatenated, symmetry-averaged ...) can be compared quickly.
  database   opponent side of every training game that the conservative identifier seqc cannot name (p < 0.5), minus
             the games owned by the question's own player
  references per (repeat, fold): centroids of 10 own games of the calibration players of the OTHER folds; 20,000
             random database games for the question side
Output matches_<tags>.npz: z [questions, 300] scores, rows [questions, 300] training-game row numbers (fuse_cv.py).
Usage: rev_cv4.py <dir with qcache_r2k2.npz, aux.npz, e_<tag>.npz, train_opp_<tag>.npy, train_opp_seqc.npy, ../models/model_seqc.pt> <tag[+tag...]> [device]"""
import os, sys, time, numpy as np, torch
W = sys.argv[1]; tags = sys.argv[2].split("+"); dev = torch.device(sys.argv[3] if len(sys.argv) > 3 else "cuda:0"); t0 = time.time(); K = 300; KN = 200
def l2(x): return x / x.norm(dim=1, keepdim=True).clamp(min=1e-9)
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; rep = qc["rep"]; fold = qc["fold"]; games = qc["games"]; job = qc["row_job"]; rid = qc["row_id"]; row_player = qc["row_player"]; players = qc["players"]
aux = np.load(f"{W}/aux.npz"); owner = aux["player"]; sd = torch.load(f"{W}/../models/model_seqc.pt", map_location="cpu"); Wc = sd["out.weight"].float().to(dev); bc = sd["out.bias"].float().to(dev)
Dc = torch.from_numpy(np.load(f"{W}/train_opp_seqc.npy")).to(dev); p1 = torch.cat([torch.softmax(Dc[i:i + 32768].float() @ Wc.T + bc, 1).max(1).values for i in range(0, len(Dc), 32768)]); pidx = torch.nonzero(p1 < 0.5)[:, 0]; del Dc, p1
CENTER = int(os.environ.get("CENTER", 0))      # 1: subtract the mean vector of each colour first (a question is one colour, the target's appearances are both)
d_black = torch.from_numpy((aux["color"] != "B")[pidx.cpu().numpy()]).to(dev)                 # colour of the OPPONENT side of each database game
def centre(X, black):
    if not CENTER: return X
    X = X.clone(); X[black] -= X[black].mean(0, keepdim=True); X[~black] -= X[~black].mean(0, keepdim=True); return X
D = torch.cat([l2(centre(torch.from_numpy(np.load(f"{W}/train_opp_{t}.npy", mmap_mode="r")[pidx.cpu().numpy()].astype(np.float32)).to(dev), d_black)) for t in tags], 1) / np.sqrt(len(tags))
CAL = ["cohort20", "calib0", "calib1", "calib2", "calib3"]; Q = []
for t in tags:
    e = np.load(f"{W}/e_{t}.npz"); pos = {}; blocks = []; off = 0
    for s in CAL:
        blocks.append(e[f"{s}_own"].astype(np.float32)); pos.update({(s, int(r)): off + i for i, r in enumerate(e[f"{s}_row_id"])}); off += len(blocks[-1])
    Q.append(l2(centre(torch.from_numpy(np.vstack(blocks)[np.array([pos[(j, int(r))] for j, r in zip(job, rid)])]).to(dev), torch.from_numpy(qc["row_black"]).to(dev))))
Q = torch.cat(Q, 1) / np.sqrt(len(tags)); print(f"database {tuple(D.shape)}, own-side cohort games {tuple(Q.shape)} [{time.time()-t0:.0f}s]", flush=True)
own_pool = owner[pidx.cpu().numpy()]; order = np.argsort(own_pool, kind="stable"); so = own_pool[order]; rows_of_player = [np.flatnonzero(row_player == p) for p in range(len(players))]
pidx_np = pidx.cpu().numpy(); EXPAND = int(os.environ.get("EXPAND", 0)); LSE = float(os.environ.get("LSE", 0))
if LSE:      # explaining away: a database game that some KNOWN account explains well (high log-sum-exp of the first tag's class logits) is less likely to be the target
    sd1 = torch.load(f"{W}/../models/model_{tags[0]}.pt", map_location="cpu"); W1 = sd1["out.weight"].float().to(dev); b1 = sd1["out.bias"].float().to(dev); E1 = np.load(f"{W}/train_opp_{tags[0]}.npy", mmap_mode="r")
    lse = torch.cat([torch.logsumexp(torch.from_numpy(E1[pidx_np[i:i + 32768]].astype(np.float32)).to(dev) @ W1.T + b1, 1) for i in range(0, len(pidx_np), 32768)]); lse = (lse - lse.mean()) / lse.std(); del W1, b1
def search_all(extra=None):
    """one pass over all questions; extra = (pool index [questions, M], weight [questions, M]): database games added to the question's centroid"""
    z = np.zeros((len(who), K), np.float16); ipool = np.zeros((len(who), K), np.int64)
    for r in np.unique(rep):
        rng = np.random.default_rng(100 + int(r))
        for f in np.unique(fold):
            qsel = np.flatnonzero((rep == r) & (fold == f)); te = np.unique(who[qsel]); tr = np.setdiff1d(np.arange(len(players)), te)
            Cc = l2(torch.stack([Q[torch.from_numpy(rng.choice(rows_of_player[p], min(10, len(rows_of_player[p])), replace=False)).to(dev)].mean(0) for p in tr if len(rows_of_player[p])])); mk, sk = [], []
            for c0 in range(0, len(D), 65536):
                tk = (D[c0:c0 + 65536] @ Cc.T).topk(KN, dim=1).values; mk.append(tk.mean(1)); sk.append(tk.std(1))
            mk = torch.cat(mk); sk = torch.cat(sk).clamp(min=1e-6); qs = torch.from_numpy(rng.choice(len(D), 20000, replace=False)).to(dev)
            Cs = torch.stack([Q[torch.from_numpy(g[g >= 0]).to(dev)].sum(0) for g in games[qsel]])
            if extra is not None: Cs = Cs + (D[torch.from_numpy(extra[0][qsel]).to(dev)] * torch.from_numpy(extra[1][qsel]).to(dev)[:, :, None]).sum(1)
            Cq = l2(Cs)
            for b0 in range(0, len(qsel), 128):
                S = Cq[b0:b0 + 128] @ D.T; tq = S[:, qs].topk(KN, dim=1).values; V = 0.5 * ((S - tq.mean(1, keepdim=True)) / tq.std(1, keepdim=True) + (S - mk) / sk)
                if LSE: V = V - LSE * lse
                for j in range(V.shape[0]):
                    pname = players[who[qsel[b0 + j]]]; a, b = np.searchsorted(so, pname, "left"), np.searchsorted(so, pname, "right")
                    if b > a: V[j, torch.from_numpy(order[a:b]).to(dev)] = -1e9
                tk = V.topk(K, dim=1); z[qsel[b0:b0 + 128]] = tk.values.cpu().numpy(); ipool[qsel[b0:b0 + 128]] = tk.indices.cpu().numpy()
            print(f"   repeat {r} fold {f} {time.time()-t0:.0f}s", flush=True)
    return z, ipool
z, ipool = search_all(); name = "-".join(tags) + ("_ctr" if CENTER else "") + (f"_lse{LSE:g}" if LSE else "")
np.savez(f"{W}/matches_{name}.npz", z=z, rows=pidx_np[ipool].astype(np.int32)); print(f"written matches_{name}.npz [{time.time()-t0:.0f}s]", flush=True)
if EXPAND:      # query expansion: the best matches (same player with high probability) join the question; they bring games of the other colour and more games
    flat = np.sort(z.astype(np.float32).ravel())[::-1]; t03, t1, t3 = (float(flat[int(m * len(z))]) for m in (0.3, 1.0, 3.0)); w = (t03 - t3) / 4; M = 20
    wt = (1.0 / (1.0 + np.exp(-(z[:, :M].astype(np.float32) - t1) / w))).astype(np.float32); wt[z[:, :M] < t3] = 0.0
    z2, ip2 = search_all((ipool[:, :M], wt)); np.savez(f"{W}/matches_{name}_qe.npz", z=z2, rows=pidx_np[ip2].astype(np.int32)); print(f"written matches_{name}_qe.npz (expanded by {float((wt > 0.5).sum(1).mean()):.2f} games per question) [{time.time()-t0:.0f}s]")
