#!/usr/bin/env python3
"""Per-candidate features for a second-stage verifier of the reverse lookup (remote CPU).

The matcher score z (question centroid vs one database game) cannot tell which of the candidates ranked 3-100 are true
appearances of the question's player (about half of those ranked 3-10 are, a quarter of 10-30). Extra signals that do
not need any label:
  * how the candidate relates to the single games of the question (max / mean / min / spread of the cosines)
  * how it relates to the OTHER candidates: true appearances are games of one player, so they resemble each other
    (mean cosine to the 10 best other candidates, to those ranked 11-50, best other cosine, number of close others)
  * colour (same as the question or not), game type
Output rev_feats_<tag>.npz: F [questions, K, n_features] float16 for every cached CV question (order of the cache).
Usage: rev_feats.py <emb dir> [tag=seqe5] [matches=matches_seqe5.npz] [K=100]   (official: OFFICIAL=official_matches_<tag>.npz; lists of rev_cv5.py: ZKEY=z_o RKEY=rows_o SUF=_o; thinning test: MASK=mask.npy)"""
import os, sys, time, numpy as np
W = sys.argv[1]; tag = sys.argv[2] if len(sys.argv) > 2 else "seqe5"; MATCH = sys.argv[3] if len(sys.argv) > 3 else f"matches_{tag}.npz"; K = int(sys.argv[4]) if len(sys.argv) > 4 else 100; t0 = time.time(); OFF = os.environ.get("OFFICIAL", "")
ZK = os.environ.get("ZKEY", "z_s"); RK = os.environ.get("RKEY", "rows_s"); SUF = os.environ.get("SUF", "")       # colour-aware match files (rev_cv5.py): which list, and a suffix for the output name
def l2(x): return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
aux = np.load(f"{W}/aux.npz"); D = np.load(f"{W}/train_opp_{tag}.npy", mmap_mode="r"); e = np.load(f"{W}/e_{tag}.npz"); cand_black = aux["color"] != "B"; hd = aux["hd"]
if OFF:
    om = np.load(f"{W}/{OFF}"); z = om["zO" if "zO" in om else ZK].astype(np.float32)[:, :K]; rows = om["rowsO" if "rowsO" in om else RK][:, :K]; qu = om["qu"].astype(str); op = aux["official_player"]; X = l2(e["official_own"].astype(np.float32)); gl = [np.flatnonzero(op == q) for q in qu]; qblack = np.array([aux["official_color"][g[0]] == "B" for g in gl]); name = f"rev_feats_official_{tag}{SUF}.npz"
else:
    qc = np.load(f"{W}/qcache_r2k2.npz"); c = np.load(f"{W}/{MATCH}"); z = c["z" if "z" in c else ZK].astype(np.float32)[:, :K]; rows = c["rows" if "rows" in c else RK][:, :K]; pos = {}; blocks = []; off = 0
    for s in ("cohort20", "calib0", "calib1", "calib2", "calib3"):
        blocks.append(e[f"{s}_own"].astype(np.float32)); pos.update({(s, int(r)): off + i for i, r in enumerate(e[f"{s}_row_id"])}); off += len(blocks[-1])
    X = l2(np.vstack(blocks)[np.array([pos[(j, int(r))] for j, r in zip(qc["row_job"], qc["row_id"])])]); gl = [g[g >= 0] for g in qc["games"]]; qblack = np.array([qc["row_black"][g[0]] for g in gl]); name = f"rev_feats_{tag}{SUF}.npz"
Q = len(gl); NF = 13; F = np.zeros((Q, K, NF), np.float16)
MASK = np.load(os.environ['MASK'])[:, :K] if os.environ.get('MASK') else None      # CV only: candidates removed to imitate players who appear less often (they vanish from the list and from the 'others' statistics)
if MASK is not None: name = name.replace('.npz', '_thin.npz')
for i in range(Q):
    r = rows[i]; o = np.argsort(r); C = np.empty((K, D.shape[1]), np.float32); C[o] = D[r[o]].astype(np.float32); C = l2(C); G = X[gl[i]]; S = C @ G.T; cen = l2(G.sum(0)); M = C @ C.T; np.fill_diagonal(M, np.nan)
    zi = z[i].copy()
    if MASK is not None: M[:, ~MASK[i]] = np.nan; zi[~MASK[i]] = -1e9
    order = np.argsort(-zi); rank = np.empty(K, int); rank[order] = np.arange(K); top10 = order[:11]; mid = order[11:51]
    def mean_excl(idx):      # mean cosine of every candidate to the candidates in idx, itself excluded
        sub = M[:, idx]; return np.nanmean(sub, 1)
    F[i, :, 0] = z[i]; F[i, :, 1] = S.max(1); F[i, :, 2] = S.mean(1); F[i, :, 3] = S.min(1); F[i, :, 4] = S.std(1); F[i, :, 5] = C @ cen
    F[i, :, 6] = mean_excl(top10); F[i, :, 7] = mean_excl(mid); F[i, :, 8] = np.nanmax(M, 1); F[i, :, 9] = np.nansum(M > 0.5, 1); F[i, :, 10] = cand_black[r] == qblack[i]; F[i, :, 11] = np.minimum(hd[r], 1); F[i, :, 12] = len(gl[i])
    if i % 4000 == 0: print(f"   question {i}/{Q} {time.time()-t0:.0f}s", flush=True)
np.savez(f"{W}/{name}", F=F, names=np.array(["z", "game_max", "game_mean", "game_min", "game_std", "centroid_cos", "others_top10", "others_11_50", "others_max", "others_close", "same_colour", "handicap", "n_games"])); print(f"written {name} {F.shape} [{time.time()-t0:.0f}s]")
