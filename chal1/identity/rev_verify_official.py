#!/usr/bin/env python3
"""Verifier weights for the reverse-lookup candidates of the OFFICIAL questions (CPU).

Trains the verifier of rev_verify.py on every cached CV question (candidates whose truth is known through the all-player
identifier: named as the question's player / surely another player; no rank label is involved) and applies it to the
label-free features of the official candidates (rev_feats.py with OFFICIAL=...). Public and Private go through the same code.
Writes official_rev_verify_<tag>.npz: qu, rows [800, K], logit [800, K] (mean of SEEDS boosted models).
Usage: [F2=<CV features> F2OFF=<official features> F2COLS=.. OUTSUF=_x] rev_verify_official.py [tag=seqe5] [seeds=5]      (OUTSUF: reads rev_verify_logit<suf>.npy of the matching rev_verify.py run, writes official_rev_verify_<tag><suf>.npz)"""
import sys, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import os; from pathlib import Path
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHAL1_W", f"{ROOT}/artifacts/20261117-direct"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import idread; from idread import game_type; OUT = Path(os.environ.get("CHAL1_OUT", idread.OUT))      # CHAL1_W / CHAL1_OUT: run on the remote machine (emb folder / folder with bank_*.npz, ev_*.npz)
tag = sys.argv[1] if len(sys.argv) > 1 else "seqe5"; SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; players = qc["players"]; F = np.load(f"{W}/rev_feats_{tag}.npz")["F"].astype(np.float32); K = F.shape[1]; c = np.load(f"{W}/matches_{tag}.npz"); rws = c["rows"][:, :K]
bka = np.load(OUT / "bank_seqa.npz"); eva = np.load(OUT / "ev_seqa.npz"); named = eva["class_player"][bka["top"].astype(np.int64)]; pa = bka["p5"][:, 0]; tgt = players[who]
is_t = (named[rws] == tgt[:, None]) & (pa[rws] >= 0.5); is_f = (named[rws] != tgt[:, None]) & (pa[rws] >= 0.9); kn = is_t | is_f
def with_rank(F): return np.concatenate([F, np.argsort(np.argsort(-F[:, :, 0], 1), 1)[:, :, None].astype(np.float32)], 2)
X = with_rank(F); om = np.load(f"{W}/official_matches_{tag}.npz"); Fo = np.load(f"{W}/rev_feats_official_{tag}.npz")["F"].astype(np.float32); Xo = with_rank(Fo); assert Fo.shape[0] == len(om["qu"]) and np.allclose(Fo[:, :, 0], om["zO"][:, :K].astype(np.float16).astype(np.float32), atol=1e-2)
SUF = os.environ.get("OUTSUF", "")
if os.environ.get("F2"):                     # second feature set (e.g. the sparse matching features of sp_feats2.py): F2 = file for the CV questions, F2OFF = file for the official questions, F2COLS = columns (default all)
    f2 = np.load(f"{W}/{os.environ['F2']}"); f2o = np.load(f"{W}/{os.environ['F2OFF']}"); assert np.array_equal(f2["names"], f2o["names"]) and np.array_equal(f2o["qu"].astype(str), om["qu"].astype(str)); cols = [int(c_) for c_ in os.environ["F2COLS"].split(",")] if os.environ.get("F2COLS") else list(range(f2["F"].shape[2]))
    A2 = f2["F"].astype(np.float32)[:, :, cols]; B2 = f2o["F"].astype(np.float32)[:, :, cols]; X = np.concatenate([X, A2], 2); Xo = np.concatenate([Xo, B2], 2)
    for j, c_ in enumerate(cols): print(f"   {str(f2['names'][c_]):24s} mean over candidates: CV {A2[:, :, j].mean():.4f}  official {B2[:, :, j].mean():.4f}")
print(f"training candidates {int(kn.sum())} (true {int(is_t.sum())}); official questions {len(Xo)}, K {K}")
qs = [0.5, 0.9, 0.99]; print("score z of the best / 10th / 100th candidate, quantiles", qs, "| CV:", [np.quantile(F[:, j, 0], qs).round(2).tolist() for j in (0, 9, K - 1)], "| official:", [np.quantile(np.sort(Fo[:, :, 0], 1)[:, ::-1][:, j], qs).round(2).tolist() for j in (0, 9, K - 1)])
for j, n in enumerate(["z", "game_max", "game_mean", "game_min", "game_std", "centroid_cos", "others_top10", "others_11_50", "others_max", "others_close", "same_colour", "handicap", "n_games"]): print(f"   {n:13s} mean over candidates: CV {F[:, :, j].mean():.3f}  official {Fo[:, :, j].mean():.3f}")
lo = np.zeros(Xo.shape[:2], np.float64)
for sd in range(SEEDS):
    m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=sd).fit(np.ascontiguousarray(X[kn]), is_t[kn].astype(np.int8)); lo += m.decision_function(Xo.reshape(-1, X.shape[2])).reshape(-1, K) / SEEDS
cvl = np.load(f"{W}/rev_verify_logit{SUF}.npy").astype(np.float32); print("verifier logit, quantiles 0.5/0.9/0.99/0.999: CV (held-out folds)", np.quantile(cvl, [0.5, 0.9, 0.99, 0.999]).round(2).tolist(), "| official", np.quantile(lo, [0.5, 0.9, 0.99, 0.999]).round(2).tolist())
for b in (-4, -5, -6): print(f"   expected true matches per question (sum of 0.9*sigmoid(1.5*logit{b:+d})): CV {float((0.9 / (1 + np.exp(-(1.5 * cvl + b)))).sum(1).mean()):.2f}, official {float((0.9 / (1 + np.exp(-(1.5 * lo + b)))).sum(1).mean()):.2f}")
np.savez(f"{W}/official_rev_verify_{tag}{SUF}.npz", qu=om["qu"], rows=om["rowsO"][:, :K], logit=lo.astype(np.float32)); print(f"written official_rev_verify_{tag}{SUF}.npz")
