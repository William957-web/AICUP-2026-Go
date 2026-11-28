#!/usr/bin/env python3
"""Prior shift between the calibration players (balanced by rank, 250 each) and the official questions (local CPU).

Everything is fitted and validated on calibration players that I sampled 250 per rank, so the posterior carries a flat
prior. The training set itself is far from flat by PLAYERS (A: 1,576, 1D: 427; kyu 54%), and the official predictions sit
in between. If the official players follow another mix, the posterior should be multiplied by pi_official / pi_calibration.
  1. official mix estimated without labels: EM on the official posteriors (Saerens), and least squares against the CV
     confusion of the posterior mass; bootstrap spread
  2. what a known mix would be worth: CV questions re-weighted to a target mix, plain decoding against corrected decoding
  3. what an ESTIMATED mix is worth: samples of 800 CV questions drawn with the target mix, the mix estimated from the
     sample itself by EM (optionally shrunk towards a reference), decoded, scored
Usage: prior_shift.py"""
import os, sys, numpy as np, pandas as pd
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHAL1_W", f"{ROOT}/artifacts/20261117-direct"); EM_ = os.environ.get("CHAL1_EMB", f"{ROOT}/artifacts/20261119-emb"); sys.path.insert(0, f"{ROOT}/identity"); from idread import OUT, game_type
E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)]); SIZES = (5, 10, 15, 20); FL = [0, 1, 2, 3, 4]; ar = np.arange(10); LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; size = qc["size"]; y = qc["y"]; rep = qc["rep"]; fold = qc["fold"]; games = qc["games"]; zb = np.log(qc["pb"] + 1e-12); msk = games >= 0; gi = np.where(msk, games, 0); players = qc["players"]; job = qc["row_job"]; rid = qc["row_id"]
fold_p = np.full(len(players), -1); fold_p[who[rep == 0]] = fold[rep == 0]; fq = fold_p[who]; rp = qc["row_player"]; cnt = msk.sum(1); l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); QO = []
for t in ("seqe5", "ngc"):
    e = np.load(f"{EM_}/e_{t}.npz"); pos = {}; bo = []; off = 0
    for s in ("cohort20", "calib0", "calib1", "calib2", "calib3"): bo.append(e[f"{s}_own"].astype(np.float32)); pos.update({(s, int(r)): off + i for i, r in enumerate(e[f"{s}_row_id"])}); off += len(bo[-1])
    Xo = l2(np.vstack(bo)[np.array([pos[(j, int(r))] for j, r in zip(job, rid)])]); QO.append((Xo[gi] * msk[:, :, None]).sum(1) / cnt[:, None])
Qo = np.concatenate(QO, 1)
c = np.load(f"{W}/matches_seqe5.npz"); K = 100; rws = c["rows"][:, :K]
bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B"); p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pool = bk["p5"][:, 0] < 0.5
R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]) & ~np.isin(owner, players); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)
marg = np.array([np.bincount(Lo[pool & (typ == h)], minlength=10) / max((pool & (typ == h)).sum(), 1) for h in range(3)]); ratio = (R / np.maximum(marg[:, None, :], 1e-6)).astype(np.float64); rr = ratio[typ[rws], :, Lo[rws]]
lg = np.load(f"{W}/rev_verify_logit_sp2c.npy").astype(np.float32)[:, :K]; rho = (0.9 / (1 + np.exp(-(1.5 * lg - 4))))[:, :, None]; Rv = np.log(1 - rho + rho * rr).sum(1)
A = np.ones((len(rp), 10))
for f in FL: r = np.isin(rp, np.flatnonzero(fold_p == f)); A[r] = np.load(f"{W}/terms_ml_seqf{f}-seqc-seqc3-seqd5-seqe5_l3_cv_ow.npz")["A"].astype(np.float64)[r]
S = (np.log((0.03 + A) / 1.03)[gi] * msk[:, :, None]).sum(1); Z = zb + 0.85 * S + 0.5 * Rv; P0 = np.exp(Z - Z.max(1, keepdims=True)); P0 /= P0.sum(1, keepdims=True); res = y - P0 @ ar
def ridge(Xtr, ytr, Xte, alpha=0.03): mu = Xtr.mean(0); Xc = Xtr - mu; w = np.linalg.solve(Xc.T @ Xc + alpha * len(Xtr) * np.eye(Xc.shape[1]), Xc.T @ (ytr - ytr.mean())); return (Xte - mu) @ w
pred = np.zeros(len(y))
for f in range(5): pred[fq == f] = ridge(Qo[fq != f], res[fq != f], Qo[fq == f])
Z = Z + 6.0 * pred[:, None] * ar[None, :]; Z -= Z.max(1, keepdims=True); P = np.exp(Z); P /= P.sum(1, keepdims=True); np.save(f"{W}/cv_posterior_v9i.npy", P.astype(np.float32))
def sc(p, yy): return REW[yy, (p @ REW).argmax(1)]
pcal = np.bincount(y, minlength=10) / len(y); M = np.stack([P[y == t].mean(0) for t in range(10)])          # mean posterior mass given the true rank
aux = np.load(f"{ROOT}/artifacts/20261112-identity/data/aux.npz"); g = pd.DataFrame({"p": aux["player"], "r": aux["rank"].astype(int)}).groupby("p").r.first(); ptrain = np.bincount(g.values, minlength=10) / len(g)
print("mix of the calibration questions:", pcal.round(3).tolist()); print("mix of the training players:     ", ptrain.round(3).tolist())
off = pd.read_csv(os.environ.get("V9I_PROBS", f"{ROOT}/artifacts/20261111-dense/submissions/v9i_probabilities.csv")); PO = off[[f"p_{r}" for r in LV]].to_numpy(); pub = off.question_id.str.startswith("pub").to_numpy(); ng = off.num_games.to_numpy()
def em(Pq, prior0=pcal, iters=300, shrink=0.0, ref=None):
    pi = prior0.copy()
    for _ in range(iters):
        q = Pq * (pi / prior0)[None, :]; q /= q.sum(1, keepdims=True); new = q.mean(0)
        if shrink > 0: new = (len(Pq) * new + shrink * ref) / (len(Pq) + shrink)
        if np.abs(new - pi).max() < 1e-7: pi = new; break
        pi = new
    return pi
def nnls_mix(obs):
    from scipy.optimize import nnls
    w, _ = nnls(np.vstack([M.T, 50 * np.ones((1, 10))]), np.r_[obs, 50.0]); return w / w.sum()
rng = np.random.default_rng(0); pe = em(PO); bs = np.array([em(PO[rng.integers(0, len(PO), len(PO))]) for _ in range(200)])
print("official, sum of posteriors:      ", PO.mean(0).round(3).tolist()); print("official, EM estimate of the mix: ", pe.round(3).tolist(), "  bootstrap sd", bs.std(0).round(3).tolist()); print("official, least squares estimate: ", nnls_mix(PO.mean(0)).round(3).tolist())
print("   EM by split: Public", em(PO[pub]).round(3).tolist(), "| Private", em(PO[~pub]).round(3).tolist()); print(f"   kyu share: EM {pe[:4].sum():.3f} (training players {ptrain[:4].sum():.3f}, calibration {pcal[:4].sum():.3f}); A {pe[3]:.3f} vs 1D {pe[4]:.3f} (training players {ptrain[3]:.3f} vs {ptrain[4]:.3f})")
# log-likelihood of the official posteriors under candidate mixes (label-free model comparison): sum_q log sum_L P(L|x) pi(L)/pcal(L)
def ll(pi): return float(np.log((PO * (pi / pcal)[None, :]).sum(1)).sum())
for nm, pi in (("calibration mix (what the pipeline assumes)", pcal), ("training-player mix", ptrain), ("half way", 0.5 * pcal + 0.5 * ptrain), ("EM estimate (upper bound, fitted)", pe)): print(f"   log-likelihood of the official questions under the {nm}: {ll(pi):+.2f}")
# 2. value of a known mix
m0 = rep >= 0
def weighted_score(v, w): return np.mean([np.sum((v * w)[m0 & (size == N)]) / np.sum(w[m0 & (size == N)]) for N in SIZES])
for nm, pi in (("training-player mix", ptrain), ("official EM estimate", pe), ("half way to the training-player mix", 0.5 * pcal + 0.5 * ptrain)):
    w = (pi / pcal)[y]; plain = sc(P, y); q = P * (pi / pcal)[None, :]; q /= q.sum(1, keepdims=True); corr = sc(q, y); half = P * np.sqrt(pi / pcal)[None, :]; half /= half.sum(1, keepdims=True)
    print(f"if the questions followed the {nm}: plain decoding {weighted_score(plain, w):.4f} -> with the true mix as prior {weighted_score(corr, w):.4f} ({weighted_score(corr, w) - weighted_score(plain, w):+.4f}); with half the correction {weighted_score(sc(half, y), w):.4f}")
np.savez(f"{W}/prior_shift.npz", pcal=pcal, ptrain=ptrain, pem=pe, M=M)
