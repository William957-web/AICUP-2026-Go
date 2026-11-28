#!/usr/bin/env python3
"""Official-like CV of the stack of small gains that goes into v9i (local CPU), cumulative and paired against v9h.

  v9h      base + 0.85 * identity (fold terms) + 0.5 * reverse (verifier with sparse features)
  + types  identity terms with the last-mover winner types (ow=1)
  + weights  identity weight / reverse weight re-chosen (and optionally the mixture over the share of uninformative games)
  + style  tilt of the fused posterior by a ridge prediction of its residual from the mean own-side style vector
           (conservative identifiers, cross-fitted by player; strength beta chosen inside the training folds)
Usage: v9i_cv.py [style tags=seqe5+ngc] [ridge=0.03]"""
import os, sys, numpy as np
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHAL1_W", f"{ROOT}/artifacts/20261117-direct"); sys.path.insert(0, f"{ROOT}/identity"); from idread import OUT, game_type
E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)]); SIZES = (5, 10, 15, 20); FL = [0, 1, 2, 3, 4]; ar = np.arange(10)
TAGS = (sys.argv[1] if len(sys.argv) > 1 else "seqe5+ngc").split("+"); ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03; BETAS = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0)
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; size = qc["size"]; y = qc["y"]; rep = qc["rep"]; fold = qc["fold"]; games = qc["games"]; zb = np.log(qc["pb"] + 1e-12); msk = games >= 0; gi = np.where(msk, games, 0); players = qc["players"]; job = qc["row_job"]; rid = qc["row_id"]
fold_p = np.full(len(players), -1); fold_p[who[rep == 0]] = fold[rep == 0]; fq = fold_p[who]; rp = qc["row_player"]; EVAL = np.isin(fq, FL); cnt = msk.sum(1)
l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); QO = []
for t in TAGS:
    e = np.load(f"{ROOT}/artifacts/20261119-emb/e_{t}.npz"); pos = {}; bo = []; off = 0
    for s in ("cohort20", "calib0", "calib1", "calib2", "calib3"): bo.append(e[f"{s}_own"].astype(np.float32)); pos.update({(s, int(r)): off + i for i, r in enumerate(e[f"{s}_row_id"])}); off += len(bo[-1])
    Xo = l2(np.vstack(bo)[np.array([pos[(j, int(r))] for j, r in zip(job, rid)])]); QO.append((Xo[gi] * msk[:, :, None]).sum(1) / cnt[:, None])
Qo = np.concatenate(QO, 1)
c = np.load(f"{W}/matches_seqe5.npz"); K = 100; rws = c["rows"][:, :K]
bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B"); p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pool = bk["p5"][:, 0] < 0.5
R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]) & ~np.isin(owner, players); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)
marg = np.array([np.bincount(Lo[pool & (typ == h)], minlength=10) / max((pool & (typ == h)).sum(), 1) for h in range(3)]); ratio = (R / np.maximum(marg[:, None, :], 1e-6)).astype(np.float64); rr = ratio[typ[rws], :, Lo[rws]]
lg = np.load(f"{W}/rev_verify_logit_sp2c.npy").astype(np.float32)[:, :K]; rho = (0.9 / (1 + np.exp(-(1.5 * lg - 4))))[:, :, None]; Rv = np.log(1 - rho + rho * rr).sum(1)
def terms(suf):
    A = np.ones((len(rp), 10))
    for f in FL: r = np.isin(rp, np.flatnonzero(fold_p == f)); A[r] = np.load(f"{W}/terms_ml_seqf{f}-seqc-seqc3-seqd5-seqe5_l3{suf}.npz")["A"].astype(np.float64)[r]
    return A
def ident(A, pis=(0.03,), ws=(1.0,), g=0.85):
    parts = [np.log(w_) + g * (np.log((pi + A) / (1 + pi))[gi] * msk[:, :, None]).sum(1) for pi, w_ in zip(pis, ws)]; m = np.max(parts, 0); return m + np.log(np.sum([np.exp(p_ - m) for p_ in parts], 0))
def sc(z): p = np.exp(z - z.max(1, keepdims=True)); return REW[y, (p @ REW).argmax(1)]
def by(v, r_): return np.mean([v[EVAL & (rep == r_) & (size == N)].mean() for N in SIZES])
wq = np.zeros(len(y))
for r_ in (0, 1):
    for N in SIZES: mm = EVAL & (rep == r_) & (size == N); wq[mm] = 1.0 / (8 * mm.sum())
inpl = np.bincount(who, weights=EVAL.astype(float), minlength=len(players)) > 0
def ridge(Xtr, ytr, Xte): mu = Xtr.mean(0); Xc = Xtr - mu; w = np.linalg.solve(Xc.T @ Xc + ALPHA * len(Xtr) * np.eye(Xc.shape[1]), Xc.T @ (ytr - ytr.mean())); return (Xte - mu) @ w + ytr.mean()
def tilt(Z, centre=False):      # centre: without the constant part (the mean residual of the training players), i.e. no global shift of every question
    P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); res = y - P @ ar; pred = np.zeros(len(y)); inner = np.zeros(len(y)); out = Z.copy(); bs = []
    for f in range(5):
        tr = EVAL & (fq != f); te = EVAL & (fq == f); pred[te] = ridge(Qo[tr], res[tr], Qo[te]) - (res[tr].mean() if centre else 0.0)
        for f2 in range(5):
            if f2 != f: tr2 = EVAL & (fq != f) & (fq != f2); te2 = EVAL & (fq == f2); inner[te2] = ridge(Qo[tr2], res[tr2], Qo[te2]) - (res[tr2].mean() if centre else 0.0)
        b = max(BETAS, key=lambda b_: (sc(Z + b_ * inner[:, None] * ar[None, :]) * wq)[tr].sum()); bs.append(b); out[te] = (Z + b * pred[:, None] * ar[None, :])[te]
    return out, bs, float(np.corrcoef(pred[EVAL], res[EVAL])[0, 1])
A0, A1 = terms("_cv"), terms("_cv_ow"); base = None
def report(name, Z, extra=""):
    global base
    v = sc(Z); line = f"{name:58s} {by(v, 0):.4f} / {by(v, 1):.4f}"
    if base is None: base = v
    else: dd = (v - base) * wq; per = np.bincount(who, weights=dd, minlength=len(players))[inpl]; se = np.sqrt(len(per) / (len(per) - 1) * ((per - per.mean()) ** 2).sum()); line += f" | vs v9h {dd.sum():+.4f} (SE {se:.4f}, z {dd.sum() / se:+.1f}), changed {np.mean((v != base)[EVAL]):.3f}"
    print(line + extra, flush=True)
Z0 = zb + ident(A0) + 0.5 * Rv; report("v9h recipe", Z0)
Z1 = zb + ident(A1) + 0.5 * Rv; report("+ winner types", Z1)
Z2 = zb + ident(A1, g=1.0) + 0.75 * Rv; report("+ winner types, weights 1.0 / 0.75", Z2)
Z3 = zb + ident(A1, (0.03, 0.1, 0.3), (0.65, 0.3, 0.05), 1.0) + 0.75 * Rv; report("+ winner types, weights, mixture over uninformative share", Z3)
for nm, Z, cen in (("v9h recipe + style tilt", Z0, False), ("+ winner types + style tilt", Z1, False), ("+ winner types + style tilt without the constant part", Z1, True), ("v9h recipe + style tilt without the constant part", Z0, True)):
    Zt, bs, cr_ = tilt(Z, cen); report(nm, Zt, f" | beta per fold {bs}, held-out correlation {cr_:+.3f}")
P1 = np.exp(Z1 - Z1.max(1, keepdims=True)); P1 /= P1.sum(1, keepdims=True); r1 = y - P1 @ ar; print(f"mean residual (label - expected rank) of the untilted posterior: all {r1[EVAL].mean():+.4f}; by true rank " + " ".join(f"{r1[EVAL & (y == L)].mean():+.2f}" for L in range(10)) + f"; by predicted rank " + " ".join(f"{r1[EVAL & (np.round(P1 @ ar) == L)].mean():+.2f}" for L in range(10)))
for b_ in (0.0, -0.02, -0.04, -0.06, -0.1): print(f"   constant tilt {b_:+.2f} * L alone: {by(sc(Z1 + b_ * ar[None, :]), 0):.4f} / {by(sc(Z1 + b_ * ar[None, :]), 1):.4f}")
