#!/usr/bin/env python3
"""Prior shift that depends on the question size (continues prior_lambda.py / prior_size.py; local CPU, label-free).

  common    lam the same for all sizes                                    (v9j)
  linear    lam(N) = a + b * (N - 12.5) / 7.5                             (one more parameter)
  free      one lam per size                                              (four parameters)
Likelihood-ratio tests on the official posteriors, bootstrap of (a, b), and a simulation with samples of 800 CV
questions (200 per size) under several truths: gain of each estimator over plain decoding.
Usage: prior_size2.py [samples=200]"""
import os, sys, itertools, numpy as np, pandas as pd
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = f"{ROOT}/artifacts/20261117-direct"; NS = int(sys.argv[1]) if len(sys.argv) > 1 else 200; LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]; SIZES = (5, 10, 15, 20)
E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)])
qc = np.load(f"{W}/qcache_r2k2.npz"); size = qc["size"]; y = qc["y"]; P = np.load(f"{W}/cv_posterior_v9i.npy").astype(np.float64); d = np.load(f"{W}/prior_shift.npz"); pcal, ptrain = d["pcal"], d["ptrain"]
GL = np.round(np.arange(-0.3, 1.51, 0.05), 2); RAT = np.stack([np.clip((1 - l) * pcal + l * ptrain, 1e-3, None) for l in GL]); RAT = RAT / RAT.sum(1, keepdims=True) / pcal[None, :]          # [n_lam, 10] prior ratios
def lltab(Pq): return np.log(Pq @ RAT.T)                 # [questions, n_lam] log-likelihood of every question under every lam
def fit(Pq, sz):
    T = lltab(Pq); per = {N: T[sz == N].sum(0) for N in SIZES}; common = int(np.argmax(sum(per.values()))); free = {N: int(np.argmax(per[N])) for N in SIZES}; best = (-1e18, None)
    for a, b in itertools.product(np.arange(-0.2, 1.21, 0.05), np.arange(-1.2, 0.61, 0.1)):
        tot = 0.0
        for N in SIZES: l = a + b * (N - 12.5) / 7.5; tot += per[N][int(np.clip(np.searchsorted(GL, l - 1e-9), 0, len(GL) - 1))]
        if tot > best[0]: best = (tot, (float(a), float(b)))
    return dict(common=float(GL[common]), ll_common=float(sum(per.values())[common]), free={N: float(GL[free[N]]) for N in SIZES}, ll_free=float(sum(per[N][free[N]] for N in SIZES)), linear=best[1], ll_linear=best[0])
def apply(Pq, sz, lam_of):
    q = Pq.copy()
    for N in SIZES: l = lam_of(N); pi = np.clip((1 - l) * pcal + l * ptrain, 1e-3, None); pi /= pi.sum(); q[sz == N] = Pq[sz == N] * (pi / pcal)[None, :]
    return q / q.sum(1, keepdims=True)
def sc(p, yy): return REW[yy, (p @ REW).argmax(1)]
off = pd.read_csv(f"{ROOT}/artifacts/20261111-dense/submissions/v9i_probabilities.csv"); PO = off[[f"p_{r}" for r in LV]].to_numpy(); ng = off.num_games.to_numpy(); pub = off.question_id.str.startswith("pub").to_numpy()
f = fit(PO, ng); print(f"official: common lam {f['common']:.2f} (log-likelihood {f['ll_common']:+.2f}) | linear a {f['linear'][0]:.2f} b {f['linear'][1]:+.2f} ({f['ll_linear']:+.2f}; 2 x gain {2 * (f['ll_linear'] - f['ll_common']):.2f} on 1 parameter) | free {f['free']} ({f['ll_free']:+.2f}; 2 x gain {2 * (f['ll_free'] - f['ll_common']):.2f} on 3 parameters)")
for nm, m in (("Public", pub), ("Private", ~pub)): g = fit(PO[m], ng[m]); print(f"   {nm}: common {g['common']:.2f} | linear a {g['linear'][0]:.2f} b {g['linear'][1]:+.2f} (2 x gain {2 * (g['ll_linear'] - g['ll_common']):.2f}) | free {g['free']}")
rng = np.random.default_rng(0); bs = np.array([fit(PO[i], ng[i])["linear"] for i in (rng.integers(0, len(PO), len(PO)) for _ in range(200))]); print(f"   bootstrap of the linear fit: a {bs[:, 0].mean():.2f} (sd {bs[:, 0].std():.2f}), b {bs[:, 1].mean():+.2f} (sd {bs[:, 1].std():.2f}); b < 0 in {np.mean(bs[:, 1] < 0):.2f}")
idx = {(N, t): np.flatnonzero((size == N) & (y == t)) for N in SIZES for t in range(10)}; rng = np.random.default_rng(1)
def mixl(l): p = np.clip((1 - l) * pcal + l * ptrain, 1e-3, None); return p / p.sum()
for tn, lam_true in (("common 0.55", {5: .55, 10: .55, 15: .55, 20: .55}), ("falling with size: 1.0 / 0.8 / 0.4 / 0.0", {5: 1.0, 10: 0.8, 15: 0.4, 20: 0.0}), ("falling mildly: 0.8 / 0.65 / 0.45 / 0.3", {5: .8, 10: .65, 15: .45, 20: .3}), ("no shift", {5: 0, 10: 0, 15: 0, 20: 0})):
    G = {k: [] for k in ("common", "common debiased", "linear", "linear debiased", "free", "fixed 0.55", "truth")}; est = []
    for _ in range(NS):
        sel = np.concatenate([rng.choice(idx[(N, t)], n_, replace=True) for N in SIZES for t, n_ in enumerate(rng.multinomial(200, mixl(lam_true[N])))]); Pq, yy, sz = P[sel], y[sel], size[sel]; plain = sc(Pq, yy).mean(); f = fit(Pq, sz); est.append(f["linear"]); a, b = f["linear"]
        for k, fn in (("common", lambda N: f["common"]), ("common debiased", lambda N: (f["common"] + 0.08) / 0.85), ("linear", lambda N: a + b * (N - 12.5) / 7.5), ("linear debiased", lambda N: (a + 0.08) / 0.85 + b / 0.85 * (N - 12.5) / 7.5), ("free", lambda N: f["free"][N]), ("fixed 0.55", lambda N: 0.55), ("truth", lambda N: lam_true[N])):
            G[k].append(sc(apply(Pq, sz, fn), yy).mean() - plain)
    est = np.array(est); print(f"truth = {tn}: linear fit a {est[:, 0].mean():.2f} b {est[:, 1].mean():+.2f} (sd {est[:, 1].std():.2f}) | gains: " + " | ".join(f"{k} {np.mean(v):+.4f}" for k, v in G.items()), flush=True)
