#!/usr/bin/env python3
"""Official-like CV of complete variants at the submission setting (u .03, g .85, verifier a 1.5 b -4, weight .5):
identity read-out (fold terms pattern) x reverse verifier (logit file), paired against the first variant with a
standard error clustered by player, both repeats.
Usage: final_cv.py <name=terms pattern with {f}:logit file> [<name=pattern:logit> ...]      folds: FOLDS=0,1,2,3,4"""
import os, sys, numpy as np
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHAL1_W", f"{ROOT}/artifacts/20261117-direct"); sys.path.insert(0, f"{ROOT}/identity"); from idread import OUT, game_type
E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)]); SIZES = (5, 10, 15, 20); FL = [int(x) for x in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]; G = float(os.environ.get("G", 0.85)); GR = float(os.environ.get("GR", 0.5))
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; size = qc["size"]; y = qc["y"]; rep = qc["rep"]; fold = qc["fold"]; games = qc["games"]; zb = np.log(qc["pb"] + 1e-12); msk = games >= 0; gi = np.where(msk, games, 0); players = qc["players"]
fold_p = np.full(len(players), -1); fold_p[who[rep == 0]] = fold[rep == 0]; fq = fold_p[who]; rp = qc["row_player"]; EVAL = np.isin(fq, FL)
c = np.load(f"{W}/matches_seqe5.npz"); K = 100; rws = c["rows"][:, :K]
bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B"); p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pool = bk["p5"][:, 0] < 0.5
R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]) & ~np.isin(owner, players); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)
marg = np.array([np.bincount(Lo[pool & (typ == h)], minlength=10) / max((pool & (typ == h)).sum(), 1) for h in range(3)]); ratio = (R / np.maximum(marg[:, None, :], 1e-6)).astype(np.float32); rr = ratio[typ[rws], :, Lo[rws]]
def ident(pat):
    A = np.ones((len(rp), 10))
    for f in FL: r = np.isin(rp, np.flatnonzero(fold_p == f)); A[r] = np.load(f"{W}/{pat.format(f=f)}")["A"].astype(np.float64)[r]
    return (np.log((0.03 + A) / 1.03)[gi] * msk[:, :, None]).sum(1)
def rev(f): lg = np.load(f"{W}/{f}").astype(np.float32)[:, :K]; rho = (0.9 / (1 + np.exp(-(1.5 * lg - 4))))[:, :, None]; return np.log(1 - rho + rho * rr).sum(1)
def sc(z): p = np.exp(z - z.max(1, keepdims=True)); return REW[y, (p @ REW).argmax(1)]
wq = np.zeros(len(y))
for r_ in (0, 1):
    for N in SIZES: m = EVAL & (rep == r_) & (size == N); wq[m] = 1.0 / (8 * m.sum())
inpl = np.bincount(who, weights=EVAL.astype(float), minlength=len(players)) > 0; npl = int(inpl.sum()); cache = {}; base = None
for spec in sys.argv[1:]:
    name, rest = spec.split("=", 1); pat, lgf = rest.split(":"); S = cache.setdefault(pat, None)
    if S is None: S = cache[pat] = ident(pat)
    Rv = cache.setdefault(lgf, None)
    if Rv is None: Rv = cache[lgf] = rev(lgf)
    v = sc(zb + G * S + GR * Rv); by = [np.mean([v[EVAL & (rep == r_) & (size == N)].mean() for N in SIZES]) for r_ in (0, 1)]; line = f"{name:34s} repeat 0 / 1: {by[0]:.4f} / {by[1]:.4f}  mean {np.mean(by):.4f}"
    if base is None: base = v
    else: d = (v - base) * wq; per = np.bincount(who, weights=d, minlength=len(players)); se = np.sqrt(npl / (npl - 1) * ((per[inpl] - per[inpl].mean()) ** 2).sum()); line += f" | vs first {d.sum():+.4f} (SE {se:.4f}, z {d.sum() / se:+.1f}), questions changed {np.mean((v != base)[EVAL]):.3f}"
    print(line, flush=True)
