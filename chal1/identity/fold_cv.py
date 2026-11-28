#!/usr/bin/env python3
"""Official-like CV with the fold models (CPU).

The ordinary CV uses "conservative" identifiers that know none of the 2,463 calibration players, so a third of all
accounts is unknown to them; the official models know every training account. Fold model f (seq_id3.py --held-file
fold<f>.npy) holds out only the calibration players of fold f (repeat 0 of the question cache) and knows all the others,
and its read-out is fitted with exclude=fold<f>.npy. For the questions of fold f it is therefore in exactly the situation
of the official models. This script takes, for every fold, the per-game terms of that fold's read-out, and scores the
repeat-0 questions:   z = log p_base + g * sum_g log((u + A)/(1 + u)) + gr * S_reverse(m, rho)
Usage: [FILTER=cut0.8|x1r] [THIN=0.3 SEED=0] fold_cv.py <pattern with {f}, e.g. terms_ml_seqf{f}_l3_cv.npz> [matches npz=matches_seqe5.npz] [folds=0,1,2,3,4]"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); A_ = f"{ROOT}/artifacts"; W = f"{A_}/20261117-direct"; sys.path.insert(0, f"{ROOT}/identity")
from idread import OUT, game_type
E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)]); SIZES = (5, 10, 15, 20)
pat = sys.argv[1]; MATCH = sys.argv[2] if len(sys.argv) > 2 else "matches_seqe5.npz"; FOLDS = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2,3,4").split(",")]
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; size = qc["size"]; y = qc["y"]; rep = qc["rep"]; fold = qc["fold"]; games = qc["games"]; zb = np.log(qc["pb"] + 1e-12); msk = games >= 0; gi = np.where(msk, games, 0); players = qc["players"]; rp = qc["row_player"]
A = np.ones((len(rp), 10)); have = np.zeros(len(y), bool)
for f in FOLDS:
    pl_f = np.unique(who[(rep == 0) & (fold == f)]); rows = np.isin(rp, pl_f); A[rows] = np.load(f"{W}/{pat.format(f=f)}")["A"].astype(np.float64)[rows]; have |= (rep == 0) & (fold == f)
c = np.load(f"{W}/{MATCH}"); nz = c["z"].astype(np.float32); mrows = c["rows"]
bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B"); p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pool = bk["p5"][:, 0] < 0.5
R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]) & ~np.isin(owner, players); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)
marg = np.array([np.bincount(Lo[pool & (typ == h)], minlength=10) / max((pool & (typ == h)).sum(), 1) for h in range(3)]); ratio = (R / np.maximum(marg[:, None, :], 1e-6)).astype(np.float32); rr = ratio[typ[mrows], :, Lo[mrows]]
flat = np.sort(nz.ravel())[::-1]; t03, t3 = flat[int(0.3 * len(nz))], flat[int(3 * len(nz))]; w = (t03 - t3) / 4
# optional filter of the reverse matches: best responsibility of the fold's own teacher for the opponent of each matched game
FILT = os.environ.get("FILTER", ""); keep = np.ones(nz.shape, np.float32)
if FILT:
    for f in FOLDS:
        q = (rep == 0) & (fold == f); r = np.load(f"{W}/teacher_top1_f{f}.npy").astype(np.float32)[mrows[q]]; keep[q] = (1 - r) if FILT == "x1r" else (r < float(FILT[3:]))
    print(f"filter {FILT}: matches above the m=3 threshold kept: {keep[have][nz[have] >= t3].mean():.3f}")
# official-like thinning: question players of the official test appear as opponents far less often than calibration players.
# Every match that is not surely somebody else (named by the all-player model seqa with p >= 0.9 as another account) is
# kept with probability THIN only; the surely-false ones all stay. (same device as reverse_sim.py)
THIN = float(os.environ.get("THIN", 1.0))
if THIN < 1:
    bka = np.load(OUT / "bank_seqa.npz"); eva = np.load(OUT / "ev_seqa.npz"); who_a = eva["class_player"][bka["top"].astype(np.int64)]; pa = bka["p5"][:, 0]; tgt = players[who]
    sure_other = (pa[mrows] >= 0.9) & (who_a[mrows] != tgt[:, None]); thin = sure_other | (np.random.default_rng(int(os.environ.get("SEED", 0))).random(nz.shape) < THIN); keep = keep * thin
    print(f"thinning {THIN}: matches above the m=3 threshold per question {((nz >= t3) & thin)[have].sum(1).mean():.2f} (before {(nz >= t3)[have].sum(1).mean():.2f}); surely false among the kept {sure_other[have][((nz >= t3) & thin)[have]].mean():.3f}")
def by_size(v): return [v[have & (size == N)].mean() for N in SIZES]
def dec(z): p = np.exp(z - z.max(1, keepdims=True)); return (p @ REW).argmax(1)
def sc(z): return REW[y, dec(z)]
def stat(z):
    p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); pred = (p @ REW).argmax(1); se = (p @ REW)[np.arange(len(y)), pred]; act = REW[y, pred]; return np.mean(by_size(act)), np.mean(by_size(se))
print(f"terms {pat}; folds {FOLDS}; questions {have.sum()} (repeat 0); base {np.mean(by_size(sc(zb))):.4f}")
rows = []; SI = {u: (np.log((u + A) / (1 + u))[gi] * msk[:, :, None]).sum(1) for u in (0.03, 0.1)}; SR = {}
for rmax in (0.6, 0.9):
    rho = (rmax / (1 + np.exp(-(nz - t3) / w)) * keep)[:, :, None]; SR[rmax] = np.log(1 - rho + rho * rr).sum(1)
for u in (0.03, 0.1):
    for g in (0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0):
        a, s = stat(zb + g * SI[u]); rows.append((u, g, "-", 0.0, a, s, s - a))
        for rmax in (0.6, 0.9):
            for gr in (0.35, 0.5, 0.65):
                a, s = stat(zb + g * SI[u] + gr * SR[rmax]); rows.append((u, g, rmax, gr, a, s, s - a))
tab = pd.DataFrame(rows, columns=["u", "g", "rho", "gr", "score", "self-estimate", "optimism"]); pd.set_option("display.width", 200)
print("identity only, by g (u 0.03):"); print(tab[(tab.gr == 0) & (tab.u == 0.03)].round(4).to_string(index=False))
print("with reverse (rho 0.6, gr 0.5), by g (u 0.03):"); print(tab[(tab.rho == 0.6) & (tab.gr == 0.5) & (tab.u == 0.03)].round(4).to_string(index=False))
print("best ten settings:"); print(tab.sort_values("score", ascending=False).head(10).round(4).to_string(index=False))
b = tab[tab.gr > 0].sort_values("score", ascending=False).iloc[0]; fx = tab[(tab.u == 0.03) & (tab.g == 0.6) & (tab.rho == 0.6) & (tab.gr == 0.5)].iloc[0]; fy = tab[(tab.u == 0.03) & (tab.g == 0.85) & (tab.rho == 0.9) & (tab.gr == 0.5)].iloc[0]; i0 = tab[(tab.gr == 0)].sort_values("score", ascending=False).iloc[0]
print(f"SUMMARY identity-only best {i0.score:.4f} | with reverse: best {b.score:.4f} (u {b.u}, g {b.g}, rho {b.rho}, gr {b.gr}); at g .6 rho .6 gr .5: {fx.score:.4f}; at g .85 rho .9 gr .5: {fy.score:.4f}")
