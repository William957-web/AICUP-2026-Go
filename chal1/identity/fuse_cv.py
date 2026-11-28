#!/usr/bin/env python3
"""CV of the whole fusion on the cached questions: base + identity terms (any read-out, ensemble by averaging the
per-game terms) + reverse-lookup evidence (matches cached by reverse_cv3.py, same questions).
    z = log p_base + g * sum_g log((u + A_g) / (1 + u)) + gr * S_rev(m, rho)
Grid over (u, g, m, rho, gr); chosen on one repeat, scored on the other. Writes the per-question channels of the best
setting to fuse_channels.npz for stack_cv.py.     Usage: fuse_cv.py file[+file...] [matches npz from rev_cv4.py]"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); A_ = f"{ROOT}/artifacts"; W = f"{A_}/20261117-direct"; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idread import OUT, game_type
E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)]); SIZES = (5, 10, 15, 20)
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; size = qc["size"]; y = qc["y"]; rep_of = qc["rep"]; games = qc["games"]; zb = np.log(qc["pb"] + 1e-12); msk = games >= 0; gi = np.where(msk, games, 0); players = qc["players"]
def by_size(v, m=None): return [v[(size == N) if m is None else (size == N) & m].mean() for N in SIZES]
def clustered_se(d):
    s = pd.Series(d).groupby(who); tot = s.sum().to_numpy(); cnt = s.size().to_numpy(); m_ = d.mean(); return float(np.sqrt(np.sum((tot - m_ * cnt) ** 2)) / len(d))
def sc(z): p = np.exp(z - z.max(1, keepdims=True)); return REW[y, (p @ REW).argmax(1)]
A = np.mean([np.load(f if os.path.exists(f) else f"{W}/{f}")["A"].astype(np.float64) for f in sys.argv[1].split("+")], 0)
# reverse-lookup matches (same question order) and the label table of reverse_cv3.py
MATCH = sys.argv[2] if len(sys.argv) > 2 else ""          # optional: matches_<tags>.npz written by rev_cv4.py (scores + training-game rows)
if MATCH: c = np.load(MATCH if os.path.exists(MATCH) else f"{W}/{MATCH}"); nz = c["z"].astype(np.float32); ni = None
else: c = np.load(f"{A_}/20261117-reverse/cv_asq200_seqc.npz"); assert np.array_equal(c["who"], who) and np.array_equal(c["size"], size); nz = c["z"].astype(np.float32); ni = c["i"]
bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B")
p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pidx = np.flatnonzero(bk["p5"][:, 0] < 0.5); Lo_pool = Lo[pidx]; typ_pool = typ[pidx]
R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]) & ~np.isin(owner, players); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)
marg = np.array([np.bincount(Lo_pool[typ_pool == h], minlength=10) / max((typ_pool == h).sum(), 1) for h in range(3)]); ratio = (R / np.maximum(marg[:, None, :], 1e-6)).astype(np.float32); rr = ratio[typ[c["rows"]], :, Lo[c["rows"]]] if MATCH else ratio[typ_pool[ni], :, Lo_pool[ni]]
flat = np.sort(nz.ravel())[::-1]; tm = {mm: flat[int(mm * len(nz))] for mm in (0.3, 1.0, 3.0, 5.0)}; w = max((tm[0.3] - tm[3.0]) / 4, 1e-6)
SR = {}
for mm in (1.0, 3.0, 5.0):
    for rmax in (0.3, 0.6, 0.9):
        rho = (rmax / (1.0 + np.exp(-(nz - tm[mm]) / w)))[:, :, None]; SR[(mm, rmax)] = np.log(1.0 - rho + rho * rr).sum(1)
grid = {}; SI = {}
for u in ((0.03, 0.1) if os.environ.get("FINE") else (0.03, 0.1, 0.3)):
    SI[u] = (np.log((u + A) / (1 + u))[gi] * msk[:, :, None]).sum(1)
    for g in ((0.4, 0.5, 0.6, 0.7, 0.85) if os.environ.get("FINE") else (0.5, 0.7, 1.0)):
        grid[(u, g, None, None, 0.0)] = sc(zb + g * SI[u])
        for (mm, rmax), S in SR.items():
            for gr in ((0.35, 0.5, 0.65) if os.environ.get("FINE") else (0.25, 0.5, 0.75)): grid[(u, g, mm, rmax, gr)] = sc(zb + g * SI[u] + gr * S)
def pick(keys):
    best = max(keys, key=lambda k: np.mean(by_size(grid[k]))); hv = np.zeros(len(y))
    for r in np.unique(rep_of):
        oth = rep_of != r; this = rep_of == r; kk = max(keys, key=lambda k: np.mean(by_size(grid[k], oth))); hv[this] = grid[kk][this]
    return best, hv
k0, h0 = pick([k for k in grid if k[2] is None]); k1, h1 = pick([k for k in grid if k[2] is not None]); rows = []
for name, k, hv in (("base + identity", k0, h0), ("base + identity + reverse", k1, h1)):
    v = grid[k]; rows.append((name, str(k), *by_size(v), np.mean(by_size(v)), np.mean(by_size(hv)), np.mean(by_size(hv)) - np.mean(by_size(h0)), clustered_se(hv - h0)))
pd.set_option("display.width", 250); print(f"questions {len(y)}; base {np.mean(by_size(sc(zb))):.4f}; terms {sys.argv[1]}; matches {MATCH or 'reverse_cv3 cache (seqc)'}")
print(pd.DataFrame(rows, columns=["fusion", "(u, g, m, rho, gr)", 5, 10, 15, 20, "mean", "held-out choice", "gain", "se"]).round(4).to_string(index=False))
np.savez(f"{W}/fuse_channels.npz", zb=zb, sid=SI[k1[0]], srev=SR[(k1[2], k1[3])], best=np.array([str(k1)]))
if os.environ.get("FINE"):
    tab = sorted(((np.mean(by_size(v)), k) for k, v in grid.items() if k[2] is not None), reverse=True); print("top settings with reverse:", [(round(float(a), 4), k) for a, k in tab[:8]])
    for (mm, rmax) in ((3.0, 0.6),):
        print(f"fixed m={mm} rho={rmax}: " + "  ".join(f"u{u} g{g} gr{gr}: {np.mean(by_size(grid[(u, g, mm, rmax, gr)])):.4f}" for u in (0.03, 0.1) for g in (0.4, 0.5, 0.6, 0.7, 0.85) for gr in (0.5,)))
