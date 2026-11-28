#!/usr/bin/env python3
"""Style tilt for the official questions (local CPU): prediction of the residual of the fused posterior from the mean
own-side style vector of a question (conservative identifiers that have seen neither calibration nor official players).

Validated in v9i_cv.py / emb_gap.py: held-out correlation with the residual +0.14, official-like CV +0.0020 on top of
the v9h recipe (SE 0.0007), +0.0025 together with the winner types. Here the ridge model is fitted on EVERY cached CV
question (residual of the official-like fused posterior: base + 0.85 * identity with winner types + 0.5 * reverse with
the sparse-feature verifier) and applied to the official questions. ml_submit.py TILT=<output> TILT_BETA=4 adds
beta * prediction * L to the fused log-posterior.
Output official_style_tilt.npz: qu, pred.   Usage: style_tilt.py [tags=seqe5+ngc] [ridge=0.03]"""
import os, sys, numpy as np
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHAL1_W", f"{ROOT}/artifacts/20261117-direct"); sys.path.insert(0, f"{ROOT}/identity"); from idread import OUT, game_type
TAGS = (sys.argv[1] if len(sys.argv) > 1 else "seqe5+ngc").split("+"); ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 0.03; FL = [0, 1, 2, 3, 4]; ar = np.arange(10)
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; y = qc["y"]; rep = qc["rep"]; fold = qc["fold"]; games = qc["games"]; zb = np.log(qc["pb"] + 1e-12); msk = games >= 0; gi = np.where(msk, games, 0); players = qc["players"]; job = qc["row_job"]; rid = qc["row_id"]
fold_p = np.full(len(players), -1); fold_p[who[rep == 0]] = fold[rep == 0]; fq = fold_p[who]; rp = qc["row_player"]; cnt = msk.sum(1); aux = np.load(f"{ROOT}/artifacts/20261112-identity/data/aux.npz")
l2 = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); QO, QF = [], []; op = aux["official_player"]; qu = np.array(sorted(set(op.tolist()))); og = [np.flatnonzero(op == u) for u in qu]
for t in TAGS:
    e = np.load(os.environ.get("CHAL1_EMB", f"{ROOT}/artifacts/20261119-emb") + f"/e_{t}.npz"); pos = {}; bo = []; off = 0
    for s in ("cohort20", "calib0", "calib1", "calib2", "calib3"): bo.append(e[f"{s}_own"].astype(np.float32)); pos.update({(s, int(r)): off + i for i, r in enumerate(e[f"{s}_row_id"])}); off += len(bo[-1])
    Xo = l2(np.vstack(bo)[np.array([pos[(j, int(r))] for j, r in zip(job, rid)])]); QO.append((Xo[gi] * msk[:, :, None]).sum(1) / cnt[:, None])
    assert np.array_equal(e["official_row_id"], aux["official_row_id"]); Xf = l2(e["official_own"].astype(np.float32)); QF.append(np.stack([Xf[g].mean(0) for g in og]))
Qo = np.concatenate(QO, 1); Qf = np.concatenate(QF, 1)
c = np.load(f"{W}/matches_seqe5.npz"); K = 100; rws = c["rows"][:, :K]
bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B"); p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pool = bk["p5"][:, 0] < 0.5
R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]) & ~np.isin(owner, players); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)
marg = np.array([np.bincount(Lo[pool & (typ == h)], minlength=10) / max((pool & (typ == h)).sum(), 1) for h in range(3)]); ratio = (R / np.maximum(marg[:, None, :], 1e-6)).astype(np.float64); rr = ratio[typ[rws], :, Lo[rws]]
lg = np.load(f"{W}/rev_verify_logit_sp2c.npy").astype(np.float32)[:, :K]; rho = (0.9 / (1 + np.exp(-(1.5 * lg - 4))))[:, :, None]; Rv = np.log(1 - rho + rho * rr).sum(1)
A = np.ones((len(rp), 10))
for f in FL: r = np.isin(rp, np.flatnonzero(fold_p == f)); A[r] = np.load(f"{W}/terms_ml_seqf{f}-seqc-seqc3-seqd5-seqe5_l3_cv_ow.npz")["A"].astype(np.float64)[r]
S = (np.log((0.03 + A) / 1.03)[gi] * msk[:, :, None]).sum(1); Z = zb + 0.85 * S + 0.5 * Rv; P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); res = y - P @ ar
def ridge(Xtr, ytr, Xte): mu = Xtr.mean(0); Xc = Xtr - mu; w = np.linalg.solve(Xc.T @ Xc + ALPHA * len(Xtr) * np.eye(Xc.shape[1]), Xc.T @ (ytr - ytr.mean())); return (Xte - mu) @ w + ytr.mean()
cv = np.zeros(len(y))
for f in range(5): cv[fq == f] = ridge(Qo[fq != f], res[fq != f], Qo[fq == f])
cv -= res.mean(); pred = ridge(Qo, res, Qf) - res.mean(); pub = np.char.startswith(qu.astype(str), "pub")      # without the constant part (mean residual of the CV players): no global shift of every question; equally good in CV (v9i_cv.py) and safer when the official mix of ranks differs
print(f"style vectors {TAGS} ({Qo.shape[1]} numbers), ridge {ALPHA}; held-out correlation with the residual {np.corrcoef(cv, res)[0, 1]:+.3f}")
print(f"prediction, CV held-out: mean {cv.mean():+.4f} sd {cv.std():.4f} quantiles 1/50/99% {np.quantile(cv, [.01, .5, .99]).round(3).tolist()} | official: mean {pred.mean():+.4f} sd {pred.std():.4f} quantiles {np.quantile(pred, [.01, .5, .99]).round(3).tolist()} (Public mean {pred[pub].mean():+.4f}, Private {pred[~pub].mean():+.4f})")
print(f"norm of the mean style vector: CV {np.linalg.norm(Qo, axis=1).mean():.3f}, official {np.linalg.norm(Qf, axis=1).mean():.3f}; games per question: CV {cnt.mean():.1f}, official {np.mean([len(g) for g in og]):.1f}")
np.savez(f"{W}/official_style_tilt.npz", qu=qu, pred=pred.astype(np.float32)); print("written official_style_tilt.npz")
