#!/usr/bin/env python3
"""Second-stage verifier for the reverse lookup (CPU, CV): gradient boosting on the label-free candidate features of
rev_feats.py, trained on candidates whose truth is known through the all-player identifier (named as the question's
player / surely another player), players of the other folds. Its output replaces the score in the match weight:
    rho_j = sigmoid(a * logit_j + b);   S_rev = sum_j log(1 - rho_j + rho_j * ratio_j(L))
(a, b, weight) chosen on repeat 1, scored on repeat 0.   Usage: rev_verify.py [terms] [matches] [features npz]"""
import os, sys, time, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from pathlib import Path
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); W = os.environ.get("CHAL1_W", f"{ROOT}/artifacts/20261117-direct"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import idread; from idread import game_type; OUT = Path(os.environ.get("CHAL1_OUT", idread.OUT))      # CHAL1_W / CHAL1_OUT: run on the remote machine (emb folder / folder with bank_*.npz, ev_*.npz)
E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)]); SIZES = (5, 10, 15, 20); t0 = time.time()
qc = np.load(f"{W}/qcache_r2k2.npz"); who = qc["who"]; size = qc["size"]; y = qc["y"]; rep = qc["rep"]; fold = qc["fold"]; games = qc["games"]; zb = np.log(qc["pb"] + 1e-12); msk = games >= 0; gi = np.where(msk, games, 0); players = qc["players"]
A = np.load(f"{W}/{sys.argv[1] if len(sys.argv) > 1 else 'terms_ml_seqc-seqc3-seqd5-seqe5_l3.npz'}")["A"].astype(np.float64); S = (np.log((0.03 + A) / 1.03)[gi] * msk[:, :, None]).sum(1)
c = np.load(f"{W}/{sys.argv[2] if len(sys.argv) > 2 else 'matches_seqe5.npz'}"); nz = c["z"].astype(np.float32); mrows = c["rows"]; ff = np.load(f"{W}/{sys.argv[3] if len(sys.argv) > 3 else 'rev_feats_seqe5.npz'}"); F = ff["F"].astype(np.float32); K = F.shape[1]; rws = mrows[:, :K]
bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B"); p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pool = bk["p5"][:, 0] < 0.5
R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]) & ~np.isin(owner, players); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)
marg = np.array([np.bincount(Lo[pool & (typ == h)], minlength=10) / max((pool & (typ == h)).sum(), 1) for h in range(3)]); ratio = (R / np.maximum(marg[:, None, :], 1e-6)).astype(np.float32); rr = ratio[typ[rws], :, Lo[rws]]
flat = np.sort(nz.ravel())[::-1]; t03, t3 = flat[int(0.3 * len(nz))], flat[int(3 * len(nz))]; w = (t03 - t3) / 4; rho0 = (0.6 / (1 + np.exp(-(nz - t3) / w)))[:, :, None]; SR_old = np.log(1 - rho0 + rho0 * ratio[typ[mrows], :, Lo[mrows]]).sum(1)
bka = np.load(OUT / "bank_seqa.npz"); eva = np.load(OUT / "ev_seqa.npz"); named = eva["class_player"][bka["top"].astype(np.int64)]; pa = bka["p5"][:, 0]; tgt = players[who]
is_t = (named[rws] == tgt[:, None]) & (pa[rws] >= 0.5); is_f = (named[rws] != tgt[:, None]) & (pa[rws] >= 0.9)
fold_p = np.full(len(players), -1); fold_p[who[rep == 0]] = fold[rep == 0]; fq = fold_p[who]; EVAL = np.ones(len(y), bool)
if os.environ.get("ACCT"):                   # account-level evidence (rev_ratio.py): ACCT = read-out state file, or a pattern with {f} (fold states; the questions of the other folds keep the label-level table)
    from rev_ratio import account_ratio
    if "{f}" in os.environ["ACCT"]:
        for f in [int(x) for x in os.environ.get("FOLDS", "0,1,2").split(",")]: m_f = fq == f; rr[m_f], cov = account_ratio(f"{W}/{os.environ['ACCT'].format(f=f)}", owner, Lo, typ, rws[m_f]); print(f"account-level evidence, fold {f}: owners with a fitted table {cov:.3f}")
    else: rr, cov = account_ratio(f"{W}/{os.environ['ACCT']}", owner, Lo, typ, rws); print(f"account-level evidence: owners with a fitted table {cov:.3f}")
if os.environ.get("FOLDTERMS"):              # official-like identity: the terms of fold model f for the players of fold f; only those folds are scored
    FL = [int(x) for x in os.environ.get("FOLDS", "0,1,2").split(",")]; A = np.ones_like(A); rp = qc["row_player"]
    for f in FL: rws_f = np.isin(rp, np.flatnonzero(fold_p == f)); A[rws_f] = np.load(f"{W}/{os.environ['FOLDTERMS'].format(f=f)}")["A"].astype(np.float64)[rws_f]
    S = (np.log((0.03 + A) / 1.03)[gi] * msk[:, :, None]).sum(1); EVAL = np.isin(fq, FL); print(f"official-like identity terms for folds {FL}: {int((EVAL & (rep == 0)).sum())} questions scored")
X = np.concatenate([F, np.broadcast_to(np.argsort(np.argsort(-F[:, :, 0], 1), 1)[:, :, None].astype(np.float32), F.shape[:2] + (1,))], 2); logit = np.zeros(F.shape[:2], np.float32)
if os.environ.get("F2"):                     # second feature set (rev_feats2.py); F2COLS = comma list of its columns to use (default all)
    f2 = np.load(f"{W}/{os.environ['F2']}"); cols = [int(c_) for c_ in os.environ["F2COLS"].split(",")] if os.environ.get("F2COLS") else list(range(f2["F"].shape[2])); X = np.concatenate([X, f2["F"].astype(np.float32)[:, :, cols]], 2); print("second feature set:", [str(f2["names"][c_]) for c_ in cols])
PU = float(os.environ.get("PU", 0))
print(f"features ready, nameable candidates {int((is_t | is_f).sum())} [{time.time()-t0:.0f}s]", flush=True)
for f in range(5):
    tr = (fq != f)[:, None] & (is_t | is_f); te = fq == f; Xtr = np.ascontiguousarray(X[tr]); ytr = is_t[tr].astype(np.int8)
    if PU > 0:                               # PU=w: the candidates nobody can name join the negatives with total weight w times that of the named negatives (they are what the verifier meets most; some of them are true)
        un = (fq != f)[:, None] & ~(is_t | is_f); sub = np.flatnonzero(un.ravel()); sub = sub[np.random.default_rng(f).random(len(sub)) < 0.15]; Xu = X.reshape(-1, X.shape[2])[sub]; npos = ytr.sum(); nneg = len(ytr) - npos
        sw = np.concatenate([np.where(ytr == 1, 1.0 / npos, 1.0 / nneg / (1 + PU)), np.full(len(sub), PU / (1 + PU) / len(sub))]) * len(ytr); m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, early_stopping=False, random_state=0).fit(np.concatenate([Xtr, Xu]), np.concatenate([ytr, np.zeros(len(sub), np.int8)]), sample_weight=sw)
    else: m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=0).fit(Xtr, ytr)
    print(f"   fold {f} fitted on {len(ytr)} rows [{time.time()-t0:.0f}s]", flush=True)
    logit[te] = m.decision_function(X[te].reshape(-1, X.shape[2])).reshape(-1, K); from sklearn.metrics import roc_auc_score
    kn = te[:, None] & (is_t | is_f); print(f"   fold {f}: held-out AUC on nameable candidates {roc_auc_score(is_t[kn], logit[kn]):.3f} (score z alone {roc_auc_score(is_t[kn], F[:, :, 0][kn]):.3f}) [{time.time()-t0:.0f}s]", flush=True)
def sc(z): p = np.exp(z - z.max(1, keepdims=True)); return REW[y, (p @ REW).argmax(1)]
def by(v, r_): return np.mean([v[EVAL & (rep == r_) & (size == N)].mean() for N in SIZES])
print(f"base + identity {by(sc(zb + 0.7 * S), 0):.4f} | first version (m3, rho .6, weight .5) at g .6: {by(sc(zb + 0.6 * S + 0.5 * SR_old), 0):.4f}, at g .85: {by(sc(zb + 0.85 * S + 0.5 * SR_old), 0):.4f}")
GS = tuple(float(x) for x in os.environ["GSET"].split(",")) if os.environ.get("GSET") else ((0.6, 0.85) if os.environ.get("FOLDTERMS") else (0.6, 0.7)); G0 = float(os.environ.get("G0", GS[-1]))
res = []
for a in (0.5, 1.0, 1.5):
    for b in (-7, -6, -5, -4, -3, -2):
        rho = (0.9 / (1 + np.exp(-(a * logit + b))))[:, :, None]; SRv = np.log(1 - rho + rho * rr).sum(1)
        print(f"   a {a} b {b} evidence ready [{time.time()-t0:.0f}s]", flush=True)
        for g in GS:
            for gr in (0.35, 0.5, 0.75, 1.0):
                v = sc(zb + g * S + gr * SRv); res.append((by(v, 1), by(v, 0), a, b, g, gr, float(rho.sum(1).mean())))
res.sort(reverse=True); print("chosen on repeat 1 -> score on repeat 0: (repeat 1, repeat 0, a, b, g, weight, mean total rho per question)"); [print("   ", tuple(round(x, 4) for x in r)) for r in res[:6]]
print("best on repeat 0 itself:", tuple(round(x, 4) for x in max(res, key=lambda r: r[1])))
np.save(f"{W}/rev_verify_logit{os.environ.get('OUTSUF', '')}.npy", logit.astype(np.float16))
# official-like rate: the same verifier (trained at the calibration players' natural rate) on candidate lists from which 70% of the true
# appearances were removed (features recomputed without them, rev_feats.py MASK=...)
if os.environ.get("THIN"):
    Ft = np.load(f"{W}/{os.environ['THIN']}")["F"].astype(np.float32); keep = np.load(f"{W}/{os.environ['MASKF']}")[:, :K]; zt = np.where(keep, Ft[:, :, 0], -1e9)
    Xt = np.concatenate([Ft, np.argsort(np.argsort(-zt, 1), 1)[:, :, None].astype(np.float32)], 2); lt = np.zeros(F.shape[:2], np.float32)
    for f in range(5):
        tr = (fq != f)[:, None] & (is_t | is_f); te = fq == f; m = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_leaf_nodes=31, l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=0).fit(np.ascontiguousarray(X[tr]), is_t[tr].astype(np.int8)); lt[te] = m.decision_function(Xt[te].reshape(-1, X.shape[2])).reshape(-1, K)
    r0 = rho0[:, :K, 0] * keep; SRo = np.log(1 - r0[:, :, None] + r0[:, :, None] * rr).sum(1); print(f"THINNED: base + identity {by(sc(zb + 0.7 * S), 0):.4f} | first version on the thinned top-{K} at g .6: {by(sc(zb + 0.6 * S + 0.5 * SRo), 0):.4f}, at g .85: {by(sc(zb + 0.85 * S + 0.5 * SRo), 0):.4f} (true candidates kept per question {float((is_t & keep).sum(1).mean()):.2f} of {float(is_t.sum(1).mean()):.2f})")
    res = []
    for a in (1.0, 1.5):
        for b in (-7, -6, -5, -4, -3):
            rho = (0.9 / (1 + np.exp(-(a * lt + b))) * keep)[:, :, None]; SRv = np.log(1 - rho + rho * rr).sum(1)
            for g in GS:
                for gr in (0.35, 0.5, 0.75, 1.0):
                    v = sc(zb + g * S + gr * SRv); res.append((by(v, 1), by(v, 0), a, b, g, gr))
    res.sort(reverse=True); print("   thinned, chosen on repeat 1 -> repeat 0:"); [print("      ", tuple(round(float(x), 4) for x in r)) for r in res[:4]]
    d = {(r[2], r[3], r[4], r[5]): r for r in res}; print(f"   fixed settings at g {G0}: " + " | ".join(f"a 1.5 b {b_} w {w_}: {float(d[(1.5, b_, G0, w_)][1]):.4f}" for b_, w_ in ((-4, 0.5), (-5, 0.5), (-5, 1.0), (-6, 1.0))))
