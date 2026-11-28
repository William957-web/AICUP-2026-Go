#!/usr/bin/env python3
"""Submission from the maximum-likelihood identity read-out (mlread.py) + reverse lookup.

    z = log p_base (v3) + g * sum_games log((u + A_game) / (1 + u)) + gr * S_reverse
  A_game   mean over the all-player identifiers of the per-game likelihood ratios written by mlread.py
  S_rev    reverse-lookup evidence of reverse_official.py (official_matches.npz, m=3, rho=0.6), 0 to switch it off
Public and Private questions go through exactly the same code; u, g, gr come from the CV (fuse_cv.py), nothing is
tuned on official questions or on Public scores.
Usage: [REV=official_matches_<tag>.npz REV_M=3 REV_RHO=0.6 REV_FILTER=x1r|cut0.8 | REV_VERIFY=official_rev_verify_<tag>.npz REV_A=1.5 REV_B=-4] [TWINS=official_twin_pairs.npz TWIN_TAU=0.7 TWIN_SPLIT=any|same] [TILT=official_style_tilt.npz TILT_BETA=6] [PRIOR_LAM=0.55 | 5:1.0,10:0.78,15:0.46,20:0.15] ml_submit.py <terms file[+file...]> <u> <g> <gr> <out prefix> [reference submission csv]"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); A_ = f"{ROOT}/artifacts"; W = os.environ.get("CHAL1_W", f"{A_}/20261117-direct"); SUB = Path(f"{A_}/20261111-dense/submissions")
LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]; E_ = np.exp(-1); REW = np.array([[1.0 if a == b else E_ if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)])
files = sys.argv[1].split("+"); u, g, gr = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); out = Path(sys.argv[5]); ref_csv = Path(sys.argv[6]) if len(sys.argv) > 6 else SUB / "v7_submission.csv"
aux = np.load(f"{A_}/20261112-identity/data/aux.npz"); qid = aux["official_player"]; As = []; ws = []
for f in files:                              # "3*file" = weight 3 in the average of the per-game terms
    w_, f = (float(f.split("*")[0]), f.split("*")[1]) if "*" in f else (1.0, f)
    t = np.load(f if os.path.exists(f) else f"{W}/{f}"); assert np.array_equal(t["row_id"], aux["official_row_id"]), f; As.append(t["A"].astype(np.float64)); ws.append(w_); print(f"{f}: weight {w_:g}, T {float(t['T']):.3f}, validation NLL {float(t['val_nll']):.4f}")
A = np.average(As, 0, weights=ws); logl = pd.DataFrame(np.log((u + A) / (1 + u))); logl["q"] = qid; S = logl.groupby("q").sum()
base = pd.read_csv(os.environ.get("BASE", str(SUB / "v3_probabilities.csv"))).set_index("question_id")          # BASE=<probabilities csv>: another base model (e.g. artifacts/20261119-base/v3nohd_probabilities.csv, without the signed no-komi share)
cols = [f"p_{r}" for r in LEVELS]; S = S.reindex(base.index); assert not S.isna().any().any()
z = np.log(base[cols].to_numpy() + 1e-12) + g * S.to_numpy()
REV = os.environ.get("REV", "")          # official_matches_<tags>.npz from rev_official2.py; empty = the seqc evidence stored by reverse_official.py (v8)
if gr > 0 and not REV:
    om = np.load(f"{A_}/20261117-reverse/official_matches.npz", allow_pickle=True); so = pd.DataFrame(om["SO"], index=om["qu"].astype(str)).reindex(base.index); assert not so.isna().any().any(); z = z + gr * so.to_numpy()
elif gr > 0:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from idread import OUT, game_type
    M_, RHO = float(os.environ.get("REV_M", 3.0)), float(os.environ.get("REV_RHO", 0.6)); om = np.load(REV if os.path.exists(REV) else f"{W}/{REV}"); tm = dict(zip(om["tm_keys"].tolist(), om["tm_vals"].tolist())); w = float(om["w"])
    bk = np.load(OUT / "bank_seqc.npz"); evc = np.load(OUT / "ev_seqc.npz"); cr = evc["class_rank"].astype(int); owner = bk["owner"]; Lo = bk["owner_rank"].astype(int); typ = game_type(bk["hd"], bk["owner_color"] == "B")
    p1 = np.exp(bk["toplg"] - bk["lse"]); topc = bk["top"].astype(np.int64); pool = bk["p5"][:, 0] < 0.5
    R = np.zeros((3, 10, 10)); m_ = (p1 >= 0.9) & (owner != evc["class_player"][topc]); np.add.at(R, (typ[m_], cr[topc[m_]], Lo[m_]), 1.0); R += 0.5; R /= R.sum(2, keepdims=True)      # P(owner label | label of the recognised opponent)
    marg = np.array([np.bincount(Lo[pool & (typ == h)], minlength=10) / max((pool & (typ == h)).sum(), 1) for h in range(3)]); ratio = R / np.maximum(marg[:, None, :], 1e-6)
    VER = os.environ.get("REV_VERIFY", "")      # official_rev_verify_<tag>.npz (rev_verify_official.py): the verifier's logit replaces the score in the weight of each of the best K candidates
    rho = RHO / (1.0 + np.exp(-(om["zO"] - tm[M_]) / w)); FILT = os.environ.get("REV_FILTER", "")       # "x1r": rho * (1 - r); "cut0.8": drop matches with r >= 0.8
    if VER:
        vf = np.load(VER if os.path.exists(VER) else f"{W}/{VER}"); KV = vf["logit"].shape[1]; assert np.array_equal(vf["qu"], om["qu"]) and np.array_equal(vf["rows"], om["rowsO"][:, :KV]) and not FILT
        va, vb = float(os.environ.get("REV_A", 1.5)), float(os.environ.get("REV_B", -4.0)); rho = np.zeros_like(rho); rho[:, :KV] = 0.9 / (1.0 + np.exp(-(va * vf["logit"] + vb)))
        print(f"reverse verifier {os.path.basename(VER)}: a {va} b {vb}; expected true matches per question {rho.sum(1).mean():.2f} (Public {rho[np.char.startswith(om['qu'].astype(str), 'pub')].sum(1).mean():.2f}, Private {rho[~np.char.startswith(om['qu'].astype(str), 'pub')].sum(1).mean():.2f}); questions with a match of weight >= 0.5: {np.mean(rho.max(1) >= 0.5):.3f}")
    if FILT:      # r = best responsibility of the all-player teacher for the opponent of each database game: a named known account cannot be the question's player
        rt = np.load(f"{W}/teacher_top1_all.npy").astype(np.float32)[om["rowsO"]]; rho = rho * ((1 - rt) if FILT == "x1r" else (rt < float(FILT[3:])))
        print(f"reverse filter {FILT}: matches above the threshold named by the teacher (r >= 0.8): {np.mean(rt[om['zO'] >= tm[M_]] >= 0.8):.3f}")
    rho = rho[:, :, None]; SO = np.log(1.0 - rho + rho * ratio[typ[om["rowsO"]], :, Lo[om["rowsO"]]]).sum(1)
    so = pd.DataFrame(SO, index=om["qu"].astype(str)).reindex(base.index); assert not so.isna().any().any(); z = z + gr * so.to_numpy()
    print(f"reverse lookup from {os.path.basename(REV)}: m={M_} rho={RHO} threshold {tm[M_]:.2f} width {w:.2f}; official games above the threshold per question {(om['zO'] >= tm[M_]).sum(1).mean():.2f}")
TW = os.environ.get("TWINS", "")           # twin_pairs npz (twin_official.py): questions that belong to the same player with probability w pass each other their own-game evidence (base + identity, tempered)
if TW:
    tw = np.load(TW if os.path.exists(TW) else f"{W}/{TW}"); tau = float(os.environ.get("TWIN_TAU", 0.7)); pos = {q: k for k, q in enumerate(base.index)}; pb_ = base[cols].to_numpy(); prior = pb_.mean(0); prior /= prior.sum(); lpri = np.log(prior)
    lik = tau * (np.log(pb_ + 1e-12) - lpri + g * S.to_numpy()); q_ = lpri + lik; q_ = np.exp(q_ - q_.max(1, keepdims=True)); q_ /= q_.sum(1, keepdims=True); r_ = q_ / prior; z0 = z.copy(); used = 0
    for a_, b_, w_ in zip(tw["qa"].astype(str), tw["qb"].astype(str), tw["w"]):
        if os.environ.get("TWIN_SPLIT", "any") == "same" and a_[:3] != b_[:3]: continue
        ia, ib = pos[a_], pos[b_]; z[ia] += np.log(1 - w_ + w_ * r_[ib]); z[ib] += np.log(1 - w_ + w_ * r_[ia]); used += 1
    def _d(zz): p_ = np.exp(zz - zz.max(1, keepdims=True)); return (p_ @ REW).argmax(1)
    ch = _d(z) != _d(z0); print(f"twin pooling: {used} pairs, {len(set(tw['qa'].astype(str)) | set(tw['qb'].astype(str)))} questions; predictions changed {int(ch.sum())} (Public {int(ch[base.index.str.startswith('pub')].sum())}): " + ", ".join(f"{q}: {LEVELS[a]}->{LEVELS[b]}" for q, a, b in zip(base.index[ch], _d(z0)[ch], _d(z)[ch])))
TL = os.environ.get("TILT", "")            # official_style_tilt.npz (style_tilt.py): predicted residual of the fused posterior from the question's style vector; z(L) += TILT_BETA * prediction * L
if TL:
    tl = np.load(TL if os.path.exists(TL) else f"{W}/{TL}"); tb = float(os.environ.get("TILT_BETA", 4.0)); tp = pd.Series(tl["pred"].astype(np.float64), index=tl["qu"].astype(str)).reindex(base.index); assert not tp.isna().any(); z0 = z.copy(); z = z + tb * tp.to_numpy()[:, None] * np.arange(10)[None, :]
    def _d2(zz): p_ = np.exp(zz - zz.max(1, keepdims=True)); return (p_ @ REW).argmax(1)
    ch = _d2(z) != _d2(z0); up = _d2(z) > _d2(z0); print(f"style tilt {os.path.basename(TL)}: beta {tb}; predictions changed {int(ch.sum())} (Public {int(ch[base.index.str.startswith('pub')].sum())}; higher {int((ch & up).sum())}, lower {int((ch & ~up).sum())})")
PL = os.environ.get("PRIOR_LAM", "")       # prior shift (prior_shift.py, prior_lambda.py): the pipeline is fitted on calibration players sampled 250 per rank; the official mix is modelled as (1 - lam) * calibration mix + lam * mix of the training players, lam estimated without labels
if PL:
    ps = np.load(f"{W}/prior_shift.npz"); z0 = z.copy(); ngq = base["num_games"].to_numpy(); lams = {int(kv.split(":")[0]): float(kv.split(":")[1]) for kv in PL.split(",")} if ":" in PL else {N: float(PL) for N in (5, 10, 15, 20)}      # one value, or one per question size "5:1.0,10:0.78,15:0.46,20:0.15" (prior_size2.py)
    for N_, lam in lams.items(): pim = (1 - lam) * ps["pcal"] + lam * ps["ptrain"]; pim /= pim.sum(); z[ngq == N_] += np.log(pim / ps["pcal"])[None, :]
    def _d3(zz): p_ = np.exp(zz - zz.max(1, keepdims=True)); return (p_ @ REW).argmax(1)
    ch = _d3(z) != _d3(z0); up = _d3(z) > _d3(z0); print(f"prior shift lam {lams}; predictions changed {int(ch.sum())} (Public {int(ch[base.index.str.startswith('pub')].sum())}; higher {int((ch & up).sum())}, lower {int((ch & ~up).sum())}; by size " + " ".join(f"{N_}: {int(ch[ngq == N_].sum())}" for N_ in lams) + "): " + ", ".join(f"{q}: {LEVELS[a]}->{LEVELS[b]}" for q, a, b in zip(base.index[ch], _d3(z0)[ch], _d3(z)[ch])))
z -= z.max(1, keepdims=True); pp = np.exp(z); pp /= pp.sum(1, keepdims=True); pred = (pp @ REW).argmax(1)
sample = pd.read_csv(os.path.join(os.environ.get("CHAL1_TESTS", f"{ROOT}/tests"), "sample_submission_rank.csv")); res = pd.DataFrame({"question_id": base.index, "pred_rank": [LEVELS[i] for i in pred]})
assert set(sample.question_id) == set(res.question_id); sub = sample[["question_id"]].merge(res, on="question_id", how="left"); assert sub.pred_rank.notna().all() and len(sub) == 800
out.parent.mkdir(parents=True, exist_ok=True); sub.to_csv(f"{out}_submission.csv", index=False, lineterminator="\n")
tab = pd.DataFrame(pp, columns=cols); tab.insert(0, "question_id", base.index); tab.insert(1, "num_games", base["num_games"].to_numpy()); tab.to_csv(f"{out}_probabilities.csv", index=False)
L = {r: i for i, r in enumerate(LEVELS)}; pub = sub.question_id.str.startswith("pub").to_numpy(); ng = base["num_games"].reindex(sub.question_id).to_numpy()
for rc in dict.fromkeys([ref_csv, SUB / "v6_submission.csv", SUB / "v8_submission.csv", SUB / "v3_submission.csv"]):
    if not Path(rc).exists(): continue
    ref = pd.read_csv(rc).set_index("question_id").reindex(sub.question_id).pred_rank.to_numpy(); d = np.array([L[a] - L[b] for a, b in zip(sub.pred_rank, ref)])
    print(f"differs from {Path(rc).name}: {int((d != 0).sum())} of 800 (Public {int((d[pub] != 0).sum())}, Private {int((d[~pub] != 0).sum())}; by one rank {int((np.abs(d) == 1).sum())}, more {int((np.abs(d) > 1).sum())}; higher {int((d > 0).sum())}, lower {int((d < 0).sum())}); by size " + " ".join(f"{N}: {int((d[ng == N] != 0).sum())}" for N in (5, 10, 15, 20)))
print(f"self-estimated score under the fused posterior: {np.mean((pp @ REW)[np.arange(len(pp)), pred]):.4f} (Public {np.mean((pp @ REW)[np.arange(len(pp)), pred][base.index.str.startswith('pub')]):.4f}, Private {np.mean((pp @ REW)[np.arange(len(pp)), pred][~base.index.str.startswith('pub')]):.4f}); mean max probability {pp.max(1).mean():.3f}")
print("prediction counts:", sub.pred_rank.value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict()); print(f"wrote {out}_submission.csv")
