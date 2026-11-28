#!/usr/bin/env python3
"""Question cache for fusion experiments: exactly the questions of reverse_cv3.py (same random stream), now stored
WITH their games, so that any new per-game evidence can be fused and scored in seconds.

Per question: who, size, y, rep, fold, pb (base posterior), zid (identity evidence of the v7 recipe, already weighted:
z0 = log pb + zid), games (row numbers in the cohort table, padded with -1).
Per cohort-table row: job, row_id, hd, black, player index.
Output: artifacts/20261117-direct/qcache_r<reps>k<kq>.npz        Usage: qcache.py [reps=2] [kq=2]"""
import os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "6"); warnings.filterwarnings("ignore")
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, f"{ROOT}/dense"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from dense_cv import Cohort, fit_predict, SIZES
from dense_features import game_table, question_features
from idread import OUT, CALIB, Readout, load_games
A = f"{ROOT}/artifacts"; W = os.environ.get("CHAL1_W", f"{A}/20261117-direct"); os.makedirs(W, exist_ok=True)
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 2; kq = int(sys.argv[2]) if len(sys.argv) > 2 else 2; t0 = time.time()
npool = int((np.load(OUT / "bank_seqc.npz")["p5"][:, 0] < 0.5).sum())
frames = []
for name, games in [("cohort20", f"{A}/20261104-cohort20/games.jsonl.gz")] + [(f"calib{i}", f"{A}/20261111-dense/calib_games/games_0{i}.jsonl.gz") for i in range(4)]:
    f, names = game_table(f"{A}/20261111-dense/{name}", games); f["job"] = name; frames.append(f)
cohort = Cohort(pd.concat(frames, ignore_index=True), names, None); fr = cohort.frame; players = np.array(cohort.players)
rid = fr["row_id"].to_numpy(); job = fr["job"].to_numpy(); hd = fr["hd"].to_numpy(); black = (fr["color"] == "B").to_numpy()
row_player = np.full(len(fr), -1)
for i, p in enumerate(cohort.players): row_player[np.asarray(cohort.rows[p])] = i
def align(ev):
    top, p5T, post, e_rid, e_job = load_games(ev, CALIB); pos = {(j, int(r)): i for i, (j, r) in enumerate(zip(e_job, e_rid))}
    ix = np.array([pos[(j, int(r))] for j, r in zip(job, rid)]); return top[ix], p5T[ix], post[ix]
T = []
for tag in ("seqc", "seqc3", "seqd"):
    ev = np.load(OUT / f"ev_{tag}.npz"); ro = Readout(tag, exclude_owners=players, ev=ev, pmin_table=0.9, alpha=15.0); top, p5T, post = align(ev); T.append(ro.game_terms(top, p5T[:, 1], post[:, 1], hd, black))
Aall = np.mean(T, 0); print(f"identity terms ready {time.time()-t0:.0f}s", flush=True)
base = [f"lp_{p}_{s}" for p in ("11k", "1d", "6d") for s in ("own", "opp")] + ["hd1_signed"]
out = {k: [] for k in ("who", "size", "y", "pb", "zid", "rep", "fold", "games")}
for rep in range(reps):
    rng = np.random.default_rng(rep)
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(cohort.players, cohort.rank)):
        for N in SIZES:
            def build(idx, k):
                groups, lab, pl = [], [], []
                for i in idx:
                    r = cohort.rows[cohort.players[i]]
                    if len(r) < N: continue
                    for _ in range(k if len(r) > N else 1): groups.append(np.sort(rng.choice(r, N, replace=False))); lab.append(cohort.rank[i]); pl.append(i)
                return groups, np.array(lab), pl
            ga, ya, _ = build(tr, 3); gb, yb, pb_ = build(te, kq)
            Xa = question_features(fr, names, ga)[base].to_numpy(); Xb = question_features(fr, names, gb)[base].to_numpy()
            pb = (fit_predict("logit", Xa, ya, Xb, C=10.0) + fit_predict("lda", Xa, ya, Xb, C=10.0)) / 2
            zid = 0.5 * np.array([np.log((0.3 + Aall[g]) / 1.3).sum(0) for g in gb])
            pad = np.full((len(gb), 20), -1, np.int32)
            for j, g in enumerate(gb): pad[j, :len(g)] = g
            out["who"] += pb_; out["size"] += [N] * len(yb); out["y"] += yb.tolist(); out["pb"] += list(pb); out["zid"] += list(zid); out["rep"] += [rep] * len(yb); out["fold"] += [fold] * len(yb); out["games"] += list(pad)
        # the same extra draws as reverse_cv3.py (cohort groups, random pool rows) so that the question stream is identical
        _ = [rng.choice(np.asarray(cohort.rows[cohort.players[i]]), min(10, len(cohort.rows[cohort.players[i]])), replace=False) for i in tr]; _ = rng.choice(npool, 20000, replace=False)
        print(f"rep {rep} fold {fold} {time.time()-t0:.0f}s", flush=True)
res = {k: np.array(v) for k, v in out.items()}; job = job.astype(str); rid = rid.astype(np.int64)
np.savez(f"{W}/qcache_r{reps}k{kq}.npz", **res, players=players, player_rank=np.array(cohort.rank), row_job=job, row_id=rid, row_hd=hd, row_black=black, row_player=row_player, Aall=Aall.astype(np.float32))
ref = f"{A}/20261117-reverse/cv_asq200_seqc.npz"
if os.path.exists(ref) and reps == 2 and kq == 2:
    c = np.load(ref); same = len(c["y"]) == len(res["y"]) and np.array_equal(c["who"], res["who"]) and np.array_equal(c["size"], res["size"]) and np.allclose(c["z0"], np.log(res["pb"] + 1e-12) + res["zid"], atol=1e-6)
    print("identical to the reverse-lookup CV questions:", same)
print(f"questions {len(res['y'])} [{time.time()-t0:.0f}s]")
