#!/usr/bin/env python3
"""Build the HumanSL base `v3` (the base log-probabilities of every later submission, `ml_submit.py` BASE default).

Restored on 2026-11-24 from the session record of 2026-11-11 20:46 (UTC+8). The original ran from a scratch file
(`final_checks.py`, lost when /tmp was cleared); this is the same code without the diagnostics and without `v3k`
(the known-player lookup variant, never used later).

v3 = per question size (5/10/15/20 games) the average of an LDA and a logistic model (C=10) on 7 question features
(mean log-likelihood of the own and the opponent moves under the KataGo HumanSL profiles rank_11k / rank_1d / rank_6d,
plus the signed no-komi share), trained on 12 random game subsets per calibration player, averaged over 6 subset seeds.

Usage: python3 dense/v3_build.py <out prefix>      (writes <out prefix>_submission.csv and <out prefix>_probabilities.csv)
"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "4"); warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from dense_cv import Cohort, fit_predict, decode, SIZES
from dense_features import game_table, question_features
from dense_io import LEVELS

A = os.path.join(os.path.dirname(HERE), "artifacts"); OUT = sys.argv[1]
frames = []
for name, games in [("cohort20", f"{A}/20261104-cohort20/games.jsonl.gz")] + [(f"calib{i}", f"{A}/20261111-dense/calib_games/games_0{i}.jsonl.gz") for i in range(4)]:
    f, names = game_table(f"{A}/20261111-dense/{name}", games); f["grp"] = "cohort20" if name == "cohort20" else f["split"]; frames.append(f)
cal = pd.concat(frames, ignore_index=True); cohort = Cohort(cal, names, None)
tst, _ = game_table(f"{A}/20261111-dense/official", f"{A}/20261104-official-se-human/games.jsonl.gz")
base = [f"lp_{p}_{s}" for p in ("11k", "1d", "6d") for s in ("own", "opp")] + ["hd1_signed"]
groups = tst.groupby("player_id").indices; qids = np.array(sorted(groups)); tg = [np.asarray(groups[q]) for q in qids]; tx = question_features(tst, names, tg); sizes = np.array([len(g) for g in tg])

def predict(players, seed):
    rng = np.random.default_rng(seed); P = np.zeros((len(qids), 10))
    for n in SIZES:
        usable = np.array([p_ for p_ in players if len(cohort.rows[p_]) >= n])
        if len(usable) < 100: usable = np.array([p_ for p_ in cohort.players if len(cohort.rows[p_]) >= n])
        a, ya, _ = cohort.questions(usable, n, 12, rng); m = sizes == n
        P[m] = (fit_predict("lda", a[base].to_numpy(), ya, tx.loc[m, base].to_numpy()) + fit_predict("logit", a[base].to_numpy(), ya, tx.loc[m, base].to_numpy(), C=10.0)) / 2
    return P

P = np.mean([predict(cohort.players, s) for s in range(10, 16)], axis=0)
sample = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests", "sample_submission_rank.csv"))
res = pd.DataFrame({"question_id": qids, "pred_rank": [LEVELS[i] for i in decode(P)]}); sub = sample[["question_id"]].merge(res, on="question_id", how="left"); assert sub.pred_rank.notna().all() and len(sub) == 800
sub.to_csv(f"{OUT}_submission.csv", index=False)
pd.concat([pd.DataFrame({"question_id": qids, "num_games": sizes}), pd.DataFrame(P, columns=[f"p_{r}" for r in LEVELS])], axis=1).to_csv(f"{OUT}_probabilities.csv", index=False)
print(f"wrote {OUT}_submission.csv and {OUT}_probabilities.csv")
