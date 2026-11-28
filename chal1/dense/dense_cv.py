#!/usr/bin/env python3
"""Player-disjoint cross-validation of question-level models built on the dense both-sides scan.

  python3 dense/dense_cv.py --scan artifacts/20261111-dense/cohort20 \
      --games artifacts/20261104-cohort20/games.jsonl.gz \
      --legacy-human artifacts/20261104-cohort20/humansl_features.csv \
      --legacy-se artifacts/20261104-cohort20/se_features.csv

Every number is the official metric (exact 1, adjacent e^-1) with expected-reward decoding, averaged over
repeated 5-fold splits of PLAYERS. Training questions are random game subsets of training-fold players.
"""

from __future__ import annotations

import argparse
import os
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dense_features import game_table, question_features
from dense_io import LEVELS, RANK_TO_ID

E = np.exp(-1)
REWARD = np.array([[1.0 if a == b else E if abs(a - b) == 1 else 0.0 for b in range(10)] for a in range(10)])
SIZES = (5, 10, 15, 20)


def decode(probabilities: np.ndarray) -> np.ndarray:
    return (probabilities @ REWARD).argmax(axis=1)


def score(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    return REWARD[truth, prediction]


def proba10(model, features: np.ndarray) -> np.ndarray:
    """Class probabilities laid out over all ten ranks (a fold may lack a rank)."""
    out = np.zeros((len(features), 10))
    out[:, model.classes_.astype(int)] = model.predict_proba(features)
    return out


def fit_predict(kind: str, train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, C: float = 1.0) -> np.ndarray:
    """Train one question-level model and return ten-rank probabilities for the test questions.

    logit  multinomial logistic regression on standardised features
    lda    linear discriminant analysis with shrinkage (class means + one shared covariance)
    ridge  ordinal view: ridge regression of the rank index (with squared terms), Gaussian spread from
           held-out residuals, probabilities = normal density at each rank
    """
    scaler = StandardScaler().fit(train_x)
    a, b = scaler.transform(train_x), scaler.transform(test_x)
    if kind == "logit":
        return proba10(LogisticRegression(C=C, max_iter=4000).fit(a, train_y), b)
    if kind == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return proba10(LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(a, train_y), b)
    if kind == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import cross_val_predict
        a2, b2 = np.hstack([a, a ** 2]), np.hstack([b, b ** 2])
        model = RidgeCV(alphas=np.logspace(-2, 3, 12))
        residual = train_y - cross_val_predict(model, a2, train_y, cv=5)
        sigma = max(float(residual.std()), 0.3)
        estimate = model.fit(a2, train_y).predict(b2)
        density = np.exp(-0.5 * ((np.arange(10)[None, :] - estimate[:, None]) / sigma) ** 2)
        return density / density.sum(axis=1, keepdims=True)
    raise ValueError(kind)


class Cohort:
    def __init__(self, frame: pd.DataFrame, names: list[str], legacy: pd.DataFrame | None = None):
        self.frame, self.names = frame.reset_index(drop=True), names
        self.frame["y"] = self.frame["rank"].map(RANK_TO_ID)
        self.legacy_columns = []
        if legacy is not None:
            self.frame = self.frame.merge(legacy, on="row_id", how="left")
            self.legacy_columns = [column for column in legacy.columns if column != "row_id"]
        groups = self.frame.groupby("player_id").indices
        self.players = np.array(sorted(groups))
        self.rows = {player: np.asarray(groups[player]) for player in self.players}
        self.rank = np.array([int(self.frame["y"].iloc[self.rows[player][0]]) for player in self.players])

    def questions(self, players: np.ndarray, size: int, repeats: int, rng: np.random.Generator, phases: bool = False):
        groups, labels, owners = [], [], []
        for player in players:
            rows = self.rows[player]
            if len(rows) < size:
                continue
            for _ in range(repeats if len(rows) > size else 1):
                groups.append(np.sort(rng.choice(rows, size, replace=False)))
                labels.append(int(self.frame["y"].iloc[rows[0]]))
                owners.append(player)
        table = question_features(self.frame, self.names, groups, phases=phases)
        for column in self.legacy_columns:
            values = self.frame[column].to_numpy()
            table[column] = [values[g].mean() for g in groups]
        return table, np.array(labels), np.array(owners)


def run_cv(cohort: Cohort, feature_sets: dict[str, list[str]], repeats: int = 4, augment: int = 6, C: float = 1.0,
           phases: bool = False, sizes=SIZES, seed: int = 0, kind: str = "logit") -> pd.DataFrame:
    results = {name: {size: [] for size in sizes} for name in feature_sets}
    exact = {name: {size: [] for size in sizes} for name in feature_sets}
    for repeat in range(repeats):
        rng = np.random.default_rng(seed + repeat)
        folds = StratifiedKFold(5, shuffle=True, random_state=seed + repeat)
        fold_scores = {name: {size: [] for size in sizes} for name in feature_sets}
        fold_exact = {name: {size: [] for size in sizes} for name in feature_sets}
        for train, test in folds.split(cohort.players, cohort.rank):
            for size in sizes:
                train_x, train_y, _ = cohort.questions(cohort.players[train], size, augment, rng, phases)
                test_x, test_y, _ = cohort.questions(cohort.players[test], size, 2, rng, phases)
                for name, columns in feature_sets.items():
                    prediction = decode(fit_predict(kind, train_x[columns].to_numpy(), train_y, test_x[columns].to_numpy(), C))
                    fold_scores[name][size].append(score(test_y, prediction))
                    fold_exact[name][size].append(prediction == test_y)
        for name in feature_sets:
            for size in sizes:
                results[name][size].append(np.concatenate(fold_scores[name][size]).mean())
                exact[name][size].append(np.concatenate(fold_exact[name][size]).mean())
    rows = []
    for name in feature_sets:
        row = {"features": name, "n_feat": len(feature_sets[name])}
        for size in sizes:
            row[f"N={size}"] = np.mean(results[name][size])
        row["mean"] = np.mean([row[f"N={size}"] for size in sizes])
        row["sd"] = np.std([np.mean([results[name][size][r] for size in sizes]) for r in range(repeats)])
        row["exact"] = np.mean([np.mean(exact[name][size]) for size in sizes])
        rows.append(row)
    return pd.DataFrame(rows)


def standard_feature_sets(names: list[str], legacy_columns: list[str]) -> dict[str, list[str]]:
    lp = [name for name in names if name.startswith("lp_")]
    own, opp = [f"{name}_own" for name in lp], [f"{name}_opp" for name in lp]
    swing = ["gain", "loss", "loss2", "loss5", "loss10", "wrgain", "wrloss"]
    extra = [name for name in names if name.startswith(("top1_", "lrank_", "ent_"))]
    sets = {
        "own moves, all": own,
        "opp moves, all (+hd1 sign)": opp + ["hd1_signed"],
        "both sides": own + opp + ["hd1_signed"],
        "both sides, no hd": own + opp,                    # 2026-11-19: without the signed no-komi share (free in the fused CV, see identity/base_hd_cv.py)
        "both + policy extras": own + opp + ["hd1_signed"] + [f"{name}_{side}" for name in extra for side in ("own", "opp")],
        "both + score swings": own + opp + ["hd1_signed"] + [f"{name}_{side}" for name in swing for side in ("own", "opp")],
        "both + extras + swings": own + opp + ["hd1_signed"] + [f"{name}_{side}" for name in extra + swing for side in ("own", "opp")],
    }
    old_human = [column for column in legacy_columns if column.startswith("logp_rank_")]
    old_se = [column for column in legacy_columns if column.startswith("se_")]
    if old_human:
        sets["old: own 8 moves, 10 profiles"] = old_human
    if old_se:
        sets["old: SE 8 positions"] = old_se
        if old_human:
            sets["old: SE + own 8 moves"] = old_se + old_human
        sets["both sides + SE"] = own + opp + ["hd1_signed"] + old_se
        sets["both + extras + swings + SE"] = sets["both + extras + swings"] + old_se
    return sets


def load_legacy(human: str | None, se: str | None) -> pd.DataFrame | None:
    legacy = None
    if human:
        table = pd.read_csv(human)
        legacy = table[["row_id"] + [column for column in table.columns if column.startswith("logp_rank_")]]
    if se:
        table = pd.read_csv(se)
        keep = table[["row_id", "se_pre_mean", "se_post_mean", "se_delta_mean", "se_policy_logp_mean", "se_pre_std", "se_policy_logp_std"]]
        legacy = keep if legacy is None else legacy.merge(keep, on="row_id")
    return legacy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan", required=True)
    parser.add_argument("--games", required=True)
    parser.add_argument("--legacy-human")
    parser.add_argument("--legacy-se")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--models", default="logit", help="comma list of logit,lda,ridge")
    parser.add_argument("--only", help="comma list of feature-set names to run (default: all)")
    args = parser.parse_args()
    frame, names = game_table(args.scan, args.games)
    cohort = Cohort(frame, names, load_legacy(args.legacy_human, args.legacy_se))
    print(f"games {len(cohort.frame)}  players {len(cohort.players)}  per-move features {len(names)}", flush=True)
    feature_sets = standard_feature_sets(names, cohort.legacy_columns)
    if args.only:
        feature_sets = {name: feature_sets[name] for name in args.only.split(",")}
    pd.set_option("display.width", 220)
    for kind in args.models.split(","):
        table = run_cv(cohort, feature_sets, repeats=args.repeats, C=args.C, kind=kind)
        print(f"\n== model: {kind} ==")
        print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
