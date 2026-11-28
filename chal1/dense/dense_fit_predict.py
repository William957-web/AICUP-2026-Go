#!/usr/bin/env python3
"""Fit the question-level model on scanned calibration players and predict the official test questions.

  python3 dense/dense_fit_predict.py \
      --calib cohort20=artifacts/20261104-cohort20/games.jsonl.gz \
      --test official=artifacts/20261104-official-se-human/games.jsonl.gz \
      --feature-set "both sides" --out artifacts/20261111-dense/submissions/v1

One multinomial logistic model per question size (5/10/15/20 games), trained on random game subsets of
the calibration players, expected-reward decoding. Also writes the class probabilities and a small report
(prediction counts, and how far the test questions' features sit from the calibration questions').
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dense_cv import SIZES, Cohort, decode, fit_predict, load_legacy, standard_feature_sets
from dense_features import game_table, question_features
from dense_io import LEVELS

HERE = Path(__file__).resolve().parent


def load_frames(scan_root: Path, jobs: list[str]) -> tuple[pd.DataFrame, list[str]]:
    frames, names = [], None
    for job in jobs:
        name, games = job.split("=", 1)
        frame, names = game_table(scan_root / name, games)
        frame["job"] = name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True), names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scan-root", type=Path, default=HERE.parent / "artifacts" / "20261111-dense")
    parser.add_argument("--calib", action="append", required=True, metavar="NAME=games.jsonl.gz")
    parser.add_argument("--test", required=True, metavar="NAME=games.jsonl.gz")
    parser.add_argument("--feature-set", default="both sides")
    parser.add_argument("--calib-legacy-human", action="append", default=[])
    parser.add_argument("--calib-legacy-se", action="append", default=[])
    parser.add_argument("--test-legacy-human")
    parser.add_argument("--test-legacy-se")
    parser.add_argument("--sample", type=Path, default=HERE.parent.parent / "tests" / "sample_submission_rank.csv")
    parser.add_argument("--augment", type=int, default=24)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--model", default="lda", help="lda, logit, or lda+logit (average of the two probability tables)")
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    calib_frame, names = load_frames(args.scan_root, args.calib)
    test_frame, _ = load_frames(args.scan_root, [args.test])
    legacy = None
    if args.calib_legacy_human or args.calib_legacy_se:
        parts = [load_legacy(h, s) for h, s in zip(args.calib_legacy_human or [None] * len(args.calib_legacy_se),
                                                   args.calib_legacy_se or [None] * len(args.calib_legacy_human))]
        legacy = pd.concat(parts, ignore_index=True)
    cohort = Cohort(calib_frame, names, legacy)
    test_legacy = load_legacy(args.test_legacy_human, args.test_legacy_se)
    if test_legacy is not None:
        test_frame = test_frame.merge(test_legacy, on="row_id", how="left")
    feature_sets = standard_feature_sets(names, cohort.legacy_columns)
    columns = feature_sets[args.feature_set]
    print(f"calibration: {len(cohort.frame)} games, {len(cohort.players)} players; test: {len(test_frame)} games; "
          f"feature set '{args.feature_set}' ({len(columns)} features)", flush=True)

    groups = test_frame.groupby("player_id").indices                      # player_id of a test game is its question id
    question_ids = np.array(sorted(groups))
    test_groups = [np.asarray(groups[q]) for q in question_ids]
    test_x = question_features(test_frame, names, test_groups)
    for column in cohort.legacy_columns:
        values = test_frame[column].to_numpy()
        test_x[column] = [values[g].mean() for g in test_groups]
    sizes = np.array([len(g) for g in test_groups])
    rng = np.random.default_rng(args.seed)
    probabilities = np.zeros((len(question_ids), 10))
    shift = {}
    for size in SIZES:
        train_x, train_y, _ = cohort.questions(cohort.players, size, args.augment, rng)
        mask = sizes == size
        kinds = args.model.split("+")
        probabilities[mask] = sum(fit_predict(kind, train_x[columns].to_numpy(), train_y, test_x.loc[mask, columns].to_numpy(), args.C)
                                  for kind in kinds) / len(kinds)
        # rank-balanced calibration mean/sd of each feature vs. the test questions of the same size
        weights = 1.0 / np.bincount(train_y, minlength=10)[train_y]
        mean = np.average(train_x[columns].to_numpy(), axis=0, weights=weights)
        sd = np.sqrt(np.average((train_x[columns].to_numpy() - mean) ** 2, axis=0, weights=weights))
        shift[size] = dict(zip(columns, np.round((test_x.loc[mask, columns].to_numpy().mean(axis=0) - mean) / sd, 3)))
        print(f"size {size}: trained on {len(train_y)} questions from {len(set(train_y))} ranks; test questions {int(mask.sum())}", flush=True)
    if not np.isin(sizes, SIZES).all():
        raise RuntimeError("Unexpected test question size")
    prediction = decode(probabilities)
    result = pd.DataFrame({"question_id": question_ids, "pred_rank": [LEVELS[i] for i in prediction]})
    sample = pd.read_csv(args.sample)
    if set(sample["question_id"]) != set(result["question_id"]):
        raise RuntimeError("Question ids differ from the sample submission")
    submission = sample[["question_id"]].merge(result, on="question_id", how="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(f"{args.out}_submission.csv", index=False)
    table = pd.DataFrame(probabilities, columns=[f"p_{rank}" for rank in LEVELS])
    table.insert(0, "question_id", question_ids)
    table.insert(1, "num_games", sizes)
    table.to_csv(f"{args.out}_probabilities.csv", index=False)
    counts = submission["pred_rank"].value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict()
    report = {"feature_set": args.feature_set, "features": columns, "calibration_players": int(len(cohort.players)),
              "prediction_counts": counts, "feature_shift_z_by_size": {str(k): v for k, v in shift.items()},
              "mean_max_probability": float(probabilities.max(axis=1).mean())}
    Path(f"{args.out}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("prediction counts:", counts)
    print("largest feature shifts (test mean vs rank-balanced calibration mean, in calibration SDs):")
    for size in SIZES:
        top = sorted(shift[size].items(), key=lambda item: -abs(item[1]))[:4]
        print(f"   size {size}: {top}")
    print(f"wrote {args.out}_submission.csv")


if __name__ == "__main__":
    main()
