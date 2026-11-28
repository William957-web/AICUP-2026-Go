#!/usr/bin/env python3
"""Fit and evaluate rank predictors on the 20-game player-grouped cohort.

The four nested 5/10/15/20-game questions from one player share evidence.
All model/decoder selection therefore uses StratifiedGroupKFold by player on
train questions. Only the frozen winner is scored on sealed players. The
optional B00 checkpoint comparison uses the same sealed question row IDs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rank_experiment import LEVELS, RANK_TO_ID, expected_reward_decode, official_score, softmax_numpy


SE_STATE = ("se_pre_mean", "se_pre_std", "se_pre_weighted", "se_mean_weight")
SE_ACTION = (
    *SE_STATE,
    "se_post_mean", "se_post_std", "se_delta_mean", "se_delta_std",
    "se_delta_early", "se_delta_late", "se_policy_logp_mean", "se_policy_logp_std",
)
COMMON = ("hd1_fraction", "color_black", "log_num_games")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_game_features(se_path: Path, human_path: Path) -> tuple[pd.DataFrame, list[str]]:
    se = pd.read_csv(se_path)
    human = pd.read_csv(human_path)
    required = ["row_id", "split", "rank", "player_id", "color", "hd"]
    for name, frame in (("SE", se), ("HumanSL", human)):
        if frame["row_id"].duplicated().any():
            raise ValueError(f"Duplicate {name} row IDs")
        if frame[required].isna().any().any():
            raise ValueError(f"Missing {name} game metadata")
    human_cols = [name for name in human if name.startswith("logp_rank_")]
    if len(human_cols) != 10:
        raise ValueError(f"Expected ten HumanSL profile columns, found {human_cols}")
    for column in SE_ACTION:
        if column not in se:
            raise ValueError(f"Missing SE feature {column}")
    merged = se.merge(human[[*required, *human_cols]], on="row_id", suffixes=("", "_human"), validate="one_to_one")
    if len(merged) != len(se) or len(merged) != len(human):
        raise ValueError(f"SE/HumanSL row set mismatch: {len(merged)}/{len(se)}/{len(human)}")
    for column in required[1:]:
        if not (merged[column].astype(str) == merged[f"{column}_human"].astype(str)).all():
            raise ValueError(f"SE/HumanSL {column} metadata mismatch")
    if merged[[*SE_ACTION, *human_cols]].isna().any().any():
        raise ValueError("Nonfinite/missing game feature")
    if not np.isfinite(merged[[*SE_ACTION, *human_cols]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite game feature")
    merged = merged.set_index("row_id")
    if not merged.index.is_unique:
        raise ValueError("Duplicate merged game row IDs")
    return merged, human_cols


def aggregate_questions(questions: pd.DataFrame, games: pd.DataFrame, raw_columns: list[str]) -> pd.DataFrame:
    rows = []
    for question in questions.itertuples(index=False):
        row_ids = [int(value) for value in json.loads(question.row_ids)]
        if len(row_ids) != int(question.num_games) or len(set(row_ids)) != len(row_ids):
            raise ValueError(f"Invalid game IDs in {question.question_id}")
        missing = set(row_ids) - set(games.index)
        if missing:
            raise ValueError(f"Missing game features in {question.question_id}: {sorted(missing)[:5]}")
        group = games.loc[row_ids]
        for column, value in (("split", question.split), ("rank", question.true_rank),
                              ("player_id", question.player_id), ("color", question.target_color)):
            if not (group[column].astype(str) == str(value)).all():
                raise ValueError(f"{question.question_id} {column} differs from feature metadata")
        values = group[raw_columns].to_numpy(dtype=np.float64)
        result = {
            "question_id": question.question_id,
            "split": question.split,
            "player_id": question.player_id,
            "true_rank": question.true_rank,
            "target_color": question.target_color,
            "num_games": int(question.num_games),
            "row_ids": question.row_ids,
            "hd1_fraction": float((group["hd"].to_numpy() == 1).mean()),
            "color_black": float(question.target_color == "B"),
            "log_num_games": math.log(int(question.num_games)),
        }
        result.update({f"mean_{column}": float(value) for column, value in zip(raw_columns, values.mean(axis=0))})
        result.update({f"std_{column}": float(value) for column, value in zip(raw_columns, values.std(axis=0))})
        rows.append(result)
    return pd.DataFrame(rows)


def feature_variants(human_columns: list[str]) -> dict[str, list[str]]:
    def expanded(columns: tuple[str, ...] | list[str]) -> list[str]:
        return [*COMMON, *[f"mean_{name}" for name in columns], *[f"std_{name}" for name in columns]]
    return {
        "se_state": expanded(SE_STATE),
        "se_action": expanded(SE_ACTION),
        "humansl": expanded(human_columns),
        "se_humansl": expanded([*SE_ACTION, *human_columns]),
    }


def make_model(name: str, seed: int):
    if name.startswith("logistic_C_"):
        c_value = float(name.removeprefix("logistic_C_"))
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=c_value))
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=100,
            min_samples_leaf=4,
            max_features=0.8,
            n_jobs=4,
            random_state=seed,
        )
    raise ValueError(name)


def ordered_probabilities(model, values: np.ndarray) -> np.ndarray:
    classes = list(model[-1].classes_) if hasattr(model, "steps") else list(model.classes_)
    probabilities = model.predict_proba(values)
    return probabilities[:, [classes.index(rank) for rank in LEVELS]]


def decode(probabilities: np.ndarray, decoder: str) -> np.ndarray:
    if decoder == "argmax":
        return probabilities.argmax(axis=1)
    if decoder == "reward":
        return expected_reward_decode(probabilities)
    raise ValueError(decoder)


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict:
    return {
        "questions": int(len(truth)),
        "official_score": official_score(truth, prediction),
        "exact_accuracy": float((truth == prediction).mean()),
        "mean_absolute_rank_error": float(np.abs(truth - prediction).mean()),
        "predicted_rank_counts": {
            LEVELS[index]: int((prediction == index).sum()) for index in range(len(LEVELS))
        },
    }


def predict_b00(questions: pd.DataFrame, logits_path: Path) -> np.ndarray:
    with np.load(logits_path) as payload:
        row_lookup = {int(row_id): index for index, row_id in enumerate(payload["row_ids"])}
        logits = payload["logits"]
    prediction = []
    for row in questions.itertuples(index=False):
        row_ids = [int(value) for value in json.loads(row.row_ids)]
        if any(row_id not in row_lookup for row_id in row_ids):
            raise ValueError(f"Missing B00 logits for {row.question_id}")
        question_logits = logits[[row_lookup[row_id] for row_id in row_ids]]
        probabilities = softmax_numpy(question_logits.mean(axis=0, keepdims=True), temperature=3.0)
        prediction.append(int(expected_reward_decode(probabilities)[0]))
    return np.asarray(prediction, dtype=np.int64)


def slices(predictions: pd.DataFrame) -> dict:
    output = {}
    for key in ("num_games", "true_rank", "target_color"):
        output[key] = {}
        for value, group in predictions.groupby(key, sort=True):
            truth = group["true_rank"].map(RANK_TO_ID).to_numpy(dtype=np.int64)
            predicted = group["pred_rank"].map(RANK_TO_ID).to_numpy(dtype=np.int64)
            output[key][str(value)] = metrics(truth, predicted)
    return output


def paired_bootstrap(frame: pd.DataFrame, seed: int, draws: int = 10000) -> dict:
    frame = frame.copy()
    frame["delta"] = frame["official_score"] - frame["b00_official_score"]
    by_player = frame.groupby("player_id")["delta"].mean()
    if frame.groupby("player_id").size().nunique() != 1:
        raise ValueError("Player bootstrap assumes the same number of questions per player")
    values = by_player.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    sample = rng.integers(0, len(values), size=(draws, len(values)))
    bootstrap = values[sample].mean(axis=1)
    return {
        "players": len(values),
        "questions": len(frame),
        "mean_delta": float(frame["delta"].mean()),
        "player_bootstrap_95_interval": [float(x) for x in np.quantile(bootstrap, [0.025, 0.975])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--se-features", type=Path, required=True)
    parser.add_argument("--human-features", type=Path, required=True)
    parser.add_argument("--b00-sealed-logits", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    questions = pd.read_csv(args.questions)
    if questions["question_id"].duplicated().any():
        raise ValueError("Duplicate question IDs")
    games, human_cols = load_game_features(args.se_features, args.human_features)
    raw_cols = [*SE_ACTION, *human_cols]
    question_features = aggregate_questions(questions, games, raw_cols)
    train = question_features.loc[question_features["split"] == "train"].reset_index(drop=True)
    sealed = question_features.loc[question_features["split"] == "sealed"].reset_index(drop=True)
    if not len(train) or not len(sealed):
        raise ValueError("Expected train and sealed questions")
    if set(train["player_id"]) & set(sealed["player_id"]):
        raise AssertionError("Train/sealed player leakage")
    if train.groupby("player_id")["true_rank"].nunique().max() != 1:
        raise AssertionError("Train player has conflicting rank labels")
    variants = feature_variants(human_cols)
    truth_train = train["true_rank"].map(RANK_TO_ID).to_numpy(dtype=np.int64)
    truth_sealed = sealed["true_rank"].map(RANK_TO_ID).to_numpy(dtype=np.int64)
    cv = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(cv.split(train, train["true_rank"], groups=train["player_id"]))
    if any(set(train.iloc[fit]["player_id"]) & set(train.iloc[tune]["player_id"]) for fit, tune in folds):
        raise AssertionError("Nested questions leaked across CV folds")
    model_names = ("logistic_C_0.1", "logistic_C_1.0", "extra_trees")
    trace = []
    selection = None
    selected_key = None
    for variant, columns in variants.items():
        values = train[columns].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite question features in {variant}")
        for model_name in model_names:
            oof = np.zeros((len(train), len(LEVELS)), dtype=np.float64)
            seen = np.zeros(len(train), dtype=np.int64)
            for fold_number, (fit_idx, tune_idx) in enumerate(folds):
                model = make_model(model_name, args.seed + fold_number)
                model.fit(values[fit_idx], train.iloc[fit_idx]["true_rank"].to_numpy())
                oof[tune_idx] = ordered_probabilities(model, values[tune_idx])
                seen[tune_idx] += 1
            if not np.all(seen == 1):
                raise AssertionError("OOF prediction coverage is incomplete")
            for decoder in ("argmax", "reward"):
                predicted = decode(oof, decoder)
                result = {
                    "variant": variant,
                    "model": model_name,
                    "decoder": decoder,
                    **metrics(truth_train, predicted),
                }
                trace.append(result)
                key = (result["official_score"], result["exact_accuracy"], -len(columns), -model_names.index(model_name))
                if selected_key is None or key > selected_key:
                    selected_key = key
                    selection = (variant, model_name, decoder, columns)
    assert selection is not None
    variant, model_name, decoder, columns = selection
    selected_model = make_model(model_name, args.seed)
    selected_model.fit(train[columns].to_numpy(dtype=np.float64), train["true_rank"].to_numpy())
    probabilities = ordered_probabilities(selected_model, sealed[columns].to_numpy(dtype=np.float64))
    pred_ids = decode(probabilities, decoder)
    sealed_metrics = metrics(truth_sealed, pred_ids)
    predictions = sealed[["question_id", "player_id", "true_rank", "target_color", "num_games", "row_ids"]].copy()
    predictions["pred_rank"] = np.asarray(LEVELS)[pred_ids]
    predictions["official_score"] = np.where(
        truth_sealed == pred_ids,
        1.0,
        np.where(np.abs(truth_sealed - pred_ids) == 1, math.exp(-1), 0.0),
    )
    for index, rank in enumerate(LEVELS):
        predictions[f"p_{rank}"] = probabilities[:, index]
    b00 = None
    paired = None
    if args.b00_sealed_logits:
        b00_ids = predict_b00(sealed, args.b00_sealed_logits)
        b00 = metrics(truth_sealed, b00_ids)
        predictions["b00_pred_rank"] = np.asarray(LEVELS)[b00_ids]
        predictions["b00_official_score"] = np.where(
            truth_sealed == b00_ids,
            1.0,
            np.where(np.abs(truth_sealed - b00_ids) == 1, math.exp(-1), 0.0),
        )
        paired = paired_bootstrap(predictions, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    question_features.to_csv(args.output_dir / "question_features.csv", index=False)
    predictions.to_csv(args.output_dir / "sealed_predictions.csv", index=False)
    joblib.dump(
        {
            "model": selected_model,
            "feature_columns": columns,
            "class_order": LEVELS,
            "variant": variant,
            "decoder": decoder,
        },
        args.output_dir / "calibrator.joblib",
    )
    result = {
        "experiment": "cohort20_grouped_cv_rank_calibration",
        "input_sha256": {
            "questions": sha256(args.questions),
            "se_features": sha256(args.se_features),
            "human_features": sha256(args.human_features),
            "b00_sealed_logits": sha256(args.b00_sealed_logits) if args.b00_sealed_logits else None,
        },
        "player_disjoint": True,
        "cv_folds_grouped_by_player": args.folds,
        "train_questions": len(train),
        "train_players": int(train["player_id"].nunique()),
        "sealed_questions": len(sealed),
        "sealed_players": int(sealed["player_id"].nunique()),
        "cv_trace": trace,
        "selected": {
            "variant": variant,
            "model": model_name,
            "decoder": decoder,
            "feature_columns": columns,
            "cv": next(item for item in trace if item["variant"] == variant and item["model"] == model_name and item["decoder"] == decoder),
        },
        "sealed": sealed_metrics,
        "b00_on_same_sealed": b00,
        "paired_vs_b00": paired,
        "sealed_slices": slices(predictions),
    }
    (args.output_dir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "selected": result["selected"],
        "sealed": sealed_metrics,
        "b00_on_same_sealed": b00,
        "paired_vs_b00": paired,
    }, indent=2))


if __name__ == "__main__":
    main()
