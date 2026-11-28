#!/usr/bin/env python3
"""Prepare and predict the official rank tests with the frozen cohort20 model.

The preparation creates synthetic game row IDs solely for joining automatic
HumanSL and SE-infinity features. No test labels or manual predictions enter
this pipeline. The classifier and decoder come from train-player grouped CV.

For Colab, upload games.jsonl.gz and prepare_manifest.json to /content under
the names documented in remote_preflight(), then run this file with
OFFICIAL_SE_HUMAN_REMOTE_PREFLIGHT=1 via ``colab exec -f``.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


LEVELS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
HD_RE = re.compile(r"HD\[(\d+)\]")


FIRST_TEST_ROW_ID = 2_000_000  # Above the official 1,000,000 training row IDs.
QUESTION_SIZES = (5, 10, 15, 20)
REMOTE_ROOT = Path(os.environ.get("OFFICIAL_SE_HUMAN_REMOTE_ROOT", "/content"))
REMOTE_GZIP = REMOTE_ROOT / "official-se-human-games.jsonl.gz"
REMOTE_MANIFEST = REMOTE_ROOT / "official-se-human-prepare-manifest.json"
REMOTE_UNPACKED = REMOTE_ROOT / "official-se-human-games.jsonl"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_tests(tests_dir: Path, moves_per_game: int) -> tuple[list[dict], list[dict], dict[str, str]]:
    from humansl_pilot import parse_game

    if not 1 <= moves_per_game <= 80:
        raise ValueError("moves_per_game must be between 1 and 80")
    games: list[dict] = []
    questions: list[dict] = []
    input_hashes: dict[str, str] = {}
    seen_ids: set[str] = set()
    for split, prefix in (("public", "pub_q_"), ("private", "priv_q_")):
        path = tests_dir / f"rank_prediction_test_{split}.csv"
        input_hashes[path.name] = sha256(path)
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            expected_columns = ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)] + [f"color_{i}" for i in range(1, 21)]
            if reader.fieldnames != expected_columns:
                raise ValueError(f"Unexpected columns in {path}: {reader.fieldnames}")
            for number, row in enumerate(reader, start=1):
                question_id = row["question_id"]
                if question_id != f"{prefix}{number:04d}" or question_id in seen_ids:
                    raise ValueError(f"Unexpected or repeated question ID: {question_id}")
                seen_ids.add(question_id)
                num_games = int(row["num_games"])
                if num_games not in QUESTION_SIZES:
                    raise ValueError(f"Unexpected num_games in {question_id}: {num_games}")
                row_ids: list[int] = []
                colours: set[str] = set()
                for index in range(1, 21):
                    sgf = row[f"sgf_{index}"]
                    colour = row[f"color_{index}"].strip().upper()
                    if index > num_games:
                        if sgf.strip() or colour:
                            raise ValueError(f"Unexpected extra game in {question_id}/{index}")
                        continue
                    if not sgf or colour not in ("B", "W"):
                        raise ValueError(f"Missing SGF/color in {question_id}/{index}")
                    colours.add(colour)
                    hd_match = HD_RE.search(sgf)
                    if hd_match is None:
                        raise ValueError(f"Missing HD in {question_id}/{index}")
                    hd = int(hd_match.group(1))
                    if hd not in (0, 1):
                        raise ValueError(f"Unsupported handicap HD[{hd}] in {question_id}/{index}")
                    moves, turns = parse_game(sgf, colour, moves_per_game=moves_per_game)
                    row_id = FIRST_TEST_ROW_ID + len(games)
                    row_ids.append(row_id)
                    games.append({
                        "row_id": row_id,
                        "split": split,
                        "rank": "UNKNOWN",
                        "player_id": question_id,
                        "color": colour,
                        "hd": hd,
                        "moves": moves,
                        "turns": turns,
                    })
                if len(colours) != 1 or len(row_ids) != num_games:
                    raise ValueError(f"Test games have inconsistent target color/count in {question_id}")
                questions.append({
                    "question_id": question_id,
                    "split": split,
                    "player_id": question_id,
                    "target_color": next(iter(colours)),
                    "num_games": num_games,
                    "row_ids": json.dumps(row_ids),
                })
        if number != 400:
            raise ValueError(f"Expected 400 {split} questions, got {number}")
    if len(questions) != 800 or len(games) != 10_000:
        raise ValueError(f"Expected 800 questions/10,000 games, got {len(questions)}/{len(games)}")
    return games, questions, input_hashes


def prepare(args: argparse.Namespace) -> None:
    games, questions, input_hashes = load_tests(args.tests_dir, args.moves_per_game)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    compressed_path = args.output_dir / "games.jsonl.gz"
    uncompressed_digest = hashlib.sha256()
    with compressed_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as compressed:
            for game in games:
                line = (json.dumps(game, separators=(",", ":")) + "\n").encode("utf-8")
                uncompressed_digest.update(line)
                compressed.write(line)
    if compressed_path.stat().st_size >= 16 * 1024 * 1024:
        raise RuntimeError("Prepared gzip exceeds one Colab CLI upload")
    questions_path = args.output_dir / "questions.csv"
    pd.DataFrame(questions).to_csv(questions_path, index=False)
    manifest = {
        "status": "prepared",
        "source_test_sha256": input_hashes,
        "questions": len(questions),
        "games": len(games),
        "target_turns": sum(len(game["turns"]) for game in games),
        "moves_per_game": args.moves_per_game,
        "synthetic_row_id_start": FIRST_TEST_ROW_ID,
        "synthetic_row_id_end": FIRST_TEST_ROW_ID + len(games) - 1,
        "questions_sha256": sha256(questions_path),
        "gzip_sha256": sha256(compressed_path),
        "gzip_bytes": compressed_path.stat().st_size,
        "unpacked_sha256": uncompressed_digest.hexdigest(),
        "by_split": dict(Counter(game["split"] for game in games)),
        "by_hd": dict(Counter(str(game["hd"]) for game in games)),
        "by_question_size": dict(Counter(str(row["num_games"]) for row in questions)),
    }
    (args.output_dir / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def remote_preflight() -> None:
    """Run with a fresh Colab session before the existing remote extractors."""
    if not REMOTE_GZIP.exists() or not REMOTE_MANIFEST.exists():
        raise FileNotFoundError("Upload test gzip and prepare manifest to /content first")
    manifest = json.loads(REMOTE_MANIFEST.read_text())
    moves_per_game = int(manifest.get("moves_per_game", 0))
    if (manifest.get("games") != 10_000 or manifest.get("questions") != 800
            or not 1 <= moves_per_game <= 80
            or manifest.get("target_turns") != 10_000 * moves_per_game):
        raise ValueError("Remote manifest does not describe official 800-question tests")
    if sha256(REMOTE_GZIP) != manifest["gzip_sha256"] or REMOTE_GZIP.stat().st_size != manifest["gzip_bytes"]:
        raise ValueError("Remote test gzip failed SHA/byte-count validation")
    temporary = REMOTE_UNPACKED.with_suffix(".jsonl.partial")
    count = 0
    turns = 0
    splits = Counter()
    with gzip.open(REMOTE_GZIP, "rt", encoding="utf-8") as source, temporary.open("w", encoding="utf-8") as output:
        for line in source:
            game = json.loads(line)
            if int(game["row_id"]) != FIRST_TEST_ROW_ID + count:
                raise ValueError("Noncontiguous synthetic test row IDs")
            if game["split"] not in ("public", "private") or game["rank"] != "UNKNOWN":
                raise ValueError("Unexpected remote test metadata")
            if game["color"] not in ("B", "W") or int(game["hd"]) not in (0, 1):
                raise ValueError("Unsupported remote test color/HD")
            if len(game["turns"]) != moves_per_game or any(game["moves"][t][0] != game["color"] for t in game["turns"]):
                raise ValueError("Remote test target moves malformed")
            turns += len(game["turns"])
            splits[game["split"]] += 1
            count += 1
            output.write(line)
    if count != 10_000 or turns != 10_000 * moves_per_game or splits != Counter({"public": 5000, "private": 5000}):
        raise ValueError(f"Remote test input incomplete: {count} games, {turns} turns, {splits}")
    os.replace(temporary, REMOTE_UNPACKED)
    unpacked_sha256 = sha256(REMOTE_UNPACKED)
    if unpacked_sha256 != manifest["unpacked_sha256"]:
        raise ValueError(f"Unpacked test input SHA-256 mismatch: {unpacked_sha256}")
    for alias in (REMOTE_ROOT / "humansl-pilot-games.jsonl", REMOTE_ROOT / "se-infty-games.jsonl"):
        if alias.exists() or alias.is_symlink():
            raise FileExistsError(f"Refusing to replace existing remote input: {alias}")
        alias.symlink_to(REMOTE_UNPACKED)
    preflight = {"status": "complete", "games": count, "target_turns": turns,
                 "moves_per_game": moves_per_game,
                 "gzip_sha256": manifest["gzip_sha256"], "unpacked_sha256": unpacked_sha256}
    (REMOTE_ROOT / "official-se-human-preflight.json").write_text(json.dumps(preflight, indent=2) + "\n")
    print(json.dumps(preflight, indent=2))


def aggregate_unlabeled_questions(questions: pd.DataFrame, games: pd.DataFrame, raw_columns: list[str]) -> pd.DataFrame:
    """Match cohort20_fit.aggregate_questions while never reading true_rank."""
    rows: list[dict] = []
    if questions["question_id"].duplicated().any():
        raise ValueError("Repeated question ID")
    for question in questions.itertuples(index=False):
        row_ids = [int(item) for item in json.loads(question.row_ids)]
        if len(row_ids) != int(question.num_games) or len(set(row_ids)) != len(row_ids):
            raise ValueError(f"Invalid row IDs in {question.question_id}")
        if any(row_id not in games.index for row_id in row_ids):
            raise ValueError(f"Missing game features in {question.question_id}")
        group = games.loc[row_ids]
        for column, expected in (("split", question.split), ("player_id", question.player_id), ("color", question.target_color)):
            if not (group[column].astype(str) == str(expected)).all():
                raise ValueError(f"Feature metadata mismatch: {question.question_id}/{column}")
        values = group[raw_columns].to_numpy(dtype=np.float64)
        result = {
            "question_id": question.question_id,
            "num_games": int(question.num_games),
            "target_color": question.target_color,
            "hd1_fraction": float((group["hd"].to_numpy() == 1).mean()),
            "color_black": float(question.target_color == "B"),
            "log_num_games": math.log(int(question.num_games)),
        }
        result.update({f"mean_{column}": float(value) for column, value in zip(raw_columns, values.mean(axis=0))})
        result.update({f"std_{column}": float(value) for column, value in zip(raw_columns, values.std(axis=0))})
        rows.append(result)
    return pd.DataFrame(rows)


def infer(questions: pd.DataFrame, se_path: Path, human_path: Path, calibrator_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    import joblib
    from cohort20_fit import SE_ACTION, decode, feature_variants, load_game_features, ordered_probabilities

    games, human_cols = load_game_features(se_path, human_path)
    raw_columns = [*SE_ACTION, *human_cols]
    aggregated = aggregate_unlabeled_questions(questions, games, raw_columns)
    package = joblib.load(calibrator_path)
    variant = package.get("variant")
    decoder = package.get("decoder")
    if (variant not in feature_variants(human_cols) or decoder not in ("argmax", "reward")
            or tuple(package.get("class_order", ())) != tuple(LEVELS)):
        raise ValueError("Unexpected or unapproved cohort20 calibrator")
    columns = package["feature_columns"]
    if columns != feature_variants(human_cols)[variant]:
        raise ValueError("Calibrator columns differ from its declared variant")
    missing = set(columns) - set(aggregated.columns)
    if missing:
        raise ValueError(f"Calibrator features missing: {sorted(missing)}")
    probabilities = ordered_probabilities(package["model"], aggregated[columns].to_numpy(dtype=np.float64))
    predicted = decode(probabilities, package["decoder"])
    details = questions[["question_id", "split", "num_games", "target_color"]].copy().reset_index(drop=True)
    details["pred_rank"] = np.asarray(LEVELS)[predicted]
    for index, label in enumerate(LEVELS):
        details[f"p_{label}"] = probabilities[:, index]
    submission = details[["question_id", "pred_rank"]].copy()
    return submission, details


def predict(args: argparse.Namespace) -> None:
    import joblib

    manifest = json.loads(args.prepare_manifest.read_text())
    if (manifest["questions"] != 800 or manifest["games"] != 10_000
            or manifest["target_turns"] != 10_000 * int(manifest["moves_per_game"])
            or sha256(args.questions) != manifest["questions_sha256"]):
        raise ValueError("Prepared test question manifest mismatch")
    tests = [args.tests_dir / f"rank_prediction_test_{split}.csv" for split in ("public", "private")]
    for path in tests:
        if sha256(path) != manifest["source_test_sha256"][path.name]:
            raise ValueError(f"Test file has changed since prepare: {path}")
    questions = pd.read_csv(args.questions)
    if len(questions) != 800 or questions["question_id"].duplicated().any():
        raise ValueError("Prepared official question IDs invalid")
    se_summary = json.loads(args.se_remote_summary.read_text())
    human_summary = json.loads(args.human_remote_summary.read_text())
    if (se_summary.get("status") != "complete" or se_summary.get("games") != 10_000
            or se_summary.get("target_turns") != manifest["target_turns"]
            or se_summary.get("games_sha256") != manifest["unpacked_sha256"]
            or se_summary.get("features_sha256") != sha256(args.se_features)):
        raise ValueError("SE-infinity features do not match the prepared official tests")
    if (human_summary.get("status") != "complete"
            or human_summary.get("requested_games") != 10_000
            or human_summary.get("complete_games") != 10_000
            or human_summary.get("expected_responses") != manifest["target_turns"] * 10
            or human_summary.get("received_responses") != manifest["target_turns"] * 10
            or human_summary.get("errors") or human_summary.get("writer_error")):
        raise ValueError("HumanSL extraction is incomplete or has errors")
    submission, details = infer(questions, args.se_features, args.human_features, args.calibrator)
    expected_ids = set(pd.concat([pd.read_csv(path, usecols=["question_id"]) for path in tests])["question_id"])
    if set(submission["question_id"]) != expected_ids or len(submission) != len(expected_ids):
        raise AssertionError("Submission question IDs differ from official test files")
    if any(label not in LEVELS for label in submission["pred_rank"]):
        raise AssertionError("Invalid rank label in submission")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = args.output_dir / "submission_rank_se_human.csv"
    details_path = args.output_dir / "official_question_probabilities.csv"
    submission.to_csv(submission_path, index=False)
    details.to_csv(details_path, index=False)
    calibrator_package = joblib.load(args.calibrator)
    record = {
        "status": "complete",
        "questions": len(submission),
        "model_variant": calibrator_package["variant"],
        "decoder": calibrator_package["decoder"],
        "source_sha256": {
            "prepare_manifest": sha256(args.prepare_manifest),
            "questions": sha256(args.questions),
            "se_features": sha256(args.se_features),
            "human_features": sha256(args.human_features),
            "se_remote_summary": sha256(args.se_remote_summary),
            "human_remote_summary": sha256(args.human_remote_summary),
            "calibrator": sha256(args.calibrator),
            "submission": sha256(submission_path),
        },
        "prediction_counts": submission["pred_rank"].value_counts().to_dict(),
    }
    (args.output_dir / "inference_manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


def regression(args: argparse.Namespace) -> None:
    questions = pd.read_csv(args.questions)
    questions = questions.loc[questions["split"] == "sealed"].reset_index(drop=True)
    if len(questions) != 400:
        raise AssertionError(f"Regression needs 400 sealed questions, found {len(questions)}")
    predicted, details = infer(questions, args.se_features, args.human_features, args.calibrator)
    expected = pd.read_csv(args.expected_predictions)
    merged = details.merge(expected, on="question_id", suffixes=("_new", "_expected"), validate="one_to_one")
    if len(merged) != 400 or not (merged["pred_rank_new"] == merged["pred_rank_expected"]).all():
        raise AssertionError("Masked-label inference changed sealed rank predictions")
    largest_difference = 0.0
    for label in LEVELS:
        difference = abs(merged[f"p_{label}_new"] - merged[f"p_{label}_expected"])
        largest_difference = max(largest_difference, float(difference.max()))
    if largest_difference > 1e-12:
        raise AssertionError(f"Prediction probabilities changed, max abs diff {largest_difference}")
    print(json.dumps({"status": "PASS", "questions": len(merged), "max_probability_difference": largest_difference}, indent=2))


def main() -> None:
    if os.environ.get("OFFICIAL_SE_HUMAN_REMOTE_PREFLIGHT") == "1":
        remote_preflight()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    current = commands.add_parser("prepare")
    current.add_argument("--tests-dir", type=Path, required=True)
    current.add_argument("--output-dir", type=Path, required=True)
    current.add_argument("--moves-per-game", type=int, default=8)
    current.set_defaults(func=prepare)
    current = commands.add_parser("predict")
    current.add_argument("--tests-dir", type=Path, required=True)
    current.add_argument("--prepare-manifest", type=Path, required=True)
    current.add_argument("--questions", type=Path, required=True)
    current.add_argument("--se-features", type=Path, required=True)
    current.add_argument("--human-features", type=Path, required=True)
    current.add_argument("--calibrator", type=Path, required=True)
    current.add_argument("--se-remote-summary", type=Path, required=True)
    current.add_argument("--human-remote-summary", type=Path, required=True)
    current.add_argument("--output-dir", type=Path, required=True)
    current.set_defaults(func=predict)
    current = commands.add_parser("regression")
    current.add_argument("--questions", type=Path, required=True)
    current.add_argument("--se-features", type=Path, required=True)
    current.add_argument("--human-features", type=Path, required=True)
    current.add_argument("--calibrator", type=Path, required=True)
    current.add_argument("--expected-predictions", type=Path, required=True)
    current.set_defaults(func=regression)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
