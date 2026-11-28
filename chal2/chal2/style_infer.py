#!/usr/bin/env python3
"""Frozen style fallback: 100 support games/player and official query inference.

The selected method is an equal-weight, row-standardized fusion of directional
and D4-canonical integrated Dirichlet-multinomial scores. No parameters are fit
to official query outcomes, which are unavailable.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.feature_extraction import FeatureHasher

from style_baseline import (
    SIZES, dirichlet_scores, game_features, load_candidate_pool, parse_game,
    save_json, standardize_scores,
)


METHOD = "fixed_equal_orientation_fusion_dirichlet_multinomial"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize_margins(values: np.ndarray) -> dict:
    if not len(values):
        return {"count": 0}
    return {"count": int(len(values)), "min": float(values.min()),
            "q25": float(np.quantile(values, .25)), "median": float(np.median(values)),
            "q75": float(np.quantile(values, .75)), "max": float(values.max())}


def analyze_validation(validation_dir: Path):
    result = {"method": METHOD, "margin_definition": "fused top1 score minus fused top2 score",
              "warning": "Queries at four sizes are nested; confusion counts are correlated.",
              "pools": {}}
    for pool in ("public", "private"):
        directory = validation_dir / pool
        players = json.loads((directory / "players.json").read_text())
        queries = json.loads((directory / "queries.json").read_text())
        scores = np.load(directory / f"{METHOD}_scores.npy")
        order = np.argsort(-scores, axis=1, kind="stable")
        truth = np.array([q["true_index"] for q in queries])
        correct = order[:, 0] == truth
        ranks = np.argmax(order == truth[:, None], axis=1) + 1
        margins = scores[np.arange(len(scores)), order[:, 0]] - scores[np.arange(len(scores)), order[:, 1]]
        sizes = np.array([q["num_games"] for q in queries])
        errors = []
        confusion = Counter()
        for i in np.flatnonzero(~correct):
            item = {"true_player": queries[i]["true_player"], "predicted_player": players[order[i, 0]],
                    "num_games": int(sizes[i]), "true_rank": int(ranks[i]),
                    "top1_top2_margin": float(margins[i]),
                    "top5": [players[j] for j in order[i, :5]]}
            errors.append(item)
            confusion[(item["true_player"], item["predicted_player"])] += 1
        small = sizes == 5
        correct_median = float(np.median(margins[small & correct]))
        pool_result = {"errors": int((~correct).sum()),
                       "errors_by_num_games": {str(n): int(((sizes == n) & ~correct).sum()) for n in SIZES},
                       "five_game_correct_margins": summarize_margins(margins[small & correct]),
                       "five_game_wrong_margins": summarize_margins(margins[small & ~correct]),
                       "five_game_errors_at_or_above_correct_median_margin": int(
                           (small & ~correct & (margins >= correct_median)).sum()),
                       "top_confusions": [{"true_player": a, "predicted_player": b, "nested_query_count": n}
                                          for (a, b), n in confusion.most_common(20)],
                       "highest_margin_five_game_errors": sorted(
                           [e for e in errors if e["num_games"] == 5],
                           key=lambda e: -e["top1_top2_margin"])[:15]}
        result["pools"][pool] = pool_result
        with (directory / "validation_errors.csv").open("w", newline="") as handle:
            fields = ["true_player", "predicted_player", "num_games", "true_rank", "top1_top2_margin", "top5"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for error in errors:
                writer.writerow({**error, "top5": "|".join(error["top5"])})
    save_json(validation_dir / "error_analysis.json", result)
    return result


def load_queries(archive: Path, pool: str) -> list[dict]:
    with ZipFile(archive) as z:
        with io.TextIOWrapper(z.open(f"tests/player_identification_test_{pool}.csv"),
                              encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    if len(rows) != 400 or len({r["question_id"] for r in rows}) != 400:
        raise ValueError("Expected 400 unique questions per pool")
    prefix = "pub_" if pool == "public" else "priv_"
    for row in rows:
        n = int(row["num_games"])
        if n not in SIZES or not row["question_id"].startswith(prefix):
            raise ValueError("Bad official question metadata")
        for i in range(1, 21):
            if i <= n:
                if not row[f"sgf_{i}"] or row[f"color_{i}"] != "B":
                    raise ValueError("Missing game or non-black target")
            elif row[f"sgf_{i}"] or row[f"color_{i}"]:
                raise ValueError("Unexpected extra game fields")
    return rows


def infer_pool(archive: Path, pool: str, output_dir: Path, n_features: int):
    games = load_candidate_pool(archive, pool)
    players = sorted(games)
    queries = load_queries(archive, pool)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "players.json", players)
    save_json(output_dir / "queries.json", [{"question_id": q["question_id"], "num_games": int(q["num_games"])}
                                            for q in queries])
    hasher = FeatureHasher(n_features=n_features, input_type="dict", alternate_sign=False, dtype=np.float64)
    orientation_scores = []
    manifest = {}
    for orientation in ("directional", "canonical"):
        canonical = orientation == "canonical"
        references, aggregated_queries = [], []
        for p_index, player in enumerate(players):
            counts = Counter()
            for row in games[player]:
                counts.update(game_features(*parse_game(row["sgf_content"]), canonical))
            references.append(counts)
            if (p_index + 1) % 100 == 0:
                print(pool, orientation, "reference players", p_index + 1, flush=True)
        for row in queries:
            counts = Counter()
            for i in range(1, int(row["num_games"]) + 1):
                counts.update(game_features(*parse_game(row[f"sgf_{i}"]), canonical))
            aggregated_queries.append(counts)
        ref_matrix = hasher.transform(references).tocsr()
        query_matrix = hasher.transform(aggregated_queries).tocsr()
        _, scores, prior = dirichlet_scores(ref_matrix, query_matrix,
                                            prior_games=5.0, reference_games=100.0)
        np.save(output_dir / f"{orientation}_dirichlet_multinomial_scores.npy", scores)
        orientation_scores.append(standardize_scores(scores))
        manifest[orientation] = prior
    fused = (orientation_scores[0] + orientation_scores[1]) / 2
    np.save(output_dir / f"{METHOD}_scores.npy", fused)
    ranking = np.argsort(-fused, axis=1, kind="stable")
    predictions = []
    for i, row in enumerate(queries):
        predictions.append({"question_id": row["question_id"],
                            **{f"top_{k+1}": players[j] for k, j in enumerate(ranking[i, :5])}})
    return predictions, {"questions": len(queries), "players": len(players),
                          "reference_games_per_player": 100, "priors": manifest}, set(players)


def validate_submission(rows: list[dict], expected_ids: list[str], candidates: dict[str, set]):
    if len(rows) != 800 or [r["question_id"] for r in rows] != expected_ids or len(set(expected_ids)) != 800:
        raise ValueError("Submission must exactly match all 800 sample question IDs in order")
    for row in rows:
        pool = "public" if row["question_id"].startswith("pub_") else "private"
        choices = [row[f"top_{k}"] for k in range(1, 6)]
        if len(set(choices)) != 5 or not set(choices) <= candidates[pool]:
            raise ValueError(f"Invalid choices for {row['question_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("aicup2026_player_identification_tests_20261030.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("chal2/artifacts/style-official"))
    parser.add_argument("--validation-dir", type=Path, default=Path("chal2/artifacts/style-baseline"))
    parser.add_argument("--submission", type=Path, default=Path("chal2/submission_style.csv"))
    parser.add_argument("--n-features", type=int, default=131072)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    analysis = analyze_validation(args.validation_dir)
    print(json.dumps({p: {"errors": r["errors"], "five_game_high_margin_errors":
                          r["five_game_errors_at_or_above_correct_median_margin"]}
                      for p, r in analysis["pools"].items()}), flush=True)
    if args.analyze_only:
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    manifest = {"method": METHOD, "weights": {"directional": .5, "canonical": .5},
                "score_normalization": "per-question population z-score before equal fusion",
                "prior_games": 5.0, "n_hash_features": args.n_features,
                "archive_sha256": sha256(args.archive),
                "script_sha256": sha256(Path(__file__)),
                "feature_script_sha256": sha256(Path(__file__).with_name("style_baseline.py")),
                "selected_on": str(args.validation_dir / "results.json"),
                "selected_on_sha256": sha256(args.validation_dir / "results.json"),
                "official_query_labels_available": False,
                "official_queries_used_for_parameter_selection": False,
                "score_formula": "exp(-(rank-1)) for rank<=5, otherwise0",
                "pools": {}}
    predictions, candidates = {}, {}
    for pool in ("public", "private"):
        rows, info, candidates[pool] = infer_pool(args.archive, pool, args.output_dir / pool,
                                                 args.n_features)
        predictions.update({r["question_id"]: r for r in rows})
        manifest["pools"][pool] = info
        save_json(args.output_dir / "manifest.json", manifest)
    with ZipFile(args.archive) as z:
        with io.TextIOWrapper(z.open("tests/sample_submission_player.csv"), encoding="utf-8-sig", newline="") as handle:
            expected_ids = [r["question_id"] for r in csv.DictReader(handle)]
    rows = [predictions[qid] for qid in expected_ids]
    validate_submission(rows, expected_ids, candidates)
    args.submission.parent.mkdir(parents=True, exist_ok=True)
    with args.submission.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        writer.writeheader()
        writer.writerows(rows)
    # Validate the actual serialized artifact as well as the in-memory rows.
    with args.submission.open(newline="") as handle:
        validate_submission(list(csv.DictReader(handle)), expected_ids, candidates)
    manifest.update({"submission": str(args.submission), "submission_sha256": sha256(args.submission),
                     "submission_rows": len(rows), "format_validation": "passed",
                     "elapsed_seconds": time.monotonic() - start})
    save_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps({"completed": True, "submission": str(args.submission),
                      "rows": len(rows), "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
