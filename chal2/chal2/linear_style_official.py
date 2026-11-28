#!/usr/bin/env python3
"""Refit the selected C=1 player classifiers on 100 candidate games/player.

Pools are independent. Official query games have no labels and supply only
the features to score. This script reports no official accuracy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from style_baseline import game_features, parse_game
from linear_style import save_json


def run_pool(args, pool: str) -> None:
    cache = args.linear_dir / pool / "directional"
    output = args.output_dir / pool
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((cache / "metadata.json").read_text())
    if metadata["identity"]["pool"] != pool or metadata["identity"]["canonical"]:
        raise ValueError("Wrong pool or feature variant in cache")
    archive_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if archive_sha != metadata["identity"]["archive_sha256"]:
        raise ValueError("Official archive differs from feature source")
    players = metadata["players"]
    training_counts = sparse.vstack([
        sparse.load_npz(cache / "support_counts.npz"),
        sparse.load_npz(cache / "heldout_counts.npz"),
    ], format="csr")
    labels = np.array(metadata["support_y"] + metadata["heldout_y"], dtype=np.int32)
    if not np.array_equal(np.bincount(labels), np.full(len(players), 100)):
        raise ValueError("Expected exactly 100 candidate games/player")
    prefix = "pub_" if pool == "public" else "priv_"
    queries, features = [], []
    with ZipFile(args.archive) as archive:
        name = f"tests/player_identification_test_{pool}.csv"
        with io.TextIOWrapper(archive.open(name), encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if not row["question_id"].startswith(prefix):
                    raise ValueError("Question belongs to the wrong pool")
                start = len(features)
                for i in range(1, int(row["num_games"]) + 1):
                    if row[f"color_{i}"] != "B":
                        raise ValueError("Expected black-target query")
                    features.append(game_features(*parse_game(row[f"sgf_{i}"]), False))
                queries.append({"question_id": row["question_id"],
                                "num_games": int(row["num_games"]),
                                "start": start, "end": len(features)})
    hasher = FeatureHasher(n_features=metadata["identity"]["n_features"],
                           alternate_sign=False, dtype=np.float32)
    query_counts = hasher.transform(features).tocsr()
    del features
    started = time.monotonic()
    transformer = TfidfTransformer(sublinear_tf=True, norm="l2")
    x = transformer.fit_transform(training_counts)
    q = transformer.transform(query_counts)
    model = OneVsRestClassifier(
        LinearSVC(C=1.0, dual=True, tol=1e-3, max_iter=2000, random_state=20261104),
        n_jobs=args.jobs,
    )
    print(f"{pool}: fitting selected C1 on {len(labels)} candidate games", flush=True)
    model.fit(x, labels)
    if not np.array_equal(model.classes_, np.arange(len(players))):
        raise ValueError("Classifier classes differ from players")
    game_scores = model.decision_function(q)
    scores = np.stack([game_scores[item["start"]:item["end"]].sum(axis=0) for item in queries])
    np.save(output / "linear_svc_C1_scores.npy", scores.astype(np.float32))
    np.save(output / "linear_svc_C1_game_scores.npy", game_scores.astype(np.float32))
    save_json(output / "players.json", players)
    save_json(output / "queries.json", queries)
    joblib.dump(transformer, output / "tfidf.joblib", compress=3)
    joblib.dump(model, output / "linear_svc_C1.joblib", compress=3)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        for query, ranking in zip(queries, order):
            writer.writerow([query["question_id"], *(players[i] for i in ranking)])
    summary = {
        "pool": pool, "archive_sha256": archive_sha, "candidate_games": len(labels),
        "candidate_players": len(players), "official_questions": len(queries),
        "official_query_games": len(game_scores), "official_accuracy_known": False,
        "classifier": "one-vs-rest LinearSVC", "C": 1.0,
        "query_aggregation": "sum of per-game decision margins",
        "validation_results_sha256": hashlib.sha256((cache / "results.json").read_bytes()).hexdigest(),
        "max_solver_iterations": int(max(m.n_iter_ for m in model.estimators_)),
        "classes_hitting_iteration_limit": sum(m.n_iter_ >= 2000 for m in model.estimators_),
        "elapsed_seconds": time.monotonic() - started,
    }
    save_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("aicup2026_player_identification_tests_20261030.zip"))
    parser.add_argument("--linear-dir", type=Path, default=Path("chal2/artifacts/linear-style"))
    parser.add_argument("--output-dir", type=Path, default=Path("chal2/artifacts/linear-official"))
    parser.add_argument("--pools", nargs="+", choices=("public", "private"), default=["public", "private"])
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    for pool in args.pools:
        run_pool(args, pool)


if __name__ == "__main__":
    main()
