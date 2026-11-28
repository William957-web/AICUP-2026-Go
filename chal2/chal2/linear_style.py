#!/usr/bin/env python3
"""Candidate-pool linear player classifiers on the shared 80/20 holdout.

Only candidate games are read during evaluation. Each pool has independent
features, IDF statistics, labels and classifiers. Official-query inference is
an explicit separate stage after selecting classifier settings on holdouts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from style_baseline import game_features, load_candidate_pool, metrics, parse_game, SIZES


def save_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare(archive: Path, partition_dir: Path, output: Path, pool: str,
            canonical: bool, n_features: int) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    partition_path = partition_dir / pool / "partition.json"
    players_path = partition_dir / pool / "players.json"
    queries_path = partition_dir / pool / "queries.json"
    identity = {
        "pool": pool, "canonical": canonical, "n_features": n_features,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "partition_sha256": hashlib.sha256(partition_path.read_bytes()).hexdigest(),
        "feature_code_sha256": hashlib.sha256(Path(__file__).with_name("style_baseline.py").read_bytes()).hexdigest(),
    }
    if (output / "metadata.json").exists():
        metadata = json.loads((output / "metadata.json").read_text())
        if metadata["identity"] != identity:
            raise ValueError("Existing feature cache has different input settings")
        if not all((output / name).exists() for name in ("support_counts.npz", "heldout_counts.npz")):
            raise ValueError("Incomplete feature cache")
        return metadata
    players = json.loads(players_path.read_text())
    partitions = json.loads(partition_path.read_text())
    queries = json.loads(queries_path.read_text())
    pool_games = load_candidate_pool(archive, pool)
    support_features, heldout_features, support_y, heldout_y = [], [], [], []
    support_ids, heldout_ids = [], []
    by_player = {part["player_id"]: part for part in partitions}
    for player_index, player in enumerate(players):
        by_id = {row["game_id"]: row for row in pool_games[player]}
        part = by_player[player]
        if (len(part["support_game_ids"]) != 80 or len(part["heldout_game_ids"]) != 20
                or set(part["support_game_ids"]) & set(part["heldout_game_ids"])):
            raise ValueError("Invalid shared 80/20 partition")
        support_sgfs = {by_id[gid]["sgf_content"] for gid in part["support_game_ids"]}
        heldout_sgfs = {by_id[gid]["sgf_content"] for gid in part["heldout_game_ids"]}
        if support_sgfs & heldout_sgfs:
            raise ValueError("Support/heldout SGF overlap")
        for key, features, ys, ids in (
            ("support_game_ids", support_features, support_y, support_ids),
            ("heldout_game_ids", heldout_features, heldout_y, heldout_ids),
        ):
            for gid in part[key]:
                row = by_id[gid]
                features.append(game_features(*parse_game(row["sgf_content"]), canonical))
                ys.append(player_index)
                ids.append(gid)
        if (player_index + 1) % 100 == 0:
            print(f"{pool} linear features {player_index + 1}/{len(players)}", flush=True)
    hasher = FeatureHasher(n_features=n_features, alternate_sign=False, dtype=np.float32)
    sparse.save_npz(output / "support_counts.npz", hasher.transform(support_features).tocsr())
    sparse.save_npz(output / "heldout_counts.npz", hasher.transform(heldout_features).tocsr())
    metadata = {"identity": identity, "players": players, "queries": queries,
                "support_y": support_y, "heldout_y": heldout_y,
                "support_game_ids": support_ids, "heldout_game_ids": heldout_ids,
                "official_queries_used": False}
    save_json(output / "metadata.json", metadata)
    return metadata


def accumulate_scores(game_scores: np.ndarray, metadata: dict) -> np.ndarray:
    players = metadata["players"]
    heldout_y = np.asarray(metadata["heldout_y"])
    if game_scores.shape != (20 * len(players), len(players)):
        raise ValueError(f"Unexpected per-game score matrix: {game_scores.shape}")
    if not np.array_equal(heldout_y, np.repeat(np.arange(len(players)), 20)):
        raise ValueError("Heldout rows are not grouped in the documented player order")
    cumulative = game_scores.reshape(len(players), 20, len(players)).cumsum(axis=1)
    aggregated = cumulative[:, np.array(SIZES) - 1, :].reshape(-1, len(players))
    expected = [(i, n) for i in range(len(players)) for n in SIZES]
    if expected != [(q["true_index"], q["num_games"]) for q in metadata["queries"]]:
        raise ValueError("Query order differs from the shared evaluation protocol")
    return aggregated


def fit_eval(output: Path, metadata: dict, c_values: list[float], jobs: int,
             save_c_values: list[float]) -> None:
    support = sparse.load_npz(output / "support_counts.npz")
    heldout = sparse.load_npz(output / "heldout_counts.npz")
    transformer = TfidfTransformer(sublinear_tf=True, norm="l2")
    x = transformer.fit_transform(support)
    q = transformer.transform(heldout)
    labels = np.asarray(metadata["support_y"], dtype=np.int32)
    joblib.dump(transformer, output / "tfidf.joblib", compress=3)
    result_path = output / "results.json"
    results = json.loads(result_path.read_text()) if result_path.exists() else {
        "pool": metadata["identity"]["pool"], "identity": metadata["identity"],
        "official_queries_used": False, "train_games": len(labels),
        "heldout_games": q.shape[0], "queries": len(metadata["queries"]),
        "selection_data": "shared_candidate_80_20_holdout", "models": {},
    }
    for c in c_values:
        key = f"linear_svc_C{c:g}"
        if key in results["models"]:
            print(f"{key}: already completed", flush=True)
            continue
        started = time.monotonic()
        model = OneVsRestClassifier(
            LinearSVC(C=c, dual=True, tol=1e-3, max_iter=2000, random_state=20261104),
            n_jobs=jobs,
        )
        model.fit(x, labels)
        if not np.array_equal(model.classes_, np.arange(len(metadata["players"]))):
            raise ValueError("Classifier classes differ from player order")
        game_scores = model.decision_function(q)
        scores = accumulate_scores(game_scores, metadata)
        np.save(output / f"{key}_game_scores.npy", game_scores.astype(np.float32))
        np.save(output / f"{key}_scores.npy", scores.astype(np.float32))
        if c in save_c_values:
            joblib.dump(model, output / f"{key}.joblib", compress=3)
        measurement = metrics(scores, metadata["queries"])
        measurement["elapsed_seconds"] = time.monotonic() - started
        measurement["max_solver_iterations"] = int(max(m.n_iter_ for m in model.estimators_))
        measurement["classes_hitting_iteration_limit"] = sum(m.n_iter_ >= 2000 for m in model.estimators_)
        results["models"][key] = measurement
        save_json(result_path, results)
        print(json.dumps({"pool": results["pool"], "model": key, "metrics": measurement}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("aicup2026_player_identification_tests_20261030.zip"))
    parser.add_argument("--partition-dir", type=Path, default=Path("chal2/artifacts/style-baseline"))
    parser.add_argument("--output-dir", type=Path, default=Path("chal2/artifacts/linear-style"))
    parser.add_argument("--pools", nargs="+", choices=("public", "private"), default=["public", "private"])
    parser.add_argument("--canonical", action="store_true")
    parser.add_argument("--n-features", type=int, default=131072)
    parser.add_argument("--c-values", type=float, nargs="+", default=[1.0])
    parser.add_argument("--save-c-values", type=float, nargs="*", default=[1.0],
                        help="Persist full classifier weights only for these C values")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    for pool in args.pools:
        output = args.output_dir / pool / ("canonical" if args.canonical else "directional")
        metadata = prepare(args.archive, args.partition_dir, output, pool, args.canonical, args.n_features)
        if not args.prepare_only:
            fit_eval(output, metadata, args.c_values, args.jobs, args.save_c_values)


if __name__ == "__main__":
    main()
