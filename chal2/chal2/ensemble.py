#!/usr/bin/env python3
"""Align anonymous-player score matrices by semantic IDs and select a small fusion.

Development uses only candidate 80/20 holdouts. One global weight configuration
is used for both pools and every query size. Official inference is independent
per question: no one-to-one assignment or ID-number prediction is performed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from style_baseline import metrics, save_json, standardize_scores
from style_infer import METHOD, validate_submission


POOLS = ("public", "private")
DEFAULT_PATHS = {
    "style_validation_dir": "chal2/artifacts/style-baseline",
    "style_official_dir": "chal2/artifacts/style-official",
    "linear_validation_dir": "chal2/artifacts/linear-style",
    "linear_official_dir": "chal2/artifacts/linear-official",
    "neural_dir": "chal2/artifacts/neural-heads",
    "neural_official_dir": "chal2/artifacts/neural-official",
    "neural_data_dir": "chal2/artifacts/20261104-neural-data-aligned",
    "patterns_validation_dir": "chal2/artifacts/local-patterns",
    "patterns_official_dir": "chal2/artifacts/pattern-official",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_read(path: Path):
    return json.loads(path.read_text())


def csv_read(path: Path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def query_key(query: dict, stage: str):
    if stage == "validation":
        return (query.get("true_player", query.get("player_id")), int(query["num_games"]))
    return query["question_id"]


@dataclass
class Bundle:
    scores: np.ndarray
    players: list[str]
    queries: list[dict]
    sources: list[dict]


def bundle_from_files(scores_path, players, queries, metadata_paths, stage):
    scores = np.load(scores_path, allow_pickle=False).astype(np.float64)
    if scores.shape != (len(queries), len(players)) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid score shape or nonfinite scores: {scores_path}")
    if len(set(players)) != len(players):
        raise ValueError("Duplicate candidate player IDs")
    keys = [query_key(q, stage) for q in queries]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate semantic query keys")
    if stage == "validation":
        lookup = {player: i for i, player in enumerate(players)}
        for q in queries:
            player = query_key(q, stage)[0]
            if player not in lookup:
                raise ValueError("Validation truth is absent from candidate vocabulary")
            supplied = q.get("true_index", q.get("label"))
            if supplied is not None and int(supplied) != lookup[player]:
                raise ValueError("Validation label and semantic player ID disagree")
    sources = [{"path": str(p), "sha256": digest(p)} for p in [scores_path, *metadata_paths]]
    return Bundle(scores, players, queries, sources)


def aligned_scores(source: Bundle, target: Bundle, stage: str):
    source_keys = [query_key(q, stage) for q in source.queries]
    target_keys = [query_key(q, stage) for q in target.queries]
    if set(source_keys) != set(target_keys) or set(source.players) != set(target.players):
        raise ValueError("Score branches do not cover the same semantic questions/candidates")
    row_lookup = {key: i for i, key in enumerate(source_keys)}
    column_lookup = {player: i for i, player in enumerate(source.players)}
    rows = [row_lookup[key] for key in target_keys]
    cols = [column_lookup[player] for player in target.players]
    for i, j in enumerate(rows):
        if int(target.queries[i]["num_games"]) != int(source.queries[j]["num_games"]):
            raise ValueError("Aligned question has inconsistent num_games")
    return source.scores[np.ix_(rows, cols)], {
        "rows_reordered": sum(i != j for i, j in enumerate(rows)),
        "columns_reordered": sum(i != j for i, j in enumerate(cols)),
    }


def load_branch(branch, pool, stage, paths):
    partition_path = paths["style_validation_dir"] / pool / "partition.json"
    if branch == "style":
        root = paths[f"style_{stage}_dir"]
        directory = root / pool
        players_path, queries_path = directory / "players.json", directory / "queries.json"
        players, queries = json_read(players_path), json_read(queries_path)
        metadata_paths = [players_path, queries_path]
        if stage == "official":
            manifest_path = root / "manifest.json"
            if json_read(manifest_path)["pools"][pool]["reference_games_per_player"] != 100:
                raise ValueError("Official style scores do not use all 100 reference games")
            metadata_paths.append(manifest_path)
        scores_path = directory / f"{METHOD}_scores.npy"
    elif branch == "linear":
        directory = paths[f"linear_{stage}_dir"] / pool
        if stage == "validation":
            directory /= "directional"
            metadata_path = directory / "metadata.json"
            metadata = json_read(metadata_path)
            if metadata["identity"]["partition_sha256"] != digest(partition_path):
                raise ValueError("Linear and style validation game partitions differ")
            players, queries = metadata["players"], metadata["queries"]
            metadata_paths = [metadata_path, partition_path]
        else:
            players_path, queries_path = directory / "players.json", directory / "queries.json"
            players, queries = json_read(players_path), json_read(queries_path)
            summary_path = directory / "summary.json"
            summary = json_read(summary_path)
            if summary["candidate_games"] != 100 * summary["candidate_players"]:
                raise ValueError("Official linear model does not use all 100 reference games")
            metadata_paths = [players_path, queries_path, summary_path]
        scores_path = directory / "linear_svc_C1_scores.npy"
    elif branch == "patterns":
        directory = paths[f"patterns_{stage}_dir"] / pool
        if stage == "validation":
            # local_patterns.py reads these exact shared metadata files when
            # building its counters. They are the authoritative row/column IDs.
            shared = paths["style_validation_dir"] / pool
            players_path, queries_path = shared / "players.json", shared / "queries.json"
            manifest_path = directory / "counts_manifest.json"
            manifest = json_read(manifest_path)
            if manifest["official_queries_used"] or manifest["queries"] != 1600:
                raise ValueError("Pattern scores do not use the candidate-only development protocol")
            metadata_paths = [players_path, queries_path, manifest_path, partition_path]
        else:
            players_path, queries_path = directory / "players.json", directory / "queries.json"
            manifest_path = directory / "official_manifest.json"
            if json_read(manifest_path)["reference_games_per_player"] != 100:
                raise ValueError("Official pattern scores do not use all 100 reference games")
            metadata_paths = [players_path, queries_path, manifest_path]
        players, queries = json_read(players_path), json_read(queries_path)
        scores_path = directory / "pattern3_multinomial_scores.npy"
    elif branch == "neural":
        directory = paths["neural_dir" if stage == "validation" else "neural_official_dir"] / pool
        data_directory = paths["neural_data_dir"] / pool
        classes_path = directory / "classes.json"
        if not classes_path.exists():
            classes_path = data_directory / "classes.json"
        classes = json_read(classes_path)
        if sorted(classes.values()) != list(range(len(classes))):
            raise ValueError("Neural classes do not map uniquely to score columns")
        players = [player for player, _ in sorted(classes.items(), key=lambda item: item[1])]
        if stage == "validation":
            queries_path = data_directory / "validation_all_sizes.csv"
            manifest_path = paths["neural_data_dir"] / "manifest.json"
            manifest = json_read(manifest_path)
            if manifest["pools"][pool]["shared_partition_sha256"] != digest(partition_path):
                raise ValueError("Neural and style validation game partitions differ")
            scores_path = directory / "dev_scores.npy"
        else:
            queries_path = directory / "official_questions.json"
            if not queries_path.exists():
                queries_path = directory / "official_questions.csv"
            if not queries_path.exists():
                queries_path = data_directory / "official_questions.csv"
            manifest_path = directory / "official_manifest.json"
            manifest = json_read(manifest_path)
            if manifest.get("reference_games_per_player") != 100 or manifest.get("official_query_labels_used") is not False:
                raise ValueError("Neural official manifest must confirm full-reference fitting without official labels")
            if manifest.get("selected_dev_scores_sha256") is not None:
                if digest(paths["neural_dir"] / pool / "dev_scores.npy") != manifest["selected_dev_scores_sha256"]:
                    raise ValueError("Neural full-reference model and selected validation branch disagree")
            scores_path = directory / "official_scores.npy"
        queries = json_read(queries_path) if queries_path.suffix == ".json" else csv_read(queries_path)
        metadata_paths = [classes_path, queries_path, manifest_path]
    else:
        raise ValueError(branch)
    bundle = bundle_from_files(scores_path, players, queries, metadata_paths, stage)
    expected = 1600 if stage == "validation" else 400
    prefix = "pub_" if pool == "public" else "priv_"
    if len(bundle.players) != 400 or len(bundle.queries) != expected or any(not p.startswith(prefix) for p in bundle.players):
        raise ValueError("Pool size or candidate prefix differs from official task")
    return bundle


def load_aligned(branches, stage, paths):
    pools = {}
    for pool in POOLS:
        target = load_branch("style", pool, stage, paths)
        pool_data = {"target": target, "scores": {}, "sources": {}, "alignment": {}}
        for branch in branches:
            source = target if branch == "style" else load_branch(branch, pool, stage, paths)
            scores, report = aligned_scores(source, target, stage)
            pool_data["scores"][branch] = standardize_scores(scores)
            pool_data["sources"][branch] = source.sources
            pool_data["alignment"][branch] = report
        pools[pool] = pool_data
    return pools


def fusion_scores(branch_scores, weights):
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("Fusion must have a positive total weight")
    return sum(weight * branch_scores[branch] for branch, weight in weights.items() if weight) / total


def truth_metadata(bundle):
    lookup = {player: i for i, player in enumerate(bundle.players)}
    return [{"true_player": query_key(q, "validation")[0],
             "true_index": lookup[query_key(q, "validation")[0]],
             "num_games": int(q["num_games"])} for q in bundle.queries]


def evaluate_weights(pools, weights):
    result = {"weights": weights, "pools": {}}
    combined_scores, combined_queries = [], []
    for pool, data in pools.items():
        scores = fusion_scores(data["scores"], weights)
        queries = truth_metadata(data["target"])
        result["pools"][pool] = metrics(scores, queries)
        combined_scores.append(scores)
        combined_queries.extend(queries)
    # Rows remain independent within their own 400-player candidate pool;
    # concatenation computes metric means and never compares across pools.
    result["combined"] = metrics(np.concatenate(combined_scores), combined_queries)
    return result


def weight_candidates(branches, grid):
    other = [b for b in branches if b != "style"]
    candidates = [{"style": 1.0, **dict(zip(other, values))}
                  for values in itertools.product(grid, repeat=len(other))]
    for branch in other:
        candidates.append({b: float(b == branch) for b in branches})
    if len(other) == 2:
        for weight in grid:
            if weight:
                candidates.append({"style": 0.0, other[0]: 1.0, other[1]: weight})
    return candidates


def selection_key(record):
    overall = record["combined"]["all"]
    return (overall["top1"], overall["official_score"],
            min(record["pools"][p]["all"]["top1"] for p in POOLS),
            -sum(w != 0 for w in record["weights"].values()), -sum(record["weights"].values()))


def select(args, paths):
    branches = (["style", "linear"] + (["patterns"] if args.include_patterns else [])
                + (["neural"] if args.include_neural else []))
    pools = load_aligned(branches, "validation", paths)
    stages = []
    if args.include_patterns:
        # Freeze each preceding choice before adding a branch. This evaluates
        # at most 16 settings instead of a four-branch Cartesian product.
        base_weights = [{**{b: 0.0 for b in branches}, **w}
                        for w in weight_candidates(["style", "linear"], args.weights)]
        candidates = [evaluate_weights(pools, weights) for weights in base_weights]
        winner = max(candidates, key=selection_key)
        stages.append({"stage": "style_linear", "selected_weights": winner["weights"]})
        pattern_candidates = [evaluate_weights(pools, {**winner["weights"], "patterns": weight})
                              for weight in (0.0, .1, .25, .5)]
        candidates.extend(pattern_candidates)
        winner = max(pattern_candidates, key=selection_key)
        stages.append({"stage": "add_patterns", "selected_weights": winner["weights"]})
        if args.include_neural:
            neural_weights = [{**winner["weights"], "neural": weight} for weight in args.weights]
            neural_weights.append({b: float(b == "neural") for b in branches})
            neural_candidates = [evaluate_weights(pools, weights) for weights in neural_weights]
            candidates.extend(neural_candidates)
            winner = max(neural_candidates, key=selection_key)
            stages.append({"stage": "add_neural", "selected_weights": winner["weights"]})
    else:
        candidates = [evaluate_weights(pools, weights) for weights in weight_candidates(branches, args.weights)]
        winner = max(candidates, key=selection_key)
    output = args.output_dir or Path("chal2/artifacts/ensemble")
    output.mkdir(parents=True, exist_ok=True)
    results = {"selection_metric": "combined Top1, then official score; one configuration for all pools/sizes",
               "caveat": "Development model/weight selection uses these same nested candidate holdouts; no independent final accuracy is claimed.",
               "candidates": candidates, "selected": winner, "staged_selection": stages,
               "alignment": {pool: data["alignment"] for pool, data in pools.items()}}
    save_json(output / "validation_results.json", results)
    config = {"version": 1, "weights": winner["weights"], "normalization": "row_zscore_each_branch",
              "selection_metric": results["selection_metric"], "global_weights_for_all_pools_and_sizes": True,
              "official_queries_used_for_selection": False, "one_to_one_assignment": False,
              "paths": {name: str(path) for name, path in paths.items()},
              "validation_metrics": winner,
              "validation_sources": {pool: data["sources"] for pool, data in pools.items()},
              "validation_results_sha256": digest(output / "validation_results.json")}
    save_json(output / "config.json", config)
    for pool, data in pools.items():
        directory = output / pool
        directory.mkdir(exist_ok=True)
        np.save(directory / "selected_validation_scores.npy", fusion_scores(data["scores"], winner["weights"]))
        save_json(directory / "players.json", data["target"].players)
        save_json(directory / "queries.json", truth_metadata(data["target"]))
    print(json.dumps({"weights": winner["weights"], "combined": winner["combined"],
                      "pools": winner["pools"], "config": str(output / "config.json")}, indent=2), flush=True)


def infer(args, paths, config):
    weights = config["weights"]
    if config["normalization"] != "row_zscore_each_branch" or config["one_to_one_assignment"]:
        raise ValueError("Unsupported fusion configuration")
    branches = [branch for branch, weight in weights.items() if weight]
    for pool in POOLS:
        for branch in branches:
            for source in config["validation_sources"][pool][branch]:
                if digest(Path(source["path"])) != source["sha256"]:
                    raise ValueError(f"Selected validation source changed after weight selection: {source['path']}")
    pools = load_aligned(branches, "official", paths)
    output = args.output_dir or args.config.parent / "official"
    output.mkdir(parents=True, exist_ok=True)
    predictions, candidates = {}, {}
    for pool, data in pools.items():
        scores = fusion_scores(data["scores"], weights)
        target = data["target"]
        ranking = np.argsort(-scores, axis=1, kind="stable")[:, :5]
        directory = output / pool
        directory.mkdir(exist_ok=True)
        np.save(directory / "ensemble_scores.npy", scores)
        save_json(directory / "players.json", target.players)
        save_json(directory / "queries.json", target.queries)
        candidates[pool] = set(target.players)
        for q, indices in zip(target.queries, ranking):
            predictions[q["question_id"]] = {"question_id": q["question_id"],
                                              **{f"top_{i+1}": target.players[j] for i, j in enumerate(indices)}}
    with ZipFile(args.archive) as z:
        with io.TextIOWrapper(z.open("tests/sample_submission_player.csv"), encoding="utf-8-sig", newline="") as handle:
            expected_ids = [row["question_id"] for row in csv.DictReader(handle)]
    rows = [predictions[qid] for qid in expected_ids]
    validate_submission(rows, expected_ids, candidates)
    args.submission.parent.mkdir(parents=True, exist_ok=True)
    with args.submission.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        writer.writeheader()
        writer.writerows(rows)
    validate_submission(csv_read(args.submission), expected_ids, candidates)
    manifest = {"config": str(args.config), "config_sha256": digest(args.config), "weights": weights,
                "official_queries_used_for_selection": False, "one_to_one_assignment": False,
                "official_accuracy_known": False, "full_reference_games_per_player": 100,
                "submission": str(args.submission), "submission_rows": len(rows),
                "submission_sha256": digest(args.submission), "format_validation": "passed",
                "sources": {pool: data["sources"] for pool, data in pools.items()},
                "alignment": {pool: data["alignment"] for pool, data in pools.items()}}
    save_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def selfcheck():
    target = Bundle(np.array([[1., 2.], [3., 4.]]), ["pub_p_a", "pub_p_b"],
                    [{"true_player": "pub_p_a", "num_games": 5},
                     {"true_player": "pub_p_b", "num_games": 10}], [])
    shuffled = Bundle(target.scores[::-1, ::-1], target.players[::-1], target.queries[::-1], [])
    scores, report = aligned_scores(shuffled, target, "validation")
    assert np.array_equal(scores, target.scores) and report == {"rows_reordered": 2, "columns_reordered": 2}
    official_target = Bundle(target.scores, target.players,
                             [{"question_id": "pub_q_a", "num_games": 5},
                              {"question_id": "pub_q_b", "num_games": 10}], [])
    official_shuffled = Bundle(target.scores[::-1, ::-1], target.players[::-1], official_target.queries[::-1], [])
    assert np.array_equal(aligned_scores(official_shuffled, official_target, "official")[0], target.scores)
    corrupted = Bundle(target.scores, ["priv_p_a", "priv_p_b"], target.queries, [])
    try:
        aligned_scores(corrupted, target, "validation")
    except ValueError:
        pass
    else:
        raise AssertionError("Cross-pool candidates must be rejected")
    print("Semantic row/column reordering and cross-pool rejection: PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    selection = sub.add_parser("select")
    selection.add_argument("--include-neural", action="store_true")
    selection.add_argument("--include-patterns", action="store_true")
    selection.add_argument("--weights", nargs="+", type=float, default=[0, .25, .5, 1, 2])
    inference = sub.add_parser("infer")
    inference.add_argument("--config", type=Path, required=True)
    inference.add_argument("--archive", type=Path, default=Path("aicup2026_player_identification_tests_20261030.zip"))
    inference.add_argument("--submission", type=Path, default=Path("chal2/submission_ensemble.csv"))
    sub.add_parser("selfcheck")
    for child in (selection, inference):
        child.add_argument("--output-dir", type=Path)
        for name in DEFAULT_PATHS:
            child.add_argument("--" + name.replace("_", "-"), type=Path)
    args = parser.parse_args()
    if args.command == "selfcheck":
        selfcheck()
        return
    config = json_read(args.config) if args.command == "infer" else None
    default_paths = {**DEFAULT_PATHS, **config["paths"]} if config else DEFAULT_PATHS
    paths = {name: getattr(args, name) or Path(default_paths[name]) for name in DEFAULT_PATHS}
    if args.command == "select":
        if any(not np.isfinite(w) or w < 0 for w in args.weights):
            raise ValueError("Fusion weights must be nonnegative")
        select(args, paths)
    else:
        infer(args, paths, config)


if __name__ == "__main__":
    main()
