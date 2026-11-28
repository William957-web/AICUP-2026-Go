#!/usr/bin/env python3
"""Candidate-only CPU pilot: replayed local patterns and conditional replies.

All counters are aggregated per candidate or validation query before storage.
The official unlabeled query files are never opened. The reply branch models
P(relative black reply | local board around last white move), subtracting the
context marginal so that opponent-state frequency alone is not its signal.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher

from neural_data import action_index, parse_sgf
from style_baseline import load_candidate_pool, metrics, standardize_scores, tfidf_scores


FAMILIES = ("pattern3", "pattern5", "context", "reply")
VALUES = {None: 0, "b": 1, "w": 2}


def transforms(size):
    grid = np.arange(size * size).reshape(size, size)
    arrays = [np.rot90(np.fliplr(grid) if reflected else grid, rotations).ravel()
              for reflected in (False, True) for rotations in range(4)]
    middle = size // 2
    matrices = []
    for permutation in arrays:
        old_to_new = np.argsort(permutation).reshape(size, size)
        columns = []
        for point in ((middle + 1, middle), (middle, middle + 1)):
            row, col = divmod(int(old_to_new[point]), size)
            columns.append((row - middle, col - middle))
        matrices.append(np.asarray(columns).T)
    return arrays, np.asarray(matrices)


TRANSFORMS3, MATRICES3 = transforms(3)
TRANSFORMS5, _ = transforms(5)


def canonical_codes(patches: np.ndarray, size: int):
    permutations = TRANSFORMS3 if size == 3 else TRANSFORMS5
    powers = np.left_shift(np.uint64(1), 2 * np.arange(size * size, dtype=np.uint64))
    codes = np.stack([patches[:, permutation].astype(np.uint64) @ powers for permutation in permutations])
    return codes.min(0), codes


def patch(board, row: int, col: int, radius: int) -> list[int]:
    return [VALUES[board.board[y][x]] if 0 <= y < 19 and 0 <= x < 19 else 3
            for y in range(row - radius, row + radius + 1)
            for x in range(col - radius, col + radius + 1)]


def game_counts(sgf_content: str) -> dict[str, Counter]:
    from sgfmill import boards

    _hd, moves = parse_sgf(sgf_content)
    board = boards.Board(19)
    patches5, phases, contexts3, reply_delta, reply_phase = [], [], [], [], []
    last_white = None
    black_index = 0
    for color, location in moves:
        index = action_index(location)
        point = None if index == 361 else divmod(index, 19)
        if color == "B" and point is not None:
            row, col = point
            phase = min(black_index // 20, 5)
            patches5.append(patch(board, row, col, 2))
            phases.append(phase)
            if last_white is not None:
                wr, wc = last_white
                contexts3.append(patch(board, wr, wc, 1))
                reply_delta.append((row - wr, col - wc))
                reply_phase.append(phase)
            black_index += 1
        if point is not None:
            board.play(*point, color.lower())
        if color == "W":
            last_white = point
    result = {family: Counter() for family in FAMILIES}
    if not patches5:
        raise ValueError("Game has no non-pass black moves")
    array5 = np.asarray(patches5, dtype=np.uint8)
    array3 = array5.reshape(-1, 5, 5)[:, 1:4, 1:4].reshape(-1, 9)
    canonical3, _ = canonical_codes(array3, 3)
    canonical5, _ = canonical_codes(array5, 5)
    for phase, code3, code5 in zip(phases, canonical3, canonical5):
        result["pattern3"][f"{phase}:{int(code3)}"] += 1
        result["pattern5"][f"{phase}:{int(code5)}"] += 1
    if contexts3:
        canonical_context, raw_codes = canonical_codes(np.asarray(contexts3, dtype=np.uint8), 3)
        deltas = np.asarray(reply_delta, dtype=np.int16)
        transformed = np.einsum("tij,nj->tni", MATRICES3, deltas)
        clipped = np.clip(transformed, -5, 5)
        action_codes = (clipped[:, :, 0] + 5) * 11 + clipped[:, :, 1] + 5
        action_codes = np.where(raw_codes == canonical_context[None], action_codes, 1000).min(0)
        distance = np.minimum(np.abs(deltas).max(1) // 3, 6)
        for phase, code, action, dist in zip(reply_phase, canonical_context, action_codes, distance):
            context = f"{phase}:{int(code)}"
            result["context"][context] += 1
            result["reply"][f"{context}:{int(action)}:{int(dist)}"] += 1
    return result


def player_worker(job):
    index, support, heldout, n_features = job
    references = {family: Counter() for family in FAMILIES}
    accumulators = {family: Counter() for family in FAMILIES}
    queries = {family: [] for family in FAMILIES}
    for content in support:
        features = game_counts(content)
        for family in FAMILIES:
            references[family].update(features[family])
    for count, content in enumerate(heldout, 1):
        features = game_counts(content)
        for family in FAMILIES:
            accumulators[family].update(features[family])
            if count in (5, 10, 15, 20):
                queries[family].append(accumulators[family].copy())
    hasher = FeatureHasher(n_features=n_features, input_type="dict", alternate_sign=False, dtype=np.float32)
    return index, {family: hasher.transform([references[family]] + queries[family]).tocsr() for family in FAMILIES}


def multinomial(reference, query, prior_games=5.0, reference_games=80.0):
    total = np.asarray(reference.sum(1)).ravel()
    background = np.asarray(reference.sum(0)).ravel().astype(np.float64) + 1e-3
    background /= background.sum()
    alpha = prior_games * total.mean() / reference_games
    prior = alpha * background
    improvement = reference.astype(np.float64).copy()
    improvement.data = np.log1p(improvement.data / prior[improvement.indices])
    scores = (query @ improvement.T).toarray()
    scores -= np.asarray(query.sum(1)).ravel()[:, None] * np.log(total[None] + alpha)
    return scores


def conditional(reference_joint, query_joint, reference_context, query_context, prior_games=5.0,
                reference_games=80.0):
    # Common prior event count makes joint/context marginal priors consistent
    # up to the explicitly documented feature-hashing collisions.
    total_joint = np.asarray(reference_joint.sum(1)).ravel()
    total_context = np.asarray(reference_context.sum(1)).ravel()
    if not np.array_equal(total_joint, total_context):
        raise ValueError("Reply/context event totals differ")
    alpha = prior_games * total_joint.mean() / reference_games
    outputs = []
    for reference, query in ((reference_joint, query_joint), (reference_context, query_context)):
        background = np.asarray(reference.sum(0)).ravel().astype(np.float64) + 1e-3
        background /= background.sum()
        prior = alpha * background
        improvement = reference.astype(np.float64).copy()
        improvement.data = np.log1p(improvement.data / prior[improvement.indices])
        outputs.append((query @ improvement.T).toarray())
    return outputs[0] - outputs[1]


def run(args):
    started = time.monotonic()
    destination = args.output / args.pool
    destination.mkdir(parents=True, exist_ok=True)
    base = args.partition_dir / args.pool
    partitions = json.loads((base / "partition.json").read_text())
    players = json.loads((base / "players.json").read_text())
    query_meta = json.loads((base / "queries.json").read_text())
    if [part["player_id"] for part in partitions] != players:
        raise ValueError("Partition/player order mismatch")
    if not (destination / "counts_manifest.json").exists():
        games = load_candidate_pool(args.archive, args.pool)
        jobs = []
        for index, part in enumerate(partitions):
            lookup = {row["game_id"]: row["sgf_content"] for row in games[part["player_id"]]}
            support = [lookup[gid] for gid in part["support_game_ids"]]
            heldout = [lookup[gid] for gid in part["heldout_game_ids"]]
            if len(support) != 80 or len(heldout) != 20 or set(support) & set(heldout):
                raise ValueError("Invalid 80/20 split")
            jobs.append((index, support, heldout, args.n_features))
        matrices = {family: [] for family in FAMILIES}
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            for expected, (index, result) in enumerate(executor.map(player_worker, jobs)):
                if expected != index:
                    raise AssertionError("Worker player order changed")
                for family in FAMILIES:
                    matrices[family].append(result[family])
                if (index + 1) % 25 == 0:
                    print(json.dumps({"pool": args.pool, "players": index + 1,
                                      "elapsed_seconds": round(time.monotonic() - started, 2)}), flush=True)
        for family in FAMILIES:
            stacked = sparse.vstack(matrices[family]).tocsr()
            sparse.save_npz(destination / f"{family}_support.npz", stacked[::5])
            query_rows = np.asarray([5 * player + offset for player in range(400) for offset in (1, 2, 3, 4)])
            sparse.save_npz(destination / f"{family}_query.npz", stacked[query_rows])
        (destination / "counts_manifest.json").write_text(json.dumps({
            "pool": args.pool, "games": 40000, "candidate_players": 400, "queries": 1600,
            "feature_hash_bins": args.n_features, "official_queries_used": False,
            "elapsed_seconds": round(time.monotonic() - started, 3)}, indent=2) + "\n")
    counts = {family: (sparse.load_npz(destination / f"{family}_support.npz"),
                       sparse.load_npz(destination / f"{family}_query.npz")) for family in FAMILIES}
    scores = {}
    for family in ("pattern3", "pattern5"):
        ref, query = counts[family]
        scores[f"{family}_tfidf"] = tfidf_scores(ref, query)
        scores[f"{family}_multinomial"] = multinomial(ref, query)
    scores["conditional_reply"] = conditional(*counts["reply"], *counts["context"])
    baseline = np.load(base / "fixed_equal_orientation_fusion_dirichlet_multinomial_scores.npy")
    baseline_standardized = standardize_scores(baseline)
    results = {"pool": args.pool, "baseline": metrics(baseline, query_meta), "branches": {}, "fusions": {}}
    truth = np.asarray([q["true_index"] for q in query_meta])
    baseline_right = baseline.argmax(1) == truth
    for name, value in scores.items():
        np.save(destination / f"{name}_scores.npy", value.astype(np.float32))
        results["branches"][name] = metrics(value, query_meta)
        standardized = standardize_scores(value)
        for weight in (0.1, 0.25, 0.5):
            combined = baseline_standardized + weight * standardized
            name_weight = f"{name}_w{weight:g}"
            measurement = metrics(combined, query_meta)
            right = combined.argmax(1) == truth
            measurement["corrected_baseline_errors"] = int((right & ~baseline_right).sum())
            measurement["new_errors"] = int((~right & baseline_right).sum())
            results["fusions"][name_weight] = measurement
    # Only two player-disjoint folds select a branch/weight, then evaluate the
    # selected setting on the other players. All four query sizes stay together.
    fold_ids = np.repeat(np.arange(400) % 2, 4)
    crossfit_scores = baseline_standardized.copy()
    fold_choices = []
    for heldout_fold in (0, 1):
        selection = fold_ids != heldout_fold
        evaluation = ~selection
        selector_meta = [q for q, selected in zip(query_meta, selection) if selected]
        best = metrics(baseline_standardized[selection], selector_meta)["all"]["official_score"]
        choice, value = "baseline", baseline_standardized
        for name, raw in scores.items():
            for weight in (0.1, 0.25, 0.5):
                proposed = baseline_standardized + weight * standardize_scores(raw)
                candidate_score = metrics(proposed[selection], selector_meta)["all"]["official_score"]
                if candidate_score > best:
                    best, choice, value = candidate_score, f"{name}_w{weight:g}", proposed
        crossfit_scores[evaluation] = value[evaluation]
        fold_choices.append({"heldout_fold": heldout_fold, "choice": choice, "selection_score": best})
    results["crossfit_fusion"] = {"choices": fold_choices, "metrics": metrics(crossfit_scores, query_meta)}
    np.save(destination / "crossfit_fusion_scores.npy", crossfit_scores.astype(np.float32))
    results["elapsed_seconds"] = round(time.monotonic() - started, 3)
    results["limitations"] = ["Local pattern bags describe chosen neighborhoods, not complete policy probabilities.",
                              "Conditional replies use hash approximations and empirical candidate-only smoothing.",
                              "This pilot has no official query labels or official accuracy measurement."]
    (destination / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"baseline": results["baseline"], "crossfit_fusion": results["crossfit_fusion"]}, indent=2), flush=True)


def self_test():
    x = np.arange(9, dtype=np.uint8).reshape(3, 3) % 4
    variants = [np.rot90(np.fliplr(x) if reflected else x, rotations).ravel()
                for reflected in (False, True) for rotations in range(4)]
    code, _ = canonical_codes(np.stack(variants), 3)
    assert (code == code[0]).all()
    # Synthetic two-context reference: equal conditional distributions produce
    # tied scores even when the candidate context marginal frequencies differ.
    joint = sparse.csr_matrix([[10, 10, 40, 40], [30, 30, 20, 20]], dtype=np.float64)
    context = sparse.csr_matrix([[20, 80], [60, 40]], dtype=np.float64)
    query_joint = sparse.csr_matrix([[1, 1, 2, 2]], dtype=np.float64)
    query_context = sparse.csr_matrix([[2, 4]], dtype=np.float64)
    score = conditional(joint, query_joint, context, query_context)
    assert abs(score[0, 0] - score[0, 1]) < 1e-6
    features = game_counts("(;SZ[19]HD[0];B[dd];W[pp];B[dp];W[pd];B[cc];W[qq])")
    assert sum(features["pattern3"].values()) == 3
    assert sum(features["reply"].values()) == sum(features["context"].values()) == 2
    print(json.dumps({"status": "PASS", "checks": ["D4 canonical neighborhoods", "conditional context cancellation", "pre-move reply counts"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("aicup2026_player_identification_tests_20261030.zip"))
    parser.add_argument("--partition-dir", type=Path, default=Path("chal2/artifacts/style-baseline"))
    parser.add_argument("--output", type=Path, default=Path("chal2/artifacts/local-patterns"))
    parser.add_argument("--pool", choices=("public", "private"), default="public")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--n-features", type=int, default=131072)
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    self_test() if arguments.self_test else run(arguments)
