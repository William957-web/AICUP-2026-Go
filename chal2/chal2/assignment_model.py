#!/usr/bin/env python3
"""Evaluate a conditional one-query-per-candidate assignment hypothesis.

The official protocol does not guarantee this hypothesis. High independent
prediction coverage is evidence to investigate, not hidden ground truth.
Candidate-only diagnostics compare Hungarian assignment with independent
predictions on balanced mixed-size sets, and explicitly show the failure cost
when candidate identities are sampled with replacement. No numeric ID pattern
is used to infer an answer, and public/private assignments are separate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from validate_submission import validate


POOLS = ("public", "private")
SIZES = (5, 10, 15, 20)
EXPONENTS = (0.0, 0.5, 1.0)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_bundle(path, official):
    filename = "ensemble_scores.npy" if official else "selected_validation_scores.npy"
    scores = np.load(path / filename, allow_pickle=False).astype(np.float64)
    players = json.loads((path / "players.json").read_text())
    queries = json.loads((path / "queries.json").read_text())
    if (scores.shape != (400 if official else 1600, 400) or len(players) != 400
            or len(set(players)) != 400 or len(queries) != len(scores) or not np.isfinite(scores).all()):
        raise ValueError("Invalid ensemble score bundle")
    if not official:
        lookup = {player: index for index, player in enumerate(players)}
        semantic = {(q["true_player"], int(q["num_games"])) for q in queries}
        if semantic != {(player, size) for player in players for size in SIZES}:
            raise ValueError("Validation data must cover all four sizes for every candidate")
        if any(lookup[q["true_player"]] != int(q["true_index"]) for q in queries):
            raise ValueError("Validation semantic label/index mismatch")
    return scores, players, queries, {filename: digest(path / filename),
                                    "players.json": digest(path / "players.json"),
                                    "queries.json": digest(path / "queries.json")}


def assignment(scores, sizes, exponent):
    if scores.shape[0] != scores.shape[1]:
        raise ValueError("The conditional full assignment requires a square matrix")
    sizes = np.asarray(sizes, dtype=np.float64)
    if sizes.shape != (len(scores),) or np.any(sizes <= 0):
        raise ValueError("Invalid question sizes")
    weighted = scores * (sizes / 5.0)[:, None] ** exponent
    rows, columns = linear_sum_assignment(weighted, maximize=True)
    selected = np.empty(len(scores), dtype=np.int64)
    selected[rows] = columns
    return selected, weighted


def top_five(scores, assigned=None):
    order = np.argsort(-scores, axis=1, kind="stable")
    if assigned is None:
        return order[:, :5]
    return np.asarray([[int(chosen), *[int(candidate) for candidate in row if candidate != chosen][:4]]
                       for chosen, row in zip(assigned, order)])


def measurement(top, truth):
    hit = top == np.asarray(truth)[:, None]
    return {"questions": len(top), "top1": float(hit[:, 0].mean()),
            "top5": float(hit.any(1).mean()),
            "official_score": float((hit * np.exp(-np.arange(5))).sum(1).mean())}


def uniform_occupancy(n=400, categories=400, observed=400):
    """Exact log-domain occupancy distribution for the explicitly stated null."""
    probabilities = np.full(categories + 1, -np.inf)
    probabilities[0] = 0.0
    for draw in range(1, n + 1):
        following = np.full_like(probabilities, -np.inf)
        for occupied in range(1, min(draw, categories) + 1):
            existing = probabilities[occupied] + math.log(occupied / categories)
            new = probabilities[occupied - 1] + math.log((categories - occupied + 1) / categories)
            following[occupied] = np.logaddexp(existing, new)
        probabilities = following
    return {"null": "400 iid uniformly distributed predicted candidate IDs, with replacement",
            "expected_coverage": categories * (1 - (1 - 1 / categories) ** n),
            "observed_coverage": observed,
            "log10_probability_coverage_at_least_observed": float(logsumexp(probabilities[observed:]) / math.log(10)),
            "interpretation": "Diagnostic under the stated iid prediction null; not proof of the official identity-sampling protocol."}


def coverage(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    counts = Counter(map(int, order[:, 0]))
    margins = scores[np.arange(len(scores)), order[:, 0]] - scores[np.arange(len(scores)), order[:, 1]]
    return {"unique_top1_candidates": len(counts), "missing_top1_candidates": scores.shape[1] - len(counts),
            "excess_assignments": len(scores) - len(counts),
            "queries_in_collisions": int(sum(count for count in counts.values() if count > 1)),
            "multiplicity_histogram": dict(sorted(Counter(counts.values()).items())),
            "top1_top2_score_gap_quantiles": dict(zip(("min", "p10", "median", "p90", "max"),
                                                     map(float, np.quantile(margins, [0, .1, .5, .9, 1])))),
            "score_gaps_are_probabilities": False,
            "uniform_iid_occupancy_diagnostic": uniform_occupancy(observed=len(counts))}


def mixed_template(players, queries, seed, replacement=False):
    rng = np.random.default_rng(seed)
    query_lookup = {(q["true_player"], int(q["num_games"])): index for index, q in enumerate(queries)}
    identities = rng.integers(0, len(players), size=400) if replacement else rng.permutation(len(players))
    sizes = np.repeat(np.asarray(SIZES), 100)
    rng.shuffle(sizes)
    rows = np.asarray([query_lookup[(players[index], int(size))] for index, size in zip(identities, sizes)])
    return rows, identities, sizes


def summarize_trials(trials):
    return {key: {"mean": float(np.mean([trial[key] for trial in trials])),
                  "min": float(np.min([trial[key] for trial in trials])),
                  "max": float(np.max([trial[key] for trial in trials]))}
            for key in ("top1", "top5", "official_score")}


def evaluate(scores, players, queries, seeds):
    result = {}
    for protocol, replacement in (("one_per_candidate", False), ("with_replacement", True)):
        trials = []
        for seed in seeds:
            rows, truth, sizes = mixed_template(players, queries, seed, replacement)
            matrix = scores[rows]
            trial = {"seed": seed, "unique_true_candidates": int(len(set(truth))),
                     "assignment_top1_upper_bound": len(set(truth)) / len(truth),
                     "independent": measurement(top_five(matrix), truth), "assignment": {}}
            for exponent in EXPONENTS:
                assigned, _ = assignment(matrix, sizes, exponent)
                trial["assignment"][str(exponent)] = measurement(top_five(matrix, assigned), truth)
                trial["assignment"][str(exponent)]["changed_top1"] = int((assigned != matrix.argmax(1)).sum())
            trials.append(trial)
        result[protocol] = {"trials": trials,
                            "independent": summarize_trials([trial["independent"] for trial in trials]),
                            "assignment": {str(exponent): summarize_trials([trial["assignment"][str(exponent)] for trial in trials])
                                           for exponent in EXPONENTS}}
    result["sensitivity_note"] = ("With-replacement templates resample existing labeled query score rows, sometimes repeating the same "
                                   "query. They demonstrate protocol sensitivity, not independent new games. A one-to-one predictor's "
                                   "Top-1 accuracy is at most unique true identities/400 under these templates.")
    return result


def run(args):
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Assignment output directory must be new/empty")
    if args.submission.exists():
        raise FileExistsError("Refusing to overwrite an existing conditional submission")
    args.output.mkdir(parents=True, exist_ok=True)
    seeds = [20261104 + offset for offset in range(10)]
    result = {"hypothesis": "Exactly one official query for each candidate within each pool.",
              "hypothesis_is_officially_guaranteed": False, "official_ground_truth_known": False,
              "seeds": seeds, "row_scaling": "multiply each ensemble score row by (num_games/5)^p",
              "tested_exponents": list(EXPONENTS), "pools": {}}
    official_bundles = {}
    for pool in POOLS:
        dev, players, queries, dev_sources = read_bundle(args.ensemble / pool, False)
        official, official_players, official_queries, official_sources = read_bundle(args.ensemble / "official" / pool, True)
        if players != official_players:
            raise ValueError("Official/dev candidate column ordering differs")
        result["pools"][pool] = {"official_independent_prediction_statistics": coverage(official),
                                  "validation": evaluate(dev, players, queries, seeds),
                                  "validation_sources": dev_sources, "official_sources": official_sources}
        official_bundles[pool] = official, players, official_queries
    choices = []
    for exponent in EXPONENTS:
        observations = [trial["assignment"][str(exponent)] for pool in POOLS
                        for trial in result["pools"][pool]["validation"]["one_per_candidate"]["trials"]]
        choices.append({"exponent": exponent, "top1": float(np.mean([row["top1"] for row in observations])),
                        "official_score": float(np.mean([row["official_score"] for row in observations]))})
    selected = max(choices, key=lambda row: (row["top1"], row["official_score"], -row["exponent"]))
    independent = np.mean([trial["independent"]["top1"] for pool in POOLS
                           for trial in result["pools"][pool]["validation"]["one_per_candidate"]["trials"]])
    result["selection"] = {"criterion": "mean mixed-template Top-1, then official reward; smaller p breaks ties",
                           "candidates": choices, "selected": selected,
                           "independent_top1": float(independent), "top1_gain": selected["top1"] - independent,
                           "limitation": "Templates reuse the candidate holdout games used for model/fusion development; this is conditional protocol validation."}
    submission_rows = []
    for pool, (scores, players, queries) in official_bundles.items():
        assigned, weighted = assignment(scores, [q["num_games"] for q in queries], selected["exponent"])
        top = top_five(scores, assigned)
        prior = scores.argmax(1)
        order = np.argsort(-scores, axis=1, kind="stable")
        changes = []
        for i, (query, predicted) in enumerate(zip(queries, top)):
            submission_rows.append([query["question_id"], *[players[index] for index in predicted]])
            if assigned[i] != prior[i]:
                changes.append({"question_id": query["question_id"], "num_games": query["num_games"],
                                "independent_top1": players[prior[i]], "conditional_assignment": players[assigned[i]],
                                "assigned_original_rank": int(np.where(order[i] == assigned[i])[0][0] + 1),
                                "original_score_loss": float(scores[i, prior[i]] - scores[i, assigned[i]])})
        directory = args.output / pool
        directory.mkdir()
        np.save(directory / "assigned_candidate_indices.npy", assigned)
        np.save(directory / "top5_candidate_indices.npy", top)
        (directory / "players.json").write_text(json.dumps(players, indent=2) + "\n")
        (directory / "queries.json").write_text(json.dumps(queries, indent=2) + "\n")
        (directory / "changed_predictions.json").write_text(json.dumps(changes, indent=2) + "\n")
        result["pools"][pool]["official_conditional_assignment"] = {
            "changed_top1": len(changes), "assigned_unique_candidates": len(set(assigned)),
            "original_rank_of_assigned_quantiles": dict(zip(("min", "median", "max"), map(float, np.quantile(
                [np.where(order[i] == chosen)[0][0] + 1 for i, chosen in enumerate(assigned)], [0, .5, 1])))),
            "weighted_objective_loss_against_unconstrained_predictions": float((weighted.max(1) - weighted[np.arange(400), assigned]).sum())}
    if selected["top1"] > independent:
        args.submission.parent.mkdir(parents=True, exist_ok=True)
        with args.submission.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
            writer.writerows(submission_rows)
        result["submission"] = {"path": str(args.submission), "conditional_on_hypothesis": True,
                                "validation": validate(args.submission, args.archive)}
    result["top5_rule"] = "Assigned candidate first, then the four strongest original row candidates excluding it."
    result["caution"] = "This file does not establish the unknown labels or guarantee 100% accuracy; repeated-player queries can make assignment harmful."
    (args.output / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"selection": result["selection"], "submission": result.get("submission"),
                      "official_coverage": {pool: result["pools"][pool]["official_independent_prediction_statistics"]["unique_top1_candidates"] for pool in POOLS}}, indent=2))


def self_test():
    scores = np.asarray([[10., 9., 0., 0., 0.], [9.9, 0., 0., 0., 0.], [0., 0., 8., 0., 0.],
                         [0., 0., 0., 8., 0.], [0., 0., 0., 0., 8.]])
    selected, _ = assignment(scores, np.full(5, 5), 0)
    assert np.array_equal(selected, [1, 0, 2, 3, 4])
    top = top_five(scores, selected)
    assert measurement(top, selected)["top1"] == 1
    assert all(len(set(row)) == 5 for row in top)
    # Relabeling columns and permuting rows preserves the semantic assignment.
    columns, rows = np.asarray([4, 1, 3, 0, 2]), np.asarray([2, 4, 1, 0, 3])
    permuted, _ = assignment(scores[np.ix_(rows, columns)], np.full(5, 5), 0)
    assert np.array_equal(columns[permuted], selected[rows])
    null = uniform_occupancy(2, 2, 2)
    assert abs(null["log10_probability_coverage_at_least_observed"] - math.log10(.5)) < 1e-12
    print(json.dumps({"status": "PASS", "checks": ["global optimum", "top5 uniqueness", "ID/row permutation invariance", "occupancy probability"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=Path, default=Path("chal2/artifacts/ensemble"))
    parser.add_argument("--output", type=Path, default=Path("chal2/artifacts/assignment"))
    parser.add_argument("--submission", type=Path, default=Path("chal2/submission_assignment.csv"))
    parser.add_argument("--archive", type=Path, default=Path("aicup2026_player_identification_tests_20261030.zip"))
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    self_test() if arguments.self_test else run(arguments)
