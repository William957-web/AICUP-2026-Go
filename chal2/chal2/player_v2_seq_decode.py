#!/usr/bin/env python3
"""Structure-aware decoding of the new question set.

Finding of 2026-11-15 (chal2/review/question_structure_test.py, no answers used): in both official pools the questions
of 2, 3 and 5 games never share a candidate with one another (the 300 questions come from 300 different players),
and the 100 single-game questions come from 100 different players that are drawn independently of the other sizes.
So each candidate can be the answer of at most one question among the sizes 2/3/5, and of at most one single-game
question. This module turns a score matrix into shares that respect those limits:

    share = row-normalised exp(beta * zscore(score)) * v,   v scaled down until no candidate exceeds a total of 1

separately for the block of sizes 2/3/5 and for the block of size 1. Ranking each question by its shares moves a
candidate that a stronger question already claims down the list of a weaker question.

  python3 chal2/player_v2_seq_decode.py --input <fused pool dir> --output <dir> [--beta 2.0]
reads scores.npy / players.json / queries.json and writes the decoded scores and predictions.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

GROUPS = ((2, 3, 5), (1,))


def zscore(s):
    return (s - s.mean(1, keepdims=True)) / np.maximum(s.std(1, keepdims=True), 1e-12)


def shares(scores: np.ndarray, beta: float, iterations: int = 80) -> np.ndarray:
    """Rows sum to 1, columns to at most 1."""
    z = zscore(scores)
    k = np.exp(beta * (z - z.max(1, keepdims=True)))
    v = np.ones(scores.shape[1])
    for _ in range(iterations):
        p = k * v
        p /= p.sum(1, keepdims=True)
        v = v * np.minimum(1.0, 1.0 / np.maximum(p.sum(0), 1e-12))
    p = k * v
    return p / p.sum(1, keepdims=True)


def decode(scores: np.ndarray, sizes: np.ndarray, beta: float, groups=GROUPS) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float64)
    for group in groups:
        rows = np.flatnonzero(np.isin(sizes, group))
        if len(rows):
            out[rows] = shares(scores[rows], beta)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--beta", type=float, default=2.0)
    args = p.parse_args()
    scores = np.load(args.input / "scores.npy")
    players = json.loads((args.input / "players.json").read_text())
    questions = json.loads((args.input / "queries.json").read_text())
    sizes = np.asarray([int(q["num_games"]) for q in questions])
    decoded = decode(scores, sizes, args.beta)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "scores.npy", decoded, allow_pickle=False)
    (args.output / "players.json").write_text(json.dumps(players) + "\n")
    (args.output / "queries.json").write_text(json.dumps(questions, indent=2) + "\n")
    top = np.argsort(-(decoded + 1e-9 * zscore(scores)), axis=1, kind="stable")[:, :5]      # ties (zero share) fall back to the raw score
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question_id", *[f"top_{i}" for i in range(1, 6)]])
        for row, indices in zip(questions, top):
            writer.writerow([row["question_id"], *[players[i] for i in indices]])
    changed = int((top[:, 0] != scores.argmax(1)).sum())
    (args.output / "manifest.json").write_text(json.dumps({"input": str(args.input), "beta": args.beta, "groups": [list(g) for g in GROUPS],
                                                           "top1_changed": changed, "questions": len(questions)}, indent=1) + "\n")
    print(json.dumps({"input": str(args.input), "beta": args.beta, "top1_changed": changed}))
