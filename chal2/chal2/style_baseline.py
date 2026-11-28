#!/usr/bin/env python3
"""Evaluate anonymous-player style retrieval using candidate-only holdouts.

Official query CSVs are deliberately never opened. Each public/private pool is
handled independently, with 80 support games and 20 held-out games per player.
The four nested query sizes are correlated diagnostic observations, not 1,600
independent players. Scores are conditional on these supplied candidate pools.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from scipy.special import gammaln
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfTransformer


SIZES = (5, 10, 15, 20)
MOVE = re.compile(r";([BW])\[([a-s]{2})\]")
HD = re.compile(r"HD\[(\d+)\]")
SCORE_WEIGHTS = np.exp(-np.arange(5))


def stable_key(seed: int, value: str) -> bytes:
    return hashlib.blake2b(f"{seed}:{value}".encode(), digest_size=16).digest()


def coordinate_transforms() -> np.ndarray:
    values = np.empty((8, 361), dtype=np.int16)
    for transform in range(8):
        for loc in range(361):
            x, y = divmod(loc, 19)
            if transform >= 4:
                x = 18 - x
            for _ in range(transform % 4):
                x, y = y, 18 - x
            values[transform, loc] = x * 19 + y
    return values


TRANSFORMS = coordinate_transforms()


def parse_game(sgf: str) -> tuple[list[tuple[str, int]], int]:
    matches = MOVE.findall(sgf)
    moves = [(color, (ord(loc[0]) - 97) * 19 + ord(loc[1]) - 97)
             for color, loc in matches]
    if not moves or not sgf.startswith("(;SZ[19]"):
        raise ValueError("Unexpected SGF; this baseline requires 19x19 coordinate moves")
    return moves, int(HD.search(sgf).group(1))


def game_features(moves: list[tuple[str, int]], hd: int, canonical: bool) -> Counter:
    if canonical:
        opening = [loc for _, loc in moves[:8]]
        transform = min(range(8), key=lambda t: tuple(TRANSFORMS[t, opening]))
        locations = TRANSFORMS[transform]
        moves = [(c, int(locations[loc])) for c, loc in moves]
    features = Counter({f"hd:{hd}": 1, f"length:{len(moves) // 20}": 1})
    own = [loc for c, loc in moves if c == "B"]
    for i, loc in enumerate(own):
        x, y = divmod(loc, 19)
        phase = min(i // 12, 7)
        if i < 16:
            features[f"opening:{i}:{loc}"] += 2
        if i < 48:
            features[f"phase:{i // 8}:{loc}"] += 1
        features[f"region:{phase}:{x // 4}:{y // 4}"] += 1
        features[f"edge:{phase}:{min(x, y, 18-x, 18-y)}"] += 1
        if 0 < i < 24:
            px, py = divmod(own[i - 1], 19)
            dx, dy = x - px, y - py
            features[f"step:{i // 4}:{max(-8,min(8,dx))}:{max(-8,min(8,dy))}"] += 1
            features[f"own2:{i // 4}:{own[i - 1]}:{loc}"] += 1
    for n in (2, 3, 4):
        features[f"own_prefix:{n}:" + ",".join(map(str, own[:n]))] += 1
    for n in (2, 4, 6, 8):
        features[f"joint_prefix:{n}:" + ",".join(str(loc) for _, loc in moves[:n])] += 1
    last_white = None
    own_index = 0
    corner_moves: dict[tuple[int, int], list[str]] = defaultdict(list)
    for move_index, (color, loc) in enumerate(moves):
        x, y = divmod(loc, 19)
        if color == "W":
            last_white = loc
        else:
            if last_white is not None and own_index < 40:
                wx, wy = divmod(last_white, 19)
                features[f"reply_delta:{own_index // 8}:{max(-8,min(8,x-wx))}:{max(-8,min(8,y-wy))}"] += 1
                if own_index < 12:
                    features[f"reply_exact:{own_index // 3}:{last_white}:{loc}"] += 1
            own_index += 1
        # Corner sequences ignore interleaved moves in other corners, capturing
        # recurring local openings without requiring board replay or legality.
        if move_index < 60 and x != 9 and y != 9:
            corner = (x > 9, y > 9)
            seq = corner_moves[corner]
            if len(seq) < 8:
                seq.append(f"{color}{min(x,18-x)},{min(y,18-y)}")
                if color == "B" and 2 <= len(seq) <= 8:
                    features[f"corner_prefix:{len(seq)}:" + "/".join(seq)] += 1
    return features


def load_candidate_pool(archive: Path, pool: str) -> dict[str, list[dict]]:
    games = defaultdict(list)
    with ZipFile(archive) as z:
        with io.TextIOWrapper(z.open(f"tests/player_identification_candidates_{pool}.csv"),
                              encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["color"] != "B":
                    raise ValueError("This task's supplied candidate games must be black")
                games[row["player_id"]].append(row)
    if len(games) != 400 or any(len(g) != 100 for g in games.values()):
        raise ValueError("Expected 400 players with 100 games each")
    return dict(games)


def build_counts(games: dict, seed: int, canonical: bool, n_features: int):
    players = sorted(games)
    references, queries, query_meta, partitions = [], [], [], []
    for player_index, player in enumerate(players):
        ordered = sorted(games[player], key=lambda row: stable_key(seed, row["game_id"]))
        heldout, support = ordered[:20], ordered[20:]
        support_sgfs = {row["sgf_content"] for row in support}
        if support_sgfs.intersection(row["sgf_content"] for row in heldout):
            raise ValueError(f"SGF overlap for {player}")
        ref = Counter()
        for row in support:
            ref.update(game_features(*parse_game(row["sgf_content"]), canonical))
        references.append(ref)
        query = Counter()
        for count, row in enumerate(heldout, 1):
            query.update(game_features(*parse_game(row["sgf_content"]), canonical))
            if count in SIZES:
                queries.append(query.copy())
                query_meta.append({"true_player": player, "true_index": player_index,
                                   "num_games": count})
        partitions.append({"player_id": player,
                           "support_game_ids": [r["game_id"] for r in support],
                           "heldout_game_ids": [r["game_id"] for r in heldout]})
        if (player_index + 1) % 100 == 0:
            print(f"features canonical={canonical}: {player_index+1}/{len(players)}", flush=True)
    hasher = FeatureHasher(n_features=n_features, input_type="dict", alternate_sign=False,
                           dtype=np.float64)
    return (players, hasher.transform(references).tocsr(), hasher.transform(queries).tocsr(),
            query_meta, partitions)


def tfidf_scores(reference: sparse.csr_matrix, query: sparse.csr_matrix) -> np.ndarray:
    transformer = TfidfTransformer(sublinear_tf=True, norm="l2")
    ref = transformer.fit_transform(reference)
    return (transformer.transform(query) @ ref.T).toarray()


def dirichlet_scores(reference: sparse.csr_matrix, query: sparse.csr_matrix,
                     prior_games: float = 5.0, reference_games: float = 80.0):
    """Return smoothed multinomial and integrated Dirichlet-multinomial scores.

    Empirical-Bayes background probabilities and prior concentration use only
    the 80 support games/player. The DM score integrates the entire query token
    bag over the player's posterior. Token features overlap, so these are
    composite evidence scores, not calibrated game-generation probabilities.
    Candidate-independent multinomial constants are safely omitted.
    """
    total = np.asarray(reference.sum(axis=1)).ravel()
    background = np.asarray(reference.sum(axis=0)).ravel() + 1e-3
    background /= background.sum()
    alpha = prior_games * float(total.mean()) / reference_games
    prior = alpha * background
    ref_dense = reference.toarray()
    ref_dense += prior[None, :]
    query_total = np.asarray(query.sum(axis=1)).ravel()
    # Sparse improvement relative to the shared background cancels exactly.
    log_improvement = reference.copy()
    log_improvement.data = np.log1p(log_improvement.data / prior[log_improvement.indices])
    multinomial = (query @ log_improvement.T).toarray()
    multinomial -= query_total[:, None] * np.log(total[None, :] + alpha)
    del log_improvement
    integrated = np.empty((query.shape[0], reference.shape[0]), dtype=np.float64)
    log_norm = gammaln(total + alpha)
    for i in range(query.shape[0]):
        begin, end = query.indptr[i:i + 2]
        cols, counts = query.indices[begin:end], query.data[begin:end]
        selected = ref_dense[:, cols]
        integrated[i] = (gammaln(selected + counts[None, :]) - gammaln(selected)).sum(axis=1)
        integrated[i] += log_norm - gammaln(total + alpha + query_total[i])
        if (i + 1) % 400 == 0:
            print(f"Dirichlet-multinomial: {i+1}/{query.shape[0]}", flush=True)
    return multinomial, integrated, {"prior_games": prior_games, "alpha": alpha,
                                    "reference_games": reference_games}


def metrics(scores: np.ndarray, query_meta: list[dict]) -> dict:
    truth = np.array([q["true_index"] for q in query_meta])
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.argmax(order == truth[:, None], axis=1) + 1
    credits = np.where(ranks <= 5, np.exp(-(ranks - 1)), 0.0)
    sizes = np.array([q["num_games"] for q in query_meta])
    def describe(mask):
        return {"questions": int(mask.sum()), "top1": float((ranks[mask] == 1).mean()),
                "top5": float((ranks[mask] <= 5).mean()),
                "official_score": float(credits[mask].mean()),
                "median_true_rank": float(np.median(ranks[mask]))}
    return {"all": describe(np.ones(len(truth), dtype=bool)),
            "by_num_games": {str(n): describe(sizes == n) for n in SIZES}}


def standardize_scores(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), 1e-12)


def save_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def scoring_selfcheck():
    reference = sparse.csr_matrix([[3., 1., 0.], [0., 2., 5.]])
    query = sparse.csr_matrix([[1., 2., 0.], [0., 1., 2.]])
    multi, dm, info = dirichlet_scores(reference, query)
    total = np.asarray(reference.sum(axis=1)).ravel()
    bg = np.asarray(reference.sum(axis=0)).ravel() + 1e-3
    bg /= bg.sum()
    a = info["alpha"]
    posterior = reference.toarray() + a * bg[None, :]
    direct_multi = query.toarray() @ np.log(posterior).T
    direct_multi -= np.asarray(query.sum(axis=1)).ravel()[:, None] * np.log(total + a)[None, :]
    assert np.allclose(multi - multi[:, :1], direct_multi - direct_multi[:, :1])
    for i, counts in enumerate(query.toarray()):
        direct_dm = (gammaln(posterior + counts) - gammaln(posterior)).sum(axis=1)
        direct_dm += gammaln(total + a) - gammaln(total + a + counts.sum())
        assert np.allclose(dm[i], direct_dm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("aicup2026_player_identification_tests_20261030.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("chal2/artifacts/style-baseline"))
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--n-features", type=int, default=131072)
    parser.add_argument("--pools", nargs="+", choices=("public", "private"), default=["public", "private"])
    args = parser.parse_args()
    scoring_selfcheck()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"experiment": "candidate_only_80_20_style_baseline", "seed": args.seed,
               "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
               "n_hash_features": args.n_features, "official_queries_used": False,
               "score_formula": "exp(-(rank-1)) for rank <= 5, otherwise 0",
               "score_source": "https://www.aidea-web.tw/topic/dc0b799e-690f-4e84-a597-93e68d8ba688",
               "limitations": ["Nested query sizes share games.",
                               "Same candidate identities occur in support and held-out queries, as required by retrieval.",
                               "Candidate-only validation cannot prove official query accuracy.",
                               "Hashed tokens may collide; compound feature likelihood is not calibrated."],
               "pools": {}}
    start = time.monotonic()
    for pool in args.pools:
        pool_dir = args.output_dir / pool
        pool_dir.mkdir(exist_ok=True)
        games = load_candidate_pool(args.archive, pool)
        methods, scores_by_method = {}, {}
        for orientation in ("directional", "canonical"):
            players, reference, query, query_meta, partitions = build_counts(
                games, args.seed, orientation == "canonical", args.n_features)
            save_json(pool_dir / "partition.json", partitions)
            save_json(pool_dir / "queries.json", query_meta)
            save_json(pool_dir / "players.json", players)
            sparse.save_npz(pool_dir / f"{orientation}_support_counts.npz", reference)
            sparse.save_npz(pool_dir / f"{orientation}_query_counts.npz", query)
            scores = tfidf_scores(reference, query)
            name = f"{orientation}_tfidf"
            methods[name] = metrics(scores, query_meta)
            scores_by_method[name] = scores
            np.save(pool_dir / f"{name}_scores.npy", scores.astype(np.float32))
            print(pool, name, json.dumps(methods[name]["all"]), flush=True)
            multi, integrated, prior_info = dirichlet_scores(reference, query)
            for kind, scores in (("multinomial", multi), ("dirichlet_multinomial", integrated)):
                name = f"{orientation}_{kind}"
                methods[name] = metrics(scores, query_meta)
                methods[name]["prior"] = prior_info
                scores_by_method[name] = scores
                np.save(pool_dir / f"{name}_scores.npy", scores.astype(np.float32))
                print(pool, name, json.dumps(methods[name]["all"]), flush=True)
            summary["pools"][pool] = {"players": len(players), "support_games_per_player": 80,
                                      "heldout_games_per_player": 20, "methods": methods}
            save_json(args.output_dir / "results.json", summary)
        for kind in ("tfidf", "multinomial", "dirichlet_multinomial"):
            name = f"fixed_equal_orientation_fusion_{kind}"
            scores = (standardize_scores(scores_by_method[f"directional_{kind}"])
                      + standardize_scores(scores_by_method[f"canonical_{kind}"])) / 2
            methods[name] = metrics(scores, query_meta)
            np.save(pool_dir / f"{name}_scores.npy", scores.astype(np.float32))
            print(pool, name, json.dumps(methods[name]["all"]), flush=True)
        save_json(args.output_dir / "results.json", summary)
    summary["elapsed_seconds"] = time.monotonic() - start
    save_json(args.output_dir / "results.json", summary)
    print(json.dumps({"completed": True, "elapsed_seconds": summary["elapsed_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
