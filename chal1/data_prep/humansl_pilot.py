#!/usr/bin/env python3
"""Prepare and score a player-disjoint KataGo HumanSL rank pilot.

Prepare selects five same-color, HD0/HD1 games per player from the existing
train/dev split. Fit uses per-game log-probabilities returned by the remote
KataGo runner. The official ten rank labels are learned from training players,
not copied from HumanSL's rank names.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from rank_experiment import LEVELS, RANK_TO_ID, expected_reward_decode, official_score, softmax_numpy


GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
HD_RE = re.compile(r"HD\[(\d+)\]")
PROFILES = ("rank_11k", "rank_8k", "rank_5k", "rank_2k", "rank_1d", "rank_2d", "rank_3d", "rank_4d", "rank_5d", "rank_6d")


def stable_seed(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big")


def sgf_location_to_gtp(location: str) -> str:
    if location == "" or location == "tt":
        return "pass"
    if len(location) != 2 or any(not ("a" <= char <= "s") for char in location):
        raise ValueError(f"Unsupported SGF move: {location!r}")
    x, y = (ord(char) - ord("a") for char in location)
    return f"{GTP_COLUMNS[x]}{19-y}"


def parse_game(sgf: str, target_color: str, moves_per_game: int) -> tuple[list[list[str]], list[int]]:
    moves = [[color, sgf_location_to_gtp(location)] for color, location in MOVE_RE.findall(sgf)]
    if len(moves) < 20:
        raise ValueError(f"Only {len(moves)} moves")
    # Take target-player moves across opening and middle game, leaving the very
    # earliest forced replies and the final scoring phase out of this pilot.
    eligible = [i for i, (color, location) in enumerate(moves) if color == target_color and location != "pass" and 10 <= i <= min(len(moves) - 1, 200)]
    if len(eligible) < moves_per_game:
        raise ValueError(f"Only {len(eligible)} eligible target moves")
    positions = np.linspace(0, len(eligible) - 1, moves_per_game)
    turns = sorted({eligible[int(round(position))] for position in positions})
    if len(turns) != moves_per_game:
        raise AssertionError("Target-turn sampling generated duplicate turns")
    return moves, turns


def candidate_groups(manifest: pd.DataFrame, split: str, rank: str, seed: int, target: int) -> list[tuple[str, str, list[tuple[int, str, str]]]]:
    part = manifest.loc[(manifest["split"] == split) & (manifest["rank"] == rank)]
    candidates = []
    for player, group in part.groupby("player_id", sort=True):
        by_color = [(color, rows) for color, rows in group.groupby("color", sort=True) if len(rows) >= 20]
        if not by_color:
            continue
        color, rows = max(by_color, key=lambda item: (len(item[1]), item[0]))
        entries = [(int(row.row_id), str(row.source_file), str(row.game_id)) for row in rows.itertuples(index=False)]
        random.Random(stable_seed(f"{seed}:{split}:{rank}:{player}:{color}")).shuffle(entries)
        candidates.append((str(player), str(color), entries[:20]))
    candidates.sort(key=lambda item: stable_seed(f"{seed}:{split}:{rank}:{item[0]}"))
    if len(candidates) < target:
        raise RuntimeError(f"Only {len(candidates)} eligible {split}/{rank} players, need {target}")
    return candidates[:target]


def prepare(args: argparse.Namespace) -> None:
    manifest = pd.read_csv(
        args.artifact_root / "manifests/split_manifest.csv.gz",
        usecols=["row_id", "source_file", "player_id", "game_id", "rank", "color", "split"],
    )
    reserve = {"train": args.train_players_per_rank + 5, "dev": args.dev_players_per_rank + 3}
    selected_groups: dict[tuple[str, str], list[tuple[str, str, list[tuple[int, str, str]]]]] = {}
    wanted: dict[str, dict[str, tuple[int, str, str, str]]] = defaultdict(dict)
    for split, target in reserve.items():
        for rank in LEVELS:
            groups = candidate_groups(manifest, split, rank, args.seed, target)
            selected_groups[(split, rank)] = groups
            for player, color, entries in groups:
                for row_id, source_file, game_id in entries:
                    wanted[source_file][game_id] = (row_id, split, player, color)

    found: dict[int, tuple[int, str, list[list[str]], list[int]]] = {}
    skipped = defaultdict(int)
    for rank in LEVELS:
        filename = f"train_{rank}.csv"
        with (args.v11_csv_dir / filename).open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                item = wanted[filename].get(str(row["game_id"]))
                if item is None:
                    continue
                row_id, split, player, target_color = item
                match = HD_RE.search(row["sgf_content"])
                if not match:
                    skipped["missing_hd"] += 1
                    continue
                hd = int(match.group(1))
                if hd not in (0, 1):
                    skipped["hd_ge_2"] += 1
                    continue
                if row["player_id"] != player or row["color"] != target_color or row["rank"] != rank:
                    raise ValueError(f"Manifest mismatch at {filename}/{row['game_id']}")
                try:
                    moves, turns = parse_game(row["sgf_content"], target_color, args.moves_per_game)
                except ValueError:
                    skipped["invalid_moves"] += 1
                    continue
                found[row_id] = (hd, rank, moves, turns)

    games = []
    for split, target in (("train", args.train_players_per_rank), ("dev", args.dev_players_per_rank)):
        for rank in LEVELS:
            accepted = 0
            for player, color, entries in selected_groups[(split, rank)]:
                available = [(row_id, found[row_id]) for row_id, _, _ in entries if row_id in found]
                if len(available) < args.games_per_player:
                    skipped["player_too_few_valid"] += 1
                    continue
                for row_id, (hd, _, moves, turns) in available[:args.games_per_player]:
                    games.append({
                        "row_id": row_id,
                        "split": split,
                        "rank": rank,
                        "player_id": player,
                        "color": color,
                        "hd": hd,
                        "moves": moves,
                        "turns": turns,
                    })
                accepted += 1
                if accepted == target:
                    break
            if accepted != target:
                raise RuntimeError(f"Only {accepted}/{target} valid {split}/{rank} players")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "games.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for game in games:
            handle.write(json.dumps(game, separators=(",", ":")) + "\n")
    summary = {
        "games": len(games),
        "players": len({(game["split"], game["player_id"]) for game in games}),
        "by_split_rank": {split: {rank: sum(game["split"] == split and game["rank"] == rank for game in games) for rank in LEVELS} for split in ("train", "dev")},
        "moves_per_game": args.moves_per_game,
        "games_per_player": args.games_per_player,
        "source": str(args.v11_csv_dir),
        "profiles": PROFILES,
        "skipped": dict(skipped),
        "games_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.output_dir / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def fit(args: argparse.Namespace) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import joblib

    games = [json.loads(line) for line in (args.input_dir / "games.jsonl").read_text().splitlines()]
    features = pd.read_csv(args.input_dir / "features.csv")
    feature_cols = [f"logp_{profile}" for profile in PROFILES]
    missing = [column for column in feature_cols if column not in features.columns]
    if missing:
        raise ValueError(f"Missing HumanSL features: {missing}")
    metadata = pd.DataFrame([{key: game[key] for key in ("row_id", "split", "rank", "player_id", "color", "hd")} for game in games])
    merged = metadata.merge(features[["row_id", *feature_cols]], on="row_id", validate="one_to_one")
    if len(merged) != len(games):
        raise RuntimeError(f"Incomplete features: {len(merged)}/{len(games)}")
    train, dev = (merged.loc[merged["split"] == split].copy() for split in ("train", "dev"))
    if set(train["player_id"]) & set(dev["player_id"]):
        raise AssertionError("Player leakage")
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))
    clf.fit(train[feature_cols].to_numpy(), train["rank"].to_numpy())
    probabilities = clf.predict_proba(dev[feature_cols].to_numpy())
    class_to_index = {str(label): index for index, label in enumerate(clf.classes_)}
    ordered = probabilities[:, [class_to_index[rank] for rank in LEVELS]]
    dev = dev.assign(pred_game=np.asarray(LEVELS)[ordered.argmax(axis=1)])
    dev["probabilities"] = list(ordered)

    question_rows = []
    for (player, color, rank), group in dev.groupby(["player_id", "color", "rank"], sort=True):
        if len(group) != args.games_per_player:
            raise AssertionError(f"Expected {args.games_per_player} dev games for {player}")
        question_probs = np.stack(group["probabilities"].tolist()).mean(axis=0)
        raw_id = int(question_probs.argmax())
        reward_id = int(expected_reward_decode(question_probs[None, :])[0])
        question_rows.append({
            "player_id": player,
            "color": color,
            "rank": rank,
            "row_ids": json.dumps(group["row_id"].astype(int).tolist()),
            "prediction_argmax": LEVELS[raw_id],
            "prediction_reward": LEVELS[reward_id],
            **{f"p_{label}": float(question_probs[i]) for i, label in enumerate(LEVELS)},
        })
    questions = pd.DataFrame(question_rows)
    truth = questions["rank"].map(RANK_TO_ID).to_numpy()
    argmax_pred = questions["prediction_argmax"].map(RANK_TO_ID).to_numpy()
    reward_pred = questions["prediction_reward"].map(RANK_TO_ID).to_numpy()
    result = {
        "train_games": len(train),
        "dev_games": len(dev),
        "dev_questions": len(questions),
        "dev_players": int(dev["player_id"].nunique()),
        "human_argmax_official_score": official_score(truth, argmax_pred),
        "human_argmax_exact": float((truth == argmax_pred).mean()),
        "human_reward_official_score": official_score(truth, reward_pred),
        "human_reward_exact": float((truth == reward_pred).mean()),
    }
    if args.artifact_root:
        with np.load(args.artifact_root / "runs/b00/logits_dev.npz") as payload:
            index = {int(row_id): i for i, row_id in enumerate(payload["row_ids"])}
            logits = payload["logits"]
        b00_predictions = []
        for row in question_rows:
            selected = logits[[index[int(row_id)] for row_id in json.loads(row["row_ids"])]]
            probs = softmax_numpy(selected.mean(axis=0, keepdims=True), 3.0)
            b00_predictions.append(int(expected_reward_decode(probs)[0]))
        result["b00_on_same_questions_official_score"] = official_score(truth, b00_predictions)
        result["b00_on_same_questions_exact"] = float((truth == np.asarray(b00_predictions)).mean())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, args.output_dir / "calibrator.joblib")
    questions.to_csv(args.output_dir / "dev_questions.csv", index=False)
    (args.output_dir / "fit_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    current = sub.add_parser("prepare")
    current.add_argument("--artifact-root", type=Path, required=True)
    current.add_argument("--v11-csv-dir", type=Path, required=True)
    current.add_argument("--output-dir", type=Path, required=True)
    current.add_argument("--seed", type=int, default=20261104)
    current.add_argument("--train-players-per-rank", type=int, default=10)
    current.add_argument("--dev-players-per-rank", type=int, default=3)
    current.add_argument("--games-per-player", type=int, default=5)
    current.add_argument("--moves-per-game", type=int, default=8)
    current.set_defaults(func=prepare)
    current = sub.add_parser("fit")
    current.add_argument("--input-dir", type=Path, required=True)
    current.add_argument("--output-dir", type=Path, required=True)
    current.add_argument("--artifact-root", type=Path)
    current.add_argument("--games-per-player", type=int, default=5)
    current.set_defaults(func=fit)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
