#!/usr/bin/env python3
"""Build a balanced, same-color 20-game AICUP rank cohort from v1.1.

The fixed player-disjoint campaign split is preserved. Forty train players and
ten sealed players per rank contribute twenty different HD0/HD1 games each.
Half the players in every rank/split use B and half W. Nested 5/10/15/20-game
questions reuse each player's first N games, matching the official test sizes.

The compressed JSONL is compatible with HumanSL and SE-infinity extraction
after running cohort_remote_preflight.py on the Colab session.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from humansl_pilot import HD_RE, LEVELS, parse_game, stable_seed


EXPECTED_V11_SHA256 = "e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e"
QUESTION_SIZES = (5, 10, 15, 20)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_groups(
    manifest: pd.DataFrame,
    split: str,
    rank: str,
    colour: str,
    seed: int,
    target: int,
    minimum_raw_games: int,
    candidate_games: int,
) -> list[tuple[str, list[tuple[int, str, str]]]]:
    part = manifest.loc[
        (manifest["split"] == split)
        & (manifest["rank"] == rank)
        & (manifest["color"] == colour)
    ]
    groups = []
    for player, rows in part.groupby("player_id", sort=True):
        if len(rows) < minimum_raw_games:
            continue
        entries = [
            (int(row.row_id), str(row.source_file), str(row.game_id))
            for row in rows.itertuples(index=False)
        ]
        random.Random(stable_seed(f"{seed}:{split}:{rank}:{colour}:{player}:rows")).shuffle(entries)
        groups.append((str(player), entries[:candidate_games]))
    groups.sort(key=lambda item: stable_seed(f"{seed}:{split}:{rank}:{colour}:{item[0]}:players"))
    # Keep enough spares for HD>=2 and players who qualify in both colors.
    reserve = 20 if split == "train" else 12
    if len(groups) < target:
        raise RuntimeError(f"Only {len(groups)} eligible raw groups for {split}/{rank}/{colour}")
    return groups[: target + reserve]


def load_selected_games(
    csv_dir: Path,
    selected_groups: dict[tuple[str, str, str], list[tuple[str, list[tuple[int, str, str]]]]],
    moves_per_game: int,
) -> tuple[dict[int, dict], Counter]:
    wanted: dict[str, dict[str, tuple[int, str, str, str, str]]] = defaultdict(dict)
    for (split, rank, colour), groups in selected_groups.items():
        for player, entries in groups:
            for row_id, filename, game_id in entries:
                if game_id in wanted[filename]:
                    raise ValueError(f"Duplicate {filename}/{game_id} in candidate lookup")
                wanted[filename][game_id] = (row_id, split, rank, player, colour)

    valid: dict[int, dict] = {}
    skipped = Counter()
    for rank in LEVELS:
        filename = f"train_{rank}.csv"
        path = csv_dir / filename
        if not path.exists():
            raise FileNotFoundError(path)
        lookup = wanted[filename]
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                expected = lookup.get(str(row["game_id"]))
                if expected is None:
                    continue
                row_id, split, expected_rank, player, colour = expected
                if (str(row["player_id"]), str(row["rank"]), str(row["color"])) != (player, expected_rank, colour):
                    raise ValueError(f"Manifest/data mismatch in {filename}/{row['game_id']}")
                match = HD_RE.search(row["sgf_content"])
                if match is None:
                    skipped["missing_hd"] += 1
                    continue
                hd = int(match.group(1))
                if hd not in (0, 1):
                    skipped["hd_ge_2"] += 1
                    continue
                try:
                    moves, turns = parse_game(row["sgf_content"], colour, moves_per_game)
                except ValueError:
                    skipped["invalid_moves"] += 1
                    continue
                valid[row_id] = {
                    "row_id": row_id,
                    "split": split,
                    "rank": expected_rank,
                    "player_id": player,
                    "color": colour,
                    "hd": hd,
                    "moves": moves,
                    "turns": turns,
                }
    return valid, skipped


def choose_games(
    selected_groups: dict[tuple[str, str, str], list[tuple[str, list[tuple[int, str, str]]]]],
    valid: dict[int, dict],
    train_players_per_rank: int,
    sealed_players_per_rank: int,
    games_per_player: int,
) -> tuple[list[dict], list[dict]]:
    all_games: list[dict] = []
    questions: list[dict] = []
    players_by_split: dict[str, set[str]] = {"train": set(), "sealed": set()}
    for split, players_per_rank in (("train", train_players_per_rank), ("sealed", sealed_players_per_rank)):
        if players_per_rank % 2:
            raise ValueError("players_per_rank must be even for B/W balance")
        target_per_colour = players_per_rank // 2
        for rank in LEVELS:
            used_within_rank: set[str] = set()
            for colour in ("B", "W"):
                accepted = 0
                for player, entries in selected_groups[(split, rank, colour)]:
                    if player in used_within_rank:
                        continue
                    available = [valid[row_id] for row_id, _, _ in entries if row_id in valid]
                    if len(available) < games_per_player:
                        continue
                    chosen = available[:games_per_player]
                    if any(game["color"] != colour or game["rank"] != rank or game["split"] != split for game in chosen):
                        raise AssertionError("Selected game metadata mismatch")
                    row_ids = [game["row_id"] for game in chosen]
                    all_games.extend(chosen)
                    for size in QUESTION_SIZES:
                        questions.append({
                            "question_id": f"cohort20_{split}_{len(questions):04d}",
                            "split": split,
                            "player_id": player,
                            "true_rank": rank,
                            "target_color": colour,
                            "num_games": size,
                            "row_ids": json.dumps(row_ids[:size]),
                        })
                    used_within_rank.add(player)
                    players_by_split[split].add(player)
                    accepted += 1
                    if accepted == target_per_colour:
                        break
                if accepted != target_per_colour:
                    raise RuntimeError(f"Only {accepted}/{target_per_colour} players for {split}/{rank}/{colour}")
    if players_by_split["train"] & players_by_split["sealed"]:
        raise AssertionError("Cohort player leakage")
    if len({game["row_id"] for game in all_games}) != len(all_games):
        raise AssertionError("Cohort row reuse across players")
    return all_games, questions


def build(args: argparse.Namespace) -> None:
    observed_archive_sha = sha256(args.v11_archive)
    if observed_archive_sha != EXPECTED_V11_SHA256:
        raise RuntimeError(f"Unexpected v1.1 archive SHA-256: {observed_archive_sha}")
    manifest_path = args.artifact_root / "manifests/split_manifest.csv.gz"
    manifest = pd.read_csv(
        manifest_path,
        usecols=["row_id", "source_file", "player_id", "game_id", "rank", "color", "split"],
        dtype={name: "string" for name in ("source_file", "player_id", "game_id", "rank", "color", "split")},
    )
    if manifest["row_id"].duplicated().any():
        raise AssertionError("Split manifest has duplicate row IDs")
    if manifest.groupby("player_id")["split"].nunique().max() != 1:
        raise AssertionError("Source split manifest has cross-split players")

    selected_groups = {}
    for split, total in (("train", args.train_players_per_rank), ("sealed", args.sealed_players_per_rank)):
        for rank in LEVELS:
            for colour in ("B", "W"):
                selected_groups[(split, rank, colour)] = candidate_groups(
                    manifest, split, rank, colour, args.seed, total // 2,
                    args.minimum_raw_games, args.candidate_games,
                )
    valid, skipped = load_selected_games(args.v11_csv_dir, selected_groups, args.moves_per_game)
    games, questions = choose_games(
        selected_groups, valid, args.train_players_per_rank,
        args.sealed_players_per_rank, args.games_per_player,
    )
    expected_games = (args.train_players_per_rank + args.sealed_players_per_rank) * len(LEVELS) * args.games_per_player
    if len(games) != expected_games:
        raise AssertionError(f"Expected {expected_games} games, found {len(games)}")
    by_split = Counter(game["split"] for game in games)
    if by_split != {"train": args.train_players_per_rank * len(LEVELS) * args.games_per_player,
                    "sealed": args.sealed_players_per_rank * len(LEVELS) * args.games_per_player}:
        raise AssertionError(f"Wrong split counts: {by_split}")
    old_dev_players = set(manifest.loc[manifest["split"] == "dev", "player_id"].astype(str))
    if any(game["player_id"] in old_dev_players for game in games):
        raise AssertionError("Cohort contains old dev player")
    if any(len(game["turns"]) != args.moves_per_game for game in games):
        raise AssertionError("Wrong selected target move count")
    if any(game["moves"][turn][0] != game["color"] for game in games for turn in game["turns"]):
        raise AssertionError("Target player/color mismatch")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = args.output_dir / "games.jsonl.gz"
    with archive_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as compressed:
            for game in games:
                compressed.write((json.dumps(game, separators=(",", ":")) + "\n").encode())
    if archive_path.stat().st_size >= 16 * 1024 * 1024:
        raise RuntimeError(f"Compressed cohort exceeds one Colab CLI upload: {archive_path.stat().st_size}")
    questions_path = args.output_dir / "questions.csv"
    pd.DataFrame(questions).to_csv(questions_path, index=False)
    summary = {
        "experiment": "aicup_20game_balanced_cohort",
        "seed": args.seed,
        "games_per_player": args.games_per_player,
        "moves_per_game": args.moves_per_game,
        "question_sizes": list(QUESTION_SIZES),
        "games": len(games),
        "target_turns": sum(len(game["turns"]) for game in games),
        "players": {split: len({g["player_id"] for g in games if g["split"] == split}) for split in ("train", "sealed")},
        "by_split_rank_color": {
            split: {rank: {colour: sum(g["split"] == split and g["rank"] == rank and g["color"] == colour for g in games)
                           for colour in ("B", "W")} for rank in LEVELS}
            for split in ("train", "sealed")
        },
        "questions": {split: sum(q["split"] == split for q in questions) for split in ("train", "sealed")},
        "skipped_candidates": dict(skipped),
        "source_v11_archive_sha256": observed_archive_sha,
        "source_split_manifest_sha256": sha256(manifest_path),
        "gzip_sha256": sha256(archive_path),
        "gzip_bytes": archive_path.stat().st_size,
        "questions_sha256": sha256(questions_path),
        "questions_bytes": questions_path.stat().st_size,
    }
    (args.output_dir / "cohort_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--v11-csv-dir", type=Path, required=True)
    parser.add_argument("--v11-archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--train-players-per-rank", type=int, default=40)
    parser.add_argument("--sealed-players-per-rank", type=int, default=10)
    parser.add_argument("--games-per-player", type=int, default=20)
    parser.add_argument("--moves-per-game", type=int, default=8)
    parser.add_argument("--minimum-raw-games", type=int, default=30)
    parser.add_argument("--candidate-games", type=int, default=30)
    args = parser.parse_args()
    if args.games_per_player < max(QUESTION_SIZES):
        raise ValueError("Cohort must have at least 20 distinct games per player")
    if args.candidate_games < args.games_per_player or args.minimum_raw_games < args.candidate_games:
        raise ValueError("Need minimum_raw_games >= candidate_games >= games_per_player")
    build(args)


if __name__ == "__main__":
    main()
