#!/usr/bin/env python3
"""Build extra labelled calibration games for the dense scan from the training CSVs.

Two groups of (player, colour) pairs, balanced over the ten ranks and disjoint from players already scanned:
  A  pairs with >= 20 HD0/HD1 games: 20 random games each (can form questions of every size)
  B  pairs with 5..19 such games: all their games (low-activity players, closer to what small questions may be)
Output: one or more games_XX.jsonl.gz files (each below the 16 MB Colab upload limit) plus a manifest.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

LEVELS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
HD_RE = re.compile(r"HD\[(\d+)\]")
csv.field_size_limit(10**9)


def sgf_location_to_gtp(location: str) -> str:
    if location == "" or location == "tt":
        return "pass"
    if len(location) != 2 or any(not ("a" <= char <= "s") for char in location):
        raise ValueError(f"Unsupported SGF move: {location!r}")
    x, y = (ord(char) - ord("a") for char in location)
    return f"{GTP_COLUMNS[x]}{19 - y}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, required=True, help="directory with train_<RANK>.csv")
    parser.add_argument("--exclude-games", type=Path, action="append", default=[], help="games.jsonl.gz whose players are skipped")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs-a", type=int, default=100, help="pairs per rank with >= 20 games")
    parser.add_argument("--pairs-b", type=int, default=100, help="pairs per rank with 5..19 games")
    parser.add_argument("--games-per-file", type=int, default=10000)
    parser.add_argument("--first-row-id", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=20261111)
    args = parser.parse_args()

    excluded = set()
    for path in args.exclude_games:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    excluded.add(json.loads(line)["player_id"])
    rng = np.random.default_rng(args.seed)
    selected, summary = [], defaultdict(dict)
    for rank in LEVELS:
        by_pair = defaultdict(list)
        with (args.csv_dir / f"train_{rank}.csv").open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                if row["player_id"] in excluded:
                    continue
                sgf = row["sgf_content"]
                match = HD_RE.search(sgf)
                if not match or int(match.group(1)) > 1 or sgf.count(";") - 1 < 20:
                    continue
                by_pair[(row["player_id"], row["color"])].append((row["game_id"], int(match.group(1)), sgf))
        # one colour per player (the one with more games), so a person never appears in two pairs
        best = {}
        for (player, colour), games in by_pair.items():
            if player not in best or len(games) > len(by_pair[(player, best[player])]):
                best[player] = colour
        pairs = sorted((player, colour) for player, colour in best.items())
        group_a = [pair for pair in pairs if len(by_pair[pair]) >= 20]
        group_b = [pair for pair in pairs if 5 <= len(by_pair[pair]) < 20]
        chosen_a = [group_a[i] for i in rng.choice(len(group_a), min(args.pairs_a, len(group_a)), replace=False)]
        chosen_b = [group_b[i] for i in rng.choice(len(group_b), min(args.pairs_b, len(group_b)), replace=False)]
        summary[rank] = {"eligible_a": len(group_a), "eligible_b": len(group_b), "chosen_a": len(chosen_a), "chosen_b": len(chosen_b)}
        for group, chosen in (("A", chosen_a), ("B", chosen_b)):
            for player, colour in chosen:
                games = by_pair[(player, colour)]
                order = rng.permutation(len(games))[:20]
                for index in order:
                    game_id, hd, sgf = games[index]
                    try:
                        moves = [[c, sgf_location_to_gtp(location)] for c, location in MOVE_RE.findall(sgf)]
                    except ValueError:
                        continue
                    selected.append({"split": f"calib{group}", "rank": rank, "player_id": player, "color": colour,
                                     "hd": hd, "game_id": game_id, "moves": moves})
        print(rank, summary[rank], flush=True)
    # interleave ranks so every output file is balanced, then number the rows
    order = rng.permutation(len(selected))
    selected = [selected[i] for i in order]
    for offset, game in enumerate(selected):
        game["row_id"] = args.first_row_id + offset
    args.out.mkdir(parents=True, exist_ok=True)
    files = []
    for part, start in enumerate(range(0, len(selected), args.games_per_file)):
        path = args.out / f"games_{part:02d}.jsonl.gz"
        with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as packed:
            for game in selected[start:start + args.games_per_file]:
                packed.write((json.dumps(game, separators=(",", ":")) + "\n").encode())
        size = path.stat().st_size
        if size >= 16 * 1024 * 1024:
            raise RuntimeError(f"{path} is {size} bytes; lower --games-per-file")
        files.append({"path": path.name, "games": len(selected[start:start + args.games_per_file]), "bytes": size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = {"seed": args.seed, "games": len(selected), "players": len({game["player_id"] for game in selected}),
                "turns": sum(len(game["moves"]) for game in selected), "by_rank": summary, "files": files,
                "excluded_players": len(excluded)}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "by_rank"}, indent=2))


if __name__ == "__main__":
    main()
