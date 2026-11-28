#!/usr/bin/env python3
"""Load dense-scan parts (written by dense_scan_remote.py) and the matching game metadata."""

from __future__ import annotations

import glob
import gzip
import json
from pathlib import Path

import numpy as np

LEVELS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_ID = {rank: index for index, rank in enumerate(LEVELS)}
FIELDS = ("logp", "entropy", "pmax", "prank", "score", "winrate")


class Dense:
    """Concatenated per-turn arrays [total_turns, profiles] plus per-game offsets."""

    def __init__(self, directory: str | Path):
        paths = sorted(glob.glob(str(Path(directory) / "part_*.npz")))
        if not paths:
            raise FileNotFoundError(f"No part_*.npz under {directory}")
        row_ids, lengths, blocks = [], [], {field: [] for field in FIELDS}
        self.profiles = None
        for path in paths:
            part = np.load(path)
            profiles = [str(name) for name in part["profiles"]]
            if self.profiles is None:
                self.profiles = profiles
            elif profiles != self.profiles:
                raise ValueError(f"Profile mismatch in {path}")
            row_ids.append(part["row_id"])
            lengths.append(part["n_turns"])
            for field in FIELDS:
                blocks[field].append(part[field])
        self.row_id = np.concatenate(row_ids)
        self.n_turns = np.concatenate(lengths).astype(np.int64)
        self.offset = np.concatenate([[0], np.cumsum(self.n_turns)])
        for field in FIELDS:
            setattr(self, field, np.concatenate(blocks[field]))
        self.index = {int(row): position for position, row in enumerate(self.row_id)}
        if len(self.index) != len(self.row_id):
            raise ValueError("Duplicate row_id across parts")

    def game(self, row_id: int, field: str = "logp") -> np.ndarray:
        position = self.index[int(row_id)]
        return getattr(self, field)[self.offset[position]:self.offset[position + 1]]

    def turn_table(self):
        """Per-turn game position and turn number, aligned with the big arrays."""
        game_position = np.repeat(np.arange(len(self.row_id)), self.n_turns)
        turn = np.arange(self.offset[-1]) - self.offset[game_position]
        return game_position, turn


def read_games(path: str | Path) -> list[dict]:
    """Game metadata without the move lists (colour of the mover is recovered from the first move + parity)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    games = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            game = json.loads(line)
            moves = game.pop("moves")
            game["n_moves"] = len(moves)
            game["mover"] = "".join(move[0] for move in moves)       # one character per turn: B / W
            game["is_pass"] = [index for index, move in enumerate(moves) if move[1].lower() == "pass"]
            games.append(game)
    return games
