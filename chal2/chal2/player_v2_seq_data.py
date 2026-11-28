#!/usr/bin/env python3
"""Compact whole-game move sequences for a source-pretrained identity encoder.

Three files are written (uncompressed npz, uint16 tokens):

train.npz   every HD0/1 game of the source identities used for pretraining
            (the 6,153 classes of token-pretrain-700k; no benchmark/inner player).
dev.npz     up to DEV_CAP HD0/1 games of each development player: the 600
            discovery players and the 600 inner players. None of them is a
            training identity, so retrieval on them measures unseen players.
pools.npz   games of fixed evaluation pools: official public2/private2 and
            the benchmark-disjoint discovery/confirm files (no answers).

The sealed confirm players are excluded from train and dev. Their benchmark
files are only encoded so that one final confirmation can be scored later.

Token = point + 361 * (1 if the stone is White else 0), point = x*19+y in SGF
letter order. Passes do not occur in the released data and are skipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from player_v2_data import DatasetSource, POOLS, load_candidates, load_queries, query_games

csv.field_size_limit(10**9)
MOVE = re.compile(r";([BW])\[([a-s])([a-s])\]")
HD = re.compile(r"HD\[(\d+)\]")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
DEV_CAP = 84
SEED = 20261112


def encode(sgf: str) -> tuple[np.ndarray, int]:
    handicap = HD.search(sgf)
    hd = int(handicap.group(1)) if handicap else 0
    moves = MOVE.findall(sgf)
    tokens = np.fromiter(((ord(x) - 97) * 19 + (ord(y) - 97) + (361 if c == "W" else 0) for c, x, y in moves),
                         dtype=np.uint16, count=len(moves))
    return tokens, hd


class Store:
    def __init__(self, fields):
        self.tokens, self.lengths = [], []
        self.meta = {name: [] for name in fields}

    def add(self, tokens, **meta):
        self.tokens.append(tokens)
        self.lengths.append(len(tokens))
        for name, value in meta.items():
            self.meta[name].append(value)

    def save(self, path: Path, dtypes: dict, extra: dict | None = None):
        offsets = np.zeros(len(self.lengths) + 1, dtype=np.int64)
        np.cumsum(self.lengths, out=offsets[1:])
        arrays = {"tokens": np.concatenate(self.tokens) if self.tokens else np.zeros(0, np.uint16), "offsets": offsets}
        for name, dtype in dtypes.items():
            arrays[name] = np.asarray(self.meta[name], dtype=dtype)
        if extra:
            arrays.update(extra)
        np.savez(path, **arrays)
        return {"games": len(self.lengths), "tokens": int(offsets[-1]),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def run(args) -> None:
    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("Output directory must be empty")
    root = args.artifacts
    classes = json.loads((root / "token-pretrain-700k/source/classes.json").read_text())
    benchmark = json.loads((root / "benchmark-disjoint/manifest.json").read_text())
    discovery = {name: row["source_player_id"] for name, row in benchmark["pools"]["discovery"]["players"].items()}
    inner = json.loads((root / "token-pretrain-700k/inner/source_players.json").read_text())
    excluded = set(json.loads((root / "token-pretrain-700k/excluded_benchmark_players.json").read_text()))
    sealed = excluded - set(discovery.values())
    dev_ids = sorted(set(discovery.values())) + sorted(set(inner.values()))
    if len(dev_ids) != 1200 or len(set(dev_ids)) != 1200 or len(sealed) != 600:
        raise ValueError("Unexpected development/confirm player sets")
    if set(classes) & (set(dev_ids) | sealed):
        raise ValueError("A training identity is also a held-out player")
    dev_index = {player: index for index, player in enumerate(dev_ids)}

    train = Store(("label", "color", "hd", "rank"))
    dev_rows: dict[int, list] = {}
    scanned = skipped_hd = empty = 0
    for path in sorted(args.training.glob("train_*.csv")):
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                scanned += 1
                player = row["player_id"]
                is_class, is_dev = player in classes, player in dev_index
                if not (is_class or is_dev):
                    continue
                tokens, hd = encode(row["sgf_content"])
                if hd > 1:
                    skipped_hd += 1
                    continue
                if len(tokens) < 10:
                    empty += 1
                    continue
                color, rank = int(row["color"] == "W"), RANKS.index(row["rank"])
                if is_class:
                    train.add(tokens, label=classes[player], color=color, hd=hd, rank=rank)
                else:
                    dev_rows.setdefault(dev_index[player], []).append((tokens, color, hd, rank))
        print(path.name, scanned, round(time.time() - started, 1), flush=True)
    report = {"train": train.save(args.output / "train.npz",
                                  {"label": np.int32, "color": np.uint8, "hd": np.uint8, "rank": np.uint8})}
    counts = np.bincount(np.asarray(train.meta["label"]), minlength=len(classes))
    report["train"].update(classes=len(classes), games_per_class=[int(counts.min()), int(np.median(counts)), int(counts.max())])
    del train

    rng = np.random.default_rng(SEED)
    dev = Store(("player", "color", "hd", "rank"))
    available = []
    for index in range(len(dev_ids)):
        rows = dev_rows.get(index, [])
        available.append(len(rows))
        order = rng.permutation(len(rows))[:DEV_CAP]
        for position in order:
            tokens, color, hd, rank = rows[position]
            dev.add(tokens, player=index, color=color, hd=hd, rank=rank)
    population = np.asarray([0] * 600 + [1] * 600, dtype=np.uint8)
    report["dev"] = dev.save(args.output / "dev.npz",
                             {"player": np.int32, "color": np.uint8, "hd": np.uint8, "rank": np.uint8},
                             {"population": population})
    report["dev"].update(players=1200, populations={"0": "discovery players", "1": "inner players"}, cap=DEV_CAP,
                         available_games_per_player=[int(min(available)), int(np.median(available)), int(max(available))],
                         players_with_fewer_than_21=int(sum(n < 21 for n in available)))
    (args.output / "dev_players.json").write_text(json.dumps(dev_ids) + "\n")
    del dev, dev_rows

    pools = Store(("pool", "role", "owner", "color", "hd"))
    listing = {}
    sources = (("official_public2", DatasetSource(args.official), "public2"),
               ("official_private2", DatasetSource(args.official), "private2"),
               ("bench_discovery", DatasetSource(root / "benchmark-disjoint"), "public2"),
               ("bench_confirm", DatasetSource(root / "benchmark-disjoint"), "private2"))
    for pool_index, (name, source, key) in enumerate(sources):
        candidates = load_candidates(source, POOLS[key])
        questions = load_queries(source, POOLS[key])
        players = sorted({row["player_id"] for row in candidates})
        lookup = {player: index for index, player in enumerate(players)}
        for row in candidates:
            tokens, hd = encode(row["sgf_content"])
            pools.add(tokens, pool=pool_index, role=0, owner=lookup[row["player_id"]], color=int(row["color"] == "W"), hd=hd)
        for q_index, row in enumerate(questions):
            for sgf, color in query_games(row):
                tokens, hd = encode(sgf)
                pools.add(tokens, pool=pool_index, role=1, owner=q_index, color=int(color == "W"), hd=hd)
        listing[name] = {"index": pool_index, "players": players,
                         "questions": [{"question_id": row["question_id"], "num_games": int(row["num_games"])} for row in questions]}
    report["pools"] = pools.save(args.output / "pools.npz",
                                 {"pool": np.uint8, "role": np.uint8, "owner": np.int32, "color": np.uint8, "hd": np.uint8})
    (args.output / "pools.json").write_text(json.dumps(listing) + "\n")
    report.update(scanned_rows=scanned, skipped_handicap_2_plus=skipped_hd, skipped_short=empty,
                  sealed_confirm_players_excluded=len(sealed), seed=SEED, seconds=round(time.time() - started, 1),
                  token="point + 361*is_white; point = x*19+y", answers_read=False)
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True, help="directory with train_*.csv")
    parser.add_argument("--official", type=Path, required=True, help="official updated test ZIP")
    parser.add_argument("--artifacts", type=Path, required=True, help="chal2/artifacts/v2-20261111")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
