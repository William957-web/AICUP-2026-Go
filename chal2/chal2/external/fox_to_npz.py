#!/usr/bin/env python3
"""Fox Go Server games (github.com/featurecat/go-dataset, 21.1 million games with player names) -> training format.

Why: 2026-11-18 scaling test - halving the number of training players costs about 0.05 of the unseen-player score, so
more named players are the lever. The competition rules allow outside public data if it is declared in the report.

Step 1, once per archive (reads the 7z stream, nothing is unpacked to disk):
  python3 fox_to_npz.py scan --archive 5d/5d.7z.001 --output parts/5d
      -> parts/5d.tokens.npy (uint16), parts/5d.offsets.npy (int64), parts/5d.keys.npy (uint64, games x 2: black, white)
  Kept: 19x19, no handicap, at least --min-moves moves, two different players. A player is stored only as a 64-bit
  hash of the name bytes; names themselves are never written.

Step 2, once:
  python3 fox_to_npz.py select --parts parts --output fox_train.npz --min-games 20 --cap 30 --max-players 100000
      -> the arrays of seq-data/train.npz: tokens, offsets, label, color (1 = the labelled player is White), hd (0),
         rank (255 = not used). Every row is one game seen from one selected player; a game between two selected
         players appears twice, once from each side.
"""
import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np

MOVE = re.compile(rb";([BW])\[([a-s])([a-s])\]")
FIELD = {name: re.compile(name + rb"\[([^\]]*)\]") for name in (b"PB", b"PW", b"SZ", b"HA")}
START = b"(;GM["


def key_of(name: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(name, digest_size=8).digest(), "little")


def records(stream, block=1 << 22):
    """Split the concatenated output of `7z x -so` into single game records."""
    rest = b""
    while True:
        data = stream.read(block)
        if not data:
            break
        pieces = (rest + data).split(START)
        rest = START + pieces[-1] if len(pieces) > 1 else pieces[0]
        for piece in pieces[1:-1]:
            yield START + piece
        if len(pieces) == 1 and len(rest) > (1 << 26):
            raise ValueError("no record boundary in 64 MB: not the expected stream")
    if rest.startswith(START):
        yield rest


def parse(record: bytes, min_moves: int):
    head = record[:600]
    black, white = FIELD[b"PB"].search(head), FIELD[b"PW"].search(head)
    if not black or not white or black.group(1) == white.group(1) or not black.group(1) or not white.group(1):
        return None
    size, handicap = FIELD[b"SZ"].search(head), FIELD[b"HA"].search(head)
    if (size and size.group(1) != b"19") or (handicap and handicap.group(1) not in (b"0", b"")):
        return None
    moves = MOVE.findall(record)
    if len(moves) < min_moves or moves[0][0] != b"B":
        return None
    tokens = np.fromiter(((x[0] - 97) * 19 + (y[0] - 97) + (361 if c == b"W" else 0) for c, x, y in moves),
                         dtype=np.uint16, count=len(moves))
    white_move = tokens >= 361
    if np.mean(white_move[1:] == white_move[:-1]) > 0.05:
        return None
    return tokens, key_of(black.group(1)), key_of(white.group(1))


def scan(a):
    started = time.time()
    process = subprocess.Popen(["7z", "x", "-so", str(a.archive)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    tokens, lengths, keys = [], [], []
    seen = dropped = 0
    for record in records(process.stdout):
        seen += 1
        parsed = parse(record, a.min_moves)
        if parsed is None:
            dropped += 1
            continue
        tokens.append(parsed[0]); lengths.append(len(parsed[0])); keys.append(parsed[1:])
    status = process.wait()
    if status != 0:
        raise SystemExit(f"7z ended with status {status} for {a.archive}")
    offsets = np.zeros(len(lengths) + 1, np.int64)
    np.cumsum(lengths, out=offsets[1:])
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(a.output) + ".tokens.npy", np.concatenate(tokens) if tokens else np.zeros(0, np.uint16))
    np.save(str(a.output) + ".offsets.npy", offsets)
    np.save(str(a.output) + ".keys.npy", np.asarray(keys, np.uint64).reshape(-1, 2))
    report = {"archive": str(a.archive), "records": seen, "kept": len(lengths), "dropped": dropped, "tokens": int(offsets[-1]),
              "seconds": round(time.time() - started, 1)}
    Path(str(a.output) + ".json").write_text(json.dumps(report) + "\n")
    print(json.dumps(report), flush=True)


def select(a):
    rng = np.random.default_rng(a.seed)
    names = sorted(p.name[:-len(".keys.npy")] for p in a.parts.glob("*.keys.npy"))
    keys = [np.load(a.parts / (n + ".keys.npy")) for n in names]
    part_of = np.concatenate([np.full(len(k), i, np.int32) for i, k in enumerate(keys)])
    local = np.concatenate([np.arange(len(k), dtype=np.int64) for k in keys])
    keys = np.concatenate(keys)                                         # games x 2
    players, inverse, count = np.unique(keys.ravel(), return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1, 2)
    eligible = np.flatnonzero((count >= a.min_games) & (count <= a.max_games_seen))
    if a.max_players and len(eligible) > a.max_players:
        eligible = np.sort(rng.choice(eligible, a.max_players, replace=False))
    label_of = np.full(len(players), -1, np.int64); label_of[eligible] = np.arange(len(eligible))
    # rows = (game, side) pairs of the selected players, at most `cap` per player
    game = np.repeat(np.arange(len(keys), dtype=np.int64), 2)
    side = np.tile(np.array([0, 1], np.uint8), len(keys))
    label = label_of[inverse.ravel()]
    keep = np.flatnonzero(label >= 0)
    order = keep[np.lexsort((rng.random(len(keep)), label[keep]))]
    lab = label[order]
    start = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1]
    rank = np.arange(len(lab)) - np.repeat(start, np.diff(np.r_[start, len(lab)]))
    rows = np.sort(order[rank < a.cap])
    offsets_by_part = [np.load(a.parts / (n + ".offsets.npy")) for n in names]
    row_part, row_local = part_of[game[rows]], local[game[rows]]
    lengths = np.zeros(len(rows), np.int64)
    for i in range(len(names)):
        mine = row_part == i
        lengths[mine] = offsets_by_part[i][row_local[mine] + 1] - offsets_by_part[i][row_local[mine]]
    out_tokens = np.empty(int(lengths.sum()), np.uint16)
    out_offsets = np.zeros(len(rows) + 1, np.int64); np.cumsum(lengths, out=out_offsets[1:])
    for i, n in enumerate(names):                                       # one part in memory at a time
        mine = np.flatnonzero(row_part == i)
        if not len(mine):
            continue
        tokens, off = np.load(a.parts / (n + ".tokens.npy"), mmap_mode="r"), offsets_by_part[i]
        for r in mine:
            g = row_local[r]
            out_tokens[out_offsets[r]:out_offsets[r + 1]] = tokens[off[g]:off[g + 1]]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, tokens=out_tokens, offsets=out_offsets, label=label[rows].astype(np.int32), color=side[rows],
             hd=np.zeros(len(rows), np.uint8), rank=np.full(len(rows), 255, np.uint8))
    per = np.bincount(label[rows])
    report = {"parts": names, "games_scanned": int(len(keys)), "distinct_players": int(len(players)),
              "players_with_min_games": int(((count >= a.min_games) & (count <= a.max_games_seen)).sum()), "players": int(len(eligible)),
              "rows": int(len(rows)), "tokens": int(out_offsets[-1]), "rows_per_player": [int(per.min()), float(np.median(per)), int(per.max())],
              "white_share": float(side[rows].mean()), "min_games": a.min_games, "cap": a.cap, "max_games_seen": a.max_games_seen,
              "seed": a.seed, "source": "Fox Go Server games, github.com/featurecat/go-dataset", "player_names_stored": False}
    Path(str(a.output) + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("scan"); s.add_argument("--archive", type=Path, required=True); s.add_argument("--output", type=Path, required=True)
    s.add_argument("--min-moves", type=int, default=40); s.set_defaults(run=scan)
    s = sub.add_parser("select"); s.add_argument("--parts", type=Path, required=True); s.add_argument("--output", type=Path, required=True)
    s.add_argument("--min-games", type=int, default=20); s.add_argument("--cap", type=int, default=30)
    s.add_argument("--max-games-seen", type=int, default=100000, help="drop accounts with more games than this in the collection (programs)")
    s.add_argument("--max-players", type=int, default=0); s.add_argument("--seed", type=int, default=20261118); s.set_defaults(run=select)
    a = p.parse_args()
    a.run(a)
