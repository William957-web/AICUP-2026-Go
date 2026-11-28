#!/usr/bin/env python3
"""Prepare isolated candidate-player data and exact SE-infinity action inputs.

Only the player-identification ZIP is read. Each public/private pool gets its
own 400-class vocabulary, 80/20 candidate-game split and labeled validation
questions. Official queries are kept unlabeled and out of model selection.

Preparation stores compact move lists, not millions of expanded boards. The
iter_positions API replays one game with sgfmill and yields MiniZero's 18
planes before the selected target move plus its actual action index. Rows
and action indices are bottom-first, matching the published SE Go network.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import time
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Iterator

import numpy as np


DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "aicup2026_player_identification_tests_20261030.zip"
SE_MODEL_SHA256 = "bd57272a7b88009613eeb298661ef9216082ee5f6af5e5371021755e007ecb5c"
GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
MOVE_RE = re.compile(r";([BW])\[([a-s]{2}|tt|)\]")
PROP_RE = re.compile(r"([A-Z]+)\[([^\]\\]*)\]")
QUESTION_SIZES = (5, 10, 15, 20)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(*values: object) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def parse_sgf(content: str) -> tuple[int, list[list[str]]]:
    """Parse the deliberately small published format, rejecting unsupported SGF.

    Root metadata is never supplied as a player feature. HD is retained only
    for correct rules/input interpretation. Setup stones/variations are not
    silently ignored; this particular official ZIP has neither.
    """
    text = content.strip()
    matches = list(MOVE_RE.finditer(text))
    if not text.startswith("(;") or not text.endswith(")") or not matches:
        raise ValueError("Expected one nonempty SGF main line")
    header = text[2:matches[0].start()]
    if PROP_RE.sub("", header).strip():
        raise ValueError("Unsupported root SGF syntax")
    properties = dict(PROP_RE.findall(header))
    if any(key in properties for key in ("AB", "AW", "AE", "HA", "PL")):
        raise ValueError("Setup stones/alternate starting player need an explicit adapter")
    if int(properties.get("SZ", "19")) != 19:
        raise ValueError("Only 19x19 boards are supported")
    hd = int(properties.get("HD", "0"))
    if hd not in (0, 1):
        raise ValueError("HD>=2 needs handicap and target-color correction")
    body = text[matches[0].start():-1]
    if "".join(match.group(0) for match in matches) != body:
        raise ValueError("Unexpected branches or move-node properties")
    moves: list[list[str]] = []
    for match in matches:
        color, point = match.groups()
        if point in ("", "tt"):
            location = "pass"
        else:
            x, y_from_top = ord(point[0]) - 97, ord(point[1]) - 97
            location = f"{GTP_COLUMNS[x]}{19 - y_from_top}"
        moves.append([color, location])
    return hd, moves


def action_index(location: str) -> int:
    if location == "pass":
        return 361
    if not location or location[0] not in GTP_COLUMNS:
        raise ValueError(f"Invalid GTP location {location!r}")
    x, y = GTP_COLUMNS.index(location[0]), int(location[1:]) - 1
    if not 0 <= y < 19:
        raise ValueError(f"Invalid GTP location {location!r}")
    return y * 19 + x


def sample_turns(record: dict, moves_per_game: int = 16, seed: int = 20261104,
                 epoch: int = 0) -> list[int]:
    """Sample four chronological quarters, four moves each at the default 16.

    Quarters are relative to each game's target-player move sequence, so short
    games also contribute early, middle and late decisions. No phase is filled
    by duplicated moves. A positive epoch rotates training moves reproducibly.
    """
    if moves_per_game < 1 or epoch < 0:
        raise ValueError("Invalid move count/epoch")
    eligible = [i for i, (color, location) in enumerate(record["moves"])
                if color == record["color"] and location != "pass"]
    if not eligible:
        raise ValueError(f"No target moves in {record['game_id']}")
    limit = min(moves_per_game, len(eligible))
    pieces = np.array_split(np.asarray(eligible, dtype=np.int32), 4)
    quotas = [limit // 4 + (i < limit % 4) for i in range(4)]
    chosen: list[int] = []
    for phase, (piece, quota) in enumerate(zip(pieces, quotas)):
        pool = sorted(map(int, piece), key=lambda turn: stable_key(
            seed, epoch, record["pool"], record["game_id"], phase, turn))
        chosen.extend(pool[:quota])
    if len(chosen) < limit:
        remainder = sorted(set(eligible) - set(chosen), key=lambda turn: stable_key(
            seed, epoch, record["pool"], record["game_id"], "remainder", turn))
        chosen.extend(remainder[:limit - len(chosen)])
    return sorted(chosen)


def iter_positions(record: dict, turns: list[int] | None = None) -> Iterator[tuple[np.ndarray, int, int]]:
    """Yield (uint8[18,19,19] pre-move features, action, zero-based ply).

    The current board is history[0:2]; older states follow, own/opponent planes
    interleaved. Early missing history is zero-padded. Black/white side-to-move
    planes are channels 16/17. No after-action board is used in the input.
    """
    from sgfmill import boards

    if int(record["hd"]) not in (0, 1) or record["color"] not in ("B", "W"):
        raise ValueError("Unsupported handicap/target color")
    requested = record["turns"] if turns is None else turns
    selected = set(map(int, requested))
    if len(selected) != len(requested):
        raise ValueError("Duplicate selected turns")
    if not selected or min(selected) < 0 or max(selected) >= len(record["moves"]):
        raise ValueError("Selected turns outside game")
    board = boards.Board(19)
    history: deque[np.ndarray] = deque(maxlen=8)
    count = 0
    for turn, (color, location) in enumerate(record["moves"]):
        action = action_index(location)
        point = None if action == 361 else divmod(action, 19)
        if turn in selected:
            if color != record["color"] or point is None:
                raise ValueError("Sampled action is not a non-pass target move")
            if board.get(*point) is not None:
                raise ValueError("Selected action lies on an occupied point")
            own, opponent = (1, 2) if color == "B" else (2, 1)
            features = np.zeros((18, 19, 19), dtype=np.uint8)
            for offset, state in enumerate(reversed(history)):
                features[2 * offset] = state == own
                features[2 * offset + 1] = state == opponent
            features[16 if color == "B" else 17].fill(1)
            yield features, action, turn
            count += 1
        if point is not None:
            board.play(*point, color.lower())
        state = np.zeros((19, 19), dtype=np.uint8)
        for stone_color, (row, column) in board.list_occupied_points():
            state[row, column] = 1 if stone_color == "b" else 2
        history.append(state)
    if count != len(selected):
        raise ValueError("Selected moves were not all replayed")


def read_records(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def write_records(path: Path, records: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=6, mtime=0) as compressed:
            for record in records:
                compressed.write((json.dumps(record, separators=(",", ":")) + "\n").encode())
    temporary.replace(path)
    return {"file": path.name, "games": len(records), "positions": sum(len(r["turns"]) for r in records),
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def write_csv(path: Path, rows: list[dict]) -> dict:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return {"file": path.name, "rows": len(rows), "sha256": sha256(path)}


def make_record(row: dict, pool: str, role: str, label: int, row_id: int,
                question_id: str | None, args: argparse.Namespace) -> dict:
    color = row["color"]
    if color != "B":
        raise ValueError(f"This released pool was audited as black-only, got {color}")
    hd, moves = parse_sgf(row["sgf_content"])
    record = {"row_id": row_id, "pool": pool, "role": role,
              "game_id": row["game_id"], "player_id": row.get("player_id"),
              "label": label, "question_id": question_id, "color": color, "hd": hd,
              "sgf_sha256": hashlib.sha256(row["sgf_content"].encode()).hexdigest(),
              "moves": moves}
    record["turns"] = sample_turns(record, args.moves_per_game, args.seed)
    return record


def prepare(args: argparse.Namespace) -> None:
    if not 20 <= args.holdout_games < 100:
        raise ValueError("holdout-games must be 20..99 to support official-sized questions")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    manifest = {"task": "player_identification", "source_zip": str(args.archive.resolve()),
                "source_zip_sha256": sha256(args.archive), "seed": args.seed,
                "moves_per_game": args.moves_per_game, "sampling": "equal chronological target-move quarters",
                "holdout_games_per_player": args.holdout_games,
                "se_checkpoint_sha256": SE_MODEL_SHA256,
                "plane_schema": "18 MiniZero; bottom-first; newest-first own/opponent history; actual action separate",
                "validation_protocol": "Known candidate identities; unseen games. No official query labels are used.",
                "pools": {}}
    if args.partition_dir:
        manifest["shared_partition_dir"] = str(args.partition_dir.resolve())
    row_id = 0
    all_pool_hashes: dict[str, set[str]] = {}
    with zipfile.ZipFile(args.archive) as archive:
        for pool in ("public", "private"):
            prefix = "pub" if pool == "public" else "priv"
            destination = args.output / pool
            destination.mkdir()
            by_player: dict[str, list[dict]] = defaultdict(list)
            with archive.open(f"tests/player_identification_candidates_{pool}.csv") as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
                    by_player[row["player_id"]].append(row)
            names = sorted(by_player)
            if len(names) != 400 or any(len(rows) != 100 for rows in by_player.values()):
                raise ValueError("Expected exactly 400 players x 100 candidate games")
            if any(not name.startswith(f"{prefix}_p_") for name in names):
                raise ValueError("Candidate identifier from wrong pool")
            vocabulary = {name: index for index, name in enumerate(names)}
            shared_partition = None
            if args.partition_dir:
                partition_path = args.partition_dir / pool / "partition.json"
                shared_players = json.loads((args.partition_dir / pool / "players.json").read_text())
                if names != shared_players:
                    raise ValueError("Shared style/neural class vocabularies differ")
                shared_partition = {row["player_id"]: row for row in json.loads(partition_path.read_text())}
                if set(shared_partition) != set(names):
                    raise ValueError("Shared partition player vocabulary differs")
            (destination / "classes.json").write_text(json.dumps(vocabulary, indent=2) + "\n")
            train, validation, query = [], [], []
            dev_questions, dev_all_sizes, official_questions = [], [], []
            hashes: set[str] = set()
            player_order = sorted(names, key=lambda name: stable_key(args.seed, pool, name, "question_size"))
            sizes_by_player = {name: QUESTION_SIZES[index % 4] for index, name in enumerate(player_order)}
            for name in names:
                if shared_partition is None:
                    ordered = sorted(by_player[name], key=lambda row: stable_key(args.seed, pool, name, row["game_id"]))
                else:
                    split = shared_partition[name]
                    heldout_game_ids = split["heldout_game_ids"]
                    support_game_ids = split["support_game_ids"]
                    source_lookup = {row["game_id"]: row for row in by_player[name]}
                    ordered_ids = heldout_game_ids + support_game_ids
                    if (len(heldout_game_ids) != args.holdout_games or len(ordered_ids) != 100
                            or len(set(ordered_ids)) != 100 or set(ordered_ids) != set(source_lookup)):
                        raise ValueError("Shared partition has missing, duplicate or wrongly assigned games")
                    ordered = [source_lookup[game_id] for game_id in ordered_ids]
                heldout_ids = []
                for index, source_row in enumerate(ordered):
                    role = "validation" if index < args.holdout_games else "train"
                    record = make_record(source_row, pool, role, vocabulary[name], row_id, None, args)
                    if record["sgf_sha256"] in hashes:
                        raise ValueError("Duplicate exact SGF in candidate pool")
                    hashes.add(record["sgf_sha256"])
                    (validation if role == "validation" else train).append(record)
                    if role == "validation":
                        heldout_ids.append(row_id)
                    row_id += 1
                for size in QUESTION_SIZES:
                    question = {"question_id": f"{prefix}_dev_{name}_{size}", "pool": pool,
                                "player_id": name, "label": vocabulary[name], "num_games": size,
                                "row_ids": json.dumps(heldout_ids[:size], separators=(",", ":"))}
                    dev_all_sizes.append(question)
                    if size == sizes_by_player[name]:
                        dev_questions.append(question)
            with archive.open(f"tests/player_identification_test_{pool}.csv") as raw:
                for question in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
                    qid, size = question["question_id"], int(question["num_games"])
                    if not qid.startswith(f"{prefix}_") or size not in QUESTION_SIZES:
                        raise ValueError("Unexpected official query identifier/size")
                    ids = []
                    for index in range(1, size + 1):
                        source_row = {"game_id": f"{qid}_game_{index:02d}",
                                      "color": question[f"color_{index}"],
                                      "sgf_content": question[f"sgf_{index}"]}
                        record = make_record(source_row, pool, "query", -1, row_id, qid, args)
                        if record["sgf_sha256"] in hashes:
                            raise ValueError("Official query repeats a candidate/query SGF")
                        hashes.add(record["sgf_sha256"])
                        query.append(record)
                        ids.append(row_id)
                        row_id += 1
                    official_questions.append({"question_id": qid, "pool": pool,
                                               "num_games": size, "row_ids": json.dumps(ids, separators=(",", ":"))})
            if len(official_questions) != 400 or len(query) != 5000:
                raise ValueError("Expected 400 official queries / 5000 query games per pool")
            if Counter(row["num_games"] for row in dev_questions) != {size: 100 for size in QUESTION_SIZES}:
                raise AssertionError("Validation question sizes are not balanced")
            if set(r["row_id"] for r in train) & set(r["row_id"] for r in validation):
                raise AssertionError("Train/validation overlap")
            pool_manifest = {"players": 400, "classes_sha256": sha256(destination / "classes.json"),
                             "records": {}, "questions": {}, "hd_counts": dict(Counter(str(r["hd"]) for r in train + validation + query))}
            if args.partition_dir:
                pool_manifest["shared_partition_sha256"] = sha256(args.partition_dir / pool / "partition.json")
                shared_queries = json.loads((args.partition_dir / pool / "queries.json").read_text())
                if [(row["player_id"], row["label"], row["num_games"]) for row in dev_all_sizes] != [
                        (row["true_player"], row["true_index"], row["num_games"]) for row in shared_queries]:
                    raise ValueError("Shared style/neural query order differs")
            for role, records in (("train", train), ("validation", validation), ("query", query)):
                pool_manifest["records"][role] = write_records(destination / f"{role}.jsonl.gz", records)
            for name, rows in (("validation_questions", dev_questions),
                               ("validation_all_sizes", dev_all_sizes),
                               ("official_questions", official_questions)):
                pool_manifest["questions"][name] = write_csv(destination / f"{name}.csv", rows)
            all_pool_hashes[pool] = hashes
            manifest["pools"][pool] = pool_manifest
            print(json.dumps({"pool": pool, "train": len(train), "validation": len(validation),
                              "query": len(query), "seconds": round(time.monotonic() - started, 2)}), flush=True)
    if all_pool_hashes["public"] & all_pool_hashes["private"]:
        raise ValueError("Exact SGF overlap between public/private pools")
    manifest["elapsed_seconds"] = round(time.monotonic() - started, 3)
    manifest["status"] = "complete"
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def audit(args: argparse.Namespace) -> None:
    started = time.monotonic()
    manifest = json.loads((args.input / "manifest.json").read_text())
    checked_games = positions = 0
    packed_bytes = 0
    game_reports = []
    for pool in ("public", "private"):
        for role in ("train", "validation", "query"):
            description = manifest["pools"][pool]["records"][role]
            path = args.input / pool / description["file"]
            if sha256(path) != description["sha256"]:
                raise ValueError(f"Source SHA mismatch: {path}")
            stride = max(1, description["games"] // args.games_per_role)
            sampled = 0
            for game_index, record in enumerate(read_records(path)):
                if sampled >= args.games_per_role:
                    break
                if game_index % stride:
                    continue
                sampled += 1
                samples = list(iter_positions(record))
                if [turn for _, _, turn in samples] != record["turns"]:
                    raise AssertionError("Replay did not return selected turns in order")
                for features, action, turn in samples:
                    if features.shape != (18, 19, 19) or not np.isin(features, (0, 1)).all():
                        raise AssertionError("Invalid input feature tensor")
                    if features[:2].reshape(2, -1)[:, action].any():
                        raise AssertionError("Actual target point is occupied in pre-state")
                    if record["moves"][turn][0] != "B" or not features[16].all() or features[17].any():
                        raise AssertionError("Target color/channel mismatch")
                    packed = np.packbits(features.reshape(18, -1), axis=1)
                    unpacked = np.unpackbits(packed, axis=1, count=361).reshape(18, 19, 19)
                    if not np.array_equal(features, unpacked):
                        raise AssertionError("Packed-board round trip failed")
                    packed_bytes += packed.nbytes
                checked_games += 1
                positions += len(samples)
                game_reports.append({"pool": pool, "role": role, "game_id": record["game_id"],
                                     "positions": len(samples), "first_action": samples[0][1]})
    seconds = time.monotonic() - started
    result = {"status": "pass", "games": checked_games, "positions": positions,
              "elapsed_seconds": round(seconds, 3), "positions_per_second": positions / max(seconds, 1e-9),
              "uint8_plane_bytes_per_position": 18 * 19 * 19,
              "packed_bytes_per_position": packed_bytes / max(positions, 1),
              "raw_prepared_bytes": sum(x["bytes"] for pool in manifest["pools"].values() for x in pool["records"].values()),
              "sample_games": game_reports}
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preparation = commands.add_parser("prepare")
    preparation.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    preparation.add_argument("--output", type=Path, required=True)
    preparation.add_argument("--moves-per-game", type=int, default=16)
    preparation.add_argument("--holdout-games", type=int, default=20)
    preparation.add_argument("--seed", type=int, default=20261104)
    preparation.add_argument("--partition-dir", type=Path,
                             help="Existing style-baseline directory with per-pool partition/players/queries JSON")
    checking = commands.add_parser("audit")
    checking.add_argument("--input", type=Path, required=True)
    checking.add_argument("--games-per-role", type=int, default=8)
    checking.add_argument("--output", type=Path)
    args = parser.parse_args()
    prepare(args) if args.command == "prepare" else audit(args)


if __name__ == "__main__":
    main()
