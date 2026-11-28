#!/usr/bin/env python3
"""AICUP 2026 rank-prediction experiment runner.

The runner deliberately keeps model selection and the sealed exam separate:

* train: player/fingerprint-disjoint training rows;
* dev: checkpoint selection, aggregation choice, and temperature fitting;
* sealed: evaluated once after all choices are frozen.

B00 uses the official network, 500 black/white history planes, AdamW, and five
epochs.  R1 keeps the same backbone and training sample budget, but adds the
shared data/training fixes plus R01 (self/opponent planes and a colour plane)
and metric-aware/ordinal auxiliary losses aligned with the official
adjacent-rank credit. R02 and R03 are evaluated from saved per-game logits and
do not trigger extra full training runs.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_TO_ID = {rank: i for i, rank in enumerate(LEVELS)}
ID_TO_RANK = dict(enumerate(LEVELS))
OFFICIAL_NEIGHBOUR_CREDIT = math.exp(-1.0)
TUTORIAL_URL = "https://github.com/AILAB-NDHU/AICup-2026-Tutorial.git"
DATASET_URL = "https://github.com/AILAB-NDHU/aicup2026-go-dataset.git"
DATASET_ARCHIVE_URL = (
    "https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/"
    "v1.0/aicup2026_go_training.tar.xz"
)
DATASET_ARCHIVE_SHA256 = "959ebc602b9638d665cb063a6269e0d5aef73956b77913e725763eb335ced94b"
OFFICIAL_TUTORIAL_COMMIT = "359e06fcaf811f9e87179f12f71425dd18dbabd1"


def utc_stamp() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def stable_unit_interval(value: str, seed: int) -> float:
    raw = hashlib.blake2b(
        f"{seed}:{value}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(raw, "big") / float(2**64)


def fingerprint_sgf(value: str) -> str:
    return hashlib.blake2b(value.encode("utf-8"), digest_size=16).hexdigest()


def install_missing_runtime_packages() -> None:
    required = {"sgfmill": "sgfmill>=1.1.1"}
    missing = [spec for module, spec in required.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", *missing], check=True
        )


def clone_if_missing(url: str, destination: Path, commit: str | None = None) -> None:
    if (destination / ".git").exists():
        return
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError(f"Refusing to clone over non-empty {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", url, str(destination)], check=True)
    if commit:
        # The pinned commit is currently main's official baseline.  If a future
        # shallow clone no longer contains it, fetch exactly that object.
        try:
            subprocess.run(
                ["git", "-C", str(destination), "checkout", "--detach", commit], check=True
            )
        except subprocess.CalledProcessError:
            subprocess.run(
                ["git", "-C", str(destination), "fetch", "--depth", "1", "origin", commit],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(destination), "checkout", "--detach", commit], check=True
            )


def download_file(url: str, destination: Path) -> None:
    import urllib.request

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    request = urllib.request.Request(url, headers={"User-Agent": "aicup-rank-runner/1.0"})
    downloaded = 0
    started = time.time()
    with urllib.request.urlopen(request, timeout=60) as response, temporary.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        while True:
            block = response.read(8 * 1024 * 1024)
            if not block:
                break
            output.write(block)
            downloaded += len(block)
            print(
                f"dataset download {downloaded / 1e6:.1f}/"
                f"{total / 1e6:.1f} MB, {(time.time() - started):.0f}s",
                flush=True,
            )
    temporary.replace(destination)


def extract_dataset_archive(archive_path: Path, dataset_dir: Path) -> None:
    root = dataset_dir.resolve()
    with tarfile.open(archive_path, "r:xz") as archive:
        for member in archive.getmembers():
            target = (dataset_dir / member.name).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"Unsafe path in dataset archive: {member.name}")
            if member.issym() or member.islnk():
                raise RuntimeError(f"Links are not allowed in dataset archive: {member.name}")
        try:
            archive.extractall(dataset_dir, filter="data")
        except TypeError:  # Python < 3.12
            archive.extractall(dataset_dir)


def bootstrap(work_dir: Path, dataset_dir: Path | None) -> Path:
    install_missing_runtime_packages()
    tutorial_dir = work_dir / "sources" / "tutorial"
    clone_if_missing(TUTORIAL_URL, tutorial_dir, OFFICIAL_TUTORIAL_COMMIT)
    if dataset_dir is None:
        dataset_dir = work_dir / "sources" / "dataset"
        clone_if_missing(DATASET_URL, dataset_dir)
        try:
            find_training_csvs(dataset_dir)
        except FileNotFoundError:
            archive_path = work_dir / "sources" / "aicup2026_go_training.tar.xz"
            if not archive_path.exists():
                download_file(DATASET_ARCHIVE_URL, archive_path)
            observed = sha256_file(archive_path)
            if observed != DATASET_ARCHIVE_SHA256:
                raise RuntimeError(
                    "Dataset archive SHA-256 mismatch: "
                    f"expected {DATASET_ARCHIVE_SHA256}, observed {observed}"
                )
            extract_dataset_archive(archive_path, dataset_dir)
            find_training_csvs(dataset_dir)
        atomic_json(
            work_dir / "sources" / "dataset_source.json",
            {
                "repository": DATASET_URL,
                "release_asset": DATASET_ARCHIVE_URL,
                "release_tag": "v1.0",
                "archive_sha256": DATASET_ARCHIVE_SHA256,
                "archive_path": str(work_dir / "sources" / "aicup2026_go_training.tar.xz"),
                "recorded_at": utc_stamp(),
            },
        )
    return dataset_dir


def find_training_csvs(dataset_dir: Path) -> list[Path]:
    candidates = sorted(dataset_dir.rglob("train_*.csv"))
    # Prefer the canonical ten rank files and ignore samples/copies.
    by_level: dict[str, list[Path]] = defaultdict(list)
    for path in candidates:
        match = re.fullmatch(r"train_(D|C|B|A|1D|2D|3D|4D|5D|6D)\.csv", path.name)
        if match:
            by_level[match.group(1)].append(path)
    paths: list[Path] = []
    for level in LEVELS:
        options = by_level.get(level, [])
        if not options:
            raise FileNotFoundError(f"Missing train_{level}.csv under {dataset_dir}")
        options.sort(key=lambda p: ("training" not in p.parts, len(p.parts), str(p)))
        paths.append(options[0])
    return paths


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        parent = self.parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1


def load_raw_frame(csv_paths: Sequence[Path]):
    import pandas as pd

    pieces = []
    for path in csv_paths:
        frame = pd.read_csv(path)
        missing = {"player_id", "game_id", "rank", "color", "sgf_content"} - set(frame)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        frame = frame[["player_id", "game_id", "rank", "color", "sgf_content"]].copy()
        frame["source_file"] = path.name
        pieces.append(frame)
    df = pd.concat(pieces, ignore_index=True)
    df["player_id"] = df["player_id"].astype(str)
    df["game_id"] = df["game_id"].astype(str)
    df["rank"] = df["rank"].astype(str).str.upper()
    df["color"] = df["color"].astype(str).str.upper()
    df["sgf_content"] = df["sgf_content"].fillna("").astype(str)
    unknown = sorted(set(df["rank"]) - set(LEVELS))
    if unknown:
        raise ValueError(f"Unknown rank labels: {unknown}")
    bad_colours = sorted(set(df["color"]) - {"B", "W"})
    if bad_colours:
        raise ValueError(f"Unknown colours: {bad_colours}")
    return df


def assign_leakage_safe_splits(df, seed: int, train_fraction: float, dev_fraction: float):
    import numpy as np

    t0 = time.time()
    df = df.copy()
    df["fingerprint"] = [fingerprint_sgf(v) for v in df["sgf_content"]]
    duplicate_mask = df.duplicated(
        subset=["player_id", "rank", "color", "fingerprint"], keep="first"
    )
    exact_duplicates = int(duplicate_mask.sum())
    df = df.loc[~duplicate_mask].reset_index(drop=True)
    original_rows = int(len(df) + exact_duplicates)
    df["row_id"] = np.arange(len(df), dtype=np.int64)

    players = sorted(df["player_id"].unique())
    player_to_idx = {player: idx for idx, player in enumerate(players)}
    uf = UnionFind(len(players))
    fingerprint_owner: dict[str, int] = {}
    for player, fp in zip(df["player_id"], df["fingerprint"]):
        player_idx = player_to_idx[player]
        previous = fingerprint_owner.setdefault(fp, player_idx)
        if previous != player_idx:
            uf.union(previous, player_idx)

    # The root index is implementation-dependent.  Use the lexicographically
    # smallest player in each component as its stable external key.
    component_members: dict[int, list[str]] = defaultdict(list)
    for player, idx in player_to_idx.items():
        component_members[uf.find(idx)].append(player)
    root_key = {root: min(members) for root, members in component_members.items()}

    cutoff_dev = train_fraction + dev_fraction
    player_split: dict[str, str] = {}
    for player, idx in player_to_idx.items():
        unit = stable_unit_interval(root_key[uf.find(idx)], seed)
        split = "train" if unit < train_fraction else "dev" if unit < cutoff_dev else "sealed"
        player_split[player] = split
    df["split"] = df["player_id"].map(player_split)

    component_for_player = {
        player: root_key[uf.find(idx)] for player, idx in player_to_idx.items()
    }
    component_rows = df["player_id"].map(component_for_player).value_counts()
    largest_component_fraction = float(component_rows.iloc[0] / len(df))
    split_strategy = "player_fingerprint_connected_components"
    conflict_groups = 0
    conflict_rows_removed = 0

    # If duplicated games connect a giant opponent graph, assigning whole
    # components can collapse nearly all rows into one split.  The only way to
    # preserve both player isolation and fingerprint isolation is then to drop
    # one side of cross-split duplicate games.  Use this deterministic fallback
    # instead of silently accepting a useless dev/sealed split.
    observed_fractions = df["split"].value_counts(normalize=True).to_dict()
    target_fractions = {
        "train": train_fraction,
        "dev": dev_fraction,
        "sealed": 1.0 - train_fraction - dev_fraction,
    }
    severe_imbalance = len(df) >= 10_000 and any(
        abs(observed_fractions.get(split, 0.0) - target) > 0.05
        for split, target in target_fractions.items()
    )
    if largest_component_fraction > 0.10 or severe_imbalance:
        split_strategy = "player_hash_then_drop_cross_split_fingerprint_conflicts"
        player_split = {}
        for player in players:
            unit = stable_unit_interval(player, seed)
            player_split[player] = (
                "train" if unit < train_fraction else "dev" if unit < cutoff_dev else "sealed"
            )
        df["split"] = df["player_id"].map(player_split)
        fingerprint_splits = df[["fingerprint", "split"]].drop_duplicates()
        conflict_mask = fingerprint_splits.duplicated("fingerprint", keep=False)
        conflicts = fingerprint_splits.loc[conflict_mask]
        conflict_groups = int(conflicts["fingerprint"].nunique())
        chosen_split: dict[str, str] = {}
        for fingerprint, group in conflicts.groupby("fingerprint", sort=False):
            options = sorted(group["split"].tolist())
            index = int(stable_unit_interval(fingerprint, seed + 1) * len(options))
            chosen_split[fingerprint] = options[min(index, len(options) - 1)]
        desired = df["fingerprint"].map(chosen_split)
        keep = desired.isna() | (df["split"] == desired)
        conflict_rows_removed = int((~keep).sum())
        df = df.loc[keep].reset_index(drop=True)
        df["row_id"] = np.arange(len(df), dtype=np.int64)

    # Verify both invariants rather than assuming construction was correct.
    per_player = df.groupby("player_id")["split"].nunique()
    per_fp = df.groupby("fingerprint")["split"].nunique()
    if int(per_player.max()) != 1 or int(per_fp.max()) != 1:
        raise AssertionError("player/fingerprint leakage detected after split")

    stats = {
        "raw_rows": original_rows,
        "usable_rows": int(len(df)),
        "exact_duplicates_removed": exact_duplicates,
        "cross_split_duplicate_groups": conflict_groups,
        "cross_split_duplicate_rows_removed": conflict_rows_removed,
        "split_strategy": split_strategy,
        "largest_connected_component_row_fraction": largest_component_fraction,
        "unique_players": len(players),
        "fingerprint_duplicate_rows": int(df["fingerprint"].duplicated(keep=False).sum()),
        "connected_components": len(component_members),
        "rows_by_split": {k: int(v) for k, v in df["split"].value_counts().items()},
        "players_by_split": {
            split: int(df.loc[df["split"] == split, "player_id"].nunique())
            for split in ("train", "dev", "sealed")
        },
        "rank_by_split": {
            split: {
                rank: int(count)
                for rank, count in df.loc[df["split"] == split, "rank"].value_counts().items()
            }
            for split in ("train", "dev", "sealed")
        },
        "split_seed": seed,
        "train_fraction_target": train_fraction,
        "dev_fraction_target": dev_fraction,
        "elapsed_seconds": time.time() - t0,
    }
    return df, stats


def make_questions(meta, split: str, seed: int, maximum: int | None = None):
    import pandas as pd

    rng = random.Random(seed + {"dev": 1000, "sealed": 2000}[split])
    rows: list[dict[str, Any]] = []
    colour_by_row = dict(zip(meta["row_id"].astype(int), meta["color"].astype(str)))
    grouped = meta.loc[meta["split"] == split].groupby(["player_id", "rank"], sort=True)
    desired_sizes = [5, 10, 20]
    for (player, rank), group in grouped:
        ids = group["row_id"].astype(int).tolist()
        rng.shuffle(ids)
        cursor = 0
        question_index = 0
        while len(ids) - cursor >= 5:
            target = desired_sizes[(question_index + rng.randrange(3)) % 3]
            size = min(target, len(ids) - cursor)
            if size < 5:
                break
            selected = ids[cursor : cursor + size]
            cursor += size
            black_games = sum(colour_by_row[row_id] == "B" for row_id in selected)
            white_games = size - black_games
            colour_mix = (
                "all_black"
                if white_games == 0
                else "all_white"
                if black_games == 0
                else "mixed"
            )
            rows.append(
                {
                    "question_id": f"local_{split}_{len(rows):06d}",
                    "player_id": player,
                    "true_rank": rank,
                    "true_rank_id": RANK_TO_ID[rank],
                    "num_games": size,
                    "black_games": black_games,
                    "white_games": white_games,
                    "colour_mix": colour_mix,
                    "row_ids": json.dumps(selected),
                }
            )
            question_index += 1
    rng.shuffle(rows)
    if maximum is not None:
        rows = rows[:maximum]
    if not rows:
        raise RuntimeError(f"No >=5-game same-player/same-rank questions for {split}")
    return pd.DataFrame(rows).sort_values("question_id").reset_index(drop=True)


def save_manifest_and_questions(df, work_dir: Path, stats: dict[str, Any]) -> None:
    manifest_dir = work_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "row_id",
        "source_file",
        "player_id",
        "game_id",
        "rank",
        "color",
        "fingerprint",
        "split",
    ]
    df[columns].to_csv(manifest_dir / "split_manifest.csv.gz", index=False, compression="gzip")
    qstats: dict[str, Any] = {}
    for split in ("dev", "sealed"):
        questions = make_questions(df[columns], split, int(stats["split_seed"]))
        questions.to_csv(manifest_dir / f"questions_{split}.csv", index=False)
        qstats[split] = {
            "questions": int(len(questions)),
            "games_referenced": int(questions["num_games"].sum()),
            "size_distribution": {
                str(k): int(v) for k, v in questions["num_games"].value_counts().items()
            },
        }
    stats["local_questions"] = qstats
    atomic_json(manifest_dir / "data_audit.json", stats)


def parser_audit(df, work_dir: Path) -> dict[str, Any]:
    setup_mask = df["sgf_content"].str.contains(r"A[BW]\[", regex=True)
    pass_mask = df["sgf_content"].str.contains(r";[BW]\[\]", regex=True)
    non_19_mask = ~df["sgf_content"].str.contains(r"SZ\[19\]", regex=True)
    result = {
        "setup_property_rows": int(setup_mask.sum()),
        "pass_rows": int(pass_mask.sum()),
        "missing_explicit_sz19_rows": int(non_19_mask.sum()),
        "shared_feature_variant_allowed": bool(not setup_mask.any()),
    }
    atomic_json(work_dir / "manifests" / "parser_audit.json", result)
    return result


def prepare_data(
    dataset_dir: Path,
    work_dir: Path,
    seed: int,
    train_fraction: float,
    dev_fraction: float,
) -> tuple[Any, dict[str, Any]]:
    csv_paths = find_training_csvs(dataset_dir)
    df = load_raw_frame(csv_paths)
    expected = {level: 100_000 for level in LEVELS}
    actual = {level: int((df["rank"] == level).sum()) for level in LEVELS}
    if actual != expected:
        raise RuntimeError(
            "Full official training data not found. Expected 100,000 rows per rank; "
            f"observed {actual}"
        )
    df, stats = assign_leakage_safe_splits(df, seed, train_fraction, dev_fraction)
    stats.update(
        {
            "created_at": utc_stamp(),
            "training_csvs": [str(path) for path in csv_paths],
            "source_file_sha256": {
                path.name: sha256_file(path) for path in csv_paths
            },
        }
    )
    source_record = work_dir / "sources" / "dataset_source.json"
    if source_record.exists():
        stats["dataset_source"] = json.loads(source_record.read_text())
    save_manifest_and_questions(df, work_dir, stats)
    stats["parser_audit"] = parser_audit(df, work_dir)
    atomic_json(work_dir / "manifests" / "data_audit.json", stats)
    return df, stats


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


# Set before forking feature workers.  Linux/Colab uses copy-on-write, avoiding
# serialization of the million SGF strings for every task.
_FEATURE_FRAME = None


def _board_to_array(board):
    import numpy as np

    result = np.zeros((19, 19), dtype=np.int8)
    for colour, (row, col) in board.list_occupied_points():
        # Match the official tutorial's board_np[y, x] convention exactly.
        # Training and inference use the same mapping; changing it would turn
        # B00 into a different representation rather than a reproduction.
        result[col, row] = 1 if colour == "b" else -1
    return result


def parse_rank_features(sgf_content: str, fixed_setup: bool, history_length: int = 250):
    import numpy as np
    from sgfmill import boards, sgf, sgf_moves

    game = sgf.Sgf_game.from_string(sgf_content)
    if game.get_size() != 19:
        raise ValueError(f"unsupported board size {game.get_size()}")
    if fixed_setup:
        # sgfmill's canonical helper applies AB/AW/AE, rejects an illegal
        # setup or setup properties after the root, and returns passes as None.
        board, moves = sgf_moves.get_setup_and_moves(game)
        states = [_board_to_array(board)]
        for colour, move in moves:
            if move is not None:
                board.play(move[0], move[1], colour)
            states.append(_board_to_array(board))
    else:
        board = boards.Board(19)
        states = []
        for node in game.get_main_sequence():
            colour, move = node.get_move()
            if colour is None:
                # Preserve the tutorial's convention for every no-move node
                # (the root in ordinary records).
                states.append(_board_to_array(board))
                continue
            if move is not None:
                board.play(move[0], move[1], colour)
            states.append(_board_to_array(board))

    states = states[-history_length:]
    pad = history_length - len(states)
    output = np.zeros((history_length * 2, 19, 19), dtype=np.uint8)
    for offset, state in enumerate(states, start=pad):
        output[2 * offset] = state == 1
        output[2 * offset + 1] = state == -1
    return output


def _extract_shard(task: tuple[str, str, int, list[int], bool, str]):
    import numpy as np

    split, variant, shard_index, positions, fixed_setup, output_root = task
    if _FEATURE_FRAME is None:
        raise RuntimeError("feature worker started without inherited frame")
    features, row_ids, labels, colours = [], [], [], []
    failures: list[dict[str, Any]] = []
    for position in positions:
        row = _FEATURE_FRAME.iloc[position]
        try:
            feature = parse_rank_features(row["sgf_content"], fixed_setup=fixed_setup)
        except Exception as exc:  # Preserve failures for audit; do not silently label them.
            failures.append(
                {
                    "row_id": int(row["row_id"]),
                    "error": f"{type(exc).__name__}: {exc}"[:500],
                }
            )
            continue
        features.append(feature)
        row_ids.append(int(row["row_id"]))
        labels.append(RANK_TO_ID[row["rank"]])
        colours.append(1 if row["color"] == "B" else 0)
    out_dir = Path(output_root) / variant / split
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"shard-{shard_index:06d}.npz"
    if features:
        temporary = path.with_suffix(".npz.partial.npz")
        np.savez_compressed(
            temporary,
            features=np.stack(features),
            row_ids=np.asarray(row_ids, dtype=np.int64),
            labels=np.asarray(labels, dtype=np.uint8),
            colours=np.asarray(colours, dtype=np.uint8),
        )
        temporary.replace(path)
    return {
        "split": split,
        "variant": variant,
        "shard": str(path),
        "written": len(features),
        "failures": failures,
        "bytes": path.stat().st_size if path.exists() else 0,
    }


def extract_features(
    df,
    work_dir: Path,
    variant: str,
    fixed_setup: bool,
    workers: int,
    shard_size: int,
) -> dict[str, Any]:
    import multiprocessing as mp

    output_root = work_dir / "features"
    complete_path = output_root / variant / "complete.json"
    if complete_path.exists():
        existing = json.loads(complete_path.read_text())
        expected = int(len(df))
        if existing.get("source_rows") == expected:
            print(f"[{variant}] existing complete feature set reused")
            return existing

    tasks = []
    shard_index = 0
    for split in ("train", "dev", "sealed"):
        positions = df.index[df["split"] == split].astype(int).tolist()
        for start in range(0, len(positions), shard_size):
            tasks.append(
                (
                    split,
                    variant,
                    shard_index,
                    positions[start : start + shard_size],
                    fixed_setup,
                    str(output_root),
                )
            )
            shard_index += 1

    # A retained Colab VM may lose the observing client while CPU extraction
    # continues, or the kernel may be interrupted near the end.  Validate and
    # reuse every complete shard so recovery does not reparse one million SGFs.
    # Row IDs are deterministic under the fixed manifest and prove that a file
    # is the intended shard rather than merely a readable NPZ with the same
    # name.  Corrupt/partial/mismatched files are overwritten atomically below.
    import numpy as np

    pending_tasks = []
    results = []
    for task in tasks:
        split, task_variant, task_index, positions, _, task_output_root = task
        path = (
            Path(task_output_root)
            / task_variant
            / split
            / f"shard-{task_index:06d}.npz"
        )
        expected_row_ids = df.iloc[positions]["row_id"].to_numpy(dtype=np.int64)
        try:
            with np.load(path) as shard:
                observed_row_ids = np.asarray(shard["row_ids"], dtype=np.int64)
                lengths = [
                    len(shard[key])
                    for key in ("features", "row_ids", "labels", "colours")
                ]
            valid = (
                len(set(lengths)) == 1
                and lengths[0] == len(expected_row_ids)
                and np.array_equal(observed_row_ids, expected_row_ids)
            )
        except Exception:
            valid = False
        if valid:
            results.append(
                {
                    "split": split,
                    "variant": task_variant,
                    "shard": str(path),
                    "written": len(expected_row_ids),
                    "failures": [],
                    "bytes": path.stat().st_size,
                }
            )
        else:
            pending_tasks.append(task)

    if results:
        print(
            f"[{variant}] resume validated {len(results)}/{len(tasks)} existing shards; "
            f"{len(pending_tasks)} remain",
            flush=True,
        )

    global _FEATURE_FRAME
    _FEATURE_FRAME = df
    started = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        for index, result in enumerate(
            pool.imap_unordered(_extract_shard, pending_tasks), start=1
        ):
            results.append(result)
            if index % 50 == 0 or index == len(pending_tasks):
                print(
                    f"[{variant}] recovery shards {index}/{len(pending_tasks)}, "
                    f"rows {sum(r['written'] for r in results):,}",
                    flush=True,
                )
    _FEATURE_FRAME = None
    failures = [item for result in results for item in result["failures"]]
    summary = {
        "created_at": utc_stamp(),
        "variant": variant,
        "fixed_setup": fixed_setup,
        "source_rows": int(len(df)),
        "written_rows": int(sum(r["written"] for r in results)),
        "failures": len(failures),
        "failure_examples": failures[:100],
        "shards": len([r for r in results if r["written"]]),
        "compressed_bytes": int(sum(r["bytes"] for r in results)),
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(complete_path, summary)
    if summary["written_rows"] < int(len(df) * 0.999):
        raise RuntimeError(f"Too many SGF parse failures: {summary}")
    return summary


def role_planes(feature, colour: int):
    import numpy as np

    pairs = feature.reshape(250, 2, 19, 19)
    if colour == 1:
        role = pairs
    else:
        role = pairs[:, ::-1]
    output = np.empty((501, 19, 19), dtype=np.uint8)
    output[:500] = role.reshape(500, 19, 19)
    output[500].fill(colour)
    return output


def apply_d4(feature, transform: int):
    import numpy as np

    transform = int(transform) % 8
    result = np.rot90(feature, k=transform % 4, axes=(-2, -1))
    if transform >= 4:
        result = np.flip(result, axis=-1)
    return np.ascontiguousarray(result)


def official_score(true_ids, pred_ids) -> float:
    import numpy as np

    truth = np.asarray(true_ids, dtype=np.int64)
    pred = np.asarray(pred_ids, dtype=np.int64)
    delta = np.abs(truth - pred)
    return float(np.where(delta == 0, 1.0, np.where(delta == 1, OFFICIAL_NEIGHBOUR_CREDIT, 0.0)).mean())


def expected_reward_decode(probabilities):
    import numpy as np

    probabilities = np.asarray(probabilities)
    utility = probabilities.copy()
    utility[:, 1:] += OFFICIAL_NEIGHBOUR_CREDIT * probabilities[:, :-1]
    utility[:, :-1] += OFFICIAL_NEIGHBOUR_CREDIT * probabilities[:, 1:]
    return utility.argmax(axis=1)


def softmax_numpy(logits, temperature: float = 1.0):
    import numpy as np

    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=-1, keepdims=True)


def aggregate_questions(logit_rows, questions, aggregation: str, temperature: float):
    import numpy as np

    if aggregation not in {"prob_mean", "logit_mean"}:
        raise ValueError(aggregation)
    row_ids = logit_rows["row_ids"].astype(int)
    logits = logit_rows["logits"]
    lookup = {int(row_id): index for index, row_id in enumerate(row_ids)}
    aggregated, kept = [], []
    for _, question in questions.iterrows():
        indices = [lookup[int(row_id)] for row_id in json.loads(question["row_ids"]) if int(row_id) in lookup]
        if not indices:
            continue
        selected = logits[indices]
        if aggregation == "prob_mean":
            probs = softmax_numpy(selected, temperature).mean(axis=0)
        else:
            probs = softmax_numpy(selected.mean(axis=0, keepdims=True), temperature)[0]
        aggregated.append(probs)
        kept.append(question)
    if not aggregated:
        raise RuntimeError("No question row_ids were found in saved logits")
    return np.stack(aggregated), kept


def question_metrics(probabilities, kept_questions, reward_decode: bool):
    import numpy as np

    truth = np.asarray([int(row["true_rank_id"]) for row in kept_questions])
    prediction = (
        expected_reward_decode(probabilities)
        if reward_decode
        else probabilities.argmax(axis=1)
    )
    nll = -np.log(np.clip(probabilities[np.arange(len(truth)), truth], 1e-12, 1.0)).mean()
    return {
        "questions": int(len(truth)),
        "official_score": official_score(truth, prediction),
        "exact_accuracy": float((truth == prediction).mean()),
        "mean_absolute_rank_error": float(np.abs(truth - prediction).mean()),
        "nll": float(nll),
    }, truth, prediction


def fit_temperature(logit_rows, questions, aggregation: str) -> tuple[float, list[dict[str, float]]]:
    candidates = [0.50, 0.65, 0.80, 0.90, 1.00, 1.10, 1.25, 1.50, 1.75, 2.00, 2.50, 3.00]
    trace = []
    for temperature in candidates:
        probabilities, kept = aggregate_questions(logit_rows, questions, aggregation, temperature)
        metrics, _, _ = question_metrics(probabilities, kept, reward_decode=False)
        trace.append({"temperature": temperature, "nll": metrics["nll"]})
    best = min(trace, key=lambda row: (row["nll"], abs(row["temperature"] - 1.0)))
    return float(best["temperature"]), trace


def evaluate_r02_r03(logit_rows, questions, fitted: dict[str, float] | None = None):
    summaries: dict[str, Any] = {}
    predictions: list[dict[str, Any]] = []
    temperatures: dict[str, float] = {}
    traces: dict[str, Any] = {}
    for aggregation in ("prob_mean", "logit_mean"):
        if fitted is None:
            temperature, trace = fit_temperature(logit_rows, questions, aggregation)
            traces[aggregation] = trace
        else:
            temperature = float(fitted[aggregation])
        temperatures[aggregation] = temperature
        for calibrated, current_temperature in ((False, 1.0), (True, temperature)):
            probabilities, kept = aggregate_questions(
                logit_rows, questions, aggregation, current_temperature
            )
            for reward_decode in (False, True):
                name = "+".join(
                    [
                        aggregation,
                        "temp" if calibrated else "raw",
                        "R02" if reward_decode else "argmax",
                    ]
                )
                metrics, truth, prediction = question_metrics(
                    probabilities, kept, reward_decode=reward_decode
                )
                metrics.update(
                    {
                        "aggregation": aggregation,
                        "calibrated": calibrated,
                        "temperature": current_temperature,
                        "decoder": "expected_reward" if reward_decode else "argmax",
                    }
                )
                summaries[name] = metrics
                for row, true_id, pred_id in zip(kept, truth, prediction):
                    predictions.append(
                        {
                            "method": name,
                            "question_id": row["question_id"],
                            "true_rank": ID_TO_RANK[int(true_id)],
                            "pred_rank": ID_TO_RANK[int(pred_id)],
                            "num_games": int(row["num_games"]),
                            "black_games": int(row.get("black_games", 0)),
                            "white_games": int(row.get("white_games", 0)),
                            "colour_mix": row.get("colour_mix", "unknown"),
                        }
                    )
    return summaries, temperatures, traces, predictions


def summarize_prediction_slices(predictions, selected_method: str) -> dict[str, Any]:
    import pandas as pd

    frame = pd.DataFrame(predictions)
    frame = frame.loc[frame["method"] == selected_method].copy()
    frame["true_id"] = frame["true_rank"].map(RANK_TO_ID)
    frame["pred_id"] = frame["pred_rank"].map(RANK_TO_ID)
    result: dict[str, Any] = {}
    for column in ("true_rank", "num_games", "colour_mix"):
        groups = {}
        for value, part in frame.groupby(column, dropna=False):
            groups[str(value)] = {
                "questions": int(len(part)),
                "official_score": official_score(part["true_id"], part["pred_id"]),
                "exact_accuracy": float((part["true_id"] == part["pred_id"]).mean()),
            }
        result[column] = groups
    return result


class ResidualBlock:  # Replaced with nn.Module subclass lazily in build_model.
    pass


def build_model(in_channels: int):
    import torch.nn as nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self, channels: int):
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(channels)
            self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
            self.bn2 = nn.BatchNorm2d(channels)

        def forward(self, x):
            residual = x
            x = F.relu(self.bn1(self.conv1(x)))
            x = self.bn2(self.conv2(x))
            return F.relu(x + residual)

    class GoRankResNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_in = nn.Conv2d(in_channels, 256, 3, padding=1)
            self.bn_in = nn.BatchNorm2d(256)
            self.layers = nn.Sequential(*[Block(256) for _ in range(20)])
            self.conv_in2 = nn.Conv2d(256, 6, 1)
            self.bn_in2 = nn.BatchNorm2d(6)
            self.fc = nn.Linear(6 * 19 * 19, 2 * 19 * 19)
            self.dropout = nn.Dropout(0.5)
            self.fc_2 = nn.Linear(2 * 19 * 19, len(LEVELS))

        def forward(self, x):
            x = F.relu(self.bn_in(self.conv_in(x)))
            x = self.layers(x)
            x = F.relu(self.bn_in2(self.conv_in2(x)))
            x = F.relu(self.fc(x.flatten(1)))
            return self.fc_2(self.dropout(x))

    return GoRankResNet()


class NpzShardDataset:
    """Factory namespace; returns a real torch IterableDataset lazily."""

    @staticmethod
    def create(
        shard_paths: Sequence[Path],
        role_aware: bool,
        augment: bool,
        shuffle: bool,
        shuffle_group_shards: int,
        seed: int,
        epoch: int,
        swap_role: bool = False,
        maximum_rows: int | None = None,
    ):
        import numpy as np
        import torch
        from torch.utils.data import IterableDataset, get_worker_info

        class Dataset(IterableDataset):
            def __iter__(self):
                info = get_worker_info()
                worker_id = info.id if info else 0
                worker_count = info.num_workers if info else 1
                paths = list(shard_paths)
                rng = np.random.default_rng(seed + 1009 * epoch + worker_id)
                if shuffle:
                    rng.shuffle(paths)
                paths = paths[worker_id::worker_count]
                emitted = 0

                def emit_sample(arrays, index):
                    features, row_ids, labels, colours = arrays
                    colour = int(colours[index])
                    if swap_role:
                        colour = 1 - colour
                    feature = features[index]
                    if role_aware:
                        feature = role_planes(feature, colour)
                    if augment:
                        feature = apply_d4(feature, int(rng.integers(0, 8)))
                    # Copy is needed because rotated/flipped NumPy views may
                    # have negative strides unsupported by torch.
                    return (
                        torch.from_numpy(np.ascontiguousarray(feature)),
                        torch.tensor(int(labels[index]), dtype=torch.long),
                        torch.tensor(int(row_ids[index]), dtype=torch.long),
                        torch.tensor(colour, dtype=torch.uint8),
                    )

                if shuffle:
                    # Source CSVs and therefore many feature shards are rank-
                    # homogeneous. Shuffling only paths still produces long
                    # runs of single-class batches. Materialize a bounded set
                    # of shards and shuffle a joint row schedule so every batch
                    # mixes ranks without holding the full dataset in RAM.
                    group_size = max(2, shuffle_group_shards)
                    for group_start in range(0, len(paths), group_size):
                        loaded = []
                        schedule = []
                        for path in paths[group_start : group_start + group_size]:
                            with np.load(path) as shard:
                                arrays = tuple(
                                    np.array(shard[key], copy=True)
                                    for key in ("features", "row_ids", "labels", "colours")
                                )
                            shard_index = len(loaded)
                            loaded.append(arrays)
                            schedule.extend(
                                (shard_index, row_index)
                                for row_index in range(len(arrays[2]))
                            )
                        rng.shuffle(schedule)
                        for shard_index, row_index in schedule:
                            yield emit_sample(loaded[shard_index], row_index)
                            emitted += 1
                            if maximum_rows is not None and emitted >= maximum_rows:
                                return
                        del loaded, schedule
                else:
                    for path in paths:
                        with np.load(path) as shard:
                            arrays = tuple(
                                shard[key]
                                for key in ("features", "row_ids", "labels", "colours")
                            )
                            for index in range(len(arrays[2])):
                                yield emit_sample(arrays, index)
                                emitted += 1
                                if maximum_rows is not None and emitted >= maximum_rows:
                                    return

        return Dataset()


def shard_paths(work_dir: Path, feature_variant: str, split: str) -> list[Path]:
    paths = sorted((work_dir / "features" / feature_variant / split).glob("shard-*.npz"))
    if not paths:
        raise FileNotFoundError(f"No feature shards for {feature_variant}/{split}")
    return paths


def make_loader(
    paths: Sequence[Path],
    batch_size: int,
    workers: int,
    role_aware: bool,
    augment: bool,
    seed: int,
    epoch: int,
    shuffle: bool = False,
    shuffle_group_shards: int = 10,
    swap_role: bool = False,
    maximum_rows: int | None = None,
):
    from torch.utils.data import DataLoader

    dataset = NpzShardDataset.create(
        paths,
        role_aware=role_aware,
        augment=augment,
        shuffle=shuffle,
        shuffle_group_shards=shuffle_group_shards,
        seed=seed,
        epoch=epoch,
        swap_role=swap_role,
        maximum_rows=maximum_rows,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )


@dataclasses.dataclass
class EMA:
    decay: float
    shadow: dict[str, Any]

    @classmethod
    def from_model(cls, model, decay: float):
        return cls(decay, {k: v.detach().clone() for k, v in model.state_dict().items()})

    def update(self, model) -> None:
        for key, value in model.state_dict().items():
            if value.is_floating_point():
                self.shadow[key].lerp_(value.detach(), 1.0 - self.decay)
            else:
                self.shadow[key].copy_(value)

    @contextlib.contextmanager
    def apply(self, model):
        original = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        try:
            yield
        finally:
            model.load_state_dict(original)


def evaluate_logits(model, loader, device, amp_dtype, maximum_batches: int | None = None):
    import numpy as np
    import torch

    model.eval()
    outputs, labels, row_ids, colours = [], [], [], []
    with torch.inference_mode():
        for batch_index, (inputs, target, rows, colour) in enumerate(loader):
            inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(inputs)
            outputs.append(logits.float().cpu().numpy())
            labels.append(target.numpy())
            row_ids.append(rows.numpy())
            colours.append(colour.numpy())
            if maximum_batches is not None and batch_index + 1 >= maximum_batches:
                break
    model.train()
    return {
        "logits": np.concatenate(outputs),
        "labels": np.concatenate(labels),
        "row_ids": np.concatenate(row_ids),
        "colours": np.concatenate(colours),
    }


def save_logits(path: Path, rows: dict[str, Any]) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **rows)


def load_questions(work_dir: Path, split: str):
    import pandas as pd

    return pd.read_csv(work_dir / "manifests" / f"questions_{split}.csv")


def load_split_counts(work_dir: Path) -> dict[str, int]:
    payload = json.loads((work_dir / "manifests" / "data_audit.json").read_text())
    return {key: int(value) for key, value in payload["rows_by_split"].items()}


def amp_dtype_for(name: str, device):
    import torch

    if name == "fp32" or device.type != "cuda":
        return None
    if name == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but unsupported by this GPU")
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(name)


def official_reward_loss(logits, labels):
    """Log surrogate for the competition's expected rank reward.

    For a true class y, the expected utility under the model distribution is
    p(y) + exp(-1) * (p(y-1) + p(y+1)).  Cross-entropy remains the primary
    objective; R1 adds ``-log(expected_reward)`` so training and R02 use the
    same notion of a near miss.  The log keeps useful gradients when the model
    initially assigns little mass to the true class and its neighbours.
    """

    import torch

    probabilities = logits.float().softmax(dim=1)
    rows = torch.arange(labels.numel(), device=labels.device)
    reward = probabilities[rows, labels]
    lower = labels > 0
    upper = labels + 1 < logits.shape[1]
    reward = reward + OFFICIAL_NEIGHBOUR_CREDIT * (
        probabilities[rows, (labels - 1).clamp_min(0)] * lower
        + probabilities[rows, (labels + 1).clamp_max(logits.shape[1] - 1)] * upper
    )
    return -reward.clamp_min(1e-7).log().mean()


def ordinal_cdf_loss(logits, labels):
    """Squared CDF distance for the ten ordered rank classes.

    This is the inexpensive ordinal regularizer proposed in the research
    plan.  It is deliberately a small auxiliary term rather than a replacement
    for cross-entropy: adjacent labels are ordered, but their index distance is
    not assumed to be a calibrated physical skill distance.
    """

    import torch

    probabilities = logits.float().softmax(dim=1)
    predicted_cdf = probabilities.cumsum(dim=1)[:, :-1]
    thresholds = torch.arange(logits.shape[1] - 1, device=labels.device)
    target_cdf = (labels[:, None] <= thresholds[None, :]).to(predicted_cdf.dtype)
    return (predicted_cdf - target_cdf).square().sum(dim=1).mean()


def r1_class_weights(work_dir: Path, device):
    """Undo the small rank imbalance introduced by player-disjoint splitting."""

    import torch

    audit = json.loads((work_dir / "manifests" / "data_audit.json").read_text())
    counts = audit["rank_by_split"]["train"]
    inverse = torch.tensor(
        [1.0 / float(counts[level]) for level in LEVELS],
        dtype=torch.float32,
        device=device,
    )
    return inverse / inverse.mean()


def run_profile(args) -> dict[str, Any]:
    import numpy as np
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GPU profile requested but CUDA is unavailable")
    role_aware = args.experiment == "r1"
    model = build_model(501 if role_aware else 500).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    class_weights = r1_class_weights(args.work_dir, device) if role_aware else None
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    amp_dtype = amp_dtype_for(args.precision, device)
    paths = shard_paths(args.work_dir, args.feature_variant, "train")
    loader = make_loader(
        paths,
        args.batch_size,
        args.loader_workers,
        role_aware,
        augment=role_aware,
        seed=args.seed,
        epoch=0,
        shuffle=True,
        shuffle_group_shards=args.shuffle_group_shards,
    )
    torch.cuda.reset_peak_memory_stats()
    timings = []
    model.train()
    iterator = iter(loader)
    for step in range(args.profile_steps):
        started = time.perf_counter()
        inputs, labels, _, _ = next(iterator)
        inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(inputs)
            loss = criterion(logits, labels)
            if role_aware:
                loss = loss + args.metric_loss_weight * official_reward_loss(logits, labels)
                loss = loss + args.ordinal_loss_weight * ordinal_cdf_loss(logits, labels)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        if step >= min(20, args.profile_steps // 5):
            timings.append(time.perf_counter() - started)
    median = float(np.median(timings))
    split_counts = load_split_counts(args.work_dir)
    steps_per_epoch = math.ceil(split_counts["train"] / args.batch_size)
    projected_train_seconds = median * steps_per_epoch * args.epochs
    result = {
        "created_at": utc_stamp(),
        "experiment": args.experiment,
        "gpu": torch.cuda.get_device_name(0),
        "precision": args.precision,
        "batch_size": args.batch_size,
        "profile_steps": args.profile_steps,
        "median_train_seconds_per_step": median,
        "p90_train_seconds_per_step": float(np.quantile(timings, 0.9)),
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "train_rows": split_counts["train"],
        "steps_per_epoch": steps_per_epoch,
        "epochs": args.epochs,
        "projected_training_hours_excluding_validation": projected_train_seconds / 3600,
        "class_balanced_ce": role_aware,
        "metric_loss_weight": args.metric_loss_weight if role_aware else 0.0,
        "ordinal_loss_weight": args.ordinal_loss_weight if role_aware else 0.0,
    }
    destination = args.work_dir / "runs" / f"profile_{args.experiment}_{int(time.time())}.json"
    atomic_json(destination, result)
    print(json.dumps(result, indent=2))
    return result


def train_experiment(args) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Full training requires CUDA")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    role_aware = args.experiment == "r1"
    use_recipe = role_aware
    evaluate_only = args.command == "evaluate"
    run_dir = args.work_dir / "runs" / args.experiment
    # Preserve an interrupted pre-checkpoint attempt as its own immutable run.
    # This also prevents diagnostic events from an invalid loader attempt from
    # being mixed into a corrected restart.
    archive_reason = None
    existing_config_path = run_dir / "config.json"
    if existing_config_path.exists() and not evaluate_only:
        existing_config = json.loads(existing_config_path.read_text())
        if existing_config.get("shuffle_group_shards") != args.shuffle_group_shards:
            archive_reason = "loader recipe changed before corrected restart"
    if (
        not evaluate_only
        and
        archive_reason is None
        and run_dir.exists()
        and not (run_dir / "last.pt").exists()
        and any(run_dir.iterdir())
    ):
        archive_reason = "interrupted before first completed checkpoint"
    if archive_reason is not None:
        archived = run_dir.with_name(f"{args.experiment}_aborted_{int(time.time())}")
        run_dir.rename(archived)
        atomic_json(
            archived / "aborted_run.json",
            {
                "archived_at": utc_stamp(),
                "reason": archive_reason,
                "replacement_run": args.experiment,
            },
        )
    run_dir.mkdir(parents=True, exist_ok=True)
    event_log = run_dir / "events.jsonl"
    started_wall = time.time()
    deadline = started_wall + args.max_wall_hours * 3600
    counts = load_split_counts(args.work_dir)

    if evaluate_only:
        required = [run_dir / "best.pt", run_dir / "config.json", run_dir / "history.csv"]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "evaluate requires an existing best checkpoint, config, and history: "
                + ", ".join(missing)
            )
        preserved_config = json.loads((run_dir / "config.json").read_text())
        if preserved_config.get("experiment") != args.experiment:
            raise ValueError("checkpoint config experiment does not match --experiment")
        args.feature_variant = str(preserved_config["feature_variant"])
        args.precision = str(preserved_config["precision"])
        args.epochs = int(preserved_config["epochs"])

    model = build_model(501 if role_aware else 500).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    class_weights = r1_class_weights(args.work_dir, device) if role_aware else None
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    amp_dtype = amp_dtype_for(args.precision, device)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    total_steps = math.ceil(counts["train"] / args.batch_size) * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_fraction))

    def lr_multiplier(step: int) -> float:
        if not use_recipe:
            return 1.0
        if step < warmup_steps:
            return max(1e-3, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    ema = EMA.from_model(model, args.ema_decay) if use_recipe else None
    start_epoch, global_step, best_score = 0, 0, -1.0
    resume_path = run_dir / "last.pt"
    history: list[dict[str, Any]] = []
    if evaluate_only:
        history = pd.read_csv(run_dir / "history.csv").to_dict(orient="records")
        if len(history) != args.epochs:
            raise ValueError(
                f"evaluate requires exactly {args.epochs} completed history rows; "
                f"found {len(history)}"
            )
    if resume_path.exists() and args.resume:
        # Checkpoints are created by this campaign itself and include optimizer
        # and config metadata. PyTorch >=2.6 defaults to weights_only=True,
        # which rejects TorchVersion in that trusted metadata.
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if ema is not None and checkpoint.get("ema") is not None:
            ema.shadow = checkpoint["ema"]
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_score = float(checkpoint["best_score"])
        history = checkpoint.get("history", [])

    config = preserved_config if evaluate_only else {
        "created_at": utc_stamp(),
        "experiment": args.experiment,
        "feature_variant": args.feature_variant,
        "role_aware": role_aware,
        "d4_augmentation": use_recipe,
        "ema_decay": args.ema_decay if use_recipe else None,
        "warmup_fraction": args.warmup_fraction if use_recipe else None,
        "cosine_schedule": use_recipe,
        "class_balanced_ce": use_recipe,
        "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
        "metric_aware_loss": use_recipe,
        "metric_loss_weight": args.metric_loss_weight if use_recipe else 0.0,
        "metric_loss_surrogate": "negative_log_expected_official_reward" if use_recipe else None,
        "ordinal_cdf_loss": use_recipe,
        "ordinal_loss_weight": args.ordinal_loss_weight if use_recipe else 0.0,
        "shuffle_group_shards": args.shuffle_group_shards,
        "official_neighbour_credit": OFFICIAL_NEIGHBOUR_CREDIT,
        "precision": args.precision,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "split_counts": counts,
        "max_wall_hours": args.max_wall_hours,
    }
    if not evaluate_only:
        atomic_json(run_dir / "config.json", config)
    questions_dev = load_questions(args.work_dir, "dev")
    train_paths = shard_paths(args.work_dir, args.feature_variant, "train")
    dev_paths = shard_paths(args.work_dir, args.feature_variant, "dev")

    try:
        for epoch in range(args.epochs if evaluate_only else start_epoch, args.epochs):
            if time.time() >= deadline:
                raise TimeoutError("experiment wall-time guard reached before next epoch")
            loader = make_loader(
                train_paths,
                args.batch_size,
                args.loader_workers,
                role_aware,
                augment=use_recipe,
                seed=args.seed,
                epoch=epoch,
                shuffle=True,
                shuffle_group_shards=args.shuffle_group_shards,
            )
            model.train()
            epoch_started = time.time()
            loss_sum = 0.0
            ce_loss_sum = 0.0
            metric_loss_sum = 0.0
            ordinal_loss_sum = 0.0
            correct = seen = steps = 0
            torch.cuda.reset_peak_memory_stats()
            for inputs, labels, _, _ in loader:
                if time.time() >= deadline:
                    raise TimeoutError("experiment wall-time guard reached during epoch")
                inputs = inputs.to(device=device, dtype=torch.float32, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = model(inputs)
                    ce_loss = criterion(logits, labels)
                    metric_loss = official_reward_loss(logits, labels) if use_recipe else None
                    ordinal_loss = ordinal_cdf_loss(logits, labels) if use_recipe else None
                    loss = ce_loss
                    if metric_loss is not None:
                        loss = loss + args.metric_loss_weight * metric_loss
                    if ordinal_loss is not None:
                        loss = loss + args.ordinal_loss_weight * ordinal_loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                if ema is not None:
                    ema.update(model)
                loss_sum += float(loss.detach())
                ce_loss_sum += float(ce_loss.detach())
                if metric_loss is not None:
                    metric_loss_sum += float(metric_loss.detach())
                if ordinal_loss is not None:
                    ordinal_loss_sum += float(ordinal_loss.detach())
                correct += int((logits.argmax(1) == labels).sum())
                seen += int(labels.numel())
                steps += 1
                global_step += 1
                if steps % args.log_every == 0:
                    event = {
                        "time": utc_stamp(),
                        "epoch": epoch + 1,
                        "step_in_epoch": steps,
                        "global_step": global_step,
                        "train_loss": loss_sum / steps,
                        "train_ce_loss": ce_loss_sum / steps,
                        "train_metric_loss": metric_loss_sum / steps if use_recipe else None,
                        "train_ordinal_loss": ordinal_loss_sum / steps if use_recipe else None,
                        "train_accuracy": correct / seen,
                        "elapsed_minutes": (time.time() - epoch_started) / 60,
                        "lr": optimizer.param_groups[0]["lr"],
                    }
                    append_jsonl(event_log, event)
                    print(json.dumps(event), flush=True)

            dev_loader = make_loader(
                dev_paths,
                args.eval_batch_size,
                args.loader_workers,
                role_aware,
                augment=False,
                seed=args.seed,
                epoch=epoch,
            )
            model_context = ema.apply(model) if ema is not None else contextlib.nullcontext()
            with model_context:
                dev_rows = evaluate_logits(model, dev_loader, device, amp_dtype)
            probabilities, kept = aggregate_questions(dev_rows, questions_dev, "prob_mean", 1.0)
            qmetrics, _, _ = question_metrics(probabilities, kept, reward_decode=False)
            game_accuracy = float(
                (dev_rows["logits"].argmax(1) == dev_rows["labels"]).mean()
            )
            # Use the same uncalibrated question score for both models.  R02/R03
            # are selected only after the checkpoint is frozen.
            selection_score = qmetrics["official_score"]
            epoch_result = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "train_loss": loss_sum / max(1, steps),
                "train_ce_loss": ce_loss_sum / max(1, steps),
                "train_metric_loss": metric_loss_sum / max(1, steps) if use_recipe else None,
                "train_ordinal_loss": ordinal_loss_sum / max(1, steps) if use_recipe else None,
                "train_accuracy": correct / max(1, seen),
                "dev_game_accuracy": game_accuracy,
                "dev_question_score_raw_prob_mean": selection_score,
                "dev_question_exact_accuracy": qmetrics["exact_accuracy"],
                "minutes": (time.time() - epoch_started) / 60,
                "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
            }
            history.append(epoch_result)
            append_jsonl(event_log, {"time": utc_stamp(), **epoch_result})
            print(json.dumps(epoch_result, indent=2), flush=True)

            state = {
                "model": model.state_dict(),
                "ema": ema.shadow if ema is not None else None,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_score": max(best_score, selection_score),
                "history": history,
                "config": config,
            }
            torch.save(state, resume_path)
            if selection_score > best_score:
                best_score = selection_score
                best_state = ema.shadow if ema is not None else model.state_dict()
                torch.save(
                    {
                        "model": best_state,
                        "epoch": epoch,
                        "selection_score": selection_score,
                        "config": config,
                    },
                    run_dir / "best.pt",
                )
            pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    except TimeoutError as exc:
        append_jsonl(event_log, {"time": utc_stamp(), "status": "wall_time_stop", "reason": str(exc)})
        print(f"WALL TIME STOP: {exc}", flush=True)

    best_path = run_dir / "best.pt"
    if not best_path.exists():
        raise RuntimeError("No completed epoch/checkpoint; cannot run sealed evaluation")
    best = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best["model"])
    model.eval()

    final: dict[str, Any] = {
        "experiment": args.experiment,
        "best_epoch": int(best["epoch"]) + 1,
        "best_selection_score": float(best["selection_score"]),
        "wall_hours": (time.time() - started_wall) / 3600,
    }
    split_rows: dict[str, dict[str, Any]] = {}
    for split in ("dev", "sealed"):
        loader = make_loader(
            shard_paths(args.work_dir, args.feature_variant, split),
            args.eval_batch_size,
            args.loader_workers,
            role_aware,
            augment=False,
            seed=args.seed,
            epoch=0,
        )
        rows = evaluate_logits(model, loader, device, amp_dtype)
        split_rows[split] = rows
        save_logits(run_dir / f"logits_{split}.npz", rows)
        final[f"{split}_game_accuracy"] = float(
            (rows["logits"].argmax(1) == rows["labels"]).mean()
        )

    dev_summary, temperatures, traces, dev_predictions = evaluate_r02_r03(
        split_rows["dev"], load_questions(args.work_dir, "dev")
    )
    sealed_summary, _, _, sealed_predictions = evaluate_r02_r03(
        split_rows["sealed"],
        load_questions(args.work_dir, "sealed"),
        fitted=temperatures,
    )
    winner = max(
        dev_summary,
        key=lambda name: (
            dev_summary[name]["official_score"],
            dev_summary[name]["exact_accuracy"],
            -dev_summary[name]["nll"],
        ),
    )
    final.update(
        {
            "temperatures_fit_on_dev": temperatures,
            "temperature_traces": traces,
            "dev_methods": dev_summary,
            "sealed_methods": sealed_summary,
            "selected_method": winner,
            "selected_dev_score": dev_summary[winner]["official_score"],
            "selected_sealed_score": sealed_summary[winner]["official_score"],
            "selected_sealed_exact_accuracy": sealed_summary[winner]["exact_accuracy"],
            "dev_slices_for_selected_method": summarize_prediction_slices(
                dev_predictions, winner
            ),
            "sealed_slices_for_selected_method": summarize_prediction_slices(
                sealed_predictions, winner
            ),
            "completed_epochs": len(history),
            "requested_epochs": args.epochs,
            "status": "complete" if len(history) >= args.epochs else "partial",
            "completed_at": utc_stamp(),
        }
    )
    pd.DataFrame(dev_predictions).to_csv(run_dir / "question_predictions_dev.csv", index=False)
    pd.DataFrame(sealed_predictions).to_csv(run_dir / "question_predictions_sealed.csv", index=False)

    # Low-cost diagnostic unique to R1: swap the declared target colour while
    # keeping the same SGF.  A role-aware model that never changes prediction
    # is likely ignoring R01.  This is a sensitivity diagnostic, not accuracy,
    # because the opponent's rank is not the row label.
    if role_aware:
        normal_loader = make_loader(
            dev_paths,
            args.eval_batch_size,
            0,
            True,
            augment=False,
            seed=args.seed,
            epoch=0,
            maximum_rows=args.diagnostic_rows,
        )
        swapped_loader = make_loader(
            dev_paths,
            args.eval_batch_size,
            0,
            True,
            augment=False,
            seed=args.seed,
            epoch=0,
            swap_role=True,
            maximum_rows=args.diagnostic_rows,
        )
        normal = evaluate_logits(model, normal_loader, device, amp_dtype)
        swapped = evaluate_logits(model, swapped_loader, device, amp_dtype)
        normal_order = np.argsort(normal["row_ids"])
        swapped_order = np.argsort(swapped["row_ids"])
        normal_logits = normal["logits"][normal_order]
        swapped_logits = swapped["logits"][swapped_order]
        final["r01_colour_swap_diagnostic"] = {
            "rows": int(len(normal_logits)),
            "prediction_flip_rate": float(
                (normal_logits.argmax(1) != swapped_logits.argmax(1)).mean()
            ),
            "mean_probability_l1": float(
                np.abs(softmax_numpy(normal_logits) - softmax_numpy(swapped_logits)).sum(1).mean()
            ),
        }

    # Include the final dev/sealed forward passes, offline R02/R03 sweep, and
    # R01 diagnostic in the measured experiment wall time.
    final["wall_hours"] = (time.time() - started_wall) / 3600
    atomic_json(run_dir / "final_results.json", final)
    print(json.dumps(final, indent=2), flush=True)
    if len(history) < args.epochs:
        raise RuntimeError(
            f"{args.experiment} stopped after {len(history)}/{args.epochs} epochs; "
            "partial artifacts were preserved"
        )
    return final


def compare_runs(work_dir: Path) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    b00_path = work_dir / "runs" / "b00" / "final_results.json"
    r1_path = work_dir / "runs" / "r1" / "final_results.json"
    if not b00_path.exists() or not r1_path.exists():
        raise FileNotFoundError("Both b00 and r1 final_results.json are required")
    b00 = json.loads(b00_path.read_text())
    r1 = json.loads(r1_path.read_text())
    comparison = {
        "created_at": utc_stamp(),
        "sealed_was_not_used_for_selection": True,
        "b00": {
            "method": b00["selected_method"],
            "dev_score": b00["selected_dev_score"],
            "sealed_score": b00["selected_sealed_score"],
            "sealed_exact": b00["selected_sealed_exact_accuracy"],
        },
        "r1": {
            "method": r1["selected_method"],
            "dev_score": r1["selected_dev_score"],
            "sealed_score": r1["selected_sealed_score"],
            "sealed_exact": r1["selected_sealed_exact_accuracy"],
        },
        "r1_minus_b00": {
            "dev_score": r1["selected_dev_score"] - b00["selected_dev_score"],
            "sealed_score": r1["selected_sealed_score"] - b00["selected_sealed_score"],
            "sealed_exact": r1["selected_sealed_exact_accuracy"]
            - b00["selected_sealed_exact_accuracy"],
        },
    }
    b00_predictions = pd.read_csv(
        work_dir / "runs" / "b00" / "question_predictions_sealed.csv"
    )
    r1_predictions = pd.read_csv(
        work_dir / "runs" / "r1" / "question_predictions_sealed.csv"
    )
    b00_predictions = b00_predictions.loc[
        b00_predictions["method"] == b00["selected_method"],
        ["question_id", "true_rank", "pred_rank"],
    ].rename(columns={"pred_rank": "pred_rank_b00"})
    r1_predictions = r1_predictions.loc[
        r1_predictions["method"] == r1["selected_method"],
        ["question_id", "true_rank", "pred_rank"],
    ].rename(columns={"pred_rank": "pred_rank_r1"})
    paired = b00_predictions.merge(
        r1_predictions,
        on=["question_id", "true_rank"],
        how="inner",
        validate="one_to_one",
    )
    question_manifest = pd.read_csv(
        work_dir / "manifests" / "questions_sealed.csv",
        usecols=["question_id", "player_id", "num_games", "colour_mix"],
    )
    paired = paired.merge(question_manifest, on="question_id", validate="one_to_one")
    true_ids = paired["true_rank"].map(RANK_TO_ID).to_numpy()
    b00_ids = paired["pred_rank_b00"].map(RANK_TO_ID).to_numpy()
    r1_ids = paired["pred_rank_r1"].map(RANK_TO_ID).to_numpy()

    def per_question_score(prediction):
        delta = np.abs(true_ids - prediction)
        return np.where(
            delta == 0,
            1.0,
            np.where(delta == 1, OFFICIAL_NEIGHBOUR_CREDIT, 0.0),
        )

    score_b00 = per_question_score(b00_ids)
    score_r1 = per_question_score(r1_ids)
    paired["score_b00"] = score_b00
    paired["score_r1"] = score_r1
    paired["score_delta"] = score_r1 - score_b00
    per_player = paired.groupby("player_id", sort=True)["score_delta"].mean().to_numpy()
    rng = np.random.default_rng(42)
    bootstrap = np.empty(10_000, dtype=np.float64)
    for index in range(len(bootstrap)):
        bootstrap[index] = rng.choice(per_player, size=len(per_player), replace=True).mean()
    paired_summary = {
        "questions": int(len(paired)),
        "players": int(len(per_player)),
        "mean_score_delta": float(paired["score_delta"].mean()),
        "player_bootstrap_95_interval": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "r1_better_questions": int((paired["score_delta"] > 0).sum()),
        "ties": int((paired["score_delta"] == 0).sum()),
        "b00_better_questions": int((paired["score_delta"] < 0).sum()),
    }
    comparison["paired_sealed_analysis"] = paired_summary
    paired.to_csv(work_dir / "runs" / "paired_sealed_questions.csv", index=False)
    atomic_json(work_dir / "runs" / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2))
    return comparison


def infer_official_tests(args) -> Path:
    """Create the combined public/private submission when official tests exist."""
    import numpy as np
    import pandas as pd
    import torch

    run_dir = args.work_dir / "runs" / args.experiment
    checkpoint_path = run_dir / "best.pt"
    result_path = run_dir / "final_results.json"
    if not checkpoint_path.exists() or not result_path.exists():
        raise FileNotFoundError(f"Missing trained artifacts under {run_dir}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    role_aware = bool(config["role_aware"])
    fixed_setup = config["feature_variant"] == "fixed"
    final = json.loads(result_path.read_text())
    method_name = final["selected_method"]
    method = final["dev_methods"][method_name]

    test_files: dict[str, Path] = {}
    for split in ("public", "private"):
        options = sorted(args.tests_dir.rglob(f"rank_prediction_test_{split}.csv"))
        if not options:
            raise FileNotFoundError(
                f"rank_prediction_test_{split}.csv not found under {args.tests_dir}. "
                "The official release date is 2026-11-04."
            )
        test_files[split] = options[0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(501 if role_aware else 500)
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    amp_dtype = amp_dtype_for(config["precision"], device)
    rows, details = [], []
    failures = []
    with torch.inference_mode():
        for split in ("public", "private"):
            test = pd.read_csv(test_files[split])
            sgf_columns = sorted(
                [column for column in test if column.startswith("sgf_")],
                key=lambda column: int(column.split("_")[-1]),
            )
            colour_columns = sorted(
                [column for column in test if column.startswith("color_")],
                key=lambda column: int(column.split("_")[-1]),
            )
            if role_aware and len(colour_columns) != len(sgf_columns):
                raise ValueError("R1 inference requires one color_i column for every sgf_i column")
            for _, row in test.iterrows():
                features = []
                for index, sgf_column in enumerate(sgf_columns):
                    content = row[sgf_column]
                    if pd.isna(content) or not str(content).strip():
                        continue
                    try:
                        feature = parse_rank_features(str(content), fixed_setup=fixed_setup)
                        if role_aware:
                            colour_value = str(row[colour_columns[index]]).strip().upper()
                            if colour_value not in {"B", "W"}:
                                raise ValueError(f"invalid target colour {colour_value!r}")
                            feature = role_planes(feature, int(colour_value == "B"))
                        features.append(feature)
                    except Exception as exc:
                        failures.append(
                            {
                                "question_id": row["question_id"],
                                "column": sgf_column,
                                "error": f"{type(exc).__name__}: {exc}"[:500],
                            }
                        )
                if not features:
                    raise RuntimeError(f"No valid SGF for question {row['question_id']}")
                batch = torch.from_numpy(np.stack(features))
                game_logits = []
                for start in range(0, len(batch), args.eval_batch_size):
                    inputs = batch[start : start + args.eval_batch_size].to(
                        device=device, dtype=torch.float32
                    )
                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype,
                        enabled=amp_dtype is not None,
                    ):
                        game_logits.append(model(inputs).float().cpu().numpy())
                game_logits = np.concatenate(game_logits)
                temperature = float(method["temperature"])
                if method["aggregation"] == "prob_mean":
                    probabilities = softmax_numpy(game_logits, temperature).mean(axis=0)
                else:
                    probabilities = softmax_numpy(
                        game_logits.mean(axis=0, keepdims=True), temperature
                    )[0]
                if method["decoder"] == "expected_reward":
                    pred_id = int(expected_reward_decode(probabilities[None, :])[0])
                else:
                    pred_id = int(probabilities.argmax())
                rows.append(
                    {"question_id": row["question_id"], "pred_rank": ID_TO_RANK[pred_id]}
                )
                details.append(
                    {
                        "question_id": row["question_id"],
                        "split": split,
                        "num_valid_games": len(features),
                        "prediction": ID_TO_RANK[pred_id],
                        **{f"p_{rank}": float(probabilities[i]) for i, rank in enumerate(LEVELS)},
                    }
                )

    submission = pd.DataFrame(rows)
    if submission["question_id"].duplicated().any():
        raise AssertionError("duplicate question_id in submission")
    expected_ids = set()
    for path in test_files.values():
        expected_ids.update(pd.read_csv(path, usecols=["question_id"])["question_id"].astype(str))
    if set(submission["question_id"].astype(str)) != expected_ids:
        raise AssertionError("submission question_id set differs from test files")
    output = run_dir / f"submission_rank_{args.experiment}.csv"
    submission.to_csv(output, index=False)
    pd.DataFrame(details).to_csv(run_dir / "official_test_probabilities.csv", index=False)
    atomic_json(
        run_dir / "official_test_inference.json",
        {
            "created_at": utc_stamp(),
            "experiment": args.experiment,
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "method": method_name,
            "rows": int(len(submission)),
            "parse_failures": failures,
        },
    )
    print(output)
    return output


def export_artifacts(work_dir: Path) -> Path:
    destination = work_dir / "export.tar.gz"
    include = [work_dir / "manifests", work_dir / "runs"]
    with tarfile.open(destination, "w:gz") as archive:
        for path in include:
            if path.exists():
                archive.add(path, arcname=path.relative_to(work_dir))
    return destination


def self_test() -> None:
    import numpy as np
    import pandas as pd
    import torch

    probabilities = np.zeros((3, 10), dtype=np.float64)
    probabilities[0, 3] = 1.0
    probabilities[1, 4] = 1.0
    probabilities[2, 7] = 1.0
    assert official_score([3, 3, 3], [3, 4, 7]) == (1 + math.exp(-1)) / 3
    # Expected reward can prefer a central class supported by both neighbours.
    p = np.zeros((1, 10))
    p[0, 2:5] = [0.34, 0.32, 0.34]
    assert int(expected_reward_decode(p)[0]) == 3
    perfect_logits = torch.full((2, 10), -20.0)
    perfect_logits[0, 0] = 20.0
    perfect_logits[1, 5] = 20.0
    wrong_logits = torch.roll(perfect_logits, shifts=4, dims=1)
    labels = torch.tensor([0, 5])
    assert float(official_reward_loss(perfect_logits, labels)) < 1e-6
    assert float(official_reward_loss(wrong_logits, labels)) > 0.99
    assert float(ordinal_cdf_loss(perfect_logits, labels)) < 1e-6
    assert float(ordinal_cdf_loss(wrong_logits, labels)) > 0.99
    base = np.zeros((500, 19, 19), dtype=np.uint8)
    base[0, 1, 2] = 1
    base[1, 3, 4] = 1
    black = role_planes(base, 1)
    white = role_planes(base, 0)
    assert black.shape == (501, 19, 19)
    assert black[0, 1, 2] == 1 and white[1, 1, 2] == 1
    assert black[500].all() and not white[500].any()
    for transform in range(8):
        transformed = apply_d4(base, transform)
        assert transformed.shape == base.shape and transformed.sum() == base.sum()

    logits = {
        "row_ids": np.arange(10),
        "labels": np.full(10, 3),
        "colours": np.arange(10) % 2,
        "logits": np.tile(np.eye(10)[3] * 4.0, (10, 1)),
    }
    questions = pd.DataFrame(
        [{"question_id": "q1", "true_rank_id": 3, "num_games": 10, "row_ids": json.dumps(list(range(10)))}]
    )
    summary, temperatures, _, _ = evaluate_r02_r03(logits, questions)
    assert all(item["official_score"] == 1.0 for item in summary.values())
    assert set(temperatures) == {"prob_mean", "logit_mean"}
    if importlib.util.find_spec("sgfmill") is not None:
        setup = "(;GM[1]FF[4]SZ[19]AB[dd]AW[pd];B[pp];W[];B[dc])"
        official = parse_rank_features(setup, fixed_setup=False)
        fixed = parse_rank_features(setup, fixed_setup=True)
        assert fixed.shape == (500, 19, 19)
        assert fixed[-1].sum() == 1 and fixed[-2].sum() == 3
        assert not np.array_equal(official, fixed)
        capture = "(;GM[1]FF[4]SZ[19]AB[ba][ab][cb]AW[bb];B[bc])"
        captured = parse_rank_features(capture, fixed_setup=True)
        assert captured[-1].sum() == 0 and captured[-2].sum() == 4
        try:
            parse_rank_features("not an sgf", fixed_setup=True)
        except Exception:
            pass
        else:
            raise AssertionError("malformed SGF did not raise")
    else:
        print("self-test: sgfmill unavailable; parser cases deferred to Colab")
    print("self-test: PASS")


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--work-dir", type=Path, default=Path("/content/aicup-rank-work"))
    parser.add_argument("--seed", type=int, default=42)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    self_test_parser = sub.add_parser("self-test")

    bootstrap_parser = sub.add_parser("bootstrap")
    add_common_arguments(bootstrap_parser)
    bootstrap_parser.add_argument("--dataset-dir", type=Path)

    prepare_parser = sub.add_parser("prepare")
    add_common_arguments(prepare_parser)
    prepare_parser.add_argument("--dataset-dir", type=Path, required=True)
    prepare_parser.add_argument("--train-fraction", type=float, default=0.85)
    prepare_parser.add_argument("--dev-fraction", type=float, default=0.075)
    prepare_parser.add_argument("--feature-workers", type=int, default=min(8, os.cpu_count() or 2))
    prepare_parser.add_argument("--shard-size", type=int, default=1000)
    prepare_parser.add_argument(
        "--variant", choices=["auto", "b00", "fixed", "both"], default="auto"
    )

    for command in ("profile", "train", "evaluate"):
        current = sub.add_parser(command)
        add_common_arguments(current)
        current.add_argument("--experiment", choices=["b00", "r1"], required=True)
        current.add_argument("--feature-variant", choices=["b00", "fixed"], default="b00")
        current.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="bf16")
        current.add_argument("--batch-size", type=int, default=256)
        current.add_argument("--eval-batch-size", type=int, default=256)
        current.add_argument("--loader-workers", type=int, default=4)
        current.add_argument(
            "--shuffle-group-shards",
            type=int,
            default=10,
            help="Training-only number of shards mixed into one row-shuffle buffer.",
        )
        current.add_argument("--epochs", type=int, default=5)
        current.add_argument("--learning-rate", type=float, default=1e-3)
        current.add_argument("--warmup-fraction", type=float, default=0.03)
        current.add_argument("--ema-decay", type=float, default=0.999)
        current.add_argument(
            "--metric-loss-weight",
            type=float,
            default=0.35,
            help=(
                "R1-only weight for negative log expected official reward; B00 always "
                "uses the official cross-entropy objective unchanged."
            ),
        )
        current.add_argument(
            "--ordinal-loss-weight",
            type=float,
            default=0.10,
            help=(
                "R1-only weight for the squared CDF ordinal regularizer; B00 always "
                "uses the official cross-entropy objective unchanged."
            ),
        )
        current.add_argument("--profile-steps", type=int, default=300)
        current.add_argument("--max-wall-hours", type=float, default=7.5)
        current.add_argument("--log-every", type=int, default=250)
        current.add_argument("--diagnostic-rows", type=int, default=5000)
        current.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)

    compare_parser = sub.add_parser("compare")
    add_common_arguments(compare_parser)

    infer_parser = sub.add_parser("infer-test")
    add_common_arguments(infer_parser)
    infer_parser.add_argument("--experiment", choices=["b00", "r1"], required=True)
    infer_parser.add_argument("--tests-dir", type=Path, required=True)
    infer_parser.add_argument("--eval-batch-size", type=int, default=64)

    export_parser = sub.add_parser("export")
    add_common_arguments(export_parser)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_argument_parser().parse_args(argv)
    if args.command == "self-test":
        self_test()
        return
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    if args.command == "bootstrap":
        dataset = bootstrap(args.work_dir, args.dataset_dir)
        print(dataset)
        return
    if args.command == "prepare":
        install_missing_runtime_packages()
        df, audit = prepare_data(
            args.dataset_dir.resolve(),
            args.work_dir,
            args.seed,
            args.train_fraction,
            args.dev_fraction,
        )
        if args.variant == "auto":
            variants = ["b00"]
            if not audit["parser_audit"]["shared_feature_variant_allowed"]:
                variants.append("fixed")
        else:
            variants = [args.variant] if args.variant != "both" else ["b00", "fixed"]
        for variant in variants:
            extract_features(
                df,
                args.work_dir,
                variant,
                fixed_setup=variant == "fixed",
                workers=args.feature_workers,
                shard_size=args.shard_size,
            )
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        return
    if args.command == "profile":
        run_profile(args)
        return
    if args.command == "train":
        train_experiment(args)
        return
    if args.command == "evaluate":
        train_experiment(args)
        return
    if args.command == "compare":
        compare_runs(args.work_dir)
        return
    if args.command == "infer-test":
        infer_official_tests(args)
        return
    if args.command == "export":
        print(export_artifacts(args.work_dir))
        return
    raise AssertionError(args.command)


if __name__ == "__main__":
    main()
