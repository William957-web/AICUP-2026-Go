#!/usr/bin/env python3
"""Read and audit the four official player-identification pools.

Public API (standard library only)::

    source = DatasetSource("tests_20261111.zip")  # or a directory
    spec = POOLS["public2"]
    candidates = load_candidates(source, spec)
    questions = load_queries(source, spec)
    for sgf, target_color in query_games(questions[0]):
        ...

Both loaders return CSV row dictionaries and preserve string values, including
``num_games``. ``query_games`` converts that count to an integer and returns
only the occupied SGF/color pairs. Each file is resolved by an exact, unique
basename; a directory may contain the CSVs directly or in subdirectories.

Reference count checks can be disabled explicitly for synthetic tests with
``enforce_reference_counts=False``. Query tests may pass
``expected_questions=None, enforce_size_distribution=False``. Supported query
sizes, color rules, ID prefixes and unused-column checks remain enforced.

This module does not rewrite SGF move colors, insert handicap stones, train a
model, or impose one-to-one question/player matching. In particular, the new
rules permit repeated true players and candidates with no matching question.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator, TextIO


@dataclass(frozen=True)
class PoolSpec:
    key: str
    prefix: str
    candidates_filename: str
    queries_filename: str
    reference_games_per_player: int
    query_sizes: tuple[int, ...]
    allowed_colors: tuple[str, ...]

    @property
    def player_prefix(self) -> str:
        return self.prefix + "p_"

    @property
    def question_prefix(self) -> str:
        return self.prefix + "q_"

    @property
    def is_new(self) -> bool:
        return self.key in ("public2", "private2")


POOLS = {
    "public": PoolSpec("public", "pub_", "player_identification_candidates_public.csv",
                       "player_identification_test_public.csv", 100, (5, 10, 15, 20), ("B",)),
    "private": PoolSpec("private", "priv_", "player_identification_candidates_private.csv",
                        "player_identification_test_private.csv", 100, (5, 10, 15, 20), ("B",)),
    "public2": PoolSpec("public2", "pub2_", "player_identification_candidates2_public.csv",
                        "player_identification_test2_public.csv", 10, (1, 2, 3, 5), ("B", "W")),
    "private2": PoolSpec("private2", "priv2_", "player_identification_candidates2_private.csv",
                         "player_identification_test2_private.csv", 10, (1, 2, 3, 5), ("B", "W")),
}
POOL_ORDER = tuple(POOLS)
CANDIDATE_FIELDS = ("game_id", "player_id", "sgf_content", "color")
QUERY_FIELDS = ("question_id", "num_games", *[f"sgf_{i}" for i in range(1, 21)],
                *[f"color_{i}" for i in range(1, 21)])
HD_RE = re.compile(r"HD\[(\d+)\]")


def pool_spec(pool: str | PoolSpec) -> PoolSpec:
    if isinstance(pool, PoolSpec):
        return pool
    try:
        return POOLS[pool]
    except KeyError as exc:
        raise ValueError(f"Unknown pool {pool!r}; expected one of {POOL_ORDER}") from exc


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DatasetSource:
    """A ZIP archive or directory with uniquely named official CSV files.

    ``resolve`` returns the ZIP member name or relative directory filename.
    No extraction or writes are performed. ``file_info`` hashes the exact
    uncompressed CSV bytes; ``source_info`` also hashes the ZIP if applicable.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(f"Player-identification dataset does not exist: {self.path}")
        if self.path.is_dir():
            self.kind = "directory"
        elif self.path.is_file() and zipfile.is_zipfile(self.path):
            self.kind = "zip"
        else:
            raise ValueError(f"Expected a ZIP archive or CSV directory: {self.path}")

    def resolve(self, basename: str) -> str:
        if not basename or Path(basename).name != basename or "\\" in basename:
            raise ValueError(f"Expected a plain CSV basename, got {basename!r}")
        if self.kind == "zip":
            with zipfile.ZipFile(self.path) as archive:
                matches = [entry.filename for entry in archive.infolist()
                           if not entry.is_dir()
                           and PurePosixPath(entry.filename.replace("\\", "/")).name == basename]
        else:
            matches = [str(path.relative_to(self.path)) for path in self.path.rglob(basename)
                       if path.is_file() and path.name == basename]
        if not matches:
            raise FileNotFoundError(
                f"Missing required dataset file {basename!r} in {self.path}. "
                "The original 20261030 package does not contain candidates2/test2; "
                "provide the updated package containing all four pools.")
        if len(matches) != 1:
            raise ValueError(f"Ambiguous dataset file {basename!r} in {self.path}: {sorted(matches)}")
        return matches[0]

    @contextmanager
    def open_binary(self, basename: str):
        name = self.resolve(basename)
        if self.kind == "zip":
            with zipfile.ZipFile(self.path) as archive:
                with archive.open(name) as handle:
                    yield handle
        else:
            with (self.path / name).open("rb") as handle:
                yield handle

    @contextmanager
    def open_text(self, basename: str) -> Iterator[TextIO]:
        with self.open_binary(basename) as raw:
            with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
                yield handle

    def file_info(self, basename: str) -> dict:
        name = self.resolve(basename)
        digest = hashlib.sha256()
        count = 0
        with self.open_binary(basename) as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                count += len(chunk)
        return {"basename": basename, "source_filename": name,
                "bytes": count, "sha256": digest.hexdigest()}

    def source_info(self) -> dict:
        result = {"path": str(self.path), "kind": self.kind}
        if self.kind == "zip":
            result.update(bytes=self.path.stat().st_size, sha256=sha256(self.path))
        return result


SourceLike = str | Path | DatasetSource


def dataset_source(source: SourceLike) -> DatasetSource:
    return source if isinstance(source, DatasetSource) else DatasetSource(source)


def _read_rows(source: DatasetSource, basename: str, expected_fields: tuple[str, ...]) -> list[dict[str, str]]:
    with source.open_text(basename) as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        if fields is None or len(fields) != len(set(fields)):
            raise ValueError(f"Missing or duplicated CSV header in {basename}")
        if set(fields) != set(expected_fields):
            raise ValueError(f"Wrong columns in {basename}: missing={sorted(set(expected_fields)-set(fields))}, "
                             f"unexpected={sorted(set(fields)-set(expected_fields))}")
        rows = []
        for line, row in enumerate(reader, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Wrong number of CSV fields in {basename} near row {line}")
            rows.append(row)
    return rows


def _id(value: str, prefix: str, field: str, location: str) -> None:
    if value != value.strip() or not value.startswith(prefix) or len(value) == len(prefix):
        raise ValueError(f"Invalid {field} {value!r} in {location}; expected prefix {prefix!r}")


def load_candidates(source: SourceLike, pool: str | PoolSpec, *,
                    enforce_reference_counts: bool = True) -> list[dict[str, str]]:
    """Load candidate CSV rows, retaining their original fields and strings.

    Candidate cardinality is read from the data and may be any number >=5.
    A repeated game_id across different players is not rejected: a real
    head-to-head game may legitimately appear for both participants.
    """
    source, spec = dataset_source(source), pool_spec(pool)
    rows = _read_rows(source, spec.candidates_filename, CANDIDATE_FIELDS)
    players = Counter()
    for index, row in enumerate(rows, 2):
        location = f"{spec.candidates_filename}:{index}"
        _id(row["player_id"], spec.player_prefix, "player_id", location)
        if not row["game_id"].strip() or row["game_id"] != row["game_id"].strip():
            raise ValueError(f"Missing or whitespace-padded game_id in {location}")
        if not row["sgf_content"].strip():
            raise ValueError(f"Empty sgf_content in {location}")
        if row["color"] not in spec.allowed_colors:
            raise ValueError(f"Invalid target color {row['color']!r} in {location}; "
                             f"allowed={spec.allowed_colors}")
        players[row["player_id"]] += 1
    if len(players) < 5:
        raise ValueError(f"{spec.key} has {len(players)} candidate players; Top-5 requires at least 5")
    if enforce_reference_counts:
        invalid = {player: count for player, count in players.items()
                   if count != spec.reference_games_per_player}
        if invalid:
            raise ValueError(f"{spec.key} needs {spec.reference_games_per_player} references/player; "
                             f"mismatches={dict(list(invalid.items())[:10])}")
    return rows


def load_queries(source: SourceLike, pool: str | PoolSpec, *, expected_questions: int | None = 400,
                 enforce_size_distribution: bool = True) -> list[dict[str, str]]:
    """Load query CSVs without assuming unique answers or equal player counts."""
    source, spec = dataset_source(source), pool_spec(pool)
    rows = _read_rows(source, spec.queries_filename, QUERY_FIELDS)
    if expected_questions is not None and len(rows) != expected_questions:
        raise ValueError(f"{spec.key} has {len(rows)} questions, expected {expected_questions}")
    seen, sizes = set(), Counter()
    for index, row in enumerate(rows, 2):
        location = f"{spec.queries_filename}:{index}"
        _id(row["question_id"], spec.question_prefix, "question_id", location)
        if row["question_id"] in seen:
            raise ValueError(f"Repeated question_id {row['question_id']!r} in {location}")
        seen.add(row["question_id"])
        if not re.fullmatch(r"[0-9]+", row["num_games"]):
            raise ValueError(f"Invalid num_games {row['num_games']!r} in {location}")
        n = int(row["num_games"])
        if not 1 <= n <= 20 or n not in spec.query_sizes:
            raise ValueError(f"Unsupported num_games={n} in {location}; allowed={spec.query_sizes}")
        sizes[n] += 1
        for i in range(1, 21):
            sgf, color = row[f"sgf_{i}"], row[f"color_{i}"]
            if i <= n:
                if not sgf.strip() or color not in spec.allowed_colors:
                    raise ValueError(f"Missing SGF or invalid target color in {location}, game {i}")
            elif sgf.strip() or color.strip():
                raise ValueError(f"Nonblank unused SGF/color in {location}, game {i}")
    if enforce_size_distribution and dict(sizes) != {size: 100 for size in spec.query_sizes}:
        raise ValueError(f"{spec.key} needs 100 questions at each size {spec.query_sizes}; got {dict(sizes)}")
    return rows


def query_games(row: dict[str, str]) -> list[tuple[str, str]]:
    """Return occupied ``(sgf_content, target_color)`` pairs from a loaded row."""
    return [(row[f"sgf_{i}"], row[f"color_{i}"]) for i in range(1, int(row["num_games"]) + 1)]


def _hd(sgf: str) -> str:
    values = HD_RE.findall(sgf)
    if not values:
        return "missing"
    return str(int(values[0])) if len(values) == 1 else "multiple"


def audit_pool(source: SourceLike, pool: str | PoolSpec) -> dict:
    """Strict official-format audit with hashes, actual counts, color and HD."""
    source, spec = dataset_source(source), pool_spec(pool)
    candidates = load_candidates(source, spec)
    queries = load_queries(source, spec)
    refs = Counter(row["player_id"] for row in candidates)
    games = [game for row in queries for game in query_games(row)]
    composition = Counter("".join(sorted({color for _, color in query_games(row)})) for row in queries)
    return {
        "pool": spec.key, "prefix": spec.prefix, "source": source.source_info(),
        "candidates_file": source.file_info(spec.candidates_filename),
        "queries_file": source.file_info(spec.queries_filename),
        "candidate_rows": len(candidates), "candidate_players": len(refs),
        "references_per_player": dict(sorted(Counter(refs.values()).items())),
        "candidate_colors": dict(sorted(Counter(row["color"] for row in candidates).items())),
        "candidate_hd": dict(sorted(Counter(_hd(row["sgf_content"]) for row in candidates).items())),
        "candidate_id_range": [min(refs), max(refs)],
        "questions": len(queries), "question_games": len(games),
        "query_sizes": dict(sorted(Counter(int(row["num_games"]) for row in queries).items())),
        "query_colors": dict(sorted(Counter(color for _, color in games).items())),
        "query_hd": dict(sorted(Counter(_hd(sgf) for sgf, _ in games).items())),
        "question_color_composition": dict(sorted(composition.items())),
        "question_id_range": [min(row["question_id"] for row in queries),
                              max(row["question_id"] for row in queries)],
        "answer_constraint": "No one-to-one assignment constraint; repeated true players are allowed.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Updated ZIP archive or directory containing official CSVs")
    parser.add_argument("--pools", nargs="+", choices=POOL_ORDER, default=list(POOL_ORDER))
    args = parser.parse_args()
    source = DatasetSource(args.source)
    print(json.dumps({"status": "valid", "pools": [audit_pool(source, key) for key in args.pools]},
                     indent=2, ensure_ascii=False))
