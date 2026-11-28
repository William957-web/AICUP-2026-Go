#!/usr/bin/env python3
"""Validate legacy 800-row or updated 1,600-row player submissions.

Accept a ZIP or an extracted directory. Auto mode requires all four pools
whenever any new-pool files are present. Candidate counts are read from their
own pools; no one-to-one question/player mapping is assumed. Membership is
intentionally stricter than the organizer's parser: an unknown candidate with
a valid prefix is rejected here instead of passing as a non-scoring answer.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
from typing import TextIO
import zipfile


@dataclass(frozen=True)
class Pool:
    name: str
    prefix: str
    questions: str
    candidates: str


POOLS = (
    Pool("public", "pub_", "player_identification_test_public.csv",
         "player_identification_candidates_public.csv"),
    Pool("private", "priv_", "player_identification_test_private.csv",
         "player_identification_candidates_private.csv"),
    Pool("public2", "pub2_", "player_identification_test2_public.csv",
         "player_identification_candidates2_public.csv"),
    Pool("private2", "priv2_", "player_identification_test2_private.csv",
         "player_identification_candidates2_private.csv"),
)
SUBMISSION_COLUMNS = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]
DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "aicup2026_player_identification_tests_20261030.zip"


def read_rows(handle: TextIO, label: str, required: set[str], *, exact_columns=None) -> list[dict]:
    reader = csv.DictReader(handle, strict=True)
    fields = reader.fieldnames
    if (fields is None or len(fields) != len(set(fields))
            or not required.issubset(fields)):
        raise ValueError(f"Missing or duplicate CSV columns in {label}: {fields}")
    if exact_columns is not None and fields != exact_columns:
        raise ValueError(f"Wrong CSV columns in {label}: {fields}; expected {exact_columns}")
    rows = []
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Extra or missing CSV fields in {label}, line {reader.line_num}")
        rows.append(row)
    return rows


def read_zip_csv(archive: zipfile.ZipFile, basename: str) -> list[dict]:
    """Retain the original helper API, but reject malformed CSV records."""
    names = [name for name in archive.namelist() if Path(name).name == basename]
    if len(names) != 1:
        raise ValueError(f"Expected one {basename}, got {names}")
    with archive.open(names[0]) as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as handle:
            return read_rows(handle, basename, set())


def checked_id(value: str, prefix: str, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"Empty or whitespace-padded ID in {label}: {value!r}")
    if not value.startswith(prefix):
        raise ValueError(f"Wrong ID prefix in {label}: {value!r}; expected {prefix!r}")
    return value


def load_pools(dataset: Path, mode: str = "auto") -> tuple[str, dict, dict, dict]:
    if mode not in ("auto", "legacy", "updated"):
        raise ValueError(f"Unknown validation mode: {mode}")
    with ExitStack() as stack:
        if dataset.is_dir():
            paths = [path for path in dataset.rglob("*.csv") if path.is_file()]
            names = {path.name for path in paths}

            def read(basename, required):
                matches = [path for path in paths if path.name == basename]
                if len(matches) != 1:
                    raise ValueError(f"Expected one {basename} in {dataset}, found {len(matches)}")
                with matches[0].open(newline="", encoding="utf-8-sig") as handle:
                    return read_rows(handle, str(matches[0]), required)
        else:
            archive = stack.enter_context(zipfile.ZipFile(dataset))
            names = {Path(name).name for name in archive.namelist()}

            def read(basename, required):
                rows = read_zip_csv(archive, basename)
                if not rows or not required.issubset(rows[0]):
                    raise ValueError(f"Empty CSV or missing columns {sorted(required)} in {basename}")
                return rows

        new_files = {filename for pool in POOLS[2:]
                     for filename in (pool.questions, pool.candidates)}
        selected_mode = ("updated" if names & new_files else "legacy") if mode == "auto" else mode
        selected = POOLS if selected_mode == "updated" else POOLS[:2]
        required_files = {filename for pool in selected
                          for filename in (pool.questions, pool.candidates)}
        missing = required_files - names
        if missing:
            raise ValueError(f"Incomplete {selected_mode} dataset; missing: {sorted(missing)}")

        questions, candidates, prefixes = {}, {}, {}
        all_questions = set()
        for pool in selected:
            rows = read(pool.questions, {"question_id"})
            ids = [checked_id(row["question_id"], pool.prefix, pool.questions) for row in rows]
            if len(set(ids)) != len(ids):
                raise ValueError(f"Duplicate source question IDs in {pool.questions}")
            if len(ids) != 400:
                raise ValueError(f"Expected 400 source questions in {pool.questions}, got {len(ids)}")
            if all_questions & set(ids):
                raise ValueError(f"Source questions overlap pools: {pool.name}")
            all_questions.update(ids)
            questions[pool.name] = set(ids)
            # Multiple reference games legitimately repeat the same player ID.
            players = {checked_id(row["player_id"], pool.prefix, pool.candidates)
                       for row in read(pool.candidates, {"player_id"})}
            if len(players) < 5:
                raise ValueError(f"Fewer than five distinct candidates in {pool.candidates}")
            candidates[pool.name] = players
            prefixes[pool.name] = pool.prefix
    return selected_mode, questions, candidates, prefixes


def validate(submission: Path, tests_zip: Path, *, mode: str = "auto") -> dict:
    """Validate against a ZIP or directory; preserve validate(path, zip) calls."""
    submission, tests_zip = Path(submission), Path(tests_zip)
    selected_mode, questions, candidates, prefixes = load_pools(tests_zip, mode)
    expected = set().union(*questions.values())
    with submission.open(newline="", encoding="utf-8-sig") as handle:
        rows = read_rows(handle, str(submission), set(SUBMISSION_COLUMNS),
                         exact_columns=SUBMISSION_COLUMNS)
    actual = [row["question_id"] for row in rows]
    if len(set(actual)) != len(actual):
        raise ValueError("Duplicate submission question IDs")
    missing, unknown = expected - set(actual), set(actual) - expected
    if missing or unknown:
        raise ValueError(f"Question coverage mismatch: missing {len(missing)} {sorted(missing)[:5]}, "
                         f"unknown {len(unknown)} {sorted(unknown)[:5]}")
    expected_count = 1600 if selected_mode == "updated" else 800
    if len(rows) != expected_count or len(expected) != expected_count:
        raise ValueError(f"Expected {expected_count} submission questions, got {len(rows)}")
    pool_by_question = {question_id: pool for pool, ids in questions.items() for question_id in ids}
    for row in rows:
        question_id = row["question_id"]
        pool = pool_by_question[question_id]
        top = [checked_id(row[f"top_{k}"], prefixes[pool], question_id) for k in range(1, 6)]
        if len(set(top)) != 5:
            raise ValueError(f"Repeated candidate for {question_id}")
        outside = set(top) - candidates[pool]
        if outside:
            raise ValueError(f"Candidate not in the exact {pool} pool for {question_id}: {sorted(outside)}")
    return {"valid": True, "mode": selected_mode, "rows": len(rows),
            "questions": {pool: len(ids) for pool, ids in questions.items()},
            "candidates": {pool: len(ids) for pool, ids in candidates.items()},
            "sha256": hashlib.sha256(submission.read_bytes()).hexdigest(),
            "correctness": "Format and exact pool membership only; no hidden labels available.",
            "strict_candidate_membership": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", type=Path, help="ZIP archive or extracted dataset directory")
    source.add_argument("--tests-zip", type=Path, help="Legacy spelling for the dataset ZIP path")
    parser.add_argument("--mode", choices=("auto", "legacy", "updated"), default="auto")
    args = parser.parse_args()
    try:
        report = validate(args.submission, args.dataset or args.tests_zip or DEFAULT_ARCHIVE,
                          mode=args.mode)
    except (ValueError, OSError, csv.Error, UnicodeError, zipfile.BadZipFile) as error:
        parser.exit(2, f"Validation failed: {error}\n")
    print(json.dumps(report, indent=2))
