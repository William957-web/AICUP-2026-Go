#!/usr/bin/env python3
"""Dense both-sides KataGo scan, HumanSL net or (DENSE_MODEL=main) a strong KataGo net: every move of BOTH players.

Runs on Colab through ``colab exec -f``. The existing ``humansl_remote.py`` scores 8 sampled moves of
the target player and returns one mean per game; this script scores every turn of the game (target and
opponent) and keeps the per-move values, so that all later modelling can be done on CPU.

Per turn and profile it stores: log-prob of the move actually played, policy entropy, top policy
probability, rank of the played move inside the policy, and the net's own scoreLead / winrate.

Design notes
- KataGo is restarted for every chunk of games (the earlier single-process 40-move run died after
  ~500 games), in-flight queries are bounded, and each finished chunk is written atomically, so an
  interrupted run keeps everything it finished and can be resumed.
- A query that KataGo rejects for an illegal move is retried once, truncated just before that move.

Environment
  DENSE_GAMES        input games (.jsonl or .jsonl.gz); each line has row_id, hd, moves [[colour, GTP], ...]
  DENSE_OUT          output directory
  DENSE_PROFILES     comma list, default rank_11k,rank_1d,rank_6d
  DENSE_THREADS / DENSE_BATCH   numAnalysisThreads / nnMaxBatchSize (default 128 / 128)
  DENSE_CHUNK_GAMES  games per KataGo process (default 500)
  DENSE_INFLIGHT     max queries in flight (default 96)
  DENSE_MAX_SECONDS  stop starting new chunks after this wall time (default 5400)
  DENSE_LIMIT_GAMES  only the first N games (smoke test)
  DENSE_SKIP_PARTS   comma list of part names the caller already holds; those chunks are not scanned again
  DENSE_BENCH        e.g. "32x64,128x128,256x256": time each config on the selected games, then exit
  DENSE_ENGINE_OVERRIDE  path to a stand-in engine executable (local dry runs only)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ENGINE_URL = "https://github.com/lightvector/KataGo/releases/download/v1.18.2/katago-v1.18.2-cuda12.8-cudnn9.8.0-linux-x64.zip"
ENGINE_SHA256 = "2cb197fc9bc2050f29112abb5b83cdbad63936cb4605d6e199772aedc9806c02"
MODEL_URL = "https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.bin.gz"
MODEL_SHA256 = "637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5"
# DENSE_MODEL=main scans with a strong KataGo net instead of the HumanSL net: one "profile" called "main",
# no humanSLProfile. Its raw policy says how AI-like a move is, its scoreLead gives points lost per move.
MAIN_MODEL_URL = os.environ.get("DENSE_MAIN_MODEL_URL", "https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz")
MODEL_KIND = os.environ.get("DENSE_MODEL", "human")
GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"
WORK = Path(os.environ.get("DENSE_WORK", "/content/humansl-pilot"))
ILLEGAL_RE = re.compile(r"[Ii]llegal move (\d+)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_verified(url: str, destination: Path, expected_sha: str) -> None:
    if destination.exists() and sha256(destination) == expected_sha:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    print(f"Downloading {url}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "AICUP-HumanSL-dense/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
        while block := response.read(8 * 1024 * 1024):
            output.write(block)
    observed = sha256(temporary)
    if observed != expected_sha:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {destination.name}: {observed}")
    temporary.replace(destination)


def prepare_engine():
    """Same engine, model and startup checks as humansl_remote.py."""
    override = os.environ.get("DENSE_ENGINE_OVERRIDE")
    if override:
        return [sys.executable, override], None, Path("fake-model"), os.environ.copy()
    archive = WORK / "katago-v1.18.2-cuda12.8-cudnn9.8.0-linux-x64.zip"
    download_verified(ENGINE_URL, archive, ENGINE_SHA256)
    if MODEL_KIND == "main":
        model = WORK / MAIN_MODEL_URL.rsplit("/", 1)[1]
        if not model.exists():
            print(f"Downloading {MAIN_MODEL_URL}", flush=True)
            temporary = model.with_suffix(".partial")
            request = urllib.request.Request(MAIN_MODEL_URL, headers={"User-Agent": "AICUP-dense/1.0"})
            with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
                while block := response.read(8 * 1024 * 1024):
                    output.write(block)
            temporary.replace(model)
        print(f"main model {model.name} sha256 {sha256(model)}", flush=True)
    else:
        model = WORK / "b18c384nbt-humanv0.bin.gz"
        download_verified(MODEL_URL, model, MODEL_SHA256)
    executable = WORK / "katago"
    example_config = WORK / "analysis_example.cfg"
    with zipfile.ZipFile(archive) as contents:
        for name, destination in (("katago", executable), ("analysis_example.cfg", example_config)):
            if not destination.exists():
                destination.write_bytes(contents.read(name))
    executable.chmod(0o755)
    env = os.environ.copy()
    env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
    try:
        import torch

        nvidia = Path(torch.__file__).resolve().parent.parent / "nvidia"
        libraries = [str(path) for path in nvidia.glob("*/lib") if path.is_dir()]
        libraries.extend(["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"])
        env["LD_LIBRARY_PATH"] = ":".join(libraries + [env.get("LD_LIBRARY_PATH", "")])
    except ImportError:
        pass
    version = subprocess.run([str(executable), "version"], env=env, text=True, capture_output=True, timeout=180)
    if version.returncode != 0:
        raise RuntimeError(f"KataGo startup failed: {(version.stdout + version.stderr)[-2000:]}")
    print((version.stdout + version.stderr)[-400:], flush=True)
    return [str(executable)], example_config, model, env


def write_config(example_config: Path | None, threads: int, batch: int) -> Path | None:
    if example_config is None:
        return None
    text = example_config.read_text()
    replacements = {
        "maxVisits": "1",
        "numAnalysisThreads": str(threads),
        "numSearchThreadsPerAnalysisThread": "1",
        "nnMaxBatchSize": str(batch),
        "nnCacheSizePowerOfTwo": "18",
    }
    for key, value in replacements.items():
        text, count = re.subn(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text)
        if count != 1:
            raise RuntimeError(f"Expected one {key} in analysis config, found {count}")
    config = WORK / f"analysis_dense_{threads}x{batch}.cfg"
    config.write_text(text)
    return config


def gtp_policy_index(location: str) -> int:
    if location.lower() == "pass":
        return 361
    column = GTP_COLUMNS.index(location[0].upper())
    row_from_top = 19 - int(location[1:])
    if not 0 <= row_from_top < 19:
        raise ValueError(f"Invalid GTP location {location}")
    return row_from_top * 19 + column


def read_games(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    games = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                game = json.loads(line)
                games.append({"row_id": int(game["row_id"]), "hd": int(game["hd"]), "moves": game["moves"]})
    if len({game["row_id"] for game in games}) != len(games):
        raise ValueError("Duplicate row_id in input")
    limit = int(os.environ.get("DENSE_LIMIT_GAMES", "0"))
    return games[:limit] if limit > 0 else games


def parse_response(line: str):
    """Return (id, turn, policy array | None, rootInfo dict, error text | None, payload)."""
    payload = json.loads(line)
    policy = payload.get("policy", payload.get("humanPolicy"))
    if policy is not None:
        policy = np.array(policy, dtype=np.float32)
    return payload.get("id"), payload.get("turnNumber"), policy, payload.get("rootInfo") or {}, payload.get("error"), payload


class Store:
    """Per-chunk arrays, one row per (game, turn), one column per profile."""

    def __init__(self, games: list[dict], profiles: list[str]):
        self.games = games
        self.lengths = np.array([len(game["moves"]) for game in games], dtype=np.int32)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)]).astype(np.int64)
        total, count = int(self.offsets[-1]), len(profiles)
        self.logp = np.full((total, count), np.nan, dtype=np.float32)
        self.entropy = np.full((total, count), np.nan, dtype=np.float16)
        self.pmax = np.full((total, count), np.nan, dtype=np.float16)
        self.prank = np.full((total, count), -1, dtype=np.int16)
        self.score = np.full((total, count), np.nan, dtype=np.float16)
        self.winrate = np.full((total, count), np.nan, dtype=np.float16)
        self.actual = [np.array([gtp_policy_index(move[1]) for move in game["moves"]], dtype=np.int32) for game in games]

    def put(self, game_index: int, profile_index: int, turn: int, policy: np.ndarray, root: dict) -> None:
        row = int(self.offsets[game_index]) + turn
        probability = float(policy[self.actual[game_index][turn]])
        legal = policy[policy > 0]
        self.logp[row, profile_index] = math.log(max(probability, 1e-12))
        self.entropy[row, profile_index] = float(-(legal * np.log(legal)).sum())
        self.pmax[row, profile_index] = float(legal.max()) if legal.size else 0.0
        self.prank[row, profile_index] = int((policy > probability).sum())
        self.score[row, profile_index] = float(np.clip(root.get("scoreLead", np.nan), -400, 400))
        self.winrate[row, profile_index] = float(root.get("winrate", np.nan))


def run_engine(command, config, model, env, store: Store, profiles, queries, log_path: Path, max_seconds: float, inflight: int):
    """queries: list of (game_index, profile_index, number_of_moves_to_use). Returns (failures, stats)."""
    games = store.games
    pending = {}
    for game_index, profile_index, used in queries:
        pending[f"{games[game_index]['row_id']}|{profile_index}"] = [game_index, profile_index, used, used]
    semaphore = threading.BoundedSemaphore(inflight)
    failures, writer_error, timed_out = [], [], [False]
    argv = command + (["analysis", "-config", str(config), "-model", str(model)] if config is not None else [])
    with log_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True,
                                   encoding="utf-8", bufsize=1, env=env)

        def write_queries() -> None:
            try:
                for game_index, profile_index, used in queries:
                    semaphore.acquire()
                    game = games[game_index]
                    query = {
                        "id": f"{game['row_id']}|{profile_index}",
                        "moves": game["moves"][:used],
                        "rules": "japanese",
                        "komi": 6.5 if game["hd"] == 0 else 0.0,
                        "boardXSize": 19,
                        "boardYSize": 19,
                        "analyzeTurns": list(range(used)),
                        "maxVisits": 1,
                        "includePolicy": True,
                        "analysisPVLen": 1,
                        "overrideSettings": ({"ignorePreRootHistory": False} if profiles[profile_index] == "main" else
                                             {"humanSLProfile": profiles[profile_index], "ignorePreRootHistory": False}),
                    }
                    process.stdin.write(json.dumps(query, separators=(",", ":")) + "\n")
                process.stdin.close()
            except Exception as exc:  # noqa: BLE001 - reported in the chunk summary
                writer_error.append(f"{type(exc).__name__}: {exc}")
                try:
                    process.stdin.close()
                except OSError:
                    pass

        def stop_on_timeout() -> None:
            timed_out[0] = True
            process.terminate()

        writer = threading.Thread(target=write_queries, daemon=True)
        timer = threading.Timer(max_seconds, stop_on_timeout)
        started = time.time()
        writer.start()
        timer.start()
        received, first_at, last_print, bad_lines = 0, None, started, 0
        try:
            for line in process.stdout:
                try:
                    identifier, turn, policy, root, error, payload = parse_response(line)
                except (ValueError, KeyError):
                    bad_lines += 1
                    continue
                if payload.get("isDuringSearch"):
                    continue
                item = pending.get(identifier)
                if item is None:
                    if "warning" not in payload:
                        bad_lines += 1
                    continue
                if error is not None:
                    match = ILLEGAL_RE.search(str(error))
                    failures.append((item[0], item[1], item[2], int(match.group(1)) if match else -1, str(error)[:200]))
                    del pending[identifier]
                    semaphore.release()
                    continue
                if policy is None or policy.size != 362 or turn is None or not 0 <= int(turn) < item[2]:
                    if "warning" not in payload:
                        bad_lines += 1
                    continue
                store.put(item[0], item[1], int(turn), policy, root)
                received += 1
                if first_at is None:
                    first_at = time.time()
                item[3] -= 1
                if item[3] == 0:
                    del pending[identifier]
                    semaphore.release()
                now = time.time()
                if now - last_print > 30:
                    last_print = now
                    print(f"    {received} responses, {received / max(now - (first_at or now), 1e-6):.0f}/s", flush=True)
        finally:
            timer.cancel()
            writer.join(timeout=10)
        return_code = process.wait(timeout=60)
    elapsed = time.time() - (first_at or started)
    stats = {"received": received, "seconds": round(time.time() - started, 2), "rate": round(received / max(elapsed, 1e-6), 1),
             "unfinished_queries": len(pending), "bad_lines": bad_lines, "writer_error": writer_error,
             "timed_out": timed_out[0], "return_code": return_code}
    return failures, stats


def save_part(path: Path, store: Store, profiles) -> None:
    temporary = path.with_suffix(".partial.npz")
    np.savez_compressed(temporary, row_id=np.array([game["row_id"] for game in store.games], dtype=np.int64),
                        n_turns=store.lengths, profiles=np.array(profiles), logp=store.logp, entropy=store.entropy,
                        pmax=store.pmax, prank=store.prank, score=store.score, winrate=store.winrate)
    temporary.replace(path)


def main() -> None:
    started = time.time()
    games_path = Path(os.environ.get("DENSE_GAMES", "/content/dense-games.jsonl.gz"))
    output = Path(os.environ.get("DENSE_OUT", "/content/dense-out"))
    profiles = [name for name in os.environ.get("DENSE_PROFILES", "rank_11k,rank_1d,rank_6d").split(",") if name]
    if MODEL_KIND == "main":
        profiles = ["main"]
    threads, batch = int(os.environ.get("DENSE_THREADS", "128")), int(os.environ.get("DENSE_BATCH", "128"))
    chunk_games = int(os.environ.get("DENSE_CHUNK_GAMES", "500"))
    inflight = int(os.environ.get("DENSE_INFLIGHT", "96"))
    max_seconds = float(os.environ.get("DENSE_MAX_SECONDS", "5400"))
    output.mkdir(parents=True, exist_ok=True)
    games = read_games(games_path)
    if not games or not profiles:
        raise ValueError("No games or profiles selected")
    command, example_config, model, env = prepare_engine()
    total_turns = sum(len(game["moves"]) for game in games)
    print(f"games {len(games)}  turns {total_turns}  profiles {profiles}  evaluations {total_turns * len(profiles)}", flush=True)

    bench = os.environ.get("DENSE_BENCH", "")
    if bench and bench.lower() not in ("off", "none", "0"):   # the kernel keeps env values between cells: "off" overrides
        results = []
        for spec in bench.split(","):
            t, b = (int(value) for value in spec.split("x"))
            store = Store(games, profiles)
            queries = [(g, p, len(games[g]["moves"])) for g in range(len(games)) for p in range(len(profiles))]
            _, stats = run_engine(command, write_config(example_config, t, b), model, env, store, profiles, queries,
                                  output / f"bench_{spec}.stderr.log", 600, max(inflight, t // 2))
            results.append({"threads": t, "batch": b, **stats})
            print("BENCH", json.dumps(results[-1]), flush=True)
        (output / "bench.json").write_text(json.dumps(results, indent=2) + "\n")
        return

    config = write_config(example_config, threads, batch)
    summary = {"games": len(games), "profiles": profiles, "threads": threads, "batch": batch, "chunks": [],
               "input_sha256": sha256(games_path), "engine_sha256": ENGINE_SHA256, "model_kind": MODEL_KIND,
               "model_file": str(model), "model_sha256": sha256(model) if Path(model).exists() else None}
    complete = True
    skip = {name for name in os.environ.get("DENSE_SKIP_PARTS", "").split(",") if name.startswith("part_")}
    skipped_games = 0

    def write_progress() -> None:
        """Rewritten after every chunk so the local side can fetch finished parts while the scan is still running."""
        temporary = output / "progress.json.partial"
        temporary.write_text(json.dumps({"updated": time.time(), "chunks": summary["chunks"]}) + "\n")
        temporary.replace(output / "progress.json")

    for index, begin in enumerate(range(0, len(games), chunk_games)):
        chunk = games[begin:begin + chunk_games]
        name = f"part_{index:04d}"
        if name in skip:                                   # already downloaded and verified by the local orchestrator
            skipped_games += len(chunk)
            continue
        part_path, meta_path = output / f"{name}.npz", output / f"{name}.json"
        ids_hash = hashlib.sha256(",".join(str(game["row_id"]) for game in chunk).encode()).hexdigest()
        if part_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("status") == "complete" and meta.get("row_ids_sha256") == ids_hash and meta.get("profiles") == profiles:
                summary["chunks"].append(meta)
                write_progress()
                continue
        if time.time() - started > max_seconds:
            complete = False
            print(f"wall budget reached before {name}; stopping", flush=True)
            break
        store = Store(chunk, profiles)
        queries = [(g, p, len(chunk[g]["moves"])) for g in range(len(chunk)) for p in range(len(profiles))]
        chunk_seconds = max(300.0, 3.0 * len(queries) * 250 / 1500.0)
        failures, stats = run_engine(command, config, model, env, store, profiles, queries, output / f"{name}.stderr.log", chunk_seconds, inflight)
        retried = []
        retry = [(g, p, bad) for g, p, used, bad, _ in failures if 0 < bad < used]
        if retry:
            more_failures, retry_stats = run_engine(command, config, model, env, store, profiles, retry,
                                                    output / f"{name}.retry.stderr.log", 300, inflight)
            retried = [{"row_id": chunk[g]["row_id"], "profile": profiles[p], "kept_moves": bad} for g, p, bad in retry]
            failures = [f for f in failures if not (0 < f[3] < f[2])] + more_failures
            stats["retry"] = retry_stats
        expected = sum(int(length) for length in store.lengths) * len(profiles)
        missing = int(np.isnan(store.logp).sum())
        truncated_turns = sum(len(chunk[g]["moves"]) - bad for g, p, bad in retry)
        status = "complete" if (missing == truncated_turns and not failures and stats["return_code"] == 0
                                and not stats["timed_out"] and not stats["writer_error"]) else "partial"
        meta = {"name": name, "status": status, "games": len(chunk), "row_ids_sha256": ids_hash, "profiles": profiles,
                "expected": expected, "missing": missing, "truncated": retried,
                "failures": [{"row_id": chunk[g]["row_id"], "profile": profiles[p], "error": text} for g, p, _, _, text in failures][:20],
                **stats}
        save_part(part_path, store, profiles)
        meta["part_sha256"] = sha256(part_path)
        meta["part_bytes"] = part_path.stat().st_size
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        summary["chunks"].append(meta)
        write_progress()
        done = skipped_games + sum(item["games"] for item in summary["chunks"])
        print(f"{name}: {status}  {stats['received']} responses at {stats['rate']}/s  games {done}/{len(games)}  "
              f"elapsed {time.time() - started:.0f}s", flush=True)
        if status != "complete":
            complete = False
            if stats["return_code"] != 0 and stats["received"] == 0:
                tail = (output / f"{name}.stderr.log").read_text(errors="replace")[-1500:]
                raise RuntimeError(f"KataGo produced nothing for {name}; stderr tail:\n{tail}")
    summary["skipped_parts"] = sorted(skip)
    summary["status"] = "complete" if complete and skipped_games + sum(item["games"] for item in summary["chunks"]) == len(games) else "partial"
    summary["wall_seconds"] = round(time.time() - started, 1)
    summary["responses"] = sum(item["received"] for item in summary["chunks"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "chunks"}, indent=2), flush=True)
    print("PARTS", json.dumps([item["name"] for item in summary["chunks"]]), flush=True)


if __name__ == "__main__":
    main()
