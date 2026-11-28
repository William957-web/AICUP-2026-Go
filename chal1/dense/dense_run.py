#!/usr/bin/env python3
"""Run dense both-sides HumanSL scans on one Colab GPU session, with hard compute-unit guards.

Example (from chal1/):
  python3 dense/dense_run.py --max-cu 12 --session dense-scan \
      --job cohort20=artifacts/20261104-cohort20/games.jsonl.gz \
      --reference cohort20=artifacts/20261104-cohort20/humansl_features.csv

Robustness (learned the hard way on 2026-11-11, when a local network reset silently killed both exec
streams and Colab reclaimed the idle VMs twenty minutes later, taking every undownloaded part with them):
  * finished parts are downloaded and hash-checked WHILE the scan runs, not at the end;
  * an exec stream that goes silent is killed and replaced, the remote scan simply resumes;
  * a lost session is re-allocated and the scan continues from the parts already on local disk;
  * re-running the same command later is safe: complete jobs are skipped, partial ones resumed.
`--stage plan` only prints the estimate and touches nothing remote.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REMOTE_SCRIPT = HERE / "dense_scan_remote.py"
WATCH_SCRIPT = HERE / "dense_watch.py"
ASSUMED_RATE = 2900.0       # evaluations per second measured on an A100 with 128 analysis threads
ASSUMED_CU_PER_HOUR = 6.73  # A100 rate


def colab(*args: str, timeout: float = 180, check: bool = True):
    result = subprocess.run(["colab", *map(str, args)], text=True, capture_output=True, timeout=timeout)
    if check and result.returncode != 0:
        raise RuntimeError(f"colab {' '.join(map(str, args[:3]))} failed: {(result.stdout + result.stderr)[-800:]}")
    return result


def usage(attempts: int = 5) -> dict:
    """Account balance / rate / active assignments. Retried: a single dropped connection must not end a run."""
    text = ""
    for attempt in range(attempts):
        result = colab("usage", check=False)
        text = result.stdout + result.stderr
        balance = re.search(r"Current balance:\s*([\d.]+)", text)
        rate = re.search(r"Usage rate:\s*([\d.]+)/hr", text)
        active = re.search(r"Active assignments:\s*(\d+)", text)
        if balance and rate and active:
            return {"balance": float(balance[1]), "rate": float(rate[1]), "active": int(active[1])}
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Could not read colab usage: {text[-400:]}")


def session_alive(session: str, attempts: int = 4) -> bool:
    """True if the session exists. A failed status call (network blip) is retried instead of being read as 'gone':
    treating a live session as lost makes the caller stop and re-allocate it."""
    missing = 0
    for attempt in range(attempts):
        result = colab("status", "-s", session, timeout=120, check=False)
        text = result.stdout + result.stderr
        if result.returncode == 0 and f"[{session}]" in text and "not found" not in text.lower():
            return True
        if "not found" in text.lower():
            missing += 1
            if missing >= 2:
                return False
        time.sleep(10 * (attempt + 1))
    return False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def count_turns(path: Path) -> tuple[int, int]:
    games = turns = 0
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                games += 1
                turns += len(json.loads(line)["moves"])
    return games, turns


def remote_exec(session: str, env: dict, log_path: Path, first_line_seconds: float, stall_seconds: float,
                hard_seconds: float, tick=None) -> str:
    """Run the remote script once. Returns 'ok', 'error', or 'stalled' (client killed because the stream went silent)."""
    command = ["colab", "exec", "-s", session, "-f", str(REMOTE_SCRIPT), "--timeout", str(int(hard_seconds))]
    for key, value in env.items():
        command += ["--env", f"{key}={value}"]
    started = time.time()
    lines: queue.Queue = queue.Queue()
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n=== {datetime.now(timezone.utc).isoformat()} {json.dumps({k: str(v)[:80] for k, v in env.items()})}\n")
        log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def pump() -> None:
            for line in process.stdout:
                lines.put(line)
            lines.put(None)

        threading.Thread(target=pump, daemon=True).start()
        last_line, seen, outcome, last_tick = time.time(), False, None, time.time()
        while outcome is None:
            try:
                line = lines.get(timeout=5)
            except queue.Empty:
                line = ""
            now = time.time()
            if line is None:
                outcome = "ok" if process.wait(timeout=60) == 0 else "error"
            elif line:
                log.write(line)
                log.flush()
                last_line, seen = now, True
                if re.match(r"\s*(part_\d+:|BENCH|games \d+|wall budget)", line):
                    print("   remote:", line.rstrip()[:170], flush=True)
                if "Connection was lost" in line:      # the CLI prints this and then hangs; do not wait for the stall timer
                    process.kill()
                    outcome = "error"
            elif (seen and now - last_line > stall_seconds) or (not seen and now - started > first_line_seconds) \
                    or now - started > hard_seconds + 120:
                process.kill()
                outcome = "stalled"
            if tick is not None and now - last_tick > 45:
                last_tick = now
                try:
                    tick()
                except Exception as exc:  # noqa: BLE001 - syncing is retried on the next tick
                    log.write(f"[sync error] {exc!r}\n")
    print(f"   cell {outcome} after {time.time() - started:.0f}s", flush=True)
    return outcome


def download(session: str, remote: str, local: Path, retries: int = 3) -> bool:
    local.parent.mkdir(parents=True, exist_ok=True)
    temporary = local.with_name(local.name + ".download")
    for attempt in range(retries):
        temporary.unlink(missing_ok=True)
        result = colab("download", "-s", session, remote, str(temporary), timeout=600, check=False)
        if result.returncode == 0 and temporary.exists() and temporary.stat().st_size > 0:
            temporary.replace(local)
            return True
        time.sleep(3 * (attempt + 1))
    temporary.unlink(missing_ok=True)
    return False


def local_parts(job_dir: Path) -> dict[str, dict]:
    """Verified parts on local disk: name -> chunk meta."""
    parts = {}
    for meta_path in sorted(job_dir.glob("part_*.json")):
        meta = json.loads(meta_path.read_text())
        part = job_dir / f"{meta['name']}.npz"
        if meta.get("status") == "complete" and part.exists() and part.stat().st_size == meta.get("part_bytes"):
            parts[meta["name"]] = meta
    return parts


def sync_parts(session: str, remote_out: str, job_dir: Path) -> int:
    """Download every finished remote part that is not yet on local disk. Safe to call while the scan runs."""
    progress = job_dir / "progress.remote.json"
    if not download(session, f"{remote_out}/progress.json", progress, retries=1):
        return 0
    have, fetched = local_parts(job_dir), 0
    for chunk in json.loads(progress.read_text()).get("chunks", []):
        if chunk.get("status") != "complete" or chunk["name"] in have:
            continue
        part = job_dir / f"{chunk['name']}.npz"
        if download(session, f"{remote_out}/{chunk['name']}.npz", part) and sha256(part) == chunk["part_sha256"]:
            (job_dir / f"{chunk['name']}.json").write_text(json.dumps(chunk, indent=2) + "\n")
            fetched += 1
        else:
            part.unlink(missing_ok=True)
    return fetched


def verify_smoke(part_path: Path, games_path: Path, reference_csv: Path | None) -> dict:
    """Recompute the existing 8-move per-game means from the dense output and compare with the old features."""
    import pandas as pd

    part = np.load(part_path)
    profiles = [str(name) for name in part["profiles"]]
    offsets = np.concatenate([[0], np.cumsum(part["n_turns"])])
    games = {}
    with gzip.open(games_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            game = json.loads(line)
            games[int(game["row_id"])] = game
    report = {"games": int(len(part["row_id"])), "nan_cells": int(np.isnan(part["logp"]).sum())}
    for position, row_id in enumerate(part["row_id"]):
        if int(part["n_turns"][position]) != len(games[int(row_id)]["moves"]):
            raise RuntimeError(f"Turn count mismatch for row {row_id}")
    if reference_csv is not None:
        reference = pd.read_csv(reference_csv).set_index("row_id")
        new_values, old_values = [], []
        for position, row_id in enumerate(part["row_id"]):
            game = games[int(row_id)]
            if "turns" not in game or int(row_id) not in reference.index:
                continue
            block = part["logp"][offsets[position]:offsets[position + 1]]
            for index, profile in enumerate(profiles):
                column = f"logp_{profile}"
                if column in reference.columns:
                    new_values.append(float(block[game["turns"], index].mean()))
                    old_values.append(float(reference.loc[int(row_id), column]))
        if not new_values:
            raise RuntimeError("Smoke output shares no game/profile with the reference features")
        new_values, old_values = np.array(new_values), np.array(old_values)
        # KataGo runs with nnRandomize=true (a random board symmetry per evaluation), so single values differ a
        # little between runs, most for very unlikely moves. Agreement is judged on correlation and bias.
        report.update(compared=int(len(new_values)), correlation=float(np.corrcoef(new_values, old_values)[0, 1]),
                      mean_signed_diff=float((new_values - old_values).mean()),
                      mean_abs_diff=float(np.abs(new_values - old_values).mean()))
        if report["correlation"] < 0.97 or abs(report["mean_signed_diff"]) > 0.03:
            raise RuntimeError(f"Dense scan disagrees with the existing features: {report}")
    if report["nan_cells"]:
        raise RuntimeError(f"Smoke output has missing cells: {report}")
    return report


def allocate(session: str, gpus: str, attempts: int, wait: float) -> str:
    for attempt in range(attempts):
        for gpu in gpus.split(","):
            new = colab("new", "-s", session, "--gpu", gpu, timeout=600, check=False)
            if new.returncode == 0 and session_alive(session):
                return gpu
            text = (new.stdout + new.stderr).strip()
            print(f"   {gpu} not allocated (attempt {attempt + 1}): {text.splitlines()[-1][-120:] if text else '?'}", flush=True)
            colab("stop", "-s", session, timeout=120, check=False)
        time.sleep(wait)
    raise RuntimeError("No GPU could be allocated")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", action="append", required=True, metavar="NAME=GAMES.jsonl.gz")
    parser.add_argument("--reference", action="append", default=[], metavar="NAME=features.csv")
    parser.add_argument("--out", type=Path, default=HERE.parent / "artifacts" / "20261111-dense")
    parser.add_argument("--profiles", default="rank_11k,rank_1d,rank_6d")
    parser.add_argument("--max-cu", type=float, required=True, help="stop the session once the ACCOUNT balance has dropped by this much")
    parser.add_argument("--floor", type=float, default=220.0, help="never plan to go below this account balance")
    parser.add_argument("--session", default="dense-scan")
    parser.add_argument("--gpu", default="A100", help="comma list tried in order, e.g. A100,H100")
    parser.add_argument("--allocation-attempts", type=int, default=12)
    parser.add_argument("--allocation-wait", type=float, default=45.0)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--chunk-games", type=int, default=500)
    parser.add_argument("--cell-seconds", type=int, default=480, help="wall budget of one remote cell")
    parser.add_argument("--max-reallocations", type=int, default=3)
    parser.add_argument("--stage", choices=["plan", "run"], default="run")
    parser.add_argument("--model", choices=["human", "main"], default="human",
                        help="main = strong KataGo net (one pseudo-profile 'main'); uses dense_scan_remote_v2.py")
    args = parser.parse_args()
    global REMOTE_SCRIPT
    if args.model == "main":
        REMOTE_SCRIPT = HERE / "dense_scan_remote_v2.py"
        args.profiles = "main"

    jobs = [(item.split("=", 1)[0], Path(item.split("=", 1)[1]).resolve()) for item in args.job]
    references = {item.split("=", 1)[0]: Path(item.split("=", 1)[1]).resolve() for item in args.reference}
    profiles = [name for name in args.profiles.split(",") if name]
    plan = []
    for name, path in jobs:
        if path.stat().st_size >= 16 * 1024 * 1024:
            raise RuntimeError(f"{path} exceeds one Colab CLI upload (16 MB); split the job")
        games, turns = count_turns(path)
        job_dir = args.out / name
        job_dir.mkdir(parents=True, exist_ok=True)
        expected = math.ceil(games / args.chunk_games)
        done = len(local_parts(job_dir))
        plan.append({"name": name, "path": str(path), "games": games, "turns": turns, "parts": expected, "parts_done": done,
                     "evaluations_left": int(turns * len(profiles) * (1 - done / expected))})
    left = sum(item["evaluations_left"] for item in plan)
    print(json.dumps({"jobs": plan, "profiles": profiles, "evaluations_left": left,
                      "estimate_hours": round(left / ASSUMED_RATE / 3600 + 0.08, 2),
                      "estimate_cu": round((left / ASSUMED_RATE / 3600 + 0.08) * ASSUMED_CU_PER_HOUR, 1), "max_cu": args.max_cu}, indent=2), flush=True)
    if args.stage == "plan" or left == 0:
        return

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = args.out / f"remote-{args.session}-{stamp}.log"
    record = {"started_at": datetime.now(timezone.utc).isoformat(), "plan": plan, "profiles": profiles, "max_cu": args.max_cu,
              "session": args.session}
    before = usage()
    record["usage_before"] = before
    guard = before["balance"] - args.max_cu
    if guard < args.floor:
        raise RuntimeError(f"balance {before['balance']:.2f} - max-cu {args.max_cu} would go below the floor {args.floor}")
    watcher = subprocess.Popen([sys.executable, str(WATCH_SCRIPT), "--session", args.session, "--guard", f"{guard:.2f}",
                                "--max-wall-seconds", str(int(args.max_cu / 6.0 * 3600) + 1800),
                                "--log", str(args.out / f"watch-{args.session}-{stamp}.jsonl")],
                               start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    record["watchdog_pid"] = watcher.pid
    uploaded: set[str] = set()
    reallocations = 0

    def ensure_session() -> None:
        nonlocal reallocations
        if session_alive(args.session):
            return
        if uploaded:
            reallocations += 1
            if reallocations > args.max_reallocations:
                raise RuntimeError("Session lost too many times")
            print(f"session {args.session} is gone; allocating again ({reallocations}/{args.max_reallocations})", flush=True)
        uploaded.clear()
        if usage()["balance"] <= guard:
            raise RuntimeError("Balance guard reached; not allocating")
        gpu = allocate(args.session, args.gpu, args.allocation_attempts, args.allocation_wait)
        record.setdefault("allocations", []).append({"gpu": gpu, "at": datetime.now(timezone.utc).isoformat()})
        print(f"allocated {gpu} as {args.session}", flush=True)

    try:
        print(f"balance {before['balance']:.2f} CU (other active assignments: {before['active']}); guard at {guard:.2f}", flush=True)
        for item in plan:
            name, local_games = item["name"], Path(item["path"])
            job_dir = args.out / name
            remote_games, remote_out = f"/content/dense-{name}.jsonl.gz", f"/content/dense-out-{name}"
            if len(local_parts(job_dir)) == item["parts"]:
                print(f"[{name}] already complete locally", flush=True)
                continue
            smoke_done = (job_dir / "smoke.json").exists()
            for cell in range(10_000):
                have = local_parts(job_dir)
                if len(have) == item["parts"]:
                    break
                ensure_session()
                if name not in uploaded:
                    colab("upload", "-s", args.session, str(local_games), remote_games, timeout=900)
                    uploaded.add(name)
                # Every cell states every switch: values set with --env stay in the remote kernel between cells.
                env = {"DENSE_GAMES": remote_games, "DENSE_PROFILES": ",".join(profiles), "DENSE_BENCH": "off",
                       "DENSE_THREADS": args.threads, "DENSE_BATCH": args.batch, "DENSE_CHUNK_GAMES": args.chunk_games,
                       "DENSE_LIMIT_GAMES": "0", "DENSE_MAX_SECONDS": args.cell_seconds, "DENSE_OUT": remote_out,
                       "DENSE_SKIP_PARTS": ",".join(sorted(have)) or "none", "DENSE_MODEL": args.model}
                if not smoke_done:
                    smoke_remote = f"/content/dense-smoke-{name}"
                    outcome = remote_exec(args.session, {**env, "DENSE_OUT": smoke_remote, "DENSE_LIMIT_GAMES": "12",
                                                         "DENSE_SKIP_PARTS": "none"}, log_path, 600, 150, 900)
                    if outcome != "ok" or not download(args.session, f"{smoke_remote}/part_0000.npz", job_dir / "smoke_part_0000.npz"):
                        if not session_alive(args.session):
                            continue
                        raise RuntimeError(f"Smoke cell failed ({outcome}); see {log_path}")
                    smoke = verify_smoke(job_dir / "smoke_part_0000.npz", local_games, references.get(name))
                    (job_dir / "smoke.json").write_text(json.dumps(smoke, indent=2) + "\n")
                    print(f"smoke check [{name}]: {smoke}", flush=True)
                    smoke_done = True
                    continue
                outcome = remote_exec(args.session, env, log_path, args.cell_seconds + 420, 150, args.cell_seconds + 900,
                                      tick=lambda: sync_parts(args.session, remote_out, job_dir))
                try:
                    sync_parts(args.session, remote_out, job_dir)
                except Exception as exc:  # noqa: BLE001
                    print(f"   sync failed: {exc!r}", flush=True)
                state = usage()
                print(f"[{name}] cell {cell + 1} {outcome}: {len(local_parts(job_dir))}/{item['parts']} parts on local disk; "
                      f"account spent {before['balance'] - state['balance']:.2f} CU", flush=True)
                if state["balance"] <= guard:
                    raise RuntimeError("Balance guard reached")
            if len(local_parts(job_dir)) != item["parts"]:
                raise RuntimeError(f"[{name}] incomplete")
            record.setdefault("jobs_done", []).append(name)
            print(f"[{name}] complete: {item['parts']} parts in {job_dir}", flush=True)
    finally:
        stopped = colab("stop", "-s", args.session, timeout=300, check=False)
        record["stop_output"] = (stopped.stdout + stopped.stderr).strip()[-200:]
        print("session stop:", record["stop_output"], flush=True)
        try:
            after = usage()
            record["usage_after"] = after
            record["account_cu_spent"] = round(before["balance"] - after["balance"], 3)
            print(f"balance {after['balance']:.2f} CU; account spent {record['account_cu_spent']:.2f}; active assignments {after['active']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            record["usage_after_error"] = repr(exc)
        if not session_alive(args.session) and watcher.poll() is None:
            watcher.terminate()
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        (args.out / f"run-{args.session}-{stamp}.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
