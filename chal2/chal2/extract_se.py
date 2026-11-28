#!/usr/bin/env python3
"""Extract frozen, action-dependent SE-infinity style features in Colab.

Public/private inputs and outputs stay in separate directories. Four temporal
phase means preserve how a player's choices change through a game. No labels
enter the pretrained trunk, and extraction does not fit any shared statistics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from neural_data import SE_MODEL_SHA256, iter_positions, read_records, sha256


class Games(Dataset):
    def __init__(self, records, moves_per_game=16):
        self.records = records
        if moves_per_game not in (16, 48):
            raise ValueError("Supported sampled move counts are 16 and 48")
        self.moves_per_game = moves_per_game

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        positions = list(iter_positions(record))
        if len(positions) != self.moves_per_game or [p[2] for p in positions] != record["turns"]:
            raise ValueError("Replayed positions differ from the requested sampled turns")
        return (np.stack([p[0] for p in positions]),
                np.array([p[1] for p in positions], dtype=np.int64))


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def extract(args):
    started = time.monotonic()
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = True
    checkpoint_sha = sha256(args.checkpoint)
    if checkpoint_sha != SE_MODEL_SHA256:
        raise ValueError("Expected pinned, published SE-infinity checkpoint")
    manifest = json.loads((args.input / "manifest.json").read_text())
    moves_per_game = getattr(args, "moves_per_game", 16)
    if moves_per_game not in (16, 48) or manifest["moves_per_game"] != moves_per_game:
        raise ValueError("Input move count must match explicit 16/48 extraction setting")
    device = torch.device(args.device)
    model = torch.jit.load(str(args.checkpoint), map_location=device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    blocks = list(model.residual_blocks.children())
    if len(blocks) != 20:
        raise ValueError("Unexpected pretrained trunk")
    trunk_checked = False
    all_summaries = []
    for pool in args.pools:
        for role in args.roles:
            desc = manifest["pools"][pool]["records"][role]
            source = args.input / pool / desc["file"]
            if sha256(source) != desc["sha256"]:
                raise ValueError(f"Corrupt input {source}")
            records = list(read_records(source))
            if args.limit_games:
                records = records[:args.limit_games]
            destination = args.output / pool / role
            destination.mkdir(parents=True, exist_ok=True)
            for start in range(0, len(records), args.shard_games):
                chunk = records[start:start + args.shard_games]
                output = destination / f"part-{start // args.shard_games:04d}.npz"
                report = output.with_suffix(".json")
                ids = np.array([r["row_id"] for r in chunk], dtype=np.int64)
                if output.exists() and report.exists():
                    prior = json.loads(report.read_text())
                    with np.load(output) as saved:
                        valid = np.array_equal(saved["row_ids"], ids)
                    if (valid and prior["checkpoint_sha256"] == checkpoint_sha
                            and prior["input_sha256"] == desc["sha256"]
                            and prior["sha256"] == sha256(output)):
                        all_summaries.append(prior)
                        print(json.dumps({"status": "reused", "file": str(output)}), flush=True)
                        continue
                    raise ValueError(f"Existing shard differs from requested data: {output}")
                before = time.monotonic()
                loader = DataLoader(Games(chunk, moves_per_game), batch_size=args.batch_games,
                                    num_workers=args.workers, pin_memory=device.type == "cuda",
                                    shuffle=False)
                phase_means, stds = [], []
                for planes, actions in loader:
                    batch_games = len(planes)
                    inputs = planes.flatten(0, 1).to(device, dtype=torch.float32,
                                                        non_blocking=True)
                    actions = actions.flatten().to(device, non_blocking=True)
                    with torch.inference_mode():
                        # FP32 matches the original TorchScript architecture;
                        # stored output is float16, with overflow checked below.
                        trunk = torch.relu(model.bn(model.conv(inputs)))
                        for block in blocks:
                            trunk = block(trunk)
                        if not trunk_checked:
                            # Compare identical batch shapes: cuDNN can choose
                            # numerically different kernels for 2 vs 128 rows.
                            original = model(inputs)["score"]
                            manual = model.score(trunk)
                            if not torch.allclose(original, manual, atol=1e-4, rtol=1e-4):
                                raise AssertionError("Trunk differs from original checkpoint forward; "
                                                     f"max error={(original-manual).abs().max().item()}")
                            trunk_checked = True
                        global_vector = trunk.mean(dim=(2, 3))
                        local_vector = trunk.flatten(2).gather(
                            2, actions[:, None, None].expand(-1, 256, 1)).squeeze(2)
                        vectors = torch.cat((global_vector, local_vector), dim=1)
                        vectors = vectors.reshape(batch_games, moves_per_game, 512)
                        phase_means.append(vectors.reshape(batch_games, 4, moves_per_game // 4, 512)
                                           .mean(dim=2).cpu().numpy().astype(np.float16))
                        stds.append(vectors.std(dim=1, correction=0).cpu().numpy()
                                    .astype(np.float16))
                phases = np.concatenate(phase_means)
                std = np.concatenate(stds)
                if not np.isfinite(phases).all() or not np.isfinite(std).all():
                    raise ValueError("Feature overflow")
                temporary = output.with_suffix(".npz.partial")
                with temporary.open("wb") as handle:
                    np.savez_compressed(handle, row_ids=ids,
                                        labels=np.array([r["label"] for r in chunk], dtype=np.int16),
                                        phase_mean=phases, move_std=std)
                temporary.replace(output)
                summary = {"pool": pool, "role": role, "file": output.name,
                           "games": len(chunk), "positions": len(chunk) * moves_per_game,
                           "moves_per_game": moves_per_game,
                           "input_sha256": desc["sha256"],
                           "checkpoint_sha256": checkpoint_sha,
                           "sha256": sha256(output), "bytes": output.stat().st_size,
                           "seconds": round(time.monotonic() - before, 3),
                           "trunk_forward_verified": trunk_checked}
                atomic_json(report, summary)
                all_summaries.append(summary)
                print(json.dumps(summary), flush=True)
    summary = {"status": "partial" if args.limit_games else "complete", "shards": all_summaries,
               "elapsed_seconds": round(time.monotonic() - started, 3),
               "checkpoint_sha256": checkpoint_sha,
               "source_manifest_sha256": sha256(args.input / "manifest.json"),
               "moves_per_game": moves_per_game}
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "extraction.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-games", type=int, default=8)
    parser.add_argument("--shard-games", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--limit-games", type=int)
    parser.add_argument("--moves-per-game", type=int, choices=(16, 48), default=16)
    parser.add_argument("--pools", nargs="+", default=["public", "private"])
    parser.add_argument("--roles", nargs="+", default=["train", "validation", "query"])
    extract(parser.parse_args())
