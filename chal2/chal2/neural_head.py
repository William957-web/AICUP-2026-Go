#!/usr/bin/env python3
"""Fit pool-specific player classifiers on frozen, action-aware SE features.

Feature shards contain row_ids[N], labels[N], phase_mean[N,4,512], and
move_std[N,512]. We standardize using support games only and compare two ridge
penalties with small MLPs trained by game CE and game+multi-game-set CE.
Validation question rows follow the shared style-baseline split exactly.
No official query labels or features enter fitting/model selection.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FEATURE_SPEC = "phase_mean_flat2048+phase_mean_average512+move_std512"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def load_metadata(data_dir: Path, pool: str) -> tuple[dict, dict, list[dict]]:
    manifest = json.loads((data_dir / "manifest.json").read_text())
    classes = json.loads((data_dir / pool / "classes.json").read_text())
    if len(classes) != 400 or sorted(classes.values()) != list(range(400)):
        raise ValueError("Expected an exact 400-class candidate vocabulary")
    rows = {}
    for role in ("train", "validation"):
        description = manifest["pools"][pool]["records"][role]
        path = data_dir / pool / description["file"]
        if digest(path) != description["sha256"]:
            raise ValueError(f"Input metadata SHA differs: {path}")
        count = 0
        with gzip.open(path, "rt") as handle:
            for line in handle:
                record = json.loads(line)
                row_id = int(record["row_id"])
                if record["pool"] != pool or record["role"] != role or row_id in rows:
                    raise ValueError("Metadata pool/role/row uniqueness mismatch")
                if classes[record["player_id"]] != int(record["label"]):
                    raise ValueError("Metadata label does not match candidate vocabulary")
                rows[row_id] = {"role": role, "label": int(record["label"]),
                                "game_id": record["game_id"]}
                count += 1
        if count != description["games"]:
            raise ValueError("Metadata row count differs from preparation manifest")
    questions_path = data_dir / pool / "validation_all_sizes.csv"
    with questions_path.open(newline="") as handle:
        questions = list(csv.DictReader(handle))
    if len(questions) != 1600:
        raise ValueError("Expected 400 players x four query sizes")
    for index, question in enumerate(questions):
        question["label"] = int(question["label"])
        question["num_games"] = int(question["num_games"])
        question["row_ids"] = list(map(int, json.loads(question["row_ids"])))
        label, size = index // 4, (5, 10, 15, 20)[index % 4]
        if question["label"] != label or question["num_games"] != size or len(question["row_ids"]) != size:
            raise ValueError("Validation question order differs from shared style order")
        if len(set(question["row_ids"])) != size:
            raise ValueError("Repeated games in one validation question")
        if any(rows[rid]["role"] != "validation" or rows[rid]["label"] != label
               for rid in question["row_ids"]):
            raise ValueError("Validation query includes another player or a train game")
    return classes, rows, questions


def feature_matrix(phase_mean: np.ndarray, move_std: np.ndarray) -> np.ndarray:
    if phase_mean.ndim != 3 or phase_mean.shape[1:] != (4, 512):
        raise ValueError("Expected phase_mean[N,4,512]")
    if move_std.shape != (len(phase_mean), 512):
        raise ValueError("Expected move_std[N,512]")
    phase = phase_mean.astype(np.float32)
    result = np.concatenate((phase.reshape(len(phase), -1), phase.mean(1),
                             move_std.astype(np.float32)), axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Feature matrix contains nonfinite values")
    return result


def load_features(feature_dir: Path, metadata: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    paths = sorted(feature_dir.rglob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"No NPZ feature shards under {feature_dir}")
    wanted = set(metadata)
    values, row_ids, labels = [], [], []
    seen: set[int] = set()
    sources = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            required = {"row_ids", "labels", "phase_mean", "move_std"}
            if not required.issubset(shard.files):
                raise ValueError(f"Missing feature keys in {path}: {required - set(shard.files)}")
            ids = shard["row_ids"].astype(np.int64)
            y = shard["labels"].astype(np.int64)
            if ids.ndim != 1 or y.shape != ids.shape:
                raise ValueError("Feature row/label shape mismatch")
            keep = np.asarray([int(row_id) in wanted for row_id in ids])
            if not keep.any():
                continue
            selected_ids, selected_labels = ids[keep], y[keep]
            if len(set(map(int, selected_ids))) != len(selected_ids) or seen.intersection(map(int, selected_ids)):
                raise ValueError("Duplicated candidate feature row across shards")
            if any(metadata[int(row_id)]["label"] != int(label) for row_id, label in zip(selected_ids, selected_labels)):
                raise ValueError("Extracted labels differ from source candidate labels")
            values.append(feature_matrix(shard["phase_mean"][keep], shard["move_std"][keep]))
            row_ids.append(selected_ids)
            labels.append(selected_labels)
            seen.update(map(int, selected_ids))
            sources.append({"path": str(path), "sha256": digest(path), "used_rows": int(keep.sum())})
    if seen != wanted:
        missing = sorted(wanted - seen)
        raise ValueError(f"Missing {len(missing)} candidate feature rows, examples {missing[:8]}")
    ids = np.concatenate(row_ids)
    order = np.argsort(ids)
    return np.concatenate(values)[order], ids[order], np.concatenate(labels)[order], {"shards": sources}


def aggregate_questions(game_logits: np.ndarray, row_ids: np.ndarray, questions: list[dict]) -> np.ndarray:
    lookup = {int(row_id): index for index, row_id in enumerate(row_ids)}
    if len(lookup) != len(row_ids) or len(game_logits) != len(row_ids):
        raise ValueError("Game-score row mapping mismatch")
    scores = []
    for question in questions:
        indices = [lookup[row_id] for row_id in question["row_ids"]]
        scores.append(game_logits[indices].sum(0, dtype=np.float64))
    result = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite question scores")
    return result


def metrics(scores: np.ndarray, truth: np.ndarray, sizes: np.ndarray | None = None) -> dict:
    if scores.ndim != 2 or len(scores) != len(truth):
        raise ValueError("Metric input shape mismatch")
    order = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    hit = order == truth[:, None]
    weights = np.exp(-np.arange(order.shape[1], dtype=np.float64))
    result = {"questions": len(scores), "official_score": float((hit * weights).sum(1).mean()),
              "top1_accuracy": float(hit[:, 0].mean()), "top5_accuracy": float(hit.any(1).mean())}
    if sizes is not None:
        result["by_size"] = {str(size): metrics(scores[sizes == size], truth[sizes == size])
                             for size in (5, 10, 15, 20) if np.any(sizes == size)}
    return result


class PlayerMLP(nn.Module):
    def __init__(self, dimension: int = 3072, hidden: int = 512, classes: int = 400, dropout: float = 0.2):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dimension, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                    nn.Dropout(dropout), nn.Linear(hidden, classes))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.layers(values)


def batch_predict(model, values: torch.Tensor, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            outputs.append(model(values[start:start + batch_size]).float().cpu().numpy())
    return np.concatenate(outputs)


def set_ce_loss(model, features: torch.Tensor, by_player: torch.Tensor, sets: int,
                generator: torch.Generator) -> torch.Tensor:
    device = features.device
    class_ids = torch.randint(len(by_player), (sets,), generator=generator, device=device)
    sizes = 5 * (1 + torch.randint(4, (sets,), generator=generator, device=device))
    order = torch.rand((sets, by_player.shape[1]), generator=generator, device=device).argsort(1)[:, :20]
    chosen = by_player[class_ids[:, None], order]
    valid = torch.arange(20, device=device)[None] < sizes[:, None]
    owners = torch.arange(sets, device=device)[:, None].expand(-1, 20)[valid]
    logits = model(features[chosen[valid]])
    sums = torch.zeros((sets, len(by_player)), dtype=logits.dtype, device=device)
    sums.index_add_(0, owners, logits)
    return F.cross_entropy(sums / sizes[:, None], class_ids)


def train_mlp(train_x: torch.Tensor, train_y: torch.Tensor, dev_x: torch.Tensor,
              dev_ids: np.ndarray, questions: list[dict], args, set_weight: float) -> tuple[dict, np.ndarray, dict, list[dict]]:
    torch.manual_seed(args.seed)
    if train_x.device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator(device=train_x.device).manual_seed(args.seed + 101)
    model = PlayerMLP(hidden=args.hidden, dropout=args.dropout).to(train_x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.learning_rate * 0.05)
    player_rows = [torch.where(train_y == label)[0] for label in range(400)]
    if len({len(rows) for rows in player_rows}) != 1 or len(player_rows[0]) < 20:
        raise ValueError("Expected balanced support players with >=20 games each")
    by_player = torch.stack(player_rows)
    truth = np.asarray([row["label"] for row in questions])
    sizes = np.asarray([row["num_games"] for row in questions])
    best = None
    best_scores = None
    best_state = None
    history = []
    started = time.monotonic()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_x), device=train_x.device, generator=generator)
        losses = []
        for start in range(0, len(order), args.batch_size):
            selection = order[start:start + args.batch_size]
            loss = F.cross_entropy(model(train_x[selection]), train_y[selection])
            if set_weight:
                loss = loss + set_weight * set_ce_loss(model, train_x, by_player, args.sets_per_step, generator)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        game_scores = batch_predict(model, dev_x)
        scores = aggregate_questions(game_scores, dev_ids, questions)
        result = metrics(scores, truth, sizes)
        log = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "dev_official_score": result["official_score"], "dev_top1": result["top1_accuracy"],
               "elapsed_seconds": round(time.monotonic() - started, 3)}
        history.append(log)
        print(json.dumps({"method": f"mlp_setweight_{set_weight:g}", **log}), flush=True)
        if best is None or (result["official_score"], result["top1_accuracy"]) > (best["official_score"], best["top1_accuracy"]):
            best = {**result, "epoch": epoch}
            best_scores = scores
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    assert best is not None and best_scores is not None and best_state is not None
    checkpoint = {"kind": "mlp", "state_dict": best_state, "hidden": args.hidden,
                  "dropout": args.dropout, "epoch": best["epoch"], "set_weight": set_weight}
    return checkpoint, best_scores, best, history


def fit_pool(args, pool: str) -> dict:
    destination = args.output / pool
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    classes, metadata, questions = load_metadata(args.data_dir, pool)
    values, ids, labels, sources = load_features(args.features / pool, metadata)
    train = np.asarray([metadata[int(row_id)]["role"] == "train" for row_id in ids])
    dev = ~train
    if train.sum() != 32000 or dev.sum() != 8000:
        raise ValueError(f"Expected 32000 support +8000 validation games, got {train.sum()}+{dev.sum()}")
    mean = values[train].mean(0, dtype=np.float64).astype(np.float32)
    std = values[train].std(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-4)
    values -= mean
    values /= std
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    train_x = torch.from_numpy(values[train]).to(device)
    train_y = torch.from_numpy(labels[train]).to(device)
    dev_x = torch.from_numpy(values[dev]).to(device)
    dev_ids = ids[dev]
    del values
    truth = np.asarray([row["label"] for row in questions])
    sizes = np.asarray([row["num_games"] for row in questions])
    common = {"pool": pool, "classes": classes, "mean": mean, "std": std,
              "feature_spec": FEATURE_SPEC, "data_manifest_sha256": digest(args.data_dir / "manifest.json"),
              "validation_questions_sha256": digest(args.data_dir / pool / "validation_all_sizes.csv")}
    summary = {"pool": pool, "train_games": len(train_x), "validation_games": len(dev_x),
               "validation_questions": len(questions), "feature_dimension": train_x.shape[1],
               "device": str(device), "methods": {}, "feature_sources": sources,
               "validation_caveat": "Four nested query sizes per candidate; model selection uses these labeled holdout games, not official queries."}
    winner = None
    winner_scores = None
    winner_checkpoint = None

    def keep(name: str, checkpoint: dict, scores: np.ndarray, result: dict, history=None):
        nonlocal winner, winner_scores, winner_checkpoint
        np.save(destination / f"dev_scores_{name}.npy", scores)
        result = {**result, "scores_file": f"dev_scores_{name}.npy"}
        if history is not None:
            result["history"] = history
        summary["methods"][name] = result
        if winner is None or (result["official_score"], result["top1_accuracy"]) > (
                summary["methods"][winner]["official_score"], summary["methods"][winner]["top1_accuracy"]):
            winner, winner_scores = name, scores
            winner_checkpoint = {**common, **checkpoint, "method": name, "metrics": result}
            torch.save(winner_checkpoint, destination / "best.pt")
            np.save(destination / "dev_scores.npy", scores)
        summary["best_method"] = winner
        atomic_json(destination / "results.json", summary)

    if "ridge" in args.models:
        one_hot = F.one_hot(train_y, 400).float()
        intercept = one_hot.mean(0)
        gram = train_x.T @ train_x
        targets = train_x.T @ (one_hot - intercept)
        identity = torch.eye(gram.shape[0], device=device)
        for factor in args.ridge_factors:
            penalty = factor * len(train_x)
            weights = torch.linalg.solve(gram + penalty * identity, targets)
            with torch.no_grad():
                game_scores = (dev_x @ weights + intercept).cpu().numpy()
            scores = aggregate_questions(game_scores, dev_ids, questions)
            name = f"ridge_{factor:g}".replace(".", "p")
            result = metrics(scores, truth, sizes)
            keep(name, {"kind": "ridge", "weights": weights.cpu(), "intercept": intercept.cpu(),
                        "ridge_factor": factor, "ridge_penalty": penalty}, scores, result)
            print(json.dumps({"pool": pool, "method": name, **result}), flush=True)
        del gram, targets, identity, one_hot, weights
    if "mlp" in args.models:
        for weight in args.set_weights:
            checkpoint, scores, result, history = train_mlp(train_x, train_y, dev_x, dev_ids, questions, args, weight)
            name = f"mlp_set{weight:g}".replace(".", "p")
            keep(name, checkpoint, scores, result, history)
    if winner is None:
        raise ValueError("No model was fit")
    summary["best_method"] = winner
    summary["best_metrics"] = {key: value for key, value in summary["methods"][winner].items() if key != "history"}
    summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
    summary["status"] = "complete"
    atomic_json(destination / "results.json", summary)
    np.save(destination / "dev_truth.npy", truth)
    np.save(destination / "dev_sizes.npy", sizes)
    (destination / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
    return summary


def self_test() -> None:
    # Deliberately scrambled game IDs verify explicit joins rather than row order.
    ids = np.asarray([30, 10, 20])
    game_logits = np.asarray([[4, 0, 0], [0, 3, 0], [0, 0, 2]], np.float32)
    questions = [{"row_ids": [10, 20]}, {"row_ids": [30]}]
    scores = aggregate_questions(game_logits, ids, questions)
    assert np.array_equal(scores, [[0, 3, 2], [4, 0, 0]])
    assert metrics(scores, np.asarray([1, 0]))["official_score"] == 1
    expected = (1 + math.exp(-1)) / 2
    assert abs(metrics(scores, np.asarray([2, 0]))["official_score"] - expected) < 1e-12
    phase = np.arange(2 * 4 * 512, dtype=np.float32).reshape(2, 4, 512)
    combined = feature_matrix(phase, np.zeros((2, 512), np.float32))
    assert combined.shape == (2, 3072)
    assert np.array_equal(combined[:, 2048:2560], phase.mean(1))
    # Confirm multi-game supervision actually sends finite gradients into a head.
    model = PlayerMLP(8, 12, 4, 0)
    x = torch.randn(4 * 20, 8)
    by_player = torch.arange(80).reshape(4, 20)
    loss = set_ce_loss(model, x, by_player, 8, torch.Generator().manual_seed(17))
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    print(json.dumps({"status": "PASS", "checks": ["question ID mapping", "official top5 reward", "feature schema", "multi-game loss gradients"]}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pool", choices=("public", "private", "both"), default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--models", nargs="+", choices=("ridge", "mlp"), default=["ridge", "mlp"])
    parser.add_argument("--ridge-factors", nargs="+", type=float, default=[0.01, 0.1])
    parser.add_argument("--set-weights", nargs="+", type=float, default=[0.0, 1.0])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--sets-per-step", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    if args.self_test:
        self_test()
        return
    if args.features is None or args.data_dir is None or args.output is None:
        parser.error("--features, --data-dir and --output are required")
    if args.epochs < 1 or args.batch_size < 1 or args.sets_per_step < 1 or any(x <= 0 for x in args.ridge_factors):
        parser.error("Epochs, batch sizes and ridge penalties must be positive")
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = {pool: fit_pool(args, pool) for pool in (("public", "private") if args.pool == "both" else (args.pool,))}
    atomic_json(args.output / "summary.json", {"status": "complete", "pools": summaries})


if __name__ == "__main__":
    main()
