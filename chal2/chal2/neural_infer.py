#!/usr/bin/env python3
"""Refit selected identity heads on all candidate games and infer queries.

Each pool is isolated. Selection comes exclusively from the completed labeled
candidate-game holdout experiment. Final fitting recomputes the scaler on all
100 reference games/player, keeps the selected model hyperparameters fixed,
and never evaluates a query label. MLP refits stop at the selected epoch while
retaining the original 25-epoch cosine schedule, not a shortened schedule.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from neural_data import read_records
from neural_head import (FEATURE_SPEC, PlayerMLP, aggregate_questions, atomic_json,
                         batch_predict, digest, load_features, load_metadata, set_ce_loss)


# These are the actual defaults used in the completed, selected 25-epoch head
# run. Older best.pt files contain architecture/set weight/epoch, but did not
# serialize this optimizer configuration; record the explicit fallback below.
ORIGINAL_TRAINING_CONFIG = {
    "schedule_epochs": 25,
    "learning_rate": 1e-3,
    "batch_size": 512,
    "sets_per_step": 32,
    "weight_decay": 0.01,
    "seed": 20261104,
    "minimum_lr_fraction": 0.05,
}


def official_metadata(data_dir: Path, pool: str, candidate_rows: dict) -> tuple[dict, list[dict]]:
    manifest = json.loads((data_dir / "manifest.json").read_text())
    description = manifest["pools"][pool]["records"]["query"]
    path = data_dir / pool / description["file"]
    if digest(path) != description["sha256"]:
        raise ValueError("Official query source SHA differs from preparation manifest")
    metadata = dict(candidate_rows)
    query_records = {}
    for record in read_records(path):
        row_id = int(record["row_id"])
        if (record["pool"] != pool or record["role"] != "query" or record["label"] != -1
                or record["player_id"] is not None or row_id in metadata):
            raise ValueError("Query has a label, wrong pool/role or duplicate row ID")
        metadata[row_id] = {"role": "query", "label": -1, "game_id": record["game_id"]}
        query_records[row_id] = record["question_id"]
    with (data_dir / pool / "official_questions.csv").open(newline="") as handle:
        questions = list(csv.DictReader(handle))
    used = set()
    for question in questions:
        question["num_games"] = int(question["num_games"])
        question["row_ids"] = list(map(int, json.loads(question["row_ids"])))
        ids = question["row_ids"]
        if (question["pool"] != pool or question["num_games"] not in (5, 10, 15, 20)
                or len(ids) != question["num_games"] or len(set(ids)) != len(ids) or used.intersection(ids)):
            raise ValueError("Malformed official question grouping")
        if any(query_records.get(row_id) != question["question_id"] for row_id in ids):
            raise ValueError("Question row references another question or a candidate game")
        used.update(ids)
    if len(questions) != 400 or len(query_records) != 5000 or used != set(query_records):
        raise ValueError("Expected exact coverage of 400 queries /5000 query games")
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Repeated official question ID")
    return metadata, questions


def selected_config(checkpoint: dict) -> tuple[dict, str]:
    if "training_config" in checkpoint:
        configuration = {**ORIGINAL_TRAINING_CONFIG, **checkpoint["training_config"]}
        source = "selected_checkpoint"
    else:
        configuration = dict(ORIGINAL_TRAINING_CONFIG)
        source = "explicit_original_head_run_defaults_confirmed_by_operator"
    if int(configuration["schedule_epochs"]) != 25:
        raise ValueError("This refit is pinned to the actual 25-epoch selection schedule")
    return configuration, source


def refit_mlp(train_x: torch.Tensor, train_y: torch.Tensor, checkpoint: dict,
              configuration: dict) -> tuple[PlayerMLP, list[dict]]:
    epochs = int(checkpoint["epoch"])
    if not 1 <= epochs <= int(configuration["schedule_epochs"]):
        raise ValueError("Selected epoch lies outside the original training schedule")
    seed = int(configuration["seed"])
    torch.manual_seed(seed)
    if train_x.device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device=train_x.device).manual_seed(seed + 101)
    model = PlayerMLP(hidden=int(checkpoint["hidden"]), dropout=float(checkpoint["dropout"])).to(train_x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(configuration["learning_rate"]),
                                  weight_decay=float(configuration["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(configuration["schedule_epochs"]),
        eta_min=float(configuration["learning_rate"]) * float(configuration["minimum_lr_fraction"]))
    player_rows = [torch.where(train_y == label)[0] for label in range(400)]
    if any(len(rows) != 100 for rows in player_rows):
        raise ValueError("Full refit requires exactly 100 reference games per candidate")
    by_player = torch.stack(player_rows)
    set_weight = float(checkpoint["set_weight"])
    batch_size = int(configuration["batch_size"])
    history = []
    started = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        learning_rate = float(optimizer.param_groups[0]["lr"])
        order = torch.randperm(len(train_x), device=train_x.device, generator=generator)
        losses = []
        for start in range(0, len(order), batch_size):
            selection = order[start:start + batch_size]
            loss = F.cross_entropy(model(train_x[selection]), train_y[selection])
            if set_weight:
                loss = loss + set_weight * set_ce_loss(
                    model, train_x, by_player, int(configuration["sets_per_step"]), generator)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        progress = {"epoch": epoch, "learning_rate": learning_rate,
                    "train_loss": float(np.mean(losses)),
                    "elapsed_seconds": round(time.monotonic() - started, 3)}
        history.append(progress)
        print(json.dumps({"stage": "full_candidate_refit", **progress}), flush=True)
    return model, history


def infer_pool(args, pool: str) -> dict:
    started = time.monotonic()
    destination = args.output / pool
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite completed/partial outputs: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    selection_dir = args.selection / pool
    selection_results = json.loads((selection_dir / "results.json").read_text())
    if selection_results.get("status") != "complete":
        raise ValueError("The model-selection run is not complete")
    selected_path = selection_dir / "best.pt"
    # These are our own locally generated training artifacts, not untrusted
    # downloaded Python pickles. NumPy scaler fields require weights_only=False.
    checkpoint = torch.load(selected_path, map_location="cpu", weights_only=False)
    if checkpoint["method"] != selection_results["best_method"] or checkpoint["pool"] != pool:
        raise ValueError("Selected checkpoint disagrees with completed selection results")
    if checkpoint["feature_spec"] != FEATURE_SPEC:
        raise ValueError("Selected head uses a different feature layout")
    if checkpoint["data_manifest_sha256"] != digest(args.data_dir / "manifest.json"):
        raise ValueError("Final data manifest differs from model-selection data")
    selected_scores_path = selection_dir / "dev_scores.npy"
    selected_scores = np.load(selected_scores_path, allow_pickle=False)
    if selected_scores.shape != (1600, 400) or not np.isfinite(selected_scores).all():
        raise ValueError("Selected labeled-validation score artifact is malformed")
    classes, candidate_metadata, _dev_questions = load_metadata(args.data_dir, pool)
    if checkpoint["classes"] != classes:
        raise ValueError("Selected model's player vocabulary differs")
    metadata, questions = official_metadata(args.data_dir, pool, candidate_metadata)
    features, ids, labels, sources = load_features(args.features / pool, metadata)
    candidates = np.asarray([metadata[int(row_id)]["role"] != "query" for row_id in ids])
    query = ~candidates
    if candidates.sum() != 40000 or query.sum() != 5000:
        raise ValueError("Expected 40000 references and 5000 official query games")
    if not np.array_equal(np.bincount(labels[candidates], minlength=400), np.full(400, 100)):
        raise ValueError("Reference player counts are not exactly 100 each")
    if np.any(labels[query] != -1):
        raise ValueError("Official query labels must be absent")
    mean = features[candidates].mean(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(features[candidates].std(0, dtype=np.float64).astype(np.float32), 1e-4)
    features -= mean
    features /= std
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    train_x = torch.from_numpy(features[candidates]).to(device)
    train_y = torch.from_numpy(labels[candidates]).to(device)
    query_x = torch.from_numpy(features[query]).to(device)
    query_ids = ids[query]
    del features
    history = []
    configuration, configuration_source = selected_config(checkpoint)
    if checkpoint["kind"] == "ridge":
        factor = float(checkpoint["ridge_factor"])
        if not factor > 0:
            raise ValueError("Selected ridge factor must be positive")
        targets = F.one_hot(train_y, 400).float()
        intercept = targets.mean(0)
        gram = train_x.T @ train_x
        rhs = train_x.T @ (targets - intercept)
        penalty = factor * len(train_x)
        weights = torch.linalg.solve(gram + penalty * torch.eye(gram.shape[0], device=device), rhs)
        with torch.no_grad():
            game_scores = (query_x @ weights + intercept).cpu().numpy()
        final = {"kind": "ridge", "weights": weights.cpu(), "intercept": intercept.cpu(),
                 "ridge_factor": factor, "ridge_penalty": penalty}
    elif checkpoint["kind"] == "mlp":
        model, history = refit_mlp(train_x, train_y, checkpoint, configuration)
        game_scores = batch_predict(model, query_x)
        final = {"kind": "mlp", "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
                 "hidden": checkpoint["hidden"], "dropout": checkpoint["dropout"],
                 "epoch": checkpoint["epoch"], "set_weight": checkpoint["set_weight"],
                 "training_config": configuration}
    else:
        raise ValueError(f"Unsupported selected head {checkpoint['kind']}")
    scores = aggregate_questions(game_scores, query_ids, questions)
    if scores.shape != (400, 400):
        raise AssertionError("Official score matrix has the wrong dimensions")
    final.update({"pool": pool, "classes": classes, "mean": mean, "std": std,
                  "feature_spec": FEATURE_SPEC, "selected_method": checkpoint["method"],
                  "reference_games_per_player": 100, "official_query_labels_used": False,
                  "selected_checkpoint_sha256": digest(selected_path)})
    torch.save(final, destination / "final.pt")
    np.save(destination / "official_scores.npy", scores.astype(np.float32))
    np.save(destination / "official_game_scores.npy", game_scores.astype(np.float32))
    np.save(destination / "official_game_row_ids.npy", query_ids)
    players = [name for name, _ in sorted(classes.items(), key=lambda item: item[1])]
    (destination / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
    (destination / "players.json").write_text(json.dumps(players, indent=2) + "\n")
    (destination / "official_questions.json").write_text(json.dumps(questions, indent=2) + "\n")
    manifest = {
        "status": "complete", "pool": pool, "selected_method": checkpoint["method"],
        "selected_kind": checkpoint["kind"], "reference_games_per_player": 100,
        "reference_games": 40000, "official_query_games": 5000, "official_questions": 400,
        "official_query_labels_used": False, "official_queries_used_for_selection": False,
        "scaler_fit_data": "all_100_candidate_reference_games_per_player_only",
        "selected_checkpoint_sha256": digest(selected_path),
        "selected_dev_scores_sha256": digest(selected_scores_path),
        "selected_validation_questions_sha256": checkpoint["validation_questions_sha256"],
        "data_manifest_sha256": digest(args.data_dir / "manifest.json"),
        "training_config": configuration if checkpoint["kind"] == "mlp" else None,
        "training_config_source": configuration_source if checkpoint["kind"] == "mlp" else None,
        "selected_epoch": checkpoint.get("epoch"), "ridge_factor": checkpoint.get("ridge_factor"),
        "feature_spec": FEATURE_SPEC, "feature_sources": sources, "history": history,
        "official_scores_sha256": digest(destination / "official_scores.npy"),
        "final_checkpoint_sha256": digest(destination / "final.pt"),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    atomic_json(destination / "official_manifest.json", manifest)
    print(json.dumps({"pool": pool, "status": "complete", "selected_method": checkpoint["method"],
                      "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)
    return manifest


def self_test() -> None:
    # Taking the first three updates from a 25-epoch scheduler must agree with
    # stopping a 25-epoch run at epoch three; replacing T_max with three fails.
    def learning_rates(total, take):
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.AdamW([parameter], lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total, eta_min=5e-5)
        values = []
        for _ in range(take):
            values.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        return values
    assert learning_rates(25, 3) == learning_rates(25, 25)[:3]
    assert learning_rates(25, 3) != learning_rates(3, 3)
    scores = aggregate_questions(np.asarray([[2., 0.], [0., 3.], [1., 1.]]),
                                np.asarray([9, 4, 7]), [{"row_ids": [4, 7]}, {"row_ids": [9]}])
    assert np.array_equal(scores, [[1., 4.], [2., 0.]])
    configuration, source = selected_config({"kind": "mlp"})
    assert configuration["schedule_epochs"] == 25 and source.startswith("explicit_original")
    print(json.dumps({"status": "PASS", "checks": ["fixed full cosine schedule", "unlabeled query aggregation", "explicit selected-run defaults"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--pools", nargs="+", choices=("public", "private"), default=["public", "private"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    torch.set_float32_matmul_precision("high")
    if args.self_test:
        self_test()
    else:
        if any(value is None for value in (args.features, args.data_dir, args.selection, args.output)):
            parser.error("--features, --data-dir, --selection and --output are required")
        args.output.mkdir(parents=True, exist_ok=True)
        manifests = {pool: infer_pool(args, pool) for pool in args.pools}
        atomic_json(args.output / "official_manifest.json", {"status": "complete", "pools": manifests})
