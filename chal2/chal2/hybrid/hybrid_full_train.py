#!/usr/bin/env python3
"""KataGo-feature hybrid (teammate's HybridNet and recipe) trained on MORE teacher-feature data than his cap-32 subset.

His study (review/out/transformer-hybrid-20261117): 159,788 games x 3 epochs, +0.026 over the matched raw encoder, and
training longer on the same subset made it worse - the hybrid is data-limited.  This trainer takes several feature
splits (his `train` plus tranches extracted later with the same extractor) and any family-B starting checkpoint,
keeps the loss (classification + 0.5 masked move + leave-one-game-out episodic, lr 1e-4, move drop 0.15, mask 0.15,
8 games per player in a batch), and reports the unseen-player scores after every epoch (inner players select).

Run from the teammate's folder:  cd $W && python3 $K/code3/hybrid_full_train.py --data $W/data --initial X/best.pt \
    --features train=$W/features train2=$K/troot/features --dev-features $W/features --normalization $W/features/train_normalization.npz \
    --goseq $W/famb/goseq.c --output $K/hybrid/NAME --epochs 4
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, ".")
import player_v2_famb_train as fb  # noqa: E402
import player_v2_transformer_famb_hybrid as hy  # noqa: E402
from player_v2_seq_train import make_pools, official_score, pool_scores  # noqa: E402

SIZES = (1, 2, 3, 5)


class TeacherStore:
    """Rows of several [games, 16, 1155] memory maps addressed by one running index."""

    def __init__(self, maps):
        self.maps = maps; self.bounds = np.cumsum([0] + [len(m) for m in maps])

    def __getitem__(self, index):
        index = index.numpy() if isinstance(index, torch.Tensor) else np.asarray(index)
        out = np.empty((len(index), *self.maps[0].shape[1:]), np.float16)   # 16 slots (view A) or 32 (views A+B)
        part = np.searchsorted(self.bounds, index, side="right") - 1
        for i, m in enumerate(self.maps):
            mine = np.flatnonzero(part == i)
            if len(mine):
                local = index[mine] - self.bounds[i]; order = np.argsort(local)
                out[mine[order]] = m[local[order]]
        return torch.from_numpy(out)


def take(side, index):
    result = {k: v[index] for k, v in side.items() if k != "teacher_values"}
    result["teacher_values"] = side["teacher_values"][index.cpu()].to(index.device)
    return result


def aligned(raw, meta, total):
    loc, n, where = raw["loc"].numpy(), raw["n"].numpy(), meta["idx"].astype(np.int64)
    valid = (np.arange(where.shape[1])[None] < meta["n"][:, None]) & (where < n[:, None])
    expected = (meta["loc"] % 19) * 19 + 18 - meta["loc"] // 19
    actual = loc[np.arange(total)[:, None], where.clip(max=159)]
    assert np.array_equal(actual[valid], expected[valid]), "teacher positions do not match the move sequence"
    return int(valid.sum())


def main(a):
    os.umask(0o077); torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(a.memory_fraction, 0)
    a.output.mkdir(parents=True, exist_ok=False)
    log_file = (a.output / "log.jsonl").open("w")

    def log(record):
        record["minutes"] = round((time.monotonic() - started) / 60, 2)
        log_file.write(json.dumps(record) + "\n"); log_file.flush(); print(json.dumps(record), flush=True)
    started = time.monotonic()
    norm = np.load(a.normalization); hy.TEACHER_STATS = (norm["mean"], norm["sd"])
    source = torch.load(a.initial, map_location="cpu", weights_only=False)
    classes, width = source["model"]["out.weight"].shape
    lib = fb.load_library(a.goseq); fb.take = take
    # training rows = the feature splits, in the order given
    metas, maps = [], []
    for item in a.features:
        name, folder = item.split("=")
        metas.append(np.load(Path(folder) / f"{name}_meta.npz")); maps.append(np.load(Path(folder) / f"{name}_values.npy", mmap_mode="r"))
        assert len(metas[-1]["rows"]) == len(maps[-1])
    rows = np.concatenate([m["rows"] for m in metas]); assert len(np.unique(rows)) == len(rows), "a game appears in two feature splits"
    if a.limit:
        keep = np.sort(np.random.default_rng(0).choice(len(rows), a.limit, replace=False))
    else:
        keep = np.arange(len(rows))
    with np.load(a.data / "train.npz") as data:
        offsets, tokens = data["offsets"].astype(np.int64), data["tokens"]
        picked = rows[keep]
        compact = np.concatenate([tokens[offsets[i]:offsets[i + 1]] for i in picked])
        fields = {k: data[k][picked] for k in data.files if k not in ("tokens", "offsets") and data[k].shape[:1] == (len(offsets) - 1,)}
        np.savez(a.output / "train_compact.npz", tokens=compact, offsets=np.r_[0, (offsets[picked + 1] - offsets[picked]).cumsum()], **fields)
        del compact
    raw, raw_meta, n_train = fb.side_features(lib, a.output / "train_compact.npz", 160, torch.device("cpu"), chunk=10000)
    (a.output / "train_compact.npz").unlink()
    meta = {k: np.concatenate([m[k] for m in metas])[keep] for k in ("loc", "idx", "n")}
    covered = aligned(raw, meta, n_train)
    store = TeacherStore(maps)
    position = torch.from_numpy(keep)                       # row of the store for each training row

    class Mapped:                                           # teacher values of training row i = store[keep[i]]
        def __getitem__(self, index):
            return store[position[index]]
    # with --cpu-data the per-move features of the training games stay in main memory (2.5 GB on the card for 770k games otherwise)
    place = (lambda v: v) if a.cpu_data else (lambda v: v.cuda())
    train = {k: place(v) for k, v in raw.items()}
    train.update(teacher_values=Mapped(), teacher_idx=place(torch.from_numpy(meta["idx"])), teacher_n=place(torch.from_numpy(meta["n"])))

    def take_train(index):
        if not a.cpu_data:
            return take(train, index)
        where = index.cpu()
        batch = {k: v[where].cuda(non_blocking=True) for k, v in train.items() if k != "teacher_values"}
        batch["teacher_values"] = train["teacher_values"][where].cuda(non_blocking=True)
        return batch
    labels = torch.as_tensor(raw_meta["label"].astype(np.int64), device="cuda")
    # development games
    draw, dmeta_raw, n_dev = fb.side_features(lib, a.data / "dev.npz", 160, torch.device("cpu"), chunk=10000)
    dmeta = np.load(a.dev_features / "dev_meta.npz"); assert np.array_equal(dmeta["rows"], np.arange(n_dev)); aligned(draw, dmeta, n_dev)
    dev = {k: v.cuda() for k, v in draw.items()}
    dev.update(teacher_values=torch.from_numpy(np.load(a.dev_features / "dev_values.npy", mmap_mode="c")),
               teacher_idx=torch.from_numpy(dmeta["idx"]).cuda(), teacher_n=torch.from_numpy(dmeta["n"]).cuda())
    dev_data = np.load(a.data / "dev.npz")
    pools = make_pools(dev_data["player"], dev_data["population"], 4, 20261112); colour = dev_data["color"].astype(np.int64)

    def unseen(emb):
        out = {}
        for pop in (1, 0):
            v, s = [], []
            for pool in pools:
                if pool["population"] == pop:
                    v.append(official_score(pool_scores(emb, colour, pool, 4.0)[0], pool["q_owner"])[0]); s.append(pool["q_size"])
            v, s = np.concatenate(v), np.concatenate(s)
            out[pop] = float(np.mean([v[s == k].mean() for k in SIZES]))
        return out
    layers, heads = int(source["config"].get("layers", 6)), int(source["config"].get("heads", 8))
    net = hy.HybridNet(width, layers, heads, classes, 160, mask_head=True, episodic_scale=30., teacher_enabled=not a.no_teacher).cuda()
    missing, extra = net.load_state_dict(source["model"], strict=False)
    assert set(missing) <= {"epi_log_scale", "teacher_mean", "teacher_sd", "teacher_projection.weight"} and not extra, (missing, extra)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    steps_per_epoch = n_train // a.batch; total = steps_per_epoch * a.epochs
    optimizer = torch.optim.AdamW(net.parameters(), lr=a.lr, betas=(.9, .98), weight_decay=.01)
    warm = max(total // 10, 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    torch.manual_seed(a.seed)
    log({"event": "start", "train_games": n_train, "teacher_tokens": covered, "splits": a.features, "steps": total, "initial": str(a.initial),
         "classes_with_games": int(len(torch.unique(labels)))})
    emb = fb.embed_all(net, dev, n_dev, True, batch_size=512); score = unseen(emb)
    log({"event": "eval", "epoch": 0, "inner": round(score[1], 4), "discovery": round(score[0], 4)})
    best = -1.0; step = 0
    for epoch in range(a.epochs):
        permutation = fb.grouped_order(labels, classes, 8, 0); net.train()
        for b in range(steps_per_epoch):
            index = permutation[b * a.batch:(b + 1) * a.batch]; batch = take_train(index)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                span = int(batch["n"].max()); where = torch.arange(span, device="cuda")[None]
                hide = (torch.rand(len(index), span, device="cuda") < .15) & (where < batch["n"][:, None]) & (where >= 2)
                summary, states = net.embed(batch, True, .15, hide=hide, return_tokens=True)
                ce = F.cross_entropy(net.out(summary).float(), labels[index], label_smoothing=.1)
                mask_loss = F.cross_entropy(net.move_head(states[hide]).float(), batch["loc"][:, :span].long()[hide])
                episode, hits = fb.leave_one_game_out_loss(summary, labels[index], batch["black"], 4., net.epi_log_scale)
                loss = ce + .5 * mask_loss + episode
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); optimizer.step(); schedule.step(); step += 1
            if step % 100 == 0:
                log({"event": "train", "epoch": epoch + 1, "step": step, "loss": round(float(loss.detach()), 4), "episodic_accuracy": hits})
            if a.max_steps and step >= a.max_steps:
                break
        emb = fb.embed_all(net, dev, n_dev, True, batch_size=512); score = unseen(emb)
        log({"event": "eval", "epoch": epoch + 1, "inner": round(score[1], 4), "discovery": round(score[0], 4)})
        if score[1] > best:
            best = score[1]
            config = {**source["config"], "teacher_enabled": str(not a.no_teacher), "episodic": "1", "epi_scale": "30", "hybrid_epochs": str(epoch + 1)}
            fb.save_checkpoint({"model": net.state_dict(), "config": config, "epoch": epoch + 1, "step": step}, a.output / "best.pt")
            np.save(a.output / "dev_embeddings.npy", emb.astype(np.float16))
            (a.output / "results.json").write_text(json.dumps({"best_epoch": epoch + 1, "inner": score[1], "discovery": score[0], "train_games": n_train}) + "\n")
        if a.max_steps and step >= a.max_steps:
            break
    log({"event": "done", "best_inner": round(best, 4)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True); p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--features", nargs="+", required=True, help="NAME=DIR of training feature splits"); p.add_argument("--dev-features", type=Path, required=True)
    p.add_argument("--normalization", type=Path, required=True); p.add_argument("--goseq", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4); p.add_argument("--batch", type=int, default=512); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=17); p.add_argument("--memory-fraction", type=float, default=0.5)
    p.add_argument("--no-teacher", action="store_true", help="control arm: same training without the teacher features")
    p.add_argument("--cpu-data", action="store_true", help="keep the training games' move features in main memory");
    p.add_argument("--limit", type=int, default=0); p.add_argument("--max-steps", type=int, default=0)
    main(p.parse_args())
