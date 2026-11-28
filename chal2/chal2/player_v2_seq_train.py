#!/usr/bin/env python3
"""Whole-game move-sequence identity encoder, pretrained on source players only.

A small Transformer reads the move sequence of one game from the target
player's point of view and returns one L2-normalised vector. It is trained to
tell 6,153 source identities apart (cosine softmax + supervised contrastive).
Nothing from any evaluation pool is used for fitting.

Generalisation is measured on players the encoder never saw: 600 "inner"
players choose the checkpoint, 600 "discovery" players report the result.
Every evaluation redraws ten references and 1/2/3/5-game questions per player
several times (see make_pools), so the number does not hinge on one pool.

Inputs come from player_v2_seq_data.py (train.npz, dev.npz, pools.npz).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    # Machines without PyTorch still import the numpy-only evaluation helpers of this module
    # (make_pools, pool_scores, official_score, ...) for scoring, fusion and submission assembly.
    # Anything that builds or runs a model fails there with the message below.
    class _NoTorch:
        Module = object

        @staticmethod
        def inference_mode():
            return lambda function: function

        def __getattr__(self, name):
            raise ModuleNotFoundError("PyTorch is needed for training and embedding; only the evaluation helpers work without it")

    torch = nn = F = _NoTorch()

SIZES = (1, 2, 3, 5)
REFS = 10


# ----------------------------------------------------------------------------
# Evaluation on unseen players (numpy only; reusable for any per-game embedding)
# ----------------------------------------------------------------------------
def l2(values: np.ndarray) -> np.ndarray:
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def make_pools(player: np.ndarray, population: np.ndarray, resamples: int, seed: int) -> list[dict]:
    """Redraw references and questions for every population `resamples` times.

    Each player gives ten random references; the remaining games fill questions
    of sizes 1/2/3/5 in random order while enough games are left.
    """
    rng = np.random.default_rng(seed)
    pools = []
    for pop in np.unique(population):
        members = np.flatnonzero(population == pop)
        games = [np.flatnonzero(player == p) for p in members]
        if min(len(g) for g in games) < REFS:
            raise ValueError("Every development player needs at least ten games")
        for resample in range(resamples):
            support = np.zeros((len(members), REFS), dtype=np.int64)
            q_games, q_id, q_owner, q_size = [], [], [], []
            for local, own in enumerate(games):
                order = rng.permutation(own)
                support[local] = order[:REFS]
                rest, used = order[REFS:], 0
                for size in rng.permutation(SIZES):
                    if used + size <= len(rest):
                        q_games.extend(rest[used:used + size])
                        q_id.extend([len(q_owner)] * int(size))
                        q_owner.append(local)
                        q_size.append(int(size))
                        used += int(size)
            pools.append({"population": int(pop), "resample": resample, "members": members, "support": support,
                          "q_games": np.asarray(q_games), "q_id": np.asarray(q_id),
                          "q_owner": np.asarray(q_owner), "q_size": np.asarray(q_size)})
    return pools


def pool_scores(emb: np.ndarray, color: np.ndarray, pool: dict, shrink: float = 1.0):
    """Question-by-candidate scores: same-colour prototypes (shrunk) and pooled prototypes."""
    ref = emb[pool["support"]].astype(np.float64)
    ref_color = color[pool["support"]]
    pooled = l2(ref.sum(axis=1))
    protos = [l2((ref * (ref_color == c)[..., None]).sum(axis=1) + shrink * pooled) for c in (0, 1)]
    games = emb[pool["q_games"]].astype(np.float64)
    game_color = color[pool["q_games"]]
    per_game = np.where((game_color == 0)[:, None], games @ protos[0].T, games @ protos[1].T)
    colour = np.zeros((len(pool["q_owner"]), per_game.shape[1]))
    np.add.at(colour, pool["q_id"], per_game)
    plain = np.zeros_like(colour)
    np.add.at(plain, pool["q_id"], games @ pooled.T)
    return colour, plain


def official_score(scores: np.ndarray, truth: np.ndarray):
    rank = (scores > scores[np.arange(len(truth)), truth][:, None]).sum(axis=1) + 1
    return np.where(rank <= 5, np.exp(-(rank - 1.0)), 0.0), rank


def summarise(rows: np.ndarray, column: int, top_column: int, seed: int = 0, repeats: int = 300) -> dict:
    """Mean over the four question sizes (equal weight, as in the task) with a player-clustered SE."""
    by_size = {int(s): float(rows[rows[:, 1] == s, column].mean()) for s in SIZES}
    top1 = float(np.mean([rows[rows[:, 1] == s, top_column].mean() for s in SIZES]))
    players = np.unique(rows[:, 0])
    index = {p: i for i, p in enumerate(players)}
    sums = np.zeros((len(players), len(SIZES)))
    counts = np.zeros_like(sums)
    for owner, size, value in zip(rows[:, 0], rows[:, 1], rows[:, column]):
        sums[index[owner], SIZES.index(int(size))] += value
        counts[index[owner], SIZES.index(int(size))] += 1
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        pick = rng.integers(0, len(players), len(players))
        draws.append(float((sums[pick].sum(0) / np.maximum(counts[pick].sum(0), 1)).mean()))
    return {"score": float(np.mean(list(by_size.values()))), "se": float(np.std(draws)), "by_size": by_size, "top1": top1}


def evaluate_dev(emb: np.ndarray, color: np.ndarray, pools: list[dict], shrink: float = 1.0) -> dict:
    result = {}
    for pop in sorted({p["population"] for p in pools}):
        rows = []
        for pool in pools:
            if pool["population"] != pop:
                continue
            colour, plain = pool_scores(emb, color, pool, shrink)
            s_colour, r_colour = official_score(colour, pool["q_owner"])
            s_plain, r_plain = official_score(plain, pool["q_owner"])
            rows.append(np.stack([pool["members"][pool["q_owner"]], pool["q_size"], s_colour, s_plain,
                                  r_colour == 1, r_plain == 1], axis=1).astype(np.float64))
        rows = np.concatenate(rows)
        result[str(pop)] = {"questions": int(len(rows)), "colour": summarise(rows, 2, 4), "pooled": summarise(rows, 3, 5)}
    return result


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, dropout: float):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.up, self.down = nn.Linear(width, hidden), nn.Linear(hidden, width)

    def forward(self, x, mask):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                  dropout_p=self.dropout if self.training else 0.0)
        x = x + F.dropout(self.out(attended.transpose(1, 2).reshape(batch, length, width)), self.dropout, self.training)
        return x + F.dropout(self.down(F.gelu(self.up(self.norm2(x)))), self.dropout, self.training)


class SeqEncoder(nn.Module):
    """Moves -> one unit vector. Every input is relative to the target player."""

    def __init__(self, classes: int, width: int = 256, layers: int = 6, heads: int = 8, hidden: int = 1024,
                 dropout: float = 0.1, max_len: int = 224, out: int = 256, board: bool = False, rank_classes: int = 0,
                 board2: bool = False, mask_head: bool = False, skip_opening: int = 0):
        super().__init__()
        self.max_len = max_len
        # middle-game specialist: the first `skip_opening` plies are hidden from attention and pooling, so the model
        # cannot recognise a player by opening coordinates (games shorter than that keep all their moves)
        self.skip_opening = skip_opening
        # optional masked-move objective: hidden moves are replaced by one learned vector and predicted back
        self.mask_token = nn.Parameter(torch.zeros(width)) if mask_head else None
        self.move_head = nn.Linear(width, 361) if mask_head else None
        self.board = board
        self.board2 = board2
        if board2:  # second feature set of player_v2_seq_board.py
            self.c_ko, self.c_dopp, self.c_down = nn.Embedding(2, width), nn.Embedding(5, width), nn.Embedding(5, width)
            self.c_minopp, self.c_cut, self.c_conn = nn.Embedding(4, width), nn.Embedding(3, width), nn.Embedding(3, width)
            self.c_gsize = nn.Embedding(4, width)
            self.c_pat5, self.c_pat5_proj = nn.Embedding(65536, 64), nn.Linear(64, width)
        if board:  # see player_v2_seq_board.py for the meaning of each field
            self.b_cap, self.b_lib = nn.Embedding(4, width), nn.Embedding(4, width)
            self.b_own, self.b_opp = nn.Embedding(3, width), nn.Embedding(3, width)
            self.b_atari, self.b_save = nn.Embedding(2, width), nn.Embedding(2, width)
            self.b_pat, self.b_pat_proj = nn.Embedding(65536, 64), nn.Linear(64, width)
        self.rank_head = nn.Linear(2 * width, rank_classes) if rank_classes else None
        self.point, self.row, self.col = nn.Embedding(361, width), nn.Embedding(19, width), nn.Embedding(19, width)
        self.side, self.ply = nn.Embedding(2, width), nn.Embedding(max_len, width)
        self.colour, self.hd = nn.Embedding(2, width), nn.Embedding(2, width)
        # displacement from the previous ply (the opponent's move) and from two plies back (the mover's own last move)
        self.delta1, self.delta2 = nn.Embedding(37 * 37 + 1, width), nn.Embedding(37 * 37 + 1, width)
        self.in_norm, self.out_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.blocks = nn.ModuleList([Block(width, heads, hidden, dropout) for _ in range(layers)])
        self.head = nn.Linear(2 * width, out)
        self.classifier = nn.Parameter(torch.randn(classes, out) * 0.02)
        self.dropout = dropout
        for module in self.modules():
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)

    def inputs(self, tokens, length, colour, hd, code=None, pat=None, code2=None, pat5=None, hide=None):
        """Per-move input vectors (before the Transformer), the padding mask and the own-move mask.

        `hide` (bool, batch x plies) marks moves whose location must not be visible: their location-dependent
        inputs are replaced by the mask vector, and the displacement inputs of the next two plies are blanked.
        """
        batch, steps = tokens.shape
        position = torch.arange(steps, device=tokens.device)
        valid = position[None, :] < length[:, None]
        white = tokens >= 361
        point = tokens - 361 * white.long()
        x, y = point // 19, point % 19
        own = white == colour[:, None].bool()

        def delta(shift):
            dx, dy = x - x.roll(shift, 1), y - y.roll(shift, 1)
            code = (dx + 18) * 37 + (dy + 18)
            return torch.where(position[None, :] >= shift, code, torch.full_like(code, 37 * 37))

        d1, d2 = delta(1), delta(2)
        if hide is not None:
            d1 = torch.where(hide.roll(1, 1) & (position[None, :] >= 1), torch.full_like(d1, 37 * 37), d1)
            d2 = torch.where(hide.roll(2, 1) & (position[None, :] >= 2), torch.full_like(d2, 37 * 37), d2)
        context = self.side((~own).long()) + self.ply(position)[None] + self.colour(colour)[:, None] + self.hd(hd)[:, None]
        h = self.point(point) + self.row(x) + self.col(y) + self.delta1(d1) + self.delta2(d2)
        if self.board:
            h = h + (self.b_save(code % 2) + self.b_atari((code // 2) % 2) + self.b_opp((code // 4) % 3)
                     + self.b_own((code // 12) % 3) + self.b_lib((code // 36) % 4) + self.b_cap((code // 144) % 4)
                     + self.b_pat_proj(self.b_pat(pat)))
        if self.board2:
            h = h + (self.c_ko(code2 % 2) + self.c_dopp((code2 // 2) % 5) + self.c_down((code2 // 10) % 5)
                     + self.c_minopp((code2 // 50) % 4) + self.c_cut((code2 // 200) % 3) + self.c_conn((code2 // 600) % 3)
                     + self.c_gsize((code2 // 1800) % 4) + self.c_pat5_proj(self.c_pat5(pat5)))
        if hide is not None:
            h = torch.where(hide[..., None], self.mask_token.to(h.dtype), h)
        h = h + context
        return F.dropout(self.in_norm(h), self.dropout, self.training), valid, own

    def embed(self, tokens, length, colour, hd, code=None, pat=None, code2=None, pat5=None, return_pooled=False,
              hide=None, return_hidden=False):
        h, valid, own = self.inputs(tokens, length, colour, hd, code, pat, code2, pat5, hide)
        if self.skip_opening:
            late = valid & (torch.arange(valid.shape[1], device=valid.device)[None, :] >= self.skip_opening)
            valid = torch.where((late.sum(1) >= 8)[:, None], late, valid)
        mask = valid[:, None, None, :]
        for block in self.blocks:
            h = block(h, mask)
        h = self.out_norm(h).float()
        mine, everyone = (valid & own).float()[..., None], valid.float()[..., None]
        pooled = torch.cat([(h * mine).sum(1) / mine.sum(1).clamp(min=1), (h * everyone).sum(1) / everyone.sum(1).clamp(min=1)], 1)
        embedding = F.normalize(self.head(pooled), dim=1)
        if return_hidden:
            return embedding, pooled, h
        return (embedding, pooled) if return_pooled else embedding

    def logits(self, embedding, scale):
        return scale * embedding @ F.normalize(self.classifier, dim=1).T


def supervised_contrastive(embedding, labels, temperature):
    diagonal = torch.eye(len(labels), device=embedding.device, dtype=torch.bool)
    positive = labels[:, None].eq(labels[None, :]) & ~diagonal
    logits = (embedding @ embedding.T / temperature).masked_fill(diagonal, -torch.inf)
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -(log_prob.masked_fill(~positive, 0.0).sum(1) / positive.sum(1).clamp(min=1)).mean()


# ----------------------------------------------------------------------------
# Data on device
# ----------------------------------------------------------------------------
class Games:
    def __init__(self, path: Path, device, limit: int | None = None, board: bool = False, board2: bool = False):
        data = np.load(path)
        offsets = data["offsets"]
        count = len(offsets) - 1 if limit is None else min(limit, len(offsets) - 1)
        self.count = count
        self.tokens = torch.from_numpy(data["tokens"][:offsets[count]].astype(np.int16)).to(device)
        self.offsets = torch.from_numpy(offsets[:count + 1]).to(device)
        self.color = torch.from_numpy(data["color"][:count].astype(np.int64)).to(device)
        self.hd = torch.from_numpy(np.minimum(data["hd"][:count], 1).astype(np.int64)).to(device)
        self.meta = {name: data[name][:count] if data[name].shape[:1] == (len(offsets) - 1,) else data[name]
                     for name in data.files if name not in ("tokens", "offsets")}
        self.code = self.pat = None
        if board:  # uint16 stored as int16; recovered with & 0xFFFF in batch()
            extra = np.load(path.with_name(path.stem + "_board.npz"))
            self.code = torch.from_numpy(extra["code"][:offsets[count]].astype(np.int16)).to(device)
            self.pat = torch.from_numpy(extra["pat"][:offsets[count]].astype(np.int16)).to(device)
            if self.code.numel() != self.tokens.numel():
                raise ValueError("Board features are not aligned with tokens")
        self.code2 = self.pat5 = None
        if board2:
            if not board:
                raise ValueError("board2 requires board")
            self.code2 = torch.from_numpy(extra["code2"][:offsets[count]].astype(np.int16)).to(device)
            self.pat5 = torch.from_numpy(extra["pat5"][:offsets[count]].astype(np.int16)).to(device)

    def batch(self, index, steps):
        start = self.offsets[index]
        length = (self.offsets[index + 1] - start).clamp(max=steps)
        position = torch.arange(steps, device=index.device)
        where = (start[:, None] + position[None, :]).clamp(max=self.tokens.numel() - 1)
        valid = position[None, :] < length[:, None]
        tokens = self.tokens[where].long() * valid
        if self.code is None:
            return tokens, length, self.color[index], self.hd[index]
        result = (tokens, length, self.color[index], self.hd[index],
                  (self.code[where].long() & 0xFFFF) * valid, (self.pat[where].long() & 0xFFFF) * valid)
        if self.code2 is None:
            return result
        return (*result, (self.code2[where].long() & 0xFFFF) * valid, (self.pat5[where].long() & 0xFFFF) * valid)


@torch.inference_mode()
def embed_all(model, games: Games, steps: int, batch_size: int, amp: bool) -> np.ndarray:
    model.eval()
    device = games.tokens.device
    outputs = []
    for start in range(0, games.count, batch_size):
        index = torch.arange(start, min(start + batch_size, games.count), device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            outputs.append(model.embed(*games.batch(index, steps)).float().cpu().numpy())
    values = np.concatenate(outputs)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite embedding")
    return values


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def run(args) -> None:
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "log.jsonl"

    def log(record):
        record["minutes"] = round((time.time() - started) / 60, 2)
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    started = time.time()
    args.board = args.board or args.board2
    train = Games(args.data / "train.npz", device, args.limit_train, board=args.board, board2=args.board2)
    dev = Games(args.data / "dev.npz", device, board=args.board, board2=args.board2)
    labels = torch.from_numpy(train.meta["label"].astype(np.int64)).to(device)
    ranks = torch.from_numpy(train.meta["rank"].astype(np.int64)).to(device)
    classes = int(labels.max().item()) + 1
    if args.train_on_dev:
        # Final fit: the development players become extra identities. Dev scores are then no longer
        # held-out, so no checkpoint is selected: the last (averaged) weights are kept.
        train.offsets = torch.cat([train.offsets, dev.offsets[1:] + train.offsets[-1]])
        train.tokens = torch.cat([train.tokens, dev.tokens])
        train.color, train.hd = torch.cat([train.color, dev.color]), torch.cat([train.hd, dev.hd])
        if args.board:
            train.code, train.pat = torch.cat([train.code, dev.code]), torch.cat([train.pat, dev.pat])
        if args.board2:
            train.code2, train.pat5 = torch.cat([train.code2, dev.code2]), torch.cat([train.pat5, dev.pat5])
        labels = torch.cat([labels, classes + torch.from_numpy(dev.meta["player"].astype(np.int64)).to(device)])
        ranks = torch.cat([ranks, torch.from_numpy(dev.meta["rank"].astype(np.int64)).to(device)])
        train.count += dev.count
        classes = int(labels.max().item()) + 1
    dev_color = dev.meta["color"].astype(np.int64)
    pools = make_pools(dev.meta["player"], dev.meta["population"], args.resamples, args.pool_seed)

    order = torch.argsort(labels, stable=True)
    class_count = torch.bincount(labels, minlength=classes)
    class_start = torch.cumsum(class_count, 0) - class_count
    usable = class_count >= 2
    weight = torch.where(usable, class_count.float() ** args.class_power, torch.zeros_like(class_count, dtype=torch.float))
    if int(usable.sum()) < args.identities:
        raise ValueError(f"Only {int(usable.sum())} identities have two games; lower --identities")

    model = SeqEncoder(classes, args.width, args.layers, args.heads, args.hidden, args.dropout, args.max_len,
                       board=args.board, rank_classes=10 if args.rank_weight > 0 else 0, board2=args.board2,
                       mask_head=args.mask_prob > 0, skip_opening=args.skip_opening).to(device)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and n != "classifier"]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2 or n == "classifier"]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.98))
    log({"event": "start", "device": str(device), "gpu": torch.cuda.get_device_name(0) if amp else None,
         "train_games": train.count, "classes": classes, "dev_games": dev.count,
         "dev_questions": {str(p["population"]) + "/" + str(p["resample"]): len(p["q_owner"]) for p in pools},
         "parameters": sum(p.numel() for p in model.parameters()), "config": {k: str(v) for k, v in vars(args).items()}})

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))

    best, history, running = -1.0, [], {"loss": 0.0, "ce": 0.0, "con": 0.0, "acc": 0.0, "n": 0}
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if args.ema > 0 else None
    step = 0
    neighbours, neighbours_step = None, 0
    tick = time.time()
    while step < args.steps:
        model.train()
        if args.neighbour_batches > 0 and step >= 2 * args.warmup and float(torch.rand(())) < args.neighbour_batches:
            # hard-negative batch: groups of identities whose classifier vectors are close to each other
            if neighbours is None or step - neighbours_step >= args.neighbour_every:
                with torch.no_grad():
                    vectors = F.normalize(model.classifier.detach().float(), dim=1)
                    similarity = vectors @ vectors.T
                    similarity.fill_diagonal_(-2.0)
                    similarity[:, ~usable] = -2.0
                    neighbours = similarity.topk(args.neighbour_k, dim=1).indices
                    del similarity
                neighbours_step = step
            seeds = torch.multinomial(weight, args.identities // args.neighbour_group, replacement=False)
            picks = torch.argsort(torch.rand(len(seeds), args.neighbour_k, device=device), dim=1)[:, :args.neighbour_group - 1]
            chosen = torch.cat([seeds[:, None], neighbours[seeds[:, None], picks]], dim=1).reshape(-1)
        else:
            chosen = torch.multinomial(weight, args.identities, replacement=False)
        count, start = class_count[chosen], class_start[chosen]
        first = (torch.rand(len(chosen), device=device) * count).long().clamp(max=count.max() - 1) % count
        second = (first + 1 + (torch.rand(len(chosen), device=device) * (count - 1)).long().clamp(min=0)) % count
        if args.games == 2:
            index = torch.cat([order[start + first], order[start + second]])
            target = torch.cat([chosen, chosen])
        else:
            pick = torch.minimum((torch.rand(len(chosen), args.games, device=device) * count[:, None]).long(), (count - 1)[:, None])
            index = order[start[:, None] + pick].reshape(-1)
            target = chosen[:, None].expand(-1, args.games).reshape(-1)
        steps_now = args.max_len if torch.rand(()) < 0.5 else int(torch.randint(args.min_len, args.max_len + 1, ()))
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            batch = train.batch(index, steps_now)
            hide = None
            if args.mask_prob > 0:
                position = torch.arange(steps_now, device=device)[None, :]
                visible = (position < batch[1][:, None]) & (position >= args.skip_opening)
                hide = (torch.rand(batch[0].shape, device=device) < args.mask_prob) & visible
            embedding, pooled, hidden = model.embed(*batch, return_pooled=True, hide=hide, return_hidden=True)
        embedding = embedding.float()
        logits = model.logits(embedding, args.scale)
        predicted = logits.argmax(1)
        if args.margin > 0:  # additive cosine margin on the true identity (CosFace)
            logits = logits.scatter_add(1, target[:, None], torch.full((len(target), 1), -args.scale * args.margin,
                                                                       device=device, dtype=logits.dtype))
        ce = F.cross_entropy(logits, target, label_smoothing=args.label_smoothing)
        con = supervised_contrastive(embedding, target, args.temperature)
        loss = ce + args.contrastive * con
        if model.rank_head is not None:
            loss = loss + args.rank_weight * F.cross_entropy(model.rank_head(pooled.float()), ranks[index])
        if hide is not None and bool(hide.any()):
            loss = loss + args.mask_weight * F.cross_entropy(model.move_head(hidden[hide]), (batch[0] % 361)[hide])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if ema is not None:
            keep = min(args.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for name, value in model.state_dict().items():
                    ema[name].mul_(keep).add_(value.detach(), alpha=1 - keep)
        running["loss"] += loss.item(); running["ce"] += ce.item(); running["con"] += con.item()
        running["acc"] += (predicted == target).float().mean().item(); running["n"] += 1
        if step % args.log_every == 0:
            n = running["n"]
            log({"event": "train", "step": step, "loss": round(running["loss"] / n, 4), "ce": round(running["ce"] / n, 4),
                 "con": round(running["con"] / n, 4), "acc": round(running["acc"] / n, 4),
                 "steps_per_second": round(n / (time.time() - tick), 2), "lr": round(lr_at(step), 6)})
            running = {key: 0.0 if key != "n" else 0 for key in running}
            tick = time.time()
        out_of_time = (time.time() - started) / 60 > args.max_minutes
        if step % args.eval_every == 0 or step == args.steps or out_of_time:
            backup = None
            if ema is not None:
                backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema)
            result = evaluate_dev(embed_all(model, dev, args.max_len, args.eval_batch, amp), dev_color, pools)
            select = float(step) if args.train_on_dev else result["1"]["colour"]["score"]
            record = {"event": "eval", "step": step, "inner_colour": round(result["1"]["colour"]["score"], 4),
                      "inner_pooled": round(result["1"]["pooled"]["score"], 4),
                      "discovery_colour": round(result["0"]["colour"]["score"], 4),
                      "discovery_pooled": round(result["0"]["pooled"]["score"], 4),
                      "discovery_se": round(result["0"]["colour"]["se"], 4)}
            history.append({"step": step, "result": result})
            if select > best:
                best = select
                torch.save({"model": model.state_dict(), "step": step, "result": result, "ema": ema is not None,
                            "config": {k: str(v) for k, v in vars(args).items()}}, args.output / "best.pt")
                record["new_best"] = True
            if backup is not None:
                model.load_state_dict(backup)
            log(record)
            (args.output / "history.json").write_text(json.dumps(history) + "\n")
            tick = time.time()
            if out_of_time:
                log({"event": "time_limit", "step": step})
                break

    saved = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(saved["model"])
    dev_emb = embed_all(model, dev, args.max_len, args.eval_batch, amp)
    np.save(args.output / "dev_embeddings.npy", dev_emb.astype(np.float16))
    final = {"best_step": saved["step"], "dev": evaluate_dev(dev_emb, dev_color, pools),
             "selection": "none: last averaged weights; dev players were trained on, dev scores are NOT held-out"
             if args.train_on_dev else "inner players (population 1), same-colour scoring",
             "report": "discovery players (population 0)"}
    if (args.data / "pools.npz").exists() and not args.skip_pools:
        fixed = Games(args.data / "pools.npz", device, board=args.board, board2=args.board2)
        np.save(args.output / "pools_embeddings.npy", embed_all(model, fixed, args.max_len, args.eval_batch, amp).astype(np.float16))
        final["pools_embedded"] = fixed.count
    final["minutes"] = round((time.time() - started) / 60, 2)
    (args.output / "results.json").write_text(json.dumps(final, indent=2) + "\n")
    log({"event": "done", "best_step": saved["step"], "discovery_colour": round(final["dev"]["0"]["colour"]["score"], 4),
         "discovery_se": round(final["dev"]["0"]["colour"]["se"], 4), "inner_colour": round(final["dev"]["1"]["colour"]["score"], 4)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--identities", type=int, default=256, help="identities per batch")
    p.add_argument("--games", type=int, default=2, help="games per identity in a batch")
    p.add_argument("--ema", type=float, default=0.0, help="weight-averaging decay; evaluation and best.pt use the average")
    p.add_argument("--board", action="store_true", help="add board-aware move features from <name>_board.npz")
    p.add_argument("--board2", action="store_true", help="also add the second board feature set (implies --board)")
    p.add_argument("--rank-weight", type=float, default=0.0, help="auxiliary rank classification loss weight")
    p.add_argument("--train-on-dev", action="store_true", help="final fit: add the development players as identities")
    p.add_argument("--margin", type=float, default=0.0, help="additive cosine margin on the true identity")
    p.add_argument("--neighbour-batches", type=float, default=0.0, help="share of batches built from groups of similar identities")
    p.add_argument("--neighbour-group", type=int, default=8)
    p.add_argument("--neighbour-k", type=int, default=32)
    p.add_argument("--neighbour-every", type=int, default=500, help="steps between refreshes of the neighbour table")
    p.add_argument("--mask-prob", type=float, default=0.0, help="share of moves hidden and predicted back (auxiliary objective)")
    p.add_argument("--mask-weight", type=float, default=0.5)
    p.add_argument("--max-len", type=int, default=224)
    p.add_argument("--min-len", type=int, default=96)
    p.add_argument("--skip-opening", type=int, default=0, help="hide the first N plies from attention and pooling (middle-game specialist)")
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--scale", type=float, default=20.0)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--contrastive", type=float, default=0.5)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--class-power", type=float, default=0.5, help="identity sampling weight = games ** power")
    p.add_argument("--resamples", type=int, default=4)
    p.add_argument("--pool-seed", type=int, default=20261112)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batch", type=int, default=1024)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--max-minutes", type=float, default=40.0)
    p.add_argument("--limit-train", type=int)
    p.add_argument("--seed", type=int, default=20261112)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--skip-pools", action="store_true")
    run(p.parse_args())
