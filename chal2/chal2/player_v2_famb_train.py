#!/usr/bin/env python3
"""Family-B identity encoder: the one-side sequence recogniser of chal1, trained on chal2's split.

Model and per-move features are those of chal1/identity/seq_id.py (its C replay code is copied to chal2/famb/goseq.c):
one token per move of ONE player (location, symmetry-canonical 3x3 and radius-2 stone patterns before the move,
liberties, captures, distance and offsets to the previous move and to the player's own previous move, move number),
a 6-layer Transformer with a leading summary token, and a classifier over the training players.
The vector before the classifier, L2-normalised, is used as the embedding of an unseen player's game.

Differences from chal1's script: it trains on chal2's 6,153 source identities (seq-data/train.npz; the 1,200
development players and the sealed players are not in it), evaluates every epoch on the unseen-player harness of
player_v2_seq_train.py (checkpoint chosen on inner players, reported on discovery players), and writes the same files
as the other encoders (best.pt, dev_embeddings.npy, pools_embeddings.npy, results.json, log.jsonl), so the model can
be listed in player_v2_seq_build.sh like any other.

  python3 player_v2_famb_train.py --data data --output out/fb1 [--splice 0.5] [--skip-moves 30]

Middle-game specialist with a view of the board (2026-11-15): --skip-moves 20 --max-moves 80 --cnn 60 --cnn-blocks 3
hides the first 20 moves of the player and reads the board before each of the next 60.

Cross-game training (2026-11-16): --pk 8 builds every batch from groups of 8 games of one player (--player-cap N
limits the games a player contributes per epoch), --episodic 1.0 adds a loss that asks the model to recognise a
player's held-out games in the batch from prototypes built on his other games, exactly as the pools are scored
(same-colour prototype shrunk towards the pooled one). --cells adds a small network over the twelve points of the
radius-2 pattern (shared structure next to the lookup table; --no-c12 drops the table). --player-fraction trains on
a random share of the players (small CPU comparisons).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import ctypes
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from player_v2_seq_train import evaluate_dev, make_pools

FEAT = np.dtype([("loc", "<u2"), ("c8", "<u2"), ("misc", "<u2"), ("relopp", "<u2"), ("relown", "<u2"), ("idx", "<u2"),
                 ("c12", "<u4"), ("ploc", "<u2"), ("pad", "<u2")])
FIELDS = ("loc", "c8", "c12", "misc", "ro", "rw", "idx", "ploc")


def save_checkpoint(payload, path):
    """Keep the previous complete checkpoint readable during a new save/download."""
    pending = path.with_suffix(path.suffix+'.partial')
    torch.save(payload, pending)
    pending.replace(path)


def load_library(source: Path):
    target = source.with_name("libgoseq.so")
    if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
        if os.system(f"gcc -O2 -shared -fPIC -o {target} {source}") != 0:
            raise RuntimeError("could not compile goseq.c")
    lib = ctypes.CDLL(str(target))
    lib.batch_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.batch_boards.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    return lib


def side_features(lib, path: Path, max_moves: int, device, limit: int | None = None, chunk: int = 50000, board: bool = False,
                  cnn: int = 0, cnn_from: int = 0, cells: bool = False):
    """Per-move features of the target's side for every game of an npz written by player_v2_seq_data.py.

    With `board`, the two tactical codes of player_v2_seq_board.py (<name>_board.npz: captures, liberties, atari,
    connection, cut, group size, distances to the nearest stones, ko) are added for the same moves.
    With `cnn` = K, the whole board before each of the target's moves cnn_from .. cnn_from+K-1 is added (91 packed
    bytes per board; boards[:, j] belongs to move cnn_from + j)."""
    data = np.load(path)
    offsets = data["offsets"].astype(np.int64)
    count = len(offsets) - 1 if limit is None else min(limit, len(offsets) - 1)
    colour = data["color"][:count].astype(np.int64)                       # 0 = the target is Black
    tokens = data["tokens"]
    parts = {name: [] for name in (*FIELDS, "n")}
    extra = np.load(path.with_name(path.stem + "_board.npz")) if board else None
    if board:
        parts["bcode"], parts["bcode2"] = [], []
    if cnn:
        parts["boards"] = []
    if cells:
        parts["c12raw"] = []          # the exact radius-2 code: 12 points x 2 bits (0 empty, 1 mover, 2 opponent, 3 off board)
    for start in range(0, count, chunk):
        stop = min(start + chunk, count)
        piece = tokens[offsets[start]:offsets[stop]].astype(np.int64)
        moves = np.ascontiguousarray(((piece >= 361).astype(np.uint16) << 15) | (piece % 361).astype(np.uint16))
        offs = np.ascontiguousarray(offsets[start:stop + 1] - offsets[start])
        n = stop - start
        fb, fw = np.zeros((n, max_moves), dtype=FEAT), np.zeros((n, max_moves), dtype=FEAT)
        nb, nw = np.zeros(n, np.int32), np.zeros(n, np.int32)
        lib.batch_features(moves.ctypes.data, offs.ctypes.data, n, fb.ctypes.data, fw.ctypes.data, max_moves, nb.ctypes.data, nw.ctypes.data)
        black = colour[start:stop] == 0
        if cnn:
            upto = cnn_from + cnn
            ob, ow = np.zeros((n, upto, 91), np.uint8), np.zeros((n, upto, 91), np.uint8)
            lib.batch_boards(moves.ctypes.data, offs.ctypes.data, n, ob.ctypes.data, ow.ctypes.data, upto)
            parts["boards"].append(torch.from_numpy(np.ascontiguousarray(np.where(black[:, None, None], ob, ow)[:, cnn_from:])))
        f = np.where(black[:, None], fb, fw)
        parts["loc"].append(torch.from_numpy(f["loc"].astype(np.int16)))
        parts["c8"].append(torch.from_numpy(f["c8"].astype(np.int32)))
        parts["c12"].append(torch.from_numpy((f["c12"] % 131071).astype(np.int32)))
        if cells:
            parts["c12raw"].append(torch.from_numpy(f["c12"].astype(np.int32)))
        parts["misc"].append(torch.from_numpy(f["misc"].astype(np.int16)))
        parts["ro"].append(torch.from_numpy(f["relopp"].astype(np.int16)))
        parts["rw"].append(torch.from_numpy(f["relown"].astype(np.int16)))
        parts["idx"].append(torch.from_numpy(f["idx"].astype(np.int16)))
        parts["ploc"].append(torch.from_numpy(f["ploc"].astype(np.int16)))
        parts["n"].append(torch.from_numpy(np.where(black, nb, nw).astype(np.int16)))
        if board:   # idx is the ply of each of the target's moves, so it addresses the per-ply board codes of the game
            ply = np.minimum(f["idx"].astype(np.int64), (offsets[start + 1:stop + 1] - offsets[start:stop] - 1).clip(min=0)[:, None])
            where = offsets[start:stop, None] + ply
            parts["bcode"].append(torch.from_numpy(extra["code"][where].astype(np.int16)))
            parts["bcode2"].append(torch.from_numpy(extra["code2"][where].astype(np.int16)))
    side = {name: torch.cat(values).to(device) for name, values in parts.items()}
    side["black"] = torch.from_numpy(colour == 0).to(device)
    side["hd"] = torch.from_numpy(np.minimum(data["hd"][:count], 1).astype(np.int64)).to(device)
    meta = {name: data[name][:count] if data[name].shape[:1] == (len(offsets) - 1,) else data[name]
            for name in data.files if name not in ("tokens", "offsets")}
    return side, meta, count


class Stream:
    """A large training set kept as raw move lists: the per-move features of a batch are computed when it is needed
    (the C replay runs outside the interpreter lock, so a few threads keep up with the GPU). Memory: two bytes per move
    instead of about twenty. Supports the plain feature set only (no --board / --cnn / --cells / --splice)."""

    def __init__(self, lib, path: Path, max_moves: int, limit: int | None = None):
        data = np.load(path)
        self.lib, self.max_moves = lib, max_moves
        self.offsets = data["offsets"].astype(np.int64)
        self.count = len(self.offsets) - 1 if limit is None else min(limit, len(self.offsets) - 1)
        self.tokens = data["tokens"]
        self.white = data["color"][:self.count].astype(bool)
        self.hd = np.minimum(data["hd"][:self.count], 1).astype(np.int64)
        self.meta = {name: data[name][:self.count] for name in data.files if name not in ("tokens", "offsets")}

    def features(self, rows: np.ndarray):
        starts, stops = self.offsets[rows], self.offsets[rows + 1]
        piece = np.concatenate([self.tokens[a:b] for a, b in zip(starts, stops)]).astype(np.int64)
        moves = np.ascontiguousarray(((piece >= 361).astype(np.uint16) << 15) | (piece % 361).astype(np.uint16))
        offs = np.zeros(len(rows) + 1, np.int64)
        np.cumsum(stops - starts, out=offs[1:])
        n = len(rows)
        fb, fw = np.zeros((n, self.max_moves), dtype=FEAT), np.zeros((n, self.max_moves), dtype=FEAT)
        nb, nw = np.zeros(n, np.int32), np.zeros(n, np.int32)
        self.lib.batch_features(moves.ctypes.data, offs.ctypes.data, n, fb.ctypes.data, fw.ctypes.data, self.max_moves, nb.ctypes.data, nw.ctypes.data)
        black = ~self.white[rows]
        f = np.where(black[:, None], fb, fw)
        return {"loc": torch.from_numpy(f["loc"].astype(np.int16)), "c8": torch.from_numpy(f["c8"].astype(np.int32)),
                "c12": torch.from_numpy((f["c12"] % 131071).astype(np.int32)), "misc": torch.from_numpy(f["misc"].astype(np.int16)),
                "ro": torch.from_numpy(f["relopp"].astype(np.int16)), "rw": torch.from_numpy(f["relown"].astype(np.int16)),
                "idx": torch.from_numpy(f["idx"].astype(np.int16)), "ploc": torch.from_numpy(f["ploc"].astype(np.int16)),
                "n": torch.from_numpy(np.where(black, nb, nw).astype(np.int16)), "black": torch.from_numpy(black),
                "hd": torch.from_numpy(self.hd[rows])}


class Net(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, classes: int, max_moves: int, skip_moves: int = 0, mask_head: bool = False,
                 board: bool = False, cnn: int = 0, cnn_channels: int = 32, cnn_from: int = 0, cnn_blocks: int = 2,
                 cnn_global: bool = False, cells: bool = False, no_c12: bool = False, episodic_scale: float = 0.0,
                 rank_classes: int = 0):
        super().__init__()
        E = lambda n: nn.Embedding(n, width)  # noqa: E731
        # per-move view of the board (direction 5 of the 2026-11-14 review, reduced): a small residual CNN reads the
        # position before each of the player's moves cnn_from .. cnn_from+cnn-1. Added to the move's token: the CNN
        # feature at the point that was played (receptive field 4*blocks+3 points across, so the layout of the rest of
        # the board - the opening - is not visible from it) and four statistics of the CNN's own move prediction (how
        # usual the played move is for the training population in this position). `cnn_global` adds two summaries
        # pooled over the whole board, which do show the opening. The move-prediction head is trained on every board.
        self.cnn_k, self.cnn_from, self.cnn_global = cnn, cnn_from, cnn_global
        if cnn:
            c = cnn_channels
            self.stem = nn.Conv2d(4, c, 3, padding=1)
            self.res = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(c, c, 3, padding=1))
                                      for _ in range(cnn_blocks)])
            self.board_norm = nn.LayerNorm((3 if cnn_global else 1) * c)
            self.board_proj = nn.Linear((3 if cnn_global else 1) * c + 4, width)
            self.policy = nn.Conv2d(c, 1, 1)
            self.register_buffer("shifts", torch.tensor([0, 2, 4, 6]), persistent=False)
        self.aux = None
        self.board = board
        if board:   # same decomposition as SeqEncoder in player_v2_seq_train.py
            self.b_cap, self.b_lib, self.b_own, self.b_opp, self.b_atari, self.b_save = E(4), E(4), E(3), E(3), E(2), E(2)
            self.c_ko, self.c_dopp, self.c_down, self.c_minopp, self.c_cut, self.c_conn, self.c_gsize = E(2), E(5), E(5), E(4), E(3), E(3), E(4)
        self.loc, self.c8, self.c12, self.nl, self.cap, self.dl, self.line = E(362), E(65536), E(131072), E(8), E(4), E(8), E(8)
        self.ro, self.rw, self.idx, self.pos, self.glob, self.ploc = E(291), E(291), E(400), E(max_moves), E(4), E(363)
        for module in self.modules():       # every lookup table, including the optional board tables (fb4_hyb missed those)
            if isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
        if cnn:     # the board token starts well below the sum of the lookup features (std about 0.09); with the default
            #         initialisation it was about five times larger and the first run (fbM_cnn, stopped) scored 0.018
            #         after one epoch where the same model without the CNN scored 0.078
            nn.init.normal_(self.board_proj.weight, std=0.005)
            nn.init.zeros_(self.board_proj.bias)
        # shared-structure view of the radius-2 pattern: the twelve points as one-hot states through a small network,
        # so that similar shapes share parameters (the lookup table treats every shape as an unrelated word)
        self.cells, self.no_c12 = cells, no_c12
        if cells:
            self.cell_in, self.cell_out = nn.Linear(48, 256), nn.Linear(256, width)
            nn.init.normal_(self.cell_out.weight, std=0.005)      # starts below the lookup features, like the board token
            nn.init.zeros_(self.cell_out.bias)
            self.register_buffer("cell_shifts", 2 * torch.arange(12), persistent=False)
        # scale of the cosine in the episodic loss (learned, as in GE2E)
        self.epi_log_scale = nn.Parameter(torch.tensor(math.log(episodic_scale))) if episodic_scale > 0 else None
        self.inorm = nn.LayerNorm(width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, classes)
        self.rank_out = nn.Linear(width, rank_classes) if rank_classes else None
        self.skip_moves = skip_moves          # hide the player's first N moves (middle-game specialist)
        # masked-move auxiliary (as in player_v2_seq_train.py): a hidden move keeps only its move number, the previous
        # move's location and its position; the model predicts where it was played
        self.mask_token = nn.Parameter(torch.zeros(width)) if mask_head else None
        self.move_head = nn.Linear(width, 361) if mask_head else None

    def board_planes(self, b, bi, ti):
        """Input planes of the boards before move ti of game bi: the mover's stones, the opponent's stones, the
        opponent's last move, ones."""
        cells = ((b["boards"][bi, ti - self.cnn_from].long()[:, :, None] >> self.shifts) & 3).reshape(len(bi), 364)[:, :361]
        planes = torch.zeros(len(bi), 4, 361, device=bi.device)
        planes[:, 0] = cells == 1
        planes[:, 1] = cells == 2
        previous = b["ploc"][bi, ti].long() - 1
        has = previous >= 0
        planes[torch.nonzero(has)[:, 0], 2, previous[has]] = 1.0
        planes[:, 3] = 1.0
        return planes.view(len(bi), 4, 19, 19)

    def board_tokens(self, b, length):
        n = b["n"].long()
        stop = min(self.cnn_from + self.cnn_k, length)
        window = torch.arange(self.cnn_from, max(stop, self.cnn_from), device=n.device)
        bi, off = torch.nonzero(window[None, :] < n[:, None], as_tuple=True)
        ti = off + self.cnn_from
        f = F.relu(self.stem(self.board_planes(b, bi, ti).contiguous(memory_format=torch.channels_last)))
        for block in self.res:
            f = F.relu(block(f).add_(f))
        flat = f.flatten(2)
        loc = b["loc"][bi, ti].long().clamp(max=360)
        local = flat.gather(2, loc[:, None, None].expand(-1, flat.shape[1], 1))[..., 0]
        policy = self.policy(f).flatten(1)
        logp = F.log_softmax(policy.detach().float(), 1)     # the population's move prediction, used as a feature only
        played = logp.gather(1, loc[:, None])[:, 0]
        top = logp.amax(1)
        entropy = -(logp.exp() * logp).sum(1)
        stats = torch.stack([played / 4.0, top / 4.0, entropy / 4.0, (played >= top).float()], 1)
        parts = [local, flat.mean(2), flat.amax(2)] if self.cnn_global else [local]
        token = self.board_proj(torch.cat([self.board_norm(torch.cat(parts, 1).float()), stats], 1).to(local.dtype))
        return bi, ti, token, policy, loc

    def embed(self, b, train: bool = False, drop: float = 0.0, hide=None, return_tokens: bool = False):
        n = b["n"].long()
        length = int(n.max().clamp(min=1))
        batch = len(n)
        ar = torch.arange(length, device=n.device)[None, :]
        pad = ar >= n[:, None]
        if self.skip_moves:
            early = ar < self.skip_moves
            pad = torch.where(((~pad & ~early).sum(1) >= 4)[:, None], pad | early, pad)
        if train and drop > 0:
            pad = pad | ((torch.rand(batch, length, device=n.device) < drop) & (ar >= 2 + self.skip_moves))
        misc = b["misc"][:, :length].long()
        rw = b["rw"][:, :length].long()
        if hide is not None:                  # the offset from a hidden move to the player's next move would reveal it
            following = hide.roll(1, 1)
            following[:, 0] = False
            rw = torch.where(following, torch.zeros_like(rw), rw)
        x = (self.loc(b["loc"][:, :length].long()) + self.c8(b["c8"][:, :length].long())
             + self.nl(misc & 7) + self.cap((misc >> 3) & 3) + self.dl((misc >> 5) & 7) + self.line((misc >> 8) & 7)
             + self.ro(b["ro"][:, :length].long()) + self.rw(rw) + self.idx(b["idx"][:, :length].long())
             + self.ploc(b["ploc"][:, :length].long()) + self.pos(ar.expand(batch, length)))
        if not self.no_c12:
            x = x + self.c12(b["c12"][:, :length].long())
        if self.cells:
            points = (b["c12raw"][:, :length].long()[..., None] >> self.cell_shifts) & 3
            x = x + self.cell_out(F.gelu(self.cell_in(F.one_hot(points, 4).flatten(2).to(x.dtype))))
        if self.board:
            code = b["bcode"][:, :length].long() & 0xFFFF
            code2 = b["bcode2"][:, :length].long() & 0xFFFF
            x = x + (self.b_save(code % 2) + self.b_atari((code // 2) % 2) + self.b_opp((code // 4) % 3) + self.b_own((code // 12) % 3)
                     + self.b_lib((code // 36) % 4) + self.b_cap((code // 144) % 4)
                     + self.c_ko(code2 % 2) + self.c_dopp((code2 // 2) % 5) + self.c_down((code2 // 10) % 5) + self.c_minopp((code2 // 50) % 4)
                     + self.c_cut((code2 // 200) % 3) + self.c_conn((code2 // 600) % 3) + self.c_gsize((code2 // 1800) % 4))
        if self.cnn_k:
            bi, ti, token, policy, target = self.board_tokens(b, length)
            x = x.index_put((bi, ti), token.to(x.dtype), accumulate=True)
            self.aux = (policy, target)
        if hide is not None:
            masked = (self.mask_token.to(x.dtype) + self.idx(b["idx"][:, :length].long()) + self.ploc(b["ploc"][:, :length].long())
                      + self.pos(ar.expand(batch, length)))
            x = torch.where(hide[..., None], masked, x)
        g = self.glob(b["black"].long() * 2 + b["hd"].clamp(max=1))[:, None, :]
        x = self.inorm(torch.cat([g, x], 1))
        pad = torch.cat([torch.zeros(batch, 1, dtype=torch.bool, device=n.device), pad], 1)
        states = self.enc(x, src_key_padding_mask=pad)
        if return_tokens:
            return self.norm(states[:, 0]), states[:, 1:]
        return self.norm(states[:, 0])

    def forward(self, b, train: bool = False, drop: float = 0.0):
        return self.out(self.embed(b, train, drop))


def take(side, index):
    return {name: value[index] for name, value in side.items()}


@torch.inference_mode()
def embed_all(net, side, count, amp, batch_size=2048):
    if net.cnn_k:
        batch_size = 256
    net.eval()
    out = []
    device = side["n"].device
    for start in range(0, count, batch_size):
        index = torch.arange(start, min(start + batch_size, count), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out.append(F.normalize(net.embed(take(side, index)).float(), dim=1).cpu().numpy())
    net.train()
    return np.concatenate(out)


def grouped_order(labels, classes: int, k: int, cap: int):
    """Order of one epoch in which consecutive games form groups of up to k games of one player: every player gives
    at most `cap` of his games (a fresh random choice each epoch; 0 = all), cut into groups of k, groups shuffled."""
    n, device = len(labels), labels.device
    order = torch.argsort(labels.double() + torch.rand(n, device=device, dtype=torch.float64))   # by player, random inside
    lab = labels[order]
    counts = torch.bincount(labels, minlength=classes)
    rank = torch.arange(n, device=device) - (torch.cumsum(counts, 0) - counts)[lab]
    if cap:
        keep = rank < cap
        order, lab, rank = order[keep], lab[keep], rank[keep]
    _, group = torch.unique(lab * 4096 + rank // k, return_inverse=True)
    key = torch.rand(int(group.max()) + 1, device=device)[group]
    return order[torch.argsort(key, stable=True)]


def episode_partition(lab):
    """Partition distinct game rows into references and queries, grouped by identity.

    Small identities with one or two rows only provide negative prototypes. The
    caller must sample without replacement so the same game cannot occupy both roles.
    """
    _, inv = torch.unique(lab, return_inverse=True)
    players = int(inv.max()) + 1
    count = torch.bincount(inv, minlength=players)
    order = torch.argsort(inv.double() + torch.rand(len(inv), device=lab.device, dtype=torch.float64))
    rank = torch.empty_like(inv)
    rank[order] = torch.arange(len(inv), device=lab.device) - (torch.cumsum(count, 0) - count)[inv[order]]
    refs = torch.where(count >= 3, 2 + (torch.rand(players, device=lab.device) * (count - 2).clamp(min=1)).long(), count)
    return inv, rank < refs[inv]


def game_subset(labels, fraction: float, seed: int):
    """Indices of a fixed random share of every player's games (rounded, at least two per player), in the original order."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.argsort(labels.double() + torch.rand(len(labels), generator=generator, dtype=torch.float64))
    lab = labels[order]
    counts = torch.bincount(labels)
    rank = torch.arange(len(lab)) - (torch.cumsum(counts, 0) - counts)[lab]
    keep = torch.clamp((counts.double() * fraction).round().long(), min=2)
    return torch.sort(order[rank < keep[lab]])[0]


def episodic_loss(summary, lab, black, shrink: float, log_scale):
    """Recognise held-out games of the players in the batch from prototypes of their other games.

    For every player with at least three games in the batch a random 2 .. n-1 of them are references and the rest are
    queries (players with fewer games only serve as wrong answers). A prototype is built exactly as the pools are
    scored: sum of the references of the query's colour plus `shrink` times the normalised sum of all references.
    Loss: cross-entropy over the players of the batch of scale * cosine(query, prototype). Returns loss, accuracy."""
    e = F.normalize(summary.float(), dim=1)
    device = e.device
    inv, is_ref = episode_partition(lab)
    players = int(inv.max()) + 1
    query = ~is_ref
    if not bool(query.any()):
        return e.sum() * 0.0, 0.0
    weighted = e * is_ref[:, None]
    pooled = F.normalize(torch.zeros(players, e.shape[1], device=device).index_add_(0, inv, weighted), dim=1)
    protos = [F.normalize(torch.zeros_like(pooled).index_add_(0, inv, weighted * (black == c)[:, None]) + shrink * pooled, dim=1)
              for c in (True, False)]
    q = e[query]
    logits = torch.where(black[query][:, None], q @ protos[0].T, q @ protos[1].T) * log_scale.exp().clamp(max=100.0)
    target = inv[query]
    return F.cross_entropy(logits, target), float((logits.argmax(1) == target).float().mean())


def leave_one_game_out_loss(summary, lab, black, shrink: float, log_scale):
    """GE2E-style loss: every game is queried against the OTHER games of its player.

    All candidate columns use batch prototypes, except the true player's column,
    whose pooled and colour-specific sums exclude that particular query game.
    The input sampler must not repeat game rows within the batch.
    """
    e = F.normalize(summary.float(), dim=1)
    _, inv = torch.unique(lab, return_inverse=True)
    players = int(inv.max()) + 1
    count = torch.bincount(inv, minlength=players)
    valid = count[inv] >= 2
    if not bool(valid.any()):
        return e.sum()*0., 0.
    total = torch.zeros(players, e.shape[1], device=e.device).index_add(0, inv, e)
    pooled = F.normalize(total, dim=1)
    by_colour = [torch.zeros_like(total).index_add(0, inv, e*(black == c)[:, None]) for c in (True, False)]
    protos = [F.normalize(v+shrink*pooled, dim=1) for v in by_colour]
    scores = torch.where(black[:, None], e@protos[0].T, e@protos[1].T).float()
    other_pooled = F.normalize(total[inv]-e, dim=1)
    other_colour = torch.where(black[:, None], by_colour[0][inv], by_colour[1][inv])-e
    positive = (e*F.normalize(other_colour+shrink*other_pooled, dim=1)).sum(1)
    scores = scores.scatter(1, inv[:, None], positive[:, None])
    logits = scores[valid]*log_scale.exp().clamp(max=100.)
    target = inv[valid]
    return F.cross_entropy(logits, target), float((logits.argmax(1) == target).float().mean())


def run(args):
    if args.batch < 1 or args.epochs < 1 or args.max_minutes <= 0:
        raise ValueError("batch, epochs and max-minutes must be positive")
    if args.pk < 0 or args.player_cap < 0 or not 0 < args.player_fraction <= 1 or not 0 < args.game_fraction <= 1:
        raise ValueError("Invalid grouped sampling configuration")
    if args.episodic < 0 or (args.episodic and (args.pk < 3 or args.epi_scale <= 0)):
        raise ValueError("Episodic training needs --pk >= 3 and a positive scale")
    if args.identity_weight < 0 or (args.identity_weight == 0 and not (args.episodic or args.rank_weight or args.mask_prob or args.cnn)):
        raise ValueError('A positive training objective is required')
    if args.no_c12 and not args.cells:
        raise ValueError("--no-c12 needs --cells")
    if args.cells and args.splice:
        raise ValueError("--cells with --splice is not supported: the raw pattern must stay aligned")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a run: {args.output}")
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp = device.type == "cuda"
    if args.memory_fraction is not None:
        if not amp or not 0 < args.memory_fraction <= 1:
            raise ValueError('A CUDA memory fraction must be in (0, 1]')
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, torch.cuda.current_device())
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    log_path = args.output / "log.jsonl"

    def log(record):
        record["minutes"] = round((time.time() - started) / 60, 2)
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

    lib = load_library(args.goseq)
    if args.cnn and (args.mask_prob > 0 or args.splice > 0):
        raise SystemExit("--cnn cannot be combined with --mask-prob (later boards show the hidden stone) or --splice")
    if args.episodic > 0 and not args.pk:
        raise SystemExit("--episodic needs --pk: without groups a batch holds almost no two games of one player")
    cnn_from = args.skip_moves if args.cnn_from is None else args.cnn_from
    if args.cnn and cnn_from + args.cnn > args.max_moves:
        raise SystemExit("--cnn-from + --cnn must not exceed --max-moves")
    data_device = torch.device("cpu") if args.cpu_data else device      # --cpu-data: the training set stays in main memory
    stream = None
    if args.stream:
        if args.board or args.cnn or args.cells or args.splice > 0 or args.player_fraction < 1 or args.game_fraction < 1:
            raise SystemExit("--stream supports the plain feature set and the whole training file only")
        stream = Stream(lib, args.data / "train.npz", args.max_moves, args.limit_train)
        stream.features(np.arange(min(2, stream.count)))             # initialise the C tables before threads use them
        train, train_meta, n_train = None, stream.meta, stream.count
    else:
        train, train_meta, n_train = side_features(lib, args.data / "train.npz", args.max_moves, data_device, args.limit_train, board=args.board,
                                                   cnn=args.cnn, cnn_from=cnn_from, cells=args.cells)
    dev, dev_meta, n_dev = side_features(lib, args.data / "dev.npz", args.max_moves, device, args.limit_dev, board=args.board,
                                         cnn=args.cnn, cnn_from=cnn_from, cells=args.cells)
    labels = torch.from_numpy(train_meta["label"].astype(np.int64)).to(device)
    rank_labels = torch.from_numpy(train_meta['rank'].astype(np.int64)).to(device) if args.rank_weight else None
    if args.player_fraction < 1.0:      # a random share of the players, all of their games (small comparisons on a CPU)
        chosen = np.random.default_rng(args.subset_seed).random(int(labels.max()) + 1) < args.player_fraction
        index = torch.nonzero(torch.from_numpy(chosen).to(device)[labels])[:, 0]
        train = take(train, index.to(data_device))
        labels = torch.unique(labels[index], return_inverse=True)[1]
        if rank_labels is not None:
            rank_labels = rank_labels[index]
        n_train = len(index)
    if args.game_fraction < 1.0:        # a fixed random share of every player's games (at least two): same players, fewer games
        index = game_subset(labels.cpu(), args.game_fraction, args.subset_seed + 1).to(device)
        train = take(train, index.to(data_device))
        labels = labels[index]
        if rank_labels is not None:
            rank_labels = rank_labels[index]
        n_train = len(index)
    classes = int(labels.max()) + 1

    def fetch(index):
        batch = take(train, index.to(data_device))
        return {k: v.to(device, non_blocking=True) for k, v in batch.items()} if args.cpu_data else batch

    def stream_batches(permutation, steps):
        """(index, batch) of every step of an epoch; the features of the next few batches are prepared by threads."""
        order = permutation.cpu().numpy()
        pending = collections.deque()
        for b in range(steps):
            while len(pending) < args.stream_ahead and b + len(pending) < steps:
                j = b + len(pending)
                pending.append(workers.submit(stream.features, order[j * args.batch:(j + 1) * args.batch]))
            batch = pending.popleft().result()
            yield permutation[b * args.batch:(b + 1) * args.batch], {k: v.to(device, non_blocking=True) for k, v in batch.items()}

    workers = concurrent.futures.ThreadPoolExecutor(args.stream_workers) if args.stream else None

    dev_colour = dev_meta["color"].astype(np.int64)
    smoke = args.limit_dev is not None      # smoke test: a slice of the development games, no harness evaluation
    pools = None if smoke else make_pools(dev_meta["player"], dev_meta["population"], args.resamples, args.pool_seed)
    selection_pools = ([p for p in pools if p['population'] == 1]
                       if args.defer_discovery and pools is not None else pools)
    net = Net(args.width, args.layers, args.heads, classes, args.max_moves, args.skip_moves, mask_head=args.mask_prob > 0, board=args.board,
              cnn=args.cnn, cnn_channels=args.cnn_channels, cnn_from=cnn_from, cnn_blocks=args.cnn_blocks, cnn_global=args.cnn_global,
              cells=args.cells, no_c12=args.no_c12, episodic_scale=args.epi_scale if args.episodic > 0 else 0.0,
              rank_classes=10 if args.rank_weight else 0).to(device)
    if args.cnn:
        net = net.to(memory_format=torch.channels_last)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        state, own = initial['model'], net.state_dict()
        reshaped = sorted(k for k, v in state.items() if k in own and own[k].shape != v.shape)
        if reshaped and not args.init_reset_mismatched:
            raise SystemExit(f"--init-checkpoint has other shapes for {reshaped}; add --init-reset-mismatched to start those afresh")
        missing, extra = net.load_state_dict({k: v for k, v in state.items() if k not in reshaped}, strict=False)
        allowed = set(reshaped) | {'epi_log_scale'} | ({'cell_in.weight', 'cell_in.bias', 'cell_out.weight', 'cell_out.bias'} if args.cells else set())
        if args.rank_weight:
            allowed |= {'rank_out.weight', 'rank_out.bias'}
        if set(missing) - allowed or extra:
            raise ValueError(f"Incompatible initial checkpoint: missing={missing}, extra={extra}")
        log({'event': 'initialized', 'checkpoint': str(args.init_checkpoint), 'new_parameters': missing})
    per_player = torch.bincount(labels, minlength=classes)
    epoch_games = int(per_player.clamp(max=args.player_cap).sum()) if args.pk and args.player_cap else n_train
    steps_per_epoch = epoch_games // args.batch
    if steps_per_epoch == 0:
        raise ValueError("Not enough training games for one batch")
    total = steps_per_epoch * args.epochs
    warm = min(args.warmup, max(total // 10, 1))
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    log({"event": "start", "device": str(device), "gpu": torch.cuda.get_device_name(0) if amp else None, "train_games": n_train,
         "games_per_epoch": epoch_games, "classes": classes, "parameters": sum(p.numel() for p in net.parameters()), "steps": total,
         "config": {k: str(v) for k, v in vars(args).items()}})
    if args.splice > 0:   # same player, same colour: first c moves of this game, the rest from another of his games
        key = labels * 2 + train["black"].long().to(device)
        order = torch.argsort(key, stable=True)
        group_count = torch.bincount(key, minlength=2 * classes)
        group_start = torch.cumsum(group_count, 0) - group_count

    def splice(batch, index):
        size = len(index)
        g = key[index]
        offset = (torch.rand(size, device=device) * group_count[g]).long().minimum(group_count[g] - 1)
        other = fetch(order[group_start[g] + offset])
        short = torch.minimum(batch["n"].long(), other["n"].long())
        use = (torch.rand(size, device=device) < args.splice) & (short > 2 * args.splice_min)
        cut = args.splice_min + (torch.rand(size, device=device) * (short - 2 * args.splice_min).clamp(min=1)).long()
        second = use[:, None] & (torch.arange(args.max_moves, device=device)[None, :] >= cut[:, None])
        out = dict(batch)
        for name in (*FIELDS, *(("bcode", "bcode2") if args.board else ())):
            out[name] = torch.where(second, other[name], batch[name])
        out["n"] = torch.where(use, other["n"], batch["n"])
        return out

    best = {"score": -1.0}
    history = []
    step = 0
    if args.init_checkpoint and not smoke and not args.final_fit:
        initial_emb = embed_all(net, dev, n_dev, amp)
        initial_result = evaluate_dev(initial_emb, dev_colour, selection_pools)
        initial_record = {'event': 'initial_eval', 'step': 0, 'epoch': 0,
                          'inner_colour': initial_result['1']['colour']['score']}
        if '0' in initial_result:
            initial_record['discovery_colour'] = initial_result['0']['colour']['score']
        log(initial_record)
        best = {'score': initial_result['1']['colour']['score'], 'step': 0, 'epoch': 0}
        save_checkpoint({'model': net.state_dict(), 'step': 0, 'epoch': 0, 'result': initial_record,
                    'config': {k: str(v) for k, v in vars(args).items()}}, args.output / 'best.pt')
        if args.save_every_epoch:
            save_checkpoint({'model': net.state_dict(), 'step': 0, 'epoch': 0, 'result': initial_record,
                             'config': {k: str(v) for k, v in vars(args).items()}}, args.output/'epoch-000.pt')
            np.save(args.output/'epoch-000-dev.npy', initial_emb.astype(np.float16))
    policy_running = 0.0
    epi_running, epi_hits = 0.0, 0.0
    net.train()
    for epoch in range(1, args.epochs + 1):
        permutation = grouped_order(labels, classes, args.pk, args.player_cap) if args.pk else torch.randperm(n_train, device=device)
        running = 0.0
        source = stream_batches(permutation, steps_per_epoch) if args.stream else None
        for b in range(steps_per_epoch):
            if args.stream:
                index, batch = next(source)
            else:
                index = permutation[b * args.batch:(b + 1) * args.batch]
                batch = fetch(index)
            if args.splice > 0:
                batch = splice(batch, index)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                if args.mask_prob > 0:
                    count = batch["n"].long()
                    span = int(count.max().clamp(min=1))
                    where = torch.arange(span, device=device)[None, :]
                    hide = (torch.rand(len(index), span, device=device) < args.mask_prob) & (where < count[:, None]) & (where >= 2 + args.skip_moves)
                    summary, states = net.embed(batch, True, args.drop, hide=hide, return_tokens=True)
                    loss = (args.identity_weight * F.cross_entropy(net.out(summary).float(), labels[index], label_smoothing=args.smooth)
                            if args.identity_weight else summary.float().sum()*0.)
                    if bool(hide.any()):
                        loss = loss + args.mask_weight * F.cross_entropy(net.move_head(states[hide]).float(), batch["loc"][:, :span].long()[hide])
                else:
                    summary = net.embed(batch, True, args.drop)
                    loss = (args.identity_weight * F.cross_entropy(net.out(summary).float(), labels[index], label_smoothing=args.smooth)
                            if args.identity_weight else summary.float().sum()*0.)
                if args.episodic > 0:
                    objective = leave_one_game_out_loss if args.episode_mode == 'leave-one-out' else episodic_loss
                    epi, hits = objective(summary, labels[index], batch["black"], args.epi_shrink, net.epi_log_scale)
                    loss = loss + args.episodic * epi
                    epi_running = 0.98 * epi_running + 0.02 * epi.item() if step else epi.item()
                    epi_hits = 0.98 * epi_hits + 0.02 * hits if step else hits
                if args.rank_weight:
                    loss = loss + args.rank_weight * F.cross_entropy(net.rank_out(summary).float(), rank_labels[index])
                if args.cnn:      # move prediction from the board alone keeps the CNN features about the position
                    policy_loss = F.cross_entropy(net.aux[0].float(), net.aux[1])
                    loss = loss + args.policy_weight * policy_loss
                    policy_running = 0.98 * policy_running + 0.02 * policy_loss.item() if step else policy_loss.item()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            running += loss.item()
            step += 1
            if not math.isfinite(running):
                raise SystemExit("loss is not finite")
            if step % args.log_every == 0:
                log({"event": "train", "step": step, "epoch": epoch, "loss": round(running / (b + 1), 4),
                     **({"policy_loss": round(policy_running, 4)} if args.cnn else {}),
                     **({"episodic_loss": round(epi_running, 4), "episodic_accuracy": round(epi_hits, 4),
                         "episodic_scale": round(float(net.epi_log_scale.detach().exp()), 2)} if args.episodic > 0 else {})})
            if (time.time() - started) / 60 > args.max_minutes:
                break
        emb = embed_all(net, dev, n_dev, amp)
        if smoke:
            assert np.isfinite(emb).all() and emb.shape == (n_dev, args.width)
            log({"event": "smoke_eval", "step": step, "epoch": epoch, "embeddings": list(emb.shape), "train_loss": round(running / max(b + 1, 1), 4)})
            save_checkpoint({"model": net.state_dict(), "step": step, "epoch": epoch, "config": {k: str(v) for k, v in vars(args).items()}},
                       args.output / "best.pt")
            if (time.time() - started) / 60 > args.max_minutes:
                break
            continue
        result = evaluate_dev(emb, dev_colour, selection_pools)
        record = {"event": "eval", "step": step, "epoch": epoch, "inner_colour": round(result["1"]["colour"]["score"], 4),
                  "inner_pooled": round(result["1"]["pooled"]["score"], 4),
                  "train_loss": round(running / max(b + 1, 1), 4)}
        if '0' in result:
            record.update(discovery_colour=round(result['0']['colour']['score'], 4),
                          discovery_pooled=round(result['0']['pooled']['score'], 4))
        log(record)
        history.append(record)
        if args.save_every_epoch:
            save_checkpoint({'model': net.state_dict(), 'step': step, 'epoch': epoch, 'result': record,
                             'config': {k: str(v) for k, v in vars(args).items()}}, args.output/f'epoch-{epoch:03d}.pt')
            np.save(args.output/f'epoch-{epoch:03d}-dev.npy', emb.astype(np.float16))
        if args.final_fit or result["1"]["colour"]["score"] > best["score"]:   # final fit: keep the last epoch, no selection
            best = {"score": result["1"]["colour"]["score"], "step": step, "epoch": epoch}
            save_checkpoint({"model": net.state_dict(), "step": step, "epoch": epoch, "result": record,
                        "config": {k: str(v) for k, v in vars(args).items()}}, args.output / "best.pt")
        if (time.time() - started) / 60 > args.max_minutes:
            log({"event": "time_limit", "step": step})
            break
    (args.output / "history.json").write_text(json.dumps(history, indent=1) + "\n")
    if smoke:
        log({"event": "smoke_done", "step": step})
        return
    saved = torch.load(args.output / "best.pt", map_location=device, weights_only=False)
    net.load_state_dict(saved["model"])
    dev_emb = embed_all(net, dev, n_dev, amp)
    np.save(args.output / "dev_embeddings.npy", dev_emb.astype(np.float16))
    final = {"best_step": saved["step"], "best_epoch": saved["epoch"], "dev": evaluate_dev(dev_emb, dev_colour, selection_pools),
             "selection": "none: last epoch of a final fit; development players were trained on, these scores are NOT held-out"
             if args.final_fit else "inner players (population 1), same-colour scoring",
             "report": "deferred until full-fusion selection" if args.defer_discovery else "discovery players (population 0)",
             "family": getattr(net, 'family_label', "B (one-side sequence recogniser, chal1/identity/seq_id.py)")}
    if (args.data / "pools.npz").exists() and not args.skip_pools:
        fixed, _, n_fixed = side_features(lib, args.data / "pools.npz", args.max_moves, device, board=args.board, cnn=args.cnn, cnn_from=cnn_from,
                                          cells=args.cells)
        np.save(args.output / "pools_embeddings.npy", embed_all(net, fixed, n_fixed, amp).astype(np.float16))
        final["pools_embedded"] = n_fixed
    final["minutes"] = round((time.time() - started) / 60, 2)
    (args.output / "results.json").write_text(json.dumps(final, indent=2) + "\n")
    log({"event": "done", "best_step": saved["step"],
         **({'discovery_colour': round(final['dev']['0']['colour']['score'], 4)} if '0' in final['dev'] else {}),
         "inner_colour": round(final["dev"]["1"]["colour"]["score"], 4)})


def make_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--goseq", type=Path, default=Path(__file__).resolve().parent / "famb" / "goseq.c")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--max-moves", type=int, default=160, help="moves of the target player per game")
    p.add_argument("--skip-moves", type=int, default=0, help="hide the target's first N moves (middle-game specialist)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--drop", type=float, default=0.15, help="probability of hiding a move during training")
    p.add_argument("--smooth", type=float, default=0.1)
    p.add_argument("--board", action="store_true", help="add the tactical board codes of player_v2_seq_board.py (needs <name>_board.npz)")
    p.add_argument("--cnn", type=int, default=0, help="read the board with a small CNN at N of the player's moves, starting at --cnn-from")
    p.add_argument("--cnn-from", type=int, help="first move read by the CNN (default: --skip-moves)")
    p.add_argument("--cnn-channels", type=int, default=32)
    p.add_argument("--cnn-blocks", type=int, default=2, help="residual blocks; the receptive field is 4*blocks+3 points across")
    p.add_argument("--cnn-global", action="store_true", help="also add summaries pooled over the whole board (they show the opening)")
    p.add_argument("--policy-weight", type=float, default=0.5, help="weight of the CNN's move-prediction loss")
    p.add_argument("--mask-prob", type=float, default=0.0, help="share of the player's moves hidden and predicted back (auxiliary objective)")
    p.add_argument("--mask-weight", type=float, default=0.5)
    p.add_argument("--splice", type=float, default=0.0, help="probability of splicing with another game of the same player and colour")
    p.add_argument("--splice-min", type=int, default=20)
    p.add_argument("--resamples", type=int, default=4)
    p.add_argument("--pool-seed", type=int, default=20261112)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--max-minutes", type=float, default=120.0)
    p.add_argument("--limit-train", type=int)
    p.add_argument("--limit-dev", type=int, help="smoke test: embed only the first N development games and skip the evaluation")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument('--memory-fraction', type=float, help='Optional CUDA allocator limit on a shared GPU')
    p.add_argument('--defer-discovery', action='store_true', help='Do not score discovery players; retain embeddings for a later frozen-fusion evaluation')
    p.add_argument('--save-every-epoch', action='store_true', help='Retain checkpoints and dev embeddings for subsequent frozen-fusion selection')
    p.add_argument("--init-checkpoint", type=Path, help="warm-start weights, with a fresh optimizer and schedule")
    p.add_argument("--init-reset-mismatched", action="store_true",
                   help="with --init-checkpoint: tensors whose shape differs (e.g. the classifier after pretraining on other players) start afresh")
    p.add_argument("--stream", action="store_true", help="keep only the move lists of the training set and compute the features of every batch on the fly (very large sets)")
    p.add_argument("--stream-workers", type=int, default=4)
    p.add_argument("--stream-ahead", type=int, default=12, help="batches prepared in advance")
    p.add_argument("--cpu-data", action="store_true", help="keep the training features in main memory and move every batch to the GPU (large outside corpora)")
    p.add_argument("--skip-pools", action="store_true")
    p.add_argument("--pk", type=int, default=0, help="games of one player per group; batches are made of such groups (0 = games drawn independently)")
    p.add_argument("--player-cap", type=int, default=0, help="with --pk: most games one player contributes to an epoch (0 = all)")
    p.add_argument("--episodic", type=float, default=0.0, help="weight of the cross-game prototype loss (needs --pk)")
    p.add_argument("--epi-shrink", type=float, default=4.0, help="weight of the pooled prototype inside the same-colour prototype, as in scoring")
    p.add_argument("--epi-scale", type=float, default=30.0, help="initial scale of the cosine in the episodic loss (learned)")
    p.add_argument("--episode-mode", choices=['split', 'leave-one-out'], default='split',
                   help="separate reference/query sets, or use every game as a query against its other games")
    p.add_argument("--rank-weight", type=float, default=0., help="source-only rank auxiliary; no rank labels are used at inference")
    p.add_argument("--identity-weight", type=float, default=1., help="weight of fixed source-ID classification; 0 leaves episodic/rank/auxiliary objectives only")
    p.add_argument("--cells", action="store_true", help="add a small network over the twelve points of the radius-2 pattern")
    p.add_argument("--no-c12", action="store_true", help="drop the radius-2 lookup table (use with --cells)")
    p.add_argument("--player-fraction", type=float, default=1.0, help="train on this random share of the players (small comparisons)")
    p.add_argument("--game-fraction", type=float, default=1.0, help="keep this fixed random share of every player's games (same players, fewer games)")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--final-fit", action="store_true", help="training data includes the development players: no checkpoint selection, keep the last epoch")
    return p


if __name__ == "__main__":
    run(make_parser().parse_args())
