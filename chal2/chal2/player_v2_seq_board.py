#!/usr/bin/env python3
"""Board-aware per-move features for the sequence encoder (replays every game with captures).

For each move, from the mover's point of view:
  code = ((((cap*4 + lib)*3 + own)*3 + opp)*2 + atari)*2 + save      (0..575)
    cap    stones captured by the move: 0, 1, 2-3, 4+
    lib    liberties of the mover's group after the move: 1, 2, 3, 4+
    own    orthogonally adjacent own stones before the move: 0, 1, 2+
    opp    orthogonally adjacent opponent stones before the move: 0, 1, 2+
    atari  the move leaves an adjacent opponent group with one liberty
    save   an adjacent own group had exactly one liberty before the move
  pat  = the eight neighbours before the move, base 4 (empty, own, opponent, off-board)   (0..65535)

Second feature set (richer context):
  code2 = (((((gsize*3 + conn)*3 + cut)*4 + minopp)*5 + d_own)*5 + d_opp)*2 + ko      (0..7199)
    gsize   size of the mover's group after the move: 1, 2-3, 4-7, 8+
    conn    distinct own groups touched by the move: 0, 1, 2+
    cut     distinct opponent groups touched by the move: 0, 1, 2+
    minopp  fewest liberties among touched opponent groups that survive: none, 1, 2, 3+
    d_own   Chebyshev distance to the nearest own stone before the move: 1, 2, 3, 4-5, none within 5
    d_opp   same for the nearest opponent stone
    ko      the move captured one stone and stands alone with one liberty
  pat5  = the twelve points within Manhattan distance 2 before the move, base 4, hashed to 16 bits

Writes <name>_board.npz next to <name>.npz with uint16 arrays `code`, `pat`,
`code2` and `pat5` aligned with `tokens`. Uses numba when available (Colab); the pure-Python
fallback is only meant for small checks. `illegal` counts moves on occupied
points and zero-liberty results; both must be zero if the replay is right.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:  # pragma: no cover - local fallback
    HAVE_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda function: function

W = 21
DIAMOND_X = np.array([-2, -1, -1, -1, 0, 0, 0, 0, 1, 1, 1, 2], dtype=np.int64)
DIAMOND_Y = np.array([0, -1, 0, 1, -2, -1, 1, 2, -1, 0, 1, 0], dtype=np.int64)


@njit(cache=True)
def _libs(board, start, stamp, mark, lmark, group):
    colour = board[start]
    group[0] = start
    mark[start] = stamp
    size, head, libs = 1, 0, 0
    while head < size:
        cur = group[head]
        head += 1
        for d in (-W, W, -1, 1):
            n = cur + d
            v = board[n]
            if v == 0:
                if lmark[n] != stamp:
                    lmark[n] = stamp
                    libs += 1
            elif v == colour and mark[n] != stamp:
                mark[n] = stamp
                group[size] = n
                size += 1
    return libs, size


@njit(cache=True)
def _game(tokens, code, pat, code2, pat5, bad):
    board = np.zeros(W * W, np.int8)
    for i in range(W):
        board[i] = 3
        board[W * (W - 1) + i] = 3
        board[i * W] = 3
        board[i * W + W - 1] = 3
    mark = np.zeros(W * W, np.int32)
    lmark = np.zeros(W * W, np.int32)
    group = np.zeros(W * W, np.int32)
    stamp = 0
    for t in range(len(tokens)):
        tok = int(tokens[t])
        white = tok >= 361
        pos = tok - 361 if white else tok
        c = 2 if white else 1
        o = 3 - c
        x, y = pos // 19, pos % 19
        idx = (x + 1) * W + (y + 1)
        p5 = 0
        for k in range(12):
            xx, yy = x + DIAMOND_X[k], y + DIAMOND_Y[k]
            if xx < 0 or xx > 18 or yy < 0 or yy > 18:
                v5 = 3
            else:
                b = board[(xx + 1) * W + (yy + 1)]
                v5 = 0 if b == 0 else (1 if b == c else 2)
            p5 = p5 * 4 + v5
        d_own, d_opp = 6, 6
        for dx in range(-5, 6):
            xx = x + dx
            if xx < 0 or xx > 18:
                continue
            for dy in range(-5, 6):
                yy = y + dy
                if yy < 0 or yy > 18:
                    continue
                b = board[(xx + 1) * W + (yy + 1)]
                if b != 0:
                    dist = max(abs(dx), abs(dy))
                    if b == c:
                        if dist < d_own:
                            d_own = dist
                    elif dist < d_opp:
                        d_opp = dist
        move_start = stamp + 1
        p = 0
        for d in (-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1):
            v = board[idx + d]
            p = p * 4 + (0 if v == 0 else (3 if v == 3 else (1 if v == c else 2)))
        own, opp, save, conn = 0, 0, 0, 0
        for d in (-W, W, -1, 1):
            v = board[idx + d]
            if v == c:
                own += 1
                if mark[idx + d] < move_start:      # a group not yet visited during this move
                    stamp += 1
                    libs, size = _libs(board, idx + d, stamp, mark, lmark, group)
                    conn += 1
                    if libs == 1:
                        save = 1
            elif v == o:
                opp += 1
        if board[idx] != 0:
            bad[0] += 1
        board[idx] = c
        cap, atari, cut, minopp = 0, 0, 0, 9
        for d in (-W, W, -1, 1):
            n = idx + d
            if board[n] == o and mark[n] < move_start:
                stamp += 1
                libs, size = _libs(board, n, stamp, mark, lmark, group)
                cut += 1
                if libs == 0:
                    for j in range(size):
                        board[group[j]] = 0
                    cap += size
                else:
                    if libs == 1:
                        atari = 1
                    if libs < minopp:
                        minopp = libs
        stamp += 1
        libs, size = _libs(board, idx, stamp, mark, lmark, group)
        if libs == 0:
            bad[1] += 1
        cap_bucket = 0 if cap == 0 else (1 if cap == 1 else (2 if cap <= 3 else 3))
        lib_bucket = min(max(libs, 1), 4) - 1
        code[t] = ((((cap_bucket * 4 + lib_bucket) * 3 + min(own, 2)) * 3 + min(opp, 2)) * 2 + atari) * 2 + save
        pat[t] = p
        ko = 1 if (cap == 1 and size == 1 and libs == 1) else 0
        size_bucket = 0 if size == 1 else (1 if size <= 3 else (2 if size <= 7 else 3))
        opp_bucket = 0 if minopp == 9 else min(minopp, 3)
        own_dist = d_own - 1 if d_own <= 3 else (3 if d_own <= 5 else 4)
        opp_dist = d_opp - 1 if d_opp <= 3 else (3 if d_opp <= 5 else 4)
        code2[t] = (((((size_bucket * 3 + min(conn, 2)) * 3 + min(cut, 2)) * 4 + opp_bucket) * 5 + own_dist) * 5 + opp_dist) * 2 + ko
        pat5[t] = ((p5 * 2654435761) >> 16) & 0xFFFF


@njit(parallel=True, cache=True)
def _all(tokens, offsets, code, pat, code2, pat5, bad):
    for g in prange(len(offsets) - 1):
        a, b = offsets[g], offsets[g + 1]
        _game(tokens[a:b], code[a:b], pat[a:b], code2[a:b], pat5[a:b], bad[g])


def board_features(tokens: np.ndarray, offsets: np.ndarray):
    code = np.zeros(len(tokens), np.uint16)
    pat = np.zeros(len(tokens), np.uint16)
    code2 = np.zeros(len(tokens), np.uint16)
    pat5 = np.zeros(len(tokens), np.uint16)
    bad = np.zeros((len(offsets) - 1, 2), np.int64)
    _all(tokens, offsets, code, pat, code2, pat5, bad)
    return code, pat, code2, pat5, bad


def run(args):
    for name in args.names:
        started = time.time()
        data = np.load(args.data / f"{name}.npz")
        offsets = data["offsets"]
        games = len(offsets) - 1 if args.limit is None else min(args.limit, len(offsets) - 1)
        offsets = offsets[:games + 1]
        tokens = data["tokens"][:offsets[-1]]
        code, pat, code2, pat5, bad = board_features(tokens, offsets)
        report = {"name": name, "games": games, "moves": int(len(tokens)), "numba": HAVE_NUMBA,
                  "moves_on_occupied_points": int(bad[:, 0].sum()), "zero_liberty_results": int(bad[:, 1].sum()),
                  "games_with_any_illegal": int((bad.sum(1) > 0).sum()),
                  "capture_share": float((code // 144 > 0).mean()), "atari_share": float(((code // 2) % 2).mean()),
                  "save_share": float((code % 2).mean()), "distinct_patterns": int(len(np.unique(pat))),
                  "ko_share": float((code2 % 2).mean()), "connect_share": float(((code2 // 600) % 3 == 2).mean()),
                  "cut_share": float(((code2 // 200) % 3 == 2).mean()), "max_code2": int(code2.max()),
                  "distinct_pat5_buckets": int(len(np.unique(pat5))),
                  "seconds": round(time.time() - started, 1)}
        if args.limit is None:
            np.savez(args.data / f"{name}_board.npz", code=code, pat=pat, code2=code2, pat5=pat5)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--names", nargs="+", default=["train", "dev", "pools"])
    p.add_argument("--limit", type=int, help="only check the first N games; nothing is written")
    run(p.parse_args())
