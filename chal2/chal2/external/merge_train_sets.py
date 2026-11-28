#!/usr/bin/env python3
"""Join the official training set with an outside one into a single train.npz (labels of the second set are shifted).

  python3 merge_train_sets.py --first official/train.npz --second ogs_train.npz --output joint/train.npz
      [--max-players N --min-games G --max-games C --seed S]     (selection inside the SECOND set only)
The official set comes first and keeps its labels 0..K-1, so its players can still be found; `source` is 0 for the
first set and 1 for the second. Ranks of the second set are 255 (unknown): do not use --rank-weight with the result.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def symmetries():
    """sym[k, point] = image of point = x*19+y under the k-th of the eight board symmetries."""
    x, y = np.divmod(np.arange(361), 19)
    images = [(x, y), (18 - x, y), (x, 18 - y), (18 - x, 18 - y), (y, x), (18 - y, x), (y, 18 - x), (18 - y, 18 - x)]
    return np.stack([u * 19 + v for u, v in images]).astype(np.int64)


def orient(tokens2, lengths, first, depth=6):
    """Turn every game of the second set by the board symmetry under which its first `depth` moves are most usual for
    the FIRST set (product of the first set's per-move point frequencies). The official games follow a strong
    convention (first move in the upper right for 79% of them); games of other servers are spread over the corners.
    Only the orientation changes, the game itself does not."""
    sym = symmetries()
    off1 = first["offsets"].astype(np.int64)
    usable = np.flatnonzero(np.diff(off1) >= depth)
    logfreq = np.zeros((depth, 361))
    for k in range(depth):
        count = np.bincount(first["tokens"][off1[usable] + k].astype(np.int64) % 361, minlength=361) + 1.0
        logfreq[k] = np.log(count / count.sum())
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    counts = np.zeros(8, np.int64)
    for a in range(0, len(lengths), 50000):                      # in pieces: the whole set as int64 would need gigabytes
        b = min(a + 50000, len(lengths))
        n, st = lengths[a:b], starts[a:b]
        score = np.zeros((b - a, 8))
        for k in range(depth):
            has = n > k
            point = tokens2[st[has] + k].astype(np.int64) % 361
            score[has] += logfreq[k][sym[:, point]].T
        choice = score.argmax(1)
        counts += np.bincount(choice, minlength=8)
        lo, hi = st[0], st[-1] + n[-1]
        value = tokens2[lo:hi].astype(np.int64)
        tokens2[lo:hi] = (sym[np.repeat(choice, n), value % 361] + 361 * (value >= 361)).astype(np.uint16)
    return tokens2, counts


def run(a):
    first, second = np.load(a.first), np.load(a.second)
    label2, off2 = second["label"].astype(np.int64), second["offsets"]
    count = np.bincount(label2)
    rng = np.random.default_rng(a.seed)
    eligible = np.flatnonzero(count >= a.min_games)
    if a.max_players and len(eligible) > a.max_players:
        eligible = np.sort(rng.choice(eligible, a.max_players, replace=False))
    keep_player = np.zeros(len(count), bool); keep_player[eligible] = True
    rows = np.flatnonzero(keep_player[label2])
    if a.max_games:                                   # at most C games per kept player (random)
        order = rows[np.lexsort((rng.random(len(rows)), label2[rows]))]
        lab = label2[order]
        start = np.r_[0, np.flatnonzero(lab[1:] != lab[:-1]) + 1]
        rank = np.arange(len(lab)) - np.repeat(start, np.diff(np.r_[start, len(lab)]))
        rows = np.sort(order[rank < a.max_games])
    lengths = (off2[rows + 1] - off2[rows]).astype(np.int64)
    tokens2 = np.empty(int(lengths.sum()), np.uint16)
    source = second["tokens"]                         # read once: indexing the npz object reloads the array every time
    position = 0
    for r, n in zip(rows, lengths):
        tokens2[position:position + n] = source[off2[r]:off2[r] + n]; position += n
    turned = None
    if a.orient:
        tokens2, turned = orient(tokens2, lengths, first)
    if a.symmetry:                                    # one fixed board symmetry for the whole second set (mirror-image "players")
        table = symmetries()[a.symmetry]
        for lo in range(0, len(tokens2), 1 << 24):
            value = tokens2[lo:lo + (1 << 24)].astype(np.int64)
            tokens2[lo:lo + (1 << 24)] = (table[value % 361] + 361 * (value >= 361)).astype(np.uint16)
    relabel = np.full(len(count), -1, np.int64); relabel[eligible] = np.arange(len(eligible))
    k = 0 if a.same_labels else int(first["label"].max()) + 1     # --same-labels: the second set already uses the first set's classes
    if a.same_labels:
        relabel = np.arange(len(count), dtype=np.int64)
    offsets = np.r_[first["offsets"], first["offsets"][-1] + np.cumsum(lengths)].astype(np.int64)
    out = {"tokens": np.concatenate([first["tokens"], tokens2]), "offsets": offsets,
           "label": np.r_[first["label"].astype(np.int64), k + relabel[label2[rows]]].astype(np.int32),
           "color": np.r_[first["color"], second["color"][rows]].astype(np.uint8),
           "hd": np.r_[first["hd"], second["hd"][rows]].astype(np.uint8),
           "rank": np.r_[first["rank"], second["rank"][rows] if a.same_labels else np.full(len(rows), 255)].astype(np.uint8),
           "source": np.r_[np.zeros(len(first["label"])), np.ones(len(rows))].astype(np.uint8)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.output, **out)
    report = {"first_games": int(len(first["label"])), "first_players": int(first["label"].max()) + 1, "second_games": int(len(rows)), "second_players": int(len(eligible)),
              "games": int(len(out["label"])), "players": int(out["label"].max()) + 1, "tokens": int(offsets[-1]),
              "second_set_turned_by_symmetry": None if turned is None else turned.tolist()}
    Path(str(a.output) + ".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=Path, required=True); p.add_argument("--second", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-players", type=int, default=0); p.add_argument("--min-games", type=int, default=20)
    p.add_argument("--max-games", type=int, default=0); p.add_argument("--seed", type=int, default=20261118)
    p.add_argument("--same-labels", action="store_true", help="the second set is labelled with the first set's classes (extra rows of the same players)")
    p.add_argument("--symmetry", type=int, default=0, help="apply board symmetry 1..7 to every game of the second set (7 = mirror in the anti-diagonal, which keeps the upper-right opening corner)")
    p.add_argument("--orient", action="store_true", help="turn every game of the second set into the orientation that is most usual in the first set")
    run(p.parse_args())
