#!/usr/bin/env python3
"""Pack the move lists of every HD0/HD1 training game and every scanned game into flat uint16 arrays
(bit 15 = white, low bits = x*19+y), plus the metadata the identity models need (aux.npz).

  python3 identity/pack_moves.py <out dir>
Row order of the training games: train_D, C, B, A, 1D..6D in file order, HD0/HD1 only."""
import csv, gzip, json, os, re, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
ROOT = os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = Path(f"{ROOT}/artifacts/20261111-humansl-full-budget/source/training")
A = f"{ROOT}/artifacts"; GTP = "ABCDEFGHJKLMNOPQRST"
LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
JOBS = {"cohort20": f"{A}/20261104-cohort20/games.jsonl.gz", "official": f"{A}/20261104-official-se-human/games.jsonl.gz",
        **{f"calib{i}": f"{A}/20261111-dense/calib_games/games_0{i}.jsonl.gz" for i in range(4)}}
MOVE = re.compile(r";([BW])\[([a-s]{2})\]"); HD = re.compile(r"HD\[(\d+)\]")
csv.field_size_limit(10**9)
def work(name):
    mv, ln, meta = [], [], []
    if name in LEVELS:
        with open(SRC / f"train_{name}.csv", newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                sgf = row["sgf_content"]; hd = int(HD.search(sgf).group(1))
                if hd > 1: continue
                m = np.array([((c == "W") << 15) | ((ord(l[0]) - 97) * 19 + ord(l[1]) - 97) for c, l in MOVE.findall(sgf)], dtype=np.uint16)
                mv.append(m); ln.append(len(m)); meta.append((row["player_id"], LEVELS.index(name), row["color"], hd))
    else:
        for line in gzip.open(JOBS[name], "rt"):
            g = json.loads(line)
            m = np.array([((c == "W") << 15) | (GTP.index(loc[0]) * 19 + (19 - int(loc[1:]))) for c, loc in g["moves"] if loc.lower() != "pass"], dtype=np.uint16)
            mv.append(m); ln.append(len(m)); meta.append((g["row_id"], g["player_id"], g.get("rank", "UNKNOWN"), g["color"], int(g["hd"])))
    return name, np.concatenate(mv), np.array(ln, dtype=np.int32), meta
if __name__ == "__main__":
    t = time.time(); res = {}; OUT.mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        for name, mv, ln, meta in pool.imap_unordered(work, LEVELS + list(JOBS)): res[name] = (mv, ln, meta); print(name, len(ln), len(mv), round(time.time() - t, 1), flush=True)
    np.savez(OUT / "moves_train.npz", moves=np.concatenate([res[r][0] for r in LEVELS]), lens=np.concatenate([res[r][1] for r in LEVELS]))
    np.savez(OUT / "moves_eval.npz", **{f"{n}_moves": res[n][0] for n in JOBS}, **{f"{n}_lens": res[n][1] for n in JOBS})
    tm = [m for r in LEVELS for m in res[r][2]]
    aux = {"player": np.array([m[0] for m in tm]), "rank": np.array([m[1] for m in tm], dtype=np.int8), "color": np.array([m[2] for m in tm]), "hd": np.array([m[3] for m in tm], dtype=np.int8)}
    for n in JOBS:
        em = res[n][2]
        aux.update({f"{n}_row_id": np.array([m[0] for m in em]), f"{n}_player": np.array([m[1] for m in em]), f"{n}_rank": np.array([m[2] for m in em]), f"{n}_color": np.array([m[3] for m in em]), f"{n}_hd": np.array([m[4] for m in em], dtype=np.int8)})
    np.savez(OUT / "aux.npz", **aux)
    print("done", len(tm), round(time.time() - t, 1))
