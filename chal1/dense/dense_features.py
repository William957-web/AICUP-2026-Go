#!/usr/bin/env python3
"""Turn dense per-move scan output into per-game, per-side sufficient statistics.

For every game we keep sums and counts of a set of per-move quantities, separately for the target's own
moves and for the opponent's moves, and separately for three game phases. A question feature is then just
(sum over its games) / (count over its games), so any subset of games can be scored without re-reading moves.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dense_io import Dense, read_games

PHASES = ((0, 60), (60, 160), (160, 10_000))          # opening / middle game / endgame, by turn number
SIDES = ("own", "opp")


def per_turn_features(dense: Dense) -> tuple[np.ndarray, list[str]]:
    """Per-move quantities, [total_turns, F]. Score/winrate swings are from the mover's point of view."""
    names, columns = [], []
    profiles = [name.replace("rank_", "") for name in dense.profiles]
    logp = dense.logp.astype(np.float64)
    entropy = dense.entropy.astype(np.float64)
    for index, profile in enumerate(profiles):
        names.append(f"lp_{profile}")
        columns.append(logp[:, index])
    for index, profile in enumerate(profiles):
        names.append(f"xlp_{profile}")                    # log-prob relative to what the policy itself expects
        columns.append(logp[:, index] + entropy[:, index])
    for index, profile in enumerate(profiles):
        names.append(f"top1_{profile}")
        columns.append((dense.prank[:, index] == 0).astype(np.float64))
    for index, profile in enumerate(profiles):
        names.append(f"lrank_{profile}")
        columns.append(np.log1p(np.maximum(dense.prank[:, index], 0).astype(np.float64)))
    for index, profile in enumerate(profiles):
        names.append(f"ent_{profile}")
        columns.append(entropy[:, index])
    for index, profile in enumerate(profiles):
        names.append(f"lpmax_{profile}")
        columns.append(np.log(np.maximum(dense.pmax[:, index].astype(np.float64), 1e-6)))
    return np.column_stack(columns), names


def swing_features(dense: Dense, mover_is_black: np.ndarray, last_turn: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Change of the net's own score / winrate estimate caused by each move (mover's perspective).

    KataGo reports scoreLead and winrate for Black (reportAnalysisWinratesAs = BLACK). The value after
    move t is the value reported at turn t+1; the last move of a game has no successor and is left as NaN.
    """
    middle = min(1, len(dense.profiles) - 1)               # the middle profile (1d) as the evaluator
    sign = np.where(mover_is_black, 1.0, -1.0)
    score = dense.score[:, middle].astype(np.float64)
    winrate = dense.winrate[:, middle].astype(np.float64)
    gain = np.full(len(score), np.nan)
    wr_gain = np.full(len(score), np.nan)
    gain[:-1] = (score[1:] - score[:-1]) * sign[:-1]
    wr_gain[:-1] = (winrate[1:] - winrate[:-1]) * sign[:-1]
    gain[last_turn] = np.nan
    wr_gain[last_turn] = np.nan
    lead = score * sign                                     # how far ahead the mover is before moving
    columns = [gain, np.minimum(gain, 0.0), (gain < -2).astype(float), (gain < -5).astype(float), (gain < -10).astype(float),
               wr_gain, np.minimum(wr_gain, 0.0), (wr_gain < -0.1).astype(float), np.abs(lead), np.abs(gain)]
    names = ["gain", "loss", "loss2", "loss5", "loss10", "wrgain", "wrloss", "wrloss10", "abslead", "absgain"]
    for column in columns[2:5] + columns[7:8]:
        column[np.isnan(gain)] = np.nan
    return np.column_stack(columns), names


def turn_matrix(scan_dir: str | Path, games_path: str | Path) -> dict:
    """Per-move view of a scan: feature matrix plus who moved, in which game, at which turn."""
    dense = Dense(scan_dir)
    games = {int(game["row_id"]): game for game in read_games(games_path)}
    position, turn = dense.turn_table()
    total = int(dense.offset[-1])
    mover_is_black = np.zeros(total, dtype=bool)
    is_own = np.zeros(total, dtype=bool)
    is_pass = np.zeros(total, dtype=bool)
    for index, row_id in enumerate(dense.row_id):
        game = games[int(row_id)]
        if game["n_moves"] != dense.n_turns[index]:
            raise ValueError(f"Move count mismatch for row {row_id}")
        start = int(dense.offset[index])
        black = np.frombuffer(game["mover"].encode(), dtype=np.uint8) == ord("B")
        mover_is_black[start:start + len(black)] = black
        is_own[start:start + len(black)] = black == (game["color"] == "B")
        if game["is_pass"]:
            is_pass[start + np.array(game["is_pass"])] = True
    last_turn = dense.offset[1:] - 1
    base, base_names = per_turn_features(dense)
    swing, swing_names = swing_features(dense, mover_is_black, last_turn)
    meta = pd.DataFrame([{key: games[int(row)].get(key) for key in ("split", "rank", "player_id", "color", "hd", "n_moves")}
                         for row in dense.row_id])
    meta.insert(0, "row_id", dense.row_id.astype(np.int64))
    return {"dense": dense, "values": np.column_stack([base, swing]), "names": base_names + swing_names,
            "game": position, "turn": turn, "is_own": is_own, "is_pass": is_pass, "mover_is_black": mover_is_black,
            "valid": ~is_pass & ~np.isnan(dense.logp).any(axis=1), "meta": meta}


def game_table(scan_dir: str | Path, games_path: str | Path, moves: dict | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One row per game: metadata plus n_<side>_<phase> and s_<feature>_<side>_<phase> columns."""
    moves = moves or turn_matrix(scan_dir, games_path)
    dense, values, names = moves["dense"], moves["values"], moves["names"]
    position, turn, is_own, is_pass = moves["game"], moves["turn"], moves["is_own"], moves["is_pass"]
    total = int(dense.offset[-1])
    phase = np.zeros(total, dtype=np.int64)
    for index, (low, high) in enumerate(PHASES):
        phase[(turn >= low) & (turn < high)] = index
    cell = position * 6 + np.where(is_own, 0, 3) + phase   # 6 cells per game: side x phase
    size = len(dense.row_id) * 6
    table = {"row_id": dense.row_id.astype(np.int64)}
    valid_move = ~is_pass & ~np.isnan(dense.logp).any(axis=1)
    for feature_index, name in enumerate(names):
        column = values[:, feature_index]
        ok = valid_move & ~np.isnan(column)
        sums = np.bincount(cell[ok], weights=column[ok], minlength=size).reshape(-1, 6)
        counts = np.bincount(cell[ok], minlength=size).reshape(-1, 6).astype(np.float64)
        squares = np.bincount(cell[ok], weights=column[ok] ** 2, minlength=size).reshape(-1, 6)
        for side_index, side in enumerate(SIDES):
            for phase_index in range(3):
                table[f"s_{name}_{side}_p{phase_index}"] = sums[:, side_index * 3 + phase_index]
                table[f"n_{name}_{side}_p{phase_index}"] = counts[:, side_index * 3 + phase_index]
            table[f"q_{name}_{side}"] = squares[:, side_index * 3:side_index * 3 + 3].sum(axis=1)
    frame = pd.concat([pd.DataFrame(table), moves["meta"].drop(columns=["row_id"])], axis=1)
    # Result proxies (the SGFs carry no result): the net's own score estimate at the last analysed position, seen
    # from the target's side, and who made the last move (a resigning player is normally the one to move).
    last = dense.offset[1:] - 1
    middle = min(1, len(dense.profiles) - 1)
    target_black = (frame["color"].to_numpy() == "B")
    lead = np.where(target_black, 1.0, -1.0) * dense.score[last, middle].astype(np.float64)
    frame["g_lead"] = np.clip(np.nan_to_num(lead), -30.0, 30.0)
    frame["g_win"] = (lead > 0).astype(np.float64)
    frame["g_lastown"] = (moves["mover_is_black"][last] == target_black).astype(np.float64)
    return frame, names


def question_features(frame: pd.DataFrame, names: list[str], groups: list[np.ndarray], phases: bool = False) -> pd.DataFrame:
    """Aggregate rows of `frame` (positional indices per question) into mean-per-move features for both sides."""
    from scipy import sparse

    out = {}
    hd = frame["hd"].to_numpy().astype(float)
    black = (frame["color"].to_numpy() == "B").astype(float)
    indices = np.concatenate(groups)
    pointer = np.concatenate([[0], np.cumsum([len(g) for g in groups])])
    pick = sparse.csr_matrix((np.ones(len(indices)), indices, pointer), shape=(len(groups), len(frame)))
    for name in names:
        for side in SIDES:
            phase_sums = [pick @ frame[f"s_{name}_{side}_p{k}"].to_numpy() for k in range(3)]
            phase_counts = [pick @ frame[f"n_{name}_{side}_p{k}"].to_numpy() for k in range(3)]
            out[f"{name}_{side}"] = sum(phase_sums) / np.maximum(sum(phase_counts), 1.0)
            if phases:
                for k in range(3):
                    out[f"{name}_{side}_p{k}"] = phase_sums[k] / np.maximum(phase_counts[k], 1.0)
    out["hd1"] = (pick @ hd) / np.maximum(pick @ np.ones(len(frame)), 1.0)
    out["black"] = np.array([black[g[0]] for g in groups])
    # In an HD1 game the weaker player takes Black: for a Black target the opponents are stronger, for White weaker.
    out["hd1_signed"] = out["hd1"] * np.where(out["black"] > 0.5, 1.0, -1.0)
    out["n_games"] = np.array([len(g) for g in groups], dtype=float)
    for column in ("g_lead", "g_win", "g_lastown"):
        if column in frame.columns:
            out[column] = (pick @ frame[column].to_numpy()) / out["n_games"]
    return pd.DataFrame(out)


def merged_game_table(scan_dir: str | Path, games_path: str | Path, main_scan_dir: str | Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    """HumanSL game table, optionally joined with a strong-net ("main") scan of the same games.

    Strong-net quantities keep their own names: lp_main, top1_main, ... for the policy, and mgain, mloss,
    mloss2, ... for the score / winrate swings (the HumanSL net's own swings stay gain, loss, ...).
    """
    frame, names = game_table(scan_dir, games_path)
    if main_scan_dir is None:
        return frame, names
    main, main_names = game_table(main_scan_dir, games_path)
    rename, new_names = {}, []
    for name in main_names:
        new = name if name.endswith("_main") else "m" + name
        new_names.append(new)
        for column in main.columns:
            for prefix in ("s_", "n_", "q_"):
                if column.startswith(f"{prefix}{name}_o"):          # _own / _opp follow the feature name
                    rename[column] = f"{prefix}{new}_o" + column[len(f"{prefix}{name}_o"):]
    main = main.rename(columns=rename)
    keep = ["row_id"] + [column for column in main.columns
                         if column[:2] in ("s_", "n_", "q_") and ("_own" in column or "_opp" in column)]
    merged = frame.merge(main[keep], on="row_id", how="inner")
    if len(merged) != len(frame):
        raise ValueError(f"Strong-net scan covers {len(merged)} of {len(frame)} games")
    return merged, names + new_names
