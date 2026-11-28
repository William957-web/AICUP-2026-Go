#!/usr/bin/env python3
"""Does the v11 stack gain from an encoder that was never tested as a replacement?  (2026-11-18, CPU only)

Audit finding: `fbE_proto_ft` (the cross-game fine-tune of `fb5_hyb_mask`; alone inner / discovery 0.6357 / 0.6750
against 0.6232 / 0.6605) was only ever added BESIDE its parent in a fixed-weight fusion and is not in v11. Here it is
tested inside the v11 stack machinery (review/conditional_fusion.py, unchanged): same 15 experts, same v10 anchor, same
player-grouped four folds on inner players, same regularisation (0.03) and blend (1.0).

  control   the v11 stack (must reproduce inner OOF 0.7246661)
  add       the new encoder as a 16th expert
  swap      the new encoder replaces its parent inside the anchor (v7 weights unchanged) and as an expert

The new expert is scored exactly like the others (same-colour prototype + 1.5 x per-pool logistic head, hub corrected
with 12,000 games of the other development population). Selection uses inner players only; the discovery players are
scored once for the variant chosen on inner. Everything needed is already on this machine; nothing is written except
a small cache in --work and the result json.

  nice -n 19 python3 chal2/review/stack_add_expert_local.py --work <dir> [--new fbE_proto_ft --parent fb5_hyb_mask]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "review"))
from player_v2_seq_train import make_pools, official_score  # noqa: E402
from evaluate_paired_sequence_objectives import average, paired, score_branch, unit, zscore  # noqa: E402
from model_specialization import descriptors  # noqa: E402
from conditional_fusion import fit, predict, visible_features  # noqa: E402

H = R / "review/out/human-20261117"
P = R / "artifacts/v2-20261111/seq-pilot"
EMBEDDINGS = P          # folder that holds <encoder>/dev_embeddings.npy (--embeddings)


def build_root(target: Path):
    """The folder layout the teammate staged on the workstation, rebuilt here from links to the local originals."""
    for name, item in json.loads((H / "evaluation_inputs.json").read_text()).items():
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(item["source"])
    links = {"data/dev.npz": R / "artifacts/v2-20261111/seq-data/dev.npz"}
    for folder in ("human_fusion_inner", "human_fusion_discovery", "hybrid_fusion_inner", "hybrid_fusion_discovery"):
        links[folder] = H / folder
    for name, src in links.items():
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.symlink_to(src)
    return target


def expert_scale(name, matrix):
    """Experts are z-scored per question, like every v11 expert.  Names starting with `raw_` are log-likelihood ratios
    whose size means something (a question with strong table evidence should count more): rows are only centred and
    the whole pool is divided by one number (its standard deviation)."""
    if not name.startswith("raw_"):
        return zscore(matrix)
    centred = matrix - matrix.mean(1, keepdims=True)
    return centred / max(float(centred.std()), 1e-12)


def new_branches(root, work, name, pop, dev, pools, threads):
    """prototype / linear matrices of the new encoder for the four pools of one population (cached)."""
    out = {}
    colour = dev["color"].astype(int)
    emb = None
    for r in range(4):
        key = f"pop{pop}-r{r}"
        cache = work / f"{name}-{key}.npz"
        if cache.exists():
            with np.load(cache) as z:
                out[key] = {k: z[k] for k in ("prototype", "linear", "truth")}
            continue
        if emb is None:
            emb = unit(np.load(EMBEDDINGS / name / "dev_embeddings.npy").astype(np.float64))
        p = pools[pop, r]
        rows = np.asarray(json.loads((root / "harness" / (key + ".json")).read_text())["harness_question_index"])
        eligible = np.flatnonzero(dev["population"][dev["player"]] != pop)
        cohort = np.random.default_rng(20261115 + 10 * pop + r).choice(eligible, 12000, replace=False)
        started = time.time()
        branch, _ = score_branch(emb, colour, p, rows, cohort, torch.device("cpu"))
        np.savez(cache, prototype=branch["prototype"].astype(np.float32), linear=branch["linear"].astype(np.float32),
                 truth=p["q_owner"][rows])
        with np.load(cache) as z:
            out[key] = {k: z[k] for k in ("prototype", "linear", "truth")}
        print(key, name, f"scored in {time.time() - started:.0f}s", flush=True)
    return out


def load(root, pop, dev, pools, new=None, parent=None, mode="control", extra=None):
    """model_specialization.load_population with an optional extra expert (`add`) or a replaced parent (`swap`);
    `extra` = {name: branches} are further encoders appended as experts (anchor unchanged)."""
    spec = json.loads((root / "weights.json").read_text()); w = spec["weights"]
    human = json.loads((root / "human_fusion_inner/results.json").read_text())["selected"]
    hybrid = json.loads((root / "hybrid_fusion_inner/results.json").read_text())["selected"]
    names9 = [Path(spec["seq_models"][i]).parent.name for i in range(9)]
    entries = []
    for r in range(4):
        key = f"pop{pop}-r{r}"; p = pools[pop, r]
        rows = np.asarray(json.loads((root / "harness" / (key + ".json")).read_text())["harness_question_index"])
        h = np.load(root / "hub" / (key + ".npz")); truth = p["q_owner"][rows]
        assert np.array_equal(h["truth"], truth)
        branches = {}
        raw = sum(w[k] * h[k] for k in ("token", "base", "pat"))
        for i, name in enumerate(names9):
            proto, linear = h[f"seq{i}_hub0.75"], h[f"lr{i}_hub0.5"]
            if mode == "swap" and name == parent:
                assert np.array_equal(new[key]["truth"], truth)
                proto, linear, name = new[key]["prototype"], new[key]["linear"], f"{new['name']}(for {parent})"
            branches[name] = zscore(proto + 1.5 * linear)
            raw = raw + w[f"seq{i}@4.0"] * proto + w[f"lr{i}@0.1"] * linear
        for k in ("token", "base", "pat"):
            branches[k] = h[k]
        dense = np.load(root / "dense_extra" / (key + ".npz")); assert np.array_equal(dense["truth"], truth)
        branches["se_dense128"] = dense["extra"]
        folder = "human_fusion_inner" if pop == 1 else "human_fusion_discovery"
        hz = np.load(root / folder / human["model"] / (key + ".npz")); assert np.array_equal(hz["truth"], truth)
        branches["human_full20"] = hz["extra"]
        folder = "hybrid_fusion_inner" if pop == 1 else "hybrid_fusion_discovery"
        q = np.load(root / folder / hybrid["model"] / (key + ".npz"))
        branches["human_augmented_selected"] = zscore(q["prototype"] + 1.5 * q["linear"])
        if mode == "add":
            assert np.array_equal(new[key]["truth"], truth)
            branches[new["name"]] = zscore(new[key]["prototype"] + 1.5 * new[key]["linear"])
        for name, item in (extra or {}).items():
            assert np.array_equal(item[key]["truth"], truth)
            branches[name] = expert_scale(name, item[key]["prototype"] + 1.5 * item[key]["linear"])
        entries.append({"base": zscore(zscore(raw) + .2 * branches["se_dense128"]), "branches": branches, "truth": truth,
                        "owner": p["members"][truth], "resample": np.full(len(rows), r), "meta": descriptors(dev, p, rows)})
    names = list(entries[0]["branches"])
    return {"names": names, "scores": np.concatenate([np.stack(list(d["branches"].values()), 1) for d in entries]).astype(np.float32),
            "base": np.concatenate([d["base"] for d in entries]).astype(np.float32),
            "truth": np.concatenate([d["truth"] for d in entries]), "owner": np.concatenate([d["owner"] for d in entries]),
            "resample": np.concatenate([d["resample"] for d in entries]),
            "meta": {k: np.concatenate([d["meta"][k] for d in entries]) for k in entries[0]["meta"]}}


def out_of_fold(data, reg):
    owners = data["owner"]
    shuffled = np.random.default_rng(20261117).permutation(np.unique(owners))     # the v11 folds
    fold_of = {int(p): i % 4 for i, p in enumerate(shuffled)}
    folds = np.array([fold_of[int(p)] for p in owners])
    raw, _ = visible_features(data, False)
    oof = np.empty_like(data["base"])
    for f in range(4):
        train, valid = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        assert not set(owners[train]) & set(owners[valid])
        oof[valid] = predict(data, raw, fit(data, raw, train, reg, "cpu"))[valid]
    return oof


def run(a):
    global EMBEDDINGS
    torch.set_num_threads(a.threads)
    a.work.mkdir(parents=True, exist_ok=True)
    if a.embeddings:
        EMBEDDINGS = a.embeddings
    root = a.root if a.root else build_root(a.work / "root")
    dev = np.load(root / "data/dev.npz")
    pools = {(p["population"], p["resample"]): p for p in make_pools(dev["player"], dev["population"], 4, 20261112)}
    result = {"new": a.new, "parent": a.parent, "regularization": a.reg, "selection": "inner out-of-fold only"}
    new1 = new_branches(root, a.work, a.new, 1, dev, pools, a.threads); new1["name"] = a.new
    inner = {m: load(root, 1, dev, pools, new1, a.parent, m) for m in ("control", "add", "swap")}
    size, owner, truth = inner["control"]["meta"]["size"], inner["control"]["owner"], inner["control"]["truth"]
    values = {}
    for mode, data in inner.items():
        assert np.array_equal(data["truth"], truth)
        values[mode] = official_score(out_of_fold(data, a.reg), truth)[0]
        print(f"inner OOF {mode:8s} {average(values[mode], size):.6f}", flush=True)
    result["inner_oof"] = {m: average(v, size) for m, v in values.items()}
    result["inner_gain_vs_control"] = {m: paired(values["control"], values[m], size, owner) for m in ("add", "swap")}
    result["inner_anchor_only"] = {m: average(official_score(inner[m]["base"], truth)[0], size) for m in inner}
    best = max(("add", "swap"), key=lambda m: result["inner_oof"][m])
    result["chosen_on_inner"] = best
    for m in ("add", "swap"):
        g = result["inner_gain_vs_control"][m]
        print(f"inner {m:5s} gain {g['gain']:+.5f}  CI {g['gain_ci95_by_player']}  by size {g['by_size']}", flush=True)
    if a.discovery:
        new0 = new_branches(root, a.work, a.new, 0, dev, pools, a.threads); new0["name"] = a.new
        report = {}
        for mode in ("control", best):
            fitted = fit(inner[mode], visible_features(inner[mode], False)[0], np.arange(len(truth)), a.reg, "cpu")
            d0 = load(root, 0, dev, pools, new0, a.parent, mode)
            assert not set(d0["owner"]) & set(owner)
            report[mode] = (official_score(predict(d0, visible_features(d0, False)[0], fitted), d0["truth"])[0], d0)
        v0, d0 = report["control"]; v1, _ = report[best]
        result["discovery"] = paired(v0, v1, d0["meta"]["size"], d0["owner"])
        result["discovery_pool_gains"] = [float((v1 - v0)[d0["resample"] == r].mean()) for r in range(4)]
        print("discovery", best, json.dumps(result["discovery"]), result["discovery_pool_gains"], flush=True)
    if a.extra:
        # One enlarged stack, declared before looking: the swap plus every listed encoder as a further expert. The
        # regularisation is the only choice (inner out-of-fold); discovery is scored once for that choice.
        extra1 = {n: new_branches(root, a.work, n, 1, dev, pools, a.threads) for n in a.extra}
        big = load(root, 1, dev, pools, new1, a.parent, "swap", extra1)
        grid = {}
        for reg in a.extra_regs:
            v = official_score(out_of_fold(big, reg), truth)[0]
            grid[reg] = v
            print(f"inner OOF swap+{len(a.extra)} extra, reg {reg}: {average(v, size):.6f}", flush=True)
        reg = max(grid, key=lambda r: average(grid[r], size))
        result["enlarged"] = {"extra": a.extra, "inner_oof_by_reg": {str(r): average(v, size) for r, v in grid.items()}, "chosen_reg": reg,
                              "inner_gain_vs_control": paired(values["control"], grid[reg], size, owner),
                              "inner_gain_vs_swap": paired(values["swap"], grid[reg], size, owner)}
        print("inner enlarged vs control", json.dumps(result["enlarged"]["inner_gain_vs_control"]), flush=True)
        print("inner enlarged vs swap   ", json.dumps(result["enlarged"]["inner_gain_vs_swap"]), flush=True)
        fitted = fit(big, visible_features(big, False)[0], np.arange(len(truth)), reg, "cpu")
        result["enlarged"]["weights_over_temperature"] = {n: round(float(c[0] / fitted["temperature"]), 4)
                                                          for n, c in zip(big["names"], fitted["coefficients"])}
        if a.discovery:
            new0 = new_branches(root, a.work, a.new, 0, dev, pools, a.threads); new0["name"] = a.new
            extra0 = {n: new_branches(root, a.work, n, 0, dev, pools, a.threads) for n in a.extra}
            d0 = load(root, 0, dev, pools, new0, a.parent, "swap", extra0)
            vbig = official_score(predict(d0, visible_features(d0, False)[0], fitted), d0["truth"])[0]
            c0 = load(root, 0, dev, pools)
            fc = fit(inner["control"], visible_features(inner["control"], False)[0], np.arange(len(truth)), a.reg, "cpu")
            vc = official_score(predict(c0, visible_features(c0, False)[0], fc), c0["truth"])[0]
            result["enlarged"]["discovery_vs_control"] = paired(vc, vbig, d0["meta"]["size"], d0["owner"])
            result["enlarged"]["discovery_pool_gains"] = [float((vbig - vc)[d0["resample"] == r].mean()) for r in range(4)]
            print("discovery enlarged vs control", json.dumps(result["enlarged"]["discovery_vs_control"]),
                  result["enlarged"]["discovery_pool_gains"], flush=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print("saved", a.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True, help="scratch folder for the link tree and the small score cache")
    p.add_argument("--output", type=Path, default=R / "review/out/stack_add_expert_20261118.json")
    p.add_argument("--new", default="fbE_proto_ft")
    p.add_argument("--parent", default="fb5_hyb_mask")
    p.add_argument("--reg", type=float, default=.03)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--extra", nargs="*", default=[], help="further encoders (folders under seq-pilot) appended as experts in one enlarged stack")
    p.add_argument("--extra-regs", type=float, nargs="+", default=[.03, .1, .3])
    p.add_argument("--root", type=Path, help="an existing folder with the stack inputs in the staged layout (instead of building links)")
    p.add_argument("--embeddings", type=Path, help="folder with <encoder>/dev_embeddings.npy for --new and --extra (default: seq-pilot)")
    p.add_argument("--discovery", action="store_true", help="also score the discovery players for the variant chosen on inner")
    run(p.parse_args())
