#!/usr/bin/env python3
"""Audit individual experts and fusion errors on player-disjoint pools.

Descriptions involving the true reference owner are diagnostic only. They are
never supplied to the inference-time gate.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from player_v2_seq_train import make_pools, official_score, SIZES
from evaluate_paired_sequence_objectives import zscore, average


def descriptors(data, pool, selected):
    colour = data['color'].astype(int)
    length = np.diff(data['offsets'])
    out = {k: [] for k in ['size', 'white_fraction', 'mixed_colour', 'mean_length',
                          'shortest_length', 'handicap_fraction', 'true_ref_same_colour']}
    for q in selected:
        games = pool['q_games'][pool['q_id'] == q]
        c = colour[games]
        refs = pool['support'][pool['q_owner'][q]]
        out['size'].append(len(games))
        out['white_fraction'].append(c.mean())
        out['mixed_colour'].append(c.min() != c.max())
        out['mean_length'].append(length[games].mean())
        out['shortest_length'].append(length[games].min())
        out['handicap_fraction'].append((data['hd'][games] > 0).mean())
        out['true_ref_same_colour'].append((c[:, None] == colour[refs]).mean())
    return {k: np.asarray(v) for k, v in out.items()}


def load_population(root, pop, include_hybrid=False):
    dev = np.load(root/'data/dev.npz')
    spec = json.loads((root/'weights.json').read_text()); w = spec['weights']
    pools = {(p['population'], p['resample']): p for p in make_pools(dev['player'], dev['population'], 4, 20261112)}
    human_choice = json.loads((root/'human_fusion_inner/results.json').read_text())['selected']
    entries = []
    for r in range(4):
        key = f'pop{pop}-r{r}'; p = pools[pop, r]
        rows = np.asarray(json.loads((root/'harness'/(key+'.json')).read_text())['harness_question_index'])
        h = np.load(root/'hub'/(key+'.npz')); truth = p['q_owner'][rows]
        assert np.array_equal(h['truth'], truth)
        branches = {}
        for i in range(9):
            name = Path(spec['seq_models'][i]).parent.name
            branches[name] = zscore(h[f'seq{i}_hub0.75']+1.5*h[f'lr{i}_hub0.5'])
        for k in ['token', 'base', 'pat']: branches[k] = h[k]
        raw = sum(w[k]*h[k] for k in ['token', 'base', 'pat'])
        for i in range(9): raw += w[f'seq{i}@4.0']*h[f'seq{i}_hub0.75']+w[f'lr{i}@0.1']*h[f'lr{i}_hub0.5']
        dense = np.load(root/'dense_extra'/(key+'.npz')); assert np.array_equal(dense['truth'], truth)
        branches['se_dense128'] = dense['extra']
        folder = 'human_fusion_inner' if pop == 1 else 'human_fusion_discovery'
        hz = np.load(root/folder/human_choice['model']/(key+'.npz')); assert np.array_equal(hz['truth'], truth)
        branches['human_full20'] = hz['extra']
        if include_hybrid:
            chosen = json.loads((root/'hybrid_fusion_inner/results.json').read_text())['selected']
            folder = 'hybrid_fusion_inner' if pop == 1 else 'hybrid_fusion_discovery'
            q = np.load(root/folder/chosen['model']/(key+'.npz'))
            branches['human_augmented_selected'] = zscore(q['prototype']+1.5*q['linear'])
        base = zscore(zscore(raw)+.2*branches['se_dense128'])
        entries.append({'base': base, 'branches': branches, 'truth': truth,
                        'owner': p['members'][truth], 'resample': np.full(len(rows), r),
                        'meta': descriptors(dev, p, rows)})
    names = list(entries[0]['branches'])
    assert all(list(d['branches']) == names for d in entries)
    return {'names': names, 'scores': np.concatenate([np.stack(list(d['branches'].values()), 1) for d in entries]).astype(np.float32),
            'base': np.concatenate([d['base'] for d in entries]).astype(np.float32),
            'truth': np.concatenate([d['truth'] for d in entries]), 'owner': np.concatenate([d['owner'] for d in entries]),
            'resample': np.concatenate([d['resample'] for d in entries]),
            'meta': {k: np.concatenate([d['meta'][k] for d in entries]) for k in entries[0]['meta']}}


def subsets(meta):
    n = len(meta['size']); masks = {'all': np.ones(n, bool)}
    for s in SIZES: masks[f'games={s}'] = meta['size'] == s
    masks.update(black_only=meta['white_fraction'] == 0, white_only=meta['white_fraction'] == 1,
                 mixed_colour=meta['mixed_colour'].astype(bool), handicap=meta['handicap_fraction'] > 0,
                 no_handicap=meta['handicap_fraction'] == 0)
    for low, high in [(0, 100), (100, 200), (200, 300), (300, 10000)]:
        masks[f'mean_length={low}:{high}'] = (meta['mean_length'] >= low)&(meta['mean_length'] < high)
    masks['diagnostic_only_true_ref_colour_low'] = meta['true_ref_same_colour'] < .35
    masks['diagnostic_only_true_ref_colour_high'] = meta['true_ref_same_colour'] >= .65
    return {k: v for k, v in masks.items() if v.sum() >= 30}


def audit(d):
    truth, size = d['truth'], d['meta']['size']
    base_val, base_rank = official_score(d['base'], truth)
    values, ranks = [], []
    report = {'baseline': average(base_val, size), 'questions': len(truth), 'models': {}}
    masks = subsets(d['meta'])
    for m, name in enumerate(d['names']):
        x = d['scores'][:, m]; value, rank = official_score(x, truth)
        values.append(value); ranks.append(rank)
        pred, basepred = x.argmax(1), d['base'].argmax(1)
        top = np.partition(x, -2, axis=1)[:, -2:]; gap = top.max(1)-top.min(1)
        groups = {}
        for label, keep in masks.items():
            groups[label] = {'n': int(keep.sum()), 'expert': float(value[keep].mean()),
                             'fusion': float(base_val[keep].mean()), 'gap': float((value-base_val)[keep].mean())}
        confidence = []
        for q in range(4):
            lo, hi = np.quantile(gap, [q/4, (q+1)/4]); keep = (gap >= lo)&(gap <= hi)
            disagree = keep&(pred != basepred)
            confidence.append({'quantile': q, 'margin_range': [float(lo), float(hi)], 'n': int(keep.sum()),
                               'expert_accuracy': float((rank[keep] == 1).mean()),
                               'disagree_n': int(disagree.sum()),
                               'expert_wins_disagreement': int(((rank == 1)&disagree).sum()),
                               'fusion_wins_disagreement': int(((base_rank == 1)&disagree).sum())})
        report['models'][name] = {'score': average(value, size), 'top1': float((rank == 1).mean()),
                                 'rescues_fusion_top1_errors': int(((rank == 1)&(base_rank > 1)).sum()),
                                 'fusion_destroys_expert_correct': int(((rank == 1)&(base_rank > 1)).sum()),
                                 'fusion_repairs_expert_errors': int(((rank > 1)&(base_rank == 1)).sum()),
                                 'better_rank': int((rank < base_rank).sum()), 'worse_rank': int((rank > base_rank).sum()),
                                 'expert_correct_but_fusion_outside_top5': int(((rank == 1)&(base_rank > 5)).sum()),
                                 'by_subset': groups, 'confidence': confidence}
    values, ranks = np.stack(values, 1), np.stack(ranks, 1)
    report['oracle_best_expert_or_fusion'] = average(np.maximum(values.max(1), base_val), size)
    report['fusion_top1_errors_rescuable_by_any_expert'] = int(((base_rank > 1)&(ranks.min(1) == 1)).sum())
    report['fusion_top1_errors'] = int((base_rank > 1).sum())
    report['expert_error_correlation'] = {'names': d['names'], 'matrix': np.corrcoef((ranks > 1).T).tolist()}
    report['note'] = 'Oracle is an upper bound requiring answers, not a deployable method. True-reference colour strata are diagnostic only.'
    return report


def main(a):
    a.output.mkdir(parents=True, exist_ok=True)
    for pop in a.populations:
        d = load_population(a.root, pop, include_hybrid=a.hybrid)
        report = audit(d)
        (a.output/f'population{pop}.json').write_text(json.dumps(report, indent=2)+'\n')
        print('AUDIT', pop, json.dumps({k: v for k, v in report.items() if k not in ['models', 'expert_error_correlation']}), flush=True)
        for name, r in sorted(report['models'].items(), key=lambda p: p[1]['score'], reverse=True):
            print(name, round(r['score'], 6), 'rescues', r['rescues_fusion_top1_errors'], 'repaired_by_fusion', r['fusion_repairs_expert_errors'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--populations', type=int, nargs='+', default=[1, 0])
    p.add_argument('--hybrid', action='store_true')
    main(p.parse_args())
