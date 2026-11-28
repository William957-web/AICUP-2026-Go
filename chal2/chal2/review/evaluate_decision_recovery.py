#!/usr/bin/env python3
"""Reproduce the archived v14d proxy; screen frozen decision-kernel additions.

Both player populations are reused development data. This cannot establish a
gain over v14l, whose latest weights and expert caches are not recovered yet.
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stack_add_expert_local as base
from conditional_fusion import fit, predict, visible_features
from evaluate_paired_sequence_objectives import average, paired, sha, zscore
from player_v2_seq_train import make_pools, official_score


def save_json(path, value):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def save_npz(path, **data):
    temp = path.with_suffix('.partial')
    with temp.open('wb') as f:
        np.savez(f, **data)
    temp.replace(path)


def value(data, score):
    return average(official_score(score, data['truth'])[0], data['meta']['size'])


def grouped_oof(data, reg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    owners = data['owner']
    shuffled = np.random.default_rng(20261117).permutation(np.unique(owners))
    fold_of = {int(p): i % 4 for i, p in enumerate(shuffled)}
    folds = np.array([fold_of[int(p)] for p in owners])
    raw, _ = visible_features(data, False)
    result = np.empty_like(data['base'])
    for f in range(4):
        path = folder/f'fold{f}.npz'
        train, valid = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        assert not set(owners[train]) & set(owners[valid])
        if path.exists():
            with np.load(path) as z:
                assert np.array_equal(z['rows'], valid)
                result[valid] = z['scores']
        else:
            started = time.monotonic()
            model = fit(data, raw, train, reg, 'cpu')
            result[valid] = predict(data, raw, model)[valid]
            save_npz(path, rows=valid, scores=result[valid])
            print('FOLD', str(folder), f, round(time.monotonic()-started, 1), flush=True)
    return result


def fit_all(data, reg, path):
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    raw, _ = visible_features(data, False)
    model = fit(data, raw, np.arange(len(data['truth'])), reg, 'cpu')
    save_npz(path, **model)
    return model


def load_baseline(root, output):
    recovered = root/'recovered_v14d'
    assert json.loads((recovered/'transfer_verified.json').read_text())['status'] == 'verified'
    add = json.loads((root/'baseline_expected.json').read_text())['add']
    dev = np.load(recovered/'stack_root/data/dev.npz')
    pools = {(p['population'], p['resample']): p for p in make_pools(dev['player'], dev['population'], 4, 20261112)}
    data = {}
    for pop in (1, 0):
        cache = output/f'baseline_pop{pop}.npz'
        if cache.exists():
            with np.load(cache) as z:
                data[pop] = {k: z[k] for k in ('scores', 'base', 'truth', 'owner', 'resample')}
                data[pop]['names'] = z['names'].tolist()
                data[pop]['meta'] = {k[5:]: z[k] for k in z.files if k.startswith('meta_')}
        else:
            extra = {n: base.new_branches(recovered/'stack_root', recovered/'stack_work', n, pop, dev, pools, 2) for n in add}
            d = base.load(recovered/'stack_root', pop, dev, pools, extra=extra)
            save_npz(cache, **{k: d[k] for k in d if k != 'meta'}, **{'meta_'+k: v for k, v in d['meta'].items()})
            data[pop] = d
        print('BASELINE_DATA', pop, data[pop]['scores'].shape, flush=True)
    assert data[1]['names'] == data[0]['names']
    assert not set(data[1]['owner']) & set(data[0]['owner'])
    return data


def baseline(root, output, data):
    folder = output/'baseline'
    folder.mkdir(exist_ok=True)
    if (folder/'verified.json').exists():
        return {k: v for k, v in np.load(folder/'scores.npz').items()}
    expected = json.loads((root/'baseline_expected.json').read_text())
    scores, models = {}, {}
    for pop in (1, 0):
        scores[f'pop{pop}_oof'] = grouped_oof(data[pop], .0003, folder/f'pop{pop}')
        models[pop] = fit_all(data[pop], .0003, folder/f'model{pop}.npz')
    for pop in (1, 0):
        scores[f'pop{pop}_cross'] = predict(data[pop], visible_features(data[pop], False)[0], models[1-pop])
    measured = {k: value(data[int(k[3])], score) for k, score in scores.items()}
    target = {'pop1_oof': expected['swap_roles']['inner_out_of_fold'],
              'pop1_cross': expected['swap_roles']['inner_scored_by_discovery_fit'],
              'pop0_oof': expected['swap_roles']['discovery_out_of_fold'],
              'pop0_cross': expected['discovery']['after']}
    errors = {k: abs(measured[k]-target[k]) for k in target}
    save_npz(folder/'scores.npz', **scores)
    report = {'measured': measured, 'archived': target, 'absolute_error': errors,
              'status': 'verified' if max(errors.values()) < 1e-6 else 'mismatch'}
    save_json(folder/'reproduction.json', report)
    print('BASELINE_REPRODUCTION', json.dumps(report), flush=True)
    assert report['status'] == 'verified', 'Stop: archived v14d did not reproduce.'
    save_json(folder/'verified.json', report)
    return scores


def with_channel(data, cache_root, name, pop):
    d = dict(data)
    matrices = []
    for r in range(4):
        with np.load(cache_root/f'{name}-pop{pop}-r{r}.npz') as z:
            rows = data['resample'] == r
            assert np.array_equal(data['truth'][rows], z['truth'])
            matrices.append(zscore(z['prototype']+1.5*z['linear']))
    d['names'] = data['names']+[name]
    d['scores'] = np.concatenate([data['scores'], np.concatenate(matrices)[:, None]], axis=1).astype(np.float32)
    return d


def screen(root, output, data, baseline_scores):
    cache = root/'decision_scores'
    channels = ['main_context05', 'main_context10', 'human_context05', 'human_context10', 'main_global', 'human_global']
    rows = []
    for name in channels:
        d = with_channel(data[1], cache, name, 1)
        for reg in (.0003, .001):
            folder = output/f'{name}_reg{reg}'
            score = grouped_oof(d, reg, folder/'inner')
            save_npz(folder/'inner_scores.npz', scores=score)
            row = {'name': name, 'reg': reg, 'inner_oof': value(d, score),
                   'vs_baseline': paired(official_score(baseline_scores['pop1_oof'], d['truth'])[0],
                                         official_score(score, d['truth'])[0], d['meta']['size'], d['owner'])}
            rows.append(row)
            save_json(output/'inner_trials.json', rows)
            print('INNER_TRIAL', json.dumps(row), flush=True)
    candidates = [r for r in rows if '_context' in r['name']]
    controls = [r for r in rows if r['name'].endswith('_global')]
    selected = max(candidates, key=lambda r: r['inner_oof'])
    control = max(controls, key=lambda r: r['inner_oof'])
    selection = {'candidate': selected, 'global_control': control, 'selection_population': 1,
                 'both_populations_previously_reused': True, 'no_official_labels': True}
    # Freeze the selection on disk before any discovery candidate evaluation.
    save_json(output/'selection.json', selection)
    results = {'selection': selection, 'baseline': json.loads((output/'baseline/verified.json').read_text())}
    scored = {}
    for role, row in [('candidate', selected), ('global_control', control)]:
        name, reg = row['name'], row['reg']
        folder = output/f'{name}_reg{reg}'
        d = {p: with_channel(data[p], cache, name, p) for p in (1, 0)}
        f1 = fit_all(d[1], reg, folder/'model_inner.npz')
        f0 = fit_all(d[0], reg, folder/'model_disc.npz')
        score = {'pop1_oof': np.load(folder/'inner_scores.npz')['scores'],
                 'pop0_oof': grouped_oof(d[0], reg, folder/'discovery'),
                 'pop0_cross': predict(d[0], visible_features(d[0], False)[0], f1),
                 'pop1_cross': predict(d[1], visible_features(d[1], False)[0], f0)}
        save_npz(folder/'four_scores.npz', **score)
        scored[role] = score
        results[role] = {}
        for key, s in score.items():
            pop = int(key[3]); dd = d[pop]
            results[role][key] = paired(official_score(baseline_scores[key], dd['truth'])[0],
                                        official_score(s, dd['truth'])[0], dd['meta']['size'], dd['owner'])
        save_json(output/'results.json', results)
    results['candidate_vs_global_control'] = {}
    for key in scored['candidate']:
        d = data[int(key[3])]
        results['candidate_vs_global_control'][key] = paired(
            official_score(scored['global_control'][key], d['truth'])[0],
            official_score(scored['candidate'][key], d['truth'])[0], d['meta']['size'], d['owner'])
    inner = selected['vs_baseline']
    results['passes_initial_screen'] = inner['gain'] >= .005 and inner['gain_ci95_by_player'][0] > 0
    results['v14l_improvement_established'] = False
    results['official_inference_authorized_by_result'] = False
    save_json(output/'results.json', results)
    print('DECISION_SCREEN_COMPLETE', json.dumps(results), flush=True)


def run(a):
    os.umask(0o077)
    torch.set_num_threads(2)
    output = a.root/'decision_evaluation'
    output.mkdir(exist_ok=True)
    review = Path(__file__).resolve().parent
    dependencies = [Path(__file__).resolve()] + [review/n for n in (
        'stack_add_expert_local.py', 'conditional_fusion.py', 'evaluate_paired_sequence_objectives.py',
        'model_specialization.py', 'torch_multinomial.py')] + [review.parent/'player_v2_seq_train.py']
    contract = {'scripts': {p.name: sha(p) for p in dependencies},
                'plan_sha256': sha(a.root/'decision_plan.json'),
                'archived_result_sha256': sha(a.root/'baseline_expected.json'),
                'baseline_manifest_sha256': sha(a.root/'recovered_v14d/backup_manifest.json')}
    cpath = output/'contract.json'
    if cpath.exists():
        assert json.loads(cpath.read_text()) == contract
    else:
        save_json(cpath, contract)
    data = load_baseline(a.root, output)
    scores = baseline(a.root, output, data)
    if not a.baseline_only:
        screen(a.root, output, data, scores)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--baseline-only', action='store_true')
    run(p.parse_args())
