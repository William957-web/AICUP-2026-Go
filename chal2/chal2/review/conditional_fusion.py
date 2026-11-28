#!/usr/bin/env python3
"""Player-grouped stacking, with inference-visible query/confidence features.

The original v10 score is an explicit anchor. Hyperparameters are selected by
out-of-fold predictions on inner players. Discovery players are evaluated only
after the gate configuration and its full-inner fit have been frozen.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from player_v2_seq_train import official_score
from evaluate_paired_sequence_objectives import average, paired, sha, zscore
from model_specialization import load_population


def visible_features(d, conditional):
    s, b, meta = d['scores'], d['base'], d['meta']
    n, m, _ = s.shape
    names = ['constant']; features = [np.ones((n, m))]
    if conditional:
        common = {
            'games2': meta['size'] == 2, 'games3': meta['size'] == 3, 'games5': meta['size'] == 5,
            'white_fraction': meta['white_fraction'], 'mixed_colour': meta['mixed_colour'],
            'log_mean_length': np.log1p(meta['mean_length']),
            'shortest_to_mean_length': meta['shortest_length']/np.maximum(meta['mean_length'], 1),
            'handicap_fraction': meta['handicap_fraction'],
        }
        for k, v in common.items(): names.append(k); features.append(np.broadcast_to(v[:, None], (n, m)))
        top = np.partition(s, -2, axis=2)[:, :, -2:]
        base_pred = b.argmax(1); pred = s.argmax(2)
        per_model = {
            'log_top_margin': np.log1p(top.max(2)-top.min(2)),
            'top_zscore': top.max(2),
            'agrees_with_fusion': pred == base_pred[:, None],
            'fusion_top_score_in_expert': np.take_along_axis(s, np.broadcast_to(base_pred[:, None, None], (n, m, 1)), 2)[:, :, 0],
        }
        for k, v in per_model.items(): names.append(k); features.append(v)
    assert not any('true' in k or 'rank' in k or 'owner' in k for k in names)
    return np.stack(features, 2).astype(np.float32), names


def normalization(raw, rows):
    mean, sd = raw[rows].mean(0), raw[rows].std(0)
    mean[:, 0] = 0.; sd[:, 0] = 1.
    return mean, np.maximum(sd, .05)


def fit(d, raw, rows, regularization, device):
    mean, sd = normalization(raw, rows)
    context = torch.as_tensor(np.clip((raw[rows]-mean)/sd, -4, 4), device=device, dtype=torch.float64)
    experts = torch.as_tensor(d['scores'][rows], device=device, dtype=torch.float64)
    base = torch.as_tensor(d['base'][rows], device=device, dtype=torch.float64)
    y = torch.as_tensor(d['truth'][rows], device=device)
    size = d['meta']['size'][rows]
    row_weight = np.array([len(size)/(4*max(1, (size == n).sum())) for n in size])
    row_weight = torch.as_tensor(row_weight, device=device, dtype=torch.float64)
    coefficients = torch.zeros(context.shape[1:], device=device, dtype=torch.float64, requires_grad=True)
    temperature = torch.tensor(4., device=device, dtype=torch.float64, requires_grad=True)
    penalty = torch.ones_like(coefficients); penalty[:, 1:] = 4.
    optimizer = torch.optim.LBFGS([coefficients, temperature], lr=1., max_iter=120,
                                  tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn='strong_wolfe')
    history = []
    def closure():
        optimizer.zero_grad()
        weights = (context*coefficients).sum(2)
        score = temperature*base+(experts*weights[:, :, None]).sum(1)
        loss = (F.cross_entropy(score, y, reduction='none')*row_weight).mean()
        loss = loss+regularization*(penalty*coefficients.square()).sum()+.01*(temperature-4.).square()
        loss.backward(); history.append(float(loss.detach())); return loss
    optimizer.step(closure)
    assert np.isfinite(history).all() and float(temperature.detach()) > 0
    return {'coefficients': coefficients.detach().cpu().numpy(), 'temperature': float(temperature.detach()),
            'mean': mean, 'sd': sd, 'objective': history[-1], 'evaluations': len(history),
            'maximum_gradient': float(max(coefficients.grad.abs().max(), temperature.grad.abs()).detach())}


def predict(d, raw, model):
    context = np.clip((raw-model['mean'])/model['sd'], -4, 4)
    weights = (context*model['coefficients']).sum(2)
    # Positive overall temperature does not affect ranking; remove it so that
    # the correction remains on the same scale as the original v10 style.
    return d['base']+np.einsum('nmc,nm->nc', d['scores'], weights/model['temperature'], optimize=False)


def run(a):
    torch.set_num_threads(4)
    if a.device.startswith('cuda'): torch.cuda.set_per_process_memory_fraction(.15, torch.device(a.device).index or 0)
    a.output.mkdir(parents=True, exist_ok=True)
    data = load_population(a.root, 1, include_hybrid=True)
    owners = data['owner']; unique = np.unique(owners)
    shuffled = np.random.default_rng(20261117).permutation(unique)
    owner_fold = {int(p): i % 4 for i, p in enumerate(shuffled)}
    folds = np.array([owner_fold[int(p)] for p in owners])
    base_values = official_score(data['base'], data['truth'])[0]
    trials = []; best = None
    for conditional in [False, True]:
        raw, names = visible_features(data, conditional)
        for reg in [.03, .3, 3.]:
            oof = np.empty_like(data['base']); diagnostics = []
            for fold in range(4):
                train, valid = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                assert not set(owners[train])&set(owners[valid])
                model = fit(data, raw, train, reg, a.device)
                oof[valid] = predict(data, raw, model)[valid]
                diagnostics.append({k: model[k] for k in ['objective', 'evaluations', 'maximum_gradient', 'temperature']})
            # Shrinkage is selected from out-of-fold results, never in-sample.
            grid = []
            for blend in [0., .25, .5, 1.]:
                value = official_score(data['base']+blend*(oof-data['base']), data['truth'])[0]
                grid.append({'blend': blend, 'score': average(value, data['meta']['size'])})
            chosen = max(grid, key=lambda g: g['score'])
            trial = {'conditional': conditional, 'regularization': reg, **chosen, 'grid': grid, 'solver': diagnostics}
            trials.append(trial); print('OOF', json.dumps(trial), flush=True)
            if best is None or trial['score'] > best[0]['score']: best = (trial, oof.copy(), names)
    choice, oof, names = best
    raw, names = visible_features(data, choice['conditional'])
    model = fit(data, raw, np.arange(len(owners)), choice['regularization'], a.device)
    arrays = {k: v for k, v in model.items() if isinstance(v, np.ndarray)}
    np.savez(a.output/'gate.npz', **arrays, temperature=np.array(model['temperature']))
    frozen = {'selection_population': 1, 'selected': choice, 'expert_names': data['names'], 'feature_names': names,
              'gate_sha256': sha(a.output/'gate.npz'), 'code_sha256': sha(Path(__file__)),
              'input_dev_sha256': sha(a.root/'data/dev.npz'), 'inner_player_folds': owner_fold,
              'truth_dependent_features': [], 'note': 'Encoder checkpoints preselected on inner; only stacking is out of fold. Discovery remains player-disjoint.'}
    (a.output/'selection.json').write_text(json.dumps(frozen, indent=2)+'\n')
    after = official_score(data['base']+choice['blend']*(oof-data['base']), data['truth'])[0]
    result = {'trials': trials, 'selected': choice, 'inner_oof': paired(base_values, after, data['meta']['size'], owners),
              'paid_compute_used': False, 'selection_frozen_before_discovery': True}
    np.save(a.output/'inner_oof_scores.npy', data['base']+choice['blend']*(oof-data['base']))
    # No fitting, feature normalization or setting selection below this point.
    report = load_population(a.root, 0, include_hybrid=True)
    assert report['names'] == data['names'] and not set(report['owner'])&set(owners)
    raw_report, report_names = visible_features(report, choice['conditional']); assert report_names == names
    scores = report['base']+choice['blend']*(predict(report, raw_report, model)-report['base'])
    np.save(a.output/'discovery_scores.npy', scores)
    v0, v1 = official_score(report['base'], report['truth'])[0], official_score(scores, report['truth'])[0]
    result['discovery'] = paired(v0, v1, report['meta']['size'], report['owner'])
    result['discovery_pool_gains'] = {str(r): float((v1-v0)[report['resample'] == r].mean()) for r in range(4)}
    (a.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print('COMPLETE', json.dumps({k: v for k, v in result.items() if k != 'trials'}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())
