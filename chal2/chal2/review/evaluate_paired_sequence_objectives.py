#!/usr/bin/env python3
"""Select source-training checkpoints by replacing their branch inside v10.

All checkpoint/weight choices use four inner pools. Reporting players are
scored only for the frozen selected checkpoint. Initial-model score deltas
cancel numerical/backend differences, exactly preserving v10 at weight zero.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from player_v2_seq_train import make_pools, official_score, SIZES
from torch_multinomial import Multinomial, verify


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8*1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def unit(x):
    return x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def zscore(x):
    return (x-x.mean(1, keepdims=True))/np.maximum(x.std(1, keepdims=True), 1e-12)


def features(x, c):
    return 8.*np.concatenate([x, x*c[:, None], x*(1-c[:, None])], 1)


def average(v, sizes):
    return float(np.mean([v[sizes == n].mean() for n in SIZES]))


def score_branch(emb, colour, p, selected, cohort, device, initial=None):
    support = p['support']; refs, rc = emb[support], colour[support]
    pooled = unit(refs.sum(1))
    proto = [torch.as_tensor(unit((refs*(rc == c)[..., None]).sum(1)+4.*pooled), device=device) for c in (0, 1)]
    query = np.concatenate([p['q_games'][p['q_id'] == q] for q in selected])
    size = p['q_size'][selected]; q_id = np.repeat(np.arange(len(selected)), size)
    labels = np.repeat(np.arange(len(support)), support.shape[1])
    head = Multinomial(device=str(device)).fit(features(refs.reshape(-1, emb.shape[1]), rc.ravel()), labels, initial=initial)
    @torch.inference_mode()
    def cosine(idx):
        x = torch.as_tensor(emb[idx], device=device)
        c = torch.as_tensor(colour[idx] == 0, device=device)
        return torch.where(c[:, None], x@proto[0].T, x@proto[1].T).cpu().numpy()
    direct = [cosine(query), head.predict_log_proba(features(emb[query], colour[query]))]
    outside = [cosine(cohort), head.predict_log_proba(features(emb[cohort], colour[cohort]))]
    counts = np.zeros((len(selected), 2)); np.add.at(counts, (q_id, colour[query]), 1.)
    result = {}
    for key, score, near, strength in zip(['prototype', 'linear'], direct, outside, [.75, .5]):
        hub = np.stack([-np.partition(-near[colour[cohort] == c], 9, axis=0)[:10].mean(0) for c in (0, 1)])
        total = np.zeros((len(selected), len(support))); np.add.at(total, q_id, score)
        result[key] = zscore(total-strength*(counts@hub))
    return result, head


def paired(before, after, sizes, owner):
    ids = np.unique(owner)
    total = np.array([[(after-before)[(owner == p) & (sizes == n)].sum() for n in SIZES] for p in ids])
    count = np.array([[((owner == p) & (sizes == n)).sum() for n in SIZES] for p in ids])
    rng = np.random.default_rng(24); draw = rng.integers(len(ids), size=(2000, len(ids)))
    bootstrap = (total[draw].sum(1)/count[draw].sum(1)).mean(1)
    return {'before': average(before, sizes), 'after': average(after, sizes), 'gain': average(after-before, sizes),
            'gain_ci95_by_player': np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            'by_size': {str(n): [float(before[sizes == n].mean()), float(after[sizes == n].mean())] for n in SIZES},
            'questions': len(before), 'players_with_questions': len(ids)}


def run(a):
    torch.set_num_threads(4)
    device = torch.device(a.device)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.15, device.index or 0)
    a.output.mkdir(parents=True, exist_ok=True)
    pair_result = json.loads((a.pair/'pair_result.json').read_text())
    assert pair_result['status'] == 'complete' and pair_result['matched_sample_order']
    validation = verify(str(device)); print('SOLVER_CHECK', json.dumps(validation), flush=True)
    dev = np.load(a.root/'data/dev.npz'); colour = dev['color'].astype(int)
    pools = {(p['population'], p['resample']): p for p in make_pools(dev['player'], dev['population'], 4, 20261112)}
    weight_spec = json.loads((a.root/'weights.json').read_text()); weights = weight_spec['weights']
    slot = [i for i, p in enumerate(weight_spec['seq_models']) if Path(p).parent.name == 'fb3_mask']
    assert len(slot) == 1; slot = slot[0]
    checkpoint_paths = {'initial': a.pair/'ce_plus_episodic/epoch-000-dev.npy'}
    if a.population == 1:
        for arm in ['ce_plus_episodic', 'episodic_only']:
            for epoch in range(1, pair_result['epochs_per_arm']+1):
                checkpoint_paths[f'{arm}-epoch{epoch}'] = a.pair/arm/f'epoch-{epoch:03d}-dev.npy'
    else:
        assert a.selection is not None
        selection = json.loads(a.selection.read_text()); assert selection['selection_population'] == 1
        chosen = selection['selected']; arm, epoch = chosen['arm'], chosen['epoch']
        checkpoint_paths[chosen['model']] = a.pair/arm/f'epoch-{epoch:03d}-dev.npy'
    original = np.load(a.root/'original_dev.npy').astype(np.float64)
    initial = np.load(checkpoint_paths['initial']).astype(np.float64)
    cos = (initial*original).sum(1)/(np.linalg.norm(initial, axis=1)*np.linalg.norm(original, axis=1))
    assert cos.min() > .999, float(cos.min())
    source_hash = sha(a.root/'data/dev.npz'); code_hash = sha(Path(__file__))
    solver_hash = sha(Path(__file__).with_name('torch_multinomial.py'))
    items, standalone = [], {}
    for resample in range(4):
        name = f'pop{a.population}-r{resample}'; p = pools[(a.population, resample)]
        selected = np.asarray(json.loads((a.root/'harness'/(name+'.json')).read_text())['harness_question_index'])
        truth, size = p['q_owner'][selected], p['q_size'][selected]
        h = np.load(a.root/'hub'/(name+'.npz')); assert np.array_equal(truth, h['truth'])
        raw = sum(weights[k]*h[k] for k in ['token', 'base', 'pat'])
        for i in range(9):
            raw += weights[f'seq{i}@4.0']*h[f'seq{i}_hub0.75']+weights[f'lr{i}@0.1']*h[f'lr{i}_hub0.5']
        dense = np.load(a.root/'dense_extra'/(name+'.npz')); assert np.array_equal(dense['truth'], truth)
        v10 = zscore(raw)+.2*dense['extra']; raw64 = raw.astype(np.float64)
        eligible = np.flatnonzero(dev['population'][dev['player']] != a.population)
        cohort = np.random.default_rng(20261115+10*a.population+resample).choice(eligible, 12000, replace=False)
        query = np.concatenate([p['q_games'][p['q_id'] == q] for q in selected])
        indices_hash = hashlib.sha256(np.concatenate([p['support'].ravel(), query,
            np.repeat(np.arange(len(selected)), size), cohort]).astype(np.int64).tobytes()).hexdigest()
        branches, initial_head = {}, None
        for label, path in checkpoint_paths.items():
            destination = a.output/label/(name+'.npz'); destination.parent.mkdir(exist_ok=True)
            contract = {'data_sha256': source_hash, 'embedding_sha256': sha(path), 'code_sha256': code_hash,
                        'solver_sha256': solver_hash, 'indices_sha256': indices_hash,
                        'population': a.population, 'resample': resample, 'C': .1}
            if destination.exists():
                z = np.load(destination); assert json.loads(str(z['contract'])) == contract
                branch_result = {k: z[k] for k in ['prototype', 'linear']}
                if label == 'initial': initial_head = (z['coef'], z['intercept'])
            else:
                started = time.monotonic()
                emb = initial if label == 'initial' else np.load(path).astype(np.float64)
                branch_result, head = score_branch(emb, colour, p, selected, cohort, device, initial=initial_head)
                payload = {**branch_result, 'contract': np.array(json.dumps(contract)), 'head_diagnostics': np.array(json.dumps(head.diagnostics))}
                if label == 'initial':
                    initial_head = (head.coef_, head.intercept_)
                    payload.update(coef=head.coef_, intercept=head.intercept_)
                temporary = destination.with_suffix('.partial')
                with temporary.open('wb') as f: np.savez(f, **payload)
                temporary.replace(destination)
                print('SCORED', name, label, round(time.monotonic()-started, 1), head.diagnostics['iterations'], flush=True)
            branches[label] = branch_result
            standalone.setdefault(label, []).append(official_score(
                branch_result['prototype']+1.5*branch_result['linear'], truth)[0])
        deltas = {}
        for label in branches:
            if label == 'initial': continue
            delta = (weights[f'seq{slot}@4.0']*(branches[label]['prototype']-branches['initial']['prototype'])
                     +weights[f'lr{slot}@0.1']*(branches[label]['linear']-branches['initial']['linear']))
            deltas[label] = delta
        # The float64 delta is applied relative to a float64 zero-delta control;
        # this preserves the archived v10 baseline exactly at interpolation 0.
        items.append({'v10': v10, 'raw': raw64, 'normalizer': zscore(raw64), 'deltas': deltas,
                      'truth': truth, 'sizes': size, 'owner': p['members'][truth]})
    sizes = np.concatenate([d['sizes'] for d in items]); owners = np.concatenate([d['owner'] for d in items])
    before = np.concatenate([official_score(d['v10'], d['truth'])[0] for d in items])
    def predictions(label, strength):
        output = []
        for d in items:
            scores = d['v10']+(zscore(d['raw']+strength*d['deltas'][label])-d['normalizer'])
            if strength == 0:
                assert np.array_equal(scores, d['v10']), 'Zero interpolation must reproduce v10 exactly'
            output.append(official_score(scores, d['truth'])[0])
        return np.concatenate(output)
    summary = json.loads((a.root/'v10_summary.json').read_text())
    expected = summary['inner' if a.population == 1 else 'discovery']['after']
    assert abs(average(before, sizes)-expected) < 1e-12
    if a.population == 1:
        grid = {label: {str(w): average(predictions(label, w), sizes) for w in [0., .25, .5, 1.]}
                for label in checkpoint_paths if label != 'initial'}
        label, strength = max(((k, w) for k in grid for w in [0., .25, .5, 1.]), key=lambda p: grid[p[0]][str(p[1])])
        arm, epoch = label.rsplit('-epoch', 1)
        chosen = {'model': label, 'arm': arm, 'epoch': int(epoch), 'strength': strength}
    else:
        grid = None; label, strength = chosen['model'], chosen['strength']
    report = paired(before, predictions(label, strength), sizes, owners)
    result = {'selection_population': 1, 'population': a.population, 'selected': chosen, 'grid': grid,
              'standalone_scores': {k: average(np.concatenate(v), sizes) for k, v in standalone.items()},
              'comparison_to_v10': report, 'initial_embedding_minimum_cosine': float(cos.min()),
              'solver_validation': validation, 'paid_compute_used': False,
              'scope': 'Frozen v10 style; quality and structure decoding are not part of this harness.',
              'expand_to_discovery': a.population == 1 and strength > 0 and report['gain'] >= .003}
    (a.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print('COMPLETE', json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--pair', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--population', type=int, choices=[0, 1], default=1)
    p.add_argument('--selection', type=Path)
    p.add_argument('--device', default='cuda')
    run(p.parse_args())
