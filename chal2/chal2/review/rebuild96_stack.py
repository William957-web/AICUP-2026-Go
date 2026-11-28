#!/usr/bin/env python3
"""Stack test and official build for the rebuilt v14l hybrids (2026-11-24, Colab only).

Base = the teammate's verified 33-expert working base on Colab (v14d + quality; inner OOF 0.7799), which still holds the
16-position parents hyb_big512x8_a128 and hyb_big384_a128.  v14l had replaced them by multi-view hybrids whose files
were lost with the lab workstation.  Configurations, declared before any rebuilt model was evaluated:

  rebuild_replace      R512_96 replaces hyb_big512x8_a128, R384_48 replaces hyb_big384_a128   (v14l: abcdef, abc)
  rebuild_replace_ab   the same + R384_32 added                                               (v14l also had ab)  [only if trained]
  rebuild_add          both parents kept, R512_96 and R384_48 added
  rebuild_replace + additional_teacher / + angular_margin / + both                            [only if those arms exist]

Each with gate regularisation 0.0003 and 0.001.  One configuration is chosen by inner out-of-fold score (population 1)
only; after that the other three numbers are opened once.  A submission is built only if all four numbers beat v14l's
archived ones (0.79231 / 0.78969 / 0.81382 / 0.81096).  hyb_deep448x10_a128 cannot be rebuilt (no parent survives).
Both populations have been used for development before; neither is a pristine hold-out.

  python3 rebuild96_stack.py evaluate [--selftest]
  python3 rebuild96_stack.py build
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get('CHAL2_ROOT', Path(__file__).resolve().parents[2]))
WORK = Path(os.environ.get('CHAL2_WORK', ROOT / 'work'))
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'chal2')); sys.path.insert(0, str(ROOT / 'chal2/review'))
REPLACE = {'hyb_big512x8_a128': 'R512_96', 'hyb_big384_a128': 'R384_48'}
V14L = {'pop1_oof': 0.7923099427863278, 'pop1_cross': 0.7896886231743696, 'pop0_oof': 0.8138220149083848, 'pop0_cross': 0.8109649932666028}
REGS = (0.0003, 0.001)
ARMS = ('additional_teacher', 'angular_margin')


def declared(models, arms):
    c = {}
    if all(m in models for m in REPLACE.values()):
        c['rebuild_replace'] = {'replace': REPLACE, 'add': []}
        if 'R384_32' in models:
            c['rebuild_replace_ab'] = {'replace': REPLACE, 'add': ['R384_32']}
        c['rebuild_add'] = {'replace': {}, 'add': list(REPLACE.values())}
        for name, extra in (('human', ['additional_teacher']), ('angular', ['angular_margin']), ('human_angular', list(ARMS))):
            if all(x in arms for x in extra):
                c['rebuild_replace_plus_' + name] = {'replace': REPLACE, 'add': extra}
    return c


def apply(data, config, matrices):
    d = dict(data); d['names'] = list(data['names']); d['scores'] = data['scores'].copy()
    shape = (data['scores'].shape[0], data['scores'].shape[2])
    for old, new in config['replace'].items():
        assert matrices[new].shape == shape and np.isfinite(matrices[new]).all() and new not in d['names']
        slot = d['names'].index(old); d['scores'][:, slot] = matrices[new]; d['names'][slot] = new
    for new in config['add']:
        assert matrices[new].shape == shape and np.isfinite(matrices[new]).all() and new not in d['names']
        d['scores'] = np.concatenate([d['scores'], matrices[new][:, None]], axis=1).astype(np.float32); d['names'].append(new)
    return d


def dev_embedding_files(selftest):
    files = {}
    if selftest:      # the archived parent's own development embeddings in place of R512_96: must reproduce the base exactly
        files['R512_96'] = ROOT / 'models/hybrid_expected_dev.npy'
        return files, []
    for folder in sorted((WORK / 'models').glob('R*')):
        export = folder / 'dev_export.json'
        if export.exists() and json.loads(export.read_text())['status'] == 'complete':
            files[folder.name] = folder / 'dev_embeddings.npy'
    arms = []
    for arm in ARMS:
        path = ROOT / 'dual_teacher_training' / arm / 'dev_embeddings.npy'
        if path.exists() and (path.parent / 'complete.json').exists():
            files[arm] = path; arms.append(arm)
    return files, arms


def branches(files, cache):
    """Per-pool prototype and logistic-head scores of every new expert, exactly as evaluate_full_human_pair.py does."""
    from evaluate_decision_recovery import save_npz
    from evaluate_paired_sequence_objectives import unit, score_branch, sha
    from player_v2_seq_train import make_pools
    cache.mkdir(parents=True, exist_ok=True)
    dev = np.load(ROOT / 'data/dev.npz'); colours = dev['color'].astype(int)
    pools = {(p['population'], p['resample']): p for p in make_pools(dev['player'], dev['population'], 4, 20261112)}
    for name, path in files.items():
        checksum = sha(path); emb = None
        for pop in (1, 0):
            for r in range(4):
                p = pools[pop, r]; key = f'pop{pop}-r{r}'; target = cache / f'{name}-{key}.npz'
                rows = np.asarray(json.loads((ROOT / 'recovered_v14d/stack_root/harness' / (key + '.json')).read_text())['harness_question_index'])
                if target.exists():
                    with np.load(target) as z:
                        assert str(z['embeddings_sha256']) == checksum and np.array_equal(z['truth'], p['q_owner'][rows])
                    continue
                if emb is None:
                    emb = unit(np.load(path).astype(np.float64)); assert len(emb) == 50993 and np.isfinite(emb).all()
                eligible = np.flatnonzero(dev['population'][dev['player']] != pop)
                cohort = np.random.default_rng(20261115 + 10 * pop + r).choice(eligible, 12000, replace=False)
                started = time.monotonic()
                branch, head = score_branch(emb, colours, p, rows, cohort, torch.device('cuda'))
                save_npz(target, prototype=branch['prototype'].astype(np.float32), linear=branch['linear'].astype(np.float32),
                         truth=p['q_owner'][rows], embeddings_sha256=np.array(checksum))
                print('BRANCH', name, key, round(time.monotonic() - started, 1), head.diagnostics['iterations'], flush=True)


def evaluate(a):
    from evaluate_decision_recovery import load_baseline, with_channel, grouped_oof, fit_all, save_json, save_npz
    from evaluate_paired_sequence_objectives import average, paired
    from conditional_fusion import predict, visible_features
    from player_v2_seq_train import official_score
    out = WORK / ('stack_selftest' if a.selftest else 'stack'); out.mkdir(exist_ok=True)
    files, arms = dev_embedding_files(a.selftest)
    branches(files, out / 'branches')
    data = load_baseline(ROOT, ROOT / 'decision_evaluation')
    data = {p: with_channel(d, ROOT / 'quality_work', 'quality', p) for p, d in data.items()}
    baseline = dict(np.load(ROOT / 'quality_baseline/scores.npz'))
    matrices = {p: {n: with_channel(data[p], out / 'branches', n, p)['scores'][:, -1] for n in files} for p in (1, 0)}
    configs = {'selftest': {'replace': {'hyb_big512x8_a128': 'R512_96'}, 'add': []}} if a.selftest else declared(set(files), set(arms))
    assert configs, 'the two rebuilt replacements are not ready'
    save_json(out / 'declared.json', {'configurations': configs, 'regularisation': list(REGS), 'new_experts': sorted(files),
              'selection': 'inner out-of-fold (population 1) only; fixed before the other three numbers', 'v14l_archived': V14L})
    trials = []
    for name, config in configs.items():
        d = apply(data[1], config, matrices[1])
        for reg in REGS:
            folder = out / f'{name}_reg{reg}'
            score = grouped_oof(d, reg, folder / 'inner')
            save_npz(folder / 'inner_scores.npz', scores=score)
            value = official_score(score, d['truth'])[0]
            trial = {'configuration': name, 'reg': reg, 'inner_oof': average(value, d['meta']['size']),
                     'gain_vs_base33': paired(official_score(baseline['pop1_oof'], d['truth'])[0], value, d['meta']['size'], d['owner'])}
            trials.append(trial); save_json(out / 'inner_trials.json', trials)
            print('INNER', json.dumps({k: trial[k] for k in ('configuration', 'reg', 'inner_oof')}), flush=True)
    chosen = max(trials, key=lambda t: t['inner_oof'])
    name, reg = chosen['configuration'], chosen['reg']; config = configs[name]
    save_json(out / 'selection.json', {'configuration': name, 'reg': reg, 'inner_oof': chosen['inner_oof'], 'config': config,
              'fallback_after_discovery_allowed': False})
    folder = out / f'{name}_reg{reg}'
    d = {p: apply(data[p], config, matrices[p]) for p in (1, 0)}
    model = {p: fit_all(d[p], reg, folder / f'model_pop{p}.npz') for p in (1, 0)}
    score = {'pop1_oof': np.load(folder / 'inner_scores.npz')['scores'], 'pop0_oof': grouped_oof(d[0], reg, folder / 'discovery')}
    for pop in (1, 0):
        score[f'pop{pop}_cross'] = predict(d[pop], visible_features(d[pop], False)[0], model[1 - pop])
    save_npz(folder / 'scores.npz', **score)
    result = {'selection': {'configuration': name, 'reg': reg, 'config': config}, 'inner_trials': trials, 'four_numbers': {}, 'vs_v14l': {}}
    for key, matrix in score.items():
        dd = d[int(key[3])]
        result['four_numbers'][key] = paired(official_score(baseline[key], dd['truth'])[0], official_score(matrix, dd['truth'])[0], dd['meta']['size'], dd['owner'])
        result['vs_v14l'][key] = {'candidate': result['four_numbers'][key]['after'], 'archived_v14l': V14L[key],
                                  'difference': result['four_numbers'][key]['after'] - V14L[key]}
    result['beats_all_archived_v14l_numbers'] = all(v['difference'] > 0 for v in result['vs_v14l'].values())
    result['status'] = 'complete'
    save_json(out / 'results.json', result)
    print('STACK_RESULT', json.dumps({'selection': result['selection']['configuration'], 'reg': reg, 'vs_v14l': result['vs_v14l'],
                                      'beats_all': result['beats_all_archived_v14l_numbers']}), flush=True)


def build(a):
    """Both official pools with the chosen configuration; each pool's references are fitted separately."""
    from evaluate_decision_recovery import load_baseline, with_channel, save_json, save_npz
    from evaluate_paired_sequence_objectives import unit, zscore, score_branch, sha
    from conditional_fusion import fit, predict, visible_features
    from player_v2_seq_decode import decode
    from validate_submission import validate
    out = WORK / 'stack'
    study = json.loads((out / 'results.json').read_text())
    assert study['status'] == 'complete' and (study['beats_all_archived_v14l_numbers'] or a.force_build)
    config, reg = study['selection']['config'], study['selection']['reg']
    new = list(config['replace'].values()) + list(config['add'])
    data_path = ROOT / 'chal2/artifacts/v2-20261111/seq-data/pools.npz'
    input_sha = sha(data_path)
    verification = json.loads((ROOT / 'fixed_deployment/verification.json').read_text())
    assert verification['status'] == 'verified' and verification['pools_input_sha256'] == input_sha
    assert verification['pools_layout_sha256'] == sha(data_path.with_suffix('.json'))
    data = np.load(data_path); layout = json.loads(data_path.with_suffix('.json').read_text())
    pools = ('official_public2', 'official_private2')
    rows = np.flatnonzero(np.isin(data['pool'], [layout[k]['index'] for k in pools]))
    mapping = np.full(len(data['color']), -1, np.int64); mapping[rows] = np.arange(len(rows))
    dev = np.load(ROOT / 'data/dev.npz')
    emb, dev_emb = {}, {}
    for name in new:
        if name in ARMS:
            folder = WORK / 'official_arms' / name
            dev_path = ROOT / 'dual_teacher_training' / name / 'dev_embeddings.npy'
        else:
            folder = WORK / 'models' / name
            dev_path = folder / 'dev_embeddings.npy'
        export = json.loads((folder / 'pools_export.json').read_text())
        assert export['status'] == 'complete' and export['input_sha256'] == input_sha
        assert np.array_equal(np.load(folder / 'pools_rows.npy'), rows)
        assert sha(folder / 'pools_embeddings.npy') == export['embeddings_sha256']
        emb[name] = unit(np.load(folder / 'pools_embeddings.npy').astype(np.float64)); assert len(emb[name]) == len(rows)
        dev_emb[name] = unit(np.load(dev_path).astype(np.float64))
    base = load_baseline(ROOT, ROOT / 'decision_evaluation')
    enriched = {p: with_channel(d, ROOT / 'quality_work', 'quality', p) for p, d in base.items()}
    fitted = {p: apply(old, config, {n: with_channel(old, out / 'branches', n, p)['scores'][:, -1] for n in new}) for p, old in enriched.items()}
    assert fitted[0]['names'] == fitted[1]['names']
    joined = {'names': fitted[1]['names'],
              **{k: np.concatenate([fitted[1][k], fitted[0][k]]) for k in ('scores', 'base', 'truth', 'owner', 'resample')},
              'meta': {k: np.concatenate([fitted[1]['meta'][k], fitted[0]['meta'][k]]) for k in fitted[1]['meta']}}
    gate = fit(joined, visible_features(joined, False)[0], np.arange(len(joined['truth'])), reg, 'cpu')
    target_dir = WORK / 'submission'; target_dir.mkdir(exist_ok=True)
    save_npz(target_dir / 'gate.npz', **gate, names=np.asarray(joined['names']))
    predictions = {}
    report = {'configuration': study['selection'], 'official_answers_used': False, 'official_reference_pools_kept_separate': True,
              'beats_all_archived_v14l_numbers': study['beats_all_archived_v14l_numbers'], 'pools': {}}
    reference = {}
    with (ROOT / 'reference_submission_v14l.csv').open() as f:
        baseline_rows = list(csv.reader(f))
    for row in baseline_rows[1:]:
        reference[row[0]] = row
    for pool in pools:
        entry = layout[pool]; players, questions = entry['players'], entry['questions']
        pool_rows = np.flatnonzero(data['pool'] == entry['index'])
        refs, query = pool_rows[data['role'][pool_rows] == 0], pool_rows[data['role'][pool_rows] == 1]
        support = np.stack([mapping[refs[data['owner'][refs] == p]] for p in range(len(players))])
        query_index = mapping[query]; assert (support >= 0).all() and (query_index >= 0).all()
        size = np.asarray([q['num_games'] for q in questions]); qid = data['owner'][query]
        assert support.shape == (600, 10) and np.array_equal(np.bincount(qid), size)
        cohort = np.random.default_rng(20261115).choice(len(dev['color']), 12000, replace=False)
        colour = np.r_[data['color'][rows], dev['color'][cohort]].astype(int)
        fixed = {'support': support, 'q_games': query_index, 'q_id': qid, 'q_size': size}
        matrices, classifiers = {}, {}
        for name in new:
            values = np.concatenate([emb[name], dev_emb[name][cohort]])
            scores, head = score_branch(values, colour, fixed, np.arange(len(size)), np.arange(len(emb[name]), len(values)), torch.device('cuda'))
            matrices[name] = zscore(scores['prototype'].astype(np.float32) + 1.5 * scores['linear'].astype(np.float32)).astype(np.float32)
            classifiers[name] = head.diagnostics
        frozen_path = ROOT / 'fixed_deployment' / (pool + '.npz')
        assert sha(frozen_path) == verification['pools'][pool]['file_sha256']
        frozen = np.load(frozen_path)
        assert players == json.loads(str(frozen['players'])) and questions == json.loads(str(frozen['queries']))
        d = apply({'names': json.loads(str(frozen['names'])), 'scores': frozen['scores'], 'base': frozen['base'], 'meta': {'size': size}}, config, matrices)
        assert d['names'] == joined['names']
        style = zscore(predict(d, visible_features(d, False)[0], gate))
        decoded = decode(style, size, 8.)
        top = np.argsort(-(decoded + 1e-9 * zscore(style)), axis=1, kind='stable')[:, :5]
        directory = target_dir / pool; directory.mkdir(exist_ok=True)
        np.save(directory / 'scores.npy', style); np.save(directory / 'decoded_scores.npy', decoded)
        same_top1 = 0
        with (directory / 'predictions.csv').open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['question_id', 'top_1', 'top_2', 'top_3', 'top_4', 'top_5'])
            for q, t in zip(questions, top):
                row = [q['question_id']] + [players[i] for i in t]
                writer.writerow(row); assert row[0] not in predictions; predictions[row[0]] = row
                same_top1 += int(reference[row[0]][1] == row[1])
        report['pools'][pool] = {'questions': len(questions), 'classifiers': classifiers, 'top1_same_as_v14l': same_top1}
    assert sha(ROOT / 'reference_submission_v14l.csv') == 'aa0833ad1f435ee1af1571018da9a6a32f8bb01a9bf55056f8a0fff8b272eb68'
    assembled, kept = [baseline_rows[0]], 0
    for row in baseline_rows[1:]:
        if row[0] in predictions:
            assembled.append(predictions.pop(row[0]))
        else:
            assert row[0].startswith(('pub_q_', 'priv_q_')); assembled.append(row); kept += 1
    assert not predictions and kept == 800 and len(assembled) == 1601
    target = target_dir / 'submission_rebuild96.csv'
    with target.open('w', newline='') as f:
        csv.writer(f).writerows(assembled)
    report.update(status='complete', old_rows_kept=kept, submission_sha256=sha(target),
                  validation=validate(target, ROOT / 'data/official_tests.zip', mode='updated'), official_score_measured=False)
    save_json(target_dir / 'manifest.json', report)
    print('REBUILD_SUBMISSION_READY', json.dumps(report), flush=True)


if __name__ == '__main__':
    assert torch.cuda.is_available(), 'GPU only'
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('evaluate', 'build'))
    p.add_argument('--selftest', action='store_true', help='parent embeddings in place of R512_96: must reproduce the 33-expert base')
    p.add_argument('--force-build', action='store_true', help='build although the v14l gate failed (record only, never a recommended upload)')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.cuda.set_per_process_memory_fraction(.25)
    (evaluate if args.command == 'evaluate' else build)(args)
