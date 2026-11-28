#!/usr/bin/env python3
"""Clean stack: only experts that are recomputed from game records + saved weights; no legacy base score   (2026-11-24, Colab)

Why: v15b = legacy fused score ("base", the v10/v11 fusion of the original 15 experts, coefficient fixed at 1) plus
learned corrections from 37 experts, 21 of which exist only as frozen score matrices of 11-19.  The organisers ask the
winning teams for reproducible code and weights.  Here the fusion starts from zero (base = 0) and takes only experts whose
matrices can be regenerated today:
    R384_96, R512_96, R384_48   rebuilt hybrid encoders (weights saved; 96-position KataGo features re-extracted)
    idrankh                      opponent identity -> rank evidence (rank-task recognisers re-run; read-out tables saved)
    the 9 sequence encoders      (checkpoints saved; embeddings re-exported with player_v2_legacy_sequence_embed.py)
Declared in AUDIT (11-24 10:55) before any number:
    K4  = the four above;  K13 = K4 + the 9 sequence encoders;  K26 = K13 + 11 rep_* tables + base + pat
    regularisation 0.0003 / 0.001 by inner out-of-fold score only
    chosen = the SMALLEST configuration whose inner OOF is within 0.002 of the best of the three
    reference only (not selectable): K4 + quality from the archived HumanSL scans
The study uses the archived development matrices; the final numbers and the file use matrices recomputed today.

  python3 clean_stack.py study                       archived matrices -> $CHAL2_OUT/study
  python3 clean_stack.py branches [--only NAME ..]   development branch matrices from today's embeddings (GPU)
  python3 clean_stack.py official [--only NAME ..]   official matrices of every expert whose embeddings exist (cached)
  python3 clean_stack.py final --config K13 --reg R  recomputed matrices ($CHAL2_WORK) -> four numbers + CSV
  python3 clean_stack.py final ... --tag run2        a second, independent run for the row-by-row comparison
  python3 clean_stack.py check-questions             the question list built from the game records = the cached legacy baseline's
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get('CHAL2_ROOT', Path(__file__).resolve().parents[1])); ARCH = Path(os.environ.get('CHAL2_ARCH', ROOT / 'work_archived')); NEW = Path(os.environ.get('CHAL2_WORK', ROOT / 'work')); OUT = Path(os.environ.get('CHAL2_OUT', ROOT / 'out'))
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'chal2')); sys.path.insert(0, str(ROOT / 'chal2/review'))
HYB = ['R384_96', 'R512_96', 'R384_48']; RANK = 'idrankh'
SEQ9 = ['fb5_hyb_mask', 'fb7_hyb_mask_s2', 'fb3_mask', 'fb1', 'x4_big_mask', 'x3_mask_b2', 'x6_mask30_b2', 'x8_mask_b2_seed2', 'x2_mask']
CPU13 = ['rep_quad', 'rep_full', 'rep_c7', 'rep_halfv', 'rep_halfh', 'rep_lo1', 'rep_lo2', 'rep_lo3', 'rep_lo4', 'rep_lw2', 'rep_lw3', 'base', 'pat']
CONFIGS = {'K4': HYB + [RANK], 'K13': HYB + [RANK] + SEQ9, 'K26': HYB + [RANK] + SEQ9 + CPU13}
REFERENCE = {'K4_quality': HYB + [RANK, 'quality']}
REGS = (0.0003, 0.001); TOLERANCE = 0.002; KEYS = ('pop1_oof', 'pop1_cross', 'pop0_oof', 'pop0_cross')
V14L = {'pop1_oof': 0.7923099427863278, 'pop1_cross': 0.7896886231743696, 'pop0_oof': 0.8138220149083848, 'pop0_cross': 0.8109649932666028}


def dev_questions():
    """The development questions (truth, owner, size, ...) straight from the game records: make_pools on data/dev.npz plus
    the harness question lists.  The same values stack_add_expert_local.load / model_specialization.descriptors put into the
    cached legacy baseline - without reading any legacy score matrix (checked by the check-questions command)."""
    from player_v2_seq_train import make_pools
    dev = np.load(ROOT / 'data/dev.npz'); colour = dev['color'].astype(int); length = np.diff(dev['offsets'])
    pools = {(p['population'], p['resample']): p for p in make_pools(dev['player'], dev['population'], 4, 20261112)}
    out = {}
    for pop in (1, 0):
        parts = []
        for r in range(4):
            p = pools[pop, r]
            rows = np.asarray(json.loads((ROOT / 'recovered_v14d/stack_root/harness' / f'pop{pop}-r{r}.json').read_text())['harness_question_index'])
            truth = p['q_owner'][rows]
            meta = {k: [] for k in ('size', 'white_fraction', 'mixed_colour', 'mean_length', 'shortest_length', 'handicap_fraction', 'true_ref_same_colour')}
            for q in rows:
                games = p['q_games'][p['q_id'] == q]; c = colour[games]; refs = p['support'][p['q_owner'][q]]
                meta['size'].append(len(games)); meta['white_fraction'].append(c.mean()); meta['mixed_colour'].append(c.min() != c.max())
                meta['mean_length'].append(length[games].mean()); meta['shortest_length'].append(length[games].min())
                meta['handicap_fraction'].append((dev['hd'][games] > 0).mean()); meta['true_ref_same_colour'].append((c[:, None] == colour[refs]).mean())
            parts.append({'truth': truth, 'owner': p['members'][truth], 'resample': np.full(len(rows), r), 'meta': {k: np.asarray(v) for k, v in meta.items()}})
        n = sum(len(x['truth']) for x in parts)
        out[pop] = {'names': [], 'scores': None, 'base': np.zeros((n, 600), np.float32),
                    'truth': np.concatenate([x['truth'] for x in parts]), 'owner': np.concatenate([x['owner'] for x in parts]),
                    'resample': np.concatenate([x['resample'] for x in parts]),
                    'meta': {k: np.concatenate([x['meta'][k] for x in parts]) for k in parts[0]['meta']}}
    return out


def check_questions(a):
    """dev_questions() against the cached legacy baseline (needs the full restored root)."""
    from evaluate_decision_recovery import load_baseline
    base = load_baseline(ROOT, ROOT / 'decision_evaluation'); new = dev_questions(); same = True
    for pop in (1, 0):
        for k in ('truth', 'owner', 'resample'):
            ok = np.array_equal(base[pop][k], new[pop][k]); same &= ok; print('QUESTIONS', pop, k, ok)
        for k in base[pop]['meta']:
            ok = np.array_equal(base[pop]['meta'][k], new[pop]['meta'][k]) and base[pop]['meta'][k].dtype == new[pop]['meta'][k].dtype; same &= ok; print('QUESTIONS', pop, 'meta', k, ok)
        ok = base[pop]['base'].shape == new[pop]['base'].shape; same &= ok
    print('CHECK_QUESTIONS', 'IDENTICAL' if same else 'DIFFERENT', flush=True); assert same


def branch_column(d, folder, name, pop):
    from evaluate_paired_sequence_objectives import zscore
    parts = []
    for r in range(4):
        with np.load(folder / f'{name}-pop{pop}-r{r}.npz') as z:
            assert np.array_equal(d['truth'][d['resample'] == r], z['truth'])
            parts.append(z['matrix'] if 'matrix' in z.files else zscore(z['prototype'] + 1.5 * z['linear']))
    return np.concatenate(parts).astype(np.float32)


def dev_data(base, pop, names, src, recomputed=False):
    """The development questions of one population with exactly the named experts and NO base score.
    recomputed=True: the sequence encoders are read from today's branch matrices as well (nothing from the archived baseline)."""
    d = base[pop]; cols = []
    for n in names:
        if n in HYB or (recomputed and n in SEQ9): col = branch_column(d, src / 'stack/branches', n, pop)
        elif n == RANK: col = branch_column(d, src / RANK / 'branches', RANK, pop)
        elif n == 'quality': col = branch_column(d, ROOT / 'quality_work', 'quality', pop)
        else:
            assert not recomputed, n + ' has no recomputation step'
            col = d['scores'][:, d['names'].index(n)]
        assert col.shape == d['base'].shape and np.isfinite(col).all(), n
        cols.append(col)
    return {'names': list(names), 'scores': np.stack(cols, 1).astype(np.float32), 'base': np.zeros_like(d['base']),
            'truth': d['truth'], 'owner': d['owner'], 'resample': d['resample'], 'meta': d['meta']}


def four_numbers(base, names, reg, folder, src, recomputed=False):
    from evaluate_decision_recovery import grouped_oof, fit_all, save_npz
    from conditional_fusion import predict, visible_features
    d = {p: dev_data(base, p, names, src, recomputed) for p in (1, 0)}
    score = {'pop1_oof': grouped_oof(d[1], reg, folder / 'inner'), 'pop0_oof': grouped_oof(d[0], reg, folder / 'discovery')}
    model = {p: fit_all(d[p], reg, folder / f'model_pop{p}.npz') for p in (1, 0)}
    for pop in (1, 0):
        score[f'pop{pop}_cross'] = predict(d[pop], visible_features(d[pop], False)[0], model[1 - pop])
    save_npz(folder / 'scores.npz', **score)
    return d, score, model


def compare(d, score, reference):
    from evaluate_paired_sequence_objectives import paired
    from player_v2_seq_train import official_score
    out = {}
    for key in KEYS:
        dd = d[int(key[3])]
        out[key] = paired(official_score(reference[key], dd['truth'])[0], official_score(score[key], dd['truth'])[0], dd['meta']['size'], dd['owner'])
    return out


def short(table):
    return {k: [round(v['before'], 5), round(v['after'], 5), round(v['gain'], 5), [round(x, 4) for x in v['gain_ci95_by_player']]] for k, v in table.items()}


def expert_folder(src, name):
    return src / ('models' if name in HYB else 'seq') / name


def dev_branches(a):
    """Development-pool score matrices of the embedding experts from today's development embeddings (same scorer as on 11-24)."""
    from rebuild96_stack import branches
    src = Path(a.src)
    files = {n: expert_folder(src, n) / 'dev_embeddings.npy' for n in HYB + SEQ9 if (expert_folder(src, n) / 'dev_export.json').exists()}
    branches({n: f for n, f in files.items() if not a.only or n in a.only}, src / 'stack/branches')
    print('CLEAN_BRANCHES_COMPLETE', sorted(files), flush=True)


def study(a):
    from evaluate_decision_recovery import load_baseline, grouped_oof, save_json, save_npz, value
    out = OUT / 'study'; out.mkdir(parents=True, exist_ok=True)
    save_json(out / 'declared.json', {'configurations': CONFIGS, 'reference_only': REFERENCE, 'regularisation': list(REGS), 'tolerance': TOLERANCE,
              'rule': 'smallest configuration whose best inner OOF is within the tolerance of the best of the three; base score = 0'})
    base = load_baseline(ROOT, ROOT / 'decision_evaluation')
    v15b = dict(np.load(ARCH / 'wave2/w2_add384_reg0.0003/scores.npz'))
    trials = []
    for name, names in {**CONFIGS, **REFERENCE}.items():
        d1 = dev_data(base, 1, names, ARCH)
        for reg in REGS:
            folder = out / f'{name}_reg{reg}'
            s = grouped_oof(d1, reg, folder / 'inner'); save_npz(folder / 'inner_scores.npz', scores=s)
            trials.append({'configuration': name, 'experts': len(names), 'reg': reg, 'inner_oof': value(d1, s)}); save_json(out / 'inner_trials.json', trials)
            print('INNER', json.dumps(trials[-1]), flush=True)
    best = {c: max((t for t in trials if t['configuration'] == c), key=lambda t: t['inner_oof']) for c in {**CONFIGS, **REFERENCE}}
    top = max(best[c]['inner_oof'] for c in CONFIGS)
    chosen = min((c for c in CONFIGS if best[c]['inner_oof'] >= top - TOLERANCE), key=lambda c: len(CONFIGS[c]))
    save_json(out / 'selection.json', {'configuration': chosen, 'reg': best[chosen]['reg'], 'inner_oof': best[chosen]['inner_oof'], 'experts': CONFIGS[chosen],
                                       'best_inner_by_configuration': {c: best[c] for c in best}})
    print('SELECTED', chosen, best[chosen]['reg'], flush=True)
    result = {'selection': chosen, 'reg': best[chosen]['reg'], 'inner_trials': trials, 'archived_matrices': True}
    for label, name in (('chosen', chosen), ('reference_K4_quality', 'K4_quality')):
        names = {**CONFIGS, **REFERENCE}[name]; reg = best[name]['reg']
        d, score, model = four_numbers(base, names, reg, out / f'{name}_reg{reg}', ARCH)
        table = compare(d, score, v15b)
        result[label] = {'configuration': name, 'reg': reg, 'vs_v15b': table, 'vs_v14l': {k: table[k]['after'] - V14L[k] for k in KEYS},
                         'weights': {str(p): {n: float(model[p]['coefficients'][i, 0] / model[p]['temperature']) for i, n in enumerate(names)} for p in (1, 0)}}
        print('FOUR', label, name, reg, json.dumps(short(table)), flush=True)
    result['status'] = 'complete'; save_json(out / 'results.json', result)
    print('CLEAN_STUDY_COMPLETE', flush=True)


def official_setup():
    data_path = ROOT / 'chal2/artifacts/v2-20261111/seq-data/pools.npz'
    data = np.load(data_path); layout = json.loads(data_path.with_suffix('.json').read_text())
    pools = ('official_public2', 'official_private2')
    rows = np.flatnonzero(np.isin(data['pool'], [layout[k]['index'] for k in pools]))
    mapping = np.full(len(data['color']), -1, np.int64); mapping[rows] = np.arange(len(rows))
    dev = np.load(ROOT / 'data/dev.npz'); out = {}
    for pool in pools:
        entry = layout[pool]; players, questions = entry['players'], entry['questions']
        pool_rows = np.flatnonzero(data['pool'] == entry['index'])
        refs, query = pool_rows[data['role'][pool_rows] == 0], pool_rows[data['role'][pool_rows] == 1]
        support = np.stack([mapping[refs[data['owner'][refs] == p]] for p in range(len(players))])
        query_index = mapping[query]; assert (support >= 0).all() and (query_index >= 0).all()
        size = np.asarray([q['num_games'] for q in questions]); qid = data['owner'][query]
        assert support.shape == (600, 10) and np.array_equal(np.bincount(qid), size)
        cohort = np.random.default_rng(20261115).choice(len(dev['color']), 12000, replace=False)
        out[pool] = {'players': players, 'questions': questions, 'size': size, 'cohort': cohort,
                     'colour': np.r_[data['color'][rows], dev['color'][cohort]].astype(int),
                     'fixed': {'support': support, 'q_games': query_index, 'q_id': qid, 'q_size': size}}
    return data_path, rows, out


def official_matrix(src, name, pool, setup, rows, pools_sha, device):
    """Official-pool score matrix of one embedding expert; cached with the sha256 of both embedding files."""
    from evaluate_decision_recovery import save_npz
    from evaluate_paired_sequence_objectives import unit, zscore, score_branch, sha
    folder = expert_folder(src, name)
    export = json.loads((folder / 'pools_export.json').read_text()); assert export['status'] == 'complete' and export['input_sha256'] == pools_sha
    assert np.array_equal(np.load(folder / 'pools_rows.npy'), rows) and sha(folder / 'pools_embeddings.npy') == export['embeddings_sha256']
    dev_sha = sha(folder / 'dev_embeddings.npy'); cache = src / 'official_matrices' / pool / f'{name}.npz'
    if cache.exists():
        with np.load(cache) as z:
            if str(z['pools_embeddings_sha256']) == export['embeddings_sha256'] and str(z['dev_embeddings_sha256']) == dev_sha and str(z['device']) == device:
                return z['matrix'], export['embeddings_sha256'], dev_sha
    emb = unit(np.load(folder / 'pools_embeddings.npy').astype(np.float64)); dev_emb = unit(np.load(folder / 'dev_embeddings.npy').astype(np.float64))
    assert len(emb) == len(rows) and len(dev_emb) == 50993
    s = setup[pool]; values = np.concatenate([emb, dev_emb[s['cohort']]])
    scores, head = score_branch(values, s['colour'], s['fixed'], np.arange(len(s['size'])), np.arange(len(emb), len(values)), torch.device(device))
    matrix = zscore(scores['prototype'].astype(np.float32) + 1.5 * scores['linear'].astype(np.float32)).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    save_npz(cache, matrix=matrix, pools_embeddings_sha256=np.array(export['embeddings_sha256']), dev_embeddings_sha256=np.array(dev_sha), device=np.array(device))
    print('OFFICIAL_MATRIX', pool, name, head.diagnostics['iterations'], flush=True)
    return matrix, export['embeddings_sha256'], dev_sha


def official(a):
    """Official matrices of every embedding expert whose two exports exist (so the slow CPU scoring can start early)."""
    from evaluate_paired_sequence_objectives import sha
    src = Path(a.src); data_path, rows, setup = official_setup(); pools_sha = sha(data_path)
    for name in HYB + SEQ9:
        if a.only and name not in a.only: continue
        folder = expert_folder(src, name)
        if not ((folder / 'pools_export.json').exists() and (folder / 'dev_export.json').exists()): continue
        for pool in setup:
            official_matrix(src, name, pool, setup, rows, pools_sha, a.device)
    print('CLEAN_OFFICIAL_COMPLETE', flush=True)


def final(a):
    """Four numbers and the submission file from matrices recomputed today (source folder --src, default $CHAL2_WORK)."""
    from evaluate_decision_recovery import save_json, save_npz, value
    from evaluate_paired_sequence_objectives import zscore, sha
    from conditional_fusion import fit, predict, visible_features
    from player_v2_seq_decode import decode
    from validate_submission import validate
    names = CONFIGS[a.config]; src = Path(a.src); out = OUT / a.tag
    embedded = [n for n in names if n in HYB or n in SEQ9]
    assert all(n in embedded or n == RANK for n in names), 'this expert has no recomputation step'
    assert not (out / 'manifest.json').exists(), 'a finished run is never overwritten'
    out.mkdir(parents=True, exist_ok=True)
    d, score, model = four_numbers(dev_questions(), names, a.reg, out / 'dev', src, recomputed=True)
    numbers = {k: float(value(d[int(k[3])], score[k])) for k in KEYS}
    print('FINAL_NUMBERS', json.dumps(numbers), flush=True)
    reference_path = ARCH / 'wave2/w2_add384_reg0.0003/scores.npz'       # v15b's development scores: comparison only, optional
    table = compare(d, score, dict(np.load(reference_path))) if reference_path.exists() else None
    if table: print('FINAL_FOUR', json.dumps(short(table)), flush=True)
    joined = {'names': list(names), **{k: np.concatenate([d[1][k], d[0][k]]) for k in ('scores', 'base', 'truth', 'owner', 'resample')},
              'meta': {k: np.concatenate([d[1]['meta'][k], d[0]['meta'][k]]) for k in d[1]['meta']}}
    gate = fit(joined, visible_features(joined, False)[0], np.arange(len(joined['truth'])), a.reg, 'cpu')
    save_npz(out / 'gate.npz', **gate, names=np.asarray(names))
    data_path, rows, setup = official_setup(); pools = tuple(setup)
    inputs = {'pools_npz': sha(data_path), 'pools_json': sha(data_path.with_suffix('.json')), 'dev_npz': sha(ROOT / 'data/dev.npz')}
    with (ROOT / 'reference_submission_v14l.csv').open() as f:
        baseline_rows = list(csv.reader(f))
    assert sha(ROOT / 'reference_submission_v14l.csv') == 'aa0833ad1f435ee1af1571018da9a6a32f8bb01a9bf55056f8a0fff8b272eb68'
    reference = {row[0]: row for row in baseline_rows[1:]}
    predictions = {}
    report = {'configuration': a.config, 'experts': names, 'reg': a.reg, 'base_score': 'zero', 'source': str(src), 'official_answers_used': False,
              'official_reference_pools_kept_separate': True, 'pools': {}, 'inputs_sha256': inputs,
              'weights_over_temperature': {n: float(w) for n, w in zip(names, gate['coefficients'][:, 0] / gate['temperature'])},
              'four_numbers': numbers, 'four_numbers_vs_v15b': table, 'vs_v14l': {k: numbers[k] - V14L[k] for k in KEYS}}
    for pool in pools:
        players, questions, size = setup[pool]['players'], setup[pool]['questions'], setup[pool]['size']
        cols = []
        for name in names:
            if name in embedded:
                matrix, pools_sha, dev_sha = official_matrix(src, name, pool, setup, rows, inputs['pools_npz'], a.device)
                inputs[name] = {'weights': sha(expert_folder(src, name) / ('final.pt' if name in HYB else 'best.pt')), 'pools_embeddings': pools_sha, 'dev_embeddings': dev_sha}
                cols.append(matrix)
            else:
                cols.append(np.load(src / RANK / 'official' / f'{pool}.npy').astype(np.float32))    # rows = questions, columns = candidates (pools.json order)
            assert cols[-1].shape == (len(size), 600) and np.isfinite(cols[-1]).all()
        dd = {'names': list(names), 'scores': np.stack(cols, 1), 'base': np.zeros((len(size), 600), np.float32), 'meta': {'size': size}}
        style = zscore(predict(dd, visible_features(dd, False)[0], gate))
        decoded = decode(style, size, 8.)
        top = np.argsort(-(decoded + 1e-9 * zscore(style)), axis=1, kind='stable')[:, :5]
        directory = out / pool; directory.mkdir(exist_ok=True)
        np.save(directory / 'scores.npy', style); np.save(directory / 'decoded_scores.npy', decoded); np.save(directory / 'expert_matrices.npy', dd['scores'])
        same14, margin = 0, np.sort(decoded, 1)
        with (directory / 'predictions.csv').open('w', newline='') as f:
            writer = csv.writer(f); writer.writerow(['question_id', 'top_1', 'top_2', 'top_3', 'top_4', 'top_5'])
            for q, t in zip(questions, top):
                row = [q['question_id']] + [players[i] for i in t]
                writer.writerow(row); assert row[0] not in predictions; predictions[row[0]] = row
                same14 += int(reference[row[0]][1] == row[1])
        report['pools'][pool] = {'questions': len(questions), 'top1_same_as_v14l': same14,
                                 'smallest_gap_between_5th_and_6th_decoded_score': float((margin[:, -5] - margin[:, -6]).min())}
    assembled, kept = [baseline_rows[0]], 0
    for row in baseline_rows[1:]:
        if row[0] in predictions:
            assembled.append(predictions.pop(row[0]))
        else:
            assert row[0].startswith(('pub_q_', 'priv_q_')); assembled.append(row); kept += 1       # old pools: unchanged since submission_assignment.csv (11-04)
    assert not predictions and kept == 800 and len(assembled) == 1601
    target = out / f'submission_clean_{a.config}.csv'
    with target.open('w', newline='') as f:
        csv.writer(f).writerows(assembled)
    report.update(status='complete', old_rows_kept=kept, submission_sha256=sha(target),
                  validation=validate(target, ROOT / 'data/official_tests.zip', mode='updated'), official_score_measured=False)
    save_json(out / 'manifest.json', report)
    print('CLEAN_BUILD', json.dumps({k: report[k] for k in ('configuration', 'reg', 'weights_over_temperature', 'pools', 'submission_sha256', 'vs_v14l')}), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('study', 'branches', 'official', 'final', 'check-questions')); p.add_argument('--threads', type=int, default=6)
    p.add_argument('--config', choices=tuple(CONFIGS)); p.add_argument('--reg', type=float); p.add_argument('--tag', default='run1')
    p.add_argument('--only', nargs='*', help='branches / official: only these experts')
    p.add_argument('--src', default=str(NEW)); p.add_argument('--device', default='cpu', help='device of the official-pool branch scorer (cpu = deterministic)')
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    {'study': study, 'branches': dev_branches, 'official': official, 'final': final, 'check-questions': check_questions}[args.command](args)
