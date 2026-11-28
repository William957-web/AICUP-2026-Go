#!/usr/bin/env python3
"""Opponent-identity rank evidence as a chal2 expert ("idrank")   (2026-11-24, Colab only; never tried before)

Idea carried over from the rank task (chal1/identity): the organisers' training games are listed once, under one labelled
player, and the other side is usually another training account.  A recogniser trained on every training player's own
games names that other side; the label of a named opponent says a lot about the owner's rank (the server pairs similar
ranks), and this evidence is nearly independent of playing style.  In chal2 the stack only has rank read from style
embeddings (`rank_own_opp`, 46% exact from ten references); knowing the true rank on both sides was worth +0.10.

For every game g (development games, official reference and question games) the OPPONENT side is given to the two
all-player recognisers of the rank task (seqa, seqa3; averaged), and chal1/identity/idread.py turns the identity
posterior into a likelihood over the owner's label, l_g(L) = u + A_g(L)  (tables from confident identifications,
alpha 15, temperature 0.7, u 0.3 = the rank task's settings, not tuned here).  The tables leave out every game owned by
a chal2 development player, so a development game never meets its own owner's label.  No chal2 rank label is used.

For a pool:  log P_c(L) = log-normalised  gamma * sum over the candidate's ten references of log l_g(L)   (gamma 0.5)
             expert(q, c) = log sum_L P_c(L) * prod_{g in q} l_g(L)^gamma  -  log mean_L prod_{g in q} l_g(L)^gamma
= log Bayes factor "question has the candidate's rank" against "any rank" (0 when the question carries no evidence).
The matrix is used raw, divided by one constant (the median row standard deviation over the development pools).

  python3 idrank_channel.py            writes $CHAL2_WORK/idrank/{branches/idrank-pop*-r*.npz, official/*.npy, report.json}
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(os.environ.get('CHAL2_ROOT', Path(__file__).resolve().parents[1])); WORK = Path(os.environ.get('CHAL2_WORK', ROOT / 'work')); ID = WORK / 'chal1id'
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'chal2')); sys.path.insert(0, str(ID))
FEAT = np.dtype([('loc', '<u2'), ('c8', '<u2'), ('misc', '<u2'), ('relopp', '<u2'), ('relown', '<u2'), ('idx', '<u2'), ('c12', '<u4'), ('ploc', '<u2'), ('pad', '<u2')])
M = 160
TAGS = ('seqa', 'seqa3')


class Net(nn.Module):          # chal1/identity/seq_id.py, unchanged
    def __init__(s, d, layers, heads, C):
        super().__init__()
        E = lambda n: nn.Embedding(n, d)
        s.loc, s.c8, s.c12, s.nl, s.cap, s.dl, s.line, s.ro, s.rw, s.idx, s.pos, s.glob, s.ploc = E(362), E(65536), E(131072), E(8), E(4), E(8), E(8), E(291), E(291), E(400), E(M), E(4), E(363)
        s.inorm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True, activation='gelu')
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, C)

    def forward(s, b):
        n = b['n'].long(); L_ = int(n.max().clamp(min=1)); B = len(n); ar = torch.arange(L_, device=n.device)[None, :]
        pad = ar >= n[:, None]
        misc = b['misc'][:, :L_].long()
        x = (s.loc(b['loc'][:, :L_].long()) + s.c8(b['c8'][:, :L_].long()) + s.c12(b['c12'][:, :L_].long()) + s.nl(misc & 7) + s.cap((misc >> 3) & 3) + s.dl((misc >> 5) & 7)
             + s.line((misc >> 8) & 7) + s.ro(b['ro'][:, :L_].long()) + s.rw(b['rw'][:, :L_].long()) + s.idx(b['idx'][:, :L_].long()) + s.ploc(b['ploc'][:, :L_].long()) + s.pos(ar.expand(B, L_)))
        g = s.glob(b['black'].long() * 2 + b['hd'].clamp(max=1))[:, None, :]
        x = s.inorm(torch.cat([g, x], 1)); pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=n.device), pad], 1)
        return s.out(s.norm(s.enc(x, src_key_padding_mask=pad)[:, 0]))


def opponent_side(lib, data):
    """Per-move features of the side that is NOT the labelled player, for every game of a chal2 npz."""
    tokens, offsets = data['tokens'], data['offsets'].astype(np.int64)
    count = len(offsets) - 1
    target_black = data['color'][:count].astype(np.int64) == 0
    parts = {k: [] for k in ('loc', 'c8', 'c12', 'misc', 'ro', 'rw', 'idx', 'ploc', 'n')}
    for start in range(0, count, 10000):
        stop = min(start + 10000, count)
        piece = tokens[offsets[start]:offsets[stop]].astype(np.int64)
        moves = np.ascontiguousarray(((piece >= 361).astype(np.uint16) << 15) | (piece % 361).astype(np.uint16))
        offs = np.ascontiguousarray(offsets[start:stop + 1] - offsets[start])
        n = stop - start
        fb, fw = np.zeros((n, M), dtype=FEAT), np.zeros((n, M), dtype=FEAT); nb, nw = np.zeros(n, np.int32), np.zeros(n, np.int32)
        lib.batch_features(moves.ctypes.data, offs.ctypes.data, n, fb.ctypes.data, fw.ctypes.data, M, nb.ctypes.data, nw.ctypes.data)
        opp_black = ~target_black[start:stop]
        f = np.where(opp_black[:, None], fb, fw)
        parts['n'].append(np.where(opp_black, nb, nw).astype(np.int16))
        parts['loc'].append(f['loc'].astype(np.int16)); parts['c8'].append(f['c8'].astype(np.int32)); parts['c12'].append((f['c12'] % 131071).astype(np.int32))
        parts['misc'].append(f['misc'].astype(np.int16)); parts['ro'].append(f['relopp'].astype(np.int16)); parts['rw'].append(f['relown'].astype(np.int16))
        parts['idx'].append(f['idx'].astype(np.int16)); parts['ploc'].append(f['ploc'].astype(np.int16))
    side = {k: torch.from_numpy(np.concatenate(v)) for k, v in parts.items()}
    side['black'] = torch.from_numpy(~target_black); side['hd'] = torch.from_numpy(data['hd'][:count].astype(np.int64))
    return side, target_black, data['hd'][:count].astype(np.int64)


@torch.inference_mode()
def identify(net, side, class_rank, temperature):
    R1 = torch.zeros(len(class_rank), 10, device='cuda'); R1[torch.arange(len(class_rank)), torch.as_tensor(class_rank, device='cuda')] = 1.
    top5, p5, post, p1 = [], [], [], []
    count = len(side['n'])
    for start in range(0, count, 2048):
        b = {k: v[start:start + 2048].cuda() for k, v in side.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = net(b).float()
        t = lg.topk(5, 1).indices; p = torch.softmax(lg / temperature, 1)
        top5.append(t.cpu().numpy()); p5.append(p.gather(1, t).cpu().numpy()); post.append((p @ R1).cpu().numpy())
        p1.append(torch.softmax(lg, 1).max(1).values.cpu().numpy())
    return np.concatenate(top5), np.concatenate(p5), np.concatenate(post), np.concatenate(p1)


def game_evidence(lib, data, readouts, nets, a, hidden=None):
    """hidden[tag] = classes whose identity must not be used (their probability stays in the rank-level remainder)."""
    side, target_black, hd = opponent_side(lib, data)
    A = 0.; named = 0.
    for tag in TAGS:
        top5, p5, post, p1 = identify(nets[tag], side, readouts[tag].cr, a.temperature)
        if hidden is not None:
            p5 = np.where(hidden[tag][top5], 0., p5); p1 = np.where(hidden[tag][top5[:, 0]], 0., p1)
        A = A + readouts[tag].game_terms(top5, p5, post, hd, target_black) / len(TAGS)
        named = named + p1 / len(TAGS)
    assert np.isfinite(A).all() and (A >= 0).all()
    return np.log(a.u + A), named


def compatibility(logl, support, question_games, question_id, questions, gamma):
    """[questions, candidates] log Bayes factor; rows follow the given question order."""
    cand = gamma * logl[support].sum(1)                                           # [C, 10 labels]
    cand = cand - torch.logsumexp(torch.as_tensor(cand), 1).numpy()[:, None]      # log P_c(L), uniform prior
    q = np.zeros((questions, 10)); np.add.at(q, question_id, gamma * logl[question_games])
    joint = torch.logsumexp(torch.as_tensor(q)[:, None, :] + torch.as_tensor(cand)[None, :, :], 2).numpy()
    return joint - (torch.logsumexp(torch.as_tensor(q), 1).numpy() - np.log(10.))[:, None], cand


def main(a):
    from idread import Readout
    import player_v2_famb_train as fb
    from player_v2_seq_train import make_pools
    OUT = WORK / a.name
    OUT.mkdir(exist_ok=True); (OUT / 'branches').mkdir(exist_ok=True); (OUT / 'official').mkdir(exist_ok=True)
    lib = fb.load_library(ROOT / 'chal2/famb/goseq.c')
    lib.batch_features.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    dev_players = json.loads((ROOT / 'chal2/artifacts/v2-20261111/seq-data/dev_players.json').read_text())
    dev_players = list(dev_players) if not isinstance(dev_players, dict) else list(dev_players)
    readouts, nets, hidden = {}, {}, {}
    for tag in TAGS:
        ev = np.load(ID / f'ev_{tag}.npz'); bank = np.load(ID / f'bank_{tag}.npz')
        hidden[tag] = np.isin(ev['class_player'], np.asarray(dev_players))
        present = np.isin(np.asarray(dev_players), np.unique(bank['owner'])).mean()
        readouts[tag] = Readout(tag, exclude_owners=dev_players, alpha=a.alpha, bank=bank, ev={'class_rank': ev['class_rank'], 'class_player': ev['class_player']})
        net = Net(256, 6, 8, len(ev['class_rank'])).cuda().eval()
        net.load_state_dict(torch.load(ID / f'model_{tag}.pt', map_location='cuda'))
        nets[tag] = net
        print('READOUT', tag, 'development players found among bank owners', round(float(present), 4), 'bank games kept', readouts[tag].n_bank,
              'confident table games', readouts[tag].n_conf, flush=True)
    report = {'settings': {'u': a.u, 'gamma': a.gamma, 'alpha': a.alpha, 'temperature': a.temperature, 'models': list(TAGS),
                           'development_classes_hidden_in_development_games': bool(a.hide_dev_classes)}, 'pools': {}}
    dev = np.load(ROOT / 'data/dev.npz')
    logl, named = game_evidence(lib, dev, readouts, nets, a, hidden if a.hide_dev_classes else None)
    np.savez(OUT / 'games_dev.npz', logl=logl.astype(np.float32), named=named.astype(np.float32))
    rank = dev['rank'].astype(int)                              # diagnostics only; never enters the expert
    report['dev_games'] = {'named_p50': float((named >= .5).mean()), 'named_p90': float((named >= .9).mean()),
                           'single_game_rank_exact': float((logl.argmax(1) == rank).mean()),
                           'single_game_rank_exact_when_named_p50': float((logl.argmax(1) == rank)[named >= .5].mean()),
                           'single_game_rank_within1_when_named_p50': float((np.abs(logl.argmax(1) - rank) <= 1)[named >= .5].mean())}
    print('DEV_GAMES', json.dumps(report['dev_games']), flush=True)
    pools = {(p['population'], p['resample']): p for p in make_pools(dev['player'], dev['population'], 4, 20261112)}
    raw, sd = {}, []
    for (pop, r), p in sorted(pools.items()):
        key = f'pop{pop}-r{r}'
        rows = np.asarray(json.loads((ROOT / 'recovered_v14d/stack_root/harness' / (key + '.json')).read_text())['harness_question_index'])
        games = np.concatenate([p['q_games'][p['q_id'] == q] for q in rows]); size = p['q_size'][rows]
        matrix, cand = compatibility(logl, p['support'], games, np.repeat(np.arange(len(rows)), size), len(rows), a.gamma)
        truth = p['q_owner'][rows]
        cand_rank = np.array([np.bincount(rank[s], minlength=10).argmax() for s in p['support']])
        order = (matrix > matrix[np.arange(len(truth)), truth][:, None]).sum(1) + 1
        credit = np.where(order <= 5, np.exp(-(order - 1.)), 0.)
        report['pools'][key] = {'candidate_rank_exact_from_ten_references': float((cand.argmax(1) == cand_rank).mean()),
                                'candidate_rank_within1': float((np.abs(cand.argmax(1) - cand_rank) <= 1).mean()),
                                'alone_by_size': {str(n): float(credit[size == n].mean()) for n in (1, 2, 3, 5)},
                                'row_sd_median': float(np.median(matrix.std(1)))}
        raw[key] = (matrix, truth); sd.append(matrix.std(1))
        print('POOL', key, json.dumps(report['pools'][key]), flush=True)
    scale = float(np.median(np.concatenate(sd))); report['scale'] = scale
    for key, (matrix, truth) in raw.items():
        np.savez(OUT / 'branches' / f'{a.name}-{key}.npz', matrix=(matrix / scale).astype(np.float32), truth=truth)
    path = ROOT / 'chal2/artifacts/v2-20261111/seq-data/pools.npz'
    data = np.load(path); layout = json.loads(path.with_suffix('.json').read_text())
    logl_pool, named_pool = game_evidence(lib, data, readouts, nets, a)
    np.savez(OUT / 'games_pools.npz', logl=logl_pool.astype(np.float32), named=named_pool.astype(np.float32))
    report['official'] = {}
    for pool in ('official_public2', 'official_private2', 'bench_discovery'):
        entry = layout[pool]; rows = np.flatnonzero(data['pool'] == entry['index'])
        refs, query = rows[data['role'][rows] == 0], rows[data['role'][rows] == 1]
        support = np.stack([refs[data['owner'][refs] == c] for c in range(len(entry['players']))])
        matrix, _ = compatibility(logl_pool, support, query, data['owner'][query], len(entry['questions']), a.gamma)
        np.save(OUT / 'official' / f'{pool}.npy', (matrix / scale).astype(np.float32))
        report['official'][pool] = {'named_p50': float((named_pool[rows] >= .5).mean()), 'named_p90': float((named_pool[rows] >= .9).mean()),
                                    'row_sd_median_raw': float(np.median(matrix.std(1))), 'questions': len(entry['questions'])}
        print('OFFICIAL', pool, json.dumps(report['official'][pool]), flush=True)
    (OUT / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print('IDRANK_COMPLETE', flush=True)


if __name__ == '__main__':
    assert torch.cuda.is_available(), 'GPU only'
    os.umask(0o077); torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(float(os.environ.get('IDRANK_GPU_FRACTION', '.1')))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--u', type=float, default=.3); p.add_argument('--gamma', type=float, default=.5)
    p.add_argument('--alpha', type=float, default=15.); p.add_argument('--temperature', type=float, default=.7)
    p.add_argument('--name', default='idrank', help='output folder under $CHAL2_WORK and expert name')
    p.add_argument('--hide-dev-classes', action='store_true',
                   help='development games only: an opponent recognised as a development account is treated as unnamed, as an official '
                        'player met by an official candidate would be (official players are not classes of the recognisers)')
    main(p.parse_args())
