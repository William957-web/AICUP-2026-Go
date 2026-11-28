#!/usr/bin/env python3
"""Export either original sequence-encoder family on arbitrary packed games.

Only tokens, offsets, target colour and handicap enter inference. Explicit
input row indices accompany every export, including partial-row exports.
"""
import os
os.environ.setdefault('NUMBA_NUM_THREADS', '1')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def number(config, name, default):
    value = config.get(name, default)
    return default if value is None or str(value) == 'None' else int(value)


def load_encoder(saved, device):
    state, cfg = saved['model'], saved['config']
    if 'classifier' in state and 'point.weight' in state:
        import player_v2_seq_train as seq
        net = seq.SeqEncoder(state['classifier'].shape[0], width=state['point.weight'].shape[1],
            layers=number(cfg, 'layers', 6), heads=number(cfg, 'heads', 8),
            hidden=state['blocks.0.up.weight'].shape[0], dropout=float(cfg.get('dropout', .1)),
            max_len=state['ply.weight'].shape[0], out=state['head.weight'].shape[0],
            board='b_cap.weight' in state, board2='c_ko.weight' in state,
            rank_classes=state['rank_head.weight'].shape[0] if 'rank_head.weight' in state else 0,
            mask_head='mask_token' in state, skip_opening=number(cfg, 'skip_opening', 0))
        family = 'whole_sequence'
    elif 'out.weight' in state and 'c8.weight' in state:
        import player_v2_famb_train as fb
        assert 'teacher_projection.weight' not in state, 'Teacher hybrids need their aligned teacher-cache exporter'
        width = state['loc.weight'].shape[1]
        net = fb.Net(width, number(cfg, 'layers', 6), number(cfg, 'heads', 8),
            state['out.weight'].shape[0], state['pos.weight'].shape[0], number(cfg, 'skip_moves', 0),
            mask_head='mask_token' in state, board='b_cap.weight' in state,
            cnn=number(cfg, 'cnn', 0), cnn_channels=number(cfg, 'cnn_channels', 32),
            cnn_from=number(cfg, 'cnn_from', number(cfg, 'skip_moves', 0)),
            cnn_blocks=number(cfg, 'cnn_blocks', 2), cnn_global=str(cfg.get('cnn_global', False)) == 'True',
            cells='cell_in.weight' in state, no_c12=str(cfg.get('no_c12', False)) == 'True',
            episodic_scale=30. if 'epi_log_scale' in state else 0.,
            rank_classes=state['rank_out.weight'].shape[0] if 'rank_out.weight' in state else 0)
        family = 'own_sequence'
    else:
        raise ValueError('Unknown sequence encoder family')
    net.load_state_dict(state, strict=True)
    return net.to(device).eval(), family


@torch.inference_mode()
def run(a):
    assert torch.cuda.is_available(), 'GPU only'
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    checkpoint_sha = sha(a.checkpoint)
    if a.checkpoint_sha256:
        assert checkpoint_sha == a.checkpoint_sha256
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    net, family = load_encoder(saved, torch.device('cuda'))
    del saved
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output/(a.name+'_embeddings.npy')
    assert not target.exists(), 'Choose a fresh export path'
    with np.load(a.data) as z:
        offsets, tokens = z['offsets'], z['tokens']
        total = len(offsets)-1
        rows = np.load(a.rows).astype(np.int64) if a.rows else np.arange(total, dtype=np.int64)
        assert len(rows) and len(np.unique(rows)) == len(rows)
        assert rows.min() >= 0 and rows.max() < total
        length = offsets[rows+1]-offsets[rows]
        assert (length > 0).all() and np.isin(z['hd'][rows], [0, 1]).all()
        compact = np.concatenate([tokens[offsets[i]:offsets[i+1]] for i in rows])
        raw_path = a.output/(a.name+'_temporary_input.npz')
        np.savez(raw_path, tokens=compact, offsets=np.r_[0, length.cumsum()],
                 color=z['color'][rows], hd=z['hd'][rows])
    board_path = raw_path.with_name(raw_path.stem+'_board.npz')
    if net.board:
        from player_v2_seq_board import board_features
        with np.load(raw_path) as z:
            code, pat, code2, pat5, _ = board_features(z['tokens'], z['offsets'])
        np.savez(board_path, code=code, pat=pat, code2=code2, pat5=pat5)
    if family == 'whole_sequence':
        import player_v2_seq_train as seq
        data = seq.Games(raw_path, torch.device('cuda'), board=net.board, board2=net.board2)
        embeddings = seq.embed_all(net, data, net.max_len, a.batch, True)
    else:
        import player_v2_famb_train as fb
        lib = fb.load_library(a.goseq)
        data, _, count = fb.side_features(lib, raw_path, net.pos.num_embeddings, torch.device('cuda'),
            board=net.board, cnn=net.cnn_k, cnn_from=net.cnn_from, cells=net.cells)
        assert count == len(rows)
        embeddings = fb.embed_all(net, data, count, True, a.batch)
    assert len(embeddings) == len(rows) and np.isfinite(embeddings).all()
    pending = target.with_suffix('.partial')
    with pending.open('wb') as f:
        np.save(f, embeddings.astype(np.float16))
    pending.replace(target)
    np.save(a.output/(a.name+'_rows.npy'), rows)
    raw_path.unlink()
    if board_path.exists():
        board_path.unlink()
    report = {'status': 'complete', 'family': family, 'input_sha256': sha(a.data),
              'checkpoint_sha256': checkpoint_sha, 'input_games': total, 'exported_games': len(rows),
              'complete_coverage': bool(np.array_equal(rows, np.arange(total))),
              'embedding_width': embeddings.shape[1], 'embeddings_sha256': sha(target),
              'rows_sha256': hashlib.sha256(rows.tobytes()).hexdigest(),
              'encoder_source_sha256': sha(Path(seq.__file__) if family == 'whole_sequence' else Path(fb.__file__)),
              'preprocessing_source_sha256': {
                  'board': sha(Path(__file__).with_name('player_v2_seq_board.py')) if net.board else None,
                  'goseq': sha(a.goseq) if family == 'own_sequence' else None},
              'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(),
              'exporter_sha256': sha(Path(__file__)), 'source_or_query_labels_used_for_inference': False}
    (a.output/(a.name+'_export.json')).write_text(json.dumps(report, indent=2)+'\n')
    print('LEGACY_SEQUENCE_EXPORT', json.dumps(report), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'data', 'goseq', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--checkpoint-sha256')
    p.add_argument('--rows', type=Path)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--name', default='pools')
    run(p.parse_args())
