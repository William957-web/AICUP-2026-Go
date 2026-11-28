#!/usr/bin/env python3
"""Resumable sparse/dense Main-teacher features using canonicalC++ inputs."""
import os
os.environ.setdefault('KATAGO_FLEX_ATTENTION', '0')
os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, value):
    temporary = path.with_suffix('.partial')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


class Games(Dataset):
    def __init__(self, data, rows, library, slots, own_cap):
        self.data, self.rows, self.library_path = data, rows, library
        self.slots, self.own_cap = slots, own_cap
        self.arrays = self.native = None
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        from native_katago_inputs import NativeInputs
        if self.arrays is None:
            with np.load(self.data) as z:
                self.arrays = {key: z[key] for key in ('tokens', 'offsets', 'color', 'hd')}
            self.native = NativeInputs(self.library_path)
        data = self.arrays
        row = int(self.rows[i])
        tokens = data['tokens'][data['offsets'][row]:data['offsets'][row+1]]
        moves = (tokens % 361).astype(np.uint16) | ((tokens >= 361).astype(np.uint16) << 15)
        assert np.array_equal(moves >> 15, np.arange(len(moves)) % 2)
        target = int(data['color'][row])
        eligible = np.flatnonzero(((moves >> 15) == target) & ((moves & 32767) < 361))[:self.own_cap]
        n = min(len(eligible), self.slots)
        assert n > 0
        own = np.arange(n) if n == len(eligible) else np.r_[np.arange(4), np.linspace(4, len(eligible)-1, n-4).astype(int)]
        sp, gl, ac, legal = self.native.positions(moves, target, int(data['hd'][row]), eligible[own])
        spatial = np.zeros((self.slots, 22, 19, 19), np.float32)
        glob = np.zeros((self.slots, 19), np.float32)
        action = np.zeros(self.slots, np.int64)
        mask = np.zeros((self.slots, 362), bool)
        mask[:, 361] = True
        index = np.zeros(self.slots, np.int16)
        spatial[:n], glob[:n], action[:n], mask[:n], index[:n] = sp, gl, ac, legal, own
        return i, spatial, glob, action, mask, index, np.int16(n)


def worker_init(_):
    torch.set_num_threads(1)


@torch.inference_mode()
def run(a):
    assert torch.cuda.is_available(), 'GPU only'
    os.umask(0o077)
    assert 4 <= a.slots <= a.own_cap <= 160
    assert a.batch_games > 0 and a.checkpoint_games > 0
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    sys.path.insert(0, str(a.root/'chal2'))
    import transformer_decision_features as main
    audit = json.loads((a.root/'teacher_input_semantics_audit.json').read_text())
    assert audit['status'] == 'validated_for_canonicalV7_future_experiments'
    assert audit['library_sha256'] == sha(a.library)
    model, _ = main.load_teacher(a.root/'models/main.ckpt', a.root/'official_main/python', torch.device('cuda'))
    with np.load(a.data) as z:
        total = len(z['color'])
    rows = np.load(a.rows).astype(np.int64) if a.rows else np.arange(total, dtype=np.int64)
    count = len(rows)
    assert count > 0 and len(np.unique(rows)) == count and rows.min() >= 0 and rows.max() < total
    a.output.mkdir(parents=True, exist_ok=True)
    contract = {'data_sha256': sha(a.data), 'games': count,
        'rows_sha256': hashlib.sha256(rows.tobytes()).hexdigest(),
        'main_checkpoint_sha256': main.CHECKPOINT_SHA256, 'precision': 'float16', 'slots': a.slots,
        'own_move_cap': a.own_cap, 'width': 1155, 'torch_version': torch.__version__,
        'input_backend': 'officialC++ canonicalV7, corrected double-ko semantics',
        'native_library_sha256': sha(a.library), 'input_audit_sha256': sha(a.root/'teacher_input_semantics_audit.json'),
        'extractor_sha256': sha(Path(__file__)), 'native_binding_sha256': sha(a.root/'native_katago_inputs.py'),
        'teacher_feature_source_sha256': sha(a.root/'chal2/transformer_decision_features.py'),
        'batch_games': a.batch_games, 'teacher_inputs': 'History, target colour and HD0/1 only.'}
    value_path = a.output/(a.name+'_main_values.npy')
    meta_path = a.output/(a.name+'_meta.npz')
    progress = a.output/'progress.json'
    if progress.exists():
        prior = json.loads(progress.read_text())
        assert prior['contract'] == contract
        done = prior['completed']
        values = np.load(value_path, mmap_mode='r+')
        with np.load(meta_path) as z:
            meta = dict(z)
    else:
        done = 0
        values = np.lib.format.open_memmap(value_path, mode='w+', dtype=np.float16, shape=(count, a.slots, 1155))
        meta = {'rows': rows, 'loc': np.zeros((count, a.slots), np.int16),
                'idx': np.zeros((count, a.slots), np.int16), 'n': np.zeros(count, np.int16)}
    def checkpoint():
        values.flush()
        pending = meta_path.with_suffix('.partial')
        with pending.open('wb') as f:
            np.savez(f, **meta)
        pending.replace(meta_path)
        save(progress, {'contract': contract, 'completed': done, 'games': count})
    checkpoint()
    started, initial = time.monotonic(), done
    dataset = Games(a.data, rows, a.library, a.slots, a.own_cap)
    loader = DataLoader(Subset(dataset, range(done, count)), batch_size=a.batch_games, shuffle=False,
        num_workers=a.workers, pin_memory=True, worker_init_fn=worker_init,
        multiprocessing_context='spawn' if a.workers else None)
    saved_at = done
    for index, sp, gl, ac, legal, own, n in loader:
        index = index.numpy()
        assert np.array_equal(index, np.arange(done, done+len(index)))
        valid = torch.arange(a.slots)[None] < n[:, None]
        used = int(valid.sum())
        batch = [value[valid].cuda(non_blocking=True) for value in (sp, gl, ac, legal)]
        pad = a.batch_games*a.slots-used
        if pad:
            batch = [torch.cat([value, value[:1].expand(pad, *value.shape[1:])]) for value in batch]
        with torch.autocast('cuda', dtype=torch.float16):
            output = main.decision_features(model, *batch, a.root/'official_main/python')[:used]
        block = np.zeros((len(index), a.slots, 1155), np.float16)
        result = output.cpu().numpy().astype(np.float16)
        assert np.isfinite(result).all()
        block[valid.numpy()] = result
        values[index] = block
        meta['loc'][index], meta['idx'][index], meta['n'][index] = ac.numpy(), own.numpy(), n.numpy()
        done += len(index)
        if done-saved_at >= a.checkpoint_games or done == count or (a.max_games_per_run and done-initial >= a.max_games_per_run):
            checkpoint()
            saved_at = done
            print('NATIVE_MAIN_VIEWS', json.dumps({'completed': done, 'games': count,
                'games_per_second': (done-initial)/max(time.monotonic()-started, 1e-9),
                'slots': a.slots, 'seconds': time.monotonic()-started}), flush=True)
        if a.max_games_per_run and done-initial >= a.max_games_per_run and done < count:
            print('NATIVE_MAIN_PAUSED_AT_REQUESTED_CHECKPOINT', done, flush=True)
            return
    assert done == count
    checkpoint()
    save(a.output/'complete.json', {'status': 'complete', 'contract': contract,
        'values': {'main': {'file': value_path.name, 'bytes': value_path.stat().st_size, 'sha256': sha(value_path)}},
        'meta_sha256': sha(meta_path), 'seconds_this_run': time.monotonic()-started, 'labels_used': False})
    print('NATIVE_MAIN_COMPLETE', count, a.slots, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'data', 'library', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--rows', type=Path)
    p.add_argument('--name', default='train')
    p.add_argument('--slots', type=int, default=96)
    p.add_argument('--own-cap', type=int, default=160)
    p.add_argument('--batch-games', type=int, default=8)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--checkpoint-games', type=int, default=4096)
    p.add_argument('--max-games-per-run', type=int)
    run(p.parse_args())
