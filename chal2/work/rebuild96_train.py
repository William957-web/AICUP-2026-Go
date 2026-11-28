#!/usr/bin/env python3
"""Rebuild of v14l's multi-view KataGo hybrids on Colab (2026-11-24; the files on the lab workstation were no longer reachable).

v14l's hybrids were trained on the lab workstation from the 411,290 cap-128 source games with 32 / 48 / 96 KataGo positions per game
(views A..F).  Only two 16-position parents survive (hyb_big512x8_a128 on Colab, hyb_big384_a128 in the team backup).
Here each rebuilt model continues one surviving parent on the same 411,290 games with the canonical C++ 96-position
features of review/extract_native_main_views.py (first 4 own moves + evenly spaced ones inside the encoder window, the
coverage views A..F had):
    R512_96  = hyb_big512x8_a128 + 96 positions   (stands in for hyb_big512x8_abcdef)
    R384_48  = hyb_big384_a128   + 48 positions   (stands in for hyb_big384_abc)
    R384_32  = hyb_big384_a128   + 32 positions   (stands in for hyb_big384_ab)
A model with K < 96 positions keeps all slots of a game with at most K of them, otherwise slots 0-3 plus K-4 evenly spaced
ones (slot_subset).  Loss and schedule are the hybrid recipe used on the lab workstation (classification with label smoothing 0.1 +
0.5 masked move + leave-one-game-out episodic, lr 1e-4, move drop 0.15, mask 0.15, 8 games per player per group, batch 512,
AdamW, 10% warm-up then cosine); the number of epochs is fixed in advance and the final epoch is used (no development
evaluation during training, development labels never read).

  train:  python3 rebuild96_train.py train --name R512_96 --parent $CHAL2_ROOT/models/hyb_big512x8_a128.pt --slots 96
  embed:  python3 rebuild96_train.py embed --name R512_96 --set dev      (or --set pools: Public2 + Private2 games)
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(os.environ.get('CHAL2_ROOT', Path(__file__).resolve().parents[1]))
WORK = Path(os.environ.get('CHAL2_WORK', ROOT / 'work'))
TOTAL = 96
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'chal2'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def slot_subset(n, k):
    """n = valid slots per game (slots are ordered by own-move index).  Returns the chosen slots [games, k] and the
    number of valid ones min(n, k).  Chosen slots of long games are distinct because their spacing exceeds 1."""
    n = n.astype(np.int64)
    sel = np.tile(np.arange(k, dtype=np.int64), (len(n), 1))
    rows = np.flatnonzero(n > k)
    if len(rows):
        t = np.linspace(0., 1., k - 4)[None]
        sel[rows, 4:] = (4 + t * (n[rows, None] - 1 - 4)).astype(np.int64)
        assert (np.diff(sel[rows], axis=1) > 0).all() and (sel[rows, -1] == n[rows] - 1).all()
    return sel, np.minimum(n, k).astype(np.int16)


class Data:
    """Raw one-side move features (goseq) plus the cached teacher values of the chosen slots."""

    def __init__(self, data_path, features, name, slots, scratch):
        import player_v2_famb_train as fb
        from train_full_human_teacher_pair import check_alignment
        report = json.loads((features / 'complete.json').read_text())
        assert report['status'] == 'complete' and report['contract']['slots'] == TOTAL
        self.data_sha256 = sha(data_path)
        assert report['contract']['data_sha256'] == self.data_sha256
        meta_path = features / (name + '_meta.npz')
        assert sha(meta_path) == report['meta_sha256']
        self.feature_report_sha256 = sha(features / 'complete.json')
        self.meta = dict(np.load(meta_path))
        value_path = features / report['values']['main']['file']
        assert value_path.stat().st_size == report['values']['main']['bytes']
        self.values = np.load(value_path, mmap_mode='r')
        rows = self.meta['rows'].astype(np.int64)
        assert self.values.shape == (len(rows), TOTAL, 1155)
        with np.load(data_path) as z:
            offsets, tokens = z['offsets'], z['tokens']
            total = len(offsets) - 1
            fields = {key: z[key][rows] for key in z.files if key not in ('tokens', 'offsets') and z[key].shape[:1] == (total,)}
            length = offsets[rows + 1] - offsets[rows]
            compact = np.concatenate([tokens[offsets[i]:offsets[i + 1]] for i in rows])
        path = scratch / (name + f'_temporary_input_{os.getpid()}.npz')
        np.savez(path, tokens=compact, offsets=np.r_[0, length.cumsum()], **fields)
        del compact, tokens
        lib = fb.load_library(ROOT / 'chal2/famb/goseq.c')
        self.raw, self.labels_meta, self.count = fb.side_features(lib, path, 160, torch.device('cpu'), chunk=10000)
        path.unlink()
        assert self.count == len(rows)
        check_alignment(self.raw, self.meta)
        self.rows, self.slots = rows, slots
        self.sel, self.n = slot_subset(self.meta['n'], slots)
        self.idx = np.take_along_axis(self.meta['idx'].astype(np.int64), self.sel, 1).astype(np.int16)
        assert (np.take_along_axis(self.meta['idx'].astype(np.int64), self.sel, 1)[np.arange(slots)[None] < self.n[:, None]] < 160).all()

    def take(self, rows):
        index = rows.detach().cpu().numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows)
        index = index.astype(np.int64, copy=False)
        order = np.argsort(index, kind='stable')
        values = np.empty((len(index), TOTAL, 1155), np.float16)
        values[order] = self.values[index[order]]
        if self.slots < TOTAL:
            values = np.take_along_axis(values, self.sel[index][:, :, None], axis=1)
        ix = torch.from_numpy(index)
        batch = {key: value[ix].cuda(non_blocking=True) for key, value in self.raw.items()}
        batch.update(teacher_values=torch.from_numpy(values).cuda(non_blocking=True),
                     teacher_idx=torch.from_numpy(self.idx[index]).cuda(non_blocking=True),
                     teacher_n=torch.from_numpy(self.n[index]).cuda(non_blocking=True))
        return batch


def build(checkpoint):
    import player_v2_transformer_famb_hybrid as hy
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    weights, config = saved['model'], saved['config']
    hy.TEACHER_STATS = weights['teacher_mean'].numpy(), weights['teacher_sd'].numpy()
    classes, width = weights['out.weight'].shape
    net = hy.HybridNet(width, int(config['layers']), int(config['heads']), classes, 160,
                       mask_head=any(k.startswith('move_head') for k in weights), episodic_scale=30.).cuda()
    net.load_state_dict(weights)
    return net, config, classes, width


def train(a):
    import player_v2_famb_train as fb
    folder = WORK / 'models' / a.name
    folder.mkdir(parents=True, exist_ok=True)
    features = Path(a.features) if a.features else WORK / 'features_train'
    data = Data(ROOT / 'data/train.npz', features, a.train_name, a.slots, folder)
    net, config, classes, width = build(a.parent)
    assert hasattr(net, 'move_head'), 'the recipe needs the masked-move head'
    labels = torch.as_tensor(data.labels_meta['label'], dtype=torch.long, device='cuda')
    if not a.smoke:
        assert data.count == 411290 and torch.equal(torch.unique(labels), torch.arange(classes, device='cuda'))
    contract = {'parent_sha256': sha(a.parent), 'feature_report_sha256': data.feature_report_sha256, 'slots': a.slots,
                'epochs': a.epochs, 'lr': a.lr, 'batch': a.batch, 'group': a.group, 'seed': a.seed,
                'trainer_sha256': sha(Path(__file__)), 'games': data.count}
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, betas=(.9, .98), weight_decay=.01)
    steps = data.count // a.batch
    total = steps * a.epochs
    warm = max(total // 10, 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda s: (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    start_epoch, step, order_hashes = 0, 0, []
    resume = folder / 'resume.pt'
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        assert saved['contract'] == contract
        net.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer']); schedule.load_state_dict(saved['schedule'])
        start_epoch, step, order_hashes = saved['epoch'], saved['step'], saved['order_hashes']
        del saved
    started = time.monotonic()
    for epoch in range(start_epoch, a.epochs):
        torch.manual_seed(a.seed + epoch)
        order = fb.grouped_order(labels, classes, a.group, 0)
        assert len(torch.unique(order)) == data.count
        order_hashes.append(hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest())
        net.train()
        for b in range(steps):
            index = order[b * a.batch:(b + 1) * a.batch]
            batch = data.take(index)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                span = int(batch['n'].max())
                positions = torch.arange(span, device='cuda')[None]
                hide = (torch.rand(len(index), span, device='cuda') < .15) & (positions < batch['n'][:, None]) & (positions >= 2)
                summary, states = net.embed(batch, True, .15, hide=hide, return_tokens=True)
                ce = F.cross_entropy(net.out(summary).float(), labels[index], label_smoothing=.1)
                mask_loss = F.cross_entropy(net.move_head(states[hide]).float(), batch['loc'][:, :span].long()[hide])
                episode, hits = fb.leave_one_game_out_loss(summary, labels[index], batch['black'], 4., net.epi_log_scale)
                loss = ce + .5 * mask_loss + episode
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            assert torch.isfinite(gradient_norm)
            optimizer.step(); schedule.step(); step += 1
            if step == 1 or step % 50 == 0 or a.smoke:
                record = {'model': a.name, 'epoch': epoch + 1, 'step': step, 'of': total, 'loss': float(loss.detach()),
                          'classification_loss': float(ce.detach()), 'episodic_accuracy': float(hits),
                          'gradient_norm': float(gradient_norm), 'seconds': time.monotonic() - started,
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
                with (folder / 'training.jsonl').open('a') as f:
                    f.write(json.dumps(record) + '\n')
                print('REBUILD_TRAIN', json.dumps(record), flush=True)
            if a.smoke and step >= a.smoke:
                print('REBUILD_SMOKE_PASSED', a.name, step, flush=True)
                return
        fb.save_checkpoint({'model': net.state_dict(), 'optimizer': optimizer.state_dict(), 'schedule': schedule.state_dict(),
                            'epoch': epoch + 1, 'step': step, 'order_hashes': order_hashes, 'contract': contract}, resume)
        print('REBUILD_TRAIN_EPOCH', a.name, epoch + 1, step, flush=True)
    final = folder / 'final.pt'
    fb.save_checkpoint({'model': net.state_dict(), 'config': {**config, 'rebuild_slots': a.slots, 'rebuild_parent_sha256': contract['parent_sha256']},
                        'contract': contract, 'epoch': a.epochs, 'step': step, 'order_hashes': order_hashes}, final)
    save_json(folder / 'complete.json', {'status': 'complete', 'model': a.name, 'contract': contract, 'steps': step,
              'order_hashes': order_hashes, 'checkpoint_sha256': sha(final), 'seconds': time.monotonic() - started,
              'no_intermediate_validation': True, 'dev_labels_used': False})
    resume.unlink()
    print('REBUILD_TRAIN_COMPLETE', a.name, flush=True)


@torch.inference_mode()
def embed(a):
    folder = WORK / 'models' / a.name
    report = json.loads((folder / 'complete.json').read_text())
    assert report['status'] == 'complete' and sha(folder / 'final.pt') == report['checkpoint_sha256']
    slots = report['contract']['slots']
    if a.set == 'dev':
        data = Data(ROOT / 'data/dev.npz', WORK / 'features_dev', 'dev', slots, folder)
        assert np.array_equal(data.rows, np.arange(50993))
    else:
        data = Data(ROOT / 'chal2/artifacts/v2-20261111/seq-data/pools.npz', WORK / 'features_official', 'pools', slots, folder)
        assert np.array_equal(data.rows, np.load(WORK / 'official_rows.npy')) and data.count == 14200
    net, _, _, width = build(folder / 'final.pt')
    net.eval()
    out = np.zeros((data.count, width), np.float16)
    for start in range(0, data.count, 256):
        rows = np.arange(start, min(start + 256, data.count))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            x = F.normalize(net.embed(data.take(rows)).float(), dim=1)
        assert torch.isfinite(x).all()
        out[rows] = x.cpu().numpy().astype(np.float16)
    target = folder / f'{a.set}_embeddings.npy'
    tmp = target.with_suffix('.partial')
    with tmp.open('wb') as f:
        np.save(f, out)
    tmp.replace(target)
    np.save(folder / f'{a.set}_rows.npy', data.rows)
    save_json(folder / f'{a.set}_export.json', {'status': 'complete', 'model': a.name, 'set': a.set, 'games': data.count, 'width': width,
              'slots': slots, 'checkpoint_sha256': report['checkpoint_sha256'], 'input_sha256': data.data_sha256,
              'feature_report_sha256': data.feature_report_sha256, 'embeddings_sha256': sha(target), 'labels_used': False})
    print('REBUILD_EMBED_COMPLETE', a.name, a.set, out.shape, flush=True)


if __name__ == '__main__':
    assert torch.cuda.is_available(), 'GPU only'
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--name', required=True); t.add_argument('--parent', type=Path, required=True)
    t.add_argument('--slots', type=int, required=True); t.add_argument('--epochs', type=int, default=3)
    t.add_argument('--lr', type=float, default=1e-4); t.add_argument('--batch', type=int, default=512)
    t.add_argument('--group', type=int, default=8); t.add_argument('--seed', type=int, default=20261124)
    t.add_argument('--features'); t.add_argument('--train-name', default='train')
    t.add_argument('--smoke', type=int, default=0, help='stop after this many steps (code test on a small feature folder)')
    t.add_argument('--memory-fraction', type=float, default=.6)
    e = sub.add_parser('embed')
    e.add_argument('--name', required=True); e.add_argument('--set', choices=('dev', 'pools'), required=True)
    e.add_argument('--memory-fraction', type=float, default=.3)
    args = p.parse_args()
    assert args.command == 'embed' or 4 < args.slots <= TOTAL
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    (train if args.command == 'train' else embed)(args)
