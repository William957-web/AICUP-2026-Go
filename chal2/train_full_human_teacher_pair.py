#!/usr/bin/env python3
"""Matched full-source ordinary-CE, HumanSL and angular-margin continuations.

All three epochs are fixed in advance. Development labels are never used by
this trainer; development embeddings are exported only after the final epoch.
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def check_alignment(raw, meta):
    where = meta['idx'].astype(np.int64)
    valid = (np.arange(where.shape[1])[None] < meta['n'][:, None]) & (where >= 0)
    valid &= (where < raw['n'].numpy()[:, None]) & (where < 160)
    expected = (meta['loc'] % 19)*19+18-meta['loc']//19
    actual = raw['loc'].numpy()[np.arange(len(where))[:, None], where.clip(0, 159)]
    assert np.array_equal(actual[valid], expected[valid]), 'Teacher coordinates do not match the own-move sequence'


class Data:
    def __init__(self, root, output, split, feature_folder, smoke=False):
        import player_v2_famb_train as fb
        self.split = split
        if split == 'train':
            meta_path = feature_folder/('source_meta.npz' if smoke else 'train_meta.npz')
            self.meta = dict(np.load(meta_path))
            if smoke:
                parent_path = root/'features_source512/source_main_values.npy'
                extra_path = feature_folder/'source_human_values.npy'
            else:
                parent_path = feature_folder/'train_main_values.npy'
                extra_path = feature_folder/'train_human_values.npy'
            with np.load(root/'data/train.npz') as z:
                rows, offsets, tokens = self.meta['rows'], z['offsets'], z['tokens']
                length = offsets[rows+1]-offsets[rows]
                fields = {k: z[k][rows] for k in z.files if k not in ('tokens', 'offsets')}
                compact = np.concatenate([tokens[offsets[i]:offsets[i+1]] for i in rows])
            path = output/'temporary_train.npz'
            np.savez(path, tokens=compact, offsets=np.r_[0, length.cumsum()], **fields)
            del compact, tokens, fields
        else:
            path = root/'data/dev.npz'
            self.meta = dict(np.load(root/'features_dev/dev_meta.npz'))
            parent_meta = dict(np.load(root/'features_dev/dev_meta.npz'))
            assert all(np.array_equal(self.meta[k], parent_meta[k]) for k in ('rows', 'loc', 'idx', 'n'))
            assert np.array_equal(self.meta['rows'], np.arange(50993))
            parent_path = root/'features_dev/dev_main_values.npy'
            extra_path = root/'features_dev/dev_human_values.npy'
        lib = fb.load_library(root/'chal2/famb/goseq.c')
        self.raw, self.labels_meta, self.count = fb.side_features(lib, path, 160, torch.device('cpu'), chunk=10000)
        if split == 'train':
            path.unlink()
        assert self.count == len(self.meta['rows'])
        check_alignment(self.raw, self.meta)
        self.parent = np.load(parent_path, mmap_mode='r')
        self.additional = np.load(extra_path, mmap_mode='r')
        assert self.parent.shape == (self.count, 16, 1155)
        assert self.additional.shape == (self.count, 16, 1155)

    def take(self, rows, enabled):
        rows = rows.detach().cpu().numpy() if isinstance(rows, torch.Tensor) else np.asarray(rows)
        index = torch.from_numpy(rows.astype(np.int64, copy=False))
        batch = {k: v[index].cuda(non_blocking=True) for k, v in self.raw.items()}
        batch.update(teacher_values=torch.from_numpy(np.asarray(self.parent[rows])).cuda(non_blocking=True),
                     teacher_idx=torch.from_numpy(self.meta['idx'][rows]).cuda(non_blocking=True),
                     teacher_n=torch.from_numpy(self.meta['n'][rows]).cuda(non_blocking=True))
        if enabled:
            batch.update(additional_values=torch.from_numpy(np.asarray(self.additional[rows])).cuda(non_blocking=True),
                         additional_idx=batch['teacher_idx'], additional_n=batch['teacher_n'])
        return batch


def normalization(data, path, feature_report_sha256):
    marker = path.with_suffix('.json')
    if path.exists() and marker.exists():
        record = json.loads(marker.read_text())
        assert record['feature_report_sha256'] == feature_report_sha256
        assert record['normalization_sha256'] == sha(path)
        with np.load(path) as z:
            return z['mean'], z['sd']
    count = 0
    first = np.zeros(data.additional.shape[-1], np.float64)
    second = np.zeros_like(first)
    for start in range(0, data.count, 512):
        stop = min(start+512, data.count)
        valid = np.arange(16)[None] < data.meta['n'][start:stop, None]
        x = np.asarray(data.additional[start:stop], dtype=np.float64)[valid]
        first += x.sum(0)
        second += np.square(x).sum(0)
        count += len(x)
    mean = first/count
    sd = np.sqrt(np.maximum(second/count-mean*mean, 1e-8))
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as f:
        np.savez(f, mean=mean.astype(np.float32), sd=sd.astype(np.float32), source_positions=np.array(count))
    temporary.replace(path)
    save_json(marker, {'feature_report_sha256': feature_report_sha256, 'normalization_sha256': sha(path),
                       'source_positions': count, 'source_only': True})
    return mean.astype(np.float32), sd.astype(np.float32)


def model_from_parent(root, stats, enabled):
    import player_v2_transformer_famb_hybrid as hy
    from player_v2_dual_teacher_hybrid import DualTeacherHybrid
    saved = torch.load(root/'models/hyb_big512x8_a128.pt', map_location='cpu', weights_only=False)
    hy.TEACHER_STATS = saved['model']['teacher_mean'].numpy(), saved['model']['teacher_sd'].numpy()
    classes, width = saved['model']['out.weight'].shape
    config = saved['config']
    net = DualTeacherHybrid(width, int(config['layers']), int(config['heads']), classes, 160,
                            mask_head=True, episodic_scale=30., additional_stats=stats,
                            additional_enabled=enabled).cuda()
    missing, extra = net.load_state_dict(saved['model'], strict=False)
    assert set(missing) == {'additional_mean', 'additional_sd', 'additional_projection.weight'} and not extra
    if not enabled:
        net.additional_projection.weight.requires_grad_(False)
    from torch.utils.checkpoint import checkpoint
    for layer in net.enc.layers:
        original = layer.forward
        def wrapped(*args, _plain=original, **kwargs):
            return checkpoint(_plain, *args, use_reentrant=False, **kwargs) if torch.is_grad_enabled() else _plain(*args, **kwargs)
        layer.forward = wrapped
    return net, config, classes


@torch.inference_mode()
def embeddings(net, data, enabled, count=None):
    net.eval()
    count = data.count if count is None else count
    out = np.zeros((count, net.norm.normalized_shape[0]), np.float16)
    for start in range(0, count, 256):
        rows = np.arange(start, min(start+256, count))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            x = net.embed(data.take(rows, enabled))
        out[rows] = F.normalize(x.float(), dim=1).cpu().numpy().astype(np.float16)
    return out


def angular_logits(summary, weights, labels, margin, scale):
    """Normalized class logits with an additive target angle in radians."""
    with torch.autocast('cuda', enabled=False):
        cosine = F.linear(F.normalize(summary.float(), dim=1), F.normalize(weights.float(), dim=1))
        target = cosine.gather(1, labels[:, None]).clamp(-1.+1e-6, 1.-1e-6)
        modified = target*math.cos(margin)-torch.sqrt((1.-target.square()).clamp(min=1e-12))*math.sin(margin)
        # Preserve monotonicity for rare angles beyond pi-margin.
        modified = torch.where(target > math.cos(math.pi-margin), modified,
                               target-math.sin(math.pi-margin)*margin)
        return scale*cosine.scatter(1, labels[:, None], modified)


def train_arm(root, output, data, dev, stats, plan, contract, enabled, smoke=False, arm=None,
              check_archived_initial=True):
    import player_v2_famb_train as fb
    name = arm or ('additional_teacher' if enabled else 'matched_control')
    angular = name == 'angular_margin'
    assert not angular or not enabled
    folder = output/name
    folder.mkdir(exist_ok=True)
    net, config, classes = model_from_parent(root, stats, enabled)
    if angular:
        net.out.bias.requires_grad_(False)
    labels = torch.as_tensor(data.labels_meta['label'], dtype=torch.long, device='cuda')
    if not smoke:
        assert torch.equal(torch.unique(labels), torch.arange(classes, device='cuda'))
    base_params = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith('additional_projection.')]
    groups = [{'params': base_params, 'lr': plan['backbone_learning_rate']}]
    if enabled:
        groups.append({'params': list(net.additional_projection.parameters()), 'lr': plan['additional_learning_rate']})
    optimizer = torch.optim.AdamW(groups, betas=(.9, .98), weight_decay=.01)
    steps = data.count//plan['batch_games']
    assert steps > 0
    total = steps*plan['epochs']
    warm = max(total//10, 1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer,
        lambda s: (s+1)/warm if s < warm else .5*(1+math.cos(math.pi*(s-warm)/max(total-warm, 1))))
    start_epoch, step = 0, 0
    order_hashes = []
    resume = folder/'resume.pt'
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        assert saved['contract'] == contract and saved['enabled'] == enabled
        net.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        schedule.load_state_dict(saved['schedule'])
        start_epoch, step, order_hashes = saved['epoch'], saved['step'], saved['order_hashes']
        del saved
    elif not smoke and check_archived_initial:
        initial = embeddings(net, dev, enabled, 256).astype(np.float32)
        expected = np.load(root/'models/hybrid_expected_dev.npy', mmap_mode='r')[:256].astype(np.float32)
        cosine = (initial*expected).sum(1)/(np.linalg.norm(initial, axis=1)*np.linalg.norm(expected, axis=1))
        assert cosine.min() > .999, 'Initial model no longer reproduces its archived parent'
        save_json(folder/'initial_equivalence.json', {'minimum_cosine': float(cosine.min()), 'games': 256})
    elif not smoke:
        save_json(folder/'initial_equivalence.json', {'archived16_slot_comparison': 'not applicable',
            'reason': 'Teacher positions changed by design; inactive additional branch has separate equivalence verification.'})
    started = time.monotonic()
    for epoch in range(start_epoch, plan['epochs']):
        torch.manual_seed(plan['seed']+epoch)
        order = fb.grouped_order(labels, classes, plan['games_per_group'], 0)
        assert len(torch.unique(order)) == data.count
        digest = hashlib.sha256(order.cpu().numpy().tobytes()).hexdigest()
        order_hashes.append(digest)
        net.train()
        for b in range(steps):
            index = order[b*plan['batch_games']:(b+1)*plan['batch_games']]
            batch = data.take(index, enabled)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                span = int(batch['n'].max())
                positions = torch.arange(span, device='cuda')[None]
                hide = (torch.rand(len(index), span, device='cuda') < .15) & (positions < batch['n'][:, None]) & (positions >= 2)
                summary, states = net.embed(batch, True, .15, hide=hide, return_tokens=True)
                if angular:
                    recipe = plan['angular_margin_recipe']
                    margin = recipe['margin_radians']*min((step+1)/warm, 1.)
                    logits = angular_logits(summary, net.out.weight, labels[index], margin, recipe['scale'])
                else:
                    logits = net.out(summary).float()
                ce = F.cross_entropy(logits, labels[index], label_smoothing=.1)
                mask_loss = F.cross_entropy(net.move_head(states[hide]).float(), batch['loc'][:, :span].long()[hide])
                episode, hits = fb.leave_one_game_out_loss(summary, labels[index], batch['black'], 4., net.epi_log_scale)
                loss = ce+.5*mask_loss+episode
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            assert torch.isfinite(gradient_norm)
            if enabled:
                assert net.additional_projection.weight.grad is not None and torch.isfinite(net.additional_projection.weight.grad).all()
            optimizer.step()
            schedule.step()
            step += 1
            if smoke or step == 1 or step % 50 == 0:
                record = {'arm': name, 'epoch': epoch+1, 'step': step, 'loss': float(loss.detach()),
                          'classification_loss': float(ce.detach()),
                          'classification_objective': 'arcface' if angular else 'ordinary_ce',
                          'episodic_accuracy': hits, 'gradient_norm': float(gradient_norm),
                          'seconds': time.monotonic()-started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
                with (output/'training.jsonl').open('a') as f:
                    f.write(json.dumps(record)+'\n')
                print('DUAL_TRAIN', json.dumps(record), flush=True)
            if smoke:
                return {'status': 'passed', 'actual_source_games': len(index), 'optimizer_steps': 1,
                        'resource_probe_only': True, **record}
        fb.save_checkpoint({'model': net.state_dict(), 'optimizer': optimizer.state_dict(),
                            'schedule': schedule.state_dict(), 'epoch': epoch+1, 'step': step,
                            'order_hashes': order_hashes, 'enabled': enabled, 'contract': contract}, resume)
        print('DUAL_TRAIN_EPOCH', name, epoch+1, step, flush=True)
    final = folder/'final.pt'
    config = {**config, 'additional_enabled': enabled, 'additional_feature_width': 1155,
              'additional_teacher_sha256': plan['additional_teacher_sha256'], 'epochs_after_parent': plan['epochs'],
              'teacher_sampling': plan.get('teacher_sampling', 'A16_full_history'),
              'classification_objective': 'arcface' if angular else 'ordinary_ce',
              'angular_margin_recipe': plan['angular_margin_recipe'] if angular else None}
    fb.save_checkpoint({'model': net.state_dict(), 'config': config, 'contract': contract,
                        'epoch': plan['epochs'], 'step': step, 'order_hashes': order_hashes}, final)
    emb = embeddings(net, dev, enabled)
    assert np.isfinite(emb).all() and emb.shape == (50993, 512)
    np.save(folder/'dev_embeddings.npy', emb)
    report = {'status': 'complete', 'contract': contract, 'arm': name, 'epochs': plan['epochs'], 'steps': step,
              'order_hashes': order_hashes, 'checkpoint_sha256': sha(final),
              'dev_embeddings_sha256': sha(folder/'dev_embeddings.npy'), 'seconds': time.monotonic()-started,
              'no_intermediate_validation': True, 'dev_labels_used': False}
    save_json(folder/'complete.json', report)
    del net, optimizer, schedule, labels
    gc.collect()
    torch.cuda.empty_cache()
    return report


def run(a):
    assert torch.cuda.is_available(), 'GPU only'
    root = a.root.resolve()
    os.umask(0o077)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.75)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sys.path.insert(0, str(root/'chal2'))
    plan_path = a.plan if a.plan else root/'dual_teacher_training_plan.json'
    plan = json.loads(plan_path.read_text())
    output = root/('human_teacher_smoke' if a.smoke else 'dual_teacher_training')
    output.mkdir(exist_ok=True)
    assert sha(root/'models/hyb_big512x8_a128.pt') == plan['parent_sha256']
    feature_folder = root/('features_source512' if a.smoke else 'features_train')
    report = json.loads((feature_folder/'complete.json').read_text())
    assert report['status'] == 'complete' and report['contract']['human_checkpoint_sha256'] == plan['additional_teacher_sha256']
    if not a.smoke:
        assert report['contract']['games'] == plan['source_games']
        assert report['contract']['rows_sha256'] == plan['source_rows_sha256']
        assert report['contract']['main_checkpoint_sha256'] == plan['main_teacher_sha256']
    data = Data(root, output, 'train', feature_folder, smoke=a.smoke)
    stats = normalization(data, output/'normalization.npz', sha(feature_folder/'complete.json'))
    contract = {'plan_sha256': sha(plan_path), 'feature_report_sha256': sha(feature_folder/'complete.json'),
                'normalization_sha256': sha(output/'normalization.npz'), 'trainer_sha256': sha(Path(__file__)),
                'architecture_sha256': sha(root/'chal2/player_v2_dual_teacher_hybrid.py')}
    dev = None if a.smoke else Data(root, output, 'dev', root/'features_additional_dev')
    if a.smoke:
        arm = a.smoke_arm
        result = train_arm(root, output, data, dev, stats, plan, contract,
                           arm == 'additional_teacher', smoke=True, arm=arm)
        save_json(output/'results.json', result)
        return
    result = {'plan': plan, 'contract': contract, 'arms': {}}
    for arm in plan['arms']:
        enabled = arm == 'additional_teacher'
        assert arm in ('matched_control', 'additional_teacher', 'angular_margin')
        done = output/arm/'complete.json'
        result['arms'][arm] = json.loads(done.read_text()) if done.exists() else train_arm(root, output, data, dev, stats, plan, contract, enabled, arm=arm)
        assert result['arms'][arm]['contract'] == contract
        save_json(output/'results.json', result)
    assert all(info['order_hashes'] == result['arms']['matched_control']['order_hashes'] for info in result['arms'].values())
    result.update(status='complete', matched_batches_verified=True)
    save_json(output/'results.json', result)
    print('DUAL_TRAINING_PAIR_COMPLETE', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--smoke-arm', choices=('additional_teacher', 'angular_margin'), default='additional_teacher')
    p.add_argument('--plan', type=Path)
    run(p.parse_args())
