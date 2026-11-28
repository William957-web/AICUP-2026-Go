#!/usr/bin/env python3
"""Warm-start a move-sequence encoder with sparse pretrained KataGo Transformer tokens.

Teacher features are added at the exact corresponding own-move positions. A zero
projection reproduces the original encoder. Hidden moves receive no direct
KataGo Transformer features. Large teacher caches stay on CPU and are streamed per batch.
"""
import argparse
import gc
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import player_v2_famb_train as fb
from neural_data import sha256
from transformer_decision_features import CHECKPOINT_SHA256 as EXPECTED_NETWORK_SHA256, METADATA_SHA256

RAW_NET = fb.Net
TEACHER_STATS = None


class HybridNet(RAW_NET):
    family_label = 'one-side move sequence with sparse frozen KataGo Transformer decision features'

    def __init__(self, *args, teacher_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        if TEACHER_STATS is None: raise ValueError('Need source-only KataGo Transformer normalization')
        self.teacher_enabled = teacher_enabled
        self.register_buffer('teacher_mean', torch.from_numpy(TEACHER_STATS[0].copy()))
        self.register_buffer('teacher_sd', torch.from_numpy(TEACHER_STATS[1].copy()))
        self.teacher_projection = nn.Linear(len(TEACHER_STATS[0]), self.norm.normalized_shape[0], bias=False)
        nn.init.zeros_(self.teacher_projection.weight)
        self._teacher_context = None
        self.inorm.register_forward_pre_hook(self._inject)

    def _inject(self, module, inputs):
        if not self.teacher_enabled: return inputs
        b, hide = self._teacher_context; x = inputs[0]
        where = b['teacher_idx'].long()
        valid = (torch.arange(where.shape[1], device=where.device)[None] < b['teacher_n'][:, None])
        valid &= (where < b['n'][:, None]) & (where < x.shape[1]-1)
        if hide is not None:
            valid &= ~hide.gather(1, where.clamp(max=hide.shape[1]-1))
        v = ((b['teacher_values'].float()-self.teacher_mean)/self.teacher_sd).clamp(-8., 8.)
        projected = self.teacher_projection(v).to(x.dtype)
        bi, hi = torch.nonzero(valid, as_tuple=True)
        addition = torch.zeros_like(x).index_put((bi, where[bi, hi]+1), projected[bi, hi], accumulate=True)
        return (x+addition,)

    def embed(self, b, train=False, drop=0., hide=None, return_tokens=False):
        self._teacher_context = (b, hide)
        try:
            return super().embed(b, train=train, drop=drop, hide=hide, return_tokens=return_tokens)
        finally:
            self._teacher_context = None


def run(a):
    global TEACHER_STATS
    os.umask(0o077); torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(.5, 0)
    assert not a.output.exists(), 'Refuse to overwrite a study'
    a.output.mkdir(parents=True)
    plan = json.loads(a.plan.read_text()); assert a.epochs == plan['epochs'] == 3
    (a.output/'plan.json').write_text(a.plan.read_text())
    classes_json = json.loads((a.data/'classes.json').read_text())
    dev_players = json.loads((a.data/'dev_players.json').read_text())
    assert not set(classes_json) & set(dev_players)
    norm = np.load(a.features/'train_normalization.npz'); TEACHER_STATS = norm['mean'], norm['sd']
    assert len(TEACHER_STATS[0]) == 1155
    source = torch.load(a.initial, map_location='cpu', weights_only=False)
    assert source['config']['board'] == 'False'
    classes = source['model']['out.weight'].shape[0]
    original_features, original_order = fb.side_features, fb.grouped_order
    cache, orders, current, mapped = {}, {}, None, {}
    def load_features(lib, path, max_moves, device, limit=None, **kw):
        assert limit is None and not kw.get('board') and not kw.get('cnn') and not kw.get('cells')
        name = Path(path).stem
        if name in cache: return cache[name]
        progress = json.loads((a.features/(name+'_progress.json')).read_text())
        meta = np.load(a.features/(name+'_meta.npz')); rows = meta['rows']
        assert progress['completed'] == len(rows) and progress['contract']['input_sha256'] == sha256(Path(path))
        assert progress['contract']['checkpoint_sha256'] == EXPECTED_NETWORK_SHA256
        assert progress['contract']['metadata_sha256'] == METADATA_SHA256
        assert progress['contract']['rows_sha256'] == hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest()
        raw_path = Path(path)
        with np.load(path) as source_data:
            original_total = len(source_data['offsets'])-1
            complete = np.array_equal(rows, np.arange(original_total))
            if not complete:
                offsets, tokens = source_data['offsets'], source_data['tokens']
                length = offsets[rows+1]-offsets[rows]
                compact = np.concatenate([tokens[offsets[i]:offsets[i+1]] for i in rows])
                fields = {k: source_data[k][rows] if source_data[k].shape[:1] == (original_total,) else source_data[k]
                          for k in source_data.files if k not in ('tokens', 'offsets')}
                raw_path = a.output/(name+'_compact.npz')
                np.savez(raw_path, tokens=compact, offsets=np.r_[0,length.cumsum()], **fields)
                del compact, tokens, fields
        raw, raw_meta, total = original_features(lib, raw_path, max_moves, torch.device('cpu'), chunk=10000, **kw)
        assert total == len(rows)
        index = torch.arange(total)
        # Both representations must identify exactly the same observed moves.
        loc = raw['loc'][index].numpy(); n = raw['n'][index].numpy(); where = meta['idx'].astype(np.int64)
        valid = (np.arange(16)[None] < meta['n'][:, None]) & (where < n[:, None])
        expected = (meta['loc'] % 19)*19+18-meta['loc']//19
        actual = loc[np.arange(len(rows))[:, None], where.clip(max=max_moves-1)]
        assert np.array_equal(actual[valid], expected[valid]), name
        side = {k: v[index].to(device) for k, v in raw.items()}
        values = np.load(a.features/(name+'_values.npy'), mmap_mode='c')
        side.update(teacher_values=torch.from_numpy(values), teacher_idx=torch.from_numpy(meta['idx']).to(device),
                    teacher_n=torch.from_numpy(meta['n']).to(device))
        selected_meta = raw_meta
        mapped[name] = values
        cache[name] = side, selected_meta, len(rows)
        print('FEATURES_ALIGNED', name, len(rows), 'covered_teacher_tokens', int(valid.sum()), flush=True)
        return cache[name]
    def take(side, index):
        result = {k: v[index] for k, v in side.items() if k != 'teacher_values'}
        result['teacher_values'] = side['teacher_values'][index.cpu()].to(index.device)
        return result
    fb.side_features, fb.take = load_features, take
    def order(*args, **kwargs):
        value = original_order(*args, **kwargs)
        digest = hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
        i = len(orders.setdefault(current, []))
        if current == 'transformer_augmented': assert digest == orders['raw_control'][i]
        orders[current].append(digest)
        (a.output/'sampling_audit.json').write_text(json.dumps(orders, indent=2)+'\n')
        return value
    fb.grouped_order = order
    initial = HybridNet(256, 6, 8, classes, 160, mask_head=True, episodic_scale=30.)
    missing, extra = initial.load_state_dict(source['model'], strict=False)
    assert set(missing) == {'epi_log_scale', 'teacher_mean', 'teacher_sd', 'teacher_projection.weight'} and not extra
    augmented_initial = a.output/'initial.pt'
    fb.save_checkpoint({'model': initial.state_dict(), 'config': source['config']}, augmented_initial)
    # Use real source games for initial-equivalence and mask-boundary checks.
    lib = fb.load_library(a.goseq)
    side, _, count = load_features(lib, a.data/'train.npz', 160, torch.device('cuda'))
    b = take(side, torch.arange(min(32, count), device='cuda'))
    raw = RAW_NET(256, 6, 8, classes, 160, mask_head=True).cuda().eval(); raw.load_state_dict(source['model'])
    initial = initial.cuda().eval()
    with torch.inference_mode():
        old, same = F.normalize(raw.embed(b).float(), dim=1), F.normalize(initial.embed(b).float(), dim=1)
        zero_error = float((old-same).abs().max()); assert zero_error < 1e-6
        nn.init.normal_(initial.teacher_projection.weight, std=.001)
        hide = torch.zeros((len(b['n']), int(b['n'].max())), device='cuda', dtype=torch.bool)
        first_slot = b['teacher_idx'][:, 0].long()
        assert bool((first_slot < b['n']).all())
        hide[torch.arange(len(first_slot), device='cuda'), first_slot] = True
        altered = dict(b); altered['teacher_values'] = b['teacher_values'].clone(); altered['teacher_values'][:, 0] += 100.
        x = initial.embed(b, hide=hide); y = initial.embed(altered, hide=hide)
        mask_error = float((x-y).abs().max()); assert mask_error < 1e-6
    (a.output/'integration_checks.json').write_text(json.dumps({'zero_projection_max_error': zero_error,
        'masked_teacher_slot_max_error': mask_error, 'source_actions_aligned': True}, indent=2)+'\n')
    del raw, initial, b; gc.collect(); torch.cuda.empty_cache()
    train, train_meta, n_train = cache['train']
    dev, _, n_dev = load_features(lib, a.data/'dev.npz', 160, torch.device('cuda'))
    assert n_train == 159788 and n_dev == 50993 and classes == 6153
    labels = torch.as_tensor(train_meta['label'].astype(np.int64), device='cuda')
    assert torch.equal(torch.unique(labels), torch.arange(classes, device='cuda'))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    steps_per_epoch = n_train//512; total_steps = steps_per_epoch*a.epochs
    started = time.monotonic(); arms = {}
    def release_mapped():
        for name, values in mapped.items():
            values._mmap.madvise(mmap.MADV_DONTNEED)
            fd = os.open(a.features/(name+'_values.npy'), os.O_RDONLY)
            try: os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally: os.close(fd)
    for current, enabled in [('raw_control', False), ('transformer_augmented', True)]:
        torch.manual_seed(17)
        dest = a.output/current; dest.mkdir()
        net = HybridNet(256, 6, 8, classes, 160, mask_head=True, episodic_scale=30., teacher_enabled=enabled).cuda()
        initial_state = torch.load(augmented_initial, map_location='cpu', weights_only=False)
        net.load_state_dict(initial_state['model']); del initial_state
        optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, betas=(.9,.98), weight_decay=.01)
        warm = total_steps//10
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s+1)/warm if s<warm else .5*(1+math.cos(math.pi*(s-warm)/(total_steps-warm))))
        step = 0; arm_start = time.monotonic()
        print('START_ARM', current, flush=True)
        with (dest/'log.jsonl').open('w') as log:
            for epoch in range(a.epochs):
                permutation = order(labels, classes, 8, 0); net.train()
                for b in range(steps_per_epoch):
                    index = permutation[b*512:(b+1)*512]; batch = take(train, index)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        span = int(batch['n'].max()); where = torch.arange(span, device='cuda')[None]
                        hide = (torch.rand(len(index), span, device='cuda') < .15) & (where < batch['n'][:,None]) & (where >= 2)
                        summary, states = net.embed(batch, True, .15, hide=hide, return_tokens=True)
                        ce = F.cross_entropy(net.out(summary).float(), labels[index], label_smoothing=.1)
                        mask_loss = F.cross_entropy(net.move_head(states[hide]).float(), batch['loc'][:,:span].long()[hide])
                        episode, hits = fb.leave_one_game_out_loss(summary, labels[index], batch['black'], 4., net.epi_log_scale)
                        loss = ce+.5*mask_loss+episode
                    assert torch.isfinite(loss)
                    optimizer.zero_grad(set_to_none=True); loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); assert torch.isfinite(norm)
                    optimizer.step(); schedule.step(); step += 1
                    if step%50 == 0 or step == total_steps:
                        record = {'arm':current, 'epoch':epoch+1, 'step':step, 'total_steps':total_steps,
                                  'loss':float(loss.detach()), 'episodic_loss':float(episode.detach()),
                                  'episodic_accuracy':hits, 'seconds':time.monotonic()-arm_start}
                        log.write(json.dumps(record)+'\n'); log.flush(); print(json.dumps(record), flush=True)
                    if step%50 == 0: release_mapped()
                release_mapped()
        assert step == total_steps == 936
        config = {**source['config'], 'teacher_enabled':str(enabled), 'teacher_family':'KataGo Transformer b10c384 SWA',
                  'teacher_feature_root':str(a.features), 'teacher_checkpoint_sha256':EXPECTED_NETWORK_SHA256,
                  'episodic':'1', 'epi_scale':'30', 'epochs':'3', 'training_plan_sha256':sha256(a.plan)}
        fb.save_checkpoint({'model':net.state_dict(), 'config':config, 'epoch':3, 'step':step}, dest/'final.pt')
        emb = fb.embed_all(net, dev, n_dev, True, batch_size=512)
        assert emb.shape == (50993,256) and np.isfinite(emb).all()
        np.save(dest/'dev_embeddings.npy', emb.astype(np.float16))
        arms[current] = {'checkpoint_sha256':sha256(dest/'final.pt'), 'embeddings_sha256':sha256(dest/'dev_embeddings.npy'),
                         'seconds':time.monotonic()-arm_start, 'steps':step}
        (a.output/'progress.json').write_text(json.dumps(arms,indent=2)+'\n')
        del net, optimizer, schedule, batch, summary, states, loss, episode, ce, mask_loss, emb
        gc.collect(); torch.cuda.empty_cache(); release_mapped()
        print('ARM_DONE', current, flush=True)
    end = torch.load(a.output/'transformer_augmented/final.pt', map_location='cpu', weights_only=False)['model']
    control = torch.load(a.output/'raw_control/final.pt', map_location='cpu', weights_only=False)['model']
    assert torch.count_nonzero(end['teacher_projection.weight']) and not torch.count_nonzero(control['teacher_projection.weight'])
    result = {'status':'complete', 'epochs':a.epochs, 'matched_sample_order':orders['raw_control']==orders['transformer_augmented'],
              'projection_learned_only_in_augmented_arm':True, 'seconds':time.monotonic()-started, 'arms':arms,
              'training_plan_sha256':sha256(a.plan), 'training_code_sha256':sha256(Path(__file__)),
              'normalization_sha256':sha256(a.features/'train_normalization.npz'), 'no_intermediate_validation':True,
              'source_dev_identities_disjoint':True, 'discovery_deferred':True, 'paid_compute_used':False}
    (a.output/'pair_result.json').write_text(json.dumps(result,indent=2)+'\n'); print('COMPLETE',json.dumps(result),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--goseq', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--epochs', type=int, default=3)
    p.add_argument('--plan', type=Path, required=True)
    run(p.parse_args())
