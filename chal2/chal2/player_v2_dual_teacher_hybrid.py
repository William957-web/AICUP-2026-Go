#!/usr/bin/env python3
"""Add an independently normalized teacher to an existing trained hybrid.

The existing sequence backbone and original teacher projection are retained.
Zero initialization of the additional projection must reproduce the parent.
"""
import numpy as np
import torch
from torch import nn

import player_v2_transformer_famb_hybrid as parent


class DualTeacherHybrid(parent.HybridNet):
    def __init__(self, *args, additional_stats, additional_enabled=True, **kwargs):
        super().__init__(*args, **kwargs)
        mean, sd = (np.asarray(x, dtype=np.float32) for x in additional_stats)
        if mean.ndim != 1 or sd.shape != mean.shape or not np.isfinite(mean).all() or not np.isfinite(sd).all() or (sd <= 0).any():
            raise ValueError('Additional teacher needs finite source-only normalization with positive scales')
        self.additional_enabled = additional_enabled
        self.register_buffer('additional_mean', torch.from_numpy(mean.copy()))
        self.register_buffer('additional_sd', torch.from_numpy(sd.copy()))
        self.additional_projection = nn.Linear(len(mean), self.norm.normalized_shape[0], bias=False)
        nn.init.zeros_(self.additional_projection.weight)

    def _inject(self, module, inputs):
        original = super()._inject(module, inputs)
        if not self.additional_enabled:
            return original
        batch, hide = self._teacher_context
        x = original[0]
        index = batch['additional_idx'].long()
        valid = torch.arange(index.shape[1], device=index.device)[None] < batch['additional_n'][:, None]
        valid &= (index >= 0) & (index < batch['n'][:, None]) & (index < x.shape[1]-1)
        if hide is not None:
            valid &= ~hide.gather(1, index.clamp(min=0, max=hide.shape[1]-1))
        values = ((batch['additional_values'].float()-self.additional_mean)/self.additional_sd).clamp(-8., 8.)
        projected = self.additional_projection(values).to(x.dtype)
        bi, ti = torch.nonzero(valid, as_tuple=True)
        addition = torch.zeros_like(x).index_put((bi, index[bi, ti]+1), projected[bi, ti], accumulate=True)
        return (x+addition,)
