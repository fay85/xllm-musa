from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .linear import ColumnParallelLinear
from .normalization import GemmaRMSNorm, grouped_norm, supports_fused_grouped_norm


class HyperConnection(nn.Module):
    def __init__(self, cfg, dtype, device, final=False):
        super().__init__()
        width = cfg.hc_count * cfg.hidden_size
        self.hc_norm = GemmaRMSNorm(width, cfg.rms_norm_eps, dtype, device)
        self.lowrank = cfg.hc_lowrank
        self.inject_channels = 0 if final else cfg.hc_count
        self.down_and_inject = ColumnParallelLinear(
            width, self.lowrank + self.inject_channels, 1, dtype=dtype, device=device
        )
        self.input_mix_weight_up = ColumnParallelLinear(cfg.hc_lowrank, width, 1, dtype=dtype, device=device)

    def forward(self, streams):
        normed = grouped_norm(streams, self.hc_norm).flatten(1)
        projected = self.down_and_inject(normed)
        down, inject = projected.split((self.lowrank, self.inject_channels), dim=-1)
        low = F.silu(down.float() / streams.size(1))
        gate = self.input_mix_weight_up(low.to(streams.dtype))
        if supports_fused_grouped_norm(streams):
            from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import mix_streams

            mixed = mix_streams(normed.view_as(streams), gate)
        else:
            mixed = (normed.float() * gate.float().sigmoid()).view_as(streams).mean(1).to(streams.dtype)
        return mixed, inject if self.inject_channels else None

    @staticmethod
    def combine(streams, output, inject):
        if streams.is_contiguous() and supports_fused_grouped_norm(streams):
            from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import combine_streams

            return combine_streams(streams, output, inject)
        scale = 2 * torch.sigmoid(inject.float() / streams.size(1))
        return (streams.float() + output.float().unsqueeze(1) * scale.unsqueeze(-1)).to(streams.dtype)
