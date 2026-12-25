from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.model_executor.forward_context import try_get_execution_context
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata

from .distributed.all_reduce_norm import MusaAllReduceNorm
from .linear import ColumnParallelLinear
from .normalization import GemmaRMSNorm, grouped_norm, supports_fused_grouped_norm


class HyperConnection(nn.Module):
    def __init__(self, cfg, dtype, device, final=False):
        super().__init__()
        width = cfg.hc_count * cfg.hidden_size
        self.hc_norm = GemmaRMSNorm(width, cfg.rms_norm_eps, dtype, device)
        self.tp_norm: MusaAllReduceNorm | None = None
        self.lowrank = cfg.hc_lowrank
        self.inject_channels = 0 if final else cfg.hc_count
        channels = self.lowrank + self.inject_channels
        if self.inject_channels and torch.device(device).type == "musa" and dtype == torch.bfloat16:
            channels = (channels + 7) // 8 * 8
        self.down_and_inject = ColumnParallelLinear(width, channels, 1, dtype=dtype, device=device)
        self.input_mix_weight_up = ColumnParallelLinear(cfg.hc_lowrank, width, 1, dtype=dtype, device=device)

    def forward(self, streams: torch.Tensor, *, is_decode: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        return self._mix(streams, None, is_decode=is_decode)

    def combine_and_norm(
        self, streams: torch.Tensor, output: torch.Tensor, inject: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight, eps = self.hc_norm.weight, self.hc_norm.eps
        if self.tp_norm is not None:
            inputs = self.tp_norm.capture_reduce_inputs(output)
            if inputs is not None:
                return torch.ops.xllm_ops.tp_all_reduce_qwen4_hc_norm(
                    *inputs,
                    output,
                    streams.contiguous(),
                    inject.contiguous(),
                    weight,
                    self.tp_norm.rank,
                    self.tp_norm.world_size,
                    eps,
                )
            output = self.tp_norm.reduce(output)
        return torch.ops.xllm_ops.qwen4_hc_combine_and_norm(streams, output, inject, weight, eps)

    def combine_and_mix(
        self, streams: torch.Tensor, output: torch.Tensor, inject: torch.Tensor, *, is_decode: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if _supports_native_hc(streams):
            streams, normed = self.combine_and_norm(streams, output, inject)
            mixed, next_inject = self._mix(streams, normed, is_decode=is_decode)
        else:
            if self.tp_norm is not None:
                output = self.tp_norm.reduce(output)
            streams = self.combine(streams, output, inject)
            mixed, next_inject = self(streams, is_decode=is_decode)
        return streams, mixed, next_inject

    def _mix(
        self, streams: torch.Tensor, normed: torch.Tensor | None, *, is_decode: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        metadata = None if is_decode else try_get_execution_context(PagedAttentionMetadata)
        widths = metadata.cached_query_pair if metadata is not None else None
        if widths is not None and sum(widths) == len(streams):
            parts = streams.split(widths)
            if any(supports_fused_grouped_norm(part) for part in parts) or (
                normed is None and metadata.small_cached_pair(len(streams)) is not None
            ):
                norms = normed.split(widths) if normed is not None else (None, None)
                first, second = (
                    self._mix_rows(part.contiguous(), norm, False) for part, norm in zip(parts, norms, strict=True)
                )
                inject = torch.cat((first[1], second[1])) if self.inject_channels else None
                return torch.cat((first[0], second[0])), inject
            return self._mix_rows(streams, normed, is_decode, widths)
        return self._mix_rows(streams, normed, is_decode)

    def _mix_rows(
        self,
        streams: torch.Tensor,
        normed: torch.Tensor | None,
        is_decode: bool,
        widths: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if normed is None:
            normed = grouped_norm(streams, self.hc_norm).flatten(1)
        max_rows = 8 if is_decode else 4
        if self.lowrank == 256 and 0 < streams.size(0) <= max_rows and supports_fused_grouped_norm(streams):
            hc_count = streams.size(1)
            low, inject = torch.ops.xllm_ops.qwen4_hc_down_silu_inject(
                normed, self.down_and_inject.weight, self.lowrank, self.inject_channels, hc_count
            )
            mixed = torch.ops.xllm_ops.qwen4_hc_up_gate_mix(low, self.input_mix_weight_up.weight, normed, hc_count)
            return mixed, inject
        if widths is not None:
            projected = torch.cat([self.down_and_inject(part) for part in normed.split(widths)])
        else:
            projected = self.down_and_inject(normed)
        if projected.device.type == "musa" and projected.dtype == torch.bfloat16:
            low, inject = torch.ops.xllm_ops.qwen4_hc_split_silu_scale(
                projected, self.lowrank, self.inject_channels, streams.size(1)
            )
        else:
            down = projected[:, : self.lowrank]
            inject = projected[:, self.lowrank : self.lowrank + self.inject_channels]
            low = F.silu(down.float() / streams.size(1)).to(streams.dtype)
        gate = self.input_mix_weight_up(low)
        if supports_fused_grouped_norm(streams):
            from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import mix_streams

            mixed = mix_streams(normed.view_as(streams), gate)
        elif _supports_native_hc(streams):
            mixed = torch.ops.xllm_ops.qwen4_hc_gate_mix(normed, gate, streams.size(1))
        else:
            mixed = (normed.float() * gate.float().sigmoid()).view_as(streams).mean(1).to(streams.dtype)
        return mixed, inject if self.inject_channels else None

    @staticmethod
    def combine(streams, output, inject):
        if streams.is_contiguous() and supports_fused_grouped_norm(streams):
            from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import combine_streams

            return combine_streams(streams, output, inject)
        if _supports_native_hc(streams):
            return torch.ops.xllm_ops.qwen4_hc_combine(streams, output, inject)
        scale = 2 * torch.sigmoid(inject.float() / streams.size(1))
        return (streams.float() + output.float().unsqueeze(1) * scale.unsqueeze(-1)).to(streams.dtype)


def _supports_native_hc(streams: torch.Tensor) -> bool:
    return streams.device.type == "musa" and streams.dtype == torch.bfloat16 and streams.size(-1) % 8 == 0
