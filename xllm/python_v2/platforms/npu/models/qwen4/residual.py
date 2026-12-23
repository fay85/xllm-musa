# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Four-stream gated residual and per-stream normalization."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.platforms.npu.ops.qwen4 import qwen4_transformer_ops


class GroupRMSNorm(nn.Module):
    def __init__(self, width: int, group_size: int, eps: float) -> None:
        super().__init__()
        self.group_size = group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(width))
        self.register_buffer("scale", None, persistent=False)

    def prepare_scale(self) -> None:
        self.scale = 1.0 + self.weight.detach().float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "npu" and self.weight.numel() == self.group_size:
            from xllm.python_v2.platforms.npu.ops.normalization import rms_norm_fp32

            scale = self.scale if self.scale is not None else 1.0 + self.weight.float()
            return rms_norm_fp32(x, scale, self.eps)
        groups = x.float().unflatten(-1, (-1, self.group_size))
        normalized = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + self.eps)
        return (normalized.flatten(-2) * (1 + self.weight.float())).to(x.dtype)


class GatedResidual(nn.Module):
    def __init__(self, hidden_size: int, streams: int, rank: int, eps: float, *, inject: bool) -> None:
        super().__init__()
        width = streams * hidden_size
        self.streams = streams
        self.hc_norm = GroupRMSNorm(width, hidden_size, eps)
        self.input_mix_weight_down = nn.Linear(width, rank, bias=False)
        self.input_mix_weight_up = nn.Linear(rank, width, bias=False)
        self.block_inject_weight = nn.Linear(width, streams, bias=False) if inject else None
        # FP32 raw gamma consumed by aclnnTextGatedResidual (its op def only accepts DT_FLOAT).
        self.register_buffer("gamma_fp32", torch.empty(0), persistent=False)
        self._gamma_weight_version = -1
        self.register_load_state_dict_post_hook(lambda module, *_: module.refresh_gamma_buffer())

    def refresh_gamma_buffer(self) -> None:
        """Re-materialize the fp32 gamma buffer from the current hc_norm.weight."""
        weight = self.hc_norm.weight.detach()
        self.gamma_fp32 = weight.float() if weight.dtype != torch.float32 else weight.clone()
        self._gamma_weight_version = weight._version

    def _gamma_fp32(self) -> torch.Tensor:
        """Return the cached fp32 gamma, refreshing it if the weight changed."""
        weight = self.hc_norm.weight
        if self.gamma_fp32.numel() != weight.numel() or self._gamma_weight_version != weight._version:
            self.refresh_gamma_buffer()
        return self.gamma_fp32

    def _fused_forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None] | None:
        """Dispatch to the fused aclnnTextGatedResidual kernel when supported.

        The aclnn operator fuses grouped RMSNorm + down/SiLU + up/sigmoid gating
        + stream collapse (+ block injection) into one call. Its tiling supports
        ``2 <= streams <= 10``, ``256 <= hidden <= 4096`` with ``hidden % 256 == 0``
        and ``64 <= rank <= 896`` with ``rank % 64 == 0``; anything else (or an
        unavailable kernel) falls back to the eager path.
        """
        width = residual.shape[-1]
        hidden = width // self.streams
        rank = self.input_mix_weight_down.weight.shape[0]
        if not (
            2 <= self.streams <= 10
            and 256 <= hidden <= 4096
            and hidden % 256 == 0
            and 64 <= rank <= 896
            and rank % 64 == 0
        ):
            return None
        if residual.dtype not in (torch.bfloat16, torch.float16):
            return None

        ops = qwen4_transformer_ops()
        if not hasattr(ops, "text_gated_residual"):
            return None

        x = residual.contiguous()
        squeeze = x.dim() == 2
        if squeeze:
            x = x.unsqueeze(0)
        mixed, injection, _, _, _ = ops.text_gated_residual(
            x,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            w_gate=self.block_inject_weight.weight if self.block_inject_weight is not None else None,
            channels=self.streams,
            gamma=self._gamma_fp32(),
            eps=self.hc_norm.eps,
            need_backward=False,
        )
        if squeeze:
            mixed = mixed.squeeze(0)
            injection = injection.squeeze(0)
        return mixed, injection if self.block_inject_weight is not None else None

    def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        if residual.device.type == "npu":
            fused = self._fused_forward(residual)
            if fused is not None:
                return fused
        normed = self.hc_norm(residual)
        projected = F.silu(self.input_mix_weight_down(normed) / self.streams)
        gate = self.input_mix_weight_up(projected).sigmoid()
        hidden = (normed * gate).unflatten(-1, (self.streams, -1)).mean(-2)
        injection = None
        if self.block_inject_weight is not None:
            injection = 2 * (self.block_inject_weight(normed) / self.streams).sigmoid()
        return hidden, injection

    @staticmethod
    def inject(residual: torch.Tensor, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if residual.device.type == "npu":
            from xllm.python_v2.platforms.npu.ops.triton.hc_combine import hc_combine

            combined = hc_combine(residual, output, gate)
            if combined is not None:
                return combined
        streams, hidden = gate.shape[-1], output.shape[-1]
        return torch.addcmul(
            residual.view(*residual.shape[:-1], streams, hidden),
            output.unsqueeze(-2),
            gate.unsqueeze(-1),
        ).view(residual.shape)
