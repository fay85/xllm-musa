# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Batch-independent BF16 projections for Qwen4."""

from collections.abc import Callable

import torch
from torch.nn import functional as F

from xllm.python_v2.model_executor.forward_context import try_get_execution_context
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata
from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, RowParallelLinear


def fused_decode_rows(cfg) -> int:
    """Choose a single reduction path for all local decode and verify buckets."""
    capacity = getattr(cfg, "decode_capacity", 0)
    if not capacity:
        return 0
    limit = 16
    if cfg.tp_size == 2:
        requests = 16 if cfg.fp8 else 8
        limit = min(64 if cfg.fp8 else 32, requests * (cfg.num_speculative_tokens + 1))
    return capacity if capacity <= limit else 0


def stable_projection(
    project: Callable[[torch.Tensor], torch.Tensor], inputs: torch.Tensor, max_rows: int | None = None
) -> torch.Tensor:
    """Avoid singleton GEMV and keep split-K within the projection's stable row range."""
    rows = len(inputs)
    if rows == 1:
        return project(F.pad(inputs, (0, 0, 0, 1)))[:1]
    if max_rows is not None and rows > max_rows:
        parts = inputs.tensor_split((rows + max_rows - 1) // max_rows)
        return torch.cat([project(part) for part in parts])
    return project(inputs)


class Qwen4InputProjection(ColumnParallelLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type != "musa" or x.dtype != torch.bfloat16:
            return super().forward(x)
        metadata = try_get_execution_context(PagedAttentionMetadata)
        rows = len(x)
        if metadata is None or not rows:
            return super().forward(x)
        if metadata.is_prefill:
            if x.size(1) == 2048 and ((self.tp_size == 2 and rows <= 32) or (self.tp_size == 1 and rows == 1)):
                return super().forward(F.pad(x, (0, 0, 0, 64 - rows)))[:rows]
            return super().forward(x)
        # TP2 QKV and GDN input projections change split-K above 32 rows.
        if 2 <= rows <= 32 or not 4096 <= self.weight.size(0) <= 6176:
            return super().forward(x)
        return stable_projection(super().forward, x, 32)


class Qwen4OutputProjection(RowParallelLinear):
    def forward_local(self, x: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        rows = len(x)
        if x.device.type != "musa" or x.dtype != torch.bfloat16 or not 0 < rows <= 96 or self.weight.size(0) != 2048:
            return super().forward_local(x, output)
        metadata = try_get_execution_context(PagedAttentionMetadata)
        if metadata is None:
            return super().forward_local(x, output)
        if metadata.is_prefill:
            if self.tp_size not in (1, 2) or rows == 64:
                return super().forward_local(x, output)
            bucket = 64 if rows < 64 else 128
        elif x.size(1) not in (2048, 4096):
            return super().forward_local(x, output)
        elif rows == 1:
            bucket = 2
        # Avoid muDNN's alternate reduction at M=47..64. Split only local
        # GEMM work so the TP group still performs one all-reduce.
        elif 47 <= rows <= 64:
            if output is None:
                output = x.new_empty((rows, 2048))
            split = rows // 2
            super().forward_local(x[:split], output[:split])
            super().forward_local(x[split:], output[split:])
            return output
        else:
            return super().forward_local(x, output)
        value = super().forward_local(F.pad(x, (0, 0, 0, bucket - rows)))[:rows]
        return value if output is None else output.copy_(value)
