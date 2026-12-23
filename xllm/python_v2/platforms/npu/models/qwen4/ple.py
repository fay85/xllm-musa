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

"""Checkpoint-sharded n-gram lookup and causal per-layer embedding."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.platforms.npu.models.qwen4.residual import GroupRMSNorm
from xllm.python_v2.platforms.npu.models.qwen4.weights import ParallelLoadContext, ScopedWeightLoader
from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed

if TYPE_CHECKING:
    from xllm.python_v2.platforms.npu.execution_metadatas.qwen4_batch import Qwen4Batch
    from xllm.python_v2.platforms.npu.ops.triton.ple.host_lookup import HostEmbeddingTable


class PerLayerEmbedding(nn.Module):
    def __init__(self, config: dict, tp_rank: int, tp_size: int) -> None:
        super().__init__()
        self.hidden = config["hidden_size"]
        self.streams = config["hc_count"]
        self.order = config["ngram_size"]
        self.heads = config["heads_per_ngram"]
        self.parts = config["split_ngram_parts"]
        self.eos = config["eos_token_id"]
        self.kernel = config["ple_conv_kernel_size"]
        self.history = (self.kernel - 1) * self.order
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        width = self.streams * self.hidden
        dim = config["ple_embed_dim"]
        self.head_dim = dim // ((self.order - 1) * self.heads)
        self.kv_proj = nn.Linear(dim, width + self.hidden, bias=False)
        self.conv1d = nn.Conv1d(width, width, self.kernel, groups=width, bias=False)
        self.register_buffer("conv_taps", torch.empty(0), persistent=False)
        self.norm_key = GroupRMSNorm(width, self.hidden, config["rms_norm_eps"])
        self.norm_query = GroupRMSNorm(width, self.hidden, config["rms_norm_eps"])
        self.norm_conv = GroupRMSNorm(width, self.hidden, config["rms_norm_eps"])
        self.register_buffer("layer_multipliers", torch.empty(self.order, dtype=torch.long))
        for name in ("ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            self.register_buffer(name, torch.empty(self.heads * (self.order - 1), dtype=torch.long))
        self.register_buffer("table", torch.empty(0), persistent=False)
        self.host_table: HostEmbeddingTable | None = None
        self.first_row = 0

    def load_weights(self, weights: ScopedWeightLoader, ctx: ParallelLoadContext) -> None:
        weight = self.kv_proj.weight
        weights.load_tensor(weight[: -self.hidden], "key_proj.weight")
        weights.load_tensor(weight[-self.hidden :], "value_proj.weight")
        for name in ("norm_key", "norm_query", "norm_conv", "conv1d"):
            weights.load_tensor(getattr(self, name).weight, f"{name}.weight")
        self.conv_taps = self.conv1d.weight.detach()[:, 0].T.contiguous()
        source = weights.with_prefix("ple_embedding.")
        for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            source.load_tensor(getattr(self, name), name)
        # Checkpoint file boundaries and TP vocabulary boundaries are independent.
        # Copy only the intersection with this rank, without joining the 128 parts.
        offsets = source.get_tensor("ngram_heads_offsets")
        sizes = source.get_tensor("ngram_heads_vocab_sizes")
        rows = int((offsets[-1] + sizes[-1]).item())
        size = (rows + ctx.tp_size - 1) // ctx.tp_size
        self.first_row = size * ctx.tp_rank
        if weight.device.type == "npu" and weight.dtype == torch.bfloat16:
            from xllm.python_v2.platforms.npu.ops.triton.ple.host_lookup import HostEmbeddingTable

            if (
                self.host_table is None
                or self.host_table.rows != size
                or self.host_table.addresses.device != weight.device
            ):
                self.host_table = HostEmbeddingTable(size, self.head_dim, weight.device)
            if self.table.numel():
                self.table = weight.new_empty(0)
        else:
            self.host_table = None
            self.table = weight.new_empty(size, self.head_dim)
        cursor = 0
        for part in range(self.parts):
            shard = source.get_tensor(f"ngram_embedding.shard_{part}.weight")
            if shard.ndim != 2 or shard.size(1) != self.head_dim:
                raise ValueError(f"invalid PLE embedding shard {part}: {tuple(shard.shape)}")
            end = cursor + shard.size(0)
            low = max(cursor, self.first_row)
            high = min(end, self.first_row + size, rows)
            if low < high:
                values = shard[low - cursor : high - cursor]
                if self.host_table is not None:
                    self.host_table.copy_rows(low - self.first_row, values)
                else:
                    self.table[low - self.first_row : high - self.first_row].copy_(values)
            cursor = end
        if cursor < rows:
            raise ValueError(f"PLE checkpoint provides {cursor} rows for {rows} hash buckets")

    def _hash(self, tokens: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        history = torch.cat((previous, tokens)).long()
        start = self.order - 1
        mixed = tokens.long() * self.layer_multipliers[0]
        groups = []
        valid = torch.ones_like(tokens, dtype=torch.bool)
        for lag in range(1, self.order):
            shifted = history[start - lag : start - lag + tokens.numel()]
            valid = valid & (shifted != self.eos)
            mixed = mixed ^ (torch.where(valid, shifted, self.eos) * self.layer_multipliers[lag])
            heads = slice((lag - 1) * self.heads, lag * self.heads)
            groups.append(mixed[:, None] % self.ngram_heads_vocab_sizes[heads] + self.ngram_heads_offsets[heads])
        return torch.cat(groups, dim=-1)

    def _project(self, indices: torch.Tensor) -> torch.Tensor:
        if self.host_table is not None:
            embeddings = self.host_table.lookup(indices)
        else:
            local = (indices >= 0) & (indices < self.table.size(0))
            embeddings = F.embedding(indices.masked_fill(~local, 0), self.table) * local.unsqueeze(-1)
        if self.tp_size > 1:
            distributed.tp_all_reduce(embeddings)
        return self.kv_proj(embeddings.flatten(-2))

    def forward(
        self,
        residual: torch.Tensor,
        ids: torch.Tensor,
        states: Mapping[str, torch.Tensor],
        batch: Qwen4Batch,
    ) -> torch.Tensor:
        if residual.device.type == "npu":
            return self._forward_npu(residual, ids, states, batch)
        width = batch.verify_width
        if not width:
            return self._ple_reference_step(residual, ids, states, batch, 0)
        outputs = [
            self._ple_reference_step(residual[step::width], ids[step::width], states, batch, step)
            for step in range(width)
        ]
        return torch.stack(outputs, dim=1).flatten(0, 1)

    def _ple_reference_step(
        self,
        residual: torch.Tensor,
        ids: torch.Tensor,
        states: Mapping[str, torch.Tensor],
        batch: Qwen4Batch,
        step: int,
    ) -> torch.Tensor:
        batch = batch.state_step(states["ple_length"].size(1), step)
        tokens = states["ple_tokens"].flatten(0, 1)
        conv = states["ple_conv"].flatten(0, 1)
        lengths = states["ple_length"].flatten()
        # Snapshot all sources before updating any slot. Forked requests can
        # read the same prefix while advancing independent destinations.
        previous_ids = torch.where(batch.initial[:, None], tokens.index_select(0, batch.read), self.eos)
        previous_conv = torch.where(batch.initial[:, None, None], conv.index_select(0, batch.read), 0)
        previous_lengths = torch.where(batch.initial, lengths.index_select(0, batch.read), 0)
        result = []
        start = 0
        for i, count in enumerate(batch.counts):
            end = start + count
            result.append(self._reference(residual[start:end], ids[start:end], previous_ids[i], previous_conv[i]))
            start = end
        tokens.index_copy_(0, batch.write, previous_ids)
        conv.index_copy_(0, batch.write, previous_conv)
        increments = 1 if max(batch.counts) == 1 else batch.cu_seqlens.diff()
        lengths.index_copy_(0, batch.write, previous_lengths + increments)
        return torch.cat(result)

    def _forward_npu(
        self, residual: torch.Tensor, ids: torch.Tensor, states: Mapping[str, torch.Tensor], batch: Qwen4Batch
    ) -> torch.Tensor:
        from xllm.python_v2.platforms.npu.ops.triton.ple.embedding import ple_gate_conv, prepare_ple

        if (
            states["ple_tokens"].size(-1) != self.order - 1
            or states["ple_conv"].shape[-2:] != (self.history, self.streams * self.hidden)
            or residual.shape != (ids.numel(), self.streams * self.hidden)
            or self.conv_taps.shape != (self.kernel, self.streams * self.hidden)
        ):
            raise ValueError("Qwen4 PLE inputs, weights and checkpoint geometry must agree")
        ids = ids.contiguous()
        indices, workspace = prepare_ple(
            ids,
            states,
            batch,
            self.layer_multipliers,
            self.ngram_heads_vocab_sizes,
            self.ngram_heads_offsets,
            self.eos,
            self.first_row,
        )
        # Every rank already has the full projection and request state. Applying
        # the depthwise filter locally avoids an AllGather of the convolution.
        return ple_gate_conv(
            self._project(indices),
            residual.contiguous(),
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.norm_key.eps,
            self.conv_taps,
            ids,
            states,
            batch,
            workspace,
        )

    def _reference(
        self, residual: torch.Tensor, ids: torch.Tensor, previous_ids: torch.Tensor, previous_conv: torch.Tensor
    ) -> torch.Tensor:
        kv = self._project(self._hash(ids, previous_ids) - self.first_row)
        key, projected = kv.split((self.streams * self.hidden, self.hidden), dim=-1)
        key = self.norm_key(key).view(-1, self.streams, self.hidden)
        query = self.norm_query(residual).view_as(key)
        score = (key * query).sum(-1) / math.sqrt(self.hidden)
        gate = (score.sign() * score.abs().clamp_min(1e-6).sqrt()).sigmoid()
        value = (gate.unsqueeze(-1) * projected.unsqueeze(1)).flatten(-2)
        history = torch.cat((previous_conv, self.norm_conv(value)))
        weight = self.conv1d.weight[:, 0]
        conv = sum(
            history[i * self.order : i * self.order + len(ids)].float() * weight[:, i].float()
            for i in range(self.kernel)
        )
        update = F.silu(conv.to(value.dtype))
        previous_conv.copy_(history[-self.history :])
        previous_ids.copy_(torch.cat((previous_ids, ids))[-(self.order - 1) :])
        return residual + (value + update)
