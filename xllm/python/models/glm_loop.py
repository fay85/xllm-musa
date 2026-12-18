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

"""GLM-5.x text inference on Ascend with MXFP8 weights and paged BF16 KV."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from scripts.logger import logger
from xllm.python import distributed
from xllm.python.attention.backend import AttentionMetadata, LayerCache
from xllm.python.attention.kv_shard_layout import KVShardLayout
from xllm.python.kernels_npu.mxfp import E8M0, dynamic_mx_quant, quant_matmul_mx
from xllm.python.kernels_npu.sparse_attention import lightning_indexer, sparse_flash_attention_lse
from xllm.python.kernels_npu.weight_layout import format_cast_nz
from xllm.python.layers.attention import Attention
from xllm.python.layers.embedding import HiddenParallelEmbedding
from xllm.python.layers.linear import ColumnParallelLinear
from xllm.python.model_executor.cp_utils import CpContext, cp_merge_rows, cp_shard_positions, cp_shard_rows
from xllm.python.model_executor.forward_context import (
    AclGraphTask,
    capturing_acl_graph,
    get_forward_context,
    in_acl_graph,
    record_layer_event,
    wait_for_layer_load,
)
from xllm.python.model_executor.model_input import ModelInput
from xllm.python.model_executor.model_output import ModelOutput
from xllm.python.model_loader.scoped_weight_loader import StateDictLike
from xllm.python.models.base import PyModelBase
from xllm.python.npu_streams import shared_expert_stream
from xllm.python.platform import current_platform


class _NamedStateDict(StateDictLike, Protocol):
    def keys(self) -> Sequence[str]: ...


class _Checkpoint:
    def __init__(self, shards: Sequence[_NamedStateDict]) -> None:
        self._shards = {name: shard for shard in shards for name in shard.keys()}

    def has(self, name: str) -> bool:
        return name in self._shards

    def get(self, name: str) -> torch.Tensor:
        return self._shards[name].get_tensor(name)

    def mx(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        weight, scale = self.get(name + ".weight"), self.get(name + ".weight_scale_inv")
        if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.uint8:
            raise ValueError(f"Invalid MXFP8 tensor dtypes for {name}: {weight.dtype}, {scale.dtype}")
        if scale.shape != (weight.shape[0], weight.shape[1] // 32):
            raise ValueError(f"Invalid MXFP8 scale shape for {name}: {scale.shape}")
        return weight, scale


@dataclass(frozen=True)
class _Layout:
    prelude: int
    loop: int
    cycles: int
    coda: int
    window: int

    @property
    def loop_end(self) -> int:
        return self.prelude + self.loop

    @property
    def extra_slots(self) -> int:
        return (self.cycles - 1) * self.loop


class _MxLinear(nn.Module):
    def __init__(self, device: torch.device, *, scale_alg: int = 0) -> None:
        super().__init__()
        self.device = device
        self.scale_alg = scale_alg
        self.register_buffer("weight", None)
        self.register_buffer("scale", None)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int, dim: int | None = None) -> None:
        weight, scale = ckpt.mx(name)
        if dim is not None:
            weight = weight.chunk(size, dim)[rank]
            scale = scale.chunk(size, dim)[rank]
        out, width = weight.shape
        self.weight = weight.T.contiguous().to(self.device)
        self.scale = scale.reshape(out, width // 64, 2).transpose(0, 1).contiguous().to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, s = dynamic_mx_quant(x.contiguous(), scale_alg=self.scale_alg)
        return self.forward_quantized(q, s)

    def forward_quantized(self, codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        return quant_matmul_mx(codes, self.weight, self.scale, scales)

    def forward_partials(self, x: torch.Tensor, parts: int) -> torch.Tensor:
        if self.scale is None:
            return torch.stack(
                [
                    F.linear(value, weight)
                    for value, weight in zip(x.chunk(parts, dim=-1), self.weight.chunk(parts, dim=-1), strict=True)
                ]
            )
        codes, scales = dynamic_mx_quant(x.contiguous(), scale_alg=self.scale_alg)
        return self.quantized_partials(codes, scales, parts)

    def quantized_partials(self, codes: torch.Tensor, scales: torch.Tensor, parts: int) -> torch.Tensor:
        return torch.stack(
            [
                quant_matmul_mx(value.contiguous(), weight, scale, activation_scale.contiguous())
                for value, weight, scale, activation_scale in zip(
                    codes.chunk(parts, dim=-1),
                    self.weight.chunk(parts, dim=0),
                    self.scale.chunk(parts, dim=0),
                    scales.chunk(parts, dim=-2),
                    strict=True,
                )
            ]
        )


def _gather_paired_tp(value: torch.Tensor, dim: int, tp_size: int) -> torch.Tensor:
    pair = distributed.all_gather(value, dim=dim, world_size=2, group_name="cp")
    return distributed.all_gather(pair, dim=dim, world_size=tp_size, group_name="tp")


def _sum_from_local_rank(partials: torch.Tensor, rank: int) -> torch.Tensor:
    reduced = partials[rank]
    for peer, value in enumerate(partials.unbind(0)):
        if peer != rank:
            reduced = reduced + value
    return reduced


class _DenseMLP(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        self.gate = _MxLinear(device)
        self.up = _MxLinear(device)
        self.down = _MxLinear(device)
        self.fused_swiglu = False
        self.projection_parts = 1
        self.return_partials = False

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int) -> None:
        self.gate.load(ckpt, name + "gate_proj", rank, size, 0)
        self.up.load(ckpt, name + "up_proj", rank, size, 0)
        self.down.load(ckpt, name + "down_proj", rank, size, 1)

    def forward(self, x: torch.Tensor, part: int | None = None) -> torch.Tensor:
        gate, up = self.gate(x), self.up(x)
        if self.fused_swiglu:
            q, scale = _swiglu_mx_quant(torch.cat((gate, up), dim=-1))
            if self.projection_parts == 1:
                return quant_matmul_mx(q, self.down.weight, self.down.scale, scale)
            partials = self.down.quantized_partials(q, scale, self.projection_parts)
        else:
            activated = F.silu(gate) * up
            if self.projection_parts == 1:
                return self.down(activated)
            partials = self.down.forward_partials(activated, self.projection_parts)
        if part is not None:
            return partials[part]
        if self.return_partials:
            return partials.flatten(0, 1)
        return partials.float().sum(dim=0)


def _swiglu_mx_quant(gate_up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    codes, scales = torch_npu.npu_swiglu_mx_quant(
        gate_up,
        activate_left=True,
        dst_type=torch.float8_e4m3fn,
    )
    return codes, scales.view(torch.uint8)


def _grouped_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    groups: torch.Tensor,
    activation_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if activation_scale is None:
        x, activation_scale = dynamic_mx_quant(x)
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        scale=[scale],
        per_token_scale=[activation_scale],
        split_item=2,
        group_type=0,
        group_list=groups,
        group_list_type=0,
        output_dtype=torch.bfloat16,
        per_token_scale_dtype=E8M0,
        scale_dtype=E8M0,
        x_dtype=torch.float8_e4m3fn,
        weight_dtype=torch.float8_e4m3fn,
    )[0]


class _MoE(nn.Module):
    def __init__(self, cfg: dict, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.device = device
        self.experts = cfg["n_routed_experts"]
        self.ep_size = cfg.get("ep_size", 1)
        self.local = self.experts // (self.ep_size if self.ep_size > 1 else size)
        self.ep_rank = cfg.get("ep_rank", 0)
        self.cross_dp_ep = cfg.get("cross_dp_ep", False)
        self.token_owner_rank = rank if self.cross_dp_ep else self.ep_rank
        self.local_ep_comm_name = cfg.get("local_ep_comm_name")
        self.start = (self.ep_rank if self.ep_size > 1 else rank) * self.local
        self.topk = cfg["num_experts_per_tok"]
        self.routed_scale = cfg["routed_scaling_factor"]
        self.shared = _DenseMLP(device)
        self.shared_ep_across_tp_groups = cfg.get("prefill_cp", False) or cfg.get("reference_tp8", False)
        self.owner_count = (
            cfg.get("local_tp_size", size) if self.cross_dp_ep or self.shared_ep_across_tp_groups else self.ep_size
        )
        self.fused_swiglu = cfg.get("fused_swiglu", False)
        self.fused_expert_gmm1 = cfg.get("fused_expert_gmm1", False)
        self.owner_routing = cfg.get("owner_routing", False)
        self.shared.fused_swiglu = self.fused_swiglu
        self.shared.projection_parts = cfg.get("tp_projection_parts", 1)
        self._shared_stream = (
            shared_expert_stream(device)
            if cfg.get("shared_expert_overlap", False) and device.type == "npu" and self.ep_size > 1
            else None
        )
        for name in ("gate", "correction", "w13", "s13", "w2", "s2"):
            self.register_buffer(name, None)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int) -> None:
        self.gate = ckpt.get(name + "gate.weight").to(self.device, torch.float32)
        self.correction = ckpt.get(name + "gate.e_score_correction_bias").to(self.device, torch.float32)
        shared_size = self.owner_count if self.shared_ep_across_tp_groups else size
        self.shared.load(ckpt, name + "shared_experts.", rank % shared_size, shared_size)
        gate_up, gate_up_scales, down, down_scales = [], [], [], []
        for expert in range(self.start, self.start + self.local):
            prefix = f"{name}experts.{expert}."
            gate, gate_scale = ckpt.mx(prefix + "gate_proj")
            up, up_scale = ckpt.mx(prefix + "up_proj")
            weight, scale = ckpt.mx(prefix + "down_proj")
            gate_up.append(torch.cat((gate.view(torch.uint8), up.view(torch.uint8)), dim=0))
            gate_up_scales.append(torch.cat((gate_scale, up_scale), dim=0))
            down.append(weight.view(torch.uint8))
            down_scales.append(scale)
        self.w13, self.s13 = self._pack(gate_up, gate_up_scales)
        self.w2, self.s2 = self._pack(down, down_scales)
        if self.fused_expert_gmm1:
            self.w13 = format_cast_nz(self.w13.contiguous(), customize_dtype=torch.float8_e4m3fn)
            self.s13 = self.s13.contiguous()

    def _pack(self, weights: list[torch.Tensor], scales: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        weight = torch.stack(weights).view(torch.float8_e4m3fn).to(self.device).transpose(1, 2)
        scale = torch.stack(scales).to(self.device)
        return weight, scale.reshape(*scale.shape[:2], -1, 2).transpose(1, 2)

    def _experts_forward(self, expanded: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
        if self.fused_expert_gmm1:
            codes, scales = self._fused_gmm1_act_quant(expanded, groups)
            return _grouped_mm(codes, self.w2, self.s2, groups, scales)
        gate_up = _grouped_mm(expanded, self.w13, self.s13, groups)
        if self.fused_swiglu:
            codes, scales = _swiglu_mx_quant(gate_up)
            return _grouped_mm(codes, self.w2, self.s2, groups, scales)
        gate, up = gate_up.chunk(2, dim=-1)
        return _grouped_mm((F.silu(gate) * up).contiguous(), self.w2, self.s2, groups)

    def _fused_gmm1_act_quant(self, expanded: torch.Tensor, groups: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, x_scale = dynamic_mx_quant(expanded.contiguous())
        codes, scales = torch_npu.npu_grouped_matmul_swiglu_quant_v2(
            x=x,
            weight=[self.w13],
            weight_scale=[self.s13],
            x_scale=x_scale,
            group_list=groups,
            group_list_type=0,
            dequant_mode=2,
            dequant_dtype=torch.float32,
            quant_mode=2,
            quant_dtype=torch.float8_e4m3fn,
            weight_scale_dtype=E8M0,
            x_scale_dtype=E8M0,
        )
        return codes, scales.view(torch.uint8).reshape(codes.shape[0], -1, 2)

    def _dispatch_experts(
        self,
        x: torch.Tensor,
        routing: tuple[torch.Tensor, torch.Tensor] | None,
        active_rows: int | None = None,
        owner_lane: int | None = None,
    ) -> torch.Tensor:
        # TP has replicated rows. Dispatch each token once and let the layer's
        # existing FP32 TP reduction combine the returned rows and shared experts.
        owner_count = self.owner_count if owner_lane is None else self.ep_size
        if owner_lane is not None:
            owned_rows = slice(owner_lane, None, owner_count)
        elif self.shared_ep_across_tp_groups:
            owned_rows = slice(self.ep_rank, None, owner_count) if self.ep_rank < owner_count else slice(0, 0)
        else:
            owned_rows = slice(self.token_owner_rank, None, owner_count)
        source = x[owned_rows]
        rows = source.shape[0]
        capacity = (x.shape[0] + owner_count - 1) // owner_count
        padding = capacity - rows
        source = F.pad(source, (0, 0, 0, padding)).contiguous()
        if routing is None:
            indices, weights = self._route(source)
            expert_ids = indices.to(torch.int32).contiguous()
            expert_scales = weights.contiguous()
        else:
            indices, weights = routing
            expert_ids = F.pad(indices[owned_rows].to(torch.int32), (0, 0, 0, padding)).contiguous()
            expert_scales = F.pad(weights[owned_rows], (0, 0, 0, padding)).contiguous()
        owned = torch.arange(capacity, device=x.device) < rows
        if active_rows is not None:
            owned = torch.arange(capacity, device=x.device) * self.owner_count + self.token_owner_rank < active_rows
        if self.cross_dp_ep and getattr(get_forward_context().metadata, "dsa_graph_mode", False):
            # The same captured graph serves live and idle DP shards. Real
            # cache slots are outside reserved page zero; graph padding is -1.
            graph_slots = get_forward_context().metadata.slot_mapping[owned_rows]
            owned = owned & F.pad(graph_slots > 0, (0, padding))
        comm_name = self.local_ep_comm_name or distributed.moe_ep_comm_name(x.device)
        if not comm_name:
            raise RuntimeError("GLM Loop EP requires a native HCCL communicator")
        args = dict(
            group_ep=comm_name, ep_world_size=self.ep_size, ep_rank_id=self.ep_rank, moe_expert_num=self.experts
        )
        expanded, _, assist, counts, ep_counts, tp_counts, _ = torch_npu.npu_moe_distribute_dispatch_v2(
            x=source,
            expert_ids=expert_ids,
            x_active_mask=owned,
            expert_token_nums_type=1,
            **args,
        )
        groups = counts.to(torch.int64).cumsum(dim=0)
        if in_acl_graph():
            # Dispatch supplies fixed capacity and device-resident expert counts.
            # Assign unused rows to the final group, as zero inputs, so both
            # grouped matmuls cover the complete buffer on each replay.
            live = torch.arange(expanded.shape[0], device=x.device) < groups[-1]
            expanded = expanded.masked_fill(~live[:, None], 0)
            graph_groups = torch.cat((groups[:-1], torch.full_like(groups[-1:], expanded.shape[0])))
            returned = self._experts_forward(expanded, graph_groups).masked_fill(~live[:, None], 0)
        else:
            valid_rows = int(groups[-1].item())
            returned = torch.zeros_like(expanded)
            if valid_rows:
                returned[:valid_rows].copy_(self._experts_forward(expanded[:valid_rows], groups))
        combined = torch_npu.npu_moe_distribute_combine_v2(
            expand_x=returned,
            expert_ids=expert_ids,
            assist_info_for_combine=assist,
            ep_send_counts=ep_counts,
            tp_send_counts=tp_counts,
            expert_scales=expert_scales,
            x_active_mask=owned,
            **args,
        )
        output = torch.zeros_like(x, dtype=torch.float32)
        output[owned_rows].copy_(combined[:rows])
        return output

    def _forward_ep(
        self,
        x: torch.Tensor,
        routing: tuple[torch.Tensor, torch.Tensor] | None,
        owner_lane: int | None = None,
    ) -> torch.Tensor:
        original_rows = x.shape[0]
        active_rows = None
        if self.cross_dp_ep and not getattr(get_forward_context().metadata, "dsa_graph_mode", False):
            metadata = get_forward_context().metadata
            counts = metadata.dp_execution_token_counts
            if not counts:
                raise ValueError("Cross-replica GLM Loop EP requires group-wide DP token counts")
            active_rows = 0 if metadata.is_dummy else original_rows
            padded_rows = max(max(counts), original_rows)
            x = F.pad(x, (0, 0, 0, padded_rows - original_rows))
            if routing is not None:
                indices, weights = routing
                routing = (
                    F.pad(indices, (0, 0, 0, padded_rows - original_rows)),
                    F.pad(weights, (0, 0, 0, padded_rows - original_rows)),
                )
        # A5 MC2 sizes the window for the worst-case expert fan-out.
        # Leave headroom for communication bookkeeping and alignment.
        hidden = x.shape[-1]
        bytes_per_token = ((2 * hidden + 512) * self.experts + 2 * hidden * self.topk) * 2
        window_bytes = int(os.environ.get("HCCL_BUFFSIZE", "200")) * 1024**2
        per_rank = min(256, max(1, 9 * window_bytes // (10 * bytes_per_token)))
        owner_count = self.owner_count if owner_lane is None else self.ep_size
        dispatch_rows = owner_count * per_rank
        dispatch = self._dispatch_experts
        if owner_lane is not None:
            dispatch = partial(dispatch, owner_lane=owner_lane)
        if x.shape[0] <= dispatch_rows:
            return dispatch(x, routing, active_rows)[:original_rows]

        if self.cross_dp_ep:
            outputs = []
            for start in range(0, x.shape[0], dispatch_rows):
                stop = start + dispatch_rows
                routes = None if routing is None else (routing[0][start:stop], routing[1][start:stop])
                outputs.append(dispatch(x[start:stop], routes, max(0, active_rows - start)))
            return torch.cat(outputs)[:original_rows]

        if routing is None:
            return torch.cat([dispatch(hidden, None) for hidden in x.split(dispatch_rows)])
        indices, weights = routing
        return torch.cat(
            [
                dispatch(hidden, (experts, scales))
                for hidden, experts, scales in zip(
                    x.split(dispatch_rows), indices.split(dispatch_rows), weights.split(dispatch_rows), strict=True
                )
            ]
        )

    def forward_paired(self, x: torch.Tensor, lane: int, part: int) -> torch.Tensor:
        routing = None if in_acl_graph() and self.owner_routing else self._route(x)
        return self._forward_ep(x, routing, owner_lane=lane) + self.shared(x, part).float()

    def _run_ep(self, x: torch.Tensor, routing: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        # The first TP group owns the shared expert and the inputs to routed experts.
        if self.shared_ep_across_tp_groups and self.ep_rank >= self.owner_count:
            return self._forward_ep(x, routing)
        if self._shared_stream is None or not in_acl_graph():
            return self._forward_ep(x, routing) + self.shared(x).float()
        current = torch.npu.current_stream(x.device)
        self._shared_stream.wait_stream(current)
        x.record_stream(self._shared_stream)
        with torch.npu.stream(self._shared_stream):
            shared = self.shared(x)
        routed = self._forward_ep(x, routing)
        current.wait_stream(self._shared_stream)
        shared.record_stream(current)
        return routed + shared.float()

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = F.linear(x.float(), self.gate).sigmoid()
        indices = (scores + self.correction).topk(self.topk, dim=-1, sorted=False).indices
        weights = scores.gather(1, indices)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * self.routed_scale
        return indices, weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ep_size > 1 and self.owner_routing and in_acl_graph():
            return self._run_ep(x, None)
        indices, weights = self._route(x)
        if self.ep_size > 1:
            return self._run_ep(x, (indices, weights))
        local_ids = indices.flatten() - self.start
        selected = torch.where((local_ids >= 0) & (local_ids < self.local))[0]
        shared = self.shared(x).float()
        if selected.numel() == 0:
            return shared

        # Pack only the routes owned by this rank. Decode can leave a rank
        # with zero local routes; unpermute over a padded grouped-matmul output
        # can read unwritten rows even when their routing weights are zero.
        experts = local_ids.index_select(0, selected)
        experts, order = experts.sort()
        selected = selected.index_select(0, order)
        token_rows = selected // self.topk
        groups = torch.searchsorted(experts, torch.arange(1, self.local + 1, device=x.device))
        expanded = x.index_select(0, token_rows)
        result = self._experts_forward(expanded, groups)
        route_weights = weights.flatten().index_select(0, selected)
        # Each selected route has a unique token/top-k slot. Write each
        # contribution once, then sum in slot order. Keep FP32 through TP reduction.
        routed = x.new_zeros((x.shape[0] * self.topk, x.shape[1]), dtype=torch.float32)
        routed.index_copy_(0, selected, result.float() * route_weights[:, None])
        return routed.view(x.shape[0], self.topk, x.shape[1]).sum(dim=1) + shared


@dataclass(frozen=True)
class _RequestRows:
    start: int
    stop: int
    slots: torch.Tensor | None
    causal_ends: torch.Tensor
    window_indices: torch.Tensor
    block_table: torch.Tensor
    prefill: bool


def _block_table(metadata: AttentionMetadata) -> torch.Tensor:
    table = metadata.block_table
    if table is None:
        table = next((t for t in metadata.multi_block_tables if t is not None), None)
    if table is None:
        raise ValueError("GLM Loop requires a paged block table")
    return table


@dataclass(frozen=True)
class _ShardedKvBatch:
    layout: KVShardLayout
    pages: torch.Tensor
    compact_table: torch.Tensor
    index_table: torch.Tensor
    write_rows: torch.Tensor
    write_slots: torch.Tensor
    local_rows: torch.Tensor | None
    local_slots: torch.Tensor | None
    current_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    graph_index_slots: torch.Tensor | None = None

    @classmethod
    def build(
        cls, metadata: AttentionMetadata, layout: KVShardLayout, *, preserve_local_kv: bool = False
    ) -> _ShardedKvBatch:
        if in_acl_graph():
            return cls._build_graph(metadata, layout, preserve_local_kv=preserve_local_kv)
        table = _block_table(metadata)
        # Verify can repeat a sequence's page list per query. Fetch each page
        # once and keep the inverse mapping for each query's logical table.
        pages, compact = torch.unique(table.clamp_min(0).long(), sorted=True, return_inverse=True)
        slots = metadata.slot_mapping.flatten().long()
        write_slots = layout.localize_slots(slots)
        owned = write_slots >= 0
        local_rows = local_slots = None
        if preserve_local_kv:
            # MTP can direct a placeholder write to reserved block zero.
            local_rows = (slots >= layout.block_size).nonzero().flatten()
            live_slots = slots.index_select(0, local_rows)
            compact_pages = torch.searchsorted(pages, live_slots // layout.block_size)
            local_slots = compact_pages * layout.block_size + live_slots % layout.block_size
        return cls(
            layout,
            pages,
            compact,
            layout.expand_indexer_block_table(table),
            owned.nonzero().flatten(),
            write_slots[owned],
            local_rows,
            local_slots,
        )

    @classmethod
    def _build_graph(
        cls, metadata: AttentionMetadata, layout: KVShardLayout, *, preserve_local_kv: bool
    ) -> _ShardedKvBatch:
        table = _block_table(metadata)
        slots = metadata.slot_mapping.flatten().long()
        rows = torch.arange(slots.numel(), device=slots.device)
        padding = rows % layout.physical_dim
        live = slots >= layout.block_size
        owned_slots = layout.localize_slots(slots)
        write_slots = torch.where(live & (owned_slots >= 0), owned_slots, padding)
        index_slots = torch.where(live, slots, padding)
        page_ids = torch.arange(table.numel(), dtype=table.dtype, device=table.device).view_as(table)
        columns = torch.arange(table.shape[1], device=table.device)
        lengths = metadata.kv_seq_lens
        active = columns < (lengths[:, None] + layout.block_size - 1) // layout.block_size
        page_table = torch.where(active, table.clamp_min(0), 0)
        pages = page_table.flatten().long()
        local_rows = local_slots = None
        if preserve_local_kv:
            # Every verify row may read a current token from any other row
            # belonging to the same sequence. Find that page in each compact
            # row and direct masked writes to distinct temporary slots.
            write_pages = slots // layout.block_size
            matches = (page_table[:, :, None] == write_pages) & live
            offsets = torch.where(matches, page_ids[:, :, None].long() * layout.block_size, -1).amax(dim=1)
            padding_base = table.numel() * layout.block_size
            copy_rows = rows.expand(table.shape[0], -1)
            local_slots = torch.where(
                offsets >= 0,
                offsets + slots % layout.block_size,
                padding_base + torch.arange(copy_rows.numel(), device=slots.device).view_as(copy_rows),
            ).flatten()
            local_rows = copy_rows.reshape(-1)
        return cls(
            layout,
            pages,
            layout.expand_indexer_block_table(page_ids),
            layout.expand_indexer_block_table(page_table),
            rows,
            write_slots,
            local_rows,
            local_slots,
            graph_index_slots=index_slots,
        )

    def materialize(
        self, bank: LayerCache, current: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bank.key is None or bank.value is None:
            raise ValueError("GLM Loop requires both latent and rotary cache tensors")
        # Like the PCP prefill backend, gather owner pages and interleave them
        # in block-major order. Both Loop banks use these same page numbers.
        key = bank.key.index_select(0, self.pages)
        rotary = bank.value.index_select(0, self.pages)
        width = self.layout.dcp_size
        values = torch.cat((key, rotary), dim=-1)
        values = distributed.all_gather(values, dim=0, world_size=width, group_name="cp")
        values = values.unflatten(0, (width, self.pages.numel())).transpose(0, 1).flatten(0, 1)
        values = values.flatten(0, -2)
        if current is not None and self.local_rows is not None and self.local_slots is not None:
            # TP4 paired lanes keep their own BF16 residuals. Reuse the exact
            # KV they just computed for this forward, even for peer-owned slots.
            current_rows = torch.cat(current, dim=-1).index_select(0, self.local_rows)
            if self.graph_index_slots is not None:
                padding = (self.local_slots.numel() + self.layout.physical_dim - 1) // self.layout.physical_dim
                values = F.pad(values, (0, 0, 0, padding * self.layout.physical_dim))
            values.index_copy_(0, self.local_slots, current_rows)
        latent, key_rope = values.split((key.shape[-1], rotary.shape[-1]), dim=-1)
        if self.graph_index_slots is not None:
            return latent.contiguous(), key_rope.contiguous()
        return latent, key_rope


def _request_rows(
    metadata: AttentionMetadata,
    page_size: int,
    window: int,
    device: torch.device,
    *,
    device_lengths: bool = False,
    sharded_kv: _ShardedKvBatch | None = None,
) -> list[_RequestRows]:
    if sharded_kv is None:
        slot_table = index_table = _block_table(metadata)
    else:
        slot_table = sharded_kv.compact_table
        index_table = sharded_kv.index_table
        page_size = sharded_kv.layout.block_size
    lengths = metadata.kv_seq_lens_host_values
    if device_lengths or not lengths:
        lengths = metadata.kv_seq_lens.tolist()
    offsets = metadata.q_cu_seq_lens_host_values
    if not offsets:
        offsets = metadata.q_cu_seq_lens.tolist()
    if offsets[0] != 0:
        offsets = [0, *offsets]
    if len(lengths) == len(offsets) and lengths[0] == 0:
        lengths = [end - start for start, end in zip(lengths[:-1], lengths[1:], strict=True)]
    requests = []
    for row, (start, end, length) in enumerate(zip(offsets[:-1], offsets[1:], lengths, strict=True)):
        positions = torch.arange(length, dtype=torch.int32, device=device)
        pages = slot_table[row].gather(0, (positions // page_size).long()).to(torch.int32)
        slots = (pages * page_size + positions % page_size).long()
        causal_ends = positions[length - (end - start) :] + 1
        width = min(window, length)
        window_indices = causal_ends[:, None] - width + torch.arange(width, device=device)
        requests.append(
            _RequestRows(
                start,
                end,
                slots,
                causal_ends,
                window_indices,
                index_table[row : row + 1],
                metadata.is_prefill or metadata.is_chunked_prefill,
            )
        )
    return requests


def _pcp_request_rows(requests: list[_RequestRows], context: CpContext) -> list[_RequestRows]:
    segments = []
    offset = 0
    for request in requests:
        length = request.stop - request.start
        chunk = (length + 2 * context.cp_size - 1) // (2 * context.cp_size)
        for i, owner in enumerate((context.cp_rank, 2 * context.cp_size - 1 - context.cp_rank)):
            start = owner * chunk
            stop = min(start + chunk, length)
            if start < stop:
                local_start = offset + i * chunk
                # The lightning indexer uses right-aligned causal masking.
                # Give this segment its absolute prefix, ending with its last query.
                assert request.slots is not None
                prefix = request.slots.numel() - length
                segments.append(
                    replace(
                        request,
                        start=local_start,
                        stop=local_start + stop - start,
                        slots=request.slots[: prefix + stop],
                        causal_ends=request.causal_ends[start:stop],
                        window_indices=request.window_indices[start:stop],
                    )
                )
        offset += 2 * chunk
    return segments


def _graph_decode_rows(metadata: AttentionMetadata, page_size: int, window: int) -> list[_RequestRows]:
    table = metadata.block_table
    lengths = metadata.kv_seq_lens[:, None]
    width = min(window, table.shape[1] * page_size)
    window_positions = (lengths - window).clamp_min(0) + torch.arange(width, device=table.device)
    window_positions = torch.where(window_positions < lengths, window_positions, -1)
    return [
        _RequestRows(row, row + 1, None, lengths[row], window_positions[row : row + 1], table[row : row + 1], False)
        for row in range(table.shape[0])
    ]


def _decode_requests(
    metadata: AttentionMetadata,
    page_size: int,
    window: int,
    device: torch.device,
    *,
    device_lengths: bool = False,
    sharded_kv: _ShardedKvBatch | None = None,
) -> tuple[list[_RequestRows], torch.Tensor]:
    slots = metadata.slot_mapping.flatten().long()
    if not in_acl_graph():
        return _request_rows(
            metadata, page_size, window, device, device_lengths=device_lengths, sharded_kv=sharded_kv
        ), slots
    if capturing_acl_graph():
        logger.info(
            "Capturing GLM Loop ACL decode graph with %d rows for %d KV banks",
            slots.numel(),
            len(get_forward_context().layer_caches),
        )
    logical_page_size = sharded_kv.layout.block_size if sharded_kv is not None else page_size
    requests = _graph_decode_rows(metadata, logical_page_size, window)
    if sharded_kv is not None and sharded_kv.graph_index_slots is not None:
        return requests, sharded_kv.graph_index_slots
    # Negative slots belong to graph padding. Put them on reserved page zero.
    padding_slots = torch.arange(slots.numel(), device=slots.device) % page_size
    return requests, torch.where(slots >= 0, slots, padding_slots)


def _paged_slots(
    block_table: torch.Tensor, lengths: torch.Tensor, positions: torch.Tensor, page_size: int
) -> torch.Tensor:
    # Fixed-width graph gathers may include masked positions. Read those
    # from a live page so the unused part of the table is never accessed.
    live = torch.minimum(positions.clamp_min(0), lengths.clamp_min(1) - 1)
    pages = block_table.gather(1, live // page_size).long()
    return pages * page_size + live % page_size


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x[..., ::2], x[..., 1::2]
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def _hadamard(x: torch.Tensor) -> torch.Tensor:
    width = x.shape[-1]
    values = x.float()
    stride = 1
    while stride < width:
        left, right = values.reshape(*x.shape[:-1], -1, 2, stride).unbind(-2)
        values = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        stride *= 2
    return (values * width**-0.5).to(x.dtype)


def _ordered_topk(scores: torch.Tensor, causal_ends: torch.Tensor, k: int) -> torch.Tensor:
    """Select causal keys by score, break ties by position, and emit in position order."""
    width = scores.shape[-1]
    k = min(k, width)
    positions = torch.arange(width, device=scores.device, dtype=torch.int32)
    valid = positions < causal_ends[:, None]
    scores = scores.masked_fill(~valid, -torch.inf)
    cutoff = scores.topk(k, dim=-1).values[:, -1:]
    above = valid & (scores > cutoff)
    tied = valid & (scores == cutoff)
    remaining = k - above.sum(dim=-1, keepdim=True, dtype=torch.int32)
    chosen = above | (tied & (tied.cumsum(dim=-1, dtype=torch.int32) <= remaining))
    indices = torch.where(chosen, positions, width).topk(k, dim=-1, largest=False, sorted=True).values
    return indices.masked_fill(indices == width, -1).long()


class _Indexer(nn.Module):
    def __init__(self, cfg: dict, device: torch.device, rope_dim: int) -> None:
        super().__init__()
        self.heads = cfg["index_n_heads"]
        self.dim = cfg["index_head_dim"]
        self.topk = cfg["index_topk"]
        self.native_topk = cfg.get("native_topk", False)
        self.ordered_topk = cfg.get("ordered_topk", False)
        self.reuse_mtp_topk = cfg.get("reuse_mtp_topk", False)
        self.rope_dim = rope_dim
        self.query = _MxLinear(device)
        self.key = _MxLinear(device)
        self.norm = nn.LayerNorm(self.dim, eps=1e-6, device=device, dtype=torch.float32)
        self.score = nn.Linear(cfg["hidden_size"], self.heads, bias=False, device=device, dtype=torch.float32)

    def load(self, ckpt: _Checkpoint, name: str) -> None:
        self.query.load(ckpt, name + "wq_b", 0, 1)
        self.key.load(ckpt, name + "wk", 0, 1)
        self.norm.weight.copy_(ckpt.get(name + "k_norm.weight"))
        self.norm.bias.copy_(ckpt.get(name + "k_norm.bias"))
        self.score.weight.copy_(ckpt.get(name + "weights_proj.weight"))

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rot, plain = x.split((self.rope_dim, self.dim - self.rope_dim), dim=-1)
        return _hadamard(torch.cat((_rope(rot, cos, sin), plain), dim=-1))

    def forward(
        self,
        x: torch.Tensor,
        q_c: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: torch.Tensor,
        slots: torch.Tensor,
        requests: list[_RequestRows],
        pcp: CpContext | None = None,
        sharded_kv: _ShardedKvBatch | None = None,
    ) -> list[torch.Tensor]:
        # Maintain the index cache even when the current request takes the short-context shortcut.
        key = self.key(x)
        key = self._rotate(self.norm(key.float()).to(x.dtype).unsqueeze(1), cos, sin).squeeze(1)
        storage = cache.view(-1, self.dim)
        if pcp is not None:
            key = cp_merge_rows(key, pcp)
        storage.index_copy_(0, slots, key)
        reused = get_forward_context().mtp_topk_indices if self.reuse_mtp_topk else None
        if in_acl_graph():
            metadata = get_forward_context().metadata
            table = metadata.block_table if sharded_kv is None else sharded_kv.index_table
            lengths = metadata.kv_seq_lens
            width = min(self.topk, table.shape[1] * cache.shape[1])
            positions = torch.arange(width, device=x.device)[None, :].expand(len(requests), -1)
            if reused is not None:
                positions = torch.where(lengths[:, None] > self.topk, reused[:, :width], positions)
            elif self.native_topk and not self.ordered_topk and width == self.topk:
                q = self._rotate(self.query(q_c).reshape(-1, self.heads, self.dim), cos, sin)
                weights = self.score(x.float()) * self.heads**-0.5
                # TND uses cumulative query lengths. Each verify lane is a
                # separate one-token query with its own absolute KV length.
                query_ends = torch.arange(1, len(requests) + 1, dtype=torch.int32, device=x.device)
                indices = self._select_native(
                    q.to(x.dtype).contiguous(), cache, weights.to(x.dtype).contiguous(), query_ends, lengths, table
                )
                positions = torch.where(lengths[:, None] > self.topk, indices, positions)
            return [positions[row : row + 1] for row in range(len(requests))]
        # Eager execution scores and selects indices in Torch.
        use_scores = self.ordered_topk or any(
            rows.slots is not None and rows.slots.numel() > self.topk for rows in requests
        )
        if use_scores and reused is None:
            q = self._rotate(self.query(q_c).reshape(-1, self.heads, self.dim), cos, sin).float()
            weights = self.score(x.float()) * self.heads**-0.5

        result = []
        for rows in requests:
            assert rows.slots is not None
            positions = torch.arange(rows.slots.numel(), device=x.device)
            if not self.ordered_topk and rows.slots.numel() <= self.topk:
                result.append(positions.expand(rows.stop - rows.start, -1))
                continue
            if reused is not None:
                result.append(reused[rows.start : rows.stop])
                continue
            index_slots = rows.slots
            if sharded_kv is not None:
                page_size = sharded_kv.layout.physical_dim
                pages = rows.block_table[0].gather(0, positions // page_size)
                index_slots = (pages * page_size + positions % page_size).long()
            keys = storage.index_select(0, index_slots).float().T
            selected = []
            for start in range(rows.start, rows.stop, 8):
                stop = min(start + 8, rows.stop)
                local = slice(start - rows.start, stop - rows.start)
                scores = ((q[start:stop] @ keys) * self.dim**-0.5).relu()
                scores = (scores * weights[start:stop, :, None]).sum(dim=1)
                causal_ends = rows.causal_ends[local]
                if self.ordered_topk:
                    selected.append(_ordered_topk(scores, causal_ends, self.topk))
                else:
                    scores.masked_fill_(positions[None, :] >= causal_ends[:, None], -torch.inf)
                    selected.append(scores.topk(self.topk, dim=-1).indices)
            result.append(torch.cat(selected))
        return result

    def _select_native(
        self,
        q: torch.Tensor,
        cache: torch.Tensor,
        weights: torch.Tensor,
        query_ends: torch.Tensor,
        lengths: torch.Tensor,
        block_table: torch.Tensor,
    ) -> torch.Tensor:
        indices = lightning_indexer(
            q,
            cache.reshape(*cache.shape[:2], 1, self.dim),
            weights,
            query_ends,
            lengths,
            block_table,
            "TND",
            "PA_BSND",
            self.topk,
            3,
            2**63 - 1,
            2**63 - 1,
            False,
        )
        return indices.reshape(q.shape[0], self.topk).long()


def _attention_linear(layer: _MxLinear, x: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 weights to BF16 for eager attention projections."""
    if layer.scale is None or in_acl_graph():
        return layer(x)
    exponent = layer.scale.permute(0, 2, 1).reshape(-1, layer.scale.shape[-2]).float() - 127
    blocked = layer.weight.contiguous().float().reshape(exponent.shape[0], 32, exponent.shape[1])
    weight = (blocked * torch.exp2(exponent).unsqueeze(1)).flatten(0, 1).to(torch.bfloat16)
    return x.to(torch.bfloat16) @ weight


_KV_SCALE_GROUP = 128
_FP8_MAX = 448.0
_SHORT_PREFILL_MAX = 256


def _pack_fp8_kv(values: torch.Tensor) -> torch.Tensor:
    """Pack E4M3 latent and continuous FP32 scales into the allocated BF16 rows."""
    groups = values.float().unflatten(-1, (-1, _KV_SCALE_GROUP))
    scales = groups.abs().amax(dim=-1, keepdim=True) / _FP8_MAX
    divisor = torch.where(scales > 0, scales, 1.0)
    codes = (groups / divisor).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    packed = torch.cat((codes.flatten(-2).view(torch.uint8), scales.squeeze(-1).view(torch.uint8)), dim=-1)
    return F.pad(packed, (0, values.shape[-1] * 2 - packed.shape[-1])).view(values.dtype)


def _unpack_fp8_kv(packed: torch.Tensor, *, keep_fp32: bool = False) -> torch.Tensor:
    width = packed.shape[-1]
    raw = packed.view(torch.uint8)
    codes = raw[..., :width].contiguous().view(torch.float8_e4m3fn).float()
    scales = raw[..., width : width + 4 * (width // _KV_SCALE_GROUP)].contiguous().view(torch.float32)
    latent = (codes.unflatten(-1, (-1, _KV_SCALE_GROUP)) * scales.unsqueeze(-1)).flatten(-2)
    return latent if keep_fp32 else latent.to(packed.dtype)


def _gather_bank(
    storage: tuple[torch.Tensor, torch.Tensor],
    slots: torch.Tensor,
    indices: torch.Tensor,
    fp8_kv: bool,
    *,
    keep_fp32: bool = False,
) -> torch.Tensor:
    return _read_bank(storage, slots[indices.clamp_min(0)], fp8_kv, keep_fp32=keep_fp32)


def _read_bank(
    storage: tuple[torch.Tensor, torch.Tensor],
    slots: torch.Tensor,
    fp8_kv: bool,
    *,
    keep_fp32: bool = False,
) -> torch.Tensor:
    key, rope = storage
    physical_slots = slots.flatten()
    latent = key.index_select(0, physical_slots)
    if fp8_kv:
        latent = _unpack_fp8_kv(latent, keep_fp32=keep_fp32)
    rotary = rope.index_select(0, physical_slots).to(latent.dtype)
    return torch.cat((latent, rotary), dim=-1).reshape(*slots.shape, key.shape[-1] + rope.shape[-1])


def _decode_bank(
    query: torch.Tensor, keys: torch.Tensor, latent_dim: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    query_latent, query_rope = query.split((latent_dim, query.shape[-1] - latent_dim), dim=-1)
    key_latent, key_rope = keys.split((latent_dim, keys.shape[-1] - latent_dim), dim=-1)
    output, lse = torch_npu.npu_fused_infer_attention_score_v2(
        query_latent.unsqueeze(2).contiguous(),
        key_latent.unsqueeze(1).contiguous(),
        key_latent.unsqueeze(1).contiguous(),
        query_rope=query_rope.unsqueeze(2).contiguous(),
        key_rope=key_rope.unsqueeze(1).contiguous(),
        num_query_heads=query.shape[1],
        num_key_value_heads=1,
        input_layout="BNSD",
        softmax_scale=scale,
        return_softmax_lse=True,
    )
    return output.squeeze(2), lse.squeeze(2)


def _decode_bank_graph(
    query: torch.Tensor,
    keys: torch.Tensor,
    latent_dim: int,
    scale: float,
    row: int | None = None,
    *,
    device_lengths: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    context = get_forward_context()
    lengths = context.metadata.kv_seq_lens_host_values
    width = keys.shape[1]

    def actual_lengths() -> list[int]:
        if row is not None:
            return [min(width, lengths[row])]
        return [min(width, length) for length in lengths]

    query_latent, query_rope = query.split((latent_dim, query.shape[-1] - latent_dim), dim=-1)
    key_latent, key_rope = keys.split((latent_dim, keys.shape[-1] - latent_dim), dim=-1)
    q = query_latent.unsqueeze(2).contiguous()
    k = key_latent.unsqueeze(1).contiguous()
    q_rope = query_rope.unsqueeze(2).contiguous()
    k_rope = key_rope.unsqueeze(1).contiguous()
    if device_lengths is not None:
        # Prelaunch knows the accepted KV lengths only on device. A fixed
        # FIA mask lets the draft consume them without a host synchronization.
        offsets = torch.arange(width, device=keys.device)
        mask = offsets >= device_lengths.clamp_min(1).reshape(-1, 1, 1, 1)
        output, lse = torch_npu.npu_fused_infer_attention_score_v2(
            q,
            k,
            k,
            query_rope=q_rope,
            key_rope=k_rope,
            atten_mask=mask,
            num_query_heads=query.shape[1],
            num_key_value_heads=1,
            input_layout="BNSD",
            softmax_scale=scale,
            return_softmax_lse=True,
        )
        return output.squeeze(2), lse.squeeze(2)

    if lengths is None:
        raise RuntimeError("GLM Loop FIA capture requires host KV lengths")
    graph = context.acl_graph
    if graph is not None:
        # Graph task updates retain their argument tensors. Stage inputs in
        # stable buffers shared by the serial FIA tasks on the graph stream.
        inputs = (q, k, q_rope, k_rope)
        input_key = (_decode_bank_graph, "inputs", tuple(t.shape for t in inputs), q.dtype)
        staging = context.layer_shared_cache.get(input_key)
        if staging is None:
            staging = tuple(torch.empty_like(t) for t in inputs)
            context.layer_shared_cache[input_key] = staging
        for target, value in zip(staging, inputs, strict=True):
            target.copy_(value)
        q, k, q_rope, k_rope = staging
    kwargs = dict(
        query_rope=q_rope,
        key_rope=k_rope,
        num_query_heads=query.shape[1],
        num_key_value_heads=1,
        input_layout="BNSD",
        softmax_scale=scale,
        return_softmax_lse=True,
    )
    if graph is None:
        output, lse = torch_npu.npu_fused_infer_attention_score_v2(q, k, k, actual_seq_kvlen=actual_lengths(), **kwargs)
        return output.squeeze(2), lse.squeeze(2)

    output = torch.empty_like(q)
    lse = torch.empty((*q.shape[:-1], 1), dtype=torch.float32, device=q.device)
    # FIA tasks execute serially on the graph stream. Keep one workspace per
    # shape across physical layers and loop iterations. Each update closure
    # retains this allocation at the address recorded by the graph.
    workspace_key = (_decode_bank_graph, q.shape, k.shape, q.dtype)
    workspace = context.layer_shared_cache.get(workspace_key)
    if workspace is None:
        workspace = torch_npu._npu_fused_infer_attention_score_v2_get_max_workspace(q, k, k, **kwargs)
        context.layer_shared_cache[workspace_key] = workspace

    def update() -> None:
        torch.ops.npu.npu_fused_infer_attention_score_v2.out(
            q, k, k, actual_seq_kvlen=actual_lengths(), workspace=workspace, out=[output, lse], **kwargs
        )

    stream = graph.stream
    event = torch.npu.ExternalEvent()
    event.wait(stream)
    event.reset(stream)
    torch.npu.graph_task_group_begin(stream)
    try:
        update()
    finally:
        handle = torch.npu.graph_task_group_end(stream)
    graph.tasks.append(AclGraphTask(event, handle, update))
    return output.squeeze(2), lse.squeeze(2)


def _merge_banks(
    prefix: torch.Tensor, prefix_lse: torch.Tensor, window: torch.Tensor, window_lse: torch.Tensor
) -> torch.Tensor:
    prefix_empty = torch.isneginf(prefix_lse)
    window_empty = torch.isneginf(window_lse)
    delta = (window_lse - prefix_lse).masked_fill(prefix_empty & window_empty, 0)
    window_weight = torch.sigmoid(delta)
    prefix = prefix.masked_fill(prefix_empty, 0)
    window = window.masked_fill(window_empty, 0)
    return (prefix.float() * (1 - window_weight) + window.float() * window_weight).to(prefix.dtype)


def _attend_expanded(
    q: torch.Tensor,
    keys: torch.Tensor,
    valid: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    latent_dim = w_uk.shape[-1]
    latent, rotary = keys.split((latent_dim, keys.shape[-1] - latent_dim), dim=-1)
    # Short prefill shares a single contiguous causal history for all query rows.
    latent = latent.squeeze(0)
    rotary = rotary.expand(w_uk.shape[0], -1, -1)
    key = torch.cat((latent @ w_uk.transpose(1, 2), rotary), dim=-1)
    value = latent @ w_uv
    scores = torch.bmm(q.transpose(0, 1).float(), key.float().transpose(1, 2)) * scale
    probability = scores.masked_fill(~valid[None, ...], -torch.inf).softmax(dim=-1)
    return torch.bmm(probability, value.float()).transpose(0, 1).to(q.dtype)


def _decode_paged_banks(
    q: torch.Tensor,
    stored: tuple[torch.Tensor, torch.Tensor],
    prefix: tuple[torch.Tensor, torch.Tensor],
    requests: list[_RequestRows],
    topk: list[torch.Tensor],
    later_cycle: bool,
    latent_dim: int,
    scale: float,
    page_size: int,
    block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    context = get_forward_context()
    table = context.metadata.block_table if block_table is None else block_table
    lengths = context.metadata.kv_seq_lens.clamp_min(1)
    query, rope = q.split((latent_dim, q.shape[-1] - latent_dim), dim=-1)
    query, rope = query.contiguous(), rope.contiguous()
    plans = context.layer_shared_cache
    if _decode_paged_banks not in plans:
        query_ends = torch.arange(1, table.shape[0] + 1, device=q.device, dtype=torch.int32)
        window = torch.cat([rows.window_indices for rows in requests])
        # An otherwise empty padding lane can read the reserved page.
        padding = context.metadata.kv_seq_lens == 0
        window[:, 0] = torch.where(padding, 0, window[:, 0])
        plans[_decode_paged_banks] = lengths, query_ends, window.to(torch.int32).unsqueeze(1).contiguous()
    lengths, query_ends, window_indices = plans[_decode_paged_banks]
    index_key = (_decode_paged_banks, tuple(topk))
    indices = plans.get(index_key)
    if indices is None:
        selected = torch.cat(topk)
        indices = torch.where(selected < lengths[:, None], selected, -1).to(torch.int32).unsqueeze(1)
        plans[index_key] = indices

    def attend(bank: tuple[torch.Tensor, torch.Tensor], selection: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key, key_rope = (values.view(-1, page_size, 1, values.shape[-1]) for values in bank)
        output, maximum, denominator = sparse_flash_attention_lse(
            query,
            key,
            key,
            selection,
            table,
            query_ends,
            lengths,
            rope,
            key_rope,
            scale,
            1,
            "TND",
            "PA_BSND",
            3,
            return_softmax_lse=True,
        )
        lse = (maximum + denominator.log()).squeeze(0).unsqueeze(-1)
        return output, lse

    prefix_out, prefix_lse = attend(prefix, indices)
    if not later_cycle:
        return prefix_out
    window_out, window_lse = attend(stored, window_indices)
    return _merge_banks(prefix_out, prefix_lse, window_out, window_lse)


def _attend(
    q: torch.Tensor,
    stored: tuple[torch.Tensor, torch.Tensor],
    prefix: tuple[torch.Tensor, torch.Tensor],
    requests: list[_RequestRows],
    topk: list[torch.Tensor],
    later_cycle: bool,
    latent_dim: int,
    scale: float,
    fp8_kv: bool,
    native_decode: bool,
    *,
    reference_fp8_decode: bool = False,
    batched_graph_fia: bool = False,
    paged_sfa: bool = False,
    device_graph_lengths: bool = False,
    page_size: int,
    graph_block_table: torch.Tensor | None = None,
) -> torch.Tensor:
    output = []
    graph_decode = in_acl_graph()
    if graph_decode and paged_sfa:
        return _decode_paged_banks(
            q, stored, prefix, requests, topk, later_cycle, latent_dim, scale, page_size, graph_block_table
        )
    if graph_decode and batched_graph_fia:
        metadata = get_forward_context().metadata
        table = metadata.block_table
        lengths = metadata.kv_seq_lens[:, None]
        prefix_slots = _paged_slots(table, lengths, torch.cat(topk), page_size)
        prefix_keys = _read_bank(prefix, prefix_slots, fp8_kv)
        prefix_out, prefix_lse = _decode_bank_graph(
            q, prefix_keys, latent_dim, scale, device_lengths=lengths if device_graph_lengths else None
        )
        if not later_cycle:
            return prefix_out
        window = torch.cat([rows.window_indices for rows in requests])
        window_slots = _paged_slots(table, lengths, window, page_size)
        window_keys = _read_bank(stored, window_slots, fp8_kv)
        window_out, window_lse = _decode_bank_graph(q, window_keys, latent_dim, scale)
        return _merge_banks(prefix_out, prefix_lse, window_out, window_lse)

    for rows, selected in zip(requests, topk, strict=True):
        keep_fp32 = reference_fp8_decode and fp8_kv and not rows.prefill
        for start in range(0, rows.stop - rows.start, 8):
            stop = min(start + 8, rows.stop - rows.start)
            indices = selected[start:stop]
            query = q[rows.start + start : rows.start + stop]
            if graph_decode:
                prefix_slots = _paged_slots(rows.block_table, rows.causal_ends, indices, page_size)
                prefix_keys = _read_bank(prefix, prefix_slots, fp8_kv)
                prefix_out, prefix_lse = _decode_bank_graph(query, prefix_keys, latent_dim, scale, rows.start)
                if later_cycle:
                    window_slots = _paged_slots(rows.block_table, rows.causal_ends, rows.window_indices, page_size)
                    window_keys = _read_bank(stored, window_slots, fp8_kv)
                    window_out, window_lse = _decode_bank_graph(query, window_keys, latent_dim, scale, rows.start)
                    prefix_out = _merge_banks(prefix_out, prefix_lse, window_out, window_lse)
                output.append(prefix_out)
                continue
            assert rows.slots is not None
            valid = (indices >= 0) & (indices < rows.causal_ends[start:stop, None])
            if native_decode and not keep_fp32 and not rows.prefill and rows.stop - rows.start == 1:
                live_indices = indices[valid].unsqueeze(0)
                if live_indices.numel():
                    prefix_keys = _gather_bank(prefix, rows.slots, live_indices, fp8_kv)
                    prefix_out, prefix_lse = _decode_bank(query, prefix_keys, latent_dim, scale)
                else:
                    prefix_out = torch.zeros_like(query[..., :latent_dim])
                    prefix_lse = query.new_full((*query.shape[:2], 1), -torch.inf, dtype=torch.float32)
                if later_cycle:
                    window_keys = _gather_bank(stored, rows.slots, rows.window_indices, fp8_kv)
                    window_out, window_lse = _decode_bank(query, window_keys, latent_dim, scale)
                    prefix_out = _merge_banks(prefix_out, prefix_lse, window_out, window_lse)
                output.append(prefix_out)
                continue
            keys = _gather_bank(prefix, rows.slots, indices, fp8_kv, keep_fp32=keep_fp32)
            if later_cycle:
                window = rows.window_indices[start:stop]
                window_keys = _gather_bank(stored, rows.slots, window, fp8_kv, keep_fp32=keep_fp32)
                keys = torch.cat((keys, window_keys), dim=1)
                valid = torch.cat((valid, window >= 0), dim=1)
            scores = torch.bmm(query.float(), keys.float().transpose(1, 2)) * scale
            mask = ~valid[:, None, :]
            prob = scores.masked_fill(mask, -torch.inf).softmax(dim=-1).masked_fill(mask, 0)
            output.append(torch.bmm(prob, keys[..., :latent_dim].float()).to(q.dtype))
    return torch.cat(output)


class _Mla(Attention):
    def __init__(self, cfg: dict, layer_id: int, device: torch.device, size: int) -> None:
        self.shared_mx_prolog = cfg.get("shared_mx_prolog", False)
        self.expanded_prefill = cfg.get("expanded_prefill", False)
        self.fp8_kv = cfg.get("fp8_kv", False)
        self.paged_sfa = cfg.get("paged_sfa", False)
        self.native_decode = cfg.get("native_decode", False)
        self.reference_fp8_decode = cfg.get("reference_fp8_decode", False)
        self.device_graph_lengths = cfg.get("device_graph_lengths", False)
        self.batched_graph_fia = cfg.get("batched_graph_fia", False) or self.device_graph_lengths
        self.index_topk = cfg["index_topk"]
        self.projection_parts = cfg.get("tp_projection_parts", 1)
        self.projection_part = cfg.get("cp_rank", 0)
        self.heads = cfg["num_attention_heads"] // size
        self.nope = cfg["qk_nope_head_dim"]
        self.rope = cfg["qk_rope_head_dim"]
        self.latent = cfg["kv_lora_rank"]
        self.q_rank = cfg["q_lora_rank"]
        self.v_dim = cfg["v_head_dim"]
        super().__init__(
            num_heads=self.heads,
            num_kv_heads=1,
            head_dim=self.nope + self.rope,
            scale=(self.nope + self.rope) ** -0.5,
            sliding_window=0,
            layer_id=layer_id,
        )
        self.device = device
        self.q_a = _MxLinear(device)
        self.q_b = _MxLinear(device)
        self.kv_a = _MxLinear(device)
        self.out = _MxLinear(device, scale_alg=int(cfg.get("o_proj_ceil", False)))
        self.q_norm = nn.RMSNorm(self.q_rank, eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.kv_norm = nn.RMSNorm(self.latent, eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.indexer = _Indexer(cfg, device, self.rope) if cfg["indexer_types"][layer_id] == "full" else None
        self.register_buffer("w_uk", None)
        self.register_buffer("w_uv", None)

    def load(self, ckpt: _Checkpoint, name: str, rank: int, size: int) -> None:
        self.q_a.load(ckpt, name + "q_a_proj", rank, size)
        self.q_b.load(ckpt, name + "q_b_proj", rank, size, 0)
        self.kv_a.load(ckpt, name + "kv_a_proj_with_mqa", rank, size)
        self.out.load(ckpt, name + "o_proj", rank, size, 1)
        self.q_norm.weight.copy_(ckpt.get(name + "q_a_layernorm.weight"))
        self.kv_norm.weight.copy_(ckpt.get(name + "kv_a_layernorm.weight"))
        # Absorb the KV expansion into query and output projections. This one
        # projection is represented in BF16 so both cycles share a latent cache.
        weight, scale = ckpt.mx(name + "kv_b_proj")
        weight = weight.chunk(size, dim=0)[rank]
        scale = scale.chunk(size, dim=0)[rank]
        values = weight.float().reshape(weight.shape[0], -1, 32)
        values = values * torch.exp2(scale.float().unsqueeze(-1) - 127)
        values = values.reshape(self.heads, self.nope + self.v_dim, self.latent)
        key, value = values.to(torch.bfloat16).to(self.device).split((self.nope, self.v_dim), dim=1)
        self.w_uk = key.contiguous()
        self.w_uv = value.transpose(1, 2).contiguous()
        if self.indexer is not None:
            self.indexer.load(ckpt, name + "indexer.")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slots: torch.Tensor,
        cache: LayerCache,
        source: LayerCache | None,
        requests: list[_RequestRows],
        topk: list[torch.Tensor] | None,
        pcp: CpContext | None = None,
        sharded_kv: _ShardedKvBatch | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.shared_mx_prolog and in_acl_graph():
            codes, scales = dynamic_mx_quant(x.contiguous())
            q_c = self.q_norm(self.q_a.forward_quantized(codes, scales))
            kv = self.kv_a.forward_quantized(codes, scales)
        else:
            q_c = self.q_norm(_attention_linear(self.q_a, x))
            kv = _attention_linear(self.kv_a, x)
        q = _attention_linear(self.q_b, q_c).view(-1, self.heads, self.nope + self.rope)
        q_nope, q_rope = q.split((self.nope, self.rope), dim=-1)
        q_rope = _rope(q_rope, cos, sin)
        k_c, k_rope = kv.split((self.latent, self.rope), dim=-1)
        if cache.key is None or cache.value is None:
            raise ValueError("GLM Loop requires separate MLA latent and rotary caches")
        latent = self.kv_norm(k_c)
        if self.fp8_kv:
            latent = _pack_fp8_kv(latent)
            if self.paged_sfa:
                # Store the exact BF16 values consumed by FIA in the same
                # allocation. The FP8 quantizer and its continuous scales
                # still determine every cached latent.
                latent = _unpack_fp8_kv(latent)
        rotary = _rope(k_rope[:, None], cos, sin).squeeze(1)
        if pcp is not None:
            # Both Loop cycles write their own KV bank. Exchange only the
            # current chunk, then keep the complete cache for later chunks/decode.
            latent, rotary = cp_merge_rows(torch.cat((latent, rotary), dim=-1), pcp).split(
                (self.latent, self.rope), dim=-1
            )
        current_kv = (latent, rotary)
        if sharded_kv is not None:
            # Non-owner and padding rows do not write into another owner's page.
            write_slots = sharded_kv.write_slots
            latent = latent.index_select(0, sharded_kv.write_rows)
            rotary = rotary.index_select(0, sharded_kv.write_rows)
        else:
            write_slots = slots
        cache.key.view(-1, self.latent).index_copy_(0, write_slots, latent)
        packed_kv = self.fp8_kv and not self.paged_sfa
        cache.value.view(-1, self.rope).index_copy_(0, write_slots, rotary)
        if source is None and self.indexer is not None:
            if cache.index is None:
                raise ValueError("GLM Loop full indexer requires an index cache")
            topk = self.indexer(x, q_c, cos, sin, cache.index, slots, requests, pcp, sharded_kv)
        if topk is None:
            raise ValueError("GLM Loop attention requires indices from its full indexer")

        stored = (
            (cache.key.view(-1, self.latent), cache.value.view(-1, self.rope))
            if sharded_kv is None
            else sharded_kv.materialize(cache, current_kv)
        )
        if (
            self.expanded_prefill
            and source is None
            and all(
                rows.prefill
                and rows.slots is not None
                and rows.slots.numel() <= min(_SHORT_PREFILL_MAX, self.index_topk)
                for rows in requests
            )
        ):
            expanded_q = torch.cat((q_nope, q_rope), dim=-1)
            expanded = []
            for rows in requests:
                assert rows.slots is not None
                positions = torch.arange(rows.slots.numel(), device=x.device)
                keys = _gather_bank(stored, rows.slots, positions[None, :], packed_kv)
                expanded.append(
                    _attend_expanded(
                        expanded_q[rows.start : rows.stop],
                        keys,
                        positions < rows.causal_ends[:, None],
                        self.w_uk,
                        self.w_uv,
                        self.scale,
                    )
                )
            return self._project_rows(torch.cat(expanded), pcp), topk

        q_latent = torch.bmm(q_nope.transpose(0, 1).contiguous(), self.w_uk).transpose(0, 1)
        q = torch.cat((q_latent, q_rope), dim=-1)
        prefix = stored
        if source is not None:
            if source.key is None or source.value is None:
                raise ValueError("GLM Loop cycle-zero KV cache is missing")
            prefix = (
                (source.key.view(-1, self.latent), source.value.view(-1, self.rope))
                if sharded_kv is None
                else sharded_kv.materialize(source, sharded_kv.current_kv.get(id(source)))
            )
        if sharded_kv is not None and sharded_kv.local_slots is not None:
            sharded_kv.current_kv[id(cache)] = current_kv
        attended = _attend(
            q,
            stored,
            prefix,
            requests,
            topk,
            source is not None,
            self.latent,
            self.scale,
            packed_kv,
            self.native_decode,
            reference_fp8_decode=self.reference_fp8_decode,
            batched_graph_fia=self.batched_graph_fia,
            paged_sfa=self.paged_sfa,
            device_graph_lengths=self.device_graph_lengths,
            page_size=cache.key.shape[1],
            graph_block_table=sharded_kv.compact_table if in_acl_graph() and sharded_kv is not None else None,
        )
        v = torch.bmm(attended.transpose(0, 1).contiguous(), self.w_uv).transpose(0, 1)
        return self._project_rows(v, pcp), topk

    def _project_rows(self, v: torch.Tensor, pcp: CpContext | None) -> torch.Tensor:
        v = v.reshape(-1, self.heads * self.v_dim)
        projected = (
            _attention_linear(self.out, v).unsqueeze(0)
            if self.projection_parts == 1
            else self.out.forward_partials(v, self.projection_parts)
        )
        if pcp is None and self.projection_parts > 1:
            return projected[self.projection_part]
        if pcp is not None and pcp.query_index.numel() != pcp.total_local:
            projected = projected.new_zeros((projected.shape[0], pcp.total_local, projected.shape[-1])).index_copy_(
                1, pcp.query_index, projected
            )
        return projected.flatten(0, 1)


def _tp_sum_in_rank_order(partial: torch.Tensor, size: int) -> torch.Tensor:
    gathered = distributed.tp_all_gather(partial.float().contiguous(), dim=0, world_size=size)
    ranks = gathered.reshape(size, *partial.shape).unbind(dim=0)
    result = ranks[0]
    for rank_partial in ranks[1:]:
        result = result + rank_partial
    return result


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: dict, layer_id: int, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.rank = rank
        self.size = size
        self.prefill_cp = cfg.get("prefill_cp", False)
        self.shared_ep_across_tp_groups = self.prefill_cp or cfg.get("reference_tp8", False)
        self.local_tp_group = cfg.get("local_tp_group", "tp")
        self.local_tp_size = cfg.get("local_tp_size", size)
        self.owns_primary_ep_rows = self.shared_ep_across_tp_groups and cfg["ep_rank"] < self.local_tp_size
        self.projection_parts = cfg.get("tp_projection_parts", 1)
        self.fused_residual_norm = cfg.get("fused_residual_norm", False)
        self.ordered_ffn_reduce = cfg.get("ordered_ffn_reduce", False)
        self.attn = _Mla(cfg, layer_id, device, self.local_tp_size)
        norm_args = dict(eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        self.input_norm = nn.RMSNorm(cfg["hidden_size"], **norm_args)
        self.post_norm = nn.RMSNorm(cfg["hidden_size"], **norm_args)
        self.mlp = _MoE(cfg, device, rank, size) if cfg["mlp_layer_types"][layer_id] == "sparse" else _DenseMLP(device)
        if isinstance(self.mlp, _DenseMLP):
            self.mlp.fused_swiglu = cfg.get("fused_swiglu", False)
            self.mlp.projection_parts = self.projection_parts
            self.mlp.return_partials = self.projection_parts > 1
        self.first_projection_rank = rank * self.projection_parts
        self.projection_part = cfg.get("cp_rank", 0)

    def load(self, ckpt: _Checkpoint, name: str) -> None:
        self.input_norm.weight.copy_(ckpt.get(name + "input_layernorm.weight"))
        self.post_norm.weight.copy_(ckpt.get(name + "post_attention_layernorm.weight"))
        attention_size = self.local_tp_size
        attention_rank = self.rank % attention_size
        self.attn.load(ckpt, name + "self_attn.", attention_rank, attention_size)
        if isinstance(self.mlp, _DenseMLP):
            self.mlp.load(ckpt, name + "mlp.", attention_rank, attention_size)
        else:
            self.mlp.load(ckpt, name + "mlp.", self.rank, self.size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        slots: torch.Tensor,
        cache: LayerCache,
        source: LayerCache | None,
        requests: list[_RequestRows],
        topk: list[torch.Tensor] | None,
        pcp: CpContext | None = None,
        sharded_kv: _ShardedKvBatch | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attn, topk = self.attn(self.input_norm(x), cos, sin, slots, cache, source, requests, topk, pcp, sharded_kv)
        projection_parts = getattr(self, "projection_parts", 1)
        paired = pcp is None and projection_parts > 1
        expected_rows = x.shape[0] if pcp is None else x.shape[0] * projection_parts
        if attn.shape[0] != expected_rows:
            raise ValueError(
                f"GLM Loop attention returned {attn.shape[0]} rows, expected {expected_rows} "
                f"(slots={slots.numel()}, prefill={requests[0].prefill if requests else None}, "
                f"spans={[(rows.start, rows.stop) for rows in requests]})"
            )
        if getattr(self, "fused_residual_norm", False) and self.size > 1:
            from xllm.python.kernels_npu.triton.rms_norm import tp_add_rms_norm

            if paired:
                partials = _gather_paired_tp(attn, 0, self.local_tp_size)
            elif self.shared_ep_across_tp_groups:
                partials = distributed.all_gather(
                    attn, dim=0, world_size=self.local_tp_size, group_name=self.local_tp_group
                )
            else:
                partials = distributed.tp_all_gather(attn, dim=0, world_size=self.size)
            normalized, x = tp_add_rms_norm(partials, x, self.post_norm.weight, self.post_norm.eps)
        else:
            projection_parts = getattr(self, "projection_parts", 1)
            if projection_parts > 1 and not paired:
                attn = attn.reshape(projection_parts, *x.shape).float().sum(dim=0)
            if paired:
                partials = _gather_paired_tp(attn, 0, self.local_tp_size).reshape(-1, *x.shape)
                attn = partials.float().sum(dim=0).to(x.dtype)
            elif self.shared_ep_across_tp_groups:
                distributed.all_reduce_(attn, self.local_tp_group)
            elif self.size > 1:
                distributed.tp_all_reduce(attn)
            x = x + (attn.to(x.dtype) if projection_parts > 1 else attn)
            normalized = self.post_norm(x)
        replicated_moe = pcp is not None and isinstance(self.mlp, _MoE)
        # Keep expert token ownership and reduction identical to decode.
        # Dense MLPs use the same local token shard as attention.
        if replicated_moe:
            normalized = cp_merge_rows(normalized, pcp)
        if paired:
            lane = self.first_projection_rank + self.projection_part
            if isinstance(self.mlp, _DenseMLP):
                ffn = self.mlp(normalized, self.projection_part)
            else:
                ffn = self.mlp.forward_paired(normalized, lane, self.projection_part)
            partials = _gather_paired_tp(ffn, 0, self.local_tp_size).reshape(-1, *x.shape)
            return x + _sum_from_local_rank(partials, lane).to(x.dtype), topk
        ffn = self.mlp(normalized)
        if self.shared_ep_across_tp_groups and isinstance(self.mlp, _DenseMLP):
            if self.projection_parts == 1:
                distributed.all_reduce_(ffn, self.local_tp_group)
            else:
                # Match the rank-local BF16 reduce order of the eight-part mesh.
                partials = distributed.all_gather(
                    ffn, dim=0, world_size=self.local_tp_size, group_name=self.local_tp_group
                ).reshape(-1, *x.shape)
                ffn = _sum_from_local_rank(partials, self.first_projection_rank)
        elif self.shared_ep_across_tp_groups:
            if self.owns_primary_ep_rows:
                distributed.all_reduce_(ffn, self.local_tp_group)
            # Preserve each rank's FP32 reduction result through BF16 residual addition.
            if self.prefill_cp:
                # The second CP shard needs the matching TP lane's result.
                # Use the same CP collective as the KV exchange.
                ffn = distributed.all_gather(ffn, 0, 2, "cp")[: ffn.shape[0]]
            else:
                distributed.broadcast_(ffn, 0, "glm_loop_peer_tp")
        elif self.size > 1:
            if self.ordered_ffn_reduce:
                ffn = _tp_sum_in_rank_order(ffn, self.size)
            else:
                distributed.tp_all_reduce(ffn)
        if replicated_moe:
            ffn = cp_shard_rows(ffn, pcp)
        return x + ffn.to(x.dtype), topk


def _mrope_axes(sections: list[int], rotary_dim: int) -> list[int]:
    if len(sections) != 3 or any(width <= 0 for width in sections) or sum(sections) * 2 != rotary_dim:
        raise ValueError("GLM Loop mRoPE requires three positive sections covering the rotary dimensions")
    remaining = sections.copy()
    axes = []
    for pair in range(sum(sections)):
        axis = pair % 3
        while remaining[axis] == 0:
            axis = (axis + 1) % 3
        axes.append(axis)
        remaining[axis] -= 1
    return axes


class _GlmLoopModel(nn.Module):
    restores_aux_hidden_under_cp = True
    acl_graph_requires_host_kv_lengths = True
    acl_graph_replica_local = True

    def __init__(self, cfg: dict, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.replica_local_dp = cfg["replica_local_dp"]
        self.cross_dp_ep = cfg.get("cross_dp_ep", False)
        self.acl_graph_replica_local = not self.cross_dp_ep
        self.index_topk = cfg["index_topk"]
        self.graph_native_topk = cfg.get("native_topk", False) and not cfg.get("ordered_topk", False)
        self.layout = _Layout(
            *(cfg["loop_" + key] for key in ("prelude_layers", "layers", "cycles", "coda_layers", "swa_window"))
        )
        hidden = cfg["hidden_size"]
        self.embed_tokens = HiddenParallelEmbedding(
            cfg["vocab_size"], hidden // size, size, dtype=torch.bfloat16, device=device
        )
        self.layers = nn.ModuleList(_DecoderLayer(cfg, i, device, rank, size) for i in range(cfg["num_hidden_layers"]))
        self.kv_split_size = cfg["kv_split_size"]
        self.acl_graph_sharded_kv = self.kv_split_size > 1
        self.cp_rank = cfg["cp_rank"]
        self.gates = nn.ModuleList(
            nn.Linear(hidden, 1, device=device, dtype=torch.bfloat16) for _ in range(self.layout.cycles)
        )
        self.norm = nn.RMSNorm(hidden, eps=cfg["rms_norm_eps"], device=device, dtype=torch.bfloat16)
        rope = cfg["qk_rope_head_dim"]
        theta = cfg["rope_parameters"]["rope_theta"]
        self.register_buffer(
            "inv_freq", theta ** (-torch.arange(0, rope, 2, device=device, dtype=torch.float32) / rope)
        )
        sections = cfg["rope_parameters"].get("mrope_section")
        axes = torch.tensor(_mrope_axes(sections, rope), device=device) if sections is not None else None
        self.register_buffer("mrope_axes", axes, persistent=False)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        metadata = inputs.metadata
        lengths = metadata.kv_seq_lens_host_values
        return (
            not (
                (metadata.is_dummy and not getattr(self, "cross_dp_ep", False))
                or metadata.is_mixed
                or metadata.is_prefill
                or metadata.is_chunked_prefill
            )
            and lengths is not None
            and len(lengths) == inputs.input_ids.numel()
            and all(length > 0 for length in lengths)
            and (self.graph_native_topk or all(length <= self.index_topk for length in lengths))
        )

    def _rotary_positions(self, positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim == 1:
            return positions.reshape(-1, 1)
        if positions.ndim != 2 or positions.shape[0] != 3 or self.mrope_axes is None:
            raise ValueError("GLM Loop expects 1D text positions or [3, tokens] mRoPE positions")
        return positions.index_select(0, self.mrope_axes).transpose(0, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        context = get_forward_context()
        if (
            (self.replica_local_dp or getattr(self, "cross_dp_ep", False))
            and context.metadata.is_dummy
            and not (getattr(self, "cross_dp_ep", False) and getattr(context.metadata, "dsa_graph_mode", False))
        ):
            if getattr(self, "cross_dp_ep", False):
                hidden = self.norm.weight.new_empty((0, self.norm.weight.numel()))
                layout = self.layout
                order = (
                    list(range(layout.prelude))
                    + list(range(layout.prelude, layout.loop_end)) * layout.cycles
                    + list(range(layout.loop_end, len(self.layers)))
                )
                for physical in order:
                    mlp = self.layers[physical].mlp
                    if isinstance(mlp, _MoE):
                        mlp._forward_ep(hidden, None)
            return self.norm.weight.new_zeros((input_ids.numel(), self.norm.weight.numel()))
        caches = context.layer_caches
        layout = self.layout
        if len(caches) != len(self.layers) + layout.extra_slots:
            raise ValueError("GLM Loop requires one KV bank per effective layer")
        if caches[0].key is None:
            raise ValueError("GLM Loop requires a paged MLA cache")
        x = self.embed_tokens(input_ids.flatten()) if inputs_embeds is None else inputs_embeds
        pcp = context.cp_context
        if pcp is not None and (context.metadata.is_spec_verify or x.shape[0] < 256):
            # Short batches avoid per-layer cross-host collectives.
            pcp = None
        if pcp is not None:
            x = cp_shard_rows(x, pcp)
            positions = cp_shard_positions(positions, pcp)
            if not getattr(self, "_logged_pcp", False):
                logger.info(
                    "GLM Loop PCP sharded prefill: global_rows=%d, local_rows=%d",
                    pcp.restore_index.numel(),
                    pcp.total_local,
                )
                self._logged_pcp = True
        angles = self._rotary_positions(positions).float() * self.inv_freq
        cos, sin = angles.cos().to(x.dtype).unsqueeze(1), angles.sin().to(x.dtype).unsqueeze(1)
        page_size = caches[0].key.shape[1]
        sharded_kv = (
            _ShardedKvBatch.build(
                context.metadata,
                KVShardLayout(page_size, self.kv_split_size, self.cp_rank),
                preserve_local_kv=pcp is None and self.layers[0].projection_parts > 1,
            )
            if self.kv_split_size > 1
            else None
        )
        requests, slots = _decode_requests(context.metadata, page_size, layout.window, x.device, sharded_kv=sharded_kv)
        if pcp is not None:
            requests = _pcp_request_rows(requests, pcp)

        def run(
            value: torch.Tensor,
            physical: int,
            slot: int,
            source: LayerCache | None,
            indices: list[torch.Tensor] | None,
        ) -> tuple[torch.Tensor, list[torch.Tensor]]:
            wait_for_layer_load(slot)
            result = self.layers[physical](
                value, cos, sin, slots, caches[slot], source, requests, indices, pcp, sharded_kv
            )
            if sharded_kv is not None and not (layout.prelude <= slot < layout.loop_end):
                sharded_kv.current_kv.pop(id(caches[slot]), None)
            # Both execution cycles write independent KV banks. The push
            # worker waits on the logical bank, including every loop repeat.
            record_layer_event(slot)
            return result

        topk = None
        for physical in range(layout.prelude):
            x, topk = run(x, physical, physical, None, topk)
        cycle_zero_topk = []
        for cycle, gate in enumerate(self.gates):
            cycle_input = x
            beta = gate(F.rms_norm(cycle_input, (x.shape[-1],))).sigmoid()
            for offset, physical in enumerate(range(layout.prelude, layout.loop_end)):
                if cycle == 0:
                    x, topk = run(x, physical, physical, None, topk)
                    cycle_zero_topk.append(topk)
                else:
                    slot = physical + cycle * layout.loop
                    x, _ = run(x, physical, slot, caches[physical], cycle_zero_topk[offset])
            x = cycle_input + beta * (x - cycle_input)
        for physical in range(layout.loop_end, len(self.layers)):
            x, topk = run(x, physical, physical + layout.extra_slots, None, topk)
        hidden = self.norm(x)
        return cp_merge_rows(hidden, pcp) if pcp is not None else hidden


def _loop_config(config: dict) -> tuple[dict, torch.device, int, int]:
    torch.use_deterministic_algorithms(True)
    logger.info("GLM Loop enabled deterministic Torch algorithms")
    size = int(config["tp_size"])
    rank = int(config["tp_rank"])
    device = torch.device(config["device"])
    root = json.loads((Path(config["model_path"]) / "config.json").read_text())
    cfg = dict(root["text_config"])
    cfg["ep_size"] = int(config.get("ep_size", 1))
    cfg["ep_rank"] = int(config.get("ep_rank", 0))
    dp_size = int(config.get("dp_size", 1))
    cp_size = int(config.get("cp_size", 1))
    cfg["prefill_cp"] = cp_size == 2
    cfg["kv_split_size"] = int(config.get("dcp_size", 1))
    cfg["cp_rank"] = int(config.get("cp_rank", 0))
    if cfg["kv_split_size"] > 1 and (not cfg["prefill_cp"] or cfg["kv_split_size"] != cp_size):
        raise ValueError("GLM Loop KV sharding requires the KV split to match PCP2")
    cfg["reference_tp8"] = device.type == "npu" and dp_size == cp_size == 1 and size == cfg["ep_size"] == 16
    cfg["local_tp_size"] = size // 2 if cfg["reference_tp8"] else size
    # Keep the BF16 rounding granularity of the validated eight-way TP path.
    # With TP4 each lane accumulates two of those projection shards locally.
    if cfg["prefill_cp"] and size == 4:
        cfg["tp_projection_parts"] = 2
    if cfg["prefill_cp"]:
        if (
            device.type != "npu"
            or dp_size != 1
            or size < 2
            or cfg["ep_size"] != size * cp_size
            or cfg["ep_rank"] != rank + size * cfg["cp_rank"]
        ):
            raise ValueError("GLM Loop PCP requires one EP group spanning both TP groups")
        comm_name, ep_rank, ep_size = distributed.moe_ep_hccl_info(device)
        if (ep_rank, ep_size) != (cfg["ep_rank"], cfg["ep_size"]):
            raise ValueError("GLM Loop PCP requires matching Python EP rank ownership")
        cfg["local_ep_comm_name"] = comm_name
    elif cfg["reference_tp8"]:
        if (
            size != 16
            or cfg["ep_size"] != size
            or cfg["ep_rank"] != rank
            or int(config.get("dp_size", 1)) != 1
            or cp_size != 1
            or device.type != "npu"
        ):
            raise ValueError("GLM Loop local TP8 requires NPU TP16/EP16 with DP1 and CP1")
        cfg["local_tp_group"] = "glm_loop_local_tp"
        # Each consecutive group of eight ranks must reside on one host.
        distributed.init_group(
            "glm_loop_local_tp",
            str(config["python_rendezvous_host"]),
            int(config["python_rendezvous_port"]),
            [list(range(8)), list(range(8, 16))],
            rank % 8,
            str(device),
            rank,
            size,
        )
        distributed.init_group(
            "glm_loop_peer_tp",
            str(config["python_rendezvous_host"]),
            int(config["python_rendezvous_port"]),
            [[peer, peer + 8] for peer in range(8)],
            rank // 8,
            str(device),
            rank,
            size,
        )
    cfg["cross_dp_ep"] = dp_size > 1 and cfg["ep_size"] == dp_size * size
    if cfg["ep_size"] not in (1, size, dp_size * size * cp_size):
        raise ValueError("GLM Loop EP must cover one TP replica or all DP replicas")
    if cfg["n_routed_experts"] % cfg["ep_size"]:
        raise ValueError("GLM Loop experts must divide evenly across EP ranks")
    if current_platform.get_ascend_soc_generation() != "a5":
        raise ValueError("GLM Loop requires Ascend A5")
    # Keep MLA latent
    # cache values in BF16 for OPD precision on both eager and ACL Graph.
    quant = root.get("quantization_config")
    if not quant or quant.get("quant_method") != "mxfp8":
        raise ValueError("GLM Loop requires MXFP8 weights")
    cfg.update(
        fused_swiglu=quant is not None,
        fused_expert_gmm1=False,
        fused_residual_norm=True,
        ordered_ffn_reduce=False,
        expanded_prefill=False,
        o_proj_ceil=True,
        fp8_kv=False,
        reference_fp8_decode=False,
        native_topk=True,
        ordered_topk=False,
        native_decode=True,
        batched_graph_fia=False,
        shared_expert_overlap=True,
        draft_graph=bool(config.get("enable_graph", False)),
        shared_mx_prolog=quant is not None,
        owner_routing=True,
        paged_sfa=True,
        first_draft_prelaunch=(
            dp_size == 1
            and bool(config.get("enable_graph", False))
            and bool(config.get("enable_schedule_overlap", False))
        ),
    )
    if cfg["paged_sfa"]:
        if cfg["fp8_kv"] and cfg["reference_fp8_decode"]:
            raise ValueError("GLM Loop FP32 reference decode requires the packed FP8 KV cache")
        if not hasattr(torch.ops.xllm_ops, "sparse_flash_attention_lse"):
            raise RuntimeError("Paged GLM Loop SFA requires the xLLM LSE-capable SFA operator")
    if cfg["fp8_kv"] and cfg["kv_lora_rank"] % _KV_SCALE_GROUP:
        raise ValueError("GLM Loop FP8 KV requires complete 128-value latent groups")
    if (quant["quant_method"], quant["fmt"], quant["scale_fmt"], quant["weight_block_size"]) != (
        "mxfp8",
        "e4m3",
        "ue8m0",
        [1, 32],
    ):
        raise ValueError("GLM Loop requires [1,32] E4M3/UE8M0 MXFP8 weights")
    if config.get("is_multimodal") and any(
        config.get(key) for key in ("enable_graph", "enable_disagg_pd", "num_speculative_tokens")
    ):
        raise ValueError("GLM Loop multimodal requires eager execution without PD or speculation")
    if config.get("enable_graph"):
        if cfg["ep_size"] <= 1:
            raise ValueError("GLM Loop ACL Graph requires expert parallel dispatch")
        if not cfg["native_decode"] or (cfg["fp8_kv"] and cfg["reference_fp8_decode"]):
            raise ValueError("GLM Loop ACL Graph requires native FIA decode")
    if cp_size not in (1, 2) or config.get("layerwise_split_size", 1) != 1:
        raise ValueError("GLM Loop requires CP1 or CP2 and a single layerwise split")
    cfg["replica_local_dp"] = dp_size > 1 and not cfg["cross_dp_ep"]
    if dp_size > 1:
        if config.get("enable_disagg_pd"):
            raise ValueError("GLM Loop replica-local DP currently requires aggregated serving")
        if config.get("enable_eplb"):
            raise ValueError("GLM Loop replica-local DP does not support EPLB")
        if cfg["ep_size"] > 1 and not cfg["cross_dp_ep"]:
            # The runtime's MoE EP group can span DP replicas. Keep token
            # ownership and expert weight sharding in the local TP rank order.
            name, ep_rank, ep_size = distributed.tp_hccl_info(device)
            if (ep_rank, ep_size) != (rank, size):
                raise ValueError("GLM Loop local EP communicator does not match the TP layout")
            cfg["local_ep_comm_name"] = name
            cfg["ep_rank"] = ep_rank
    if any(
        cfg[key] % size
        for key in (
            "hidden_size",
            "vocab_size",
            "num_attention_heads",
            "n_routed_experts",
        )
    ) or any(cfg[key] % (64 * size) for key in ("intermediate_size", "moe_intermediate_size")):
        raise ValueError("GLM Loop weights are incompatible with the requested tensor parallel size")
    if cfg["n_group"] != 1 or cfg["topk_group"] != 1 or not cfg["norm_topk_prob"]:
        raise ValueError("GLM Loop requires single-group normalized sigmoid routing")
    if (
        not cfg["rope_interleave"]
        or not cfg["indexer_rope_interleave"]
        or cfg["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("GLM Loop requires interleaved default RoPE")
    return cfg, device, rank, size


class _LocalColumnParallelLinear(ColumnParallelLinear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = F.linear(x, self.weight, self.bias)
        return distributed.all_gather(output, dim=-1, world_size=self.tp_size, group_name="glm_loop_local_tp")


class _PairedColumnParallelLinear(ColumnParallelLinear):
    projection_part: int

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.chunk(2, dim=0)[self.projection_part]
        return _gather_paired_tp(F.linear(x, weight), -1, self.tp_size)


class GlmLoopForCausalLM(PyModelBase):
    def __init__(self, config: dict) -> None:
        super().__init__()
        cfg, self.device, self.rank, self.size = _loop_config(config)
        self.model = _GlmLoopModel(cfg, self.device, self.rank, self.size)
        self.local_head = cfg.get("reference_tp8", False) and not cfg["prefill_cp"]
        head_size = self.size // 2 if self.local_head else self.size
        if cfg.get("tp_projection_parts", 1) > 1:
            head_type = _PairedColumnParallelLinear
        else:
            head_type = _LocalColumnParallelLinear if self.local_head else ColumnParallelLinear
        self.lm_head = head_type(
            cfg["hidden_size"],
            cfg["vocab_size"] // head_size,
            head_size,
            gather_output=True,
            dtype=torch.bfloat16,
            device=self.device,
        )

        if isinstance(self.lm_head, _PairedColumnParallelLinear):
            self.lm_head.projection_part = cfg["cp_rank"]

    @torch.no_grad()
    def load_weights(self, state_dicts: list[_NamedStateDict]) -> None:
        ckpt = _Checkpoint(state_dicts)
        prefix = "model.language_model."
        self.model.embed_tokens.weight.copy_(ckpt.get(prefix + "embed_tokens.weight").chunk(self.size, 1)[self.rank])
        head_size = self.size // 2 if self.local_head else self.size
        self.lm_head.weight.copy_(ckpt.get("lm_head.weight").chunk(head_size, 0)[self.rank % head_size])
        self.model.norm.weight.copy_(ckpt.get(prefix + "norm.weight"))
        for cycle, gate in enumerate(self.model.gates):
            gate.weight.copy_(ckpt.get(f"loop_region_gate_1_{cycle}.weight"))
            gate.bias.copy_(ckpt.get(f"loop_region_gate_1_{cycle}.bias"))
        for layer_id, layer in enumerate(self.model.layers):
            layer.load(ckpt, f"{prefix}layers.{layer_id}.")
            if self.rank == 0 and (layer_id + 1) % 8 == 0:
                logger.info(f"GLM Loop loaded {layer_id + 1}/{len(self.model.layers)} physical layers")


class _GlmLoopMtpModel(nn.Module):
    # The draft reads and produces rows in global order, including during PCP prefill.
    restores_aux_hidden_under_cp = True
    acl_graph_requires_host_kv_lengths = True
    acl_graph_replica_local = True

    def __init__(self, cfg: dict, device: torch.device, rank: int, size: int) -> None:
        super().__init__()
        self.embed_tokens: nn.Module | None = None
        hidden = cfg["hidden_size"]
        norm = dict(eps=cfg["rms_norm_eps"], dtype=torch.bfloat16, device=device)
        self.enorm = nn.RMSNorm(hidden, **norm)
        self.hnorm = nn.RMSNorm(hidden, **norm)
        self.norm = nn.RMSNorm(hidden, **norm)
        local_head = cfg.get("reference_tp8", False) and not cfg["prefill_cp"]
        self.projection_size = size // 2 if local_head else size
        self.projection_rank = rank % self.projection_size
        if cfg.get("tp_projection_parts", 1) > 1:
            projection_type = _PairedColumnParallelLinear
        else:
            projection_type = _LocalColumnParallelLinear if local_head else ColumnParallelLinear
        self.eh_proj = projection_type(
            2 * hidden,
            hidden // self.projection_size,
            self.projection_size,
            gather_output=True,
            dtype=torch.bfloat16,
            device=device,
        )
        if isinstance(self.eh_proj, _PairedColumnParallelLinear):
            self.eh_proj.projection_part = cfg["cp_rank"]
        self.replica_local_dp = cfg["replica_local_dp"]
        self.cross_dp_ep = cfg.get("cross_dp_ep", False)
        self.acl_graph_replica_local = not self.cross_dp_ep
        self.draft_graph = cfg["draft_graph"]
        self.first_draft_prelaunch = cfg["first_draft_prelaunch"]
        self.graph_native_topk = cfg["native_topk"] and not cfg["ordered_topk"]
        self.index_topk = cfg["index_topk"]
        self.kv_split_size = cfg["kv_split_size"]
        self.acl_graph_sharded_kv = self.kv_split_size > 1
        self.cp_rank = cfg["cp_rank"]
        self.supports_mtp_topk_reuse = True
        if self.supports_mtp_topk_reuse and cfg["ordered_topk"]:
            raise ValueError("GLM Loop MTP Top-K reuse requires the sequential short-context shortcut")
        draft_cfg = cfg | {
            "mlp_layer_types": ["sparse"],
            "indexer_types": ["full"],
            "reuse_mtp_topk": self.supports_mtp_topk_reuse,
            "device_graph_lengths": self.first_draft_prelaunch,
        }
        self.layer = _DecoderLayer(draft_cfg, 0, device, rank, size)
        rope = cfg["qk_rope_head_dim"]
        theta = cfg["rope_parameters"]["rope_theta"]
        self.register_buffer(
            "inv_freq", theta ** (-torch.arange(0, rope, 2, device=device, dtype=torch.float32) / rope)
        )

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        if not self.draft_graph:
            return False
        metadata = inputs.metadata
        lengths = metadata.kv_seq_lens_host_values
        return (
            not (
                (metadata.is_dummy and not getattr(self, "cross_dp_ep", False))
                or metadata.is_mixed
                or metadata.is_prefill
                or metadata.is_chunked_prefill
            )
            and lengths is not None
            and len(lengths) == inputs.input_ids.numel()
            and all(length > 0 for length in lengths)
            and (self.graph_native_topk or all(length <= self.index_topk for length in lengths))
        )

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor | ModelOutput:
        context = get_forward_context()
        if (
            (self.replica_local_dp or getattr(self, "cross_dp_ep", False))
            and context.metadata.is_dummy
            and not (getattr(self, "cross_dp_ep", False) and getattr(context.metadata, "dsa_graph_mode", False))
        ):
            if getattr(self, "cross_dp_ep", False):
                empty = self.norm.weight.new_empty((0, self.norm.weight.numel()))
                self.layer.mlp._forward_ep(empty, None)
            hidden = self.norm.weight.new_zeros((input_ids.numel(), self.norm.weight.numel()))
            if self.supports_mtp_topk_reuse:
                indices = torch.arange(self.index_topk, device=input_ids.device)
                return ModelOutput(hidden_states=hidden, mtp_topk_indices=indices.expand(input_ids.numel(), -1))
            return hidden
        if self.embed_tokens is None:
            raise RuntimeError("GLM Loop MTP requires the target token embedding")
        if input_embedding is None:
            raise RuntimeError("GLM Loop MTP requires the carried hidden states")
        positions = positions.flatten()
        token_hidden = self.embed_tokens(input_ids.flatten()).masked_fill(positions[:, None] == 0, 0)
        x = self.eh_proj(torch.cat((self.enorm(token_hidden), self.hnorm(input_embedding)), dim=-1))
        angles = positions[:, None].float() * self.inv_freq
        cos = angles.cos().to(x.dtype).unsqueeze(1)
        sin = angles.sin().to(x.dtype).unsqueeze(1)
        (cache,) = context.layer_caches
        if cache.key is None:
            raise ValueError("GLM Loop MTP requires a paged MLA cache")
        metadata = context.metadata
        page_size = cache.key.shape[1]
        sharded_kv = (
            _ShardedKvBatch.build(
                metadata,
                KVShardLayout(page_size, self.kv_split_size, self.cp_rank),
                preserve_local_kv=self.layer.projection_parts > 1,
            )
            if self.kv_split_size > 1
            else None
        )
        requests, slots = _decode_requests(
            metadata,
            page_size,
            1,
            x.device,
            device_lengths=self.first_draft_prelaunch
            and not (metadata.is_dummy or metadata.is_prefill or metadata.is_chunked_prefill or metadata.is_mixed),
            sharded_kv=sharded_kv,
        )
        wait_for_layer_load(0)
        x, topk = self.layer(x, cos, sin, slots, cache, None, requests, None, sharded_kv=sharded_kv)
        record_layer_event(0)
        hidden = self.norm(x)
        if self.supports_mtp_topk_reuse:
            # Short rows attend every causal key. Extend their sequential
            # indices so the same seed remains usable across the Top-K boundary.
            seeds = [self._complete_topk_seed(indices) for indices in topk]
            return ModelOutput(hidden_states=hidden, mtp_topk_indices=torch.cat(seeds))
        return hidden

    def _complete_topk_seed(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.shape[1] == self.index_topk:
            return indices
        suffix = torch.arange(indices.shape[1], self.index_topk, device=indices.device)
        return torch.cat((indices, suffix.expand(indices.shape[0], -1)), dim=1)


class GlmLoopMtpForCausalLM(PyModelBase):
    def __init__(self, config: dict) -> None:
        super().__init__()
        cfg, device, rank, size = _loop_config(config)
        self.model = _GlmLoopMtpModel(cfg, device, rank, size)
        self.lm_head = None

    @torch.no_grad()
    def load_weights(self, state_dicts: list[_NamedStateDict]) -> None:
        ckpt = _Checkpoint(state_dicts)
        roots = ("model.language_model.layers.78.", "model.layers.78.", "model.layers.0.")
        layout = next(
            ((root, root) for root in roots if ckpt.has(root + "eh_proj.weight")),
            None,
        )
        if layout is None and ckpt.has("model.eh_proj.weight") and ckpt.has("model.layers.0.input_layernorm.weight"):
            layout = ("model.layers.0.", "model.")
        if layout is None:
            raise KeyError(f"GLM Loop MTP checkpoint has no draft layer under {roots}")
        root, projection_root = layout
        self.model.layer.load(ckpt, root)
        norm_name = next(
            (name for name in (root + "shared_head.norm.weight", "model.shared_head.norm.weight") if ckpt.has(name)),
            None,
        )
        if norm_name is None:
            raise KeyError("GLM Loop MTP checkpoint has no draft head norm")
        self.model.norm.weight.copy_(ckpt.get(norm_name))
        self.model.enorm.weight.copy_(ckpt.get(projection_root + "enorm.weight"))
        self.model.hnorm.weight.copy_(ckpt.get(projection_root + "hnorm.weight"))
        size = self.model.projection_size
        self.model.eh_proj.weight.copy_(
            ckpt.get(projection_root + "eh_proj.weight").chunk(size, 0)[self.model.projection_rank]
        )
        logger.info(f"GLM Loop loaded the MTP draft layer from {root}")
