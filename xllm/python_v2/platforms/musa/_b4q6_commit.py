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

"""Unified graph staging and selective cache commit for DSV4.1 DSpark target verify."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_engram import StagedEngramHistory

_QUERY_WIDTH = 6


@dataclass(frozen=True, slots=True)
class StagedSwaLayer:
    storage: torch.Tensor
    slots: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True, slots=True)
class StagedCompressedLayer:
    ratio: int
    key_cache: torch.Tensor
    index_cache: torch.Tensor
    keys: torch.Tensor
    indices: torch.Tensor
    rope_starts: torch.Tensor
    compressor_kv: torch.Tensor | None = None
    compressor_score: torch.Tensor | None = None
    park_staged: torch.Tensor | None = None
    park_slots: torch.Tensor | None = None


def build_swa_layer_meta(staged_swa: tuple[StagedSwaLayer, ...]) -> torch.Tensor | None:
    if not staged_swa:
        return None
    device = staged_swa[0].storage.device
    if (
        device.type != "musa"
        or not hasattr(torch.ops, "xllm_ops")
        or not hasattr(torch.ops.xllm_ops, "deepseek_v41_w6j_batched_swa_commit_multi_layer")
    ):
        return None
    head_dim = staged_swa[0].values.size(-1)
    rows: list[list[int]] = []
    for swa in staged_swa:
        if (
            swa.storage.device != device
            or swa.slots.device != device
            or swa.values.device != device
            or swa.storage.dtype != torch.bfloat16
            or swa.slots.dtype != torch.int64
            or swa.values.dtype != torch.bfloat16
            or not swa.storage.is_contiguous()
            or not swa.slots.is_contiguous()
            or not swa.values.is_contiguous()
            or swa.values.size(-1) != head_dim
        ):
            return None
        s_ptr = swa.storage.data_ptr()
        sl_ptr = swa.slots.data_ptr()
        v_ptr = swa.values.data_ptr()
        if s_ptr >= (1 << 63) or sl_ptr >= (1 << 63) or v_ptr >= (1 << 63):
            return None
        rows.append([s_ptr, sl_ptr, v_ptr, swa.storage.size(0) * swa.storage.size(1)])
    return torch.tensor(rows, dtype=torch.int64, device=device)


def build_compressed_layer_meta(
    staged_compressed: tuple[StagedCompressedLayer, ...], ratio: int
) -> torch.Tensor | None:
    layers = [comp for comp in staged_compressed if comp.ratio == ratio]
    if not layers:
        return None
    device = layers[0].keys.device
    if (
        device.type != "musa"
        or not hasattr(torch.ops, "xllm_ops")
        or not hasattr(torch.ops.xllm_ops, "deepseek_v41_w6j_batched_compressed_commit_multi_layer")
    ):
        return None
    rows: list[list[int]] = []
    for comp in layers:
        if (
            comp.index_cache.device != device
            or comp.key_cache.device != device
            or comp.indices.device != device
            or comp.keys.device != device
            or comp.rope_starts.device != device
            or comp.index_cache.dtype != torch.bfloat16
            or comp.key_cache.dtype != torch.bfloat16
            or comp.indices.dtype != torch.bfloat16
            or comp.keys.dtype != torch.bfloat16
            or comp.rope_starts.dtype != torch.int64
            or not comp.index_cache.is_contiguous()
            or not comp.key_cache.is_contiguous()
            or not comp.indices.is_contiguous()
            or not comp.keys.is_contiguous()
            or not comp.rope_starts.is_contiguous()
        ):
            return None
        ptrs = (
            comp.index_cache.data_ptr(),
            comp.key_cache.data_ptr(),
            comp.indices.data_ptr(),
            comp.keys.data_ptr(),
            comp.rope_starts.data_ptr(),
        )
        if any(ptr >= (1 << 63) for ptr in ptrs):
            return None
        rows.append([
            ptrs[0],
            ptrs[1],
            ptrs[2],
            ptrs[3],
            ptrs[4],
            comp.index_cache.size(1),
            comp.index_cache.size(0) * comp.index_cache.size(1),
            comp.index_cache.size(2),
            comp.key_cache.size(1),
            comp.key_cache.size(0) * comp.key_cache.size(1),
            comp.key_cache.size(2),
        ])
    return torch.tensor(rows, dtype=torch.int64, device=device)


def build_park_layer_meta(staged_compressed: tuple[StagedCompressedLayer, ...]) -> torch.Tensor | None:
    layers = [
        comp
        for comp in staged_compressed
        if comp.ratio != 1 and comp.park_staged is not None and comp.park_slots is not None
    ]
    if not layers:
        return None
    device = layers[0].park_slots.device
    if (
        device.type != "musa"
        or not hasattr(torch.ops, "xllm_ops")
        or not hasattr(torch.ops.xllm_ops, "deepseek_v41_w6j_batched_park_commit_multi_layer")
    ):
        return None
    rows: list[list[int]] = []
    for comp in layers:
        assert comp.compressor_kv is not None and comp.compressor_score is not None
        assert comp.park_staged is not None and comp.park_slots is not None
        kv_src = comp.park_staged[0]
        score_src = comp.park_staged[1]
        if (
            comp.compressor_kv.device != device
            or comp.compressor_score.device != device
            or comp.park_slots.device != device
            or kv_src.device != device
            or score_src.device != device
            or comp.compressor_kv.dtype != torch.float32
            or comp.compressor_score.dtype != torch.float32
            or comp.park_slots.dtype != torch.int64
            or kv_src.dtype != torch.float32
            or score_src.dtype != torch.float32
            or not comp.compressor_kv.is_contiguous()
            or not comp.compressor_score.is_contiguous()
            or not comp.park_slots.is_contiguous()
            or not kv_src.is_contiguous()
            or not score_src.is_contiguous()
        ):
            return None
        ptrs = (
            comp.compressor_kv.data_ptr(),
            comp.compressor_score.data_ptr(),
            comp.park_slots.data_ptr(),
            kv_src.data_ptr(),
            score_src.data_ptr(),
        )
        if any(ptr >= (1 << 63) for ptr in ptrs):
            return None
        rows.append([
            ptrs[0],
            ptrs[1],
            ptrs[2],
            ptrs[3],
            ptrs[4],
            comp.compressor_kv.size(0) * comp.compressor_kv.size(1),
            comp.compressor_kv.size(2),
            comp.compressor_score.size(0) * comp.compressor_score.size(1),
            comp.compressor_score.size(2),
        ])
    return torch.tensor(rows, dtype=torch.int64, device=device)


@dataclass(slots=True)
class UnifiedGraphCommitState:
    """Zero-allocation pending commit payload for unified Q6 graph replays."""

    staged_swa: tuple[StagedSwaLayer, ...]
    staged_compressed: tuple[StagedCompressedLayer, ...]
    state: DeepseekV41AttentionStep
    staged_engram: StagedEngramHistory | None = None
    swa_layer_meta: torch.Tensor | None = None
    c1_layer_meta: torch.Tensor | None = None
    c2_layer_meta: torch.Tensor | None = None
    park_layer_meta: torch.Tensor | None = None
    swa_head_dim: int = 0
    c1_stride: int = 0
    c2_stride: int = 0
    park_stride: int = 0
    use_cpp_unified_commit: bool = False
    swa_branch_a_fused: bool = False
    compressed_branch_a_fused: bool = False
    engram_branch_a_fused: bool = False

    @torch.inference_mode()
    def finish(self, request_ids: tuple[str, ...] | list[str], accepted: torch.Tensor, winners: torch.Tensor) -> None:
        tree = self.state.tree
        assert tree is not None
        if tree.journal._finished or tuple(request_ids) != tree.journal.request_ids:
            raise ValueError("DSV4.1 verify commit does not match the pending request batch")
        if winners.device.type != "cpu" or winners.dtype != torch.int64 or winners.shape != (tree.num_requests,):
            raise ValueError("DSV4.1 tree commit requires CPU int64 branch winners")
        if self.use_cpp_unified_commit:
            if (
                accepted.device.type != "cpu"
                or accepted.dtype != torch.int64
                or accepted.shape != (tree.num_requests, 6)
            ):
                raise ValueError("DSV4.1 verify expects a CPU int64 accepted-prefix tensor [requests, width]")
            from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

            staged_engram = self.staged_engram
            ops.deepseek_v41_w6j_unified_graph_commit(
                accepted,
                winners,
                tree.starts,
                self.swa_layer_meta,
                self.swa_head_dim,
                staged_engram.history if staged_engram is not None else None,
                staged_engram.slots if staged_engram is not None else None,
                staged_engram.mapped if staged_engram is not None else None,
                self.c1_layer_meta,
                self.state.compressed_tables.get(1) if self.c1_layer_meta is not None else None,
                self.c1_stride,
                self.c2_layer_meta,
                self.state.compressed_tables.get(2) if self.c2_layer_meta is not None else None,
                self.c2_stride,
                self.park_layer_meta,
                self.park_stride,
                self.swa_branch_a_fused,
                self.compressed_branch_a_fused,
                self.engram_branch_a_fused,
            )
            tree.journal._finished = True
            return
        if self.staged_swa or self.staged_compressed:
            raise RuntimeError(
                "DSV4.1 unified Q6 commit requires deepseek_v41_w6j_unified_graph_commit "
                "when SWA, compressed, or park KV writes are staged"
            )
        if self.staged_engram is not None:
            lengths = tree.journal.accepted_lengths(request_ids, accepted)
            paths = [
                plan.accepted_path(emitted, winner)
                for plan, emitted, winner in zip(tree.requests, lengths, winners.tolist(), strict=True)
            ]
            swa_val_list: list[int] = []
            for req, (plan, accepted_inputs, path) in enumerate(zip(tree.requests, lengths, paths, strict=True)):
                base = req * _QUERY_WIDTH
                if path == 0:
                    cnt = min(accepted_inputs, len(plan.paths[0]))
                    swa_val_list.extend(base + idx for idx in range(cnt))
                else:
                    side_width = len(plan.paths[1]) if plan.depth is not None else 0
                    side_sel = (0, 4, 5) if plan.depth == 0 else (0, 1, 4, 5)
                    cnt = min(accepted_inputs, side_width)
                    swa_val_list.extend(base + side_sel[idx] for idx in range(cnt))
            if swa_val_list:
                idx = torch.tensor(swa_val_list, dtype=torch.int64, device=self.staged_engram.history.device)
                self.staged_engram.history.index_copy_(
                    0,
                    self.staged_engram.slots.index_select(0, idx),
                    self.staged_engram.mapped.index_select(0, idx),
                )
        tree.journal._finished = True
