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

from __future__ import annotations

import math
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import (
    VerifyGraphCapacity,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
    Dsv41LayerCache,
    Dsv41PrefillShard,
    Dsv41RequestAttentionState,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import (
    Dsv41CompressedScatter,
    Dsv41PendingWrites,
    Dsv41SwaScatter,
)
from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.models.deepseek_v41_attention_selection import (
    DeepseekV41AttentionSelectionMixin,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_attention_selection import (
    _clear_prefill_cache as _clear_prefill_cache,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    default_sqmma_max_m as _default_sqmma_max_m,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    parse_bool_env as _parse_bool_env,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    parse_positive_int_env as _parse_positive_int_env,
)
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication
from xllm.python_v2.platforms.musa.ops.linear import RowParallelLinear
from xllm.python_v2.platforms.musa.ops.normalization import RMSNorm

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

    from xllm.python_v2.platforms.musa.models.deepseek_v41 import DeepseekV41Config


_MATE_QUERY_TILE = 512
_SCORE_TILE_BYTES = 32 * 1024 * 1024
_PREFILL_MAX_ROWS = 16384
_DECODE_MAX_ROWS = 256
_LOGGED_ATTN_MARKERS: set[str] = set()


def _quant_rowwise_fp8_t(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [N, K] BF16 weight into transposed FP8 [K, N] + [1, N] FP32 column scales."""
    wf = weight_bf16.float()
    sc = (wf.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1.0e-12)
    q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return q.t(), sc.t().contiguous()


def _gather_packed_compressed(
    local_keys: torch.Tensor,
    local_indices: torch.Tensor,
    *,
    world: int,
    count: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    can_pack = (
        local_keys.dtype == local_indices.dtype
        and local_keys.ndim == 2
        and local_indices.ndim == 2
        and local_keys.size(0) == local_indices.size(0)
    )
    if can_pack:
        key_cols = local_keys.size(1)
        local_packed = torch.cat((local_keys, local_indices), dim=1).contiguous()
        ipc_packed = communication.try_ipc_allgather(local_packed, world_size=world)
        if ipc_packed is not None:
            if "PACKED_COMP_IPC_AG" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("PACKED_COMP_IPC_AG")
                logger.info(
                    f"V41_PY_PACKED_COMP_IPC_AG_ACTIVE count={count} bytes={local_packed.nbytes}"
                )
            all_packed = ipc_packed.reshape(world * local_packed.size(0), local_packed.size(1))
        elif local_keys.device.type == "musa":
            group = communication.tp_group(device)
            all_packed = local_packed.new_empty((world * local_packed.size(0), local_packed.size(1)))
            torch.distributed.all_gather_into_tensor(all_packed, local_packed, group=group)
        else:
            all_packed = communication.tp_all_gather(local_packed, dim=0, world_size=world)
        valid_packed = all_packed[:count]
        return valid_packed[:, :key_cols].contiguous(), valid_packed[:, key_cols:].contiguous(), True
    ipc_keys = communication.try_ipc_allgather(local_keys, world_size=world)
    ipc_indices = communication.try_ipc_allgather(local_indices, world_size=world)
    if ipc_keys is not None and ipc_indices is not None:
        all_keys = ipc_keys.reshape(world * local_keys.size(0), local_keys.size(1))
        all_indices = ipc_indices.reshape(world * local_indices.size(0), local_indices.size(1))
        return all_keys[:count], all_indices[:count], False
    if local_keys.device.type == "musa":
        group = communication.tp_group(device)
        if ipc_keys is not None:
            all_keys = ipc_keys.reshape(world * local_keys.size(0), local_keys.size(1))
        else:
            all_keys = local_keys.new_empty((world * local_keys.size(0), local_keys.size(1)))
            torch.distributed.all_gather_into_tensor(all_keys, local_keys.contiguous(), group=group)
        if ipc_indices is not None:
            all_indices = ipc_indices.reshape(world * local_indices.size(0), local_indices.size(1))
        else:
            all_indices = local_indices.new_empty((world * local_indices.size(0), local_indices.size(1)))
            torch.distributed.all_gather_into_tensor(all_indices, local_indices.contiguous(), group=group)
        return all_keys[:count], all_indices[:count], False
    all_keys = communication.tp_all_gather(local_keys, dim=0, world_size=world)[:count]
    all_indices = communication.tp_all_gather(local_indices, dim=0, world_size=world)[:count]
    return all_keys, all_indices, False


def _prefill_kv_rows(
    cache: Dsv41LayerCache,
    swa: torch.Tensor,
    key: torch.Tensor,
    start: int,
    window: int,
    compressed: torch.Tensor | None,
    *,
    skip_dummy_ring: bool,
    local: Dsv41RequestAttentionState | None,
    source_layer: int,
    layer_id: int,
    allow_stash: bool,
) -> tuple[torch.Tensor, int, int]:
    if compressed is None:
        if skip_dummy_ring:
            return key, key.shape[0], window
        past = ops.deepseek_v41_paged_ring_read(cache.swa, swa, start, window)
        return torch.cat((past, key), dim=0), past.shape[0] + key.shape[0], start

    if skip_dummy_ring:
        past = None
        base_rows = key.shape[0]
        picks_start = window
    else:
        past = ops.deepseek_v41_paged_ring_read(cache.swa, swa, start, window)
        base_rows = past.shape[0] + key.shape[0]
        picks_start = start

    total_rows = base_rows + compressed.shape[0]
    can_cache = (
        local is not None
        and hasattr(local, "packed_rows")
        and compressed.dtype == key.dtype
        and compressed.shape[1:] == key.shape[1:]
    )
    if can_cache:
        assert local is not None
        packed = local.packed_rows
        if (
            packed is not None
            and local.packed_source_layer == source_layer
            and local.packed_base_rows == base_rows
            and packed.shape == (total_rows, *key.shape[1:])
            and packed.dtype == key.dtype
            and packed.device == key.device
        ):
            rows = packed
            if "PREFILL_REUSE_PACKED_KV" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("PREFILL_REUSE_PACKED_KV")
                logger.info(
                    f"V41_PY_PREFILL_REUSE_PACKED_KV_ACTIVE layer={layer_id} "
                    f"base_rows={base_rows} comp_rows={compressed.shape[0]}"
                )
        elif allow_stash:
            rows = key.new_empty((total_rows, *key.shape[1:]))
            rows[base_rows:].copy_(compressed)
            local.packed_rows = rows
            local.packed_base_rows = base_rows
            local.packed_source_layer = source_layer
        else:
            rows = torch.cat((key, compressed) if past is None else (past, key, compressed), dim=0)
            return rows, base_rows, picks_start
        if past is None:
            rows[:base_rows].copy_(key)
        else:
            past_rows = past.shape[0]
            if past_rows:
                rows[:past_rows].copy_(past)
            rows[past_rows:base_rows].copy_(key)
        return rows, base_rows, picks_start

    rows = torch.cat((key, compressed) if past is None else (past, key, compressed), dim=0)
    return rows, base_rows, picks_start


def _prefill_sparse_picks(
    query_positions: torch.Tensor,
    topk: torch.Tensor | None,
    picks_start: int,
    swa_floor: int,
    window: int,
    base_rows: int,
    comp_rows: int,
    *,
    local: Dsv41RequestAttentionState | None,
    layer_id: int,
    allow_cache: bool,
) -> torch.Tensor:
    if allow_cache and local is not None and topk is not None and hasattr(local, "packed_picks"):
        meta = (
            picks_start,
            swa_floor,
            window,
            base_rows,
            comp_rows,
            query_positions.data_ptr(),
            query_positions.numel(),
            query_positions.stride(0) if query_positions.ndim > 0 else 0,
        )
        if local.packed_picks is not None and local.packed_topk is topk and local.packed_picks_meta == meta:
            if "PREFILL_REUSE_PICKS" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("PREFILL_REUSE_PICKS")
                logger.info(
                    f"V41_PY_PREFILL_REUSE_PICKS_ACTIVE layer={layer_id} q={query_positions.numel()} comp_rows={comp_rows}"
                )
            return local.packed_picks
        picks = ops.deepseek_v41_swa_prefill_sparse_picks(
            query_positions, topk, picks_start, swa_floor, window, base_rows, comp_rows
        )
        local.packed_picks = picks
        local.packed_topk = topk
        local.packed_q_pos = query_positions
        local.packed_picks_meta = meta
        return picks
    return ops.deepseek_v41_swa_prefill_sparse_picks(
        query_positions, topk, picks_start, swa_floor, window, base_rows, comp_rows
    )


def build_deepseek_v41_attention_rope(
    cfg: DeepseekV41Config, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use plain RoPE on SWA-only layers and the donor's YaRN elsewhere."""
    dim = cfg.qk_rope_head_dim
    if dim <= 0 or dim % 2:
        raise ValueError("DSV4.1 rotary tail width must be positive and even")
    powers = torch.arange(0, dim, 2, dtype=torch.float32) / dim
    max_pos = min(cfg.max_position_embeddings, 163840)
    positions = torch.arange(max_pos, dtype=torch.float32)
    plain = cfg.rope_theta**powers
    plain_angles = torch.outer(positions, plain.reciprocal())
    compressed = cfg.compress_rope_theta**powers

    def correction(rotations: float) -> float:
        return (
            dim
            * math.log(cfg.original_max_position_embeddings / (rotations * 2 * math.pi))
            / (2 * math.log(cfg.compress_rope_theta))
        )

    low = max(math.floor(correction(cfg.rope_beta_fast)), 0)
    high = min(math.ceil(correction(cfg.rope_beta_slow)), dim - 1)
    high = high + 0.001 if low == high else high
    mask = 1 - ((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    compressed_freq = (cfg.rope_scaling_factor * compressed).reciprocal() * (1 - mask) + compressed.reciprocal() * mask
    compressed_angles = torch.outer(positions, compressed_freq)
    plain_table = torch.cat((plain_angles.cos(), plain_angles.sin()), dim=-1).to(device)
    compressed_table = torch.cat((compressed_angles.cos(), compressed_angles.sin()), dim=-1).to(device)
    return plain_table, compressed_table


def dequantize_attention_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode the donor's FP8 payload and raw UE8M0 scale bytes."""
    if weight.ndim != 2 or scale.ndim != 2 or weight.element_size() != 1 or scale.element_size() != 1:
        raise ValueError("DSV4.1 attention FP8 weights and scales must be byte matrices")
    rows, width = weight.shape
    if scale.shape != ((rows + 31) // 32, (width + 31) // 32):
        raise ValueError("DSV4.1 attention scales must cover 32x32 weight blocks")
    exponent = scale.contiguous().view(torch.uint8).to(torch.int32)
    if exponent.eq(255).any().item():
        raise ValueError("DSV4.1 UE8M0 scale 255 is NaN")
    factor = torch.where(exponent == 0, 0x00400000, exponent << 23).contiguous().view(torch.float32)
    factor = factor.repeat_interleave(32, 0).repeat_interleave(32, 1)[:rows, :width]
    payload = weight.contiguous().view(torch.float8_e4m3fn).float()
    return (payload * factor).to(torch.bfloat16)


def _activation_qdq(value: torch.Tensor, *, skip: bool = False) -> torch.Tensor:
    if skip:
        return value
    return ops.deepseek_v41_block32_qdq(value.contiguous())[0]


def _rotate_query(
    query: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, use_tail: bool
) -> torch.Tensor:
    # Match the separate FP32 multiply and add roundings on odd RoPE columns.
    if (
        use_tail
        and 48 < query.size(0) <= 16384
        and query.shape[1:] == (64, 512)
        and table.size(1) == 64
        and query.dtype == torch.bfloat16
        and table.dtype == torch.float32
        and not query.requires_grad
        and query.is_contiguous()
        and positions.is_contiguous()
        and table.is_contiguous()
    ):
        ops.deepseek_v41_query_tail_inplace(query, positions, table)
        return query
    return ops.deepseek_v41_rope_table(query, positions, table, False)


def _rotation_qdq(
    value: torch.Tensor, positions: torch.Tensor, rope_table: torch.Tensor, *, inverse: bool, skip: bool = False
) -> torch.Tensor:
    if (
        inverse
        and not skip
        and value.shape[1:] == (64, 512)
        and value.dtype == torch.bfloat16
        and rope_table.size(1) == 64
        and rope_table.dtype == torch.float32
        and value.is_contiguous()
        and positions.is_contiguous()
        and rope_table.is_contiguous()
    ):
        if 48 < value.size(0) <= 512:
            if value.device.type == "musa" and hasattr(
                torch.ops.xllm_ops, "deepseek_v41_rope_table_qdq_inplace"
            ):
                return ops.deepseek_v41_rope_table_qdq_inplace(value, positions, rope_table, True)
            return ops.deepseek_v41_rope_table_qdq(value, positions, rope_table, True)
    rotated = ops.deepseek_v41_rope_table(value.contiguous(), positions, rope_table, inverse)
    return _activation_qdq(rotated.reshape(-1, value.shape[-1]), skip=skip).view_as(value)


def _request_positions(lengths: Sequence[int], positions: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if positions.ndim != 1 or sum(lengths) != positions.numel():
        raise ValueError("DSV4.1 attention needs one absolute position per packed query token")
    if positions.dtype != torch.int64 or not positions.is_contiguous():
        positions = positions.to(dtype=torch.int64).contiguous()
    return positions.split(tuple(lengths))



class DeepseekV41Attention(DeepseekV41AttentionSelectionMixin, nn.Module):
    """Eager linear SWA plus shared C1/C2 attention on scheduler-owned pages."""

    _w9p_batched_late_swa: bool = False
    _custom_ar_bf16: bool = False
    _decode_fp8_dense: bool = False
    _decode_fp8_min_m: int = 61
    _decode_fp8_qkv: bool = False
    _decode_fp8_qb: bool = False
    _decode_fp8_woa: bool = False
    _decode_fp8_ob: bool = False

    def __init__(
        self,
        cfg: DeepseekV41Config,
        layer_id: int,
        dtype: torch.dtype | None,
        device: torch.device | None,
        library_path: str,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.library_path = library_path
        self._use_query_tail = True
        self._prefill_rope_qdq = True
        self._decode_rope_qdq = True
        self._verify_library = os.getenv("XLLM_DSV41_MATE_SPARSE_SO", "")
        self._skip_verify_qdq = cfg.tp_size == 8
        self._fused_tp8_rope = True
        self._w9p_batched_late_swa = True
        self._custom_ar_bf16 = True
        self._w9k_fuse_swa_scatter = True
        sqmma_max_m = _default_sqmma_max_m(device)
        self._w9t_qkva_max_m = sqmma_max_m
        self._w9t_oproj_max_m = sqmma_max_m
        self._w9q_qb_rope_max_m = sqmma_max_m
        self._w9s_idx_qb = True
        self._tail_h8_rows = 0
        self._tail_h8_max_rows = 0
        last_source = max(cfg.kv_source_layer_ids, default=-1)
        self._last_source_layer = last_source
        if self._skip_verify_qdq and 0 <= last_source < layer_id and cfg.window_size == 128:
            max_rows = 512
            if max_rows >= cfg.window_size:
                self._tail_h8_rows = cfg.window_size
                self._tail_h8_max_rows = max_rows
        self._prefill_tp8_indexer = cfg.tp_size == 8
        self._local_compressor_publish = cfg.tp_size == 8
        self._skip_dummy_ring_cat = True
        self.attention_tp_size = 1 if cfg.dsv41_replicated_attention else cfg.tp_size
        self.attention_tp_rank = 0 if self.attention_tp_size == 1 else cfg.tp_rank
        if cfg.n_heads % self.attention_tp_size or cfg.o_groups % self.attention_tp_size:
            raise ValueError("DSV4.1 local attention needs integral head and output group shards")
        self.n_heads = cfg.n_heads // self.attention_tp_size
        self.n_groups = cfg.o_groups // self.attention_tp_size
        self.register_buffer("_verify_output_weight", None, persistent=False)
        self.register_buffer("_q_proj_tp8_bf16", None, persistent=False)
        self.register_buffer("_q_proj_tp8_fp8_t", None, persistent=False)
        self.register_buffer("_q_proj_tp8_col_scale", None, persistent=False)
        self.register_buffer("_q_proj_fp8_t", None, persistent=False)
        self.register_buffer("_q_proj_col_scale", None, persistent=False)
        self.register_buffer("_wo_a_tp8_fp8_t", None, persistent=False)
        self.register_buffer("_wo_a_tp8_col_scale", None, persistent=False)
        self.register_buffer("_wo_b_tp8_fp8_t", None, persistent=False)
        self.register_buffer("_wo_b_tp8_col_scale", None, persistent=False)
        self.register_buffer("_wo_b_fp8_t", None, persistent=False)
        self.register_buffer("_wo_b_col_scale", None, persistent=False)
        self.register_buffer("_qkv_fp8_t", None, persistent=False)
        self.register_buffer("_qkv_col_scale", None, persistent=False)
        decode_fp8_dense_env = _parse_bool_env("XLLM_DSV41_DECODE_FP8_DENSE", True)
        self._decode_fp8_dense = (
            decode_fp8_dense_env
            and device is not None
            and device.type == "musa"
            and self.attention_tp_size == 1
            and self._skip_verify_qdq
            and self.n_heads == 64
            and self.n_groups == 8
        )
        if decode_fp8_dense_env and not self._decode_fp8_dense and "DECODE_FP8_DENSE_SKIP" not in _LOGGED_ATTN_MARKERS:
            _LOGGED_ATTN_MARKERS.add("DECODE_FP8_DENSE_SKIP")
            logger.warning(
                f"Skipping XLLM_DSV41_DECODE_FP8_DENSE on layer={layer_id}: "
                f"device={device} attention_tp_size={self.attention_tp_size} "
                f"skip_verify_qdq={self._skip_verify_qdq} n_heads={self.n_heads} n_groups={self.n_groups}"
            )
        self._decode_fp8_min_m = _parse_positive_int_env(
            "XLLM_DSV41_DECODE_FP8_MIN_M", sqmma_max_m + 1
        )
        # Note: _decode_fp8_qkv reuses _qkv_fp8_t/_qkv_col_scale prepared by
        # _mk_pf_fp8_dense during load_weights; guard symmetrically above.
        self._decode_fp8_qkv = _parse_bool_env("XLLM_DSV41_DECODE_FP8_QKV", True)
        self._decode_fp8_qb = _parse_bool_env("XLLM_DSV41_DECODE_FP8_QB", True)
        self._decode_fp8_woa = _parse_bool_env("XLLM_DSV41_DECODE_FP8_WOA", True)
        self._decode_fp8_ob = _parse_bool_env("XLLM_DSV41_DECODE_FP8_OB", True)
        self._decode_fp8_dense_logged = 0
        self._mk_pf_fp8_dense = (
            device is not None
            and device.type == "musa"
            and self.attention_tp_size == 1
            and self._skip_verify_qdq
            and self.n_heads == 64
            and self.n_groups == 8
        )
        self._mk_pf_hybrid_bmm_woa = self._mk_pf_fp8_dense
        self.scale = cfg.head_dim**-0.5
        if (
            device is not None
            and device.type == "musa"
            and (not library_path or self.n_heads not in (8, 64) or cfg.head_dim != 512)
        ):
            raise ValueError("DSV4.1 MUSA attention requires its matching H8 or H64 sparse attention library")

        self.compress_ratio = cfg.compress_ratio(layer_id)
        self.source_layer = max((index for index in cfg.kv_source_layer_ids if index <= layer_id), default=-1)
        if self.compress_ratio:
            if (
                self.compress_ratio not in (1, 2)
                or self.source_layer < 0
                or cfg.compress_ratio(self.source_layer) != self.compress_ratio
            ):
                raise ValueError(f"DSV4.1 layer {layer_id} has no matching compression source")
        self.owns_compressor = self.compress_ratio > 0 and layer_id == self.source_layer
        self.owns_indexer = self.owns_compressor or (self.compress_ratio > 0 and layer_id in cfg.index_source_layer_ids)

        hidden = cfg.hidden_size
        self.q_lora_proj = nn.Linear(hidden, cfg.q_lora_rank, bias=False, dtype=dtype, device=device)
        self.q_proj = nn.Linear(cfg.q_lora_rank, self.n_heads * cfg.head_dim, bias=False, dtype=dtype, device=device)
        self.kv_proj = nn.Linear(hidden, cfg.head_dim, bias=False, dtype=dtype, device=device)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.kv_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
        self.register_buffer("_qkv_weight", None, persistent=False)
        self.sink = nn.Parameter(torch.empty(self.n_heads, dtype=torch.float32, device=device), requires_grad=False)
        self.wo_a = nn.Linear(
            self.n_heads * cfg.head_dim // self.n_groups,
            self.n_groups * cfg.o_lora_rank,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.wo_b = RowParallelLinear(
            self.n_groups * cfg.o_lora_rank,
            hidden,
            self.attention_tp_size,
            dtype=dtype,
            device=device,
            use_checkpoint_layout=True,
        )
        if self.owns_indexer:
            self.index_wq_b = nn.Linear(
                cfg.q_lora_rank, cfg.index_n_heads * cfg.index_head_dim, bias=False, dtype=dtype, device=device
            )
            self.index_weights_proj = nn.Linear(hidden, cfg.index_n_heads, bias=False, dtype=dtype, device=device)
            self._index_head_gemv = True
            self._index_head_wmma_limit = 256
            self._use_paged_sqmma_decode = True
            self._paged_idx_offsets: dict[tuple[int, torch.device], torch.Tensor] = {}
        if self.owns_compressor:
            self.index_wk = nn.Linear(cfg.head_dim, cfg.index_head_dim, bias=False, dtype=dtype, device=device)
            self.index_k_norm = RMSNorm(cfg.index_head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
            self._fast_idx_key = True
            pool_dtype = torch.float32 if self.compress_ratio == 2 else dtype
            self.compressor_kv = nn.Linear(hidden, cfg.head_dim, bias=False, dtype=pool_dtype, device=device)
            self.compressor_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype=dtype, device=device)
            if self.compress_ratio == 2:
                self.compressor_gate = nn.Linear(hidden, cfg.head_dim, bias=False, dtype=torch.float32, device=device)
                self.register_buffer("compressor_kv_gate_bf16", None, persistent=False)
                self.register_buffer("compressor_kv_gate_fp32", None, persistent=False)
        self.requires_grad_(False)

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> tuple[int, list[str]]:
        prefix = f"layers.{self.layer_id}.attn."
        missing: list[str] = []
        loaded = 0

        def lookup(name: str) -> torch.Tensor | None:
            value = lookup_state_tensor(state_dicts, prefix + name)
            if value is None:
                value = lookup_state_tensor(state_dicts, "model." + prefix + name)
            return value

        def copy(name: str, param: torch.Tensor, *, shard: int | None = None, alternate: str | None = None) -> None:
            nonlocal loaded
            weight = lookup(name)
            if weight is None and alternate is not None:
                weight = lookup(alternate)
            if weight is None:
                missing.append(prefix + name)
                return
            if weight.dtype in (torch.float8_e4m3fn, torch.uint8):
                scale = lookup(name.removesuffix(".weight") + ".scale")
                if scale is None:
                    missing.append(prefix + name.removesuffix(".weight") + ".scale")
                    return
                weight = dequantize_attention_weight(weight, scale)
            if shard is not None and self.attention_tp_size > 1:
                local = param.shape[shard]
                if weight.shape[shard] != local * self.attention_tp_size:
                    raise ValueError(f"DSV4.1 {prefix}{name} has invalid checkpoint sharding")
                weight = weight.narrow(shard, self.attention_tp_rank * local, local)
            if weight.shape != param.shape:
                raise ValueError(f"DSV4.1 {prefix}{name} expects {tuple(param.shape)}, got {tuple(weight.shape)}")
            param.copy_(weight)
            loaded += 1

        copy("wq_a.weight", self.q_lora_proj.weight)
        copy("wq_b.weight", self.q_proj.weight, shard=0)
        copy("wkv.weight", self.kv_proj.weight)
        copy("wo_a.weight", self.wo_a.weight, shard=0)
        copy("wo_b.weight", self.wo_b.weight, shard=1)
        copy("q_norm.weight", self.q_norm.weight)
        copy("kv_norm.weight", self.kv_norm.weight)
        copy("attn_sink", self.sink, shard=0, alternate="attn_sink.weight")
        if self.owns_indexer:
            copy("indexer.wq_b.weight", self.index_wq_b.weight)
            copy("indexer.weights_proj.weight", self.index_weights_proj.weight)
            self.index_weights_proj.weight.copy_(
                self.index_weights_proj.weight.float() * (self.cfg.index_head_dim * self.cfg.index_n_heads) ** -0.5
            )
        if self.owns_compressor:
            copy("indexer.wk.weight", self.index_wk.weight)
            copy("indexer.k_norm.weight", self.index_k_norm.weight)
            copy("compressor.wkv.weight", self.compressor_kv.weight)
            copy("compressor.norm.weight", self.compressor_norm.weight)
            if self.compress_ratio == 2:
                copy("compressor.wgate.weight", self.compressor_gate.weight)
                self.compressor_kv_gate_bf16 = None
                self.compressor_kv_gate_fp32 = None
                if not missing:
                    kv_rows = self.compressor_kv.weight.size(0)
                    packed = torch.cat((self.compressor_kv.weight, self.compressor_gate.weight))
                    self.compressor_kv_gate_fp32 = packed
                    self.compressor_kv.weight.data = packed[:kv_rows]
                    self.compressor_gate.weight.data = packed[kv_rows:]
                    self.compressor_kv_gate_bf16 = packed.bfloat16()
        if self._skip_verify_qdq and self.n_groups == 8 and not missing:
            width = self.cfg.o_lora_rank
            self._verify_output_weight = self.wo_b.weight.narrow(1, self.cfg.tp_rank * width, width).contiguous()
        if (
            not missing
            and self.q_lora_proj.weight.device == self.kv_proj.weight.device
            and self.q_lora_proj.weight.dtype == self.kv_proj.weight.dtype
            and self.q_lora_proj.weight.shape[1] == self.kv_proj.weight.shape[1]
        ):
            q_rows = self.q_lora_proj.weight.size(0)
            packed_qkv = torch.cat((self.q_lora_proj.weight, self.kv_proj.weight), dim=0).contiguous()
            self._qkv_weight = packed_qkv
            self.q_lora_proj.weight.data = packed_qkv[:q_rows]
            self.kv_proj.weight.data = packed_qkv[q_rows:]
        if self._mk_pf_fp8_dense and not missing:
            has_rowwise_fp8 = hasattr(torch.ops, "xllm_ops") and hasattr(
                torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16"
            )
            if (
                self.q_proj.weight.dtype == torch.bfloat16
                and self.q_proj.weight.size(0) % 16 == 0
                and self.q_proj.weight.size(1) % 16 == 0
            ):
                if not has_rowwise_fp8:
                    raise RuntimeError(
                        "DSV4.1 FP8 dense attention requires deepseek_v41_mk_bf16_to_rowwise_fp8_pad16 "
                        "before releasing BF16 q_proj weight"
                    )
                q_width = 8 * self.cfg.head_dim
                self._q_proj_tp8_bf16 = (
                    self.q_proj.weight.narrow(0, self.cfg.tp_rank * q_width, q_width).contiguous().clone()
                )
                self._q_proj_fp8_t, self._q_proj_col_scale = _quant_rowwise_fp8_t(self.q_proj.weight)
                self.q_proj.weight = nn.Parameter(
                    torch.empty(0, dtype=self.q_proj.weight.dtype, device=self.q_proj.weight.device),
                    requires_grad=False,
                )
            if (
                self._verify_output_weight is not None
                and self.wo_b.weight.dtype == torch.bfloat16
                and self.wo_b.weight.size(0) % 16 == 0
                and self.wo_b.weight.size(1) % 16 == 0
            ):
                if not has_rowwise_fp8:
                    raise RuntimeError(
                        "DSV4.1 FP8 dense attention requires deepseek_v41_mk_bf16_to_rowwise_fp8_pad16 "
                        "before releasing BF16 wo_b weight"
                    )
                self._wo_b_fp8_t, self._wo_b_col_scale = _quant_rowwise_fp8_t(self.wo_b.weight)
                self.wo_b.weight = nn.Parameter(
                    torch.empty(0, dtype=self.wo_b.weight.dtype, device=self.wo_b.weight.device),
                    requires_grad=False,
                )
            if (
                self._qkv_weight is not None
                and self._qkv_weight.dtype == torch.bfloat16
                and self._qkv_weight.size(0) % 16 == 0
                and self._qkv_weight.size(1) % 16 == 0
            ):
                self._qkv_fp8_t, self._qkv_col_scale = _quant_rowwise_fp8_t(self._qkv_weight)
            if "MK_PF_FP8_DENSE_ATTN" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("MK_PF_FP8_DENSE_ATTN")
                logger.info(
                    f"V41_PY_MK_PF_FP8_DENSE_ATTN_READY layer={self.layer_id} "
                    f"qb_fp8={int(self._q_proj_fp8_t is not None)} "
                    f"ob_fp8={int(self._wo_b_fp8_t is not None)} "
                    f"qkva_fp8={int(self._qkv_fp8_t is not None)}"
                )
        if self._decode_fp8_dense and not missing:
            has_rowwise_fp8 = hasattr(torch.ops, "xllm_ops") and hasattr(
                torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16"
            )
            if has_rowwise_fp8:
                if (
                    self._decode_fp8_qb
                    and self._q_proj_fp8_t is not None
                    and self._q_proj_col_scale is not None
                ):
                    q_width = 8 * self.cfg.head_dim
                    start = self.cfg.tp_rank * q_width
                    self._q_proj_tp8_fp8_t = self._q_proj_fp8_t.narrow(1, start, q_width)
                    self._q_proj_tp8_col_scale = self._q_proj_col_scale.narrow(1, start, q_width).contiguous()
                elif (
                    self._decode_fp8_qb
                    and self._q_proj_tp8_bf16 is not None
                    and self._q_proj_tp8_bf16.dtype == torch.bfloat16
                    and self._q_proj_tp8_bf16.size(0) % 16 == 0
                    and self._q_proj_tp8_bf16.size(1) % 16 == 0
                ):
                    self._q_proj_tp8_fp8_t, self._q_proj_tp8_col_scale = _quant_rowwise_fp8_t(self._q_proj_tp8_bf16)
                if (
                    self._decode_fp8_woa
                    and self.wo_a.weight.dtype == torch.bfloat16
                ):
                    w_woa = self.wo_a.weight.view(self.n_groups, self.cfg.o_lora_rank, -1)[self.cfg.tp_rank].contiguous()
                    if w_woa.size(0) % 16 == 0 and w_woa.size(1) % 16 == 0:
                        self._wo_a_tp8_fp8_t, self._wo_a_tp8_col_scale = _quant_rowwise_fp8_t(w_woa)
                if (
                    self._decode_fp8_ob
                    and self._verify_output_weight is not None
                    and self._verify_output_weight.dtype == torch.bfloat16
                    and self._verify_output_weight.size(0) % 16 == 0
                    and self._verify_output_weight.size(1) % 16 == 0
                ):
                    self._wo_b_tp8_fp8_t, self._wo_b_tp8_col_scale = _quant_rowwise_fp8_t(self._verify_output_weight)
                if "DECODE_FP8_DENSE_ATTN" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("DECODE_FP8_DENSE_ATTN")
                    logger.info(
                        f"V41_PY_DECODE_FP8_DENSE_ATTN_READY layer={self.layer_id} "
                        f"min_m={self._decode_fp8_min_m} "
                        f"qkv={int(self._decode_fp8_qkv and self._qkv_fp8_t is not None)} "
                        f"qb={int(self._q_proj_tp8_fp8_t is not None)} "
                        f"woa={int(self._wo_a_tp8_fp8_t is not None)} "
                        f"ob={int(self._wo_b_tp8_fp8_t is not None)}"
                    )
        return loaded, missing

    def _rotate_key(
        self, key: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, *, skip: bool
    ) -> torch.Tensor:
        rows = key.size(0)
        use_fused = (self._decode_rope_qdq and 6 <= rows <= 384) or (
            self._prefill_rope_qdq and 96 < rows <= _PREFILL_MAX_ROWS
        )
        if (
            use_fused
            and not skip
            and key.shape[1:] == (512,)
            and table.size(1) == 64
            and key.dtype == torch.bfloat16
            and table.dtype == torch.float32
            and key.is_contiguous()
            and positions.is_contiguous()
            and table.is_contiguous()
        ):
            return ops.deepseek_v41_rope_table_qdq(key, positions, table, False)
        return _rotation_qdq(key, positions, table, inverse=False, skip=skip)

    def _normalize_qkv(
        self,
        raw_q: torch.Tensor,
        raw_kv: torch.Tensor,
        positions: torch.Tensor,
        table: torch.Tensor,
        *,
        skip_qdq: bool,
        verify: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The unsharded TP8 prefill window uses one reduction order for both norms.
        if (
            skip_qdq
            and not verify
            and self._fused_tp8_rope
            and raw_q.dtype == torch.bfloat16
            and table.dtype == torch.float32
            and table.size(1) <= 64
        ):
            return ops.deepseek_v41_qkv_norm_rope(
                torch.cat((raw_q, raw_kv), dim=1),
                self.q_norm.weight,
                self.kv_norm.weight,
                positions,
                table,
                self.q_norm.eps,
            )
        # Padded shards keep all query rows for projection but rotate only valid keys.
        key = self.kv_norm(raw_kv)[: positions.numel()]
        return self.q_norm(raw_q), self._rotate_key(key, positions, table, skip=skip_qdq)

    def _use_tp8_projection(self, state: DeepseekV41AttentionStep, rows: int) -> bool:
        if state.is_spec_verify:
            return (
                self._skip_verify_qdq
                and 0 < rows <= 256
                and self.n_heads == 64
                and self.n_groups == 8
                and self._verify_output_weight is not None
                and bool(self._verify_library)
            )
        max_rows = getattr(self, "_tail_h8_max_rows", getattr(self, "_tail_h8_rows", 0))
        return (
            0 < rows <= max_rows
            and state.shard is None
            and sum(state.query_lengths) == rows
            and self.n_heads == 64
            and self.n_groups == 8
            and self._verify_output_weight is not None
            and bool(self._verify_library)
        )

    def can_skip_tp8_allreduce(self, state: DeepseekV41AttentionStep, rows: int) -> bool:
        return self._use_tp8_projection(state, rows)

    def _prepare_queries(self, normalized: torch.Tensor, *, verify: bool) -> tuple[torch.Tensor, torch.Tensor]:
        skip_q = verify or (getattr(self, "_q_proj_fp8_t", None) is not None)
        projected_input = _activation_qdq(normalized, skip=skip_q)
        query = self._project_query(projected_input, verify=verify)
        # The native indexer skips block32 quantization based on the local
        # row count, including small prefill shards. Attention still uses QDQ.
        if self._skip_verify_qdq and normalized.size(0) <= 256:
            return query, normalized
        return query, projected_input

    def _project_query(self, value: torch.Tensor, *, verify: bool) -> torch.Tensor:
        if (
            verify
            and self._verify_output_weight is not None
            and self.n_heads == 64
            and self.n_groups == 8
            and self._verify_library
        ):
            width = 8 * self.cfg.head_dim
            q_proj_tp8 = getattr(self, "_q_proj_tp8_bf16", None)
            weight = (
                q_proj_tp8
                if q_proj_tp8 is not None
                else self.q_proj.weight.narrow(0, self.cfg.tp_rank * width, width)
            )
            return torch.nn.functional.linear(value, weight).view(-1, 8, self.cfg.head_dim)
        q_proj_fp8_t = getattr(self, "_q_proj_fp8_t", None)
        q_proj_col_scale = getattr(self, "_q_proj_col_scale", None)
        if (
            q_proj_fp8_t is not None
            and q_proj_col_scale is not None
            and value.device.type == "musa"
            and value.dtype == torch.bfloat16
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
        ):
            rows = value.size(0)
            if rows == 0:
                return value.new_empty((0, self.n_heads, self.cfg.head_dim))
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(value)
            out = torch._scaled_mm(
                xf,
                q_proj_fp8_t,
                scale_a=xs,
                scale_b=q_proj_col_scale,
                out_dtype=torch.bfloat16,
            )[:rows]
            return out.view(-1, self.n_heads, self.cfg.head_dim)
        return self.q_proj(value).view(-1, self.n_heads, self.cfg.head_dim)

    def publish_source_kv_only(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        state: DeepseekV41AttentionStep,
        *,
        read_index: bool = True,
    ) -> None:
        """Publish compressed KV/index pages for a ratio-1 source layer before tail transition."""
        if not self.owns_compressor or self.compress_ratio != 1:
            raise RuntimeError(f"DSV4.1 layer {self.layer_id} is not a ratio-1 KV source layer")
        if positions.dtype != torch.int64 or not positions.is_contiguous():
            positions = positions.to(dtype=torch.int64).contiguous()
        cache = state.caches[self.layer_id]
        swa = state.swa_table[0:1]
        table = state.compressed_tables[self.compress_ratio][0:1]
        local = state.request_state[0]
        context = state.context_lengths[0]
        start = context - positions.numel()
        self._publish_compressed(
            hidden,
            positions,
            rope_table,
            cache,
            swa,
            table,
            local,
            start,
            context,
            state.shard,
            read_index=read_index,
        )

    def compute_keys_only(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
    ) -> torch.Tensor:
        """Project, normalize, and rotate SWA keys for a subset of rows without computing Q."""
        if hidden.size(0) == 0:
            return hidden.new_empty((0, self.cfg.head_dim))
        if positions.dtype != torch.int64 or not positions.is_contiguous():
            positions = positions.to(dtype=torch.int64).contiguous()
        qkv_fp8_t = getattr(self, "_qkv_fp8_t", None)
        qkv_col_scale = getattr(self, "_qkv_col_scale", None)
        if (
            qkv_fp8_t is not None
            and qkv_col_scale is not None
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hidden.size(0) > 0
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
        ):
            m_rows = hidden.size(0)
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(hidden.contiguous())
            kv_fp8_t = qkv_fp8_t.narrow(1, self.cfg.q_lora_rank, self.cfg.head_dim)
            kv_sc = qkv_col_scale.narrow(1, self.cfg.q_lora_rank, self.cfg.head_dim).contiguous()
            raw_kv = torch._scaled_mm(
                xf,
                kv_fp8_t,
                scale_a=xs,
                scale_b=kv_sc,
                out_dtype=torch.bfloat16,
            )[:m_rows]
        else:
            raw_kv = self.kv_proj(_activation_qdq(hidden, skip=False))
        key = self.kv_norm(raw_kv)
        return self._rotate_key(key, positions, rope_table, skip=False)

    def commit_swa_keys(
        self,
        keys: torch.Tensor,
        state: DeepseekV41AttentionStep,
        start_position: int,
    ) -> None:
        """Commit all source-layer SWA keys covering [start_position .. context - 1]."""
        ops.deepseek_v41_scatter_wide_prefill_cache_native(
            state.caches[self.layer_id].swa, state.swa_table[0:1], start_position, keys
        )

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        *,
        state: DeepseekV41AttentionStep | None = None,
        score_table: torch.Tensor | None = None,
        visible: torch.Tensor | None = None,
        skip_tp8_allreduce: bool = False,
        prepublished_source_kv: tuple[torch.Tensor, int, int] | None = None,
    ) -> torch.Tensor:
        if state is None:
            raise ValueError("DSV4.1 visibility lengths and scheduler-owned cache pages are required")
        if score_table is not None or visible is not None:
            raise ValueError("DSV4.1 target selection derives visibility from the scheduler step")
        if hidden.device.type != "musa":
            raise NotImplementedError("DSV4.1 paged target attention requires MUSA ops and the sparse library")
        if positions.ndim != 1 or sum(state.query_lengths) != positions.numel():
            raise ValueError("DSV4.1 attention needs one absolute position per packed query token")
        if positions.dtype != torch.int64 or not positions.is_contiguous():
            positions = positions.to(dtype=torch.int64).contiguous()
        if state.context_lengths and max(state.context_lengths) > rope_table.size(0):
            raise ValueError(
                f"DSV4.1 context length {max(state.context_lengths)} exceeds RoPE table size {rope_table.size(0)}"
            )
        shard = state.shard
        query_positions = positions if shard is None else positions.narrow(0, shard.start, shard.valid)
        skip_qdq = self._use_tp8_projection(state, hidden.size(0))
        if (
            not skip_qdq
            and prepublished_source_kv is not None
            and not state.is_spec_verify
            and shard is None
            and self._skip_verify_qdq
            and 0 < hidden.size(0) <= 512
            and sum(state.query_lengths) == hidden.size(0)
            and self.n_heads == 64
            and self.n_groups == 8
            and self._verify_output_weight is not None
            and bool(self._verify_library)
        ):
            skip_qdq = True
        w5f_max_rows = (
            _DECODE_MAX_ROWS
            if state.is_spec_verify
            else (
                512
                if prepublished_source_kv is not None
                else getattr(self, "_tail_h8_max_rows", getattr(self, "_tail_h8_rows", 0))
            )
        )
        use_w5f_fused = (
            skip_qdq
            and shard is None
            and getattr(self, "_fused_tp8_rope", False)
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and 0 < hidden.size(0) <= w5f_max_rows
            and rope_table.dtype == torch.float32
            and rope_table.size(1) <= 64
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_rope_tail64_inplace")
        )
        if use_w5f_fused:
            quantized_hidden = _activation_qdq(hidden, skip=skip_qdq)
            qkv_weight = getattr(self, "_qkv_weight", None)
            w9t_qkva_max_m = getattr(self, "_w9t_qkva_max_m", 0)
            w9q_qb_rope_max_m = getattr(self, "_w9q_qb_rope_max_m", 0)
            if (
                qkv_weight is not None
                and w9t_qkva_max_m > 0
                and quantized_hidden.size(0) <= w9t_qkva_max_m
                and self.cfg.q_lora_rank <= 1280
                and (qkv_weight.size(0) - self.cfg.q_lora_rank) <= 1280
                and qkv_weight.size(0) % 64 == 0
                and qkv_weight.size(1) % 64 == 0
                and (rope_table.size(1) % 2) == 0
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_w9t_sqmma_qkva_norm_rope_bf16")
            ):
                normalized_query, key = ops.deepseek_v41_w9t_sqmma_qkva_norm_rope_bf16(
                    quantized_hidden,
                    qkv_weight,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    query_positions,
                    rope_table,
                    self.cfg.q_lora_rank,
                    self.q_norm.eps,
                )
                split_qkv_used = False
                if "W9T_SQMMA_QKVA" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("W9T_SQMMA_QKVA")
                    logger.info(f"V41_PY_W9T_SQMMA_QKVA_ACTIVE rows={quantized_hidden.size(0)}")
            elif (
                self._decode_fp8_dense
                and self._decode_fp8_qkv
                and self._qkv_fp8_t is not None
                and self._qkv_col_scale is not None
                and quantized_hidden.size(0) >= self._decode_fp8_min_m
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
            ):
                m_rows = quantized_hidden.size(0)
                xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(quantized_hidden)
                qkv = torch._scaled_mm(
                    xf,
                    self._qkv_fp8_t,
                    scale_a=xs,
                    scale_b=self._qkv_col_scale,
                    out_dtype=torch.bfloat16,
                )[:m_rows]
                normalized_query, key = ops.deepseek_v41_qkv_norm_rope(
                    qkv,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    query_positions,
                    rope_table,
                    self.q_norm.eps,
                )
                split_qkv_used = False
                if "DECODE_FP8_QKV" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("DECODE_FP8_QKV")
                    logger.info(f"V41_PY_DECODE_FP8_QKV_ACTIVE rows={m_rows}")
            elif qkv_weight is not None:
                qkv = F.linear(quantized_hidden, qkv_weight)
                normalized_query, key = ops.deepseek_v41_qkv_norm_rope(
                    qkv,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    query_positions,
                    rope_table,
                    self.q_norm.eps,
                )
                split_qkv_used = False
            else:
                qkv = torch.cat((self.q_lora_proj(quantized_hidden), self.kv_proj(quantized_hidden)), dim=1)
                normalized_query, key = ops.deepseek_v41_qkv_norm_rope(
                    qkv,
                    self.q_norm.weight,
                    self.kv_norm.weight,
                    query_positions,
                    rope_table,
                    self.q_norm.eps,
                )
                split_qkv_used = False
            use_w9q_qb = (
                w9q_qb_rope_max_m > 0
                and 0 < normalized_query.size(0) <= w9q_qb_rope_max_m
                and self._verify_output_weight is not None
                and self.n_heads == 64
                and self.n_groups == 8
                and bool(self._verify_library)
                and self.cfg.head_dim == 512
                and (rope_table.size(1) % 2) == 0
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_w9q_sqmma_qb_rope_m16")
            )
            q_w_tp8: torch.Tensor | None = None
            if use_w9q_qb:
                q_proj_tp8 = getattr(self, "_q_proj_tp8_bf16", None)
                q_w_tp8 = (
                    q_proj_tp8
                    if q_proj_tp8 is not None
                    else self.q_proj.weight.narrow(0, self.cfg.tp_rank * 4096, 4096).contiguous()
                )
                use_w9q_qb = tuple(q_w_tp8.shape) == (4096, 1280)
            if use_w9q_qb and q_w_tp8 is not None:
                query = ops.deepseek_v41_w9q_sqmma_qb_rope_m16(normalized_query, q_w_tp8, query_positions, rope_table)
                query_input = normalized_query
                if "W9Q_SQMMA_QB_ROPE" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("W9Q_SQMMA_QB_ROPE")
                    logger.info(f"V41_PY_W9Q_SQMMA_QB_ROPE_ACTIVE rows={normalized_query.size(0)}")
            elif (
                self._decode_fp8_dense
                and self._q_proj_tp8_fp8_t is not None
                and self._q_proj_tp8_col_scale is not None
                and normalized_query.size(0) >= self._decode_fp8_min_m
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
            ):
                m_rows = normalized_query.size(0)
                xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(normalized_query)
                q_out = torch._scaled_mm(
                    xf,
                    self._q_proj_tp8_fp8_t,
                    scale_a=xs,
                    scale_b=self._q_proj_tp8_col_scale,
                    out_dtype=torch.bfloat16,
                )[:m_rows]
                query = q_out.view(-1, 8, self.cfg.head_dim)
                query_input = normalized_query
                query = ops.deepseek_v41_rope_tail64_inplace(query.contiguous(), query_positions, rope_table, False)
                if "DECODE_FP8_QB" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("DECODE_FP8_QB")
                    logger.info(f"V41_PY_DECODE_FP8_QB_ACTIVE rows={m_rows}")
            else:
                query, query_input = self._prepare_queries(normalized_query, verify=True)
                query = ops.deepseek_v41_rope_tail64_inplace(query.contiguous(), query_positions, rope_table, False)
            if "W5F_FUSED_ROPE_PREP" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("W5F_FUSED_ROPE_PREP")
                logger.info(
                    f"V41_PY_W5F_FUSED_ROPE_PREP_ACTIVE rows={quantized_hidden.size(0)} "
                    f"packed_qkv={int(qkv_weight is not None)} split_qkv={int(split_qkv_used)}"
                )
        else:
            qkv_fp8_t = getattr(self, "_qkv_fp8_t", None)
            qkv_col_scale = getattr(self, "_qkv_col_scale", None)
            if (
                qkv_fp8_t is not None
                and qkv_col_scale is not None
                and not skip_qdq
                and hidden.device.type == "musa"
                and hidden.dtype == torch.bfloat16
                and hidden.size(0) > 0
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
            ):
                m_rows = hidden.size(0)
                xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(hidden)
                qkv = torch._scaled_mm(
                    xf,
                    qkv_fp8_t,
                    scale_a=xs,
                    scale_b=qkv_col_scale,
                    out_dtype=torch.bfloat16,
                )[:m_rows]
                if "MK_PF_LOCAL_QKV_FP8" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("MK_PF_LOCAL_QKV_FP8")
                    logger.info(f"V41_PY_MK_PF_LOCAL_QKV_FP8_ACTIVE rows={m_rows}")
                if (
                    not state.is_spec_verify
                    and m_rows <= 512
                    and 0 < query_positions.numel() <= m_rows
                    and rope_table.dtype == torch.float32
                    and rope_table.size(1) <= 64
                    and hasattr(torch.ops.xllm_ops, "deepseek_v41_qkv_norm_rope")
                ):
                    rope_positions = (
                        query_positions
                        if query_positions.numel() == m_rows
                        else F.pad(query_positions, (0, m_rows - query_positions.numel()), value=0)
                    )
                    normalized_query, key = ops.deepseek_v41_qkv_norm_rope(
                        qkv.contiguous(),
                        self.q_norm.weight,
                        self.kv_norm.weight,
                        rope_positions,
                        rope_table,
                        self.q_norm.eps,
                    )
                else:
                    q_rows = self.cfg.q_lora_rank
                    normalized_query, key = self._normalize_qkv(
                        qkv[:, :q_rows].contiguous(),
                        qkv[:, q_rows:].contiguous(),
                        query_positions,
                        rope_table,
                        skip_qdq=skip_qdq,
                        verify=state.is_spec_verify,
                    )
            else:
                quantized_hidden = _activation_qdq(hidden, skip=skip_qdq)
                raw_q = self.q_lora_proj(quantized_hidden)
                raw_kv = self.kv_proj(quantized_hidden)
                normalized_query, key = self._normalize_qkv(
                    raw_q, raw_kv, query_positions, rope_table, skip_qdq=skip_qdq, verify=state.is_spec_verify
                )
            query, query_input = self._prepare_queries(normalized_query, verify=skip_qdq)
            if shard is not None:
                query = query[: shard.valid]
            query = _rotate_query(query, query_positions, rope_table, self._use_query_tail and not state.is_spec_verify)
        if shard is not None:
            key = shard.gather(key)
        cache = state.caches[self.layer_id]
        capacity = get_execution_context(VerifyGraphCapacity) if state.tree is not None else None
        if (
            state.tree is not None
            and (capacity is not None or state.tree.batches)
            and (not self.owns_indexer or state.tree.num_requests <= 32)
            and cache.swa.shape[1] >= 6
            and (
                not self.compress_ratio
                or capacity is not None
                or min(state.context_lengths) >= self.cfg.index_topk * self.compress_ratio + 6
            )
        ):
            if capacity is not None:
                if self.owns_indexer:
                    self._prepare_unified_graph_selection(
                        hidden, query_input, positions, rope_table, cache, state, capacity
                    )
                result = self._attend_unified_graph_tree(query, key, positions, cache, state, capacity)
                if self.layer_id + 1 == len(state.caches):
                    state.tree.packed = None
            elif len(state.tree.requests) <= 32:
                if self.owns_indexer:
                    self._prepare_packed_selection(hidden, query_input, positions, rope_table, cache, state)
                result = self._attend_packed_tree(query, key, positions, cache, state)
                if self.layer_id + 1 == len(state.caches):
                    # The pending tree retains only its journal for commit.
                    state.tree.packed = None
            else:
                result = self._attend_tree_batch(query, key, positions, cache, state)
            return self._project_output(
                result,
                positions,
                rope_table,
                skip_qdq=skip_qdq,
                skip_tp8_allreduce=skip_tp8_allreduce,
            )
        if state.tree is not None:
            state.tree.packed = None
        segments = _request_positions(state.query_lengths, positions)
        if shard is not None and len(segments) > 1:
            return self._forward_packed_sharded(
                hidden,
                query_input,
                query,
                key,
                segments,
                query_positions,
                rope_table,
                cache,
                state,
                shard,
                skip_qdq=skip_qdq,
                skip_tp8_allreduce=skip_tp8_allreduce,
            )
        if (
            self._w9p_batched_late_swa
            and self.compress_ratio == 0
            and shard is None
            and not state.is_spec_verify
            and state.tree is None
            and state.verify is None
            and 2 <= len(segments) <= 32
            and 0 < hidden.size(0) <= _PREFILL_MAX_ROWS
            and state.swa_table.size(1) * cache.swa.size(1) >= self.cfg.window_size
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_swa_packed_late_read")
        ):
            window = self.cfg.window_size
            t_starts: list[int] = []
            t_lens: list[int] = []
            kv_lens: list[int] = []
            w_floors: list[int] = []
            expected_start = 0
            valid_batch = True
            for req, pos_seg in enumerate(segments):
                tl = pos_seg.numel()
                kv_len = state.context_lengths[req]
                prev = kv_len - tl
                wf = state.request_state[req].swa_floor
                if tl <= 0 or tl > window or prev < 0 or wf < 0 or wf > prev:
                    valid_batch = False
                    break
                t_starts.append(expected_start)
                t_lens.append(tl)
                kv_lens.append(kv_len)
                w_floors.append(wf)
                expected_start += tl
            if valid_batch and expected_start == hidden.size(0):
                all_rows, all_picks = ops.deepseek_v41_swa_packed_late_read(
                    cache.swa, key, state.swa_table, t_starts, t_lens, kv_lens, w_floors, window
                )
                batched_result = self._sparse_attention(query, all_rows, all_picks)
                ops.deepseek_v41_swa_packed_late_commit(cache.swa, key, state.swa_table, t_starts, t_lens, kv_lens)
                if "W9P_BATCHED_LATE_SWA" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("W9P_BATCHED_LATE_SWA")
                    logger.info(
                        f"V41_PY_W9P_BATCHED_LATE_SWA_ACTIVE layer={self.layer_id} "
                        f"reqs={len(segments)} tail={hidden.size(0)}"
                    )
                return self._project_output(
                    batched_result,
                    query_positions,
                    rope_table,
                    shard,
                    skip_qdq=skip_qdq,
                    skip_tp8_allreduce=skip_tp8_allreduce,
                )
        attended = []
        token_offset = 0
        for index, position in enumerate(segments):
            end = token_offset + position.numel()
            row = slice(token_offset, end)
            if state.tree is not None:
                attended.append(
                    self._attend_tree_request(
                        hidden[row],
                        query_input[row],
                        query[row],
                        key[row],
                        position,
                        rope_table,
                        cache,
                        state,
                        index,
                    )
                )
                token_offset = end
                continue
            scope = nullcontext()
            if state.verify is not None:
                width = position.numel()
                start = state.context_lengths[index] - width
                writes = self._verify_cache_rows(cache, state, index, start, width)
                scope = state.verify.stage(index, writes)
            with scope:
                attended.append(
                    self._attend_request(
                        hidden[row],
                        query_input[row],
                        query[row],
                        key[row],
                        position,
                        rope_table,
                        cache,
                        state,
                        index,
                        shard=shard,
                        prepublished_source_kv=prepublished_source_kv if index == 0 else None,
                    )
                )
            token_offset = end
        result = attended[0] if len(attended) == 1 else torch.cat(attended, dim=0)
        return self._project_output(
            result,
            query_positions,
            rope_table,
            shard,
            skip_qdq=skip_qdq,
            skip_tp8_allreduce=skip_tp8_allreduce,
        )

    def _project_sharded_compressor(self, hidden: torch.Tensor, shard: Dsv41PrefillShard) -> torch.Tensor:
        if self.compress_ratio == 1:
            return shard.gather(self.compressor_kv(hidden))
        if self.compressor_kv_gate_bf16 is not None:
            projected = ops.deepseek_v4_gate_bf16_fp32(hidden, self.compressor_kv_gate_bf16, None, "gemm_ops")
            return shard.gather(projected)
        hidden_fp32 = hidden.float()
        projected = torch.cat((self.compressor_kv(hidden_fp32), self.compressor_gate(hidden_fp32)), dim=1)
        return shard.gather(projected)

    def _forward_packed_sharded(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        segments: tuple[torch.Tensor, ...],
        query_positions: torch.Tensor,
        rope_table: torch.Tensor,
        cache: Dsv41LayerCache,
        state: DeepseekV41AttentionStep,
        shard: Dsv41PrefillShard,
        *,
        skip_qdq: bool,
        skip_tp8_allreduce: bool,
    ) -> torch.Tensor:
        """Execute packed multi-request early prefill over disjoint TP8 row shards."""
        if self.owns_compressor:
            projected = self._project_sharded_compressor(hidden, shard)
            qs = 0
            for req, position in enumerate(segments):
                ql = position.numel()
                qe = qs + ql
                context_r = state.context_lengths[req]
                start_r = context_r - ql
                self._publish_compressed(
                    hidden,
                    position,
                    rope_table,
                    cache,
                    state.swa_table[req : req + 1],
                    state.compressed_tables[self.compress_ratio][req : req + 1],
                    state.request_state[req],
                    start_r,
                    context_r,
                    projected=projected.narrow(0, qs, ql),
                )
                qs = qe
        attended = query.new_empty(query.shape)
        shard_end = shard.start + shard.valid
        window = self.cfg.window_size
        qs = 0
        for req, position in enumerate(segments):
            ql = position.numel()
            qe = qs + ql
            context_r = state.context_lengths[req]
            start_r = context_r - ql
            swa_r = state.swa_table[req : req + 1]
            key_r = key.narrow(0, qs, ql)
            lo = max(shard.start, qs)
            hi = min(shard_end, qe)
            if lo < hi:
                loc_off = lo - shard.start
                n_r = hi - lo
                req_q_pos = position.narrow(0, lo - qs, n_r)
                local = state.request_state[req]
                compressed = topk = None
                if self.compress_ratio:
                    if local.source_layer != self.source_layer:
                        raise RuntimeError(
                            f"DSV4.1 layer {self.layer_id} executed before its cache source {self.source_layer}"
                        )
                    if context_r // self.compress_ratio:
                        if self.owns_indexer:
                            self._select_compressed(
                                hidden.narrow(0, loc_off, n_r),
                                query_input.narrow(0, loc_off, n_r),
                                req_q_pos,
                                rope_table,
                                local,
                                verify=False,
                                allow_tp8_shard=False,
                            )
                        compressed, topk = local.keys, local.topk
                        if compressed is None or topk is None:
                            raise RuntimeError(f"DSV4.1 layer {self.layer_id} has no source keys or selected rows")
                skip_dummy_ring = (
                    getattr(self, "_skip_dummy_ring_cat", True)
                    and start_r == 0
                    and local.swa_floor == 0
                    and ql >= window
                )
                allow_cache = self.layer_id != getattr(self, "_last_source_layer", -1) or ql <= window
                rows, base_rows, picks_start = _prefill_kv_rows(
                    cache,
                    swa_r,
                    key_r,
                    start_r,
                    window,
                    compressed,
                    skip_dummy_ring=skip_dummy_ring,
                    local=local,
                    source_layer=getattr(self, "source_layer", -1),
                    layer_id=getattr(self, "layer_id", -1),
                    allow_stash=allow_cache,
                )
                picks = _prefill_sparse_picks(
                    req_q_pos,
                    topk,
                    picks_start,
                    local.swa_floor,
                    window,
                    base_rows,
                    0 if compressed is None else compressed.shape[0],
                    local=local,
                    layer_id=getattr(self, "layer_id", -1),
                    allow_cache=allow_cache,
                )
                attended.narrow(0, loc_off, n_r).copy_(self._sparse_attention(query.narrow(0, loc_off, n_r), rows, picks))
            ops.deepseek_v41_scatter_wide_prefill_cache_native(cache.swa, swa_r, start_r, key_r)
            qs = qe
        return self._project_output(
            attended,
            query_positions,
            rope_table,
            shard,
            skip_qdq=skip_qdq,
            skip_tp8_allreduce=skip_tp8_allreduce,
        )

    def _project_output(
        self,
        result: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        shard: Dsv41PrefillShard | None = None,
        *,
        skip_qdq: bool = False,
        skip_tp8_allreduce: bool = False,
    ) -> torch.Tensor:
        wo_b_fp8_t = getattr(self, "_wo_b_fp8_t", None)
        wo_b_col_scale = getattr(self, "_wo_b_col_scale", None)
        if (
            not skip_qdq
            and getattr(self, "_mk_pf_hybrid_bmm_woa", False)
            and wo_b_fp8_t is not None
            and wo_b_col_scale is not None
            and result.size(0) > 0
            and positions.numel() == result.size(0)
            and self.n_groups == 8
            and self.cfg.o_lora_rank == 1024
            and result.shape[1:] == (64, 512)
            and result.device.type == "musa"
            and result.dtype == torch.bfloat16
            and rope_table.dtype == torch.float32
            and rope_table.size(1) == 64
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_out_rope_transpose_bf16_pad16")
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_grouped_transpose_rowwise_fp8_pad16")
        ):
            valid_rows = result.size(0)
            grouped_input = ops.deepseek_v41_mk_out_rope_transpose_bf16_pad16(result, positions, rope_table)
            weights = self.wo_a.weight.view(self.n_groups, self.cfg.o_lora_rank, grouped_input.shape[-1])
            low_grouped = torch.bmm(grouped_input, weights.transpose(1, 2))
            ob_fp8, ob_sc = ops.deepseek_v41_mk_grouped_transpose_rowwise_fp8_pad16(low_grouped, valid_rows)
            if "MK_PF_HYBRID_BMM_WOA" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("MK_PF_HYBRID_BMM_WOA")
                logger.info(f"V41_PY_MK_PF_HYBRID_BMM_WOA_ACTIVE rows={valid_rows}")
            out = torch._scaled_mm(
                ob_fp8,
                wo_b_fp8_t,
                scale_a=ob_sc,
                scale_b=wo_b_col_scale,
                out_dtype=torch.bfloat16,
            )[:valid_rows]
            if shard is not None and valid_rows < shard.width:
                out = shard.pad(out)
            return out
        if (
            not skip_qdq
            and 512 < result.size(0) <= _PREFILL_MAX_ROWS
            and self.n_groups == 8
            and result.shape[1:] == (64, 512)
            and result.device.type == "musa"
            and result.dtype == torch.bfloat16
            and rope_table.dtype == torch.float32
            and rope_table.size(1) == 64
            and result.is_contiguous()
            and positions.is_contiguous()
            and rope_table.is_contiguous()
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_output_rope_qdq_transpose_bf16")
        ):
            grouped_input = ops.deepseek_v41_output_rope_qdq_transpose_bf16(result, positions, rope_table)
            if shard is not None and grouped_input.size(1) < shard.width:
                pad_rows = shard.width - grouped_input.size(1)
                grouped_input = torch.cat(
                    (grouped_input, grouped_input.new_zeros((grouped_input.size(0), pad_rows, grouped_input.size(2)))),
                    dim=1,
                )
            weights = self.wo_a.weight.view(self.n_groups, self.cfg.o_lora_rank, grouped_input.shape[-1])
            low_grouped = torch.bmm(grouped_input, weights.transpose(1, 2))
            if "FUSED_OUT_ROPE_TRANSPOSE" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("FUSED_OUT_ROPE_TRANSPOSE")
                logger.info(
                    f"V41_PY_FUSED_OUT_ROPE_TRANSPOSE_ACTIVE rows={result.size(0)} padded={grouped_input.size(1)}"
                )
            return self._finish_wo_b(low_grouped, skip_qdq=skip_qdq)
        if (
            skip_qdq
            and shard is None
            and getattr(self, "_fused_tp8_rope", False)
            and result.device.type == "musa"
            and result.dtype == torch.bfloat16
            and rope_table.dtype == torch.float32
            and rope_table.size(1) <= 64
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_rope_tail64_inplace")
        ):
            rotated = ops.deepseek_v41_rope_tail64_inplace(result.contiguous(), positions, rope_table, True)
        else:
            rotated = _rotation_qdq(result, positions, rope_table, inverse=True, skip=skip_qdq)
        if shard is not None:
            rotated = shard.pad(rotated)
        local_heads = skip_qdq and result.shape[1] != self.n_heads
        grouped = rotated.view(rotated.shape[0], 1 if local_heads else self.n_groups, -1)
        weights = self.wo_a.weight.view(self.n_groups, self.cfg.o_lora_rank, grouped.shape[-1])
        if skip_qdq and self._verify_output_weight is not None:
            rank = self.cfg.tp_rank
            local_in = rotated.view(rotated.shape[0], -1) if local_heads else grouped[:, rank].contiguous()
            w9t_oproj_max_m = getattr(self, "_w9t_oproj_max_m", 0)
            if (
                w9t_oproj_max_m > 0
                and 0 < local_in.size(0) <= w9t_oproj_max_m
                and local_in.device.type == "musa"
                and local_in.dtype == torch.bfloat16
                and weights[rank].size(0) % 64 == 0
                and weights[rank].size(1) % 64 == 0
                and self._verify_output_weight.size(0) % 128 == 0
                and self._verify_output_weight.size(1) % 64 == 0
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_w9t_sqmma_woa_bf16")
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_w9t_sqmma_ob_bf16")
            ):
                low = ops.deepseek_v41_w9t_sqmma_woa_bf16(local_in, weights[rank])
                partial = ops.deepseek_v41_w9t_sqmma_ob_bf16(low, self._verify_output_weight)
                if "W9T_SQMMA_OPROJ" not in _LOGGED_ATTN_MARKERS:
                    _LOGGED_ATTN_MARKERS.add("W9T_SQMMA_OPROJ")
                    logger.info(f"V41_PY_W9T_SQMMA_OPROJ_ACTIVE rows={local_in.size(0)}")
            else:
                m_rows = local_in.size(0)
                if (
                    self._decode_fp8_dense
                    and self._wo_a_tp8_fp8_t is not None
                    and self._wo_a_tp8_col_scale is not None
                    and m_rows >= self._decode_fp8_min_m
                    and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
                ):
                    xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(local_in)
                    low = torch._scaled_mm(
                        xf,
                        self._wo_a_tp8_fp8_t,
                        scale_a=xs,
                        scale_b=self._wo_a_tp8_col_scale,
                        out_dtype=torch.bfloat16,
                    )[:m_rows]
                    if "DECODE_FP8_WOA" not in _LOGGED_ATTN_MARKERS:
                        _LOGGED_ATTN_MARKERS.add("DECODE_FP8_WOA")
                        logger.info(f"V41_PY_DECODE_FP8_WOA_ACTIVE rows={m_rows}")
                else:
                    low = torch.nn.functional.linear(local_in, weights[rank])
                if (
                    self._decode_fp8_dense
                    and self._wo_b_tp8_fp8_t is not None
                    and self._wo_b_tp8_col_scale is not None
                    and m_rows >= self._decode_fp8_min_m
                    and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
                ):
                    xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(low)
                    partial = torch._scaled_mm(
                        xf,
                        self._wo_b_tp8_fp8_t,
                        scale_a=xs,
                        scale_b=self._wo_b_tp8_col_scale,
                        out_dtype=torch.bfloat16,
                    )[:m_rows]
                    if "DECODE_FP8_OB" not in _LOGGED_ATTN_MARKERS:
                        _LOGGED_ATTN_MARKERS.add("DECODE_FP8_OB")
                        logger.info(f"V41_PY_DECODE_FP8_OB_ACTIVE rows={m_rows}")
                else:
                    partial = torch.nn.functional.linear(low, self._verify_output_weight)
            if skip_tp8_allreduce:
                return partial
            if self._custom_ar_bf16 and partial.device.type == "musa" and partial.dtype == torch.bfloat16:
                custom_ar = getattr(sys.modules.get("xllm_runtime"), "dsv41_allreduce_tp", None)
                if custom_ar is not None:
                    reduced_bf16 = custom_ar(partial)
                    if reduced_bf16 is not None:
                        return reduced_bf16
            # Round each local projection to BF16 before accumulating across ranks.
            output = partial.float()
            communication.tp_all_reduce(output)
            return output.to(partial.dtype)
        low_grouped = torch.bmm(grouped.transpose(0, 1), weights.transpose(1, 2))
        return self._finish_wo_b(low_grouped, skip_qdq=skip_qdq)

    def _finish_wo_b(self, low_grouped: torch.Tensor, *, skip_qdq: bool) -> torch.Tensor:
        rows = low_grouped.size(1)
        wo_b_fp8_t = getattr(self, "_wo_b_fp8_t", None)
        wo_b_col_scale = getattr(self, "_wo_b_col_scale", None)
        if (
            wo_b_fp8_t is not None
            and wo_b_col_scale is not None
            and low_grouped.device.type == "musa"
            and low_grouped.dtype == torch.bfloat16
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
        ):
            if rows == 0:
                return low_grouped.new_empty((0, self.cfg.hidden_size))
            flat = low_grouped.transpose(0, 1).reshape(rows, -1).contiguous()
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(flat)
            return torch._scaled_mm(
                xf,
                wo_b_fp8_t,
                scale_a=xs,
                scale_b=wo_b_col_scale,
                out_dtype=torch.bfloat16,
            )[:rows]
        if (
            not skip_qdq
            and low_grouped.device.type == "musa"
            and low_grouped.dtype == torch.bfloat16
            and low_grouped.is_contiguous()
            and low_grouped.size(2) % 32 == 0
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_transpose_block32_qdq")
        ):
            if "FUSED_OB_TRANSPOSE_QDQ" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("FUSED_OB_TRANSPOSE_QDQ")
                logger.info(
                    f"V41_PY_FUSED_OB_TRANSPOSE_QDQ_ACTIVE rows={rows} groups={low_grouped.size(0)}"
                )
            return self.wo_b(ops.deepseek_v41_transpose_block32_qdq(low_grouped))
        projection = low_grouped.transpose(0, 1)
        return self.wo_b(_activation_qdq(projection.reshape(rows, -1), skip=skip_qdq))


    def _attend_tree_batch(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        cache: Dsv41LayerCache,
        step: DeepseekV41AttentionStep,
    ) -> torch.Tensor:
        """Batch equal-width paths on layers reusing the source layer's selection."""
        tree = step.tree
        assert tree is not None
        outputs: dict[tuple[int, int], torch.Tensor] = {}
        for group in tree.batches:
            views = []
            picks = []
            if self.compress_ratio:
                for request, path in group.paths:
                    local = step.side_state[request] if path else step.request_state[request]
                    if local.source_layer != self.source_layer or local.keys is None or local.topk is None:
                        raise RuntimeError("DSV4.1 tree attention needs the matching path's compressed selection")
                    views.append(local.keys)
                    picks.append(local.topk)
            current = key.index_select(0, group.rows)
            rows, indices, slots = ops.deepseek_v41_swa_verify_read_batched(
                cache.swa,
                current,
                step.swa_table.index_select(0, group.requests),
                positions.index_select(0, group.rows),
                self.cfg.window_size,
                views,
                torch.cat(picks) if picks else None,
            )
            result = self._sparse_attention(query.index_select(0, group.rows), rows, indices)
            for branch, values, slot, output in zip(
                group.paths, current.split(group.width), slots.split(group.width), result.split(group.width), strict=True
            ):
                request, path = branch
                with tree.journal.stage(request, (), path=path) as proposed:
                    proposed.append((Dsv41SwaScatter(cache.swa, slot), values))
                outputs[branch] = output
        return torch.cat([
            plan.combine([outputs[request, path] for path in range(len(plan.paths))])
            for request, plan in enumerate(tree.requests)
        ])

    def _attend_tree_request(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        cache: Dsv41LayerCache,
        step: DeepseekV41AttentionStep,
        request: int,
    ) -> torch.Tensor:
        tree = step.tree
        assert tree is not None
        plan = tree.requests[request]
        results = []
        for path, rows in enumerate(plan.paths):
            width = len(rows)
            defer_writes = 2 <= width <= min(6, cache.swa.shape[1])
            writes = self._verify_cache_rows(cache, step, request, plan.start, width, defer_writes=defer_writes)
            local = step.request_state[request] if path == 0 else step.side_state[request]
            with tree.journal.stage(request, writes, path=path) as proposed:
                results.append(
                    self._attend_request(
                        plan.select(hidden, path),
                        plan.select(query_input, path),
                        plan.select(query, path),
                        plan.select(key, path),
                        plan.select(positions, path),
                        rope_table,
                        cache,
                        step,
                        request,
                        context=plan.start + width,
                        local=local,
                        pending_writes=proposed if defer_writes else None,
                    )
                )
        return plan.combine(results)

    def _attend_request(
        self,
        hidden: torch.Tensor,
        query_input: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        cache: Dsv41LayerCache,
        step: DeepseekV41AttentionStep,
        request: int,
        *,
        context: int | None = None,
        local: Dsv41RequestAttentionState | None = None,
        pending_writes: Dsv41PendingWrites | None = None,
        shard: Dsv41PrefillShard | None = None,
        prepublished_source_kv: tuple[torch.Tensor, int, int] | None = None,
    ) -> torch.Tensor:
        count = positions.numel()
        if count > _PREFILL_MAX_ROWS or (step.is_spec_verify and count > 16):
            raise NotImplementedError("DSV4.1 eager target query is outside its prefill or linear-verify limits")
        if context is None:
            context = step.context_lengths[request]
        start = context - count
        query_positions = positions if shard is None else positions.narrow(0, shard.start, shard.valid)
        swa = step.swa_table[request : request + 1]
        compressed = topk = None
        if self.compress_ratio:
            table = step.compressed_tables[self.compress_ratio][request : request + 1]
            if local is None:
                local = step.request_state[request]
            if self.owns_compressor and prepublished_source_kv is None:
                self._publish_compressed(
                    hidden, positions, rope_table, cache, swa, table, local, start, context, shard, pending=pending_writes
                )
            if local.source_layer != self.source_layer:
                raise RuntimeError(f"DSV4.1 layer {self.layer_id} executed before its cache source {self.source_layer}")
            if context // self.compress_ratio:
                if self.owns_indexer:
                    valid = query_positions.numel()
                    self._select_compressed(
                        hidden[:valid],
                        query_input[:valid],
                        query_positions,
                        rope_table,
                        local,
                        verify=step.is_spec_verify,
                        allow_tp8_shard=shard is None,
                    )
                compressed, topk = local.keys, local.topk
                if compressed is None or topk is None:
                    raise RuntimeError(f"DSV4.1 layer {self.layer_id} has no source keys or selected rows")
        if count == 1:
            rows, picks, slots = ops.deepseek_v41_swa_decode_read(
                cache.swa, key, swa, positions, self.cfg.window_size, compressed, topk
            )
            result = self._sparse_attention(query, rows, picks)
            ops.deepseek_v4_scatter_cache(cache.swa, slots, key)
            return result
        window = self.cfg.window_size
        if pending_writes is not None:
            rows, picks, slots = ops.deepseek_v41_swa_verify_read(
                cache.swa, key, swa, positions, window, compressed, topk
            )
            result = self._sparse_attention(query, rows, picks)
            # The fused read already includes the current path's keys. Publish
            # only the winning prefix when the worker resolves the tree.
            pending_writes.append((Dsv41SwaScatter(cache.swa, slots), key))
            return result
        if prepublished_source_kv is not None:
            all_keys, full_start, swa_floor = prepublished_source_kv
            n_full = all_keys.shape[0]
            key_keep = min(n_full, 2 * window)
            key_full = all_keys[n_full - key_keep :] if key_keep < n_full else all_keys
            key_start = full_start + (n_full - key_keep)
            no_past_needed = (key_start > 0 and key_keep >= 2 * window) or (
                getattr(self, "_skip_dummy_ring_cat", True)
                and key_start == 0
                and swa_floor == 0
                and key_keep >= window
            )
            allow_cache = not step.is_spec_verify
            rows, base_rows, picks_start = _prefill_kv_rows(
                cache,
                swa,
                key_full,
                key_start,
                window,
                compressed,
                skip_dummy_ring=no_past_needed,
                local=local,
                source_layer=getattr(self, "source_layer", -1),
                layer_id=getattr(self, "layer_id", -1),
                allow_stash=allow_cache,
            )
            if no_past_needed and key_start > 0:
                picks_start = key_start + window
            picks = _prefill_sparse_picks(
                query_positions,
                topk,
                picks_start,
                swa_floor,
                window,
                base_rows,
                0 if compressed is None else compressed.shape[0],
                local=local,
                layer_id=getattr(self, "layer_id", -1),
                allow_cache=allow_cache,
            )
            result = self._sparse_attention(query, rows, picks)
            # Commit ALL n_full SWA keys [full_start .. context - 1] AFTER attention
            # so prefix-cached blocks on source layer 20 have zero unwritten slots
            # and rolling 2-block rings are never overwritten before past reads.
            ops.deepseek_v41_scatter_wide_prefill_cache_native(cache.swa, swa, full_start, all_keys)
            return result
        swa_floor = step.request_state[request].swa_floor
        skip_dummy_ring = (
            getattr(self, "_skip_dummy_ring_cat", True)
            and start == 0
            and swa_floor == 0
            and count >= window
        )
        if skip_dummy_ring:
            if "W46_SKIP_DUMMY_RING_CAT" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("W46_SKIP_DUMMY_RING_CAT")
                logger.info(
                    f"V41_PY_W46_SKIP_DUMMY_RING_CAT_ACTIVE layer={getattr(self, 'layer_id', -1)} rows={count}"
                )
        allow_cache = not step.is_spec_verify and (
            getattr(self, "layer_id", -1) != getattr(self, "_last_source_layer", -1) or count <= window
        )
        rows, base_rows, picks_start = _prefill_kv_rows(
            cache,
            swa,
            key,
            start,
            window,
            compressed,
            skip_dummy_ring=skip_dummy_ring,
            local=local,
            source_layer=getattr(self, "source_layer", -1),
            layer_id=getattr(self, "layer_id", -1),
            allow_stash=allow_cache,
        )
        picks = _prefill_sparse_picks(
            query_positions,
            topk,
            picks_start,
            swa_floor,
            window,
            base_rows,
            0 if compressed is None else compressed.shape[0],
            local=local,
            layer_id=getattr(self, "layer_id", -1),
            allow_cache=allow_cache,
        )
        result = self._sparse_attention(query, rows, picks)
        ops.deepseek_v41_scatter_wide_prefill_cache_native(cache.swa, swa, start, key)
        return result

    def _publish_compressed(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        rope_table: torch.Tensor,
        cache: Dsv41LayerCache,
        swa: torch.Tensor,
        table: torch.Tensor,
        local: Dsv41RequestAttentionState,
        start: int,
        context: int,
        shard: Dsv41PrefillShard | None = None,
        *,
        pending: Dsv41PendingWrites | None = None,
        read_index: bool = True,
        projected: torch.Tensor | None = None,
    ) -> None:
        if cache.key is None or cache.index is None:
            raise RuntimeError(f"DSV4.1 source layer {self.layer_id} has no compressed cache")
        local_pub = (
            pending is None
            and projected is None
            and shard is not None
            and getattr(self, "_local_compressor_publish", False)
            and getattr(shard, "world", 0) == 8
        )
        last_valid = shard.count - shard.width * (shard.world - 1) if local_pub and shard is not None else 0
        can_local_r1 = local_pub and self.compress_ratio == 1 and last_valid >= 1
        can_local_r2 = (
            local_pub
            and self.compress_ratio == 2
            and start % 2 == 0
            and shard.width % 2 == 0
            and last_valid >= 2
        )
        published_keys: torch.Tensor | None = None
        published_indices: torch.Tensor | None = None
        if can_local_r1:
            assert shard is not None
            local_latents = self.compressor_kv(hidden)
            valid_pos = positions.narrow(0, shard.start, shard.valid)
            if shard.valid == shard.width:
                local_starts = valid_pos
            else:
                local_starts = torch.cat((valid_pos, positions.new_zeros((shard.width - shard.valid,))), dim=0)
            local_latents = self.compressor_norm(local_latents.to(dtype=hidden.dtype))
            local_indices = self.index_k_norm(self.index_wk(local_latents))
            local_indices = ops.deepseek_v41_rope_fp4_quant(
                local_indices.contiguous(), local_starts, rope_table, 32, False
            ).contiguous()
            local_keys = ops.deepseek_v41_rope_fp4_quant(
                local_latents.contiguous(), local_starts, rope_table, 16, True
            ).contiguous()
            all_keys, all_indices, packed_ag = _gather_packed_compressed(
                local_keys,
                local_indices,
                world=shard.world,
                count=shard.count,
                device=hidden.device,
            )
            ops.deepseek_v41_paged_scatter_commit(cache.key, table, all_keys, positions, 1)
            ops.deepseek_v41_paged_scatter_commit(cache.index, table, all_indices, positions, 1)
            published_keys = all_keys
            published_indices = all_indices
            if "LOCAL_COMPRESSOR_PUBLISH_R1" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("LOCAL_COMPRESSOR_PUBLISH_R1")
                logger.info(
                    f"V41_PY_LOCAL_COMPRESSOR_PUBLISH_ACTIVE layer={self.layer_id} "
                    f"ratio=1 local_rows={shard.width} compressed_rows={shard.count} packed_ag={int(packed_ag)}"
                )
        elif can_local_r2:
            assert shard is not None
            if cache.compressor_kv is None or cache.compressor_score is None:
                raise RuntimeError(f"DSV4.1 ratio-2 source layer {self.layer_id} has no pooling state")
            if self.compressor_kv_gate_bf16 is not None:
                local_proj = ops.deepseek_v4_gate_bf16_fp32(
                    hidden, self.compressor_kv_gate_bf16, None, "gemm_ops"
                )
                local_values, local_scores = local_proj.chunk(2, dim=1)
            else:
                hidden_fp32 = hidden.float()
                local_values = self.compressor_kv(hidden_fp32)
                local_scores = self.compressor_gate(hidden_fp32)
            local_values_v = local_values.narrow(0, 0, shard.valid).contiguous()
            local_scores_v = local_scores.narrow(0, 0, shard.valid).contiguous()
            local_latents, local_starts = ops.deepseek_v41_pair_pool(
                local_values_v,
                local_scores_v,
                swa,
                cache.compressor_kv,
                cache.compressor_score,
                start + shard.start,
                cache.swa.shape[1],
            )
            local_latents = self.compressor_norm(local_latents.to(dtype=hidden.dtype))
            local_indices = self.index_k_norm(self.index_wk(local_latents))
            local_indices = ops.deepseek_v41_rope_fp4_quant(
                local_indices.contiguous(), local_starts, rope_table, 32, False
            ).contiguous()
            local_keys = ops.deepseek_v41_rope_fp4_quant(
                local_latents.contiguous(), local_starts, rope_table, 16, True
            ).contiguous()
            half_w = shard.width // 2
            if local_keys.size(0) < half_w:
                pad_rows = half_w - local_keys.size(0)
                local_keys = torch.cat((local_keys, local_keys.new_zeros((pad_rows, local_keys.size(1)))), dim=0)
                local_indices = torch.cat(
                    (local_indices, local_indices.new_zeros((pad_rows, local_indices.size(1)))), dim=0
                )
            total_pairs = shard.count // 2
            all_keys, all_indices, packed_ag = _gather_packed_compressed(
                local_keys,
                local_indices,
                world=shard.world,
                count=total_pairs,
                device=hidden.device,
            )
            all_starts = torch.arange(total_pairs, dtype=torch.int64, device=hidden.device) * 2 + start
            ops.deepseek_v41_paged_scatter_commit(cache.key, table, all_keys, all_starts, 2)
            ops.deepseek_v41_paged_scatter_commit(cache.index, table, all_indices, all_starts, 2)
            published_keys = all_keys
            published_indices = all_indices
            if shard.count % 2 == 1:
                owner_local = shard.world - 1
                tail_pair = local_values_v.new_empty((2, local_values_v.size(1)))
                if shard.rank == owner_local:
                    tail_pair[0].copy_(local_values_v[last_valid - 1])
                    tail_pair[1].copy_(local_scores_v[last_valid - 1])
                communication.tp_broadcast(tail_pair, src_rank=owner_local)
                if shard.rank != owner_local:
                    ops.deepseek_v41_pair_pool(
                        tail_pair[0:1].contiguous(),
                        tail_pair[1:2].contiguous(),
                        swa,
                        cache.compressor_kv,
                        cache.compressor_score,
                        start + shard.count - 1,
                        cache.swa.shape[1],
                    )
            if "LOCAL_COMPRESSOR_PUBLISH_R2" not in _LOGGED_ATTN_MARKERS:
                _LOGGED_ATTN_MARKERS.add("LOCAL_COMPRESSOR_PUBLISH_R2")
                logger.info(
                    f"V41_PY_LOCAL_COMPRESSOR_PUBLISH_ACTIVE layer={self.layer_id} "
                    f"ratio=2 local_rows={shard.width} compressed_rows={total_pairs} packed_ag={int(packed_ag)}"
                )
        elif self.compress_ratio == 1:
            if projected is not None:
                latents, starts = projected, positions
            else:
                latents, starts = self.compressor_kv(hidden), positions
                if shard is not None:
                    latents = shard.gather(latents)
        else:
            if cache.compressor_kv is None or cache.compressor_score is None:
                raise RuntimeError(f"DSV4.1 ratio-2 source layer {self.layer_id} has no pooling state")
            if projected is not None:
                values, scores = projected.chunk(2, dim=1)
                values, scores = values.contiguous(), scores.contiguous()
            elif shard is not None and self.compressor_kv_gate_bf16 is not None:
                projected = ops.deepseek_v4_gate_bf16_fp32(hidden, self.compressor_kv_gate_bf16, None, "gemm_ops")
                # Collect complete rows before pooling pairs that may straddle a TP shard.
                values, scores = shard.gather(projected).chunk(2, dim=1)
                values, scores = values.contiguous(), scores.contiguous()
            else:
                hidden_fp32 = hidden.float()
                values = self.compressor_kv(hidden_fp32)
                scores = self.compressor_gate(hidden_fp32)
                if shard is not None:
                    values = shard.gather(values)
                    scores = shard.gather(scores)
            latents, starts = ops.deepseek_v41_pair_pool(
                values, scores, swa, cache.compressor_kv, cache.compressor_score, start, cache.swa.shape[1]
            )
        if not (can_local_r1 or can_local_r2) and latents.shape[0]:
            latents = self.compressor_norm(latents.to(dtype=hidden.dtype))
            indices = self.index_k_norm(self.index_wk(latents))
            indices = ops.deepseek_v41_rope_fp4_quant(indices.contiguous(), starts, rope_table, 32, False)
            keys = ops.deepseek_v41_rope_fp4_quant(latents.contiguous(), starts, rope_table, 16, True)
            if pending is None:
                ops.deepseek_v41_paged_scatter_commit(cache.key, table, keys, starts, self.compress_ratio)
                ops.deepseek_v41_paged_scatter_commit(cache.index, table, indices, starts, self.compress_ratio)
                published_keys = keys
                published_indices = indices
        committed = context // self.compress_ratio
        local.source_layer = self.layer_id
        local.topk = None
        local.keys = local.indices = None
        _clear_prefill_cache(local, clear_rows=True, clear_picks=True)
        if committed:
            if committed > table.shape[1] * cache.key.shape[1]:
                raise ValueError("DSV4.1 compressed block table does not cover the full prefix")
            if (
                pending is None
                and start == 0
                and published_keys is not None
                and published_indices is not None
                and published_keys.shape[0] == committed
                and published_indices.shape[0] == committed
                and hidden.device.type == "musa"
            ):
                local.keys = published_keys.contiguous()
                if read_index:
                    local.indices = published_indices.contiguous()
            else:
                # A tree branch owns only its tail. Do not publish speculative rows into shared pages.
                ratio = self.compress_ratio
                prefix = committed if pending is None else start // ratio
                visible = positions.new_full((1,), prefix)
                gather_rows = prefix
                capacity = committed
                local.keys = ops.deepseek_v41_paged_gather(cache.key, table, gather_rows, visible, capacity)
                # Only the scoring ranks need the prefix. All ranks still stage their own tail.
                if read_index:
                    local.indices = ops.deepseek_v41_paged_gather(cache.index, table, gather_rows, visible, capacity)
                if pending is not None and prefix < committed:
                    if starts.numel() != committed - prefix:
                        raise RuntimeError("DSV4.1 compressed tail does not match the completed groups")
                    local.keys[prefix:].copy_(keys)
                    local.indices[prefix:].copy_(indices)
                    ready = range(ratio - start % ratio, context - start + 1, ratio)
                    pending.append((Dsv41CompressedScatter(cache.key, table, starts, ratio, ready), keys))
                    pending.append((Dsv41CompressedScatter(cache.index, table, starts, ratio, ready), indices))
