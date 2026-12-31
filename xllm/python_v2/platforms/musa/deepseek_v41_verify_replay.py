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

"""Startup capture and replay of bounded DSV4.1 DSpark target batches."""

from __future__ import annotations

import os
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import torch

from scripts.logger import logger
from xllm.python_v2.model_executor.forward_context import ForwardContext, get_forward_context, set_forward_context
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.platforms.musa.deepseek_v41_verify_commit import (
    StagedCompressedLayer,
    StagedSwaLayer,
    UnifiedGraphCommitState,
    build_compressed_layer_meta,
    build_park_layer_meta,
    build_swa_layer_meta,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_tree import Dsv41TreeVerify
from xllm.python_v2.platforms.musa.models.deepseek_v41_engram import StagedEngramHistory

if TYPE_CHECKING:
    from xllm.python_v2.platforms.musa.models.deepseek_v41 import DeepseekV41ForCausalLM

_EP_IPC_CALLS: ContextVar[int | None] = ContextVar("b4q6_ep_ipc_calls", default=None)
_STARTUP_CAPTURE = ContextVar("dsv41_q6_startup_capture", default=False)
_QUERY_WIDTH = 6
# Dual-layer contract: max supported graph batch is 64, while default startup
# warmup stays 16 unless XLLM_DSV41_PRECAPTURE_DP1_BUCKETS opts higher.
# Downstream attention/MoE/Engram/DSpark fast paths support up to 384 rows
# (b=64 / 384 verify rows, 320 draft rows); note narrower sub-limits:
# - w4a8.cu kMaxRoutes=1024 caps decode_ragged_prep_atomic_kernel at rows=170
#   for topk=6 (b=28); higher batches take chunked w9z_decode_ragged_prep_kernel.
# - AOT SQMMA dense kernels remain guarded at <=256 rows and fall back cleanly
#   to FP8 dense / F.linear above 256 rows.
_MAX_BATCH = 64
_Q6_PAD_TO_CAPTURED_BUCKET = os.getenv("XLLM_DSV41_Q6_PAD_TO_CAPTURED_BUCKET", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_DEFAULT_HIGH_CONC_BUCKETS: tuple[int, ...] = (
    *range(1, 17),
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
)
_CLEAN_UNIFIED_CAPACITIES: tuple[int, ...] = (
    512,
    3072,
    4096,
    12288,
    16384,
    21504,
    24576,
    28672,
    32768,
    41216,
)
_LONG_UNIFIED_CAPACITIES: tuple[int, ...] = (
    65536,
    114688,
    163840,
)
_ALL_UNIFIED_CAPACITIES: tuple[int, ...] = _CLEAN_UNIFIED_CAPACITIES + _LONG_UNIFIED_CAPACITIES
_UNIFIED_CAPACITY = _LONG_UNIFIED_CAPACITIES[-1]
_ENGRAM_DECODE_PARALLEL = os.getenv("XLLM_DSV41_ENGRAM_DECODE_PARALLEL", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_CACHED_DSV41_OPS: object | None = None


def _dsv41_ops() -> object:
    global _CACHED_DSV41_OPS
    if _CACHED_DSV41_OPS is None:
        from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

        _CACHED_DSV41_OPS = ops
    return _CACHED_DSV41_OPS


def _parse_csv_ints(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return ()
    values: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part)
        except ValueError:
            continue
        if val > 0:
            values.append(val)
    return tuple(sorted(set(values)))


def _active_unified_capacities() -> tuple[int, ...]:
    return _ALL_UNIFIED_CAPACITIES


def _parse_bucket_ints(raw: str | None, batch_limit: int) -> tuple[int, ...]:
    """Mirror profile_manager.cpp XLLM_DSV41_PRECAPTURE_DP1_BUCKETS parsing."""
    if not raw or batch_limit <= 0:
        return ()
    values: list[int] = []
    idx = 0
    length = len(raw)
    while idx < length:
        while idx < length and raw[idx] in (",", " ", "\t"):
            idx += 1
        if idx >= length:
            break
        start = idx
        if raw[idx] in ("+", "-"):
            idx += 1
        digits_start = idx
        while idx < length and "0" <= raw[idx] <= "9":
            idx += 1
        if idx == digits_start:
            break
        val = int(raw[start:idx], 10)
        if 1 <= val <= batch_limit:
            values.append(val)
    return tuple(sorted(set(values)))


def _default_q6_max_entries() -> int:
    raw_override = os.getenv("XLLM_DSV41_DECODE_GRAPH_MAX_ENTRIES", "").strip()
    if raw_override:
        try:
            parsed = int(raw_override, 10)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    valid_buckets = _parse_bucket_ints(os.getenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS"), _MAX_BATCH)
    if valid_buckets and max(valid_buckets) > 16:
        base_caps = _parse_csv_ints(os.getenv("XLLM_DSV41_PRECAPTURE_DP1_CAPS"))
        active_set = set(_active_unified_capacities())
        cap_count = len([c for c in base_caps if c in active_set]) or len(
            [c for c in _active_unified_capacities() if c <= 41216]
        )
        needed = len(valid_buckets) * cap_count + 17
        return max(384, needed)
    return 256


def _startup_precapture_capacities(batch: int | None = None) -> tuple[int, ...]:
    active = _active_unified_capacities()
    raw_caps = _parse_csv_ints(os.getenv("XLLM_DSV41_PRECAPTURE_DP1_CAPS"))
    if raw_caps:
        active_set = set(active)
        filtered = tuple(cap for cap in raw_caps if cap in active_set)
        base = filtered if filtered else tuple(cap for cap in active if cap <= 41216)
    else:
        # Keep 114K+ long buckets lazy so startup precapture cost stays bounded.
        base = tuple(cap for cap in active if cap <= 41216)
    if batch == 1:
        extra = tuple(cap for cap in (65536, 114688) if cap in active and cap not in base)
        if extra:
            return base + extra
    elif batch is not None and 2 <= batch <= 16 and 65536 in active and 65536 not in base:
        return base + (65536,)
    return base


GraphKey = tuple[int, int]
GraphOutput = torch.Tensor | tuple[torch.Tensor, torch.Tensor] | V2ModelOutput



@contextmanager
def allow_startup_q6_capture() -> Iterator[None]:
    token = _STARTUP_CAPTURE.set(True)
    try:
        yield
    finally:
        _STARTUP_CAPTURE.reset(token)


def reduce_moe_ep(value: torch.Tensor) -> None:
    count = _EP_IPC_CALLS.get()
    if count is None:
        from xllm.python_v2.platforms.musa.ops.distributed.communication import moe_ep_all_reduce

        moe_ep_all_reduce(value)
        return
    import xllm_runtime

    xllm_runtime.dsv41_b4q6_moe_ep_ipc_sum(value)
    _EP_IPC_CALLS.set(count + 1)


def fused_attn_ar_mhc_post_norm(
    partial: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_comb: torch.Tensor,
    h_pre: torch.Tensor | None,
    norm_w: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Run 1-barrier TP all-reduce fused with mHC post-update and optional next RMSNorm."""
    try:
        import xllm_runtime
    except ImportError:
        return None
    fn = getattr(xllm_runtime, "dsv41_allreduce_mhc_post_norm", None)
    if fn is None:
        return None
    return fn(partial, None, residual, h_post, h_comb, h_pre, norm_w, eps)


def fused_w4a8_combine_ar_mhc_max_rows(hidden_size: int) -> int:
    """Return the active C++ fused W4A8+AR+mHC row cap, or 0 if unavailable."""
    if hidden_size <= 0:
        return 0
    try:
        import xllm_runtime
    except ImportError:
        return 0
    if getattr(xllm_runtime, "dsv41_w4a8_combine_ar_mhc", None) is None:
        return 0
    fn = getattr(xllm_runtime, "dsv41_w4a8_combine_ar_mhc_max_rows", None)
    if fn is None:
        return 0
    return max(0, int(fn(hidden_size)))


def fused_w4a8_combine_ar_mhc(
    expert_output: torch.Tensor,
    expert_ids: torch.Tensor,
    route_rows: torch.Tensor,
    route_weights: torch.Tensor,
    first_expert: int,
    opt_addend: torch.Tensor | None,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_comb: torch.Tensor,
    h_pre: torch.Tensor | None,
    norm_w: torch.Tensor | None,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor | None] | None:
    """Run 1-barrier W4A8 combine + shared add + EP all-reduce + mHC + optional next RMSNorm."""
    try:
        import xllm_runtime
    except ImportError:
        return None
    fn = getattr(xllm_runtime, "dsv41_w4a8_combine_ar_mhc", None)
    if fn is None:
        return None
    result = fn(
        expert_output,
        expert_ids,
        route_rows,
        route_weights,
        first_expert,
        opt_addend,
        residual,
        h_post,
        h_comb,
        h_pre,
        norm_w,
        eps,
    )
    if result is not None:
        count = _EP_IPC_CALLS.get()
        if count is not None:
            _EP_IPC_CALLS.set(count + 1)
    return result


@contextmanager
def _ep_ipc(expected: int | None) -> Iterator[None]:
    token = _EP_IPC_CALLS.set(0 if expected is not None else None)
    try:
        yield
        if expected is not None and _EP_IPC_CALLS.get() != expected:
            raise RuntimeError(f"Fixed B4/Q6 expected {expected} IPC sums, observed {_EP_IPC_CALLS.get()}")
    finally:
        _EP_IPC_CALLS.reset(token)


@dataclass(frozen=True)
class PreparedEngram:
    """Device inputs for one static verify graph, refreshed outside capture."""

    rows: dict[int, torch.Tensor]
    active: torch.Tensor
    stacked: torch.Tensor | None = None
    hashes_buf: torch.Tensor | None = None
    mapped_buf: torch.Tensor | None = None
    slots_buf: torch.Tensor | None = None
    ready_flags: torch.Tensor | None = None
    expected_seq: torch.Tensor | None = None

    @staticmethod
    def _can_use_cpp_lut(
        model: DeepseekV41ForCausalLM, tokens: torch.Tensor, context: DeepseekV41AttentionStep
    ) -> bool:
        engram = model.model.engram
        model_device = getattr(model, "device", None)
        return (
            engram is not None
            and context.tree is not None
            and tokens.device.type == "musa"
            and isinstance(model_device, torch.device)
            and model_device.type == "musa"
            and engram._tp_size == 8
            and 0 < tokens.numel() <= engram._shard_limit
            and len(engram._layer_ids) == 2
            and hasattr(torch.ops, "xllm_ops")
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_cpu_lut_gather_2layers")
        )

    @classmethod
    def prepare(
        cls,
        model: DeepseekV41ForCausalLM,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        context: DeepseekV41AttentionStep,
    ) -> PreparedEngram:
        prepared, _ = cls._prepare_with_history(model, tokens, positions, context, stage_in_journal=True)
        return prepared

    @classmethod
    def _prepare_with_history(
        cls,
        model: DeepseekV41ForCausalLM,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        context: DeepseekV41AttentionStep,
        *,
        stage_in_journal: bool,
    ) -> tuple[PreparedEngram, StagedEngramHistory | None]:
        engram = model.model.engram
        if engram is None:
            raise RuntimeError("Expected the 1017 Engram weights")
        use_cpp_lut = cls._can_use_cpp_lut(model, tokens, context)
        step = engram.prepare(
            tokens,
            positions,
            context,
            stage_in_journal=stage_in_journal,
            keep_device_hashes=use_cpp_lut,
        )
        if use_cpp_lut:
            from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

            l0, l1 = engram._layer_ids
            t0, t1 = engram._tables[0], engram._tables[1]
            local_cols = engram._local_heads * engram._head_dim
            if step.gathered is not None:
                out0, out1 = step.gathered
                stacked = torch.stack((out0, out1), dim=0)
            else:
                stacked = torch.empty((2, tokens.numel(), local_cols), dtype=torch.bfloat16, device=model.device)
                out0 = stacked[0]
                out1 = stacked[1]
                ops.deepseek_v41_engram_cpu_lut_gather_2layers(
                    step.hashes, t0.rows, t0.scales, t0.row_start, t1.rows, t1.scales, t1.row_start, out0, out1
                )
            staged_history = step.staged_history
            hashes_buf = step.hashes.contiguous() if staged_history is not None else None
            mapped_buf = staged_history.mapped.contiguous() if staged_history is not None else None
            slots_buf = staged_history.slots.contiguous() if staged_history is not None else None
            if staged_history is not None and mapped_buf is not None and slots_buf is not None:
                staged_history = StagedEngramHistory(staged_history.history, slots_buf, mapped_buf)
            ready_flags: torch.Tensor | None = None
            expected_seq: torch.Tensor | None = None
            if (
                hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_wait_ready")
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_decode_prepare_async_start")
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_decode_prepare_async_finish")
            ):
                ready_flags = torch.zeros((2,), dtype=torch.int32, device=model.device)
                expected_seq = torch.zeros((1,), dtype=torch.int32, device=model.device)
            return (
                cls(
                    {l0: out0, l1: out1},
                    step.active,
                    stacked=stacked,
                    hashes_buf=hashes_buf,
                    mapped_buf=mapped_buf,
                    slots_buf=slots_buf,
                    ready_flags=ready_flags,
                    expected_seq=expected_seq,
                ),
                staged_history,
            )

        from xllm.python_v2.platforms.musa.ops.distributed.communication import tp_all_gather

        rows = {}
        for layer, index in engram._layer_index.items():
            embedding = engram._tables[index].gather(step.hashes.select(1, index)).pin_memory()
            value = embedding.to(model.device, non_blocking=True)
            if engram._tp_size > 1 and not 0 < tokens.numel() <= engram._shard_limit:
                value = tp_all_gather(value, dim=1, world_size=engram._tp_size)
            rows[layer] = value
        return cls(rows, step.active), step.staged_history

    def replay_prepare(
        self,
        model: DeepseekV41ForCausalLM,
        tokens: torch.Tensor,
        dst_tokens: torch.Tensor,
        positions: torch.Tensor,
        dst_positions: torch.Tensor,
        destination: DeepseekV41AttentionStep,
        source: DeepseekV41AttentionStep,
        prev_cols: dict[int, int] | None,
        *,
        stage_in_journal: bool,
        fuse_branch_a_history: bool,
    ) -> tuple[StagedEngramHistory, dict[int, int], bool] | None:
        engram = model.model.engram
        if (
            engram is None
            or stage_in_journal
            or not self._can_use_cpp_lut(model, tokens, source)
            or self.hashes_buf is None
            or self.mapped_buf is None
            or self.slots_buf is None
            or self.hashes_buf.size(0) != tokens.numel()
            or not hasattr(torch.ops.xllm_ops, "deepseek_v41_w6r_q6_replay_prepare")
            or source.compressed_tables.keys() != destination.compressed_tables.keys()
            or any(k not in (1, 2) for k in source.compressed_tables)
        ):
            return None
        if not engram._tables:
            raise RuntimeError("Load DSV4.1 Engram weights before executing requests")
        widths = source.query_lengths
        flat_positions = positions[0] if positions.ndim == 2 and positions.shape[0] == 1 else positions
        if (
            not widths
            or tokens.ndim != 1
            or flat_positions.shape != tokens.shape
            or tokens.numel() != sum(widths)
        ):
            raise ValueError("Engram requires flat token IDs and matching packed logical positions")
        src_swa = source.swa_table
        dst_swa = destination.swa_table
        if dst_swa.size(1) < src_swa.size(1):
            raise ValueError("Current Q6 page table exceeds graph capacity")
        src_c1 = source.compressed_tables.get(1)
        dst_c1 = destination.compressed_tables.get(1)
        if src_c1 is not None and (dst_c1 is None or dst_c1.size(1) < src_c1.size(1)):
            raise ValueError("Current Q6 page table exceeds graph capacity")
        src_c2 = source.compressed_tables.get(2)
        dst_c2 = destination.compressed_tables.get(2)
        if src_c2 is not None and (dst_c2 is None or dst_c2.size(1) < src_c2.size(1)):
            raise ValueError("Current Q6 page table exceeds graph capacity")

        lookback = source.engram_lookback_token_ids
        lookback_positions = source.engram_lookback_positions
        if lookback is not None and (
            lookback.shape != (len(widths), engram._depth)
            or lookback_positions is None
            or lookback_positions.shape != (len(widths),)
        ):
            raise ValueError("Engram needs one scheduler lookback row and start position per request")

        from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

        history = engram._ensure_history(source)
        l0, l1 = engram._layer_ids
        t0, t1 = engram._tables[0], engram._tables[1]
        page_size = source.caches[0].swa.shape[1]
        prev_swa = dst_swa.size(1) if prev_cols is None else prev_cols.get(0, dst_swa.size(1))
        prev_c1 = (
            (dst_c1.size(1) if prev_cols is None else prev_cols.get(1, dst_c1.size(1)))
            if dst_c1 is not None
            else 0
        )
        prev_c2 = (
            (dst_c2.size(1) if prev_cols is None else prev_cols.get(2, dst_c2.size(1)))
            if dst_c2 is not None
            else 0
        )
        do_fuse_hist = fuse_branch_a_history and (src_swa.size(1) * page_size >= 16) and history.is_contiguous()
        ops.deepseek_v41_w6r_q6_replay_prepare(
            tokens,
            dst_tokens,
            flat_positions,
            dst_positions,
            src_swa,
            dst_swa,
            prev_swa,
            src_c1,
            dst_c1,
            prev_c1,
            src_c2,
            dst_c2,
            prev_c2,
            history,
            engram._token_map,
            engram._multipliers,
            engram._primes,
            engram._offsets,
            lookback,
            lookback_positions,
            engram._pad_id,
            engram._head_start,
            page_size,
            t0.rows,
            t0.scales,
            t0.row_start,
            t1.rows,
            t1.scales,
            t1.row_start,
            self.hashes_buf,
            self.active,
            self.mapped_buf,
            self.slots_buf,
            self.rows[l0],
            self.rows[l1],
            do_fuse_hist,
        )
        new_cols: dict[int, int] = {0: src_swa.size(1)}
        if src_c1 is not None:
            new_cols[1] = src_c1.size(1)
        if src_c2 is not None:
            new_cols[2] = src_c2.size(1)
        return StagedEngramHistory(history, self.slots_buf, self.mapped_buf), new_cols, do_fuse_hist

    def replay_prepare_async_start(
        self,
        model: DeepseekV41ForCausalLM,
        tokens: torch.Tensor,
        dst_tokens: torch.Tensor,
        positions: torch.Tensor,
        dst_positions: torch.Tensor,
        destination: DeepseekV41AttentionStep,
        source: DeepseekV41AttentionStep,
        prev_cols: dict[int, int] | None,
        *,
        stage_in_journal: bool,
        fuse_branch_a_history: bool,
    ) -> tuple[StagedEngramHistory, dict[int, int], bool] | None:
        engram = model.model.engram
        if (
            engram is None
            or stage_in_journal
            or self.ready_flags is None
            or self.expected_seq is None
            or not self._can_use_cpp_lut(model, tokens, source)
            or self.hashes_buf is None
            or self.mapped_buf is None
            or self.slots_buf is None
            or self.hashes_buf.size(0) != tokens.numel()
            or not hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_decode_prepare_async_start")
            or not hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_decode_prepare_async_finish")
            or source.compressed_tables.keys() != destination.compressed_tables.keys()
            or any(k not in (1, 2) for k in source.compressed_tables)
        ):
            return None
        if not engram._tables:
            raise RuntimeError("Load DSV4.1 Engram weights before executing requests")
        widths = source.query_lengths
        flat_positions = positions[0] if positions.ndim == 2 and positions.shape[0] == 1 else positions
        if (
            not widths
            or tokens.ndim != 1
            or flat_positions.shape != tokens.shape
            or tokens.numel() != sum(widths)
        ):
            raise ValueError("Engram requires flat token IDs and matching packed logical positions")
        src_swa = source.swa_table
        dst_swa = destination.swa_table
        if dst_swa.size(1) < src_swa.size(1):
            raise ValueError("Current Q6 page table exceeds graph capacity")
        src_c1 = source.compressed_tables.get(1)
        dst_c1 = destination.compressed_tables.get(1)
        if src_c1 is not None and (dst_c1 is None or dst_c1.size(1) < src_c1.size(1)):
            raise ValueError("Current Q6 page table exceeds graph capacity")
        src_c2 = source.compressed_tables.get(2)
        dst_c2 = destination.compressed_tables.get(2)
        if src_c2 is not None and (dst_c2 is None or dst_c2.size(1) < src_c2.size(1)):
            raise ValueError("Current Q6 page table exceeds graph capacity")
        lookback = source.engram_lookback_token_ids
        lookback_positions = source.engram_lookback_positions
        if lookback is not None and (
            lookback.shape != (len(widths), engram._depth)
            or lookback_positions is None
            or lookback_positions.shape != (len(widths),)
        ):
            raise ValueError("Engram needs one scheduler lookback row and start position per request")

        ops = _dsv41_ops()

        history = engram._ensure_history(source)
        page_size = source.caches[0].swa.shape[1]
        prev_swa = dst_swa.size(1) if prev_cols is None else prev_cols.get(0, dst_swa.size(1))
        prev_c1 = (
            (dst_c1.size(1) if prev_cols is None else prev_cols.get(1, dst_c1.size(1)))
            if dst_c1 is not None
            else 0
        )
        prev_c2 = (
            (dst_c2.size(1) if prev_cols is None else prev_cols.get(2, dst_c2.size(1)))
            if dst_c2 is not None
            else 0
        )
        do_fuse_hist = fuse_branch_a_history and (src_swa.size(1) * page_size >= 16) and history.is_contiguous()
        ops.deepseek_v41_engram_decode_prepare_async_start(
            tokens,
            dst_tokens,
            flat_positions,
            dst_positions,
            src_swa,
            dst_swa,
            prev_swa,
            src_c1,
            dst_c1,
            prev_c1,
            src_c2,
            dst_c2,
            prev_c2,
            history,
            engram._token_map,
            engram._multipliers,
            engram._primes,
            engram._offsets,
            lookback,
            lookback_positions,
            engram._pad_id,
            engram._head_start,
            page_size,
            self.hashes_buf,
            self.active,
            self.mapped_buf,
            self.slots_buf,
            self.expected_seq,
            do_fuse_hist,
        )
        new_cols: dict[int, int] = {0: src_swa.size(1)}
        if src_c1 is not None:
            new_cols[1] = src_c1.size(1)
        if src_c2 is not None:
            new_cols[2] = src_c2.size(1)
        return StagedEngramHistory(history, self.slots_buf, self.mapped_buf), new_cols, do_fuse_hist

    def replay_prepare_async_finish(self, model: DeepseekV41ForCausalLM) -> None:
        engram = model.model.engram
        if engram is None or self.ready_flags is None:
            raise RuntimeError("Async Q6 Engram finish requires active Engram state and ready flags")
        ops = _dsv41_ops()

        l0, l1 = engram._layer_ids
        t0, t1 = engram._tables[0], engram._tables[1]
        ops.deepseek_v41_engram_decode_prepare_async_finish(
            t0.rows,
            t0.scales,
            t0.row_start,
            t1.rows,
            t1.scales,
            t1.row_start,
            self.rows[l0],
            self.rows[l1],
            self.ready_flags,
            enable_decode_parallel=_ENGRAM_DECODE_PARALLEL or bool(getattr(engram, "_is_pd_decode", False)),
        )

    def replay_prepare_async_abort(self, model: DeepseekV41ForCausalLM) -> None:
        del model
        if self.expected_seq is None:
            return
        from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops

        ops.deepseek_v41_engram_decode_prepare_async_abort(self.expected_seq)

    def _update(self, source: PreparedEngram) -> None:
        self.active.copy_(source.active)
        for index, value in self.rows.items():
            value.copy_(source.rows[index])


def _capture_verify_graph(
    model: DeepseekV41ForCausalLM, tokens: torch.Tensor, positions: torch.Tensor,
    context: DeepseekV41AttentionStep, engram: PreparedEngram, use_ep_ipc: bool, capacity: int,
    *, shard_indexer: bool = False,
    include_greedy_head: bool = False,
    include_local_logits: bool = False,
    shared_local_logits: torch.Tensor | None = None,
    pool: object | None = None,
    stream: object | None = None,
) -> tuple[object, object, GraphOutput, tuple[StagedSwaLayer, ...], tuple[StagedCompressedLayer, ...], bool, bool]:
    import xllm_runtime

    if context.tree is None:
        raise ValueError("Static graph verification must use the tree path")
    context.tree.journal._pending.clear()
    graph_capacity = VerifyGraphCapacity(capacity, shard_indexer=use_ep_ipc and shard_indexer)
    forward = ForwardContext({
        DeepseekV41AttentionStep: context,
        PreparedEngram: engram,
        VerifyGraphCapacity: graph_capacity,
    })
    if stream is None:
        stream = torch.musa.Stream()
    caller = torch.musa.current_stream()
    stream.wait_stream(caller)
    graph = torch.musa.MUSAGraph()
    with torch.musa.stream(stream):
        stream.synchronize()
        index = model.device.index if model.device.index is not None else torch.musa.current_device()
        with xllm_runtime.DeviceCaptureGuard(index):
            graph_ctx = (
                torch.musa.graph(graph, pool=pool, stream=stream, capture_error_mode="relaxed")
                if pool is not None
                else torch.musa.graph(graph, stream=stream, capture_error_mode="relaxed")
            )
            with (
                _ep_ipc(len(context.caches) if use_ep_ipc else None),
                graph_ctx,
                set_forward_context(forward),
            ):
                output = model.model(tokens, positions, model._rope_tables(), None, model.image_token_id)
                local_logits: torch.Tensor | None = None
                if include_greedy_head or include_local_logits:
                    hidden_out = output[0] if isinstance(output, tuple) else output
                    aux_out = output[1] if isinstance(output, tuple) else None
                    raw_local_logits = model.project_local_lm_head(hidden_out)
                    if (
                        include_local_logits
                        and shared_local_logits is not None
                        and shared_local_logits.shape == raw_local_logits.shape
                        and shared_local_logits.dtype == raw_local_logits.dtype
                    ):
                        shared_local_logits.copy_(raw_local_logits)
                        local_logits = shared_local_logits
                    else:
                        local_logits = raw_local_logits.contiguous()
                    greedy_tokens: torch.Tensor | None = None
                    if include_greedy_head:
                        greedy_tokens = model.project_greedy_tokens_from_local(local_logits)
                    if greedy_tokens is not None or include_local_logits:
                        output = V2ModelOutput(
                            hidden_states=hidden_out,
                            aux_hidden_states=aux_out,
                            precomputed_greedy_tokens=greedy_tokens,
                            precomputed_local_logits=local_logits if include_local_logits else None,
                        )
            if use_ep_ipc:
                stream.synchronize()
                xllm_runtime.finalize_dsv41_custom_allreduce_graphs()
    # Tree side indices and the grouped path tensors are allocated before
    # capture and referenced by address on every replay.
    graph._dsv41_capture_inputs = forward
    graph._dsv41_local_logits = local_logits
    caller.wait_stream(stream)
    swa_branch_a_fused = bool(graph_capacity.staged_swa) and (
        graph_capacity.swa_fused_layers == len(graph_capacity.staged_swa)
    )
    compressed_branch_a_fused = bool(graph_capacity.staged_compressed) and (
        graph_capacity.compressed_fused_layers == len(graph_capacity.staged_compressed)
    )
    return (
        graph,
        stream,
        output,
        tuple(graph_capacity.staged_swa),
        tuple(graph_capacity.staged_compressed),
        swa_branch_a_fused,
        compressed_branch_a_fused,
    )


@dataclass
class VerifyGraphCapacity:
    tokens: int
    shard_indexer: bool = False
    staged_swa: list[StagedSwaLayer] = field(default_factory=list, init=False)
    staged_compressed: list[StagedCompressedLayer] = field(default_factory=list, init=False)
    swa_fused_layers: int = field(default=0, init=False)
    compressed_fused_layers: int = field(default=0, init=False)
    source_tails: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict, init=False)
    packed_picks: torch.Tensor | None = field(default=None, init=False)
    compressed_write_rows: dict[int, torch.Tensor] = field(default_factory=dict, init=False)


@dataclass(slots=True)
class LiveVerifyGraph:
    tokens: torch.Tensor
    positions: torch.Tensor
    captured_step: DeepseekV41AttentionStep
    engram: PreparedEngram
    graph: object
    stream: object
    output: GraphOutput
    staged_swa: tuple[StagedSwaLayer, ...]
    staged_compressed: tuple[StagedCompressedLayer, ...]
    swa_layer_meta: torch.Tensor | None = None
    c1_layer_meta: torch.Tensor | None = None
    c2_layer_meta: torch.Tensor | None = None
    park_layer_meta: torch.Tensor | None = None
    last_table_cols: dict[int, int] | None = None
    swa_head_dim: int = 0
    c1_stride: int = 0
    c2_stride: int = 0
    park_stride: int = 0
    use_cpp_unified_commit: bool = False
    swa_branch_a_fused: bool = False
    compressed_branch_a_fused: bool = False
    local_logits: torch.Tensor | None = None
    replays: int = 0



class Dsv41Q6Graphs:
    """Graph inputs, output and cache addresses belong to one target worker."""

    def __init__(self, *, supported_device: bool) -> None:
        self.enabled = supported_device
        self.shard_indexer = self.enabled
        self.graph_greedy_head = self.enabled
        self.reuse_graph_logits = self.enabled
        self.max_entries = _default_q6_max_entries()
        self.entries: OrderedDict[GraphKey, LiveVerifyGraph] = OrderedDict()
        self._shared_local_logits: dict[int, torch.Tensor] = {}
        self._shared_local_logits_backing: torch.Tensor | None = None
        self._graph_pool: object | None = None
        self._graph_stream: object | None = None

    def evict_lru_before_capture(self) -> None:
        while len(self.entries) >= self.max_entries:
            _, evicted = self.entries.popitem(last=False)
            torch.musa.synchronize(evicted.tokens.device)
            evicted.graph.reset()

    def reset(self) -> None:
        if self.entries:
            device = next(iter(self.entries.values())).tokens.device
            torch.musa.synchronize(device)
            for entry in self.entries.values():
                entry.graph.reset()
            self.entries.clear()
        self._shared_local_logits.clear()
        self._shared_local_logits_backing = None
        self._graph_pool = None
        self._graph_stream = None


def _refresh_tables(
    destination: DeepseekV41AttentionStep,
    source: DeepseekV41AttentionStep,
    prev_cols: dict[int, int] | None = None,
) -> dict[int, int]:
    new_cols: dict[int, int] = {}
    for ratio, persistent, current in (
        (0, destination.swa_table, source.swa_table),
        *((ratio, destination.compressed_tables[ratio], table) for ratio, table in source.compressed_tables.items()),
    ):
        cols = current.size(1)
        if persistent.size(1) < cols:
            raise ValueError("Current Q6 page table exceeds graph capacity")
        if persistent.size(1) == cols:
            persistent.copy_(current)
        else:
            persistent[:, :cols].copy_(current)
            prev = persistent.size(1) if prev_cols is None else prev_cols.get(ratio, persistent.size(1))
            if cols < prev:
                persistent[:, cols:prev].fill_(-1)
        new_cols[ratio] = cols
    return new_cols



def _select_captured_capacity(
    entries: dict[GraphKey, LiveVerifyGraph],
    batch: int,
    max_context: int,
    min_columns: int,
    page_tokens: int,
) -> int | None:
    for cap in _active_unified_capacities():
        cols = (cap + page_tokens - 1) // page_tokens
        if max_context <= cap and min_columns <= cols and (batch, cap) in entries:
            return cap
    return None


def _select_target_capacity(
    max_context: int,
    min_columns: int,
    page_tokens: int,
) -> int | None:
    for cap in _active_unified_capacities():
        cols = (cap + page_tokens - 1) // page_tokens
        if max_context <= cap and min_columns <= cols:
            return cap
    return None


def _select_padded_captured_bucket(
    entries: dict[GraphKey, LiveVerifyGraph],
    real_batch: int,
    max_context: int,
    min_columns: int,
    page_tokens: int,
) -> tuple[int, int] | None:
    """Find the smallest already-captured larger batch bucket covering the step."""
    target_cap = _select_target_capacity(max_context, min_columns, page_tokens)
    if target_cap is None:
        return None
    best_exact_cap: int | None = None
    best_any: tuple[int, int] | None = None
    for cand_batch, cand_cap in entries:
        if not (real_batch < cand_batch <= _MAX_BATCH):
            continue
        if cand_cap == target_cap:
            if best_exact_cap is None or cand_batch < best_exact_cap:
                best_exact_cap = cand_batch
            continue
        cols = (cand_cap + page_tokens - 1) // page_tokens
        if max_context <= cand_cap and min_columns <= cols:
            if best_any is None or (cand_batch, cand_cap) < best_any:
                best_any = (cand_batch, cand_cap)
    if best_exact_cap is not None:
        return best_exact_cap, target_cap
    return best_any


def _snap_capture_batch(real_batch: int) -> int:
    if real_batch <= 16:
        return real_batch
    configured = _parse_bucket_ints(os.getenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS"), _MAX_BATCH)
    schedule = configured if configured else _DEFAULT_HIGH_CONC_BUCKETS
    for bucket in schedule:
        if bucket >= real_batch:
            return bucket
    return min(_MAX_BATCH, ((real_batch + 3) // 4) * 4)


def _pad_q6_replay_inputs(
    tokens: torch.Tensor,
    positions: torch.Tensor,
    state: DeepseekV41AttentionStep,
    real_batch: int,
    bucket_batch: int,
) -> tuple[torch.Tensor, torch.Tensor, DeepseekV41AttentionStep]:
    """Pad tail requests onto reserved padding block 0 so real KV/SWA/Engram slots stay untouched."""
    pad_reqs = bucket_batch - real_batch
    pad_toks = pad_reqs * _QUERY_WIDTH
    padded_tokens = torch.cat((tokens, tokens.new_zeros((pad_toks,))), dim=0)
    pad_pos_unit = torch.arange(_QUERY_WIDTH, dtype=positions.dtype, device=positions.device)
    padded_positions = torch.cat((positions, pad_pos_unit.repeat(pad_reqs)), dim=0)
    padded_swa = torch.cat(
        (state.swa_table, state.swa_table.new_zeros((pad_reqs, state.swa_table.size(1)))),
        dim=0,
    )
    padded_comp = {
        ratio: torch.cat((table, table.new_zeros((pad_reqs, table.size(1)))), dim=0)
        for ratio, table in state.compressed_tables.items()
    }
    lb_ids = state.engram_lookback_token_ids
    lb_pos = state.engram_lookback_positions
    if lb_ids is not None:
        lb_ids = torch.cat((lb_ids, lb_ids.new_zeros((pad_reqs, lb_ids.size(1)))), dim=0)
    if lb_pos is not None:
        lb_pos = torch.cat((lb_pos, lb_pos.new_zeros((pad_reqs,))), dim=0)
    assert state.tree is not None
    padded_tree = Dsv41TreeVerify(
        tuple(state.tree.journal.request_ids) + tuple(f"__pad_{idx}__" for idx in range(pad_reqs)),
        padded_positions,
        tuple(state.tree.starts) + (0,) * pad_reqs,
        (_QUERY_WIDTH,) * bucket_batch,
    )
    padded_state = replace(
        state,
        swa_table=padded_swa,
        compressed_tables=padded_comp,
        query_lengths=(_QUERY_WIDTH,) * bucket_batch,
        context_lengths=tuple(state.context_lengths) + (_QUERY_WIDTH,) * pad_reqs,
        tree=padded_tree,
        engram_lookback_token_ids=lb_ids,
        engram_lookback_positions=lb_pos,
    )
    return padded_tokens, padded_positions, padded_state


def _slice_graph_output(output: GraphOutput, real_rows: int) -> GraphOutput:
    if isinstance(output, V2ModelOutput):
        return V2ModelOutput(
            hidden_states=output.hidden_states.narrow(0, 0, real_rows),
            aux_hidden_states=(
                output.aux_hidden_states.narrow(0, 0, real_rows)
                if output.aux_hidden_states is not None
                else None
            ),
            precomputed_greedy_tokens=(
                output.precomputed_greedy_tokens.narrow(0, 0, real_rows)
                if output.precomputed_greedy_tokens is not None
                else None
            ),
            precomputed_local_logits=(
                output.precomputed_local_logits.narrow(0, 0, real_rows)
                if output.precomputed_local_logits is not None
                else None
            ),
        )
    if isinstance(output, tuple):
        return tuple(
            item.narrow(0, 0, real_rows) if isinstance(item, torch.Tensor) else item
            for item in output
        )
    return output.narrow(0, 0, real_rows)


def _capture_bucket(
    model: DeepseekV41ForCausalLM,
    graphs: Dsv41Q6Graphs,
    tokens: torch.Tensor,
    positions: torch.Tensor,
    state: DeepseekV41AttentionStep,
    tables: dict[int, torch.Tensor],
    batch: int,
    capacity: int,
    columns: int,
    *,
    stage_engram_in_journal: bool,
    caller: object,
) -> tuple[LiveVerifyGraph, StagedEngramHistory | None]:
    started = time.perf_counter() if model.cfg.tp_rank == 0 else 0.0
    prepared, staged_engram = PreparedEngram._prepare_with_history(
        model, tokens, positions, state, stage_in_journal=stage_engram_in_journal
    )
    persistent_token = tokens.clone()
    persistent_positions = positions.clone()
    # Pure-SWA tree paged read requires swa_table.size(1) * page_size >= window (1024) + 6.
    min_swa_cols = (1024 + 6 + state.caches[0].swa.size(1) - 1) // state.caches[0].swa.size(1)
    static_tables = {
        ratio: table.new_full(
            (batch, max(columns, min_swa_cols) if ratio == 0 else max(columns, table.size(1))),
            -1,
        )
        for ratio, table in tables.items()
    }
    static_tree = Dsv41TreeVerify(
        state.tree.journal.request_ids,
        persistent_positions,
        state.tree.starts,
        (6,) * batch,
    )
    persistent = replace(
        state,
        swa_table=static_tables[0],
        compressed_tables={ratio: table for ratio, table in static_tables.items() if ratio},
        context_lengths=state.context_lengths,
        tree=static_tree,
        sampling=None,
        is_graph_warmup=False,
    )
    last_table_cols = _refresh_tables(persistent, state, prev_cols={ratio: 0 for ratio in tables})
    shard_indexer = graphs.shard_indexer
    forward = ForwardContext({
        DeepseekV41AttentionStep: persistent,
        PreparedEngram: prepared,
        VerifyGraphCapacity: VerifyGraphCapacity(capacity, shard_indexer=shard_indexer),
    })
    with _ep_ipc(len(persistent.caches)), set_forward_context(forward):
        warm_out = model.model(
            persistent_token, persistent_positions, model._rope_tables(), None, model.image_token_id
        )
        if graphs.graph_greedy_head or graphs.reuse_graph_logits:
            warm_hidden = warm_out[0] if isinstance(warm_out, tuple) else warm_out
            warm_local = model.project_local_lm_head(warm_hidden).contiguous()
            if graphs.graph_greedy_head:
                model.project_greedy_tokens_from_local(warm_local)
    caller.synchronize()
    if hasattr(torch.musa, "empty_cache"):
        torch.musa.empty_cache()
    if graphs._graph_stream is None and hasattr(torch.musa, "Stream"):
        graphs._graph_stream = torch.musa.Stream()
    if graphs._graph_pool is None and hasattr(torch.musa, "graph_pool_handle"):
        graphs._graph_pool = torch.musa.graph_pool_handle()
    graphs.evict_lru_before_capture()
    shared_logits: torch.Tensor | None = None
    if graphs.reuse_graph_logits and hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        shared_logits = graphs._shared_local_logits.get(batch)
        if shared_logits is None:
            vocab_local = int(model.lm_head.weight.size(0))
            max_rows = max(_MAX_BATCH * _QUERY_WIDTH, persistent_token.numel())
            backing = graphs._shared_local_logits_backing
            if (
                backing is None
                or backing.size(0) < max_rows
                or backing.size(1) != vocab_local
                or backing.dtype != model.lm_head.weight.dtype
                or backing.device != persistent_token.device
            ):
                backing = torch.zeros(
                    (max_rows, vocab_local),
                    dtype=model.lm_head.weight.dtype,
                    device=persistent_token.device,
                )
                graphs._shared_local_logits_backing = backing
            shared_logits = backing.narrow(0, 0, persistent_token.numel())
            graphs._shared_local_logits[batch] = shared_logits
    graph, stream, output, staged_swa, staged_compressed, swa_branch_a_fused, compressed_branch_a_fused = (
        _capture_verify_graph(
            model,
            persistent_token,
            persistent_positions,
            persistent,
            prepared,
            True,
            capacity,
            shard_indexer=shard_indexer,
            include_greedy_head=graphs.graph_greedy_head,
            include_local_logits=graphs.reuse_graph_logits,
            shared_local_logits=shared_logits,
            pool=graphs._graph_pool,
            stream=graphs._graph_stream,
        )
    )
    if shard_indexer and model.cfg.tp_rank == 0:
        logger.info(f"DSV41_Q6_INDEXER_SHARD_CAPTURE {batch=} depth=unified {capacity=}")
    swa_meta = build_swa_layer_meta(staged_swa)
    c1_meta = build_compressed_layer_meta(staged_compressed, ratio=1)
    c2_meta = build_compressed_layer_meta(staged_compressed, ratio=2)
    park_meta = build_park_layer_meta(staged_compressed)
    has_c1 = any(comp.ratio == 1 for comp in staged_compressed)
    has_c2 = any(comp.ratio != 1 for comp in staged_compressed)
    has_park = any(
        comp.ratio != 1 and comp.park_staged is not None and comp.park_slots is not None
        for comp in staged_compressed
    )
    swa_head_dim = staged_swa[0].values.size(-1) if staged_swa else 0
    c1_stride = next((comp.keys.size(1) for comp in staged_compressed if comp.ratio == 1), 0)
    c2_stride = next((comp.keys.size(1) for comp in staged_compressed if comp.ratio != 1), 0)
    park_stride = next(
        (
            comp.park_slots.size(1)
            for comp in staged_compressed
            if comp.ratio != 1 and comp.park_staged is not None and comp.park_slots is not None
        ),
        0,
    )
    use_cpp_unified_commit = (
        persistent_token.device.type == "musa"
        and hasattr(torch.ops, "xllm_ops")
        and hasattr(torch.ops.xllm_ops, "deepseek_v41_w6j_unified_graph_commit")
        and (not staged_swa or swa_meta is not None)
        and (not has_c1 or (c1_meta is not None and 1 in persistent.compressed_tables))
        and (not has_c2 or (c2_meta is not None and 2 in persistent.compressed_tables))
        and (not has_park or park_meta is not None)
    )
    entry = LiveVerifyGraph(
        persistent_token,
        persistent_positions,
        persistent,
        prepared,
        graph,
        stream,
        output,
        staged_swa,
        staged_compressed,
        swa_layer_meta=swa_meta,
        c1_layer_meta=c1_meta,
        c2_layer_meta=c2_meta,
        park_layer_meta=park_meta,
        last_table_cols=last_table_cols,
        swa_head_dim=swa_head_dim,
        c1_stride=c1_stride,
        c2_stride=c2_stride,
        park_stride=park_stride,
        use_cpp_unified_commit=use_cpp_unified_commit,
        swa_branch_a_fused=swa_branch_a_fused,
        compressed_branch_a_fused=compressed_branch_a_fused,
        local_logits=getattr(graph, "_dsv41_local_logits", None),
    )
    graphs.entries[(batch, capacity)] = entry
    if isinstance(graphs.entries, OrderedDict):
        graphs.entries.move_to_end((batch, capacity))
    if model.cfg.tp_rank == 0:
        logger.info(
            f"DSV41_LIVE_Q6 label='capture' parity=2 hits=0 "
            f"submit_ms={(time.perf_counter() - started) * 1000:.3f} "
            f"depth=None reserved_bytes={torch.musa.memory_reserved()} {batch=} {capacity=} mixed=False "
            f"greedy={int(graphs.graph_greedy_head)} "
            f"swa_fused={int(swa_branch_a_fused)} comp_fused={int(compressed_branch_a_fused)}"
        )
    return entry, staged_engram


def try_live_graph(
    model: DeepseekV41ForCausalLM,
    tokens: torch.Tensor,
    positions: torch.Tensor,
    embedding: torch.Tensor | None,
    state: DeepseekV41AttentionStep | None,
) -> GraphOutput | None:
    graphs = model.q6_graphs
    batch = tokens.numel() // _QUERY_WIDTH
    startup = _STARTUP_CAPTURE.get()
    active_caps = _active_unified_capacities()
    max_supported_cap = active_caps[-1] if active_caps else _UNIFIED_CAPACITY
    min_context = 1
    max_context = max(state.context_lengths) if state is not None and state.context_lengths else 0
    if (
        not graphs.enabled or state is None or state.tree is None or not 1 <= batch <= _MAX_BATCH
        or state.query_lengths != (_QUERY_WIDTH,) * batch or embedding is not None
        or tokens.numel() != batch * _QUERY_WIDTH or positions.shape != (batch * _QUERY_WIDTH,)
        or min(state.context_lengths) < min_context or max_context > max_supported_cap
        or model.model.engram is None or model.cfg.tp_size != 8 or model.cfg.ep_size != 8
    ):
        return None
    outer = get_forward_context()
    if outer.layer_synchronizer is not None or outer.layer_load_context is not None:
        return None
    page_tokens = state.caches[0].swa.size(1)
    swa_cols = state.swa_table.size(1)
    if max_context > page_tokens * swa_cols:
        return None
    min_columns = swa_cols
    for comp_table in state.compressed_tables.values():
        c_cols = comp_table.size(1)
        if c_cols > min_columns:
            min_columns = c_cols
    captured_engrams: dict[int, StagedEngramHistory | None] = {}
    if startup:
        caller = torch.musa.current_stream()
        tables = {0: state.swa_table, **state.compressed_tables}
        # Capture largest capacity first so the shared graph pool allocates its high-water mark once.
        for cap in reversed(_startup_precapture_capacities(batch)):
            if max_context > cap or (batch, cap) in graphs.entries:
                continue
            cols = (cap + page_tokens - 1) // page_tokens
            if min_columns > cols:
                continue
            _, staged_engram = _capture_bucket(
                model,
                graphs,
                tokens,
                positions,
                state,
                tables,
                batch,
                cap,
                cols,
                stage_engram_in_journal=False,
                caller=caller,
            )
            captured_engrams[cap] = staged_engram
    real_batch = batch
    exec_batch = real_batch
    exec_tokens = tokens
    exec_positions = positions
    exec_state = state
    capacity = _select_captured_capacity(graphs.entries, real_batch, max_context, min_columns, page_tokens)
    if capacity is None and not startup and real_batch > 16 and _Q6_PAD_TO_CAPTURED_BUCKET:
        padded_hit = _select_padded_captured_bucket(
            graphs.entries, real_batch, max_context, min_columns, page_tokens
        )
        if padded_hit is not None:
            exec_batch, capacity = padded_hit
    if capacity is None and not startup:
        lazy_cap = _select_target_capacity(max_context, min_columns, page_tokens)
        if lazy_cap is not None:
            if real_batch > 16 and _Q6_PAD_TO_CAPTURED_BUCKET:
                exec_batch = _snap_capture_batch(real_batch)
            if exec_batch > real_batch:
                exec_tokens, exec_positions, exec_state = _pad_q6_replay_inputs(
                    tokens, positions, state, real_batch, exec_batch
                )
            caller = torch.musa.current_stream()
            tables = {0: exec_state.swa_table, **exec_state.compressed_tables}
            lazy_cols = (lazy_cap + page_tokens - 1) // page_tokens
            _, staged_engram = _capture_bucket(
                model,
                graphs,
                exec_tokens,
                exec_positions,
                exec_state,
                tables,
                exec_batch,
                lazy_cap,
                lazy_cols,
                stage_engram_in_journal=False,
                caller=caller,
            )
            captured_engrams[lazy_cap] = staged_engram
            capacity = lazy_cap
    if capacity is None:
        return None
    if exec_batch > real_batch and exec_state is state:
        exec_tokens, exec_positions, exec_state = _pad_q6_replay_inputs(
            tokens, positions, state, real_batch, exec_batch
        )
    key: GraphKey = (exec_batch, capacity)
    entry = graphs.entries.get(key)
    if entry is None:
        return None
    if entry.captured_step.caches is not state.caches:
        return None
    if isinstance(graphs.entries, OrderedDict):
        graphs.entries.move_to_end(key)
    just_captured = capacity in captured_engrams
    log_replay = model.cfg.tp_rank == 0 and (entry.replays < 3 or (entry.replays + 1) % 25 == 0)
    started = time.perf_counter() if log_replay else 0.0
    async_engram_pending = False
    if just_captured:
        staged_engram = captured_engrams[capacity]
        engram_branch_a_fused = False
        label = "capture_replay"
    else:
        prepared_replay = None
        async_start_fn = getattr(entry.engram, "replay_prepare_async_start", None)
        if (
            getattr(entry.engram, "ready_flags", None) is not None
            and getattr(entry.engram, "expected_seq", None) is not None
            and async_start_fn is not None
        ):
            prepared_replay = async_start_fn(
                model,
                exec_tokens,
                entry.tokens,
                exec_positions,
                entry.positions,
                entry.captured_step,
                exec_state,
                getattr(entry, "last_table_cols", None),
                stage_in_journal=False,
                fuse_branch_a_history=getattr(entry, "swa_branch_a_fused", False),
            )
            if prepared_replay is not None:
                async_engram_pending = True
        if prepared_replay is None:
            replay_prepare_fn = getattr(entry.engram, "replay_prepare", None)
            prepared_replay = (
                replay_prepare_fn(
                    model,
                    exec_tokens,
                    entry.tokens,
                    exec_positions,
                    entry.positions,
                    entry.captured_step,
                    exec_state,
                    getattr(entry, "last_table_cols", None),
                    stage_in_journal=False,
                    fuse_branch_a_history=getattr(entry, "swa_branch_a_fused", False),
                )
                if replay_prepare_fn is not None
                else None
            )
        if prepared_replay is not None:
            staged_engram, entry.last_table_cols, engram_branch_a_fused = prepared_replay
        else:
            entry.tokens.copy_(exec_tokens)
            entry.positions.copy_(exec_positions)
            entry.last_table_cols = _refresh_tables(
                entry.captured_step, exec_state, getattr(entry, "last_table_cols", None)
            )
            fresh, staged_engram = PreparedEngram._prepare_with_history(
                model, exec_tokens, exec_positions, exec_state, stage_in_journal=False
            )
            entry.engram._update(fresh)
            engram_branch_a_fused = False
        if not async_engram_pending and getattr(entry.engram, "expected_seq", None) is not None:
            entry.engram.expected_seq.zero_()
        label = "replay"
    try:
        entry.graph.replay()
    except BaseException:
        if async_engram_pending:
            abort_fn = getattr(entry.engram, "replay_prepare_async_abort", None)
            if abort_fn is not None:
                abort_fn(model)
        raise
    if async_engram_pending:
        entry.engram.replay_prepare_async_finish(model)
    real_rows = real_batch * _QUERY_WIDTH
    result_output = _slice_graph_output(entry.output, real_rows) if exec_batch > real_batch else entry.output
    entry_local_logits = getattr(entry, "local_logits", None)
    if entry_local_logits is not None and hasattr(model, "_last_graph_local_logits"):
        if isinstance(result_output, V2ModelOutput):
            out_hidden = result_output.hidden_states
        elif isinstance(result_output, tuple):
            out_hidden = result_output[0]
        else:
            out_hidden = result_output
        sliced_local_logits = (
            entry_local_logits.narrow(0, 0, real_rows) if exec_batch > real_batch else entry_local_logits
        )
        model._last_graph_local_logits = (out_hidden.data_ptr(), sliced_local_logits)
    elif hasattr(model, "_last_graph_local_logits"):
        model._last_graph_local_logits = None
    model.model._pending_unified_commit = UnifiedGraphCommitState(
        entry.staged_swa,
        entry.staged_compressed,
        state,
        staged_engram=staged_engram,
        swa_layer_meta=entry.swa_layer_meta,
        c1_layer_meta=entry.c1_layer_meta,
        c2_layer_meta=entry.c2_layer_meta,
        park_layer_meta=entry.park_layer_meta,
        swa_head_dim=getattr(entry, "swa_head_dim", 0),
        c1_stride=getattr(entry, "c1_stride", 0),
        c2_stride=getattr(entry, "c2_stride", 0),
        park_stride=getattr(entry, "park_stride", 0),
        use_cpp_unified_commit=getattr(entry, "use_cpp_unified_commit", False),
        swa_branch_a_fused=getattr(entry, "swa_branch_a_fused", False),
        compressed_branch_a_fused=getattr(entry, "compressed_branch_a_fused", False),
        engram_branch_a_fused=engram_branch_a_fused,
    )
    model.model._pending_tree = None
    model.model._pending_verify = None
    entry.replays += 1
    if log_replay:
        logger.info(
            f"DSV41_LIVE_Q6 {label=} parity=2 hits={entry.replays} "
            f"submit_ms={(time.perf_counter() - started) * 1000:.3f} "
            f"depth=None reserved_bytes={torch.musa.memory_reserved()} batch={exec_batch} "
            f"real_batch={real_batch} {capacity=} mixed=False "
            f"greedy={int(graphs.graph_greedy_head)} "
            f"swa_fused={int(getattr(entry, 'swa_branch_a_fused', False))} "
            f"comp_fused={int(getattr(entry, 'compressed_branch_a_fused', False))} "
            f"eng_fused={int(engram_branch_a_fused)}"
        )
    return result_output
