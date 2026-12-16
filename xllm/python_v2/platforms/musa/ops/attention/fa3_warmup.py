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

"""Compile MATE attention variants before model warmup and graph capture."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache, partial
from time import perf_counter

import torch

from scripts.logger import logger

from . import fa3_kernels as kernels

# 257 crosses MATE's PackGQA cutoff (256).
PACKGQA_WARMUP_TOKENS = 257
_MAX_COMBINE_SPLITS = 256
# 2 reaches combine, 4 enables CTA tiling, then probe each larger split bucket.
_COMBINE_SPLITS = (2, 4, 17, 33, 65, 129)


@dataclass(frozen=True)
class AttentionWarmupConfig:
    num_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: torch.dtype
    device: torch.device
    causal: bool = True
    window: tuple[int, int] = (-1, -1)
    page_size: int = 0
    cache_dtype: torch.dtype | None = None


def _representative_lengths(
    maximum: int, select_config: Callable[[int], tuple[object, ...]], boundaries: Sequence[int] = ()
) -> tuple[int, ...]:
    # MATE selects PackGQA through 256; longer lengths share the un-packed policy.
    candidates = sorted(
        {*range(1, min(maximum, PACKGQA_WARMUP_TOKENS) + 1), maximum, *(x for x in boundaries if 1 <= x <= maximum)}
    )
    representatives: dict[tuple[object, ...], int] = {}
    for length in candidates:
        representatives.setdefault(select_config(length), length)
    return tuple(representatives.values())


def _requested_batch_sizes(maximum: int, requested: Sequence[int]) -> tuple[int, ...]:
    """Return only buckets that the caller will actually capture or replay."""
    sizes = tuple(sorted({size for size in requested if 0 < size <= maximum}))
    if sizes:
        return sizes
    return (1,) if maximum == 1 else (1, maximum)


def _representative_lengths_for_config(
    config: AttentionWarmupConfig,
    max_query_len: int,
    max_seq_len: int,
    dtype: torch.dtype,
) -> tuple[int, ...]:
    from mate.jit.attention.fmha.fmha_utils import _get_fwd_kernel_config, _resolve_mask

    maximum = min(max_query_len, max_seq_len)
    boundaries = tuple(boundary + offset for boundary in config.window if boundary >= 0 for offset in (1, 2))
    return _representative_lengths(
        maximum,
        lambda length: (
            _get_fwd_kernel_config(
                length,
                config.num_heads // config.num_kv_heads,
                config.head_dim,
                config.head_dim,
                dtype.itemsize,
                is_fp8=dtype == torch.float8_e4m3fn,
            ),
            *_resolve_mask(length, length, config.causal, *config.window)[:2],
            *_resolve_mask(length, max_seq_len, config.causal, *config.window)[:2],
        ),
        boundaries,
    )


@cache
def warmup_attention(
    config: AttentionWarmupConfig,
    max_query_len: int,
    max_seq_len: int,
    max_requests: int,
    batch_sizes: tuple[int, ...] = (),
) -> None:
    if config.device.type != "musa":
        return
    if min(max_query_len, max_seq_len, max_requests) <= 0:
        raise ValueError("Attention warmup limits must be positive")
    kernels.initialize_attention_cache()
    from mate.execution_context import dry_run_context

    started = perf_counter()
    logger.info(
        "Warming MUSA attention kernels: %s, tokens=%d, context=%d, requests=%d",
        config,
        max_query_len,
        max_seq_len,
        max_requests,
    )
    maximum = min(max_query_len, max_seq_len)
    packed_lengths = _representative_lengths_for_config(config, max_query_len, max_seq_len, config.dtype)
    jobs: list[Callable[[], None]] = [partial(_warmup_packed, config, length) for length in packed_lengths]
    combine_lengths = sorted(set(packed_lengths) | {maximum})
    warmup_batches = _requested_batch_sizes(max_requests, batch_sizes)
    split_counts = _combine_splits(config.dtype, maximum) if config.page_size else _COMBINE_SPLITS
    combine_jobs = _combine_jobs(config, combine_lengths, warmup_batches, split_counts, paged=False)
    if config.page_size:
        paged_lengths = tuple(
            sorted(
                {
                    *_representative_lengths_for_config(
                        config, max_query_len, max_seq_len, config.cache_dtype or config.dtype
                    ),
                    maximum,
                }
            )
        )
        shapes = [(length, False) for length in paged_lengths]
        if config.causal and config.window == (-1, -1):
            shapes.insert(0, (1, True))
        if 1 in warmup_batches:
            jobs.extend(
                partial(_warmup_paged, config, length, max_seq_len, 1, decode=decode, single_split=True)
                for length, decode in shapes
            )
        splits = _combine_splits(config.cache_dtype or config.dtype, max_seq_len)
        combine_jobs.extend(_combine_jobs(config, paged_lengths, warmup_batches, splits, paged=True))
        if (1, True) in shapes:
            combine_jobs.extend(_combine_jobs(config, (1,), warmup_batches, splits, paged=True, decode=True))
        for batch in reversed(warmup_batches):
            jobs.extend(
                partial(_warmup_paged, config, length, max_seq_len, batch, decode=decode) for length, decode in shapes
            )
    jobs.extend(combine_jobs)
    devices = max(1, torch.musa.device_count())
    workers = min(len(jobs), 16, max(1, len(os.sched_getaffinity(0)) // devices))
    # Interleave specs across ranks, retaining full coverage for private caches.
    rank = config.device.index or 0
    jobs = jobs[rank::devices] + [job for i, job in enumerate(jobs) if i % devices != rank]
    # MATE's dry-run flag is process-wide; restore it only after all workers join.
    # Its per-spec file locks let local ranks share compiled kernels.
    with dry_run_context(), ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(partial(_run_warmup, config.device), jobs))
    logger.info(
        "MUSA attention kernel warmup completed: jobs=%d, workers=%d, elapsed=%.2fs",
        len(jobs),
        workers,
        perf_counter() - started,
    )


def _run_warmup(device: torch.device, job: Callable[[], None]) -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode

    # FakeTensorMode and device/inference contexts are thread-local.
    with torch.inference_mode(), torch.musa.device(device), FakeTensorMode():
        job()


def _warmup_packed(config: AttentionWarmupConfig, length: int) -> None:
    q = torch.empty((length, config.num_heads, config.head_dim), dtype=config.dtype, device=config.device)
    k = torch.empty((length, config.num_kv_heads, config.head_dim), dtype=config.dtype, device=config.device)
    cu = torch.empty(2, dtype=torch.int32, device=config.device)
    kernels.packed_prefill_attention(q, k, k, cu, length, config.head_dim**-0.5, config.causal, config.window)


def _combine_splits(dtype: torch.dtype, max_seq_len: int) -> tuple[int, ...]:
    tile_n = 128 if dtype == torch.float8_e4m3fn else 64
    limit = min(_MAX_COMBINE_SPLITS, (max_seq_len + tile_n - 1) // tile_n)
    return tuple(splits for splits in _COMBINE_SPLITS if splits <= limit)


def _combine_jobs(
    config: AttentionWarmupConfig,
    lengths: Sequence[int],
    batches: Sequence[int],
    split_counts: Sequence[int],
    *,
    paged: bool,
    decode: bool = False,
) -> list[Callable[[], None]]:
    from mate.jit.attention.fmha.fmha_combine import _get_fwd_combine_kernel_config
    from mate.mate_runtime import get_physical_num_mps

    dtype = config.cache_dtype if paged and config.cache_dtype is not None else config.dtype
    tile_n = 128 if dtype == torch.float8_e4m3fn else 64
    capacity = 2 * get_physical_num_mps(config.device)
    jobs = {}
    for batch in batches:
        for length in lengths:
            # MATE switches to 32-column tiles for small CTA counts. Keep one
            # representative per tile and split bucket within each layout.
            ctas = batch * ((length * config.num_heads + 15) // 16) * ((config.head_dim + 63) // 64)
            for splits in split_counts:
                tile_m, limit = _get_fwd_combine_kernel_config(tile_n, splits)
                columns = tile_n
                if tile_n == 64 and splits >= 4 and ctas <= capacity:
                    tile_m, columns = (8 if 4 * ctas <= capacity else 16), 32
                    limit = max(limit, 256 // tile_m)
                key = (tile_m, columns, limit)
                if key not in jobs:
                    jobs[key] = partial(_warmup_combine, config, batch, length, splits, tile_n, paged, decode)
    return list(jobs.values())


def _warmup_paged(
    config: AttentionWarmupConfig,
    length: int,
    max_seq_len: int,
    batch: int,
    *,
    decode: bool,
    single_split: bool = False,
) -> None:
    from mate.jit.attention.fmha.fmha_utils import _resolve_mask

    flash_attn_with_kvcache = kernels.import_fa3_backend().flash_attn_with_kvcache

    dtype = config.cache_dtype or config.dtype
    kv = torch.empty((1, config.page_size, config.num_kv_heads, config.head_dim), dtype=dtype, device=config.device)
    # Local masks also change when the cached prefix crosses the window.
    kv_lengths = tuple(sorted({length, min(max_seq_len, length + 1), max_seq_len}))
    masks: dict[tuple[object, ...], int] = {}
    for kv_length in kv_lengths:
        mask = _resolve_mask(length, kv_length, config.causal, *config.window)[:2]
        masks[mask] = kv_length
    for kv_length in masks.values():
        q_shape = (
            (batch, 1, config.num_heads, config.head_dim)
            if decode
            else (batch * length, config.num_heads, config.head_dim)
        )
        q = torch.empty(q_shape, dtype=dtype, device=config.device)
        cu = None if decode else torch.empty(batch + 1, dtype=torch.int32, device=config.device)
        used = torch.empty(batch, dtype=torch.int32, device=config.device)
        table = torch.empty(
            (batch, (kv_length + config.page_size - 1) // config.page_size),
            dtype=torch.int32,
            device=config.device,
        )
        if single_split:
            flash_attn_with_kvcache(
                q,
                kv,
                kv,
                cache_seqlens=used,
                page_table=table,
                cu_seqlens_q=cu,
                max_seqlen_q=length,
                causal=config.causal,
                window_size=config.window,
                num_splits=1,
            )
            continue
        scheduler = kernels.get_fa3_scheduler_metadata(
            batch_size=batch,
            max_seqlen_q=length,
            max_seqlen_k=kv_length,
            num_heads_q=config.num_heads,
            num_heads_kv=config.num_kv_heads,
            headdim=config.head_dim,
            headdim_v=config.head_dim,
            kv_seq_lens=used,
            cu_seqlens_q=cu,
            qkv_dtype=dtype,
            page_size=config.page_size,
            causal=config.causal,
            window_size=config.window,
            num_splits=0,
        )
        flash_attn_with_kvcache(
            q,
            kv,
            kv,
            cache_seqlens=used,
            page_table=table,
            cu_seqlens_q=cu,
            max_seqlen_q=length,
            causal=config.causal,
            window_size=config.window,
            num_splits=0,
            scheduler_metadata=scheduler,
        )


def _warmup_combine(
    config: AttentionWarmupConfig, batch: int, length: int, splits: int, tile_n: int, paged: bool, decode: bool
) -> None:
    from mate.jit.attention.fmha.fmha_combine import _fmha_fwd_combine

    dtype = config.cache_dtype if paged and config.cache_dtype is not None else config.dtype
    if dtype == torch.float8_e4m3fn:
        dtype = torch.bfloat16
    device = config.device
    cu = None if decode else torch.empty(batch + 1, dtype=torch.int32, device=device)
    # Dry-run dispatch checks only the metadata capacity, not its contents.
    metadata = torch.empty(batch * 4, dtype=torch.int32, device=device) if paged else None
    rows = length if decode else batch * length
    heads, dim = config.num_heads, config.head_dim
    shape = (batch, rows, heads, dim) if decode else (rows, heads, dim)
    out = torch.empty(shape, dtype=dtype, device=device)
    lse = torch.empty((batch if decode else 1, heads, rows), dtype=torch.float32, device=device)
    accum = torch.empty((*lse.shape[:2], splits, rows, dim), dtype=torch.float32, device=device)
    lse_accum = torch.empty(accum.shape[:-1], dtype=torch.float32, device=device)
    _fmha_fwd_combine(
        out, lse, accum, lse_accum, tile_n, cu_seqlens_q=cu, max_seqlen_q=length, num_split=splits, metadata=metadata
    )
