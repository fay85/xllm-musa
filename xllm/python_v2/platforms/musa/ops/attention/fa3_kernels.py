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

"""MUSA paged-cache writes with persistent graph input addresses."""

import importlib.metadata
import inspect
import json
import os
from functools import cache
from pathlib import Path

import torch

from scripts.logger import logger


@cache
def initialize_attention_cache() -> None:
    """Use validated release-pack libraries through MATE's AOT loader."""
    workspace = Path(os.environ.get("MATE_WORKSPACE_BASE", str(Path.home())))
    if not any((workspace / ".cache" / "mate").glob("*/*/cached_ops/xllm_cache.json")):
        return
    from mate.jit import env as jit_env

    manifest = jit_env.MATE_JIT_DIR / "xllm_cache.json"
    if not manifest.is_file():
        return
    with manifest.open(encoding="utf-8") as source:
        toolchain = json.load(source)["toolchain"]
    if any(importlib.metadata.version(name) != version for name, version in toolchain.items()):
        raise RuntimeError("MUSA attention pack cache does not match the installed MATE/PyTorch toolchain")
    jit_env.MATE_AOT_DIR = jit_env.MATE_JIT_DIR
    logger.info("Loading MUSA attention AOT cache: %s", jit_env.MATE_AOT_DIR)


def prepare_paged_query(q: torch.Tensor, cache_dtype: torch.dtype) -> torch.Tensor:
    if cache_dtype == torch.float8_e4m3fn:
        if q.dtype == torch.float8_e4m3fn:
            return q
        return torch.ops.xllm_ops.query_cast_fp8_e4m3(q)
    if q.dtype != cache_dtype:
        raise ValueError("MUSA paged attention query/cache dtypes must agree outside FP8 E4M3")
    return q


def reshape_paged_cache(
    slot_mapping: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.reshape_paged_cache(slot_mapping, keys, values, key_cache, value_cache)


@cache
def import_fa3_backend():
    try:
        import flash_attn_interface as fa3_backend
    except ModuleNotFoundError as exc:
        if exc.name != "flash_attn_interface":
            raise
        from mate import mha_interface as fa3_backend
    return fa3_backend


@cache
def _scheduler_metadata_param_names(fn: object) -> frozenset[str]:
    return frozenset(inspect.signature(fn).parameters)


def get_fa3_scheduler_metadata(
    *,
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    kv_seq_lens: torch.Tensor,
    qkv_dtype: torch.dtype,
    page_size: int,
    causal: bool,
    num_splits: int,
    cu_seqlens_q: torch.Tensor | None = None,
    window_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    get_scheduler_metadata = import_fa3_backend().get_scheduler_metadata
    params = _scheduler_metadata_param_names(get_scheduler_metadata)
    kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "num_heads_q": num_heads_q,
        "num_heads_kv": num_heads_kv,
        "headdim": headdim,
        "headdim_v": headdim_v,
        "qkv_dtype": qkv_dtype,
        "page_size": page_size,
        "causal": causal,
        "num_splits": num_splits,
    }
    if "cache_seqlens" in params:
        kwargs["cache_seqlens"] = kv_seq_lens
    else:
        kwargs["seqused_k"] = kv_seq_lens
    if cu_seqlens_q is not None:
        kwargs["cu_seqlens_q"] = cu_seqlens_q
    if window_size is not None:
        kwargs["window_size"] = window_size
    return get_scheduler_metadata(**kwargs)


def prepare_paged_decode_scheduler(
    q: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    max_seq_len: int,
    num_kv_heads: int,
    page_size: int,
    *,
    kv_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return get_fa3_scheduler_metadata(
        batch_size=q.shape[0],
        max_seqlen_q=1,
        max_seqlen_k=max_seq_len,
        num_heads_q=q.shape[1],
        num_heads_kv=num_kv_heads,
        headdim=q.shape[2],
        headdim_v=q.shape[2],
        kv_seq_lens=kv_seq_lens,
        qkv_dtype=q.dtype if kv_dtype is None else kv_dtype,
        page_size=page_size,
        causal=True,
        num_splits=0,
    )


def paged_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    scheduler_metadata: torch.Tensor | None = None,
) -> torch.Tensor:
    flash_attn_with_kvcache = import_fa3_backend().flash_attn_with_kvcache

    return flash_attn_with_kvcache(
        prepare_paged_query(q, key_cache.dtype).unsqueeze(1),
        key_cache,
        value_cache,
        cache_seqlens=kv_seq_lens,
        page_table=block_table,
        softmax_scale=scale,
        causal=True,
        num_splits=0 if scheduler_metadata is not None else 1,
        scheduler_metadata=scheduler_metadata,
    ).squeeze(1)


def prepare_paged_prefill_scheduler(
    q: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    max_seq_len: int,
    num_kv_heads: int,
    page_size: int,
    causal: bool,
    window_size: tuple[int, int] = (-1, -1),
    *,
    num_splits: int = 0,
    kv_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return get_fa3_scheduler_metadata(
        batch_size=kv_seq_lens.numel(),
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_seq_len,
        num_heads_q=q.shape[1],
        num_heads_kv=num_kv_heads,
        headdim=q.shape[2],
        headdim_v=q.shape[2],
        kv_seq_lens=kv_seq_lens,
        qkv_dtype=q.dtype if kv_dtype is None else kv_dtype,
        cu_seqlens_q=cu_seqlens_q,
        page_size=page_size,
        causal=causal,
        window_size=window_size,
        num_splits=num_splits,
    )


def paged_prefill_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    scale: float,
    causal: bool,
    scheduler_metadata: torch.Tensor | None,
    window_size: tuple[int, int] = (-1, -1),
    *,
    num_splits: int = 0,
) -> torch.Tensor:
    flash_attn_with_kvcache = import_fa3_backend().flash_attn_with_kvcache

    return flash_attn_with_kvcache(
        prepare_paged_query(q, key_cache.dtype),
        key_cache,
        value_cache,
        cache_seqlens=kv_seq_lens,
        page_table=block_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_query_len,
        softmax_scale=scale,
        causal=causal,
        window_size=window_size,
        scheduler_metadata=scheduler_metadata,
        num_splits=num_splits,
    )


def packed_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_query_len: int,
    scale: float,
    causal: bool,
    window_size: tuple[int, int] = (-1, -1),
) -> torch.Tensor:
    flash_attn_varlen_func = import_fa3_backend().flash_attn_varlen_func

    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_query_len,
        max_seqlen_k=max_query_len,
        softmax_scale=scale,
        causal=causal,
        window_size=window_size,
    )
