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
import math
import os
import sys
import threading
from collections.abc import Callable
from functools import cache
from pathlib import Path

import torch

from scripts.logger import logger

SINGLE_SPLIT_DECODE_MAX_LEN = 512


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


_MISSING_FLASH_ATTN = False
_CACHED_FA3_BACKEND: object | None = None
_FA3_BACKEND_LOCK = threading.Lock()


def import_fa3_backend():
    global _MISSING_FLASH_ATTN, _CACHED_FA3_BACKEND
    cached = _CACHED_FA3_BACKEND
    if cached is not None and sys.modules.get("flash_attn_interface") is cached:
        return cached
    with _FA3_BACKEND_LOCK:
        if "flash_attn_interface" in sys.modules and sys.modules["flash_attn_interface"] is None:
            mod = sys.modules.get("mate.mha_interface")
            if mod is not None:
                return mod
            from mate import mha_interface as fa3_backend

            return fa3_backend
        if not _MISSING_FLASH_ATTN:
            try:
                import flash_attn_interface as fa3_backend

                _CACHED_FA3_BACKEND = fa3_backend
                return fa3_backend
            except ModuleNotFoundError as exc:
                if exc.name != "flash_attn_interface":
                    raise
                _MISSING_FLASH_ATTN = True
        mod = sys.modules.get("mate.mha_interface")
        if mod is not None:
            return mod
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
    pack_gqa: bool | None = None,
) -> torch.Tensor:
    backend = import_fa3_backend()
    jit_fn = getattr(backend, "jit_fmha_get_metadata", None)
    if jit_fn is not None and window_size is None:
        seqused_k = kv_seq_lens if kv_seq_lens.is_contiguous() else kv_seq_lens.contiguous()
        return jit_fn(
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_k_new=0,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            headdim=headdim,
            headdim_v=headdim_v,
            qkv_dtype=qkv_dtype,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=seqused_k,
            is_causal=causal,
            window_size_left=-1,
            window_size_right=-1,
            attention_chunk=0,
            leftpad_k=None,
            num_splits=num_splits,
            packgqa=pack_gqa,
            has_qv=False,
            mp_margin=0,
            cu_seqlens_k_new=None,
        )
    get_scheduler_metadata = backend.get_scheduler_metadata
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
    if pack_gqa is not None and "pack_gqa" in params:
        kwargs["pack_gqa"] = pack_gqa
    return get_scheduler_metadata(**kwargs)


def fp8_decode_fa3_params(batch_size: int) -> tuple[bool, int]:
    """Return (pack_gqa, num_splits) tuned for MUSA q=1 FP8 decode."""
    del batch_size
    return True, 0


def prepare_paged_decode_scheduler(
    q: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    max_seq_len: int,
    num_kv_heads: int,
    page_size: int,
    *,
    kv_dtype: torch.dtype | None = None,
    pack_gqa: bool | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    resolved_dtype = q.dtype if kv_dtype is None else kv_dtype
    if resolved_dtype == torch.float8_e4m3fn and pack_gqa is None and num_splits is None:
        pack_gqa, num_splits = fp8_decode_fa3_params(q.shape[0])
    elif num_splits is None:
        num_splits = 0
    return get_fa3_scheduler_metadata(
        batch_size=q.shape[0],
        max_seqlen_q=1,
        max_seqlen_k=max_seq_len,
        num_heads_q=q.shape[1],
        num_heads_kv=num_kv_heads,
        headdim=q.shape[2],
        headdim_v=q.shape[2],
        kv_seq_lens=kv_seq_lens,
        qkv_dtype=resolved_dtype,
        page_size=page_size,
        causal=True,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
    )


def paged_decode_attention(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    kv_seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    scheduler_metadata: torch.Tensor | None = None,
    *,
    pack_gqa: bool | None = None,
    num_splits: int | None = None,
) -> torch.Tensor:
    flash_attn_with_kvcache = import_fa3_backend().flash_attn_with_kvcache
    if key_cache.dtype == torch.float8_e4m3fn and pack_gqa is None and num_splits is None:
        pack_gqa, fp8_splits = fp8_decode_fa3_params(q.shape[0])
        num_splits = fp8_splits if scheduler_metadata is not None else 1
    elif num_splits is None:
        num_splits = 0 if scheduler_metadata is not None else 1
    kwargs: dict[str, object] = {}
    if pack_gqa is not None:
        kwargs["pack_gqa"] = pack_gqa
    return flash_attn_with_kvcache(
        prepare_paged_query(q, key_cache.dtype).unsqueeze(1),
        key_cache,
        value_cache,
        cache_seqlens=kv_seq_lens,
        page_table=block_table,
        softmax_scale=scale,
        causal=True,
        num_splits=num_splits,
        scheduler_metadata=scheduler_metadata,
        **kwargs,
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
    *,
    out: torch.Tensor | None = None,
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
        **({"out": out} if out is not None else {}),
    )


def make_fa3_scheduler_updater(
    *,
    batch_size: int,
    max_seqlen_q: int,
    max_seqlen_k: int,
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    headdim_v: int,
    qkv_dtype: torch.dtype,
    page_size: int,
    causal: bool,
    num_splits: int,
    cu_seqlens_q: torch.Tensor | None = None,
    window_size: tuple[int, int] | None = None,
    pack_gqa: bool | None = None,
) -> Callable[[torch.Tensor, torch.Tensor, int | None, int | None], None]:
    """Build a cached closure writing FA3 scheduler metadata directly into out_scheduler."""
    if window_size is None:
        try:
            from mate.jit.attention.fmha.fmha_get_metadata import (
                _FP8_DTYPES,
                _fmha_metadata_module,
                _get_metadata_kernel_config,
                _resolve_mask,
                dtype_torch2mutlass_map,
            )
            from mate.jit.execution_context import skip_kernel_launch_if_dry_run

            is_causal, is_local, window_size_left, window_size_right = _resolve_mask(
                seqlen_q=max_seqlen_q,
                seqlen_k=max_seqlen_k,
                is_causal=causal,
                window_size_left=-1,
                window_size_right=-1,
                attention_chunk=0,
            )
            qhead_per_kvhead = num_heads_q // num_heads_kv
            element_size = qkv_dtype.itemsize
            (
                tile_m,
                tile_n,
                _stages_k,
                _stages_v,
                _headdim_rounded,
                _headdim_v_rounded,
                _consumers_qk,
                _consumers_pv,
                _tile_head_dim,
                enable_packgqa,
            ) = _get_metadata_kernel_config(
                max_seqlen_q,
                qhead_per_kvhead,
                headdim,
                headdim_v,
                element_size,
                pack_gqa,
                False,
                qkv_dtype in _FP8_DTYPES,
                False,
            )
            num_warps = min(math.ceil(batch_size / 31), 32)
            constexpr_dict = {
                "has_cu_seqlens_q": cu_seqlens_q is not None,
                "has_cu_seqlens_k": False,
                "has_seqused_q": False,
                "has_seqused_k": True,
                "has_cu_seqlens_k_new": False,
                "has_leftpad_k": False,
                "is_causal": is_causal,
                "is_local": is_local,
                "is_packgqa": enable_packgqa,
                "head_ratio": qhead_per_kvhead,
                "element_size": element_size,
                "sort": True,
                "num_warps": num_warps,
                "element": dtype_torch2mutlass_map[qkv_dtype],
            }
            dispatch_name, mod = _fmha_metadata_module(constexpr_dict)
            fmha_metadata_impl = mod.get_function(dispatch_name)

            def _update_inplace(
                kv_seq_lens: torch.Tensor,
                out_scheduler: torch.Tensor,
                max_seqlen_k_override: int | None = None,
                num_splits_override: int | None = None,
            ) -> None:
                if skip_kernel_launch_if_dry_run():
                    return
                seqused_k = kv_seq_lens if kv_seq_lens.is_contiguous() else kv_seq_lens.contiguous()
                eff_max_k = max_seqlen_k if max_seqlen_k_override is None else max_seqlen_k_override
                eff_splits = num_splits if num_splits_override is None else num_splits_override
                fmha_metadata_impl(
                    batch_size,
                    num_heads_q,
                    num_heads_kv,
                    headdim,
                    headdim_v,
                    max_seqlen_q,
                    eff_max_k,
                    0,
                    cu_seqlens_q,
                    None,
                    None,
                    seqused_k,
                    None,
                    window_size_left,
                    window_size_right,
                    None,
                    out_scheduler,
                    eff_splits,
                    tile_m,
                    tile_n,
                    0,
                )

            return _update_inplace
        except Exception:
            logger.debug("Falling back to allocating FA3 scheduler updater", exc_info=True)

    def _update_fallback(
        kv_seq_lens: torch.Tensor,
        out_scheduler: torch.Tensor,
        max_seqlen_k_override: int | None = None,
        num_splits_override: int | None = None,
    ) -> None:
        fresh = get_fa3_scheduler_metadata(
            batch_size=batch_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k if max_seqlen_k_override is None else max_seqlen_k_override,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            headdim=headdim,
            headdim_v=headdim_v,
            kv_seq_lens=kv_seq_lens,
            qkv_dtype=qkv_dtype,
            page_size=page_size,
            causal=causal,
            num_splits=num_splits if num_splits_override is None else num_splits_override,
            cu_seqlens_q=cu_seqlens_q,
            window_size=window_size,
            pack_gqa=pack_gqa,
        )
        if fresh.shape != out_scheduler.shape:
            raise ValueError("FA3 graph scheduler shape changed during replay")
        out_scheduler.copy_(fresh)

    return _update_fallback
