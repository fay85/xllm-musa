#!/usr/bin/env python3
"""Correctness and latency comparison for workspace_28 SGLang and Mate paths.

This is intentionally a standalone unittest.  It does not import the installed
SGLang/Mate packages implicitly: both source roots are selected explicitly so a
stale /workspace checkout cannot silently become the benchmark backend.

Examples:
  MUSA_VISIBLE_DEVICES=0 python3 tools/bench_dsv4_sglang_mate_unittest.py
  XLLM_DSV4_BENCH_SEQ_LEN=2048 XLLM_DSV4_BENCH_ITERS=50 \
    python3 tools/bench_dsv4_sglang_mate_unittest.py
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import statistics
import sys
import time
import types
import unittest
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKSPACE = ROOT.parents[1] / "workspace_28"
WORKSPACE_ROOT = Path(
    os.environ.get("XLLM_DSV4_BENCH_WORKSPACE", str(DEFAULT_WORKSPACE))
).resolve()
SGLANG_ROOT = WORKSPACE_ROOT / "sglang"
MATE_ROOT = WORKSPACE_ROOT / "mate"
FLASHMLA_ROOT = MATE_ROOT / "wrappers" / "FlashMLA"


def _prepend_path(path: Path) -> None:
    value = str(path.resolve())
    sys.path[:] = [value] + [item for item in sys.path if item != value]


_prepend_path(SGLANG_ROOT / "python")
_prepend_path(MATE_ROOT)
_prepend_path(FLASHMLA_ROOT)
os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
os.environ.setdefault("TILELANG_TARGET", "musa")

import torch  # noqa: E402


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


DEVICE_NAME = os.environ.get("XLLM_DSV4_BENCH_DEVICE", "musa:0")
WARMUP = _env_int("XLLM_DSV4_BENCH_WARMUP", 5)
ITERS = _env_int("XLLM_DSV4_BENCH_ITERS", 20)
BATCH = _env_int("XLLM_DSV4_BENCH_BATCH", 1)
SEQ_LEN = _env_int("XLLM_DSV4_BENCH_SEQ_LEN", 512)
TOPK = _env_int("XLLM_DSV4_BENCH_TOPK", 512)
RESULTS: dict[str, Any] = {
    "source": {
        "sglang_root": str(SGLANG_ROOT),
        "mate_root": str(MATE_ROOT),
        "flashmla_root": str(FLASHMLA_ROOT),
    },
    "config": {
        "device": DEVICE_NAME,
        "batch": BATCH,
        "seq_len": SEQ_LEN,
        "topk": TOPK,
        "warmup": WARMUP,
        "iters": ITERS,
    },
    "cases": {},
}


def _install_tilelang_compat() -> None:
    """Apply the same MUSA 5.1 TileLang compatibility used by xLLM AOT."""

    import tilelang.language as T

    if "barrier" not in inspect.signature(T.copy).parameters:
        original_copy = T.copy

        def copy_compat(src, dst, *args, barrier=None, **kwargs):
            if barrier is not None:
                if kwargs.get("src_robust_desc") is not None:
                    return original_copy(src, dst, *args, **kwargs)
                return T.tma_copy(src, dst, barrier=barrier, **kwargs)
            return original_copy(src, dst, *args, **kwargs)

        T.copy = copy_compat


def _install_dlpack_include() -> None:
    """Expose the DLPack header required by TileLang's generated host stub."""

    import tvm_ffi

    tvm_ffi_root = Path(tvm_ffi.__file__).resolve()
    candidates = [
        tvm_ffi_root.parents[2] / "3rdparty/dlpack/include",
        tvm_ffi_root.parent / "3rdparty/dlpack/include",
    ]
    dlpack_include = next(
        (path for path in candidates if (path / "dlpack/dlpack.h").is_file()),
        None,
    )
    if dlpack_include is None:
        raise FileNotFoundError(
            "DLPack header not found; checked "
            + ", ".join(str(path) for path in candidates)
        )
    previous = os.environ.get("CPLUS_INCLUDE_PATH")
    os.environ["CPLUS_INCLUDE_PATH"] = ":".join(
        value for value in (str(dlpack_include), previous) if value
    )


def _append_musa51_compile_flag(jit_kernel: Any) -> None:
    compat_header = ROOT / "tools/mate_dsa_ops/musa51_tilelang_compat.h"
    include_flag = f"-include {compat_header}"
    flags = list(jit_kernel.compile_flags or [])
    if include_flag not in flags:
        flags.append(include_flag)
    jit_kernel.compile_flags = flags


def _load_sglang_tilelang_indexer():
    """Load the exact SGLang TileLang file without importing all SGLang deps."""

    # tilelang_kernel.py only needs sglang.srt.utils.is_hip.  The full SGLang
    # package imports optional server dependencies such as orjson, which are not
    # needed for this low-level kernel comparison.
    utils_mod = types.ModuleType("sglang.srt.utils")
    utils_mod.is_hip = lambda: False
    sglang_mod = types.ModuleType("sglang")
    sglang_mod.__path__ = []
    srt_mod = types.ModuleType("sglang.srt")
    srt_mod.__path__ = []
    sys.modules.setdefault("sglang", sglang_mod)
    sys.modules.setdefault("sglang.srt", srt_mod)
    sys.modules["sglang.srt.utils"] = utils_mod

    path = SGLANG_ROOT / "python/sglang/srt/layers/attention/dsv4/tilelang_kernel.py"
    spec = importlib.util.spec_from_file_location(
        "workspace_ds_sglang_dsv4_tilelang", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load SGLang TileLang indexer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_backends():
    _install_tilelang_compat()
    _install_dlpack_include()
    from mate import deep_gemm, flashmla
    from mate.sparse_mla.tilelang.sparse_mla_model1_decode_fwd_scheduled import (
        sparse_attention_decode_fwd_scheduled_kernel_model1,
    )
    import flash_mla

    sglang_tilelang = _load_sglang_tilelang_indexer()
    _append_musa51_compile_flag(
        sglang_tilelang.fp8_paged_mqa_logits_kernel(
            head_dim=128,
            num_heads=32,
            block_size=64,
            clear_accum=False,
        )
    )
    _append_musa51_compile_flag(
        sparse_attention_decode_fwd_scheduled_kernel_model1
    )
    return sglang_tilelang, deep_gemm, flash_mla, flashmla


def _sync(device: torch.device) -> None:
    if hasattr(torch, "musa"):
        torch.musa.synchronize(device)
    else:
        torch.cuda.synchronize(device)


def _benchmark(
    fn: Callable[[], Any],
    device: torch.device,
) -> dict[str, float]:
    for _ in range(WARMUP):
        fn()
    _sync(device)
    samples_ms = []
    for _ in range(ITERS):
        start = time.perf_counter()
        fn()
        _sync(device)
        samples_ms.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": statistics.fmean(samples_ms),
        "p50_ms": statistics.median(samples_ms),
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
    }


def _make_indexer_cache(
    num_blocks: int,
    page_size: int,
    head_dim: int,
    device: torch.device,
) -> torch.Tensor:
    payload = torch.randn(
        num_blocks, page_size, head_dim, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    # The public shape is token-oriented, but the page ABI stores the complete
    # FP8 payload first and the float32 scale array at the end of each page.
    page_bytes = page_size * (head_dim + 4)
    storage = torch.empty(
        (num_blocks, page_bytes), dtype=torch.uint8
    )
    storage[:, : page_size * head_dim] = payload.view(torch.uint8).view(
        num_blocks, page_size * head_dim
    )
    storage[:, page_size * head_dim :].view(torch.float32).fill_(1.0)
    return storage.view(num_blocks, page_size, 1, head_dim + 4).to(device=device)


def _build_model1_kv_cache(kv_bf16: torch.Tensor) -> torch.Tensor:
    """Pack paged BF16 KV into Mate's official MODEL1 page layout.

    The page payload stores all 576 NoPE/RoPE bytes first and the eight scale
    bytes for each token after that payload.  Pages are padded to a 576-byte
    boundary, so simply making a contiguous ``[blocks, page, 584]`` tensor is
    not equivalent.  This follows ``mate/tests/test_sparse_mla.py`` exactly.
    """
    if kv_bf16.ndim != 4 or kv_bf16.shape[2:] != (1, 512):
        raise ValueError(
            f"MODEL1 expects [blocks, page, 1, 512], got {tuple(kv_bf16.shape)}"
        )
    num_blocks, page_size, _, _ = kv_bf16.shape
    bytes_per_token = 584
    padded_page_bytes = (page_size * bytes_per_token + 575) // 576 * 576
    # MUSA muDNN does not implement FP8 Fill; the official helper uses empty
    # storage as well, and every logical payload/scale byte is written below.
    result = torch.empty(
        (num_blocks, padded_page_bytes),
        dtype=torch.float8_e4m3fn,
        device=kv_bf16.device,
    )
    logical = result[:, : page_size * bytes_per_token]
    payload = logical[:, : page_size * 576].view(
        num_blocks, page_size, 576
    )
    nope_fp8 = payload[:, :, :448]
    rope_bf16 = payload[:, :, 448:].view(torch.bfloat16)
    scale_bytes = logical[:, page_size * 576 :].view(
        num_blocks, page_size, 8
    ).view(torch.uint8)
    rope_bf16.copy_(kv_bf16[:, :, 0, 448:])

    nope = kv_bf16[:, :, 0, :448].float()
    for tile_idx in range(7):
        tile = nope[:, :, tile_idx * 64 : (tile_idx + 1) * 64]
        scale_inv = tile.abs().max(dim=-1).values / 448.0
        scale_inv = torch.pow(2, torch.clamp_min(scale_inv, 1e-4).log2().ceil())
        scale_bytes[:, :, tile_idx] = (
            torch.log2(scale_inv) + 127
        ).to(torch.uint8)
        nope_fp8[:, :, tile_idx * 64 : (tile_idx + 1) * 64] = (
            tile / scale_inv.unsqueeze(-1)
        ).to(torch.float8_e4m3fn)
    return logical.view(torch.uint8).view(
        num_blocks, page_size, 1, bytes_per_token
    )


def _dequant_model1_kv_cache(cache: torch.Tensor) -> torch.Tensor:
    """Unpack the paged MODEL1 cache for the independent Torch reference."""
    num_blocks, page_size, heads, bytes_per_token = cache.shape
    if heads != 1 or bytes_per_token != 584:
        raise ValueError(f"invalid MODEL1 cache shape: {tuple(cache.shape)}")
    logical_page_bytes = page_size * bytes_per_token
    page_stride_bytes = cache.view(torch.uint8).stride(0)
    page_bytes = torch.as_strided(
        cache.view(torch.uint8),
        (num_blocks, page_stride_bytes),
        (page_stride_bytes, 1),
    )
    payload = page_bytes[:, : page_size * 576].view(
        num_blocks, page_size, 576
    )
    nope_fp8 = payload[:, :, :448].view(torch.float8_e4m3fn)
    rope_bf16 = payload[:, :, 448:].view(torch.bfloat16)
    scale_bytes = page_bytes[
        :, page_size * 576 : logical_page_bytes
    ].view(num_blocks, page_size, 8)[:, :, :7]
    scale_bits = scale_bytes.to(torch.int32) << 23
    scales = scale_bits.view(torch.float32).repeat_interleave(64, dim=-1)
    nope = nope_fp8.float() * scales
    return torch.cat((nope, rope_bf16.float()), dim=-1).view(-1, 1, 512)


def _make_page_table(batch: int, pages_per_seq: int, device: torch.device) -> torch.Tensor:
    page_table = torch.empty((batch, pages_per_seq), dtype=torch.int32)
    for batch_id in range(batch):
        start = batch_id * pages_per_seq
        page_table[batch_id] = torch.arange(
            start, start + pages_per_seq, dtype=torch.int32
        )
    return page_table.to(device=device)


def _make_physical_indices(
    batch: int,
    total_seq_len: int,
    selected_len: int,
    page_size: int,
    device: torch.device,
) -> torch.Tensor:
    pages_per_seq = total_seq_len // page_size
    page_ids = torch.arange(selected_len, dtype=torch.int32) // page_size
    offsets = torch.arange(selected_len, dtype=torch.int32) % page_size
    local = page_ids * page_size + offsets
    rows = [local + batch_id * pages_per_seq * page_size for batch_id in range(batch)]
    return torch.stack(rows, dim=0).view(batch, 1, selected_len).to(device=device)


class TestDeepSeekV4SglangMate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch_musa  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest(f"torch_musa unavailable: {exc}") from exc
        if not hasattr(torch, "musa") or not torch.musa.is_available():
            raise unittest.SkipTest("MUSA is not available")
        cls.device = torch.device(DEVICE_NAME)
        torch.musa.set_device(cls.device)
        if SEQ_LEN % 64 != 0:
            raise unittest.SkipTest("SEQ_LEN must be a multiple of 64")
        if TOPK % 64 != 0 or TOPK > SEQ_LEN:
            raise unittest.SkipTest("TOPK must be a <=SEQ_LEN multiple of 64")
        cls.sglang_tilelang, cls.mate_deep_gemm, cls.sglang_flashmla, cls.mate_flashmla = _load_backends()

    def test_dsa_indexer_sglang_tilelang_vs_mate(self) -> None:
        """Compare the two score kernels before the separate TopK stage."""
        torch.manual_seed(1001)
        batch = BATCH
        page_size = 64
        num_blocks_per_seq = (SEQ_LEN + page_size - 1) // page_size
        num_blocks = batch * num_blocks_per_seq
        # Mate's paged MQA logits implementation currently supports 32/64
        # query heads; SGLang supports the same 32-head configuration.
        heads = 32
        q = torch.randn(
            (batch, 1, heads, 128), dtype=torch.bfloat16
        ).to(torch.float8_e4m3fn).to(self.device)
        cache = _make_indexer_cache(num_blocks, page_size, 128, self.device)
        weights = torch.randn((batch, heads), dtype=torch.float32, device=self.device)
        seq_lens = torch.full((batch,), SEQ_LEN, dtype=torch.int32, device=self.device)
        page_table = _make_page_table(batch, num_blocks_per_seq, self.device)
        mate_metadata = self.mate_deep_gemm.get_paged_mqa_logits_metadata(
            seq_lens, page_size
        )

        def sglang_fn():
            return self.sglang_tilelang.tilelang_fp8_paged_mqa_logits(
                q,
                cache,
                weights,
                seq_lens,
                page_table,
                None,
                SEQ_LEN,
                False,
            )

        def mate_fn():
            return self.mate_deep_gemm.fp8_paged_mqa_logits(
                q,
                cache,
                weights,
                seq_lens,
                page_table,
                mate_metadata,
                SEQ_LEN,
                False,
            )

        sglang_out = sglang_fn()
        mate_out = mate_fn()
        cache_rows = cache.view(torch.uint8).view(num_blocks, -1)
        indexer_cache = cache_rows[:, : page_size * 128].view(
            torch.float8_e4m3fn
        ).reshape(-1, 128)
        indexer_scale = cache_rows[:, page_size * 128 :].view(
            torch.float32
        ).reshape(-1)
        logical_tokens = torch.arange(SEQ_LEN, device=self.device)
        physical_tokens = torch.gather(
            page_table.long(),
            1,
            (logical_tokens // page_size)[None, :].expand(batch, -1),
        ) * page_size + logical_tokens[None, :] % page_size
        selected_indexer_cache = indexer_cache.float().index_select(
            0, physical_tokens.reshape(-1).long()
        ).view(batch, SEQ_LEN, 128)
        selected_indexer_scale = indexer_scale.index_select(
            0, physical_tokens.reshape(-1).long()
        ).view(batch, SEQ_LEN)
        dsa_ref = (
            torch.relu(
                torch.einsum(
                    "bhd,bkd->bhk", q[:, 0].float(), selected_indexer_cache.float()
                )
            )
            * weights[:, :, None]
        ).sum(dim=1) * selected_indexer_scale
        _sync(self.device)
        dsa_ref_diff = (sglang_out - dsa_ref).abs()
        torch.testing.assert_close(
            sglang_out,
            mate_out,
            rtol=2e-2,
            atol=2e-2,
            msg="SGLang TileLang and Mate DSA score outputs differ",
        )
        torch.testing.assert_close(
            mate_out,
            dsa_ref,
            rtol=2e-2,
            atol=2e-2,
            msg="Mate DSA score differs from Torch FP32 reference",
        )
        sglang_perf = _benchmark(sglang_fn, self.device)
        mate_perf = _benchmark(mate_fn, self.device)
        RESULTS["cases"]["dsa_indexer_score"] = {
            "sglang_tilelang": sglang_perf,
            "mate_fp8_paged_mqa_logits": mate_perf,
            "mate_over_sglang_mean_speedup": sglang_perf["mean_ms"] / mate_perf["mean_ms"],
            "correctness": {
                "max_backend_abs_diff": (sglang_out - mate_out).abs().max().item(),
                "max_reference_abs_diff": dsa_ref_diff.max().item(),
            },
            "note": "Both paths return full score tensors; TopK is not included.",
        }
        print(
            f"DSA reference max diff: {dsa_ref_diff.max().item():.6g}",
            flush=True,
        )
        print("DSA score SGLang:", sglang_perf)
        print("DSA score Mate:", mate_perf)

    def test_sparse_attention_sglang_wrapper_vs_mate(self) -> None:
        """Compare SGLang's flash_mla wrapper against Mate's direct API."""
        torch.manual_seed(1002)
        batch = BATCH
        page_size = 64
        pages_per_seq = SEQ_LEN // page_size
        num_blocks = batch * pages_per_seq
        heads = 16
        q = torch.randn(
            (batch, 1, heads, 512), dtype=torch.bfloat16, device=self.device
        )
        # Build valid MODEL1 bytes from BF16 values.  Random uint8 data can
        # compile and launch but is not a legal FP8/E8M0 cache representation.
        kv = torch.randn(
            (num_blocks, page_size, 1, 512),
            dtype=torch.bfloat16,
            device=self.device,
        ) * 0.1
        cache = _build_model1_kv_cache(kv)
        indices = _make_physical_indices(
            batch, SEQ_LEN, TOPK, page_size, self.device
        )
        # Sparse MODEL1 decode uses logical token indices directly and follows
        # Mate's official sparse-decode ABI, where cache_seqlens is None.  A
        # dense cache length here selects a different metadata interpretation.
        cache_seqlens = None
        topk_length = torch.full(
            (batch,), TOPK, dtype=torch.int32, device=self.device
        )
        softmax_scale = 512 ** -0.5

        mate_metadata, mate_num_splits = self.mate_flashmla.get_mla_metadata(
            cache_seqlens=cache_seqlens,
            num_q_tokens_per_head_k=heads,
            num_heads_k=1,
            num_heads_q=heads,
            is_fp8_kvcache=True,
            topk=TOPK,
            q=q,
            bs=batch,
            topk_length=topk_length,
        )
        # MODEL1 currently writes five of the eight scheduler words.  Clear the
        # reserved tail because stale allocator bytes can affect the MP31 path.
        mate_metadata[:, 5:].zero_()
        # The SGLang-compatible package owns its scheduler metadata.  Do not
        # alias Mate's mutable scheduler buffers: the device kernel may update
        # them while building its launch state, which would invalidate an A/B.
        sglang_metadata, _ = self.sglang_flashmla.get_mla_metadata(
            cache_seqlens=cache_seqlens,
            num_q_tokens_per_head_k=heads,
            num_heads_k=1,
            num_heads_q=heads,
            is_fp8_kvcache=True,
            topk=TOPK,
            q=q,
            bs=batch,
            topk_length=topk_length,
        )
        sglang_metadata.tile_scheduler_metadata[:, 5:].zero_()

        def mate_fn():
            return self.mate_flashmla.flash_mla_with_kvcache(
                q=q,
                k_cache=cache,
                block_table=None,
                cache_seqlens=cache_seqlens,
                head_dim_v=512,
                tile_scheduler_metadata=mate_metadata,
                num_splits=mate_num_splits,
                softmax_scale=softmax_scale,
                causal=False,
                is_fp8_kvcache=True,
                indices=indices,
                topk_length=topk_length,
            )

        def sglang_fn():
            return self.sglang_flashmla.flash_mla_with_kvcache(
                q=q,
                k_cache=cache,
                block_table=None,
                cache_seqlens=cache_seqlens,
                head_dim_v=512,
                tile_scheduler_metadata=sglang_metadata,
                num_splits=None,
                softmax_scale=softmax_scale,
                causal=False,
                is_fp8_kvcache=True,
                indices=indices,
                topk_length=topk_length,
            )

        mate_out, mate_lse = mate_fn()
        sglang_out, sglang_lse = sglang_fn()
        kv_dequant = _dequant_model1_kv_cache(cache)
        selected_kv = kv_dequant[:, 0].index_select(
            0, indices.reshape(-1).long()
        ).view(batch, TOPK, 512)
        ref_logits = torch.einsum(
            "bhd,bkd->bhk", q[:, 0].float(), selected_kv
        ) * softmax_scale
        ref_lse = torch.logsumexp(ref_logits, dim=-1).unsqueeze(-1)
        ref_out = torch.einsum(
            "bhk,bkd->bhd", torch.softmax(ref_logits, dim=-1), selected_kv
        ).unsqueeze(1)
        _sync(self.device)
        out_diff = (sglang_out.float() - mate_out.float()).abs()
        lse_diff = (sglang_lse.float() - mate_lse.float()).abs()
        ref_out_diff = (mate_out.float() - ref_out.float()).abs()
        ref_lse_diff = (mate_lse.float() - ref_lse.float()).abs()
        metadata_diff = (
            sglang_metadata.tile_scheduler_metadata.to(torch.int64)
            - mate_metadata.to(torch.int64)
        ).abs().max()
        split_diff = (
            sglang_metadata.num_splits.to(torch.int64)
            - mate_num_splits.to(torch.int64)
        ).abs().max()
        print(
            "Attention compare:"
            f" max_out_diff={out_diff.max().item():.6g}"
            f" max_lse_diff={lse_diff.max().item():.6g}"
            f" max_ref_out_diff={ref_out_diff.max().item():.6g}"
            f" max_ref_lse_diff={ref_lse_diff.max().item():.6g}"
            f" max_metadata_diff={metadata_diff.item()}"
            f" max_num_splits_diff={split_diff.item()}"
            f" finite_out={bool(torch.isfinite(sglang_out).all() and torch.isfinite(mate_out).all())}"
            f" finite_lse={bool(torch.isfinite(sglang_lse).all() and torch.isfinite(mate_lse).all())}",
            flush=True,
        )
        torch.testing.assert_close(
            sglang_out,
            mate_out,
            rtol=2e-2,
            atol=2e-2,
            msg="SGLang FlashMLA wrapper and Mate sparse MLA outputs differ",
        )
        torch.testing.assert_close(
            sglang_lse,
            mate_lse,
            rtol=2e-2,
            atol=2e-2,
            msg="SGLang FlashMLA wrapper and Mate LSE outputs differ",
        )
        torch.testing.assert_close(
            mate_out.float(),
            ref_out,
            rtol=2e-2,
            atol=2e-2,
            msg="Mate sparse MLA output differs from Torch FP32 reference",
        )
        torch.testing.assert_close(
            mate_lse.float(),
            ref_lse,
            rtol=2e-2,
            atol=2e-2,
            msg="Mate sparse MLA LSE differs from Torch FP32 reference",
        )
        sglang_perf = _benchmark(sglang_fn, self.device)
        mate_perf = _benchmark(mate_fn, self.device)
        RESULTS["cases"]["sparse_attention_decode"] = {
            "sglang_flash_mla_wrapper": sglang_perf,
            "mate_flashmla_direct": mate_perf,
            "mate_over_sglang_mean_speedup": sglang_perf["mean_ms"] / mate_perf["mean_ms"],
            "correctness": {
                "max_backend_output_abs_diff": out_diff.max().item(),
                "max_backend_lse_abs_diff": lse_diff.max().item(),
                "max_reference_output_abs_diff": ref_out_diff.max().item(),
                "max_reference_lse_abs_diff": ref_lse_diff.max().item(),
            },
            "note": "workspace_28 SGLang-compatible flash_mla wrapper forwards to Mate on MUSA; this measures wrapper overhead, not two different kernels.",
        }
        print("Attention SGLang wrapper:", sglang_perf)
        print("Attention Mate direct:", mate_perf)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--json", default=os.environ.get("XLLM_DSV4_BENCH_JSON"))
    parser.add_argument(
        "--case",
        choices=("all", "dsa", "attention"),
        default=os.environ.get("XLLM_DSV4_BENCH_CASE", "all"),
    )
    parser.add_argument("--help", action="store_true")
    args, _ = parser.parse_known_args(argv)
    if args.help:
        print(__doc__)
        raise SystemExit(0)
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    if args.case == "dsa":
        suite = unittest.defaultTestLoader.loadTestsFromName(
            "test_dsa_indexer_sglang_tilelang_vs_mate",
            TestDeepSeekV4SglangMate,
        )
    elif args.case == "attention":
        suite = unittest.defaultTestLoader.loadTestsFromName(
            "test_sparse_attention_sglang_wrapper_vs_mate",
            TestDeepSeekV4SglangMate,
        )
    else:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDeepSeekV4SglangMate)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    RESULTS["success"] = result.wasSuccessful()
    output_path = args.json
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(RESULTS, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote benchmark report: {output_path}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
