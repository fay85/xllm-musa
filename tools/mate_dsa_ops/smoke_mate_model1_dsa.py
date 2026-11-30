#!/usr/bin/env python3
"""Compare the exported MODEL1 sparse-MLA AOT against a torch reference."""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import time
from pathlib import Path

import torch


HEAD_DIM = 512
TOPK = 512
EXTRA_TOPK = 128
PAGE_SIZE = 128
PAYLOAD_BYTES = 576
BYTES_PER_TOKEN = 584


def quantize_model1(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    blocks, block_size, kv_heads, dim = kv.shape
    assert block_size == PAGE_SIZE and kv_heads == 1 and dim == HEAD_DIM
    page_stride = (
        (block_size * BYTES_PER_TOKEN + PAYLOAD_BYTES - 1) // PAYLOAD_BYTES
    ) * PAYLOAD_BYTES
    storage = torch.zeros(
        (blocks, page_stride), dtype=torch.uint8, device=kv.device
    )
    payload = storage[:, : block_size * PAYLOAD_BYTES].view(
        blocks, block_size, PAYLOAD_BYTES
    )
    scales = storage[
        :, block_size * PAYLOAD_BYTES : block_size * BYTES_PER_TOKEN
    ].view(blocks, block_size, 8)
    source = kv.squeeze(2)
    payload[:, :, 448:576].view(torch.bfloat16).copy_(source[:, :, 448:])
    scales[:, :, 7].zero_()
    fp8_nope = payload[:, :, :448].view(torch.float8_e4m3fn)
    for group in range(7):
        tile = source[:, :, group * 64 : (group + 1) * 64].float()
        scale = tile.abs().amax(dim=-1) / 448.0
        scale = torch.pow(2.0, torch.clamp_min(scale, 1.0e-4).log2().ceil())
        scales[:, :, group] = (torch.log2(scale) + 127).to(torch.uint8)
        fp8_nope[:, :, group * 64 : (group + 1) * 64] = (
            tile / scale.unsqueeze(-1)
        ).to(torch.float8_e4m3fn)
    logical = storage[:, : block_size * BYTES_PER_TOKEN].view(
        blocks, block_size, 1, BYTES_PER_TOKEN
    )
    return storage, logical


def dequantize_model1(storage: torch.Tensor) -> torch.Tensor:
    blocks, page_stride = storage.shape
    payload = storage[:, : PAGE_SIZE * PAYLOAD_BYTES].view(
        blocks, PAGE_SIZE, PAYLOAD_BYTES
    )
    scales = storage[
        :, PAGE_SIZE * PAYLOAD_BYTES : PAGE_SIZE * BYTES_PER_TOKEN
    ].view(blocks, PAGE_SIZE, 8)
    nope = payload[:, :, :448].view(torch.float8_e4m3fn).float()
    scale_bits = scales[:, :, :7].to(torch.int32) << 23
    scale_values = scale_bits.view(torch.float32).repeat_interleave(64, dim=-1)
    rope = payload[:, :, 448:576].view(torch.bfloat16).float()
    return torch.cat((nope * scale_values, rope), dim=-1).view(-1, 512)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_root = repo_root / "local" / "mate_cached_ops"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ops-root",
        type=Path,
        default=Path(os.environ.get("FLASHINFER_OPS_PATH", default_root)),
    )
    parser.add_argument(
        "--tilelang-runtime",
        type=Path,
        default=Path(
            "/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtvm.so"
        ),
    )
    parser.add_argument("--heads", type=int, choices=(8, 16, 64), default=16)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--input-scale", type=float, default=0.1)
    parser.add_argument("--main-length", type=int, default=TOPK)
    parser.add_argument("--extra-length", type=int, default=EXTRA_TOPK)
    parser.add_argument("--benchmark-warmup", type=int, default=10)
    parser.add_argument("--benchmark-iterations", type=int, default=0)
    parser.add_argument(
        "--preload-uri",
        action="append",
        default=[],
        help="Load another AOT module first to detect cross-module registry collisions.",
    )
    parser.add_argument(
        "--reload-count",
        type=int,
        default=1,
        help="Load the decode AOT repeatedly to reproduce multi-worker module loading.",
    )
    parser.add_argument(
        "--mla-ops-uri",
        default="mla_ops",
        help="Load cached FlashMLA metadata ops instead of rebuilding donor sources.",
    )
    args = parser.parse_args()
    heads = args.heads
    batch = args.batch
    if batch <= 0:
        raise ValueError("--batch must be positive")
    if not math.isfinite(args.input_scale) or args.input_scale <= 0:
        raise ValueError("--input-scale must be finite and positive")
    if not 0 <= args.main_length <= TOPK:
        raise ValueError(f"--main-length must be in [0, {TOPK}]")
    if not 0 <= args.extra_length <= EXTRA_TOPK:
        raise ValueError(f"--extra-length must be in [0, {EXTRA_TOPK}]")
    if args.benchmark_warmup < 0 or args.benchmark_iterations < 0:
        raise ValueError("benchmark counts must be non-negative")
    if args.reload_count <= 0:
        raise ValueError("--reload-count must be positive")
    uri = f"dsa_model1_h{heads}_topk512_extra128_bs128"

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    import mate
    import torch_musa  # noqa: F401
    import tvm_ffi

    if not torch.musa.is_available():
        raise RuntimeError("MUSA is unavailable")
    aot_path = args.ops_root / uri / f"{uri}.so"
    if not aot_path.is_file():
        raise FileNotFoundError(aot_path)
    ctypes.CDLL(str(args.tilelang_runtime), mode=ctypes.RTLD_GLOBAL)
    mla_ops_path = (
        args.ops_root / args.mla_ops_uri / f"{args.mla_ops_uri}.so"
    )
    if not mla_ops_path.is_file():
        raise FileNotFoundError(mla_ops_path)
    mla_ops_module = tvm_ffi.load_module(str(mla_ops_path))
    mate.flashmla._get_module = lambda: mla_ops_module
    preloaded_modules = []
    for preload_uri in args.preload_uri:
        preload_path = args.ops_root / preload_uri / f"{preload_uri}.so"
        if not preload_path.is_file():
            raise FileNotFoundError(preload_path)
        preloaded_modules.append(tvm_ffi.load_module(str(preload_path)))
    decode_modules = [
        tvm_ffi.load_module(str(aot_path)) for _ in range(args.reload_count)
    ]
    run = decode_modules[-1].get_function("main")

    torch.manual_seed(0)
    device = torch.device("musa")
    main_tokens = 1024
    extra_tokens = 128
    q = torch.randn(
        (batch, 1, heads, HEAD_DIM), dtype=torch.bfloat16, device=device
    ) * args.input_scale
    main_kv = torch.randn(
        (main_tokens // PAGE_SIZE, PAGE_SIZE, 1, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    ) * args.input_scale
    extra_kv = torch.randn(
        (extra_tokens // PAGE_SIZE, PAGE_SIZE, 1, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    ) * args.input_scale
    main_storage, _ = quantize_model1(main_kv)
    extra_storage, _ = quantize_model1(extra_kv)
    indices = torch.full(
        (batch, 1, 1, TOPK), -1, dtype=torch.int32, device=device
    )
    if args.main_length:
        indices[..., : args.main_length] = torch.arange(
            args.main_length, dtype=torch.int32, device=device
        )
    extra_indices = torch.full(
        (batch, 1, 1, EXTRA_TOPK), -1, dtype=torch.int32, device=device
    )
    if args.extra_length:
        extra_indices[..., : args.extra_length] = torch.arange(
            args.extra_length, dtype=torch.int32, device=device
        )
    topk_length = torch.full(
        (batch,), args.main_length, dtype=torch.int32, device=device
    )
    extra_topk_length = torch.full(
        (batch,), args.extra_length, dtype=torch.int32, device=device
    )
    sink = torch.linspace(-1.0, 1.0, heads, dtype=torch.float32, device=device)

    metadata, splits = mate.flashmla.get_mla_metadata(
        cache_seqlens=None,
        num_q_tokens_per_head_k=heads,
        num_heads_k=1,
        num_heads_q=heads,
        is_fp8_kvcache=True,
        topk=TOPK,
        extra_topk=EXTRA_TOPK,
        q=q,
        bs=batch,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
    )
    parts = metadata.size(0)
    glse = torch.empty(
        (batch + parts, 1, heads), dtype=torch.float32, device=device
    )
    partial = torch.empty(
        (batch + parts, 1, heads, HEAD_DIM),
        dtype=torch.float32,
        device=device,
    )
    output = torch.empty_like(q)
    lse = torch.empty((batch, heads, 1), dtype=torch.float32, device=device)

    run(
        q,
        main_storage.view(torch.float8_e4m3fn),
        main_storage.view(torch.bfloat16),
        main_storage,
        indices,
        topk_length,
        extra_storage.view(torch.float8_e4m3fn),
        extra_storage.view(torch.bfloat16),
        extra_storage,
        extra_indices,
        extra_topk_length,
        sink,
        metadata,
        splits,
        glse,
        partial,
        output,
        lse,
    )
    torch.musa.synchronize()

    main_dequant = dequantize_model1(main_storage)[: args.main_length]
    extra_dequant = dequantize_model1(extra_storage)[: args.extra_length]
    selected = torch.cat((main_dequant, extra_dequant), dim=0)
    logits = torch.einsum("bqhd,kd->bqhk", q.float(), selected)
    logits *= 1.0 / math.sqrt(HEAD_DIM)
    raw_lse = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    expected = torch.einsum("bqhk,kd->bqhd", probs, selected)
    expected *= torch.sigmoid(raw_lse - sink.view(1, 1, heads)).unsqueeze(-1)
    expected = expected.to(torch.bfloat16)

    max_abs = (output.float() - expected.float()).abs().max().item()
    if not torch.allclose(output, expected, atol=2e-3, rtol=2.01 / 128):
        raise RuntimeError(f"MODEL1 fused DSA mismatch: max_abs={max_abs}")
    print(f"MATE_MODEL1_DSA_SMOKE_PASS max_abs={max_abs:.6f}")

    if args.benchmark_iterations:
        def run_fused() -> None:
            run(
                q,
                main_storage.view(torch.float8_e4m3fn),
                main_storage.view(torch.bfloat16),
                main_storage,
                indices,
                topk_length,
                extra_storage.view(torch.float8_e4m3fn),
                extra_storage.view(torch.bfloat16),
                extra_storage,
                extra_indices,
                extra_topk_length,
                sink,
                metadata,
                splits,
                glse,
                partial,
                output,
                lse,
            )

        def run_reference() -> None:
            benchmark_logits = torch.einsum("bqhd,kd->bqhk", q.float(), selected)
            benchmark_logits *= 1.0 / math.sqrt(HEAD_DIM)
            benchmark_lse = torch.logsumexp(benchmark_logits, dim=-1)
            benchmark_probs = torch.softmax(benchmark_logits, dim=-1)
            benchmark_output = torch.einsum(
                "bqhk,kd->bqhd", benchmark_probs, selected
            )
            benchmark_output *= torch.sigmoid(
                benchmark_lse - sink.view(1, 1, heads)
            ).unsqueeze(-1)

        def benchmark(fn) -> float:
            for _ in range(args.benchmark_warmup):
                fn()
            torch.musa.synchronize()
            started = time.perf_counter()
            for _ in range(args.benchmark_iterations):
                fn()
            torch.musa.synchronize()
            return (time.perf_counter() - started) * 1000.0 / args.benchmark_iterations

        fused_ms = benchmark(run_fused)
        reference_ms = benchmark(run_reference)
        print(
            "MATE_MODEL1_DSA_BENCH "
            f"fused_ms={fused_ms:.6f} reference_ms={reference_ms:.6f} "
            f"speedup={reference_ms / fused_ms:.3f}x"
        )


if __name__ == "__main__":
    main()
