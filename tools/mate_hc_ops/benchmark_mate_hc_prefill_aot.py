#!/usr/bin/env python3
"""Benchmark the two AOT stages used by xLLM's DeepSeek-V4 prefill mHC.

Load exactly one TileLang/Mate AOT per process.  Loading multiple standalone
TileLang AOTs can register the same tvm_ffi built-ins twice in this container.
The benchmark times already-materialized device tensors, matching the C++ hot
path rather than Python allocation or module-loading overhead.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import time
from pathlib import Path

import torch


HC_MULT = 4
HIDDEN_SIZE = 4096
HC_WIDTH = HC_MULT * HIDDEN_SIZE
MIX_WIDTH = HC_MULT * (2 + HC_MULT)
SPLITS = 32


def load_function(path: Path, name: str):
    import tvm_ffi

    if not path.is_file():
        raise FileNotFoundError(path)
    return tvm_ffi.load_module(str(path)).get_function(name)


def benchmark(call, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        call()
    torch.musa.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        call()
    torch.musa.synchronize()
    return (time.perf_counter() - started) * 1000.0 / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("prenorm", "big-fuse"), required=True)
    parser.add_argument("--tokens", type=int, default=313)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--ops-root",
        type=Path,
        default=Path(
            os.environ.get(
                "FLASHINFER_OPS_PATH",
                "/root/.cache/mate/0.2.4/mp31/cached_ops",
            )
        ),
    )
    args = parser.parse_args()
    if args.tokens <= 0 or args.warmup < 0 or args.iterations <= 0:
        raise ValueError("tokens and iterations must be positive; warmup must be >= 0")

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    import mate  # noqa: F401
    import tilelang  # noqa: F401
    import torch_musa  # noqa: F401
    import tvm_ffi  # noqa: F401

    # Keep the proven load order used by the other standalone Mate smoke tools.
    ctypes.CDLL(
        "/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtvm.so",
        mode=ctypes.RTLD_GLOBAL,
    )

    device = torch.device("musa:0")
    torch.manual_seed(20260728)
    residual = (
        torch.randn(
            (args.tokens, HC_MULT, HIDDEN_SIZE),
            dtype=torch.bfloat16,
            device=device,
        )
        / 10
    ).contiguous()

    if args.mode == "prenorm":
        uri = "mate_jit_tf32_hc_prenorm_64x32x32_3stages"
        run = load_function(args.ops_root / uri / f"{uri}.so", "tf32_hc_prenorm_gemm")
        weight = (
            torch.randn((MIX_WIDTH, HC_WIDTH), dtype=torch.float32, device=device)
            / 100
        ).contiguous()
        partials = torch.empty(
            (SPLITS, args.tokens, MIX_WIDTH), dtype=torch.float32, device=device
        )
        sqr_partials = torch.empty(
            (SPLITS, args.tokens), dtype=torch.float32, device=device
        )
        residual_flat = residual.view(args.tokens, HC_WIDTH)

        def call() -> None:
            run(residual_flat, weight, partials, sqr_partials, SPLITS)

        call()
        torch.musa.synchronize()
        actual_gemm = partials.sum(dim=0)
        actual_sqr = sqr_partials.sum(dim=0)
        reference_gemm = residual_flat.float() @ weight.t()
        reference_sqr = residual_flat.float().square().sum(dim=-1)
        gemm_max_abs = (actual_gemm - reference_gemm).abs().max().item()
        sqr_max_abs = (actual_sqr - reference_sqr).abs().max().item()
        elapsed_ms = benchmark(call, args.warmup, args.iterations)
        print(
            f"mode=prenorm tokens={args.tokens} splits={SPLITS} "
            f"ms={elapsed_ms:.6f} gemm_max_abs={gemm_max_abs:.6g} "
            f"sqr_max_abs={sqr_max_abs:.6g} "
            f"gemm_finite={bool(torch.isfinite(actual_gemm).all().item())} "
            f"sqr_finite={bool(torch.isfinite(actual_sqr).all().item())}"
        )
        return

    uri = "mhc_pre_big_fuse_ops"
    run = load_function(args.ops_root / uri / f"{uri}.so", "mhc_pre_big_fuse_kernel")
    # The fused stage consumes split-K partials.  Small random values keep the
    # nonlinear branches in a representative, numerically stable range.
    partials = (
        torch.randn(
            (SPLITS, args.tokens, MIX_WIDTH), dtype=torch.float32, device=device
        )
        / 100
    ).contiguous()
    sqr_partials = torch.full(
        (SPLITS, args.tokens),
        float(HC_WIDTH) / SPLITS,
        dtype=torch.float32,
        device=device,
    )
    scale = torch.ones((3,), dtype=torch.float32, device=device)
    base = torch.zeros((MIX_WIDTH,), dtype=torch.float32, device=device)
    post = torch.empty((args.tokens, HC_MULT), dtype=torch.float32, device=device)
    comb = torch.empty(
        (args.tokens, HC_MULT, HC_MULT), dtype=torch.float32, device=device
    )
    layer_input = torch.empty(
        (args.tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device
    )

    def call() -> None:
        run(
            partials,
            sqr_partials,
            scale,
            base,
            residual,
            post,
            comb,
            layer_input,
        )

    call()
    torch.musa.synchronize()
    elapsed_ms = benchmark(call, args.warmup, args.iterations)
    print(
        f"mode=big-fuse tokens={args.tokens} splits={SPLITS} ms={elapsed_ms:.6f} "
        f"post_finite={bool(torch.isfinite(post).all().item())} "
        f"comb_finite={bool(torch.isfinite(comb).all().item())} "
        f"layer_input_finite={bool(torch.isfinite(layer_input).all().item())} "
        f"post_range=[{post.min().item():.6g},{post.max().item():.6g}] "
        f"comb_range=[{comb.min().item():.6g},{comb.max().item():.6g}]"
    )


if __name__ == "__main__":
    main()
