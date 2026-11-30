#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""A/B Mate local sparse-prefill with direct KV views vs staged copies.

The xLLM bridge currently copies the already-contiguous main and extra KV
inputs into persistent workspaces before invoking the has-extra AOT.  This
tool keeps query/metadata/output identical and measures whether passing the
original tensors directly is ABI-correct and materially faster.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import time
from pathlib import Path

import torch


HEADS = 64
HEAD_DIM = 512
COMPRESSED_TOPK = 512
SWA_TOPK = 128
URI = "dsa_model1_local_prefill_h64_extra"


def bench(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - started) * 1000.0 / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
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
    parser.add_argument("--seq-len", type=int, default=2500)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=7)
    parser.add_argument("--compress-ratio", type=int, choices=(1, 4, 128), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    if args.seq_len <= 0 or args.world_size <= 0:
        raise ValueError("seq-len and world-size must be positive")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("rank must be in [0, world-size)")

    aot_path = args.ops_root / URI / f"{URI}.so"
    if not aot_path.is_file():
        raise FileNotFoundError(aot_path)

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    import mate  # noqa: F401
    import tilelang  # noqa: F401
    import torch_musa  # noqa: F401
    import tvm_ffi

    ctypes.CDLL(
        "/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtvm.so",
        mode=ctypes.RTLD_GLOBAL,
    )
    run = tvm_ffi.load_module(str(aot_path)).get_function("main")
    device = torch.device("musa")
    torch.manual_seed(20260803)

    local_tokens = math.ceil(args.seq_len / args.world_size)
    q_abs_start = min(args.rank * local_tokens, args.seq_len)
    q_len = max(0, min(local_tokens, args.seq_len - q_abs_start))
    if q_len == 0:
        raise ValueError("selected rank has no query rows")
    compressed_len = args.seq_len // args.compress_ratio if args.compress_ratio != 1 else 0

    q = torch.randn((q_len, HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
    kv = torch.randn((args.seq_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device)
    compressed = (
        torch.randn((compressed_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device)
        if compressed_len
        else None
    )
    sink = torch.linspace(-1.0, 1.0, HEADS, dtype=torch.float32, device=device)

    last_absolute_token = q_abs_start + q_len - 1
    if args.compress_ratio == 1:
        main_input = kv
        max_main_count = min(last_absolute_token + 1, args.seq_len)
    elif args.compress_ratio == 4:
        assert compressed is not None
        main_input = compressed
        max_main_count = min(COMPRESSED_TOPK, compressed_len)
    else:
        assert compressed is not None
        main_input = compressed
        max_main_count = min(
            compressed_len, (last_absolute_token + 1) // args.compress_ratio
        )
    main_topk = max(64, math.ceil(max_main_count / 64) * 64)

    main_indices = torch.full(
        (q_len, 1, main_topk), -1, dtype=torch.int32, device=device
    )
    main_lengths = torch.zeros((q_len,), dtype=torch.int32, device=device)
    extra_indices = torch.full(
        (q_len, 1, SWA_TOPK), -1, dtype=torch.int32, device=device
    )
    extra_lengths = torch.zeros((q_len,), dtype=torch.int32, device=device)
    for row in range(q_len):
        absolute_token = q_abs_start + row
        if args.compress_ratio == 1:
            main_count = min(absolute_token + 1, args.seq_len)
        elif args.compress_ratio == 4:
            main_count = min(
                COMPRESSED_TOPK,
                compressed_len,
                (absolute_token + 1) // args.compress_ratio,
            )
        else:
            main_count = min(
                compressed_len, (absolute_token + 1) // args.compress_ratio
            )
        main_lengths[row] = main_count
        if main_count:
            main_indices[row, 0, :main_count] = torch.arange(
                main_count, dtype=torch.int32, device=device
            )
        if args.compress_ratio != 1:
            swa_start = max(absolute_token - SWA_TOPK + 1, 0)
            swa_count = min(absolute_token + 1, args.seq_len) - swa_start
            extra_lengths[row] = swa_count
            extra_indices[row, 0, :swa_count] = torch.arange(
                swa_start,
                swa_start + swa_count,
                dtype=torch.int32,
                device=device,
            )

    staged_main = torch.empty_like(main_input)
    staged_extra = torch.empty_like(kv)
    direct_output = torch.empty_like(q)
    staged_output = torch.empty_like(q)
    direct_max = torch.empty((q_len, HEADS), dtype=torch.float32, device=device)
    direct_lse = torch.empty_like(direct_max)
    staged_max = torch.empty_like(direct_max)
    staged_lse = torch.empty_like(direct_max)

    def call_direct() -> None:
        run(
            q,
            main_input,
            main_indices,
            main_lengths,
            kv,
            extra_indices,
            extra_lengths,
            sink,
            direct_output,
            direct_max,
            direct_lse,
        )

    def copy_only() -> None:
        staged_main.copy_(main_input)
        staged_extra.copy_(kv)

    def call_staged_kernel() -> None:
        run(
            q,
            staged_main,
            main_indices,
            main_lengths,
            staged_extra,
            extra_indices,
            extra_lengths,
            sink,
            staged_output,
            staged_max,
            staged_lse,
        )

    def call_staged_total() -> None:
        copy_only()
        call_staged_kernel()

    copy_only()
    call_direct()
    call_staged_kernel()
    torch.musa.synchronize()
    output_abs = (direct_output.float() - staged_output.float()).abs().max().item()
    max_abs = (direct_max - staged_max).abs().max().item()
    lse_abs = (direct_lse - staged_lse).abs().max().item()
    if not torch.allclose(direct_output, staged_output, atol=0.0, rtol=0.0):
        raise RuntimeError(f"direct/staged output mismatch: {output_abs}")
    if not torch.allclose(direct_max, staged_max, atol=0.0, rtol=0.0):
        raise RuntimeError(f"direct/staged max mismatch: {max_abs}")
    if not torch.allclose(direct_lse, staged_lse, atol=0.0, rtol=0.0):
        raise RuntimeError(f"direct/staged lse mismatch: {lse_abs}")

    direct_ms = bench(call_direct, args.warmup, args.iterations)
    copy_ms = bench(copy_only, args.warmup, args.iterations)
    staged_kernel_ms = bench(call_staged_kernel, args.warmup, args.iterations)
    staged_total_ms = bench(call_staged_total, args.warmup, args.iterations)
    print(
        "MATE_LOCAL_PREFILL_DIRECT_KV_PASS "
        f"ratio={args.compress_ratio} seq={args.seq_len} rank={args.rank} "
        f"q_abs_start={q_abs_start} q_len={q_len} main_rows={main_input.size(0)} "
        f"extra_rows={kv.size(0)} main_topk={main_topk} "
        f"output_abs={output_abs:.6f} max_abs={max_abs:.6f} lse_abs={lse_abs:.6f}"
    )
    print(
        "MATE_LOCAL_PREFILL_DIRECT_KV_BENCH "
        f"iterations={args.iterations} direct_ms={direct_ms:.6f} "
        f"copy_only_ms={copy_ms:.6f} staged_kernel_ms={staged_kernel_ms:.6f} "
        f"staged_total_ms={staged_total_ms:.6f} "
        f"saved_ms={staged_total_ms - direct_ms:.6f}"
    )


if __name__ == "__main__":
    main()
