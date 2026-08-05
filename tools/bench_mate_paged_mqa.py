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
"""Validate and time Mate's DeepSeek-V4 C4 paged-MQA logits kernel.

This is deliberately a standalone contract test.  It exercises the shape used
by a 2.5K prefill with SP8 (about 313 local queries and 625 C4 entries), but
does not claim that xLLM's separate INT8 index cache has the required packed
FP8 cache layout.  A model integration must pass that cache-contract gate
separately.
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
import torch_musa  # noqa: F401


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=313)
    parser.add_argument("--context-len", type=int, default=625)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    return parser.parse_args()


def synchronize() -> None:
    torch.musa.synchronize()


def elapsed_ms(callable_) -> float:
    synchronize()
    start = time.perf_counter()
    callable_()
    synchronize()
    return (time.perf_counter() - start) * 1000.0


def main() -> int:
    args = parse_args()
    if not torch.musa.is_available():
        raise RuntimeError("MUSA is not available")
    if args.context_len <= 0 or args.batch_size <= 0:
        raise ValueError("--batch-size and --context-len must be positive")

    from mate import deep_gemm

    torch.musa.set_device(0)
    torch.manual_seed(20260729)
    device = torch.device("musa:0")
    block_size = 64
    heads = 64
    head_dim = 128
    cache_tokens = ((args.context_len + block_size - 1) // block_size) * block_size
    num_blocks = cache_tokens // block_size
    fp8 = torch.float8_e4m3fn

    q = (torch.randn(args.batch_size, 1, heads, head_dim, device=device) * 0.1).to(
        fp8
    )
    weights = torch.randn(args.batch_size, heads, device=device, dtype=torch.float32)
    cache = torch.empty(
        (num_blocks, block_size, 1, head_dim + 4), device=device, dtype=torch.uint8
    )
    cache_values = cache[..., :head_dim].view(fp8)
    cache_values.copy_(
        (torch.randn(num_blocks, block_size, 1, head_dim, device=device) * 0.1).to(fp8)
    )
    cache_scales = cache[..., head_dim:].view(torch.float32)
    cache_scales.fill_(1.0)
    context_lens = torch.full(
        (args.batch_size, 1), args.context_len, device=device, dtype=torch.int32
    )
    block_table = torch.arange(num_blocks, device=device, dtype=torch.int32).expand(
        args.batch_size, -1
    )
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(context_lens, block_size)

    def mate_call() -> torch.Tensor:
        return deep_gemm.fp8_paged_mqa_logits(
            q,
            cache,
            weights,
            context_lens,
            block_table,
            schedule_meta,
            cache_tokens,
            False,
        )

    def torch_reference() -> torch.Tensor:
        scores = torch.matmul(
            q.to(torch.float32).squeeze(1),
            cache_values.to(torch.float32).reshape(cache_tokens, head_dim).transpose(0, 1),
        )
        return (torch.relu(scores) * weights.unsqueeze(-1)).sum(dim=1)

    for _ in range(args.warmup):
        mate_call()
        torch_reference()
    synchronize()
    actual = mate_call()
    reference = torch_reference()
    synchronize()
    max_abs = (actual[:, : args.context_len] - reference[:, : args.context_len]).abs().max()
    mean_abs = (actual[:, : args.context_len] - reference[:, : args.context_len]).abs().mean()

    mate_ms = [elapsed_ms(mate_call) for _ in range(args.repeats)]
    torch_ms = [elapsed_ms(torch_reference) for _ in range(args.repeats)]
    print(
        "RESULT "
        f"batch={args.batch_size} context={args.context_len} cache_tokens={cache_tokens} "
        f"mate_median_ms={statistics.median(mate_ms):.3f} "
        f"torch_median_ms={statistics.median(torch_ms):.3f} "
        f"speedup={statistics.median(torch_ms) / statistics.median(mate_ms):.3f} "
        f"max_abs={max_abs.item():.6f} mean_abs={mean_abs.item():.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
