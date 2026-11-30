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
"""Validate Mate native MLA left padding against the compact-cache ABI."""

from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import tvm_ffi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops-so", type=Path, required=True)
    parser.add_argument("--baseline-ops-so", type=Path)
    parser.add_argument("--heads", type=int, default=128)
    parser.add_argument("--active-lens", default="128,4096")
    parser.add_argument("--leftpads", default="1,17,63")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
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
    if not args.ops_so.is_file():
        raise FileNotFoundError(args.ops_so)

    torch.musa.set_device(0)
    torch.manual_seed(20260802)
    device = torch.device("musa:0")
    dtype = torch.bfloat16
    page_size = 64
    scale = 1.0 / math.sqrt(576.0)
    module = tvm_ffi.load_module(str(args.ops_so))
    compact_mla = module.get_function("mla")
    leftpad_mla = module.get_function("mla_leftpad")
    baseline_compact_mla = None
    if args.baseline_ops_so is not None:
        if not args.baseline_ops_so.is_file():
            raise FileNotFoundError(args.baseline_ops_so)
        baseline_module = tvm_ffi.load_module(str(args.baseline_ops_so))
        baseline_compact_mla = baseline_module.get_function("mla")
    active_lens = [int(value) for value in args.active_lens.split(",") if value]
    leftpads = [int(value) for value in args.leftpads.split(",") if value]

    all_passed = True
    for active_len in active_lens:
        for leftpad in leftpads:
            visible_len = active_len + leftpad
            source_pages = math.ceil(visible_len / page_size)
            q_latent = torch.randn(
                (1, 1, args.heads, 512), device=device, dtype=dtype
            )
            q_rope = torch.randn(
                (1, 1, args.heads, 64), device=device, dtype=dtype
            )
            source_ckv = torch.randn(
                (source_pages, page_size, 1, 512), device=device, dtype=dtype
            )
            source_kpe = torch.randn(
                (source_pages, page_size, 1, 64), device=device, dtype=dtype
            )
            source_ckv.view(-1, 1, 512)[visible_len:].zero_()
            source_kpe.view(-1, 1, 64)[visible_len:].zero_()
            source_table = torch.arange(
                source_pages, device=device, dtype=torch.int32
            ).view(1, -1)
            source_len = torch.tensor([visible_len], device=device, dtype=torch.int32)
            leftpad_tensor = torch.tensor([leftpad], device=device, dtype=torch.int32)

            compact_pages = math.ceil(active_len / page_size)
            compact_ckv = torch.zeros(
                (compact_pages, page_size, 1, 512), device=device, dtype=dtype
            )
            compact_kpe = torch.zeros(
                (compact_pages, page_size, 1, 64), device=device, dtype=dtype
            )
            compact_ckv.view(-1, 1, 512)[:active_len].copy_(
                source_ckv.view(-1, 1, 512)[leftpad:visible_len]
            )
            compact_kpe.view(-1, 1, 64)[:active_len].copy_(
                source_kpe.view(-1, 1, 64)[leftpad:visible_len]
            )
            compact_table = torch.arange(
                compact_pages, device=device, dtype=torch.int32
            ).view(1, -1)
            compact_len = torch.tensor([active_len], device=device, dtype=torch.int32)
            compact_out = torch.empty(
                (1, 1, args.heads, 512), device=device, dtype=dtype
            )
            compact_lse = torch.empty(
                (1, 1, args.heads), device=device, dtype=torch.float32
            )
            leftpad_out = torch.empty_like(compact_out)
            leftpad_lse = torch.empty_like(compact_lse)

            def run_compact() -> None:
                compact_mla(
                    q_latent,
                    q_rope,
                    compact_ckv,
                    compact_kpe,
                    compact_table,
                    compact_len,
                    compact_out,
                    compact_lse,
                    scale,
                    False,
                )

            def run_leftpad() -> None:
                leftpad_mla(
                    q_latent,
                    q_rope,
                    source_ckv,
                    source_kpe,
                    source_table,
                    source_len,
                    leftpad_tensor,
                    leftpad_out,
                    leftpad_lse,
                    scale,
                    False,
                )

            def run_baseline_compact() -> None:
                assert baseline_compact_mla is not None
                baseline_compact_mla(
                    q_latent,
                    q_rope,
                    compact_ckv,
                    compact_kpe,
                    compact_table,
                    compact_len,
                    compact_out,
                    compact_lse,
                    scale,
                    False,
                )

            for _ in range(args.warmup):
                run_compact()
                run_leftpad()
            synchronize()
            run_compact()
            run_leftpad()
            synchronize()
            output_max_abs = (
                compact_out.float() - leftpad_out.float()
            ).abs().max().item()
            lse_max_abs = (compact_lse - leftpad_lse).abs().max().item()
            compact_ms = [elapsed_ms(run_compact) for _ in range(args.repeats)]
            leftpad_ms = [elapsed_ms(run_leftpad) for _ in range(args.repeats)]
            baseline_ms = (
                [elapsed_ms(run_baseline_compact) for _ in range(args.repeats)]
                if baseline_compact_mla is not None
                else []
            )
            passed = output_max_abs <= 0.05 and lse_max_abs <= 0.02
            all_passed = all_passed and passed
            print(
                "RESULT "
                f"active={active_len} leftpad={leftpad} visible={visible_len} "
                f"output_max_abs={output_max_abs:.6f} "
                f"lse_max_abs={lse_max_abs:.6f} "
                f"compact_median_ms={statistics.median(compact_ms):.6f} "
                f"leftpad_median_ms={statistics.median(leftpad_ms):.6f} "
                f"baseline_compact_median_ms="
                f"{statistics.median(baseline_ms) if baseline_ms else float('nan'):.6f} "
                f"passed={str(passed).lower()}",
                flush=True,
            )

    print("MATE_MLA_LEFTPAD_PASS" if all_passed else "MATE_MLA_LEFTPAD_FAIL")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
