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
"""Compare Mate MLA implementations or two isolated direct-kernel builds."""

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
    parser.add_argument(
        "--baseline-ops-so",
        type=Path,
        help="When set, compare ops-so's direct mla with this direct mla build.",
    )
    parser.add_argument("--active-lens", default="64,2500,4096")
    parser.add_argument("--heads", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--graph-direct",
        action="store_true",
        help="Capture ops-so's direct mla in a MUSA graph before comparison.",
    )
    parser.add_argument(
        "--graph-dispatch",
        action="store_true",
        help="Capture the scheduler/mla dispatcher in a MUSA graph.",
    )
    parser.add_argument(
        "--graph-both",
        action="store_true",
        help="Capture both direct MLA builds before timing an isolated A/B.",
    )
    parser.add_argument(
        "--dispatch-preinit-len",
        type=int,
        default=0,
        help="Prebuild dispatcher metadata for this KV length and replay with is_inited=true.",
    )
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
    if not args.ops_so.is_file():
        raise FileNotFoundError(args.ops_so)
    if args.baseline_ops_so is not None and not args.baseline_ops_so.is_file():
        raise FileNotFoundError(args.baseline_ops_so)
    if not torch.musa.is_available():
        raise RuntimeError("MUSA is not available")

    torch.musa.set_device(0)
    torch.manual_seed(20260802)
    device = torch.device("musa:0")
    dtype = torch.bfloat16
    page_size = 64
    scale = 1.0 / math.sqrt(576.0)
    module = tvm_ffi.load_module(str(args.ops_so))
    direct_mla = module.get_function("mla")
    if args.baseline_ops_so is None:
        reference_mla = module.get_function("dispatch_mla_impl_for_fa_interface")
        reference_kind = "dispatch"
    else:
        baseline_module = tvm_ffi.load_module(str(args.baseline_ops_so))
        reference_mla = baseline_module.get_function("mla")
        reference_kind = "baseline"
    active_lens = [int(value) for value in args.active_lens.split(",") if value]
    all_passed = True

    for active_len in active_lens:
        allocation_len = max(active_len, args.dispatch_preinit_len)
        pages = math.ceil(allocation_len / page_size)
        q_latent = torch.randn(
            (1, 1, args.heads, 512), device=device, dtype=dtype
        )
        q_rope = torch.randn(
            (1, 1, args.heads, 64), device=device, dtype=dtype
        )
        cache = torch.randn(
            (pages, page_size, 1, 576), device=device, dtype=dtype
        )
        cache.view(-1, 1, 576)[active_len:].zero_()
        ckv = cache[..., :512]
        kpe = cache[..., 512:]
        page_table = torch.arange(
            pages, device=device, dtype=torch.int32
        ).view(1, -1)
        cache_len = torch.tensor([active_len], device=device, dtype=torch.int32)
        direct_out = torch.empty(
            (1, 1, args.heads, 512), device=device, dtype=dtype
        )
        direct_lse = torch.empty(
            (1, 1, args.heads), device=device, dtype=torch.float32
        )
        reference_out = torch.empty_like(direct_out)
        reference_lse = torch.empty_like(direct_lse)
        workspace = torch.empty((16 * 1024 * 1024,), device=device, dtype=torch.uint8)

        def run_direct() -> None:
            direct_mla(
                q_latent,
                q_rope,
                ckv,
                kpe,
                page_table,
                cache_len,
                direct_out,
                direct_lse,
                scale,
                False,
            )

        reference_is_inited = False

        def run_reference() -> None:
            if reference_kind == "baseline":
                reference_mla(
                    q_latent,
                    q_rope,
                    ckv,
                    kpe,
                    page_table,
                    cache_len,
                    reference_out,
                    reference_lse,
                    scale,
                    reference_is_inited,
                )
            else:
                reference_mla(
                    q_latent,
                    q_rope,
                    ckv,
                    kpe,
                    cache_len,
                    page_table,
                    scale,
                    False,
                    None,
                    None,
                    reference_out,
                    reference_lse,
                    workspace,
                    False,
                )

        candidate_call = run_direct
        candidate_kind = "direct"
        reference_call = run_reference
        reference_label = reference_kind
        if args.graph_direct:
            for _ in range(3):
                run_direct()
            synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph):
                run_direct()
            candidate_call = graph.replay
            candidate_kind = "graph"
        elif args.graph_both:
            if args.baseline_ops_so is None:
                raise ValueError("--graph-both requires --baseline-ops-so")
            for _ in range(3):
                run_direct()
                run_reference()
            synchronize()
            candidate_graph = torch.musa.MUSAGraph()
            with torch.musa.graph(candidate_graph):
                run_direct()
            reference_graph = torch.musa.MUSAGraph()
            with torch.musa.graph(reference_graph):
                run_reference()
            candidate_call = candidate_graph.replay
            candidate_kind = "graph"
            reference_call = reference_graph.replay
            reference_label = "baseline_graph"
        elif args.graph_dispatch:
            if args.baseline_ops_so is not None:
                raise ValueError("--graph-dispatch cannot be combined with --baseline-ops-so")
            if args.dispatch_preinit_len > 0:
                cache_len.fill_(args.dispatch_preinit_len)
                reference_is_inited = False
                run_reference()
                synchronize()
                cache_len.fill_(active_len)
                reference_is_inited = True
            for _ in range(3):
                run_reference()
            synchronize()
            graph = torch.musa.MUSAGraph()
            with torch.musa.graph(graph):
                run_reference()
            candidate_call = graph.replay
            candidate_kind = "graph_dispatch"
            reference_call = run_direct
            reference_label = "direct"

        for _ in range(args.warmup):
            candidate_call()
            reference_call()
        synchronize()
        candidate_call()
        reference_call()
        synchronize()
        output_max_abs = (
            direct_out.float() - reference_out.float()
        ).abs().max().item()
        lse_max_abs = (direct_lse - reference_lse).abs().max().item()
        direct_ms = [elapsed_ms(candidate_call) for _ in range(args.repeats)]
        reference_ms = [elapsed_ms(reference_call) for _ in range(args.repeats)]
        passed = output_max_abs <= 0.05 and lse_max_abs <= 0.02
        all_passed = all_passed and passed
        print(
            "RESULT "
            f"active={active_len} pages={pages} "
            f"output_max_abs={output_max_abs:.6f} "
            f"lse_max_abs={lse_max_abs:.6f} "
            f"{candidate_kind}_median_ms={statistics.median(direct_ms):.6f} "
            f"{reference_label}_median_ms={statistics.median(reference_ms):.6f} "
            f"passed={str(passed).lower()}",
            flush=True,
        )

    label = "MATE_MLA_VARIANT" if args.baseline_ops_so is not None else "MATE_MLA_DISPATCH"
    print(f"{label}_{'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
