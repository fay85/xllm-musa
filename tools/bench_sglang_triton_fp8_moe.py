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

"""Microbenchmark SGLang's Triton FP8 MoE GEMMs on the local MUSA stack.

The reference module has many SGLang runtime dependencies.  This benchmark
loads only the two Triton JIT function definitions needed by fused_moe_kernel
from its source AST, keeping the measurement independent of the Python serving
stack and its Torch version.
"""

import argparse
import ast
import json
import sys
import types
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import triton
import triton.language as tl


DEFAULT_KERNEL_SOURCE = Path(
    "/data/nfs_shared/jiaming.wang/test/workspace_fp8_28/sglang/python/sglang/"
    "srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_kernels.py"
)


def load_fused_moe_kernel(source_path: Path):
    parsed = ast.parse(source_path.read_text(), filename=str(source_path))
    selected = [
        node
        for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"write_zeros_to_output", "fused_moe_kernel"}
    ]
    if len(selected) != 2:
        raise RuntimeError(f"failed to find Triton functions in {source_path}")
    module_name = "xllm_sglang_triton_fp8_moe_ast"
    module = types.ModuleType(module_name)
    module.__file__ = str(source_path)
    module.__dict__.update({"triton": triton, "tl": tl})
    sys.modules[module_name] = module
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(source_path), "exec"),
        module.__dict__,
    )
    return module.fused_moe_kernel


def fp8_constant(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.full(shape, 0x38, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )


class Fp8MoeGemm:
    def __init__(
        self,
        kernel,
        *,
        n: int,
        k: int,
        mul_routed_weight: bool,
        device: torch.device,
    ) -> None:
        self.kernel = kernel
        self.n = n
        self.k = k
        self.experts = 256
        self.topk = 6
        self.block_m = 64
        self.input = fp8_constant((self.topk, k), device)
        self.weight = fp8_constant((self.experts, n, k), device)
        self.output = torch.empty(
            (self.topk, n), dtype=torch.bfloat16, device=device
        )
        self.input_scale = torch.ones(
            (self.topk, k // 128), dtype=torch.float32, device=device
        )
        self.weight_scale = torch.ones(
            (self.experts, n // 128, k // 128),
            dtype=torch.float32,
            device=device,
        )
        self.topk_weights = torch.full(
            (1, self.topk), 1.0 / self.topk, dtype=torch.float32, device=device
        )
        # One active route per expert block. Padding uses num_valid_tokens as
        # the sentinel, matching SGLang's moe_align_block_size contract.
        sorted_ids = torch.full(
            (self.topk * self.block_m,),
            self.topk,
            dtype=torch.int32,
            device=device,
        )
        sorted_ids[:: self.block_m] = torch.arange(
            self.topk, dtype=torch.int32, device=device
        )
        self.sorted_ids = sorted_ids
        self.expert_ids = torch.arange(
            self.topk, dtype=torch.int32, device=device
        )
        self.num_tokens_post_padded = torch.full(
            (1,), self.topk * self.block_m, dtype=torch.int32, device=device
        )
        self.mul_routed_weight = mul_routed_weight

    def run(self) -> None:
        grid = (
            triton.cdiv(self.sorted_ids.numel(), self.block_m)
            * triton.cdiv(self.n, 128),
        )
        self.kernel[grid](
            self.input,
            None,
            self.weight,
            None,
            None,
            self.output,
            self.input_scale,
            self.weight_scale,
            self.topk_weights,
            self.sorted_ids,
            self.expert_ids,
            self.num_tokens_post_padded,
            None,
            self.n,
            self.k,
            self.sorted_ids.numel(),
            self.topk,
            self.input.stride(0),
            self.input.stride(1),
            self.weight.stride(0),
            self.weight.stride(2),
            self.weight.stride(1),
            0,
            0,
            self.output.stride(0),
            self.output.stride(1),
            self.input_scale.stride(0),
            self.input_scale.stride(1),
            self.weight_scale.stride(0),
            self.weight_scale.stride(2),
            self.weight_scale.stride(1),
            128,
            128,
            BLOCK_SIZE_M=self.block_m,
            BLOCK_SIZE_N=128,
            BLOCK_SIZE_K=128,
            GROUP_SIZE_M=16,
            MUL_ROUTED_WEIGHT=self.mul_routed_weight,
            top_k=1,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            per_channel_quant=False,
            even_Ks=True,
            c_sorted=False,
            filter_expert=True,
            swap_ab=False,
            FUSE_ADD_TO_OUTPUT=False,
            FUSE_SUM_ALL_REDUCE=False,
            ROUTER_TOPK=self.topk,
            num_warps=8,
            num_stages=1,
        )


def time_graph(run, *, warmup: int, iterations: int, device: torch.device) -> float:
    for _ in range(warmup):
        run()
    torch.musa.synchronize(device)
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        run()
    for _ in range(warmup):
        graph.replay()
    torch.musa.synchronize(device)
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel-source", type=Path, default=DEFAULT_KERNEL_SOURCE)
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()

    device = torch.device(args.device)
    kernel = load_fused_moe_kernel(args.kernel_source)
    w13 = Fp8MoeGemm(
        kernel, n=512, k=4096, mul_routed_weight=False, device=device
    )
    w2 = Fp8MoeGemm(
        kernel, n=4096, k=256, mul_routed_weight=True, device=device
    )
    w13_us = time_graph(
        w13.run, warmup=args.warmup, iterations=args.iterations, device=device
    )
    w2_us = time_graph(
        w2.run, warmup=args.warmup, iterations=args.iterations, device=device
    )
    print(
        json.dumps(
            {
                "triton_version": triton.__version__,
                "config": {
                    "block_m": 64,
                    "block_n": 128,
                    "block_k": 128,
                    "group_m": 16,
                    "num_warps": 8,
                    "num_stages": 1,
                },
                "w13_graph_us": round(w13_us, 3),
                "w2_graph_us": round(w2_us, 3),
                "gemm_total_graph_us": round(w13_us + w2_us, 3),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
