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

import argparse
import json

import torch
import torch_musa  # noqa: F401

import dsv4_fp8_moe_gemv_bench_ext as gemv_ext


def fp8_constant(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    # 0x38 is finite in E4M3. Constructing from bytes avoids a large temporary
    # BF16/FP32 allocation for the 768 MiB expert weights.
    return torch.full(shape, 0x38, dtype=torch.uint8, device=device).view(
        torch.float8_e4m3fn
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="musa:0")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--graph-iterations", type=int, default=1000)
    args = parser.parse_args()

    device = torch.device(args.device)
    hidden = 4096
    intermediate = 256
    experts = 256
    topk = 6
    input_tensor = torch.full(
        (1, hidden), 0.001, dtype=torch.bfloat16, device=device
    )
    local_ids = torch.arange(topk, dtype=torch.int32, device=device).view(1, topk)
    topk_weights = torch.full(
        (1, topk), 1.0 / topk, dtype=torch.float32, device=device
    )
    w13 = fp8_constant((experts, 2 * intermediate, hidden), device)
    w2 = fp8_constant((experts, hidden, intermediate), device)
    w13_scale = torch.ones(
        (experts, 2 * intermediate // 128, hidden // 128),
        dtype=torch.float32,
        device=device,
    )
    w2_scale = torch.ones(
        (experts, hidden // 128, intermediate // 128),
        dtype=torch.float32,
        device=device,
    )
    activated = torch.empty((topk, intermediate), dtype=torch.bfloat16, device=device)
    routed = torch.empty((topk, hidden), dtype=torch.bfloat16, device=device)
    output = torch.empty_like(input_tensor)

    def run() -> torch.Tensor:
        return gemv_ext.run(
            input_tensor,
            local_ids,
            topk_weights,
            w13,
            w13_scale,
            w2,
            w2_scale,
            activated,
            routed,
            output,
            0.0,
        )

    for _ in range(args.warmup):
        run()
    torch.musa.synchronize(device)
    start = torch.musa.Event(enable_timing=True)
    end = torch.musa.Event(enable_timing=True)
    start.record()
    for _ in range(args.iterations):
        run()
    end.record()
    end.synchronize()
    eager_us = start.elapsed_time(end) * 1000.0 / args.iterations

    graph = torch.musa.MUSAGraph()
    torch.musa.synchronize(device)
    with torch.musa.graph(graph):
        run()
    for _ in range(args.warmup):
        graph.replay()
    torch.musa.synchronize(device)
    graph_start = torch.musa.Event(enable_timing=True)
    graph_end = torch.musa.Event(enable_timing=True)
    graph_start.record()
    for _ in range(args.graph_iterations):
        graph.replay()
    graph_end.record()
    graph_end.synchronize()
    graph_us = (
        graph_start.elapsed_time(graph_end) * 1000.0 / args.graph_iterations
    )

    print(
        json.dumps(
            {
                "shape": {
                    "experts": experts,
                    "hidden": hidden,
                    "intermediate": intermediate,
                    "topk": topk,
                },
                "eager_us": round(eager_us, 3),
                "graph_us": round(graph_us, 3),
                "output_finite": bool(torch.isfinite(output.float()).all().item()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
