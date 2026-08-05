# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/jd-opensource/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare the MUSA IPC custom all-reduce with MCCL at xLLM shapes."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--so",
        type=Path,
        default=Path(__file__).parent / "build" / "libxllm_custom_ar.so",
    )
    parser.add_argument("--numel", type=int, nargs="+", default=[4096, 65536])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument(
        "--graph-iters",
        type=int,
        default=0,
        help="Validate varying-value graph replay and report replay latency.",
    )
    parser.add_argument(
        "--graph-ops-per-replay",
        type=int,
        default=1,
        help="Capture multiple all-reduces per replay to stress epoch ordering.",
    )
    parser.add_argument("--max-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument(
        "--handle-algorithm",
        type=int,
        choices=(0, 1, 2, 3, 4),
        default=0,
        help="Per-handle algorithm passed to custom_ar.set_algorithm().",
    )
    return parser.parse_args()


def _gather_ipc_handle(handle: torch.Tensor, device: torch.device) -> list[int]:
    device_handle = handle.to(device)
    gathered = [torch.empty_like(device_handle) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, device_handle)
    return [
        torch.ops._C_custom_ar.open_mem_handle(peer.cpu())
        if index != dist.get_rank()
        else 0
        for index, peer in enumerate(gathered)
    ]


def _create_shared_ptrs(
    size: int, device: torch.device
) -> tuple[list[int], int]:
    local_ptr, local_handle = (
        torch.ops._C_custom_ar.allocate_shared_buffer_and_handle(size)
    )
    ptrs = _gather_ipc_handle(local_handle, device)
    ptrs[dist.get_rank()] = local_ptr
    return ptrs, local_ptr


def _time_loop(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    started = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - started) * 1_000_000.0 / iters


def _all_gather_int64_list(
    values: list[int], device: torch.device
) -> list[list[int]]:
    local = torch.tensor(values, dtype=torch.int64, device=device)
    gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, local)
    return [tensor.cpu().tolist() for tensor in gathered]


def _expected_bf16_rank_sum(step: int, world_size: int) -> float:
    # Inputs are stored to BF16 before the kernel reads them.  Model that
    # per-rank rounding first (for example, 257 becomes 256), then match the
    # kernel's FP32 accumulation and final BF16 store.
    rank_values = torch.tensor(
        [float(rank + 1 + step) for rank in range(world_size)],
        dtype=torch.bfloat16,
    )
    return float(rank_values.float().sum().to(torch.bfloat16).float().item())


def _validate_graph_replay(
    numel: int,
    device: torch.device,
    custom_handle: int,
    registered_ptr: int,
    max_bytes: int,
    iters: int,
    use_registered_staging: bool,
    ops_per_replay: int,
) -> dict:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    graph_input = torch.zeros(numel, dtype=torch.bfloat16, device=device)
    graph_output = torch.empty_like(graph_input)
    graph = torch.musa.MUSAGraph()
    staging_ptr = registered_ptr if use_registered_staging else 0

    dist.barrier()
    torch.musa.synchronize()
    with torch.musa.graph(graph):
        for _ in range(ops_per_replay):
            torch.ops._C_custom_ar.all_reduce(
                custom_handle,
                graph_input,
                graph_output,
                staging_ptr,
                max_bytes,
            )
    torch.musa.synchronize()

    # A registered xLLM staging buffer should need no new graph metadata. The
    # direct-input case deliberately exercises the generic post-capture IPC
    # metadata exchange and registration ABI.
    local_handles, local_offsets = (
        torch.ops._C_custom_ar.get_graph_buffer_ipc_meta(custom_handle)
    )
    all_handles = _all_gather_int64_list(local_handles, device)
    all_offsets = _all_gather_int64_list(local_offsets, device)
    if local_offsets:
        if len(local_handles) % len(local_offsets) != 0:
            raise RuntimeError("invalid graph IPC handle payload")
        torch.ops._C_custom_ar.register_graph_buffers(
            custom_handle, all_handles, all_offsets
        )

    max_errors = []
    for step in range(iters):
        graph_input.fill_(float(rank + 1 + step))
        graph.replay()
        torch.musa.synchronize()
        expected = _expected_bf16_rank_sum(step, world_size)
        max_errors.append(
            float((graph_output.float() - expected).abs().max().cpu())
        )
    bad_steps = [(step, error) for step, error in enumerate(max_errors) if error != 0.0]
    if bad_steps:
        raise RuntimeError(
            "custom all-reduce graph replay mismatch: "
            f"registered_staging={use_registered_staging}, "
            f"first_bad_step={bad_steps[0][0]}, "
            f"first_error={bad_steps[0][1]}, "
            f"bad_step_count={len(bad_steps)}/{iters}, "
            f"max_error={max(error for _, error in bad_steps)}"
        )

    # Validate the ordering that serving actually uses: enqueue many Graph
    # replays back-to-back and synchronize only after the whole burst.  Keep a
    # device-side copy of every replay's output so a later replay cannot hide
    # an earlier stale/corrupt result by overwriting graph_output.
    graph_history = torch.empty(
        (iters, numel), dtype=graph_output.dtype, device=device
    )
    dist.barrier()
    torch.musa.synchronize()
    for step in range(iters):
        graph_input.fill_(float(rank + 1 + step))
        graph.replay()
        graph_history[step].copy_(graph_output)
    torch.musa.synchronize()
    expected_history = torch.tensor(
        [
            _expected_bf16_rank_sum(step, world_size)
            for step in range(iters)
        ],
        dtype=torch.float32,
        device=device,
    )
    burst_errors = (
        graph_history.float() - expected_history.view(-1, 1)
    ).abs().amax(dim=1)
    burst_bad_steps = torch.nonzero(burst_errors != 0.0).view(-1).cpu().tolist()
    if burst_bad_steps:
        first_bad_step = burst_bad_steps[0]
        raise RuntimeError(
            "custom all-reduce back-to-back graph replay mismatch: "
            f"registered_staging={use_registered_staging}, "
            f"first_bad_step={first_bad_step}, "
            f"first_error={float(burst_errors[first_bad_step].cpu())}, "
            f"bad_step_count={len(burst_bad_steps)}/{iters}, "
            f"max_error={float(burst_errors.max().cpu())}"
        )

    graph_input.zero_()
    dist.barrier()
    torch.musa.synchronize()
    started = time.perf_counter()
    for _ in range(iters):
        graph.replay()
    torch.musa.synchronize()
    replay_us = (time.perf_counter() - started) * 1_000_000.0 / iters
    local = torch.tensor([replay_us], dtype=torch.float64, device=device)
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    values = torch.stack(gathered).cpu()
    return {
        "mode": "registered_staging" if use_registered_staging else "direct_input",
        "numel": numel,
        "captured_buffer_count": len(local_offsets),
        "ops_per_replay": ops_per_replay,
        "varying_replays": iters,
        "max_error": max(max_errors, default=0.0),
        "back_to_back_max_error": float(burst_errors.max().cpu()),
        "replay_us_max": float(values[:, 0].max()),
        "replay_us_mean": float(values[:, 0].mean()),
    }


def _benchmark_shape(
    numel: int,
    device: torch.device,
    custom_handle: int,
    registered_ptr: int,
    max_bytes: int,
    warmup: int,
    iters: int,
) -> dict:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    value = float(rank + 1)

    custom_input = torch.full(
        (numel,), value, dtype=torch.bfloat16, device=device
    )
    torch.ops._C_custom_ar.all_reduce(
        custom_handle,
        custom_input,
        custom_input,
        registered_ptr,
        max_bytes,
    )
    torch.musa.synchronize()
    expected = world_size * (world_size + 1) / 2
    max_error = float((custom_input.float() - expected).abs().max().cpu())
    if max_error != 0.0:
        raise RuntimeError(
            f"custom all-reduce mismatch: numel={numel}, max_error={max_error}"
        )

    # Keep timed reductions numerically stable. Repeated SUM on rank-dependent
    # values overflows quickly and can mask transport/kernel failures.
    custom_input.zero_()
    mccl_input = torch.zeros_like(custom_input)
    dist.barrier()
    custom_us = _time_loop(
        lambda: torch.ops._C_custom_ar.all_reduce(
            custom_handle,
            custom_input,
            custom_input,
            registered_ptr,
            max_bytes,
        ),
        warmup,
        iters,
    )
    dist.barrier()
    mccl_us = _time_loop(
        lambda: dist.all_reduce(mccl_input, op=dist.ReduceOp.SUM),
        warmup,
        iters,
    )

    local = torch.tensor([custom_us, mccl_us], dtype=torch.float64, device=device)
    gathered = [torch.empty_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    values = torch.stack(gathered).cpu()
    return {
        "numel": numel,
        "bytes": numel * torch.empty((), dtype=torch.bfloat16).element_size(),
        "custom_us_max": float(values[:, 0].max()),
        "custom_us_mean": float(values[:, 0].mean()),
        "mccl_us_max": float(values[:, 1].max()),
        "mccl_us_mean": float(values[:, 1].mean()),
        "speedup_max_rank": float(values[:, 1].max() / values[:, 0].max()),
    }


def main() -> None:
    args = _parse_args()
    if not args.so.is_file():
        raise FileNotFoundError(args.so)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local_rank)
    device = torch.device(f"musa:{local_rank}")
    dist.init_process_group(backend="mccl")
    torch.ops.load_library(str(args.so.resolve()))

    meta_size = torch.ops._C_custom_ar.meta_size()
    meta_ptrs, local_meta_ptr = _create_shared_ptrs(
        meta_size + args.max_bytes, device
    )
    buffer_ptrs, local_buffer_ptr = _create_shared_ptrs(args.max_bytes, device)
    rank_data = torch.empty(8 * 1024 * 1024, dtype=torch.uint8, device=device)
    custom_handle = torch.ops._C_custom_ar.init_custom_ar(
        meta_ptrs,
        rank_data,
        dist.get_rank(),
        True,
    )
    torch.ops._C_custom_ar.set_algorithm(custom_handle, args.handle_algorithm)
    torch.ops._C_custom_ar.register_buffer(custom_handle, buffer_ptrs)

    results = [
        _benchmark_shape(
            numel,
            device,
            custom_handle,
            buffer_ptrs[dist.get_rank()],
            args.max_bytes,
            args.warmup,
            args.iters,
        )
        for numel in args.numel
    ]
    graph_results = []
    if args.graph_iters > 0:
        graph_results = [
            _validate_graph_replay(
                args.numel[0],
                device,
                custom_handle,
                buffer_ptrs[dist.get_rank()],
                args.max_bytes,
                args.graph_iters,
                use_registered_staging=True,
                ops_per_replay=args.graph_ops_per_replay,
            ),
            _validate_graph_replay(
                args.numel[0],
                device,
                custom_handle,
                buffer_ptrs[dist.get_rank()],
                args.max_bytes,
                args.graph_iters,
                use_registered_staging=False,
                ops_per_replay=args.graph_ops_per_replay,
            ),
        ]
    if dist.get_rank() == 0:
        print(
            json.dumps(
                {
                    "world_size": dist.get_world_size(),
                    "handle_algorithm": args.handle_algorithm,
                    "results": results,
                    "graph_replay": graph_results,
                },
                indent=2,
            )
        )

    dist.barrier()
    torch.musa.synchronize()
    torch.ops._C_custom_ar.dispose(custom_handle)
    torch.ops._C_custom_ar.free_shared_buffer(local_buffer_ptr)
    torch.ops._C_custom_ar.free_shared_buffer(local_meta_ptr)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
