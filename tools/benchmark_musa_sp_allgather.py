#!/usr/bin/env python3
"""Microbenchmark DeepSeek-V4 SP all-gather layouts on one MUSA node."""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401 - registers the MCCL backend


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=313)
    parser.add_argument("--widths", type=int, nargs="+", default=[512, 2048, 512])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    return parser.parse_args()


def all_gather(input_tensor: torch.Tensor, output_tensor: torch.Tensor) -> None:
    work = dist.all_gather_into_tensor(
        output_tensor, input_tensor, group=dist.group.WORLD, async_op=True
    )
    work.wait()


def rank_max_ms(local_ms: float, device: torch.device) -> float:
    value = torch.tensor([local_ms], dtype=torch.float64, device=device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return float(value.cpu().item())


def bench(name, fn, warmup: int, iters: int, device: torch.device) -> None:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize(device)
    dist.barrier()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.musa.synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.0 / iters
    max_ms = rank_max_ms(elapsed_ms, device)
    if dist.get_rank() == 0:
        print(f"{name}: rank_max_ms={max_ms:.6f}", flush=True)


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.musa.set_device(local_rank)
    device = torch.device(f"musa:{local_rank}")
    dist.init_process_group(backend="mccl")
    world_size = dist.get_world_size()
    dtype = torch.bfloat16

    inputs = [
        torch.randn((args.tokens, width), dtype=dtype, device=device)
        for width in args.widths
    ]
    stacked_outputs = [
        torch.empty(
            (world_size, args.tokens, width), dtype=dtype, device=device
        )
        for width in args.widths
    ]
    fused_width = sum(args.widths)
    fused_output = torch.empty(
        (world_size, args.tokens, fused_width), dtype=dtype, device=device
    )

    def three_gathers_cat() -> None:
        for input_tensor, output_tensor in zip(inputs, stacked_outputs):
            all_gather(input_tensor, output_tensor)
            torch.cat(output_tensor.unbind(0), dim=0).contiguous()

    def three_gathers_view() -> None:
        for input_tensor, output_tensor in zip(inputs, stacked_outputs):
            all_gather(input_tensor, output_tensor)
            output_tensor.flatten(0, 1)

    def packed_one_gather() -> None:
        packed_input = torch.cat(inputs, dim=1)
        all_gather(packed_input, fused_output)
        fused_output.flatten(0, 1)

    if dist.get_rank() == 0:
        print(
            f"tokens={args.tokens} widths={args.widths} world_size={world_size} "
            f"warmup={args.warmup} iters={args.iters}",
            flush=True,
        )
    bench("three_gathers_cat", three_gathers_cat, args.warmup, args.iters, device)
    bench("three_gathers_view", three_gathers_view, args.warmup, args.iters, device)
    bench("packed_one_gather", packed_one_gather, args.warmup, args.iters, device)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
