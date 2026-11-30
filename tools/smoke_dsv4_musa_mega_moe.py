#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.

"""Compare Mate MegaMoE with the replicated-token xLLM EP reference."""

from __future__ import annotations

import argparse
import os
import traceback
from typing import Tuple

import torch
import torch.distributed as dist

from mate import deep_gemm


FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0


def progress(rank: int, stage: str) -> None:
    print(f"rank={rank} stage={stage}", flush=True)


def quantize_per_token(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    assert cols % 128 == 0
    x_view = x.view(rows, cols // 128, 128)
    scale = x_view.abs().float().amax(dim=2).clamp_min(1.0e-4) / FP8_MAX
    output = (x_view / scale.unsqueeze(2)).to(FP8_DTYPE).view(rows, cols)
    return output.contiguous(), scale.contiguous()


def swiglu_quantize(
    gate_up: torch.Tensor, activation_clamp: float | None
) -> Tuple[torch.Tensor, torch.Tensor]:
    intermediate = gate_up.size(1) // 2
    gate = gate_up[:, :intermediate].float()
    up = gate_up[:, intermediate:].float()
    if activation_clamp is not None:
        gate = gate.clamp_max(activation_clamp)
        up = up.clamp(-activation_clamp, activation_clamp)
    gate = (gate / (1.0 + torch.exp(-gate))).to(torch.bfloat16)
    activated = (gate * up.to(torch.bfloat16)).to(torch.bfloat16)
    return quantize_per_token(activated)


def fp8_linear(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    return deep_gemm.gemm_fp8_nt_groupwise(
        x,
        weight,
        x_scale,
        weight_scale,
        scale_granularity_mnk=(1, 128, 128),
        out_dtype=torch.bfloat16,
        backend="mudnn",
    )


def reference_moe(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    rank: int,
    activation_clamp: float | None,
) -> torch.Tensor:
    output = torch.zeros(
        (x_fp8.size(0), x_fp8.size(1)),
        dtype=torch.bfloat16,
        device=x_fp8.device,
    )
    local_experts = w13.size(0)
    first_expert = rank * local_experts
    for local_expert in range(local_experts):
        global_expert = first_expert + local_expert
        token_idx, route_idx = torch.where(topk_idx == global_expert)
        if token_idx.numel() == 0:
            continue
        if x_fp8.size(0) == 1:
            expert_x = x_fp8
            expert_x_scale = x_scale
        else:
            expert_x = (
                x_fp8.view(torch.uint8)
                .index_select(0, token_idx)
                .view(FP8_DTYPE)
            )
            expert_x_scale = x_scale.index_select(0, token_idx)
        progress(rank, f"reference_expert_{global_expert}_gemm1_begin")
        gate_up = fp8_linear(
            expert_x,
            expert_x_scale,
            w13[local_expert],
            w13_scale[local_expert],
        )
        torch.musa.synchronize()
        progress(rank, f"reference_expert_{global_expert}_gemm1_end")
        activated, activated_scale = swiglu_quantize(
            gate_up, activation_clamp
        )
        progress(rank, f"reference_expert_{global_expert}_gemm2_begin")
        expert_output = fp8_linear(
            activated,
            activated_scale,
            w2[local_expert],
            w2_scale[local_expert],
        )
        torch.musa.synchronize()
        progress(rank, f"reference_expert_{global_expert}_gemm2_end")
        route_weight = topk_weights[token_idx, route_idx].unsqueeze(1)
        output.index_add_(
            0, token_idx, (expert_output.float() * route_weight).to(output.dtype)
        )
    dist.all_reduce(output, group=dist.group.WORLD)
    return output


def report_diff(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual_float = actual.float()
    expected_float = expected.float()
    diff = (actual_float - expected_float).abs()
    denom = actual_float.norm() * expected_float.norm()
    cosine = float((actual_float * expected_float).sum() / denom)
    print(
        f"{name}: max_abs={float(diff.max()):.8g} "
        f"mean_abs={float(diff.mean()):.8g} cosine={cosine:.8g} "
        f"actual_range=[{float(actual_float.min()):.8g},"
        f"{float(actual_float.max()):.8g}] "
        f"expected_range=[{float(expected_float.min()):.8g},"
        f"{float(expected_float.max()):.8g}]",
        flush=True,
    )


def worker(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    torch.musa.set_device(local_rank)
    progress(local_rank, "process_group_init_begin")
    dist.init_process_group(
        "mccl",
        init_method=f"tcp://127.0.0.1:{args.port}",
        rank=local_rank,
        world_size=world_size,
        device_id=local_rank,
    )
    group = dist.new_group(list(range(world_size)), backend="mccl")
    progress(local_rank, "process_group_init_end")
    sym_buffer = None
    try:
        torch.manual_seed(args.seed)
        progress(local_rank, "inputs_begin")
        x = torch.ones(
            (args.tokens, args.hidden),
            dtype=torch.bfloat16,
            device="musa",
        )
        scores = torch.randn(
            (args.tokens, args.experts), dtype=torch.float32, device="musa"
        )
        dist.broadcast(scores, src=0)
        topk_weights, topk_idx = torch.topk(
            scores, args.topk, dim=-1, sorted=False
        )
        topk_weights = torch.softmax(topk_weights, dim=-1)
        progress(local_rank, "inputs_end")

        local_experts = args.experts // world_size
        progress(local_rank, "weights_allocate_begin")
        w13 = torch.empty(
            (local_experts, args.intermediate * 2, args.hidden),
            dtype=FP8_DTYPE,
            device="musa",
        )
        w13_scale = torch.empty(
            (
                local_experts,
                (args.intermediate * 2) // 128,
                args.hidden // 128,
            ),
            dtype=torch.float32,
            device="musa",
        )
        w2 = torch.empty(
            (local_experts, args.hidden, args.intermediate),
            dtype=FP8_DTYPE,
            device="musa",
        )
        w2_scale = torch.empty(
            (
                local_experts,
                args.hidden // 128,
                args.intermediate // 128,
            ),
            dtype=torch.float32,
            device="musa",
        )
        mega_w13_scale = torch.empty(
            (
                local_experts,
                (args.intermediate * 2) // 64,
                args.hidden // 128,
            ),
            dtype=torch.float32,
            device="musa",
        )
        progress(local_rank, "weights_allocate_end")
        selected_experts = set(topk_idx.cpu().reshape(-1).tolist())
        first_expert = local_rank * local_experts
        progress(local_rank, "selected_weights_fill_begin")
        for local_expert in range(local_experts):
            if first_expert + local_expert not in selected_experts:
                continue
            if args.native_l1_layout:
                w13[local_expert, : args.intermediate].fill_(1.0)
                w13[local_expert, args.intermediate :].fill_(2.0)
            else:
                w13[local_expert].fill_(1.0)
            w13_scale[local_expert].fill_(args.weight_scale)
            mega_w13_scale[local_expert].fill_(args.weight_scale)
            w2[local_expert].fill_(1.0)
            w2_scale[local_expert].fill_(args.weight_scale)
        torch.musa.synchronize()
        progress(local_rank, "selected_weights_fill_end")
        transformed_w13 = (w13, mega_w13_scale)
        transformed_w2 = (w2, w2_scale)

        progress(local_rank, "sym_buffer_begin")
        sym_buffer = deep_gemm.get_symm_buffer_for_mega_moe(
            group,
            args.experts,
            args.max_tokens,
            args.topk,
            args.hidden,
            args.intermediate,
        )
        progress(local_rank, "sym_buffer_end")
        x_fp8, x_scale = quantize_per_token(x)
        sym_buffer.x[: args.tokens].copy_(x_fp8)
        sym_buffer.x_sf[: args.tokens].copy_(x_scale)
        sym_buffer.topk_idx[: args.tokens].copy_(topk_idx)
        sym_buffer.topk_weights[: args.tokens].copy_(topk_weights)
        mega_output = torch.empty_like(x)
        torch.musa.synchronize()
        progress(local_rank, "mega_moe_begin")
        deep_gemm.fp8_fp8_mega_moe(
            mega_output,
            transformed_w13,
            transformed_w2,
            sym_buffer,
            activation_clamp=args.activation_clamp,
            fast_math=True,
            native_l1_layout=args.native_l1_layout,
        )
        torch.musa.synchronize()
        progress(local_rank, "mega_moe_end")
        dist.barrier(group=group)

        progress(local_rank, "reference_unclamped_begin")
        unclamped = reference_moe(
            x_fp8,
            x_scale,
            topk_idx,
            topk_weights,
            w13,
            w13_scale,
            w2,
            w2_scale,
            local_rank,
            None,
        )
        torch.musa.synchronize()
        progress(local_rank, "reference_unclamped_end")
        progress(local_rank, "reference_clamped_begin")
        clamped = reference_moe(
            x_fp8,
            x_scale,
            topk_idx,
            topk_weights,
            w13,
            w13_scale,
            w2,
            w2_scale,
            local_rank,
            args.activation_clamp,
        )
        torch.musa.synchronize()
        progress(local_rank, "reference_clamped_end")
        if local_rank == 0:
            report_diff("mega_vs_unclamped", mega_output, unclamped)
            report_diff("mega_vs_clamped", mega_output, clamped)
            report_diff("unclamped_vs_clamped", unclamped, clamped)
    except BaseException:
        print(f"rank={local_rank} stage=exception", flush=True)
        traceback.print_exc()
        raise
    finally:
        if dist.is_initialized():
            progress(local_rank, "cleanup_begin")
            if sym_buffer is not None:
                try:
                    sym_buffer.destroy()
                except BaseException:
                    traceback.print_exc()
            dist.destroy_process_group(group)
            dist.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-processes", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=2048)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--activation-clamp", type=float, default=10.0)
    parser.add_argument("--weight-scale", type=float, default=0.015625)
    parser.add_argument("--native-l1-layout", action="store_true")
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--port", type=int, default=18372)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("NVSHMEM_IBGDA_NIC_HANDLER", "cpu")
    torch.multiprocessing.spawn(
        worker,
        args=(args.num_processes, args),
        nprocs=args.num_processes,
    )


if __name__ == "__main__":
    main()
