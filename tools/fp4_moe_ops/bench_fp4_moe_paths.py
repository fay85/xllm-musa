#!/usr/bin/env python3
"""Compare fp4_grouped_moe fallback, Mate16 and Mate8 paths.

This script calls the TVM FFI op directly. It is intended for MUSA runs with
the same runtime environment as run_xllm_musa.sh.
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch_musa  # noqa: F401
import tvm_ffi


DISABLE_PATH_ENVS = {
    "XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE": "0",
    "XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_UNSAFE": "0",
    "XLLM_FP4_MOE_OPS_MATE_8BIT": "0",
    "XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS": "64",
    "XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS": "0",
    "XLLM_FP4_MOE_OPS_MATE_8BIT_VECTORIZED_WEIGHT_QUANT": "0",
    "XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE": "0",
    "XLLM_FP4_MOE_OPS_MATE_8BIT_T1_PERSISTENT_CACHE": "0",
    "XLLM_FP4_MOE_OPS_MATE_8BIT_T1_CACHE_SLOTS": "8",
    "XLLM_FP4_MOE_OPS_MATE_16BIT": "0",
    "XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV": "0",
}


@dataclass
class Case:
    name: str
    tokens: int
    hidden: int
    intermediate: int
    experts: int
    topk: int


def parse_case(value: str) -> Case:
    presets = {
        "small": Case("small", tokens=1, hidden=128, intermediate=128, experts=4, topk=2),
        "medium": Case("medium", tokens=1, hidden=1024, intermediate=256, experts=8, topk=4),
        "deepseek_like": Case(
            "deepseek_like", tokens=1, hidden=7168, intermediate=2048, experts=8, topk=4
        ),
        "deepseek_v4_ep4": Case(
            "deepseek_v4_ep4",
            tokens=1,
            hidden=4096,
            intermediate=2048,
            experts=64,
            topk=6,
        ),
    }
    if value in presets:
        return presets[value]

    parts = value.split(",")
    if len(parts) != 5:
        raise argparse.ArgumentTypeError(
            "case must be a preset or tokens,hidden,intermediate,experts,topk"
        )
    tokens, hidden, intermediate, experts, topk = [int(part) for part in parts]
    return Case(value, tokens, hidden, intermediate, experts, topk)


def set_path(name: str, max_tokens: int, mate8_cache_slots: int) -> None:
    if name == "default":
        for key in DISABLE_PATH_ENVS:
            os.environ.pop(key, None)
        return

    for key, value in DISABLE_PATH_ENVS.items():
        os.environ[key] = value

    if name == "fallback":
        return
    if name == "sglang-gemv":
        os.environ["XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV"] = "1"
        os.environ["XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV_MAX_TOKENS"] = str(
            max_tokens
        )
        os.environ["XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND"] = "internal"
        return
    if name == "mate16":
        os.environ["XLLM_FP4_MOE_OPS_MATE_16BIT"] = "1"
        os.environ["XLLM_FP4_MOE_OPS_MATE_16BIT_MAX_TOKENS"] = str(max_tokens)
        return
    if name == "mate8":
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT"] = "1"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS"] = "0"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS"] = str(max_tokens)
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_VECTORIZED_WEIGHT_QUANT"] = "1"
        return
    if name == "mate8-t1-cache":
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT"] = "1"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS"] = "0"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS"] = str(max_tokens)
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_VECTORIZED_WEIGHT_QUANT"] = "1"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE"] = "1"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_T1_PERSISTENT_CACHE"] = "1"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_T1_CACHE_SLOTS"] = str(
            mate8_cache_slots
        )
        return
    if name == "mate8-scalar":
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT"] = "1"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS"] = "0"
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS"] = str(max_tokens)
        os.environ["XLLM_FP4_MOE_OPS_MATE_8BIT_VECTORIZED_WEIGHT_QUANT"] = "0"
        return
    raise ValueError(f"unknown path: {name}")


def make_routing(
    case: Case,
    device: torch.device,
    route_mode: str,
    total_experts: int,
    local_offset: int,
    route_seed: int,
    hotspot_fraction: float,
    counts_csv: str,
) -> tuple[torch.Tensor, ...]:
    local_ids = torch.full((case.tokens, case.topk), -1, dtype=torch.int32, device=device)
    global_host_ids = []
    local_host_ids = []
    if counts_csv:
        counts = [int(part) for part in counts_csv.split(",") if part.strip()]
        if len(counts) != case.experts:
            raise ValueError(f"counts_csv must contain {case.experts} values")
        if any(count < 0 for count in counts):
            raise ValueError("counts_csv values must be non-negative")
        if sum(counts) > case.tokens * case.topk:
            raise ValueError("counts_csv sum exceeds tokens * topk")
        flat_local = []
        flat_global = []
        for expert, count in enumerate(counts):
            flat_local.extend([expert] * count)
            flat_global.extend([local_offset + expert] * count)
        pad = case.tokens * case.topk - len(flat_local)
        flat_local.extend([-1] * pad)
        flat_global.extend([-1] * pad)
        for token in range(case.tokens):
            begin = token * case.topk
            end = begin + case.topk
            local_host_ids.append(flat_local[begin:end])
            global_host_ids.append(flat_global[begin:end])
    else:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(route_seed)
        for token in range(case.tokens):
            global_row = []
            local_row = []
            for k in range(case.topk):
                if route_mode == "local":
                    global_expert = (token * case.topk + k) % case.experts
                    local_expert = global_expert
                elif route_mode == "ep":
                    global_expert = (token * case.topk + k) % total_experts
                    if local_offset <= global_expert < local_offset + case.experts:
                        local_expert = global_expert - local_offset
                    else:
                        local_expert = -1
                elif route_mode == "random-local":
                    local_expert = int(torch.randint(case.experts, (1,), generator=generator).item())
                    global_expert = local_offset + local_expert
                elif route_mode == "random-ep":
                    global_expert = int(torch.randint(total_experts, (1,), generator=generator).item())
                    if local_offset <= global_expert < local_offset + case.experts:
                        local_expert = global_expert - local_offset
                    else:
                        local_expert = -1
                elif route_mode == "hotspot-local":
                    if float(torch.rand((), generator=generator).item()) < hotspot_fraction:
                        local_expert = 0
                    else:
                        local_expert = int(torch.randint(case.experts, (1,), generator=generator).item())
                    global_expert = local_offset + local_expert
                elif route_mode == "hotspot-ep":
                    if float(torch.rand((), generator=generator).item()) < hotspot_fraction:
                        global_expert = local_offset
                    else:
                        global_expert = int(torch.randint(total_experts, (1,), generator=generator).item())
                    if local_offset <= global_expert < local_offset + case.experts:
                        local_expert = global_expert - local_offset
                    else:
                        local_expert = -1
                else:
                    raise ValueError(f"unknown route_mode: {route_mode}")
                global_row.append(global_expert)
                local_row.append(local_expert)
            global_host_ids.append(global_row)
            local_host_ids.append(local_row)
    local_ids.copy_(torch.tensor(local_host_ids, dtype=torch.int32, device=device))
    global_ids = torch.tensor(global_host_ids, dtype=torch.int32, device=device)

    topk_weights = torch.rand((case.tokens, case.topk), dtype=torch.float32, device=device)
    topk_weights = topk_weights / topk_weights.sum(dim=1, keepdim=True)
    topk_weights = topk_weights.contiguous()

    flat = local_ids.cpu().flatten().tolist()
    counts = [0 for _ in range(case.experts)]
    grouped = []
    for expert in range(case.experts):
        for assignment, expert_id in enumerate(flat):
            if expert_id == expert:
                grouped.append(assignment)
                counts[expert] += 1
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)

    grouped += [-1] * (case.tokens * case.topk - len(grouped))
    assignment_indices = torch.tensor(grouped, dtype=torch.int32, device=device)
    expert_counts = torch.tensor(counts, dtype=torch.int32, device=device)
    expert_offsets = torch.tensor(offsets, dtype=torch.int32, device=device)
    blockscale_offsets = torch.zeros((case.experts + 1,), dtype=torch.int32, device=device)
    problem_sizes1 = torch.zeros((case.experts, 3), dtype=torch.int32, device=device)
    problem_sizes2 = torch.zeros((case.experts, 3), dtype=torch.int32, device=device)
    problem_sizes1[:, 0] = expert_counts
    problem_sizes1[:, 1] = case.intermediate * 2
    problem_sizes1[:, 2] = case.hidden
    problem_sizes2[:, 0] = expert_counts
    problem_sizes2[:, 1] = case.hidden
    problem_sizes2[:, 2] = case.intermediate

    return (
        global_ids.contiguous(),
        local_ids.contiguous(),
        topk_weights,
        assignment_indices.contiguous(),
        expert_counts.contiguous(),
        expert_offsets.contiguous(),
        blockscale_offsets.contiguous(),
        problem_sizes1.contiguous(),
        problem_sizes2.contiguous(),
    )


def make_inputs(case: Case, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, ...]:
    if case.hidden % 32 != 0 or case.intermediate % 32 != 0:
        raise ValueError("hidden and intermediate must be multiples of 32")

    torch.manual_seed(1234)
    # Keep values small enough that random FP4 weights do not overflow the
    # sigmoid/up path on large DeepSeek-like dimensions.
    input_tensor = (torch.randn((case.tokens, case.hidden), dtype=torch.float32, device=device) * 0.02).to(dtype)

    w13_packed = torch.randint(
        0,
        256,
        (case.experts, case.intermediate * 2, case.hidden // 2),
        dtype=torch.uint8,
        device=device,
    )
    w2_packed = torch.randint(
        0,
        256,
        (case.experts, case.hidden, case.intermediate // 2),
        dtype=torch.uint8,
        device=device,
    )

    # E8M0 byte 127 encodes scale 1.0. Use smaller scales for large cases to
    # keep the random benchmark numerically finite while exercising the decode.
    scale_byte = 123 if case.hidden >= 4096 else 127
    w13_scale = torch.full(
        (case.experts, case.intermediate * 2, case.hidden // 32),
        scale_byte,
        dtype=torch.uint8,
        device=device,
    )
    w2_scale = torch.full(
        (case.experts, case.hidden, case.intermediate // 32),
        scale_byte,
        dtype=torch.uint8,
        device=device,
    )

    return input_tensor.contiguous(), w13_packed.contiguous(), w13_scale.contiguous(), w2_packed.contiguous(), w2_scale.contiguous()


def call_op(func, case: Case, tensors: tuple[torch.Tensor, ...], swiglu_limit: float) -> torch.Tensor:
    (
        input_tensor,
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
        global_ids,
        local_ids,
        topk_weights,
        assignment_indices,
        expert_counts,
        expert_offsets,
        blockscale_offsets,
        problem_sizes1,
        problem_sizes2,
    ) = tensors
    out = torch.empty_like(input_tensor)
    func(
        out,
        input_tensor,
        topk_weights,
        global_ids,
        local_ids,
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
        assignment_indices,
        expert_counts,
        expert_offsets,
        blockscale_offsets,
        problem_sizes1,
        problem_sizes2,
        float(swiglu_limit),
        int(case.experts),
        0,
        int(case.experts),
    )
    torch.musa.synchronize()
    return out


def set_varying_local_route(
    case: Case, tensors: tuple[torch.Tensor, ...], iteration: int
) -> None:
    global_ids = tensors[5]
    local_ids = tensors[6]
    assignment_indices = tensors[8]
    expert_counts = tensors[9]
    expert_offsets = tensors[10]
    problem_sizes1 = tensors[12]
    problem_sizes2 = tensors[13]
    current_ids = local_ids.cpu().tolist()
    host_ids: list[list[int]] = []
    next_local_assignment = 0
    for token in range(case.tokens):
        row = []
        for k in range(case.topk):
            if current_ids[token][k] < 0:
                row.append(-1)
                continue
            row.append(
                (iteration * case.topk + next_local_assignment) % case.experts
            )
            next_local_assignment += 1
        host_ids.append(row)

    flat = [expert for row in host_ids for expert in row]
    counts = [0 for _ in range(case.experts)]
    grouped = []
    for expert in range(case.experts):
        for assignment, expert_id in enumerate(flat):
            if expert_id == expert:
                grouped.append(assignment)
                counts[expert] += 1
    grouped.extend([-1] * (case.tokens * case.topk - len(grouped)))
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)

    ids = torch.tensor(host_ids, dtype=torch.int32, device=local_ids.device)
    local_ids.copy_(ids)
    global_ids.copy_(ids)
    assignment_indices.copy_(
        torch.tensor(grouped, dtype=torch.int32, device=assignment_indices.device)
    )
    expert_counts.copy_(
        torch.tensor(counts, dtype=torch.int32, device=expert_counts.device)
    )
    expert_offsets.copy_(
        torch.tensor(offsets, dtype=torch.int32, device=expert_offsets.device)
    )
    problem_sizes1[:, 0].copy_(expert_counts)
    problem_sizes2[:, 0].copy_(expert_counts)
    torch.musa.synchronize()


def bench_path(
    func,
    case: Case,
    tensors: tuple[torch.Tensor, ...],
    path: str,
    swiglu_limit: float,
    iters: int,
    max_tokens: int,
    vary_local_routes: bool,
    mate8_cache_slots: int,
) -> tuple[torch.Tensor, float]:
    set_path(path, max_tokens, mate8_cache_slots)
    if vary_local_routes:
        set_varying_local_route(case, tensors, 0)
    call_op(func, case, tensors, swiglu_limit)
    torch.musa.synchronize()
    times = []
    out = None
    for iteration in range(1, iters + 1):
        if vary_local_routes:
            set_varying_local_route(case, tensors, iteration)
        torch.musa.synchronize()
        start = time.perf_counter()
        out = call_op(func, case, tensors, swiglu_limit)
        torch.musa.synchronize()
        times.append((time.perf_counter() - start) * 1000.0)
    assert out is not None
    return out, statistics.median(times)


def compare(path: str, ref: torch.Tensor, out: torch.Tensor, ref_ms: float, path_ms: float, rtol: float, atol: float) -> dict[str, object]:
    diff = (out.float() - ref.float()).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rmse = float(torch.sqrt(torch.mean(diff.square())).item())
    max_ref = float(ref.float().abs().max().item())
    max_rel = max_abs / max(max_ref, 1.0e-6)
    allclose = bool(torch.allclose(out.float(), ref.float(), rtol=rtol, atol=atol))
    speedup = ref_ms / path_ms if path_ms > 0 else 0.0
    return {
        "path": path,
        "allclose": allclose,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "rmse": rmse,
        "max_rel": max_rel,
        "max_ref": max_ref,
        "time_ms": path_ms,
        "speedup_vs_fallback": speedup,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--so", default="/workspace/mate_cached_ops/fp4_moe_ops/fp4_moe_ops.so")
    parser.add_argument("--case", type=parse_case, action="append", default=None)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--rtol", type=float, default=2.0e-1)
    parser.add_argument("--atol", type=float, default=2.0e-1)
    parser.add_argument("--swiglu-limit", type=float, default=7.0)
    parser.add_argument("--path-max-tokens", type=int, default=0)
    parser.add_argument("--mate8-cache-slots", type=int, default=8)
    parser.add_argument("--fail-on-mismatch", action="store_true")
    parser.add_argument(
        "--route-mode",
        choices=("local", "ep", "random-local", "random-ep", "hotspot-local", "hotspot-ep"),
        default="local",
    )
    parser.add_argument("--total-experts", type=int, default=256)
    parser.add_argument("--local-offset", type=int, default=0)
    parser.add_argument("--route-seed", type=int, default=1234)
    parser.add_argument("--hotspot-fraction", type=float, default=0.75)
    parser.add_argument(
        "--counts-csv",
        default="",
        help="Exact per-local-expert assignment counts; overrides route-mode.",
    )
    parser.add_argument(
        "--vary-local-routes",
        action="store_true",
        help="Rotate local expert IDs every iteration to exercise cache eviction.",
    )
    parser.add_argument(
        "--paths",
        nargs="+",
        choices=(
            "default",
            "mate16",
            "mate8",
            "mate8-t1-cache",
            "mate8-scalar",
            "sglang-gemv",
        ),
        default=("mate16", "mate8"),
        help="Non-reference paths to compare against fallback.",
    )
    args = parser.parse_args()

    cases = args.case or [parse_case("small"), parse_case("medium")]
    so_path = Path(args.so)
    if not so_path.is_file():
        raise FileNotFoundError(so_path)
    mod = tvm_ffi.load_module(so_path)
    func = mod.get_function("fp4_grouped_moe")

    device = torch.device("musa:0")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    print(f"op={so_path}")
    print(f"device={device} dtype={dtype} iters={args.iters}")

    any_fail = False
    for case in cases:
        print(
            f"\ncase={case.name} T={case.tokens} H={case.hidden} I={case.intermediate} "
            f"E={case.experts} topk={case.topk}"
        )
        base = make_inputs(case, dtype, device)
        routing = make_routing(
            case,
            device,
            args.route_mode,
            args.total_experts,
            args.local_offset,
            args.route_seed,
            args.hotspot_fraction,
            args.counts_csv,
        )
        tensors = base + routing

        ref, ref_ms = bench_path(
            func,
            case,
            tensors,
            "fallback",
            args.swiglu_limit,
            args.iters,
            args.path_max_tokens,
            args.vary_local_routes,
            args.mate8_cache_slots,
        )
        print(f"fallback time_ms={ref_ms:.3f}")

        for path in args.paths:
            try:
                out, path_ms = bench_path(
                    func,
                    case,
                    tensors,
                    path,
                    args.swiglu_limit,
                    args.iters,
                    args.path_max_tokens,
                    args.vary_local_routes,
                    args.mate8_cache_slots,
                )
                result = compare(path, ref, out, ref_ms, path_ms, args.rtol, args.atol)
                print(
                    "{path} allclose={allclose} max_abs={max_abs:.6g} "
                    "mean_abs={mean_abs:.6g} rmse={rmse:.6g} "
                    "max_rel={max_rel:.6g} max_ref={max_ref:.6g} time_ms={time_ms:.3f} "
                    "speedup={speedup_vs_fallback:.3f}x".format(**result)
                )
                if args.fail_on_mismatch and not result["allclose"]:
                    any_fail = True
            except Exception as exc:
                any_fail = True
                print(f"{path} ERROR: {type(exc).__name__}: {exc}")

    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
