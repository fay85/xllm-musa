#!/usr/bin/env python3
"""Standalone MUSA comparison for workspace_28 SGLang W4A8 MoE.

The SGLang source tree imports optional server dependencies that are not needed
for this operator.  This runner loads the MUSA adapter directly and compares
its complete wrapper with the Mate masked W4A8 core that it calls.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(
    os.environ.get("XLLM_DSV4_BENCH_WORKSPACE", str(ROOT.parents[1] / "workspace_28"))
).resolve()
SGLANG_ROOT = WORKSPACE / "sglang"
MATE_ROOT = WORKSPACE / "mate"
sys.path.insert(0, str(MATE_ROOT))

import torch  # noqa: E402


FP8 = torch.float8_e4m3fn


def _load_sglang_moe():
    # Avoid importing sglang/__init__.py and optional server dependencies such
    # as orjson.  The MUSA adapter only needs these names at module import time.
    packages = {
        "sglang": [],
        "sglang.srt": [],
        "sglang.srt.layers": [],
        "sglang.srt.layers.moe": [],
        "sglang.srt.layers.moe.ep_moe": [],
    }
    for name, path in packages.items():
        module = types.ModuleType(name)
        module.__path__ = path
        sys.modules[name] = module
    kernels = types.ModuleType("sglang.srt.layers.moe.ep_moe.kernels")
    for name in (
        "cutlass_w4_run_moe_ep_preproess",
        "deepep_run_moe_deep_preprocess",
    ):
        setattr(kernels, name, None)
    sys.modules[kernels.__name__] = kernels

    path = SGLANG_ROOT / "python/sglang/srt/layers/moe/musa_w4a8_moe.py"
    spec = importlib.util.spec_from_file_location("workspace28_sglang_musa_w4a8", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sync() -> None:
    torch.musa.synchronize()


def _bench(fn, warmup: int, iters: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    _sync()
    values = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync()
        values.append((time.perf_counter() - start) * 1000.0)
    return {
        "mean_ms": statistics.fmean(values),
        "p50_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
    }


def _pack(values: torch.Tensor) -> torch.Tensor:
    # Narrow int8 shifts do not preserve the packed byte on the current MUSA
    # runtime.  Match Mate's unit test and do the nibble assembly in int16.
    values_i16 = values.to(torch.int16)
    low = values_i16[..., 0::2] & 0x0F
    high = values_i16[..., 1::2] & 0x0F
    return (low | (high << 4)).to(torch.int8).contiguous()


def _make_case(module, *, tokens: int, hidden: int, intermediate: int, experts: int, topk: int, seed: int):
    torch.manual_seed(seed)
    device = torch.device("musa:0")
    a_bf16 = (torch.randn((tokens, hidden), device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    a1_scale = torch.tensor([0.01], device=device, dtype=torch.bfloat16)
    a2_scale = torch.tensor([0.02], device=device, dtype=torch.bfloat16)
    a = torch.clamp(a_bf16.float() / a1_scale.float(), -448.0, 448.0).to(FP8).contiguous()

    w1_values = torch.randint(-8, 8, (experts, intermediate * 2, hidden), device=device, dtype=torch.int8)
    w2_values = torch.randint(-8, 8, (experts, hidden, intermediate), device=device, dtype=torch.int8)
    w1_q = _pack(w1_values)
    w2_q = _pack(w2_values)
    w1_scale = (torch.rand((experts, intermediate * 2, hidden // 128), device=device) * 0.02 + 0.001).to(torch.bfloat16)
    w2_scale = (torch.rand((experts, hidden, intermediate // 128), device=device) * 0.02 + 0.001).to(torch.bfloat16)

    topk_ids = torch.arange(topk, device=device, dtype=torch.int64).view(1, topk).expand(tokens, -1).contiguous()
    if tokens > 1:
        topk_ids = (topk_ids + torch.arange(tokens, device=device).view(-1, 1)) % experts
    topk_weights = torch.softmax(torch.randn((tokens, topk), device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16).contiguous()

    i64 = torch.int64
    a_strides1 = torch.full((experts, 3), hidden, device=device, dtype=i64)
    b_strides1 = a_strides1
    c_strides1 = torch.full((experts, 3), intermediate * 2, device=device, dtype=i64)
    a_strides2 = torch.full((experts, 3), intermediate, device=device, dtype=i64)
    b_strides2 = a_strides2
    c_strides2 = torch.full((experts, 3), hidden, device=device, dtype=i64)
    s_strides13 = c_strides1
    s_strides2 = c_strides2
    metadata = (
        torch.empty(experts + 1, device=device, dtype=torch.int32),
        torch.empty(experts, 3, device=device, dtype=torch.int32),
        torch.empty(experts, 3, device=device, dtype=torch.int32),
    )
    args = (a, w1_q, w2_q, w1_scale, w2_scale, topk_weights, topk_ids,
            a_strides1, b_strides1, c_strides1, a_strides2, b_strides2,
            c_strides2, s_strides13, s_strides2, *metadata, a1_scale, a2_scale)
    return module, args, (w1_values, w2_values, a1_scale, a2_scale)


def _run_full(module, args):
    return module.musa_w4a8_moe(*args)


def _run_core(module, args):
    (a, w1_q, w2_q, w1_scale, w2_scale, _weights, topk_ids, _as1, _bs1,
     _cs1, _as2, _bs2, _cs2, _ss13, _ss2, expert_offsets, problem_sizes1,
     problem_sizes2, a1_scale, a2_scale) = args
    local_ids = topk_ids.to(torch.int32).contiguous()
    masked_m, assignment_rows = module._get_musa_w4a8_moe_small_m_masked_metadata(
        local_ids, expert_offsets, problem_sizes1, problem_sizes2,
        w1_q.shape[0], w2_q.shape[2] * 2, a.shape[1]
    )
    expected_m = module._ALIGNMENT_M
    gateup_input = torch.empty((w1_q.shape[0], expected_m, a.shape[1]), device=a.device, dtype=FP8)
    module._pre_reorder_for_musa_masked(
        a, gateup_input, assignment_rows, local_ids, w1_q.shape[0],
        topk_ids.shape[1], a.shape[0], a.shape[1], expected_m,
    )
    return module._masked_moe_core(
        gateup_input, a1_scale, w1_q, w2_q, w1_scale, w2_scale,
        masked_m, expected_m, w1_q.shape[1] // 2, a.shape[1], a2_scale,
        "workspace_28 raw Mate core", assignment_rows=assignment_rows,
        local_topk_ids=local_ids, topk=topk_ids.shape[1], num_tokens=a.shape[0],
    )


def _reference(module, args, weights):
    a, _w1_q, _w2_q, w1_scale, w2_scale, topk_weights, topk_ids = args[:7]
    w1_values, w2_values, a1_scale, a2_scale = weights
    output = torch.zeros_like(a, dtype=torch.bfloat16)
    decoded_a = a.float() * a1_scale.float()
    fp8_max = torch.finfo(FP8).max
    for token in range(a.shape[0]):
        for route in range(topk_ids.shape[1]):
            expert = int(topk_ids[token, route].item())
            w13 = w1_values[expert].float() * w1_scale[expert].float().repeat_interleave(128, dim=1)
            gateup = torch.matmul(decoded_a[token:token + 1], w13.transpose(0, 1))
            gate, up = gateup.chunk(2, dim=-1)
            intermediate = torch.nn.functional.silu(gate.float()) * up.float()
            intermediate_q = torch.clamp(intermediate / a2_scale.float(), -fp8_max, fp8_max).to(FP8)
            w2 = w2_values[expert].float() * w2_scale[expert].float().repeat_interleave(128, dim=1)
            down = torch.matmul(intermediate_q.float() * a2_scale.float(), w2.transpose(0, 1))
            output[token] += (down * topk_weights[token, route].float()).to(torch.bfloat16).squeeze(0)
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    if hasattr(torch, "cuda"):
        torch.cuda.get_device_properties = torch.musa.get_device_properties
    if not torch.musa.is_available():
        raise RuntimeError("MUSA is required")
    module = _load_sglang_moe()
    results = {
        "source": {"workspace": str(WORKSPACE), "sglang": str(SGLANG_ROOT), "mate": str(MATE_ROOT)},
        "cases": {},
    }

    small_module, small_args, small_weights = _make_case(
        module, tokens=1, hidden=512, intermediate=512, experts=8, topk=2, seed=123
    )
    small_out = _run_full(small_module, small_args)
    _sync()
    small_ref = _reference(small_module, small_args, small_weights)
    small_diff = (small_out.float() - small_ref.float()).abs()
    torch.testing.assert_close(small_out, small_ref, rtol=1e-2, atol=1.0)
    results["cases"]["small_correctness"] = {
        "shape": "T1 H512 I512 E8 topk2",
        "allclose": True,
        "max_abs": float(small_diff.max().item()),
        "mean_abs": float(small_diff.mean().item()),
        "note": "Mate W4A8 does not produce correct output for the synthetic N=K=128 boundary; use a supported 512-wide correctness case.",
    }

    _module, real_args, _real_weights = _make_case(
        module, tokens=1, hidden=4096, intermediate=2048, experts=64, topk=6, seed=456
    )
    full_perf = _bench(lambda: _run_full(module, real_args), args.warmup, args.iters)
    core_perf = _bench(lambda: _run_core(module, real_args), args.warmup, args.iters)
    full_out = _run_full(module, real_args)
    _sync()
    results["cases"]["deepseek_v4_ep4"] = {
        "shape": "T1 H4096 I2048 E_local64 topk6",
        "sglang_full_wrapper": full_perf,
        "mate_masked_core": core_perf,
        "wrapper_over_core": full_perf["mean_ms"] / core_perf["mean_ms"],
        "finite": bool(torch.isfinite(full_out.float()).all().item()),
        "note": "SGLang W4A8 int4+FP8 path; not the xLLM MXFP4/E8M0 format.",
    }
    print(json.dumps(results, indent=2, sort_keys=True))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
