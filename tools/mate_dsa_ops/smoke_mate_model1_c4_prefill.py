#!/usr/bin/env python3
"""Compare the exported MODEL1 C4 prefill AOT with a Torch reference."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import time
from pathlib import Path

import torch


HEAD_DIM = 512
COMPRESSED_TOPK = 512
SWA_TOPK = 128
TOPK = COMPRESSED_TOPK + SWA_TOPK
COMPILED_HEADS = 64


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ops-root",
        type=Path,
        default=Path(os.environ.get("FLASHINFER_OPS_PATH", "/workspace/mate_cached_ops")),
    )
    parser.add_argument("--heads", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--non-persistent", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeat-kernel", type=int, default=1)
    parser.add_argument("--repeat-verbose", action="store_true")
    parser.add_argument(
        "--stability-only",
        action="store_true",
        help="skip the slow Torch reference and verify deterministic finite output",
    )
    args = parser.parse_args()
    if args.repeat_kernel <= 0:
        raise ValueError("--repeat-kernel must be positive")
    if args.seq_len <= 0:
        raise ValueError("seq_len must be positive")
    uri = f"dsa_model1_c4_prefill_h{args.heads}_topk{TOPK}"
    if args.non_persistent:
        uri += "_np"
    aot_path = args.ops_root / uri / f"{uri}.so"
    if not aot_path.is_file():
        raise FileNotFoundError(aot_path)
    manifest_path = aot_path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    import mate  # noqa: F401
    import tilelang  # noqa: F401
    import torch_musa  # noqa: F401
    import tvm_ffi

    ctypes.CDLL(
        "/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtvm.so",
        mode=ctypes.RTLD_GLOBAL,
    )
    run = tvm_ffi.load_module(str(aot_path)).get_function("main")
    device = torch.device("musa")
    torch.manual_seed(1)
    seq_len = args.seq_len
    padded_seq_len = math.ceil(seq_len / 4) * 4
    compressed_len = seq_len // 4
    q = torch.randn(
        (seq_len, args.heads, HEAD_DIM), dtype=torch.bfloat16, device=device
    ) / 10
    compressed = torch.randn(
        (compressed_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device
    ) / 10
    swa = torch.randn(
        (seq_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device
    ) / 10
    swa_padded = torch.zeros(
        (padded_seq_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    swa_padded[:seq_len].copy_(swa)
    combined = torch.cat((compressed, swa_padded), dim=0).contiguous()
    indices = torch.full(
        (padded_seq_len, 1, TOPK), -1, dtype=torch.int32, device=device
    )
    topk_length = torch.empty(
        (padded_seq_len,), dtype=torch.int32, device=device
    )
    empty_indices = torch.empty(
        (padded_seq_len, 1, 0), dtype=torch.int32, device=device
    )
    empty_lengths = torch.zeros(
        (padded_seq_len,), dtype=torch.int32, device=device
    )
    for token in range(padded_seq_len):
        main_len = min((token + 1) // 4, compressed_len, COMPRESSED_TOPK)
        swa_start = max(token - SWA_TOPK + 1, 0)
        extra_len = token - swa_start + 1
        topk_length[token] = main_len + extra_len
        if main_len:
            indices[token, 0, :main_len] = torch.arange(
                main_len, dtype=torch.int32, device=device
            )
        indices[token, 0, main_len : main_len + extra_len] = compressed_len + torch.arange(
            swa_start, token + 1, dtype=torch.int32, device=device
        )

    sink = torch.linspace(-1.0, 1.0, args.heads, dtype=torch.float32, device=device)
    compiled_heads = int(
        manifest.get(
            "compiled_heads",
            args.heads if args.non_persistent else COMPILED_HEADS,
        )
    )
    q_padded = torch.zeros(
        (padded_seq_len, compiled_heads, HEAD_DIM),
        dtype=q.dtype,
        device=device,
    )
    q_padded[:seq_len, : args.heads].copy_(q)
    sink_padded = torch.zeros((compiled_heads,), dtype=torch.float32, device=device)
    sink_padded[: args.heads].copy_(sink)
    output_padded = torch.empty_like(q_padded)
    max_logits_padded = torch.empty(
        (padded_seq_len, compiled_heads), dtype=torch.float32, device=device
    )
    lse_padded = torch.empty_like(max_logits_padded)
    def run_fused() -> None:
        run(
            q_padded,
            combined,
            indices,
            topk_length,
            combined,
            empty_indices,
            empty_lengths,
            sink_padded,
            output_padded,
            max_logits_padded,
            lse_padded,
        )

    run_fused()
    torch.musa.synchronize()
    output = output_padded[:seq_len, : args.heads]
    max_logits = max_logits_padded[:seq_len, : args.heads]
    lse = lse_padded[:seq_len, : args.heads]

    if args.stability_only:
        baseline = output.clone()
        if not torch.isfinite(baseline).all().item():
            raise RuntimeError("C4 prefill produced non-finite output")
        max_repeat_abs = 0.0
        for repeat_index in range(1, args.repeat_kernel):
            run_fused()
            torch.musa.synchronize()
            repeat_output = output_padded[:seq_len, : args.heads]
            if not torch.isfinite(repeat_output).all().item():
                raise RuntimeError(
                    f"C4 prefill repeat {repeat_index} produced non-finite output"
                )
            current_abs = (repeat_output.float() - baseline.float()).abs().max().item()
            max_repeat_abs = max(max_repeat_abs, current_abs)
            if args.repeat_verbose:
                print(
                    "C4_PREFILL_STABILITY_REPEAT "
                    f"index={repeat_index} output_abs={current_abs:.6f}"
                )
        if max_repeat_abs != 0.0:
            raise RuntimeError(
                f"C4 prefill is non-deterministic: max_abs={max_repeat_abs}"
            )
        print(
            "MATE_MODEL1_C4_PREFILL_STABILITY_PASS "
            f"heads={args.heads} seq={seq_len} padded={padded_seq_len} "
            f"repeats={args.repeat_kernel} max_repeat_abs={max_repeat_abs:.6f}"
        )
        return

    reference = torch.empty_like(q, dtype=torch.float32)
    reference_max = torch.empty_like(max_logits)
    reference_lse = torch.empty_like(lse)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    for token in range(seq_len):
        main_len = min((token + 1) // 4, compressed_len, COMPRESSED_TOPK)
        extra_len = min(token + 1, SWA_TOPK)
        keys = torch.cat(
            (compressed[:main_len, 0], swa[token - extra_len + 1 : token + 1, 0]),
            dim=0,
        ).float()
        logits = torch.matmul(q[token].float(), keys.transpose(0, 1)) * scale
        reference_max[token] = logits.max(dim=-1).values
        reference_lse[token] = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        value = torch.matmul(probs, keys)
        reference[token] = value * torch.sigmoid(
            reference_lse[token] - sink
        ).unsqueeze(-1)

    out_abs = (output.float() - reference).abs().max().item()
    max_abs = (max_logits - reference_max).abs().max().item()
    lse_abs = (lse - reference_lse).abs().max().item()
    lse_diff = (lse - reference_lse).abs()
    flat_lse_argmax = int(lse_diff.argmax().item())
    worst_token = flat_lse_argmax // args.heads
    worst_head = flat_lse_argmax % args.heads
    print(
        "C4_PREFILL_COMPARE "
        f"output_abs={out_abs:.6f} max_logit_abs={max_abs:.6f} "
        f"lse_abs={lse_abs:.6f} "
        f"lse_kernel=[{lse.min().item():.6f},{lse.max().item():.6f}] "
        f"lse_ref=[{reference_lse.min().item():.6f},{reference_lse.max().item():.6f}] "
        f"worst=({worst_token},{worst_head}) "
        f"kernel={lse[worst_token, worst_head].item():.6f} "
        f"ref={reference_lse[worst_token, worst_head].item():.6f}"
    )
    repeat_out_abs = out_abs
    repeat_outputs_close = torch.allclose(
        output, reference.to(torch.bfloat16), atol=2e-2, rtol=2e-2
    )
    for repeat_index in range(1, args.repeat_kernel):
        run_fused()
        torch.musa.synchronize()
        repeat_output = output_padded[:seq_len, : args.heads]
        repeat_diff = (repeat_output.float() - reference).abs()
        segment_abs = [
            repeat_diff[..., start : start + 128].max().item()
            for start in range(0, HEAD_DIM, 128)
        ]
        current_out_abs = max(segment_abs)
        repeat_out_abs = max(repeat_out_abs, current_out_abs)
        repeat_outputs_close = repeat_outputs_close and torch.allclose(
            repeat_output,
            reference.to(torch.bfloat16),
            atol=2e-2,
            rtol=2e-2,
        )
        if args.repeat_verbose or not torch.allclose(
            repeat_output,
            reference.to(torch.bfloat16),
            atol=2e-2,
            rtol=2e-2,
        ):
            print(
                "C4_PREFILL_REPEAT "
                f"index={repeat_index} output_abs={current_out_abs:.6f} "
                f"segments={[round(value, 6) for value in segment_abs]}"
            )
    out_abs = repeat_out_abs
    if not repeat_outputs_close:
        raise RuntimeError(f"C4 prefill output mismatch: max_abs={out_abs}")
    if not args.non_persistent:
        if not torch.allclose(max_logits, reference_max, atol=2e-2, rtol=2e-2):
            raise RuntimeError(f"C4 prefill max-logit mismatch: max_abs={max_abs}")
        if not torch.allclose(lse, reference_lse, atol=2e-2, rtol=2e-2):
            raise RuntimeError(f"C4 prefill LSE mismatch: max_abs={lse_abs}")
    else:
        # The non-persistent AOT does not guarantee complete auxiliary LSE
        # writes. xLLM consumes only output, so keep the auxiliary values in
        # the report without using them as acceptance criteria.
        print("C4_PREFILL_AUX_SKIPPED mode=non_persistent")
    print(
        "MATE_MODEL1_C4_PREFILL_SMOKE_PASS "
        f"heads={args.heads} seq={seq_len} padded={padded_seq_len} "
        f"output_abs={out_abs:.6f} "
        f"max_logit_abs={max_abs:.6f} lse_abs={lse_abs:.6f}"
    )

    if args.benchmark:
        def torch_fallback() -> torch.Tensor:
            q_heads = q.permute(1, 0, 2).float()
            compressed_float = compressed[:, 0].float()
            swa_float = swa[:, 0].float()
            positions = torch.arange(seq_len, device=device)
            scale = 1.0 / math.sqrt(HEAD_DIM)

            compressed_scores = (
                torch.matmul(q_heads, compressed_float.transpose(0, 1)) * scale
            )
            compressed_positions = torch.arange(compressed_len, device=device)
            compressed_mask = compressed_positions[None, :] < (
                (positions[:, None] + 1) // 4
            )
            compressed_scores.masked_fill_(
                ~compressed_mask.unsqueeze(0), float("-inf")
            )

            swa_scores = torch.matmul(q_heads, swa_float.transpose(0, 1)) * scale
            swa_mask = positions[None, :] <= positions[:, None]
            swa_mask &= positions[None, :] > positions[:, None] - SWA_TOPK
            swa_scores.masked_fill_(~swa_mask.unsqueeze(0), float("-inf"))

            max_scores = torch.maximum(
                compressed_scores.max(dim=-1, keepdim=True).values,
                swa_scores.max(dim=-1, keepdim=True).values,
            )
            exp_compressed = torch.exp(compressed_scores - max_scores)
            exp_swa = torch.exp(swa_scores - max_scores)
            denominator = exp_compressed.sum(dim=-1, keepdim=True)
            denominator += exp_swa.sum(dim=-1, keepdim=True)
            denominator += torch.exp(
                sink.view(args.heads, 1, 1) - max_scores
            )
            context = torch.matmul(
                exp_compressed / denominator, compressed_float.unsqueeze(0)
            )
            context += torch.matmul(
                exp_swa / denominator, swa_float.unsqueeze(0)
            )
            return context.permute(1, 0, 2).to(torch.bfloat16)

        for _ in range(args.warmup):
            run_fused()
            torch_fallback()
        torch.musa.synchronize()
        start = time.perf_counter()
        for _ in range(args.iterations):
            run_fused()
        torch.musa.synchronize()
        fused_ms = (time.perf_counter() - start) * 1000.0 / args.iterations
        start = time.perf_counter()
        for _ in range(args.iterations):
            torch_fallback()
        torch.musa.synchronize()
        fallback_ms = (time.perf_counter() - start) * 1000.0 / args.iterations
        print(
            "MATE_MODEL1_C4_PREFILL_BENCH "
            f"heads={args.heads} seq={seq_len} iterations={args.iterations} "
            f"fused_ms={fused_ms:.3f} fallback_ms={fallback_ms:.3f} "
            f"speedup={fallback_ms / fused_ms:.3f}"
        )


if __name__ == "__main__":
    main()
