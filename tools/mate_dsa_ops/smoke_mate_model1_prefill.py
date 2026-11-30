#!/usr/bin/env python3
"""Compare the exported MODEL1 C128 prefill AOT with a torch reference."""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import time
from pathlib import Path

import torch


HEAD_DIM = 512
TOPK = 512
DEFAULT_COMPRESSED_KV_LEN = 512


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ops-root",
        type=Path,
        default=Path(os.environ.get("FLASHINFER_OPS_PATH", "/workspace/mate_cached_ops")),
    )
    parser.add_argument("--heads", type=int, choices=(8, 16, 32), default=8)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument(
        "--compiled-compressed-kv-len",
        type=int,
        default=DEFAULT_COMPRESSED_KV_LEN,
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeat-kernel", type=int, default=1)
    parser.add_argument("--repeat-verbose", action="store_true")
    parser.add_argument("--redundant-runs", type=int, choices=(1, 3), default=1)
    parser.add_argument("--row-mask", action="store_true")
    parser.add_argument(
        "--max-pack-blocks",
        type=int,
        default=0,
        help="Split the AOT launch into chunks of at most this many query packs.",
    )
    parser.add_argument("--sync-each-chunk", action="store_true")
    parser.add_argument(
        "--swa-index-offset",
        type=int,
        default=0,
        help="Reserve this many leading index slots before the SWA tail.",
    )
    args = parser.parse_args()
    if args.repeat_kernel <= 0:
        raise ValueError("--repeat-kernel must be positive")
    token_pack = 64 // args.heads
    if args.seq_len <= 0:
        raise ValueError("seq_len must be positive")

    if args.compiled_compressed_kv_len < args.seq_len // 128:
        raise ValueError("compiled compressed prefix is shorter than the test input")
    uri = f"dsa_model1_prefill_h{args.heads}_topk512_pack{token_pack}"
    if args.compiled_compressed_kv_len != DEFAULT_COMPRESSED_KV_LEN:
        uri += f"_c{args.compiled_compressed_kv_len}"
    if args.row_mask:
        uri += "_mask"
    aot_path = args.ops_root / uri / f"{uri}.so"
    if not aot_path.is_file():
        raise FileNotFoundError(aot_path)

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    import mate  # noqa: F401
    import tilelang  # noqa: F401
    import torch_musa  # noqa: F401
    import tvm_ffi

    if not torch.musa.is_available():
        raise RuntimeError("MUSA is unavailable")
    ctypes.CDLL(
        "/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtvm.so",
        mode=ctypes.RTLD_GLOBAL,
    )
    run = tvm_ffi.load_module(str(aot_path)).get_function("main")
    device = torch.device("musa")
    torch.manual_seed(0)
    seq_len = args.seq_len
    padded_seq_len = math.ceil(seq_len / token_pack) * token_pack
    compressed_len = seq_len // 128
    q = torch.randn((seq_len, args.heads, HEAD_DIM), dtype=torch.bfloat16, device=device)
    kv = torch.randn((seq_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device)
    compressed = torch.randn(
        (compressed_len, 1, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    padded_compressed = torch.zeros(
        (args.compiled_compressed_kv_len, 1, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    padded_compressed[:compressed_len].copy_(compressed)
    q_padded = torch.zeros(
        (padded_seq_len, args.heads, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    q_padded[:seq_len].copy_(q)
    kv_padded = torch.zeros(
        (padded_seq_len, 1, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_padded[:seq_len].copy_(kv)
    combined = torch.cat((padded_compressed, kv_padded), dim=0).contiguous()

    packed_seq = padded_seq_len // token_pack
    indices = torch.full(
        (packed_seq, 1, TOPK), -1, dtype=torch.int32, device=device
    )
    row_masks = torch.zeros_like(indices)
    lengths = torch.empty((packed_seq,), dtype=torch.int32, device=device)
    for pack in range(packed_seq):
        start = pack * token_pack
        end = start + token_pack - 1
        n_compressed = min((end + 1) // 128, compressed_len)
        swa_start = max(start - 127, 0)
        n_swa = end - swa_start + 1
        swa_index_offset = max(n_compressed, args.swa_index_offset)
        if swa_index_offset + n_swa > TOPK:
            raise ValueError("SWA index offset exceeds the compiled topk")
        lengths[pack] = swa_index_offset + n_swa
        indices[pack, 0, :n_compressed] = torch.arange(
            n_compressed, dtype=torch.int32, device=device
        )
        indices[pack, 0, swa_index_offset : swa_index_offset + n_swa] = (
            args.compiled_compressed_kv_len
            + torch.arange(n_swa, dtype=torch.int32, device=device)
            + swa_start
        )
        if args.row_mask:
            for slot in range(n_compressed):
                logical_kv = (slot + 1) * 128 - 1
                mask = 0
                for row in range(token_pack):
                    query_token = start + row
                    if query_token < seq_len and logical_kv <= query_token:
                        mask |= 1 << row
                row_masks[pack, 0, slot] = mask
            for offset in range(n_swa):
                logical_kv = swa_start + offset
                mask = 0
                for row in range(token_pack):
                    query_token = start + row
                    if (
                        query_token < seq_len
                        and logical_kv <= query_token
                        and logical_kv > query_token - 128
                    ):
                        mask |= 1 << row
                row_masks[pack, 0, swa_index_offset + offset] = mask

    q_pack = q_padded.view(
        packed_seq, args.heads * token_pack, HEAD_DIM
    ).contiguous()
    sink = torch.linspace(-1.0, 1.0, args.heads, dtype=torch.float32, device=device)
    sink_pack = sink.repeat(token_pack)
    output = torch.empty_like(q_pack)
    run_outputs = (
        [output]
        if args.redundant_runs == 1
        else [torch.empty_like(q_pack) for _ in range(args.redundant_runs)]
    )
    median_low = torch.empty_like(q_pack) if args.redundant_runs == 3 else None
    median_high = torch.empty_like(q_pack) if args.redundant_runs == 3 else None
    max_logits = torch.empty(
        (packed_seq, args.heads * token_pack), dtype=torch.float32, device=device
    )
    lse = torch.empty_like(max_logits)
    def run_fused() -> None:
        chunk_size = args.max_pack_blocks or packed_seq
        for run_output in run_outputs:
            for start in range(0, packed_seq, chunk_size):
                end = min(start + chunk_size, packed_seq)
                run(
                    q_pack[start:end],
                    combined,
                    indices[start:end],
                    lengths[start:end],
                    row_masks[start:end],
                    sink_pack,
                    run_output[start:end],
                    max_logits[start:end],
                    lse[start:end],
                )
                if args.sync_each_chunk:
                    torch.musa.synchronize()
        if args.redundant_runs == 3:
            torch.minimum(run_outputs[0], run_outputs[1], out=median_low)
            torch.maximum(run_outputs[0], run_outputs[1], out=median_high)
            torch.minimum(median_high, run_outputs[2], out=median_high)
            torch.maximum(median_low, median_high, out=output)

    run_fused()
    torch.musa.synchronize()

    ref = torch.zeros_like(q.float())
    ref_max_logits = torch.empty((seq_len, args.heads), dtype=torch.float32, device=device)
    ref_lse = torch.empty_like(ref_max_logits)
    for token in range(seq_len):
        valid_compressed = min((token + 1) // 128, compressed_len)
        key_rows = torch.cat(
            (compressed[:valid_compressed, 0], kv[max(0, token - 127) : token + 1, 0]),
            dim=0,
        ).float()
        logits = torch.matmul(q[token].float(), key_rows.transpose(0, 1))
        logits *= 1.0 / math.sqrt(HEAD_DIM)
        ref_max_logits[token] = logits.max(dim=-1).values
        ref_lse[token] = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        ref[token] = torch.matmul(probs, key_rows)
        ref[token] *= torch.sigmoid(
            ref_lse[token] - sink
        ).unsqueeze(-1)
    fused_output = output.view(padded_seq_len, args.heads, HEAD_DIM)[:seq_len]
    output_diff = (fused_output.float() - ref).abs()
    max_abs = output_diff.max().item()
    flat_argmax = int(output_diff.argmax().item())
    worst_token = flat_argmax // (args.heads * HEAD_DIM)
    worst_remainder = flat_argmax % (args.heads * HEAD_DIM)
    worst_head = worst_remainder // HEAD_DIM
    worst_dim = worst_remainder % HEAD_DIM
    first_bad_rows = torch.nonzero(
        output_diff.amax(dim=(1, 2)) > 2e-2, as_tuple=False
    )
    first_bad_token = int(first_bad_rows[0].item()) if first_bad_rows.numel() else -1
    print(
        "MATE_MODEL1_PREFILL_COMPARE "
        f"output_abs={max_abs:.6f} worst=({worst_token},{worst_head},{worst_dim}) "
        f"first_bad_token={first_bad_token} swa_index_offset={args.swa_index_offset}"
    )
    repeat_max_abs = max_abs
    repeat_outputs_close = torch.allclose(
        fused_output, ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2
    )
    for repeat_index in range(1, args.repeat_kernel):
        run_fused()
        torch.musa.synchronize()
        repeat_output = output.view(padded_seq_len, args.heads, HEAD_DIM)[:seq_len]
        repeat_diff = (repeat_output.float() - ref).abs()
        segment_abs = [
            repeat_diff[..., start : start + 128].max().item()
            for start in range(0, HEAD_DIM, 128)
        ]
        current_max_abs = max(segment_abs)
        repeat_max_abs = max(repeat_max_abs, current_max_abs)
        repeat_outputs_close = repeat_outputs_close and torch.allclose(
            repeat_output, ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2
        )
        if args.repeat_verbose or not torch.allclose(
            repeat_output, ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2
        ):
            print(
                "MATE_MODEL1_PREFILL_REPEAT "
                f"index={repeat_index} output_abs={current_max_abs:.6f} "
                f"segments={[round(value, 6) for value in segment_abs]}"
            )
    max_abs = repeat_max_abs
    fused_max_logits = max_logits.view(padded_seq_len, args.heads)[:seq_len]
    fused_lse = lse.view(padded_seq_len, args.heads)[:seq_len]
    max_logit_abs = (fused_max_logits - ref_max_logits).abs().max().item()
    lse_abs = (fused_lse - ref_lse).abs().max().item()
    if not repeat_outputs_close:
        raise RuntimeError(f"MODEL1 prefill mismatch: max_abs={max_abs}")
    if not torch.allclose(fused_max_logits, ref_max_logits, atol=2e-2, rtol=2e-2):
        raise RuntimeError(f"MODEL1 prefill max-logit mismatch: max_abs={max_logit_abs}")
    if not torch.allclose(fused_lse, ref_lse, atol=2e-2, rtol=2e-2):
        raise RuntimeError(f"MODEL1 prefill LSE mismatch: max_abs={lse_abs}")
    print(
        "MATE_MODEL1_PREFILL_SMOKE_PASS "
        f"heads={args.heads} seq={seq_len} padded={padded_seq_len} "
        f"output_abs={max_abs:.6f} "
        f"max_logit_abs={max_logit_abs:.6f} lse_abs={lse_abs:.6f}"
    )

    if args.benchmark:
        def torch_fallback() -> torch.Tensor:
            q_heads = q.permute(1, 0, 2).float()
            kv_float = kv[:, 0].float()
            compressed_float = compressed[:, 0].float()
            scale = 1.0 / math.sqrt(HEAD_DIM)
            ori_scores = torch.matmul(q_heads, kv_float.transpose(0, 1)) * scale
            positions = torch.arange(seq_len, device=device)
            ori_mask = positions[None, :] <= positions[:, None]
            ori_mask &= positions[None, :] > positions[:, None] - 128
            ori_scores.masked_fill_(~ori_mask.unsqueeze(0), float("-inf"))
            cmp_scores = (
                torch.matmul(q_heads, compressed_float.transpose(0, 1)) * scale
            )
            cmp_positions = torch.arange(compressed_len, device=device)
            cmp_mask = cmp_positions[None, :] < ((positions[:, None] + 1) // 128)
            cmp_scores.masked_fill_(~cmp_mask.unsqueeze(0), float("-inf"))
            max_scores = torch.maximum(
                ori_scores.max(dim=-1, keepdim=True).values,
                cmp_scores.max(dim=-1, keepdim=True).values,
            )
            exp_ori = torch.exp(ori_scores - max_scores)
            exp_cmp = torch.exp(cmp_scores - max_scores)
            denom = exp_ori.sum(dim=-1, keepdim=True)
            denom += exp_cmp.sum(dim=-1, keepdim=True)
            denom += torch.exp(sink.view(args.heads, 1, 1) - max_scores)
            context = torch.matmul(exp_ori / denom, kv_float.unsqueeze(0))
            context += torch.matmul(exp_cmp / denom, compressed_float.unsqueeze(0))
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
            "MATE_MODEL1_PREFILL_BENCH "
            f"heads={args.heads} seq={seq_len} iterations={args.iterations} "
            f"fused_ms={fused_ms:.3f} fallback_ms={fallback_ms:.3f} "
            f"speedup={fallback_ms / fused_ms:.3f}"
        )


if __name__ == "__main__":
    main()
