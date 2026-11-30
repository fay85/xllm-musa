#!/usr/bin/env python3
"""Standalone MUSA smoke test for the dense Mate FlashMLA ABI."""

import argparse
import math
import os
from pathlib import Path

import torch
import torch_musa
import tvm_ffi


def make_case(kv_len: int, heads: int, device: torch.device):
    page_size = 64
    pages = math.ceil(kv_len / page_size) + 1
    q_latent = torch.randn((1, 1, heads, 512), device=device, dtype=torch.bfloat16)
    q_rope = torch.randn((1, 1, heads, 64), device=device, dtype=torch.bfloat16)
    ckv = torch.randn((pages, page_size, 1, 512), device=device, dtype=torch.bfloat16)
    kpe = torch.randn((pages, page_size, 1, 64), device=device, dtype=torch.bfloat16)
    ckv.view(-1, 512)[kv_len:].zero_()
    kpe.view(-1, 64)[kv_len:].zero_()
    page_table = torch.arange(pages, device=device, dtype=torch.int32).view(1, pages)
    cache_seqlens = torch.tensor([kv_len], device=device, dtype=torch.int32)
    out = torch.empty((1, 1, heads, 512), device=device, dtype=torch.bfloat16)
    lse = torch.empty((1, 1, heads), device=device, dtype=torch.float32)
    workspace = torch.empty((16 * 1024 * 1024,), device=device, dtype=torch.uint8)
    return (q_latent, q_rope, ckv, kpe, page_table, cache_seqlens, out, lse, workspace)


def reference(case, kv_len: int, softmax_scale: float):
    q_latent, q_rope, ckv, kpe = case[:4]
    q = torch.cat((q_latent, q_rope), dim=-1).squeeze(0).squeeze(0).float()
    k = torch.cat((ckv, kpe), dim=-1).view(-1, 576)[:kv_len].float()
    v = ckv.view(-1, 512)[:kv_len].float()
    weights = torch.softmax(torch.matmul(q, k.transpose(0, 1)) * softmax_scale, dim=-1)
    return torch.matmul(weights, v).to(torch.bfloat16).view(1, 1, q.shape[0], 512)


def check_output(name: str, output: torch.Tensor, expected: torch.Tensor):
    torch.musa.synchronize()
    if not bool(torch.isfinite(output).all().item()):
        raise RuntimeError(f"{name}: output contains non-finite values")
    max_abs = (output.float() - expected.float()).abs().max().item()
    print(f"{name}: finite=true max_abs={max_abs:.6f}", flush=True)
    if max_abs > 0.03:
        raise RuntimeError(f"{name}: max_abs={max_abs:.6f} exceeds 0.03")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ops-so",
        default=os.path.join(
            os.environ.get("FLASHINFER_OPS_PATH", "/workspace/mate_cached_ops"),
            "mla_ops",
            "mla_ops.so",
        ),
    )
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument(
        "--kv-lens",
        default="64,65,67,128,193,512,513,1024,2048",
        help="comma-separated lengths",
    )
    parser.add_argument(
        "--official-wrapper",
        action="store_true",
        help="also run mate.flashmla.flash_mla_with_kvcache",
    )
    args = parser.parse_args()

    if not torch.musa.is_available():
        raise RuntimeError("MUSA is not available")
    ops_so = Path(args.ops_so)
    if not ops_so.is_file():
        raise FileNotFoundError(ops_so)
    module = tvm_ffi.load_module(str(ops_so))
    direct = module.get_function("mla")
    try:
        dispatch = module.get_function("dispatch_mla_impl_for_fa_interface")
    except AttributeError:
        # Some frozen MATE bundles export only the direct `mla` ABI.  Keep the
        # direct and official-wrapper checks usable instead of treating the
        # optional FA interface symbol as a kernel failure.
        dispatch = None
    device = torch.device("musa")
    softmax_scale = 1.0 / math.sqrt(576.0)
    lengths = [int(value) for value in args.kv_lens.split(",") if value]
    print(f"ops_so={ops_so}", flush=True)
    print(f"device={device} heads={args.heads} lengths={lengths}", flush=True)

    for kv_len in lengths:
        case = make_case(kv_len, args.heads, device)
        q_latent, q_rope, ckv, kpe, page_table, cache_seqlens, out, lse, workspace = case
        expected = reference(case, kv_len, softmax_scale)
        direct(
            q_latent,
            q_rope,
            ckv,
            kpe,
            page_table,
            cache_seqlens,
            out,
            lse,
            softmax_scale,
            False,
        )
        check_output(f"direct kv_len={kv_len}", out, expected)

        if dispatch is not None:
            dispatch(
                q_latent,
                q_rope,
                ckv,
                kpe,
                cache_seqlens,
                page_table,
                softmax_scale,
                False,
                None,
                None,
                out,
                lse,
                workspace,
                False,
            )
            check_output(f"dispatch kv_len={kv_len}", out, expected)

    if args.official_wrapper:
        import mate

        for kv_len in lengths:
            case = make_case(kv_len, args.heads, device)
            q_latent, q_rope, ckv, kpe, page_table, cache_seqlens = case[:6]
            q = torch.cat((q_latent, q_rope), dim=-1)
            kv = torch.cat((ckv, kpe), dim=-1)
            metadata, num_splits = mate.flashmla.get_mla_metadata(
                cache_seqlens, args.heads, 1
            )
            out, _ = mate.flashmla.flash_mla_with_kvcache(
                q,
                kv,
                page_table,
                cache_seqlens,
                512,
                metadata,
                num_splits,
                softmax_scale,
                False,
            )
            expected = reference(case, kv_len, softmax_scale)
            check_output(f"official kv_len={kv_len}", out, expected)

    print("MATE_FLASHMLA_SMOKE_PASS", flush=True)


if __name__ == "__main__":
    main()
