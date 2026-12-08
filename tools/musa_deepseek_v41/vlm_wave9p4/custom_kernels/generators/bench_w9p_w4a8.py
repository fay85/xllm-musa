#!/usr/bin/env python3
"""Standalone BIT0 accuracy & latency verification for Wave 9P W4A8 custom .so kernels.

Usage (on an X10000 GPU inside xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked):
    python3 generators/bench_w9p_w4a8.py
"""

import argparse
import math
import pathlib
import torch
import torch_musa  # noqa: F401
import tvm_ffi


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
PREBUILT_ROOT = SCRIPT_DIR.parent / "prebuilt"


def make_counts(g: int, active_counts: list[int], dev: torch.device) -> torch.Tensor:
    c = torch.zeros(g, dtype=torch.int32)
    step = max(1, g // max(1, len(active_counts)))
    for i, val in enumerate(active_counts):
        idx = (i * step + 1) % g
        while c[idx] != 0:
            idx = (idx + 1) % g
        c[idx] = val
    return c.to(dev)


def interleave_gu(w: torch.Tensor, ws: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    g, n2, d = w.shape
    n = n2 // 2
    b = n // 8
    wi = torch.stack([w[:, :n, :].view(g, b, 8, d), w[:, n:, :].view(g, b, 8, d)], dim=2).reshape(g, n2, d).contiguous()
    s = ws.shape[2]
    wsi = torch.stack([ws[:, :n, :].view(g, b, 8, s), ws[:, n:, :].view(g, b, 8, s)], dim=2).reshape(g, n2, s).contiguous()
    return wi, wsi


def ref_swiglu_fp8(gu_bf16: torch.Tensor, limit: float, down_scale: float) -> torch.Tensor:
    n = gu_bf16.shape[-1] // 2
    g = gu_bf16[..., :n].float().clamp(max=limit)
    u = gu_bf16[..., n:].float().clamp(min=-limit, max=limit)
    act = (g / (1.0 + torch.exp(-g))) * u * (1.0 / down_scale)
    return act.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w8-dir", type=pathlib.Path, default=PREBUILT_ROOT / "w4a8_wave8")
    ap.add_argument("--w9p-dir", type=pathlib.Path, default=PREBUILT_ROOT / "w4a8_wave9p")
    args = ap.parse_args()

    sym_orig = "mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apertoken"
    sym_swi = "mp31_masked_moe_gemm_w4a8_swiglu_fp8"
    dev = torch.device("musa:0")
    sm = torch.musa.get_device_properties(0).multi_processor_count
    torch.manual_seed(42)

    gu_orig = {
        "w8_16x256_s3": tvm_ffi.load_module(str(args.w8_dir / "w4a8_16x256_s3_lookup.so")).get_function(sym_orig),
        "w8_16x128_s5": tvm_ffi.load_module(str(args.w8_dir / "w4a8_16x128_s5_lookup.so")).get_function(sym_orig),
    }
    gu_swi = {
        "swi_16x256_sB4": tvm_ffi.load_module(str(args.w9p_dir / "w9p_gu_swiglu_16x256_sB4A2.so")).get_function(sym_swi),
        "swi_16x256_s3":  tvm_ffi.load_module(str(args.w9p_dir / "w9p_gu_swiglu_16x256_s3.so")).get_function(sym_swi),
        "swi_16x128_s5":  tvm_ffi.load_module(str(args.w9p_dir / "w9p_gu_swiglu_16x128_s5.so")).get_function(sym_swi),
        "swi_16x128_s6":  tvm_ffi.load_module(str(args.w9p_dir / "w9p_gu_swiglu_16x128_s6.so")).get_function(sym_swi),
        "swi_32x256_s3":  tvm_ffi.load_module(str(args.w9p_dir / "w9p_gu_swiglu_32x256_s3.so")).get_function(sym_swi),
    }
    dn_mods = {
        "w8_16x128_s5":   tvm_ffi.load_module(str(args.w8_dir / "w4a8_16x128_s5_lookup.so")).get_function(sym_orig),
        "vec_16x256_sB4": tvm_ffi.load_module(str(args.w9p_dir / "w9p_dn_vec_16x256_sB4A2.so")).get_function(sym_orig),
        "vec_16x128_s5":  tvm_ffi.load_module(str(args.w9p_dir / "w9p_dn_vec_16x128_s5.so")).get_function(sym_orig),
        "vec_32x256_s3":  tvm_ffi.load_module(str(args.w9p_dir / "w9p_dn_vec_32x256_s3.so")).get_function(sym_orig),
    }

    cases = [
        ("C1_e4_c32",     48, 32,  [2, 1, 2, 1]),
        ("C2_e8_c32",     48, 32,  [3, 2, 2, 2, 1, 1, 1, 1]),
        ("C4_e15_c32",    48, 32,  [4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]),
        ("C8_e26_c64",    48, 64,  [6, 5, 4, 4, 3, 3] + [2] * 6 + [1] * 14),
        ("C16_e38_c96",   48, 96,  [18, 12, 9, 8, 6, 5, 4, 4, 3, 3, 3] + [2] * 8 + [1] * 19),
    ]
    limit, down_scale = 7.0, 0.05
    inv_scale = 1.0 / down_scale

    print("=== GATE_UP (K=5120, N=4608 -> SwiGLU FP8 N=2304) ===")
    cols = list(gu_orig.keys()) + list(gu_swi.keys())
    print(f"{'case':15s} | " + " | ".join(f"{c:>15s}" for c in cols))
    for label, g, cap, ac in cases:
        k, n = 5120, 4608
        x = (torch.randn(g, cap, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
        xs = torch.rand(g, cap, 1, device=dev) * 0.05 + 0.01
        w = torch.randint(-128, 127, (g, n, k // 2), device=dev, dtype=torch.int8)
        ws = (torch.rand(g, n, k // 128, device=dev) * 0.1 + 0.01).to(torch.bfloat16)
        wi, wsi = interleave_gu(w, ws)
        cnt = make_counts(g, ac, dev)
        cnt_cpu = cnt.cpu().tolist()

        ref_bf16 = torch.empty(g, cap, n, device=dev, dtype=torch.bfloat16)
        gu_orig["w8_16x256_s3"](x, xs, w, ws, ref_bf16, cnt, cap, sm)
        torch.musa.synchronize()
        ref_fp8 = ref_swiglu_fp8(ref_bf16, limit, down_scale)

        row = []
        for fn in gu_orig.values():
            out = torch.empty(g, cap, n, device=dev, dtype=torch.bfloat16)
            for _ in range(5):
                fn(x, xs, w, ws, out, cnt, cap, sm)
            torch.musa.synchronize()
            s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            s.record()
            for _ in range(30):
                fn(x, xs, w, ws, out, cnt, cap, sm)
            e.record()
            torch.musa.synchronize()
            row.append(f"{s.elapsed_time(e) * 1000.0 / 30:6.1f}us (+sw)")
        for fn in gu_swi.values():
            out = torch.zeros((g, cap, n // 2), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
            for _ in range(5):
                fn(x, xs, wi, wsi, out, cnt, cap, sm, limit, inv_scale)
            torch.musa.synchronize()
            mm, max_abs, has_nan = 0, 0.0, False
            for gi, mi in enumerate(cnt_cpu):
                if mi > 0:
                    af, bf = out[gi, :mi].float(), ref_fp8[gi, :mi].float()
                    if torch.isnan(af).any().item():
                        has_nan = True
                    mm += int((out[gi, :mi].view(torch.uint8) != ref_fp8[gi, :mi].view(torch.uint8)).sum().item())
                    d = float((af - bf).abs().max().item())
                    if not math.isnan(d) and d > max_abs:
                        max_abs = d
            s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            s.record()
            for _ in range(30):
                fn(x, xs, wi, wsi, out, cnt, cap, sm, limit, inv_scale)
            e.record()
            torch.musa.synchronize()
            us = s.elapsed_time(e) * 1000.0 / 30
            tag = "NAN!" if has_nan else (f"{us:5.1f}us BIT0" if mm == 0 else f"{us:5.1f}us d={max_abs:.2f}")
            row.append(f"{tag:>15s}")
        print(f"{label:15s} | " + " | ".join(f"{r:>15s}" for r in row))

    print("\n=== DOWN (K=2304, N=5120 BF16) ===")
    print(f"{'case':15s} | " + " | ".join(f"{c:>15s}" for c in dn_mods.keys()))
    for label, g, cap, ac in cases:
        k, n = 2304, 5120
        x = (torch.randn(g, cap, k, device=dev) * 0.5).to(torch.float8_e4m3fn)
        xs = torch.rand(g, cap, 1, device=dev) * 0.05 + 0.01
        w = torch.randint(-128, 127, (g, n, k // 2), device=dev, dtype=torch.int8)
        ws = (torch.rand(g, n, k // 128, device=dev) * 0.1 + 0.01).to(torch.bfloat16)
        cnt = make_counts(g, ac, dev)
        cnt_cpu = cnt.cpu().tolist()
        ref_d = torch.empty(g, cap, n, device=dev, dtype=torch.bfloat16)
        dn_mods["w8_16x128_s5"](x, xs, w, ws, ref_d, cnt, cap, sm)
        torch.musa.synchronize()
        row = []
        for fn in dn_mods.values():
            out = torch.zeros(g, cap, n, device=dev, dtype=torch.bfloat16)
            for _ in range(5):
                fn(x, xs, w, ws, out, cnt, cap, sm)
            torch.musa.synchronize()
            mm = sum(int((out[gi, :mi].view(torch.int16) != ref_d[gi, :mi].view(torch.int16)).sum().item())
                     for gi, mi in enumerate(cnt_cpu) if mi > 0)
            s, e = torch.musa.Event(enable_timing=True), torch.musa.Event(enable_timing=True)
            s.record()
            for _ in range(30):
                fn(x, xs, w, ws, out, cnt, cap, sm)
            e.record()
            torch.musa.synchronize()
            us = s.elapsed_time(e) * 1000.0 / 30
            row.append(f"{us:5.1f}us BIT0" if mm == 0 else f"ERR({mm})")
        print(f"{label:15s} | " + " | ".join(f"{r:>15s}" for r in row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
