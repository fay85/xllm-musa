#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPU load test + numerics verification for the fused dense-prequant mubins.

Replicates xllm/core/kernels/musa/musa_aot_kernel.cpp exactly:
  manifest.json -> muModuleLoad(mubin) -> muModuleGetFunction(symbol)
  -> muLaunchKernel(fn, gx, gy, gz, threads, 1, 1, shared, stream, params, NULL)
and deepseek_v41_dense_block32.cpp's argument/grids for split+reduce.

Also cross-checks against zhangyu's m-dir static-shape kernels
(quant/gemm/reduce via deepseek_v41_dense_prequant_block32's layout) on a
shared D-side shape, and against an exact FP8-quantization emulation.

Run on a GPU machine inside the 1102-dev image, e.g.:
  docker exec <container> python3 \
    /data/nfs_shared/jiaming.wang/dsv41_flash_opt/scripts/verify_fused_mubin.py
"""

import ctypes
import ctypes.util
import json
import math
import os
import sys

import torch
import torch_musa  # noqa: F401  (registers the musa backend)

FUSED = os.environ.get(
    "FUSED_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prebuilt", "dense_prequant_fused"),
)
MDIR = os.environ.get("MDIR", "/opt/xllm/v41_assets/dense_prequant_tp1")

torch.manual_seed(0)

# ---------------------------------------------------------------------------
# MUSA driver API via ctypes (same calls as the C++ loader)
# ---------------------------------------------------------------------------
_CANDIDATES = [
    "/usr/local/musa/lib/libmusa.so",
    "/usr/local/musa/lib/libmusa.so.1",
    "libmusa.so",
]


def load_musa_driver():
    for name in _CANDIDATES:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("cannot dlopen libmusa")


class MUSA:
    def __init__(self):
        self.lib = load_musa_driver()
        self.lib.muGetErrorString.restype = ctypes.c_char_p
        self.lib.muGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        self.lib.muModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.lib.muModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.lib.muLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._modules = []

    def check(self, result, what):
        if result == 0:
            return
        text = ctypes.c_char_p()
        self.lib.muGetErrorString(result, ctypes.byref(text))
        raise RuntimeError(f"{what} failed: MUSA error {result} "
                           f"{text.value.decode() if text.value else '?'}")

    def function(self, directory, key):
        with open(os.path.join(directory, "manifest.json")) as handle:
            manifest = json.load(handle)
        assert manifest["target"]["arch"] == 31, manifest["target"]
        entry = manifest["kernels"][key]
        module = ctypes.c_void_p()
        path = os.path.join(directory, entry["file"]).encode()
        self.check(self.lib.muModuleLoad(ctypes.byref(module), path),
                   f"muModuleLoad({path})")
        self._modules.append(module)
        function = ctypes.c_void_p()
        symbol = entry["symbol"].encode()
        self.check(self.lib.muModuleGetFunction(ctypes.byref(function), module, symbol),
                   f"muModuleGetFunction({symbol})")
        return function, entry

    def launch(self, function, entry, grid, values):
        """values: list of ctypes objects in engine argument order."""
        params = (ctypes.c_void_p * len(values))(
            *[ctypes.cast(ctypes.pointer(v), ctypes.c_void_p) for v in values])
        stream = torch.musa.current_stream()
        raw = getattr(stream, "musa_stream", None)
        if raw is None:
            raw = getattr(stream, "cuda_stream")
        self.check(
            self.lib.muLaunchKernel(
                function, grid[0], grid[1], grid[2],
                entry["threads"], 1, 1, entry["shared"],
                ctypes.c_void_p(raw), params, None),
            "muLaunchKernel")


MUSA = MUSA()


# ---------------------------------------------------------------------------
# Reference: exact emulation of the kernel's quantization semantics
# ---------------------------------------------------------------------------
def pow2_ceil_scale(amax):
    raw = (amax / 448.0).to(torch.float32)
    bits = raw.view(torch.int32)
    return ((bits + 0x7FFFFF) & -0x800000).view(torch.float32)


def reference_output(inputs, weight, weight_scale):
    rows, hidden = inputs.shape
    columns = weight.shape[0]
    x = inputs.to(torch.float32)
    blocks = x.view(rows, hidden // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-10)
    scale = pow2_ceil_scale(amax)
    quant = ((blocks / scale[..., None]).clamp(-448.0, 448.0)
             .to(torch.float8_e4m3fn).to(torch.float32) * scale[..., None])
    scale_expanded = weight_scale.repeat_interleave(32, 0).repeat_interleave(32, 1)
    ref = quant.reshape(rows, hidden) @ (weight.to(torch.float32) * scale_expanded).t()
    return ref.to(torch.bfloat16)


def fused_launch(inputs, weight, weight_scale):
    """Exactly deepseek_v41_dense_block32 (rows <= 512)."""
    rows, hidden = inputs.shape
    columns = weight.shape[0]
    splits = 16 if hidden % 512 == 0 else 4
    partials = torch.empty((splits, rows, columns), device=inputs.device,
                           dtype=torch.float32)
    output = torch.empty((rows, columns), device=inputs.device,
                         dtype=torch.bfloat16)
    function, entry = MUSA.function(FUSED, f"split{splits}")
    values = [ctypes.c_uint64(inputs.data_ptr()),
              ctypes.c_uint64(weight.data_ptr()),
              ctypes.c_uint64(weight_scale.data_ptr()),
              ctypes.c_uint64(partials.data_ptr()),
              ctypes.c_int32(rows), ctypes.c_int32(columns),
              ctypes.c_int32(hidden)]
    MUSA.launch(function, entry, ((columns + 31) // 32, splits, (rows + 31) // 32),
                values)
    function, entry = MUSA.function(FUSED, f"reduce{splits}")
    elements = rows * columns
    values = [ctypes.c_uint64(partials.data_ptr()),
              ctypes.c_uint64(output.data_ptr()),
              ctypes.c_int32(elements)]
    MUSA.launch(function, entry, ((elements + 255) // 256, 1, 1), values)
    return output


def mdir_launch(inputs, weight, weight_scale, splits):
    """Exactly deepseek_v41_dense_prequant_block32 (rows <= 48)."""
    rows, hidden = inputs.shape
    columns = weight.shape[0]
    directory = os.path.join(MDIR, f"m{rows}_n{columns}_k{hidden}_s{splits}")
    quantized = torch.empty_like(inputs, dtype=torch.float8_e4m3fn)
    input_scale = torch.empty((rows, hidden // 32), device=inputs.device,
                              dtype=torch.float32)
    partials = torch.empty((splits, rows, columns), device=inputs.device,
                           dtype=torch.float32)
    output = torch.empty((rows, columns), device=inputs.device,
                         dtype=torch.bfloat16)
    function, entry = MUSA.function(directory, "quant")
    values = [ctypes.c_uint64(inputs.data_ptr()),
              ctypes.c_uint64(quantized.data_ptr()),
              ctypes.c_uint64(input_scale.data_ptr())]
    MUSA.launch(function, entry, ((rows * hidden // 32 + 15) // 16, 1, 1), values)
    function, entry = MUSA.function(directory, "gemm")
    values = [ctypes.c_uint64(quantized.data_ptr()),
              ctypes.c_uint64(weight.data_ptr()),
              ctypes.c_uint64(input_scale.data_ptr()),
              ctypes.c_uint64(weight_scale.data_ptr()),
              ctypes.c_uint64(partials.data_ptr())]
    MUSA.launch(function, entry, (columns // 32, splits, 1), values)
    function, entry = MUSA.function(directory, "reduce")
    elements = rows * columns
    values = [ctypes.c_uint64(partials.data_ptr()),
              ctypes.c_uint64(output.data_ptr()),
              ctypes.c_int32(elements)]
    MUSA.launch(function, entry, ((elements + 255) // 256, 1, 1), values)
    return output


def make_case(rows, columns, hidden, device):
    inputs = (torch.randn(rows, hidden, device=device) * 0.5).to(torch.bfloat16)
    weight = (torch.randn(columns, hidden, device=device) * 0.3).clamp(
        -416.0, 416.0).to(torch.float8_e4m3fn)
    # power-of-two scales in the UE8M0-converted F32 family
    exponents = torch.randint(-6, 3, (columns // 32, hidden // 32),
                              device=device, dtype=torch.int32)
    weight_scale = torch.pow(2.0, exponents).to(torch.float32).contiguous()
    inputs = inputs.contiguous()
    weight = weight.contiguous()
    return inputs, weight, weight_scale


def compare(name, got, want, label):
    torch.musa.synchronize()
    delta = (got.to(torch.float32) - want.to(torch.float32)).abs()
    magnitude = want.to(torch.float32).abs().clamp_min(1e-6)
    relative = (delta / magnitude)
    print(f"  [{name}] vs {label}: max_abs={delta.max().item():.3e} "
          f"mean_rel={relative.mean().item():.3e} "
          f"max_rel={relative.max().item():.3e}")
    assert delta.max().item() <= 0.05 * magnitude.max().item() + 0.02, (
        name, label, delta.max().item(), magnitude.max().item())


def main():
    device = torch.device("musa:0")
    torch.musa.set_device(device)
    print(f"device: {torch.musa.get_device_name(0)}")
    print(f"manifest loaded from {FUSED}")

    cases = [
        # (rows, columns, hidden, note)
        (1, 512, 5120, "D shape n512_k5120 (splits16)"),
        (10, 5120, 8192, "D shape n5120_k8192 (splits16)"),
        (33, 2304, 5120, "odd rows, n2304_k5120"),
        (48, 1280, 5120, "D shape n1280_k5120 rows=48"),
        (49, 5120, 2304, "rows>48, k2304 (splits4)"),
        (100, 32768, 1280, "big N, k1280 (splits4)"),
        (512, 5120, 8192, "max tile rows=512"),
        (511, 4096, 1024, "max rows-1, k1024"),
        (7, 4608, 5120, "P-ish shape n4608"),
        (2048, 512, 7168, "k7168 %512!=0 (splits4)"),
    ]
    for rows, columns, hidden, note in cases:
        print(f"case rows={rows} n={columns} k={hidden} ({note})")
        inputs, weight, weight_scale = make_case(rows, columns, hidden, device)
        # tile at 512 like the planned fp8_forward wiring
        tiles = []
        for start in range(0, rows, 512):
            piece = inputs.narrow(0, start, min(512, rows - start))
            tiles.append(fused_launch(piece.contiguous(), weight, weight_scale))
        got = torch.cat(tiles, 0)
        want = reference_output(inputs, weight, weight_scale)
        compare("fused", got, want, "fp8 emulation")
        bf16 = (inputs.to(torch.float32) @
                (weight.to(torch.float32) * weight_scale.repeat_interleave(
                    32, 0).repeat_interleave(32, 1)).t()).to(torch.bfloat16)
        compare("fused", got, bf16, "bf16 matmul (P baseline family)")

    # Optional P/D consistency: legacy static m-dir path vs fused on the same inputs
    if os.path.isdir(MDIR):
        print(f"cross-check vs static m-dir assets ({MDIR})")
        rows, columns, hidden, splits = 10, 5120, 8192, 4
        inputs, weight, weight_scale = make_case(rows, columns, hidden, device)
        mdir_out = mdir_launch(inputs, weight, weight_scale, splits)
        fused_out = fused_launch(inputs, weight, weight_scale)
        want = reference_output(inputs, weight, weight_scale)
        compare("m-dir", mdir_out, want, "fp8 emulation")
        compare("fused", fused_out, want, "fp8 emulation")
        delta = (mdir_out.to(torch.float32) - fused_out.to(torch.float32)).abs()
        scale = want.to(torch.float32).abs().max().item()
        print(f"  m-dir vs fused: max_abs={delta.max().item():.3e} "
              f"(output magnitude max={scale:.3e})")
        assert delta.max().item() < 2e-3 * scale, (
            "m-dir and fused disagree beyond fp8 noise",
            delta.max().item(), scale)
    else:
        print(f"skip optional static m-dir cross-check (MDIR not found: {MDIR})")

    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
