#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconstructed AOT exporter: shape-generic fused dense-prequant FP8 GEMM mubins.

Emits the `split{4,16}` / `reduce{4,16}` kernel pair consumed by
xllm/core/kernels/musa/deepseek_v41/deepseek_v41_dense_block32.cpp
(deepseek_v41_dense_block32: 7-arg split, 3-arg reduce, grid
((N+31)/32, splits, (M+31)/32) / ((elements+255)/256, 1, 1)).

Format reverse-engineered from the existing static-shape assets at
/data/nfs_shared/zhangyu/xllm/v41_assets/dense_prequant_tp1 (Triton 3.2.0
mtgpu backend, target arch 31 = PH1, mubin = ELF e_machine 253 loaded via
muModuleLoad; manifest.json per directory with kernels.<key> entries).

Kernel semantics follow SGLang 7c97bb0e prequantized_decode_gemm's fused
variant (quantize inline per 32-element row block with power-of-two
scales, tl.dot fp8, per-(col32, k32) weight scales, FP32 split partials,
split-summing reduce) but with runtime shapes (rows/columns/hidden as i32
arguments) and a 32-row tile grid dimension so any rows <= 512 works.

Run INSIDE the build container (Triton 3.2.0 + mtgpu; no GPU required):

  docker exec dsv41_flash_opt_build python3 \
      /data/nfs_shared/jiaming.wang/dsv41_flash_opt/scripts/export_dense_prequant_fused.py \
      --output /data/nfs_shared/jiaming.wang/dsv41_flash_opt/assets/dense_prequant_fused

The output directory layout:

  split4.mubin split16.mubin reduce4.mubin reduce16.mubin
  manifest.json       (loader contract; see musa_aot_kernel.cpp)
  export_summary.json (existence checked by deepseek_v41_native.h)
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys

import triton
import triton.language as tl
from triton.backends.compiler import AttrsDescriptor, GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import compile as triton_compile

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@triton.jit
def dsv41_fused_split(
    input_ptr,  # *bf16 [rows, hidden]
    weight_ptr,  # *fp8e4nv [columns, hidden]
    scale_ptr,  # *fp32 [columns // 32, hidden // 32]
    partial_ptr,  # *fp32 [splits, rows, columns]
    rows,  # i32
    columns,  # i32
    hidden,  # i32
    SPLITS: tl.constexpr,
):
    pid_n = tl.program_id(0)  # 32-wide column tile
    split = tl.program_id(1)
    pid_m = tl.program_id(2)  # 32-row tile
    row = pid_m * 32 + tl.arange(0, 32)
    row_ok = row < rows
    col = pid_n * 32 + tl.arange(0, 32)
    kk = tl.arange(0, 32)
    acc = tl.zeros((32, 32), tl.float32)
    tiles_per_split = hidden // 32 // SPLITS
    for local_tile in range(0, tiles_per_split):
        tile = split * tiles_per_split + local_tile
        k = tile * 32 + kk
        # Fused activation quantization: per (row, 32-element k block)
        # power-of-two scale (amax / 448 rounded up in exponent bits),
        # identical family to the offline quant kernel of the m-dir assets.
        values = tl.load(
            input_ptr + row[:, None] * hidden + k[None, :],
            mask=row_ok[:, None],
            other=0.0,
        ).to(tl.float32)
        maximum = tl.maximum(tl.abs(tl.max(tl.abs(values), 1)), 1e-10)
        raw_scale = maximum * (1.0 / 448.0)
        scale_bits = raw_scale.to(tl.int32, bitcast=True)
        act_scale = ((scale_bits + 0x7FFFFF) & -0x800000).to(
            tl.float32, bitcast=True
        )
        quantized = tl.minimum(
            tl.maximum(values * (1.0 / act_scale)[:, None], -448.0), 448.0
        ).to(weight_ptr.dtype.element_ty)
        weights = tl.load(weight_ptr + col[None, :] * hidden + k[:, None])
        weight_scale = tl.load(scale_ptr + (col // 32) * (hidden // 32) + tile)
        acc += tl.dot(quantized, weights) * act_scale[:, None] * weight_scale[None, :]
    tl.store(
        partial_ptr + split * rows * columns + row[:, None] * columns + col[None, :],
        acc,
        mask=row_ok[:, None],
    )


@triton.jit
def dsv41_fused_reduce(
    parts_ptr,  # *fp32 [splits, elements]
    out_ptr,  # *bf16 [elements]
    elements,  # i32
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    sp = tl.arange(0, SPLITS)
    values = tl.load(
        parts_ptr + sp[:, None] * elements + offsets[None, :],
        mask=mask[None, :],
        other=0.0,
    )
    tl.store(out_ptr + offsets, tl.sum(values, axis=0), mask=mask)


@triton.jit
def dsv41_quant128(
    input_ptr,   # *bf16 [rows, hidden]
    output_ptr,  # *fp8e4nv [rows, hidden]
    scale_ptr,   # *fp32 [rows, hidden // 128]
    hidden,      # i32
):
    # Per-(row, 128-element k block) power-of-two activation quantization
    # for the MATE 128-block dense GEMM route (memory-bound; grid contract:
    # (rows, hidden // 128, 1)).
    row = tl.program_id(0)
    kblock = tl.program_id(1)
    blocks_per_row = hidden // 128
    offs = row * hidden + kblock * 128 + tl.arange(0, 128)
    values = tl.load(input_ptr + offs).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.abs(values)), 1e-10)
    raw_scale = maximum * (1.0 / 448.0)
    scale_bits = raw_scale.to(tl.int32, bitcast=True)
    scale = ((scale_bits + 0x7FFFFF) & -0x800000).to(tl.float32, bitcast=True)
    quantized = tl.minimum(
        tl.maximum(values * (1.0 / scale), -448.0), 448.0)
    tl.store(output_ptr + offs, quantized.to(output_ptr.dtype.element_ty))
    tl.store(scale_ptr + row * blocks_per_row + kblock, scale)


QUANT128_SIGNATURE = {
    "input_ptr": "*bf16",
    "output_ptr": "*fp8e4nv",
    "scale_ptr": "*fp32",
    "hidden": "i32",
}


# ---------------------------------------------------------------------------
# Export machinery
# ---------------------------------------------------------------------------

TARGET = GPUTarget("musa", 31, 32)
BLOCK_REDUCE = 256


def compile_one(fn, signature, constants, hints, num_warps=4):
    attrs = AttrsDescriptor.from_hints(hints)
    src = ASTSource(fn=fn, signature=signature, constants=constants, attrs=attrs)
    compiled = triton_compile(
        src,
        target=TARGET,
        options={"num_warps": num_warps, "num_stages": 1, "num_ctas": 1},
    )
    metadata = compiled.metadata
    assert metadata.num_ctas == 1, metadata
    assert tuple(metadata.cluster_dims) == (1, 1, 1), metadata
    binary = compiled.asm["mubin"]
    assert binary[:4] == b"\x7fELF", "mubin stage did not emit an ELF"
    return binary, metadata


def kernel_entry(directory, key, binary, metadata, filename):
    path = os.path.join(directory, filename)
    with open(path, "wb") as handle:
        handle.write(binary)
    return {
        "file": filename,
        "sha256": hashlib.sha256(binary).hexdigest(),
        "bytes": len(binary),
        "symbol": metadata.name,
        "threads": metadata.num_warps * TARGET.warp_size,
        "shared": metadata.shared,
        "num_ctas": metadata.num_ctas,
        "cluster_dims": list(metadata.cluster_dims),
    }


SPLIT_SIGNATURE = {
    "input_ptr": "*bf16",
    "weight_ptr": "*fp8e4nv",
    "scale_ptr": "*fp32",
    "partial_ptr": "*fp32",
    "rows": "i32",
    "columns": "i32",
    "hidden": "i32",
}
SPLIT_HINTS = {0: 16, 1: 16, 2: 16, 3: 16}
REDUCE_SIGNATURE = {
    "parts_ptr": "*fp32",
    "out_ptr": "*bf16",
    "elements": "i32",
}
REDUCE_HINTS = {0: 16, 1: 16}


def export(output_directory, splits_list):
    if os.path.isdir(output_directory):
        shutil.rmtree(output_directory)
    os.makedirs(output_directory)
    kernels = {}
    summary = []
    for splits in splits_list:
        for kind, fn, signature, constants, hints in (
            (
                "split",
                dsv41_fused_split,
                SPLIT_SIGNATURE,
                {"SPLITS": splits},
                SPLIT_HINTS,
            ),
            (
                "reduce",
                dsv41_fused_reduce,
                REDUCE_SIGNATURE,
                {"SPLITS": splits, "BLOCK": BLOCK_REDUCE},
                REDUCE_HINTS,
            ),
        ):
            key = f"{kind}{splits}"
            binary, metadata = compile_one(fn, signature, constants, hints)
            entry = kernel_entry(
                output_directory, key, binary, metadata, f"{key}.mubin"
            )
            kernels[key] = entry
            summary.append(
                {
                    "directory": output_directory,
                    "kernel": key,
                    "symbol": entry["symbol"],
                    "splits": splits,
                    "reduce_block": BLOCK_REDUCE if kind == "reduce" else None,
                    "grid": (
                        "((columns+31)/32, splits, (rows+31)/32)"
                        if kind == "split"
                        else "((elements+255)/256, 1, 1)"
                    ),
                    "entry": entry,
                }
            )
            print(
                f"exported {key}: symbol={entry['symbol']} "
                f"bytes={entry['bytes']} threads={entry['threads']} "
                f"shared={entry['shared']}"
            )
    # quant128: the per-(row, 128-block) activation quantization kernel for
    # the MATE 128-block dense GEMM route (memory-bound; grid contract
    # (rows, hidden // 128, 1), 4th manifest key "quant128").
    binary, metadata = compile_one(
        dsv41_quant128, QUANT128_SIGNATURE, None, {0: 16, 1: 16, 2: 16},
        num_warps=1)
    entry = kernel_entry(output_directory, "quant128", binary, metadata,
                         "quant128.mubin")
    kernels["quant128"] = entry
    summary.append(
        {
            "directory": output_directory,
            "kernel": "quant128",
            "symbol": entry["symbol"],
            "grid": "(rows, hidden // 128, 1)",
            "entry": entry,
        })
    print(
        f"exported quant128: symbol={entry['symbol']} "
        f"bytes={entry['bytes']} threads={entry['threads']} "
        f"shared={entry['shared']}"
    )
    source_sha = hashlib.sha256(
        open(__file__, "rb").read()
    ).hexdigest()
    manifest = {
        "source_sha256": source_sha,
        "reference": (
            "Reconstructed exporter; kernel semantics from SGLang 7c97bb0e "
            "prequantized_decode_gemm fused variant, shape-generic "
            "(rows/columns/hidden runtime i32) for "
            "deepseek_v41_dense_block32.cpp"
        ),
        "static_shape": None,
        "shape_generic": {
            "rows_runtime_arg": "i32, <= 512, caller tiles",
            "columns_runtime_arg": "i32, % 32 == 0",
            "hidden_runtime_arg": "i32, % 128 == 0",
            "split_selection": "16 if hidden % 512 == 0 else 4 (carrier policy)",
        },
        "activation_minimum": 0.0000000001,
        "activation_scale": "block32 power-of-two FP32 (inline, fused)",
        "alignment_bytes": 16,
        "alignment_contract": (
            "Native caller validates input/weight/scale pointer alignment; "
            "all pointers divisible by 16"
        ),
        "target": {"backend": "musa", "arch": 31, "warp_size": 32},
        "triton_version": triton.__version__,
        "kernels": kernels,
        "status": "EXPORTED_REQUIRES_NATIVE_GPU_AND_GRAPH_VALIDATION",
    }
    with open(os.path.join(output_directory, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    with open(
        os.path.join(output_directory, "export_summary.json"), "w"
    ) as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(f"wrote {output_directory}/manifest.json")
    print(f"wrote {output_directory}/export_summary.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        required=True,
        help="asset output directory (recreated)",
    )
    parser.add_argument(
        "--splits",
        default="4,16",
        help="comma-separated split counts to export (default 4,16 = the "
             "carrier contract; e.g. --splits 1,4,16 also emits the "
             "experimental unsplit pair, measured slower on prefill)",
    )
    args = parser.parse_args()
    splits_list = sorted(
        {int(s) for s in args.splits.split(",") if s.strip()}
    )
    print(f"triton {triton.__version__} on {platform.python_version()}")
    print(f"splits: {splits_list}")
    export(args.output, splits_list)


if __name__ == "__main__":
    main()
