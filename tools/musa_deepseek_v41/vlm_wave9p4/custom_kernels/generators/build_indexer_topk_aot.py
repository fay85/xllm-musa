#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export radix top-k Triton AOT MUBINs (`select_{128..32768}_{0,1}.mubin`) for MUSA MP31.

Derived from SGLang 7c97bb0 `indexer_radix_topk.py` with runtime K, visible
lengths, candidate masks, and exact original-index stable FP32 tie breaking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dense_block32_aot import export_triton_mubin

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_indexer_topk_aot")

DEFAULT_WIDTHS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


@triton.jit
def indexer_radix_select(
    scores: tl.tensor,
    candidates: tl.tensor,
    visible: tl.tensor,
    output: tl.tensor,
    width: tl.tensor,
    topk: tl.tensor,
    PADDED: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, PADDED)
    in_range = columns < width
    values = tl.load(scores + row * width + columns, in_range, -float("inf"))
    if HAS_CANDIDATES:
        candidate_mask = tl.load(candidates + row * width + columns, in_range, False)
        values = tl.where(candidate_mask, values, -float("inf"))
    # PyTorch stable argsort treats both signed zeros as equal.
    values = tl.where(values == 0.0, 0.0, values)
    bits = values.to(tl.uint32, bitcast=True)
    signed = bits.to(tl.int32, bitcast=True)
    ordered = tl.where(signed < 0, ~bits, bits ^ 0x80000000).to(tl.uint32)
    ordered = tl.where(values != values, 0xFFFFFFFF, ordered)
    ordered = tl.where(in_range, ordered, 0)
    threshold = tl.full((), 0, tl.uint32)
    for step in tl.static_range(32):
        candidate = threshold | (1 << (31 - step))
        count = tl.sum(((ordered >= candidate) & in_range).to(tl.int32), 0)
        threshold = tl.where(count >= topk, candidate, threshold)
    higher = (ordered > threshold) & in_range
    equal = (ordered == threshold) & in_range
    higher_count = tl.sum(higher.to(tl.int32), 0)
    equal_rank = tl.cumsum(equal.to(tl.int32), 0)
    selected = higher | (equal & (equal_rank <= topk - higher_count))
    positions = tl.cumsum(selected.to(tl.int32), 0) - 1
    limit = tl.load(visible + row)
    valid = (columns < limit) & (tl.abs(values) < float("inf"))
    tl.store(output + row * topk + positions, tl.where(valid, columns, -1), selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score-directory",
        type=Path,
        default=None,
        help="Optional directory with existing indexer_score manifest.json to merge into --output",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-width",
        type=int,
        default=32768,
        choices=DEFAULT_WIDTHS,
        help="Maximum radix width to export (default: 32768)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    manifest_path = args.output / "manifest.json"
    if args.score_directory is not None:
        score_dir = args.score_directory.resolve()
        manifest = json.loads((score_dir / "manifest.json").read_text(encoding="utf-8"))
        if score_dir != args.output.resolve():
            for record in manifest["kernels"].values():
                shutil.copyfile(score_dir / record["file"], args.output / record["file"])
    elif manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "target": {"backend": "musa", "arch": 31, "warp_size": 32},
            "kernels": {},
        }

    for width in DEFAULT_WIDTHS:
        if width > args.max_width:
            continue
        for masked in (False, True):
            compiled = triton.compile(
                ASTSource(
                    indexer_radix_select,
                    signature={
                        "scores": "*fp32",
                        "candidates": "*i1",
                        "visible": "*i64",
                        "output": "*i32",
                        "width": "i32",
                        "topk": "i32",
                    },
                    constants={"PADDED": width, "HAS_CANDIDATES": masked},
                ),
                target=GPUTarget("musa", 31, 32),
                options={"num_warps": 8 if width <= 4096 else 16, "num_stages": 1},
            )
            key = f"select_{width}_{int(masked)}"
            manifest["kernels"][key] = export_triton_mubin(compiled, args.output, key)
            logger.info("Exported radix top-k width=%d candidates=%s", width, masked)

    manifest["topk_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest["topk_source_reference"] = "SGLang 7c97bb0 indexer_radix_topk.py, exact FP32 radix"
    manifest["status"] = "EXPORTED"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
