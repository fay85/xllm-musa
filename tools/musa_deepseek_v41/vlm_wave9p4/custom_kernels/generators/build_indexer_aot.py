#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export BF16-rounded indexer scorer Triton AOT MUBINs (`indexer_score` & `indexer_score_batched_q6`).

Ported from SGLang 7c97bb0 `indexer_full_scorer.py`. Dot, weighted product and
head reduction each keep reference BF16 rounding; output is FP32 for masking
and top-k. `indexer_score_batched_q6` matches the 14-argument multi-request
batched ABI in `xllm/core/kernels/musa/deepseek_v41/deepseek_v41_indexer_score.cpp`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dense_block32_aot import export_triton_mubin

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
import triton.language as tl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_indexer_aot")


@triton.jit
def indexer_score(
    query: tl.tensor,
    keys: tl.tensor,
    weights: tl.tensor,
    output: tl.tensor,
    visible_lengths: tl.tensor,
    number_keys: tl.tensor,
    number_queries: tl.tensor,
    committed: tl.tensor,
):
    query_heads = tl.program_id(0) * 64 + tl.arange(0, 64)
    key_columns = tl.program_id(1) * 128 + tl.arange(0, 128)
    inner = tl.arange(0, 128)
    valid_query_heads = query_heads < number_queries * 32
    valid_keys = (key_columns < number_keys) & (key_columns < committed)
    query_tile = tl.load(
        query + query_heads[:, None] * 128 + inner[None, :],
        valid_query_heads[:, None],
        0.0,
    )
    key_tile = tl.load(
        keys + key_columns[None, :] * 128 + inner[:, None],
        valid_keys[None, :],
        0.0,
    )
    scores = tl.dot(query_tile, key_tile).to(tl.bfloat16).to(tl.float32)
    head_weights = tl.load(weights + query_heads, valid_query_heads, 0.0).to(tl.float32)
    weighted = (
        (tl.maximum(scores, 0.0) * head_weights[:, None]).to(tl.bfloat16).to(tl.float32)
    )
    reduced = (
        tl.sum(tl.reshape(weighted, (2, 32, 128)), axis=1)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    rows = tl.program_id(0) * 2 + tl.arange(0, 2)
    valid_rows = rows < number_queries
    visible = tl.load(visible_lengths + rows, valid_rows, 0)
    reduced = tl.where(key_columns[None, :] < visible[:, None], reduced, float("-inf"))
    tl.store(
        output + rows[:, None] * number_keys + key_columns[None, :],
        reduced,
        valid_rows[:, None] & (key_columns[None, :] < number_keys),
    )


@triton.jit
def indexer_score_batched_q6(
    query: tl.tensor,
    weights: tl.tensor,
    output: tl.tensor,
    visible_lengths: tl.tensor,
    key_addr0: tl.tensor,
    key_addr1: tl.tensor,
    key_addr2: tl.tensor,
    key_addr3: tl.tensor,
    key_addr4: tl.tensor,
    key_addr5: tl.tensor,
    key_addr6: tl.tensor,
    key_addr7: tl.tensor,
    per_req_q: tl.tensor,
    committed: tl.tensor,
):
    key_block = tl.program_id(0)
    req = tl.program_id(1)
    key_columns = key_block * 128 + tl.arange(0, 128)
    inner = tl.arange(0, 128)
    valid_keys = key_columns < committed

    # Select per-request keys pointer (ABI passes up to 8 device pointers as i64).
    k_addr = tl.where(req == 0, key_addr0, key_addr1)
    k_addr = tl.where(req == 2, key_addr2, k_addr)
    k_addr = tl.where(req == 3, key_addr3, k_addr)
    k_addr = tl.where(req == 4, key_addr4, k_addr)
    k_addr = tl.where(req == 5, key_addr5, k_addr)
    k_addr = tl.where(req == 6, key_addr6, k_addr)
    k_addr = tl.where(req == 7, key_addr7, k_addr)
    keys_ptr = k_addr.to(tl.pointer_type(tl.bfloat16))

    key_tile = tl.load(
        keys_ptr + key_columns[None, :] * 128 + inner[:, None],
        valid_keys[None, :],
        0.0,
    )
    req_row_base = req * per_req_q
    req_head_end = (req_row_base + per_req_q) * 32

    for q_pair in range(0, 8):
        row_start = q_pair * 2
        if row_start < per_req_q:
            rows = req_row_base + row_start + tl.arange(0, 2)
            valid_rows = (row_start + tl.arange(0, 2)) < per_req_q
            query_heads = (req_row_base + row_start) * 32 + tl.arange(0, 64)
            valid_query_heads = query_heads < req_head_end
            query_tile = tl.load(
                query + query_heads[:, None] * 128 + inner[None, :],
                valid_query_heads[:, None],
                0.0,
            )
            scores = tl.dot(query_tile, key_tile).to(tl.bfloat16).to(tl.float32)
            head_weights = tl.load(
                weights + query_heads, valid_query_heads, 0.0
            ).to(tl.float32)
            weighted = (
                (tl.maximum(scores, 0.0) * head_weights[:, None])
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            reduced = (
                tl.sum(tl.reshape(weighted, (2, 32, 128)), axis=1)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            visible = tl.load(visible_lengths + rows, valid_rows, 0)
            reduced = tl.where(
                key_columns[None, :] < visible[:, None], reduced, float("-inf")
            )
            tl.store(
                output + rows[:, None] * committed + key_columns[None, :],
                reduced,
                valid_rows[:, None] & valid_keys[None, :],
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--skip-batched-q6",
        action="store_true",
        help="Export only indexer_score.mubin (omit indexer_score_batched_q6.mubin)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = GPUTarget("musa", 31, 32)

    signature = {name: "*bf16" for name in ("query", "keys", "weights")}
    signature.update(
        output="*fp32",
        visible_lengths="*i32",
        number_keys="i32",
        number_queries="i32",
        committed="i32",
    )
    compiled = triton.compile(
        ASTSource(indexer_score, signature=signature),
        target=target,
        options={"num_warps": 8, "num_stages": 1},
    )
    kernels = {
        "indexer_score": export_triton_mubin(compiled, args.output, "indexer_score")
    }
    logger.info("Exported indexer_score.mubin (%d bytes)", kernels["indexer_score"]["bytes"])

    if not args.skip_batched_q6:
        batched_sig = {
            "query": "*bf16",
            "weights": "*bf16",
            "output": "*fp32",
            "visible_lengths": "*i32",
            "key_addr0": "i64",
            "key_addr1": "i64",
            "key_addr2": "i64",
            "key_addr3": "i64",
            "key_addr4": "i64",
            "key_addr5": "i64",
            "key_addr6": "i64",
            "key_addr7": "i64",
            "per_req_q": "i32",
            "committed": "i32",
        }
        compiled_b = triton.compile(
            ASTSource(indexer_score_batched_q6, signature=batched_sig),
            target=target,
            options={"num_warps": 8, "num_stages": 1},
        )
        kernels["indexer_score_batched_q6"] = export_triton_mubin(
            compiled_b, args.output, "indexer_score_batched_q6"
        )
        logger.info(
            "Exported indexer_score_batched_q6.mubin (%d bytes)",
            kernels["indexer_score_batched_q6"]["bytes"],
        )

    record = {
        "target": {"backend": "musa", "arch": 31, "warp_size": 32},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_reference": "SGLang 7c97bb0 indexer_full_scorer.py",
        "kernels": kernels,
        "status": "EXPORTED",
    }
    (args.output / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
