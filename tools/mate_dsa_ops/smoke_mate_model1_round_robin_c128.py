#!/usr/bin/env python3
"""Validate MODEL1 pack8 row-mask C128 prefill for round-robin CP.

This compares three paths for one rank's ``token % world_size == rank`` rows:

* the H8 pack8 row-mask AOT proposed for round-robin prefill;
* the current xLLM H64 local-prefill AOT (H8 queries padded to H64);
* a direct Torch reference using the same C128 plus 128-token SWA semantics.

The benchmark intentionally times only the already-materialized AOT inputs.
Framework metadata construction and collectives must be measured separately in
the end-to-end profile.
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import time
from pathlib import Path

import torch


HEAD_DIM = 512
LOCAL_HEADS = 8
PACK = 8
PACK_TOPK = 512
H64_HEADS = 64
SWA = 128
COMPILED_COMPRESSED_PREFIX = 512


def load_main(path: Path):
    import tvm_ffi

    if not path.is_file():
        raise FileNotFoundError(path)
    return tvm_ffi.load_module(str(path)).get_function("main")


def bench(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.musa.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    torch.musa.synchronize()
    return (time.perf_counter() - started) * 1000.0 / iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ops-root",
        type=Path,
        default=Path(
            os.environ.get(
                "FLASHINFER_OPS_PATH",
                "/root/.cache/mate/0.2.4/mp31/cached_ops",
            )
        ),
    )
    parser.add_argument("--seq-len", type=int, default=2500)
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--mode", choices=("pack8", "h64"), required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.seq_len <= 0 or args.world_size <= 0:
        raise ValueError("seq-len and world-size must be positive")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("rank must be in [0, world-size)")
    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("invalid benchmark counts")

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    import mate  # noqa: F401
    import tilelang  # noqa: F401
    import torch_musa  # noqa: F401
    import tvm_ffi  # noqa: F401

    # Match the proven import/load order used by the other Mate smoke tools.
    # Loading libtvm before the Python tvm_ffi registry is initialized causes
    # the same built-ins to be registered twice in this container image.
    ctypes.CDLL(
        "/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtvm.so",
        mode=ctypes.RTLD_GLOBAL,
    )
    pack_uri = "dsa_model1_prefill_h8_topk512_pack8_mask"
    h64_uri = "dsa_model1_local_prefill_h64_extra"
    # TileLang exports its global FFI registry into each AOT. Loading two such
    # modules in one Python process attempts to register the same built-ins
    # twice and aborts. Test one AOT per process with an identical random seed.
    run_pack = (
        load_main(args.ops_root / pack_uri / f"{pack_uri}.so")
        if args.mode == "pack8"
        else None
    )
    run_h64 = (
        load_main(args.ops_root / h64_uri / f"{h64_uri}.so")
        if args.mode == "h64"
        else None
    )

    device = torch.device("musa")
    torch.manual_seed(20260728)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    query_positions = torch.arange(
        args.rank,
        args.seq_len,
        args.world_size,
        dtype=torch.int64,
        device="cpu",
    )
    local_len = query_positions.numel()
    padded_local_len = math.ceil(local_len / PACK) * PACK
    packs = padded_local_len // PACK
    compressed_len = args.seq_len // 128

    q = (
        torch.randn(
            (local_len, LOCAL_HEADS, HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        / 10
    )
    kv = (
        torch.randn(
            (args.seq_len, 1, HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        / 10
    )
    compressed = (
        torch.randn(
            (compressed_len, 1, HEAD_DIM),
            dtype=torch.bfloat16,
            device=device,
        )
        / 10
    )
    sink = torch.linspace(
        -1.0, 1.0, LOCAL_HEADS, dtype=torch.float32, device=device
    )

    # pack8 path: candidates are a per-pack union. row_masks carries the exact
    # visibility bit for each of the eight non-contiguous query positions.
    q_pack_input = torch.zeros(
        (padded_local_len, LOCAL_HEADS, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    q_pack_input[:local_len].copy_(q)
    q_pack = q_pack_input.view(packs, H64_HEADS, HEAD_DIM).contiguous()
    combined = torch.zeros(
        (COMPILED_COMPRESSED_PREFIX + args.seq_len, 1, HEAD_DIM),
        dtype=torch.bfloat16,
        device=device,
    )
    combined[:compressed_len].copy_(compressed)
    combined[
        COMPILED_COMPRESSED_PREFIX : COMPILED_COMPRESSED_PREFIX + args.seq_len
    ].copy_(kv)
    pack_indices = torch.full(
        (packs, 1, PACK_TOPK), -1, dtype=torch.int32, device=device
    )
    pack_lengths = torch.zeros((packs,), dtype=torch.int32, device=device)
    row_masks = torch.zeros_like(pack_indices)
    query_positions_list = query_positions.tolist()
    for pack in range(packs):
        candidates: dict[int, int] = {}
        for row in range(PACK):
            local_row = pack * PACK + row
            if local_row >= local_len:
                continue
            query_pos = query_positions_list[local_row]
            valid_compressed = min((query_pos + 1) // 128, compressed_len)
            for key_index in range(valid_compressed):
                candidates[key_index] = candidates.get(key_index, 0) | (1 << row)
            for key_pos in range(max(query_pos - SWA + 1, 0), query_pos + 1):
                key_index = COMPILED_COMPRESSED_PREFIX + key_pos
                candidates[key_index] = candidates.get(key_index, 0) | (1 << row)
        if len(candidates) > PACK_TOPK:
            raise RuntimeError(
                f"pack {pack} candidate union {len(candidates)} exceeds {PACK_TOPK}"
            )
        ordered = sorted(candidates.items())
        pack_lengths[pack] = len(ordered)
        if ordered:
            pack_indices[pack, 0, : len(ordered)] = torch.tensor(
                [item[0] for item in ordered], dtype=torch.int32, device=device
            )
            row_masks[pack, 0, : len(ordered)] = torch.tensor(
                [item[1] for item in ordered], dtype=torch.int32, device=device
            )
    sink_pack = sink.repeat(PACK)
    pack_output = torch.empty_like(q_pack)
    pack_max = torch.empty((packs, H64_HEADS), dtype=torch.float32, device=device)
    pack_lse = torch.empty_like(pack_max)

    def call_pack() -> None:
        assert run_pack is not None
        run_pack(
            q_pack,
            combined,
            pack_indices,
            pack_lengths,
            row_masks,
            sink_pack,
            pack_output,
            pack_max,
            pack_lse,
        )

    # Current xLLM local path: pad every local query from H8 to H64, then use
    # distinct C128/SWA descriptors for every row.
    q_h64 = torch.zeros(
        (local_len, H64_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    q_h64[:, :LOCAL_HEADS].copy_(q)
    h64_main_indices = torch.full(
        (local_len, 1, PACK_TOPK), -1, dtype=torch.int32, device=device
    )
    h64_main_lengths = torch.zeros(
        (local_len,), dtype=torch.int32, device=device
    )
    h64_extra_indices = torch.full(
        (local_len, 1, SWA), -1, dtype=torch.int32, device=device
    )
    h64_extra_lengths = torch.zeros(
        (local_len,), dtype=torch.int32, device=device
    )
    for row, query_pos in enumerate(query_positions_list):
        valid_compressed = min((query_pos + 1) // 128, compressed_len)
        h64_main_lengths[row] = valid_compressed
        if valid_compressed:
            h64_main_indices[row, 0, :valid_compressed] = torch.arange(
                valid_compressed, dtype=torch.int32, device=device
            )
        swa_start = max(query_pos - SWA + 1, 0)
        swa_len = query_pos - swa_start + 1
        h64_extra_lengths[row] = swa_len
        h64_extra_indices[row, 0, :swa_len] = torch.arange(
            swa_start, query_pos + 1, dtype=torch.int32, device=device
        )
    sink_h64 = torch.full(
        (H64_HEADS,), -float("inf"), dtype=torch.float32, device=device
    )
    sink_h64[:LOCAL_HEADS].copy_(sink)
    h64_output = torch.empty_like(q_h64)
    h64_max = torch.empty((local_len, H64_HEADS), dtype=torch.float32, device=device)
    h64_lse = torch.empty_like(h64_max)

    def call_h64() -> None:
        assert run_h64 is not None
        run_h64(
            q_h64,
            compressed,
            h64_main_indices,
            h64_main_lengths,
            kv,
            h64_extra_indices,
            h64_extra_lengths,
            sink_h64,
            h64_output,
            h64_max,
            h64_lse,
        )

    if args.mode == "pack8":
        call_pack()
    else:
        call_h64()
    torch.musa.synchronize()

    reference = torch.empty_like(q, dtype=torch.float32)
    for row, query_pos in enumerate(query_positions_list):
        valid_compressed = min((query_pos + 1) // 128, compressed_len)
        keys = torch.cat(
            (
                compressed[:valid_compressed, 0],
                kv[max(query_pos - SWA + 1, 0) : query_pos + 1, 0],
            ),
            dim=0,
        ).float()
        logits = torch.matmul(q[row].float(), keys.transpose(0, 1)) * scale
        lse = torch.logsumexp(logits, dim=-1)
        value = torch.matmul(torch.softmax(logits, dim=-1), keys)
        reference[row] = value * torch.sigmoid(lse - sink).unsqueeze(-1)

    result = (
        pack_output.view(padded_local_len, LOCAL_HEADS, HEAD_DIM)[:local_len]
        if args.mode == "pack8"
        else h64_output[:, :LOCAL_HEADS]
    )
    max_abs = (result.float() - reference).abs().max().item()
    if not torch.allclose(
        result, reference.to(torch.bfloat16), atol=2e-2, rtol=2e-2
    ):
        raise RuntimeError(
            f"{args.mode} round-robin mismatch: max_abs={max_abs}"
        )
    print(
        "MATE_MODEL1_ROUND_ROBIN_C128_PASS "
        f"mode={args.mode} seq={args.seq_len} world={args.world_size} rank={args.rank} "
        f"local={local_len} padded={padded_local_len} packs={packs} "
        f"max_abs={max_abs:.6f}"
    )

    elapsed_ms = bench(
        call_pack if args.mode == "pack8" else call_h64,
        args.warmup,
        args.iterations,
    )
    print(
        "MATE_MODEL1_ROUND_ROBIN_C128_BENCH "
        f"mode={args.mode} iterations={args.iterations} elapsed_ms={elapsed_ms:.6f}"
    )


if __name__ == "__main__":
    main()
