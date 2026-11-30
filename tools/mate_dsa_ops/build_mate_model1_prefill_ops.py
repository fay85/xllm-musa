#!/usr/bin/env python3
"""Build the fixed MP31 Mate MODEL1 sparse-prefill AOT used by xLLM.

The generated entry point keeps the TileLang ABI used by the xLLM bridge:
q, kv, indices, topk_length, row_masks, attn_sink, output, max_logits, lse.
The sequence dimension is dynamic; heads, token packing and topk are compiled
into the module.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from build_mate_model1_dsa_ops import install_tilelang_copy_compat
from mate_source import configure_mate_source


HEAD_DIM = 512
TOPK = 512
PAGE_SIZE = 128
DEFAULT_COMPRESSED_KV_LEN = 512


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_root = repo_root / "local" / "mate_cached_ops"
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("FLASHINFER_OPS_PATH", default_root)),
    )
    parser.add_argument(
        "--mate-root",
        type=Path,
        default=Path(
            os.environ.get(
                "MATE_ROOT",
                "/data/nfs_shared/jiaming.wang/test/workspace_ds/mate",
            )
        ),
    )
    parser.add_argument("--heads", type=int, choices=(8, 16, 32), default=8)
    parser.add_argument("--topk", type=int, default=TOPK)
    parser.add_argument(
        "--compressed-kv-len",
        type=int,
        default=DEFAULT_COMPRESSED_KV_LEN,
        help="Compile-time C128 prefix length. 512 keeps the legacy fallback URI.",
    )
    parser.add_argument("--row-mask", action="store_true")
    args = parser.parse_args()
    heads = args.heads
    token_pack = 64 // heads
    if heads * token_pack != 64:
        raise ValueError(f"unsupported heads={heads}")
    if args.topk % 64 != 0:
        raise ValueError("--topk must be a multiple of 64")
    if args.compressed_kv_len <= 0:
        raise ValueError("--compressed-kv-len must be positive")
    uri = f"dsa_model1_prefill_h{heads}_topk{args.topk}_pack{token_pack}"
    if args.compressed_kv_len != DEFAULT_COMPRESSED_KV_LEN:
        uri += f"_c{args.compressed_kv_len}"
    if args.row_mask:
        uri += "_mask"

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    mate_provenance = configure_mate_source(args.mate_root)
    install_tilelang_copy_compat()

    import tilelang
    import tvm_ffi
    from mate.sparse_mla.tilelang.sparse_mla_model1_fwd_pack import (
        sparse_attention_fwd_kernel_model1_pack,
    )

    tilelang.disable_cache()
    compat_header = Path(__file__).with_name("musa51_tilelang_compat.h")
    existing_flags = list(sparse_attention_fwd_kernel_model1_pack.compile_flags or [])
    include_flag = f"-include {compat_header}"
    if include_flag not in existing_flags:
        existing_flags.append(include_flag)
    sparse_attention_fwd_kernel_model1_pack.compile_flags = existing_flags
    kernel = sparse_attention_fwd_kernel_model1_pack(
        heads * token_pack,
        HEAD_DIM,
        args.topk,
        token_pack,
        kv_group=1,
        sm_scale=1.0 / math.sqrt(HEAD_DIM),
        is_causal=True,
        threads=640,
        has_attn_sink=True,
        has_topk_length=True,
        has_row_mask=args.row_mask,
        causal_window=128,
        compressed_kv_len=args.compressed_kv_len,
        compress_ratio=128,
    )

    tvm_ffi_root = Path(tvm_ffi.__file__).resolve()
    dlpack_candidates = [
        tvm_ffi_root.parents[2] / "3rdparty/dlpack/include",
        tvm_ffi_root.parent / "3rdparty/dlpack/include",
    ]
    dlpack_include = next(
        (path for path in dlpack_candidates if (path / "dlpack/dlpack.h").is_file()),
        None,
    )
    if dlpack_include is None:
        raise FileNotFoundError(
            "DLPack header; checked " + ", ".join(str(path) for path in dlpack_candidates)
        )
    previous_include = os.environ.get("CPLUS_INCLUDE_PATH")
    os.environ["CPLUS_INCLUDE_PATH"] = ":".join(
        item for item in [str(dlpack_include), previous_include] if item
    )

    output_dir = args.output_root / uri
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{uri}.so"
    kernel.export_library(str(output_path))
    manifest = {
        "uri": uri,
        **mate_provenance,
        "tilelang_version": getattr(tilelang, "__version__", "unknown"),
        "musa_target": str(kernel.target),
        "heads": heads,
        "token_pack": token_pack,
        "head_dim": HEAD_DIM,
        "topk": args.topk,
        "page_size": PAGE_SIZE,
        "causal_window": 128,
        "compress_ratio": 128,
        "compiled_compressed_kv_len": args.compressed_kv_len,
        "has_attn_sink": True,
        "has_row_mask": args.row_mask,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(output_path)


if __name__ == "__main__":
    main()
