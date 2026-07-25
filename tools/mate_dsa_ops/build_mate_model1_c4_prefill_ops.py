#!/usr/bin/env python3
"""Build the MP31 Mate MODEL1 C4 sparse-prefill AOT used by xLLM."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from build_mate_model1_dsa_ops import install_tilelang_copy_compat
from mate_source import configure_mate_source


HEAD_DIM = 512
COMPRESSED_TOPK = 512
SWA_TOPK = 128
TOPK = COMPRESSED_TOPK + SWA_TOPK
PERSISTENT_BLOCKS = 60
LEGACY_COMPILED_HEADS = 64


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
    parser.add_argument("--heads", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--persistent-blocks", type=int, default=PERSISTENT_BLOCKS)
    parser.add_argument("--non-persistent", action="store_true")
    args = parser.parse_args()
    if args.persistent_blocks <= 0:
        raise ValueError("--persistent-blocks must be positive")
    uri = f"dsa_model1_c4_prefill_h{args.heads}_topk{TOPK}"
    if args.non_persistent:
        uri += "_np"

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    mate_provenance = configure_mate_source(args.mate_root)
    install_tilelang_copy_compat()

    import tilelang
    import tvm_ffi
    from mate.sparse_mla.tilelang.sparse_mla_model1_fwd_pipelined import (
        sparse_attention_fwd_kernel_model1,
    )

    tilelang.disable_cache()
    compat_header = Path(__file__).with_name("musa51_tilelang_compat.h")
    existing_flags = list(sparse_attention_fwd_kernel_model1.compile_flags or [])
    include_flag = f"-include {compat_header}"
    if include_flag not in existing_flags:
        existing_flags.append(include_flag)
    sparse_attention_fwd_kernel_model1.compile_flags = existing_flags
    mate_signature = str(sparse_attention_fwd_kernel_model1.signature)
    if "topk" in mate_signature:
        # Current Mate exposes the main/extra candidate counts explicitly.
        # xLLM C4 metadata packs compressed and SWA candidates into one
        # TOPK-wide index tensor, so compile one 640-entry main source.
        compiled_heads = LEGACY_COMPILED_HEADS
        kernel = sparse_attention_fwd_kernel_model1(
            compiled_heads,
            HEAD_DIM,
            TOPK,
            extra_topk=0,
            kv_group=1,
            sm_scale=1.0 / math.sqrt(HEAD_DIM),
            is_causal=True,
            threads=640,
            has_attn_sink=True,
        )
        mate_api = "explicit_topk"
    else:
        # Compatibility with the older Mate API used to build the existing
        # h16 artifacts in this cache.
        compiled_heads = LEGACY_COMPILED_HEADS
        kernel = sparse_attention_fwd_kernel_model1(
            compiled_heads,
            HEAD_DIM,
            has_extra=False,
            kv_group=1,
            sm_scale=1.0 / math.sqrt(HEAD_DIM),
            is_causal=True,
            threads=640,
            has_attn_sink=True,
            is_persistence=not args.non_persistent,
            persistent_blocks=(
                args.persistent_blocks if not args.non_persistent else None
            ),
        )
        mate_api = "legacy_persistent"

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
        "mate_api": mate_api,
        "musa_target": str(kernel.target),
        "heads": args.heads,
        "compiled_heads": compiled_heads,
        "head_dim": HEAD_DIM,
        "topk": TOPK,
        "compressed_topk": COMPRESSED_TOPK,
        "swa_topk": SWA_TOPK,
        "compress_ratio": 4,
        "swa_window": SWA_TOPK,
        "persistent_blocks": 0 if args.non_persistent else args.persistent_blocks,
        "has_attn_sink": True,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(output_path)


if __name__ == "__main__":
    main()
