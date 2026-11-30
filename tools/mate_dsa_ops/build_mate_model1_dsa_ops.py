#!/usr/bin/env python3
"""Build the fixed MP31 Mate MODEL1 sparse-MLA decode AOT used by xLLM."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
from pathlib import Path

from mate_source import configure_mate_source


HEAD_DIM = 512
TOPK = 512
EXTRA_TOPK = 128
PAGE_SIZE = 128
BYTES_PER_TOKEN = 584
PAYLOAD_BYTES = 576
MAX_NUM_SPLITS = 64


def install_tilelang_copy_compat() -> None:
    import tilelang.language as T

    if "barrier" in inspect.signature(T.copy).parameters:
        return
    original_copy = T.copy

    def copy_compat(src, dst, *args, barrier=None, **kwargs):
        if barrier is not None:
            if kwargs.get("src_robust_desc") is not None:
                return original_copy(src, dst, *args, **kwargs)
            return T.tma_copy(src, dst, barrier=barrier, **kwargs)
        return original_copy(src, dst, *args, **kwargs)

    T.copy = copy_compat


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
    # The scheduled MODEL1 kernel supports a replicated full-head decode
    # shape as well as the TP-sharded h8/h16 shapes.  Keep h64 explicit so it
    # is only built/deployed when the caller has validated the larger AOT.
    parser.add_argument("--heads", type=int, choices=(8, 16, 64), default=16)
    parser.add_argument(
        "--max-num-splits",
        type=int,
        default=MAX_NUM_SPLITS,
        help="Static upper bound for decode split metadata (smaller is faster for T=1).",
    )
    parser.add_argument(
        "--uri",
        type=str,
        default="",
        help="Optional output URI; defaults to the standard xLLM URI.",
    )
    args = parser.parse_args()
    heads = args.heads
    uri = args.uri or f"dsa_model1_h{heads}_topk512_extra128_bs128"
    if args.max_num_splits <= 0:
        raise ValueError("--max-num-splits must be positive")

    os.environ.setdefault("MUSA_HOME", "/usr/local/musa")
    os.environ.setdefault("TILELANG_TARGET", "musa")
    mate_provenance = configure_mate_source(args.mate_root)
    install_tilelang_copy_compat()

    import tilelang
    import tvm
    import tvm_ffi
    from mate.sparse_mla.tilelang.sparse_mla_model1_decode_fwd_scheduled import (
        sparse_attention_decode_fwd_scheduled_kernel_model1,
    )

    page_stride = (
        (PAGE_SIZE * BYTES_PER_TOKEN + PAYLOAD_BYTES - 1) // PAYLOAD_BYTES
    ) * PAYLOAD_BYTES
    tilelang.disable_cache()
    compat_header = Path(__file__).with_name("musa51_tilelang_compat.h")
    # The Mate function is itself a TileLang JITImpl.  Its decorator owns the
    # compiler flags, so an outer TVM PassContext does not reach the MUSA
    # device compile command.  Append the compatibility header directly to
    # the JIT object for the MUSA 5.1 image used by xLLM.
    existing_flags = list(sparse_attention_decode_fwd_scheduled_kernel_model1.compile_flags or [])
    include_flag = f"-include {compat_header}"
    if include_flag not in existing_flags:
        existing_flags.append(include_flag)
    sparse_attention_decode_fwd_scheduled_kernel_model1.compile_flags = existing_flags
    kernel = sparse_attention_decode_fwd_scheduled_kernel_model1(
        heads,
        HEAD_DIM,
        has_extra=True,
        kv_group=1,
        sm_scale=1.0 / math.sqrt(HEAD_DIM),
        block_m=16 if heads == 8 else 64,
        threads=640,
        max_nums_splits=args.max_num_splits,
        has_attn_sink=True,
        page_block_size=PAGE_SIZE,
        extra_page_block_size=PAGE_SIZE,
        page_stride_bytes=page_stride,
        extra_page_stride_bytes=page_stride,
    )

    # TileLang's TVM-FFI host stub includes <dlpack/dlpack.h>, while the
    # image exposes that header through the Python tvm_ffi package rather
    # than TVM's own include tree.  Export uses a fresh host compiler command,
    # so make the include path visible through the standard GCC environment.
    tvm_ffi_root = Path(tvm_ffi.__file__).resolve()
    dlpack_candidates = [
        tvm_ffi_root.parents[2] / "3rdparty/dlpack/include",
        tvm_ffi_root.parent / "3rdparty/dlpack/include",
        Path(os.environ["TVM_FFI_DLPACK_INCLUDE"])
        if os.environ.get("TVM_FFI_DLPACK_INCLUDE")
        else Path("/usr/local/lib/python3.10/dist-packages/tvm_ffi/include"),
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
        "head_dim": HEAD_DIM,
        "topk": TOPK,
        "extra_topk": EXTRA_TOPK,
        "page_size": PAGE_SIZE,
        "page_stride_bytes": page_stride,
        "softmax_scale": 1.0 / math.sqrt(HEAD_DIM),
        "max_num_splits": args.max_num_splits,
        "has_attn_sink": True,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(output_path)


if __name__ == "__main__":
    main()
