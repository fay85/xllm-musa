#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build DeepSeek-V4.1 H8 / H64 D512 CSA2 sparse attention .so kernels on CPU.

Uses the committed patched TileLang kernel source
(`src/sparse_mla_028/sparse_mla_model1_safe.py`) by default, or optionally
applies the 2-site out-of-bounds zero-fill patch to an external MATE donor tree
(`--donor-root`). Produces standalone TVM-FFI native libraries:
  - sparse_h8_028/libdeepseek_v41_sparse_h8_bf16.so
  - sparse_h64_028/libdeepseek_v41_sparse_h64_bf16.so
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys

sys.dont_write_bytecode = True

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_sparse_mate")

DEFAULT_SAFE_SOURCE = (
    Path(__file__).resolve().parents[1]
    / "src/sparse_mla_028/sparse_mla_model1_safe.py"
)


def _prepare_source(args: argparse.Namespace, work_dir: Path) -> tuple[Path, dict[str, str]]:
    source_hashes: dict[str, str] = {}
    if args.donor_root is not None:
        donor_root = args.donor_root.resolve()
        sys.path.insert(0, str(donor_root))
        donor_source = (
            donor_root / "mate/sparse_mla/tilelang/sparse_mla_model1_fwd_pipelined.py"
        )
        patched_source, count = re.subn(
            r"kperm_mask_local\[r\], kperm_indices_local\[r\], 0",
            "kperm_mask_local[r], kperm_indices_local[r], seq_len_kv",
            donor_source.read_text(encoding="utf-8"),
        )
        if count != 2:
            raise ValueError(f"Expected 2 robust-load patch sites, found {count}")
        patched_path = work_dir / "sparse_mla_model1_safe.py"
        patched_path.write_text(patched_source, encoding="utf-8")
        for rel in (
            "mate/sparse_mla/tilelang/sparse_mla_model1_fwd_pipelined.py",
            "mate/sparse_mla/tilelang/sparse_mla_prefill_common.py",
            "tilelang/jit/adapter/tvm_ffi.py",
        ):
            p = donor_root / rel
            if p.is_file():
                source_hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        return patched_path, source_hashes

    src = args.source.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Safe sparse MLA source not found: {src}")
    copied = work_dir / "sparse_mla_model1_safe.py"
    shutil.copyfile(src, copied)
    source_hashes[src.name] = hashlib.sha256(src.read_bytes()).hexdigest()
    return copied, source_hashes


def build_one(
    heads: int,
    out_dir: Path,
    args: argparse.Namespace,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TILELANG_CACHE_DIR"] = str(out_dir / ".tilelang_cache")
    patched_path, source_hashes = _prepare_source(args, out_dir)

    module_name = f"mate.sparse_mla.tilelang.xllm_v41_safe_sparse_h{heads}"
    spec = importlib.util.spec_from_file_location(module_name, patched_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sparse kernel module from {patched_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    factory = module.sparse_attention_fwd_kernel_model1

    factory.target = {"kind": "musa", "arch": "mp_31"}
    factory.execution_backend = "tvm_ffi"
    parameters = {
        "num_heads": heads,
        "dim": 512,
        "has_attn_sink": True,
        "has_topk_length": False,
        "is_persistence": False,
    }
    compiled = factory(**parameters)
    source_so = Path(compiled._tilelang_cache_path) / "executable.so"
    if not source_so.is_file():
        raise FileNotFoundError(f"No standalone native executable at {source_so}")
    library = out_dir / f"libdeepseek_v41_sparse_h{heads}_bf16.so"
    shutil.copyfile(source_so, library)

    record = {
        "library": library.name,
        "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "bytes": library.stat().st_size,
        "target": factory.target,
        "parameters": parameters,
        "invalid_index_fix": "bounded robust load zero-fills seq_len_kv instead of reading row0",
        "patched_source_sha256": hashlib.sha256(patched_path.read_bytes()).hexdigest(),
        "source_sha256": source_hashes,
        "compiler_flags": [str(value) for value in factory.compile_flags],
        "entry": "main(q,kv,indices,out,max_logits,lse,sink,sm_scale_log2,persistent_blocks)",
    }
    (out_dir / "manifest.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    (out_dir / "device_source.mu").write_text(compiled.get_kernel_source(), encoding="utf-8")
    if not args.keep_cache:
        shutil.rmtree(out_dir / ".tilelang_cache", ignore_errors=True)
    logger.info("Exported sparse attention h=%d: %s (%d bytes)", heads, library, library.stat().st_size)
    return library


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory (creates sparse_h{8,64}_028/ when --heads all, or flat if --flat)",
    )
    parser.add_argument(
        "--heads",
        choices=("8", "64", "all"),
        default="all",
        help="Head count(s) to compile (default: all)",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SAFE_SOURCE,
        help="Path to patched sparse_mla_model1_safe.py (default: in-repo src/sparse_mla_028/)",
    )
    parser.add_argument(
        "--donor-root",
        type=Path,
        default=None,
        help="Optional MATE donor root to patch upstream sparse_mla_model1_fwd_pipelined.py",
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Write directly into --output instead of sparse_h{heads}_028/ subdirectory",
    )
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep temporary .tilelang_cache directory",
    )
    args = parser.parse_args()

    head_list = [8, 64] if args.heads == "all" else [int(args.heads)]
    for h in head_list:
        sub = args.output if (args.flat and len(head_list) == 1) else (args.output / f"sparse_h{h}_028")
        build_one(h, sub, args)


if __name__ == "__main__":
    main()
