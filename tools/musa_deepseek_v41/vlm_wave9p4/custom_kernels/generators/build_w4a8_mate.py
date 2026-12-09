#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile MATE S4/FP8 masked MoE GEMM fallback libraries (`static` / `group128`) on CPU."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_w4a8_mate")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--activation",
        choices=("all", "group128", "static"),
        default="all",
        help="Activation quantization recipe(s) to compile (default: all)",
    )
    parser.add_argument(
        "--patched-include",
        type=Path,
        default=None,
        help="Optional include directory overriding mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp",
    )
    args = parser.parse_args()

    os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
    if os.environ.get("MATE_MUSA_ARCH_LIST") != "3.1":
        raise ValueError("Explicit MATE_MUSA_ARCH_LIST=3.1 is required")

    tmp_ws: str | None = None
    if not os.environ.get("MATE_WORKSPACE_BASE"):
        tmp_ws = tempfile.mkdtemp(prefix="mate_w4a8_ws_")
        os.environ["MATE_WORKSPACE_BASE"] = tmp_ws

    try:
        import torch
        import mate
        from mate.jit.gemm.masked_moe_gemm_mixed_dtype import (
            gen_masked_moe_gemm_mixed_dtype_spec,
            masked_moe_gemm_mixed_dtype_dispatch_name,
        )

        source_root = Path(mate.__file__).resolve().parent
        include = (
            args.patched_include.resolve()
            if args.patched_include is not None
            else (source_root / "data/include")
        )
        header = include / "mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp"
        if not header.is_file():
            raise FileNotFoundError(f"Missing W4A8 header: {header}")
        digest = _sha256(header)

        delivery_flags = [
            "-Od3",
            "-O2",
            "-DNDEBUG",
            "-fno-strict-aliasing",
            "-fno-signed-zeros",
            "-mllvm",
            "-mtgpu-load-cluster-mutation=1",
            "-mllvm",
            "--num-dwords-of-load-in-mutation=64",
        ]
        flags_digest = hashlib.sha256(json.dumps(delivery_flags).encode()).hexdigest()[:12]
        output = args.output.resolve()
        output.mkdir(parents=True, exist_ok=True)

        activations = ["group128", "static"] if args.activation == "all" else [args.activation]
        built_records = {}
        for act in activations:
            recipe = (1, 128) if act == "group128" else (1, -1)
            spec = gen_masked_moe_gemm_mixed_dtype_spec(torch.bfloat16, recipe, "K")
            spec.name += "_sglang_" + digest[:16] + "_flags_" + flags_digest
            spec.extra_cuda_cflags = delivery_flags
            spec.extra_cflags = ["-O2", "-fno-strict-aliasing"]
            spec.extra_include_dirs = [include, *(spec.extra_include_dirs or [])]
            spec.aot_path = None
            library = spec.build(verbose=True)
            target = output / f"libdeepseek_v41_w4a8_{act}.so"
            shutil.copy2(library, target)
            built_records[act] = {
                "file": target.name,
                "sha256": _sha256(target),
                "bytes": target.stat().st_size,
                "symbol": masked_moe_gemm_mixed_dtype_dispatch_name(
                    torch.bfloat16, recipe, "K"
                ),
                "activation_recipe": list(recipe),
            }
            logger.info("Compiled W4A8 %s: %s (%d bytes)", act, target, target.stat().st_size)

        pkg_versions = {}
        for name in ("torch", "torch_musa", "mate", "apache-tvm-ffi"):
            try:
                pkg_versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass

        record = {
            "mate_source": str(source_root),
            "header_sha256": digest,
            "delivery_compiler_flags": delivery_flags,
            "package_versions": pkg_versions,
            "libraries": built_records,
        }
        (output / "w4a8_mate_build.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        if tmp_ws is not None:
            shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
