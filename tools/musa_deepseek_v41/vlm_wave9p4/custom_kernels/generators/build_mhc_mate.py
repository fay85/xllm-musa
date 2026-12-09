#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile MATE TF32 mHC prenorm GEMM libraries (`m32` / `m64`) on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_mhc_mate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
    if os.environ.get("MATE_MUSA_ARCH_LIST") != "3.1":
        raise ValueError("Set MATE_MUSA_ARCH_LIST=3.1 for the verified MP31 target")

    tmp_ws: str | None = None
    if not os.environ.get("MATE_WORKSPACE_BASE"):
        tmp_ws = tempfile.mkdtemp(prefix="mate_mhc_ws_")
        os.environ["MATE_WORKSPACE_BASE"] = tmp_ws

    try:
        import mate
        from mate.jit.gemm.deep_gemm.hyperconnection import (
            HcPrenormGemmJitConfig,
            gen_hyperconnection_spec,
        )

        args.output.mkdir(parents=True, exist_ok=True)
        libraries = {}
        for tile_m in (32, 64):
            config = HcPrenormGemmJitConfig(tile_m, 32, 32, 3, 2)
            spec = gen_hyperconnection_spec(config)
            spec.aot_path = None
            path = spec.build(verbose=True)
            target = args.output / f"libdeepseek_v41_mhc_m{tile_m}.so"
            shutil.copy2(path, target)
            libraries[str(tile_m)] = {
                "file": target.name,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                "bytes": target.stat().st_size,
                "config": config.__dict__,
                "symbol": "tf32_hc_prenorm_gemm",
            }
            logger.info("Compiled MATE mHC prenorm tile_m=%d: %s (%d bytes)", tile_m, target, target.stat().st_size)

        source = Path(mate.__file__).resolve().parent
        record = {
            "mate_source": str(source),
            "implementation_sha256": hashlib.sha256(
                (source / "jit/gemm/deep_gemm/hyperconnection.py").read_bytes()
            ).hexdigest(),
            "libraries": libraries,
        }
        (args.output / "mhc_mate_build.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        if tmp_ws is not None:
            shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
