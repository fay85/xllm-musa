#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build MATE FP4FP8 (E2M1 x E4M3) grouped GEMM launchers on CPU and stage vendor .mubin files.

Generates all 4 DeepSeek-V4.1 native MXFP4 packs:
  - ragged-m256-hint0 / ragged-m256-hint1  (MATE gm3 ragged prefill, alignment_m=256)
  - masked-m256-hint0 / masked-m256-hint1  (MATE gm4 masked decode/compact, alignment_m=256)

Works on CPU (no GPU required) inside both MUSA 4.3.10 (Py3.12) and MUSA 5.3.0 (Py3.10)
runtime containers that ship `mate` + `mate_mubin` (or `/opt/xllm/ops/mate_mubin`).
"""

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
logger = logging.getLogger("build_fp4_mubin_provider")

GEMM_ARTIFACT_ID = "fbd1a6df72047350033cb4c524dd8145b8f18698"

PACK_SPECS = (
    ("ragged-m256-hint0", "get_w4a8_ragged_asm_id", False),
    ("ragged-m256-hint1", "get_w4a8_ragged_asm_id", True),
    ("masked-m256-hint0", "get_w4a8_masked_asm_id", False),
    ("masked-m256-hint1", "get_w4a8_masked_asm_id", True),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_kernel_map(explicit_dir: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit_dir is not None:
        p = explicit_dir.resolve()
        if p.is_file() and p.name == "kernel_map.json":
            return p
        candidates.append(p / "gemm" / GEMM_ARTIFACT_ID / "kernel_map.json")
        candidates.append(p / GEMM_ARTIFACT_ID / "kernel_map.json")
        candidates.append(p / "kernel_map.json")
    env_dir = os.environ.get("MATE_MUBIN_DIR", "")
    if env_dir:
        candidates.append(Path(env_dir) / "gemm" / GEMM_ARTIFACT_ID / "kernel_map.json")
    try:
        import mate_mubin

        pkg_root = Path(mate_mubin.__file__).resolve().parent
        candidates.append(pkg_root / "gemm" / GEMM_ARTIFACT_ID / "kernel_map.json")
        candidates.extend(sorted(pkg_root.rglob("gemm/*/kernel_map.json")))
    except ImportError:
        pass
    candidates.append(
        Path("/opt/xllm/ops/mate_mubin/gemm") / GEMM_ARTIFACT_ID / "kernel_map.json"
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not locate MATE gemm kernel_map.json; searched {candidates}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory (e.g. .../fp4_mubin_provider)",
    )
    parser.add_argument(
        "--mate-mubin-dir",
        type=Path,
        default=None,
        help="Optional mate_mubin root or gemm/kernel_map.json path",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose compiler logs during launcher compilation",
    )
    args = parser.parse_args()

    os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

    tmp_ws: str | None = None
    if not os.environ.get("MATE_WORKSPACE_BASE"):
        tmp_ws = tempfile.mkdtemp(prefix="mate_fp4_mubin_ws_")
        os.environ["MATE_WORKSPACE_BASE"] = tmp_ws

    try:
        import torch
        from mate.jit.mubin.gemm.dispatch import get_moe_gemm_mubin_dispatcher
        from mate.jit.mubin.gemm.types import MxScaleMode, TensorQuantMode
        from mate.jit.mubin.launcher import (
            gen_mubin_launcher_spec,
            render_gemm_mubin_launcher,
        )

        km_path = _find_kernel_map(args.mate_mubin_dir)
        logger.info("Using MATE gemm kernel_map: %s", km_path)
        disp = get_moe_gemm_mubin_dispatcher(km_path)

        out_root = args.output.resolve()
        provider_out = out_root / "provider"
        provider_out.mkdir(parents=True, exist_ok=True)

        packs: dict[str, dict[str, str]] = {}
        for pack_name, fn_name, hint in PACK_SPECS:
            asm_id = getattr(disp, fn_name)(
                type_a=torch.float8_e4m3fn,
                type_d=torch.bfloat16,
                type_scale_b=torch.uint8,
                tme_cache_hint_b=hint,
                mx_scale=MxScaleMode.FP4_E8M0,
                quant_tile=32,
                alignment_m=256,
                quant_mode_a=TensorQuantMode.CHANNEL,
                quant_mode_b=TensorQuantMode.GROUP,
            )
            entry = disp.resolve_kernel_entry(asm_id)
            src_obj = km_path.parent / "mubin" / entry.file_name
            if not src_obj.is_file():
                raise FileNotFoundError(f"Missing vendor FP4 mubin: {src_obj}")

            source = render_gemm_mubin_launcher(asm_id, entry.kernel_name)
            spec = gen_mubin_launcher_spec("gemm", entry.kernel_name, source)
            spec.aot_path = None
            spec.build(verbose=args.verbose)
            built_so = Path(spec.get_library_path())

            pdir = provider_out / pack_name
            pdir.mkdir(parents=True, exist_ok=True)
            dst_mubin = pdir / "kernel.mubin"
            dst_mu = pdir / "launcher.mu"
            dst_so = pdir / "launcher.so"
            shutil.copy2(src_obj, dst_mubin)
            dst_mu.write_text(source, encoding="utf-8")
            shutil.copy2(built_so, dst_so)

            packs[pack_name] = {
                "launch": f"run_{entry.kernel_name}",
                "kernel_name": entry.kernel_name,
                "library": _sha256(dst_so),
                "mubin": _sha256(dst_mubin),
                "source": _sha256(dst_mu),
            }
            logger.info(
                "Built %s: launcher.so=%d B, kernel.mubin=%d B (sym=run_%s)",
                pack_name,
                dst_so.stat().st_size,
                dst_mubin.stat().st_size,
                entry.kernel_name,
            )

        # C++ deepseek_v41_fp4_mate_gemm.cpp reads flat top-level keys
        # ("ragged-m256-hint{0,1}", "masked-m256-hint{0,1}") from provider-progress.json.
        (out_root / "provider-progress.json").write_text(
            json.dumps(packs, indent=2) + "\n", encoding="utf-8"
        )
        artifact = {
            "role": "MATE FP4FP8 (ragged gm3 + masked gm4, A per-token, B packed E2M1 + group32 E8M0 residual + FP32 epilogue)",
            "packs": packs,
            "map_sha256": _sha256(km_path),
        }
        (out_root / "artifact.json").write_text(
            json.dumps(artifact, indent=2) + "\n", encoding="utf-8"
        )
        logger.info("FP4_MUBIN_PROVIDER_BUILD_OK packs=%d -> %s", len(packs), out_root)
    finally:
        if tmp_ws is not None:
            shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
