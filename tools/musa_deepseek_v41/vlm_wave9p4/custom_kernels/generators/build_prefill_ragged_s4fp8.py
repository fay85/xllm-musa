#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build Prefill Ragged S4FP8 launcher .so libraries on CPU and stage vendor .mubin files.

Compiles all 4 packs (`m128-hint0`, `m128-hint1`, `m256-hint0`, `m256-hint1`)
from their committed `launcher.mu` C++/MUSA sources via
`mate.jit.mubin.launcher.gen_mubin_launcher_spec`, and stages the matching
vendor `.o` -> `kernel.mubin` from installed `mate_mubin` (with SHA-256 verification).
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
logger = logging.getLogger("build_prefill_ragged_s4fp8")

DEFAULT_PACK_SRC_DIR = (
    Path(__file__).resolve().parents[1]
    / "prebuilt/v41_assets/prefill_ragged_s4fp8/provider"
)

PACKS = {
    "m128-hint0": {
        "kernel_name": "e4m3s4bf16bf16sbf16gemm_gm3_nt_tce_256_128x256B128_epilogue_group_128_persis_stage2_stable",
        "expected_mubin_sha256": "f5162dd49c0cbfc1d0066051ece680fe60c0767db3a1a3d510e34901411bfed1",
    },
    "m128-hint1": {
        "kernel_name": "e4m3s4bf16bf16sbf16gemm_gm3_nt_tce_256_128x256B128_epilogue_group_128_persis_stage2_btmenc_stable",
        "expected_mubin_sha256": "1810d4655d6e2727193051f1143e5ff5e726fa64834155919bf8365c8bca4b87",
    },
    "m256-hint0": {
        "kernel_name": "e4m3s4bf16bf16sbf16gemm_gm3_nt_tce_512_256x256B128_epilogue_group_128_persis_stage2_nsplit_stable",
        "expected_mubin_sha256": "c565977a70c3138f41fb50d00120894df37e6dd0052962e6df69d5d361f3dde1",
    },
    "m256-hint1": {
        "kernel_name": "e4m3s4bf16bf16sbf16gemm_gm3_nt_tce_512_256x256B128_epilogue_group_128_persis_stage2_btmenc_nsplit_stable",
        "expected_mubin_sha256": "0f77978e554a274cf4536b6a41f7fbf6ab2efd99382aad265c23a320ca82787d",
    },
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_vendor_object(kernel_name: str, extra_roots: list[Path]) -> Path:
    filename = f"{kernel_name}.o"
    search_roots: list[Path] = list(extra_roots)
    try:
        import mate_mubin

        search_roots.append(Path(mate_mubin.__file__).resolve().parent)
    except ImportError:
        pass
    for fallback in (Path("/opt/xllm/ops/mate_mubin"),):
        if fallback.is_dir():
            search_roots.append(fallback)
    for root in search_roots:
        if not root.is_dir():
            continue
        hits = sorted(root.rglob(filename))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"Could not find vendor object {filename} in installed mate_mubin or {search_roots}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory (e.g. .../prefill_ragged_s4fp8)",
    )
    parser.add_argument(
        "--launcher-src-dir",
        type=Path,
        default=DEFAULT_PACK_SRC_DIR,
        help="Directory containing m{128,256}-hint{0,1}/launcher.mu sources",
    )
    parser.add_argument(
        "--mate-mubin-dir",
        type=Path,
        default=None,
        help="Optional explicit mate_mubin directory containing vendor .o files",
    )
    parser.add_argument(
        "--strict-mubin-sha",
        action="store_true",
        help="Fail if installed mate_mubin vendor .o SHA-256 differs from pinned MATE 0.2.8.post2 digest",
    )
    args = parser.parse_args()

    os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
    tmp_ws: str | None = None
    if not os.environ.get("MATE_WORKSPACE_BASE"):
        tmp_ws = tempfile.mkdtemp(prefix="mate_ragged_s4fp8_ws_")
        os.environ["MATE_WORKSPACE_BASE"] = tmp_ws

    try:
        from mate.jit.mubin.launcher import gen_mubin_launcher_spec

        extra_roots = [args.mate_mubin_dir.resolve()] if args.mate_mubin_dir else []
        provider_out = args.output.resolve() / "provider"
        provider_out.mkdir(parents=True, exist_ok=True)

        artifact_packs = {}
        progress_packs = {}
        for pack_name, meta in PACKS.items():
            kernel_name = meta["kernel_name"]
            src_mu = args.launcher_src_dir.resolve() / pack_name / "launcher.mu"
            if not src_mu.is_file():
                raise FileNotFoundError(f"Missing launcher source: {src_mu}")
            source_text = src_mu.read_text(encoding="utf-8")

            spec = gen_mubin_launcher_spec("gemm", kernel_name, source_text)
            spec.aot_path = None
            built_so = spec.build(verbose=True)

            vendor_obj = _find_vendor_object(kernel_name, extra_roots)
            mubin_sha = _sha256(vendor_obj)
            if mubin_sha != meta["expected_mubin_sha256"]:
                msg = (
                    f"{pack_name} vendor .o SHA mismatch: got {mubin_sha}, "
                    f"expected {meta['expected_mubin_sha256']}"
                )
                if args.strict_mubin_sha:
                    raise RuntimeError(msg)
                logger.warning(msg)

            pack_dir = provider_out / pack_name
            pack_dir.mkdir(parents=True, exist_ok=True)
            dst_mu = pack_dir / "launcher.mu"
            dst_so = pack_dir / "launcher.so"
            dst_mubin = pack_dir / "kernel.mubin"
            shutil.copyfile(src_mu, dst_mu)
            shutil.copy2(built_so, dst_so)
            shutil.copyfile(vendor_obj, dst_mubin)

            artifact_packs[pack_name] = {
                "launch": f"run_{kernel_name}",
                "library": _sha256(dst_so),
                "mubin": _sha256(dst_mubin),
                "source": _sha256(dst_mu),
            }
            progress_packs[pack_name] = {
                "status": "built",
                "library_bytes": dst_so.stat().st_size,
                "mubin_bytes": dst_mubin.stat().st_size,
            }
            logger.info(
                "Built %s: launcher.so=%d B, kernel.mubin=%d B (sha=%s)",
                pack_name,
                dst_so.stat().st_size,
                dst_mubin.stat().st_size,
                mubin_sha[:12],
            )

        artifact = {
            "role": "MATE ragged S4FP8, A per-token, B per row/K128",
            "packs": artifact_packs,
        }
        (args.output / "artifact.json").write_text(
            json.dumps(artifact, indent=2) + "\n", encoding="utf-8"
        )
        # C++ deepseek_v41_w4a8_gemm.cpp reads flat top-level keys ("m128-hint0".."m256-hint1")
        # and each entry's "launch" symbol directly from provider-progress.json.
        (args.output / "provider-progress.json").write_text(
            json.dumps(artifact_packs, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        if tmp_ws is not None:
            shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
