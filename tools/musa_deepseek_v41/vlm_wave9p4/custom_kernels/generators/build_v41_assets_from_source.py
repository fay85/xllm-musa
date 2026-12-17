#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unified pure-CPU orchestrator to rebuild ALL DeepSeek-V4.1 v41_assets from source.

Builds every operator group into a self-contained output directory matching the
`prebuilt/v41_assets/` (and optionally `dense_prequant_fused/`) layout:

  MATE / TileLang (.so + vendor mate_mubin .mubin):
    - sparse_h{8,64}_028/libdeepseek_v41_sparse_h{8,64}_bf16.so
    - indexer_mate/mate_fp8_mqa_logits_h32_d128_q4_kv128_full_out.so (+ optional jit)
    - mhc/libdeepseek_v41_mhc_m{32,64}.so
    - libdeepseek_v41_w4a8_{static,group128}.so
    - prefill_ragged_s4fp8/provider/m{128,256}-hint{0,1}/{launcher.so,kernel.mubin}
    - fp4_mubin_provider/provider/{ragged,masked}-m256-hint{0,1}/{launcher.so,kernel.mubin}

  Triton 3.2.0 AOT (.mubin + manifest.json):
    - indexer_aot/{indexer_score,indexer_score_batched_q6,select_{128..32768}_{0,1}}.mubin
    - engram_hash_aot/{hash,commit32,commit512}.mubin
    - engram_gather_aot/engram_gather.mubin
    - dense_prequant_fused/{split4,reduce4,split16,reduce16,quant128}.mubin (optional)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_v41_assets_from_source")

GEN_DIR = Path(__file__).resolve().parent
MATE_STEPS = ("sparse", "indexer_mate", "mhc", "w4a8", "prefill_ragged", "fp4_mubin")
TRITON_STEPS = ("indexer_aot", "engram_hash_aot", "engram_gather_aot", "dense_prequant_fused")


def _prepare_cpu_env(out_dir: Path) -> tuple[dict[str, str], list[Path]]:
    """Build a clean CPU-only environment (auto-wiring MUSA stub libmusa.so.1 if needed)."""
    env = os.environ.copy()
    env.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
    env.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    env["MUSA_VISIBLE_DEVICES"] = ""
    env["MTHREADS_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""

    cleanup_dirs: list[Path] = []
    if not env.get("MATE_WORKSPACE_BASE"):
        ws = Path(tempfile.mkdtemp(prefix="v41_assets_mate_ws_"))
        env["MATE_WORKSPACE_BASE"] = str(ws)
        cleanup_dirs.append(ws)

    # When running CPU-only Docker containers without --runtime=mthreads,
    # /usr/lib/x86_64-linux-gnu/libmusa.so.1 may be a 0-byte placeholder.
    # Prepend a temp stub symlink dir so tilelang/torch_musa imports succeed on CPU.
    sys_libmusa = Path("/usr/lib/x86_64-linux-gnu/libmusa.so.1")
    musa_home = Path(env.get("MUSA_HOME", "/usr/local/musa"))
    stub_src = musa_home / "lib/stubs/libmusa.so"
    if stub_src.is_file() and (not sys_libmusa.exists() or sys_libmusa.stat().st_size == 0):
        stub_dir = Path(tempfile.mkdtemp(prefix="v41_musa_stubs_"))
        (stub_dir / "libmusa.so.1").symlink_to(stub_src)
        (stub_dir / "libmusa.so").symlink_to(stub_src)
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{stub_dir}:{prev_ld}" if prev_ld else str(stub_dir)
        cleanup_dirs.append(stub_dir)

    return env, cleanup_dirs


def _run_cmd(cmd: list[str], env: dict[str, str], dry_run: bool) -> float:
    t0 = time.monotonic()
    logger.info("RUN: %s", " ".join(cmd))
    if dry_run:
        return 0.0
    subprocess.run(cmd, env=env, check=True)
    return time.monotonic() - t0


def _build_step_cmds(
    step: str,
    out_dir: Path,
    dense_fused_dir: Path,
    args: argparse.Namespace,
) -> list[list[str]]:
    py = sys.executable
    if step == "sparse":
        cmd = [py, str(GEN_DIR / "build_sparse_mate.py"), "--output", str(out_dir), "--heads", "all"]
        if args.donor_root is not None:
            cmd += ["--donor-root", str(args.donor_root)]
        return [cmd]
    if step == "indexer_mate":
        cmd = [
            py,
            str(GEN_DIR / "build_indexer_mate_out.py"),
            "--output",
            str(out_dir / "indexer_mate"),
        ]
        if args.with_jit_indexer:
            cmd.append("--with-jit")
        return [cmd]
    if step == "mhc":
        return [[py, str(GEN_DIR / "build_mhc_mate.py"), "--output", str(out_dir / "mhc")]]
    if step == "w4a8":
        return [[py, str(GEN_DIR / "build_w4a8_mate.py"), "--output", str(out_dir), "--activation", "all"]]
    if step == "prefill_ragged":
        cmd = [
            py,
            str(GEN_DIR / "build_prefill_ragged_s4fp8.py"),
            "--output",
            str(out_dir / "prefill_ragged_s4fp8"),
        ]
        if args.mate_mubin_dir is not None:
            cmd += ["--mate-mubin-dir", str(args.mate_mubin_dir)]
        return [cmd]
    if step == "fp4_mubin":
        cmd = [
            py,
            str(GEN_DIR / "build_fp4_mubin_provider.py"),
            "--output",
            str(out_dir / "fp4_mubin_provider"),
        ]
        if args.mate_mubin_dir is not None:
            cmd += ["--mate-mubin-dir", str(args.mate_mubin_dir)]
        return [cmd]
    if step == "indexer_aot":
        idx_dir = out_dir / "indexer_aot"
        return [
            [py, str(GEN_DIR / "build_indexer_aot.py"), "--output", str(idx_dir)],
            [
                py,
                str(GEN_DIR / "build_indexer_topk_aot.py"),
                "--score-directory",
                str(idx_dir),
                "--output",
                str(idx_dir),
                "--max-width",
                str(args.indexer_max_width),
            ],
        ]
    if step == "engram_hash_aot":
        return [[py, str(GEN_DIR / "build_engram_hash_aot.py"), "--output", str(out_dir / "engram_hash_aot")]]
    if step == "engram_gather_aot":
        return [[py, str(GEN_DIR / "build_engram_gather_aot.py"), "--output", str(out_dir / "engram_gather_aot")]]
    if step == "dense_prequant_fused":
        return [[py, str(GEN_DIR / "export_dense_prequant_fused.py"), "--output", str(dense_fused_dir)]]
    raise ValueError(f"Unknown step: {step}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output root for built v41_assets (creates sparse_h{8,64}_028/, indexer_mate/, mhc/, ...)",
    )
    parser.add_argument(
        "--dense-fused-dir",
        type=Path,
        default=None,
        help="Output directory for dense_prequant_fused (default: <out-dir>/dense_prequant_fused)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Build both MATE/TileLang and Triton AOT assets (default)")
    mode.add_argument("--mate-only", action="store_true", help="Build only MATE/TileLang .so + vendor .mubin assets")
    mode.add_argument("--triton-only", action="store_true", help="Build only Triton 3.2.0 AOT .mubin assets")
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help=f"Comma-separated subset of steps from: {','.join(MATE_STEPS + TRITON_STEPS)}",
    )
    parser.add_argument(
        "--skip-triton-if-unavailable",
        action="store_true",
        help="Skip Triton steps cleanly instead of failing when triton is not installed (e.g. py310 images)",
    )
    parser.add_argument(
        "--with-jit-indexer",
        action="store_true",
        help="Also build mate_jit_fp8_mqa_logits_h32_d128_q4_kv128_full.so alongside _full_out.so",
    )
    parser.add_argument(
        "--indexer-max-width",
        type=int,
        default=32768,
        help="Maximum radix top-k width for indexer_aot (default: 32768)",
    )
    parser.add_argument("--donor-root", type=Path, default=None, help="Optional MATE donor root for sparse MLA")
    parser.add_argument("--mate-mubin-dir", type=Path, default=None, help="Optional mate_mubin directory")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    dense_fused_dir = (
        args.dense_fused_dir.resolve()
        if args.dense_fused_dir is not None
        else (out_dir / "dense_prequant_fused")
    )

    if args.only:
        steps = [s.strip() for s in args.only.split(",") if s.strip()]
    elif args.mate_only:
        steps = list(MATE_STEPS)
    elif args.triton_only:
        steps = list(TRITON_STEPS)
    else:
        steps = list(MATE_STEPS) + list(TRITON_STEPS)

    triton_available = importlib.util.find_spec("triton") is not None
    env, cleanup_dirs = _prepare_cpu_env(out_dir)

    timings: dict[str, float] = {}
    skipped: list[str] = []
    t_total = time.monotonic()
    try:
        if not args.dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
        for step in steps:
            if step in TRITON_STEPS and not triton_available and not args.dry_run:
                if args.skip_triton_if_unavailable:
                    logger.warning("Skipping %s (triton not installed in this container)", step)
                    skipped.append(step)
                    continue
                raise RuntimeError(
                    f"Step '{step}' requires Triton 3.2.0 MUSA; pass --mate-only or --skip-triton-if-unavailable"
                )
            elapsed = 0.0
            for cmd in _build_step_cmds(step, out_dir, dense_fused_dir, args):
                elapsed += _run_cmd(cmd, env, args.dry_run)
            timings[step] = round(elapsed, 2)
    finally:
        for d in cleanup_dirs:
            shutil.rmtree(d, ignore_errors=True)

    if not args.dry_run:
        artifacts = {}
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.suffix in (".so", ".mubin"):
                rel = p.relative_to(out_dir).as_posix()
                artifacts[rel] = {
                    "bytes": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                }
        summary = {
            "total_seconds": round(time.monotonic() - t_total, 2),
            "steps_seconds": timings,
            "skipped": skipped,
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
        }
        (out_dir / "build_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        logger.info(
            "V41_ASSETS_BUILD_OK artifacts=%d elapsed=%.1fs skipped=%s",
            len(artifacts),
            summary["total_seconds"],
            skipped,
        )


if __name__ == "__main__":
    main()
