#!/usr/bin/env python3
"""Compile all Wave 9P4 external MP31 custom kernels (.so) from committed sources.

Run inside the runtime container (same PyTorch / MATE / MUSA ABI as execution):
    docker run --rm --network host -v "$PWD:/work" -w /work \
      xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
      python3 tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.py

All 12 shared libraries are compiled in parallel on CPU (no GPU required):
  - w4a8_wave9p/ (8 .so): 5 fused GateUp+SwiGLU+FP8 + 3 live_m-guarded Down GEMMs
  - w4a8_wave8/  (2 .so): O(1) tile-lookup masked W4A8 fallback kernels
  - idx_sqmma_wave8k/ (2 .so): MP31 SQMMA BF16 paged MQA indexer kernels (N1/N2)
"""

import argparse
import concurrent.futures
import hashlib
import pathlib
import subprocess
import sys
import tempfile
import time

import mate
from mate.jit import env as jit_env
from mate.jit.cpp_ext import build_cuda_cflags, build_ldflags, get_cxx, get_mcc


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent


def discover_include_dirs() -> list[pathlib.Path]:
    mate_root = pathlib.Path(mate.__file__).resolve().parent
    inc = [
        pathlib.Path(jit_env.MATE_INCLUDE_DIR),
        pathlib.Path(jit_env.MUTLASS_INCLUDE_DIR),
        pathlib.Path(jit_env.MATE_CSRC_DIR),
        pathlib.Path(jit_env.MATE_CSRC_DIR) / "include",
    ]
    for p in mate_root.rglob("op_utils.hpp"):
        inc.append(p.parent)
    seen = []
    for p in inc:
        if p.exists() and p not in seen:
            seen.append(p)
    return seen


def collect_jobs(src_root: pathlib.Path, out_root: pathlib.Path) -> list[tuple[str, pathlib.Path, pathlib.Path, pathlib.Path]]:
    jobs: list[tuple[str, pathlib.Path, pathlib.Path, pathlib.Path]] = []

    w9p_variants = [
        "gu_swiglu_16x128_s5",
        "gu_swiglu_16x128_s6",
        "gu_swiglu_16x256_s3",
        "gu_swiglu_16x256_sB4A2",
        "gu_swiglu_32x256_s3",
        "dn_vec_16x128_s5",
        "dn_vec_16x256_sB4A2",
        "dn_vec_16x256_sB4A2_g1",
        "dn_vec_32x256_s3",
    ]
    for v in w9p_variants:
        vdir = src_root / "w4a8_wave9p" / v
        jobs.append((
            f"w4a8_wave9p/w9p_{v}.so",
            vdir / "kernel.mu",
            vdir,
            out_root / "w4a8_wave9p" / f"w9p_{v}.so",
        ))

    for v in ["16x128_s5_lookup", "16x256_s3_lookup"]:
        vdir = src_root / "w4a8_wave8" / v
        jobs.append((
            f"w4a8_wave8/w4a8_{v}.so",
            vdir / "kernel.mu",
            vdir,
            out_root / "w4a8_wave8" / f"w4a8_{v}.so",
        ))

    idx_dir = src_root / "idx_sqmma_wave8k"
    for name in ["bf16_paged_mqa_n1_ws4_fast", "bf16_paged_mqa_n2_ws4_fast"]:
        jobs.append((
            f"idx_sqmma_wave8k/{name}.so",
            idx_dir / f"{name}.mu",
            idx_dir,
            out_root / "idx_sqmma_wave8k" / f"{name}.so",
        ))

    return jobs


def compile_one(
    label: str,
    mu_path: pathlib.Path,
    local_inc: pathlib.Path,
    so_path: pathlib.Path,
    base_inc: list[pathlib.Path],
    mcc: str,
    cxx: str,
    ldflags: list[str],
    work_dir: pathlib.Path,
) -> tuple[str, pathlib.Path, float, str]:
    t0 = time.time()
    so_path.parent.mkdir(parents=True, exist_ok=True)
    obj_path = work_dir / (label.replace("/", "_").replace(".so", ".o"))
    cflags = build_cuda_cflags(["-Od3", "-O3", "-std=c++17"], [local_inc] + base_inc)

    r_c = subprocess.run(
        [mcc, *cflags, "-c", str(mu_path), "-o", str(obj_path)],
        capture_output=True,
        text=True,
    )
    if r_c.returncode != 0:
        raise RuntimeError(f"Compile failed for {label}:\n{r_c.stdout}\n{r_c.stderr}")

    r_l = subprocess.run(
        [cxx, str(obj_path), *ldflags, "-o", str(so_path)],
        capture_output=True,
        text=True,
    )
    if r_l.returncode != 0:
        raise RuntimeError(f"Link failed for {label}:\n{r_l.stdout}\n{r_l.stderr}")

    sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
    return label, so_path, time.time() - t0, sha


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", type=pathlib.Path, default=SCRIPT_DIR / "src")
    ap.add_argument("--out-dir", type=pathlib.Path, default=SCRIPT_DIR / "prebuilt")
    ap.add_argument("--jobs", type=int, default=6, help="Parallel mcc compile jobs")
    ap.add_argument("--filter", type=str, default="", help="Optional substring filter on kernel label")
    args = ap.parse_args()

    jobs = collect_jobs(args.src_dir, args.out_dir)
    if args.filter:
        jobs = [j for j in jobs if args.filter in j[0]]
    if not jobs:
        print("No matching kernels to build.", file=sys.stderr)
        return 1

    base_inc = discover_include_dirs()
    mcc = get_mcc()
    cxx = get_cxx()
    ldflags = build_ldflags([])

    t_all = time.time()
    print(f"Building {len(jobs)} MP31 custom kernels with mcc={mcc}, jobs={args.jobs} ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="w9p4_custom_kernels_") as td:
        work_dir = pathlib.Path(td)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = {
                ex.submit(
                    compile_one, label, mu_p, inc_p, so_p, base_inc, mcc, cxx, ldflags, work_dir
                ): label
                for label, mu_p, inc_p, so_p in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                label, so_p, dt, sha = fut.result()
                print(f"  OK  {label:48s} ({dt:5.1f}s)  sha256={sha[:16]}...", flush=True)

    print(f"ALL {len(jobs)} CUSTOM KERNELS BUILT OK in {time.time() - t_all:.1f}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
