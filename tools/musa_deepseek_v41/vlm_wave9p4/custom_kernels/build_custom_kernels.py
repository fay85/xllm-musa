#!/usr/bin/env python3
"""Compile all Wave 9P4 external MP31 custom kernels (.so) from committed sources.

Run inside the runtime container (same PyTorch / MATE / MUSA ABI as execution):
    docker run --rm --network host -v "$PWD:/work" -w /work \
      xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked \
      python3 tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/build_custom_kernels.py

All shared libraries are compiled in parallel on CPU (no GPU required):
  - w4a8_wave9p/ (17 .so):
      * 9 masked Wave 9P kernels (fused GateUp+SwiGLU+FP8 + live_m-guarded Down)
      * 3 BF16 SQMMA fused kernels (w9q_gate_bf16_sk10, w9w_qb_rope_bf16, w9t_dense_bf16)
      * 5 dynamic-M (live_m/dynm) ragged W4A8 MoE kernels (w10d_rag_* / w9w_rag_*)
  - w4a8_wave8/  (2 .so): O(1) tile-lookup masked W4A8 fallback kernels
  - idx_sqmma_wave8k/ (2 .so): MP31 SQMMA BF16 paged MQA indexer kernels (N1/N2)
  - fp4_v4/ (1 .so): FP4-v4 2P+1C warp-specialized masked GU+SwiGLU & DN kernels
  - megamhc/ (1 .so): pure-C ABI fused MegaMHC prefill/decode kernel
  - idx_bf16_mutlass/ (1 .so): MP31 MUTLASS BF16 prefill indexer scorer
"""

import argparse
import concurrent.futures
import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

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


def collect_jobs(
    src_root: pathlib.Path, out_root: pathlib.Path
) -> list[tuple[str, pathlib.Path, pathlib.Path, pathlib.Path, str]]:
    jobs: list[tuple[str, pathlib.Path, pathlib.Path, pathlib.Path, str]] = []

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
            "default",
        ))

    bf16_sqmma_dir = src_root / "bf16_sqmma"
    for name in ["w9q_gate_bf16_sk10", "w9w_qb_rope_bf16", "w9t_dense_bf16"]:
        mu_p = bf16_sqmma_dir / f"{name}.mu"
        if mu_p.is_file():
            jobs.append((
                f"w4a8_wave9p/{name}.so",
                mu_p,
                bf16_sqmma_dir,
                out_root / "w4a8_wave9p" / f"{name}.so",
                "sqmma_bf16",
            ))

    ragged_dynm_variants = [
        "w10d_rag_gu_16x128_s5_live",
        "w10d_rag_gu_16x256_sB4A2_live",
        "w10d_rag_dn_16x256_sB4A2_g1_live",
        "w9w_rag_gu_32x256_s3_live",
        "w9w_rag_dn_32x256_s3_dynm",
    ]
    for v in ragged_dynm_variants:
        vdir = src_root / "w4a8_ragged_dynm" / v
        if (vdir / "kernel.mu").is_file():
            jobs.append((
                f"w4a8_wave9p/{v}.so",
                vdir / "kernel.mu",
                vdir,
                out_root / "w4a8_wave9p" / f"{v}.so",
                "default",
            ))

    for v in ["16x128_s5_lookup", "16x256_s3_lookup"]:
        vdir = src_root / "w4a8_wave8" / v
        jobs.append((
            f"w4a8_wave8/w4a8_{v}.so",
            vdir / "kernel.mu",
            vdir,
            out_root / "w4a8_wave8" / f"w4a8_{v}.so",
            "default",
        ))

    idx_dir = src_root / "idx_sqmma_wave8k"
    for name in ["bf16_paged_mqa_n1_ws4_fast", "bf16_paged_mqa_n2_ws4_fast"]:
        jobs.append((
            f"idx_sqmma_wave8k/{name}.so",
            idx_dir / f"{name}.mu",
            idx_dir,
            out_root / "idx_sqmma_wave8k" / f"{name}.so",
            "default",
        ))

    fp4_v4_dir = src_root / "fp4_v4"
    if (fp4_v4_dir / "fp4_v4_fast.mu").is_file():
        jobs.append((
            "fp4_v4/fp4_v4_fast.so",
            fp4_v4_dir / "fp4_v4_fast.mu",
            fp4_v4_dir,
            out_root / "fp4_v4" / "fp4_v4_fast.so",
            "fp4_v4",
        ))

    megamhc_dir = src_root / "megamhc"
    if (megamhc_dir / "megamhc.mu").is_file():
        jobs.append((
            "megamhc/libmegamhc.so",
            megamhc_dir / "megamhc.mu",
            megamhc_dir,
            out_root / "megamhc" / "libmegamhc.so",
            "megamhc",
        ))

    idx_bf16_dir = src_root / "idx_bf16_mutlass"
    if (idx_bf16_dir / "indexer_wrapped.mu").is_file():
        jobs.append((
            "idx_bf16_mutlass/bf16_indexer_mutlass.so",
            idx_bf16_dir / "indexer_wrapped.mu",
            idx_bf16_dir,
            out_root / "idx_bf16_mutlass" / "bf16_indexer_mutlass.so",
            "default",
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
    mode: str = "default",
) -> tuple[str, pathlib.Path, float, str]:
    t0 = time.time()
    so_path.parent.mkdir(parents=True, exist_ok=True)
    musa_lib = pathlib.Path(os.environ.get("MUSA_HOME", "/usr/local/musa")) / "lib"

    if mode == "megamhc":
        cmd = [
            mcc,
            "-O3",
            "-std=c++17",
            "--offload-arch=mp_31",
            "-shared",
            "-fPIC",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            f"-I{local_inc}",
            str(mu_path),
            f"-L{musa_lib}",
            f"-Wl,-rpath,{musa_lib}",
            "-lmusart",
            "-o",
            str(so_path),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Build failed for {label}:\n{r.stdout}\n{r.stderr}")
        sha = hashlib.sha256(so_path.read_bytes()).hexdigest()
        return label, so_path, time.time() - t0, sha

    obj_path = work_dir / (label.replace("/", "_").replace(".so", ".o"))
    if mode == "fp4_v4":
        extra_flags = [
            "-Od3",
            "-O2",
            "-DNDEBUG",
            "-fno-strict-aliasing",
            "-mllvm",
            "-mtgpu-load-cluster-mutation=1",
            "-mllvm",
            "--num-dwords-of-load-in-mutation=64",
            "-std=c++17",
            "-Wno-deprecated-declarations",
        ]
    elif mode == "sqmma_bf16":
        extra_flags = ["-O3", "-std=c++17"]
    else:
        extra_flags = ["-Od3", "-O3", "-std=c++17"]
    cflags = build_cuda_cflags(extra_flags, [local_inc] + base_inc)

    r_c = subprocess.run(
        [mcc, *cflags, "-c", str(mu_path), "-o", str(obj_path)],
        capture_output=True,
        text=True,
    )
    if r_c.returncode != 0:
        raise RuntimeError(f"Compile failed for {label}:\n{r_c.stdout}\n{r_c.stderr}")

    link_flags = list(ldflags)
    if mode == "fp4_v4":
        link_flags = [f"-Wl,-rpath,{musa_lib}"] + link_flags
    r_l = subprocess.run(
        [cxx, str(obj_path), *link_flags, "-o", str(so_path)],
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
    # Ensure CPU-only containers without host libmusa.so resolve against SDK stubs
    musa_home = pathlib.Path(os.environ.get("MUSA_HOME", "/usr/local/musa"))
    sys_libmusa = pathlib.Path("/usr/lib/x86_64-linux-gnu/libmusa.so")
    stub_dir = musa_home / "lib/stubs"
    if stub_dir.is_dir() and (not sys_libmusa.exists() or sys_libmusa.stat().st_size == 0):
        ldflags = [f"-L{stub_dir}"] + ldflags

    t_all = time.time()
    print(f"Building {len(jobs)} MP31 custom kernels with mcc={mcc}, jobs={args.jobs} ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="w9p4_custom_kernels_") as td:
        work_dir = pathlib.Path(td)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            futs = {
                ex.submit(
                    compile_one, label, mu_p, inc_p, so_p, base_inc, mcc, cxx, ldflags, work_dir, mode
                ): label
                for label, mu_p, inc_p, so_p, mode in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                label, so_p, dt, sha = fut.result()
                print(f"  OK  {label:48s} ({dt:5.1f}s)  sha256={sha[:16]}...", flush=True)

    print(f"ALL {len(jobs)} CUSTOM KERNELS BUILT OK in {time.time() - t_all:.1f}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
