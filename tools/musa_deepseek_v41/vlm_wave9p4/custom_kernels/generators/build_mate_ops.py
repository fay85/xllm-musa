#!/usr/bin/env python3
"""Build all xLLM runtime operator libraries cleanly from MATE 0.2.8.post2 + TileLang.

Zero legacy cached_ops are reused. All artifacts are generated from installed
MATE 0.2.8.post2 / mate-mubin 0.2.8.post2 / tilelang-musa / apache-tvm-ffi packages.

Stages:
  1. Standard MATE AOT modules (mate.aot.compile_and_package_aot):
     - guard_allocator, fmha, mla_ops, gemm_ops, deep_gemm_gemm,
       mqa_logits, paged_mqa_logits, hyperconnection,
       masked_moe_gemm_mixed_dtype, moe_fused_gate, mega_moe_runtime_utils
  2. 20 GEMM MUBIN launchers referenced by musa_moe_gemm.cpp (Contiguous/Ragged/Masked x FP8/BF16)
  3. URI aliases/exports expected by xLLM C++ (if MATE 0.2.8.post2 names differ)
  4. TileLang DSA Model1 + MHC Big-Fuse kernels exported via TVM-FFI
  5. Copy mate_mubin/mubin binary directory + emit SHA256 ops-manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import traceback
import types
from pathlib import Path


def _ensure_gpu_less_musa_shim() -> None:
    """Allow pure-CPU Docker/CI builds where host libmusa.so.1 is not mounted."""
    arch_digits = os.environ.get("XLLM_MUSA_ARCH", "mp_31").replace("mp_", "")
    arch_dotted = f"{arch_digits[0]}.{arch_digits[1:]}" if len(arch_digits) >= 2 and "." not in arch_digits else arch_digits
    os.environ.setdefault("MATE_MUSA_ARCH_LIST", arch_dotted)
    libmusa_path = "/usr/lib/x86_64-linux-gnu/libmusa.so.1"
    if not os.path.exists("/dev/musa0") or not os.path.exists(libmusa_path) or os.path.getsize(libmusa_path) < 4096:
        # Ensure compile-time linker can find stub libmusa.so without poisoning runtime LD_LIBRARY_PATH
        stub_dir = "/usr/local/musa/lib/stubs"
        if os.path.isdir(stub_dir):
            cur_lp = os.environ.get("LIBRARY_PATH", "")
            if stub_dir not in cur_lp.split(":"):
                os.environ["LIBRARY_PATH"] = f"{stub_dir}:{cur_lp}" if cur_lp else stub_dir
        if "torch_musa" not in sys.modules:
            fake = types.ModuleType("torch_musa")
            fake.__version__ = "build-shim"
            fake.is_available = lambda: False
            fake.device_count = lambda: 0
            sys.modules["torch_musa"] = fake

# 20 GEMM MUBIN launchers required by xllm/core/kernels/musa/musa_moe_gemm.cpp
REQUIRED_GEMM_MUBIN_LAUNCHERS = [
    # Contiguous FP8 (gm1)
    "e4m3e4m3bf16bf16ssgemm_gm1_nt_tce_512_256x256B128_epilogue_group_block_128_persis_stage2_stable",
    "e4m3e4m3bf16bf16ssgemm_gm1_nt_tce_256_128x256B128_epilogue_group_block_128_persis_stage4_stable",
    "e4m3e4m3bf16bf16ssgemm_gm1_nt_tce_256_256x128B128_epilogue_group_block_128_persis_stage4_stable",
    # Contiguous BF16 (gm1)
    "bf16bf16bf16bf16ssgemm_gm1_nt_tce_512_256x256B128_epilogue_persis_stage2_stable",
    "bf16bf16bf16bf16ssgemm_gm1_nt_tce_256_128x256B128_epilogue_persis_stage4_stable",
    "bf16bf16bf16bf16ssgemm_gm1_nt_tce_256_256x128B128_epilogue_persis_stage4_stable",
    # Ragged FP8 (gm3)
    "e4m3e4m3bf16bf16ssgemm_gm3_nt_tce_256_128x256B128_epilogue_group_block_128_persis_stage4_stable",
    "e4m3e4m3bf16bf16ssgemm_gm3_nt_tce_256_128x256B128_epilogue_group_block_128_persis_stage4_btmenc_stable",
    "e4m3e4m3bf16bf16ssgemm_gm3_nt_tce_512_256x256B128_epilogue_group_block_128_persis_stage2_stable",
    "e4m3e4m3bf16bf16ssgemm_gm3_nt_tce_512_256x256B128_epilogue_group_block_128_persis_stage2_btmenc_stable",
    # Ragged BF16 (gm3)
    "bf16bf16bf16bf16ssgemm_gm3_nt_tce_256_128x256B128_epilogue_persis_stage4_stable",
    "bf16bf16bf16bf16ssgemm_gm3_nt_tce_256_128x256B128_epilogue_persis_stage4_btmenc_stable",
    "bf16bf16bf16bf16ssgemm_gm3_nt_tce_512_256x256B128_epilogue_persis_stage2_stable",
    "bf16bf16bf16bf16ssgemm_gm3_nt_tce_512_256x256B128_epilogue_persis_stage2_btmenc_stable",
    # Masked FP8 (gm4)
    "e4m3e4m3bf16bf16ssgemm_gm4_nt_tce_256_128x256B128_epilogue_group_block_128_persis_stage4_btmenc_stable",
    "e4m3e4m3bf16bf16ssgemm_gm4_nt_tce_512_256x256B128_epilogue_group_block_128_persis_stage2_btmenc_stable",
    "e4m3e4m3bf16bf16ssgemm_gm4_nt_tce_512_256x256B128_epilogue_group_block_128_persis_stage2_stable",
    # Masked BF16 (gm4)
    "bf16bf16bf16bf16ssgemm_gm4_nt_tce_256_128x256B128_epilogue_persis_stage4_btmenc_stable",
    "bf16bf16bf16bf16ssgemm_gm4_nt_tce_512_256x256B128_epilogue_persis_stage2_btmenc_stable",
    "bf16bf16bf16bf16ssgemm_gm4_nt_tce_512_256x256B128_epilogue_persis_stage2_stable",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_standard_aot(ops_dir: Path, build_dir: Path, jobs: int, attention_level: int) -> list[str]:
    import mate
    from mate import aot as mate_aot
    from mate.jit import build_jit_specs, copy_built_kernels, env as jit_env
    from mate.jit.attention.fmha import gen_fmha_aot
    from mate.jit.gemm.deep_gemm.gemm import gen_deep_gemm_gemm_aot
    from mate.jit.gemm.deep_gemm.hyperconnection import gen_hyperconnection_aot
    from mate.jit.gemm.deep_gemm.mqa_logits import gen_mqa_logits_aot
    from mate.jit.gemm.deep_gemm.paged_mqa_logits import gen_paged_mqa_logits_aot
    from mate.jit.gemm.masked_moe_gemm_mixed_dtype import gen_masked_moe_gemm_mixed_dtype_aot
    from mate.jit.gemm_ops import gen_gemm_ops_aot
    from mate.jit.guard_allocator import gen_guard_allocator_aot
    from mate.jit.mla_ops import gen_mla_ops_aot
    from mate.jit.mega_moe import gen_mega_moe_runtime_utils_spec
    from mate.jit.moe_fused_gate import gen_moe_fused_gate_aot

    # In wheel installs, mate data lives under mate/data/
    mate_pkg = Path(mate.__file__).resolve().parent
    data_dir = mate_pkg / "data"
    include_dir = data_dir / "include" if (data_dir / "include").is_dir() else mate_pkg.parent / "include"
    csrc_dir = data_dir / "csrc" if (data_dir / "csrc").is_dir() else mate_pkg.parent / "csrc"
    mutlass_inc = data_dir / "mutlass" / "include"
    if not mutlass_inc.is_dir():
        mutlass_inc = mate_pkg.parent / "3rdparty" / "mutlass" / "include"

    print(f"[AOT] mate={mate.__version__} include={include_dir} csrc={csrc_dir} mutlass={mutlass_inc}")
    with mate_aot.override_jit_env(
        include_dir=include_dir,
        csrc_dir=csrc_dir,
        mutlass_include_dir=mutlass_inc,
        gen_src_dir=build_dir / "generated",
        jit_dir=build_dir / "cached_ops",
        aot_dir=ops_dir,
    ):
        jit_env.MATE_GEN_SRC_DIR.mkdir(parents=True, exist_ok=True)
        jit_env.MATE_JIT_DIR.mkdir(parents=True, exist_ok=True)
        specs = []
        specs.extend(gen_guard_allocator_aot())
        specs.extend(gen_mla_ops_aot())
        specs.extend(gen_gemm_ops_aot())
        specs.extend(gen_deep_gemm_gemm_aot())
        specs.extend(gen_mqa_logits_aot())
        specs.extend(gen_paged_mqa_logits_aot())
        specs.extend(gen_hyperconnection_aot())
        specs.extend(gen_masked_moe_gemm_mixed_dtype_aot())
        specs.extend(gen_moe_fused_gate_aot())
        specs.append(gen_mega_moe_runtime_utils_spec())
        if attention_level > 0:
            # Optional full FMHA matrix (7000+ specs); default attention_level=0 for fast xLLM builds
            specs.extend(gen_fmha_aot(attention_level))
        specs = mate_aot._dedupe_specs(specs)
        print(f"[AOT] Building {len(specs)} MATE 0.2.8.post2 AOT specs with jobs={jobs}...")
        build_jit_specs(specs, jobs=jobs, verbose=False, skip_prebuilt=False)
        copy_built_kernels(specs, ops_dir)
        return [s.name for s in specs]


def build_gemm_mubin_launchers(ops_dir: Path, build_dir: Path, jobs: int) -> list[str]:
    import mate
    import mate_mubin
    from mate import aot as mate_aot
    from mate.jit import build_jit_specs, copy_built_kernels, env as jit_env
    from mate.jit.mubin.common import MP31_ARCH
    from mate.jit.mubin.gemm.types import (
        GemmKernelBlock,
        GemmMubinId,
        MoeGemmMode,
        TensorMajor,
        TensorQuantMode,
    )
    from mate.jit.mubin.launcher import gen_mubin_launcher_spec, render_gemm_mubin_launcher

    mate_pkg = Path(mate.__file__).resolve().parent
    data_dir = mate_pkg / "data"
    include_dir = data_dir / "include"
    csrc_dir = data_dir / "csrc"
    mutlass_inc = data_dir / "mutlass" / "include"

    def infer_asm_id(kname: str) -> GemmMubinId:
        is_fp8 = kname.startswith("e4m3")
        if "_gm1_" in kname:
            gmode = MoeGemmMode.RAGGED_EXPERT_LAYOUT
        elif "_gm3_" in kname:
            gmode = MoeGemmMode.RAGGED
        elif "_gm4_" in kname:
            gmode = MoeGemmMode.MASKED
        else:
            raise ValueError(f"Cannot infer group mode for {kname}")

        if "_512_256x256B128_" in kname:
            block = GemmKernelBlock(
                num_thread=512, tile_m=256, tile_n=256, tile_k=128,
                num_buffer=2, num_squad_m=2, num_squad_n=2,
            )
        elif "_256_128x256B128_" in kname:
            block = GemmKernelBlock(
                num_thread=256, tile_m=128, tile_n=256, tile_k=128,
                num_buffer=4, num_squad_m=1, num_squad_n=2,
            )
        elif "_256_256x128B128_" in kname:
            block = GemmKernelBlock(
                num_thread=256, tile_m=256, tile_n=128, tile_k=128,
                num_buffer=4, num_squad_m=2, num_squad_n=1,
            )
        else:
            raise ValueError(f"Cannot infer tile block for {kname}")

        return GemmMubinId(
            arch=MP31_ARCH,
            a_type="e4m3" if is_fp8 else "bf16",
            b_type="e4m3" if is_fp8 else "bf16",
            d_type="bf16",
            dtype_bias_scale="fp32" if is_fp8 else "bf16",
            group_mode=gmode,
            quant_mode_a=TensorQuantMode.GROUP if is_fp8 else TensorQuantMode.NO_QUANT,
            quant_mode_b=TensorQuantMode.BLOCK if is_fp8 else TensorQuantMode.NO_QUANT,
            quant_tile=128 if is_fp8 else 0,
            kernel_block=block,
            major_a=TensorMajor.K,
            major_b=TensorMajor.K,
            tme_cache_hint_b=("_btmenc_" in kname),
            enable_persistence=("_persis_" in kname),
        )

    built_names: list[str] = []
    with mate_aot.override_jit_env(
        include_dir=include_dir,
        csrc_dir=csrc_dir,
        mutlass_include_dir=mutlass_inc,
        gen_src_dir=build_dir / "generated",
        jit_dir=build_dir / "cached_ops",
        aot_dir=ops_dir,
    ):
        specs = []
        for kname in REQUIRED_GEMM_MUBIN_LAUNCHERS:
            asm_id = infer_asm_id(kname)
            src = render_gemm_mubin_launcher(asm_id, kname)
            specs.append(gen_mubin_launcher_spec("gemm", kname, src))
        print(f"[MUBIN] Building {len(specs)} GEMM MUBIN launchers with jobs={jobs}...")
        build_jit_specs(specs, jobs=jobs, verbose=False, skip_prebuilt=False)
        # Copy launchers individually without calling copy_built_kernels(), which
        # wipes out_dir via shutil.rmtree() and would delete the standard AOT ops.
        for spec in specs:
            dst = ops_dir / spec.name / f"{spec.name}.so"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(spec.jit_library_path, dst)
        built_names = [s.name for s in specs]
    return built_names


def build_tilelang_and_alias_ops(ops_dir: Path) -> list[str]:
    """Export MATE 0.2.8.post2 TileLang DSA Model1 + MHC Big-Fuse ops via TVM-FFI."""
    import tilelang  # noqa: F401 - initializes bundled tvm onto sys.path
    from tvm.target import Target
    from mate.hyperconnection_kernels.tilelang.mhc_pre import _tilelang_mhc_pre_big_fuse_kernel
    from mate.sparse_mla.tilelang.sparse_mla_model1_decode_fwd_scheduled import (
        sparse_attention_decode_fwd_scheduled_kernel_model1,
    )
    from mate.sparse_mla.tilelang.sparse_mla_model1_fwd_pipelined import (
        sparse_attention_fwd_kernel_model1,
    )

    musa_arch = os.environ.get("XLLM_MUSA_ARCH", "mp_31")
    musa_target = Target({"kind": "musa", "arch": musa_arch})
    exported: list[str] = []

    def save_tilelang(uri: str, kernel, meta: dict) -> None:
        out_dir = ops_dir / uri
        out_dir.mkdir(parents=True, exist_ok=True)
        out_so = out_dir / f"{uri}.so"
        libpath = getattr(kernel.adapter, "libpath", None)
        if libpath and os.path.isfile(libpath):
            shutil.copy2(libpath, out_so)
        elif hasattr(kernel, "export_library"):
            kernel.export_library(str(out_so))
        else:
            raise RuntimeError(f"Cannot export TileLang library for {uri}")
        meta = dict(meta, uri=uri, arch=musa_arch, sha256=sha256_file(out_so))
        (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        exported.append(uri)
        print(f"[TILELANG] Exported {uri} ({out_so.stat().st_size} bytes)")

    # 1. DSA Model1 Prefill (h=64)
    sparse_attention_fwd_kernel_model1.target = musa_target
    c_pre = sparse_attention_fwd_kernel_model1.compile(
        64, 512, kv_group=1, is_causal=True, block_i=64, threads=640,
        has_attn_sink=True, has_topk_length=True, is_persistence=True, fused_groups=0,
    )
    save_tilelang(
        "dsa_model1_mate028_prefill_h64",
        c_pre,
        {"kind": "tilelang_dsa_model1_prefill", "heads": 64, "dim": 512},
    )

    # 2. DSA Model1 Scheduled Decode (h=8, 16, 64)
    sparse_attention_decode_fwd_scheduled_kernel_model1.target = musa_target
    for heads in (8, 16, 64):
        c_dec = sparse_attention_decode_fwd_scheduled_kernel_model1.compile(
            heads, 512, has_extra=True, kv_group=1, block_m=16, threads=640,
            max_nums_splits=64, has_attn_sink=True, has_topk_length=True,
            has_extra_topk_length=True, support_split=True, use_8byte_kv_loads=False,
        )
        save_tilelang(
            f"dsa_model1_mate027_h{heads}_topk512_extra128_bs128",
            c_dec,
            {"kind": "tilelang_dsa_model1_decode", "heads": heads, "dim": 512, "mate": "0.2.8.post2"},
        )

    # 3. MHC Pre Big-Fuse (hidden_size=4096, n_splits=32, mhc_mult=4, sinkhorn_repeat=20)
    k_mhc = _tilelang_mhc_pre_big_fuse_kernel(
        hidden_size=4096, rms_eps=1e-6, mhc_pre_eps=1e-6, mhc_sinkhorn_eps=1e-6,
        mhc_post_mult_value=2.0, sinkhorn_repeat=20, n_splits=32, mhc_mult=4,
        threads=128, hidden_block=512, pass_config="safe", compile_profile="opt1",
    )
    k_mhc.target = musa_target
    save_tilelang(
        "mhc_pre_big_fuse_ops",
        k_mhc.compile(),
        {"kind": "tilelang_mhc_pre_big_fuse", "hidden_size": 4096, "n_splits": 32},
    )

    return exported


def copy_mate_mubin(mubin_out: Path) -> int:
    import mate_mubin

    src = Path(mate_mubin.__file__).resolve().parent / "mubin"
    if not src.is_dir():
        raise FileNotFoundError(f"mate_mubin/mubin not found at {src}")
    if mubin_out.exists():
        shutil.rmtree(mubin_out)
    shutil.copytree(src, mubin_out, symlinks=False)
    return sum(1 for p in mubin_out.rglob("*") if p.is_file())


def write_manifest(out_root: Path, ops_dir: Path, mubin_dir: Path, built_aot: list[str], built_mubin: list[str], extra_ops: list[str]) -> None:
    pkgs = {}
    for p in ("torch", "torch-musa", "mate", "mate-mubin", "tilelang-musa", "apache-tvm-ffi"):
        try:
            pkgs[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            pkgs[p] = None

    so_files = {}
    for p in sorted(ops_dir.rglob("*.so")):
        rel = p.relative_to(ops_dir).as_posix()
        so_files[rel] = {"size": p.stat().st_size, "sha256": sha256_file(p)}

    expected_total = len(built_aot) + len(built_mubin) + len(extra_ops)
    if len(so_files) < expected_total:
        raise RuntimeError(
            f"Incomplete ops output: expected at least {expected_total} .so files "
            f"(aot={len(built_aot)}, mubin={len(built_mubin)}, tilelang={len(extra_ops)}), "
            f"but found {len(so_files)} under {ops_dir}"
        )

    manifest = {
        "schema": 1,
        "kind": "xllm_mate_ops",
        "packages": pkgs,
        "counts": {
            "standard_aot": len(built_aot),
            "gemm_mubin_launchers": len(built_mubin),
            "tilelang_custom_ops": len(extra_ops),
            "total_so_files": len(so_files),
        },
        "standard_aot": sorted(built_aot),
        "gemm_mubin_launchers": sorted(built_mubin),
        "tilelang_custom_ops": sorted(extra_ops),
        "so_files": so_files,
    }
    (out_root / "ops-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, required=True, help="Output root (creates cached_ops/ and mate_mubin/)")
    parser.add_argument("--build-dir", type=Path, required=True, help="Scratch build directory for ninja/generated srcs")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    parser.add_argument("--attention-aot-level", type=int, default=0)
    parser.add_argument("--skip-aot", action="store_true")
    parser.add_argument("--skip-mubin-launchers", action="store_true")
    parser.add_argument("--skip-tilelang", action="store_true")
    args = parser.parse_args()

    ops_dir = args.out_root / "cached_ops"
    mubin_dir = args.out_root / "mate_mubin"
    ops_dir.mkdir(parents=True, exist_ok=True)
    args.build_dir.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    os.environ.setdefault("CCCL_DISABLE_NVFP8_SUPPORT", "1")
    _ensure_gpu_less_musa_shim()

    built_aot: list[str] = []
    built_mubin: list[str] = []
    extra_ops: list[str] = []

    if not args.skip_aot:
        built_aot = build_standard_aot(ops_dir, args.build_dir, args.jobs, args.attention_aot_level)
    if not args.skip_mubin_launchers:
        built_mubin = build_gemm_mubin_launchers(ops_dir, args.build_dir, args.jobs)
    if not args.skip_tilelang:
        extra_ops = build_tilelang_and_alias_ops(ops_dir)

    mubin_count = copy_mate_mubin(mubin_dir)
    print(f"[MUBIN] Copied {mubin_count} files to {mubin_dir}")
    write_manifest(args.out_root, ops_dir, mubin_dir, built_aot, built_mubin, extra_ops)
    print(f"[DONE] MATE ops manifest written to {args.out_root / 'ops-manifest.json'}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
