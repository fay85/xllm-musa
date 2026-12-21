#!/usr/bin/env python3
"""Generate the 5 dynamic-M (live_m/dynm) Ragged W4A8 MoE kernel source trees.

Transforms the committed masked Wave 9P W4A8 sources under `src/w4a8_wave9p/`
together with MATE's `mp31_scheduler.hpp` into 5 self-contained ragged
`MGroupedContiguous` + device-side `live_m_ptr` source directories under
`src/w4a8_ragged_dynm/`:

  - w10d_rag_gu_16x128_s5_live      (from gu_swiglu_16x128_s5, live-row epilogue)
  - w10d_rag_gu_16x256_sB4A2_live   (from gu_swiglu_16x256_sB4A2, live-row epilogue)
  - w10d_rag_dn_16x256_sB4A2_g1_live (from dn_vec_16x256_sB4A2, force_g=1, live-row epilogue)
  - w9w_rag_gu_32x256_s3_live       (from gu_swiglu_32x256_s3, live-row epilogue)
  - w9w_rag_dn_32x256_s3_dynm       (from dn_vec_32x256_s3, dynm ragged)

Run inside the runtime container on CPU (no GPU needed):
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 \
      tools/musa_deepseek_v41/vlm_wave9p4/custom_kernels/generators/gen_w10d_ragged_dynm.py
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import sys

os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

from mate.jit import env as jenv


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
CUSTOM_KERNELS_DIR = SCRIPT_DIR.parent

VARIANTS: list[tuple[str, str, bool, int | None, bool]] = [
    # (out_name, base_w9p_variant, fused_swiglu, force_g, live_row_epilogue)
    ("w10d_rag_gu_16x128_s5_live", "gu_swiglu_16x128_s5", True, None, True),
    ("w10d_rag_gu_16x256_sB4A2_live", "gu_swiglu_16x256_sB4A2", True, None, True),
    ("w10d_rag_dn_16x256_sB4A2_g1_live", "dn_vec_16x256_sB4A2", False, 1, True),
    ("w9w_rag_gu_32x256_s3_live", "gu_swiglu_32x256_s3", True, None, True),
    ("w9w_rag_dn_32x256_s3_dynm", "dn_vec_32x256_s3", False, None, False),
]


def patch_scheduler_dynm(sched_text: str) -> str:
    old_ctor = """  MUTLASS_DEVICE
  Mp31PersistentTileScheduler(uint32_t       shape_m,
                              uint32_t       shape_n,
                              uint32_t       num_groups_,
                              int32_t const* grouped_layout_,
                              uint32_t /*expected_m*/ = 0)
      : current_iter_(0),
        shape_m_(shape_m),
        num_m_blocks_(mutlass::ceil_div(shape_m, BLOCK_M)),"""
    new_ctor = """  MUTLASS_DEVICE
  Mp31PersistentTileScheduler(uint32_t       shape_m,
                              uint32_t       shape_n,
                              uint32_t       num_groups_,
                              int32_t const* grouped_layout_,
                              uint32_t /*expected_m*/ = 0,
                              int32_t const* live_m_ptr = nullptr)
      : current_iter_(0),
        shape_m_(live_m_ptr ? static_cast<uint32_t>(__ldg(live_m_ptr)) : shape_m),
        num_m_blocks_(mutlass::ceil_div(live_m_ptr ? static_cast<uint32_t>(__ldg(live_m_ptr)) : shape_m, BLOCK_M)),"""
    if old_ctor not in sched_text:
        raise RuntimeError("Mp31PersistentTileScheduler constructor anchor not found in MATE mp31_scheduler.hpp")
    return sched_text.replace(old_ctor, new_ctor, 1)


def generate_variant(
    src_dir: pathlib.Path,
    out_dir: pathlib.Path,
    sched_patched: str,
    fused_swiglu: bool,
    force_g: int | None,
    live_row_epilogue: bool,
) -> pathlib.Path:
    hdir = out_dir / "mate" / "gemm" / "deep_gemm"
    hdir.mkdir(parents=True, exist_ok=True)

    hpp = (src_dir / "mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp").read_text(encoding="utf-8")
    if force_g is not None:
        hpp, nsub = re.subn(
            r"static constexpr uint32_t Num1DBlocksPerSchedulerGroup\s*=\s*\d+;",
            f"static constexpr uint32_t Num1DBlocksPerSchedulerGroup = {force_g};",
            hpp,
        )
        if nsub != 1:
            raise RuntimeError(f"Expected 1 Num1DBlocksPerSchedulerGroup in {src_dir}, got {nsub}")

    hpp = hpp.replace(
        "Mp31PersistentTileScheduler<mate::deep_gemm::GemmType::MGroupedMasked,",
        "Mp31PersistentTileScheduler<mate::deep_gemm::GemmType::MGroupedContiguous,",
        1,
    )
    for old, new in [
        ("make_shape(args.m, args.k, args.num_groups), args.stride_a);", "make_shape(args.m, args.k, 1), args.stride_a);"),
        ("make_shape(args.m, scale_a_k_blocks, args.num_groups), args.stride_scale_a);", "make_shape(args.m, scale_a_k_blocks, 1), args.stride_scale_a);"),
        ("params.tme_a.get_tme_tensor(make_shape(params.m, params.k, params.num_groups))(_, _, group_idx);", "params.tme_a.get_tme_tensor(make_shape(params.m, params.k, 1))(_, _, 0);"),
        ("make_shape(params.m, params.scale_a_k_blocks, params.num_groups))(_, _, group_idx);", "make_shape(params.m, params.scale_a_k_blocks, 1))(_, _, 0);"),
        (
            "make_shape(params.m, params.scale_a_k_blocks, params.num_groups),\n"
            "                               params.stride_scale_a);\n"
            "    auto gScaleA = local_tile(mScaleA(_, _, group_idx),",
            "make_shape(params.m, params.scale_a_k_blocks, 1),\n"
            "                               params.stride_scale_a);\n"
            "    auto gScaleA = local_tile(mScaleA(_, _, 0),",
        ),
        (
            "const uint32_t live_m = static_cast<uint32_t>(__ldg(params.ptr_masked_m + work_tile.G_idx));",
            "const uint32_t live_m = static_cast<uint32_t>(params.m);",
        ),
    ]:
        if old not in hpp:
            raise RuntimeError(f"Missing anchor in {src_dir}: {old[:60]!r}")
        hpp = hpp.replace(old, new, 1)

    if "const int64_t g_off = static_cast<int64_t>(work_tile.G_idx) * get<2>(params.stride_d);" in hpp:
        hpp = hpp.replace(
            "const int64_t g_off = static_cast<int64_t>(work_tile.G_idx) * get<2>(params.stride_d);",
            "const int64_t g_off = 0;",
            1,
        )
    if "make_shape(params.m, params.n, params.num_groups), params.stride_d);" in hpp:
        hpp = hpp.replace(
            "make_shape(params.m, params.n, params.num_groups), params.stride_d);",
            "make_shape(params.m, params.n, 1), params.stride_d);",
            1,
        )
        hpp = hpp.replace(
            "int(work_tile.M_idx), int(work_tile.N_idx), int(work_tile.G_idx));",
            "int(work_tile.M_idx), int(work_tile.N_idx), 0);",
            1,
        )

    if live_row_epilogue:
        if fused_swiglu:
            old_epi = "      if (row_m >= live_m) {"
            new_epi = "      if (row_m >= live_m || __ldg(params.ptr_masked_m + row_m) < 0) {"
            if old_epi not in hpp:
                raise RuntimeError(f"GU epilogue guard missing in {src_dir}")
            hpp = hpp.replace(old_epi, new_epi, 1)
        else:
            old_epi = "    if (m0 >= live_m) {\n      return;\n    }"
            new_epi = (
                "    if (m0 >= live_m) {\n"
                "      return;\n"
                "    }\n"
                "    if constexpr (BlockM == 16) {\n"
                "      const uint32_t lt = static_cast<uint32_t>(consumer_thread_idx) & 127u;\n"
                "      const uint32_t row_m = m0 + ((lt >> 3) & 3u) + (((lt >> 5) & 3u) << 2);\n"
                "      if (row_m >= live_m || __ldg(params.ptr_masked_m + row_m) < 0) {\n"
                "        return;\n"
                "      }\n"
                "    }"
            )
            if old_epi not in hpp:
                raise RuntimeError(f"DN epilogue guard missing in {src_dir}")
            hpp = hpp.replace(old_epi, new_epi, 1)

    wmap_s = hpp.index("    __shared__ uint32_t wave_prefix[97];")
    wmap_e = hpp.index("    auto work_tile = scheduler.initial_work_tile_info();")
    hpp = hpp[:wmap_s] + "    // MGroupedContiguous uses labels + live_m_ptr.\n\n" + hpp[wmap_e:]

    for old, new in [
        (
            "        load(params,\n"
            "             shared_storage,\n"
            "             pipeline_load_a,\n"
            "             pipeline_load_b,\n"
            "             pipe_a_write,\n"
            "             pipe_b_write,\n"
            "             work_tile,\n"
            "             warp_idx_in_squad);",
            "        if (work_tile.is_compute_valid()) {\n"
            "          load(params, shared_storage, pipeline_load_a, pipeline_load_b, pipe_a_write, pipe_b_write, work_tile, warp_idx_in_squad);\n"
            "        }",
        ),
        (
            "        cast(params,\n"
            "             shared_storage,\n"
            "             pipeline_load_a,\n"
            "             pipeline_cast_a,\n"
            "             pipe_a_read,\n"
            "             pipe_cast_a_write,\n"
            "             caster_thread_idx);",
            "        if (work_tile.is_compute_valid()) {\n"
            "          cast(params, shared_storage, pipeline_load_a, pipeline_cast_a, pipe_a_read, pipe_cast_a_write, caster_thread_idx);\n"
            "        }",
        ),
        (
            "        auto rAcc = compute(params,\n"
            "                            shared_storage,\n"
            "                            pipeline_load_b,\n"
            "                            pipeline_cast_a,\n"
            "                            pipe_b_read,\n"
            "                            pipe_b_prefetch,\n"
            "                            pipe_cast_a_read,\n"
            "                            work_tile,\n"
            "                            consumer_thread_idx);\n"
            "        epilogue(params, rAcc, work_tile, consumer_thread_idx);",
            "        if (work_tile.is_compute_valid()) {\n"
            "          auto rAcc = compute(params, shared_storage, pipeline_load_b, pipeline_cast_a, pipe_b_read, pipe_b_prefetch, pipe_cast_a_read, work_tile, consumer_thread_idx);\n"
            "          epilogue(params, rAcc, work_tile, consumer_thread_idx);\n"
            "        }",
        ),
    ]:
        if old not in hpp:
            raise RuntimeError(f"Missing warp-specialized loop anchor in {src_dir}")
        hpp = hpp.replace(old, new, 1)

    hpp = hpp.replace(
        "ptr_masked_m = nullptr;",
        "ptr_masked_m = nullptr;\n    int32_t const*       ptr_live_m = nullptr;",
        1,
    )
    hpp = hpp.replace(
        "ptr_masked_m;",
        "ptr_masked_m;\n    int32_t const*       ptr_live_m;",
        1,
    )
    hpp = hpp.replace(
        "args.ptr_masked_m,",
        "args.ptr_masked_m,\n        args.ptr_live_m,",
        1,
    )
    hpp = hpp.replace(
        "static_cast<uint32_t>(params.expected_m));",
        "static_cast<uint32_t>(params.expected_m),\n                        params.ptr_live_m);",
        1,
    )
    (hdir / "mp31_masked_moe_gemm_mixed_dtype.hpp").write_text(hpp, encoding="utf-8")
    (hdir / "mp31_scheduler.hpp").write_text(sched_patched, encoding="utf-8")

    mu = (src_dir / "kernel.mu").read_text(encoding="utf-8")
    old_dims = """  const int64_t groups = a.size(0);
  const int64_t m      = a.size(1);
  const int64_t k      = a.size(2);
  const int64_t n      = b.size(1);

  auto stride_a = make_stride(a.stride(1), _1{}, a.stride(0));
  auto stride_b = make_stride(b.stride(1) * 2, _1{}, b.stride(0) * 2);


  auto stride_scale_a = make_stride(scale_a.stride(1), _1{}, scale_a.stride(0));

  auto stride_scale_b = make_stride(scale_b.stride(1), _1{}, scale_b.stride(0));
  auto stride_d       = make_stride(d.stride(1), _1{}, d.stride(0));"""
    new_dims = """  const int64_t m      = a.size(0);
  const int64_t k      = a.size(1);
  const int64_t groups = b.size(0);
  const int64_t n      = b.size(1);

  auto stride_a       = make_stride(a.stride(0), _1{}, m * a.stride(0));
  auto stride_b       = make_stride(b.stride(1) * 2, _1{}, b.stride(0) * 2);
  auto stride_scale_a = make_stride(scale_a.stride(0), _1{}, m * scale_a.stride(0));
  auto stride_scale_b = make_stride(scale_b.stride(1), _1{}, scale_b.stride(0));
  auto stride_d       = make_stride(d.stride(0), _1{}, m * d.stride(0));"""
    if old_dims not in mu:
        raise RuntimeError(f"Expected masked dims block not found in {src_dir}/kernel.mu")
    mu = mu.replace(old_dims, new_dims, 1)
    mu = mu.replace("masked_m.data_ptr()", "labels.data_ptr()")
    mu = mu.replace(".expected_m   = expected_m,", ".expected_m   = static_cast<int>(m),")

    if fused_swiglu:
        mu = mu.replace(
            "void mp31_masked_moe_gemm_w4a8_swiglu_fp8(",
            "void mp31_ragged_moe_gemm_w4a8_swiglu_fp8_dynm(",
        )
        mu = mu.replace(
            "ffi::TensorView masked_m,\n    int expected_m,",
            "ffi::TensorView labels,\n    ffi::TensorView live_m,",
        )
        mu = mu.replace(
            "labels.data_ptr()),",
            "labels.data_ptr()),\n      .ptr_live_m   = reinterpret_cast<int32_t const*>(live_m.data_ptr()),",
            1,
        )
        mu = mu.replace(
            "TVM_FFI_DLL_EXPORT_TYPED_FUNC(mp31_masked_moe_gemm_w4a8_swiglu_fp8, mp31_masked_moe_gemm_w4a8_swiglu_fp8);",
            "TVM_FFI_DLL_EXPORT_TYPED_FUNC(mp31_ragged_moe_gemm_w4a8_swiglu_fp8_dynm, mp31_ragged_moe_gemm_w4a8_swiglu_fp8_dynm);",
        )
    else:
        m_exp = re.search(r"TVM_FFI_DLL_EXPORT_TYPED_FUNC\((\w+),\s*(\w+)\)", mu)
        if not m_exp:
            raise RuntimeError(f"TVM_FFI_DLL_EXPORT_TYPED_FUNC not found in {src_dir}/kernel.mu")
        old_fn = m_exp.group(1)
        mu = mu.replace(f"void {old_fn}(", "void mp31_ragged_moe_gemm_w4a8_bf16_dynm(")
        mu = mu.replace(
            "ffi::TensorView masked_m,\n    int expected_m,",
            "ffi::TensorView labels,\n    ffi::TensorView live_m,",
        )
        mu = mu.replace(
            "labels.data_ptr()),",
            "labels.data_ptr()),\n      .ptr_live_m   = reinterpret_cast<int32_t const*>(live_m.data_ptr()),",
            1,
        )
        mu = mu.replace(
            m_exp.group(0),
            "TVM_FFI_DLL_EXPORT_TYPED_FUNC(mp31_ragged_moe_gemm_w4a8_bf16_dynm, mp31_ragged_moe_gemm_w4a8_bf16_dynm)",
        )

    mu_path = out_dir / "kernel.mu"
    mu_path.write_text(mu, encoding="utf-8")
    return mu_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src-w9p",
        type=pathlib.Path,
        default=CUSTOM_KERNELS_DIR / "src" / "w4a8_wave9p",
        help="Input masked Wave 9P source root",
    )
    ap.add_argument(
        "--out-src",
        type=pathlib.Path,
        default=CUSTOM_KERNELS_DIR / "src" / "w4a8_ragged_dynm",
        help="Output dynamic-M ragged source root",
    )
    ap.add_argument(
        "--scheduler-hpp",
        type=pathlib.Path,
        default=pathlib.Path(jenv.MATE_INCLUDE_DIR) / "mate/gemm/deep_gemm/mp31_scheduler.hpp",
        help="Base MATE mp31_scheduler.hpp header to patch",
    )
    args = ap.parse_args()

    sched_patched = patch_scheduler_dynm(args.scheduler_hpp.read_text(encoding="utf-8"))
    for out_name, base_var, fused_swiglu, force_g, live_epi in VARIANTS:
        src_dir = args.src_w9p / base_var
        out_dir = args.out_src / out_name
        mu_p = generate_variant(src_dir, out_dir, sched_patched, fused_swiglu, force_g, live_epi)
        print(f"GENERATED {out_name:36s} -> {mu_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
