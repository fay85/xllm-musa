#!/usr/bin/env python3
"""Generate and build Wave 9P fused GateUp+SwiGLU+FP8 and live_m-guarded Down W4A8 kernels
starting from Wave 8 lookup kernel headers.

Usage (inside xllm-runtime:dsv41-vlm-2.9.1.post2-musa5.3.0-py310-v41baked):
    python3 generators/build_w9p_w4a8.py \
      --w8-dir ../src/w4a8_wave8 \
      --out-src-dir ../src/w4a8_wave9p \
      --out-so-dir ../prebuilt/w4a8_wave9p
"""

import argparse
import pathlib
import subprocess
import sys


SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
CUSTOM_ROOT = SCRIPT_DIR.parent


def patch_swiglu_hpp(base_hpp: str) -> str:
    h = base_hpp
    h = h.replace("#include <musa_burst.h>", "#include <musa_burst.h>\n#include <musa_fp8.h>", 1)
    old_args = "    int num_mps    = 0;"
    new_args = "    int num_mps    = 0;\n    float limit    = 7.0f;\n    float inv_scale = 1.0f;"
    assert h.count(old_args) == 1
    h = h.replace(old_args, new_args, 1)

    old_params_tail = "    int scale_k_blocks;"
    new_params_tail = "    int scale_k_blocks;\n    float limit;\n    float inv_scale;"
    assert h.count(old_params_tail) == 1
    h = h.replace(old_params_tail, new_params_tail, 1)

    old_ret = "        scale_k_blocks,\n    };"
    new_ret = "        scale_k_blocks,\n        args.limit,\n        args.inv_scale,\n    };"
    assert h.count(old_ret) == 1
    h = h.replace(old_ret, new_ret, 1)

    ep_start = h.find("  MUTLASS_DEVICE static void epilogue(")
    ep_end = h.find("  template <int ScaleIndex,", ep_start)
    assert ep_start > 0 and ep_end > ep_start
    new_ep = """  MUTLASS_DEVICE static void epilogue(Params const&       params,
                                      AccumTensor const&  rAcc,
                                      WorkTileInfo const& work_tile,
                                      int                 consumer_thread_idx) {
    const uint32_t live_m = static_cast<uint32_t>(__ldg(params.ptr_masked_m + work_tile.G_idx));
    const uint32_t m0 = uint32_t(work_tile.M_idx) * uint32_t(BlockM);
    if (m0 >= live_m) {
      return;
    }
    const uint32_t n0 = uint32_t(work_tile.N_idx) * uint32_t(BlockN);
    const float limit = params.limit;
    const float inv_s = params.inv_scale;
    constexpr float kNegLog2E = -1.44269504088896340736f;
    const int64_t g_off = static_cast<int64_t>(work_tile.G_idx) * get<2>(params.stride_d);
    const int64_t m_stride = get<0>(params.stride_d);
    uint8_t* __restrict__ base_d = reinterpret_cast<uint8_t*>(params.ptr_d) + g_off;

    if constexpr (BlockM == 16) {
      const uint32_t squad = static_cast<uint32_t>(consumer_thread_idx) >> 7;
      const uint32_t lt    = static_cast<uint32_t>(consumer_thread_idx) & 127u;
      const uint32_t row_m = m0 + ((lt >> 3) & 3u) + (((lt >> 5) & 3u) << 2);
      if (row_m >= live_m) {
        return;
      }
      const uint32_t t0 = lt & 7u;
      // Each squad covers 64 input cols = 32 output cols (4 groups of 8!).
      const uint32_t out_n0 = (n0 >> 1) + (squad << 5) + t0;
      uint8_t* __restrict__ row_ptr = base_d + static_cast<int64_t>(row_m) * m_stride + out_n0;

      const float g0 = fminf(float(mutlass::bfloat16_t(rAcc(0))), limit);
      const float u0 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(1)))));
      const float g1 = fminf(float(mutlass::bfloat16_t(rAcc(2))), limit);
      const float u1 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(3)))));
      const float g2 = fminf(float(mutlass::bfloat16_t(rAcc(4))), limit);
      const float u2 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(5)))));
      const float g3 = fminf(float(mutlass::bfloat16_t(rAcc(6))), limit);
      const float u3 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(7)))));
      float4 f4;
      f4.x = fminf(448.0f, fmaxf(-448.0f, (g0 * __frcp_rn(1.0f + exp2f(g0 * kNegLog2E))) * u0 * inv_s));
      f4.y = fminf(448.0f, fmaxf(-448.0f, (g1 * __frcp_rn(1.0f + exp2f(g1 * kNegLog2E))) * u1 * inv_s));
      f4.z = fminf(448.0f, fmaxf(-448.0f, (g2 * __frcp_rn(1.0f + exp2f(g2 * kNegLog2E))) * u2 * inv_s));
      f4.w = fminf(448.0f, fmaxf(-448.0f, (g3 * __frcp_rn(1.0f + exp2f(g3 * kNegLog2E))) * u3 * inv_s));
      const uint32_t packed4 = static_cast<uint32_t>(
          __musa_cvt_float4_to_fp8x4(f4, __MT_SATFINITE, __MT_E4M3));
      row_ptr[0]  = static_cast<uint8_t>(packed4 & 0xFFu);
      row_ptr[8]  = static_cast<uint8_t>((packed4 >> 8) & 0xFFu);
      row_ptr[16] = static_cast<uint8_t>((packed4 >> 16) & 0xFFu);
      row_ptr[24] = static_cast<uint8_t>((packed4 >> 24) & 0xFFu);
      return;
    }

    // BlockM == 32 (SQMMA 32x128 atom, 2 consumer squads, 32 accs/thread = 2 rows x 16 cols)
    const uint32_t squad = static_cast<uint32_t>(consumer_thread_idx) >> 7;
    const uint32_t lt    = static_cast<uint32_t>(consumer_thread_idx) & 127u;
    const uint32_t row_m0 = m0 + ((lt >> 3) & 3u) + (((lt >> 5) & 3u) << 2);
    const uint32_t t0 = lt & 7u;
    const uint32_t out_n0 = (n0 >> 1) + (squad << 6) + t0;
    MUTLASS_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const uint32_t row_m = row_m0 + static_cast<uint32_t>(r * 16);
      if (row_m >= live_m) {
        continue;
      }
      uint8_t* __restrict__ row_ptr = base_d + static_cast<int64_t>(row_m) * m_stride + out_n0;
      const int base_i = r * 16;
      MUTLASS_PRAGMA_UNROLL
      for (int grp = 0; grp < 2; ++grp) {
        const int i = base_i + grp * 8;
        const float g0 = fminf(float(mutlass::bfloat16_t(rAcc(i + 0))), limit);
        const float u0 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(i + 1)))));
        const float g1 = fminf(float(mutlass::bfloat16_t(rAcc(i + 2))), limit);
        const float u1 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(i + 3)))));
        const float g2 = fminf(float(mutlass::bfloat16_t(rAcc(i + 4))), limit);
        const float u2 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(i + 5)))));
        const float g3 = fminf(float(mutlass::bfloat16_t(rAcc(i + 6))), limit);
        const float u3 = fminf(limit, fmaxf(-limit, float(mutlass::bfloat16_t(rAcc(i + 7)))));
        float4 f4;
        f4.x = fminf(448.0f, fmaxf(-448.0f, (g0 * __frcp_rn(1.0f + exp2f(g0 * kNegLog2E))) * u0 * inv_s));
        f4.y = fminf(448.0f, fmaxf(-448.0f, (g1 * __frcp_rn(1.0f + exp2f(g1 * kNegLog2E))) * u1 * inv_s));
        f4.z = fminf(448.0f, fmaxf(-448.0f, (g2 * __frcp_rn(1.0f + exp2f(g2 * kNegLog2E))) * u2 * inv_s));
        f4.w = fminf(448.0f, fmaxf(-448.0f, (g3 * __frcp_rn(1.0f + exp2f(g3 * kNegLog2E))) * u3 * inv_s));
        const uint32_t packed4 = static_cast<uint32_t>(
            __musa_cvt_float4_to_fp8x4(f4, __MT_SATFINITE, __MT_E4M3));
        const int off = grp * 32;
        row_ptr[off + 0]  = static_cast<uint8_t>(packed4 & 0xFFu);
        row_ptr[off + 8]  = static_cast<uint8_t>((packed4 >> 8) & 0xFFu);
        row_ptr[off + 16] = static_cast<uint8_t>((packed4 >> 16) & 0xFFu);
        row_ptr[off + 24] = static_cast<uint8_t>((packed4 >> 24) & 0xFFu);
      }
    }
  }

"""
    return h[:ep_start] + new_ep + h[ep_end:]


def patch_dn_live_m_hpp(base_hpp: str) -> str:
    h = base_hpp
    old_block = """  MUTLASS_DEVICE static void epilogue(Params const&       params,
                                      AccumTensor const&  rAcc,
                                      WorkTileInfo const& work_tile,
                                      int                 consumer_thread_idx) {
    TiledMma tiled_mma;
    auto     thr_mma = tiled_mma.get_thread_slice(consumer_thread_idx);

    auto mD =
        make_tensor(make_gmem_ptr(params.ptr_d), make_shape(params.m, params.n, params.num_groups), params.stride_d);
    auto gD_ = local_tile(mD, make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}), make_coord(_, _, _));
    auto gD  = gD_(_, _, _0{}, int(work_tile.M_idx), int(work_tile.N_idx), int(work_tile.G_idx));

    auto tCgD = thr_mma.partition_C(gD);
    MUTE_STATIC_ASSERT_V(size(rAcc) == size(tCgD));

    const uint32_t m0 = uint32_t(work_tile.M_idx) * uint32_t(BlockM);
    const uint32_t n0 = uint32_t(work_tile.N_idx) * uint32_t(BlockN);
    if (m0 + uint32_t(BlockM) <= uint32_t(params.m) && n0 + uint32_t(BlockN) <= uint32_t(params.n)) {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(rAcc); ++i) {
        tCgD(i) = ElementD(rAcc(i));
      }
    } else {
      auto cD   = make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{}));
      auto tCcD = thr_mma.partition_C(cD);

      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(rAcc); ++i) {
        const auto     coord   = tCcD(i);
        const uint32_t coord_m = m0 + uint32_t(get<0>(coord));
        const uint32_t coord_n = n0 + uint32_t(get<1>(coord));
        if (coord_m < uint32_t(params.m) && coord_n < uint32_t(params.n)) {
          tCgD(i) = ElementD(rAcc(i));
        }
      }
    }
  }"""
    new_block = """  MUTLASS_DEVICE static void epilogue(Params const&       params,
                                      AccumTensor const&  rAcc,
                                      WorkTileInfo const& work_tile,
                                      int                 consumer_thread_idx) {
    const uint32_t live_m = static_cast<uint32_t>(__ldg(params.ptr_masked_m + work_tile.G_idx));
    const uint32_t m0 = uint32_t(work_tile.M_idx) * uint32_t(BlockM);
    if (m0 >= live_m) {
      return;
    }
    const uint32_t n0 = uint32_t(work_tile.N_idx) * uint32_t(BlockN);
    TiledMma tiled_mma;
    auto     thr_mma = tiled_mma.get_thread_slice(consumer_thread_idx);
    auto mD =
        make_tensor(make_gmem_ptr(params.ptr_d), make_shape(params.m, params.n, params.num_groups), params.stride_d);
    auto gD_ = local_tile(mD, make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}), make_coord(_, _, _));
    auto gD  = gD_(_, _, _0{}, int(work_tile.M_idx), int(work_tile.N_idx), int(work_tile.G_idx));
    auto tCgD = thr_mma.partition_C(gD);
    auto cD   = make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{}));
    auto tCcD = thr_mma.partition_C(cD);
    MUTE_STATIC_ASSERT_V(size(rAcc) == size(tCgD));

    if (m0 + uint32_t(BlockM) <= live_m && n0 + uint32_t(BlockN) <= uint32_t(params.n)) {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(rAcc); ++i) {
        tCgD(i) = ElementD(rAcc(i));
      }
    } else {
      MUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < size(rAcc); ++i) {
        const auto     coord   = tCcD(i);
        const uint32_t coord_m = m0 + uint32_t(get<0>(coord));
        const uint32_t coord_n = n0 + uint32_t(get<1>(coord));
        if (coord_m < live_m && coord_n < uint32_t(params.n)) {
          tCgD(i) = ElementD(rAcc(i));
        }
      }
    }
  }"""
    assert old_block in h, "Expected Wave 8 epilogue block not found"
    return h.replace(old_block, new_block, 1)


def patch_swiglu_mu(orig_mu: str) -> str:
    mu = orig_mu
    mu = mu.replace(
        "void mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apertoken(",
        "void mp31_masked_moe_gemm_w4a8_swiglu_fp8(",
    )
    mu = mu.replace(
        "    int num_mps) {",
        "    int num_mps,\n    double limit,\n    double inv_scale) {",
    )
    mu = mu.replace("using ElementD = mutlass::bfloat16_t;", "using ElementD = mutlass::float_e4m3_t;")
    mu = mu.replace(
        "      .num_mps      = launch_num_mps,\n  };",
        "      .num_mps      = launch_num_mps,\n      .limit        = static_cast<float>(limit),\n      .inv_scale    = static_cast<float>(inv_scale),\n  };",
    )
    mu = mu.replace(
        "TVM_FFI_DLL_EXPORT_TYPED_FUNC(mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apertoken, mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apertoken);",
        "TVM_FFI_DLL_EXPORT_TYPED_FUNC(mp31_masked_moe_gemm_w4a8_swiglu_fp8, mp31_masked_moe_gemm_w4a8_swiglu_fp8);",
    )
    return mu


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--w8-dir", type=pathlib.Path, default=CUSTOM_ROOT / "src" / "w4a8_wave8")
    ap.add_argument("--out-src-dir", type=pathlib.Path, default=CUSTOM_ROOT / "src" / "w4a8_wave9p")
    ap.add_argument("--out-so-dir", type=pathlib.Path, default=CUSTOM_ROOT / "prebuilt" / "w4a8_wave9p")
    ap.add_argument("--gen-only", action="store_true", help="Only generate .mu/.hpp sources without invoking mcc")
    args = ap.parse_args()

    gu_variants = [
        ("gu_swiglu_16x256_sB4A2", "16x256_sB4_sA2_lookup"),
        ("gu_swiglu_16x256_s3",    "16x256_s3_lookup"),
        ("gu_swiglu_16x128_s5",    "16x128_s5_lookup"),
        ("gu_swiglu_16x128_s6",    "16x128_s6_lookup"),
        ("gu_swiglu_32x256_s3",    "32x256_s3_lookup"),
    ]
    dn_variants = [
        ("dn_vec_16x256_sB4A2", "16x256_sB4_sA2_lookup"),
        ("dn_vec_16x128_s5",    "16x128_s5_lookup"),
        ("dn_vec_32x256_s3",    "32x256_s3_lookup"),
    ]

    for name, src_name in gu_variants:
        sdir = args.w8_dir / src_name
        vdir = args.out_src_dir / name
        hdir = vdir / "mate/gemm/deep_gemm"
        hdir.mkdir(parents=True, exist_ok=True)
        (hdir / "mp31_scheduler.hpp").write_text((sdir / "mate/gemm/deep_gemm/mp31_scheduler.hpp").read_text())
        (hdir / "mp31_masked_moe_gemm_mixed_dtype.hpp").write_text(
            patch_swiglu_hpp((sdir / "mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp").read_text())
        )
        (vdir / "kernel.mu").write_text(patch_swiglu_mu((sdir / "kernel.mu").read_text()))
        print(f"GENERATED {vdir}")

    for name, src_name in dn_variants:
        sdir = args.w8_dir / src_name
        vdir = args.out_src_dir / name
        hdir = vdir / "mate/gemm/deep_gemm"
        hdir.mkdir(parents=True, exist_ok=True)
        (hdir / "mp31_scheduler.hpp").write_text((sdir / "mate/gemm/deep_gemm/mp31_scheduler.hpp").read_text())
        (hdir / "mp31_masked_moe_gemm_mixed_dtype.hpp").write_text(
            patch_dn_live_m_hpp((sdir / "mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp").read_text())
        )
        (vdir / "kernel.mu").write_text((sdir / "kernel.mu").read_text())
        print(f"GENERATED {vdir}")

    if args.gen_only:
        return 0

    return subprocess.call([
        sys.executable,
        str(CUSTOM_ROOT / "build_custom_kernels.py"),
        "--src-dir", str(args.out_src_dir.parent),
        "--out-dir", str(args.out_so_dir.parent),
        "--filter", "w4a8_wave9p/",
    ])


if __name__ == "__main__":
    raise SystemExit(main())
