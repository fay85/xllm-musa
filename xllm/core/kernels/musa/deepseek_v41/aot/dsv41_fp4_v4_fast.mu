#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>
#include <mutlass/bfloat16.h>
#include <mutlass/float8.h>
#include <mutlass/mutlass.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mute/algorithm/clear.hpp>
#include <mute/tensor.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/musa/base.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

namespace ffi = tvm::ffi;
using namespace mute;

namespace {

constexpr int kTileExpMaxMTiles = 512;
constexpr int kTileExpKGroups   = 72; // 2304 / 32

// Static 36 KB per-device symbol: ZERO musaMalloc, 100% safe even if first call is inside musaStreamBeginCapture!
__device__ uint8_t g_tile_a_exp_dev[kTileExpMaxMTiles * kTileExpKGroups];

static const void* g_last_mid_ptr[16] = {};

bool enabled_by_default(const char* name) {
  const char* value = std::getenv(name);
  return !value || !*value || std::atoi(value) != 0;
}

bool disabled_by_default(const char* name) {
  const char* value = std::getenv(name);
  return value && *value && std::atoi(value) != 0;
}

bool dyn_a2_enabled() {
  static const bool enabled = disabled_by_default("XLLM_DSV41_FP4_V4_DYN_A2");
  return enabled;
}

bool pipe_sqmma_enabled() {
  static const bool enabled =
      enabled_by_default("XLLM_DSV41_FP4_V4_PIPE_SQMMA");
  return enabled;
}

bool transposed_sqmma_enabled() {
  return enabled_by_default("XLLM_DSV41_FP4_V4_TRANSPOSED_SQMMA");
}

bool warp_prefix_enabled() {
  static const bool enabled =
      enabled_by_default("XLLM_DSV41_FP4_V4_WARP_PREFIX");
  return enabled;
}

bool bump_gu_enabled() {
  static const bool enabled = enabled_by_default("XLLM_DSV41_FP4_V4_BUMP_GU");
  return enabled;
}

bool bump_dn_enabled() {
  static const bool enabled = disabled_by_default("XLLM_DSV41_FP4_V4_BUMP_DN");
  return enabled;
}

__global__ void fp4_v4_bump_carveout_192k() {
  extern __shared__ uint8_t smem[];
  if (blockIdx.x == 0x7fffffffu) {
    smem[0] = 0;
  }
}

// 0.875-op/weight ZERO-LUT ZERO-BRANCH EXACT E2M1 -> E4M3FN * 2^-6!
__device__ __forceinline__ void decode_32_e2m1_to_e4m3_fast(const uint4& wp, uint4& ev, uint4& od) {
  ev.x = ((wp.x & 0x08080808u) << 4) | ((wp.x & 0x07070707u) << 2);
  ev.y = ((wp.y & 0x08080808u) << 4) | ((wp.y & 0x07070707u) << 2);
  ev.z = ((wp.z & 0x08080808u) << 4) | ((wp.z & 0x07070707u) << 2);
  ev.w = ((wp.w & 0x08080808u) << 4) | ((wp.w & 0x07070707u) << 2);

  od.x = (wp.x & 0x80808080u) | ((wp.x & 0x70707070u) >> 2);
  od.y = (wp.y & 0x80808080u) | ((wp.y & 0x70707070u) >> 2);
  od.z = (wp.z & 0x80808080u) | ((wp.z & 0x70707070u) >> 2);
  od.w = (wp.w & 0x80808080u) | ((wp.w & 0x70707070u) >> 2);
}

__device__ __forceinline__ void deinterleave_16b(uint4 v, uint2& ev, uint2& od) {
  ev.x = __byte_perm(v.x, v.y, 0x6420u);
  ev.y = __byte_perm(v.z, v.w, 0x6420u);
  od.x = __byte_perm(v.x, v.y, 0x7531u);
  od.y = __byte_perm(v.z, v.w, 0x7531u);
}

struct Fp4V4FastTypes {
  static constexpr int ProdSquads  = 2;
  static constexpr int ConsSquads  = 1;
  static constexpr int BlockM      = 16;
  static constexpr int BlockN      = 64;
  static constexpr int BlockK      = 256;
  static constexpr int Stages      = 2;
  static constexpr int SubG        = BlockK / 32; // 8
  static constexpr int ScaleStride = BlockN + 4;  // 68 -> 0 SMEM bank conflicts
  static constexpr int MaxGroups   = 96;
  static constexpr int MaxMTiles   = kTileExpMaxMTiles; // 512

  using ElementA  = mutlass::float_e4m3_t;
  using ElementB  = mutlass::float_e4m3_t;
  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using SqmmaOp   = MP31_16x64x32_F32E4M3E4M3_SS<
      TCE::Major::K, TCE::Major::K, MP31::SQMMA::ScaleIn::One, MP31::SQMMA::ScaleIn::One>;
  using AtomLayout = decltype(make_layout(Shape<_1, _1, _1>{}, LayoutRight{}));
  using TiledMma   = decltype(make_tiled_mma(SqmmaOp{}, AtomLayout{}));

  using SmemLayoutAtomA = decltype(
      mutlass::gemm::collective::detail::ss_smem_selector_A<TCE::Major::K, ElementA, SqmmaOp, TileShape>());
  using SmemLayoutAtomB = decltype(
      mutlass::gemm::collective::detail::ss_smem_selector_B<TCE::Major::K, ElementB, SqmmaOp, TileShape>());
  using SmemLayoutA = decltype(tile_to_shape(SmemLayoutAtomA{}, make_shape(Int<BlockM>{}, Int<BlockK>{}, Int<Stages>{})));
  using SmemLayoutB = decltype(tile_to_shape(SmemLayoutAtomB{}, make_shape(Int<BlockN>{}, Int<BlockK>{}, Int<Stages>{})));

  static constexpr size_t BytesA     = (cosize_v<SmemLayoutA> + 255) & ~size_t(255); // 8192
  static constexpr size_t BytesB     = (cosize_v<SmemLayoutB> + 255) & ~size_t(255); // 32768
  static constexpr size_t BytesScale = ((size_t(Stages) * SubG * ScaleStride * sizeof(float)) + 255) & ~size_t(255); // 4352
  static constexpr size_t MetaOff    = BytesA + BytesB + BytesScale; // 45312
  static constexpr size_t WarpMaxOff = MetaOff + 1424;
  static constexpr size_t SmemBytes  = MetaOff + 1536;               // 46848 (4 CTAs/MP = 183 KB <= 192 KB!)
};

// Keep the full prefix even when only the first MaxMTiles owners fit.
__device__ __forceinline__ void prepare_expert_tiles(const int32_t* counts,
                                                     int32_t num_groups,
                                                     int32_t cap,
                                                     bool warp_prefix,
                                                     uint16_t* s_counts,
                                                     uint16_t* s_prefix,
                                                     uint16_t* s_owners) {
  using T = Fp4V4FastTypes;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < num_groups && tid < T::MaxGroups) {
    const int32_t live = __ldg(counts + tid);
    s_counts[tid] = static_cast<uint16_t>(min(max(live, 0), cap));
  }
  if (tid == 0) {
    s_prefix[0] = 0;
  }
  __syncthreads();

  if (warp_prefix && tid < 32) {
    uint32_t base_off = 0;
    for (int32_t base = 0; base < num_groups; base += 32) {
      const int32_t g = base + tid;
      const uint32_t live = g < num_groups ? s_counts[g] : 0;
      const uint32_t tiles = (live + T::BlockM - 1u) / T::BlockM;
      uint32_t scan = tiles;
#pragma unroll
      for (int32_t delta = 1; delta < 32; delta <<= 1) {
        const uint32_t prior = __shfl_up_sync(0xffffffffu, scan, delta);
        if (tid >= delta) {
          scan += prior;
        }
      }
      const uint32_t end = base_off + scan;
      base_off = __shfl_sync(0xffffffffu, end, 31);
      if (g < num_groups) {
        s_prefix[g + 1] = static_cast<uint16_t>(end);
        for (uint32_t t = end - tiles; t < end && t < T::MaxMTiles; ++t) {
          s_owners[t] = static_cast<uint16_t>(g);
        }
      }
    }
  } else if (tid == 0) {
    uint32_t start = 0;
    for (int32_t g = 0; g < num_groups; ++g) {
      const uint32_t tiles = (s_counts[g] + T::BlockM - 1u) / T::BlockM;
      const uint32_t end = start + tiles;
      for (uint32_t t = start; t < end && t < T::MaxMTiles; ++t) {
        s_owners[t] = static_cast<uint16_t>(g);
      }
      s_prefix[g + 1] = static_cast<uint16_t>(end);
      start = end;
    }
  }
  __syncthreads();
}

// Consume one 256-wide stage. Each SQMMA writes an independent K=32 result.
template <bool PipeSqmma, class FragmentA, class FragmentB>
__device__ __forceinline__ void accumulate_sqmma_groups(
    Fp4V4FastTypes::TiledMma& tiled_mma,
    FragmentA& a,
    FragmentB& b,
    int32_t stage,
    const float* scales,
    bool thr_live,
    float (&acc)[8]) {
  using T = Fp4V4FastTypes;
  auto issue = [&](int32_t g, auto& tmp) {
    mute::gemm(tiled_mma, a(_, _, g, stage), b(_, _, g, stage), tmp);
    ::mate::warpsquad_commit_batch();
  };
  auto accumulate = [&](int32_t g, const auto& tmp) {
    if (thr_live) {
      const float* sp = scales + g * T::ScaleStride;
#pragma unroll
      for (int32_t i = 0; i < 8; ++i) {
        acc[i] = fmaf(tmp(i), sp[i * 8], acc[i]);
      }
    }
  };

  auto tmp0 = partition_fragment_C(tiled_mma, take<0, 2>(T::TileShape{}));
  if constexpr (PipeSqmma) {
    static_assert(T::SubG % 2 == 0, "Last group must use tmp1");
    auto tmp1 = partition_fragment_C(tiled_mma, take<0, 2>(T::TileShape{}));
    issue(/*g=*/0, tmp0);
#pragma unroll
    for (int32_t g = 1; g < T::SubG; ++g) {
      issue(g, (g & 1) ? tmp1 : tmp0);
      ::mate::warpsquad_wait<1>();
      // Only g may still be pending. Retire g-1 before reusing its fragment.
      accumulate(g - 1, (g & 1) ? tmp0 : tmp1);
    }
    ::mate::warpsquad_wait<0>();
    accumulate(T::SubG - 1, tmp1);
  } else {
#pragma unroll
    for (int32_t g = 0; g < T::SubG; ++g) {
      issue(g, tmp0);
      ::mate::warpsquad_wait<0>();
      accumulate(g, tmp0);
    }
  }
}

// ================= FUSED GATE+UP + CLAMPED SWIGLU + 16x32 UE8M0 DYNAMIC FP8 QUANT =================
template <bool UseTileExp, bool PipeSqmma>
__global__ void __launch_bounds__(384, 4) fp4_v4_gu_swiglu_kernel(
    const mutlass::float_e4m3_t* __restrict__ a_fp8,  // [E, cap, 5120]
    const float* __restrict__ scale_a,     // [E, cap] / [E, cap, 1] OR [1]
    const uint8_t* __restrict__ w_packed,  // [E, 4608, 2560] blk8 MXFP4
    const uint8_t* __restrict__ w_scale,  // [E, 4608, 160]  blk8 res_e8m0 / raw
    const float* __restrict__ w_epi,      // [E, 4608] optional blk8 scale
    mutlass::float_e4m3_t* __restrict__ out_fp8,  // [E, cap, 2304]
    const int32_t* __restrict__ counts,           // [E]
    int num_groups,
    int cap,
    int const_scale_a,
    int has_epi,
    bool warp_prefix,
    float limit,
    float inv_down_scale) {
  using T = Fp4V4FastTypes;
  constexpr int K_DIM        = 5120;
  constexpr int N_DIM        = 4608;
  constexpr int I_DIM        = 2304;
  constexpr int BlockM       = T::BlockM;
  constexpr int BlockN       = T::BlockN; // 64
  constexpr int BlockK       = T::BlockK; // 256
  constexpr int kKBlocks     = K_DIM / BlockK; // 20
  constexpr int kSubG        = T::SubG;        // 8
  constexpr int kNBlocks     = N_DIM / BlockN; // 72
  constexpr int kGroupsK     = K_DIM / 32;     // 160
  constexpr int kProdThreads = T::ProdSquads * 128; // 256
  constexpr int kScaleStride = T::ScaleStride;      // 68

  extern __shared__ uint8_t dyn_smem[];
  auto* smem_a_buf   = reinterpret_cast<typename T::ElementA*>(dyn_smem);
  auto* smem_b_buf   = reinterpret_cast<typename T::ElementB*>(dyn_smem + T::BytesA);
  float* sScale      = reinterpret_cast<float*>(dyn_smem + T::BytesA + T::BytesB);
  uint16_t* s_prefix = reinterpret_cast<uint16_t*>(dyn_smem + T::MetaOff);
  uint16_t* s_owners = s_prefix + (T::MaxGroups + 1);
  uint16_t* s_counts = s_owners + T::MaxMTiles;
  float* s_warp_max  = reinterpret_cast<float*>(dyn_smem + T::WarpMaxOff);

  using Pipe = mutlass::Mp31PipelineAsyncWarpSpecialized<T::Stages, 2>;
  constexpr uint32_t kConsBarId = Pipe::NumBarriers + 1;
  mutlass::arch::allocate_async_barriers(UseTileExp ? (Pipe::NumBarriers + 2) : (Pipe::NumBarriers + 1));
  typename Pipe::Params pipe_params;
  pipe_params.producer_arv_count = T::ProdSquads * 4;
  pipe_params.consumer_arv_count = T::ConsSquads * 4;
  Pipe pipe(pipe_params, 0);
  if constexpr (UseTileExp) {
    if (mutlass::canonical_warp_idx() == 0) {
      mutlass::arch::AsyncBarrier::init(kConsBarId, T::ConsSquads * 4, 0);
    }
  }

  const int tid       = int(threadIdx.x);
  const int squad_idx = mutlass::canonical_warp_squad_idx();

  prepare_expert_tiles(
      counts, num_groups, cap, warp_prefix, s_counts, s_prefix, s_owners);
  const uint32_t total_m_tiles = s_prefix[num_groups];
  const uint32_t total_tiles   = total_m_tiles * uint32_t(kNBlocks);
  if (total_tiles == 0) return;

  Tensor sA = make_tensor(make_smem_ptr(smem_a_buf), typename T::SmemLayoutA{});
  Tensor sB = make_tensor(make_smem_ptr(smem_b_buf), typename T::SmemLayoutB{});

  if (squad_idx < T::ProdSquads) {
    const int ptid = tid;
    constexpr int kRowsPerWave = kProdThreads / kSubG; // 32
    constexpr int kRowStrideU4 = kRowsPerWave * (K_DIM / 32); // 5120
    constexpr int kRowStrideSc = kRowsPerWave * kGroupsK;     // 5120
    const int k_g   = ptid & 7;
    const int n_th0 = ptid >> 3; // 0..31
    const int m_a   = ptid >> 3; // 0..15 for ptid < 128
    const int k_ga  = ptid & 7;

    uint8_t* sB_mut = reinterpret_cast<uint8_t*>(smem_b_buf);
    uint8_t* sA_mut = reinterpret_cast<uint8_t*>(smem_a_buf);
    const uint32_t sB_st_stride = uint32_t(reinterpret_cast<uint8_t*>(&sB(0, 0, 1)) - sB_mut);
    const uint32_t sA_st_stride = uint32_t(reinterpret_cast<uint8_t*>(&sA(0, 0, 1)) - sA_mut);
    const uint32_t b_ev0 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0,                k_g * 32,      0)) - sB_mut);
    const uint32_t b_od0 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0,                k_g * 32 + 16, 0)) - sB_mut);
    const uint32_t b_ev1 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0 + kRowsPerWave, k_g * 32,      0)) - sB_mut);
    const uint32_t b_od1 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0 + kRowsPerWave, k_g * 32 + 16, 0)) - sB_mut);
    uint32_t a_ev = 0, a_od = 0;
    if (ptid < 128) {
      a_ev = uint32_t(reinterpret_cast<uint8_t*>(&sA(m_a, k_ga * 32,      0)) - sA_mut);
      a_od = uint32_t(reinterpret_cast<uint8_t*>(&sA(m_a, k_ga * 32 + 16, 0)) - sA_mut);
    }

    auto write_state = mutlass::make_producer_start_state_warpspecialized<Pipe>();

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      const uint32_t m_tile = tile_id / uint32_t(kNBlocks);
      const uint32_t n_blk  = tile_id - m_tile * uint32_t(kNBlocks);
      const uint32_t e      = (m_tile < uint32_t(T::MaxMTiles)) ? uint32_t(s_owners[m_tile]) : 0u;
      const int m0          = int(m_tile - uint32_t(s_prefix[e])) * BlockM;
      const int live_m      = int(s_counts[e]);
      if (m0 >= live_m) continue;

      const int n0 = int(n_blk) * BlockN;
      const uint4* w_base = reinterpret_cast<const uint4*>(
          w_packed + int64_t(e) * N_DIM * (K_DIM / 2) + int64_t(n0 + n_th0) * (K_DIM / 2)) + k_g;
      const uint8_t* sc_base = w_scale + int64_t(e) * N_DIM * kGroupsK + int64_t(n0 + n_th0) * kGroupsK + k_g;

      const bool a_valid = (ptid < 128) && (m0 + m_a < live_m);
      const uint4* a_ptr = a_valid
          ? reinterpret_cast<const uint4*>(a_fp8 + (int64_t(e) * cap + m0 + m_a) * K_DIM) + k_ga * 2
          : nullptr;

#pragma unroll 1
      for (int kb = 0; kb < kKBlocks; ++kb) {
        const uint4*   w_kb  = w_base  + kb * kSubG;
        const uint8_t* sc_kb = sc_base + kb * kSubG;
        uint4   wp0 = __ldg(w_kb);
        uint8_t rs0 = __ldg(sc_kb);
        uint4   wp1 = __ldg(w_kb  + kRowStrideU4);
        uint8_t rs1 = __ldg(sc_kb + kRowStrideSc);
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
        if (a_valid) {
          a0 = __ldg(a_ptr + kb * 16 + 0);
          a1 = __ldg(a_ptr + kb * 16 + 1);
        }

        pipe.producer_acquire(write_state);
        const int st = int(write_state.index());

        if (ptid < 128) {
          uint8_t* sA_st = sA_mut + uint32_t(st) * sA_st_stride;
          if (a_valid) {
            uint2 ev0, od0, ev1, od1;
            deinterleave_16b(a0, ev0, od0);
            deinterleave_16b(a1, ev1, od1);
            *reinterpret_cast<uint4*>(sA_st + a_ev) = make_uint4(ev0.x, ev0.y, ev1.x, ev1.y);
            *reinterpret_cast<uint4*>(sA_st + a_od) = make_uint4(od0.x, od0.y, od1.x, od1.y);
          } else if (kb < T::Stages) {
            *reinterpret_cast<uint4*>(sA_st + a_ev) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sA_st + a_od) = make_uint4(0, 0, 0, 0);
          }
        }

        uint8_t* sB_st  = sB_mut + uint32_t(st) * sB_st_stride;
        float* sSc_st_g = sScale + (st * kSubG + k_g) * kScaleStride;

        uint4 ev0, od0, ev1, od1;
        decode_32_e2m1_to_e4m3_fast(wp0, ev0, od0);
        *reinterpret_cast<uint4*>(sB_st + b_ev0) = ev0;
        *reinterpret_cast<uint4*>(sB_st + b_od0) = od0;
        sSc_st_g[n_th0] = __uint_as_float((uint32_t(rs0) + 6u) << 23);

        decode_32_e2m1_to_e4m3_fast(wp1, ev1, od1);
        *reinterpret_cast<uint4*>(sB_st + b_ev1) = ev1;
        *reinterpret_cast<uint4*>(sB_st + b_od1) = od1;
        sSc_st_g[n_th0 + kRowsPerWave] = __uint_as_float((uint32_t(rs1) + 6u) << 23);

        __syncwarp();
        pipe.producer_commit(write_state);
        ++write_state;
      }
    }
    return;
  }

  // ================= CONSUMER (128 threads = 1 squad) =================
  const int ctid = tid - kProdThreads;
  typename T::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(ctid);
  Tensor tCsA  = thr_mma.partition_A(sA);
  Tensor tCsB  = thr_mma.partition_B(sB);
  Tensor tCrA  = thr_mma.make_fragment_A(tCsA);
  Tensor tCrB  = thr_mma.make_fragment_B(tCsB);
  tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;

  const uint32_t lt       = static_cast<uint32_t>(ctid) & 127u;
  const uint32_t row_m_in = ((lt >> 3) & 3u) + (((lt >> 5) & 3u) << 2);
  const uint32_t col_t0   = lt & 7u;
  const int cwarp         = ctid >> 5;
  const int clane         = ctid & 31;

  typename Pipe::PipelineState read_state;
  int wb = 0;

  for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
    __musa_loop_transparent_outermost();
#endif
    const uint32_t m_tile = tile_id / uint32_t(kNBlocks);
    const uint32_t n_blk  = tile_id - m_tile * uint32_t(kNBlocks);
    const uint32_t e      = (m_tile < uint32_t(T::MaxMTiles)) ? uint32_t(s_owners[m_tile]) : 0u;
    const int m0          = int(m_tile - uint32_t(s_prefix[e])) * BlockM;
    const int live_m      = int(s_counts[e]);
    if (m0 >= live_m) continue;

    const bool thr_live = (m0 + int(row_m_in)) < live_m;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int32_t kb = 0; kb < kKBlocks; ++kb) {
      pipe.consumer_wait(read_state);
      const int32_t st = static_cast<int32_t>(read_state.index());
      const float* scales = sScale + st * kSubG * kScaleStride + col_t0;
      accumulate_sqmma_groups<PipeSqmma>(
          tiled_mma, tCrA, tCrB, st, scales, thr_live, acc);
      __syncwarp();
      pipe.consumer_release(read_state);
      ++read_state;
    }

    if constexpr (!UseTileExp) {
      if (thr_live) {
        const uint32_t row_m  = uint32_t(m0) + row_m_in;
        const uint32_t out_c0 = uint32_t(n_blk) * 32u + col_t0;
        const float    sa     = const_scale_a ? __ldg(scale_a) : __ldg(scale_a + int64_t(e) * cap + int64_t(row_m));
        const float*   epi_r  = has_epi ? (w_epi + int64_t(e) * N_DIM + uint32_t(n_blk) * BlockN + col_t0) : nullptr;
        mutlass::float_e4m3_t* out_r = out_fp8 + (int64_t(e) * cap + int64_t(row_m)) * I_DIM + out_c0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float sg = has_epi ? (sa * __ldg(epi_r + (2 * j)     * 8)) : sa;
          const float su = has_epi ? (sa * __ldg(epi_r + (2 * j + 1) * 8)) : sa;
          float gv = __bfloat162float(__float2bfloat16_rn(acc[2 * j]     * sg));
          float uv = __bfloat162float(__float2bfloat16_rn(acc[2 * j + 1] * su));
          if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
          }
          float act = __bfloat162float(__float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv));
          float q   = fminf(fmaxf(act * inv_down_scale, -448.0f), 448.0f);
          out_r[j * 8] = mutlass::float_e4m3_t(q);
        }
      }
    } else {
      float acts[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const uint32_t row_m  = uint32_t(m0) + row_m_in;
      const uint32_t out_c0 = uint32_t(n_blk) * 32u + col_t0;
      if (thr_live) {
        const float  sa    = const_scale_a ? __ldg(scale_a) : __ldg(scale_a + int64_t(e) * cap + int64_t(row_m));
        const float* epi_r = has_epi ? (w_epi + int64_t(e) * N_DIM + uint32_t(n_blk) * BlockN + col_t0) : nullptr;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float sg = has_epi ? (sa * __ldg(epi_r + (2 * j)     * 8)) : sa;
          const float su = has_epi ? (sa * __ldg(epi_r + (2 * j + 1) * 8)) : sa;
          float gv = __bfloat162float(__float2bfloat16_rn(acc[2 * j]     * sg));
          float uv = __bfloat162float(__float2bfloat16_rn(acc[2 * j + 1] * su));
          if (limit > 0.0f) {
            gv = fminf(gv, limit);
            uv = fminf(fmaxf(uv, -limit), limit);
          }
          acts[j] = __bfloat162float(__float2bfloat16_rn((gv / (1.0f + __expf(-gv))) * uv));
        }
      }

      const int rows_in_tile = live_m - m0;
      if (rows_in_tile > 4 || cwarp == 0) {
        float amax = fmaxf(fmaxf(fabsf(acts[0]), fabsf(acts[1])), fmaxf(fabsf(acts[2]), fabsf(acts[3])));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        if (rows_in_tile > 4) {
          volatile float* swm = reinterpret_cast<volatile float*>(s_warp_max + wb * 4);
          if (clane == 0) swm[cwarp] = amax;
          __syncwarp();
          mutlass::arch::AsyncBarrier::sync(kConsBarId);
          amax = fmaxf(fmaxf(swm[0], swm[1]), fmaxf(swm[2], swm[3]));
          wb ^= 1;
        }

        uint32_t a_exp = 121u;
        float inv_sc   = 0.0f;
        if (amax > 0.0f) {
          float raw      = amax * (1.0f / 448.0f);
          uint32_t bits  = __float_as_uint(raw);
          int32_t exp_u  = int32_t((bits >> 23) & 0xffu) + (((bits & 0x7fffffu) != 0u) ? 1 : 0);
          if (exp_u < 64)  exp_u = 64;
          if (exp_u > 190) exp_u = 190;
          a_exp  = uint32_t(exp_u);
          inv_sc = __uint_as_float(uint32_t(254 - exp_u) << 23);
        }

        if (ctid == 0) {
          g_tile_a_exp_dev[m_tile * uint32_t(kNBlocks) + n_blk] = uint8_t(a_exp);
        }

        if (thr_live) {
          mutlass::float_e4m3_t* out_r = out_fp8 + (int64_t(e) * cap + int64_t(row_m)) * I_DIM + out_c0;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float q = fminf(fmaxf(acts[j] * inv_sc, -448.0f), 448.0f);
            out_r[j * 8] = mutlass::float_e4m3_t(q);
          }
        }
      }
    }
  }
}

// ================= BRANCHLESS STATIC-SYMBOL ZERO-CONSUMER-OVERHEAD FUSED DOWN GEMM =================
template <bool UseTileExp, bool PipeSqmma>
__global__ void __launch_bounds__(384, 4) fp4_v4_dn_kernel(
    const mutlass::float_e4m3_t* __restrict__ a_fp8,  // [E, cap, 2304]
    const float* __restrict__ scale_a,     // Unused with tile exponents
    const uint8_t* __restrict__ w_packed,  // [E, 5120, 1152] MXFP4
    const uint8_t* __restrict__ w_scale,   // [E, 5120, 72]   res_e8m0 / raw
    const float* __restrict__ w_epi,       // [E, 5120] optional epilogue scale
    __mt_bfloat16* __restrict__ out_bf16,  // [E, cap, 5120]
    const int32_t* __restrict__ counts,    // [E]
    int num_groups,
    int cap,
    int const_scale_a,
    int has_epi,
    bool warp_prefix) {
  using T = Fp4V4FastTypes;
  constexpr int K_DIM        = 2304;
  constexpr int N_DIM        = 5120;
  constexpr int BlockM       = T::BlockM;
  constexpr int BlockN       = T::BlockN; // 64
  constexpr int BlockK       = T::BlockK; // 256
  constexpr int kKBlocks     = K_DIM / BlockK; // 9
  constexpr int kSubG        = T::SubG;        // 8
  constexpr int kNBlocks     = N_DIM / BlockN; // 80
  constexpr int kGroupsK     = K_DIM / 32;     // 72
  constexpr int kProdThreads = T::ProdSquads * 128; // 256
  constexpr int kScaleStride = T::ScaleStride;      // 68

  extern __shared__ uint8_t dyn_smem[];
  auto* smem_a_buf   = reinterpret_cast<typename T::ElementA*>(dyn_smem);
  auto* smem_b_buf   = reinterpret_cast<typename T::ElementB*>(dyn_smem + T::BytesA);
  float* sScale      = reinterpret_cast<float*>(dyn_smem + T::BytesA + T::BytesB);
  uint16_t* s_prefix = reinterpret_cast<uint16_t*>(dyn_smem + T::MetaOff);
  uint16_t* s_owners = s_prefix + (T::MaxGroups + 1);
  uint16_t* s_counts = s_owners + T::MaxMTiles;

  using Pipe = mutlass::Mp31PipelineAsyncWarpSpecialized<T::Stages, 2>;
  mutlass::arch::allocate_async_barriers(Pipe::NumBarriers + 1);
  typename Pipe::Params pipe_params;
  pipe_params.producer_arv_count = T::ProdSquads * 4;
  pipe_params.consumer_arv_count = T::ConsSquads * 4;
  Pipe pipe(pipe_params, 0);

  const int tid       = int(threadIdx.x);
  const int squad_idx = mutlass::canonical_warp_squad_idx();

  prepare_expert_tiles(
      counts, num_groups, cap, warp_prefix, s_counts, s_prefix, s_owners);
  const uint32_t total_m_tiles = s_prefix[num_groups];
  const uint32_t total_tiles   = total_m_tiles * uint32_t(kNBlocks);
  if (total_tiles == 0) return;

  Tensor sA = make_tensor(make_smem_ptr(smem_a_buf), typename T::SmemLayoutA{});
  Tensor sB = make_tensor(make_smem_ptr(smem_b_buf), typename T::SmemLayoutB{});

  if (squad_idx < T::ProdSquads) {
    const int ptid = tid;
    constexpr int kRowsPerWave = kProdThreads / kSubG; // 32
    constexpr int kRowStrideU4 = kRowsPerWave * (K_DIM / 32);
    constexpr int kRowStrideSc = kRowsPerWave * kGroupsK;
    const int k_g   = ptid & 7;
    const int n_th0 = ptid >> 3; // 0..31
    const int m_a   = ptid >> 3; // 0..15 for ptid < 128
    const int k_ga  = ptid & 7;
    const int plane = ptid & 31;

    uint8_t* sB_mut = reinterpret_cast<uint8_t*>(smem_b_buf);
    uint8_t* sA_mut = reinterpret_cast<uint8_t*>(smem_a_buf);
    const uint32_t sB_st_stride = uint32_t(reinterpret_cast<uint8_t*>(&sB(0, 0, 1)) - sB_mut);
    const uint32_t sA_st_stride = uint32_t(reinterpret_cast<uint8_t*>(&sA(0, 0, 1)) - sA_mut);
    const uint32_t b_ev0 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0,                k_g * 32,      0)) - sB_mut);
    const uint32_t b_od0 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0,                k_g * 32 + 16, 0)) - sB_mut);
    const uint32_t b_ev1 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0 + kRowsPerWave, k_g * 32,      0)) - sB_mut);
    const uint32_t b_od1 = uint32_t(reinterpret_cast<uint8_t*>(&sB(n_th0 + kRowsPerWave, k_g * 32 + 16, 0)) - sB_mut);
    uint32_t a_ev = 0, a_od = 0;
    if (ptid < 128) {
      a_ev = uint32_t(reinterpret_cast<uint8_t*>(&sA(m_a, k_ga * 32,      0)) - sA_mut);
      a_od = uint32_t(reinterpret_cast<uint8_t*>(&sA(m_a, k_ga * 32 + 16, 0)) - sA_mut);
    }

    auto write_state = mutlass::make_producer_start_state_warpspecialized<Pipe>();

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      const uint32_t m_tile = tile_id / uint32_t(kNBlocks);
      const uint32_t n_blk  = tile_id - m_tile * uint32_t(kNBlocks);
      const uint32_t e      = (m_tile < uint32_t(T::MaxMTiles)) ? uint32_t(s_owners[m_tile]) : 0u;
      const int m0          = int(m_tile - uint32_t(s_prefix[e])) * BlockM;
      const int live_m      = int(s_counts[e]);
      if (m0 >= live_m) continue;

      const int n0 = int(n_blk) * BlockN;
      const uint4* w_base = reinterpret_cast<const uint4*>(
          w_packed + int64_t(e) * N_DIM * (K_DIM / 2) + int64_t(n0 + n_th0) * (K_DIM / 2)) + k_g;
      const uint8_t* sc_base = w_scale + int64_t(e) * N_DIM * kGroupsK + int64_t(n0 + n_th0) * kGroupsK + k_g;

      const bool a_valid = (ptid < 128) && (m0 + m_a < live_m);
      const uint4* a_ptr = a_valid
          ? reinterpret_cast<const uint4*>(a_fp8 + (int64_t(e) * cap + m0 + m_a) * K_DIM) + k_ga * 2
          : nullptr;

#pragma unroll 1
      for (int kb = 0; kb < kKBlocks; ++kb) {
        const uint4*   w_kb  = w_base  + kb * kSubG;
        const uint8_t* sc_kb = sc_base + kb * kSubG;
        uint4   wp0 = __ldg(w_kb);
        uint8_t rs0 = __ldg(sc_kb);
        uint4   wp1 = __ldg(w_kb  + kRowStrideU4);
        uint8_t rs1 = __ldg(sc_kb + kRowStrideSc);
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = make_uint4(0, 0, 0, 0);
        if (a_valid) {
          a0 = __ldg(a_ptr + kb * 16 + 0);
          a1 = __ldg(a_ptr + kb * 16 + 1);
        }

        pipe.producer_acquire(write_state);
        const int st = int(write_state.index());

        if (ptid < 128) {
          uint8_t* sA_st = sA_mut + uint32_t(st) * sA_st_stride;
          if (a_valid) {
            uint2 ev0, od0, ev1, od1;
            deinterleave_16b(a0, ev0, od0);
            deinterleave_16b(a1, ev1, od1);
            *reinterpret_cast<uint4*>(sA_st + a_ev) = make_uint4(ev0.x, ev0.y, ev1.x, ev1.y);
            *reinterpret_cast<uint4*>(sA_st + a_od) = make_uint4(od0.x, od0.y, od1.x, od1.y);
          } else if (kb < T::Stages) {
            *reinterpret_cast<uint4*>(sA_st + a_ev) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sA_st + a_od) = make_uint4(0, 0, 0, 0);
          }
        }

        // Direct branchless L1-resident load hidden behind decode_32 + sB stores (~14 us faster than warp-shuffle!)
        uint32_t eb = 6u;
        if constexpr (UseTileExp) {
          eb = uint32_t(__ldg(g_tile_a_exp_dev + m_tile * uint32_t(kGroupsK) + kb * kSubG + k_g)) - 121u;
        }

        uint8_t* sB_st  = sB_mut + uint32_t(st) * sB_st_stride;
        float* sSc_st_g = sScale + (st * kSubG + k_g) * kScaleStride;

        uint4 ev0, od0, ev1, od1;
        decode_32_e2m1_to_e4m3_fast(wp0, ev0, od0);
        *reinterpret_cast<uint4*>(sB_st + b_ev0) = ev0;
        *reinterpret_cast<uint4*>(sB_st + b_od0) = od0;
        decode_32_e2m1_to_e4m3_fast(wp1, ev1, od1);
        *reinterpret_cast<uint4*>(sB_st + b_ev1) = ev1;
        *reinterpret_cast<uint4*>(sB_st + b_od1) = od1;

        sSc_st_g[n_th0]                = __uint_as_float((uint32_t(rs0) + eb) << 23);
        sSc_st_g[n_th0 + kRowsPerWave] = __uint_as_float((uint32_t(rs1) + eb) << 23);

        __syncwarp();
        pipe.producer_commit(write_state);
        ++write_state;
      }
    }
    return;
  }

  // ================= CONSUMER (128 threads = 1 squad) =================
  const int ctid = tid - kProdThreads;
  typename T::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(ctid);
  Tensor tCsA  = thr_mma.partition_A(sA);
  Tensor tCsB  = thr_mma.partition_B(sB);
  Tensor tCrA  = thr_mma.make_fragment_A(tCsA);
  Tensor tCrB  = thr_mma.make_fragment_B(tCsB);
  tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;

  const uint32_t lt       = static_cast<uint32_t>(ctid) & 127u;
  const uint32_t row_m_in = ((lt >> 3) & 3u) + (((lt >> 5) & 3u) << 2);
  const uint32_t col_t0   = lt & 7u;

  typename Pipe::PipelineState read_state;

  for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
    __musa_loop_transparent_outermost();
#endif
    const uint32_t m_tile = tile_id / uint32_t(kNBlocks);
    const uint32_t n_blk  = tile_id - m_tile * uint32_t(kNBlocks);
    const uint32_t e      = (m_tile < uint32_t(T::MaxMTiles)) ? uint32_t(s_owners[m_tile]) : 0u;
    const int m0          = int(m_tile - uint32_t(s_prefix[e])) * BlockM;
    const int live_m      = int(s_counts[e]);
    if (m0 >= live_m) continue;

    const int  n0       = int(n_blk) * BlockN;
    const bool thr_live = (m0 + int(row_m_in)) < live_m;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
    for (int32_t kb = 0; kb < kKBlocks; ++kb) {
      pipe.consumer_wait(read_state);
      const int32_t st = static_cast<int32_t>(read_state.index());
      const float* scales = sScale + st * kSubG * kScaleStride + col_t0;
      accumulate_sqmma_groups<PipeSqmma>(
          tiled_mma, tCrA, tCrB, st, scales, thr_live, acc);
      __syncwarp();
      pipe.consumer_release(read_state);
      ++read_state;
    }

    if (thr_live) {
      const uint32_t row_m = uint32_t(m0) + row_m_in;
      const float    sa    = UseTileExp ? 1.0f : (const_scale_a ? __ldg(scale_a) : __ldg(scale_a + int64_t(e) * cap + int64_t(row_m)));
      const float*   epi_r = has_epi ? (w_epi + int64_t(e) * N_DIM + uint32_t(n0) + col_t0) : nullptr;
      __mt_bfloat16* out_r = out_bf16 + (int64_t(e) * cap + int64_t(row_m)) * N_DIM + uint32_t(n0) + col_t0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sc = has_epi ? (sa * __ldg(epi_r + i * 8)) : sa;
        out_r[i * 8] = __float2bfloat16_rn(acc[i] * sc);
      }
    }
  }
}

// Keep the logical M (tokens) and N (weights) axes in the producer. Only
// the SQMMA operands and the accumulator layout change for W * A^T.
struct Fp4V4TransposedTypes final {
  using Base = Fp4V4FastTypes;
  using TileShape =
      Shape<Int<Base::BlockN>, Int<Base::BlockM>, Int<Base::BlockK>>;
  using SqmmaOp = MP31_64x16x32_F32E4M3E4M3_SS<TCE::Major::K,
                                               TCE::Major::K,
                                               MP31::SQMMA::ScaleIn::One,
                                               MP31::SQMMA::ScaleIn::One>;
  using TiledMma = decltype(make_tiled_mma(SqmmaOp{}, Base::AtomLayout{}));
  using Pipe = mutlass::Mp31PipelineAsyncWarpSpecialized<Base::Stages, 2>;

  // Both inputs are K-major E4M3. Reuse their original swizzles and metadata.
  using SmemLayoutW = Base::SmemLayoutB;
  using SmemLayoutA = Base::SmemLayoutA;
  static constexpr size_t kBytesW = Base::BytesB;
  static constexpr size_t kEpiOff = Base::SmemBytes;
  static constexpr int32_t kEpiStride = 72;
  static constexpr size_t kBytesEpi =
      Base::BlockM * kEpiStride * sizeof(__mt_bfloat16);
  static constexpr size_t kSmemBytes = kEpiOff + kBytesEpi;
  static_assert(kBytesW == 32768 && Base::BytesA == 8192 &&
                Base::BytesScale == 4352);
  static_assert(Base::MetaOff + (2 * Base::MaxGroups + 1 + Base::MaxMTiles) *
                                    sizeof(uint16_t) <=
                Base::WarpMaxOff);
  static_assert(Base::WarpMaxOff + 8 * sizeof(float) <= kEpiOff);
  static_assert(kEpiOff == 46848 && kEpiOff % 16 == 0);
  static_assert(kEpiStride * sizeof(__mt_bfloat16) % 16 == 0);
  static_assert(kSmemBytes == 49152);
};

constexpr uint32_t kConsBarId = Fp4V4TransposedTypes::Pipe::NumBarriers + 1;

// Specialize the entire K loop so the pipelined issue/wait sequence has no
// row predicates. Each pair of values shares one weight scale.
template <int32_t RowCount,
          int32_t KBlocks,
          bool PipeSqmma,
          class FragmentW,
          class FragmentA>
__device__ __forceinline__ void consume_transposed_tile(
    Fp4V4TransposedTypes::Pipe& pipe,
    Fp4V4TransposedTypes::Pipe::PipelineState& read_state,
    Fp4V4TransposedTypes::TiledMma& tiled_mma,
    FragmentW& w,
    FragmentA& a,
    const float* scales,
    bool live0,
    float (&acc)[8]) {
  using T = Fp4V4FastTypes;
  using X = Fp4V4TransposedTypes;
#pragma unroll 1
  for (int32_t kb = 0; kb < KBlocks; ++kb) {
    pipe.consumer_wait(read_state);
    const int32_t stage = static_cast<int32_t>(read_state.index());
    const float* stage_scales = scales + stage * T::SubG * T::ScaleStride;
    auto issue = [&tiled_mma, &w, &a, stage](int32_t g, auto& tmp) {
      mute::gemm(tiled_mma, w(_, _, g, stage), a(_, _, g, stage), tmp);
      ::mate::warpsquad_commit_batch();
    };
    auto accumulate = [&acc, stage_scales, live0](int32_t g, const auto& tmp) {
      if (live0) {
        const float* sp = stage_scales + g * T::ScaleStride;
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float scale = sp[16 * j];
#pragma unroll
          for (int32_t r = 0; r < RowCount; ++r) {
            const int32_t v = 2 * j + r;
            acc[v] = fmaf(tmp(v), scale, acc[v]);
          }
        }
      }
    };

    auto tmp0 = partition_fragment_C(tiled_mma, take<0, 2>(X::TileShape{}));
    if constexpr (PipeSqmma) {
      static_assert(T::SubG % 2 == 0);
      auto tmp1 = partition_fragment_C(tiled_mma, take<0, 2>(X::TileShape{}));
      issue(/*g=*/0, tmp0);
#pragma unroll
      for (int32_t g = 1; g < T::SubG; ++g) {
        issue(g, (g & 1) ? tmp1 : tmp0);
        ::mate::warpsquad_wait<1>();
        accumulate(g - 1, (g & 1) ? tmp0 : tmp1);
      }
      ::mate::warpsquad_wait<0>();
      accumulate(T::SubG - 1, tmp1);
    } else {
#pragma unroll
      for (int32_t g = 0; g < T::SubG; ++g) {
        issue(g, tmp0);
        ::mate::warpsquad_wait<0>();
        accumulate(g, tmp0);
      }
    }
    __syncwarp();
    pipe.consumer_release(read_state);
    ++read_state;
  }
}

template <bool UseTileExp>
__device__ __forceinline__ void store_transposed_gu(
    const __mt_bfloat16* s_epi,
    volatile float* s_warp_max,
    mutlass::float_e4m3_t* out_fp8,
    uint32_t tile_id,
    uint32_t lt,
    uint32_t rows_in_tile,
    float limit,
    float inv_down_scale) {
  constexpr int32_t kEpiStride = Fp4V4TransposedTypes::kEpiStride;
  const uint32_t epi_row = lt >> 3;
  const uint32_t epi_col = lt & 7u;
  float acts[4] = {};
  if (epi_row < rows_in_tile) {
    const __mt_bfloat16* row = s_epi + epi_row * kEpiStride + epi_col;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      float gate = __bfloat162float(row[(2 * j) * 8]);
      float up = __bfloat162float(row[(2 * j + 1) * 8]);
      if (limit > 0.0f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
      }
      acts[j] = __bfloat162float(
          __float2bfloat16_rn((gate / (1.0f + __expf(-gate))) * up));
    }
  }

  if constexpr (UseTileExp) {
    float amax = fmaxf(fmaxf(fabsf(acts[0]), fabsf(acts[1])),
                       fmaxf(fabsf(acts[2]), fabsf(acts[3])));
#pragma unroll
    for (int32_t delta = 16; delta > 0; delta >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, delta));
    }
    // One warp covers four rows. Only a CTA-uniform predicate may skip
    // the cross-warp barrier. The final epilogue barrier protects reuse.
    if (rows_in_tile > 4) {
      if ((lt & 31u) == 0) {
        s_warp_max[lt >> 5] = amax;
      }
      __syncwarp();
      mutlass::arch::AsyncBarrier::sync(kConsBarId);
      amax = fmaxf(fmaxf(s_warp_max[0], s_warp_max[1]),
                   fmaxf(s_warp_max[2], s_warp_max[3]));
    }
    uint32_t a_exp = 121u;
    inv_down_scale = 0.0f;
    if (amax > 0.0f) {
      const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
      const uint32_t exp = ((bits >> 23) & 0xffu) + ((bits & 0x7fffffu) != 0u);
      a_exp = min(max(exp, 64u), 190u);
      inv_down_scale = __uint_as_float((254u - a_exp) << 23);
    }
    if (lt == 0) {
      // GU tile_id is m_tile * 72 + n_blk, the DN activation group index.
      g_tile_a_exp_dev[tile_id] = static_cast<uint8_t>(a_exp);
    }
  }

  if (epi_row < rows_in_tile) {
    mutlass::float_e4m3_t* row = out_fp8 + epi_row * 2304 + epi_col;
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      const float q = fminf(fmaxf(acts[j] * inv_down_scale, -448.0f), 448.0f);
      row[j * 8] = mutlass::float_e4m3_t(q);
    }
  }
}

template <bool UseTileExp, bool PipeSqmma, class Output>
__device__ __forceinline__ void run_transposed(
    const mutlass::float_e4m3_t* __restrict__ a_fp8,
    const float* __restrict__ scale_a,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_epi,
    Output* __restrict__ out,
    const int32_t* __restrict__ counts,
    int32_t num_groups,
    int32_t cap,
    int32_t const_scale_a,
    int32_t has_epi,
    bool warp_prefix,
    float limit,
    float inv_down_scale) {
  using T = Fp4V4FastTypes;
  using X = Fp4V4TransposedTypes;
  using Pipe = X::Pipe;
  constexpr bool kGu = mute::is_same_v<Output, mutlass::float_e4m3_t>;
  constexpr bool kApplyTileExp = !kGu && UseTileExp;
  constexpr int32_t kKDim = kGu ? 5120 : 2304;
  constexpr int32_t kNDim = kGu ? 4608 : 5120;
  constexpr int32_t kKBlocks = kKDim / T::BlockK;
  constexpr int32_t kNBlocks = kNDim / T::BlockN;
  constexpr int32_t kGroupsK = kKDim / 32;
  constexpr int32_t kProdThreads = T::ProdSquads * 128;
  static_assert((kGu ? kNBlocks : kGroupsK) == kTileExpKGroups);

  extern __shared__ __align__(16) uint8_t transposed_smem[];
  auto* w_buf = reinterpret_cast<T::ElementB*>(transposed_smem);
  auto* a_buf = reinterpret_cast<T::ElementA*>(transposed_smem + X::kBytesW);
  float* s_scale =
      reinterpret_cast<float*>(transposed_smem + X::kBytesW + T::BytesA);
  uint16_t* s_prefix =
      reinterpret_cast<uint16_t*>(transposed_smem + T::MetaOff);
  uint16_t* s_owners = s_prefix + T::MaxGroups + 1;
  uint16_t* s_counts = s_owners + T::MaxMTiles;
  auto* s_epi = reinterpret_cast<__mt_bfloat16*>(transposed_smem + X::kEpiOff);

  mutlass::arch::allocate_async_barriers(Pipe::NumBarriers + 2);
  Pipe::Params params;
  params.producer_arv_count = T::ProdSquads * 4;
  params.consumer_arv_count = T::ConsSquads * 4;
  Pipe pipe(params, /*barrier_base=*/0);
  if (mutlass::canonical_warp_idx() == 0) {
    mutlass::arch::AsyncBarrier::init(
        kConsBarId, T::ConsSquads * 4, /*init_phase=*/0);
  }
  prepare_expert_tiles(
      counts, num_groups, cap, warp_prefix, s_counts, s_prefix, s_owners);
  const uint32_t total_tiles = s_prefix[num_groups] * kNBlocks;
  if (total_tiles == 0) {
    return;
  }

  Tensor s_w = make_tensor(make_smem_ptr(w_buf), X::SmemLayoutW{});
  Tensor s_a = make_tensor(make_smem_ptr(a_buf), X::SmemLayoutA{});
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (mutlass::canonical_warp_squad_idx() < T::ProdSquads) {
    constexpr int32_t kRowsPerWave = kProdThreads / T::SubG;
    constexpr int32_t kRowStride = kRowsPerWave * kGroupsK;
    const int32_t row = tid / T::SubG;
    const int32_t group = tid % T::SubG;
    const int32_t k = group * 32;

    // Precompute swizzled SMEM byte offsets once outside the K-loop to avoid
    // recomputing CuTe swizzle coordinates per stage in the producer hot path.
    uint8_t* s_w_mut = reinterpret_cast<uint8_t*>(w_buf);
    uint8_t* s_a_mut = reinterpret_cast<uint8_t*>(a_buf);
    const uint32_t s_w_st_stride = static_cast<uint32_t>(
        reinterpret_cast<uint8_t*>(&s_w(0, 0, 1)) - s_w_mut);
    const uint32_t s_a_st_stride = static_cast<uint32_t>(
        reinterpret_cast<uint8_t*>(&s_a(0, 0, 1)) - s_a_mut);
    const uint32_t w_ev0 = static_cast<uint32_t>(
        reinterpret_cast<uint8_t*>(&s_w(row, k, 0)) - s_w_mut);
    const uint32_t w_od0 = static_cast<uint32_t>(
        reinterpret_cast<uint8_t*>(&s_w(row, k + 16, 0)) - s_w_mut);
    const uint32_t w_ev1 = static_cast<uint32_t>(
        reinterpret_cast<uint8_t*>(&s_w(row + kRowsPerWave, k, 0)) - s_w_mut);
    const uint32_t w_od1 = static_cast<uint32_t>(
        reinterpret_cast<uint8_t*>(&s_w(row + kRowsPerWave, k + 16, 0)) -
        s_w_mut);
    uint32_t a_ev = 0;
    uint32_t a_od = 0;
    if (row < T::BlockM) {
      a_ev = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(&s_a(row, k, 0)) -
                                   s_a_mut);
      a_od = static_cast<uint32_t>(
          reinterpret_cast<uint8_t*>(&s_a(row, k + 16, 0)) - s_a_mut);
    }

    auto write_state =
        mutlass::make_producer_start_state_warpspecialized<Pipe>();
    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles;
         tile_id += gridDim.x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      const uint32_t m_tile = tile_id / kNBlocks;
      const uint32_t e = m_tile < T::MaxMTiles ? s_owners[m_tile] : 0u;
      const int32_t m0 = static_cast<int32_t>(m_tile - s_prefix[e]) * T::BlockM;
      const int32_t live_m = s_counts[e];
      if (m0 >= live_m) {
        continue;
      }
      const int32_t n0 = static_cast<int32_t>(tile_id % kNBlocks) * T::BlockN;
      const int64_t w_offset =
          (static_cast<int64_t>(e) * kNDim + n0 + row) * kGroupsK + group;
      const uint4* w_base = reinterpret_cast<const uint4*>(w_packed) + w_offset;
      const uint8_t* sc_base = w_scale + w_offset;
      const bool a_valid = row < T::BlockM && m0 + row < live_m;
      const uint4* a_base =
          a_valid ? reinterpret_cast<const uint4*>(
                        a_fp8 +
                        (static_cast<int64_t>(e) * cap + m0 + row) * kKDim) +
                        group * 2
                  : nullptr;

#pragma unroll 1
      for (int32_t kb = 0; kb < kKBlocks; ++kb) {
        const uint4* w_kb = w_base + kb * T::SubG;
        const uint8_t* sc_kb = sc_base + kb * T::SubG;
        const uint4 wp0 = __ldg(w_kb);
        const uint8_t rs0 = __ldg(sc_kb);
        const uint4 wp1 = __ldg(w_kb + kRowStride);
        const uint8_t rs1 = __ldg(sc_kb + kRowStride);
        uint4 a0{}, a1{};
        if (a_valid) {
          a0 = __ldg(a_base + kb * 2 * T::SubG);
          a1 = __ldg(a_base + kb * 2 * T::SubG + 1);
        }

        pipe.producer_acquire(write_state);
        const int32_t stage = static_cast<int32_t>(write_state.index());
        if (row < T::BlockM) {
          uint8_t* s_a_st =
              s_a_mut + static_cast<uint32_t>(stage) * s_a_st_stride;
          if (a_valid) {
            uint2 ev0, od0, ev1, od1;
            deinterleave_16b(a0, ev0, od0);
            deinterleave_16b(a1, ev1, od1);
            *reinterpret_cast<uint4*>(s_a_st + a_ev) =
                make_uint4(ev0.x, ev0.y, ev1.x, ev1.y);
            *reinterpret_cast<uint4*>(s_a_st + a_od) =
                make_uint4(od0.x, od0.y, od1.x, od1.y);
          } else if (kb < T::Stages) {
            *reinterpret_cast<uint4*>(s_a_st + a_ev) = uint4{};
            *reinterpret_cast<uint4*>(s_a_st + a_od) = uint4{};
          }
        }

        uint32_t exp_bias = 6u;
        if constexpr (kApplyTileExp) {
          const uint32_t idx = m_tile * kGroupsK + kb * T::SubG + group;
          exp_bias =
              static_cast<uint32_t>(__ldg(g_tile_a_exp_dev + idx)) - 121u;
        }
        uint8_t* s_w_st =
            s_w_mut + static_cast<uint32_t>(stage) * s_w_st_stride;
        uint4 ev0, od0, ev1, od1;
        decode_32_e2m1_to_e4m3_fast(wp0, ev0, od0);
        *reinterpret_cast<uint4*>(s_w_st + w_ev0) = ev0;
        *reinterpret_cast<uint4*>(s_w_st + w_od0) = od0;
        decode_32_e2m1_to_e4m3_fast(wp1, ev1, od1);
        *reinterpret_cast<uint4*>(s_w_st + w_ev1) = ev1;
        *reinterpret_cast<uint4*>(s_w_st + w_od1) = od1;
        float* sp = s_scale + (stage * T::SubG + group) * T::ScaleStride;
        sp[row] = __uint_as_float((rs0 + exp_bias) << 23);
        sp[row + kRowsPerWave] = __uint_as_float((rs1 + exp_bias) << 23);
        __syncwarp();
        pipe.producer_commit(write_state);
        ++write_state;
      }
    }
    return;
  }

  const uint32_t lt = static_cast<uint32_t>(tid - kProdThreads);
  X::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(lt);
  Tensor frag_w = thr_mma.make_fragment_A(thr_mma.partition_A(s_w));
  Tensor frag_a = thr_mma.make_fragment_B(thr_mma.partition_B(s_a));
  tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
  // CLayout<64, 16> value 2*j+r maps to (m_base+8*r, n_base+16*j).
  const uint32_t m_base = lt & 7u;
  const uint32_t n_base = ((lt >> 3) & 3u) + (((lt >> 5) & 3u) << 2);
  Pipe::PipelineState read_state;
  for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles;
       tile_id += gridDim.x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
    __musa_loop_transparent_outermost();
#endif
    const uint32_t m_tile = tile_id / kNBlocks;
    const uint32_t e = m_tile < T::MaxMTiles ? s_owners[m_tile] : 0u;
    const int32_t m0 = static_cast<int32_t>(m_tile - s_prefix[e]) * T::BlockM;
    const int32_t live_m = s_counts[e];
    if (m0 >= live_m) {
      continue;
    }
    const uint32_t rows_in_tile = min(live_m - m0, T::BlockM);
    const bool live0 = m_base < rows_in_tile;
    float acc[8] = {};
    if (rows_in_tile <= 8) {
      consume_transposed_tile<1, kKBlocks, PipeSqmma>(pipe,
                                                      read_state,
                                                      tiled_mma,
                                                      frag_w,
                                                      frag_a,
                                                      s_scale + n_base,
                                                      live0,
                                                      acc);
    } else {
      consume_transposed_tile<2, kKBlocks, PipeSqmma>(pipe,
                                                      read_state,
                                                      tiled_mma,
                                                      frag_w,
                                                      frag_a,
                                                      s_scale + n_base,
                                                      live0,
                                                      acc);
    }

    const int64_t row0 = static_cast<int64_t>(e) * cap + m0;
    const uint32_t n0 = (tile_id % kNBlocks) * T::BlockN;
    const float* epi =
        has_epi ? w_epi + static_cast<int64_t>(e) * kNDim + n0 + n_base
                : nullptr;
#pragma unroll
    for (int32_t r = 0; r < 2; ++r) {
      const uint32_t m = m_base + 8 * r;
      if (m < rows_in_tile) {
        float sa = 1.0f;
        if constexpr (!kApplyTileExp) {
          sa = const_scale_a ? __ldg(scale_a) : __ldg(scale_a + row0 + m);
        }
#pragma unroll
        for (int32_t j = 0; j < 4; ++j) {
          const float sc = has_epi ? sa * __ldg(epi + 16 * j) : sa;
          const uint32_t n = n_base + 16 * j;
          s_epi[m * X::kEpiStride + n] =
              __float2bfloat16_rn(acc[2 * j + r] * sc);
        }
      }
    }
    __syncwarp();
    mutlass::arch::AsyncBarrier::sync(kConsBarId);
    if constexpr (kGu) {
      float* s_warp_max =
          reinterpret_cast<float*>(transposed_smem + T::WarpMaxOff);
      store_transposed_gu<UseTileExp>(s_epi,
                                      s_warp_max,
                                      out + row0 * (kNDim / 2) + n0 / 2,
                                      tile_id,
                                      lt,
                                      rows_in_tile,
                                      limit,
                                      inv_down_scale);
    } else {
      const uint32_t epi_row = lt >> 3;
      const uint32_t epi_v8 = lt & 7u;
      if (epi_row < rows_in_tile) {
        const auto* src = reinterpret_cast<const uint4*>(
            s_epi + epi_row * X::kEpiStride + epi_v8 * 8);
        auto* dst = reinterpret_cast<uint4*>(out + (row0 + epi_row) * kNDim +
                                             n0 + epi_v8 * 8);
        *dst = *src;
      }
    }
    // Finish every read before any consumer overwrites the shared tile.
    __syncwarp();
    mutlass::arch::AsyncBarrier::sync(kConsBarId);
  }
}

template <bool UseTileExp, bool PipeSqmma>
__global__ void __launch_bounds__(384, 4) fp4_v4_gu_swiglu_t64x16_kernel(
    const mutlass::float_e4m3_t* __restrict__ a_fp8,
    const float* __restrict__ scale_a,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_epi,
    mutlass::float_e4m3_t* __restrict__ out_fp8,
    const int32_t* __restrict__ counts,
    int32_t num_groups,
    int32_t cap,
    int32_t const_scale_a,
    int32_t has_epi,
    bool warp_prefix,
    float limit,
    float inv_down_scale) {
  run_transposed<UseTileExp, PipeSqmma>(a_fp8,
                                        scale_a,
                                        w_packed,
                                        w_scale,
                                        w_epi,
                                        out_fp8,
                                        counts,
                                        num_groups,
                                        cap,
                                        const_scale_a,
                                        has_epi,
                                        warp_prefix,
                                        limit,
                                        inv_down_scale);
}

template <bool UseTileExp, bool PipeSqmma>
__global__ void __launch_bounds__(384, 4)
    fp4_v4_dn_t64x16_kernel(const mutlass::float_e4m3_t* __restrict__ a_fp8,
                            const float* __restrict__ scale_a,
                            const uint8_t* __restrict__ w_packed,
                            const uint8_t* __restrict__ w_scale,
                            const float* __restrict__ w_epi,
                            __mt_bfloat16* __restrict__ out_bf16,
                            const int32_t* __restrict__ counts,
                            int32_t num_groups,
                            int32_t cap,
                            int32_t const_scale_a,
                            int32_t has_epi,
                            bool warp_prefix) {
  run_transposed<UseTileExp, PipeSqmma>(a_fp8,
                                        scale_a,
                                        w_packed,
                                        w_scale,
                                        w_epi,
                                        out_bf16,
                                        counts,
                                        num_groups,
                                        cap,
                                        const_scale_a,
                                        has_epi,
                                        warp_prefix,
                                        /*limit=*/0.0f,
                                        /*inv_down_scale=*/0.0f);
}

// Use the same specialization for launch, shared memory setup and inspection.
template <bool UseTileExp>
auto gu_kernel(bool transposed) {
  if (transposed) {
    return pipe_sqmma_enabled()
               ? fp4_v4_gu_swiglu_t64x16_kernel<UseTileExp, true>
               : fp4_v4_gu_swiglu_t64x16_kernel<UseTileExp, false>;
  }
  return pipe_sqmma_enabled() ? fp4_v4_gu_swiglu_kernel<UseTileExp, true>
                              : fp4_v4_gu_swiglu_kernel<UseTileExp, false>;
}

template <bool UseTileExp>
auto dn_kernel(bool transposed) {
  if (transposed) {
    return pipe_sqmma_enabled() ? fp4_v4_dn_t64x16_kernel<UseTileExp, true>
                                : fp4_v4_dn_t64x16_kernel<UseTileExp, false>;
  }
  return pipe_sqmma_enabled() ? fp4_v4_dn_kernel<UseTileExp, true>
                              : fp4_v4_dn_kernel<UseTileExp, false>;
}

int32_t kernel_smem_bytes(bool transposed) {
  return static_cast<int32_t>(transposed ? Fp4V4TransposedTypes::kSmemBytes
                                         : Fp4V4FastTypes::SmemBytes);
}

template <class Kernel>
void set_dynamic_smem(Kernel kernel, int32_t bytes) {
  TVM_FFI_ICHECK_EQ(
      musaFuncSetAttribute(
          kernel, musaFuncAttributeMaxDynamicSharedMemorySize, bytes),
      musaSuccess);
}

}  // namespace

void fp4_v2_moe_gu_swiglu(
    ffi::TensorView a_fp8,
    ffi::TensorView scale_a,
    ffi::TensorView w_packed,
    ffi::TensorView w_scale,
    ffi::TensorView w_epi,
    ffi::TensorView out_fp8,
    ffi::TensorView counts,
    int64_t cap,
    int64_t sm_count,
    double limit,
    double inv_down_scale) {
  int dev = a_fp8.device().device_id;
  ffi::MUSADeviceGuard guard(dev);
  musaStream_t stream = reinterpret_cast<musaStream_t>(TVMFFIEnvGetStream(a_fp8.device().device_type, dev));

  constexpr int kBumpSmem = 168 * 1024;
  const bool transposed = transposed_sqmma_enabled();
  const int32_t smem_bytes = kernel_smem_bytes(transposed);
  static bool attr_set[16][2] = {};
  static int  dev_mps[16]  = {};
  static int  log_gu_cnt   = 0;
  const int dslot = dev & 15;
  if (!attr_set[dslot][transposed]) {
    set_dynamic_smem(gu_kernel<true>(transposed), smem_bytes);
    set_dynamic_smem(gu_kernel<false>(transposed), smem_bytes);
    if (bump_gu_enabled()) {
      set_dynamic_smem(fp4_v4_bump_carveout_192k, kBumpSmem);
    }
    int mps = 60;
    if (musaDeviceGetAttribute(&mps, musaDevAttrMultiProcessorCount, dev) != musaSuccess || mps <= 0) {
      mps = 60;
    }
    dev_mps[dslot]  = mps;
    attr_set[dslot][transposed] = true;
  }

  if (bump_gu_enabled()) {
    fp4_v4_bump_carveout_192k<<<dev_mps[dslot], 32, kBumpSmem, stream>>>();
  }

  const int num_groups    = int(a_fp8.size(0));
  const int const_scale_a = (scale_a.numel() == 1) ? 1 : 0;
  const int has_epi       = (w_epi.numel() > 0) ? 1 : 0;
  const int launch_sm     = int(sm_count > 0 ? sm_count : dev_mps[dslot]);
  const int grid          = launch_sm * 4;
  const int max_m_tiles   = num_groups * ((int(cap) + 15) / 16);

  const bool use_dyn = dyn_a2_enabled() &&
                       num_groups <= Fp4V4FastTypes::MaxGroups &&
                       max_m_tiles <= Fp4V4FastTypes::MaxMTiles;
  g_last_mid_ptr[dslot] = use_dyn ? out_fp8.data_ptr() : nullptr;

  if (log_gu_cnt < 4) {
    ++log_gu_cnt;
    std::fprintf(stderr,
                 "V41_FP4_V4_GU_ACTIVE E=%d cap=%d sm=%d use_dyn=%d "
                 "max_m_tiles=%d t64x16=%d\n",
                 num_groups,
                 static_cast<int32_t>(cap),
                 launch_sm,
                 use_dyn ? 1 : 0,
                 max_m_tiles,
                 transposed ? 1 : 0);
  }

  auto kernel =
      use_dyn ? gu_kernel<true>(transposed) : gu_kernel<false>(transposed);
  kernel<<<grid, 384, smem_bytes, stream>>>(
      reinterpret_cast<const mutlass::float_e4m3_t*>(a_fp8.data_ptr()),
      reinterpret_cast<const float*>(scale_a.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_packed.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
      has_epi ? reinterpret_cast<const float*>(w_epi.data_ptr()) : nullptr,
      reinterpret_cast<mutlass::float_e4m3_t*>(out_fp8.data_ptr()),
      reinterpret_cast<const int32_t*>(counts.data_ptr()),
      num_groups,
      static_cast<int32_t>(cap),
      const_scale_a,
      has_epi,
      warp_prefix_enabled(),
      static_cast<float>(limit),
      static_cast<float>(inv_down_scale));
  TVM_FFI_ICHECK_EQ(musaGetLastError(), musaSuccess);
}

void fp4_v2_moe_dn(
    ffi::TensorView a_fp8,
    ffi::TensorView scale_a,
    ffi::TensorView w_packed,
    ffi::TensorView w_scale,
    ffi::TensorView w_epi,
    ffi::TensorView out_bf16,
    ffi::TensorView counts,
    int64_t cap,
    int64_t sm_count) {
  int dev = a_fp8.device().device_id;
  ffi::MUSADeviceGuard guard(dev);
  musaStream_t stream = reinterpret_cast<musaStream_t>(TVMFFIEnvGetStream(a_fp8.device().device_type, dev));

  constexpr int kBumpSmem = 168 * 1024;
  const bool transposed = transposed_sqmma_enabled();
  const int32_t smem_bytes = kernel_smem_bytes(transposed);
  static bool attr_set[16][2] = {};
  static int  dev_mps[16]  = {};
  static int  log_dn_cnt   = 0;
  const int dslot = dev & 15;
  if (!attr_set[dslot][transposed]) {
    set_dynamic_smem(dn_kernel<true>(transposed), smem_bytes);
    set_dynamic_smem(dn_kernel<false>(transposed), smem_bytes);
    if (bump_dn_enabled()) {
      set_dynamic_smem(fp4_v4_bump_carveout_192k, kBumpSmem);
    }
    int mps = 60;
    if (musaDeviceGetAttribute(&mps, musaDevAttrMultiProcessorCount, dev) != musaSuccess || mps <= 0) {
      mps = 60;
    }
    dev_mps[dslot]  = mps;
    attr_set[dslot][transposed] = true;
  }

  if (bump_dn_enabled()) {
    fp4_v4_bump_carveout_192k<<<dev_mps[dslot], 32, kBumpSmem, stream>>>();
  }

  const int num_groups    = int(a_fp8.size(0));
  const int const_scale_a = (scale_a.numel() == 1) ? 1 : 0;
  const int has_epi       = (w_epi.numel() > 0) ? 1 : 0;
  const int launch_sm     = int(sm_count > 0 ? sm_count : dev_mps[dslot]);
  const int grid          = launch_sm * 4;
  const int max_m_tiles   = num_groups * ((int(cap) + 15) / 16);

  const bool use_dyn = dyn_a2_enabled() && const_scale_a == 1 &&
                       num_groups <= Fp4V4FastTypes::MaxGroups &&
                       max_m_tiles <= Fp4V4FastTypes::MaxMTiles &&
                       g_last_mid_ptr[dslot] == a_fp8.data_ptr();

  if (log_dn_cnt < 4) {
    ++log_dn_cnt;
    std::fprintf(stderr,
                 "V41_FP4_V4_DN_ACTIVE E=%d cap=%d sm=%d use_dyn=%d "
                 "const_sa=%d t64x16=%d\n",
                 num_groups,
                 static_cast<int32_t>(cap),
                 launch_sm,
                 use_dyn ? 1 : 0,
                 const_scale_a,
                 transposed ? 1 : 0);
  }

  auto kernel =
      use_dyn ? dn_kernel<true>(transposed) : dn_kernel<false>(transposed);
  kernel<<<grid, 384, smem_bytes, stream>>>(
      reinterpret_cast<const mutlass::float_e4m3_t*>(a_fp8.data_ptr()),
      use_dyn ? nullptr : reinterpret_cast<const float*>(scale_a.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_packed.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_scale.data_ptr()),
      has_epi ? reinterpret_cast<const float*>(w_epi.data_ptr()) : nullptr,
      reinterpret_cast<__mt_bfloat16*>(out_bf16.data_ptr()),
      reinterpret_cast<const int32_t*>(counts.data_ptr()),
      num_groups,
      static_cast<int32_t>(cap),
      use_dyn ? 0 : const_scale_a,
      has_epi,
      warp_prefix_enabled());
  TVM_FFI_ICHECK_EQ(musaGetLastError(), musaSuccess);
}

void fp4_v4_get_attrs(ffi::TensorView out_i64) {
  const DLDataType dt = out_i64.dtype();
  TVM_FFI_ICHECK(dt.code == kDLInt && dt.bits == 64 && dt.lanes == 1);
  TVM_FFI_ICHECK_EQ(out_i64.device().device_type, kDLCPU);
  TVM_FFI_ICHECK(out_i64.IsContiguous());
  TVM_FFI_ICHECK_GE(out_i64.numel(), 12);
  TVM_FFI_ICHECK(out_i64.data_ptr() != nullptr);
  const bool transposed = transposed_sqmma_enabled();
  const int64_t smem_bytes = kernel_smem_bytes(transposed);
  const auto query = [](auto kernel) {
    musaFuncAttributes attr{};
    TVM_FFI_ICHECK_EQ(musaFuncGetAttributes(&attr, kernel), musaSuccess);
    return attr;
  };
  const musaFuncAttributes attrs[] = {query(gu_kernel<true>(transposed)),
                                      query(dn_kernel<true>(transposed)),
                                      query(gu_kernel<false>(transposed)),
                                      query(dn_kernel<false>(transposed))};
  int64_t* p = static_cast<int64_t*>(out_i64.data_ptr());
  for (const auto& attr : attrs) {
    *p++ = attr.numRegs;
    *p++ = static_cast<int64_t>(attr.localSizeBytes);
    *p++ = smem_bytes;
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_v2_moe_gu_swiglu, fp4_v2_moe_gu_swiglu)
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_v2_moe_dn, fp4_v2_moe_dn)
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_v4_get_attrs, fp4_v4_get_attrs)
