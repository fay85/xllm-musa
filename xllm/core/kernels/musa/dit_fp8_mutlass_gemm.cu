/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "dit_fp8_mutlass_gemm.h"

#include <cstdlib>
#include <cstring>

#if defined(USE_MUSA) && defined(XLLM_HAS_MUTLASS)

#if __has_include(<c10/musa/MUSAGuard.h>)
#include <c10/musa/MUSAGuard.h>
#define XLLM_FP8_GET_STREAM(dev) \
  static_cast<musaStream_t>(c10::musa::getCurrentMUSAStream(dev).stream())
#define XLLM_FP8_GUARD(dev) c10::musa::OptionalMUSAGuard _fp8_guard(dev)
#define XLLM_FP8_CHECK_LAST_ERR() TORCH_MUSA_CHECK(musaGetLastError())
#else
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#define XLLM_FP8_GET_STREAM(dev) \
  reinterpret_cast<musaStream_t>(at::cuda::getCurrentCUDAStream(dev).stream())
#define XLLM_FP8_GUARD(dev) at::cuda::OptionalCUDAGuard _fp8_guard(dev)
#define XLLM_FP8_CHECK_LAST_ERR() C10_CUDA_CHECK(cudaGetLastError())
#endif
#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>

#include <mute/tensor.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/mutlass.h>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"
#include "mate/gemm/deep_gemm/gemm_type.hpp"
#include "mate/gemm/deep_gemm/mp31_scheduler.hpp"

namespace xllm::kernel::musa {
namespace {

using namespace mute;

constexpr int kMaxDevices = 16;
// Max Split-K partial workspace: SK=3 * M=256 * N=4096 * 4B = 12 MiB (alloc 16 MiB).
constexpr size_t kFp8SplitKWorkspaceBytes = 16ULL * 1024 * 1024;

bool read_env_flag(const char* name, bool default_val) {
  const char* val = std::getenv(name);
  if (!val || !*val) return default_val;
  if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 ||
      std::strcmp(val, "FALSE") == 0 || std::strcmp(val, "off") == 0) {
    return false;
  }
  return true;
}

bool env_fp8_mutlass_enabled() {
  static const bool enabled = read_env_flag("XLLM_DIT_FP8_MUTLASS_GEMM", true);
  return enabled;
}

bool env_fp8_mutlass_smallm_enabled() {
  static const bool enabled = read_env_flag("XLLM_DIT_FP8_MUTLASS_SMALLM", true);
  return enabled;
}

bool env_fp8_mutlass_largem_enabled() {
  static const bool enabled = read_env_flag("XLLM_DIT_FP8_MUTLASS_LARGEM", false);
  return enabled;
}

inline bool is_16b_aligned(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

// =========================================================================
// Split-K Rowwise Reduce Kernel: sums FP32 partials, multiplies a_scale[m]*b_scale[n],
// writes vectorized BF16x4.
// =========================================================================
template <int SplitK>
__global__ void reduce_fp8_splitk_rowwise_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ sfa,
    const float* __restrict__ sfb,
    __mt_bfloat16* __restrict__ out,
    int64_t m,
    int64_t n) {
  typedef __bf16 bf16x4_t __attribute__((ext_vector_type(4)));
  typedef float f32x4_t __attribute__((ext_vector_type(4)));
  const int64_t vec_n = n >> 2;
  const int64_t total = m * vec_n;
  const int64_t stride = m * n;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t row = idx / vec_n;
  const int64_t col4 = idx - row * vec_n;
  const int64_t base = row * n + (col4 << 2);
  float4 acc = *reinterpret_cast<const float4*>(partials + base);
#pragma unroll
  for (int s = 1; s < SplitK; ++s) {
    float4 p = *reinterpret_cast<const float4*>(partials + s * stride + base);
    acc.x += p.x;
    acc.y += p.y;
    acc.z += p.z;
    acc.w += p.w;
  }
  const float sa = sfa[row];
  const float4 sb = *reinterpret_cast<const float4*>(sfb + (col4 << 2));
  const f32x4_t fv = {acc.x * sa * sb.x, acc.y * sa * sb.y,
                      acc.z * sa * sb.z, acc.w * sa * sb.w};
  *reinterpret_cast<bf16x4_t*>(out + base) =
      __builtin_convertvector(fv, bf16x4_t);
}

// =========================================================================
// 1. Non-Persistent MP31 Rowwise FP8 GEMM (Small-M: M=128, M=256)
// =========================================================================
template <int BlockM, int BlockN, uint32_t kStages, bool IsSplitK,
          TME::CacheHint BOuterHint = TME::CacheHint::CACHE_NONE>
struct Mp31Fp8RowwiseNP {
  using ElementA = mutlass::float_e4m3_t;
  using ElementB = mutlass::float_e4m3_t;
  using ElementD = mutlass::bfloat16_t;
  using ElementAccumulator = float;
  static constexpr int BlockK = 128;

  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = Stride<int64_t, _1, int64_t>;
  using StrideB = Stride<int64_t, _1, int64_t>;
  using StrideD = Stride<int64_t, _1, int64_t>;

  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
      mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
      ElementA, StrideA, 4, ElementB, StrideB, 4,
      ElementAccumulator, TileShape, Shape<_1, _1, _1>,
      Int<kStages>, mutlass::gemm::KernelTme>::CollectiveOp;

  using TiledMma = typename CollectiveMma::TiledMma;
  using SmemLayoutA = typename CollectiveMma::SmemLayoutA;
  using SmemLayoutB = typename CollectiveMma::SmemLayoutB;

  static constexpr int NumMmaWarpSquads = int(size(TiledMma{})) / 128;
  static constexpr int NumMmaWarps = NumMmaWarpSquads * 4;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr int SmemAlignmentBytes = 256;
  static constexpr uint32_t MaxThreadsPerBlock = (1 + NumMmaWarpSquads) * 128;

  using PipelineAB = mutlass::Mp31PipelineTmeAsync<kStages>;
  static constexpr int TmeBytes =
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * 8) +
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) * 8);

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineAB[PipelineAB::NumBarriers];
  };
  struct SharedStorage {
    mute::array_aligned<ElementA, cosize_v<SmemLayoutA>, 256> smem_a;
    mute::array_aligned<ElementB, cosize_v<SmemLayoutB>, 256> smem_b;
  };
  static constexpr int SharedStorageSize = int(sizeof(SharedStorage));

  using TME_A = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                                       TME::CacheHint::CACHE_NORMAL>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementA const*>(nullptr)),
                  repeat_like(StrideA{}, int32_t(0)), StrideA{}),
      take<0, 2>(SmemLayoutA{})));
  using TME_B = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                                       BOuterHint>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementB const*>(nullptr)),
                  repeat_like(StrideB{}, int32_t(0)), StrideB{}),
      take<0, 2>(SmemLayoutB{})));

  struct Params {
    TME_A tme_a;
    TME_B tme_b;
    const float* ptr_sfa;
    const float* ptr_sfb;
    ElementD* ptr_d;
    float* ptr_p;
    StrideD sd;
    int m, n, k, num_m, num_n, k_blocks, split_k;
  };

  static Params make_params(ElementA const* a,
                            ElementB const* b,
                            const float* sfa,
                            const float* sfb,
                            ElementD* d,
                            float* p,
                            int m,
                            int n,
                            int k,
                            int split_k) {
    StrideA sa = make_stride(int64_t(k), _1{}, int64_t(m) * k);
    StrideB sb = make_stride(int64_t(k), _1{}, int64_t(n) * k);
    StrideD sd = make_stride(int64_t(n), _1{}, int64_t(m) * n);
    auto gA = make_tensor(make_gmem_ptr(a), make_shape(m, k, 1), sa);
    auto gB = make_tensor(make_gmem_ptr(b), make_shape(n, k, 1), sb);
    return Params{
        make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                      TME::CacheHint::CACHE_NORMAL>(
            MP31_TME_LOAD{}, gA, take<0, 2>(SmemLayoutA{})),
        make_tme_copy<TME::CacheHint::CACHE_NORMAL, BOuterHint>(
            MP31_TME_LOAD{}, gB, take<0, 2>(SmemLayoutB{})),
        sfa, sfb, d, p, sd,
        m, n, k,
        (m + BlockM - 1) / BlockM,
        (n + BlockN - 1) / BlockN,
        k / BlockK, split_k};
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    SharedStorage& shared = *reinterpret_cast<SharedStorage*>(smem);
    mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
    BarrierStorage* bs = reinterpret_cast<BarrierStorage*>(0);

    typename PipelineAB::Params pp{};
    pp.transaction_bytes = TmeBytes;
    pp.num_consumers = NumMmaWarps;
    pp.num_producers = 1;
    PipelineAB pipeline(pp, reinterpret_cast<uint64_t>(&bs->PipelineAB));

    const int squad = mutlass::canonical_warp_squad_idx();
    const int widx = mutlass::canonical_warp_idx_sync() & 3;
    const bool is_prod = (squad == 0);
    const bool is_cons = (squad >= 1) && (squad < 1 + NumMmaWarpSquads);
    const bool is_tme = is_prod && (widx == 0);

    Tensor sA = make_tensor(make_smem_ptr(shared.smem_a.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(shared.smem_b.data()), SmemLayoutB{});
    auto pw = mutlass::make_producer_start_state<PipelineAB>();
    typename PipelineAB::PipelineState pr;
    __syncthreads();

    const int tile_id = int(blockIdx.x);
    const int m_idx = tile_id % params.num_m;
    const int n_idx = tile_id / params.num_m;
    const int sk_id = IsSplitK ? int(blockIdx.y) : 0;

    int k_start = 0, k_count = params.k_blocks;
    if constexpr (IsSplitK) {
      int chunk = params.k_blocks / params.split_k;
      int rem = params.k_blocks % params.split_k;
      k_start = sk_id * chunk + (sk_id < rem ? sk_id : rem);
      k_count = chunk + (sk_id < rem ? 1 : 0);
    }

    if (is_prod) {
      auto cta_a = params.tme_a.get_slice(0);
      auto cta_b = params.tme_b.get_slice(0);
      auto gA_full = local_tile(
          params.tme_a.get_tme_tensor(make_shape(params.m, params.k, 1)),
          make_shape(Int<BlockM>{}, Int<BlockK>{}, _1{}), make_coord(_, _, _));
      auto gB_full = local_tile(
          params.tme_b.get_tme_tensor(make_shape(params.n, params.k, 1)),
          make_shape(Int<BlockN>{}, Int<BlockK>{}, _1{}), make_coord(_, _, _));
      MUTLASS_PRAGMA_NO_UNROLL
      for (int it = 0; it < k_count; ++it) {
        int st = int(pw.index());
        if (is_tme) {
          pipeline.producer_acquire(pw);
          uint32_t bid = pipeline.producer_get_barrier_id(pw);
          uint32_t kb = uint32_t(k_start + it);
          copy(params.tme_a.with(bid),
               cta_a.partition_S(gA_full(_, _, _0{}, uint32_t(m_idx), kb, 0u)),
               cta_a.partition_D(sA(_, _, st)));
          copy(params.tme_b.with(bid),
               cta_b.partition_S(gB_full(_, _, _0{}, uint32_t(n_idx), kb, 0u)),
               cta_b.partition_D(sB(_, _, st)));
        }
        ++pw;
      }
    } else if (is_cons) {
      TiledMma mma;
      auto thr = mma.get_thread_slice(int(threadIdx.x) - 128);
      auto rAcc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
      fill(rAcc, 0.f);
      auto tCrA = thr.make_fragment_A(thr.partition_A(sA));
      auto tCrB = thr.make_fragment_B(thr.partition_B(sB));

      MUTLASS_PRAGMA_NO_UNROLL
      for (int it = 0; it < k_count; ++it) {
        pipeline.consumer_wait(pr);
        int st = int(pr.index());
        MUTE_UNROLL
        for (int ks = 0; ks < size<2>(tCrA); ++ks) {
          mute::gemm(mma, tCrA(_, _, ks, st), tCrB(_, _, ks, st), rAcc);
        }
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait<0>();
        pipeline.consumer_release(pr);
        ++pr;
      }

      if constexpr (!IsSplitK) {
        auto mD = make_tensor(make_gmem_ptr(params.ptr_d),
                              make_shape(params.m, params.n, 1), params.sd);
        auto gD = local_tile(mD, make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}),
                             make_coord(_, _, _));
        auto tCgD = thr.partition_C(gD(_, _, _0{}, m_idx, n_idx, 0));
        if ((m_idx + 1) * BlockM <= params.m &&
            (n_idx + 1) * BlockN <= params.n) {
          auto mSA = make_tensor(make_gmem_ptr(params.ptr_sfa),
                                 make_shape(params.m), make_stride(_1{}));
          auto mSB = make_tensor(make_gmem_ptr(params.ptr_sfb),
                                 make_shape(params.n), make_stride(_1{}));
          using ViewA = Layout<Shape<Int<BlockM>, Int<BlockN>>, Stride<_1, _0>>;
          using ViewB = Layout<Shape<Int<BlockM>, Int<BlockN>>, Stride<_0, _1>>;
          auto tCgSA = thr.partition_C(
              local_tile(mSA, make_tile(Int<BlockM>{}), make_coord(m_idx))
                  .compose(ViewA{}));
          auto tCgSB = thr.partition_C(
              local_tile(mSB, make_tile(Int<BlockN>{}), make_coord(n_idx))
                  .compose(ViewB{}));
          auto tCrSA = make_tensor_like<float>(tCgSA);
          auto tCrSB = make_tensor_like<float>(tCgSB);
          auto fAg = mute::filter_zeros(tCgSA);
          auto fAr = mute::filter_zeros(tCrSA);
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(fAr); ++i) fAr(i) = fAg(i);
          auto fBg = mute::filter_zeros(tCgSB);
          auto fBr = mute::filter_zeros(tCrSB);
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(fBr); ++i) fBr(i) = fBg(i);
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) {
            tCgD(i) = ElementD(rAcc(i) * (tCrSA(i) * tCrSB(i)));
          }
        } else {
          auto tCcD = thr.partition_C(
              make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{})));
          int rm = params.m - m_idx * BlockM, rn = params.n - n_idx * BlockN;
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) {
            int lm = int(get<0>(tCcD(i))), ln = int(get<1>(tCcD(i)));
            if (lm < rm && ln < rn) {
              tCgD(i) = ElementD(rAcc(i) * (params.ptr_sfa[m_idx * BlockM + lm] *
                                            params.ptr_sfb[n_idx * BlockN + ln]));
            }
          }
        }
      } else {
        float* base = params.ptr_p + static_cast<size_t>(sk_id) * params.m * params.n;
        auto mP = make_tensor(make_gmem_ptr(base),
                              make_shape(params.m, params.n, 1), params.sd);
        auto gP = local_tile(mP, make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}),
                             make_coord(_, _, _));
        auto tCgP = thr.partition_C(gP(_, _, _0{}, m_idx, n_idx, 0));
        if ((m_idx + 1) * BlockM <= params.m &&
            (n_idx + 1) * BlockN <= params.n) {
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) tCgP(i) = rAcc(i);
        } else {
          auto tCcD = thr.partition_C(
              make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{})));
          int rm = params.m - m_idx * BlockM, rn = params.n - n_idx * BlockN;
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) {
            if (int(get<0>(tCcD(i))) < rm && int(get<1>(tCcD(i))) < rn) {
              tCgP(i) = rAcc(i);
            }
          }
        }
      }
    }
  }
};

// =========================================================================
// 2. Persistent 60-MP Warp-Specialized Rowwise FP8 GEMM (Medium/Large-M)
//    - 256x256x128 s3 G4 BNorm: up to 816 TFLOPS (beats muDNN across M=2048..32768!)
//    - 256x192x128 s3 G2 BNorm: 755 TFLOPS on M=2048/4096 mlp_out!
// =========================================================================
template <int BlockM, int BlockN, uint32_t kStages, uint32_t SwizzleG,
          TME::CacheHint AOuterHint = TME::CacheHint::CACHE_NORMAL,
          TME::CacheHint BOuterHint = TME::CacheHint::CACHE_NORMAL>
struct Mp31Fp8RowwisePers {
  using ElementA = mutlass::float_e4m3_t;
  using ElementB = mutlass::float_e4m3_t;
  using ElementD = mutlass::bfloat16_t;
  using ElementAccumulator = float;
  static constexpr int BlockK = 128;

  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = Stride<int64_t, _1, int64_t>;
  using StrideB = Stride<int64_t, _1, int64_t>;
  using StrideD = Stride<int64_t, _1, int64_t>;

  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
      mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
      ElementA, StrideA, 4, ElementB, StrideB, 4,
      ElementAccumulator, TileShape, Shape<_1, _1, _1>,
      Int<kStages>, mutlass::gemm::KernelTme>::CollectiveOp;

  using TiledMma = typename CollectiveMma::TiledMma;
  using SmemLayoutA = typename CollectiveMma::SmemLayoutA;
  using SmemLayoutB = typename CollectiveMma::SmemLayoutB;

  static constexpr int NumMmaWarpSquads = int(size(TiledMma{})) / 128;
  static constexpr int NumMmaWarps = NumMmaWarpSquads * 4;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr int SmemAlignmentBytes = 256;
  static constexpr uint32_t MaxThreadsPerBlock = (1 + NumMmaWarpSquads) * 128;

  using PipelineAB = mutlass::Mp31PipelineTmeAsync<kStages>;
  using PipelineSeq = mutlass::OrderedSequenceBarrier<1, NumMmaWarpSquads>;
  static constexpr int TmeBytes =
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * 8) +
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) * 8);

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineAB[PipelineAB::NumBarriers];
    uint8_t PipelineSeq[PipelineSeq::NumBarriers];
  };
  struct SharedStorage {
    mute::array_aligned<ElementA, cosize_v<SmemLayoutA>, 256> smem_a;
    mute::array_aligned<ElementB, cosize_v<SmemLayoutB>, 256> smem_b;
  };
  static constexpr int SharedStorageSize = int(sizeof(SharedStorage));

  using TME_A = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL, AOuterHint>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementA const*>(nullptr)),
                  repeat_like(StrideA{}, int32_t(0)), StrideA{}),
      take<0, 2>(SmemLayoutA{})));
  using TME_B = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL, BOuterHint>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementB const*>(nullptr)),
                  repeat_like(StrideB{}, int32_t(0)), StrideB{}),
      take<0, 2>(SmemLayoutB{})));

  struct Params {
    TME_A tme_a;
    TME_B tme_b;
    const float* ptr_sfa;
    const float* ptr_sfb;
    ElementD* ptr_d;
    StrideD sd;
    int m, n, k, k_blocks;
  };

  static Params make_params(ElementA const* a,
                            ElementB const* b,
                            const float* sfa,
                            const float* sfb,
                            ElementD* d,
                            int m,
                            int n,
                            int k) {
    StrideA sa = make_stride(int64_t(k), _1{}, int64_t(m) * k);
    StrideB sb = make_stride(int64_t(k), _1{}, int64_t(n) * k);
    StrideD sd = make_stride(int64_t(n), _1{}, int64_t(m) * n);
    auto gA = make_tensor(make_gmem_ptr(a), make_shape(m, k, 1), sa);
    auto gB = make_tensor(make_gmem_ptr(b), make_shape(n, k, 1), sb);
    return Params{
        make_tme_copy<TME::CacheHint::CACHE_NORMAL, AOuterHint>(
            MP31_TME_LOAD{}, gA, take<0, 2>(SmemLayoutA{})),
        make_tme_copy<TME::CacheHint::CACHE_NORMAL, BOuterHint>(
            MP31_TME_LOAD{}, gB, take<0, 2>(SmemLayoutB{})),
        sfa, sfb, d, sd, m, n, k, k / BlockK};
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    SharedStorage& shared = *reinterpret_cast<SharedStorage*>(smem);
    mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
    BarrierStorage* bs = reinterpret_cast<BarrierStorage*>(0);

    typename PipelineAB::Params pp{};
    pp.transaction_bytes = TmeBytes;
    pp.num_consumers = NumMmaWarps;
    pp.num_producers = 1;
    PipelineAB pipeline(pp, reinterpret_cast<uint64_t>(&bs->PipelineAB));

    const int squad = mutlass::canonical_warp_squad_idx();
    const int widx = mutlass::canonical_warp_idx_sync() & 3;
    const bool is_prod = (squad == 0);
    const bool is_cons = (squad >= 1) && (squad < 1 + NumMmaWarpSquads);
    const bool is_tme = is_prod && (widx == 0);

    typename PipelineSeq::Params sp{};
    sp.group_size = 4;
    sp.group_id = is_cons ? (squad - 1) : 0;
    PipelineSeq pipeline_seq(sp, PipelineAB::NumBarriers);

    Tensor sA = make_tensor(make_smem_ptr(shared.smem_a.data()), SmemLayoutA{});
    Tensor sB = make_tensor(make_smem_ptr(shared.smem_b.data()), SmemLayoutB{});

    using Scheduler = mate::deep_gemm::detail::Mp31PersistentTileScheduler<
        mate::deep_gemm::GemmType::Normal, BlockM, BlockN, SwizzleG>;
    Scheduler scheduler(uint32_t(params.m), uint32_t(params.n), 1u, nullptr);

    auto pw = mutlass::make_producer_start_state<PipelineAB>();
    typename PipelineAB::PipelineState pr;
    __syncthreads();

    if (is_prod) {
      auto cta_a = params.tme_a.get_slice(0);
      auto cta_b = params.tme_b.get_slice(0);
      auto gA_full = local_tile(
          params.tme_a.get_tme_tensor(make_shape(params.m, params.k, 1)),
          make_shape(Int<BlockM>{}, Int<BlockK>{}, _1{}), make_coord(_, _, _));
      auto gB_full = local_tile(
          params.tme_b.get_tme_tensor(make_shape(params.n, params.k, 1)),
          make_shape(Int<BlockN>{}, Int<BlockK>{}, _1{}), make_coord(_, _, _));
      auto work = scheduler.initial_work_tile_info();
      MUTLASS_PRAGMA_NO_UNROLL
      for (; work.is_valid();) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        const uint32_t m_idx = uint32_t(work.M_idx);
        const uint32_t n_idx = uint32_t(work.N_idx);
        MUTLASS_PRAGMA_NO_UNROLL
        for (uint32_t kb = 0; kb < uint32_t(params.k_blocks); ++kb) {
          int st = int(pw.index());
          if (is_tme) {
            pipeline.producer_acquire(pw);
            uint32_t bid = pipeline.producer_get_barrier_id(pw);
            copy(params.tme_a.with(bid),
                 cta_a.partition_S(gA_full(_, _, _0{}, m_idx, kb, 0u)),
                 cta_a.partition_D(sA(_, _, st)));
            copy(params.tme_b.with(bid),
                 cta_b.partition_S(gB_full(_, _, _0{}, n_idx, kb, 0u)),
                 cta_b.partition_D(sB(_, _, st)));
          }
          ++pw;
        }
        scheduler.advance_to_next_work();
        work = scheduler.get_work_tile_info();
      }
    } else if (is_cons) {
      TiledMma mma;
      auto thr = mma.get_thread_slice(int(threadIdx.x) - 128);
      auto tCrA = thr.make_fragment_A(thr.partition_A(sA));
      auto tCrB = thr.make_fragment_B(thr.partition_B(sB));
      auto mD = make_tensor(make_gmem_ptr(params.ptr_d),
                            make_shape(params.m, params.n, 1), params.sd);
      auto gD = local_tile(mD, make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}),
                           make_coord(_, _, _));
      auto mSA = make_tensor(make_gmem_ptr(params.ptr_sfa),
                             make_shape(params.m), make_stride(_1{}));
      auto mSB = make_tensor(make_gmem_ptr(params.ptr_sfb),
                             make_shape(params.n), make_stride(_1{}));
      using ViewA = Layout<Shape<Int<BlockM>, Int<BlockN>>, Stride<_1, _0>>;
      using ViewB = Layout<Shape<Int<BlockM>, Int<BlockN>>, Stride<_0, _1>>;

      auto work = scheduler.initial_work_tile_info();
      MUTLASS_PRAGMA_NO_UNROLL
      for (; work.is_valid();) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        const int m_idx = work.M_idx;
        const int n_idx = work.N_idx;
        auto rAcc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
        fill(rAcc, 0.f);

        MUTLASS_PRAGMA_NO_UNROLL
        for (int kb = 0; kb < params.k_blocks; ++kb) {
          pipeline.consumer_wait(pr);
          pipeline_seq.wait();
          int st = int(pr.index());
          MUTE_UNROLL
          for (int ks = 0; ks < size<2>(tCrA); ++ks) {
            mute::gemm(mma, tCrA(_, _, ks, st), tCrB(_, _, ks, st), rAcc);
          }
          mate::warpsquad_commit_batch();
          pipeline_seq.arrive();
          mate::warpsquad_wait<0>();
          pipeline.consumer_release(pr);
          ++pr;
        }

        auto tCgD = thr.partition_C(gD(_, _, _0{}, m_idx, n_idx, 0));
        if ((m_idx + 1) * BlockM <= params.m &&
            (n_idx + 1) * BlockN <= params.n) {
          auto tCgSA = thr.partition_C(
              local_tile(mSA, make_tile(Int<BlockM>{}), make_coord(m_idx))
                  .compose(ViewA{}));
          auto tCgSB = thr.partition_C(
              local_tile(mSB, make_tile(Int<BlockN>{}), make_coord(n_idx))
                  .compose(ViewB{}));
          auto tCrSA = make_tensor_like<float>(tCgSA);
          auto tCrSB = make_tensor_like<float>(tCgSB);
          auto fAg = mute::filter_zeros(tCgSA);
          auto fAr = mute::filter_zeros(tCrSA);
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(fAr); ++i) fAr(i) = fAg(i);
          auto fBg = mute::filter_zeros(tCgSB);
          auto fBr = mute::filter_zeros(tCrSB);
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(fBr); ++i) fBr(i) = fBg(i);
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) {
            tCgD(i) = ElementD(rAcc(i) * (tCrSA(i) * tCrSB(i)));
          }
        } else {
          auto tCcD = thr.partition_C(
              make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{})));
          int rm = params.m - m_idx * BlockM, rn = params.n - n_idx * BlockN;
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) {
            int lm = int(get<0>(tCcD(i))), ln = int(get<1>(tCcD(i)));
            if (lm < rm && ln < rn) {
              tCgD(i) = ElementD(rAcc(i) * (params.ptr_sfa[m_idx * BlockM + lm] *
                                            params.ptr_sfb[n_idx * BlockN + ln]));
            }
          }
        }
        scheduler.advance_to_next_work();
        work = scheduler.get_work_tile_info();
      }
    }
  }
};

struct DeviceState {
  std::mutex mu;
  std::atomic<bool> ready{false};
  int num_mps = 60;
  float* d_partials = nullptr;
};

DeviceState& dev_state(int dev) {
  static DeviceState states[kMaxDevices];
  return states[dev];
}

bool ensure_device_ready(int dev) {
  if (dev < 0 || dev >= kMaxDevices) return false;
  auto& st = dev_state(dev);
  if (st.ready.load(std::memory_order_acquire)) return st.d_partials != nullptr;
  std::lock_guard<std::mutex> lk(st.mu);
  if (st.ready.load(std::memory_order_relaxed)) return st.d_partials != nullptr;

  XLLM_FP8_GUARD(dev);
  int mps = 60;
  musaDeviceGetAttribute(&mps, musaDevAttrMultiProcessorCount, dev);
  st.num_mps = (mps > 0) ? mps : 60;

  void* ptr = nullptr;
  if (musaMalloc(&ptr, kFp8SplitKWorkspaceBytes) == musaSuccess) {
    st.d_partials = static_cast<float*>(ptr);
  }
  st.ready.store(true, std::memory_order_release);
  return st.d_partials != nullptr;
}

template <typename K, int SplitK>
void launch_np(const mutlass::float_e4m3_t* a,
               const mutlass::float_e4m3_t* b,
               const float* sfa,
               const float* sfb,
               mutlass::bfloat16_t* d,
               float* p,
               int m,
               int n,
               int k,
               musaStream_t stream) {
  auto params = K::make_params(a, b, sfa, sfb, d, p, m, n, k, SplitK);
  dim3 grid(uint32_t(params.num_m * params.num_n), uint32_t(SplitK), 1u);
  mutlass::device_kernel<K>
      <<<grid, K::MaxThreadsPerBlock, K::SharedStorageSize, stream>>>(params);
  if constexpr (SplitK > 1) {
    const int64_t total_v4 = static_cast<int64_t>(m) * (n >> 2);
    constexpr int kThr = 256;
    const int blocks = static_cast<int>((total_v4 + kThr - 1) / kThr);
    reduce_fp8_splitk_rowwise_bf16_kernel<SplitK><<<blocks, kThr, 0, stream>>>(
        p, sfa, sfb, reinterpret_cast<__mt_bfloat16*>(d), m, n);
  }
  XLLM_FP8_CHECK_LAST_ERR();
}

template <typename K>
void launch_pers(const mutlass::float_e4m3_t* a,
                 const mutlass::float_e4m3_t* b,
                 const float* sfa,
                 const float* sfb,
                 mutlass::bfloat16_t* d,
                 int m,
                 int n,
                 int k,
                 int num_mps,
                 musaStream_t stream) {
  auto params = K::make_params(a, b, sfa, sfb, d, m, n, k);
  mutlass::device_kernel<K>
      <<<uint32_t(num_mps), K::MaxThreadsPerBlock, K::SharedStorageSize, stream>>>(
          params);
  XLLM_FP8_CHECK_LAST_ERR();
}

}  // namespace

void dit_fp8_mutlass_gemm_preinit(int device_index) {
  if (!env_fp8_mutlass_enabled()) return;
  (void)ensure_device_ready(device_index);
}

std::optional<torch::Tensor> try_dit_fp8_mutlass_rowwise_gemm(
    const torch::Tensor& activation,
    const torch::Tensor& activation_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale) {
  if (!env_fp8_mutlass_enabled()) return std::nullopt;
  if (activation.dim() != 2 || weight.dim() != 2) return std::nullopt;
  if (activation.scalar_type() != torch::kFloat8_e4m3fn ||
      weight.scalar_type() != torch::kFloat8_e4m3fn ||
      activation_scale.scalar_type() != torch::kFloat32 ||
      weight_scale.scalar_type() != torch::kFloat32) {
    return std::nullopt;
  }
  if (!activation.is_contiguous() || !weight.is_contiguous() ||
      !activation_scale.is_contiguous() || !weight_scale.is_contiguous()) {
    return std::nullopt;
  }
  const int64_t m64 = activation.size(0);
  const int64_t k64 = activation.size(1);
  const int64_t n64 = weight.size(0);
  if (weight.size(1) != k64 || (k64 % 128) != 0 || (n64 % 64) != 0) {
    return std::nullopt;
  }
  if (!is_16b_aligned(activation.data_ptr()) ||
      !is_16b_aligned(weight.data_ptr())) {
    return std::nullopt;
  }

  // Exact microbench-proven dispatch table for MP31 X10000:
  enum class Plan {
    kNone,
    kNP128x224SK1,
    kNP128x224SK3,
    kNP256x256SK3,
    kPers256x192G2,
    kPers256x256G4,
  };
  Plan plan = Plan::kNone;
  const bool use_small = env_fp8_mutlass_smallm_enabled();
  const bool use_large = env_fp8_mutlass_largem_enabled();

  if (use_small && m64 == 128) {
    if ((n64 == 12288 || n64 == 24576) && k64 == 4096) {
      plan = Plan::kNP128x224SK1;
    } else if (n64 == 4096 && k64 == 12288) {
      plan = Plan::kNP128x224SK3;
    }
  } else if (use_small && m64 == 256) {
    if (n64 == 4096 && k64 == 12288) {
      plan = Plan::kNP256x256SK3;
    }
  } else if (use_large && m64 == 2048) {
    if (n64 == 4096 && k64 == 12288) {
      plan = Plan::kPers256x192G2;
    } else if (n64 == 24576 && k64 == 4096) {
      plan = Plan::kPers256x256G4;
    }
  } else if (use_large && m64 == 4096) {
    if ((n64 == 12288 || n64 == 24576) && k64 == 4096) {
      plan = Plan::kPers256x256G4;
    } else if (n64 == 4096 && k64 == 12288) {
      plan = Plan::kPers256x192G2;
    }
  } else if (use_large && m64 >= 8192 && (m64 % 256) == 0 && (n64 % 256) == 0) {
    plan = Plan::kPers256x256G4;
  }

  if (plan == Plan::kNone) return std::nullopt;

  const int dev = activation.device().index();
  const bool needs_ws =
      (plan == Plan::kNP128x224SK3 || plan == Plan::kNP256x256SK3);
  if (needs_ws) {
    if (!ensure_device_ready(dev)) return std::nullopt;
  } else if (!dev_state(dev).ready.load(std::memory_order_acquire)) {
    // Only query num_mps cleanly outside capture (or default 60).
    int mps = 60;
    musaDeviceGetAttribute(&mps, musaDevAttrMultiProcessorCount, dev);
    dev_state(dev).num_mps = (mps > 0) ? mps : 60;
  }

  auto out = torch::empty({m64, n64},
                          activation.options().dtype(torch::kBFloat16));
  if (!is_16b_aligned(out.data_ptr())) return std::nullopt;

  XLLM_FP8_GUARD(dev);
  musaStream_t stream = XLLM_FP8_GET_STREAM(dev);
  const auto* a_ptr =
      reinterpret_cast<const mutlass::float_e4m3_t*>(activation.data_ptr());
  const auto* b_ptr =
      reinterpret_cast<const mutlass::float_e4m3_t*>(weight.data_ptr());
  const float* sfa_ptr = activation_scale.data_ptr<float>();
  const float* sfb_ptr = weight_scale.data_ptr<float>();
  auto* d_ptr = reinterpret_cast<mutlass::bfloat16_t*>(out.data_ptr());
  const int m = static_cast<int>(m64);
  const int n = static_cast<int>(n64);
  const int k = static_cast<int>(k64);
  const int num_mps = dev_state(dev).num_mps;
  float* p_ptr = dev_state(dev).d_partials;

  switch (plan) {
    case Plan::kNP128x224SK1:
      launch_np<Mp31Fp8RowwiseNP<128, 224, 4, false, TME::CacheHint::CACHE_NONE>, 1>(
          a_ptr, b_ptr, sfa_ptr, sfb_ptr, d_ptr, nullptr, m, n, k, stream);
      break;
    case Plan::kNP128x224SK3:
      launch_np<Mp31Fp8RowwiseNP<128, 224, 4, true, TME::CacheHint::CACHE_NONE>, 3>(
          a_ptr, b_ptr, sfa_ptr, sfb_ptr, d_ptr, p_ptr, m, n, k, stream);
      break;
    case Plan::kNP256x256SK3:
      launch_np<Mp31Fp8RowwiseNP<256, 256, 3, true, TME::CacheHint::CACHE_NONE>, 3>(
          a_ptr, b_ptr, sfa_ptr, sfb_ptr, d_ptr, p_ptr, m, n, k, stream);
      break;
    case Plan::kPers256x192G2:
      launch_pers<Mp31Fp8RowwisePers<256, 192, 3, 2,
                                     TME::CacheHint::CACHE_NORMAL,
                                     TME::CacheHint::CACHE_NORMAL>>(
          a_ptr, b_ptr, sfa_ptr, sfb_ptr, d_ptr, m, n, k, num_mps, stream);
      break;
    case Plan::kPers256x256G4:
      launch_pers<Mp31Fp8RowwisePers<256, 256, 3, 4,
                                     TME::CacheHint::CACHE_NORMAL,
                                     TME::CacheHint::CACHE_NORMAL>>(
          a_ptr, b_ptr, sfa_ptr, sfb_ptr, d_ptr, m, n, k, num_mps, stream);
      break;
    case Plan::kNone:
      return std::nullopt;
  }
  return out;
}

}  // namespace xllm::kernel::musa

#else  // !(USE_MUSA && XLLM_HAS_MUTLASS)

namespace xllm::kernel::musa {

void dit_fp8_mutlass_gemm_preinit(int /*device_index*/) {}

std::optional<torch::Tensor> try_dit_fp8_mutlass_rowwise_gemm(
    const torch::Tensor& /*activation*/,
    const torch::Tensor& /*activation_scale*/,
    const torch::Tensor& /*weight*/,
    const torch::Tensor& /*weight_scale*/) {
  return std::nullopt;
}

}  // namespace xllm::kernel::musa

#endif
