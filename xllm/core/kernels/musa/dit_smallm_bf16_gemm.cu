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

#include "dit_smallm_bf16_gemm.h"

#include <cstdlib>
#include <cstring>

#if defined(USE_MUSA) && defined(XLLM_HAS_MUTLASS)

#if __has_include(<c10/musa/MUSAGuard.h>)
#include <c10/musa/MUSAGuard.h>
#define XLLM_SMALLM_GET_STREAM(dev) \
  static_cast<musaStream_t>(c10::musa::getCurrentMUSAStream(dev).stream())
#define XLLM_SMALLM_GUARD(dev) c10::musa::OptionalMUSAGuard _smallm_guard(dev)
#define XLLM_SMALLM_CHECK_LAST_ERR() TORCH_MUSA_CHECK(musaGetLastError())
#else
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#define XLLM_SMALLM_GET_STREAM(dev) \
  reinterpret_cast<musaStream_t>(at::cuda::getCurrentCUDAStream(dev).stream())
#define XLLM_SMALLM_GUARD(dev) at::cuda::OptionalCUDAGuard _smallm_guard(dev)
#define XLLM_SMALLM_CHECK_LAST_ERR() C10_CUDA_CHECK(cudaGetLastError())
#endif
#include <musa_bf16.h>
#include <musa_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

#include <mute/tensor.hpp>
#include <mutlass/device_kernel.h>
#include <mutlass/gemm/collective/collective_builder.hpp>
#include <mutlass/mutlass.h>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"

namespace xllm::kernel::musa {
namespace {

using namespace mute;

constexpr int kMaxDevices = 16;
// Max partial footprint: 1024_gate_up FP32 (72 * 256 * 256 * 4 = 18 MiB) <= 20 MiB.
constexpr size_t kPartialWorkspaceBytes = 20ULL * 1024 * 1024;
constexpr int kMaxWorksPerSched = 512;
constexpr int kMaxOffsPerSched = 64;
constexpr int kMaxDescsPerSched = 64;

bool read_env_flag(const char* name, bool default_val) {
  const char* val = std::getenv(name);
  if (!val || !*val) return default_val;
  if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 ||
      std::strcmp(val, "FALSE") == 0 || std::strcmp(val, "off") == 0) {
    return false;
  }
  return true;
}

bool env_smallm_enabled() {
  static const bool enabled = read_env_flag("XLLM_DIT_SMALLM_BF16_GEMM", true);
  return enabled;
}

bool env_splitk_fp32() {
  static const bool fp32 = read_env_flag("XLLM_DIT_SMALLM_SPLITK_FP32", true);
  return fp32;
}

bool env_m512_enabled() {
  // Default disabled: on sj5 (MUSA 4.3.10 / driver 5.1.0), muDNN NT executes
  // M=512 (1024_mlp_out 155.7us, 1024_gate_up 285.1us) faster than HybSK in
  // real 8-GPU E2E (+8 to +21ms regression if enabled). Set
  // XLLM_DIT_SMALLM_M512=1 to opt in on older drivers/boards.
  static const bool enabled = read_env_flag("XLLM_DIT_SMALLM_M512", false);
  return enabled;
}

bool env_m512_gateup_enabled() {
  static const bool enabled = read_env_flag("XLLM_DIT_SMALLM_M512_GATEUP", true);
  return enabled;
}

bool env_m128_qkv_enabled() {
  static const bool enabled = read_env_flag("XLLM_DIT_SMALLM_M128_QKV", true);
  return enabled;
}

bool env_m128_gateup_enabled() {
  static const bool enabled =
      read_env_flag("XLLM_DIT_SMALLM_M128_GATEUP", true);
  return enabled;
}

bool env_m256_enabled() {
  static const bool enabled = read_env_flag("XLLM_DIT_SMALLM_M256", true);
  return enabled;
}

inline bool is_16b_aligned(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

// =========================================================================
// 1. Non-Persistent MP31 MUTLASS SQMMA+TME Kernel (UseSeq=false, single-tile)
//    Used for all M=128 shapes:
//      - (128,  4096,  4096): 64x160x64, s4, SK=1 (52 CTAs, 0 workspace!)
//      - (128,  4096, 12288): 128x224x64, s4, SK=3 (57 CTAs = 95% MPs!)
//      - (128, 12288,  4096): 128x224x64, s4, SK=1 (55 CTAs, 0 workspace!)
//      - (128, 24576,  4096): 128x224x64, s4, SK=1 (110 CTAs, 0 workspace!)
// =========================================================================
template <int BlockM, int BlockN, uint32_t kStages, bool IsSplitK,
          typename PartialT = float,
          TME::CacheHint BOuterHint = TME::CacheHint::CACHE_NONE>
struct Mp31Bf16NP {
  using ElementA = mutlass::bfloat16_t;
  using ElementB = mutlass::bfloat16_t;
  using ElementD = mutlass::bfloat16_t;
  using ElementAccumulator = float;
  static constexpr int BlockK = 64;

  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = Stride<int64_t, _1, int64_t>;
  using StrideB = Stride<int64_t, _1, int64_t>;
  using StrideD = Stride<int64_t, _1, int64_t>;

  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
      mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
      ElementA, StrideA, 2, ElementB, StrideB, 2,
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
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * 16) +
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) * 16);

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
                  repeat_like(StrideA{}, int32_t(0)),
                  StrideA{}),
      take<0, 2>(SmemLayoutA{})));
  using TME_B = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                                       BOuterHint>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementB const*>(nullptr)),
                  repeat_like(StrideB{}, int32_t(0)),
                  StrideB{}),
      take<0, 2>(SmemLayoutB{})));

  struct Params {
    TME_A tme_a;
    TME_B tme_b;
    ElementD* ptr_d;
    PartialT* ptr_p;
    StrideD sd;
    int m, n, k, num_m, num_n, k_blocks, split_k;
  };

  static Params make_params(ElementA const* a,
                            ElementB const* b,
                            ElementD* d,
                            PartialT* p,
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
        d,
        p,
        sd,
        m,
        n,
        k,
        (m + BlockM - 1) / BlockM,
        (n + BlockN - 1) / BlockN,
        k / BlockK,
        split_k};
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
          make_shape(Int<BlockM>{}, Int<BlockK>{}, _1{}),
          make_coord(_, _, _));
      auto gB_full = local_tile(
          params.tme_b.get_tme_tensor(make_shape(params.n, params.k, 1)),
          make_shape(Int<BlockN>{}, Int<BlockK>{}, _1{}),
          make_coord(_, _, _));
      MUTLASS_PRAGMA_NO_UNROLL
      for (int it = 0; it < k_count; ++it) {
        int st = int(pw.index());
        if (is_tme) {
          pipeline.producer_acquire(pw);
          uint32_t bid = pipeline.producer_get_barrier_id(pw);
          uint32_t kb = uint32_t(k_start + it);
          copy(params.tme_a.with(bid),
               cta_a.partition_S(
                   gA_full(_, _, _0{}, uint32_t(m_idx), kb, 0u)),
               cta_a.partition_D(sA(_, _, st)));
          copy(params.tme_b.with(bid),
               cta_b.partition_S(
                   gB_full(_, _, _0{}, uint32_t(n_idx), kb, 0u)),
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
        auto mD = make_tensor(
            make_gmem_ptr(params.ptr_d), make_shape(params.m, params.n, 1), params.sd);
        auto gD = local_tile(
            mD, make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}), make_coord(_, _, _));
        auto tCgD = thr.partition_C(gD(_, _, _0{}, m_idx, n_idx, 0));
        if ((m_idx + 1) * BlockM <= params.m &&
            (n_idx + 1) * BlockN <= params.n) {
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) tCgD(i) = ElementD(rAcc(i));
        } else {
          auto cD = make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{}));
          auto tCcD = thr.partition_C(cD);
          int rm = params.m - m_idx * BlockM, rn = params.n - n_idx * BlockN;
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) {
            if (int(get<0>(tCcD(i))) < rm && int(get<1>(tCcD(i))) < rn) {
              tCgD(i) = ElementD(rAcc(i));
            }
          }
        }
      } else {
        PartialT* base = params.ptr_p + static_cast<size_t>(sk_id) * params.m * params.n;
        auto mP = make_tensor(
            make_gmem_ptr(base), make_shape(params.m, params.n, 1), params.sd);
        auto gP = local_tile(
            mP, make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}), make_coord(_, _, _));
        auto tCgP = thr.partition_C(gP(_, _, _0{}, m_idx, n_idx, 0));
        if ((m_idx + 1) * BlockM <= params.m &&
            (n_idx + 1) * BlockN <= params.n) {
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) tCgP(i) = PartialT(rAcc(i));
        } else {
          auto cD = make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{}));
          auto tCcD = thr.partition_C(cD);
          int rm = params.m - m_idx * BlockM, rn = params.n - n_idx * BlockN;
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) {
            if (int(get<0>(tCcD(i))) < rm && int(get<1>(tCcD(i))) < rn) {
              tCgP(i) = PartialT(rAcc(i));
            }
          }
        }
      }
    }
  }
};

// =========================================================================
// 2. Persistent 60-MP M-Locked Hybrid Stream-K Kernel (M=512)
//    - Uses OrderedSequenceBarrier (required on MP31 multi-tile multi-squad)
//    - Uses __musa_loop_transparent_outermost() for zero-stall tile pipelining
//    - (512,  4096, 12288): 128x256x64, s4, 15 M-locked quads (dp_n=15, sk_n=1)
//    - (512, 24576,  4096): 256x256x64, s3, 30 M-locked pairs (dp_n=90, sk_n=6)
// =========================================================================
struct alignas(16) WorkItem {
  int32_t m_idx, n_idx, k_start, k_count, slot, p0, p1, p2;
};

struct SplitTileDesc {
  int32_t tile_m, tile_n, slot_begin, slot_count;
};

template <int BlockM, int BlockN, uint32_t kStages, typename PartialT,
          TME::CacheHint BOuterHint = TME::CacheHint::CACHE_NORMAL>
struct Mp31Bf16HybSK {
  using ElementA = mutlass::bfloat16_t;
  using ElementB = mutlass::bfloat16_t;
  using ElementD = mutlass::bfloat16_t;
  using ElementAccumulator = float;
  static constexpr int BlockK = 64;

  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = Stride<int64_t, _1, int64_t>;
  using StrideB = Stride<int64_t, _1, int64_t>;
  using StrideD = Stride<int64_t, _1, int64_t>;

  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
      mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp,
      ElementA, StrideA, 2, ElementB, StrideB, 2,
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
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * 16) +
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) * 16);

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineAB[PipelineAB::NumBarriers];
    uint8_t PipelineSeq[PipelineSeq::NumBarriers];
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
                  repeat_like(StrideA{}, int32_t(0)),
                  StrideA{}),
      take<0, 2>(SmemLayoutA{})));
  using TME_B = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                                       BOuterHint>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementB const*>(nullptr)),
                  repeat_like(StrideB{}, int32_t(0)),
                  StrideB{}),
      take<0, 2>(SmemLayoutB{})));

  struct Params {
    TME_A tme_a;
    TME_B tme_b;
    ElementD* ptr_d;
    PartialT* ptr_p;
    const WorkItem* works;
    const int32_t* offs;
    StrideD sd;
    int m, n, k;
  };

  static Params make_params(ElementA const* a,
                            ElementB const* b,
                            ElementD* d,
                            PartialT* p,
                            const WorkItem* works,
                            const int32_t* offs,
                            int m,
                            int n,
                            int k) {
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
        d,
        p,
        works,
        offs,
        sd,
        m,
        n,
        k};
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

    typename PipelineSeq::Params sp{};
    sp.group_size = 4;
    sp.group_id = is_cons ? (squad - 1) : 0;
    PipelineSeq pseq(sp, PipelineAB::NumBarriers);
    __syncthreads();

    const int wb = params.offs[blockIdx.x];
    const int we = params.offs[blockIdx.x + 1];

    if (is_prod) {
      auto cta_a = params.tme_a.get_slice(0);
      auto cta_b = params.tme_b.get_slice(0);
      auto gA_full = local_tile(
          params.tme_a.get_tme_tensor(make_shape(params.m, params.k, 1)),
          make_shape(Int<BlockM>{}, Int<BlockK>{}, _1{}),
          make_coord(_, _, _));
      auto gB_full = local_tile(
          params.tme_b.get_tme_tensor(make_shape(params.n, params.k, 1)),
          make_shape(Int<BlockN>{}, Int<BlockK>{}, _1{}),
          make_coord(_, _, _));
      MUTLASS_PRAGMA_NO_UNROLL
      for (int w = wb; w < we; ++w) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        const uint32_t mi = uint32_t(params.works[w].m_idx);
        const uint32_t ni = uint32_t(params.works[w].n_idx);
        const int ks = params.works[w].k_start;
        const int kc = params.works[w].k_count;
        MUTLASS_PRAGMA_NO_UNROLL
        for (int it = 0; it < kc; ++it) {
          int st = int(pw.index());
          if (is_tme) {
            pipeline.producer_acquire(pw);
            uint32_t bid = pipeline.producer_get_barrier_id(pw);
            uint32_t kb = uint32_t(ks + it);
            copy(params.tme_a.with(bid),
                 cta_a.partition_S(gA_full(_, _, _0{}, mi, kb, 0u)),
                 cta_a.partition_D(sA(_, _, st)));
            copy(params.tme_b.with(bid),
                 cta_b.partition_S(gB_full(_, _, _0{}, ni, kb, 0u)),
                 cta_b.partition_D(sB(_, _, st)));
          }
          ++pw;
        }
      }
    } else if (is_cons) {
      MUTLASS_PRAGMA_NO_UNROLL
      for (int w = wb; w < we; ++w) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        const int kc = params.works[w].k_count;
        TiledMma mma;
        auto thr = mma.get_thread_slice(int(threadIdx.x) - 128);
        auto rAcc = partition_fragment_C(mma, take<0, 2>(TileShape{}));
        fill(rAcc, 0.f);
        auto tCrA = thr.make_fragment_A(thr.partition_A(sA));
        auto tCrB = thr.make_fragment_B(thr.partition_B(sB));

        MUTLASS_PRAGMA_NO_UNROLL
        for (int it = 0; it < kc; ++it) {
          pipeline.consumer_wait(pr);
          pseq.wait();
          int st = int(pr.index());
          MUTE_UNROLL
          for (int ksub = 0; ksub < size<2>(tCrA); ++ksub) {
            mute::gemm(mma, tCrA(_, _, ksub, st), tCrB(_, _, ksub, st), rAcc);
          }
          mate::warpsquad_commit_batch();
          pseq.arrive();
          mate::warpsquad_wait<0>();
          pipeline.consumer_release(pr);
          ++pr;
        }

        const int sl = params.works[w].slot;
        if (sl < 0) {
          const int mi = params.works[w].m_idx;
          const int ni = params.works[w].n_idx;
          auto mD = make_tensor(make_gmem_ptr(params.ptr_d),
                                make_shape(params.m, params.n, 1),
                                params.sd);
          auto gD = local_tile(mD,
                               make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}),
                               make_coord(_, _, _));
          auto tCgD = thr.partition_C(gD(_, _, _0{}, mi, ni, 0));
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) tCgD(i) = ElementD(rAcc(i));
        } else {
          PartialT* sp_ptr =
              params.ptr_p + static_cast<size_t>(sl) * (BlockM * BlockN);
          auto mP = make_tensor(make_gmem_ptr(sp_ptr),
                                make_shape(Int<BlockM>{}, Int<BlockN>{}),
                                make_stride(Int<BlockN>{}, _1{}));
          auto tCgP = thr.partition_C(mP);
          MUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < size(rAcc); ++i) tCgP(i) = PartialT(rAcc(i));
        }
      }
    }
  }
};

// =========================================================================
// 3. Zero-Fence Vectorized Split-K & Warp-Parallel HybSK Reduction Kernels
// =========================================================================
template <int SK, typename PartialT>
__global__ void __launch_bounds__(256, 4)
fast_reduce_np_kernel(const PartialT* __restrict__ partials,
                      uint4* __restrict__ out,
                      int n_u4) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (; i < n_u4; i += stride) {
    if constexpr (std::is_same_v<PartialT, float>) {
      const int n_f4 = n_u4 * 2;
      const float4* fp = reinterpret_cast<const float4*>(partials);
      float4 x0 = fp[2 * i], x1 = fp[2 * i + 1];
      #pragma unroll
      for (int s = 1; s < SK; ++s) {
        const float4 y0 = fp[static_cast<size_t>(s) * n_f4 + 2 * i];
        const float4 y1 = fp[static_cast<size_t>(s) * n_f4 + 2 * i + 1];
        x0.x += y0.x; x0.y += y0.y; x0.z += y0.z; x0.w += y0.w;
        x1.x += y1.x; x1.y += y1.y; x1.z += y1.z; x1.w += y1.w;
      }
      uint4 ov;
      ov.x = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x0.x))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x0.y))) << 16);
      ov.y = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x0.z))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x0.w))) << 16);
      ov.z = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x1.x))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x1.y))) << 16);
      ov.w = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x1.z))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(x1.w))) << 16);
      out[i] = ov;
    } else {
      const uint4* bp = reinterpret_cast<const uint4*>(partials);
      float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int s = 0; s < SK; ++s) {
        const uint4 r = bp[static_cast<size_t>(s) * n_u4 + i];
        const uint32_t w[4] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
          a[2 * k] += __uint_as_float(w[k] << 16);
          a[2 * k + 1] += __uint_as_float(w[k] & 0xffff0000u);
        }
      }
      uint4 ov;
      uint32_t* po = &ov.x;
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        po[k] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[2 * k]))) |
                (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[2 * k + 1]))) << 16);
      }
      out[i] = ov;
    }
  }
}

template <int BlockM, int BlockN, typename PartialT, int KPar>
__global__ void __launch_bounds__(256, 4)
fixup_warp_kpar_kernel(const PartialT* __restrict__ partials,
                       mt_bfloat16* __restrict__ D,
                       const SplitTileDesc* __restrict__ descs,
                       int n_sp,
                       int N,
                       int bpt) {
  const int idx_tile = blockIdx.x / bpt;
  const int sub = blockIdx.x % bpt;
  if (idx_tile >= n_sp) return;
  const SplitTileDesc desc = descs[idx_tile];
  const int m0 = desc.tile_m * BlockM;
  const int n0 = desc.tile_n * BlockN;
  const int sb = desc.slot_begin;
  const int sc = desc.slot_count;

  constexpr int te = BlockM * BlockN;
  constexpr int tv8 = te / 8;
  constexpr int vecs_per_block = 256 / KPar;

  const int lane_k = threadIdx.x & (KPar - 1);
  const int v_local = threadIdx.x / KPar;
  const int stride = bpt * vecs_per_block;

  for (int v = sub * vecs_per_block + v_local; v < tv8; v += stride) {
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (std::is_same_v<PartialT, float>) {
      for (int s = lane_k; s < sc; s += KPar) {
        const float4* p =
            reinterpret_cast<const float4*>(
                partials + static_cast<size_t>(sb + s) * te) +
            v * 2;
        const float4 x0 = p[0], x1 = p[1];
        a[0] += x0.x; a[1] += x0.y; a[2] += x0.z; a[3] += x0.w;
        a[4] += x1.x; a[5] += x1.y; a[6] += x1.z; a[7] += x1.w;
      }
    } else {
      for (int s = lane_k; s < sc; s += KPar) {
        const uint4 raw =
            reinterpret_cast<const uint4*>(
                partials + static_cast<size_t>(sb + s) * te)[v];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          a[2 * i] += __uint_as_float(w[i] << 16);
          a[2 * i + 1] += __uint_as_float(w[i] & 0xffff0000u);
        }
      }
    }
    #pragma unroll
    for (int off = KPar / 2; off >= 1; off >>= 1) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        a[i] += __shfl_xor_sync(0xffffffffu, a[i], off);
      }
    }
    if (lane_k == 0) {
      uint4 ov;
      ov.x = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[0]))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[1]))) << 16);
      ov.y = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[2]))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[3]))) << 16);
      ov.z = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[4]))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[5]))) << 16);
      ov.w = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[6]))) |
             (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(a[7]))) << 16);
      const int elem = v * 8;
      const int lm = elem / BlockN;
      const int ln = elem - lm * BlockN;
      *reinterpret_cast<uint4*>(
          D + static_cast<size_t>(m0 + lm) * N + (n0 + ln)) = ov;
    }
  }
}

// =========================================================================
// 4. Static Per-Device Workspace & Pre-Built Schedules (Graph-Capture Safe!)
// =========================================================================
struct DeviceSchedule {
  WorkItem* d_works = nullptr;
  int32_t* d_offs = nullptr;
  SplitTileDesc* d_descs = nullptr;
  int grid_ctas = 0;
  int n_sp = 0;
  int bpt_k4 = 1;
  int bpt_k8 = 1;
};

struct DeviceState {
  std::atomic<bool> initialized{false};
  std::mutex mu;
  bool is_mp31 = false;
  void* d_partials = nullptr;
  DeviceSchedule sched_1024_mlp_out;  // (512, 4096, 12288) 128x256
  DeviceSchedule sched_1024_gate_up;  // (512, 24576, 4096) 256x256
};

DeviceState g_dev_states[kMaxDevices];

void build_hyb_mlocked_host(int num_m,
                            int num_n,
                            int k_blocks,
                            std::vector<WorkItem>& works,
                            std::vector<int32_t>& offs,
                            std::vector<SplitTileDesc>& descs) {
  constexpr int P = 60;
  const int groups = P / num_m;
  std::vector<std::vector<WorkItem>> pc(P);
  descs.clear();
  int next_slot = 0;

  const int dp_n = (num_n >= groups) ? (num_n / groups) * groups : 0;
  for (int ni = 0; ni < dp_n; ++ni) {
    const int q = ni % groups;
    for (int mi = 0; mi < num_m; ++mi) {
      pc[q * num_m + mi].push_back({mi, ni, 0, k_blocks, -1, 0, 0, 0});
    }
  }
  const int sk_n = num_n - dp_n;
  if (sk_n > 0) {
    const int W = sk_n * k_blocks;
    std::vector<int> n_sc(sk_n, 1), n_cur(sk_n, 0);
    std::vector<std::vector<int>> mn_sb(sk_n, std::vector<int>(num_m, -1));
    for (int lni = 0; lni < sk_n; ++lni) {
      const int tb = lni * k_blocks, te = (lni + 1) * k_blocks;
      int qf = static_cast<int>((static_cast<int64_t>(tb) * groups) / W);
      while ((static_cast<int64_t>(W) * (qf + 1)) / groups <= tb) ++qf;
      int ql = static_cast<int>((static_cast<int64_t>(te - 1) * groups) / W);
      while ((static_cast<int64_t>(W) * (ql + 1)) / groups <= (te - 1)) ++ql;
      if (qf < ql) {
        n_sc[lni] = ql - qf + 1;
        for (int mi = 0; mi < num_m; ++mi) {
          mn_sb[lni][mi] = next_slot;
          descs.push_back({mi, dp_n + lni, next_slot, n_sc[lni]});
          next_slot += n_sc[lni];
        }
      }
    }
    for (int q = 0; q < groups; ++q) {
      const int ib = static_cast<int>((static_cast<int64_t>(W) * q) / groups);
      const int ie =
          static_cast<int>((static_cast<int64_t>(W) * (q + 1)) / groups);
      int cur = ib;
      while (cur < ie) {
        const int lni = cur / k_blocks;
        const int ks = cur - lni * k_blocks;
        const int ce = std::min(ie, (lni + 1) * k_blocks);
        const int ni = dp_n + lni;
        const int lsid = (n_sc[lni] > 1) ? n_cur[lni]++ : 0;
        for (int mi = 0; mi < num_m; ++mi) {
          const int sl =
              (mn_sb[lni][mi] >= 0) ? (mn_sb[lni][mi] + lsid) : -1;
          pc[q * num_m + mi].push_back({mi, ni, ks, ce - cur, sl, 0, 0, 0});
        }
        cur = ce;
      }
    }
  }
  works.clear();
  offs.assign(P + 1, 0);
  for (int p = 0; p < P; ++p) {
    offs[p] = static_cast<int>(works.size());
    for (const auto& w : pc[p]) works.push_back(w);
  }
  offs[P] = static_cast<int>(works.size());
}

bool upload_schedule(int bm,
                     int bn,
                     int num_m,
                     int num_n,
                     int k_blocks,
                     DeviceSchedule& out) {
  std::vector<WorkItem> hw;
  std::vector<int32_t> ho;
  std::vector<SplitTileDesc> hd;
  build_hyb_mlocked_host(num_m, num_n, k_blocks, hw, ho, hd);
  out.grid_ctas = 60;
  out.n_sp = static_cast<int>(hd.size());
  const int tv8 = (bm * bn) / 8;
  auto calc_bpt = [&](int kpar) {
    if (out.n_sp <= 0) return 1;
    int vpb = 256 / kpar;
    int max_bpt = std::max(1, (tv8 + vpb - 1) / vpb);
    return std::min(max_bpt, std::max(1, (240 + out.n_sp - 1) / out.n_sp));
  };
  out.bpt_k4 = calc_bpt(4);
  out.bpt_k8 = calc_bpt(8);

  if (musaMalloc(&out.d_works, hw.size() * sizeof(WorkItem)) != musaSuccess)
    return false;
  if (musaMalloc(&out.d_offs, ho.size() * sizeof(int32_t)) != musaSuccess)
    return false;
  if (musaMemcpy(out.d_works,
                 hw.data(),
                 hw.size() * sizeof(WorkItem),
                 musaMemcpyHostToDevice) != musaSuccess)
    return false;
  if (musaMemcpy(out.d_offs,
                 ho.data(),
                 ho.size() * sizeof(int32_t),
                 musaMemcpyHostToDevice) != musaSuccess)
    return false;
  if (out.n_sp > 0) {
    if (musaMalloc(&out.d_descs, hd.size() * sizeof(SplitTileDesc)) !=
        musaSuccess)
      return false;
    if (musaMemcpy(out.d_descs,
                   hd.data(),
                   hd.size() * sizeof(SplitTileDesc),
                   musaMemcpyHostToDevice) != musaSuccess)
      return false;
  }
  return true;
}

bool stream_is_capturing(musaStream_t stream) {
  musaStreamCaptureStatus status = musaStreamCaptureStatusNone;
  if (musaStreamIsCapturing(stream, &status) != musaSuccess) return false;
  return status != musaStreamCaptureStatusNone;
}

bool ensure_device_state(int dev, musaStream_t stream, bool allow_alloc) {
  if (dev < 0 || dev >= kMaxDevices) return false;
  DeviceState& st = g_dev_states[dev];
  if (st.initialized.load(std::memory_order_acquire)) {
    return st.is_mp31 && st.d_partials != nullptr;
  }
  if (!allow_alloc || stream_is_capturing(stream)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(st.mu);
  if (st.initialized.load(std::memory_order_relaxed)) {
    return st.is_mp31 && st.d_partials != nullptr;
  }
  int prev_dev = -1;
  musaGetDevice(&prev_dev);
  if (prev_dev != dev) musaSetDevice(dev);

  musaDeviceProp prop{};
  bool ok = (musaGetDeviceProperties(&prop, dev) == musaSuccess) &&
            (prop.major > 3 || (prop.major == 3 && prop.minor >= 1)) &&
            (prop.multiProcessorCount >= 60);
  st.is_mp31 = ok;
  if (ok) {
    if (musaMalloc(&st.d_partials, kPartialWorkspaceBytes) != musaSuccess) {
      st.d_partials = nullptr;
      ok = false;
    }
  }
  if (ok) {
    ok = upload_schedule(128, 256, 4, 16, 192, st.sched_1024_mlp_out) &&
         upload_schedule(256, 256, 2, 96, 64, st.sched_1024_gate_up);
  }
  if (!ok && st.d_partials != nullptr) {
    musaFree(st.d_partials);
    st.d_partials = nullptr;
  }
  if (prev_dev >= 0 && prev_dev != dev) musaSetDevice(prev_dev);
  st.initialized.store(true, std::memory_order_release);
  return ok;
}

enum class SmallMShapeKind {
  kNone = 0,
  k512ToOut,    // (128,  4096,  4096) - 0 workspace!
  k512MlpOut,   // (128,  4096, 12288) - SK=3 (fp32/bf16 partials)
  k512ToQkv,    // (128, 12288,  4096) - 0 workspace!
  k512GateUp,   // (128, 24576,  4096) - 0 workspace! (Wave 8)
  k256ToOut,    // (256,  4096,  4096) - 0 workspace! (Wave 8 CFG2xSP4 512)
  k256MlpOut,   // (256,  4096, 12288) - 256x256 SK=3 (12 MiB <= 20 MiB ws)
  k256ToQkv,    // (256, 12288,  4096) - 256x256 SK=1, 0 workspace!
  k256GateUp,   // (256, 24576,  4096) - 256x256 SK=1, 0 workspace!
  k1024MlpOut,  // (512,  4096, 12288) - HybSK 128x256
  k1024GateUp,  // (512, 24576,  4096) - HybSK 256x256
};

SmallMShapeKind classify_shape(int64_t M, int64_t N, int64_t K) {
  if (M == 128) {
    if (N == 4096 && K == 4096) return SmallMShapeKind::k512ToOut;
    if (N == 4096 && K == 12288) return SmallMShapeKind::k512MlpOut;
    if (N == 12288 && K == 4096 && env_m128_qkv_enabled()) {
      return SmallMShapeKind::k512ToQkv;
    }
    if (N == 24576 && K == 4096 && env_m128_gateup_enabled()) {
      return SmallMShapeKind::k512GateUp;
    }
  } else if (M == 256 && env_m256_enabled()) {
    if (N == 4096 && K == 4096) return SmallMShapeKind::k256ToOut;
    if (N == 4096 && K == 12288) return SmallMShapeKind::k256MlpOut;
    if (N == 12288 && K == 4096) return SmallMShapeKind::k256ToQkv;
    if (N == 24576 && K == 4096) return SmallMShapeKind::k256GateUp;
  } else if (M == 512 && env_m512_enabled()) {
    if (N == 4096 && K == 12288) return SmallMShapeKind::k1024MlpOut;
    if (N == 24576 && K == 4096 && env_m512_gateup_enabled()) {
      return SmallMShapeKind::k1024GateUp;
    }
  }
  return SmallMShapeKind::kNone;
}

inline bool shape_needs_workspace(SmallMShapeKind kind) {
  return kind == SmallMShapeKind::k512MlpOut ||
         kind == SmallMShapeKind::k256MlpOut ||
         kind == SmallMShapeKind::k1024MlpOut ||
         kind == SmallMShapeKind::k1024GateUp;
}

template <int BM, int BN, uint32_t S, int SK, typename PT, TME::CacheHint BH>
void launch_np(const mutlass::bfloat16_t* a,
               const mutlass::bfloat16_t* b,
               mutlass::bfloat16_t* d,
               void* workspace,
               int M,
               int N,
               int K,
               musaStream_t stream) {
  using Gemm = Mp31Bf16NP<BM, BN, S, (SK > 1), PT, BH>;
  const int num_m = (M + BM - 1) / BM;
  const int num_n = (N + BN - 1) / BN;
  dim3 grid(num_m * num_n, SK, 1);
  auto params =
      Gemm::make_params(a, b, d, reinterpret_cast<PT*>(workspace), M, N, K, SK);
  mutlass::device_kernel<Gemm>
      <<<grid, Gemm::MaxThreadsPerBlock, Gemm::SharedStorageSize, stream>>>(
          params);
  if constexpr (SK > 1) {
    fast_reduce_np_kernel<SK, PT><<<180, 256, 0, stream>>>(
        reinterpret_cast<const PT*>(workspace),
        reinterpret_cast<uint4*>(d),
        (M * N) / 8);
  }
}

template <int BM, int BN, uint32_t S, typename PT, int KPar>
void launch_hybsk(const mutlass::bfloat16_t* a,
                  const mutlass::bfloat16_t* b,
                  mutlass::bfloat16_t* d,
                  void* workspace,
                  const DeviceSchedule& sched,
                  int M,
                  int N,
                  int K,
                  musaStream_t stream) {
  using Gemm = Mp31Bf16HybSK<BM, BN, S, PT, TME::CacheHint::CACHE_NORMAL>;
  auto params = Gemm::make_params(a,
                                  b,
                                  d,
                                  reinterpret_cast<PT*>(workspace),
                                  sched.d_works,
                                  sched.d_offs,
                                  M,
                                  N,
                                  K);
  mutlass::device_kernel<Gemm>
      <<<sched.grid_ctas, Gemm::MaxThreadsPerBlock, Gemm::SharedStorageSize,
         stream>>>(params);
  if (sched.n_sp > 0) {
    const int bpt = (KPar == 8) ? sched.bpt_k8 : sched.bpt_k4;
    fixup_warp_kpar_kernel<BM, BN, PT, KPar>
        <<<sched.n_sp * bpt, 256, 0, stream>>>(
            reinterpret_cast<const PT*>(workspace),
            reinterpret_cast<mt_bfloat16*>(d),
            sched.d_descs,
            sched.n_sp,
            N,
            bpt);
  }
}

}  // namespace

void dit_smallm_bf16_gemm_preinit(int device_index) {
  if (!env_smallm_enabled()) return;
  int dev = device_index;
  if (dev < 0) {
    if (musaGetDevice(&dev) != musaSuccess) return;
  }
  ensure_device_state(dev, static_cast<musaStream_t>(nullptr), true);
}

bool dit_smallm_bf16_gemm_supported(const torch::Tensor& a,
                                    const torch::Tensor& b) {
  if (!env_smallm_enabled()) return false;
  if (!a.defined() || !b.defined()) return false;
  if (a.scalar_type() != torch::kBFloat16 ||
      b.scalar_type() != torch::kBFloat16) {
    return false;
  }
  if (!a.is_contiguous() || !b.is_contiguous()) return false;
  if (b.dim() != 2 || (a.dim() != 2 && a.dim() != 3)) return false;
  if (a.device() != b.device() || a.device().is_cpu()) return false;

  const int64_t M = (a.dim() == 3) ? (a.size(0) * a.size(1)) : a.size(0);
  const int64_t K = a.size(a.dim() - 1);
  const int64_t N = b.size(0);
  if (b.size(1) != K) return false;

  const SmallMShapeKind kind = classify_shape(M, N, K);
  if (kind == SmallMShapeKind::kNone) return false;
  if (!is_16b_aligned(a.data_ptr()) || !is_16b_aligned(b.data_ptr())) {
    return false;
  }

  int dev = static_cast<int>(a.get_device());
  if (dev < 0) {
    if (musaGetDevice(&dev) != musaSuccess) return false;
  }
  if (dev < 0 || dev >= kMaxDevices) return false;
  const musaStream_t stream = XLLM_SMALLM_GET_STREAM(dev);
  const DeviceState& st = g_dev_states[dev];
  if (st.initialized.load(std::memory_order_acquire)) {
    if (!st.is_mp31) return false;
    if (shape_needs_workspace(kind) && st.d_partials == nullptr) return false;
    return true;
  }
  // If not yet initialized, only intercept when we can safely initialize
  // outside graph capture (or for zero-workspace shapes after verifying MP31).
  if (stream_is_capturing(stream)) {
    return false;
  }
  return ensure_device_state(dev, stream, true);
}

torch::Tensor dit_smallm_bf16_gemm(const torch::Tensor& a,
                                   const torch::Tensor& b,
                                   std::optional<torch::Tensor> output_buf) {
  const int64_t M = (a.dim() == 3) ? (a.size(0) * a.size(1)) : a.size(0);
  const int64_t K = a.size(a.dim() - 1);
  const int64_t N = b.size(0);
  const SmallMShapeKind kind = classify_shape(M, N, K);

  torch::Tensor out;
  if (output_buf.has_value() && output_buf->defined()) {
    out = *output_buf;
  } else if (a.dim() == 3) {
    out = torch::empty({a.size(0), a.size(1), N}, a.options());
  } else {
    out = torch::empty({M, N}, a.options());
  }

  int dev = static_cast<int>(a.get_device());
  if (dev < 0) musaGetDevice(&dev);
  XLLM_SMALLM_GUARD(device_of(a));
  const musaStream_t stream = XLLM_SMALLM_GET_STREAM(dev);

  if (kind == SmallMShapeKind::kNone || !out.is_contiguous() ||
      !is_16b_aligned(out.data_ptr()) ||
      !ensure_device_state(dev, stream, true)) {
    auto a2d = a.reshape({M, K});
    auto out2d = out.reshape({M, N});
    torch::mm_out(out2d, a2d, b.t());
    return out;
  }

  const DeviceState& st = g_dev_states[dev];
  const auto* ptr_a =
      reinterpret_cast<const mutlass::bfloat16_t*>(a.data_ptr<at::BFloat16>());
  const auto* ptr_b =
      reinterpret_cast<const mutlass::bfloat16_t*>(b.data_ptr<at::BFloat16>());
  auto* ptr_d =
      reinterpret_cast<mutlass::bfloat16_t*>(out.data_ptr<at::BFloat16>());
  const bool fp32_partials = env_splitk_fp32();

  switch (kind) {
    case SmallMShapeKind::k512ToOut:
      launch_np<64, 160, 4, 1, float, TME::CacheHint::CACHE_NONE>(
          ptr_a, ptr_b, ptr_d, nullptr, int(M), int(N), int(K), stream);
      break;
    case SmallMShapeKind::k512MlpOut:
      if (fp32_partials) {
        launch_np<128, 224, 4, 3, float, TME::CacheHint::CACHE_NONE>(
            ptr_a, ptr_b, ptr_d, st.d_partials, int(M), int(N), int(K), stream);
      } else {
        launch_np<128, 224, 4, 3, mutlass::bfloat16_t, TME::CacheHint::CACHE_NONE>(
            ptr_a, ptr_b, ptr_d, st.d_partials, int(M), int(N), int(K), stream);
      }
      break;
    case SmallMShapeKind::k512ToQkv:
    case SmallMShapeKind::k512GateUp:
      launch_np<128, 224, 4, 1, float, TME::CacheHint::CACHE_NONE>(
          ptr_a, ptr_b, ptr_d, nullptr, int(M), int(N), int(K), stream);
      break;
    case SmallMShapeKind::k256ToOut:
      launch_np<128, 160, 4, 1, float, TME::CacheHint::CACHE_NONE>(
          ptr_a, ptr_b, ptr_d, nullptr, int(M), int(N), int(K), stream);
      break;
    case SmallMShapeKind::k256MlpOut:
      if (fp32_partials) {
        launch_np<256, 256, 3, 3, float, TME::CacheHint::CACHE_NONE>(
            ptr_a, ptr_b, ptr_d, st.d_partials, int(M), int(N), int(K), stream);
      } else {
        launch_np<256, 256, 3, 3, mutlass::bfloat16_t, TME::CacheHint::CACHE_NONE>(
            ptr_a, ptr_b, ptr_d, st.d_partials, int(M), int(N), int(K), stream);
      }
      break;
    case SmallMShapeKind::k256ToQkv:
    case SmallMShapeKind::k256GateUp:
      launch_np<256, 256, 3, 1, float, TME::CacheHint::CACHE_NONE>(
          ptr_a, ptr_b, ptr_d, nullptr, int(M), int(N), int(K), stream);
      break;
    case SmallMShapeKind::k1024MlpOut:
      if (fp32_partials) {
        launch_hybsk<128, 256, 4, float, 8>(ptr_a,
                                            ptr_b,
                                            ptr_d,
                                            st.d_partials,
                                            st.sched_1024_mlp_out,
                                            int(M),
                                            int(N),
                                            int(K),
                                            stream);
      } else {
        launch_hybsk<128, 256, 4, mutlass::bfloat16_t, 4>(ptr_a,
                                                          ptr_b,
                                                          ptr_d,
                                                          st.d_partials,
                                                          st.sched_1024_mlp_out,
                                                          int(M),
                                                          int(N),
                                                          int(K),
                                                          stream);
      }
      break;
    case SmallMShapeKind::k1024GateUp:
      if (fp32_partials) {
        launch_hybsk<256, 256, 3, float, 4>(ptr_a,
                                            ptr_b,
                                            ptr_d,
                                            st.d_partials,
                                            st.sched_1024_gate_up,
                                            int(M),
                                            int(N),
                                            int(K),
                                            stream);
      } else {
        launch_hybsk<256, 256, 3, mutlass::bfloat16_t, 4>(ptr_a,
                                                          ptr_b,
                                                          ptr_d,
                                                          st.d_partials,
                                                          st.sched_1024_gate_up,
                                                          int(M),
                                                          int(N),
                                                          int(K),
                                                          stream);
      }
      break;
    default:
      break;
  }

  XLLM_SMALLM_CHECK_LAST_ERR();
  return out;
}

}  // namespace xllm::kernel::musa

#else  // !(defined(USE_MUSA) && defined(XLLM_HAS_MUTLASS))

namespace xllm::kernel::musa {

void dit_smallm_bf16_gemm_preinit(int /*device_index*/) {}

bool dit_smallm_bf16_gemm_supported(const torch::Tensor& /*a*/,
                                    const torch::Tensor& /*b*/) {
  return false;
}

torch::Tensor dit_smallm_bf16_gemm(const torch::Tensor& a,
                                   const torch::Tensor& b,
                                   std::optional<torch::Tensor> output_buf) {
  if (output_buf.has_value() && output_buf->defined()) {
    const int64_t M = (a.dim() == 3) ? (a.size(0) * a.size(1)) : a.size(0);
    const int64_t K = a.size(a.dim() - 1);
    const int64_t N = b.size(0);
    auto out2d = output_buf->reshape({M, N});
    torch::mm_out(out2d, a.reshape({M, K}), b.t());
    return *output_buf;
  }
  return torch::nn::functional::linear(a, b);
}

}  // namespace xllm::kernel::musa

#endif  // defined(USE_MUSA) && defined(XLLM_HAS_MUTLASS)

