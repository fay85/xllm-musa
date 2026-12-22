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

#pragma once

// clang-format off
#include <musa_runtime.h>
#include <mutlass/bfloat16.h>
#include <mutlass/device_kernel.h>
#include <mutlass/mutlass.h>

#include <cmath>
#include <cstdint>
#include <mute/tensor.hpp>
#include <mute/atom/copy_atom.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>

#include "op_utils.hpp"
// clang-format on

namespace ffi = tvm::ffi;
using namespace mute;

template <int BlockM_,
          int BlockN_,
          int BlockK_,
          uint32_t kStages_,
          bool OutF32_>
struct W9tDenseSqmmaKernel {
  static constexpr int BlockM = BlockM_;
  static constexpr int BlockN = BlockN_;
  static constexpr int BlockK = BlockK_;
  static constexpr uint32_t kStages = kStages_;

  using ElementA = mutlass::bfloat16_t;
  using ElementB = mutlass::bfloat16_t;
  using ElementD = std::conditional_t<OutF32_, float, mutlass::bfloat16_t>;
  using ElementAccumulator = float;
  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = decltype(make_stride(int64_t{}, _1{}));
  using StrideB = decltype(make_stride(int64_t{}, _1{}));

  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
      mutlass::arch::Mp31,
      mutlass::arch::OpClassTensorOp,
      ElementA,
      StrideA,
      8,
      ElementB,
      StrideB,
      8,
      ElementAccumulator,
      TileShape,
      Shape<_1, _1, _1>,
      Int<kStages>,
      mutlass::gemm::KernelTme>::CollectiveOp;

  using TiledMma = typename CollectiveMma::TiledMma;
  using SmemLayoutA = typename CollectiveMma::SmemLayoutA;
  using SmemLayoutB = typename CollectiveMma::SmemLayoutB;

  static constexpr int NumLoadWarpSquads = 1;
  static constexpr int NumMmaWarpSquads =
      int(size(TiledMma{})) / mutlass::NumThreadsPerWarpSquad;
  static constexpr int SmemAlignmentBytes = 256;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr uint32_t MaxThreadsPerBlock =
      (NumLoadWarpSquads + NumMmaWarpSquads) * mutlass::NumThreadsPerWarpSquad;

  using PipelineAB = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<kStages, 2>;
  static constexpr int TmeBytesAB =
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) *
                             sizeof_bits_v<ElementA>) +
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutB{})) *
                             sizeof_bits_v<ElementB>);

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineAB[PipelineAB::NumBarriers];
  };
  struct SharedStorage {
    mute::array_aligned<ElementA, cosize_v<SmemLayoutA>, 256> smem_a;
    mute::array_aligned<ElementB, cosize_v<SmemLayoutB>, 256> smem_b;
  };
  static constexpr int SharedStorageSize = int(sizeof(SharedStorage));

  using TME_A = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                                       TME::CacheHint::CACHE_PERSIST>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementA const*>(nullptr)),
                  repeat_like(StrideA{}, int32_t(0)),
                  StrideA{}),
      take<0, 2>(SmemLayoutA{})));
  using TME_B = decltype(make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                                       TME::CacheHint::CACHE_NONE>(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<ElementB const*>(nullptr)),
                  repeat_like(StrideB{}, int32_t(0)),
                  StrideB{}),
      take<0, 2>(SmemLayoutB{})));

  struct Params {
    TME_A tme_a;
    TME_B tme_b;
    ElementD* ptr_d;
    int m, n, k, k_blocks_total, split_k;
  };

  static Params make_params(ElementA const* a,
                            ElementB const* b,
                            ElementD* d,
                            int m,
                            int n,
                            int k,
                            int split_k) {
    auto gA = make_tensor(
        make_gmem_ptr(a), make_shape(m, k), make_stride(int64_t(k), _1{}));
    auto gB = make_tensor(
        make_gmem_ptr(b), make_shape(n, k), make_stride(int64_t(k), _1{}));
    return Params{
        make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                      TME::CacheHint::CACHE_PERSIST>(
            MP31_TME_LOAD{}, gA, take<0, 2>(SmemLayoutA{})),
        make_tme_copy<TME::CacheHint::CACHE_NORMAL, TME::CacheHint::CACHE_NONE>(
            MP31_TME_LOAD{}, gB, take<0, 2>(SmemLayoutB{})),
        d,
        m,
        n,
        k,
        (k + BlockK - 1) / BlockK,
        split_k};
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
    mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
    BarrierStorage* bar_storage = reinterpret_cast<BarrierStorage*>(0);

    const int n_blk = static_cast<int>(blockIdx.x);
    const int m_blk = static_cast<int>(blockIdx.y);
    const int sk_id = static_cast<int>(blockIdx.z);
    const int k_per_sk =
        (params.k_blocks_total + params.split_k - 1) / params.split_k;
    const int kb0 = sk_id * k_per_sk;
    const int kb1 = min(params.k_blocks_total, kb0 + k_per_sk);
    if (kb0 >= kb1) return;

    const int ws = mutlass::canonical_warp_squad_idx();
    const int warp_in_ws = mutlass::canonical_warp_idx_sync() & 3;
    const bool is_producer = (ws == 0);

    typename PipelineAB::Params pipe_params;
    pipe_params.transaction_bytes = TmeBytesAB;
    pipe_params.num_consumers = NumMmaWarpSquads * 4;
    pipe_params.num_producers = 1;
    PipelineAB pipeline(pipe_params,
                        reinterpret_cast<uint64_t>(&bar_storage->PipelineAB));
    __syncthreads();

    auto sA = make_tensor(make_smem_ptr(storage.smem_a.begin()), SmemLayoutA{});
    auto sB = make_tensor(make_smem_ptr(storage.smem_b.begin()), SmemLayoutB{});

    if (is_producer) {
      if (warp_in_ws == 0) {
        auto cta_tme_a = params.tme_a.get_slice(0);
        auto cta_tme_b = params.tme_b.get_slice(0);
        auto gA = local_tile(
            params.tme_a.get_tme_tensor(make_shape(params.m, params.k)),
            make_shape(Int<BlockM>{}, Int<BlockK>{}),
            make_coord(m_blk, _));
        auto gB = local_tile(
            params.tme_b.get_tme_tensor(make_shape(params.n, params.k)),
            make_shape(Int<BlockN>{}, Int<BlockK>{}),
            make_coord(n_blk, _));
        auto pw =
            mutlass::make_producer_start_state_warpspecialized<PipelineAB>();
        for (int kb = kb0; kb < kb1; ++kb) {
          pipeline.producer_acquire(pw);
          const uint32_t bar_id = pipeline.producer_get_barrier_id(pw);
          const int stage = int(pw.index());
          copy(params.tme_a.with(bar_id),
               cta_tme_a.partition_S(gA(_, _, kb)),
               cta_tme_a.partition_D(sA(_, _, stage)));
          copy(params.tme_b.with(bar_id),
               cta_tme_b.partition_S(gB(_, _, kb)),
               cta_tme_b.partition_D(sB(_, _, stage)));
          ++pw;
        }
      }
    } else {
      const int ctid = int(threadIdx.x) - int(mutlass::NumThreadsPerWarpSquad);
      TiledMma tiled_mma;
      auto thr_mma = tiled_mma.get_thread_slice(ctid);
      auto rAcc = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
      fill(rAcc, ElementAccumulator(0));
      auto tCrA = thr_mma.make_fragment_A(thr_mma.partition_A(sA));
      auto tCrB = thr_mma.make_fragment_B(thr_mma.partition_B(sB));
      typename PipelineAB::PipelineState pr;
      for (int kb = kb0; kb < kb1; ++kb) {
        pipeline.consumer_wait(pr);
        const int stage = int(pr.index());
        MUTE_UNROLL
        for (int k_sub = 0; k_sub < size<2>(tCrA); ++k_sub) {
          mute::gemm(tiled_mma,
                     tCrA(_, _, k_sub, stage),
                     tCrB(_, _, k_sub, stage),
                     rAcc);
        }
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait();
        pipeline.consumer_release(pr);
        ++pr;
      }
      ElementD* dst_base =
          params.ptr_d + static_cast<int64_t>(sk_id) * params.m * params.n;
      auto mD = make_tensor(make_gmem_ptr(dst_base),
                            make_shape(params.m, params.n),
                            make_stride(int64_t(params.n), _1{}));
      auto gD = local_tile(mD,
                           make_shape(Int<BlockM>{}, Int<BlockN>{}),
                           make_coord(m_blk, n_blk));
      auto tCgD = thr_mma.partition_C(gD);
      auto tCcD = thr_mma.partition_C(
          make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{})));
      const uint32_t m0 = uint32_t(m_blk) * uint32_t(BlockM);
      const uint32_t n0 = uint32_t(n_blk) * uint32_t(BlockN);
      if (m0 + uint32_t(BlockM) <= uint32_t(params.m) &&
          n0 + uint32_t(BlockN) <= uint32_t(params.n)) {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rAcc); ++i) tCgD(i) = ElementD(rAcc(i));
      } else {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rAcc); ++i) {
          auto c = tCcD(i);
          if (m0 + uint32_t(get<0>(c)) < uint32_t(params.m) &&
              n0 + uint32_t(get<1>(c)) < uint32_t(params.n))
            tCgD(i) = ElementD(rAcc(i));
        }
      }
    }
  }
};

template <int BM, int BN, uint32_t ST, bool OutF32>
static void launch_dense(const void* A,
                         const void* W,
                         void* D,
                         int M,
                         int N,
                         int K,
                         int sk,
                         musaStream_t s) {
  using KT = W9tDenseSqmmaKernel<BM, BN, 64, ST, OutF32>;
  auto p = KT::make_params(reinterpret_cast<const mutlass::bfloat16_t*>(A),
                           reinterpret_cast<const mutlass::bfloat16_t*>(W),
                           reinterpret_cast<typename KT::ElementD*>(D),
                           M,
                           N,
                           K,
                           sk);
  dim3 g(static_cast<uint32_t>(N / BN),
         static_cast<uint32_t>((M + BM - 1) / BM),
         static_cast<uint32_t>(sk));
  mutlass::device_kernel<KT>
      <<<g, KT::MaxThreadsPerBlock, KT::SharedStorageSize, s>>>(p);
}

namespace xllm::dsv41::detail {
inline void check_tensor(ffi::TensorView t,
                         ffi::TensorView ref,
                         int code,
                         int bits) {
  CHECK_INPUT(t);
  CHECK_DEVICE(t, ref);
  TVM_FFI_ICHECK(t.dtype().code == code && t.dtype().bits == bits &&
                 t.dtype().lanes == 1)
      << "Unexpected tensor dtype";
}
inline void check_integer(ffi::TensorView t, ffi::TensorView ref) {
  CHECK_INPUT(t);
  CHECK_DEVICE(t, ref);
  TVM_FFI_ICHECK(t.dtype().code == kDLInt &&
                 (t.dtype().bits == 32 || t.dtype().bits == 64) &&
                 t.dtype().lanes == 1)
      << "Expected int32 or int64";
}
inline void check_matrix(ffi::TensorView a,
                         ffi::TensorView w,
                         ffi::TensorView out,
                         int alignment) {
  CHECK_MUSA(a);
  CHECK_INPUT(a);
  CHECK_DIM(2, a);
  CHECK_DIM(2, w);
  CHECK_DIM(2, out);
  check_tensor(a, a, kDLBfloat, 16);
  check_tensor(w, a, kDLBfloat, 16);
  check_tensor(out, a, kDLBfloat, 16);
  TVM_FFI_ICHECK(a.size(0) > 0 && a.size(0) <= 128 && a.size(1) > 0 &&
                 a.size(1) % 64 == 0);
  TVM_FFI_ICHECK(w.size(0) > 0 && w.size(0) % alignment == 0 &&
                 w.size(1) == a.size(1));
  TVM_FFI_ICHECK(out.size(0) == a.size(0) && out.size(1) == w.size(0));
  TVM_FFI_ICHECK(a.size(1) <= INT32_MAX && w.size(0) <= INT32_MAX / a.size(0));
}
}  // namespace xllm::dsv41::detail
