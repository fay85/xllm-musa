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

#include <musa_bf16.h>

#include <algorithm>
#include <climits>

#include "dsv41_bf16_sqmma_dense.hpp"

using namespace xllm::dsv41::detail;

template <int BlockM_,
          int BlockN_,
          int BlockK_,
          uint32_t kStages_,
          typename ElementOut_>
struct W9qBf16SkKernel {
  static constexpr int BlockM = BlockM_;
  static constexpr int BlockN = BlockN_;
  static constexpr int BlockK = BlockK_;
  static constexpr uint32_t kStages = kStages_;

  using ElementA = mutlass::bfloat16_t;
  using ElementB = mutlass::bfloat16_t;
  using ElementD = ElementOut_;
  using ElementAccumulator = float;
  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = decltype(make_stride(int64_t{}, _1{}));
  using StrideB = decltype(make_stride(int64_t{}, _1{}));
  using StrideD = decltype(make_stride(int64_t{}, _1{}, int64_t{}));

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
    StrideD stride_d;
    int m, n, k, k_blocks, split_k;
  };

  static Params make_params(ElementA const* a,
                            int64_t sa0,
                            ElementB const* b,
                            int64_t sb0,
                            ElementD* d,
                            int64_t sd0,
                            int64_t sd2,
                            int m,
                            int n,
                            int k,
                            int split_k) {
    auto gA =
        make_tensor(make_gmem_ptr(a), make_shape(m, k), make_stride(sa0, _1{}));
    auto gB =
        make_tensor(make_gmem_ptr(b), make_shape(n, k), make_stride(sb0, _1{}));
    return Params{
        make_tme_copy<TME::CacheHint::CACHE_NORMAL,
                      TME::CacheHint::CACHE_PERSIST>(
            MP31_TME_LOAD{}, gA, take<0, 2>(SmemLayoutA{})),
        make_tme_copy<TME::CacheHint::CACHE_NORMAL, TME::CacheHint::CACHE_NONE>(
            MP31_TME_LOAD{}, gB, take<0, 2>(SmemLayoutB{})),
        d,
        make_stride(sd0, _1{}, sd2),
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
    const int sk = static_cast<int>(blockIdx.y);
    const int m_blk = static_cast<int>(blockIdx.z);
    const int kb_per_sk =
        (params.k_blocks + params.split_k - 1) / params.split_k;
    const int kb0 = sk * kb_per_sk;
    const int kb1 = (kb0 + kb_per_sk < params.k_blocks) ? (kb0 + kb_per_sk)
                                                        : params.k_blocks;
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
      TiledMma tiled_mma;
      auto thr_mma = tiled_mma.get_thread_slice(
          int(threadIdx.x) - int(mutlass::NumThreadsPerWarpSquad));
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
      auto mD = make_tensor(make_gmem_ptr(params.ptr_d),
                            make_shape(params.m, params.n, params.split_k),
                            params.stride_d);
      auto gD = local_tile(mD,
                           make_shape(Int<BlockM>{}, Int<BlockN>{}, _1{}),
                           make_coord(m_blk, n_blk, sk));
      auto tCgD = thr_mma.partition_C(gD(_, _, _0{}));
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

__device__ __forceinline__ float v41_score(float x) {
  if (x < -20.0f) return expf(x * 0.5f);
  return sqrtf(x > 20.0f ? x : log1pf(expf(x)));
}
__device__ __forceinline__ uint64_t route_key(float score, int32_t expert) {
  constexpr uint32_t kSign = 0x80000000u;
  uint32_t encoded;
  if (isnan(score)) {
    encoded = UINT32_MAX;
  } else {
    const uint32_t bits = (score == 0.0f) ? 0u : __float_as_uint(score);
    encoded = (bits & kSign) ? ~bits : (bits ^ kSign);
  }
  return (static_cast<uint64_t>(encoded) << 9) |
         (511u - static_cast<uint32_t>(expert));
}
__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int32_t off) {
  return (static_cast<uint64_t>(
              __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), off))
          << 32) |
         static_cast<uint64_t>(
             __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), off));
}

template <int SplitK, int Experts, int Routes, typename IdT>
__global__ void __launch_bounds__(Experts)
    w9q_topk_1bar_vbias_kernel(const float* __restrict__ P,
                               const float* __restrict__ bias,
                               const float* __restrict__ vbias,
                               const IdT* __restrict__ input_ids,
                               int64_t image_token_id,
                               float* __restrict__ weights,
                               int64_t* __restrict__ indices,
                               int32_t M,
                               int32_t normalize,
                               float scale) {
  constexpr int kWarps = Experts / 32;
  const int32_t expert = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = expert & 31;
  const int32_t warp = expert >> 5;
  const int32_t token = static_cast<int32_t>(blockIdx.x);
  const int64_t stride_s = static_cast<int64_t>(M) * Experts;
  const int64_t base_off = static_cast<int64_t>(token) * Experts + expert;

  float logit = 0.0f;
#pragma unroll
  for (int s = 0; s < SplitK; ++s) {
    logit += P[static_cast<int64_t>(s) * stride_s + base_off];
  }
  const bool use_vis =
      (vbias != nullptr && input_ids != nullptr &&
       static_cast<int64_t>(input_ids[token]) == image_token_id);
  const float* row_bias = use_vis ? vbias : bias;
  const float original = v41_score(logit);
  uint64_t my_key = route_key(original + row_bias[expert], expert);

  __shared__ uint64_t s_wtop[Routes][kWarps];
  __shared__ float s_orig[Experts];
  s_orig[expert] = original;

#pragma unroll
  for (int r = 0; r < Routes; ++r) {
    uint64_t wk = my_key;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint64_t p = shfl_xor_u64(wk, off);
      if (p > wk) wk = p;
    }
    if (lane == 0) s_wtop[r][warp] = wk;
    if (my_key == wk) my_key = 0ull;
  }
  __syncthreads();
  if (warp != 0) return;

  int32_t used = 0;
  float total = 0.0f;
  float sel[Routes];
#pragma unroll
  for (int r = 0; r < Routes; ++r) {
    uint64_t best = (lane < kWarps) ? s_wtop[used][lane] : 0ull;
#pragma unroll
    for (int off = (kWarps > 8 ? 8 : 4); off > 0; off >>= 1) {
      const uint64_t p = shfl_xor_u64(best, off);
      if (p > best) best = p;
    }
    const int32_t id = 511 - static_cast<int32_t>(best & 511u);
    if (lane == 0) {
      indices[static_cast<int64_t>(token) * Routes + r] = id;
      sel[r] = s_orig[id];
      total += sel[r];
    }
    used += static_cast<int32_t>((id >> 5) == lane);
  }
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < Routes; ++r) {
      float w = sel[r];
      if (normalize) w /= (total + 1.0e-20f);
      weights[static_cast<int64_t>(token) * Routes + r] = w * scale;
    }
  }
}

static int w9q_gate_bf16_sk10_run(const void* A,
                                  const void* W,
                                  float* part,
                                  const float* bias,
                                  const float* vbias,
                                  const void* input_ids,
                                  int id_is_i32,
                                  int64_t image_token_id,
                                  float* out_w,
                                  int64_t* out_i,
                                  int M,
                                  int N,
                                  int K,
                                  int topk,
                                  int normalize,
                                  float scale,
                                  void* stream_v) {
  if (M <= 0 || M > 128 || K != 5120 ||
      !((N == 384 && topk == 6) || (N == 128 && topk == 3))) {
    return -1;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_v);
  const int split_k = (N == 384) ? 10 : 20;
  auto launch_gemm = [&](auto k_tag) {
    using KT = decltype(k_tag);
    auto params =
        KT::make_params(reinterpret_cast<mutlass::bfloat16_t const*>(A),
                        K,
                        reinterpret_cast<mutlass::bfloat16_t const*>(W),
                        K,
                        part,
                        N,
                        static_cast<int64_t>(M) * N,
                        M,
                        N,
                        K,
                        split_k);
    dim3 grid(static_cast<uint32_t>((N + KT::BlockN - 1) / KT::BlockN),
              static_cast<uint32_t>(split_k),
              static_cast<uint32_t>((M + KT::BlockM - 1) / KT::BlockM));
    mutlass::device_kernel<KT>
        <<<grid, KT::MaxThreadsPerBlock, KT::SharedStorageSize, stream>>>(
            params);
  };
  if (M <= 16)
    launch_gemm(W9qBf16SkKernel<16, 64, 64, 5, float>{});
  else if (M <= 32)
    launch_gemm(W9qBf16SkKernel<32, 64, 64, 5, float>{});
  else if (M <= 64)
    launch_gemm(W9qBf16SkKernel<64, 64, 64, 4, float>{});
  else
    launch_gemm(W9qBf16SkKernel<128, 64, 64, 3, float>{});

  if (N == 384) {
    if (id_is_i32) {
      w9q_topk_1bar_vbias_kernel<10, 384, 6, int32_t>
          <<<static_cast<uint32_t>(M), 384, 0, stream>>>(
              part,
              bias,
              vbias,
              reinterpret_cast<const int32_t*>(input_ids),
              image_token_id,
              out_w,
              out_i,
              M,
              normalize,
              scale);
    } else {
      w9q_topk_1bar_vbias_kernel<10, 384, 6, int64_t>
          <<<static_cast<uint32_t>(M), 384, 0, stream>>>(
              part,
              bias,
              vbias,
              reinterpret_cast<const int64_t*>(input_ids),
              image_token_id,
              out_w,
              out_i,
              M,
              normalize,
              scale);
    }
  } else {
    if (id_is_i32) {
      w9q_topk_1bar_vbias_kernel<20, 128, 3, int32_t>
          <<<static_cast<uint32_t>(M), 128, 0, stream>>>(
              part,
              bias,
              vbias,
              reinterpret_cast<const int32_t*>(input_ids),
              image_token_id,
              out_w,
              out_i,
              M,
              normalize,
              scale);
    } else {
      w9q_topk_1bar_vbias_kernel<20, 128, 3, int64_t>
          <<<static_cast<uint32_t>(M), 128, 0, stream>>>(
              part,
              bias,
              vbias,
              reinterpret_cast<const int64_t*>(input_ids),
              image_token_id,
              out_w,
              out_i,
              M,
              normalize,
              scale);
    }
  }
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

void dsv41_bf16_sqmma_gate(ffi::TensorView a,
                           ffi::TensorView w,
                           ffi::TensorView part,
                           ffi::TensorView bias,
                           ffi::Optional<ffi::TensorView> vbias,
                           ffi::Optional<ffi::TensorView> input_ids,
                           ffi::TensorView out_w,
                           ffi::TensorView out_i,
                           int64_t image_token_id,
                           int64_t topk,
                           bool normalize,
                           double scale) {
  CHECK_MUSA(a);
  CHECK_INPUT(a);
  CHECK_DIM(2, a);
  CHECK_DIM(2, w);
  check_tensor(a, a, kDLBfloat, 16);
  check_tensor(w, a, kDLBfloat, 16);
  check_tensor(part, a, kDLFloat, 32);
  check_tensor(bias, a, kDLFloat, 32);
  check_tensor(out_w, a, kDLFloat, 32);
  check_tensor(out_i, a, kDLInt, 64);
  int64_t m = a.size(0), k = a.size(1), n = w.size(0);
  TVM_FFI_ICHECK(m > 0 && m <= 128 && k == 5120 && w.size(1) == k);
  TVM_FFI_ICHECK((n == 384 && topk == 6) || (n == 128 && topk == 3));
  int64_t sk = n == 384 ? 10 : 20;
  TVM_FFI_ICHECK(part.numel() >= sk * m * n && bias.numel() >= n);
  TVM_FFI_ICHECK(out_w.numel() >= m * topk && out_i.numel() >= m * topk);
  if (vbias.has_value()) {
    check_tensor(vbias.value(), a, kDLFloat, 32);
    TVM_FFI_ICHECK(vbias.value().numel() >= n);
  }
  if (input_ids.has_value()) {
    check_integer(input_ids.value(), a);
    TVM_FFI_ICHECK(input_ids.value().numel() >= m);
  }
  ffi::MUSADeviceGuard guard(a.device().device_id);
  auto stream = get_stream(a.device());
  int rc = w9q_gate_bf16_sk10_run(
      a.data_ptr(),
      w.data_ptr(),
      static_cast<float*>(part.data_ptr()),
      static_cast<const float*>(bias.data_ptr()),
      vbias.has_value() ? static_cast<const float*>(vbias.value().data_ptr())
                        : nullptr,
      input_ids.has_value() ? input_ids.value().data_ptr() : nullptr,
      input_ids.has_value() && input_ids.value().dtype().bits == 32,
      image_token_id,
      static_cast<float*>(out_w.data_ptr()),
      static_cast<int64_t*>(out_i.data_ptr()),
      static_cast<int>(m),
      static_cast<int>(n),
      static_cast<int>(k),
      static_cast<int>(topk),
      normalize,
      static_cast<float>(scale),
      reinterpret_cast<void*>(stream));
  TVM_FFI_ICHECK(rc == 0) << "gate launch failed: " << rc;
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsv41_bf16_sqmma_gate, dsv41_bf16_sqmma_gate);
