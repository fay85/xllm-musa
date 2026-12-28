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

#include <algorithm>

#include "dsv41_bf16_sqmma_dense.hpp"

using namespace xllm::dsv41::detail;

template <int BlockM_,
          int BlockN_,
          int BlockK_,
          uint32_t kStages_,
          typename PosT_>
struct W9wQbRopeKernel {
  static constexpr int BlockM = BlockM_;
  static constexpr int BlockN = BlockN_;
  static constexpr int BlockK = BlockK_;
  static constexpr uint32_t kStages = kStages_;

  using ElementA = mutlass::bfloat16_t;
  using ElementB = mutlass::bfloat16_t;
  using ElementD = mutlass::bfloat16_t;
  using ElementAccumulator = float;
  using TileShape = Shape<Int<BlockM>, Int<BlockN>, Int<BlockK>>;
  using StrideA = decltype(make_stride(int64_t{}, _1{}));
  using StrideB = decltype(make_stride(int64_t{}, _1{}));
  using StrideD = decltype(make_stride(int64_t{}, _1{}));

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
  static constexpr int NumConsThreads =
      NumMmaWarpSquads * mutlass::NumThreadsPerWarpSquad;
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
    uint8_t ConsSync;
  };
  struct SharedStorage {
    mute::array_aligned<ElementA, cosize_v<SmemLayoutA>, 256> smem_a;
    mute::array_aligned<ElementB, cosize_v<SmemLayoutB>, 256> smem_b;
    mute::array_aligned<float, BlockM * BlockN, 256> smem_ep;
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
    PosT_ const* ptr_pos;
    float const* ptr_rope;
    int m, n, k, k_blocks, rope_cols, table_rows;
  };

  static Params make_params(ElementA const* a,
                            int64_t sa0,
                            ElementB const* b,
                            int64_t sb0,
                            ElementD* d,
                            int64_t sd0,
                            PosT_ const* pos,
                            float const* rope,
                            int rope_cols,
                            int table_rows,
                            int m,
                            int n,
                            int k) {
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
        make_stride(sd0, _1{}),
        pos,
        rope,
        m,
        n,
        k,
        (k + BlockK - 1) / BlockK,
        rope_cols,
        table_rows};
  }

  MUTLASS_DEVICE void operator()(Params const& params, char* smem) {
    SharedStorage& storage = *reinterpret_cast<SharedStorage*>(smem);
    mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
    BarrierStorage* bar_storage = reinterpret_cast<BarrierStorage*>(0);

    const int n_blk = static_cast<int>(blockIdx.x);
    const int m_blk = static_cast<int>(blockIdx.y);
    const int ws = mutlass::canonical_warp_squad_idx();
    const int warp_in_ws = mutlass::canonical_warp_idx_sync() & 3;
    const bool is_producer = (ws == 0);

    typename PipelineAB::Params pipe_params;
    pipe_params.transaction_bytes = TmeBytesAB;
    pipe_params.num_consumers = NumMmaWarpSquads * 4;
    pipe_params.num_producers = 1;
    PipelineAB pipeline(pipe_params,
                        reinterpret_cast<uint64_t>(&bar_storage->PipelineAB));
    mutlass::arch::AsyncBarrier cons_bar{
        static_cast<uint32_t>(PipelineAB::NumBarriers)};
    if (threadIdx.x == 0) cons_bar.init(NumMmaWarpSquads * 4, 0);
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
        for (int kb = 0; kb < params.k_blocks; ++kb) {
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
      for (int kb = 0; kb < params.k_blocks; ++kb) {
        pipeline.consumer_wait(pr);
        const int stage = int(pr.index());
        MUTE_UNROLL
        for (int k_sub = 0; k_sub < size<2>(tCrA); ++k_sub)
          mute::gemm(tiled_mma,
                     tCrA(_, _, k_sub, stage),
                     tCrB(_, _, k_sub, stage),
                     rAcc);
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait();
        pipeline.consumer_release(pr);
        ++pr;
      }
      const int m0 = m_blk * BlockM;
      const uint32_t n0 = uint32_t(n_blk) * uint32_t(BlockN);
      auto tCcD = thr_mma.partition_C(
          make_identity_tensor(make_shape(Int<BlockM>{}, Int<BlockN>{})));
      if (params.rope_cols > 0 && (n_blk & 7) == 7) {
        float* ep = storage.smem_ep.begin();
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rAcc); ++i) {
          auto c = tCcD(i);
          ep[int(get<0>(c)) * 64 + int(get<1>(c))] = rAcc(i);
        }
        __syncwarp();
        if ((ctid & 31) == 0) cons_bar.sync();
        __syncwarp();
        const int half = params.rope_cols >> 1;
        const int total_pairs = BlockM * half;
        for (int p = ctid; p < total_pairs; p += NumConsThreads) {
          const int mr = p / half;
          const int d = p - mr * half;
          const int row = m0 + mr;
          if (row < params.m) {
            int64_t pos = static_cast<int64_t>(params.ptr_pos[row]);
            if (pos < 0) pos = 0;
            if (pos >= params.table_rows) pos = params.table_rows - 1;
            const float* rt = params.ptr_rope + pos * params.rope_cols;
            const float cs = __ldg(rt + d);
            const float sn = __ldg(rt + half + d);
            const int base_col = 64 - params.rope_cols;
            const float x0 = ep[mr * 64 + base_col + d * 2];
            const float x1 = ep[mr * 64 + base_col + d * 2 + 1];
            ElementD* dst =
                params.ptr_d + static_cast<int64_t>(row) * params.n + n0;
            dst[base_col + d * 2] = ElementD(x0 * cs - x1 * sn);
            dst[base_col + d * 2 + 1] = ElementD(x1 * cs + x0 * sn);
          }
        }
        if (params.rope_cols < 64) {
          const int base_col = 64 - params.rope_cols;
          for (int p = ctid; p < BlockM * base_col; p += NumConsThreads) {
            const int mr = p / base_col;
            const int c = p - mr * base_col;
            const int row = m0 + mr;
            if (row < params.m) {
              params.ptr_d[static_cast<int64_t>(row) * params.n + n0 + c] =
                  ElementD(ep[mr * 64 + c]);
            }
          }
        }
        return;
      }
      auto mD = make_tensor(make_gmem_ptr(params.ptr_d),
                            make_shape(params.m, params.n),
                            params.stride_d);
      auto gD = local_tile(mD,
                           make_shape(Int<BlockM>{}, Int<BlockN>{}),
                           make_coord(m_blk, n_blk));
      auto tCgD = thr_mma.partition_C(gD);
      if (uint32_t(m0) + uint32_t(BlockM) <= uint32_t(params.m) &&
          n0 + uint32_t(BlockN) <= uint32_t(params.n)) {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rAcc); ++i) tCgD(i) = ElementD(rAcc(i));
      } else {
        MUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < size(rAcc); ++i) {
          auto c = tCcD(i);
          if (uint32_t(m0) + uint32_t(get<0>(c)) < uint32_t(params.m) &&
              n0 + uint32_t(get<1>(c)) < uint32_t(params.n))
            tCgD(i) = ElementD(rAcc(i));
        }
      }
    }
  }
};

template <int BM, uint32_t ST, typename PosT>
static void launch_qb(const void* A,
                      const void* W,
                      const void* pos,
                      const float* rope,
                      void* out,
                      int M,
                      int N,
                      int K,
                      int rope_cols,
                      int table_rows,
                      musaStream_t stream) {
  using KT = W9wQbRopeKernel<BM, 64, 64, ST, PosT>;
  auto params = KT::make_params(reinterpret_cast<mutlass::bfloat16_t const*>(A),
                                K,
                                reinterpret_cast<mutlass::bfloat16_t const*>(W),
                                K,
                                reinterpret_cast<mutlass::bfloat16_t*>(out),
                                N,
                                reinterpret_cast<const PosT*>(pos),
                                rope,
                                rope_cols,
                                table_rows,
                                M,
                                N,
                                K);
  dim3 grid(static_cast<uint32_t>(N / 64),
            static_cast<uint32_t>((M + BM - 1) / BM),
            1u);
  mutlass::device_kernel<KT>
      <<<grid, KT::MaxThreadsPerBlock, KT::SharedStorageSize, stream>>>(params);
}

static int w9q_qb_rope_m16_run(const void* A,
                               const void* W,
                               const void* pos,
                               int pos_is_i32,
                               const float* rope,
                               void* out,
                               int M,
                               int N,
                               int K,
                               int rope_cols,
                               int table_rows,
                               void* stream_v) {
  if (M <= 0 || M > 256 || (N % 64) != 0 || (K % 64) != 0 || rope_cols < 0 ||
      rope_cols > 64 || (rope_cols & 1) != 0 ||
      (rope_cols > 0 &&
       (table_rows <= 0 || pos == nullptr || rope == nullptr))) {
    return -1;
  }
  musaStream_t stream = reinterpret_cast<musaStream_t>(stream_v);
  // Optimal BM per measured bench: M<=16->16, M<=32->32, M<=64->64, M<=96->32
  // (192 CTAs!), M<=256->64 (grid.y tiles rows).
  if (pos_is_i32) {
    if (M <= 16)
      launch_qb<16, 5, int32_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else if (M <= 32)
      launch_qb<32, 5, int32_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else if (M <= 64)
      launch_qb<64, 4, int32_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else if (M <= 96)
      launch_qb<32, 5, int32_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else
      launch_qb<64, 4, int32_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
  } else {
    if (M <= 16)
      launch_qb<16, 5, int64_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else if (M <= 32)
      launch_qb<32, 5, int64_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else if (M <= 64)
      launch_qb<64, 4, int64_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else if (M <= 96)
      launch_qb<32, 5, int64_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
    else
      launch_qb<64, 4, int64_t>(
          A, W, pos, rope, out, M, N, K, rope_cols, table_rows, stream);
  }
  return (musaGetLastError() == musaSuccess) ? 0 : -2;
}

void dsv41_bf16_sqmma_qb_rope(ffi::TensorView a,
                              ffi::TensorView w,
                              ffi::Optional<ffi::TensorView> pos,
                              ffi::Optional<ffi::TensorView> rope,
                              ffi::TensorView out) {
  check_matrix(a, w, out, 64);
  int64_t cols = 0, rows = 0;
  if (rope.has_value()) {
    check_tensor(rope.value(), a, kDLFloat, 32);
    CHECK_DIM(2, rope.value());
    cols = rope.value().size(1);
    rows = rope.value().size(0);
  }
  if (pos.has_value()) {
    check_integer(pos.value(), a);
    TVM_FFI_ICHECK(pos.value().numel() >= a.size(0));
  }
  TVM_FFI_ICHECK(cols >= 0 && cols <= 64 && cols % 2 == 0 && rows <= INT32_MAX);
  TVM_FFI_ICHECK(cols == 0 || (pos.has_value() && rope.has_value() &&
                               rows > 0 && w.size(0) % 512 == 0));
  ffi::MUSADeviceGuard guard(a.device().device_id);
  auto stream = get_stream(a.device());
  int rc = w9q_qb_rope_m16_run(
      a.data_ptr(),
      w.data_ptr(),
      pos.has_value() ? pos.value().data_ptr() : nullptr,
      pos.has_value() && pos.value().dtype().bits == 32,
      rope.has_value() ? static_cast<const float*>(rope.value().data_ptr())
                       : nullptr,
      out.data_ptr(),
      static_cast<int>(a.size(0)),
      static_cast<int>(w.size(0)),
      static_cast<int>(a.size(1)),
      static_cast<int>(cols),
      static_cast<int>(rows),
      reinterpret_cast<void*>(stream));
  TVM_FFI_ICHECK(rc == 0) << "qb launch failed: " << rc;
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(dsv41_bf16_sqmma_qb_rope,
                              dsv41_bf16_sqmma_qb_rope);
