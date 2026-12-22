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
#include <mutlass/mutlass.h>

#include <mute/tensor.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>

#include "mate/attention/fmha/utils.hpp"
#include "mate/common/mma_mp31_sqmma.hpp"
#include "mate/gemm/deep_gemm/mp31_fp8_mqa_logits.hpp"

namespace xllm::dsv41::paged_mqa {
using namespace mute;
using mate::deep_gemm::bst4_fma_svv;
using mate::deep_gemm::bst4_relu;
using mate::deep_gemm::f4;
using mate::deep_gemm::warp_group_reduce_sum_f4;

__device__ __forceinline__ float bf16_round_f32(float x) {
  return static_cast<float>(static_cast<mutlass::bfloat16_t>(x));
}

template <uint32_t kNextN_,
          uint32_t kNumHeads_,
          uint32_t kHeadDim_,
          uint32_t BLOCK_KV_,
          uint32_t kNumMmaWarpSquads_,
          uint32_t kStagesQ_,
          uint32_t kStagesK_,
          bool kExactBf16Accum_,
          class StrideQ_,
          class StrideK_,
          class StrideBlockTable_,
          class StrideLogits_>
struct Mp31Bf16PagedMqaLogits {
  using Element = mutlass::bfloat16_t;
  using ElementAccumulator = float;
  using StrideQ = StrideQ_;
  using StrideK = StrideK_;
  using StrideBlockTable = StrideBlockTable_;
  using StrideLogits = StrideLogits_;

  static constexpr int NumLoadWarpSquads = 1;
  static constexpr int NumMmaWarpSquads = int(kNumMmaWarpSquads_);
  static constexpr int Alignment = 32 / sizeof_bits_v<Element>;
  static constexpr int StagesQ = int(kStagesQ_);
  static constexpr int StagesK = int(kStagesK_);
  static constexpr int NextN = int(kNextN_);
  static constexpr int NumHeads = int(kNumHeads_);
  static constexpr int HeadDim = int(kHeadDim_);
  static constexpr int BLOCK_KV = int(BLOCK_KV_);
  static constexpr int SPLIT_KV = BLOCK_KV * NumMmaWarpSquads;

  static_assert(
      NextN == 1 || NextN == 2,
      "Native 1-WS BF16 SQMMA supports NextN=1 (N=32) or NextN=2 (N=64)");
  using TileShape = Shape<Int<BLOCK_KV>, Int<NextN * NumHeads>, Int<HeadDim>>;

  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<
      mutlass::arch::Mp31,
      mutlass::arch::OpClassTensorOp,
      Element,
      StrideK,
      Alignment,
      Element,
      StrideQ,
      Alignment,
      ElementAccumulator,
      TileShape,
      Shape<_1, _1, _1>,
      Int<StagesQ>,
      mutlass::gemm::KernelTme>::CollectiveOp;

  using TiledMma = typename CollectiveMma::TiledMma;
  static_assert(size(TiledMma{}) == mutlass::NumThreadsPerWarpSquad,
                "TiledMma must be 1 warp-squad (128 threads) per consumer!");

  using SmemLayoutQ = typename CollectiveMma::SmemLayoutB;
  using SmemLayoutK = decltype(tile_to_shape(
      typename CollectiveMma::SmemLayoutA{},
      Shape<Int<BLOCK_KV * NumMmaWarpSquads>, Int<HeadDim>, Int<StagesK>>{}));

  struct SharedStorage {
    mute::array_aligned<Element, cosize_v<SmemLayoutQ>, 256> smem_q;
    mute::array_aligned<Element, cosize_v<SmemLayoutK>, 256> smem_k;
  };

  static constexpr int SharedStorageSize = sizeof(SharedStorage);

  using TME_Q = decltype(make_tme_copy(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)),
                  repeat_like(StrideQ{}, int32_t(0)),
                  StrideQ{}),
      take<0, 2>(SmemLayoutQ{})));
  using TME_K = decltype(make_tme_copy(
      MP31_TME_LOAD{},
      make_tensor(make_gmem_ptr(static_cast<Element const*>(nullptr)),
                  repeat_like(StrideK{}, int32_t(0)),
                  StrideK{}),
      take<0, 2>(typename CollectiveMma::SmemLayoutA{})));

  using PipelineQ = mutlass::Mp31PipelineTmeAsync<StagesQ>;
  using PipelineK = mutlass::Mp31PipelineTmeAsync<StagesK>;
  using PipelineQParams = typename PipelineQ::Params;
  using PipelineQState = typename PipelineQ::PipelineState;
  using PipelineKParams = typename PipelineK::Params;
  using PipelineKState = typename PipelineK::PipelineState;

  static constexpr int TmeTransactionBytesQ = mutlass::bits_to_bytes(
      size(take<0, 2>(SmemLayoutQ{})) * sizeof_bits_v<Element>);
  static constexpr int TmeTransactionBytesK = mutlass::bits_to_bytes(
      size(take<0, 2>(typename CollectiveMma::SmemLayoutA{})) *
      sizeof_bits_v<Element>);

  static constexpr int SmemAlignmentBytes = 256;
  static constexpr uint32_t MinBlocksPerMultiprocessor = 1;
  static constexpr uint32_t MaxThreadsPerBlock =
      (NumLoadWarpSquads + NumMmaWarpSquads) * mutlass::NumThreadsPerWarpSquad;
  static constexpr uint32_t NumMmaThreads =
      NumMmaWarpSquads * mutlass::NumThreadsPerWarpSquad;
  static constexpr uint32_t NumMmaWarps =
      NumMmaThreads / mutlass::NumThreadsPerWarp;

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineQ[PipelineQ::NumBarriers];
    uint8_t PipelineK[PipelineK::NumBarriers * NumMmaWarpSquads];
  };

  struct Arguments {
    Element const* ptr_q;
    StrideQ stride_q;
    Element const* ptr_k;
    StrideK stride_k;
    uint16_t const* ptr_hw_bf16;
    int64_t const* ptr_pos_i64;
    int32_t const* ptr_pos_i32;
    uint8_t const* ptr_cand;
    int32_t const* ptr_bt_i32;
    int64_t const* ptr_bt_i64;
    StrideBlockTable stride_block_table;
    float* ptr_logits;
    StrideLogits stride_logits;
    int32_t batch_size;
    int32_t groups_per_req;
    int32_t num_kv_blocks_total;
    int32_t committed;
    int32_t max_pages;
    int32_t ratio;
    int32_t page_size;
  };

  struct Params {
    TME_Q tme_q;
    TME_K tme_k;
    uint16_t const* ptr_hw_bf16;
    int64_t const* ptr_pos_i64;
    int32_t const* ptr_pos_i32;
    uint8_t const* ptr_cand;
    int32_t const* ptr_bt_i32;
    int64_t const* ptr_bt_i64;
    StrideBlockTable stride_block_table;
    float* ptr_logits;
    StrideLogits stride_logits;
    int32_t batch_size;
    int32_t groups_per_req;
    int32_t num_kv_blocks_total;
    int32_t committed;
    int32_t max_pages;
    int32_t ratio;
    int32_t page_size;
  };

  static Params to_underlying_arguments(Arguments const& args) {
    TME_Q tme_q = make_tme_copy(
        MP31_TME_LOAD{},
        make_tensor(make_gmem_ptr(args.ptr_q),
                    make_shape(args.batch_size * NextN * NumHeads, HeadDim),
                    args.stride_q),
        take<0, 2>(SmemLayoutQ{}));
    TME_K tme_k = make_tme_copy(
        MP31_TME_LOAD{},
        make_tensor(make_gmem_ptr(args.ptr_k),
                    make_shape(BLOCK_KV, HeadDim, args.num_kv_blocks_total),
                    args.stride_k),
        take<0, 2>(typename CollectiveMma::SmemLayoutA{}));
    return {tme_q,
            tme_k,
            args.ptr_hw_bf16,
            args.ptr_pos_i64,
            args.ptr_pos_i32,
            args.ptr_cand,
            args.ptr_bt_i32,
            args.ptr_bt_i64,
            args.stride_block_table,
            args.ptr_logits,
            args.stride_logits,
            args.batch_size,
            args.groups_per_req,
            args.num_kv_blocks_total,
            args.committed,
            args.max_pages,
            args.ratio,
            args.page_size};
  }

  MUTLASS_DEVICE
  static int32_t load_bt(Params const& params, int32_t req_id, int32_t pg_idx) {
    if (pg_idx >= params.max_pages) return -1;
    const int64_t off =
        static_cast<int64_t>(req_id) * get<0>(params.stride_block_table) +
        pg_idx;
    if (params.ptr_bt_i32) return __ldg(params.ptr_bt_i32 + off);
    return static_cast<int32_t>(__ldg(params.ptr_bt_i64 + off));
  }

  MUTLASS_DEVICE
  static int32_t load_vis(Params const& params, int32_t row_idx) {
    int64_t p = params.ptr_pos_i64
                    ? __ldg(params.ptr_pos_i64 + row_idx)
                    : static_cast<int64_t>(__ldg(params.ptr_pos_i32 + row_idx));
    int64_t v = (p + 1) / params.ratio;
    if (v < 0) v = 0;
    if (v > params.committed) v = params.committed;
    return static_cast<int32_t>(v);
  }

  MUTLASS_DEVICE
  static int32_t max_vis_for_batch(Params const& params, int32_t q_idx) {
    int32_t mv = 0;
    MUTE_UNROLL
    for (int ni = 0; ni < NextN; ++ni) {
      int32_t v = load_vis(params, q_idx * NextN + ni);
      if (v > mv) mv = v;
    }
    return mv;
  }

  MUTLASS_DEVICE
  static bool block_has_candidate(Params const& params,
                                  int32_t q_idx,
                                  int32_t k64,
                                  int32_t max_vis) {
    int32_t tok0 = k64 * BLOCK_KV;
    if (tok0 >= max_vis) return false;
    if (params.ptr_cand == nullptr) return true;
    int64_t stride_c = params.committed;
    const int32_t lim = min(tok0 + BLOCK_KV, max_vis);
    MUTE_UNROLL
    for (int ni = 0; ni < NextN; ++ni) {
      const uint8_t* crow =
          params.ptr_cand + static_cast<int64_t>(q_idx * NextN + ni) * stride_c;
      for (int32_t t = tok0; t < lim; t += 8) {
        if (__ldg(crow + t) != 0) return true;
      }
    }
    return false;
  }

  MUTLASS_DEVICE
  void operator()(const Params& params, char* smem) {
    int thread_idx = threadIdx.x;
    int warp_idx = mutlass::canonical_warp_idx_sync();
    int warp_squad_idx = mutlass::canonical_warp_squad_idx();
    int warp_idx_in_warp_squad = warp_idx % mutlass::NumWarpsPerWarpSquad;
    int consumer_warp_squad_idx = warp_squad_idx - 1;
    int thread_idx_in_warp_squad = thread_idx % mutlass::NumThreadsPerWarpSquad;

    const bool is_producer = (warp_squad_idx == 0);
    const int kv_group_idx =
        is_producer ? warp_idx_in_warp_squad : consumer_warp_squad_idx;

    SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem);

    mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage));
    BarrierStorage* barrier_storage = reinterpret_cast<BarrierStorage*>(0);

    PipelineQParams pipeline_params_q;
    pipeline_params_q.transaction_bytes = TmeTransactionBytesQ;
    pipeline_params_q.num_consumers = NumMmaWarps;
    pipeline_params_q.num_producers = 1;

    PipelineQ pipeline_q(
        pipeline_params_q,
        reinterpret_cast<uint64_t>(&barrier_storage->PipelineQ));
    PipelineQState pipeline_q_producer_state =
        mutlass::make_producer_start_state<PipelineQ>();
    PipelineQState pipeline_q_consumer_state;

    PipelineKParams pipeline_params_k;
    pipeline_params_k.transaction_bytes = TmeTransactionBytesK;
    pipeline_params_k.num_consumers = mutlass::NumWarpsPerWarpSquad;
    pipeline_params_k.num_producers = 1;

    PipelineK pipeline_k(pipeline_params_k,
                         static_cast<uint32_t>(reinterpret_cast<uint64_t>(
                             &barrier_storage->PipelineK)) +
                             kv_group_idx * PipelineK::NumBarriers,
                         mutlass::NumWarpsPerWarpSquad);

    PipelineKState pipeline_k_producer_state =
        mutlass::make_producer_start_state<PipelineK>();
    PipelineKState pipeline_k_consumer_state;
    __syncthreads();

    const uint32_t num_k64_all =
        (static_cast<uint32_t>(params.committed) + BLOCK_KV - 1u) / BLOCK_KV;
    const uint32_t segs_per_b =
        (num_k64_all + NumMmaWarpSquads - 1u) / NumMmaWarpSquads;
    const uint32_t total_segs =
        static_cast<uint32_t>(params.batch_size) * segs_per_b;
    const uint32_t n_ctas = gridDim.x;
    const uint32_t q_div = total_segs / n_ctas;
    const uint32_t r_mod = total_segs % n_ctas;
    const uint32_t seg_begin = blockIdx.x * q_div + min(blockIdx.x, r_mod);
    const uint32_t seg_end =
        (blockIdx.x + 1u) * q_div + min(blockIdx.x + 1u, r_mod);
    if (seg_begin >= seg_end) return;

    const int32_t blocks_per_page = params.page_size / BLOCK_KV;

    if (is_producer) {
      if (kv_group_idx >= NumMmaWarpSquads) return;
      auto cta_tme_q = params.tme_q.get_slice(0);
      auto cta_tme_k = params.tme_k.get_slice(0);

      Tensor mQ = params.tme_q.get_tme_tensor(
          make_shape(params.batch_size * NextN * NumHeads, HeadDim));
      Tensor gQ_full =
          local_tile(mQ, select<1, 2>(TileShape{}), make_coord(_, _));
      Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()),
                              SmemLayoutQ{});
      Tensor tQgQ = cta_tme_q.partition_S(gQ_full(_, _, _, _0{}));
      Tensor tQsQ = cta_tme_q.partition_D(sQ);

      Tensor mK = params.tme_k.get_tme_tensor(
          make_shape(BLOCK_KV, HeadDim, params.num_kv_blocks_total));
      Tensor gK_full =
          local_tile(mK, select<0, 2>(TileShape{}), make_coord(_, _, _));
      Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.data()),
                              SmemLayoutK{});
      Tensor tKgK = cta_tme_k.partition_S(gK_full(_, _, _0{}, _0{}, _));
      Tensor tKsK =
          cta_tme_k.partition_D(sK(make_coord(_, kv_group_idx), _, _));

      int32_t cur_q = -1;
      int32_t cur_req = 0;
      int32_t cur_max_vis = 0;

      for (uint32_t seg = seg_begin; seg < seg_end; ++seg) {
        const int32_t q_idx = static_cast<int32_t>(seg / segs_per_b);
        const int32_t s_idx = static_cast<int32_t>(
            seg - static_cast<uint32_t>(q_idx) * segs_per_b);
        if (q_idx != cur_q) {
          cur_q = q_idx;
          cur_req = q_idx / params.groups_per_req;
          cur_max_vis = max_vis_for_batch(params, q_idx);
          if (kv_group_idx == 0) {
            pipeline_q.producer_acquire(pipeline_q_producer_state);
            uint32_t bar_id =
                pipeline_q.producer_get_barrier_id(pipeline_q_producer_state);
            copy(params.tme_q.with(bar_id),
                 tQgQ(_, _, _, q_idx),
                 tQsQ(_, _, _, pipeline_q_producer_state.index()));
            ++pipeline_q_producer_state;
          }
        }
        const int32_t k64 = s_idx * NumMmaWarpSquads + kv_group_idx;
        if (k64 >= static_cast<int32_t>(num_k64_all)) continue;
        if (!block_has_candidate(params, q_idx, k64, cur_max_vis)) continue;
        const int32_t pg_idx = k64 / blocks_per_page;
        const int32_t pg_sub = k64 - pg_idx * blocks_per_page;
        const int32_t raw_blk = load_bt(params, cur_req, pg_idx);
        if (raw_blk < 0) continue;
        const uint32_t kv_block_idx =
            static_cast<uint32_t>(raw_blk * blocks_per_page + pg_sub);

        pipeline_k.producer_acquire(pipeline_k_producer_state);
        uint32_t bar_id =
            pipeline_k.producer_get_barrier_id(pipeline_k_producer_state);
        copy(params.tme_k.with(bar_id),
             tKgK(_, _, _, kv_block_idx),
             tKsK(_, _, _, pipeline_k_producer_state.index()));
        ++pipeline_k_producer_state;
      }
    } else if (consumer_warp_squad_idx >= 0 &&
               consumer_warp_squad_idx < NumMmaWarpSquads) {
      TiledMma tiled_mma;
      auto thr_mma = tiled_mma.get_thread_slice(thread_idx_in_warp_squad);

      constexpr int reduction_target =
          size(mate::attention::fmha::reduction_target_n(tiled_mma));
      constexpr int J = int(NumHeads / reduction_target);

      float weights[NextN][J];
      int32_t vis_arr[NextN];

      Tensor sQ = make_tensor(make_smem_ptr(shared_storage.smem_q.data()),
                              SmemLayoutQ{});
      Tensor sK = make_tensor(make_smem_ptr(shared_storage.smem_k.data()),
                              SmemLayoutK{});
      Tensor tQsQ = thr_mma.partition_B(sQ);
      Tensor tQrQ = thr_mma.make_fragment_B(tQsQ);
      Tensor tKsK = thr_mma.partition_A(sK(make_coord(_, kv_group_idx), _, _));
      Tensor tKrK = thr_mma.make_fragment_A(tKsK);

      static_assert(BLOCK_KV == 64);
      using LayoutC_TV = typename TiledMma::LayoutC_TV;
      constexpr auto separated = mate::attention::fmha::layout_separate(
          get<0>(typename TiledMma::Shape_MNK{}),
          mute::make_layout(mute::shape<0>(LayoutC_TV{})),
          mute::stride<0>(LayoutC_TV{}));
      constexpr int lanes_per_pos = mute::size(get<1>(separated));
      constexpr int kSubWarpStride = mutlass::NumThreadsPerWarp / lanes_per_pos;
      constexpr int kKVPack = mute::size(get<0>(separated));
      constexpr int kRows = int(BLOCK_KV) / kKVPack;
      constexpr int kBurst = 4;
      static_assert(kRows % kBurst == 0);

      const int lane_in_warp =
          thread_idx_in_warp_squad % mutlass::NumThreadsPerWarp;
      const int sub_warp_offset = warp_idx_in_warp_squad * kSubWarpStride;
      const int base_v_offset = lane_in_warp / lanes_per_pos;
      const int64_t stride_row = get<0>(params.stride_logits);

      int32_t cur_q = -1;
      int32_t cur_req = 0;
      int32_t cur_max_vis = 0;
      uint32_t q_iter_idx = 0;

      for (uint32_t seg = seg_begin; seg < seg_end; ++seg) {
        const int32_t q_idx = static_cast<int32_t>(seg / segs_per_b);
        const int32_t s_idx = static_cast<int32_t>(
            seg - static_cast<uint32_t>(q_idx) * segs_per_b);
        if (q_idx != cur_q) {
          if (q_iter_idx > 0) {
            pipeline_q.consumer_release(pipeline_q_consumer_state);
            ++pipeline_q_consumer_state;
          }
          pipeline_q.consumer_wait(pipeline_q_consumer_state);
          cur_q = q_idx;
          cur_req = q_idx / params.groups_per_req;
          cur_max_vis = 0;
          MUTE_UNROLL
          for (int ni = 0; ni < NextN; ++ni) {
            const int32_t r = q_idx * NextN + ni;
            int32_t v = load_vis(params, r);
            vis_arr[ni] = v;
            if (v > cur_max_vis) cur_max_vis = v;
            MUTE_UNROLL
            for (int j = 0; j < J; ++j) {
              const int h =
                  j * reduction_target + (lane_in_warp % reduction_target);
              uint16_t raw = __ldg(params.ptr_hw_bf16 + r * NumHeads + h);
              weights[ni][j] =
                  __uint_as_float(static_cast<uint32_t>(raw) << 16);
            }
          }
          ++q_iter_idx;
        }

        const int32_t k64 = s_idx * NumMmaWarpSquads + kv_group_idx;
        if (k64 >= static_cast<int32_t>(num_k64_all)) continue;
        const int32_t pg_idx = k64 / blocks_per_page;
        const int32_t raw_blk = load_bt(params, cur_req, pg_idx);
        const bool active =
            (raw_blk >= 0) &&
            block_has_candidate(params, q_idx, k64, cur_max_vis);
        const int64_t kv_block_base =
            static_cast<int64_t>(k64) * BLOCK_KV + sub_warp_offset;

        if (!active) {
          if ((lane_in_warp % reduction_target) == 0) {
            MUTE_UNROLL
            for (int row_base = 0; row_base + (kBurst - 1) < kRows;
                 row_base += kBurst) {
              const int64_t kv_base = kv_block_base + base_v_offset +
                                      static_cast<int64_t>(row_base) * kKVPack;
              MUTE_UNROLL
              for (int ni = 0; ni < NextN; ++ni) {
                float* out_row =
                    params.ptr_logits +
                    static_cast<int64_t>(q_idx * NextN + ni) * stride_row;
                MUTE_UNROLL
                for (int m = 0; m < 4; ++m) {
                  int64_t kp = kv_base + static_cast<int64_t>(m) * kKVPack;
                  if (kp < params.committed) out_row[kp] = -INFINITY;
                }
              }
            }
          }
          continue;
        }

        Tensor accum =
            partition_fragment_C(TiledMma{}, take<0, 2>(TileShape{}));
        Tensor accum_mn = make_tensor(
            accum.data(),
            mate::attention::fmha::layout_acc_mn(tiled_mma, accum.layout()));
        clear(accum);

        pipeline_k.consumer_wait(pipeline_k_consumer_state);
        uint32_t kv_stage_idx = pipeline_k_consumer_state.index();
        mute::gemm(tiled_mma,
                   tKrK(_, _, _, kv_stage_idx),
                   tQrQ(_, _, _, pipeline_q_consumer_state.index()),
                   accum);
        mate::warpsquad_commit_batch();
        mate::warpsquad_wait();
        pipeline_k.consumer_release(pipeline_k_consumer_state);
        ++pipeline_k_consumer_state;

        MUTE_UNROLL
        for (int row_base = 0; row_base + (kBurst - 1) < kRows;
             row_base += kBurst) {
          const int64_t kv_base = kv_block_base + base_v_offset +
                                  static_cast<int64_t>(row_base) * kKVPack;
          MUTE_UNROLL
          for (int ni = 0; ni < NextN; ++ni) {
            f4 accv = f4{0.f, 0.f, 0.f, 0.f};
            const int col_base = ni * J;
            MUTE_UNROLL
            for (int j = 0; j < J; ++j) {
              const float w = weights[ni][j];
              const int col = col_base + j;
              f4 v = f4{
                  accum_mn(row_base + 0, col),
                  accum_mn(row_base + 1, col),
                  accum_mn(row_base + 2, col),
                  accum_mn(row_base + 3, col),
              };
              v = bst4_relu(v);
              if constexpr (kExactBf16Accum_) {
                MUTE_UNROLL
                for (int m = 0; m < 4; ++m) {
                  if (v[m] > 0.f) {
                    accv[m] = bf16_round_f32(
                        accv[m] + bf16_round_f32(bf16_round_f32(v[m]) * w));
                  }
                }
              } else {
                accv = bst4_fma_svv(w, v, accv);
              }
            }
            f4 sum4 = warp_group_reduce_sum_f4<reduction_target>(accv);
            if ((lane_in_warp % reduction_target) == 0) {
              const int32_t vlim = vis_arr[ni];
              const int64_t row_id = static_cast<int64_t>(q_idx * NextN + ni);
              float* out_row = params.ptr_logits + row_id * stride_row;
              const uint8_t* crow =
                  params.ptr_cand
                      ? (params.ptr_cand + row_id * params.committed)
                      : nullptr;
              MUTE_UNROLL
              for (int m = 0; m < 4; ++m) {
                int64_t kp = kv_base + static_cast<int64_t>(m) * kKVPack;
                if (kp < params.committed) {
                  const bool ok =
                      (kp < vlim) && (crow == nullptr || __ldg(crow + kp) != 0);
                  out_row[kp] = ok ? bf16_round_f32(sum4[m]) : -INFINITY;
                }
              }
            }
          }
        }
      }
      if (q_iter_idx > 0) {
        pipeline_q.consumer_release(pipeline_q_consumer_state);
      }
    }
  }
};
}  // namespace xllm::dsv41::paged_mqa
