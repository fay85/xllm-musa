// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2026, Moore Threads Technology Co.,
// Ltd.

#pragma once

#include "core/kernels/musa/custom_collective_common.cuh"

namespace vllm {
// Maximal number of blocks in allreduce kernel.
#if 1  // USE_MUSA
constexpr int kMaxThreadsPerBlock = 1024;
#else
constexpr int kMaxThreadsPerBlock = 512;
#endif

template <typename T, int ngpus>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_1stage(RankData* _dp,
                               RankSignals sg,
                               Signal* self_sg,
                               T* __restrict__ result,
                               int rank,
                               int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  // note: we don't reorder the address so the accumulation order is the same
  // for all ranks, ensuring bitwise identical results
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  // do the actual reduction
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

// Wave 5C-OPT1: Zero-copy 4-slot rotating 1-barrier 1-stage CustomAllReduce.
// Uses upper half of the permanently IPC-registered buffer [base_off + (step&3)*stride]
// so normal 2-barrier ops in [0..base_off) never collide, eliminates cudaMemcpyAsync,
// AND eliminates barrier_at_end! Strictly parity-aligned via barrier_at_start_release.
// Wave 5E-5: Templatized FlushMode (0, 1, 2) for FUSED_1BARRIER!
template <typename T, int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_1stage_fused_1barrier(RankData* _dp,
                                              RankSignals sg,
                                              Signal* self_sg,
                                              const T* __restrict__ raw_input,
                                              T* __restrict__ result,
                                              int rank,
                                              int size,
                                              size_t base_slot_bytes,
                                              size_t slot_stride_bytes,
                                              uint32_t slot_id) {
  // Wave 5C-AUDIT1: Uniform per-call slot_id across all blocks prevents slot
  // divergence when consecutive 1-barrier ARs have different gridDim.x!
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    const P val = reinterpret_cast<const P*>(raw_input)[idx];
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_buf + idx, val);
    } else {
      self_buf[idx] = val;
    }
  }
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    if constexpr (FlushMode >= 3) {
      ((P*)result)[idx] = packed_reduce_cv<P, ngpus, A>(peer_ptrs, idx);
    } else {
      ((P*)result)[idx] = packed_reduce<P, ngpus, A>(peer_ptrs, idx);
    }
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_scatter_1stage(RankData* _dp,
                                       RankSignals sg,
                                       Signal* self_sg,
                                       T* __restrict__ result,
                                       int rank,
                                       int slice_vecs) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp = *_dp;
  const int base = rank * slice_vecs;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < slice_vecs;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] =
        packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], base + idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

template <int ngpus>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_allgather_1stage(RankData* _dp,
                                  RankSignals sg,
                                  Signal* self_sg,
                                  uint4* __restrict__ result,
                                  int rank,
                                  int vecs_per_rank) {
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = tid; idx < vecs_per_rank; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; ++i) {
      const int src_rank = (rank + i) % ngpus;
      result[static_cast<size_t>(src_rank) * vecs_per_rank + idx] =
          reinterpret_cast<const uint4*>(dp.ptrs[src_rank])[idx];
    }
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

// Wave 5F-2: Zero-copy 4-slot rotating 1-barrier AllGather (FlushMode=2).
// Block b writes self_buf[idx], syncs block b across all peers, reads peer_buf[src][idx].
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_allgather_1stage_fused_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const uint4* __restrict__ raw_input,
        uint4* __restrict__ result,
        int rank,
        int vecs_per_rank,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  uint4* self_buf = reinterpret_cast<uint4*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = tid; idx < vecs_per_rank; idx += stride) {
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_buf + idx, raw_input[idx]);
    } else {
      self_buf[idx] = raw_input[idx];
    }
  }
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  const uint4* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const uint4*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  for (int idx = tid; idx < vecs_per_rank; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; ++i) {
      const int src_rank = (rank + i) % ngpus;
      if constexpr (FlushMode >= 3) {
        result[static_cast<size_t>(src_rank) * vecs_per_rank + idx] =
            ld_vec128_cv(peer_ptrs[src_rank] + idx);
      } else {
        result[static_cast<size_t>(src_rank) * vecs_per_rank + idx] =
            peer_ptrs[src_rank][idx];
      }
    }
  }
}

// Wave 5F-2: Zero-copy 4-slot rotating 1-barrier ReduceScatter (FlushMode=2).
// Exact per-block producer-consumer copy: block b copies r*slice_vecs+idx for ALL r,
// then after block-b barrier, reduces rank*slice_vecs+idx from every peer's block b!
template <typename T, int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_scatter_1stage_fused_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const T* __restrict__ raw_input,
        T* __restrict__ result,
        int rank,
        int slice_vecs,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = tid; idx < slice_vecs; idx += stride) {
#pragma unroll
    for (int r = 0; r < ngpus; ++r) {
      const size_t off = static_cast<size_t>(r) * slice_vecs + idx;
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_buf + off, raw_p[off]);
      } else {
        self_buf[off] = raw_p[off];
      }
    }
  }
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  const int base = rank * slice_vecs;
  for (int idx = tid; idx < slice_vecs; idx += stride) {
    if constexpr (FlushMode >= 3) {
      ((P*)result)[idx] = packed_reduce_cv<P, ngpus, A>(peer_ptrs, base + idx);
    } else {
      ((P*)result)[idx] = packed_reduce<P, ngpus, A>(peer_ptrs, base + idx);
    }
  }
}


// ==============================================================================
// Wave 5G-1: Fused 1-Barrier Custom AR + OptAdd + mHC Post-Combine + Pre-Mix + RMSNorm
// Bitwise identical to: [bf16_add_fp32_inplace] -> 1-barrier AR -> w5b_mhc_post_and_pre_norm
// ==============================================================================
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(256, 1)
    cross_device_ar_mhc_post_norm_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        int rank,
        int M,
        int hidden,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  const int vec_cols = hidden >> 3;

  // Phase 1: Scatter rows owned by blockIdx.x (with optional fused FP32 BF16 addend!)
  for (int t = blockIdx.x; t < M; t += gridDim.x) {
    const P* src_row = reinterpret_cast<const P*>(
        raw_input + static_cast<size_t>(t) * hidden);
    P* dst_row = self_buf + static_cast<size_t>(t) * vec_cols;
    if (opt_addend != nullptr) {
      const P* add_row = reinterpret_cast<const P*>(
          opt_addend + static_cast<size_t>(t) * hidden);
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        P a = src_row[c];
        const P b = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a.data[i] = downcast_s<nv_bfloat16>(upcast_s(a.data[i]) + upcast_s(b.data[i]));
        }
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, a);
        } else {
          dst_row[c] = a;
        }
      }
    } else {
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, src_row[c]);
        } else {
          dst_row[c] = src_row[c];
        }
      }
    }
  }

  // W5W_POSTNORM_WT_CV: Phase 2 barrier
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;
  const bool do_norm = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  // Phase 3: Reduce 8 peers + mHC Post-Combine + optional Pre-Mix + RMSNorm in registers/SMEM
  for (int t = blockIdx.x; t < M; t += gridDim.x) {
    const float* p = h_post + static_cast<size_t>(t) * 4;
    const float* cm = h_comb + static_cast<size_t>(t) * 16;
    const float ap[4] = {
        do_norm ? h_pre[t * 4 + 0] : 0.0f,
        do_norm ? h_pre[t * 4 + 1] : 0.0f,
        do_norm ? h_pre[t * 4 + 2] : 0.0f,
        do_norm ? h_pre[t * 4 + 3] : 0.0f,
    };
    const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
      P vraw;
      if constexpr (FlushMode >= 3) {
        vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      } else {
        vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      }
      const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
      const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
      const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
      const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
      float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vf[i] = upcast_s(vraw.data[i]);
        f0[i] = upcast_s(r0.data[i]);
        f1[i] = upcast_s(r1.data[i]);
        f2[i] = upcast_s(r2.data[i]);
        f3[i] = upcast_s(r3.data[i]);
        acc[i] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float ps = p[s];
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
        const float aps = ap[s];
        P oraw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
          oraw.data[i] = rv;
          if (do_norm) {
            acc[i] += upcast_s(rv) * aps;
          }
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
      }
      if (do_norm) {
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float v = upcast_s(downcast_s<nv_bfloat16>(acc[i]));
          s_comb[base + i] = v;
          sq += v * v;
        }
      }
    }
    if (do_norm) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      }
      if (lane == 0) s_warp[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        }
        if (lane == 0) {
          s_warp[0] = rsqrtf(s * (1.0f / static_cast<float>(hidden)) + eps);
        }
      }
      __syncthreads();
      const float inv = s_warp[0];
      const P* wv = reinterpret_cast<const P*>(norm_w);
      P* nv = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden);
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        const P wraw = wv[c];
        P oraw;
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          oraw.data[i] = downcast_s<nv_bfloat16>(
              s_comb[base + i] * inv * upcast_s(wraw.data[i]));
        }
        nv[c] = oraw;
      }
      if (t + gridDim.x < M) {
        __syncthreads();
      }
    }
  }
}

// Wave 5P-2 + W5W_SPLIT_LEADER_TMPL: 60-block th64 Fused 1-Barrier AR + mHC
template <int ngpus, int FlushMode = 2, bool LeaderBarrier = false>
__global__ void __launch_bounds__(64)
    cross_device_ar_mhc_post_split_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ pre_bf16_out,  // norm_out reused in-place when do_norm!
        float* __restrict__ partial_sq_out,      // [M * chunks_per_row]
        int rank,
        int M,
        int hidden,
        int chunks_per_row,
        int do_norm_flag,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

  const int vec_cols = hidden >> 3;
  const int cols_per_chunk = vec_cols / chunks_per_row;
  const int t = static_cast<int>(blockIdx.x) / chunks_per_row;
  const int chunk = static_cast<int>(blockIdx.x) - t * chunks_per_row;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  // Phase 1: Write local chunk (with optional FP32 BF16 addend!) to self IPC slot
  if (t < M) {
    const P* src_row = reinterpret_cast<const P*>(
        raw_input + static_cast<size_t>(t) * hidden);
    P* dst_row = self_buf + row_vec_base;
    if (opt_addend != nullptr) {
      const P* add_row = reinterpret_cast<const P*>(
          opt_addend + static_cast<size_t>(t) * hidden);
      for (int c = c_start + threadIdx.x; c < c_end; c += blockDim.x) {
        P a = src_row[c];
        const P b = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a.data[i] = downcast_s<nv_bfloat16>(upcast_s(a.data[i]) + upcast_s(b.data[i]));
        }
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, a);
        } else {
          dst_row[c] = a;
        }
      }
    } else {
      for (int c = c_start + threadIdx.x; c < c_end; c += blockDim.x) {
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, src_row[c]);
        } else {
          dst_row[c] = src_row[c];
        }
      }
    }
  }

  // W5V_AR_MHC_WT_CV + W5W_SPLIT_LEADER_CALL: Phase 2 barrier
  if constexpr (LeaderBarrier) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }

  if (t >= M) return;

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }

  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const bool do_norm = (do_norm_flag != 0);
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f,
  };

  float sq = 0.0f;
  for (int c = c_start + threadIdx.x; c < c_end; c += blockDim.x) {
    // W5V_AR_MHC_READ_CV
    P vraw;
    if constexpr (FlushMode >= 3) {
      vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
    } else {
      vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
    }
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(vraw.data[i]);
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) {
          acc[i] += upcast_s(rv) * aps;
        }
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P praw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(acc[i]);
        praw.data[i] = pv;
        const float v = upcast_s(pv);
        sq += v * v;
      }
      reinterpret_cast<P*>(pre_bf16_out + static_cast<size_t>(t) * hidden)[c] = praw;
    }
  }

  if (do_norm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
    }
    __shared__ float s_w[2];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
      partial_sq_out[blockIdx.x] = s_w[0] + s_w[1];
    }
  }
}

// Wave 5R-1: Single-Kernel 60-Block Fused 1-Barrier AR + mHC + In-Register RMSNorm!
// Eliminates 80 w5p_mhc_rmsnorm_finish_inplace_kernel launches + 9.6MB HBM round-trip per step!
// W5W_SINGLE_LEADER_TMPL
template <int ngpus, int FlushMode = 2, bool LeaderBarrier = false>
__global__ void __launch_bounds__(64)
    cross_device_ar_mhc_post_split_single_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        uint32_t* __restrict__ mhc_scratch_u32,  // [0..255]: 4x64 psq, [256..287]: 4x8 done_cnt
        int rank,
        int M,
        int hidden,
        int chunks_per_row,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

  const int vec_cols = hidden >> 3;
  const int cols_per_chunk = vec_cols / chunks_per_row;
  const int t = static_cast<int>(blockIdx.x) / chunks_per_row;
  const int chunk = static_cast<int>(blockIdx.x) - t * chunks_per_row;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  if (t < M) {
    const P* src_row = reinterpret_cast<const P*>(raw_input + static_cast<size_t>(t) * hidden);
    const P* add_row = (opt_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
    P* dst_row = self_buf + row_vec_base;
    for (int c = c_start + threadIdx.x; c < c_end; c += blockDim.x) {
      P v = src_row[c];
      if (add_row != nullptr) {
        const P bv = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v.data[i] = downcast_s<nv_bfloat16>(upcast_s(v.data[i]) + upcast_s(bv.data[i]));
        }
      }
      // W5W_SINGLE_WT_CV
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(dst_row + c, v);
      } else {
        dst_row[c] = v;
      }
    }
  }

  if constexpr (LeaderBarrier) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }
  if (t >= M) return;

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {h_pre[t * 4 + 0], h_pre[t * 4 + 1], h_pre[t * 4 + 2], h_pre[t * 4 + 3]};

  // Fast register-resident path: cols_per_chunk == 64 == blockDim.x (H=5120, chunks=10 -> 1 iter!)
  const int c = c_start + threadIdx.x;
  float pre_f[8];
  float sq = 0.0f;
  if (c < c_end) {
    P vraw;
    if constexpr (FlushMode >= 3) {
      vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
    } else {
      vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
    }
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(vraw.data[i]);
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const nv_bfloat16 pv = downcast_s<nv_bfloat16>(acc[i]);
      const float v = upcast_s(pv);
      pre_f[i] = v;
      sq += v * v;
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[2];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int sslot = static_cast<int>(slot_id & 3u);
    const int row_base = sslot * 64 + t * chunks_per_row;
    uint32_t* psq_u32 = mhc_scratch_u32;
    uint32_t* done_u32 = mhc_scratch_u32 + 256 + sslot * 8 + t;
    st_flag_volatile(&psq_u32[row_base + chunk], __float_as_uint(s_w[0] + s_w[1]));
    __threadfence();
    const uint32_t my_ticket = atomicAdd(done_u32, 1u) + 1u;
    const uint32_t uchunks = static_cast<uint32_t>(chunks_per_row);
    const uint32_t target = ((my_ticket - 1u) / uchunks + 1u) * uchunks;
    // W5W_SINGLE_VOLATILE_SPIN: avoid hammering L2 atomic unit during spin
    while (ld_flag_volatile(done_u32) < target) {}
    __threadfence();
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      if (k < chunks_per_row) {
        sum_sq += __uint_as_float(ld_flag_volatile(&psq_u32[row_base + k]));
      }
    }
    s_inv = rsqrtf(sum_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  if (c < c_end) {
    const float inv = s_inv;
    const P wv = reinterpret_cast<const P*>(norm_w)[c];
    P ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.data[i] = downcast_s<nv_bfloat16>(pre_f[i] * inv * upcast_s(wv.data[i]));
    }
    reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
  }
}

__global__ void __launch_bounds__(64)
    w5p_mhc_rmsnorm_finish_inplace_kernel(
        nv_bfloat16* __restrict__ norm_inout,
        const float* __restrict__ partial_sq,
        const nv_bfloat16* __restrict__ norm_w,
        int chunks_per_row,
        int hidden,
        float eps) {
  using P = typename packed_t<nv_bfloat16>::P;
  const int t = static_cast<int>(blockIdx.x) / chunks_per_row;
  const int chunk = static_cast<int>(blockIdx.x) - t * chunks_per_row;
  const float* psq = partial_sq + t * chunks_per_row;
  float sum_sq = 0.0f;
  for (int i = 0; i < chunks_per_row; ++i) sum_sq += psq[i];
  const float inv = rsqrtf(sum_sq * (1.0f / static_cast<float>(hidden)) + eps);
  const int vec_cols = hidden >> 3;
  const int cols_per_chunk = vec_cols / chunks_per_row;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  P* row_p = reinterpret_cast<P*>(norm_inout + static_cast<size_t>(t) * hidden);
  const P* w_p = reinterpret_cast<const P*>(norm_w);
  for (int c = c_start + threadIdx.x; c < c_end; c += blockDim.x) {
    const P pv = row_p[c];
    const P wv = w_p[c];
    P ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.data[i] = downcast_s<nv_bfloat16>(
          upcast_s(pv.data[i]) * inv * upcast_s(wv.data[i]));
    }
    row_p[c] = ov;
  }
}

// Wave 5G-1b: Fused 1-Barrier ReduceScatter + Local Addend + mHC Post-Combine + Pre-Mix + RMSNorm (DP8 MoE!)
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(256, 1)
    cross_device_rs_add_mhc_post_norm_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_local_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        int rank,
        int local_M,
        int hidden,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const int vec_cols = hidden >> 3;
  const size_t slice_vecs = static_cast<size_t>(local_M) * vec_cols;

  // Phase 1: Exact per-block producer-consumer scatter for rows t = blockIdx.x + k*gridDim.x across ALL ranks r
  for (int t = blockIdx.x; t < local_M; t += gridDim.x) {
    const size_t t_off = static_cast<size_t>(t) * vec_cols;
#pragma unroll
    for (int r = 0; r < ngpus; ++r) {
      const size_t base = static_cast<size_t>(r) * slice_vecs + t_off;
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(self_buf + base + c, raw_p[base + c]);
        } else {
          self_buf[base + c] = raw_p[base + c];
        }
      }
    }
  }

  // W5W_RS_WT_CV
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;
  const bool do_norm = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const size_t rank_base = static_cast<size_t>(rank) * slice_vecs;

  for (int t = blockIdx.x; t < local_M; t += gridDim.x) {
    const float* p = h_post + static_cast<size_t>(t) * 4;
    const float* cm = h_comb + static_cast<size_t>(t) * 16;
    const float ap[4] = {
        do_norm ? h_pre[t * 4 + 0] : 0.0f,
        do_norm ? h_pre[t * 4 + 1] : 0.0f,
        do_norm ? h_pre[t * 4 + 2] : 0.0f,
        do_norm ? h_pre[t * 4 + 3] : 0.0f,
    };
    const size_t row_vec_base = rank_base + static_cast<size_t>(t) * vec_cols;
    const P* add_row = (opt_local_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_local_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
      P vraw;
      if constexpr (FlushMode >= 3) {
        vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      } else {
        vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      }
      if (add_row != nullptr) {
        const P b = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          vraw.data[i] = downcast_s<nv_bfloat16>(upcast_s(vraw.data[i]) + upcast_s(b.data[i]));
        }
      }
      const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
      const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
      const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
      const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
      float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vf[i] = upcast_s(vraw.data[i]);
        f0[i] = upcast_s(r0.data[i]);
        f1[i] = upcast_s(r1.data[i]);
        f2[i] = upcast_s(r2.data[i]);
        f3[i] = upcast_s(r3.data[i]);
        acc[i] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float ps = p[s];
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
        const float aps = ap[s];
        P oraw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
          oraw.data[i] = rv;
          if (do_norm) {
            acc[i] += upcast_s(rv) * aps;
          }
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
      }
      if (do_norm) {
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float v = upcast_s(downcast_s<nv_bfloat16>(acc[i]));
          s_comb[base + i] = v;
          sq += v * v;
        }
      }
    }
    if (do_norm) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      }
      if (lane == 0) s_warp[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        }
        if (lane == 0) {
          s_warp[0] = rsqrtf(s * (1.0f / static_cast<float>(hidden)) + eps);
        }
      }
      __syncthreads();
      const float inv = s_warp[0];
      const P* wv = reinterpret_cast<const P*>(norm_w);
      P* nv = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden);
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        const P wraw = wv[c];
        P oraw;
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          oraw.data[i] = downcast_s<nv_bfloat16>(
              s_comb[base + i] * inv * upcast_s(wraw.data[i]));
        }
        nv[c] = oraw;
      }
      if (t + gridDim.x < local_M) {
        __syncthreads();
      }
    }
  }
}


// Wave 6O-1: 2-GPU Pairwise (rank, rank^1) IPC AllReduce + Residual + Optional Bias (BF16).
// Uses lower 4MB [0 .. reg_bytes/2 - 4096) for payload and [reg_bytes/2 - 4096 .. reg_bytes/2)
// for dedicated 2-GPU per-block flags (100% disjoint from sg_ and [4MB..8MB) fused_1barrier slots!).
// 100% MUSA-Graph capturable (monotonic flag counter lives in GPU memory).
template <int FlushMode>
__global__ void __launch_bounds__(256, 1)
    cross_device_pair_ar_add_bf16(RankData* _dp,
                                  const nv_bfloat16* __restrict__ raw_input,
                                  const nv_bfloat16* __restrict__ residual,
                                  const nv_bfloat16* __restrict__ opt_bias,
                                  nv_bfloat16* __restrict__ out,
                                  int rank,
                                  int num_vecs,
                                  int vec_cols,
                                  size_t flag_off) {
  using P = typename packed_t<nv_bfloat16>::P;
  auto dp = *_dp;
  const int peer = rank ^ 1;
  P* self_buf = reinterpret_cast<P*>(const_cast<void*>(dp.ptrs[rank]));
  const P* peer_buf = reinterpret_cast<const P*>(dp.ptrs[peer]);
  uint32_t* self_f = reinterpret_cast<uint32_t*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + flag_off);
  uint32_t* peer_f = reinterpret_cast<uint32_t*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[peer])) + flag_off);

  const P* src = reinterpret_cast<const P*>(raw_input);
  const P* res = reinterpret_cast<const P*>(residual);
  const P* bias = (opt_bias != nullptr) ? reinterpret_cast<const P*>(opt_bias) : nullptr;
  P* dst = reinterpret_cast<P*>(out);

  const int tid = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * 256;
  for (int idx = tid; idx < num_vecs; idx += stride) {
    const P v = src[idx];
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_buf + idx, v);
    } else {
      self_buf[idx] = v;
    }
  }
#if 1  // USE_MUSA
  if constexpr (FlushMode == 3 || FlushMode == 5) {
    __threadfence_system();
  }
#endif
  __syncthreads();
#if 1  // USE_MUSA
  if constexpr (FlushMode == 1 || FlushMode == 2 || FlushMode == 4) {
    if (threadIdx.x == 0) flushInv_byp();
    __syncthreads();
  }
#endif
  __shared__ uint32_t s_flag;
  const int b = static_cast<int>(blockIdx.x);
  if (threadIdx.x == 0) {
    const uint32_t fl = ld_flag_volatile(&self_f[128 + b]) + 1u;
    s_flag = fl;
    st_flag_volatile(&peer_f[b], fl);
    while (ld_flag_volatile(&self_f[b]) != fl) {}
  }
  __syncthreads();
#if 1  // USE_MUSA
  if constexpr (FlushMode == 2) {
    if (threadIdx.x == 0) flushInv_byp();
    __syncthreads();
  }
#endif
  for (int idx = tid; idx < num_vecs; idx += stride) {
    const P sv = src[idx];
    const P pv = (FlushMode >= 3) ? ld_vec128_cv(peer_buf + idx) : peer_buf[idx];
    const P rv = res[idx];
    P ov;
    if (bias != nullptr) {
      const P bv = bias[idx % vec_cols];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float ar = upcast_s(sv.data[i]) + upcast_s(pv.data[i]);
        ov.data[i] = downcast_s<nv_bfloat16>(
            upcast_s(rv.data[i]) + ar + upcast_s(bv.data[i]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float ar = upcast_s(sv.data[i]) + upcast_s(pv.data[i]);
        ov.data[i] = downcast_s<nv_bfloat16>(upcast_s(rv.data[i]) + ar);
      }
    }
    dst[idx] = ov;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t fl = s_flag;
    st_flag_volatile(&peer_f[64 + b], fl);
    while (ld_flag_volatile(&self_f[64 + b]) != fl) {}
    st_flag_volatile(&self_f[128 + b], fl);
  }
  __syncthreads();
}

// Wave 5G-2B: Fused 1-Barrier Custom AllGather + TP Argmax Pack for Draft Markov!
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(32, 1)
    cross_device_ag_argmax_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const uint4* __restrict__ packed_in,
        int64_t* __restrict__ prev_out,
        int64_t* __restrict__ tokens_out,
        int rank,
        int B,
        int n_spec,
        int step_col,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  uint4* self_buf = reinterpret_cast<uint4*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  if (threadIdx.x == 0) {
    for (int b = blockIdx.x; b < B; b += gridDim.x) {
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_buf + b, packed_in[b]);
      } else {
        self_buf[b] = packed_in[b];
      }
    }
  }
  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  const int lane = threadIdx.x;
  const uint4* my_peer_buf = (lane < ngpus)
      ? reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(dp.ptrs[lane]) + byte_off)
      : nullptr;
  for (int b = blockIdx.x; b < B; b += gridDim.x) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    if (lane < ngpus) {
      uint4 v;
      if constexpr (FlushMode >= 3) {
        v = ld_vec128_cv(my_peer_buf + b);
      } else {
        v = my_peer_buf[b];
      }
      best_v = __int_as_float(static_cast<int32_t>(v.x));
      best_i = static_cast<int32_t>(v.y);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      const int64_t winner = static_cast<int64_t>(best_i);
      if (prev_out != nullptr) prev_out[b] = winner;
      tokens_out[static_cast<int64_t>(b) * n_spec + step_col] = winner;
    }
  }
}

// MegaKernel #2 ("Weights That Stay" 2611.00506):
// Single persistent grid launch executing num_steps consecutive DSpark Markov
// head dot-product + strided base-logit add + local argmax + 1-barrier MTLink
// IPC cross-GPU argmax steps!
// Keeps markov_head_shard_ ([16160, 256] BF16 = 8.27 MiB) resident in L2 across
// all steps, eliminates .contiguous() copies, torch::zeros/copy_/linear, and
// ~55 intermediate kernel launches per decode step.
template <int ngpus, int FlushMode, bool LogitIsBF16>
__global__ void __launch_bounds__(256)
    mk_persistent_dspark_markov_ksteps_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const void* __restrict__ local_logits_base,  // [B, Q, v_local] (arbitrary strides!)
        int64_t* __restrict__ prev_ids,              // [B] (updated in-place each step!)
        const uint16_t* __restrict__ m_embed_u16,    // [V, 256] BF16
        const uint16_t* __restrict__ m_head_u16,     // [v_local, 256] BF16
        uint32_t* __restrict__ part_vals_u32,        // [16 * 64]
        int32_t* __restrict__ part_idxs,             // [16 * 64]
        int64_t* __restrict__ tokens_out,            // [B, n_spec]
        int rank,
        int B,
        int64_t v_local,
        int64_t vocab_offset,
        int64_t row_stride,                          // stride(0) of local_logits
        int64_t step_stride,                         // stride(1) of local_logits
        int start_step,                              // first k index into local_logits
        int num_steps,                               // number of Markov steps to run
        int n_spec,                                  // tokens_out.size(1)
        int start_dst_col,                           // destination col for step 0
        int col_mode,                                // 0: start_dst_col+s; 1: W10E tail (k<5?k:8+k-5)
        int fp32_logits,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t base_slot_id) {
  auto dp = *_dp;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int base = lane << 3;
  const int64_t num_warps_total = static_cast<int64_t>(gridDim.x) * 8;
  const int64_t global_warp = static_cast<int64_t>(blockIdx.x) * 8 + warp;

  __shared__ float s_emb[16][256];
  __shared__ float s_val[16][8];
  __shared__ int32_t s_idx[16][8];
  __shared__ uint32_t s_gen;
  __shared__ int s_is_leader;

  auto bf16_to_f32 = [](uint16_t b) -> float {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
  };
  auto f32_to_bf16_f32 = [](float v) -> float {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return __uint_as_float(0x7fc00000u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t r = (u + 0x7fffu + lsb) & 0xffff0000u;
    return __uint_as_float(r);
  };

  for (int s = 0; s < num_steps; ++s) {
    const int k_step = start_step + s;
    const int dst_col = (col_mode == 1)
                            ? ((k_step < 5) ? k_step : (8 + (k_step - 5)))
                            : (start_dst_col + s);
    // 1. Load prev_ids[0..B-1] embeddings [B, 256] into SMEM
    for (int b = 0; b < B; ++b) {
      const int64_t prev = *reinterpret_cast<const volatile int64_t*>(prev_ids + b);
      const uint16_t* emb_row = m_embed_u16 + prev * 256;
      s_emb[b][tid] = bf16_to_f32(__ldg(emb_row + tid));
    }
    __syncthreads();

    // 2. Scan this block's stripe of v_local with m_head resident in L2!
    float best_v[16];
    int32_t best_i[16];
#pragma unroll
    for (int b = 0; b < 16; ++b) {
      best_v[b] = -INFINITY;
      best_i[b] = 0;
    }

    for (int64_t v = global_warp; v < v_local; v += num_warps_total) {
      const uint4 hv = __ldg(reinterpret_cast<const uint4*>(m_head_u16 + v * 256) + lane);
      const float h0 = __uint_as_float((hv.x & 0xffffu) << 16);
      const float h1 = __uint_as_float(hv.x & 0xffff0000u);
      const float h2 = __uint_as_float((hv.y & 0xffffu) << 16);
      const float h3 = __uint_as_float(hv.y & 0xffff0000u);
      const float h4 = __uint_as_float((hv.z & 0xffffu) << 16);
      const float h5 = __uint_as_float(hv.z & 0xffff0000u);
      const float h6 = __uint_as_float((hv.w & 0xffffu) << 16);
      const float h7 = __uint_as_float(hv.w & 0xffff0000u);
      const int32_t gidx = static_cast<int32_t>(vocab_offset + v);
      for (int b = 0; b < B; ++b) {
        const float* eb = &s_emb[b][base];
        float dot = fmaf(eb[0], h0, fmaf(eb[1], h1, fmaf(eb[2], h2, fmaf(eb[3], h3,
                    fmaf(eb[4], h4, fmaf(eb[5], h5, fmaf(eb[6], h6, eb[7] * h7)))))));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, off, 32);
        }
        if (lane == 0) {
          const float bias_val = f32_to_bf16_f32(dot);
          const int64_t loff = static_cast<int64_t>(b) * row_stride +
                               static_cast<int64_t>(k_step) * step_stride + v;
          const float base_l = LogitIsBF16
              ? bf16_to_f32(__ldg(reinterpret_cast<const uint16_t*>(local_logits_base) + loff))
              : __ldg(reinterpret_cast<const float*>(local_logits_base) + loff);
          const float total = fp32_logits ? (base_l + bias_val)
                                          : f32_to_bf16_f32(base_l + bias_val);
          if (total > best_v[b] || (total == best_v[b] && gidx < best_i[b])) {
            best_v[b] = total;
            best_i[b] = gidx;
          }
        }
      }
    }

    if (lane == 0) {
      for (int b = 0; b < B; ++b) {
        s_val[b][warp] = best_v[b];
        s_idx[b][warp] = best_i[b];
      }
    }
    __syncthreads();

    // 3. Per-block 8-warp reduce -> write block partial to device scratch
    for (int b = warp; b < B; b += 8) {
      float wv = (lane < 8) ? s_val[b][lane] : -INFINITY;
      int32_t wi = (lane < 8) ? s_idx[b][lane] : 0;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, wv, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off, 32);
        if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
      }
      if (lane == 0) {
        *reinterpret_cast<volatile uint32_t*>(part_vals_u32 + b * 64 + blockIdx.x) = __float_as_uint(wv);
        *reinterpret_cast<volatile int32_t*>(part_idxs + b * 64 + blockIdx.x) = wi;
      }
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      const uint32_t gen = ld_flag_volatile(&self_sg->_flag[126]) + 1u;
      s_gen = gen;
      const uint32_t p = gen & 1u;
      const uint32_t arrived = atomicAdd(&self_sg->start[125][p], 1u) + 1u;
      s_is_leader = (arrived == gridDim.x) ? 1 : 0;
    }
    __syncthreads();

    const uint32_t gen = s_gen;
    if (s_is_leader) {
      if (tid == 0) {
        self_sg->start[125][(gen & 1u) ^ 1u] = 0u;
      }
      __threadfence();
      const uint32_t slot_id = (base_slot_id + static_cast<uint32_t>(s)) & 3u;
      const size_t byte_off =
          base_slot_bytes + static_cast<size_t>(slot_id) * slot_stride_bytes;
      uint4* self_buf = reinterpret_cast<uint4*>(
          reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

      // 4. Leader reduces gridDim.x partials per b and publishes to IPC slot
      for (int b = warp; b < B; b += 8) {
        float gv = -INFINITY;
        int32_t gi = 0;
        for (uint32_t i = lane; i < gridDim.x; i += 32u) {
          const float v = __uint_as_float(
              *reinterpret_cast<const volatile uint32_t*>(part_vals_u32 + b * 64 + i));
          const int32_t idx =
              *reinterpret_cast<const volatile int32_t*>(part_idxs + b * 64 + i);
          if (v > gv || (v == gv && idx < gi)) { gv = v; gi = idx; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, gv, off, 32);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off, 32);
          if (ov > gv || (ov == gv && oi < gi)) { gv = ov; gi = oi; }
        }
        if (lane == 0) {
          const uint4 pkt = make_uint4(
              __float_as_uint(gv), static_cast<uint32_t>(gi), 0u, 0u);
          if constexpr (FlushMode >= 3) {
            st_vec128_wt(self_buf + b, pkt);
          } else {
            self_buf[b] = pkt;
          }
        }
      }
      __syncthreads();
#if 1  // USE_MUSA
      if constexpr (FlushMode == 3 || FlushMode == 5) {
        __threadfence_system();
      } else if constexpr (FlushMode == 1 || FlushMode == 2 || FlushMode == 4) {
        if (tid == 0) flushInv_byp();
      }
#endif
      __syncthreads();

      // 5. Cross-GPU 1-barrier handshake on reserved slot 126
      if (tid < ngpus) {
        const int peer = (rank + tid) % ngpus;
        auto peer_counter_ptr = (gen & 1u)
            ? &sg.signals[peer]->start[126][rank]
            : &sg.signals[peer]->end[126][rank];
        auto self_counter_ptr = (gen & 1u)
            ? &self_sg->start[126][peer]
            : &self_sg->end[126][peer];
        st_flag_volatile(peer_counter_ptr, gen);
        while (ld_flag_volatile(self_counter_ptr) != gen);
      }
      __syncthreads();
#if 1  // USE_MUSA
      if constexpr (FlushMode == 2) {
        if (tid == 0) flushInv_byp();
        __syncthreads();
      }
#endif

      // 6. Deterministic peer=0..ngpus-1 global argmax -> write prev_ids & tokens_out
      const uint4* my_peer_buf = (lane < ngpus)
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const char*>(dp.ptrs[lane]) + byte_off)
          : nullptr;
      for (int b = warp; b < B; b += 8) {
        float bv = -INFINITY;
        int32_t bi = 0;
        if (lane < ngpus) {
          uint4 pv;
          if constexpr (FlushMode >= 3) {
            pv = ld_vec128_cv(my_peer_buf + b);
          } else {
            pv = my_peer_buf[b];
          }
          bv = __uint_as_float(pv.x);
          bi = static_cast<int32_t>(pv.y);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
          const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
          const int64_t winner = static_cast<int64_t>(bi);
          *reinterpret_cast<volatile int64_t*>(prev_ids + b) = winner;
          tokens_out[static_cast<int64_t>(b) * n_spec + dst_col] = winner;
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        st_flag_volatile(&self_sg->_flag[126], gen);
        __threadfence();
        st_flag_volatile(&self_sg->end[125][0], gen);
      }
    } else {
      if (tid == 0) {
        while (ld_flag_volatile(&self_sg->end[125][0]) != gen) {}
      }
      __syncthreads();
      __threadfence();
    }
    __syncthreads();
  }
}



// Wave 5Q-3a: 60-block th64 Fused w4a8_combine + shared_add + 1-barrier AR + mHC Post-Combine + Pre-Mix!
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(64)
    cross_device_w4a8_combine_ar_mhc_split_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,  // [E_local, cap, H]
        const int64_t* __restrict__ expert_ids,         // [M, topk]
        const int32_t* __restrict__ route_rows,         // [M, topk]
        const float* __restrict__ route_weights,        // [M, topk]
        const nv_bfloat16* __restrict__ opt_addend,     // [M, H] (shared_out)
        const nv_bfloat16* __restrict__ residual,       // [M, 4, H]
        const float* __restrict__ h_post,               // [M, 4]
        const float* __restrict__ h_comb,               // [M, 4, 4]
        const float* __restrict__ h_pre,                // [M, 4] or nullptr
        nv_bfloat16* __restrict__ res1_out,             // [M, 4, H]
        nv_bfloat16* __restrict__ pre_bf16_out,         // [M, H]
        float* __restrict__ partial_sq_out,             // [M * chunks_per_row]
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        int chunks_per_row,
        int do_norm_flag,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

  const int vec_cols = hidden >> 3;
  const int cols_per_chunk = vec_cols / chunks_per_row;
  const int t = static_cast<int>(blockIdx.x) / chunks_per_row;
  const int chunk = static_cast<int>(blockIdx.x) - t * chunks_per_row;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  if (t < M) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    P* dst_row = self_buf + row_vec_base;
    const P* add_row = (opt_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
    for (int c = c_start + threadIdx.x; c < c_end; c += blockDim.x) {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < n_loc; ++s) {
        const P ev = reinterpret_cast<const P*>(expert_output + e_off[s])[c];
        const float w = e_wt[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += upcast_s(ev.data[i]) * w;
        }
      }
      P out_v;
      if (add_row != nullptr) {
        const P bv = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_v.data[i] = downcast_s<nv_bfloat16>(
              upcast_s(downcast_s<nv_bfloat16>(acc[i])) + upcast_s(bv.data[i]));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_v.data[i] = downcast_s<nv_bfloat16>(acc[i]);
        }
      }
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(dst_row + c, out_v);
      } else {
        dst_row[c] = out_v;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  if (t >= M) return;

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const bool do_norm = (do_norm_flag != 0);
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f,
  };

  float sq = 0.0f;
  for (int c = c_start + threadIdx.x; c < c_end; c += blockDim.x) {
    P vraw;
    if constexpr (FlushMode >= 3) {
      vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
    } else {
      vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
    }
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(vraw.data[i]);
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P praw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(acc[i]);
        praw.data[i] = pv;
        const float v = upcast_s(pv);
        sq += v * v;
      }
      reinterpret_cast<P*>(pre_bf16_out + static_cast<size_t>(t) * hidden)[c] = praw;
    }
  }
  if (do_norm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
    __shared__ float s_w[2];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) partial_sq_out[blockIdx.x] = s_w[0] + s_w[1];
  }
}



// W6H-2a: Single-Kernel 1-Wave (<=60 blocks) 1-Barrier Split AR + mHC + In-Register RMSNorm!
// Supports M=1..24 with 1 exact wave on 60-MP X10000:
//   mode 0 (M<=6):  chunks=10, BlockThreads=64,  MaxIter=1 (<=60 blocks)
//   mode 1 (M<=12): chunks=5,  BlockThreads=128, MaxIter=1 (<=60 blocks)
//   mode 2 (M<=24): chunks=2,  BlockThreads=160, MaxIter=2 (<=48 blocks)
// Mode-separated done_u32 prevents mixed-divisor deadlock across dynamic M transitions!
template <int ngpus, int FlushMode, int BlockThreads, int MaxIter, int SelfRegMode = 0, bool LeaderBar = false>
__global__ void __launch_bounds__(BlockThreads, 1)
    cross_device_ar_mhc_post_split_single_1barrier_v2(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        uint32_t* __restrict__ mhc_scratch_u32,
        int rank,
        int M,
        int hidden,
        int chunks_per_row,
        int chunk_mode,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

  const int vec_cols = hidden >> 3;
  const int cols_per_chunk = vec_cols / chunks_per_row;
  const int t = static_cast<int>(blockIdx.x) / chunks_per_row;
  const int chunk = static_cast<int>(blockIdx.x) - t * chunks_per_row;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;
  P self_val[MaxIter];

  if (t < M) {
    const P* src_row = reinterpret_cast<const P*>(raw_input + static_cast<size_t>(t) * hidden);
    const P* add_row = (opt_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
    P* dst_row = self_buf + row_vec_base;
#pragma unroll
    for (int it = 0; it < MaxIter; ++it) {
      const int c = c_start + it * BlockThreads + static_cast<int>(threadIdx.x);
      if (c < c_end) {
        P v = src_row[c];
        if (add_row != nullptr) {
          const P bv = add_row[c];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            v.data[i] = downcast_s<nv_bfloat16>(upcast_s(v.data[i]) + upcast_s(bv.data[i]));
          }
        }
        if constexpr (SelfRegMode > 0) self_val[it] = v;
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, v);
        } else {
          dst_row[c] = v;
        }
      }
    }
  }

  if constexpr (LeaderBar) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }
  if (t >= M) return;

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {h_pre[t * 4 + 0], h_pre[t * 4 + 1], h_pre[t * 4 + 2], h_pre[t * 4 + 3]};

  float pre_f[MaxIter][8];
  float sq = 0.0f;
#pragma unroll
  for (int it = 0; it < MaxIter; ++it) {
    const int c = c_start + it * BlockThreads + static_cast<int>(threadIdx.x);
    if (c < c_end) {
      P vraw;
      // W6S4_SELF_REG_REDUCE
      if constexpr (SelfRegMode == 1 && FlushMode >= 3) {
        vraw = packed_reduce_cv_self_reg<P, ngpus, A>(
            peer_ptrs, static_cast<int>(row_vec_base + c), rank, self_val[it]);
      } else if constexpr (SelfRegMode == 2 && FlushMode >= 3) {
        vraw = packed_reduce_cv_cyclic_self<P, ngpus, A>(
            peer_ptrs, static_cast<int>(row_vec_base + c), rank, self_val[it]);
      } else if constexpr (FlushMode >= 3) {
        vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      } else {
        vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      }
      const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
      const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
      const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
      const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
      float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vf[i] = upcast_s(vraw.data[i]);
        f0[i] = upcast_s(r0.data[i]);
        f1[i] = upcast_s(r1.data[i]);
        f2[i] = upcast_s(r2.data[i]);
        f3[i] = upcast_s(r3.data[i]);
        acc[i] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float ps = p[s];
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
        const float aps = ap[s];
        P oraw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
          oraw.data[i] = rv;
          acc[i] += upcast_s(rv) * aps;
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(acc[i]);
        const float v = upcast_s(pv);
        pre_f[it][i] = v;
        sq += v * v;
      }
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  constexpr int kWarps = BlockThreads / 32;
  __shared__ float s_w[kWarps];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float blk_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) blk_sq += s_w[w];
    const int sslot = static_cast<int>(slot_id & 3u);
    const int row_base = sslot * 512 + t * chunks_per_row;
    uint32_t* psq_u32 = mhc_scratch_u32;
    uint32_t* done_u32 = mhc_scratch_u32 + 2048 + (chunk_mode * 4 + sslot) * 32 + t;
    st_flag_volatile(&psq_u32[row_base + chunk], __float_as_uint(blk_sq));
    __threadfence();
    const uint32_t my_ticket = atomicAdd(done_u32, 1u) + 1u;
    const uint32_t uchunks = static_cast<uint32_t>(chunks_per_row);
    const uint32_t target = ((my_ticket - 1u) / uchunks + 1u) * uchunks;
    while (ld_flag_volatile(done_u32) < target) {}
    __threadfence();
    float sum_sq = 0.0f;
    for (int k = 0; k < chunks_per_row; ++k) {
      sum_sq += __uint_as_float(ld_flag_volatile(&psq_u32[row_base + k]));
    }
    s_inv = rsqrtf(sum_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int it = 0; it < MaxIter; ++it) {
    const int c = c_start + it * BlockThreads + static_cast<int>(threadIdx.x);
    if (c < c_end) {
      const P wv = reinterpret_cast<const P*>(norm_w)[c];
      P ov;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov.data[i] = downcast_s<nv_bfloat16>(pre_f[it][i] * inv * upcast_s(wv.data[i]));
      }
      reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
    }
  }
}

// Wave 6Q-1a: 256-Byte Coalesced Zero-Incast Single-Kernel 2-Stage (RS+AG) AR + mHC + RMSNorm!
// Grid: <<<M * 5, 128>>> for hidden=5120 (vec_cols=640, 5 chunks x 128 vecs, 16 vecs/rank/chunk).
// Phase 2: 8 half-warps read 16 contiguous vec128s (256B coalesced burst!) from peer=(rank+(tid>>4))&7,
//          store to 2KB smem s_rs[peer][j], sum in EXACT 0..7 order (100% bit-exact!) -> slotB!
// Phase 3: 8 half-warps read 16 contiguous vec128s (256B coalesced burst!) from owner=(rank+(tid>>4))&7
//          (4x less MTLink traffic: 429KB vs 1715KB at M=24, ZERO incast!) + mHC + single-kernel RMSNorm!
template <int FlushMode>
__global__ void __launch_bounds__(128, 1)
    w6q_ar_mhc_2stage_1k_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        uint32_t* __restrict__ mhc_scratch_u32,
        int rank,
        int M,
        int hidden,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  constexpr int kChunks = 5;
  constexpr size_t kSlotBOff = 524288;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + kSlotBOff);

  const int tid = static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.x) / kChunks;
  const int chunk = static_cast<int>(blockIdx.x) - t * kChunks;
  const int vec_cols = hidden >> 3;  // 640
  const int c_start = chunk * 128;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  // Phase 1: Write local [c_start .. c_start+127] to self_slotA
  if (t < M) {
    const int c = c_start + tid;
    const P* src_row = reinterpret_cast<const P*>(raw_input + static_cast<size_t>(t) * hidden);
    P v = src_row[c];
    if (opt_addend != nullptr) {
      const P bv = reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)[c];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        v.data[i] = downcast_s<nv_bfloat16>(upcast_s(v.data[i]) + upcast_s(bv.data[i]));
      }
    }
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_slotA + row_vec_base + c, v);
    } else {
      self_slotA[row_vec_base + c] = v;
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Phase 2: 8 half-warps x 16 contiguous vec128s = 256B coalesced P2P bursts, zero incast!
  __shared__ P s_rs[8][16];
  if (t < M) {
    const int peer = (rank + (tid >> 4)) & 7;
    const int j = tid & 15;
    const P* peer_A = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[peer]) + byte_off);
    const size_t src_idx = row_vec_base + static_cast<size_t>(c_start) +
                           static_cast<size_t>(rank) * 16 + j;
    s_rs[peer][j] = (FlushMode >= 3) ? ld_vec128_cv(peer_A + src_idx) : peer_A[src_idx];
  }
  __syncthreads();
  if (t < M && tid < 16) {
    float sum[8];
    const P v0 = s_rs[0][tid];
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i] = upcast_s(v0.data[i]);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const P vp = s_rs[p][tid];
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[i] += upcast_s(vp.data[i]);
    }
    P sv;
#pragma unroll
    for (int i = 0; i < 8; ++i) sv.data[i] = downcast_s<nv_bfloat16>(sum[i]);
    const size_t dst_b = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + tid;
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_slotB + dst_b, sv);
    } else {
      self_slotB[dst_b] = sv;
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  if (t >= M) return;

  // Phase 3: Zero-incast 256B-coalesced AllGather (1 P2P load per thread!) + mHC + Single-Kernel RMSNorm
  const int owner = (rank + (tid >> 4)) & 7;
  const int j = tid & 15;
  const int c = c_start + owner * 16 + j;
  const P* owner_B = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + kSlotBOff);
  const size_t b_idx = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + j;
  const P vraw = (FlushMode >= 3) ? ld_vec128_cv(owner_B + b_idx) : owner_B[b_idx];

  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {h_pre[t * 4 + 0], h_pre[t * 4 + 1], h_pre[t * 4 + 2], h_pre[t * 4 + 3]};
  const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
  const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
  const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
  const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
  float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vf[i] = upcast_s(vraw.data[i]);
    f0[i] = upcast_s(r0.data[i]);
    f1[i] = upcast_s(r1.data[i]);
    f2[i] = upcast_s(r2.data[i]);
    f3[i] = upcast_s(r3.data[i]);
    acc[i] = 0.0f;
  }
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float ps = p[s];
    const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
    const float aps = ap[s];
    P oraw;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
          c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
      oraw.data[i] = rv;
      acc[i] += upcast_s(rv) * aps;
    }
    reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
  }
  float pre_f[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = upcast_s(downcast_s<nv_bfloat16>(acc[i]));
    pre_f[i] = v;
    sq += v * v;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float blk_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const int sslot = static_cast<int>(slot_id & 3u);
    const int row_base = sslot * 512 + t * kChunks;
    uint32_t* psq_u32 = mhc_scratch_u32;
    uint32_t* done_u32 = mhc_scratch_u32 + 2048 + (2 * 4 + sslot) * 32 + t;
    st_flag_volatile(&psq_u32[row_base + chunk], __float_as_uint(blk_sq));
    __threadfence();
    const uint32_t my_ticket = atomicAdd(done_u32, 1u) + 1u;
    const uint32_t target = ((my_ticket - 1u) / 5u + 1u) * 5u;
    while (ld_flag_volatile(done_u32) < target) {}
    __threadfence();
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      sum_sq += __uint_as_float(ld_flag_volatile(&psq_u32[row_base + k]));
    }
    s_inv = rsqrtf(sum_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const P wv = reinterpret_cast<const P*>(norm_w)[c];
  P ov;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ov.data[i] = downcast_s<nv_bfloat16>(pre_f[i] * inv * upcast_s(wv.data[i]));
  }
  reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
}

// Wave 6Q-1b: 256-Byte Coalesced Zero-Incast Single-Kernel 2-Stage W4A8 Combine + SharedAdd + AR + mHC + RMSNorm!
template <int FlushMode>
__global__ void __launch_bounds__(128, 1)
    w6q_w4a8_combine_ar_mhc_2stage_1k_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,
        const int64_t* __restrict__ expert_ids,
        const int32_t* __restrict__ route_rows,
        const float* __restrict__ route_weights,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        uint32_t* __restrict__ mhc_scratch_u32,
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  constexpr int kChunks = 5;
  constexpr size_t kSlotBOff = 524288;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + kSlotBOff);

  const int tid = static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.x) / kChunks;
  const int chunk = static_cast<int>(blockIdx.x) - t * kChunks;
  const int vec_cols = hidden >> 3;  // 640
  const int c_start = chunk * 128;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  // Phase 1: W4A8 combine + optional shared addend -> self_slotA
  if (t < M) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    const int c = c_start + tid;
    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < n_loc; ++k) {
      const P ev = reinterpret_cast<const P*>(expert_output + e_off[k])[c];
      const float w = e_wt[k];
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[i] += upcast_s(ev.data[i]) * w;
    }
    if (opt_addend != nullptr) {
      const P bv = reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)[c];
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[i] += upcast_s(bv.data[i]);
    }
    P v;
#pragma unroll
    for (int i = 0; i < 8; ++i) v.data[i] = downcast_s<nv_bfloat16>(sum[i]);
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_slotA + row_vec_base + c, v);
    } else {
      self_slotA[row_vec_base + c] = v;
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Phase 2: 8 half-warps x 16 contiguous vec128s = 256B coalesced P2P bursts, zero incast!
  __shared__ P s_rs[8][16];
  if (t < M) {
    const int peer = (rank + (tid >> 4)) & 7;
    const int j = tid & 15;
    const P* peer_A = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[peer]) + byte_off);
    const size_t src_idx = row_vec_base + static_cast<size_t>(c_start) +
                           static_cast<size_t>(rank) * 16 + j;
    s_rs[peer][j] = (FlushMode >= 3) ? ld_vec128_cv(peer_A + src_idx) : peer_A[src_idx];
  }
  __syncthreads();
  if (t < M && tid < 16) {
    float sum[8];
    const P v0 = s_rs[0][tid];
#pragma unroll
    for (int i = 0; i < 8; ++i) sum[i] = upcast_s(v0.data[i]);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const P vp = s_rs[p][tid];
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[i] += upcast_s(vp.data[i]);
    }
    P sv;
#pragma unroll
    for (int i = 0; i < 8; ++i) sv.data[i] = downcast_s<nv_bfloat16>(sum[i]);
    const size_t dst_b = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + tid;
    if constexpr (FlushMode >= 3) {
      st_vec128_wt(self_slotB + dst_b, sv);
    } else {
      self_slotB[dst_b] = sv;
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  if (t >= M) return;

  // Phase 3: Zero-incast 256B-coalesced AllGather + mHC + Single-Kernel RMSNorm
  const int owner = (rank + (tid >> 4)) & 7;
  const int j = tid & 15;
  const int c = c_start + owner * 16 + j;
  const P* owner_B = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + kSlotBOff);
  const size_t b_idx = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + j;
  const P vraw = (FlushMode >= 3) ? ld_vec128_cv(owner_B + b_idx) : owner_B[b_idx];

  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {h_pre[t * 4 + 0], h_pre[t * 4 + 1], h_pre[t * 4 + 2], h_pre[t * 4 + 3]};
  const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
  const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
  const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
  const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
  float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    vf[i] = upcast_s(vraw.data[i]);
    f0[i] = upcast_s(r0.data[i]);
    f1[i] = upcast_s(r1.data[i]);
    f2[i] = upcast_s(r2.data[i]);
    f3[i] = upcast_s(r3.data[i]);
    acc[i] = 0.0f;
  }
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float ps = p[s];
    const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
    const float aps = ap[s];
    P oraw;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
          c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
      oraw.data[i] = rv;
      acc[i] += upcast_s(rv) * aps;
    }
    reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
  }
  float pre_f[8];
  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = upcast_s(downcast_s<nv_bfloat16>(acc[i]));
    pre_f[i] = v;
    sq += v * v;
  }

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float blk_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    const int sslot = static_cast<int>(slot_id & 3u);
    const int row_base = sslot * 512 + t * kChunks;
    uint32_t* psq_u32 = mhc_scratch_u32;
    uint32_t* done_u32 = mhc_scratch_u32 + 2048 + (2 * 4 + sslot) * 32 + t;
    st_flag_volatile(&psq_u32[row_base + chunk], __float_as_uint(blk_sq));
    __threadfence();
    const uint32_t my_ticket = atomicAdd(done_u32, 1u) + 1u;
    const uint32_t target = ((my_ticket - 1u) / 5u + 1u) * 5u;
    while (ld_flag_volatile(done_u32) < target) {}
    __threadfence();
    float sum_sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      sum_sq += __uint_as_float(ld_flag_volatile(&psq_u32[row_base + k]));
    }
    s_inv = rsqrtf(sum_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const P wv = reinterpret_cast<const P*>(norm_w)[c];
  P ov;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    ov.data[i] = downcast_s<nv_bfloat16>(pre_f[i] * inv * upcast_s(wv.data[i]));
  }
  reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
}





// ==============================================================================
// Wave 8C v2: Fast 2-Stage Column-Sharded Cached AR + Fused mHC + 5-Slot Deterministic RMSNorm!
// - ZERO atomics: each of the 5 half-warps per row writes its own slot psq[t*5 + (c_local>>4)]!
// - 100% bitwise deterministic across runs!
// - Cached 128-bit burst P2P in Stage 1 & Stage 2 (matches cross_device_reduce_2stage 61us BW!)
// ==============================================================================
__global__ void __launch_bounds__(256)
    w8_bf16_add_stage_wt_kernel(const nv_bfloat16* __restrict__ raw_input,
                                const nv_bfloat16* __restrict__ opt_addend,
                                nv_bfloat16* __restrict__ dst_slot,
                                int total_vecs) {
  using P = typename packed_t<nv_bfloat16>::P;
  const P* src = reinterpret_cast<const P*>(raw_input);
  const P* add = reinterpret_cast<const P*>(opt_addend);
  P* dst = reinterpret_cast<P*>(dst_slot);
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  for (int idx = tid; idx < total_vecs; idx += stride) {
    P v = src[idx];
    const P a = add[idx];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      v.data[k] = downcast_s<nv_bfloat16>(upcast_s(v.data[k]) + upcast_s(a.data[k]));
    }
    st_vec128_wt(dst + idx, v);
  }
}

__global__ void __launch_bounds__(128)
    w8_rmsnorm_finish_5psq_kernel(nv_bfloat16* __restrict__ norm_out,
                                  const float* __restrict__ psq5,
                                  const nv_bfloat16* __restrict__ norm_w,
                                  int hidden,
                                  float eps) {
  using P = typename packed_t<nv_bfloat16>::P;
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float s_inv;
  if (tid == 0) {
    const float* row_p = psq5 + static_cast<size_t>(t) * 5;
    const float total_sq = row_p[0] + row_p[1] + row_p[2] + row_p[3] + row_p[4];
    s_inv = rsqrtf(total_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const int vec_cols = hidden >> 3;
  P* row_out = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden);
  const P* w_ptr = reinterpret_cast<const P*>(norm_w);
  for (int c = tid; c < vec_cols; c += 128) {
    const P pr = row_out[c];
    const P wv = w_ptr[c];
    P ov;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ov.data[k] = downcast_s<nv_bfloat16>(upcast_s(pr.data[k]) * inv * upcast_s(wv.data[k]));
    }
    row_out[c] = ov;
  }
}

// StageMode:
//   1 = 1-kernel zero-copy (per-block producer-consumer st_vec128_wt Stage 0)
//   2 = 2-kernel (pre-staged via cudaMemcpyAsync or w8_bf16_add_stage_wt_kernel)
// BarrierMode:
//   0 = barrier_at_start + barrier_at_end<8, false> (exact cross_device_reduce_2stage!)
//   1 = barrier_at_start + barrier_at_start_release<8, 2> (hoisted pre+post flushInv_byp!)
//   2 = barrier_at_start_release<8, 2> at BOTH Stage 0->1 AND Stage 1->2 (maximum strictness!)
template <int StageMode, int BarrierMode>
__global__ void __launch_bounds__(256, 1)
    w8_ar_mhc_2stage_fast_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        float* __restrict__ psq5,
        int rank,
        int M,
        int do_norm,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  constexpr int ngpus = 8;
  constexpr int kHidden = 5120;
  constexpr int kVecCols = 640;
  constexpr int kColPart = 80;

  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const int part = M * kColPart;

  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;

  const P* ptrs[ngpus];
  P* tmps[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    const int target = (rank + i) & 7;
    ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[target]) + byte_off);
    tmps[i] = reinterpret_cast<P*>(sg.signals[target] + 1);
  }
  P* self_slotA = const_cast<P*>(ptrs[0]);
  P* tmp_out = tmps[0];

  if constexpr (StageMode == 1) {
    const P* src_p = reinterpret_cast<const P*>(raw_input);
    const P* add_p = opt_addend != nullptr ? reinterpret_cast<const P*>(opt_addend) : nullptr;
    for (int idx = tid; idx < part; idx += stride) {
      const int t = idx / kColPart;
      const int c_local = idx - t * kColPart;
#pragma unroll 1
      for (int r = 0; r < ngpus; ++r) {
        const int gvec = t * kVecCols + r * kColPart + c_local;
        P v = src_p[gvec];
        if (add_p != nullptr) {
          const P a = add_p[gvec];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v.data[k] = downcast_s<nv_bfloat16>(upcast_s(v.data[k]) + upcast_s(a.data[k]));
          }
        }
        st_vec128_wt(self_slotA + gvec, v);
      }
    }
    __threadfence();
    __syncthreads();
  }

  if constexpr (BarrierMode == 2) {
    barrier_at_start_release<ngpus, 2>(sg, self_sg, rank);
  } else {
    barrier_at_start<ngpus>(sg, self_sg, rank);
  }

  // Stage 1: Column-sharded ReduceScatter (NORMAL CACHED 128-bit burst P2P!)
  const int my_col_base = rank * kColPart;
  for (int idx = tid; idx < part; idx += stride) {
    const int t = idx / kColPart;
    const int c_local = idx - t * kColPart;
    const int gvec = t * kVecCols + my_col_base + c_local;
    tmp_out[idx] = packed_reduce<P, ngpus, A>(ptrs, gvec);
  }

  if constexpr (BarrierMode >= 1) {
    barrier_at_start_release<ngpus, 2>(sg, self_sg, rank);
  } else {
    barrier_at_end<ngpus, false>(sg, self_sg, rank);
  }

  // Stage 2: Column-sharded AllGather + Fused mHC + ZERO-ATOMIC deterministic 5-slot psq!
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int idx_base = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x);
       idx_base < part; idx_base += stride) {
    const int idx = idx_base + static_cast<int>(threadIdx.x);
    const bool active = (idx < part);
    float sq = 0.0f;
    int t = 0;
    int c_local = 0;
    if (active) {
      t = idx / kColPart;
      c_local = idx - t * kColPart;
      const float* hp = h_post + static_cast<size_t>(t) * 4;
      const float* hc = h_comb + static_cast<size_t>(t) * 16;
      const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
      const float hc00 = hc[0], hc01 = hc[4], hc02 = hc[8],  hc03 = hc[12];
      const float hc10 = hc[1], hc11 = hc[5], hc12 = hc[9],  hc13 = hc[13];
      const float hc20 = hc[2], hc21 = hc[6], hc22 = hc[10], hc23 = hc[14];
      const float hc30 = hc[3], hc31 = hc[7], hc32 = hc[11], hc33 = hc[15];
      const float ap0 = do_norm ? h_pre[t * 4 + 0] : 0.0f;
      const float ap1 = do_norm ? h_pre[t * 4 + 1] : 0.0f;
      const float ap2 = do_norm ? h_pre[t * 4 + 2] : 0.0f;
      const float ap3 = do_norm ? h_pre[t * 4 + 3] : 0.0f;

      const P* res0_row = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * kHidden);
      const P* res1_row = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * kHidden);
      const P* res2_row = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * kHidden);
      const P* res3_row = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * kHidden);
      P* out0_row = reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 0) * kHidden);
      P* out1_row = reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 1) * kHidden);
      P* out2_row = reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 2) * kHidden);
      P* out3_row = reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 3) * kHidden);
      P* norm_row = do_norm ? reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * kHidden) : nullptr;

#pragma unroll 1
      for (int i = 0; i < ngpus; ++i) {
        const int owner = (rank + i) & 7;
        const P vraw = tmps[i][idx];
        const int c = owner * kColPart + c_local;
        const P r0 = res0_row[c];
        const P r1 = res1_row[c];
        const P r2 = res2_row[c];
        const P r3 = res3_row[c];
        P o0, o1, o2, o3, pr;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float vf = upcast_s(vraw.data[k]);
          const float f0 = upcast_s(r0.data[k]);
          const float f1 = upcast_s(r1.data[k]);
          const float f2 = upcast_s(r2.data[k]);
          const float f3 = upcast_s(r3.data[k]);
          const nv_bfloat16 b0 = downcast_s<nv_bfloat16>(
              hc00 * f0 + hc01 * f1 + hc02 * f2 + hc03 * f3 + hp0 * vf);
          const nv_bfloat16 b1 = downcast_s<nv_bfloat16>(
              hc10 * f0 + hc11 * f1 + hc12 * f2 + hc13 * f3 + hp1 * vf);
          const nv_bfloat16 b2 = downcast_s<nv_bfloat16>(
              hc20 * f0 + hc21 * f1 + hc22 * f2 + hc23 * f3 + hp2 * vf);
          const nv_bfloat16 b3 = downcast_s<nv_bfloat16>(
              hc30 * f0 + hc31 * f1 + hc32 * f2 + hc33 * f3 + hp3 * vf);
          o0.data[k] = b0;
          o1.data[k] = b1;
          o2.data[k] = b2;
          o3.data[k] = b3;
          if (do_norm) {
            const nv_bfloat16 bn = downcast_s<nv_bfloat16>(
                upcast_s(b0) * ap0 + upcast_s(b1) * ap1 +
                upcast_s(b2) * ap2 + upcast_s(b3) * ap3);
            pr.data[k] = bn;
            const float fv = upcast_s(bn);
            sq += fv * fv;
          }
        }
        out0_row[c] = o0;
        out1_row[c] = o1;
        out2_row[c] = o2;
        out3_row[c] = o3;
        if (do_norm) {
          norm_row[c] = pr;
        }
      }
    }
    if (do_norm) {
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      }
      if (active && (lane & 15) == 0) {
        psq5[t * 5 + (c_local >> 4)] = sq;
      }
    }
  }
}

// Wave 7E-1a: 4-Way Sub-Split Zero-Spill 1-Wave (60-block) 2-Stage Fused AR + mHC + 1-PSQ!
// kBase=128 -> 512 threads/block (16 warps/MP!), kBase=64 -> 256 threads/block (8 warps/MP!).
// Splits the 8 ranks across sub=0..3 so EVERY stage runs 4x wider with <=44 regs (ZERO spills)!
template <int FlushMode, int kBase>
__global__ void __launch_bounds__(kBase * 4, 1)
    w7e_ar_mhc_2stage_sub4_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        float* __restrict__ psq,
        int rank,
        int M,
        int hidden,
        int do_norm,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  const size_t slot_b_off = slot_stride_bytes >> 1;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + slot_b_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int sub = tid / kBase;          // 0..3
  const int lane = tid - sub * kBase;   // 0..kBase-1
  const int j_stride = static_cast<int>(gridDim.x) * kBase;
  const int j_base0 = static_cast<int>(blockIdx.x) * kBase;
  const int vec_cols = hidden >> 3;     // 640
  const int part = M * (vec_cols >> 3); // M * 80

  // Stage 0: 4-way parallel Zero-Copy raw_input (+ opt_addend) -> self_slotA
  const P* src_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = opt_addend != nullptr ? reinterpret_cast<const P*>(opt_addend) : nullptr;
  for (int j_base = j_base0; j_base < part; j_base += j_stride) {
    const int j = j_base + lane;
    if (j < part) {
#pragma unroll 1
      for (int ii = 0; ii < 2; ++ii) {
        const int r = sub * 2 + ii;
        const size_t idx = static_cast<size_t>(r) * part + j;
        P v = src_p[idx];
        if (add_p != nullptr) {
          const P bv = add_p[idx];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v.data[k] = downcast_s<nv_bfloat16>(upcast_s(v.data[k]) + upcast_s(bv.data[k]));
          }
        }
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(self_slotA + idx, v);
        } else {
          self_slotA[idx] = v;
        }
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 1: 4-way parallel ReduceScatter across 8 peers (2 peers/thread, bank-conflict-free smem)
  __shared__ float s_rs[4][kBase][9];
  const size_t my_off = static_cast<size_t>(rank) * part;
  const int p0 = (rank + sub * 2) & 7;
  const int p1 = (rank + sub * 2 + 1) & 7;
  const P* ptr_p0 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[p0]) + byte_off);
  const P* ptr_p1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[p1]) + byte_off);
  for (int j_base = j_base0; j_base < part; j_base += j_stride) {
    const int j = j_base + lane;
    if (j < part) {
      const size_t src_idx = my_off + j;
      const P v0 = (FlushMode >= 3) ? ld_vec128_cv(ptr_p0 + src_idx) : ptr_p0[src_idx];
      const P v1 = (FlushMode >= 3) ? ld_vec128_cv(ptr_p1 + src_idx) : ptr_p1[src_idx];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        s_rs[sub][lane][k] = upcast_s(v0.data[k]) + upcast_s(v1.data[k]);
      }
    }
    __syncthreads();
    if (sub == 0 && j < part) {
      P sv;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float tot = s_rs[0][lane][k] + s_rs[1][lane][k] +
                          s_rs[2][lane][k] + s_rs[3][lane][k];
        sv.data[k] = downcast_s<nv_bfloat16>(tot);
      }
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slotB + j, sv);
      } else {
        self_slotB[j] = sv;
      }
    }
    __syncthreads();
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 2: 4-way parallel ZERO-SPILL AllGather + mHC + Half-Warp atomicAdd(psq[t])
  for (int j_base = j_base0; j_base < part; j_base += j_stride) {
    const int j = j_base + lane;
    const bool active = (j < part);
#pragma unroll 1
    for (int ii = 0; ii < 2; ++ii) {
      const int owner = (rank + sub * 2 + ii) & 7;
      float sq = 0.0f;
      int t = 0;
      if (active) {
        const P* owner_B = reinterpret_cast<const P*>(
            reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + slot_b_off);
        const P vraw = (FlushMode >= 3) ? ld_vec128_cv(owner_B + j) : owner_B[j];
        const size_t dst_idx = static_cast<size_t>(owner) * part + j;
        t = static_cast<int>(dst_idx / vec_cols);
        const int c = static_cast<int>(dst_idx - static_cast<size_t>(t) * vec_cols);
        const float* hp = h_post + static_cast<size_t>(t) * 4;
        const float* hc = h_comb + static_cast<size_t>(t) * 16;
        const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
        const float ap0 = do_norm ? h_pre[t * 4 + 0] : 0.0f;
        const float ap1 = do_norm ? h_pre[t * 4 + 1] : 0.0f;
        const float ap2 = do_norm ? h_pre[t * 4 + 2] : 0.0f;
        const float ap3 = do_norm ? h_pre[t * 4 + 3] : 0.0f;
        const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
        const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
        const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
        const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
        P o0, o1, o2, o3, pr;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float vf = upcast_s(vraw.data[k]);
          const float f0 = upcast_s(r0.data[k]);
          const float f1 = upcast_s(r1.data[k]);
          const float f2 = upcast_s(r2.data[k]);
          const float f3 = upcast_s(r3.data[k]);
          const nv_bfloat16 b0 = downcast_s<nv_bfloat16>(
              hc[0] * f0 + hc[4] * f1 + hc[8] * f2 + hc[12] * f3 + hp0 * vf);
          const nv_bfloat16 b1 = downcast_s<nv_bfloat16>(
              hc[1] * f0 + hc[5] * f1 + hc[9] * f2 + hc[13] * f3 + hp1 * vf);
          const nv_bfloat16 b2 = downcast_s<nv_bfloat16>(
              hc[2] * f0 + hc[6] * f1 + hc[10] * f2 + hc[14] * f3 + hp2 * vf);
          const nv_bfloat16 b3 = downcast_s<nv_bfloat16>(
              hc[3] * f0 + hc[7] * f1 + hc[11] * f2 + hc[15] * f3 + hp3 * vf);
          o0.data[k] = b0;
          o1.data[k] = b1;
          o2.data[k] = b2;
          o3.data[k] = b3;
          if (do_norm) {
            const nv_bfloat16 bn = downcast_s<nv_bfloat16>(
                upcast_s(b0) * ap0 + upcast_s(b1) * ap1 +
                upcast_s(b2) * ap2 + upcast_s(b3) * ap3);
            pr.data[k] = bn;
            const float fv = upcast_s(bn);
            sq += fv * fv;
          }
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 0) * hidden)[c] = o0;
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 1) * hidden)[c] = o1;
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 2) * hidden)[c] = o2;
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 3) * hidden)[c] = o3;
        if (do_norm) {
          reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = pr;
        }
      }
      if (do_norm) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        }
        if (active && (lane & 15) == 0) {
          atomicAdd(psq + t, sq);
        }
      }
    }
  }
}

// Wave 7E-1b: 4-Way Sub-Split Zero-Spill 1-Wave (60-block) 2-Stage Fused W4A8 Combine + AR + mHC!
template <int FlushMode, int kBase>
__global__ void __launch_bounds__(kBase * 4, 1)
    w7e_w4a8_combine_ar_mhc_2stage_sub4_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,
        const int64_t* __restrict__ expert_ids,
        const int32_t* __restrict__ route_rows,
        const float* __restrict__ route_weights,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        float* __restrict__ psq,
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        int do_norm,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  const size_t slot_b_off = slot_stride_bytes >> 1;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + slot_b_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int sub = tid / kBase;          // 0..3
  const int lane = tid - sub * kBase;   // 0..kBase-1
  const int j_stride = static_cast<int>(gridDim.x) * kBase;
  const int j_base0 = static_cast<int>(blockIdx.x) * kBase;
  const int vec_cols = hidden >> 3;     // 640
  const int part = M * (vec_cols >> 3); // M * 80
  const int k_lim = topk < 16 ? topk : 16;

  // Stage 0: 4-way parallel Zero-Copy W4A8 combine (+ opt_addend) -> self_slotA
  for (int j_base = j_base0; j_base < part; j_base += j_stride) {
    const int j = j_base + lane;
    if (j < part) {
#pragma unroll 1
      for (int ii = 0; ii < 2; ++ii) {
        const int r = sub * 2 + ii;
        const size_t idx = static_cast<size_t>(r) * part + j;
        const int t = static_cast<int>(idx / vec_cols);
        const int c = static_cast<int>(idx - static_cast<size_t>(t) * vec_cols);
        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < k_lim; ++s) {
          const int route = t * topk + s;
          const int32_t rr = route_rows[route];
          if (rr >= 0) {
            const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
            const int64_t e_off =
                (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(rr)) * hidden;
            const P ev = reinterpret_cast<const P*>(expert_output + e_off)[c];
            const float w = route_weights[route];
#pragma unroll
            for (int k = 0; k < 8; ++k) sum[k] += upcast_s(ev.data[k]) * w;
          }
        }
        if (opt_addend != nullptr) {
          const P bv = reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)[c];
#pragma unroll
          for (int k = 0; k < 8; ++k) sum[k] += upcast_s(bv.data[k]);
        }
        P v;
#pragma unroll
        for (int k = 0; k < 8; ++k) v.data[k] = downcast_s<nv_bfloat16>(sum[k]);
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(self_slotA + idx, v);
        } else {
          self_slotA[idx] = v;
        }
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 1: 4-way parallel ReduceScatter across 8 peers
  __shared__ float s_rs[4][kBase][9];
  const size_t my_off = static_cast<size_t>(rank) * part;
  const int p0 = (rank + sub * 2) & 7;
  const int p1 = (rank + sub * 2 + 1) & 7;
  const P* ptr_p0 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[p0]) + byte_off);
  const P* ptr_p1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[p1]) + byte_off);
  for (int j_base = j_base0; j_base < part; j_base += j_stride) {
    const int j = j_base + lane;
    if (j < part) {
      const size_t src_idx = my_off + j;
      const P v0 = (FlushMode >= 3) ? ld_vec128_cv(ptr_p0 + src_idx) : ptr_p0[src_idx];
      const P v1 = (FlushMode >= 3) ? ld_vec128_cv(ptr_p1 + src_idx) : ptr_p1[src_idx];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        s_rs[sub][lane][k] = upcast_s(v0.data[k]) + upcast_s(v1.data[k]);
      }
    }
    __syncthreads();
    if (sub == 0 && j < part) {
      P sv;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const float tot = s_rs[0][lane][k] + s_rs[1][lane][k] +
                          s_rs[2][lane][k] + s_rs[3][lane][k];
        sv.data[k] = downcast_s<nv_bfloat16>(tot);
      }
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slotB + j, sv);
      } else {
        self_slotB[j] = sv;
      }
    }
    __syncthreads();
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 2: 4-way parallel ZERO-SPILL AllGather + mHC + Half-Warp atomicAdd(psq[t])
  for (int j_base = j_base0; j_base < part; j_base += j_stride) {
    const int j = j_base + lane;
    const bool active = (j < part);
#pragma unroll 1
    for (int ii = 0; ii < 2; ++ii) {
      const int owner = (rank + sub * 2 + ii) & 7;
      float sq = 0.0f;
      int t = 0;
      if (active) {
        const P* owner_B = reinterpret_cast<const P*>(
            reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + slot_b_off);
        const P vraw = (FlushMode >= 3) ? ld_vec128_cv(owner_B + j) : owner_B[j];
        const size_t dst_idx = static_cast<size_t>(owner) * part + j;
        t = static_cast<int>(dst_idx / vec_cols);
        const int c = static_cast<int>(dst_idx - static_cast<size_t>(t) * vec_cols);
        const float* hp = h_post + static_cast<size_t>(t) * 4;
        const float* hc = h_comb + static_cast<size_t>(t) * 16;
        const float hp0 = hp[0], hp1 = hp[1], hp2 = hp[2], hp3 = hp[3];
        const float ap0 = do_norm ? h_pre[t * 4 + 0] : 0.0f;
        const float ap1 = do_norm ? h_pre[t * 4 + 1] : 0.0f;
        const float ap2 = do_norm ? h_pre[t * 4 + 2] : 0.0f;
        const float ap3 = do_norm ? h_pre[t * 4 + 3] : 0.0f;
        const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
        const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
        const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
        const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
        P o0, o1, o2, o3, pr;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float vf = upcast_s(vraw.data[k]);
          const float f0 = upcast_s(r0.data[k]);
          const float f1 = upcast_s(r1.data[k]);
          const float f2 = upcast_s(r2.data[k]);
          const float f3 = upcast_s(r3.data[k]);
          const nv_bfloat16 b0 = downcast_s<nv_bfloat16>(
              hc[0] * f0 + hc[4] * f1 + hc[8] * f2 + hc[12] * f3 + hp0 * vf);
          const nv_bfloat16 b1 = downcast_s<nv_bfloat16>(
              hc[1] * f0 + hc[5] * f1 + hc[9] * f2 + hc[13] * f3 + hp1 * vf);
          const nv_bfloat16 b2 = downcast_s<nv_bfloat16>(
              hc[2] * f0 + hc[6] * f1 + hc[10] * f2 + hc[14] * f3 + hp2 * vf);
          const nv_bfloat16 b3 = downcast_s<nv_bfloat16>(
              hc[3] * f0 + hc[7] * f1 + hc[11] * f2 + hc[15] * f3 + hp3 * vf);
          o0.data[k] = b0;
          o1.data[k] = b1;
          o2.data[k] = b2;
          o3.data[k] = b3;
          if (do_norm) {
            const nv_bfloat16 bn = downcast_s<nv_bfloat16>(
                upcast_s(b0) * ap0 + upcast_s(b1) * ap1 +
                upcast_s(b2) * ap2 + upcast_s(b3) * ap3);
            pr.data[k] = bn;
            const float fv = upcast_s(bn);
            sq += fv * fv;
          }
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 0) * hidden)[c] = o0;
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 1) * hidden)[c] = o1;
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 2) * hidden)[c] = o2;
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + 3) * hidden)[c] = o3;
        if (do_norm) {
          reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = pr;
        }
      }
      if (do_norm) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        }
        if (active && (lane & 15) == 0) {
          atomicAdd(psq + t, sq);
        }
      }
    }
  }
}

// Wave 7D-1a: 1-Wave (60-block) Zero-Copy 2-Stage Fused AR + mHC + Half-Warp Atomic PSQ!
// Stage 0, Stage 1, and Stage 2 are 100% block-aligned on j in [0, part) so
// barrier_at_start_release guarantees strict cross-rank visibility with ZERO __syncthreads()!
// Supports hidden=5120 (vec_cols=640, part=M*80, both multiples of 16), world=8, M=1..120.
template <int FlushMode>
__global__ void __launch_bounds__(256, 1)
    w7d_ar_mhc_2stage_60blk_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        float* __restrict__ psq,
        int rank,
        int M,
        int hidden,
        int do_norm,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  const size_t slot_b_off = slot_stride_bytes >> 1;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + slot_b_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const int block_base0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x);
  const int vec_cols = hidden >> 3;  // 640
  const int part = M * (vec_cols >> 3);  // M * 80 (exact multiple of 16)

  // Stage 0: Zero-copy raw_input (+ opt_addend) -> self_slotA, block-aligned on j!
  const P* src_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = opt_addend != nullptr
      ? reinterpret_cast<const P*>(opt_addend)
      : nullptr;
  for (int j_base = block_base0; j_base < part; j_base += gstride) {
    const int j = j_base + tid;
    if (j < part) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const size_t idx = static_cast<size_t>(r) * part + j;
        P v = src_p[idx];
        if (add_p != nullptr) {
          const P bv = add_p[idx];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            v.data[k] = downcast_s<nv_bfloat16>(upcast_s(v.data[k]) + upcast_s(bv.data[k]));
          }
        }
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(self_slotA + idx, v);
        } else {
          self_slotA[idx] = v;
        }
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 1: ReduceScatter (100% coalesced, cyclic peer order, ZERO __syncthreads())!
  const P* peer_A[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int p = (rank + i) & 7;
    peer_A[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[p]) + byte_off);
  }
  const size_t my_off = static_cast<size_t>(rank) * part;
  for (int j_base = block_base0; j_base < part; j_base += gstride) {
    const int j = j_base + tid;
    if (j < part) {
      const size_t src_idx = my_off + j;
      float sum[8];
      const P v0 = (FlushMode >= 3) ? ld_vec128_cv(peer_A[0] + src_idx) : peer_A[0][src_idx];
#pragma unroll
      for (int k = 0; k < 8; ++k) sum[k] = upcast_s(v0.data[k]);
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        const P vi = (FlushMode >= 3) ? ld_vec128_cv(peer_A[i] + src_idx) : peer_A[i][src_idx];
#pragma unroll
        for (int k = 0; k < 8; ++k) sum[k] += upcast_s(vi.data[k]);
      }
      P sv;
#pragma unroll
      for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(sum[k]);
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slotB + j, sv);
      } else {
        self_slotB[j] = sv;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 2: Fused AllGather + mHC + Half-Warp Reduction -> atomicAdd(&psq[t], sq)!
  const P* peer_B[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int owner = (rank + i) & 7;
    peer_B[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + slot_b_off);
  }
  const int lane = tid & 31;
  for (int j_base = block_base0; j_base < part; j_base += gstride) {
    const int j = j_base + tid;
    const bool active = (j < part);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int owner = (rank + i) & 7;
      float sq = 0.0f;
      int t = 0;
      if (active) {
        const P vraw = (FlushMode >= 3) ? ld_vec128_cv(peer_B[i] + j) : peer_B[i][j];
        const size_t dst_idx = static_cast<size_t>(owner) * part + j;
        t = static_cast<int>(dst_idx / vec_cols);
        const int c = static_cast<int>(dst_idx - static_cast<size_t>(t) * vec_cols);
        const float* hp = h_post + static_cast<size_t>(t) * 4;
        const float* hc = h_comb + static_cast<size_t>(t) * 16;
        const float ap[4] = {
            do_norm ? h_pre[t * 4 + 0] : 0.0f,
            do_norm ? h_pre[t * 4 + 1] : 0.0f,
            do_norm ? h_pre[t * 4 + 2] : 0.0f,
            do_norm ? h_pre[t * 4 + 3] : 0.0f};
        const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
        const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
        const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
        const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
        float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          vf[k] = upcast_s(vraw.data[k]);
          f0[k] = upcast_s(r0.data[k]);
          f1[k] = upcast_s(r1.data[k]);
          f2[k] = upcast_s(r2.data[k]);
          f3[k] = upcast_s(r3.data[k]);
          acc[k] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float ps = hp[s];
          const float c0 = hc[0 * 4 + s], c1 = hc[1 * 4 + s], c2 = hc[2 * 4 + s], c3 = hc[3 * 4 + s];
          const float aps = ap[s];
          P oraw;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
                c0 * f0[k] + c1 * f1[k] + c2 * f2[k] + c3 * f3[k] + ps * vf[k]);
            oraw.data[k] = rv;
            if (do_norm) acc[k] += upcast_s(rv) * aps;
          }
          reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
        }
        if (do_norm) {
          P pr;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 b = downcast_s<nv_bfloat16>(acc[k]);
            pr.data[k] = b;
            const float fv = upcast_s(b);
            sq += fv * fv;
          }
          reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = pr;
        }
      }
      if (do_norm) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        }
        if (active && (lane & 15) == 0) {
          atomicAdd(psq + t, sq);
        }
      }
    }
  }
}

// Wave 7D-1b: 1-Wave (60-block) Zero-Copy 2-Stage Fused W4A8 Combine + AR + mHC + Half-Warp Atomic PSQ!
template <int FlushMode>
__global__ void __launch_bounds__(256, 1)
    w7d_w4a8_combine_ar_mhc_2stage_60blk_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,
        const int64_t* __restrict__ expert_ids,
        const int32_t* __restrict__ route_rows,
        const float* __restrict__ route_weights,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        float* __restrict__ psq,
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        int do_norm,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  const size_t slot_b_off = slot_stride_bytes >> 1;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + slot_b_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int gstride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const int block_base0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x);
  const int vec_cols = hidden >> 3;  // 640
  const int part = M * (vec_cols >> 3);  // M * 80 (exact multiple of 16)
  const int k_lim = topk < 16 ? topk : 16;

  // Stage 0: Zero-copy W4A8 combine (+ opt_addend) -> self_slotA, block-aligned on j!
  for (int j_base = block_base0; j_base < part; j_base += gstride) {
    const int j = j_base + tid;
    if (j < part) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const size_t idx = static_cast<size_t>(r) * part + j;
        const int t = static_cast<int>(idx / vec_cols);
        const int c = static_cast<int>(idx - static_cast<size_t>(t) * vec_cols);
        float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < k_lim; ++s) {
          const int route = t * topk + s;
          const int32_t rr = route_rows[route];
          if (rr >= 0) {
            const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
            const int64_t e_off =
                (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(rr)) * hidden;
            const P ev = reinterpret_cast<const P*>(expert_output + e_off)[c];
            const float w = route_weights[route];
#pragma unroll
            for (int k = 0; k < 8; ++k) sum[k] += upcast_s(ev.data[k]) * w;
          }
        }
        if (opt_addend != nullptr) {
          const P bv = reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)[c];
#pragma unroll
          for (int k = 0; k < 8; ++k) sum[k] += upcast_s(bv.data[k]);
        }
        P v;
#pragma unroll
        for (int k = 0; k < 8; ++k) v.data[k] = downcast_s<nv_bfloat16>(sum[k]);
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(self_slotA + idx, v);
        } else {
          self_slotA[idx] = v;
        }
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 1: ReduceScatter (100% coalesced, cyclic peer order, ZERO __syncthreads())!
  const P* peer_A[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int p = (rank + i) & 7;
    peer_A[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[p]) + byte_off);
  }
  const size_t my_off = static_cast<size_t>(rank) * part;
  for (int j_base = block_base0; j_base < part; j_base += gstride) {
    const int j = j_base + tid;
    if (j < part) {
      const size_t src_idx = my_off + j;
      float sum[8];
      const P v0 = (FlushMode >= 3) ? ld_vec128_cv(peer_A[0] + src_idx) : peer_A[0][src_idx];
#pragma unroll
      for (int k = 0; k < 8; ++k) sum[k] = upcast_s(v0.data[k]);
#pragma unroll
      for (int i = 1; i < 8; ++i) {
        const P vi = (FlushMode >= 3) ? ld_vec128_cv(peer_A[i] + src_idx) : peer_A[i][src_idx];
#pragma unroll
        for (int k = 0; k < 8; ++k) sum[k] += upcast_s(vi.data[k]);
      }
      P sv;
#pragma unroll
      for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(sum[k]);
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slotB + j, sv);
      } else {
        self_slotB[j] = sv;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  // Stage 2: Fused AllGather + mHC + Half-Warp Reduction -> atomicAdd(&psq[t], sq)!
  const P* peer_B[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int owner = (rank + i) & 7;
    peer_B[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + slot_b_off);
  }
  const int lane = tid & 31;
  for (int j_base = block_base0; j_base < part; j_base += gstride) {
    const int j = j_base + tid;
    const bool active = (j < part);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int owner = (rank + i) & 7;
      float sq = 0.0f;
      int t = 0;
      if (active) {
        const P vraw = (FlushMode >= 3) ? ld_vec128_cv(peer_B[i] + j) : peer_B[i][j];
        const size_t dst_idx = static_cast<size_t>(owner) * part + j;
        t = static_cast<int>(dst_idx / vec_cols);
        const int c = static_cast<int>(dst_idx - static_cast<size_t>(t) * vec_cols);
        const float* hp = h_post + static_cast<size_t>(t) * 4;
        const float* hc = h_comb + static_cast<size_t>(t) * 16;
        const float ap[4] = {
            do_norm ? h_pre[t * 4 + 0] : 0.0f,
            do_norm ? h_pre[t * 4 + 1] : 0.0f,
            do_norm ? h_pre[t * 4 + 2] : 0.0f,
            do_norm ? h_pre[t * 4 + 3] : 0.0f};
        const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
        const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
        const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
        const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
        float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          vf[k] = upcast_s(vraw.data[k]);
          f0[k] = upcast_s(r0.data[k]);
          f1[k] = upcast_s(r1.data[k]);
          f2[k] = upcast_s(r2.data[k]);
          f3[k] = upcast_s(r3.data[k]);
          acc[k] = 0.0f;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float ps = hp[s];
          const float c0 = hc[0 * 4 + s], c1 = hc[1 * 4 + s], c2 = hc[2 * 4 + s], c3 = hc[3 * 4 + s];
          const float aps = ap[s];
          P oraw;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
                c0 * f0[k] + c1 * f1[k] + c2 * f2[k] + c3 * f3[k] + ps * vf[k]);
            oraw.data[k] = rv;
            if (do_norm) acc[k] += upcast_s(rv) * aps;
          }
          reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
        }
        if (do_norm) {
          P pr;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 b = downcast_s<nv_bfloat16>(acc[k]);
            pr.data[k] = b;
            const float fv = upcast_s(b);
            sq += fv * fv;
          }
          reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = pr;
        }
      }
      if (do_norm) {
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        }
        if (active && (lane & 15) == 0) {
          atomicAdd(psq + t, sq);
        }
      }
    }
  }
}

// Wave 7D-1c: Lightweight self-cleaning 1-PSQ RMSNorm finish kernel (<<<M, 128>>>)!
__global__ void __launch_bounds__(128, 2)
    w7d_rmsnorm_finish_1psq_kernel(
        nv_bfloat16* __restrict__ norm_out,
        float* __restrict__ psq,
        const nv_bfloat16* __restrict__ norm_w,
        int hidden,
        float eps) {
  using P = typename packed_t<nv_bfloat16>::P;
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float s_inv;
  if (tid == 0) {
    const float total_sq = psq[t];
    psq[t] = 0.0f;
    s_inv = rsqrtf(total_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  const int vec_cols = hidden >> 3;
  P* row_out = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden);
  const P* w_ptr = reinterpret_cast<const P*>(norm_w);
  for (int c = tid; c < vec_cols; c += 128) {
    const P pr = row_out[c];
    const P wv = w_ptr[c];
    P ov;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ov.data[k] = downcast_s<nv_bfloat16>(upcast_s(pr.data[k]) * inv * upcast_s(wv.data[k]));
    }
    row_out[c] = ov;
  }
}

// Wave 7A-2a: Deadlock-free 1-Block-Per-Row (<<<M, 128>>>) 2-Stage Coalesced Single-Kernel AR+mHC+RMSNorm!
// Supports M=1..120, hidden=5120, world=8, 4x less MTLink traffic, ZERO cross-block atomics, do_norm=0/1!
template <int FlushMode>
__global__ void __launch_bounds__(128, 2)
    w7a_ar_mhc_2stage_1bpr_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        int rank,
        int M,
        int hidden,
        int do_norm,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  const size_t slot_b_off = slot_stride_bytes >> 1;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + slot_b_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.x);
  const int vec_cols = hidden >> 3;  // 640
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  if (t < M) {
    const P* src_row = reinterpret_cast<const P*>(raw_input + static_cast<size_t>(t) * hidden);
    const P* add_row = opt_addend != nullptr
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
#pragma unroll
    for (int chunk = 0; chunk < 5; ++chunk) {
      const int c = chunk * 128 + tid;
      P v = src_row[c];
      if (add_row != nullptr) {
        const P bv = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v.data[i] = downcast_s<nv_bfloat16>(upcast_s(v.data[i]) + upcast_s(bv.data[i]));
        }
      }
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slotA + row_vec_base + c, v);
      } else {
        self_slotA[row_vec_base + c] = v;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  __shared__ P s_rs[8][16];
  if (t < M) {
    const int peer = (rank + (tid >> 4)) & 7;
    const int j = tid & 15;
    const P* peer_A = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[peer]) + byte_off);
#pragma unroll
    for (int chunk = 0; chunk < 5; ++chunk) {
      const size_t src_idx = row_vec_base + static_cast<size_t>(chunk * 128) +
                             static_cast<size_t>(rank) * 16 + j;
      s_rs[peer][j] = (FlushMode >= 3) ? ld_vec128_cv(peer_A + src_idx) : peer_A[src_idx];
      __syncthreads();
      if (tid < 16) {
        float sum[8];
        const P v0 = s_rs[0][tid];
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] = upcast_s(v0.data[i]);
#pragma unroll
        for (int p = 1; p < 8; ++p) {
          const P vp = s_rs[p][tid];
#pragma unroll
          for (int i = 0; i < 8; ++i) sum[i] += upcast_s(vp.data[i]);
        }
        P sv;
#pragma unroll
        for (int i = 0; i < 8; ++i) sv.data[i] = downcast_s<nv_bfloat16>(sum[i]);
        const size_t dst_b = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + tid;
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(self_slotB + dst_b, sv);
        } else {
          self_slotB[dst_b] = sv;
        }
      }
      __syncthreads();
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  if (t >= M) return;

  const int owner = (rank + (tid >> 4)) & 7;
  const int j = tid & 15;
  const P* owner_B = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + slot_b_off);
  const float* hp = h_post + static_cast<size_t>(t) * 4;
  const float* hc = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f};
  P pre_reg[5];
  float sq = 0.0f;

#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + owner * 16 + j;
    const size_t b_idx = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + j;
    const P vraw = (FlushMode >= 3) ? ld_vec128_cv(owner_B + b_idx) : owner_B[b_idx];
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(vraw.data[i]);
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = hp[s];
      const float c0 = hc[0 * 4 + s], c1 = hc[1 * 4 + s], c2 = hc[2 * 4 + s], c3 = hc[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P pr;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 b = downcast_s<nv_bfloat16>(acc[i]);
        pr.data[i] = b;
        const float fv = upcast_s(b);
        sq += fv * fv;
      }
      pre_reg[chunk] = pr;
    }
  }
  if (!do_norm) return;

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float total_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(total_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + owner * 16 + j;
    const P wv = reinterpret_cast<const P*>(norm_w)[c];
    const P pr = pre_reg[chunk];
    P ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.data[i] = downcast_s<nv_bfloat16>(upcast_s(pr.data[i]) * inv * upcast_s(wv.data[i]));
    }
    reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
  }
}

// Wave 7A-2b: Deadlock-free 1-Block-Per-Row (<<<M, 128>>>) 2-Stage Coalesced Single-Kernel W4A8 Combine + AR + mHC + RMSNorm!
template <int FlushMode>
__global__ void __launch_bounds__(128, 2)
    w7a_w4a8_combine_ar_mhc_2stage_1bpr_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,
        const int64_t* __restrict__ expert_ids,
        const int32_t* __restrict__ route_rows,
        const float* __restrict__ route_weights,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        int do_norm,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  const size_t slot_b_off = slot_stride_bytes >> 1;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + slot_b_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.x);
  const int vec_cols = hidden >> 3;  // 640
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  if (t < M) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    const P* add_row = opt_addend != nullptr
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
#pragma unroll
    for (int chunk = 0; chunk < 5; ++chunk) {
      const int c = chunk * 128 + tid;
      float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int k = 0; k < n_loc; ++k) {
        const P ev = reinterpret_cast<const P*>(expert_output + e_off[k])[c];
        const float w = e_wt[k];
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += upcast_s(ev.data[i]) * w;
      }
      if (add_row != nullptr) {
        const P bv = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += upcast_s(bv.data[i]);
      }
      P v;
#pragma unroll
      for (int i = 0; i < 8; ++i) v.data[i] = downcast_s<nv_bfloat16>(sum[i]);
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slotA + row_vec_base + c, v);
      } else {
        self_slotA[row_vec_base + c] = v;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  __shared__ P s_rs[8][16];
  if (t < M) {
    const int peer = (rank + (tid >> 4)) & 7;
    const int j = tid & 15;
    const P* peer_A = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[peer]) + byte_off);
#pragma unroll
    for (int chunk = 0; chunk < 5; ++chunk) {
      const size_t src_idx = row_vec_base + static_cast<size_t>(chunk * 128) +
                             static_cast<size_t>(rank) * 16 + j;
      s_rs[peer][j] = (FlushMode >= 3) ? ld_vec128_cv(peer_A + src_idx) : peer_A[src_idx];
      __syncthreads();
      if (tid < 16) {
        float sum[8];
        const P v0 = s_rs[0][tid];
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] = upcast_s(v0.data[i]);
#pragma unroll
        for (int p = 1; p < 8; ++p) {
          const P vp = s_rs[p][tid];
#pragma unroll
          for (int i = 0; i < 8; ++i) sum[i] += upcast_s(vp.data[i]);
        }
        P sv;
#pragma unroll
        for (int i = 0; i < 8; ++i) sv.data[i] = downcast_s<nv_bfloat16>(sum[i]);
        const size_t dst_b = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + tid;
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(self_slotB + dst_b, sv);
        } else {
          self_slotB[dst_b] = sv;
        }
      }
      __syncthreads();
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  if (t >= M) return;

  const int owner = (rank + (tid >> 4)) & 7;
  const int j = tid & 15;
  const P* owner_B = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(dp.ptrs[owner]) + byte_off + slot_b_off);
  const float* hp = h_post + static_cast<size_t>(t) * 4;
  const float* hc = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f};
  P pre_reg[5];
  float sq = 0.0f;

#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + owner * 16 + j;
    const size_t b_idx = static_cast<size_t>(t) * 80 + static_cast<size_t>(chunk) * 16 + j;
    const P vraw = (FlushMode >= 3) ? ld_vec128_cv(owner_B + b_idx) : owner_B[b_idx];
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(vraw.data[i]);
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = hp[s];
      const float c0 = hc[0 * 4 + s], c1 = hc[1 * 4 + s], c2 = hc[2 * 4 + s], c3 = hc[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P pr;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 b = downcast_s<nv_bfloat16>(acc[i]);
        pr.data[i] = b;
        const float fv = upcast_s(b);
        sq += fv * fv;
      }
      pre_reg[chunk] = pr;
    }
  }
  if (!do_norm) return;

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float total_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(total_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + owner * 16 + j;
    const P wv = reinterpret_cast<const P*>(norm_w)[c];
    const P pr = pre_reg[chunk];
    P ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.data[i] = downcast_s<nv_bfloat16>(upcast_s(pr.data[i]) * inv * upcast_s(wv.data[i]));
    }
    reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
  }
}

// Wave 7A-2c: Deadlock-free 1-Block-Per-Row (<<<M, 128>>>) 1-Stage Single-Kernel AR+mHC+RMSNorm!
// Works at 8MB IPC buffer for ALL M<=96 (960KB <= 1MB), 1 barrier, ZERO atomics!
template <int FlushMode>
__global__ void __launch_bounds__(128, 2)
    w7a_ar_mhc_1stage_1bpr_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        int rank,
        int M,
        int hidden,
        int do_norm,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slot = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.x);
  const int vec_cols = hidden >> 3;  // 640
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  if (t < M) {
    const P* src_row = reinterpret_cast<const P*>(raw_input + static_cast<size_t>(t) * hidden);
    const P* add_row = opt_addend != nullptr
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
#pragma unroll
    for (int chunk = 0; chunk < 5; ++chunk) {
      const int c = chunk * 128 + tid;
      P v = src_row[c];
      if (add_row != nullptr) {
        const P bv = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          v.data[i] = downcast_s<nv_bfloat16>(upcast_s(v.data[i]) + upcast_s(bv.data[i]));
        }
      }
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slot + row_vec_base + c, v);
      } else {
        self_slot[row_vec_base + c] = v;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  if (t >= M) return;

  const float* hp = h_post + static_cast<size_t>(t) * 4;
  const float* hc = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f};
  P pre_reg[5];
  float sq = 0.0f;

#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    float vf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < ngpus; ++peer) {
      const P* peer_ptr = reinterpret_cast<const P*>(
          reinterpret_cast<const char*>(dp.ptrs[peer]) + byte_off);
      const P pv = (FlushMode >= 3) ? ld_vec128_cv(peer_ptr + row_vec_base + c)
                                    : peer_ptr[row_vec_base + c];
#pragma unroll
      for (int i = 0; i < 8; ++i) vf[i] += upcast_s(pv.data[i]);
    }
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(downcast_s<nv_bfloat16>(vf[i]));
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = hp[s];
      const float c0 = hc[0 * 4 + s], c1 = hc[1 * 4 + s], c2 = hc[2 * 4 + s], c3 = hc[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P pr;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 b = downcast_s<nv_bfloat16>(acc[i]);
        pr.data[i] = b;
        const float fv = upcast_s(b);
        sq += fv * fv;
      }
      pre_reg[chunk] = pr;
    }
  }
  if (!do_norm) return;

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float total_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(total_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const P wv = reinterpret_cast<const P*>(norm_w)[c];
    const P pr = pre_reg[chunk];
    P ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.data[i] = downcast_s<nv_bfloat16>(upcast_s(pr.data[i]) * inv * upcast_s(wv.data[i]));
    }
    reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
  }
}

// Wave 7A-2d: Deadlock-free 1-Block-Per-Row (<<<M, 128>>>) 1-Stage Single-Kernel W4A8 Combine + AR + mHC + RMSNorm!
template <int FlushMode>
__global__ void __launch_bounds__(128, 2)
    w7a_w4a8_combine_ar_mhc_1stage_1bpr_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,
        const int64_t* __restrict__ expert_ids,
        const int32_t* __restrict__ route_rows,
        const float* __restrict__ route_weights,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        int do_norm,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int ngpus = 8;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slot = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

  const int tid = static_cast<int>(threadIdx.x);
  const int t = static_cast<int>(blockIdx.x);
  const int vec_cols = hidden >> 3;  // 640
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  if (t < M) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    const P* add_row = opt_addend != nullptr
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
#pragma unroll
    for (int chunk = 0; chunk < 5; ++chunk) {
      const int c = chunk * 128 + tid;
      float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int k = 0; k < n_loc; ++k) {
        const P ev = reinterpret_cast<const P*>(expert_output + e_off[k])[c];
        const float w = e_wt[k];
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += upcast_s(ev.data[i]) * w;
      }
      if (add_row != nullptr) {
        const P bv = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[i] += upcast_s(bv.data[i]);
      }
      P v;
#pragma unroll
      for (int i = 0; i < 8; ++i) v.data[i] = downcast_s<nv_bfloat16>(sum[i]);
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(self_slot + row_vec_base + c, v);
      } else {
        self_slot[row_vec_base + c] = v;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  if (t >= M) return;

  const float* hp = h_post + static_cast<size_t>(t) * 4;
  const float* hc = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f};
  P pre_reg[5];
  float sq = 0.0f;

#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    float vf[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < ngpus; ++peer) {
      const P* peer_ptr = reinterpret_cast<const P*>(
          reinterpret_cast<const char*>(dp.ptrs[peer]) + byte_off);
      const P pv = (FlushMode >= 3) ? ld_vec128_cv(peer_ptr + row_vec_base + c)
                                    : peer_ptr[row_vec_base + c];
#pragma unroll
      for (int i = 0; i < 8; ++i) vf[i] += upcast_s(pv.data[i]);
    }
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(downcast_s<nv_bfloat16>(vf[i]));
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = hp[s];
      const float c0 = hc[0 * 4 + s], c1 = hc[1 * 4 + s], c2 = hc[2 * 4 + s], c3 = hc[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P pr;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 b = downcast_s<nv_bfloat16>(acc[i]);
        pr.data[i] = b;
        const float fv = upcast_s(b);
        sq += fv * fv;
      }
      pre_reg[chunk] = pr;
    }
  }
  if (!do_norm) return;

  const int lane = tid & 31;
  const int warp = tid >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  __shared__ float s_w[4];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (tid == 0) {
    const float total_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    s_inv = rsqrtf(total_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int chunk = 0; chunk < 5; ++chunk) {
    const int c = chunk * 128 + tid;
    const P wv = reinterpret_cast<const P*>(norm_w)[c];
    const P pr = pre_reg[chunk];
    P ov;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      ov.data[i] = downcast_s<nv_bfloat16>(upcast_s(pr.data[i]) * inv * upcast_s(wv.data[i]));
    }
    reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
  }
}

// W6H-2b: Single-Kernel 1-Wave (<=60 blocks) 1-Barrier W4A8 Combine + SharedAdd + AR + mHC + In-Register RMSNorm!
template <int ngpus, int FlushMode, int BlockThreads, int MaxIter, int SelfRegMode = 0, bool LeaderBar = false>
__global__ void __launch_bounds__(BlockThreads, 1)
    cross_device_w4a8_combine_ar_mhc_split_single_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,
        const int64_t* __restrict__ expert_ids,
        const int32_t* __restrict__ route_rows,
        const float* __restrict__ route_weights,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        uint32_t* __restrict__ mhc_scratch_u32,
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        int chunks_per_row,
        int chunk_mode,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);

  const int vec_cols = hidden >> 3;
  const int cols_per_chunk = vec_cols / chunks_per_row;
  const int t = static_cast<int>(blockIdx.x) / chunks_per_row;
  const int chunk = static_cast<int>(blockIdx.x) - t * chunks_per_row;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;
  P self_val[MaxIter];

  if (t < M) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    P* dst_row = self_buf + row_vec_base;
    const P* add_row = (opt_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
#pragma unroll
    for (int it = 0; it < MaxIter; ++it) {
      const int c = c_start + it * BlockThreads + static_cast<int>(threadIdx.x);
      if (c < c_end) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < n_loc; ++s) {
          const P ev = reinterpret_cast<const P*>(expert_output + e_off[s])[c];
          const float w = e_wt[s];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            acc[i] += upcast_s(ev.data[i]) * w;
          }
        }
        P out_v;
        if (add_row != nullptr) {
          const P bv = add_row[c];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            out_v.data[i] = downcast_s<nv_bfloat16>(
                upcast_s(downcast_s<nv_bfloat16>(acc[i])) + upcast_s(bv.data[i]));
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            out_v.data[i] = downcast_s<nv_bfloat16>(acc[i]);
          }
        }
        if constexpr (SelfRegMode > 0) self_val[it] = out_v;
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, out_v);
        } else {
          dst_row[c] = out_v;
        }
      }
    }
  }

  if constexpr (LeaderBar) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }
  if (t >= M) return;

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }
  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const float ap[4] = {h_pre[t * 4 + 0], h_pre[t * 4 + 1], h_pre[t * 4 + 2], h_pre[t * 4 + 3]};

  float pre_f[MaxIter][8];
  float sq = 0.0f;
#pragma unroll
  for (int it = 0; it < MaxIter; ++it) {
    const int c = c_start + it * BlockThreads + static_cast<int>(threadIdx.x);
    if (c < c_end) {
      P vraw;
      // W6S4_SELF_REG_REDUCE
      if constexpr (SelfRegMode == 1 && FlushMode >= 3) {
        vraw = packed_reduce_cv_self_reg<P, ngpus, A>(
            peer_ptrs, static_cast<int>(row_vec_base + c), rank, self_val[it]);
      } else if constexpr (SelfRegMode == 2 && FlushMode >= 3) {
        vraw = packed_reduce_cv_cyclic_self<P, ngpus, A>(
            peer_ptrs, static_cast<int>(row_vec_base + c), rank, self_val[it]);
      } else if constexpr (FlushMode >= 3) {
        vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      } else {
        vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      }
      const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
      const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
      const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
      const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
      float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vf[i] = upcast_s(vraw.data[i]);
        f0[i] = upcast_s(r0.data[i]);
        f1[i] = upcast_s(r1.data[i]);
        f2[i] = upcast_s(r2.data[i]);
        f3[i] = upcast_s(r3.data[i]);
        acc[i] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float ps = p[s];
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
        const float aps = ap[s];
        P oraw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
          oraw.data[i] = rv;
          acc[i] += upcast_s(rv) * aps;
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(acc[i]);
        const float v = upcast_s(pv);
        pre_f[it][i] = v;
        sq += v * v;
      }
    }
  }

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
  }
  constexpr int kWarps = BlockThreads / 32;
  __shared__ float s_w[kWarps];
  __shared__ float s_inv;
  if (lane == 0) s_w[warp] = sq;
  __syncthreads();
  if (threadIdx.x == 0) {
    float blk_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) blk_sq += s_w[w];
    const int sslot = static_cast<int>(slot_id & 3u);
    const int row_base = sslot * 512 + t * chunks_per_row;
    uint32_t* psq_u32 = mhc_scratch_u32;
    uint32_t* done_u32 = mhc_scratch_u32 + 2048 + (chunk_mode * 4 + sslot) * 32 + t;
    st_flag_volatile(&psq_u32[row_base + chunk], __float_as_uint(blk_sq));
    __threadfence();
    const uint32_t my_ticket = atomicAdd(done_u32, 1u) + 1u;
    const uint32_t uchunks = static_cast<uint32_t>(chunks_per_row);
    const uint32_t target = ((my_ticket - 1u) / uchunks + 1u) * uchunks;
    while (ld_flag_volatile(done_u32) < target) {}
    __threadfence();
    float sum_sq = 0.0f;
    for (int k = 0; k < chunks_per_row; ++k) {
      sum_sq += __uint_as_float(ld_flag_volatile(&psq_u32[row_base + k]));
    }
    s_inv = rsqrtf(sum_sq * (1.0f / static_cast<float>(hidden)) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
#pragma unroll
  for (int it = 0; it < MaxIter; ++it) {
    const int c = c_start + it * BlockThreads + static_cast<int>(threadIdx.x);
    if (c < c_end) {
      const P wv = reinterpret_cast<const P*>(norm_w)[c];
      P ov;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov.data[i] = downcast_s<nv_bfloat16>(pre_f[it][i] * inv * upcast_s(wv.data[i]));
      }
      reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden)[c] = ov;
    }
  }
}

// Wave 6G-1a: 2-Stage (ReduceScatter + AllGather) Fused AR + mHC Post-Combine + Pre-Mix
// Cuts MTLink peer reads by 4.0x at M=16..32 (1.72MB -> 430KB at M=24)!
// Uses 4 chunks/row (M*4 blocks, 64 threads/block), slotA=[0..512KB), slotB=[512KB..1MB).
template <int ngpus, int FlushMode = 2, bool LeaderBarrier = false>
__global__ void __launch_bounds__(64)
    cross_device_ar_mhc_post_2stage_split_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ raw_input,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ pre_bf16_out,
        float* __restrict__ partial_sq_out,
        int rank,
        int M,
        int hidden,
        int do_norm_flag,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  static_assert(ngpus == 8, "2-stage fused AR+mHC currently requires ngpus == 8");
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  constexpr int kChunks = 4;
  constexpr size_t kSlotBOff = 524288;  // 512 KB inside 1 MB slot_stride_bytes
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + kSlotBOff);

  const int vec_cols = hidden >> 3;          // 640 for hidden=5120
  const int shard_cols = vec_cols >> 3;      // 80 per rank
  const int cols_per_chunk = vec_cols >> 2;  // 160 per chunk (2 rank shards)
  const int rs_cols = shard_cols >> 2;       // 20 per chunk in ReduceScatter
  const int t = static_cast<int>(blockIdx.x) >> 2;
  const int chunk = static_cast<int>(blockIdx.x) & 3;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  // Phase 1: Write local [c_start, c_end) into self_slotA
  if (t < M) {
    const P* src_row = reinterpret_cast<const P*>(
        raw_input + static_cast<size_t>(t) * hidden);
    P* dst_row = self_slotA + row_vec_base;
    if (opt_addend != nullptr) {
      const P* add_row = reinterpret_cast<const P*>(
          opt_addend + static_cast<size_t>(t) * hidden);
      for (int c = c_start + threadIdx.x; c < c_end; c += 64) {
        P a = src_row[c];
        const P b = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          a.data[i] = downcast_s<nv_bfloat16>(upcast_s(a.data[i]) + upcast_s(b.data[i]));
        }
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, a);
        } else {
          dst_row[c] = a;
        }
      }
    } else {
      for (int c = c_start + threadIdx.x; c < c_end; c += 64) {
        if constexpr (FlushMode >= 3) {
          st_vec128_wt(dst_row + c, src_row[c]);
        } else {
          dst_row[c] = src_row[c];
        }
      }
    }
  }

  // Barrier 1: all ranks finished writing slotA
  if constexpr (LeaderBarrier) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }

  // Phase 2: ReduceScatter ONLY rank's own 1/8 slice INSIDE [c_start, c_end) -> self_slotB
  // 100% same-blockIdx.x ownership: ZERO cross-block dependency across Barrier 1 & Barrier 2!
  if (t < M) {
    const P* peer_slotA[ngpus];
#pragma unroll
    for (int i = 0; i < ngpus; ++i) {
      peer_slotA[i] = reinterpret_cast<const P*>(
          reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
    }
    const size_t src_shard_base =
        row_vec_base + static_cast<size_t>(c_start) + static_cast<size_t>(rank) * rs_cols;
    P* dst_shard =
        self_slotB + static_cast<size_t>(t) * shard_cols + static_cast<size_t>(chunk) * rs_cols;
    for (int j = threadIdx.x; j < rs_cols; j += 64) {
      P vsum;
      if constexpr (FlushMode >= 3) {
        vsum = packed_reduce_cv<P, ngpus, A>(peer_slotA, static_cast<int>(src_shard_base + j));
        st_vec128_wt(dst_shard + j, vsum);
      } else {
        vsum = packed_reduce<P, ngpus, A>(peer_slotA, static_cast<int>(src_shard_base + j));
        dst_shard[j] = vsum;
      }
    }
  }

  // Barrier 2: all ranks' same blockIdx.x finished writing reduced slices to slotB
  if constexpr (LeaderBarrier) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }
  if (t >= M) return;

  // Phase 3: AllGather (1 peer load per vec128, 100% same-blockIdx.x!) + mHC post + pre + sq
  const size_t chunk_b_off =
      static_cast<size_t>(t) * shard_cols + static_cast<size_t>(chunk) * rs_cols;
  const P* peer_slotB[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_slotB[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off + kSlotBOff) + chunk_b_off;
  }

  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const bool do_norm = (do_norm_flag != 0);
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f,
  };

  float sq = 0.0f;
  for (int c = c_start + threadIdx.x; c < c_end; c += 64) {
    const int local_c = c - c_start;
    const int owner = local_c / rs_cols;
    const int j = local_c - owner * rs_cols;
    const P* src_b = peer_slotB[owner] + j;
    P vraw;
    if constexpr (FlushMode >= 3) {
      vraw = ld_vec128_cv(src_b);
    } else {
      vraw = *src_b;
    }
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(vraw.data[i]);
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P praw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(acc[i]);
        praw.data[i] = pv;
        const float v = upcast_s(pv);
        sq += v * v;
      }
      reinterpret_cast<P*>(pre_bf16_out + static_cast<size_t>(t) * hidden)[c] = praw;
    }
  }
  if (do_norm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
    __shared__ float s_w[2];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) partial_sq_out[t * kChunks + chunk] = s_w[0] + s_w[1];
  }
}

// Wave 6G-1b: 2-Stage Fused W4A8 Combine + Shared Add + EP AR + mHC Post + Pre-Mix
template <int ngpus, int FlushMode = 2, bool LeaderBarrier = false>
__global__ void __launch_bounds__(64)
    cross_device_w4a8_combine_ar_mhc_2stage_split_kernel(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,
        const int64_t* __restrict__ expert_ids,
        const int32_t* __restrict__ route_rows,
        const float* __restrict__ route_weights,
        const nv_bfloat16* __restrict__ opt_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ pre_bf16_out,
        float* __restrict__ partial_sq_out,
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        int do_norm_flag,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  static_assert(ngpus == 8, "2-stage fused W4A8 AR+mHC currently requires ngpus == 8");
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  constexpr int kChunks = 4;
  constexpr size_t kSlotBOff = 524288;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_slotA = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  P* self_slotB = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off + kSlotBOff);

  const int vec_cols = hidden >> 3;
  const int shard_cols = vec_cols >> 3;
  const int cols_per_chunk = vec_cols >> 2;
  const int rs_cols = shard_cols >> 2;
  const int t = static_cast<int>(blockIdx.x) >> 2;
  const int chunk = static_cast<int>(blockIdx.x) & 3;
  const int c_start = chunk * cols_per_chunk;
  const int c_end = c_start + cols_per_chunk;
  const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;

  // Phase 1: W4A8 local weighted combine + shared add -> self_slotA
  if (t < M) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    P* dst_row = self_slotA + row_vec_base;
    const P* add_row = (opt_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
    for (int c = c_start + threadIdx.x; c < c_end; c += 64) {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < n_loc; ++s) {
        const P ev = reinterpret_cast<const P*>(expert_output + e_off[s])[c];
        const float w = e_wt[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += upcast_s(ev.data[i]) * w;
        }
      }
      P out_v;
      if (add_row != nullptr) {
        const P bv = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_v.data[i] = downcast_s<nv_bfloat16>(
              upcast_s(downcast_s<nv_bfloat16>(acc[i])) + upcast_s(bv.data[i]));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_v.data[i] = downcast_s<nv_bfloat16>(acc[i]);
        }
      }
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(dst_row + c, out_v);
      } else {
        dst_row[c] = out_v;
      }
    }
  }

  // Barrier 1
  if constexpr (LeaderBarrier) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }

  // Phase 2: ReduceScatter ONLY rank's own 1/8 slice INSIDE [c_start, c_end) -> self_slotB
  // 100% same-blockIdx.x ownership: ZERO cross-block dependency across Barrier 1 & Barrier 2!
  if (t < M) {
    const P* peer_slotA[ngpus];
#pragma unroll
    for (int i = 0; i < ngpus; ++i) {
      peer_slotA[i] = reinterpret_cast<const P*>(
          reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
    }
    const size_t src_shard_base =
        row_vec_base + static_cast<size_t>(c_start) + static_cast<size_t>(rank) * rs_cols;
    P* dst_shard =
        self_slotB + static_cast<size_t>(t) * shard_cols + static_cast<size_t>(chunk) * rs_cols;
    for (int j = threadIdx.x; j < rs_cols; j += 64) {
      P vsum;
      if constexpr (FlushMode >= 3) {
        vsum = packed_reduce_cv<P, ngpus, A>(peer_slotA, static_cast<int>(src_shard_base + j));
        st_vec128_wt(dst_shard + j, vsum);
      } else {
        vsum = packed_reduce<P, ngpus, A>(peer_slotA, static_cast<int>(src_shard_base + j));
        dst_shard[j] = vsum;
      }
    }
  }

  // Barrier 2
  if constexpr (LeaderBarrier) {
    barrier_at_start_leader_release<ngpus, FlushMode>(sg, self_sg, rank);
  } else {
    barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);
  }
  if (t >= M) return;

  // Phase 3: AllGather (1 peer load per vec128, 100% same-blockIdx.x!) + mHC post + pre + sq
  const size_t chunk_b_off =
      static_cast<size_t>(t) * shard_cols + static_cast<size_t>(chunk) * rs_cols;
  const P* peer_slotB[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_slotB[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off + kSlotBOff) + chunk_b_off;
  }

  const float* p = h_post + static_cast<size_t>(t) * 4;
  const float* cm = h_comb + static_cast<size_t>(t) * 16;
  const bool do_norm = (do_norm_flag != 0);
  const float ap[4] = {
      do_norm ? h_pre[t * 4 + 0] : 0.0f,
      do_norm ? h_pre[t * 4 + 1] : 0.0f,
      do_norm ? h_pre[t * 4 + 2] : 0.0f,
      do_norm ? h_pre[t * 4 + 3] : 0.0f,
  };

  float sq = 0.0f;
  for (int c = c_start + threadIdx.x; c < c_end; c += 64) {
    const int local_c = c - c_start;
    const int owner = local_c / rs_cols;
    const int j = local_c - owner * rs_cols;
    const P* src_b = peer_slotB[owner] + j;
    P vraw;
    if constexpr (FlushMode >= 3) {
      vraw = ld_vec128_cv(src_b);
    } else {
      vraw = *src_b;
    }
    const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
    const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
    const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
    const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
    float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      vf[i] = upcast_s(vraw.data[i]);
      f0[i] = upcast_s(r0.data[i]);
      f1[i] = upcast_s(r1.data[i]);
      f2[i] = upcast_s(r2.data[i]);
      f3[i] = upcast_s(r3.data[i]);
      acc[i] = 0.0f;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ps = p[s];
      const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
      const float aps = ap[s];
      P oraw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
        oraw.data[i] = rv;
        if (do_norm) acc[i] += upcast_s(rv) * aps;
      }
      reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
    }
    if (do_norm) {
      P praw;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(acc[i]);
        praw.data[i] = pv;
        const float v = upcast_s(pv);
        sq += v * v;
      }
      reinterpret_cast<P*>(pre_bf16_out + static_cast<size_t>(t) * hidden)[c] = praw;
    }
  }
  if (do_norm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
    __shared__ float s_w[2];
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (threadIdx.x == 0) partial_sq_out[t * kChunks + chunk] = s_w[0] + s_w[1];
  }
}

// Wave 5H-3: Fused Vectorized w4a8_combine + shared_add + 1-barrier AR + mHC Post-Combine + Pre-Mix + RMSNorm
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(256, 1)
    cross_device_w4a8_combine_ar_mhc_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,  // [E_local, cap, H]
        const int64_t* __restrict__ expert_ids,         // [M, topk]
        const int32_t* __restrict__ route_rows,         // [M, topk]
        const float* __restrict__ route_weights,        // [M, topk]
        const nv_bfloat16* __restrict__ opt_addend,     // [M, H] (shared_out)
        const nv_bfloat16* __restrict__ residual,       // [M, 4, H]
        const float* __restrict__ h_post,               // [M, 4]
        const float* __restrict__ h_comb,               // [M, 4, 4]
        const float* __restrict__ h_pre,                // [M, 4] or nullptr
        const nv_bfloat16* __restrict__ norm_w,         // [H] or nullptr
        nv_bfloat16* __restrict__ res1_out,             // [M, 4, H]
        nv_bfloat16* __restrict__ norm_out,             // [M, H] or nullptr
        int rank,
        int M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  const int vec_cols = hidden >> 3;

  // Phase 1: Vectorized w4a8_combine + shared_out add straight into IPC self_buf!
  for (int t = blockIdx.x; t < M; t += gridDim.x) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    P* dst_row = self_buf + static_cast<size_t>(t) * vec_cols;
    const P* add_row = (opt_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
    for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < n_loc; ++s) {
        const P ev = reinterpret_cast<const P*>(expert_output + e_off[s])[c];
        const float w = e_wt[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[i] += upcast_s(ev.data[i]) * w;
        }
      }
      P out_v;
      if (add_row != nullptr) {
        const P sh = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(acc[i]);
          out_v.data[i] = downcast_s<nv_bfloat16>(upcast_s(rv) + upcast_s(sh.data[i]));
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          out_v.data[i] = downcast_s<nv_bfloat16>(acc[i]);
        }
      }
      if constexpr (FlushMode >= 3) {
        st_vec128_wt(dst_row + c, out_v);
      } else {
        dst_row[c] = out_v;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;
  const bool do_norm = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;

  for (int t = blockIdx.x; t < M; t += gridDim.x) {
    const float* p = h_post + static_cast<size_t>(t) * 4;
    const float* cm = h_comb + static_cast<size_t>(t) * 16;
    const float ap[4] = {
        do_norm ? h_pre[t * 4 + 0] : 0.0f,
        do_norm ? h_pre[t * 4 + 1] : 0.0f,
        do_norm ? h_pre[t * 4 + 2] : 0.0f,
        do_norm ? h_pre[t * 4 + 3] : 0.0f,
    };
    const size_t row_vec_base = static_cast<size_t>(t) * vec_cols;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
      P vraw;
      if constexpr (FlushMode >= 3) {
        vraw = packed_reduce_cv<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      } else {
        vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      }
      const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
      const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
      const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
      const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
      float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vf[i] = upcast_s(vraw.data[i]);
        f0[i] = upcast_s(r0.data[i]);
        f1[i] = upcast_s(r1.data[i]);
        f2[i] = upcast_s(r2.data[i]);
        f3[i] = upcast_s(r3.data[i]);
        acc[i] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float ps = p[s];
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
        const float aps = ap[s];
        P oraw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
          oraw.data[i] = rv;
          if (do_norm) acc[i] += upcast_s(rv) * aps;
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
      }
      if (do_norm) {
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float v = upcast_s(downcast_s<nv_bfloat16>(acc[i]));
          s_comb[base + i] = v;
          sq += v * v;
        }
      }
    }
    if (do_norm) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      if (lane == 0) s_warp[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        if (lane == 0) s_warp[0] = rsqrtf(s * (1.0f / static_cast<float>(hidden)) + eps);
      }
      __syncthreads();
      const float inv = s_warp[0];
      const P* wv = reinterpret_cast<const P*>(norm_w);
      P* nv = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden);
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        const P wraw = wv[c];
        P oraw;
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          oraw.data[i] = downcast_s<nv_bfloat16>(s_comb[base + i] * inv * upcast_s(wraw.data[i]));
        }
        nv[c] = oraw;
      }
      if (t + gridDim.x < M) __syncthreads();
    }
  }
}

// Wave 5H-3b: Fused Vectorized w4a8_combine + 1-barrier RS + local shared_add + mHC (DP8 C=8/16!)
template <int ngpus, int FlushMode = 2>
__global__ void __launch_bounds__(256, 1)
    cross_device_w4a8_combine_rs_mhc_1barrier(
        RankData* _dp,
        RankSignals sg,
        Signal* self_sg,
        const nv_bfloat16* __restrict__ expert_output,  // [E_local, cap, H]
        const int64_t* __restrict__ expert_ids,         // [ngpus*local_M, topk]
        const int32_t* __restrict__ route_rows,         // [ngpus*local_M, topk]
        const float* __restrict__ route_weights,        // [ngpus*local_M, topk]
        const nv_bfloat16* __restrict__ opt_local_addend,
        const nv_bfloat16* __restrict__ residual,
        const float* __restrict__ h_post,
        const float* __restrict__ h_comb,
        const float* __restrict__ h_pre,
        const nv_bfloat16* __restrict__ norm_w,
        nv_bfloat16* __restrict__ res1_out,
        nv_bfloat16* __restrict__ norm_out,
        int rank,
        int local_M,
        int hidden,
        int topk,
        int first_expert,
        int capacity,
        float eps,
        size_t base_slot_bytes,
        size_t slot_stride_bytes,
        uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  using A = typename packed_t<nv_bfloat16>::A;
  auto dp = *_dp;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  P* self_buf = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(dp.ptrs[rank])) + byte_off);
  const int vec_cols = hidden >> 3;
  const size_t slice_vecs = static_cast<size_t>(local_M) * vec_cols;
  const int k_lim = topk < 16 ? topk : 16;

  // Phase 1: Combine rows (r * local_M + t) across ALL ranks r for rows t owned by blockIdx.x!
  for (int t = blockIdx.x; t < local_M; t += gridDim.x) {
    for (int r = 0; r < ngpus; ++r) {
      const int tok = r * local_M + t;
      int64_t e_off[16];
      float e_wt[16];
      int n_loc = 0;
      for (int s = 0; s < k_lim; ++s) {
        const int route = tok * topk + s;
        const int32_t rr = route_rows[route];
        if (rr >= 0) {
          const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
          e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(rr)) * hidden;
          e_wt[n_loc] = route_weights[route];
          ++n_loc;
        }
      }
      P* dst_row = self_buf + static_cast<size_t>(r) * slice_vecs + static_cast<size_t>(t) * vec_cols;
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int s = 0; s < n_loc; ++s) {
          const P ev = reinterpret_cast<const P*>(expert_output + e_off[s])[c];
          const float w = e_wt[s];
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += upcast_s(ev.data[i]) * w;
        }
        P out_v;
#pragma unroll
        for (int i = 0; i < 8; ++i) out_v.data[i] = downcast_s<nv_bfloat16>(acc[i]);
        dst_row[c] = out_v;
      }
    }
  }

  barrier_at_start_release<ngpus, FlushMode>(sg, self_sg, rank);

  const P* peer_ptrs[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; ++i) {
    peer_ptrs[i] = reinterpret_cast<const P*>(
        reinterpret_cast<const char*>(dp.ptrs[i]) + byte_off);
  }

  extern __shared__ float s_buf[];
  float* s_warp = s_buf;
  float* s_comb = s_buf + 8;
  const bool do_norm = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const size_t rank_base = static_cast<size_t>(rank) * slice_vecs;

  for (int t = blockIdx.x; t < local_M; t += gridDim.x) {
    const float* p = h_post + static_cast<size_t>(t) * 4;
    const float* cm = h_comb + static_cast<size_t>(t) * 16;
    const float ap[4] = {
        do_norm ? h_pre[t * 4 + 0] : 0.0f,
        do_norm ? h_pre[t * 4 + 1] : 0.0f,
        do_norm ? h_pre[t * 4 + 2] : 0.0f,
        do_norm ? h_pre[t * 4 + 3] : 0.0f,
    };
    const size_t row_vec_base = rank_base + static_cast<size_t>(t) * vec_cols;
    const P* add_row = (opt_local_addend != nullptr)
        ? reinterpret_cast<const P*>(opt_local_addend + static_cast<size_t>(t) * hidden)
        : nullptr;
    float sq = 0.0f;
    for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
      P vraw = packed_reduce<P, ngpus, A>(peer_ptrs, static_cast<int>(row_vec_base + c));
      if (add_row != nullptr) {
        const P b = add_row[c];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          vraw.data[i] = downcast_s<nv_bfloat16>(upcast_s(vraw.data[i]) + upcast_s(b.data[i]));
        }
      }
      const P r0 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
      const P r1 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
      const P r2 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
      const P r3 = reinterpret_cast<const P*>(residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
      float vf[8], f0[8], f1[8], f2[8], f3[8], acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        vf[i] = upcast_s(vraw.data[i]);
        f0[i] = upcast_s(r0.data[i]);
        f1[i] = upcast_s(r1.data[i]);
        f2[i] = upcast_s(r2.data[i]);
        f3[i] = upcast_s(r3.data[i]);
        acc[i] = 0.0f;
      }
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float ps = p[s];
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s], c3 = cm[3 * 4 + s];
        const float aps = ap[s];
        P oraw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
          oraw.data[i] = rv;
          if (do_norm) acc[i] += upcast_s(rv) * aps;
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) * hidden)[c] = oraw;
      }
      if (do_norm) {
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const float v = upcast_s(downcast_s<nv_bfloat16>(acc[i]));
          s_comb[base + i] = v;
          sq += v * v;
        }
      }
    }
    if (do_norm) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      if (lane == 0) s_warp[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        if (lane == 0) s_warp[0] = rsqrtf(s * (1.0f / static_cast<float>(hidden)) + eps);
      }
      __syncthreads();
      const float inv = s_warp[0];
      const P* wv = reinterpret_cast<const P*>(norm_w);
      P* nv = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * hidden);
      for (int c = threadIdx.x; c < vec_cols; c += blockDim.x) {
        const P wraw = wv[c];
        P oraw;
        const int base = c << 3;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          oraw.data[i] = downcast_s<nv_bfloat16>(s_comb[base + i] * inv * upcast_s(wraw.data[i]));
        }
        nv[c] = oraw;
      }
      if (t + gridDim.x < local_M) __syncthreads();
    }
  }
}

template <typename P>
DINLINE P* get_tmp_buf(Signal* sg) {
  return (P*)(((Signal*)sg) + 1);
}


// ============================================================================
// Wave 9F: Hardware-Verified Push1s (M<=24) + Pull2s_FM6 Flat (M<=120) Fused
// AR + mHC + Deterministic 20-Warp RMSNorm + Push AllGather / ReduceScatter!
// ============================================================================

__global__ void __launch_bounds__(256)
w9f_rmsnorm_finish_20_kernel(
    nv_bfloat16* __restrict__ norm_out,
    const float* __restrict__ psq20,
    const nv_bfloat16* __restrict__ norm_w,
    int M,
    float eps,
    int bpr = 1) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  const int bid = static_cast<int>(blockIdx.x);
  const int t = (bpr > 1) ? (bid / bpr) : bid;
  const int sub = (bpr > 1) ? (bid - t * bpr) : 0;
  if (t >= M) return;
  __shared__ float s_inv;
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < 20) ? psq20[t * 20 + threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (threadIdx.x == 0) {
      s_inv = rsqrtf(v * (1.0f / 5120.0f) + eps);
    }
  }
  __syncthreads();
  const float inv = s_inv;
  P* out_row = reinterpret_cast<P*>(norm_out + static_cast<size_t>(t) * 5120);
  const P* w_row = reinterpret_cast<const P*>(norm_w);
  const int stride = bpr * static_cast<int>(blockDim.x);
  const int start = sub * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  for (int c = start; c < kVecCols; c += stride) {
    P x = out_row[c];
    const P w = w_row[c];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      x.data[k] = downcast_s<nv_bfloat16>(upcast_s(x.data[k]) * inv * upcast_s(w.data[k]));
    }
    out_row[c] = x;
  }
}

static inline void w9j_launch_fin20(
    nv_bfloat16* norm_out,
    const float* psq20,
    const nv_bfloat16* norm_w,
    int M,
    float eps,
    cudaStream_t stream,
    int mp_count = defaultBlockLimit) {
  const int eff_mps = std::max(1, mp_count);
  if (M <= eff_mps / 2) {
    const int bpr = std::max(1, eff_mps / M);
    w9f_rmsnorm_finish_20_kernel<<<M * bpr, 128, 0, stream>>>(norm_out, psq20, norm_w, M, eps, bpr);
  } else {
    w9f_rmsnorm_finish_20_kernel<<<M, 256, 0, stream>>>(norm_out, psq20, norm_w, M, eps, 1);
  }
}

// Wave 9H: Hardware-verified (400-iter err=0 OK on 8-process IPC) zero-spill
// Push1s_UINT4 (M<=24: 23.1/30.4/47.3us) + Same-Block Fused Push2s_SB (M>24: 68.7/85.6us)
// + PullAG_CV + PushRS/PullRS_CV. ZERO cached remote reads, ALWAYS __threadfence_system()!
__device__ __forceinline__ void w9g_barrier_f1(
    const RankSignals& sg, Signal* self_sg, int rank) {
  __threadfence_system();
  __syncthreads();
  uint32_t flag = 0u;
  if (threadIdx.x < 8) {
    flag = ld_flag_volatile(&self_sg->_flag[blockIdx.x]) + 1u;
    const int peer = (rank + static_cast<int>(threadIdx.x)) & 7;
    uint32_t* peer_ptr = (flag & 1u) ? &sg.signals[peer]->start[blockIdx.x][rank]
                                     : &sg.signals[peer]->end[blockIdx.x][rank];
    uint32_t* self_ptr = (flag & 1u) ? &self_sg->start[blockIdx.x][peer]
                                     : &self_sg->end[blockIdx.x][peer];
    st_flag_volatile(peer_ptr, flag);
    while (ld_flag_volatile(self_ptr) != flag) {}
  }
  __syncthreads();
  if (threadIdx.x == 0) st_flag_volatile(&self_sg->_flag[blockIdx.x], flag);
  __syncthreads();
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9h_push1s_uint4_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    float* __restrict__ psq20,
    int rank,
    int M,
    int do_norm,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  const int tid = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * BlockThreads;
  const int total_vecs = M * kVecCols;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  for (int g = tid; g < total_vecs; g += stride) {
    P sv = raw_p[g];
    if (add_p != nullptr) {
      const P av = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
      }
    }
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + byte_off) +
          static_cast<size_t>(rank) * static_cast<size_t>(total_vecs);
      st_vec128_wt(dst + g, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const P* self_base = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;

  for (int g = tid; g < total_vecs; g += stride) {
    P sv = raw_p[g];
    if (add_p != nullptr) {
      const P av = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
      }
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = (peer == rank)
          ? sv
          : ld_vec128_cv(self_base + static_cast<size_t>(peer) * static_cast<size_t>(total_vecs) + g);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

    const int tok = g / kVecCols;
    const int vc = g - tok * kVecCols;
    const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
    const P u0 = res_p[base + 0 * kVecCols];
    const P u1 = res_p[base + 1 * kVecCols];
    const P u2 = res_p[base + 2 * kVecCols];
    const P u3 = res_p[base + 3 * kVecCols];
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;

    float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float hp_s = hp[s];
      const float c0 = hc[0 * 4 + s];
      const float c1 = hc[1 * 4 + s];
      const float c2 = hc[2 * 4 + s];
      const float c3 = hc[3 * 4 + s];
      const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
      P ov;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
            + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
        ov.data[k] = rv;
        if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
      }
      res1_p[base + s * kVecCols] = ov;
    }
    if (do_norm != 0) {
      P hv;
      float sq = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(hpre[k]);
        hv.data[k] = pv;
        const float vf = upcast_s(pv);
        sq += vf * vf;
      }
      norm_p[g] = hv;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) psq20[tok * 20 + (vc >> 5)] = sq;
    }
  }
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9g_fused_push2s_sb_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    float* __restrict__ psq20,
    int rank,
    int M,
    int do_norm,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  const int tid = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * BlockThreads;
  const int total_vecs = M * kVecCols;
  const int chunk = (((total_vecs + 7) / 8) + 31) & ~31;
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  for (int p = 1; p < 8; ++p) {
    const int owner = (rank + p) & 7;
    const int s0 = owner * chunk;
    const int e0 = min(total_vecs, s0 + chunk);
    const int cnt = max(0, e0 - s0);
    P* dst = reinterpret_cast<P*>(
        reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) +
        static_cast<size_t>(rank) * chunk;
    for (int i = tid; i < cnt; i += stride) {
      P sv = raw_p[s0 + i];
      if (add_p != nullptr) {
        const P av = add_p[s0 + i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
        }
      }
      st_vec128_wt(dst + i, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;

  auto do_mhc = [&](int g, const float acc[8]) {
    const int tok = g / kVecCols;
    const int vc = g - tok * kVecCols;
    const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
    const P u0 = res_p[base + 0 * kVecCols];
    const P u1 = res_p[base + 1 * kVecCols];
    const P u2 = res_p[base + 2 * kVecCols];
    const P u3 = res_p[base + 3 * kVecCols];
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
    float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float hp_s = hp[s];
      const float c0 = hc[0 * 4 + s];
      const float c1 = hc[1 * 4 + s];
      const float c2 = hc[2 * 4 + s];
      const float c3 = hc[3 * 4 + s];
      const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
      P ov;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
            + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
        ov.data[k] = rv;
        if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
      }
      res1_p[base + s * kVecCols] = ov;
    }
    if (do_norm != 0) {
      P hv;
      float sq = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(hpre[k]);
        hv.data[k] = pv;
        const float vf = upcast_s(pv);
        sq += vf * vf;
      }
      norm_p[g] = hv;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) psq20[tok * 20 + (vc >> 5)] = sq;
    }
  };

  const int my_start = rank * chunk;
  const int my_end = min(total_vecs, my_start + chunk);
  const int my_cnt = max(0, my_end - my_start);
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  for (int i = tid; i < my_cnt; i += stride) {
    const int g = my_start + i;
    P sv = raw_p[g];
    if (add_p != nullptr) {
      const P av = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
      }
    }
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = (peer == rank)
          ? sv
          : ld_vec128_cv(self_s1 + static_cast<size_t>(peer) * chunk + i);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
    P packed;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      acc[k] = upcast_s(packed.data[k]);
    }
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off) + my_start;
      st_vec128_wt(dst + i, packed);
    }
    do_mhc(g, acc);
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  for (int p = 1; p < 8; ++p) {
    const int owner = (rank + p) & 7;
    const int s0 = owner * chunk;
    const int e0 = min(total_vecs, s0 + chunk);
    const int cnt = max(0, e0 - s0);
    for (int i = tid; i < cnt; i += stride) {
      const P pv = ld_vec128_cv(self_s2 + s0 + i);
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
      do_mhc(s0 + i, acc);
    }
  }
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9h_push1s_uint4_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    float* __restrict__ psq20,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  const int tid = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * BlockThreads;
  const int total_vecs = M * kVecCols;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;
  P* self_base = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + byte_off);

  for (int g = tid; g < total_vecs; g += stride) {
    const int t = g / kVecCols;
    const int c = g - t * kVecCols;
    float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < topk; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        const P ev = reinterpret_cast<const P*>(
            expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[c];
        const float w = route_weights[route];
#pragma unroll
        for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
      }
    }
    P sv;
    if (add_p != nullptr) {
      const P bv = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(
            upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
    }
    // Store self locally (same block reads it back!) and push to 7 peers with st_wt!
    self_base[static_cast<size_t>(rank) * static_cast<size_t>(total_vecs) + g] = sv;
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + byte_off) +
          static_cast<size_t>(rank) * static_cast<size_t>(total_vecs);
      st_vec128_wt(dst + g, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;

  for (int g = tid; g < total_vecs; g += stride) {
    const P sv = self_base[static_cast<size_t>(rank) * static_cast<size_t>(total_vecs) + g];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = (peer == rank)
          ? sv
          : ld_vec128_cv(self_base + static_cast<size_t>(peer) * static_cast<size_t>(total_vecs) + g);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

    const int tok = g / kVecCols;
    const int vc = g - tok * kVecCols;
    const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
    const P u0 = res_p[base + 0 * kVecCols];
    const P u1 = res_p[base + 1 * kVecCols];
    const P u2 = res_p[base + 2 * kVecCols];
    const P u3 = res_p[base + 3 * kVecCols];
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;

    float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float hp_s = hp[s];
      const float c0 = hc[0 * 4 + s];
      const float c1 = hc[1 * 4 + s];
      const float c2 = hc[2 * 4 + s];
      const float c3 = hc[3 * 4 + s];
      const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
      P ov;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
            + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
        ov.data[k] = rv;
        if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
      }
      res1_p[base + s * kVecCols] = ov;
    }
    if (do_norm != 0) {
      P hv;
      float sq = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(hpre[k]);
        hv.data[k] = pv;
        const float vf = upcast_s(pv);
        sq += vf * vf;
      }
      norm_p[g] = hv;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) psq20[tok * 20 + (vc >> 5)] = sq;
    }
  }
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9g_fused_push2s_sb_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    float* __restrict__ psq20,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  const int tid = static_cast<int>(blockIdx.x) * BlockThreads + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * BlockThreads;
  const int total_vecs = M * kVecCols;
  const int chunk = (((total_vecs + 7) / 8) + 31) & ~31;
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  for (int p = 0; p < 8; ++p) {
    const int owner = (rank + p) & 7;
    const int s0 = owner * chunk;
    const int e0 = min(total_vecs, s0 + chunk);
    const int cnt = max(0, e0 - s0);
    P* dst = reinterpret_cast<P*>(
        reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) +
        static_cast<size_t>(rank) * chunk;
    for (int i = tid; i < cnt; i += stride) {
      const int g = s0 + i;
      const int t = g / kVecCols;
      const int c = g - t * kVecCols;
      float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int s = 0; s < topk; ++s) {
        const int route = t * topk + s;
        const int32_t r = route_rows[route];
        if (r >= 0) {
          const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[c];
          const float w = route_weights[route];
#pragma unroll
          for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
        }
      }
      P sv;
      if (add_p != nullptr) {
        const P bv = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
      }
      if (owner == rank) {
        dst[i] = sv;
      } else {
        st_vec128_wt(dst + i, sv);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;

  auto do_mhc = [&](int g, const float acc[8]) {
    const int tok = g / kVecCols;
    const int vc = g - tok * kVecCols;
    const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
    const P u0 = res_p[base + 0 * kVecCols];
    const P u1 = res_p[base + 1 * kVecCols];
    const P u2 = res_p[base + 2 * kVecCols];
    const P u3 = res_p[base + 3 * kVecCols];
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
    float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float hp_s = hp[s];
      const float c0 = hc[0 * 4 + s];
      const float c1 = hc[1 * 4 + s];
      const float c2 = hc[2 * 4 + s];
      const float c3 = hc[3 * 4 + s];
      const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
      P ov;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
            + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
        ov.data[k] = rv;
        if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
      }
      res1_p[base + s * kVecCols] = ov;
    }
    if (do_norm != 0) {
      P hv;
      float sq = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 pv = downcast_s<nv_bfloat16>(hpre[k]);
        hv.data[k] = pv;
        const float vf = upcast_s(pv);
        sq += vf * vf;
      }
      norm_p[g] = hv;
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) psq20[tok * 20 + (vc >> 5)] = sq;
    }
  };

  const int my_start = rank * chunk;
  const int my_end = min(total_vecs, my_start + chunk);
  const int my_cnt = max(0, my_end - my_start);
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  for (int i = tid; i < my_cnt; i += stride) {
    const int g = my_start + i;
    const P sv = self_s1[static_cast<size_t>(rank) * chunk + i];
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = (peer == rank)
          ? sv
          : ld_vec128_cv(self_s1 + static_cast<size_t>(peer) * chunk + i);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
    P packed;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      acc[k] = upcast_s(packed.data[k]);
    }
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off) + my_start;
      st_vec128_wt(dst + i, packed);
    }
    do_mhc(g, acc);
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  for (int p = 1; p < 8; ++p) {
    const int owner = (rank + p) & 7;
    const int s0 = owner * chunk;
    const int e0 = min(total_vecs, s0 + chunk);
    const int cnt = max(0, e0 - s0);
    for (int i = tid; i < cnt; i += stride) {
      const P pv = ld_vec128_cv(self_s2 + s0 + i);
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
      do_mhc(s0 + i, acc);
    }
  }
}

// Wave 9I: 100% Coherent Push1s_AG (st_vec128_wt to 7 peers + __threadfence_system() +
// LOCAL ld_vec128_cv ONLY -> 2-3x faster than remote-pull PullAG_CV on MP31 MTLink!).

// Wave 9L: Single-Pass Whole-Row Push2s_SB Fused AR + mHC + RMSNorm (ZERO Fin20 launch, ZERO norm_out round-trip!)
// Wave 9M: 100% Race-Free Same-Block Row-Sharded 1-Pass Push1s & Push2s + mHC + RMSNorm!
// Invariant: blockIdx.x owns rows tok = blockIdx.x, blockIdx.x + gridDim.x, ... across ALL stages,
// so per-block w9g_barrier_f1 synchronizes exact producers and consumers with ZERO cross-block races!

// ============================================================================
// Wave 9O-2: 60-Block Single-Kernel Push1s + Fused L2 RMSNorm (M <= 24, 0 Fin20!)
// Uses Bpr blocks/row (M*Bpr <= 60, 640 % Bpr == 0) so ALL 48-60 SMs push over
// MTLink while sv stays in registers across the barrier; last block per tok
// finishes RMSNorm directly from L2 cache via volatile psq + ld_vec128_cv.
// ============================================================================
template <int BlockThreads, int Bpr>
__global__ void __launch_bounds__(BlockThreads)
w9o_push1s_bpr_1kernel_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ psq_buf,
    uint32_t* __restrict__ done_cnt,
    int rank,
    int M,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kVpb = kVecCols / Bpr;
  constexpr int kIters = (kVpb + BlockThreads - 1) / BlockThreads;
  constexpr int kNumWarps = BlockThreads / 32;
  const int bid = static_cast<int>(blockIdx.x);
  const int tok = bid / Bpr;
  const int sub = bid - tok * Bpr;
  if (tok >= M) return;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const int vc_base = sub * kVpb;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  P sv_reg[kIters];
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int off = lt + j * BlockThreads;
    if (off < kVpb) {
      const int vc = vc_base + off;
      const int g = tok * kVecCols + vc;
      P sv = raw_p[g];
      if (add_p != nullptr) {
        const P av = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
        }
      }
      sv_reg[j] = sv;
      const size_t dst_idx = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kVecCols + vc;
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + byte_off);
        st_vec128_wt(dst + dst_idx, sv);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_base = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  const float* hp = h_post + static_cast<size_t>(tok) * 4;
  const float* hc = h_comb + static_cast<size_t>(tok) * 16;
  const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;

  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int off = lt + j * BlockThreads;
    if (off < kVpb) {
      const int vc = vc_base + off;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = (peer == rank)
            ? sv_reg[j]
            : ld_vec128_cv(self_base + (static_cast<size_t>(tok) * 8 + static_cast<size_t>(peer)) * kVecCols + vc);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

      const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
      const P u0 = res_p[base + 0 * kVecCols];
      const P u1 = res_p[base + 1 * kVecCols];
      const P u2 = res_p[base + 2 * kVecCols];
      const P u3 = res_p[base + 3 * kVecCols];
      float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float hp_s = hp[s];
        const float c0 = hc[0 * 4 + s];
        const float c1 = hc[1 * 4 + s];
        const float c2 = hc[2 * 4 + s];
        const float c3 = hc[3 * 4 + s];
        const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
              + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
          ov.data[k] = rv;
          if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
        }
        res1_p[base + s * kVecCols] = ov;
      }
      if (do_norm != 0) {
        P hv;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 pv = downcast_s<nv_bfloat16>(hpre[k]);
          hv.data[k] = pv;
          const float vf = upcast_s(pv);
          sq += vf * vf;
        }
        st_vec128_wt(norm_p + static_cast<size_t>(tok) * kVecCols + vc, hv);
      }
    }
  }
  if (do_norm != 0) {
    __shared__ float s_wsq[kNumWarps];
    __shared__ uint32_t s_is_last;
    __shared__ float s_inv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if (lane == 0) s_wsq[warp] = sq;
    __syncthreads();
    if (lt == 0) {
      float blk_sq = 0.0f;
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) blk_sq += s_wsq[w];
      *reinterpret_cast<volatile float*>(psq_buf + tok * 16 + sub) = blk_sq;
      __threadfence();
      const uint32_t ticket = atomicAdd(done_cnt + tok, 1u) + 1u;
      s_is_last = ((ticket % static_cast<uint32_t>(Bpr)) == 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last) {
      __threadfence();
      if (lt == 0) {
        float tot_sq = 0.0f;
#pragma unroll
        for (int s = 0; s < Bpr; ++s) {
          tot_sq += *reinterpret_cast<const volatile float*>(psq_buf + tok * 16 + s);
        }
        s_inv = rsqrtf(tot_sq * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      const float inv = s_inv;
      for (int vc = lt; vc < kVecCols; vc += BlockThreads) {
        const P hv = ld_vec128_cv(norm_p + static_cast<size_t>(tok) * kVecCols + vc);
        const P nw = nw_p[vc];
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          ov.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv.data[k]) * inv * upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = ov;
      }
    }
  }
}

template <int BlockThreads, int Bpr>
__global__ void __launch_bounds__(BlockThreads)
w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ psq_buf,
    uint32_t* __restrict__ done_cnt,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kVpb = kVecCols / Bpr;
  constexpr int kIters = (kVpb + BlockThreads - 1) / BlockThreads;
  constexpr int kNumWarps = BlockThreads / 32;
  const int bid = static_cast<int>(blockIdx.x);
  const int tok = bid / Bpr;
  const int sub = bid - tok * Bpr;
  if (tok >= M) return;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const int vc_base = sub * kVpb;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  P sv_reg[kIters];
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int off = lt + j * BlockThreads;
    if (off < kVpb) {
      const int vc = vc_base + off;
      const int g = tok * kVecCols + vc;
      float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int s = 0; s < topk; ++s) {
        const int route = tok * topk + s;
        const int32_t r = route_rows[route];
        if (r >= 0) {
          const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[vc];
          const float w = route_weights[route];
#pragma unroll
          for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
        }
      }
      P sv;
      if (add_p != nullptr) {
        const P bv = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
      }
      sv_reg[j] = sv;
      const size_t dst_idx = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kVecCols + vc;
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + byte_off);
        st_vec128_wt(dst + dst_idx, sv);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_base = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  const float* hp = h_post + static_cast<size_t>(tok) * 4;
  const float* hc = h_comb + static_cast<size_t>(tok) * 16;
  const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;

  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int off = lt + j * BlockThreads;
    if (off < kVpb) {
      const int vc = vc_base + off;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = (peer == rank)
            ? sv_reg[j]
            : ld_vec128_cv(self_base + (static_cast<size_t>(tok) * 8 + static_cast<size_t>(peer)) * kVecCols + vc);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

      const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
      const P u0 = res_p[base + 0 * kVecCols];
      const P u1 = res_p[base + 1 * kVecCols];
      const P u2 = res_p[base + 2 * kVecCols];
      const P u3 = res_p[base + 3 * kVecCols];
      float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float hp_s = hp[s];
        const float c0 = hc[0 * 4 + s];
        const float c1 = hc[1 * 4 + s];
        const float c2 = hc[2 * 4 + s];
        const float c3 = hc[3 * 4 + s];
        const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
              + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
          ov.data[k] = rv;
          if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
        }
        res1_p[base + s * kVecCols] = ov;
      }
      if (do_norm != 0) {
        P hv;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 pv = downcast_s<nv_bfloat16>(hpre[k]);
          hv.data[k] = pv;
          const float vf = upcast_s(pv);
          sq += vf * vf;
        }
        st_vec128_wt(norm_p + static_cast<size_t>(tok) * kVecCols + vc, hv);
      }
    }
  }
  if (do_norm != 0) {
    __shared__ float s_wsq[kNumWarps];
    __shared__ uint32_t s_is_last;
    __shared__ float s_inv;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xffffffffu, sq, off);
    if (lane == 0) s_wsq[warp] = sq;
    __syncthreads();
    if (lt == 0) {
      float blk_sq = 0.0f;
#pragma unroll
      for (int w = 0; w < kNumWarps; ++w) blk_sq += s_wsq[w];
      *reinterpret_cast<volatile float*>(psq_buf + tok * 16 + sub) = blk_sq;
      __threadfence();
      const uint32_t ticket = atomicAdd(done_cnt + tok, 1u) + 1u;
      s_is_last = ((ticket % static_cast<uint32_t>(Bpr)) == 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last) {
      __threadfence();
      if (lt == 0) {
        float tot_sq = 0.0f;
#pragma unroll
        for (int s = 0; s < Bpr; ++s) {
          tot_sq += *reinterpret_cast<const volatile float*>(psq_buf + tok * 16 + s);
        }
        s_inv = rsqrtf(tot_sq * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      const float inv = s_inv;
      for (int vc = lt; vc < kVecCols; vc += BlockThreads) {
        const P hv = ld_vec128_cv(norm_p + static_cast<size_t>(tok) * kVecCols + vc);
        const P nw = nw_p[vc];
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          ov.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv.data[k]) * inv * upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = ov;
      }
    }
  }
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9m_push1s_1pass_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  static_assert(BlockThreads == 128, "w9m_push1s_1pass requires 128 threads");
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= M) return;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  P sv_reg[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int vc = lt + j * 128;
    const int g = tok * kVecCols + vc;
    P sv = raw_p[g];
    if (add_p != nullptr) {
      const P av = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
      }
    }
    sv_reg[j] = sv;
    const size_t dst_idx = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kVecCols + vc;
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + byte_off);
      st_vec128_wt(dst + dst_idx, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_base = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  const float* hp = h_post + static_cast<size_t>(tok) * 4;
  const float* hc = h_comb + static_cast<size_t>(tok) * 16;
  const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
  __shared__ float s_wsq[4];
  __shared__ float s_inv;

  P hv_reg[5];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int vc = lt + j * 128;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = (peer == rank)
          ? sv_reg[j]
          : ld_vec128_cv(self_base + (static_cast<size_t>(tok) * 8 + static_cast<size_t>(peer)) * kVecCols + vc);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

    const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
    const P u0 = res_p[base + 0 * kVecCols];
    const P u1 = res_p[base + 1 * kVecCols];
    const P u2 = res_p[base + 2 * kVecCols];
    const P u3 = res_p[base + 3 * kVecCols];
    float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float hp_s = hp[s];
      const float c0 = hc[0 * 4 + s];
      const float c1 = hc[1 * 4 + s];
      const float c2 = hc[2 * 4 + s];
      const float c3 = hc[3 * 4 + s];
      const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
      P ov;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
            + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
        ov.data[k] = rv;
        if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
      }
      res1_p[base + s * kVecCols] = ov;
    }
    if (do_norm != 0) {
      P hv;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
        hv.data[k] = bfv;
        const float vf = upcast_s(bfv);
        sq += vf * vf;
      }
      hv_reg[j] = hv;
    }
  }
  if (do_norm != 0) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
    if (lane == 0) s_wsq[warp] = sq;
    __syncthreads();
    if (lt == 0) {
      const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
      s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int vc = lt + j * 128;
      const P nw = nw_p[vc];
      P out_v;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
      }
      norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
    }
  }
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9m_push1s_1pass_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  static_assert(BlockThreads == 128, "w9m_push1s_1pass_w4a8 requires 128 threads");
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= M) return;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  P sv_reg[5];
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int vc = lt + j * 128;
    const int g = tok * kVecCols + vc;
    float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < topk; ++s) {
      const int route = tok * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        const P ev = reinterpret_cast<const P*>(
            expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[vc];
        const float w = route_weights[route];
#pragma unroll
        for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
      }
    }
    P sv;
    if (add_p != nullptr) {
      const P bv = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(
            upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
    }
    sv_reg[j] = sv;
    const size_t dst_idx = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kVecCols + vc;
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + byte_off);
      st_vec128_wt(dst + dst_idx, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_base = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  const float* hp = h_post + static_cast<size_t>(tok) * 4;
  const float* hc = h_comb + static_cast<size_t>(tok) * 16;
  const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
  __shared__ float s_wsq[4];
  __shared__ float s_inv;

  P hv_reg[5];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 5; ++j) {
    const int vc = lt + j * 128;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = (peer == rank)
          ? sv_reg[j]
          : ld_vec128_cv(self_base + (static_cast<size_t>(tok) * 8 + static_cast<size_t>(peer)) * kVecCols + vc);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

    const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
    const P u0 = res_p[base + 0 * kVecCols];
    const P u1 = res_p[base + 1 * kVecCols];
    const P u2 = res_p[base + 2 * kVecCols];
    const P u3 = res_p[base + 3 * kVecCols];
    float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float hp_s = hp[s];
      const float c0 = hc[0 * 4 + s];
      const float c1 = hc[1 * 4 + s];
      const float c2 = hc[2 * 4 + s];
      const float c3 = hc[3 * 4 + s];
      const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
      P ov;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
            + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
        ov.data[k] = rv;
        if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
      }
      res1_p[base + s * kVecCols] = ov;
    }
    if (do_norm != 0) {
      P hv;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
        hv.data[k] = bfv;
        const float vf = upcast_s(bfv);
        sq += vf * vf;
      }
      hv_reg[j] = hv;
    }
  }
  if (do_norm != 0) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
    if (lane == 0) s_wsq[warp] = sq;
    __syncthreads();
    if (lt == 0) {
      const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
      s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int vc = lt + j * 128;
      const P nw = nw_p[vc];
      P out_v;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
      }
      norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
    }
  }
}


// ============================================================================
// Wave 9Q-4: 256-Thread High-Concurrency 2-Stage 1-Pass Fused AR+mHC
//   - M <= 60 (grid = M, block = 256): 3.2x higher Stage 1 P2P write concurrency (s_red[80] -> 256 thr)!
//   - M >  60 (grid = min((M+1)/2, 60), block = 256): 2 tokens IN PARALLEL per CTA across ALL 3 stages!
// ============================================================================

// ============================================================================
// Wave 9W: Multi-Row 1-Pass 256-Thread Fused Push2s AR + mHC + RMSNorm (M=61..120)
// All 256 threads collaborate on each token (hv_reg[3], zero register spill,
// only 2 P2P barriers total, zero psq20, zero fin20 second kernel launch!).
// ============================================================================
__global__ void __launch_bounds__(256)
w9w_fused_push2s_1pass_256_2row_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int bx = static_cast<int>(blockIdx.x);
  const int gx = static_cast<int>(gridDim.x);
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t off = base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  // Stage 0: push 560 vecs per owned token
  for (int tok = bx; tok < M; tok += gx) {
    const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
    for (int idx = lt; idx < 560; idx += 256) {
      const int p_off = idx / kSlice;
      const int sub = idx - p_off * kSlice;
      const int owner = (rank + 1 + p_off) & 7;
      const int vc = owner * kSlice + sub;
      const int g = tok * kVecCols + vc;
      P sv = raw_p[g];
      if (add_p != nullptr) {
        const P av = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
        }
      }
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
      st_vec128_wt(dst + sub, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 1: reduce own 80-vec slice into s_red[80] and push to 7 peers for each owned token
  __shared__ P s_red[kSlice];
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  for (int tok = bx; tok < M; tok += gx) {
    if (lt < kSlice) {
      const int vc = rank * kSlice + lt;
      const int g = tok * kVecCols + vc;
      P sv = raw_p[g];
      if (add_p != nullptr) {
        const P av = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
        }
      }
      const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = (peer == rank)
            ? sv
            : ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      st_vec128_wt(self_s2_rw + g, packed);
      s_red[lt] = packed;
    }
    __syncthreads();
    for (int idx = lt; idx < 560; idx += 256) {
      const int p_off = idx / kSlice;
      const int sub = idx - p_off * kSlice;
      const int peer = (rank + 1 + p_off) & 7;
      const int g = tok * kVecCols + rank * kSlice + sub;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
      st_vec128_wt(dst + g, s_red[sub]);
    }
    __syncthreads();
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 2: whole-row 1-pass mHC + RMSNorm in registers (hv_reg[3]) for each owned token!
  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[8];
  __shared__ float s_inv;
  for (int tok = bx; tok < M; tok += gx) {
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
    P hv_reg[3];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int vc = lt + j * 256;
      if (vc < kVecCols) {
        const int g = tok * kVecCols + vc;
        const P pv = ld_vec128_cv(self_s2 + g);
        float acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
        const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
        const P u0 = res_p[base + 0 * kVecCols];
        const P u1 = res_p[base + 1 * kVecCols];
        const P u2 = res_p[base + 2 * kVecCols];
        const P u3 = res_p[base + 3 * kVecCols];
        float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float hp_s = hp[s];
          const float c0 = hc[0 * 4 + s];
          const float c1 = hc[1 * 4 + s];
          const float c2 = hc[2 * 4 + s];
          const float c3 = hc[3 * 4 + s];
          const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
          P ov;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
                hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
                + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
            ov.data[k] = rv;
            if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
          }
          res1_p[base + s * kVecCols] = ov;
        }
        if (do_norm != 0) {
          P hv;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
            hv.data[k] = bfv;
            const float vf = upcast_s(bfv);
            sq += vf * vf;
          }
          hv_reg[j] = hv;
        }
      }
    }
    if (do_norm != 0) {
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) s_wsq[warp] = sq;
      __syncthreads();
      if (lt == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsq[w];
        s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      const float inv = s_inv;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int vc = lt + j * 256;
        if (vc < kVecCols) {
          const P nw = nw_p[vc];
          P out_v;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
          }
          norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
        }
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256)
w9w_fused_push2s_1pass_256_2row_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int bx = static_cast<int>(blockIdx.x);
  const int gx = static_cast<int>(gridDim.x);
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t off = base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  // Stage 0: combine local W4A8 experts + shared addend and push to slice owner for each owned token
  for (int tok = bx; tok < M; tok += gx) {
    const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
    for (int vc = lt; vc < kVecCols; vc += 256) {
      const int g = tok * kVecCols + vc;
      float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int s = 0; s < topk; ++s) {
        const int route = tok * topk + s;
        const int32_t r = route_rows[route];
        if (r >= 0) {
          const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[vc];
          const float w = route_weights[route];
#pragma unroll
          for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
        }
      }
      P sv;
      if (add_p != nullptr) {
        const P bv = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
      }
      const int owner = vc / kSlice;
      const int sub = vc - owner * kSlice;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
      st_vec128_wt(dst + sub, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 1: reduce own 80-vec slice into s_red[80] and push to 7 peers for each owned token
  __shared__ P s_red[kSlice];
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  for (int tok = bx; tok < M; tok += gx) {
    if (lt < kSlice) {
      const int vc = rank * kSlice + lt;
      const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      const int g = tok * kVecCols + vc;
      st_vec128_wt(self_s2_rw + g, packed);
      s_red[lt] = packed;
    }
    __syncthreads();
    for (int idx = lt; idx < 560; idx += 256) {
      const int p_off = idx / kSlice;
      const int sub = idx - p_off * kSlice;
      const int peer = (rank + 1 + p_off) & 7;
      const int g = tok * kVecCols + rank * kSlice + sub;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
      st_vec128_wt(dst + g, s_red[sub]);
    }
    __syncthreads();
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 2: whole-row 1-pass mHC + RMSNorm in registers (hv_reg[3]) for each owned token!
  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[8];
  __shared__ float s_inv;
  for (int tok = bx; tok < M; tok += gx) {
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
    P hv_reg[3];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int vc = lt + j * 256;
      if (vc < kVecCols) {
        const int g = tok * kVecCols + vc;
        const P pv = ld_vec128_cv(self_s2 + g);
        float acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
        const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
        const P u0 = res_p[base + 0 * kVecCols];
        const P u1 = res_p[base + 1 * kVecCols];
        const P u2 = res_p[base + 2 * kVecCols];
        const P u3 = res_p[base + 3 * kVecCols];
        float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float hp_s = hp[s];
          const float c0 = hc[0 * 4 + s];
          const float c1 = hc[1 * 4 + s];
          const float c2 = hc[2 * 4 + s];
          const float c3 = hc[3 * 4 + s];
          const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
          P ov;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
                hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
                + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
            ov.data[k] = rv;
            if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
          }
          res1_p[base + s * kVecCols] = ov;
        }
        if (do_norm != 0) {
          P hv;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
            hv.data[k] = bfv;
            const float vf = upcast_s(bfv);
            sq += vf * vf;
          }
          hv_reg[j] = hv;
        }
      }
    }
    if (do_norm != 0) {
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) s_wsq[warp] = sq;
      __syncthreads();
      if (lt == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsq[w];
        s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      const float inv = s_inv;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        const int vc = lt + j * 256;
        if (vc < kVecCols) {
          const P nw = nw_p[vc];
          P out_v;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
          }
          norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
        }
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256)
w9q_fused_push2s_1pass_256_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= M) return;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t off = base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  // Stage 0: 256 threads push 560 vecs (2-3 iters!)
  const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
  for (int idx = lt; idx < 560; idx += 256) {
    const int p_off = idx / kSlice;
    const int sub = idx - p_off * kSlice;
    const int owner = (rank + 1 + p_off) & 7;
    const int vc = owner * kSlice + sub;
    const int g = tok * kVecCols + vc;
    P sv = raw_p[g];
    if (add_p != nullptr) {
      const P av = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
      }
    }
    P* dst = reinterpret_cast<P*>(
        reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
    st_vec128_wt(dst + sub, sv);
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 1: 80 threads reduce into SMEM s_red[80], then ALL 256 threads push 7x80=560 remote P2P vecs!
  __shared__ P s_red[kSlice];
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  if (lt < kSlice) {
    const int vc = rank * kSlice + lt;
    const int g = tok * kVecCols + vc;
    P sv = raw_p[g];
    if (add_p != nullptr) {
      const P av = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
      }
    }
    const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = (peer == rank)
          ? sv
          : ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
    P packed;
#pragma unroll
    for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
    st_vec128_wt(self_s2_rw + g, packed);
    s_red[lt] = packed;
  }
  __syncthreads();
  for (int idx = lt; idx < 560; idx += 256) {
    const int p_off = idx / kSlice;
    const int sub = idx - p_off * kSlice;
    const int peer = (rank + 1 + p_off) & 7;
    const int g = tok * kVecCols + rank * kSlice + sub;
    P* dst = reinterpret_cast<P*>(
        reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
    st_vec128_wt(dst + g, s_red[sub]);
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 2: 256 threads whole-row 1-pass mHC + RMSNorm (2-3 iters!)
  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[8];
  __shared__ float s_inv;
  const float* hp = h_post + static_cast<size_t>(tok) * 4;
  const float* hc = h_comb + static_cast<size_t>(tok) * 16;
  const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
  P hv_reg[3];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int vc = lt + j * 256;
    if (vc < kVecCols) {
      const int g = tok * kVecCols + vc;
      const P pv = ld_vec128_cv(self_s2 + g);
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
      const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
      const P u0 = res_p[base + 0 * kVecCols];
      const P u1 = res_p[base + 1 * kVecCols];
      const P u2 = res_p[base + 2 * kVecCols];
      const P u3 = res_p[base + 3 * kVecCols];
      float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float hp_s = hp[s];
        const float c0 = hc[0 * 4 + s];
        const float c1 = hc[1 * 4 + s];
        const float c2 = hc[2 * 4 + s];
        const float c3 = hc[3 * 4 + s];
        const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
              + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
          ov.data[k] = rv;
          if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
        }
        res1_p[base + s * kVecCols] = ov;
      }
      if (do_norm != 0) {
        P hv;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
          hv.data[k] = bfv;
          const float vf = upcast_s(bfv);
          sq += vf * vf;
        }
        hv_reg[j] = hv;
      }
    }
  }
  if (do_norm != 0) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
    if (lane == 0) s_wsq[warp] = sq;
    __syncthreads();
    if (lt == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_wsq[w];
      s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int vc = lt + j * 256;
      if (vc < kVecCols) {
        const P nw = nw_p[vc];
        P out_v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
w9q_fused_push2s_1pass_2tok256_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int lt = static_cast<int>(threadIdx.x);
  const int sub_grp = lt >> 7;        // 0 or 1 (2 tokens in parallel per CTA!)
  const int sub_lt = lt & 127;        // 0..127
  const int sub_warp = sub_lt >> 5;   // 0..3
  const int lane = sub_lt & 31;
  const int g_blk = static_cast<int>(gridDim.x);
  const int n_rounds = (M + 2 * g_blk - 1) / (2 * g_blk);
  const size_t off = base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  // Stage 0: 2 tokens/CTA in parallel (256 threads pushing 2x560 vecs!)
  for (int rd = 0; rd < n_rounds; ++rd) {
    const int tok = rd * 2 * g_blk + sub_grp * g_blk + static_cast<int>(blockIdx.x);
    if (tok < M) {
      const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
      for (int idx = sub_lt; idx < 560; idx += 128) {
        const int p_off = idx / kSlice;
        const int sub = idx - p_off * kSlice;
        const int owner = (rank + 1 + p_off) & 7;
        const int vc = owner * kSlice + sub;
        const int g = tok * kVecCols + vc;
        P sv = raw_p[g];
        if (add_p != nullptr) {
          const P av = add_p[g];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
          }
        }
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
        st_vec128_wt(dst + sub, sv);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 1: 160 active reduce threads -> s_red[2][80] -> ALL 256 threads push 2x560 remote vecs in parallel!
  __shared__ P s_red[2][kSlice];
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  for (int rd = 0; rd < n_rounds; ++rd) {
    const int tok = rd * 2 * g_blk + sub_grp * g_blk + static_cast<int>(blockIdx.x);
    if (tok < M && sub_lt < kSlice) {
      const int vc = rank * kSlice + sub_lt;
      const int g = tok * kVecCols + vc;
      P sv = raw_p[g];
      if (add_p != nullptr) {
        const P av = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
        }
      }
      const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = (peer == rank)
            ? sv
            : ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + sub_lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      st_vec128_wt(self_s2_rw + g, packed);
      s_red[sub_grp][sub_lt] = packed;
    }
    __syncthreads();
    if (tok < M) {
      for (int idx = sub_lt; idx < 560; idx += 128) {
        const int p_off = idx / kSlice;
        const int sub = idx - p_off * kSlice;
        const int peer = (rank + 1 + p_off) & 7;
        const int g = tok * kVecCols + rank * kSlice + sub;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
        st_vec128_wt(dst + g, s_red[sub_grp][sub]);
      }
    }
    if (n_rounds > 1) __syncthreads();
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 2: 2 tokens/CTA whole-row 1-pass mHC + RMSNorm in parallel!
  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[2][4];
  __shared__ float s_inv[2];

  for (int rd = 0; rd < n_rounds; ++rd) {
    const int tok = rd * 2 * g_blk + sub_grp * g_blk + static_cast<int>(blockIdx.x);
    P hv_reg[5];
    float sq = 0.0f;
    if (tok < M) {
      const float* hp = h_post + static_cast<size_t>(tok) * 4;
      const float* hc = h_comb + static_cast<size_t>(tok) * 16;
      const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int vc = sub_lt + j * 128;
        const int g = tok * kVecCols + vc;
        const P pv = ld_vec128_cv(self_s2 + g);
        float acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
        const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
        const P u0 = res_p[base + 0 * kVecCols];
        const P u1 = res_p[base + 1 * kVecCols];
        const P u2 = res_p[base + 2 * kVecCols];
        const P u3 = res_p[base + 3 * kVecCols];
        float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float hp_s = hp[s];
          const float c0 = hc[0 * 4 + s];
          const float c1 = hc[1 * 4 + s];
          const float c2 = hc[2 * 4 + s];
          const float c3 = hc[3 * 4 + s];
          const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
          P ov;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
                hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
                + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
            ov.data[k] = rv;
            if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
          }
          res1_p[base + s * kVecCols] = ov;
        }
        if (do_norm != 0) {
          P hv;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
            hv.data[k] = bfv;
            const float vf = upcast_s(bfv);
            sq += vf * vf;
          }
          hv_reg[j] = hv;
        }
      }
    }
    if (do_norm != 0) {
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) s_wsq[sub_grp][sub_warp] = sq;
      __syncthreads();
      if (sub_lt == 0) {
        const float tot = s_wsq[sub_grp][0] + s_wsq[sub_grp][1] + s_wsq[sub_grp][2] + s_wsq[sub_grp][3];
        s_inv[sub_grp] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      if (tok < M) {
        const float inv = s_inv[sub_grp];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
          const int vc = sub_lt + j * 128;
          const P nw = nw_p[vc];
          P out_v;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
          }
          norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(256)
w9q_fused_push2s_1pass_256_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= M) return;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t off = base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
  for (int vc = lt; vc < kVecCols; vc += 256) {
    const int g = tok * kVecCols + vc;
    float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < topk; ++s) {
      const int route = tok * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
        const P ev = reinterpret_cast<const P*>(
            expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[vc];
        const float w = route_weights[route];
#pragma unroll
        for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
      }
    }
    P sv;
    if (add_p != nullptr) {
      const P bv = add_p[g];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        sv.data[k] = downcast_s<nv_bfloat16>(
            upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
    }
    const int owner = vc / kSlice;
    const int sub = vc - owner * kSlice;
    P* dst = reinterpret_cast<P*>(
        reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
    st_vec128_wt(dst + sub, sv);
  }
  w9g_barrier_f1(sg, self_sg, rank);

  __shared__ P s_red[kSlice];
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  if (lt < kSlice) {
    const int vc = rank * kSlice + lt;
    const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int peer = 0; peer < 8; ++peer) {
      const P pv = ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
    P packed;
#pragma unroll
    for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
    const int g = tok * kVecCols + vc;
    st_vec128_wt(self_s2_rw + g, packed);
    s_red[lt] = packed;
  }
  __syncthreads();
  for (int idx = lt; idx < 560; idx += 256) {
    const int p_off = idx / kSlice;
    const int sub = idx - p_off * kSlice;
    const int peer = (rank + 1 + p_off) & 7;
    const int g = tok * kVecCols + rank * kSlice + sub;
    P* dst = reinterpret_cast<P*>(
        reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
    st_vec128_wt(dst + g, s_red[sub]);
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[8];
  __shared__ float s_inv;
  const float* hp = h_post + static_cast<size_t>(tok) * 4;
  const float* hc = h_comb + static_cast<size_t>(tok) * 16;
  const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
  P hv_reg[3];
  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int vc = lt + j * 256;
    if (vc < kVecCols) {
      const int g = tok * kVecCols + vc;
      const P pv = ld_vec128_cv(self_s2 + g);
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
      const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
      const P u0 = res_p[base + 0 * kVecCols];
      const P u1 = res_p[base + 1 * kVecCols];
      const P u2 = res_p[base + 2 * kVecCols];
      const P u3 = res_p[base + 3 * kVecCols];
      float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float hp_s = hp[s];
        const float c0 = hc[0 * 4 + s];
        const float c1 = hc[1 * 4 + s];
        const float c2 = hc[2 * 4 + s];
        const float c3 = hc[3 * 4 + s];
        const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
              + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
          ov.data[k] = rv;
          if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
        }
        res1_p[base + s * kVecCols] = ov;
      }
      if (do_norm != 0) {
        P hv;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
          hv.data[k] = bfv;
          const float vf = upcast_s(bfv);
          sq += vf * vf;
        }
        hv_reg[j] = hv;
      }
    }
  }
  if (do_norm != 0) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
    if (lane == 0) s_wsq[warp] = sq;
    __syncthreads();
    if (lt == 0) {
      float tot = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += s_wsq[w];
      s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int vc = lt + j * 256;
      if (vc < kVecCols) {
        const P nw = nw_p[vc];
        P out_v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
      }
    }
  }
}

__global__ void __launch_bounds__(256)
w9q_fused_push2s_1pass_2tok256_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int lt = static_cast<int>(threadIdx.x);
  const int sub_grp = lt >> 7;
  const int sub_lt = lt & 127;
  const int sub_warp = sub_lt >> 5;
  const int lane = sub_lt & 31;
  const int g_blk = static_cast<int>(gridDim.x);
  const int n_rounds = (M + 2 * g_blk - 1) / (2 * g_blk);
  const size_t off = base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  for (int rd = 0; rd < n_rounds; ++rd) {
    const int tok = rd * 2 * g_blk + sub_grp * g_blk + static_cast<int>(blockIdx.x);
    if (tok < M) {
      const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int vc = sub_lt + j * 128;
        const int g = tok * kVecCols + vc;
        float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int s = 0; s < topk; ++s) {
          const int route = tok * topk + s;
          const int32_t r = route_rows[route];
          if (r >= 0) {
            const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
            const P ev = reinterpret_cast<const P*>(
                expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[vc];
            const float w = route_weights[route];
#pragma unroll
            for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
          }
        }
        P sv;
        if (add_p != nullptr) {
          const P bv = add_p[g];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            sv.data[k] = downcast_s<nv_bfloat16>(
                upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
          }
        } else {
#pragma unroll
          for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
        }
        const int owner = vc / kSlice;
        const int sub = vc - owner * kSlice;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
        st_vec128_wt(dst + sub, sv);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  __shared__ P s_red[2][kSlice];
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  for (int rd = 0; rd < n_rounds; ++rd) {
    const int tok = rd * 2 * g_blk + sub_grp * g_blk + static_cast<int>(blockIdx.x);
    if (tok < M && sub_lt < kSlice) {
      const int vc = rank * kSlice + sub_lt;
      const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + sub_lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      const int g = tok * kVecCols + vc;
      st_vec128_wt(self_s2_rw + g, packed);
      s_red[sub_grp][sub_lt] = packed;
    }
    __syncthreads();
    if (tok < M) {
      for (int idx = sub_lt; idx < 560; idx += 128) {
        const int p_off = idx / kSlice;
        const int sub = idx - p_off * kSlice;
        const int peer = (rank + 1 + p_off) & 7;
        const int g = tok * kVecCols + rank * kSlice + sub;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
        st_vec128_wt(dst + g, s_red[sub_grp][sub]);
      }
    }
    if (n_rounds > 1) __syncthreads();
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[2][4];
  __shared__ float s_inv[2];

  for (int rd = 0; rd < n_rounds; ++rd) {
    const int tok = rd * 2 * g_blk + sub_grp * g_blk + static_cast<int>(blockIdx.x);
    P hv_reg[5];
    float sq = 0.0f;
    if (tok < M) {
      const float* hp = h_post + static_cast<size_t>(tok) * 4;
      const float* hc = h_comb + static_cast<size_t>(tok) * 16;
      const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int vc = sub_lt + j * 128;
        const int g = tok * kVecCols + vc;
        const P pv = ld_vec128_cv(self_s2 + g);
        float acc[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
        const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
        const P u0 = res_p[base + 0 * kVecCols];
        const P u1 = res_p[base + 1 * kVecCols];
        const P u2 = res_p[base + 2 * kVecCols];
        const P u3 = res_p[base + 3 * kVecCols];
        float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const float hp_s = hp[s];
          const float c0 = hc[0 * 4 + s];
          const float c1 = hc[1 * 4 + s];
          const float c2 = hc[2 * 4 + s];
          const float c3 = hc[3 * 4 + s];
          const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
          P ov;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
                hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
                + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
            ov.data[k] = rv;
            if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
          }
          res1_p[base + s * kVecCols] = ov;
        }
        if (do_norm != 0) {
          P hv;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
            hv.data[k] = bfv;
            const float vf = upcast_s(bfv);
            sq += vf * vf;
          }
          hv_reg[j] = hv;
        }
      }
    }
    if (do_norm != 0) {
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) s_wsq[sub_grp][sub_warp] = sq;
      __syncthreads();
      if (sub_lt == 0) {
        const float tot = s_wsq[sub_grp][0] + s_wsq[sub_grp][1] + s_wsq[sub_grp][2] + s_wsq[sub_grp][3];
        s_inv[sub_grp] = rsqrtf(tot * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      if (tok < M) {
        const float inv = s_inv[sub_grp];
#pragma unroll
        for (int j = 0; j < 5; ++j) {
          const int vc = sub_lt + j * 128;
          const P nw = nw_p[vc];
          P out_v;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
          }
          norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
        }
      }
    }
  }
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9l_fused_push2s_1pass_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ raw_input,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  static_assert(BlockThreads == 128, "w9l_fused_push2s_1pass requires 128 threads (5 uint4/thr = 640 vecs)");
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;  // 640 / 8 ranks = 80 uint4 per rank per row
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  // Stage 0 (Same-Block tok ownership, ALL 128 threads active across 7*80=560 vecs/row!):
  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += static_cast<int>(gridDim.x)) {
    const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
    for (int idx = lt; idx < 560; idx += 128) {
      const int p_off = idx / kSlice;        // 0..6
      const int sub = idx - p_off * kSlice;  // 0..79
      const int owner = (rank + 1 + p_off) & 7;
      const int vc = owner * kSlice + sub;
      const int g = tok * kVecCols + vc;
      P sv = raw_p[g];
      if (add_p != nullptr) {
        const P av = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
        }
      }
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
      st_vec128_wt(dst + sub, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 1 (Same-Block tok ownership: reduce own 80-vec slice & push to all 8 ranks' rs_off):
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  if (lt < kSlice) {
    const int vc = rank * kSlice + lt;
    for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += static_cast<int>(gridDim.x)) {
      const int g = tok * kVecCols + vc;
      P sv = raw_p[g];
      if (add_p != nullptr) {
        const P av = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(upcast_s(sv.data[k]) + upcast_s(av.data[k]));
        }
      }
      const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = (peer == rank)
            ? sv
            : ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      st_vec128_wt(self_s2_rw + g, packed);
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
        st_vec128_wt(dst + g, packed);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 2 (Same-Block tok ownership: 100% coherent whole-row 1-pass mHC + RMSNorm in registers!)
  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[4];
  __shared__ float s_inv;

  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += static_cast<int>(gridDim.x)) {
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
    P hv_reg[5];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int vc = lt + j * 128;
      const int g = tok * kVecCols + vc;
      const P pv = ld_vec128_cv(self_s2 + g);
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
      const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
      const P u0 = res_p[base + 0 * kVecCols];
      const P u1 = res_p[base + 1 * kVecCols];
      const P u2 = res_p[base + 2 * kVecCols];
      const P u3 = res_p[base + 3 * kVecCols];
      float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float hp_s = hp[s];
        const float c0 = hc[0 * 4 + s];
        const float c1 = hc[1 * 4 + s];
        const float c2 = hc[2 * 4 + s];
        const float c3 = hc[3 * 4 + s];
        const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
              + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
          ov.data[k] = rv;
          if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
        }
        res1_p[base + s * kVecCols] = ov;
      }
      if (do_norm != 0) {
        P hv;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
          hv.data[k] = bfv;
          const float vf = upcast_s(bfv);
          sq += vf * vf;
        }
        hv_reg[j] = hv;
      }
    }
    if (do_norm != 0) {
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) s_wsq[warp] = sq;
      __syncthreads();
      if (lt == 0) {
        const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
        s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      const float inv = s_inv;
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int vc = lt + j * 128;
        const P nw = nw_p[vc];
        P out_v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
      }
    }
  }
}

template <int BlockThreads>
__global__ void __launch_bounds__(BlockThreads)
w9l_fused_push2s_1pass_w4a8_combine_mhc_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const nv_bfloat16* __restrict__ expert_output,
    const int64_t* __restrict__ expert_ids,
    const int32_t* __restrict__ route_rows,
    const float* __restrict__ route_weights,
    const nv_bfloat16* __restrict__ opt_addend,
    const nv_bfloat16* __restrict__ residual,
    const float* __restrict__ h_post,
    const float* __restrict__ h_comb,
    const float* __restrict__ h_pre,
    nv_bfloat16* __restrict__ res1_out,
    nv_bfloat16* __restrict__ norm_out,
    const nv_bfloat16* __restrict__ norm_w,
    int rank,
    int M,
    int topk,
    int first_expert,
    int capacity,
    int do_norm,
    float eps,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  static_assert(BlockThreads == 128, "w9l_fused_push2s_1pass_w4a8 requires 128 threads");
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr) ? reinterpret_cast<const P*>(opt_addend) : nullptr;

  // Stage 0 (Same-Block tok ownership, ALL 128 threads x 5 = 640 vecs/row = zero idle threads!):
  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += static_cast<int>(gridDim.x)) {
    const size_t tok_s1_rank = (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int vc = lt + j * 128;
      const int g = tok * kVecCols + vc;
      float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int s = 0; s < topk; ++s) {
        const int route = tok * topk + s;
        const int32_t r = route_rows[route];
        if (r >= 0) {
          const int64_t exp_idx = expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) + static_cast<int64_t>(r)) * 5120)[vc];
          const float w = route_weights[route];
#pragma unroll
          for (int k = 0; k < 8; ++k) comb[k] += upcast_s(ev.data[k]) * w;
        }
      }
      P sv;
      if (add_p != nullptr) {
        const P bv = add_p[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          sv.data[k] = downcast_s<nv_bfloat16>(
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) + upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
      }
      const int owner = vc / kSlice;
      const int sub = vc - owner * kSlice;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) + off) + tok_s1_rank;
      st_vec128_wt(dst + sub, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 1 (Same-Block tok ownership):
  const P* self_s1 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + off);
  P* self_s2_rw = reinterpret_cast<P*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + rs_off);
  if (lt < kSlice) {
    const int vc = rank * kSlice + lt;
    for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += static_cast<int>(gridDim.x)) {
      const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int peer = 0; peer < 8; ++peer) {
        const P pv = ld_vec128_cv(self_s1 + tok_s1 + static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k) packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      const int g = tok * kVecCols + vc;
      st_vec128_wt(self_s2_rw + g, packed);
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) + rs_off);
        st_vec128_wt(dst + g, packed);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 2 (Same-Block tok ownership: 100% coherent whole-row 1-pass mHC + RMSNorm in registers!)
  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[4];
  __shared__ float s_inv;

  for (int tok = static_cast<int>(blockIdx.x); tok < M; tok += static_cast<int>(gridDim.x)) {
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap = (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
    P hv_reg[5];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int vc = lt + j * 128;
      const int g = tok * kVecCols + vc;
      const P pv = ld_vec128_cv(self_s2 + g);
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(pv.data[k]);
      const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
      const P u0 = res_p[base + 0 * kVecCols];
      const P u1 = res_p[base + 1 * kVecCols];
      const P u2 = res_p[base + 2 * kVecCols];
      const P u3 = res_p[base + 3 * kVecCols];
      float hpre[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float hp_s = hp[s];
        const float c0 = hc[0 * 4 + s];
        const float c1 = hc[1 * 4 + s];
        const float c2 = hc[2 * 4 + s];
        const float c3 = hc[3 * 4 + s];
        const float ap_s = (do_norm != 0) ? ap[s] : 0.0f;
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) + c1 * upcast_s(u1.data[k])
              + c2 * upcast_s(u2.data[k]) + c3 * upcast_s(u3.data[k]));
          ov.data[k] = rv;
          if (do_norm != 0) hpre[k] += upcast_s(rv) * ap_s;
        }
        res1_p[base + s * kVecCols] = ov;
      }
      if (do_norm != 0) {
        P hv;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const nv_bfloat16 bfv = downcast_s<nv_bfloat16>(hpre[k]);
          hv.data[k] = bfv;
          const float vf = upcast_s(bfv);
          sq += vf * vf;
        }
        hv_reg[j] = hv;
      }
    }
    if (do_norm != 0) {
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
      if (lane == 0) s_wsq[warp] = sq;
      __syncthreads();
      if (lt == 0) {
        const float tot = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3];
        s_inv = rsqrtf(tot * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      const float inv = s_inv;
#pragma unroll
      for (int j = 0; j < 5; ++j) {
        const int vc = lt + j * 128;
        const P nw = nw_p[vc];
        P out_v;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
      }
    }
  }
}

__global__ void w9i_push1s_ag_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const uint4* __restrict__ raw_input,
    uint4* __restrict__ output,
    int rank,
    int vecs_per_rank,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const size_t vpr = static_cast<size_t>(vecs_per_rank);
  for (int i = tid; i < vecs_per_rank; i += stride) {
    const uint4 v = raw_input[i];
    output[static_cast<size_t>(rank) * vpr + i] = v;
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int dst_peer = (rank + p) & 7;
      uint4* dst = reinterpret_cast<uint4*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[dst_peer])) + byte_off) +
          static_cast<size_t>(rank) * vpr;
      st_vec128_wt(dst + i, v);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);
  const uint4* local_base = reinterpret_cast<const uint4*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  for (int p = 1; p < 8; ++p) {
    const int src_peer = (rank + p) & 7;
    const uint4* src = local_base + static_cast<size_t>(src_peer) * vpr;
    uint4* dst = output + static_cast<size_t>(src_peer) * vpr;
    for (int i = tid; i < vecs_per_rank; i += stride) {
      dst[i] = ld_vec128_cv(src + i);
    }
  }
}

// Wave 10B: 1-Kernel Fused i32->u16 Pack + 1-Barrier Push1s IPC AllGather + u16->i32 Unpack!
__device__ __forceinline__ uint4 w10b_pack_2x_i4_to_u16x8(const int4 a, const int4 b) {
  auto p2 = [](int32_t x, int32_t y) -> uint32_t {
    const uint32_t ux = (x < 0) ? 0xFFFFu : static_cast<uint32_t>(x & 0xFFFF);
    const uint32_t uy = (y < 0) ? 0xFFFFu : static_cast<uint32_t>(y & 0xFFFF);
    return ux | (uy << 16);
  };
  return make_uint4(p2(a.x, a.y), p2(a.z, a.w), p2(b.x, b.y), p2(b.z, b.w));
}

__device__ __forceinline__ void w10b_unpack_u16x8_to_2x_i4(const uint4 v, int4& a, int4& b) {
  auto u16_i32 = [](uint32_t u) -> int32_t {
    return (u == 0xFFFFu) ? -1 : static_cast<int32_t>(u);
  };
  a = make_int4(u16_i32(v.x & 0xFFFFu), u16_i32(v.x >> 16),
                u16_i32(v.y & 0xFFFFu), u16_i32(v.y >> 16));
  b = make_int4(u16_i32(v.z & 0xFFFFu), u16_i32(v.z >> 16),
                u16_i32(v.w & 0xFFFFu), u16_i32(v.w >> 16));
}

__global__ void w10b_push1s_ag_i32_u16_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const int4* __restrict__ raw_i32,
    int4* __restrict__ out_i32,
    int rank,
    int vecs_u16_per_rank,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const size_t vpr = static_cast<size_t>(vecs_u16_per_rank);
  const size_t out_i4_pr = vpr << 1;
  int4* self_out = out_i32 + static_cast<size_t>(rank) * out_i4_pr;
  for (int i = tid; i < vecs_u16_per_rank; i += stride) {
    const int4 a = raw_i32[static_cast<size_t>(i) * 2];
    const int4 b = raw_i32[static_cast<size_t>(i) * 2 + 1];
    self_out[static_cast<size_t>(i) * 2] = a;
    self_out[static_cast<size_t>(i) * 2 + 1] = b;
    const uint4 pk = w10b_pack_2x_i4_to_u16x8(a, b);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int dst_peer = (rank + p) & 7;
      uint4* dst = reinterpret_cast<uint4*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[dst_peer])) + byte_off) +
          static_cast<size_t>(rank) * vpr;
      st_vec128_wt(dst + i, pk);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);
  const uint4* local_base = reinterpret_cast<const uint4*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  for (int p = 1; p < 8; ++p) {
    const int src_peer = (rank + p) & 7;
    const uint4* src = local_base + static_cast<size_t>(src_peer) * vpr;
    int4* dst = out_i32 + static_cast<size_t>(src_peer) * out_i4_pr;
    for (int i = tid; i < vecs_u16_per_rank; i += stride) {
      int4 a, b;
      w10b_unpack_u16x8_to_2x_i4(ld_vec128_cv(src + i), a, b);
      dst[static_cast<size_t>(i) * 2] = a;
      dst[static_cast<size_t>(i) * 2 + 1] = b;
    }
  }
}

// Wave 9H: 100% Coherent PullAG_CV (ld_vec128_cv + __threadfence_system(), 60 blocks >=4KB,
// handles up to slot_stride_bytes/rank = 8-16MB/rank = 6,400-12,800 prefill tokens with ZERO MCCL!)
__global__ void w9h_ag_cv_1stage_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const uint4* __restrict__ raw_input,
    uint4* __restrict__ output,
    int rank,
    int vecs_per_rank,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const size_t vpr = static_cast<size_t>(vecs_per_rank);
  uint4* self_buf = reinterpret_cast<uint4*>(
      reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[rank])) + byte_off);
  for (int i = tid; i < vecs_per_rank; i += stride) {
    const uint4 v = raw_input[i];
    st_vec128_wt(self_buf + i, v);
    output[static_cast<size_t>(rank) * vpr + i] = v;
  }
  w9g_barrier_f1(sg, self_sg, rank);
  for (int p = 1; p < 8; ++p) {
    const int src_peer = (rank + p) & 7;
    const uint4* src = reinterpret_cast<const uint4*>(
        reinterpret_cast<const char*>(_dp->ptrs[src_peer]) + byte_off);
    uint4* dst = output + static_cast<size_t>(src_peer) * vpr;
    for (int i = tid; i < vecs_per_rank; i += stride) {
      dst[i] = ld_vec128_cv(src + i);
    }
  }
}

__global__ void __launch_bounds__(32, 1)
w9f_push_ag_argmax_1barrier_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const uint4* __restrict__ packed_in,
    int64_t* __restrict__ prev_out,
    int64_t* __restrict__ tokens_out,
    int rank,
    int B,
    int n_spec,
    int step_col,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const int lane = static_cast<int>(threadIdx.x);
  if (lane < B) {
    const uint4 v = packed_in[lane];
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int dst_peer = (rank + p) & 7;
      uint4* dst = reinterpret_cast<uint4*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[dst_peer])) + byte_off);
      st_vec128_wt(dst + rank * B + lane, v);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);
  const uint4* local_base = reinterpret_cast<const uint4*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  for (int b = 0; b < B; ++b) {
    float best_v = -INFINITY;
    int32_t best_i = 0;
    if (lane < 8) {
      const uint4 v = (lane == rank) ? packed_in[b] : ld_vec128_cv(local_base + lane * B + b);
      best_v = __int_as_float(static_cast<int32_t>(v.x));
      best_i = static_cast<int32_t>(v.y);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
      const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }
    if (lane == 0) {
      const int64_t winner = static_cast<int64_t>(best_i);
      if (prev_out != nullptr) prev_out[b] = winner;
      tokens_out[static_cast<int64_t>(b) * n_spec + step_col] = winner;
    }
  }
}

template <typename T>
__global__ void w9f_push_reducescatter_1stage_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const T* __restrict__ raw_input,
    T* __restrict__ output,
    int rank,
    int slice_vecs,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  const size_t sv = static_cast<size_t>(slice_vecs);

  for (int i = tid; i < slice_vecs; i += stride) {
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int dst_peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
          reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[dst_peer])) + byte_off);
      st_vec128_wt(dst + static_cast<size_t>(rank) * sv + i,
                   raw_p[static_cast<size_t>(dst_peer) * sv + i]);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  const P* local_base = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);
  P* out_p = reinterpret_cast<P*>(output);
  for (int i = tid; i < slice_vecs; i += stride) {
    A acc = upcast(raw_p[static_cast<size_t>(rank) * sv + i]);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int src_peer = (rank + p) & 7;
      const P pv = ld_vec128_cv(local_base + static_cast<size_t>(src_peer) * sv + i);
      packed_assign_add(acc, upcast(pv));
    }
    out_p[i] = downcast<P>(acc);
  }
}

// Wave 9H: Large-prefill chunked PushRS (handles up to 12,800 tokens with ZERO MCCL!)
template <typename T>
__global__ void w9h_chunked_push_rs_kernel(
    const RankData* __restrict__ _dp,
    RankSignals sg,
    Signal* self_sg,
    const T* __restrict__ raw_input,
    T* __restrict__ output,
    int rank,
    int slice_vecs,
    int max_chunk_vecs,
    size_t base_slot_bytes,
    size_t slot_stride_bytes,
    uint32_t slot_id) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
  const P* raw_p = reinterpret_cast<const P*>(raw_input);
  P* out_p = reinterpret_cast<P*>(output);
  const size_t sv = static_cast<size_t>(slice_vecs);
  const P* local_base = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + byte_off);

  for (int base = 0; base < slice_vecs; base += max_chunk_vecs) {
    const int cnt = min(max_chunk_vecs, slice_vecs - base);
    const size_t cv = static_cast<size_t>(cnt);
    for (int i = tid; i < cnt; i += stride) {
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int dst_peer = (rank + p) & 7;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[dst_peer])) + byte_off);
        st_vec128_wt(dst + static_cast<size_t>(rank) * cv + i,
                     raw_p[static_cast<size_t>(dst_peer) * sv + base + i]);
      }
    }
    w9g_barrier_f1(sg, self_sg, rank);
    for (int i = tid; i < cnt; i += stride) {
      A acc = upcast(raw_p[static_cast<size_t>(rank) * sv + base + i]);
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int src_peer = (rank + p) & 7;
        const P pv = ld_vec128_cv(local_base + static_cast<size_t>(src_peer) * cv + i);
        packed_assign_add(acc, upcast(pv));
      }
      out_p[base + i] = downcast<P>(acc);
    }
    if (base + max_chunk_vecs < slice_vecs) {
      w9g_barrier_f1(sg, self_sg, rank);
    }
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(kMaxThreadsPerBlock, 1)
    cross_device_reduce_2stage(RankData* _dp,
                               RankSignals sg,
                               Signal* self_sg,
                               T* __restrict__ result,
                               int rank,
                               int size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  int part = size / ngpus;
  int start = rank * part;
  int end = rank == ngpus - 1 ? size : start + part;
  int largest_part = part + size % ngpus;
  const P* ptrs[ngpus];
  P* tmps[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    int target = (rank + i) % ngpus;
    ptrs[i] = (const P*)_dp->ptrs[target];
    tmps[i] = get_tmp_buf<P>(sg.signals[target]);
  }
  auto tmp_out = tmps[0];
  barrier_at_start<ngpus>(sg, self_sg, rank);

  // stage 1: reduce scatter
  for (int idx = start + tid; idx < end; idx += stride) {
    tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
  }
  barrier_at_end<ngpus>(sg, self_sg, rank);

  // stage 2: allgather. Note: it's important to match the tid between
  // the two stages, because visibility across devices is only guaranteed
  // between threads that have the same tid. If thread i computes the sum of
  // start + i in the first stage, then thread i also gathers start + i from
  // all ranks.

  for (int idx = tid; idx < largest_part; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; i++) {
      int gather_from_rank = ((rank + i) % ngpus);
      if (gather_from_rank == ngpus - 1 || idx < part) {
        int dst_idx = gather_from_rank * part + idx;
        ((P*)result)[dst_idx] = tmps[i][idx];
      }
    }
  }
}

using IPC_KEY = std::array<uint8_t, sizeof(cudaIpcMemHandle_t)>;
static_assert(sizeof(IPC_KEY) == sizeof(cudaIpcMemHandle_t));
static_assert(alignof(IPC_KEY) == alignof(cudaIpcMemHandle_t));

class CustomAllreduce {
 public:
  int rank_;
  int world_size_;
  // Full NVLink or xGMI connection between GPUs.
  bool fully_connected_;
  // 0 selects the size heuristic, 1 forces one-stage, 2 forces two-stage.
  int algorithm_;
  uint32_t fused_slot_seq_ = 0;

  RankSignals sg_;
  // Stores a map from a pointer to its peer pointers from all ranks.
  std::unordered_map<void*, RankData*> buffers_;
  Signal* self_sg_;

  // Stores rank data from all ranks. This is mainly for cuda graph purposes.
  // For cuda graph to work, all kernel arguments must be fixed during graph
  // capture time. However, the peer pointers are not known during graph
  // capture time. Therefore, during capture, we increment the rank data
  // pointer and use that as the argument to the kernel. The kernel arguments
  // are stored in graph_unreg_buffers_. The actual peer pointers will be
  // filled in at the memory pointed to by the pointers in
  // graph_unreg_buffers_ when the IPC handles are exchanged between ranks.
  //
  // The overall process looks like this:
  // 1. Graph capture.
  // 2. Each rank obtains the IPC handles for each addresses used during cuda
  // graph capture using get_graph_buffer_ipc_meta.
  // 3. (In Python) all gather the IPC handles.
  // 4. Obtain the peer pointers by opening the IPC handles, and store them in
  // the rank data array at corresponding positions.
  RankData *d_rank_data_base_, *d_rank_data_end_;
  std::vector<void*> graph_unreg_buffers_;
  // a map from IPC handles to opened IPC pointers
  std::map<IPC_KEY, char*> ipc_handles_;
  float* mhc_psq_ = nullptr;
  uint32_t* markov_part_vals_ = nullptr;
  int32_t* markov_part_idxs_ = nullptr;
  int mp_count_ = defaultBlockLimit;

  /**
   * Signals are an array of ipc-enabled buffers from all ranks.
   * For each of the buffer, the layout is as follows:
   * | -- sizeof(Signal) -- | ------ a few MB ----- |
   * The first section is for allreduce synchronization, and the second
   * section is for storing the intermediate results required by some
   * allreduce algos.
   *
   * Note: this class does not own any device memory. Any required buffers
   * are passed in from the constructor.
   */
  CustomAllreduce(Signal** signals,
                  void* rank_data,
                  size_t rank_data_sz,
                  int rank,
                  int world_size,
                  bool fully_connected = true)
      : rank_(rank),
        world_size_(world_size),
        fully_connected_(fully_connected),
        algorithm_(0),
        self_sg_(signals[rank]),
        d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
        d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData)),
        mp_count_(get_device_mp_count()) {
    for (int i = 0; i < world_size_; i++) {
      sg_.signals[i] = signals[i];
    }
    // W6K-1: 4096 u32s = [0..2047] 4 slots x 512 psq (supports up to 24*20=480 chunks!) + [2048..2431] done_cnt
    CUDACHECK(cudaMalloc(&mhc_psq_, 16384 * sizeof(float)));
    CUDACHECK(cudaMemset(mhc_psq_, 0, 16384 * sizeof(float)));
    CUDACHECK(cudaMalloc(&markov_part_vals_, 16 * 64 * sizeof(uint32_t)));
    CUDACHECK(cudaMalloc(&markov_part_idxs_, 16 * 64 * sizeof(int32_t)));
  }

  char* open_ipc_handle(const void* ipc_handle) {
    auto [it, new_handle] =
        ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
    if (new_handle) {
      char* ipc_ptr;
      CUDACHECK(cudaIpcOpenMemHandle((void**)&ipc_ptr,
                                     *((const cudaIpcMemHandle_t*)ipc_handle),
                                     cudaIpcMemLazyEnablePeerAccess));
      it->second = ipc_ptr;
    }
    return it->second;
  }

  void set_algorithm(int algorithm) { algorithm_ = algorithm; }

  std::pair<std::string, std::vector<int64_t>> get_graph_buffer_ipc_meta() {
    auto num_buffers = graph_unreg_buffers_.size();
    auto handle_sz = sizeof(cudaIpcMemHandle_t);
    std::string handles(handle_sz * num_buffers, static_cast<char>(0));
    std::vector<int64_t> offsets(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto ptr = graph_unreg_buffers_[i];
      void* base_ptr;
      // note: must share the base address of each allocation, or we get wrong
      // address
      if (cuPointerGetAttribute(
              &base_ptr, rangeStartAddrAttr, (CUdeviceptr)ptr) != CUDA_SUCCESS)
        throw std::runtime_error("failed to get pointer attr");
      CUDACHECK(cudaIpcGetMemHandle(
          (cudaIpcMemHandle_t*)&handles[i * handle_sz], base_ptr));
      offsets[i] = ((char*)ptr) - ((char*)base_ptr);
    }
    return std::make_pair(handles, offsets);
  }

  void check_rank_data_capacity(size_t num = 1) {
    if (d_rank_data_base_ + num > d_rank_data_end_)
      throw std::runtime_error(
          "Rank data buffer is overflowed by " +
          std::to_string(d_rank_data_base_ + num - d_rank_data_end_));
  }

  /**
   * Register already-shared IPC pointers.
   */
  void register_buffer(void** ptrs) {
    check_rank_data_capacity();
    RankData data;
    for (int i = 0; i < world_size_; i++) {
      data.ptrs[i] = ptrs[i];
    }
    auto d_data = d_rank_data_base_++;
    CUDACHECK(
        cudaMemcpy(d_data, &data, sizeof(RankData), cudaMemcpyHostToDevice));
    buffers_[ptrs[rank_]] = d_data;
  }

  // Note: when registering graph buffers, we intentionally choose to not
  // deduplicate the addresses. That means if the allocator reuses some
  // addresses, they will be registered again. This is to account for the
  // remote possibility of different allocation patterns between ranks. For
  // example, rank 1 may get the same input address for the second allreduce,
  // but rank 2 got a different address. IPC handles have internal reference
  // counting mechanism so overhead should be small.
  void register_graph_buffers(
      const std::vector<std::string>& handles,
      const std::vector<std::vector<int64_t>>& offsets) {
    auto num_buffers = graph_unreg_buffers_.size();
    check_rank_data_capacity(num_buffers);
    std::vector<RankData> rank_data(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto self_ptr = graph_unreg_buffers_[i];
      auto& rd = rank_data[i];
      for (int j = 0; j < world_size_; j++) {
        if (j != rank_) {
          char* handle =
              open_ipc_handle(&handles[j][i * sizeof(cudaIpcMemHandle_t)]);
          handle += offsets[j][i];
          rd.ptrs[j] = handle;
        } else {
          rd.ptrs[j] = self_ptr;
        }
      }
    }
    CUDACHECK(cudaMemcpy(d_rank_data_base_,
                         rank_data.data(),
                         sizeof(RankData) * num_buffers,
                         cudaMemcpyHostToDevice));
    d_rank_data_base_ += num_buffers;
    graph_unreg_buffers_.clear();
  }

  /**
   * Performs allreduce, assuming input has already been registered.
   *
   * Block and grid default configs are results after careful grid search.
   * Using 36 blocks give the best or close to the best runtime on the devices
   * I tried: A100, A10, A30, T4, V100. You'll notice that NCCL kernels also
   * only take a small amount of SMs. Not quite sure the underlying reason,
   * but my guess is that too many SMs will cause contention on NVLink bus.
   */
  static int get_custom_flush_mode() {
    static const int flush_mode = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_FLUSH_MODE");
      int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 2;
      if (v == 5) v = 3;  // Upgrade unsafe device-only fence (5) to system fence (3)
      return (v >= 0 && v <= 4) ? v : 2;
    }();
    return flush_mode;
  }

  static int get_custom_small_threads() {
    static const int small_threads = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_THREADS");
      int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 256;
      return (v == 32 || v == 64 || v == 128 || v == 256 || v == 512) ? v : 256;
    }();
    return small_threads;
  }

  template <typename Fn>
  static void dispatch_flush_mode(int fm, Fn&& fn) {
    switch (fm) {
      case 0: fn(std::integral_constant<int, 0>{}); break;
      case 1: fn(std::integral_constant<int, 1>{}); break;
      case 3:
      case 5: fn(std::integral_constant<int, 3>{}); break;
      case 4: fn(std::integral_constant<int, 4>{}); break;
      default: fn(std::integral_constant<int, 2>{}); break;
    }
  }

  template <typename T>
  void allreduce_fused_1barrier(cudaStream_t stream,
                                const T* raw_input,
                                T* output,
                                void* registered_base,
                                size_t registered_bytes,
                                int size,
                                int threads = 512,
                                int block_limit = -1) {
    if (block_limit <= 0) block_limit = mp_count_;
    auto d = packed_t<T>::P::size;
    if (size % d != 0) {
      throw std::runtime_error("fused 1barrier AR requires 16B alignment");
    }
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("registered_base not found for fused 1barrier AR");
    }
    RankData* ptrs = reg_it->second;
    size /= d;
    auto bytes = static_cast<size_t>(size) * sizeof(typename packed_t<T>::P);
    static const size_t small_max_bytes = []() -> size_t {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BYTES");
      return (e != nullptr && e[0] != '\0') ? static_cast<size_t>(std::stoull(e)) : size_t{65536};
    }();
    const int small_threads = get_custom_small_threads();
    if (bytes <= small_max_bytes && threads > small_threads) {
      threads = small_threads;
    }
    static const int small_max_blocks = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BLOCKS");
      return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    int eff_block_limit = block_limit;
    if (small_max_blocks > 0 && bytes <= small_max_bytes) {
      eff_block_limit = std::min(kMaxBlocks, small_max_blocks);
    }
    int blocks = std::min(eff_block_limit, std::max(1, (size + threads - 1) / threads));
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = registered_bytes / 8;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      switch (world_size_) {
        case 2:
          cross_device_reduce_1stage_fused_1barrier<T, 2, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, output, rank_, size,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 4:
          cross_device_reduce_1stage_fused_1barrier<T, 4, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, output, rank_, size,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 8:
          cross_device_reduce_1stage_fused_1barrier<T, 8, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, output, rank_, size,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        default:
          throw std::runtime_error("unsupported world_size for fused 1barrier AR");
      }
    });
  }

  template <typename T>
  void allreduce(cudaStream_t stream,
                 T* input,
                 T* output,
                 int size,
                 int threads = 512,
                 int block_limit = -1) {
    if (block_limit <= 0) block_limit = mp_count_;
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error(
          "custom allreduce currently requires input length to be multiple "
          "of " +
          std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " +
                               std::to_string(kMaxBlocks) + ". Got " +
                               std::to_string(block_limit));

    RankData* ptrs;
    auto reg_it = buffers_.find(input);
    if (reg_it != buffers_.end()) {
      ptrs = reg_it->second;
    } else {
      cudaStreamCaptureStatus status;
      CUDACHECK(cudaStreamIsCapturing(stream, &status));
      if (status == cudaStreamCaptureStatusActive) {
        ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
        graph_unreg_buffers_.push_back(input);
      } else {
        throw std::runtime_error(
            "buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(input)) +
            " is not registered!");
      }
    }

    size /= d;
    auto bytes = size * sizeof(typename packed_t<T>::P);
    // Wave 5B-3: use smaller thread count for <=256KB payloads to double SM/MTLink block parallelism.
    const int small_threads = get_custom_small_threads();
    if (bytes <= 256 * 1024 && threads > small_threads) {
      threads = small_threads;
    }
    int blocks = std::min(block_limit, (size + threads - 1) / threads);

    // Check environment variable once
    const char* env_algo = std::getenv("VLLM_CUSTOM_ALLREDUCE_ALGO");
    bool force_1stage = false;
    bool force_2stage = false;
    if (env_algo != nullptr) {
      if (std::strcmp(env_algo, "1stage") == 0 ||
          std::strcmp(env_algo, "oneshot") == 0) {
        force_1stage = true;
      } else if (std::strcmp(env_algo, "2stage") == 0 ||
                 std::strcmp(env_algo, "twoshot") == 0) {
        force_2stage = true;
      } else {
        throw std::runtime_error(
            "Invalid VLLM_CUSTOM_ALLREDUCE_ALGO: " + std::string(env_algo) +
            ". Valid values: 1stage, oneshot, 2stage, twoshot");
      }
    }
    // The validated MUSA implementation uses size-based dispatch for FP32.
    // Its algorithm selector applies to reduced-precision kernels only.
    // Forcing a different FP32 reduction order changes residual/HC values.
    if (!force_1stage && !force_2stage && !std::is_same<T, float>::value) {
      if (algorithm_ == 1) {
        force_1stage = true;
      } else if (algorithm_ == 2) {
        force_2stage = true;
      }
    }

#define KL(ngpus, name)                           \
  name<T, ngpus><<<blocks, threads, 0, stream>>>( \
      ptrs, sg_, self_sg_, output, rank_, size);
#define REDUCE_CASE(ngpus)                              \
  case ngpus: {                                         \
    if (force_1stage) {                                 \
      KL(ngpus, cross_device_reduce_1stage);            \
    } else if (force_2stage) {                          \
      KL(ngpus, cross_device_reduce_2stage);            \
    } else {                                            \
      if (world_size_ == 2) {                           \
        KL(ngpus, cross_device_reduce_1stage);          \
      } else if (fully_connected_) {                    \
        if ((world_size_ <= 4 && bytes < 512 * 1024) || \
            (world_size_ <= 8 && bytes < 256 * 1024)) { \
          KL(ngpus, cross_device_reduce_1stage);        \
        } else {                                        \
          KL(ngpus, cross_device_reduce_2stage);        \
        }                                               \
      }                                                 \
    }                                                   \
    break;                                              \
  }

    switch (world_size_) {
      REDUCE_CASE(2)
      REDUCE_CASE(4)
      REDUCE_CASE(6)
      REDUCE_CASE(8)
      default:
        throw std::runtime_error(
            "custom allreduce only supports num gpus in (2,4,6,8). Actual "
            "num "
            "gpus = " +
            std::to_string(world_size_));
    }
#undef REDUCE_CASE
#undef KL
  }

  void allgather(cudaStream_t stream,
                 void* input,
                 void* output,
                 int64_t bytes_per_rank,
                 int threads = 512,
                 int block_limit = -1) {
    if (block_limit <= 0) block_limit = mp_count_;
    if (bytes_per_rank <= 0 || bytes_per_rank % 16 != 0) {
      throw std::runtime_error(
          "custom allgather requires positive 16-byte-aligned payload");
    }
    if (block_limit > kMaxBlocks) {
      throw std::runtime_error("max supported block limit is " +
                               std::to_string(kMaxBlocks));
    }
    RankData* ptrs;
    auto reg_it = buffers_.find(input);
    if (reg_it != buffers_.end()) {
      ptrs = reg_it->second;
    } else {
      cudaStreamCaptureStatus status;
      CUDACHECK(cudaStreamIsCapturing(stream, &status));
      if (status == cudaStreamCaptureStatusActive) {
        ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
        graph_unreg_buffers_.push_back(input);
      } else {
        throw std::runtime_error(
            "buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(input)) +
            " is not registered!");
      }
    }
    const int vecs_per_rank = static_cast<int>(bytes_per_rank / 16);
    const int blocks =
        std::min(block_limit, std::max(1, (vecs_per_rank + threads - 1) / threads));
#define AG_CASE(ngpus)                                                        case ngpus:                                                                   cross_device_allgather_1stage<ngpus><<<blocks, threads, 0, stream>>>(           ptrs, sg_, self_sg_, reinterpret_cast<uint4*>(output), rank_,               vecs_per_rank);                                                         break;
    switch (world_size_) {
      AG_CASE(2)
      AG_CASE(4)
      AG_CASE(6)
      AG_CASE(8)
      default:
        throw std::runtime_error(
            "custom allgather is only supported for world_size in {2,4,6,8}");
    }
#undef AG_CASE
  }

  // Wave 10B: 1-Kernel Fused i32->u16->i32 Push1s AllGather host launcher (world_size==8).
  bool allgather_topk_u16_fused_1barrier(cudaStream_t stream,
                                         const void* raw_i32,
                                         void* out_i32,
                                         void* registered_base,
                                         size_t registered_bytes,
                                         size_t numel_i32_per_rank) {
    if (world_size_ != 8 || !fully_connected_ || numel_i32_per_rank == 0 ||
        (numel_i32_per_rank & 7u) != 0 || registered_bytes < 8 * 1024 * 1024) {
      return false;
    }
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      return false;
    }
    const size_t vecs_u16 = numel_i32_per_rank >> 3;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = registered_bytes / 8;
    if (static_cast<size_t>(8) * vecs_u16 * 16 > slot_stride_bytes) {
      return false;
    }
    RankData* ptrs = reg_it->second;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    const int pth = (vecs_u16 <= 2048) ? 64 : 256;
    const int pblk = std::min(mp_count_, std::max(1, static_cast<int>((vecs_u16 + pth - 1) / pth)));
    w10b_push1s_ag_i32_u16_kernel<<<pblk, pth, 0, stream>>>(
        ptrs, sg_, self_sg_, reinterpret_cast<const int4*>(raw_i32),
        reinterpret_cast<int4*>(out_i32), rank_, static_cast<int>(vecs_u16),
        base_slot_bytes, slot_stride_bytes, slot_id);
    return true;
  }

  // Wave 5F-2: Zero-copy 1-barrier AllGather host launcher.
  void allgather_fused_1barrier(cudaStream_t stream,
                                const void* raw_input,
                                void* output,
                                void* registered_base,
                                size_t registered_bytes,
                                size_t bytes_per_rank,
                                int threads = 256,
                                int block_limit = -1) {
    if (block_limit <= 0) block_limit = mp_count_;
    if (bytes_per_rank == 0 || bytes_per_rank % 16 != 0) {
      throw std::runtime_error("fused 1barrier AG requires 16B alignment");
    }
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("registered_base not found for fused 1barrier AG");
    }
    RankData* ptrs = reg_it->second;
    const int vecs_per_rank = static_cast<int>(bytes_per_rank / 16);
    const int small_threads = get_custom_small_threads();
    if (bytes_per_rank <= 256 * 1024 && threads > small_threads) {
      threads = small_threads;
    }
    static const int ag_small_max_blocks = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BLOCKS");
      return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    int ag_block_limit = block_limit;
    if (ag_small_max_blocks > 0 && bytes_per_rank <= 65536) {
      ag_block_limit = std::min(kMaxBlocks, ag_small_max_blocks);
    }
    const int blocks =
        std::min(ag_block_limit, std::max(1, (vecs_per_rank + threads - 1) / threads));
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = registered_bytes / 8;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    static const bool w9f_push_coll = []() {
      const char* e = std::getenv("XLLM_DSV41_W9F_PUSH_COLL");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (w9f_push_coll && world_size_ == 8 &&
        bytes_per_rank <= slot_stride_bytes) {
      const bool tiny = (bytes_per_rank <= 256);
      const int pth = tiny ? 64 : 256;
      const int pblk = tiny ? 1 : mp_count_;
      if (static_cast<size_t>(8) * static_cast<size_t>(vecs_per_rank) * 16 <= slot_stride_bytes) {
        w9i_push1s_ag_kernel<<<pblk, pth, 0, stream>>>(
            ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(raw_input),
            reinterpret_cast<uint4*>(output), rank_, vecs_per_rank,
            base_slot_bytes, slot_stride_bytes, slot_id);
      } else {
        w9h_ag_cv_1stage_kernel<<<pblk, pth, 0, stream>>>(
            ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(raw_input),
            reinterpret_cast<uint4*>(output), rank_, vecs_per_rank,
            base_slot_bytes, slot_stride_bytes, slot_id);
      }
      return;
    }
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      switch (world_size_) {
        case 2:
          cross_device_allgather_1stage_fused_1barrier<2, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(raw_input),
              reinterpret_cast<uint4*>(output), rank_, vecs_per_rank,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 4:
          cross_device_allgather_1stage_fused_1barrier<4, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(raw_input),
              reinterpret_cast<uint4*>(output), rank_, vecs_per_rank,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 8:
          cross_device_allgather_1stage_fused_1barrier<8, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(raw_input),
              reinterpret_cast<uint4*>(output), rank_, vecs_per_rank,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        default:
          throw std::runtime_error("unsupported world_size for fused 1barrier AG");
      }
    });
  }

  // Wave 5F-2: Zero-copy 1-barrier ReduceScatter host launcher.
  template <typename T>
  void reduce_scatter_fused_1barrier(cudaStream_t stream,
                                     const T* raw_input,
                                     T* output,
                                     void* registered_base,
                                     size_t registered_bytes,
                                     int slice_numel,
                                     int threads = 256,
                                     int block_limit = -1) {
    if (block_limit <= 0) block_limit = mp_count_;
    auto d = packed_t<T>::P::size;
    if (slice_numel % d != 0) {
      throw std::runtime_error("fused 1barrier RS requires 16B alignment");
    }
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("registered_base not found for fused 1barrier RS");
    }
    RankData* ptrs = reg_it->second;
    const int slice_vecs = slice_numel / d;
    const int small_threads = get_custom_small_threads();
    if (static_cast<size_t>(slice_vecs) * 16 <= 256 * 1024 && threads > small_threads) {
      threads = small_threads;
    }
    static const int rs_small_max_blocks = []() {
      const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BLOCKS");
      return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    int rs_block_limit = block_limit;
    if (rs_small_max_blocks > 0 && static_cast<size_t>(slice_vecs) * 16 <= 65536) {
      rs_block_limit = std::min(kMaxBlocks, rs_small_max_blocks);
    }
    const int blocks =
        std::min(rs_block_limit, std::max(1, (slice_vecs + threads - 1) / threads));
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = registered_bytes / 8;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    static const bool w9f_push_coll = []() {
      const char* e = std::getenv("XLLM_DSV41_W9F_PUSH_COLL");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (w9f_push_coll && world_size_ == 8 && slot_stride_bytes >= 8192) {
      const int pblk = std::min(mp_count_, std::max(1, (slice_vecs + 255) / 256));
      if (static_cast<size_t>(8) * static_cast<size_t>(slice_vecs) * 16 <= slot_stride_bytes) {
        w9f_push_reducescatter_1stage_kernel<T><<<pblk, 256, 0, stream>>>(
            ptrs, sg_, self_sg_, raw_input, output, rank_, slice_vecs,
            base_slot_bytes, slot_stride_bytes, slot_id);
        return;
      }
      const int max_chunk_vecs = static_cast<int>(slot_stride_bytes / (8 * 16));
      w9h_chunked_push_rs_kernel<T><<<pblk, 256, 0, stream>>>(
          ptrs, sg_, self_sg_, raw_input, output, rank_, slice_vecs, max_chunk_vecs,
          base_slot_bytes, slot_stride_bytes, slot_id);
      return;
    }
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      switch (world_size_) {
        case 2:
          cross_device_reduce_scatter_1stage_fused_1barrier<T, 2, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, output, rank_, slice_vecs,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 4:
          cross_device_reduce_scatter_1stage_fused_1barrier<T, 4, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, output, rank_, slice_vecs,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 8:
          cross_device_reduce_scatter_1stage_fused_1barrier<T, 8, kFM><<<blocks, threads, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, output, rank_, slice_vecs,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        default:
          throw std::runtime_error("unsupported world_size for fused 1barrier RS");
      }
    });
  }
  // Wave 5G-1: Host launcher for fused 1-barrier AR + OptAdd + mHC Post-Combine + Pre-Mix + RMSNorm
  void allreduce_mhc_post_norm_1barrier(
      cudaStream_t stream,
      const nv_bfloat16* raw_input,
      const nv_bfloat16* opt_addend,
      const nv_bfloat16* residual,
      const float* h_post,
      const float* h_comb,
      const float* h_pre,
      const nv_bfloat16* norm_w,
      nv_bfloat16* res1_out,
      nv_bfloat16* norm_out,
      int M,
      int hidden,
      float eps,
      void* registered_base,
      size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("registered_base not found for fused AR+mHC");
    }
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    static const bool use_split60 = []() {
      const char* e = std::getenv("XLLM_DSV41_W5P_AR_MHC_SPLIT");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    const bool do_norm = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
    static const bool use_single_k = []() {
      const char* e = std::getenv("XLLM_DSV41_W5R_SINGLE_KERNEL_AR_MHC");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    // Wave 9F: Hardware-verified Push1s (M<=24) + Pull2s_FM6 Flat (M<=120) Fused AR+mHC!
    static const int w9f_ar_mode = []() {
      const char* e = std::getenv("XLLM_DSV41_W9F_AR_MHC_MODE");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w9f_ar_mode > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= 1 && M <= 128 && hidden == 5120) {
      float* psq20 = mhc_psq_ + 4096 + static_cast<size_t>(slot_id & 3u) * 2560;
      const int do_norm_i = do_norm ? 1 : 0;
      const int total_vecs = M * 640;
      const int chunk = (((total_vecs + 7) / 8) + 31) & ~31;
      const size_t push1s_need = static_cast<size_t>(8) * static_cast<size_t>(total_vecs) * 16;
      const size_t push2s_half_need = static_cast<size_t>(8) * static_cast<size_t>(chunk) * 16;
      static const int w9l_1pass_min_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9L_1PASS_MIN_M");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      static const int w9m_1pass_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9M_1PASS_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 128;
      }();
      static const int w9m_push1s_1pass_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9M_PUSH1S_1PASS_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      const size_t row_1pass_need = static_cast<size_t>(M) * 640 * 16;
      const bool w9l_prefer_1pass =
          (w9l_1pass_min_m > 0 && M >= w9l_1pass_min_m && M <= w9m_1pass_max_m &&
           row_1pass_need <= (slot_stride_bytes >> 1));
      static const int w9o_push1s_bpr_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9O_PUSH1S_BPR_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 24;
      }();
      [[maybe_unused]] static const bool w9x_m16_bpr4 = []() {
        const char* e = std::getenv("XLLM_DSV41_W9X_PUSH1S_M16_BPR4");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
      }();
      const int w9x_push1s_lim = std::max(24, std::min(32, w9o_push1s_bpr_max_m));
      if (!w9l_prefer_1pass && (M <= w9x_push1s_lim || w9f_ar_mode == 2) && push1s_need <= slot_stride_bytes) {
        if (w9o_push1s_bpr_max_m > 0 && M <= w9o_push1s_bpr_max_m && M <= 32) {
          uint32_t* done_base = reinterpret_cast<uint32_t*>(mhc_psq_ + 14336) +
              static_cast<size_t>(slot_id & 3u) * 256;
          if (mp_count_ >= 60) {
            if (M <= 6) {
              w9o_push1s_bpr_1kernel_mhc_kernel<64, 10><<<static_cast<uint32_t>(M * 10), 64, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 0 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M <= 12) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 5><<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 1 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M <= 15) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 4><<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 2 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 2><<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 3 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          } else {
            // 28-core / 56-MP (mp_count_ < 60): each Bpr uses its own done_base slot
            // (+0*64 exclusively Bpr=8, +1*64 Bpr=5, +2*64 Bpr=4, +3*64 Bpr=2) so ticket % Bpr never collides.
            if (M * 8 <= mp_count_) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 8><<<static_cast<uint32_t>(M * 8), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 0 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M * 5 <= mp_count_) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 5><<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 1 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M * 4 <= mp_count_) {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 4><<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 2 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              w9o_push1s_bpr_1kernel_mhc_kernel<128, 2><<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  res1_out, norm_out, norm_w, psq20, done_base + 3 * 64, rank_, M, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          }
          return;
        }
        if (w9m_push1s_1pass_max_m > 0 && M <= w9m_push1s_1pass_max_m && M <= mp_count_) {
          w9m_push1s_1pass_mhc_kernel<128><<<static_cast<uint32_t>(M), 128, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, norm_w, rank_, M, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
          return;
        }
        w9h_push1s_uint4_mhc_kernel<128><<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            res1_out, norm_out, psq20, rank_, M, do_norm_i,
            base_slot_bytes, slot_stride_bytes, slot_id);
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
      static const int w9w_1pass_2row_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9W_1PASS_2ROW_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      static const bool w9w_1pass_2row_grid60 = []() {
        const char* e = std::getenv("XLLM_DSV41_W9W_1PASS_2ROW_GRID60");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
      }();
      static const bool w9z_ar_m96_128t = []() {
        const char* e = std::getenv("XLLM_DSV41_W9Z_AR_1PASS_M96_128T");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
      }();
      if (w9z_ar_m96_128t && M > mp_count_ && M <= 128 &&
          row_1pass_need <= (slot_stride_bytes >> 1)) {
        w9l_fused_push2s_1pass_mhc_kernel<128><<<static_cast<uint32_t>(M), 128, 0, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            res1_out, norm_out, norm_w, rank_, M, do_norm_i, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        return;
      }
      if (w9w_1pass_2row_max_m > mp_count_ && M > mp_count_ && M <= std::min(2 * mp_count_, w9w_1pass_2row_max_m) &&
          row_1pass_need <= (slot_stride_bytes >> 1)) {
        const int g2r = w9w_1pass_2row_grid60 ? std::min(mp_count_, M) : std::min(mp_count_, (M + 1) / 2);
        w9w_fused_push2s_1pass_256_2row_mhc_kernel<<<static_cast<uint32_t>(g2r), 256, 0, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            res1_out, norm_out, norm_w, rank_, M, do_norm_i, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        return;
      }
      if (w9l_prefer_1pass) {
        // W9R_1PASS_256_MAX_M_CAP
        static const bool w9q_1pass_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const int w9q_1pass_256_max_m = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256_MAX_M");
          return (e && e[0]) ? std::atoi(e) : 40;
        }();
        const int g1p = (M <= mp_count_) ? M : ((M <= 2 * mp_count_) ? ((M + 1) / 2) : mp_count_);
        if (w9q_1pass_256 && M <= w9q_1pass_256_max_m && M <= mp_count_) {
          w9q_fused_push2s_1pass_256_mhc_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, norm_w, rank_, M, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          w9l_fused_push2s_1pass_mhc_kernel<128><<<static_cast<uint32_t>(g1p), 128, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, norm_w, rank_, M, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
        return;
      }
      if (push2s_half_need <= (slot_stride_bytes >> 1)) {
        static const bool w9k_push2s_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9K_PUSH2S_THR256");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        if (w9k_push2s_256) {
          w9g_fused_push2s_sb_mhc_kernel<256><<<static_cast<uint32_t>(mp_count_), 256, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, psq20, rank_, M, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          w9g_fused_push2s_sb_mhc_kernel<128><<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, psq20, rank_, M, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
    }
    // Wave 8C v2: Fast 2-Stage Column-Sharded Cached AR + mHC + Deterministic 5-PSQ RMSNorm!
    static const int w8_ar_fast_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W8_AR_MHC_FAST_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w8_ar_fast_min_m > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w8_ar_fast_min_m && M <= 160 && hidden == 5120 &&
        static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2 <= slot_stride_bytes) {
      static const int w8_mode = []() {
        const char* e = std::getenv("XLLM_DSV41_W8_AR_MHC_FAST_MODE");
        return (e && e[0]) ? std::atoi(e) : 2;
      }();
      static const int w8_bar = []() {
        const char* e = std::getenv("XLLM_DSV41_W8_AR_MHC_FAST_BARRIER");
        return (e && e[0]) ? std::atoi(e) : 1;
      }();
      static const int w8_blk_lim_env = []() {
        const char* e = std::getenv("XLLM_DSV41_W8_AR_MHC_FAST_BLOCKS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      const int w8_blk_lim = (w8_blk_lim_env > 0) ? w8_blk_lim_env : mp_count_;
      static const int w8_thr_cfg = []() {
        const char* e = std::getenv("XLLM_DSV41_W8_AR_MHC_FAST_THREADS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      const int part = M * 80;
      const int threads = (w8_thr_cfg >= 32 && (w8_thr_cfg % 32) == 0 && w8_thr_cfg <= 256)
          ? w8_thr_cfg
          : ((part <= 3840) ? 64 : 128);
      const int blocks = std::min(std::min(kMaxBlocks, std::max(1, w8_blk_lim)),
                                  (part + threads - 1) / threads);
      float* psq5 = mhc_psq_ + 4096 + static_cast<size_t>(slot_id & 3u) * 800;
      const int do_norm_i = do_norm ? 1 : 0;
      if (w8_mode == 2) {
        const size_t byte_off =
            base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
        void* self_slotA = reinterpret_cast<char*>(registered_base) + byte_off;
        if (opt_addend == nullptr) {
          CUDACHECK(cudaMemcpyAsync(self_slotA, raw_input,
                                    static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2,
                                    cudaMemcpyDeviceToDevice, stream));
        } else {
          const int total_vecs = M * 640;
          const int st_blocks = std::min(mp_count_, (total_vecs + 255) / 256);
          w8_bf16_add_stage_wt_kernel<<<st_blocks, 256, 0, stream>>>(
              raw_input, opt_addend, reinterpret_cast<nv_bfloat16*>(self_slotA), total_vecs);
        }
      }
      auto launch_w8 = [&](auto sm_tag, auto bm_tag) {
        constexpr int kSM = decltype(sm_tag)::value;
        constexpr int kBM = decltype(bm_tag)::value;
        w8_ar_mhc_2stage_fast_kernel<kSM, kBM><<<blocks, threads, 0, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            res1_out, norm_out, psq5, rank_, M, do_norm_i,
            base_slot_bytes, slot_stride_bytes, slot_id);
      };
      if (w8_mode == 1) {
        if (w8_bar == 2) launch_w8(std::integral_constant<int, 1>{}, std::integral_constant<int, 2>{});
        else if (w8_bar == 1) launch_w8(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
        else launch_w8(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
      } else {
        if (w8_bar == 2) launch_w8(std::integral_constant<int, 2>{}, std::integral_constant<int, 2>{});
        else if (w8_bar == 1) launch_w8(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
        else launch_w8(std::integral_constant<int, 2>{}, std::integral_constant<int, 0>{});
      }
      if (do_norm) {
        w8_rmsnorm_finish_5psq_kernel<<<M, 128, 0, stream>>>(
            norm_out, psq5, norm_w, hidden, eps);
      }
      return;
    }
    // W7E-1: 4-Way Sub-Split Zero-Spill 60-Block 2-Stage Fused AR + mHC + 1-PSQ RMSNorm!
    static const int w7e_sub4_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W7E_AR_SUB4_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w7e_sub4_min_m > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w7e_sub4_min_m && M <= 120 && hidden == 5120 &&
        static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2 <= (slot_stride_bytes >> 1)) {
      static const int w7e_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W7E_SUB4_FLUSH_MODE");
        if (e && e[0]) return std::atoi(e);
        const char* e2 = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e2 && e2[0]) ? std::atoi(e2) : 3;
      }();
      static const int w7e_blocks_env = []() {
        const char* e = std::getenv("XLLM_DSV41_W7E_SUB4_BLOCKS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      // W9E_SUB4_ADAPT_ATTN: adaptive low-block count for fewer P2P barrier polls with FlushMode=5!
      static const int w9_blk_m32 = []() { const char* e = std::getenv("XLLM_DSV41_W9_SUB4_BLOCKS_M32"); return (e && e[0]) ? std::atoi(e) : 0; }();
      static const int w9_blk_m64 = []() { const char* e = std::getenv("XLLM_DSV41_W9_SUB4_BLOCKS_M64"); return (e && e[0]) ? std::atoi(e) : 0; }();
      static const int w9_blk_m96 = []() { const char* e = std::getenv("XLLM_DSV41_W9_SUB4_BLOCKS_M96"); return (e && e[0]) ? std::atoi(e) : 0; }();
      int eff_blk = (w7e_blocks_env > 0) ? w7e_blocks_env : mp_count_;
      if (M <= 32 && w9_blk_m32 > 0) eff_blk = w9_blk_m32;
      else if (M <= 64 && w9_blk_m64 > 0) eff_blk = w9_blk_m64;
      else if (w9_blk_m96 > 0) eff_blk = w9_blk_m96;
      const int blocks = std::min(kMaxBlocks, std::max(1, eff_blk));
      const int part = M * 80;
      float* psq = mhc_psq_ + 2560 + static_cast<size_t>(slot_id & 3u) * 256;
      const int do_norm_i = do_norm ? 1 : 0;
      dispatch_flush_mode(w7e_fm, [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        if (part <= blocks * 64) {
          w7e_ar_mhc_2stage_sub4_kernel<kFM, 64><<<blocks, 256, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, psq, rank_, M, hidden, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          w7e_ar_mhc_2stage_sub4_kernel<kFM, 128><<<blocks, 512, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, psq, rank_, M, hidden, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
      });
      if (do_norm) {
        w7d_rmsnorm_finish_1psq_kernel<<<M, 128, 0, stream>>>(
            norm_out, psq, norm_w, hidden, eps);
      }
      return;
    }
    // W7D-1: 1-Wave (60-block) Zero-Copy 2-Stage Fused AR + mHC + 1-PSQ RMSNorm!
    static const int w7d_60blk_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W7D_AR_60BLK_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w7d_60blk_min_m > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w7d_60blk_min_m && M <= 120 && hidden == 5120 &&
        static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2 <= (slot_stride_bytes >> 1)) {
      static const int w7d_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 3;
      }();
      static const int w7d_blocks_env = []() {
        const char* e = std::getenv("XLLM_DSV41_W7D_60BLK_BLOCKS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      static const int w7d_threads_cfg = []() {
        const char* e = std::getenv("XLLM_DSV41_W7D_60BLK_THREADS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      const int blocks = std::min(kMaxBlocks, std::max(1, (w7d_blocks_env > 0) ? w7d_blocks_env : mp_count_));
      const int part = M * 80;
      int threads = w7d_threads_cfg;
      if (threads <= 0) {
        threads = (part <= blocks * 64) ? 64 : 128;
      }
      if (threads != 64 && threads != 128 && threads != 256) {
        threads = 128;
      }
      float* psq = mhc_psq_ + 2560 + static_cast<size_t>(slot_id & 3u) * 256;
      const int do_norm_i = do_norm ? 1 : 0;
      dispatch_flush_mode(w7d_fm, [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        w7d_ar_mhc_2stage_60blk_kernel<kFM><<<blocks, threads, 0, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            res1_out, norm_out, psq, rank_, M, hidden, do_norm_i,
            base_slot_bytes, slot_stride_bytes, slot_id);
      });
      if (do_norm) {
        w7d_rmsnorm_finish_1psq_kernel<<<M, 128, 0, stream>>>(
            norm_out, psq, norm_w, hidden, eps);
      }
      return;
    }
    static const int w7a_1bpr_mode = []() {
      const char* e = std::getenv("XLLM_DSV41_W7A_AR_1BPR_MODE");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    static const int w7a_1bpr_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W7A_AR_1BPR_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 30;
    }();
    if (w7a_1bpr_mode > 0 && world_size_ == 8 && M >= w7a_1bpr_min_m && M <= 120 && hidden == 5120) {
      static const int w7a_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 3;
      }();
      const size_t need_bytes = static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2;
      const int do_norm_i = do_norm ? 1 : 0;
      if (w7a_1bpr_mode == 2 && need_bytes <= (slot_stride_bytes >> 1)) {
        dispatch_flush_mode(w7a_fm, [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          w7a_ar_mhc_2stage_1bpr_kernel<kFM><<<M, 128, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              norm_w, res1_out, norm_out, rank_, M, hidden, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        });
        return;
      }
      if ((w7a_1bpr_mode == 1 || w7a_1bpr_mode == 2) && need_bytes <= slot_stride_bytes) {
        dispatch_flush_mode(w7a_fm, [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          w7a_ar_mhc_1stage_1bpr_kernel<kFM><<<M, 128, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              norm_w, res1_out, norm_out, rank_, M, hidden, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        });
        return;
      }
    }
    static const int w6q_2s1k_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W6Q_AR_2STAGE_1K_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w6q_2s1k_min_m > 0 && do_norm && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w6q_2s1k_min_m && M <= 30 && hidden == 5120 &&
        slot_stride_bytes >= 1048576) {
      static const int w6q_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 3;
      }();
      uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(mhc_psq_);
      dispatch_flush_mode(w6q_fm, [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        w6q_ar_mhc_2stage_1k_kernel<kFM><<<M * 5, 128, 0, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
      });
      return;
    }
    static const int w6g_2s_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W6G_AR_MHC_2STAGE_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 16;
    }();
    if (w6g_2s_min_m > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w6g_2s_min_m && M <= 30 &&
        (hidden % 64) == 0 && (((hidden >> 3) % 32) == 0) &&
        slot_stride_bytes >= 1048576 &&
        static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2 <= 524288) {
      const int sblocks = M * 4;
      const int do_norm_i = do_norm ? 1 : 0;
      static const int w6g_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 2;
      }();
      static const bool w6g_lb = []() {
        const char* e = std::getenv("XLLM_DSV41_W5W_AR_LEADER_BARRIER");
        return (e && e[0] == '1');
      }();
      auto launch_2s = [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        if (w6g_lb && sblocks <= 124) {
          cross_device_ar_mhc_post_2stage_split_kernel<8, kFM, true><<<sblocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, mhc_psq_, rank_, M, hidden, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          cross_device_ar_mhc_post_2stage_split_kernel<8, kFM, false><<<sblocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, mhc_psq_, rank_, M, hidden, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
      };
      if (w6g_fm == 0) launch_2s(std::integral_constant<int, 0>{});
      else if (w6g_fm == 1) launch_2s(std::integral_constant<int, 1>{});
      else if (w6g_fm == 3) launch_2s(std::integral_constant<int, 3>{});
      else if (w6g_fm == 4) launch_2s(std::integral_constant<int, 4>{});
      else if (w6g_fm == 5) launch_2s(std::integral_constant<int, 3>{});
      else launch_2s(std::integral_constant<int, 2>{});
      if (do_norm) {
        w5p_mhc_rmsnorm_finish_inplace_kernel<<<sblocks, 64, 0, stream>>>(
            norm_out, mhc_psq_, norm_w, 4, hidden, eps);
      }
      return;
    }
    static const int w6e_split_max_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W6E_SPLIT_AR_MHC_MAX_M");
      return (e && e[0]) ? std::atoi(e) : 24;
    }();
    int w6e_chunks = 0;
    if (use_split60 && mhc_psq_ != nullptr && M >= 1 && M <= w6e_split_max_m &&
        (hidden % 8) == 0) {
      const int vec_cols = hidden >> 3;
      const int cand_chunks[6] = {10, 8, 5, 4, 2, 1};
      for (int ci = 0; ci < 6; ++ci) {
        const int ch = cand_chunks[ci];
        if ((vec_cols % ch) == 0 && M * ch <= kMaxBlocks && M * ch <= 512) {
          w6e_chunks = ch;
          break;
        }
      }
    }
    if (w6e_chunks > 0) {
      // W6H-2a: Single-kernel 1-wave (<=60 blocks) AR+mHC+RMSNorm for M=1..24!
      static const bool w6h_single_1wave = []() {
        const char* e = std::getenv("XLLM_DSV41_W6H_SINGLE_1WAVE_AR_MHC");
        return !(e && e[0] == '0');
      }();
      if (w6h_single_1wave && use_single_k && do_norm && world_size_ == 8 &&
          M >= 1 && M <= 24 && hidden == 5120) {
        static const int w6h_fm = []() {
          const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(mhc_psq_);
        static const int w6s_ar_self_reg_mode = []() {
          const char* e = std::getenv("XLLM_DSV41_W6S_AR_SELF_REG_MODE");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const bool w6n_ar_leader = []() {
          const char* e = std::getenv("XLLM_DSV41_W6N_AR_LEADER_BARRIER");
          return (e && e[0] && e[0] != '0');
        }();
        auto launch_v2_impl = [&](auto fm_tag, auto srm_tag, auto ldr_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          constexpr int kCyc = decltype(srm_tag)::value;
          constexpr bool kLdr = decltype(ldr_tag)::value;
          if (M <= 6) {
            cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 64, 1, kCyc, kLdr><<<M * 10, 64, 0, stream>>>(
                ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 10, 0, eps,
                base_slot_bytes, slot_stride_bytes, slot_id);
          } else if (M <= 12) {
            static const bool w6k_m12_ch10 = []() {
              const char* e = std::getenv("XLLM_DSV41_W6K_M12_CHUNKS10");
              return (e && e[0] && e[0] != '0');
            }();
            if (w6k_m12_ch10) {
              cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 64, 1, kCyc, kLdr><<<M * 10, 64, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 10, 1, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 128, 1, kCyc, kLdr><<<M * 5, 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 5, 1, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          } else {
            static const int w6i_m24_mode = []() {
              const char* e = std::getenv("XLLM_DSV41_W6I_M24_AR_MODE");
              return (e && e[0]) ? std::atoi(e) : 2;
            }();
            if (w6i_m24_mode == 1) {
              cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 160, 1, kCyc, false><<<M * 4, 160, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 4, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (w6i_m24_mode == 2) {
              cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 128, 1, kCyc, kLdr><<<M * 5, 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 5, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (w6i_m24_mode == 3) {
              cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 64, 1, kCyc, false><<<M * 10, 64, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 10, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (w6i_m24_mode == 4) {
              cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 32, 1, kCyc, false><<<M * 20, 32, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 20, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              cross_device_ar_mhc_post_split_single_1barrier_v2<8, kFM, 320, 1, kCyc, kLdr><<<M * 2, 320, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, 2, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          }
        };
        // W6S4_LAUNCH_ATTN_V2
        auto launch_v2 = [&](auto fm_tag) {
          if (w6s_ar_self_reg_mode == 1) {
            launch_v2_impl(fm_tag, std::integral_constant<int, 1>{}, std::integral_constant<bool, false>{});
          } else if (w6s_ar_self_reg_mode == 2) {
            launch_v2_impl(fm_tag, std::integral_constant<int, 2>{}, std::integral_constant<bool, false>{});
          } else if (w6n_ar_leader) {
            launch_v2_impl(fm_tag, std::integral_constant<int, 0>{}, std::integral_constant<bool, true>{});
          } else {
            launch_v2_impl(fm_tag, std::integral_constant<int, 0>{}, std::integral_constant<bool, false>{});
          }
        };
        if (w6h_fm == 0) launch_v2(std::integral_constant<int, 0>{});
        else if (w6h_fm == 1) launch_v2(std::integral_constant<int, 1>{});
        else if (w6h_fm == 3) launch_v2(std::integral_constant<int, 3>{});
        else if (w6h_fm == 4) launch_v2(std::integral_constant<int, 4>{});
        else if (w6h_fm == 5) launch_v2(std::integral_constant<int, 3>{});
        else launch_v2(std::integral_constant<int, 2>{});
        return;
      }
      const int kChunks = w6e_chunks;
      const int sblocks = M * kChunks;  // e.g. 60 for M=6, 120 for M=12, 120 for M=24!
      if (use_single_k && do_norm && M <= 6 && ((hidden >> 3) / kChunks) <= 64) {
        uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(mhc_psq_);
        switch (world_size_) {
          case 2:
            cross_device_ar_mhc_post_split_single_1barrier<2, 2><<<sblocks, 64, 0, stream>>>(
                ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, kChunks, eps,
                base_slot_bytes, slot_stride_bytes, slot_id);
            return;
          case 4:
            cross_device_ar_mhc_post_split_single_1barrier<4, 2><<<sblocks, 64, 0, stream>>>(
                ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, kChunks, eps,
                base_slot_bytes, slot_stride_bytes, slot_id);
            return;
          case 8: {
            static const int w5w_s_fm = []() {
              const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
              return (e && e[0]) ? std::atoi(e) : 2;
            }();
            static const bool w5w_s_lb = []() {
              const char* e = std::getenv("XLLM_DSV41_W5W_AR_LEADER_BARRIER");
              return (e && e[0] == '1');
            }();
            auto launch_s8 = [&](auto fm_tag, auto lb_tag) {
              constexpr int kFM = decltype(fm_tag)::value;
              constexpr bool kLB = decltype(lb_tag)::value;
              cross_device_ar_mhc_post_split_single_1barrier<8, kFM, kLB><<<sblocks, 64, 0, stream>>>(
                  ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
                  norm_w, res1_out, norm_out, sc_u32, rank_, M, hidden, kChunks, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            };
            auto disp_s8 = [&](auto lb_tag) {
              if (w5w_s_fm == 0) launch_s8(std::integral_constant<int, 0>{}, lb_tag);
              else if (w5w_s_fm == 1) launch_s8(std::integral_constant<int, 1>{}, lb_tag);
              else if (w5w_s_fm == 3) launch_s8(std::integral_constant<int, 3>{}, lb_tag);
              else if (w5w_s_fm == 4) launch_s8(std::integral_constant<int, 4>{}, lb_tag);
              else if (w5w_s_fm == 5) launch_s8(std::integral_constant<int, 3>{}, lb_tag);
              else launch_s8(std::integral_constant<int, 2>{}, lb_tag);
            };
            if (w5w_s_lb && sblocks <= mp_count_) disp_s8(std::true_type{});
            else disp_s8(std::false_type{});
            return;
          }
          default:
            throw std::runtime_error("unsupported world_size for single-kernel split AR+mHC");
        }
      }
      const int do_norm_i = do_norm ? 1 : 0;
      static const int w5v_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 2;
      }();
      static const int w5v_chunks_cfg = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_CHUNKS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      const int eff_chunks =
          (w5v_chunks_cfg >= 1 && w5v_chunks_cfg <= 10 &&
           ((hidden >> 3) % w5v_chunks_cfg) == 0 &&
           M * w5v_chunks_cfg <= kMaxBlocks && M * w5v_chunks_cfg <= 512)
              ? w5v_chunks_cfg
              : kChunks;
      const int eff_blocks = M * eff_chunks;
      // W5W_SPLIT_LEADER_LAUNCH
      static const bool w5w_lb = []() {
        const char* e = std::getenv("XLLM_DSV41_W5W_AR_LEADER_BARRIER");
        return (e && e[0] == '1');
      }();
      auto launch_split8 = [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        if (w5w_lb && eff_blocks <= 124) {
          cross_device_ar_mhc_post_split_1barrier<8, kFM, true><<<eff_blocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, mhc_psq_, rank_, M, hidden, eff_chunks, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          cross_device_ar_mhc_post_split_1barrier<8, kFM, false><<<eff_blocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, mhc_psq_, rank_, M, hidden, eff_chunks, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
      };
      switch (world_size_) {
        case 2:
          cross_device_ar_mhc_post_split_1barrier<2, 2><<<eff_blocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, mhc_psq_, rank_, M, hidden, eff_chunks, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 4:
          cross_device_ar_mhc_post_split_1barrier<4, 2><<<eff_blocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              res1_out, norm_out, mhc_psq_, rank_, M, hidden, eff_chunks, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 8:
          if (w5v_fm == 0) launch_split8(std::integral_constant<int, 0>{});
          else if (w5v_fm == 1) launch_split8(std::integral_constant<int, 1>{});
          else if (w5v_fm == 3) launch_split8(std::integral_constant<int, 3>{});
          else if (w5v_fm == 4) launch_split8(std::integral_constant<int, 4>{});
          else if (w5v_fm == 5) launch_split8(std::integral_constant<int, 3>{});
          else launch_split8(std::integral_constant<int, 2>{});
          break;
        default:
          throw std::runtime_error("unsupported world_size for split AR+mHC");
      }
      if (do_norm) {
        w5p_mhc_rmsnorm_finish_inplace_kernel<<<eff_blocks, 64, 0, stream>>>(
            norm_out, mhc_psq_, norm_w, eff_chunks, hidden, eps);
      }
      return;
    }
    const int blocks = std::min(M, 32);
    const size_t smem = do_norm
        ? static_cast<size_t>((hidden + 8) * sizeof(float))
        : 0;
    switch (world_size_) {
      case 2:
        cross_device_ar_mhc_post_norm_1barrier<2, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            norm_w, res1_out, norm_out, rank_, M, hidden, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 4:
        cross_device_ar_mhc_post_norm_1barrier<4, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
            norm_w, res1_out, norm_out, rank_, M, hidden, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 8: {
        // W5W_POSTNORM_FM_LAUNCH
        static const int w5w_pn_fm = []() {
          const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        auto launch_pn8 = [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          cross_device_ar_mhc_post_norm_1barrier<8, kFM><<<blocks, 256, smem, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_addend, residual, h_post, h_comb, h_pre,
              norm_w, res1_out, norm_out, rank_, M, hidden, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        };
        if (w5w_pn_fm == 0) launch_pn8(std::integral_constant<int, 0>{});
        else if (w5w_pn_fm == 1) launch_pn8(std::integral_constant<int, 1>{});
        else if (w5w_pn_fm == 3) launch_pn8(std::integral_constant<int, 3>{});
        else if (w5w_pn_fm == 4) launch_pn8(std::integral_constant<int, 4>{});
        else if (w5w_pn_fm == 5) launch_pn8(std::integral_constant<int, 3>{});
        else launch_pn8(std::integral_constant<int, 2>{});
        break;
      }
      default:
        throw std::runtime_error("unsupported world_size for fused AR+mHC");
    }
  }

  // Wave 5G-1b: Host launcher for fused 1-barrier RS + LocalAdd + mHC Post-Combine + Pre-Mix + RMSNorm
  void reduce_scatter_add_mhc_post_norm_1barrier(
      cudaStream_t stream,
      const nv_bfloat16* raw_input,
      const nv_bfloat16* opt_local_addend,
      const nv_bfloat16* residual,
      const float* h_post,
      const float* h_comb,
      const float* h_pre,
      const nv_bfloat16* norm_w,
      nv_bfloat16* res1_out,
      nv_bfloat16* norm_out,
      int local_M,
      int hidden,
      float eps,
      void* registered_base,
      size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("registered_base not found for fused RS+mHC");
    }
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    const int blocks = std::min(local_M, 32);
    const size_t smem = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr)
        ? static_cast<size_t>((hidden + 8) * sizeof(float))
        : 0;
    switch (world_size_) {
      case 2:
        cross_device_rs_add_mhc_post_norm_1barrier<2, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_local_addend, residual, h_post, h_comb, h_pre,
            norm_w, res1_out, norm_out, rank_, local_M, hidden, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 4:
        cross_device_rs_add_mhc_post_norm_1barrier<4, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, raw_input, opt_local_addend, residual, h_post, h_comb, h_pre,
            norm_w, res1_out, norm_out, rank_, local_M, hidden, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 8: {
        // W5W_RS_FM_LAUNCH
        static const int w5w_rs_fm = []() {
          const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        auto launch_rs8 = [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          cross_device_rs_add_mhc_post_norm_1barrier<8, kFM><<<blocks, 256, smem, stream>>>(
              ptrs, sg_, self_sg_, raw_input, opt_local_addend, residual, h_post, h_comb, h_pre,
              norm_w, res1_out, norm_out, rank_, local_M, hidden, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        };
        if (w5w_rs_fm == 0) launch_rs8(std::integral_constant<int, 0>{});
        else if (w5w_rs_fm == 1) launch_rs8(std::integral_constant<int, 1>{});
        else if (w5w_rs_fm == 3) launch_rs8(std::integral_constant<int, 3>{});
        else if (w5w_rs_fm == 4) launch_rs8(std::integral_constant<int, 4>{});
        else if (w5w_rs_fm == 5) launch_rs8(std::integral_constant<int, 3>{});
        else launch_rs8(std::integral_constant<int, 2>{});
        break;
      }
      default:
        throw std::runtime_error("unsupported world_size for fused RS+mHC");
    }
  }


  // Wave 6O-1: Host launcher for 2-GPU Pairwise (rank, rank^1) IPC AR + Residual + Optional Bias
  void pair_allreduce_add_bf16(cudaStream_t stream,
                               const nv_bfloat16* raw_input,
                               const nv_bfloat16* residual,
                               const nv_bfloat16* opt_bias,
                               nv_bfloat16* out,
                               int rows,
                               int cols,
                               void* registered_base,
                               size_t registered_bytes) {
    if ((cols % 8) != 0) {
      throw std::runtime_error("pair_allreduce_add_bf16 requires cols % 8 == 0");
    }
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("pair_allreduce_add_bf16 requires registered IPC buffer");
    }
    const size_t flag_off = (registered_bytes / 2) - 4096;
    const size_t payload_bytes = static_cast<size_t>(rows) * cols * sizeof(nv_bfloat16);
    if (payload_bytes > flag_off) {
      throw std::runtime_error("pair_allreduce_add_bf16 payload exceeds lower 4MB IPC half");
    }
    RankData* ptrs = reg_it->second;
    const int num_vecs = static_cast<int>((static_cast<int64_t>(rows) * cols) / 8);
    const int vec_cols = cols / 8;
    const int fm = get_custom_flush_mode();
    auto launch = [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      cross_device_pair_ar_add_bf16<kFM><<<static_cast<uint32_t>(mp_count_), 256, 0, stream>>>(
          ptrs, raw_input, residual, opt_bias, out, rank_, num_vecs, vec_cols, flag_off);
    };
    if (fm == 0) launch(std::integral_constant<int, 0>{});
    else if (fm == 1) launch(std::integral_constant<int, 1>{});
    else if (fm == 3) launch(std::integral_constant<int, 3>{});
    else if (fm == 4) launch(std::integral_constant<int, 4>{});
    else if (fm == 5) launch(std::integral_constant<int, 3>{});
    else launch(std::integral_constant<int, 2>{});
  }

  // MegaKernel #2: Persistent Multi-Step DSpark Markov Head + 1-Barrier IPC Argmax
  void persistent_dspark_markov_ksteps_1barrier(
      cudaStream_t stream,
      const void* local_logits_base,
      bool logit_is_bf16,
      int64_t* prev_ids,
      const void* m_embed_u16,
      const void* m_head_u16,
      int64_t* tokens_out,
      int B,
      int64_t v_local,
      int64_t vocab_offset,
      int64_t row_stride,
      int64_t step_stride,
      int start_step,
      int num_steps,
      int n_spec,
      int start_dst_col,
      int col_mode,
      bool fp32_logits,
      void* registered_base,
      size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("registered_base not found for persistent Markov MK");
    }
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t base_slot_id = (fused_slot_seq_ + 1u) & 3u;
    fused_slot_seq_ += static_cast<uint32_t>(num_steps);
    const int blocks = std::max(1, std::min(mp_count_, 60));
    const int fp32_flag = fp32_logits ? 1 : 0;
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      auto launch_ngpus = [&](auto ng_tag) {
        constexpr int kNG = decltype(ng_tag)::value;
        if (logit_is_bf16) {
          mk_persistent_dspark_markov_ksteps_1barrier<kNG, kFM, true>
              <<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
                  ptrs, sg_, self_sg_, local_logits_base, prev_ids,
                  reinterpret_cast<const uint16_t*>(m_embed_u16),
                  reinterpret_cast<const uint16_t*>(m_head_u16),
                  markov_part_vals_, markov_part_idxs_, tokens_out,
                  rank_, B, v_local, vocab_offset, row_stride, step_stride,
                  start_step, num_steps, n_spec, start_dst_col, col_mode,
                  fp32_flag, base_slot_bytes, slot_stride_bytes, base_slot_id);
        } else {
          mk_persistent_dspark_markov_ksteps_1barrier<kNG, kFM, false>
              <<<static_cast<uint32_t>(blocks), 256, 0, stream>>>(
                  ptrs, sg_, self_sg_, local_logits_base, prev_ids,
                  reinterpret_cast<const uint16_t*>(m_embed_u16),
                  reinterpret_cast<const uint16_t*>(m_head_u16),
                  markov_part_vals_, markov_part_idxs_, tokens_out,
                  rank_, B, v_local, vocab_offset, row_stride, step_stride,
                  start_step, num_steps, n_spec, start_dst_col, col_mode,
                  fp32_flag, base_slot_bytes, slot_stride_bytes, base_slot_id);
        }
      };
      switch (world_size_) {
        case 2: launch_ngpus(std::integral_constant<int, 2>{}); break;
        case 4: launch_ngpus(std::integral_constant<int, 4>{}); break;
        case 8: launch_ngpus(std::integral_constant<int, 8>{}); break;
        default: throw std::runtime_error("unsupported world_size for persistent Markov MK");
      }
    });
  }

  // Wave 5G-2B: Host launcher for fused 1-barrier AllGather + TP Argmax Pack
  void allgather_argmax_1barrier(
      cudaStream_t stream,
      const void* packed_in,
      int64_t* prev_out,
      int64_t* tokens_out,
      int B,
      int n_spec,
      int step_col,
      void* registered_base,
      size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) {
      throw std::runtime_error("registered_base not found for fused AG+argmax");
    }
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    static const bool w9f_push_coll = []() {
      const char* e = std::getenv("XLLM_DSV41_W9F_PUSH_COLL");
      return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    if (w9f_push_coll && world_size_ == 8 && B > 0 && B <= 32 &&
        static_cast<size_t>(8 * B * 16) <= slot_stride_bytes) {
      w9f_push_ag_argmax_1barrier_kernel<<<1, 32, 0, stream>>>(
          ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(packed_in),
          prev_out, tokens_out, rank_, B, n_spec, step_col,
          base_slot_bytes, slot_stride_bytes, slot_id);
      return;
    }
    const int blocks = std::min(B, kMaxBlocks);
    dispatch_flush_mode(get_custom_flush_mode(), [&](auto fm_tag) {
      constexpr int kFM = decltype(fm_tag)::value;
      switch (world_size_) {
        case 2:
          cross_device_ag_argmax_1barrier<2, kFM><<<blocks, 32, 0, stream>>>(
              ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(packed_in),
              prev_out, tokens_out, rank_, B, n_spec, step_col,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 4:
          cross_device_ag_argmax_1barrier<4, kFM><<<blocks, 32, 0, stream>>>(
              ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(packed_in),
              prev_out, tokens_out, rank_, B, n_spec, step_col,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 8:
          cross_device_ag_argmax_1barrier<8, kFM><<<blocks, 32, 0, stream>>>(
              ptrs, sg_, self_sg_, reinterpret_cast<const uint4*>(packed_in),
              prev_out, tokens_out, rank_, B, n_spec, step_col,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        default:
          throw std::runtime_error("unsupported world_size for fused AG+argmax");
      }
    });
  }
  // Wave 5H-3: Fused w4a8_combine + shared_add + 1-barrier AR + mHC
  void w4a8_combine_ar_mhc_1barrier(
      cudaStream_t stream,
      const nv_bfloat16* expert_output,
      const int64_t* expert_ids,
      const int32_t* route_rows,
      const float* route_weights,
      const nv_bfloat16* opt_addend,
      const nv_bfloat16* residual,
      const float* h_post,
      const float* h_comb,
      const float* h_pre,
      const nv_bfloat16* norm_w,
      nv_bfloat16* res1_out,
      nv_bfloat16* norm_out,
      int M, int hidden, int topk, int first_expert, int capacity, float eps,
      void* registered_base, size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) throw std::runtime_error("reg_base not found for w4a8_ar_mhc");
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    static const bool use_split60 = []() {
      const char* e = std::getenv("XLLM_DSV41_W5P_AR_MHC_SPLIT");
      return e == nullptr || !(e[0] == '0' && e[1] == '\0');
    }();
    const bool do_norm = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
    // Wave 9F: Hardware-verified Push1s (M<=24) + Pull2s_FM6 Flat (M<=120) Fused W4A8 Combine+AR+mHC!
    static const int w9f_w4_ar_mode = []() {
      const char* e = std::getenv("XLLM_DSV41_W9F_AR_MHC_MODE");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w9f_w4_ar_mode > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= 1 && M <= 128 && hidden == 5120) {
      float* psq20 = mhc_psq_ + 4096 + static_cast<size_t>(slot_id & 3u) * 2560;
      const int do_norm_i = do_norm ? 1 : 0;
      const int total_vecs = M * 640;
      const int chunk = (((total_vecs + 7) / 8) + 31) & ~31;
      const size_t push1s_need = static_cast<size_t>(8) * static_cast<size_t>(total_vecs) * 16;
      const size_t push2s_half_need = static_cast<size_t>(8) * static_cast<size_t>(chunk) * 16;
      static const int w9l_w4_1pass_min_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9L_1PASS_MIN_M");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      static const int w9m_w4_1pass_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9M_1PASS_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 128;
      }();
      static const int w9m_w4_push1s_1pass_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9M_PUSH1S_1PASS_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      const size_t row_w4_1pass_need = static_cast<size_t>(M) * 640 * 16;
      const bool w9l_w4_prefer_1pass =
          (w9l_w4_1pass_min_m > 0 && M >= w9l_w4_1pass_min_m && M <= w9m_w4_1pass_max_m &&
           row_w4_1pass_need <= (slot_stride_bytes >> 1));
      static const int w9o_w4_push1s_bpr_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9O_PUSH1S_BPR_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 24;
      }();
      [[maybe_unused]] static const bool w9x_w4_m16_bpr4 = []() {
        const char* e = std::getenv("XLLM_DSV41_W9X_PUSH1S_M16_BPR4");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
      }();
      const int w9x_w4_push1s_lim = std::max(24, std::min(32, w9o_w4_push1s_bpr_max_m));
      if (!w9l_w4_prefer_1pass && (M <= w9x_w4_push1s_lim || w9f_w4_ar_mode == 2) && push1s_need <= slot_stride_bytes) {
        if (w9o_w4_push1s_bpr_max_m > 0 && M <= w9o_w4_push1s_bpr_max_m && M <= 32) {
          uint32_t* done_base = reinterpret_cast<uint32_t*>(mhc_psq_ + 14336) +
              static_cast<size_t>(slot_id & 3u) * 256;
          if (mp_count_ >= 60) {
            if (M <= 6) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<64, 10><<<static_cast<uint32_t>(M * 10), 64, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 0 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M <= 12) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 5><<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 1 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M <= 15) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 4><<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 2 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 2><<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 3 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          } else {
            // 28-core / 56-MP (mp_count_ < 60): each Bpr uses its own done_base slot
            // (+0*64 exclusively Bpr=8, +1*64 Bpr=5, +2*64 Bpr=4, +3*64 Bpr=2) so ticket % Bpr never collides.
            if (M * 8 <= mp_count_) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 8><<<static_cast<uint32_t>(M * 8), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 0 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M * 5 <= mp_count_) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 5><<<static_cast<uint32_t>(M * 5), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 1 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (M * 4 <= mp_count_) {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 4><<<static_cast<uint32_t>(M * 4), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 2 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              w9o_push1s_bpr_1kernel_w4a8_combine_mhc_kernel<128, 2><<<static_cast<uint32_t>(M * 2), 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
                  psq20, done_base + 3 * 64, rank_, M, topk, first_expert, capacity, do_norm_i, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          }
          return;
        }
        if (w9m_w4_push1s_1pass_max_m > 0 && M <= w9m_w4_push1s_1pass_max_m && M <= mp_count_) {
          w9m_push1s_1pass_w4a8_combine_mhc_kernel<128><<<static_cast<uint32_t>(M), 128, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
              rank_, M, topk, first_expert, capacity, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
          return;
        }
        w9h_push1s_uint4_w4a8_combine_mhc_kernel<128><<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, psq20,
            rank_, M, topk, first_expert, capacity, do_norm_i,
            base_slot_bytes, slot_stride_bytes, slot_id);
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
      static const int w9w_w4_1pass_2row_max_m = []() {
        const char* e = std::getenv("XLLM_DSV41_W9W_1PASS_2ROW_MAX_M");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      static const bool w9w_w4_1pass_2row_grid60 = []() {
        const char* e = std::getenv("XLLM_DSV41_W9W_1PASS_2ROW_GRID60");
        return e == nullptr || !(e[0] == '0' && e[1] == '\0');
      }();
      static const bool w9z_w4_ar_m96_128t = []() {
        const char* e = std::getenv("XLLM_DSV41_W9Z_AR_1PASS_M96_128T");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
      }();
      if (w9z_w4_ar_m96_128t && M > mp_count_ && M <= 128 &&
          row_w4_1pass_need <= (slot_stride_bytes >> 1)) {
        w9l_fused_push2s_1pass_w4a8_combine_mhc_kernel<128><<<static_cast<uint32_t>(M), 128, 0, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
            rank_, M, topk, first_expert, capacity, do_norm_i, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        return;
      }
      if (w9w_w4_1pass_2row_max_m > mp_count_ && M > mp_count_ && M <= std::min(2 * mp_count_, w9w_w4_1pass_2row_max_m) &&
          row_w4_1pass_need <= (slot_stride_bytes >> 1)) {
        const int g2r = w9w_w4_1pass_2row_grid60 ? std::min(mp_count_, M) : std::min(mp_count_, (M + 1) / 2);
        w9w_fused_push2s_1pass_256_2row_w4a8_combine_mhc_kernel<<<static_cast<uint32_t>(g2r), 256, 0, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
            rank_, M, topk, first_expert, capacity, do_norm_i, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        return;
      }
      if (w9l_w4_prefer_1pass) {
        static const bool w9q_w4_1pass_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        static const int w9q_w4_1pass_256_max_m = []() {
          const char* e = std::getenv("XLLM_DSV41_W9Q_1PASS_256_MAX_M");
          return (e && e[0]) ? std::atoi(e) : 40;
        }();
        const int g1p = (M <= mp_count_) ? M : ((M <= 2 * mp_count_) ? ((M + 1) / 2) : mp_count_);
        if (w9q_w4_1pass_256 && M <= w9q_w4_1pass_256_max_m && M <= mp_count_) {
          w9q_fused_push2s_1pass_256_w4a8_combine_mhc_kernel<<<static_cast<uint32_t>(M), 256, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
              rank_, M, topk, first_expert, capacity, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          w9l_fused_push2s_1pass_w4a8_combine_mhc_kernel<128><<<static_cast<uint32_t>(g1p), 128, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, norm_w,
              rank_, M, topk, first_expert, capacity, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
        return;
      }
      if (push2s_half_need <= (slot_stride_bytes >> 1)) {
        static const bool w9k_w4_push2s_256 = []() {
          const char* e = std::getenv("XLLM_DSV41_W9K_PUSH2S_THR256");
          return e != nullptr && e[0] == '1' && e[1] == '\0';
        }();
        if (w9k_w4_push2s_256) {
          w9g_fused_push2s_sb_w4a8_combine_mhc_kernel<256><<<static_cast<uint32_t>(mp_count_), 256, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, psq20,
              rank_, M, topk, first_expert, capacity, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          w9g_fused_push2s_sb_w4a8_combine_mhc_kernel<128><<<static_cast<uint32_t>(mp_count_), 128, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, psq20,
              rank_, M, topk, first_expert, capacity, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
        if (do_norm) {
          w9j_launch_fin20(norm_out, psq20, norm_w, M, eps, stream, mp_count_);
        }
        return;
      }
    }
    // W7E-1: 4-Way Sub-Split Zero-Spill 60-Block 2-Stage Fused W4A8 Combine + AR + mHC!
    static const int w7e_w4_sub4_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W7E_AR_SUB4_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w7e_w4_sub4_min_m > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w7e_w4_sub4_min_m && M <= 120 && hidden == 5120 &&
        static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2 <= (slot_stride_bytes >> 1)) {
      static const int w7e_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W7E_SUB4_FLUSH_MODE");
        if (e && e[0]) return std::atoi(e);
        const char* e2 = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e2 && e2[0]) ? std::atoi(e2) : 3;
      }();
      static const int w7e_blocks_env = []() {
        const char* e = std::getenv("XLLM_DSV41_W7E_SUB4_BLOCKS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      // W9E_SUB4_ADAPT_W4A8: adaptive low-block count for fewer P2P barrier polls with FlushMode=5!
      static const int w9_blk_m32 = []() { const char* e = std::getenv("XLLM_DSV41_W9_SUB4_BLOCKS_M32"); return (e && e[0]) ? std::atoi(e) : 0; }();
      static const int w9_blk_m64 = []() { const char* e = std::getenv("XLLM_DSV41_W9_SUB4_BLOCKS_M64"); return (e && e[0]) ? std::atoi(e) : 0; }();
      static const int w9_blk_m96 = []() { const char* e = std::getenv("XLLM_DSV41_W9_SUB4_BLOCKS_M96"); return (e && e[0]) ? std::atoi(e) : 0; }();
      int eff_blk = (w7e_blocks_env > 0) ? w7e_blocks_env : mp_count_;
      if (M <= 32 && w9_blk_m32 > 0) eff_blk = w9_blk_m32;
      else if (M <= 64 && w9_blk_m64 > 0) eff_blk = w9_blk_m64;
      else if (w9_blk_m96 > 0) eff_blk = w9_blk_m96;
      const int blocks = std::min(kMaxBlocks, std::max(1, eff_blk));
      const int part = M * 80;
      float* psq = mhc_psq_ + 2560 + static_cast<size_t>(slot_id & 3u) * 256;
      const int do_norm_i = do_norm ? 1 : 0;
      dispatch_flush_mode(w7e_fm, [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        if (part <= blocks * 64) {
          w7e_w4a8_combine_ar_mhc_2stage_sub4_kernel<kFM, 64><<<blocks, 256, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, psq,
              rank_, M, hidden, topk, first_expert, capacity, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          w7e_w4a8_combine_ar_mhc_2stage_sub4_kernel<kFM, 128><<<blocks, 512, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, psq,
              rank_, M, hidden, topk, first_expert, capacity, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
      });
      if (do_norm) {
        w7d_rmsnorm_finish_1psq_kernel<<<M, 128, 0, stream>>>(
            norm_out, psq, norm_w, hidden, eps);
      }
      return;
    }
    // W7D-1: 1-Wave (60-block) Zero-Copy 2-Stage Fused W4A8 Combine + AR + mHC + 1-PSQ RMSNorm!
    static const int w7d_w4_60blk_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W7D_AR_60BLK_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w7d_w4_60blk_min_m > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w7d_w4_60blk_min_m && M <= 120 && hidden == 5120 &&
        static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2 <= (slot_stride_bytes >> 1)) {
      static const int w7d_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 3;
      }();
      static const int w7d_blocks_env = []() {
        const char* e = std::getenv("XLLM_DSV41_W7D_60BLK_BLOCKS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      static const int w7d_threads_cfg = []() {
        const char* e = std::getenv("XLLM_DSV41_W7D_60BLK_THREADS");
        return (e && e[0]) ? std::atoi(e) : 0;
      }();
      const int blocks = std::min(kMaxBlocks, std::max(1, (w7d_blocks_env > 0) ? w7d_blocks_env : mp_count_));
      const int part = M * 80;
      int threads = w7d_threads_cfg;
      if (threads <= 0) {
        threads = (part <= blocks * 64) ? 64 : 128;
      }
      if (threads != 64 && threads != 128 && threads != 256) {
        threads = 128;
      }
      float* psq = mhc_psq_ + 2560 + static_cast<size_t>(slot_id & 3u) * 256;
      const int do_norm_i = do_norm ? 1 : 0;
      dispatch_flush_mode(w7d_fm, [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        w7d_w4a8_combine_ar_mhc_2stage_60blk_kernel<kFM><<<blocks, threads, 0, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, psq,
            rank_, M, hidden, topk, first_expert, capacity, do_norm_i,
            base_slot_bytes, slot_stride_bytes, slot_id);
      });
      if (do_norm) {
        w7d_rmsnorm_finish_1psq_kernel<<<M, 128, 0, stream>>>(
            norm_out, psq, norm_w, hidden, eps);
      }
      return;
    }
    static const int w7a_w4_1bpr_mode = []() {
      const char* e = std::getenv("XLLM_DSV41_W7A_AR_1BPR_MODE");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    static const int w7a_w4_1bpr_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W7A_AR_1BPR_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 30;
    }();
    if (w7a_w4_1bpr_mode > 0 && world_size_ == 8 && M >= w7a_w4_1bpr_min_m && M <= 120 && hidden == 5120) {
      static const int w7a_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 3;
      }();
      const size_t need_bytes = static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2;
      const int do_norm_i = do_norm ? 1 : 0;
      if (w7a_w4_1bpr_mode == 2 && need_bytes <= (slot_stride_bytes >> 1)) {
        dispatch_flush_mode(w7a_fm, [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          w7a_w4a8_combine_ar_mhc_2stage_1bpr_kernel<kFM><<<M, 128, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
              rank_, M, hidden, topk, first_expert, capacity, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        });
        return;
      }
      if ((w7a_w4_1bpr_mode == 1 || w7a_w4_1bpr_mode == 2) && need_bytes <= slot_stride_bytes) {
        dispatch_flush_mode(w7a_fm, [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          w7a_w4a8_combine_ar_mhc_1stage_1bpr_kernel<kFM><<<M, 128, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
              rank_, M, hidden, topk, first_expert, capacity, do_norm_i, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        });
        return;
      }
    }
    static const int w6q_w4_2s1k_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W6Q_AR_2STAGE_1K_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (w6q_w4_2s1k_min_m > 0 && do_norm && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w6q_w4_2s1k_min_m && M <= 30 && hidden == 5120 &&
        slot_stride_bytes >= 1048576) {
      static const int w6q_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 3;
      }();
      uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(mhc_psq_);
      dispatch_flush_mode(w6q_fm, [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        w6q_w4a8_combine_ar_mhc_2stage_1k_kernel<kFM><<<M * 5, 128, 0, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
            rank_, M, hidden, topk, first_expert, capacity, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
      });
      return;
    }
    static const int w6g_w4_2s_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W6G_AR_MHC_2STAGE_MIN_M");
      return (e && e[0]) ? std::atoi(e) : 16;
    }();
    if (w6g_w4_2s_min_m > 0 && world_size_ == 8 && mhc_psq_ != nullptr &&
        M >= w6g_w4_2s_min_m && M <= 30 &&
        (hidden % 64) == 0 && (((hidden >> 3) % 32) == 0) &&
        slot_stride_bytes >= 1048576 &&
        static_cast<size_t>(M) * static_cast<size_t>(hidden) * 2 <= 524288) {
      const int sblocks = M * 4;
      const int do_norm_i = do_norm ? 1 : 0;
      static const int w6g_w4_fm = []() {
        const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
        return (e && e[0]) ? std::atoi(e) : 2;
      }();
      static const bool w6g_w4_lb = []() {
        const char* e = std::getenv("XLLM_DSV41_W5W_AR_LEADER_BARRIER");
        return (e && e[0] == '1');
      }();
      auto launch_w4_2s = [&](auto fm_tag) {
        constexpr int kFM = decltype(fm_tag)::value;
        if (w6g_w4_lb && sblocks <= 124) {
          cross_device_w4a8_combine_ar_mhc_2stage_split_kernel<8, kFM, true><<<sblocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, mhc_psq_,
              rank_, M, hidden, topk, first_expert, capacity, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        } else {
          cross_device_w4a8_combine_ar_mhc_2stage_split_kernel<8, kFM, false><<<sblocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, mhc_psq_,
              rank_, M, hidden, topk, first_expert, capacity, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
        }
      };
      if (w6g_w4_fm == 0) launch_w4_2s(std::integral_constant<int, 0>{});
      else if (w6g_w4_fm == 1) launch_w4_2s(std::integral_constant<int, 1>{});
      else if (w6g_w4_fm == 3) launch_w4_2s(std::integral_constant<int, 3>{});
      else if (w6g_w4_fm == 4) launch_w4_2s(std::integral_constant<int, 4>{});
      else if (w6g_w4_fm == 5) launch_w4_2s(std::integral_constant<int, 3>{});
      else launch_w4_2s(std::integral_constant<int, 2>{});
      if (do_norm) {
        w5p_mhc_rmsnorm_finish_inplace_kernel<<<sblocks, 64, 0, stream>>>(
            norm_out, mhc_psq_, norm_w, 4, hidden, eps);
      }
      return;
    }
    static const int w6g_w4_split_max_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W6G_W4A8_SPLIT_MAX_M");
      return (e && e[0]) ? std::atoi(e) : 24;
    }();
    int w6g_w4_chunks = 0;
    if (use_split60 && mhc_psq_ != nullptr && M >= 1 && M <= w6g_w4_split_max_m &&
        (hidden % 8) == 0) {
      const int vec_cols = hidden >> 3;
      const int cand_chunks[6] = {10, 8, 5, 4, 2, 1};
      for (int ci = 0; ci < 6; ++ci) {
        const int ch = cand_chunks[ci];
        if ((vec_cols % ch) == 0 && M * ch <= kMaxBlocks && M * ch <= 512) {
          w6g_w4_chunks = ch;
          break;
        }
      }
    }
    if (w6g_w4_chunks > 0) {
      // W6H-2b: Single-kernel 1-wave (<=60 blocks) W4A8 combine + AR + mHC + RMSNorm for M=1..24!
      static const bool w6h_w4_single = []() {
        const char* e = std::getenv("XLLM_DSV41_W6H_SINGLE_1WAVE_AR_MHC");
        return !(e && e[0] == '0');
      }();
      static const bool w6h_use_single_k = []() {
        const char* e = std::getenv("XLLM_DSV41_W5R_SINGLE_KERNEL_AR_MHC");
        return (e && e[0] == '1');
      }();
      if (w6h_w4_single && w6h_use_single_k && do_norm && world_size_ == 8 &&
          M >= 1 && M <= 24 && hidden == 5120) {
        static const int w6h_w4_fm = []() {
          const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        uint32_t* sc_u32 = reinterpret_cast<uint32_t*>(mhc_psq_);
        static const int w6s_w4_self_reg_mode = []() {
          const char* e = std::getenv("XLLM_DSV41_W6S_AR_SELF_REG_MODE");
          return (e && e[0]) ? std::atoi(e) : 0;
        }();
        static const bool w6n_w4_ar_leader = []() {
          const char* e = std::getenv("XLLM_DSV41_W6N_AR_LEADER_BARRIER");
          return (e && e[0] && e[0] != '0');
        }();
        auto launch_w4v2_impl = [&](auto fm_tag, auto srm_tag, auto ldr_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          constexpr int kCyc = decltype(srm_tag)::value;
          constexpr bool kLdr = decltype(ldr_tag)::value;
          if (M <= 6) {
            cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 64, 1, kCyc, kLdr><<<M * 10, 64, 0, stream>>>(
                ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                rank_, M, hidden, topk, first_expert, capacity, 10, 0, eps,
                base_slot_bytes, slot_stride_bytes, slot_id);
          } else if (M <= 12) {
            static const bool w6k_w4_m12_ch10 = []() {
              const char* e = std::getenv("XLLM_DSV41_W6K_M12_CHUNKS10");
              return (e && e[0] && e[0] != '0');
            }();
            if (w6k_w4_m12_ch10) {
              cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 64, 1, kCyc, kLdr><<<M * 10, 64, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                  rank_, M, hidden, topk, first_expert, capacity, 10, 1, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 128, 1, kCyc, kLdr><<<M * 5, 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                  rank_, M, hidden, topk, first_expert, capacity, 5, 1, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          } else {
            static const int w6i_w4_m24_mode = []() {
              const char* e = std::getenv("XLLM_DSV41_W6I_M24_AR_MODE");
              return (e && e[0]) ? std::atoi(e) : 2;
            }();
            if (w6i_w4_m24_mode == 1) {
              cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 160, 1, kCyc, false><<<M * 4, 160, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                  rank_, M, hidden, topk, first_expert, capacity, 4, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (w6i_w4_m24_mode == 2) {
              cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 128, 1, kCyc, kLdr><<<M * 5, 128, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                  rank_, M, hidden, topk, first_expert, capacity, 5, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (w6i_w4_m24_mode == 3) {
              cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 64, 1, kCyc, false><<<M * 10, 64, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                  rank_, M, hidden, topk, first_expert, capacity, 10, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else if (w6i_w4_m24_mode == 4) {
              cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 32, 1, kCyc, false><<<M * 20, 32, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                  rank_, M, hidden, topk, first_expert, capacity, 20, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            } else {
              cross_device_w4a8_combine_ar_mhc_split_single_1barrier<8, kFM, 320, 1, kCyc, kLdr><<<M * 2, 320, 0, stream>>>(
                  ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                  opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out, sc_u32,
                  rank_, M, hidden, topk, first_expert, capacity, 2, 2, eps,
                  base_slot_bytes, slot_stride_bytes, slot_id);
            }
          }
        };
        // W6S4_LAUNCH_W4_V2
        auto launch_w4v2 = [&](auto fm_tag) {
          if (w6s_w4_self_reg_mode == 1) {
            launch_w4v2_impl(fm_tag, std::integral_constant<int, 1>{}, std::integral_constant<bool, false>{});
          } else if (w6s_w4_self_reg_mode == 2) {
            launch_w4v2_impl(fm_tag, std::integral_constant<int, 2>{}, std::integral_constant<bool, false>{});
          } else if (w6n_w4_ar_leader) {
            launch_w4v2_impl(fm_tag, std::integral_constant<int, 0>{}, std::integral_constant<bool, true>{});
          } else {
            launch_w4v2_impl(fm_tag, std::integral_constant<int, 0>{}, std::integral_constant<bool, false>{});
          }
        };
        if (w6h_w4_fm == 0) launch_w4v2(std::integral_constant<int, 0>{});
        else if (w6h_w4_fm == 1) launch_w4v2(std::integral_constant<int, 1>{});
        else if (w6h_w4_fm == 3) launch_w4v2(std::integral_constant<int, 3>{});
        else if (w6h_w4_fm == 4) launch_w4v2(std::integral_constant<int, 4>{});
        else if (w6h_w4_fm == 5) launch_w4v2(std::integral_constant<int, 3>{});
        else launch_w4v2(std::integral_constant<int, 2>{});
        return;
      }
      // For L39 (do_norm==false) or fallback, also match M24_AR_MODE chunking
      static const int w6k_l39_m24_mode = []() {
        const char* e = std::getenv("XLLM_DSV41_W6I_M24_AR_MODE");
        return (e && e[0]) ? std::atoi(e) : 2;
      }();
      const int kChunks = (w6h_w4_single && world_size_ == 8 && hidden == 5120 && M <= 24)
                              ? (M <= 6 ? 10 : (M <= 12 ? 5 : (w6k_l39_m24_mode >= 3 ? 10 : (w6k_l39_m24_mode == 2 ? 5 : 2))))
                              : w6g_w4_chunks;
      const int sblocks = M * kChunks;
      const int do_norm_i = do_norm ? 1 : 0;
      switch (world_size_) {
        case 2:
          cross_device_w4a8_combine_ar_mhc_split_1barrier<2, 2><<<sblocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, mhc_psq_,
              rank_, M, hidden, topk, first_expert, capacity, kChunks, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 4:
          cross_device_w4a8_combine_ar_mhc_split_1barrier<4, 2><<<sblocks, 64, 0, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, mhc_psq_,
              rank_, M, hidden, topk, first_expert, capacity, kChunks, do_norm_i,
              base_slot_bytes, slot_stride_bytes, slot_id);
          break;
        case 8: {
          // W5X_W4A8_AR_MHC_FM_LAUNCH
          static const int w5x_w4_fm = []() {
            const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
            return (e && e[0]) ? std::atoi(e) : 2;
          }();
          auto launch_w4s = [&](auto fm_tag) {
            constexpr int kFM = decltype(fm_tag)::value;
            cross_device_w4a8_combine_ar_mhc_split_1barrier<8, kFM><<<sblocks, 64, 0, stream>>>(
                ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
                opt_addend, residual, h_post, h_comb, h_pre, res1_out, norm_out, mhc_psq_,
                rank_, M, hidden, topk, first_expert, capacity, kChunks, do_norm_i,
                base_slot_bytes, slot_stride_bytes, slot_id);
          };
          if (w5x_w4_fm == 0) launch_w4s(std::integral_constant<int, 0>{});
          else if (w5x_w4_fm == 1) launch_w4s(std::integral_constant<int, 1>{});
          else if (w5x_w4_fm == 3) launch_w4s(std::integral_constant<int, 3>{});
          else if (w5x_w4_fm == 4) launch_w4s(std::integral_constant<int, 4>{});
          else if (w5x_w4_fm == 5) launch_w4s(std::integral_constant<int, 3>{});
          else launch_w4s(std::integral_constant<int, 2>{});
          break;
        }
        default:
          throw std::runtime_error("unsupported world_size for split w4a8_ar_mhc");
      }
      if (do_norm) {
        w5p_mhc_rmsnorm_finish_inplace_kernel<<<sblocks, 64, 0, stream>>>(
            norm_out, mhc_psq_, norm_w, kChunks, hidden, eps);
      }
      return;
    }
    const int blocks = std::min(M, 32);
    const size_t smem = do_norm
        ? static_cast<size_t>((hidden + 8) * sizeof(float)) : 0;
    switch (world_size_) {
      case 2:
        cross_device_w4a8_combine_ar_mhc_1barrier<2, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
            rank_, M, hidden, topk, first_expert, capacity, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 4:
        cross_device_w4a8_combine_ar_mhc_1barrier<4, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
            rank_, M, hidden, topk, first_expert, capacity, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 8: {
        static const int w5x_w4b_fm = []() {
          const char* e = std::getenv("XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE");
          return (e && e[0]) ? std::atoi(e) : 2;
        }();
        auto launch_w4b = [&](auto fm_tag) {
          constexpr int kFM = decltype(fm_tag)::value;
          cross_device_w4a8_combine_ar_mhc_1barrier<8, kFM><<<blocks, 256, smem, stream>>>(
              ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
              opt_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
              rank_, M, hidden, topk, first_expert, capacity, eps,
              base_slot_bytes, slot_stride_bytes, slot_id);
        };
        if (w5x_w4b_fm == 0) launch_w4b(std::integral_constant<int, 0>{});
        else if (w5x_w4b_fm == 1) launch_w4b(std::integral_constant<int, 1>{});
        else if (w5x_w4b_fm == 3) launch_w4b(std::integral_constant<int, 3>{});
        else if (w5x_w4b_fm == 4) launch_w4b(std::integral_constant<int, 4>{});
        else if (w5x_w4b_fm == 5) launch_w4b(std::integral_constant<int, 3>{});
        else launch_w4b(std::integral_constant<int, 2>{});
        break;
      }
      default:
        throw std::runtime_error("unsupported world_size for w4a8_ar_mhc");
    }
  }

  // Wave 5H-3b: Fused w4a8_combine + 1-barrier RS + shared_add + mHC (DP8!)
  void w4a8_combine_rs_mhc_1barrier(
      cudaStream_t stream,
      const nv_bfloat16* expert_output,
      const int64_t* expert_ids,
      const int32_t* route_rows,
      const float* route_weights,
      const nv_bfloat16* opt_local_addend,
      const nv_bfloat16* residual,
      const float* h_post,
      const float* h_comb,
      const float* h_pre,
      const nv_bfloat16* norm_w,
      nv_bfloat16* res1_out,
      nv_bfloat16* norm_out,
      int local_M, int hidden, int topk, int first_expert, int capacity, float eps,
      void* registered_base, size_t registered_bytes) {
    auto reg_it = buffers_.find(registered_base);
    if (reg_it == buffers_.end()) throw std::runtime_error("reg_base not found for w4a8_rs_mhc");
    RankData* ptrs = reg_it->second;
    const size_t base_slot_bytes = registered_bytes / 2;
    const size_t slot_stride_bytes = (registered_bytes - base_slot_bytes) / 4;
    const uint32_t slot_id = (++fused_slot_seq_) & 3u;
    const int blocks = std::min(local_M, 32);
    const size_t smem = (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr)
        ? static_cast<size_t>((hidden + 8) * sizeof(float)) : 0;
    switch (world_size_) {
      case 2:
        cross_device_w4a8_combine_rs_mhc_1barrier<2, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_local_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
            rank_, local_M, hidden, topk, first_expert, capacity, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 4:
        cross_device_w4a8_combine_rs_mhc_1barrier<4, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_local_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
            rank_, local_M, hidden, topk, first_expert, capacity, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      case 8:
        cross_device_w4a8_combine_rs_mhc_1barrier<8, 2><<<blocks, 256, smem, stream>>>(
            ptrs, sg_, self_sg_, expert_output, expert_ids, route_rows, route_weights,
            opt_local_addend, residual, h_post, h_comb, h_pre, norm_w, res1_out, norm_out,
            rank_, local_M, hidden, topk, first_expert, capacity, eps,
            base_slot_bytes, slot_stride_bytes, slot_id);
        break;
      default:
        throw std::runtime_error("unsupported world_size for w4a8_rs_mhc");
    }
  }



  void allgather(cudaStream_t stream,
                 void* input,
                 void* output,
                 int size_bytes,
                 int threads = 512,
                 int block_limit = -1);
  template <typename T>
  void mnnvl_lamport_allgather(cudaStream_t stream,
                               T* input,
                               T* output,
                               void* local_buffer,
                               void* multicast_buffer,
                               uint32_t* epochs,
                               int size_bytes,
                               int stage_size_bytes);
  template <typename T>
  void reduce_scatter(cudaStream_t stream,
                      T* input,
                      T* output,
                      int slice_size,
                      int threads = 512,
                      int block_limit = -1) {
    if (block_limit <= 0) block_limit = mp_count_;
    auto d = packed_t<T>::P::size;
    if (slice_size <= 0 || slice_size % d != 0) {
      throw std::runtime_error(
          "custom reduce_scatter currently requires 16-byte aligned slice");
    }
    if (block_limit > kMaxBlocks) {
      throw std::runtime_error("max supported block limit is " +
                               std::to_string(kMaxBlocks));
    }
    RankData* ptrs;
    auto reg_it = buffers_.find(input);
    if (reg_it != buffers_.end()) {
      ptrs = reg_it->second;
    } else {
      cudaStreamCaptureStatus status;
      CUDACHECK(cudaStreamIsCapturing(stream, &status));
      if (status == cudaStreamCaptureStatusActive) {
        ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
        graph_unreg_buffers_.push_back(input);
      } else {
        throw std::runtime_error(
            "buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(input)) +
            " is not registered!");
      }
    }
    const int slice_vecs = slice_size / d;
    int blocks = std::min(block_limit, (slice_vecs + threads - 1) / threads);
    if (blocks < 1) blocks = 1;
#define RS_CASE(ngpus)                                                     \
  case ngpus:                                                              \
    cross_device_reduce_scatter_1stage<T, ngpus>                           \
        <<<blocks, threads, 0, stream>>>(                                  \
            ptrs, sg_, self_sg_, output, rank_, slice_vecs);               \
    break;
    switch (world_size_) {
      RS_CASE(2)
      RS_CASE(4)
      RS_CASE(6)
      RS_CASE(8)
      default:
        throw std::runtime_error(
            "custom reduce_scatter is only supported for world_size in {2,4,6,8}");
    }
#undef RS_CASE
  }
  template <typename T>
  void mnnvl_lamport_reduce_scatter(cudaStream_t stream,
                                    T* input,
                                    T* output,
                                    void* local_buffer,
                                    uint32_t* epochs,
                                    int size,
                                    int stage_size_bytes);

  ~CustomAllreduce() {
    if (mhc_psq_ != nullptr) {
      cudaFree(mhc_psq_);
      mhc_psq_ = nullptr;
    }
    for (auto [_, ptr] : ipc_handles_) {
      CUDACHECK(cudaIpcCloseMemHandle(ptr));
    }
  }
};

/**
 * To inspect PTX/SASS, copy paste this header file to compiler explorer and
 * add a template instantiation:
 * template void vllm::CustomAllreduce::allreduce<half>(cudaStream_t, half *,
 *                                                       half *, int, int, int);
 */
}  // namespace vllm
