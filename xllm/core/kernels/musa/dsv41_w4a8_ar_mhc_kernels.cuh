/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include "core/kernels/musa/dsv41_collective_common.cuh"

namespace xllm::kernel::musa::dsv41 {

template <int ngpus, int FlushMode = kDefaultIpcFlushMode>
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

  // Phase 1: Vectorized w4a8_combine + shared_out add straight into IPC
  // self_buf!
  for (int t = blockIdx.x; t < M; t += gridDim.x) {
    int64_t e_off[16];
    float e_wt[16];
    int n_loc = 0;
    const int k_lim = topk < 16 ? topk : 16;
    for (int s = 0; s < k_lim; ++s) {
      const int route = t * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx =
            expert_ids[route] - static_cast<int64_t>(first_expert);
        e_off[n_loc] = (exp_idx * static_cast<int64_t>(capacity) +
                        static_cast<int64_t>(r)) *
                       hidden;
        e_wt[n_loc] = route_weights[route];
        ++n_loc;
      }
    }
    P* dst_row = self_buf + static_cast<size_t>(t) * vec_cols;
    const P* add_row = (opt_addend != nullptr)
                           ? reinterpret_cast<const P*>(
                                 opt_addend + static_cast<size_t>(t) * hidden)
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
          out_v.data[i] =
              downcast_s<nv_bfloat16>(upcast_s(rv) + upcast_s(sh.data[i]));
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
  const bool do_norm =
      (norm_w != nullptr && norm_out != nullptr && h_pre != nullptr);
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
        vraw = packed_reduce_cv<P, ngpus, A>(
            peer_ptrs, static_cast<int>(row_vec_base + c));
      } else {
        vraw = packed_reduce<P, ngpus, A>(peer_ptrs,
                                          static_cast<int>(row_vec_base + c));
      }
      const P r0 = reinterpret_cast<const P*>(
          residual + (static_cast<size_t>(t) * 4 + 0) * hidden)[c];
      const P r1 = reinterpret_cast<const P*>(
          residual + (static_cast<size_t>(t) * 4 + 1) * hidden)[c];
      const P r2 = reinterpret_cast<const P*>(
          residual + (static_cast<size_t>(t) * 4 + 2) * hidden)[c];
      const P r3 = reinterpret_cast<const P*>(
          residual + (static_cast<size_t>(t) * 4 + 3) * hidden)[c];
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
        const float c0 = cm[0 * 4 + s], c1 = cm[1 * 4 + s], c2 = cm[2 * 4 + s],
                    c3 = cm[3 * 4 + s];
        const float aps = ap[s];
        P oraw;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const nv_bfloat16 rv = downcast_s<nv_bfloat16>(
              c0 * f0[i] + c1 * f1[i] + c2 * f2[i] + c3 * f3[i] + ps * vf[i]);
          oraw.data[i] = rv;
          if (do_norm) acc[i] += upcast_s(rv) * aps;
        }
        reinterpret_cast<P*>(res1_out + (static_cast<size_t>(t) * 4 + s) *
                                            hidden)[c] = oraw;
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
      for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
      if (lane == 0) s_warp[warp] = sq;
      __syncthreads();
      if (warp == 0) {
        float s = (lane < 8) ? s_warp[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
          s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        if (lane == 0)
          s_warp[0] = rsqrtf(s * (1.0f / static_cast<float>(hidden)) + eps);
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
          oraw.data[i] = downcast_s<nv_bfloat16>(s_comb[base + i] * inv *
                                                 upcast_s(wraw.data[i]));
        }
        nv[c] = oraw;
      }
      if (t + gridDim.x < M) __syncthreads();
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
  const int tid = static_cast<int>(blockIdx.x) * BlockThreads +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * BlockThreads;
  const int total_vecs = M * kVecCols;
  const size_t byte_off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const P* add_p = (opt_addend != nullptr)
                       ? reinterpret_cast<const P*>(opt_addend)
                       : nullptr;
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
        const int64_t exp_idx =
            expert_ids[route] - static_cast<int64_t>(first_expert);
        const P ev = reinterpret_cast<const P*>(
            expert_output + (exp_idx * static_cast<int64_t>(capacity) +
                             static_cast<int64_t>(r)) *
                                5120)[c];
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
    // Store self locally (same block reads it back!) and push to 7 peers with
    // st_wt!
    self_base[static_cast<size_t>(rank) * static_cast<size_t>(total_vecs) + g] =
        sv;
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      P* dst = reinterpret_cast<P*>(
                   reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) +
                   byte_off) +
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
    const P sv =
        self_base[static_cast<size_t>(rank) * static_cast<size_t>(total_vecs) +
                  g];
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = upcast_s(sv.data[k]);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      const P pv = ld_vec128_cv(
          self_base +
          static_cast<size_t>(peer) * static_cast<size_t>(total_vecs) + g);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k)
      acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

    const int tok = g / kVecCols;
    const int vc = g - tok * kVecCols;
    const size_t base = static_cast<size_t>(tok) * 4 * kVecCols + vc;
    const P u0 = res_p[base + 0 * kVecCols];
    const P u1 = res_p[base + 1 * kVecCols];
    const P u2 = res_p[base + 2 * kVecCols];
    const P u3 = res_p[base + 3 * kVecCols];
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap =
        (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;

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
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) +
            c1 * upcast_s(u1.data[k]) + c2 * upcast_s(u2.data[k]) +
            c3 * upcast_s(u3.data[k]));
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
      for (int d = 16; d > 0; d >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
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
  const int tid = static_cast<int>(blockIdx.x) * BlockThreads +
                  static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(gridDim.x) * BlockThreads;
  const int total_vecs = M * kVecCols;
  const int chunk = (((total_vecs + 7) / 8) + 31) & ~31;
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr)
                       ? reinterpret_cast<const P*>(opt_addend)
                       : nullptr;

  for (int p = 0; p < 8; ++p) {
    const int owner = (rank + p) & 7;
    const int s0 = owner * chunk;
    const int e0 = min(total_vecs, s0 + chunk);
    const int cnt = max(0, e0 - s0);
    P* dst = reinterpret_cast<P*>(
                 reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) +
                 off) +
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
          const int64_t exp_idx =
              expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) +
                               static_cast<int64_t>(r)) *
                                  5120)[c];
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
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) +
              upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k)
          sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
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
    const float* ap =
        (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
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
            hp_s * acc[k] + c0 * upcast_s(u0.data[k]) +
            c1 * upcast_s(u1.data[k]) + c2 * upcast_s(u2.data[k]) +
            c3 * upcast_s(u3.data[k]));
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
      for (int d = 16; d > 0; d >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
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
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = upcast_s(sv.data[k]);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      const P pv =
          ld_vec128_cv(self_s1 + static_cast<size_t>(peer) * chunk + i);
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
                   reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) +
                   rs_off) +
               my_start;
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
  const P* add_p = (opt_addend != nullptr)
                       ? reinterpret_cast<const P*>(opt_addend)
                       : nullptr;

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
          const int64_t exp_idx =
              expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) +
                               static_cast<int64_t>(r)) *
                                  5120)[vc];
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
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) +
              upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k)
          sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
      }
      sv_reg[j] = sv;
      const size_t dst_idx =
          (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) *
              kVecCols +
          vc;
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) +
            byte_off);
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
  const float* ap =
      (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;

  float sq = 0.0f;
#pragma unroll
  for (int j = 0; j < kIters; ++j) {
    const int off = lt + j * BlockThreads;
    if (off < kVpb) {
      const int vc = vc_base + off;
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(sv_reg[j].data[k]);
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        const P pv = ld_vec128_cv(
            self_base +
            (static_cast<size_t>(tok) * 8 + static_cast<size_t>(peer)) *
                kVecCols +
            vc);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k)
        acc[k] = upcast_s(downcast_s<nv_bfloat16>(acc[k]));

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
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) +
              c1 * upcast_s(u1.data[k]) + c2 * upcast_s(u2.data[k]) +
              c3 * upcast_s(u3.data[k]));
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
    for (int off = 16; off > 0; off >>= 1)
      sq += __shfl_down_sync(0xffffffffu, sq, off);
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
          tot_sq +=
              *reinterpret_cast<const volatile float*>(psq_buf + tok * 16 + s);
        }
        s_inv = rsqrtf(tot_sq * (1.0f / 5120.0f) + eps);
      }
      __syncthreads();
      const float inv = s_inv;
      for (int vc = lt; vc < kVecCols; vc += BlockThreads) {
        const P hv =
            ld_vec128_cv(norm_p + static_cast<size_t>(tok) * kVecCols + vc);
        const P nw = nw_p[vc];
        P ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          ov.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv.data[k]) * inv *
                                               upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = ov;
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
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr)
                       ? reinterpret_cast<const P*>(opt_addend)
                       : nullptr;

  const size_t tok_s1_rank =
      (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
  for (int vc = lt; vc < kVecCols; vc += 256) {
    const int g = tok * kVecCols + vc;
    float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < topk; ++s) {
      const int route = tok * topk + s;
      const int32_t r = route_rows[route];
      if (r >= 0) {
        const int64_t exp_idx =
            expert_ids[route] - static_cast<int64_t>(first_expert);
        const P ev = reinterpret_cast<const P*>(
            expert_output + (exp_idx * static_cast<int64_t>(capacity) +
                             static_cast<int64_t>(r)) *
                                5120)[vc];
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
                 reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[owner])) +
                 off) +
             tok_s1_rank;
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
    const P sv = ld_vec128_cv(self_s1 + tok_s1 +
                              static_cast<size_t>(rank) * kSlice + lt);
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = upcast_s(sv.data[k]);
#pragma unroll
    for (int p = 1; p < 8; ++p) {
      const int peer = (rank + p) & 7;
      const P pv = ld_vec128_cv(self_s1 + tok_s1 +
                                static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
    }
    P packed;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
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
  const float* ap =
      (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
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
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) +
              c1 * upcast_s(u1.data[k]) + c2 * upcast_s(u2.data[k]) +
              c3 * upcast_s(u3.data[k]));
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
    for (int d = 16; d > 0; d >>= 1)
      sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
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
          out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) *
                                                  inv * upcast_s(nw.data[k]));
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
  static_assert(BlockThreads == 128,
                "w9l_fused_push2s_1pass_w4a8 requires 128 threads");
  using P = typename packed_t<nv_bfloat16>::P;
  constexpr int kVecCols = 640;
  constexpr int kSlice = 80;
  const int lt = static_cast<int>(threadIdx.x);
  const int warp = lt >> 5;
  const int lane = lt & 31;
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr)
                       ? reinterpret_cast<const P*>(opt_addend)
                       : nullptr;

  // Stage 0 (Same-Block tok ownership, ALL 128 threads x 5 = 640 vecs/row =
  // zero idle threads!):
  for (int tok = static_cast<int>(blockIdx.x); tok < M;
       tok += static_cast<int>(gridDim.x)) {
    const size_t tok_s1_rank =
        (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
#pragma unroll
    for (int j = 0; j < 5; ++j) {
      const int vc = lt + j * 128;
      const int g = tok * kVecCols + vc;
      float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int s = 0; s < topk; ++s) {
        const int route = tok * topk + s;
        const int32_t r = route_rows[route];
        if (r >= 0) {
          const int64_t exp_idx =
              expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) +
                               static_cast<int64_t>(r)) *
                                  5120)[vc];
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
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) +
              upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k)
          sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
      }
      const int owner = vc / kSlice;
      const int sub = vc - owner * kSlice;
      P* dst = reinterpret_cast<P*>(reinterpret_cast<char*>(
                                        const_cast<void*>(_dp->ptrs[owner])) +
                                    off) +
               tok_s1_rank;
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
    for (int tok = static_cast<int>(blockIdx.x); tok < M;
         tok += static_cast<int>(gridDim.x)) {
      const size_t tok_s1 = static_cast<size_t>(tok) * 8 * kSlice;
      const P sv = ld_vec128_cv(self_s1 + tok_s1 +
                                static_cast<size_t>(rank) * kSlice + lt);
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = upcast_s(sv.data[k]);
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        const P pv = ld_vec128_cv(self_s1 + tok_s1 +
                                  static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
      const int g = tok * kVecCols + vc;
      st_vec128_wt(self_s2_rw + g, packed);
#pragma unroll
      for (int p = 1; p < 8; ++p) {
        const int peer = (rank + p) & 7;
        P* dst = reinterpret_cast<P*>(
            reinterpret_cast<char*>(const_cast<void*>(_dp->ptrs[peer])) +
            rs_off);
        st_vec128_wt(dst + g, packed);
      }
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 2 (Same-Block tok ownership: 100% coherent whole-row 1-pass mHC +
  // RMSNorm in registers!)
  const P* self_s2 = reinterpret_cast<const P*>(
      reinterpret_cast<const char*>(_dp->ptrs[rank]) + rs_off);
  const P* res_p = reinterpret_cast<const P*>(residual);
  P* res1_p = reinterpret_cast<P*>(res1_out);
  P* norm_p = (do_norm != 0) ? reinterpret_cast<P*>(norm_out) : nullptr;
  const P* nw_p = (do_norm != 0) ? reinterpret_cast<const P*>(norm_w) : nullptr;
  __shared__ float s_wsq[4];
  __shared__ float s_inv;

  for (int tok = static_cast<int>(blockIdx.x); tok < M;
       tok += static_cast<int>(gridDim.x)) {
    const float* hp = h_post + static_cast<size_t>(tok) * 4;
    const float* hc = h_comb + static_cast<size_t>(tok) * 16;
    const float* ap =
        (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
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
              hp_s * acc[k] + c0 * upcast_s(u0.data[k]) +
              c1 * upcast_s(u1.data[k]) + c2 * upcast_s(u2.data[k]) +
              c3 * upcast_s(u3.data[k]));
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
      for (int d = 16; d > 0; d >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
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
          out_v.data[k] = downcast_s<nv_bfloat16>(upcast_s(hv_reg[j].data[k]) *
                                                  inv * upcast_s(nw.data[k]));
        }
        norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
      }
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
  const size_t off =
      base_slot_bytes + static_cast<size_t>(slot_id & 3u) * slot_stride_bytes;
  const size_t rs_off = off + (slot_stride_bytes >> 1);
  const P* add_p = (opt_addend != nullptr)
                       ? reinterpret_cast<const P*>(opt_addend)
                       : nullptr;

  // Stage 0: combine local W4A8 experts + shared addend and push to slice owner
  // for each owned token
  for (int tok = bx; tok < M; tok += gx) {
    const size_t tok_s1_rank =
        (static_cast<size_t>(tok) * 8 + static_cast<size_t>(rank)) * kSlice;
    for (int vc = lt; vc < kVecCols; vc += 256) {
      const int g = tok * kVecCols + vc;
      float comb[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int s = 0; s < topk; ++s) {
        const int route = tok * topk + s;
        const int32_t r = route_rows[route];
        if (r >= 0) {
          const int64_t exp_idx =
              expert_ids[route] - static_cast<int64_t>(first_expert);
          const P ev = reinterpret_cast<const P*>(
              expert_output + (exp_idx * static_cast<int64_t>(capacity) +
                               static_cast<int64_t>(r)) *
                                  5120)[vc];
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
              upcast_s(downcast_s<nv_bfloat16>(comb[k])) +
              upcast_s(bv.data[k]));
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k)
          sv.data[k] = downcast_s<nv_bfloat16>(comb[k]);
      }
      const int owner = vc / kSlice;
      const int sub = vc - owner * kSlice;
      P* dst = reinterpret_cast<P*>(reinterpret_cast<char*>(
                                        const_cast<void*>(_dp->ptrs[owner])) +
                                    off) +
               tok_s1_rank;
      st_vec128_wt(dst + sub, sv);
    }
  }
  w9g_barrier_f1(sg, self_sg, rank);

  // Stage 1: reduce own 80-vec slice into s_red[80] and push to 7 peers for
  // each owned token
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
        const P pv = ld_vec128_cv(self_s1 + tok_s1 +
                                  static_cast<size_t>(peer) * kSlice + lt);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] += upcast_s(pv.data[k]);
      }
      P packed;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        packed.data[k] = downcast_s<nv_bfloat16>(acc[k]);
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

  // Stage 2: whole-row 1-pass mHC + RMSNorm in registers (hv_reg[3]) for each
  // owned token!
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
    const float* ap =
        (do_norm != 0) ? (h_pre + static_cast<size_t>(tok) * 4) : nullptr;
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
                hp_s * acc[k] + c0 * upcast_s(u0.data[k]) +
                c1 * upcast_s(u1.data[k]) + c2 * upcast_s(u2.data[k]) +
                c3 * upcast_s(u3.data[k]));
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
      for (int d = 16; d > 0; d >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, d, 32);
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
            out_v.data[k] = downcast_s<nv_bfloat16>(
                upcast_s(hv_reg[j].data[k]) * inv * upcast_s(nw.data[k]));
          }
          norm_p[static_cast<size_t>(tok) * kVecCols + vc] = out_v;
        }
      }
      __syncthreads();
    }
  }
}

}  // namespace xllm::kernel::musa::dsv41
