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
// Shared Phase-1 (0) GemmaRMSNorm+Residual + (1+2) in_proj_all prologue for
// 1-Kernel Mega-GDN. Reuses caller's state_fp32 NRAM (>= 385 KiB), wram_pool
// WRAM (512 KiB), and SRAM (512 KiB). Wave-3 optimizations:
//   - template <bool IsT1> eliminates all T>1 SRAM/loop/strided code from T=1
//   decode kernels (cuts I-cache misses!)
#include <bang.h>
#include <cnrt.h>
#include <math.h>
#include <stdint.h>

namespace gdn_lnip_pro {

constexpr int32_t kBankStride = 32 * 1024;

__mlu_func__ __attribute__((always_inline)) int32_t ln_align64(int32_t x) {
  return (x + 63) & ~63;
}

__mlu_func__ __attribute__((always_inline)) void ln_sync_cluster_mv() {
  __sync_cluster_wait(0, coreDim, false, true, false, false, true, false);
}

__mlu_func__ __attribute__((always_inline)) float
ln_nram_sum_f32(const float* src, int32_t width, float* scalar_buf) {
  __asm__ volatile(
      "sum.nram.f32 [%0], [%1], %2;\n\t" ::"r"(scalar_buf), "r"(src), "r"(width)
      : "memory");
  __sync_compute();
  return __load_nram(scalar_buf);
}

__mlu_func__ __attribute__((always_inline)) void
ln_ld3d_wram_io0(void* dst, const void* src, int32_t s0) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io0 [%[dst]], [%[src]], %[s0], %[d1], 15, %[s0], "
      "0, %[s0], 15, %[s0], 0;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [d1] "r"(kBankStride)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void
ln_ld3d_wram_io1(void* dst, const void* src, int32_t s0) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io1 [%[dst]], [%[src]], %[s0], %[d1], 15, %[s0], "
      "0, %[s0], 15, %[s0], 0;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [d1] "r"(kBankStride)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void
ln_load_tile64_io0(char* wram_slot, const bfloat16_t* src_64xk, int32_t k_len) {
  ln_ld3d_wram_io0(wram_slot, src_64xk, 4 * k_len * 2);
}

__mlu_func__ __attribute__((always_inline)) void
ln_load_tile64_io1(char* wram_slot, const bfloat16_t* src_64xk, int32_t k_len) {
  ln_ld3d_wram_io1(wram_slot, src_64xk, 4 * k_len * 2);
}

__mlu_func__ __attribute__((always_inline)) void ln_ld3d_rm_io0(void* dst,
                                                                const void* src,
                                                                int32_t s0,
                                                                int32_t vb,
                                                                int32_t rvb) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io0 [%[dst]], [%[src]], %[s0], %[s0], 3, %[bs], "
      "15, %[vb], 3, %[rvb], 15;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [bs] "r"(kBankStride),
      [vb] "r"(vb),
      [rvb] "r"(rvb)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void ln_ld3d_rm_io1(void* dst,
                                                                const void* src,
                                                                int32_t s0,
                                                                int32_t vb,
                                                                int32_t rvb) {
  __asm__ volatile(
      "ld.3d.async.wram.gdram.io1 [%[dst]], [%[src]], %[s0], %[s0], 3, %[bs], "
      "15, %[vb], 3, %[rvb], 15;\n\t" ::[dst] "r"(dst),
      [src] "r"(src),
      [s0] "r"(s0),
      [bs] "r"(kBankStride),
      [vb] "r"(vb),
      [rvb] "r"(rvb)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void
ln_move_cvt_f32_bf16(bfloat16_t* dst, const float* src, int32_t elems) {
  const int32_t nb = static_cast<uint32_t>(elems) >> 4;
  __asm__ volatile(
      "move.tiling.async.nram.nram.b32 [%[dst]], [%[src]], 64, 1, 0, 1, 0, "
      "%[nb], 64, 1, 0, 1, 0, "
      "64, 1, 0, 1, 0, %[nb], 32, 1, 0, 1, 0, .cvt.rn.bf16.f32();\n\t" ::
          [dst] "r"(dst),
      [src] "r"(src),
      [nb] "r"(nb)
      : "memory");
}

__mlu_func__ __attribute__((always_inline)) void ln_store_2d_io1(
    void* dst,
    const void* src,
    uint32_t size,
    uint32_t dst_stride,
    uint32_t src_stride,
    uint32_t segnum) {
  if (segnum == 0) {
    __asm__ volatile(
        "st.async.gdram.nram.io1 [%[dst]], [%[src]], %[sz];\n\t" ::[dst] "r"(
            dst),
        [src] "r"(src),
        [sz] "r"(size)
        : "memory");
  } else {
    __asm__ volatile(
        "st.stride.async.gdram.nram.io1 [%[dst]], [%[src]], %[size], "
        "%[dststride], "
        "%[srcstride], %[seg];\n\t" ::[dst] "r"(dst),
        [src] "r"(src),
        [size] "r"(size),
        [dststride] "r"(dst_stride),
        [srcstride] "r"(src_stride),
        [seg] "r"(segnum)
        : "memory");
  }
}

__mlu_func__ __attribute__((always_inline)) void ln_store_2d_io0(
    void* dst,
    const void* src,
    uint32_t size,
    uint32_t dst_stride,
    uint32_t src_stride,
    uint32_t segnum) {
  if (segnum == 0) {
    __asm__ volatile(
        "st.async.gdram.nram.io0 [%[dst]], [%[src]], %[sz];\n\t" ::[dst] "r"(
            dst),
        [src] "r"(src),
        [sz] "r"(size)
        : "memory");
  } else {
    __asm__ volatile(
        "st.stride.async.gdram.nram.io0 [%[dst]], [%[src]], %[size], "
        "%[dststride], "
        "%[srcstride], %[seg];\n\t" ::[dst] "r"(dst),
        [src] "r"(src),
        [size] "r"(size),
        [dststride] "r"(dst_stride),
        [srcstride] "r"(src_stride),
        [seg] "r"(segnum)
        : "memory");
  }
}

struct LnWideCursor {
  int32_t t0, ki, ti_loc, ng;
  __mlu_func__ __attribute__((always_inline)) void init(int32_t my_tpc,
                                                        int32_t n_grp_max) {
    t0 = 0;
    ki = 0;
    ti_loc = 0;
    ng = (my_tpc < n_grp_max) ? my_tpc : n_grp_max;
  }
  __mlu_func__ __attribute__((always_inline)) int32_t ti() const {
    return t0 + ti_loc;
  }
  __mlu_func__ __attribute__((always_inline)) void advance(int32_t my_tpc,
                                                           int32_t ks,
                                                           int32_t n_grp_max) {
    ++ti_loc;
    if (ti_loc == ng) {
      ti_loc = 0;
      ++ki;
      if (ki == ks) {
        ki = 0;
        t0 += ng;
        int32_t rem = my_tpc - t0;
        ng = (rem < n_grp_max) ? rem : n_grp_max;
      }
    }
  }
};

template <int32_t CO, int32_t KBlk>
__mlu_func__ __attribute__((always_inline)) void ln_wide_gemm_core(
    char* nram_reuse,
    int32_t nram_bytes,
    char* wram_reuse,
    const bfloat16_t* sram_xnorm,
    bfloat16_t* __restrict__ qkvz_out,
    const bfloat16_t* __restrict__ w_qkvz_rm,
    int32_t T,
    int32_t D,
    int32_t N_qkvz,
    int32_t& out_a_buf_total) {
  static_assert(CO == 64 || CO == 128);
  constexpr int32_t slot_stride = (CO == 128 ? 8 : 4) * KBlk * 2;
  static_assert(slot_stride <= 8192);
  const int32_t tid = clusterId * 4 + coreId;
  const int32_t ks = D / KBlk;
  const int32_t n_tiles_tot = N_qkvz / CO;
  const int32_t base_t = n_tiles_tot / 32;
  const int32_t rem_t = n_tiles_tot % 32;
  const int32_t my_t0 = tid * base_t + (tid < rem_t ? tid : rem_t);
  const int32_t my_tpc = base_t + (tid < rem_t ? 1 : 0);
  const int32_t my_col_base = my_t0 * CO;
  const int32_t total_steps = ks * my_tpc;

  const int32_t a_bytes = ln_align64(T * KBlk * 2);
  out_a_buf_total = 2 * a_bytes;
  if (my_tpc <= 0) return;

  const int32_t acc_tile_bytes = ln_align64(T * CO * 4);
  const int32_t bf_tile_bytes = ln_align64(T * CO * 2);
  int32_t n_grp_max =
      (nram_bytes - 2 * a_bytes - bf_tile_bytes) / acc_tile_bytes;
  if (n_grp_max > my_tpc) n_grp_max = my_tpc;
  if (n_grp_max < 1) n_grp_max = 1;

  bfloat16_t* a_buf[2] = {reinterpret_cast<bfloat16_t*>(nram_reuse),
                          reinterpret_cast<bfloat16_t*>(nram_reuse + a_bytes)};
  float* acc_all = reinterpret_cast<float*>(nram_reuse + 2 * a_bytes);
  bfloat16_t* bf_scratch = reinterpret_cast<bfloat16_t*>(
      nram_reuse + 2 * a_bytes + n_grp_max * acc_tile_bytes);

  const int32_t d_bytes = D * 2;
  const int32_t rd_bytes = 4 * d_bytes;
  const bfloat16_t* w_base = w_qkvz_rm + static_cast<int64_t>(my_col_base) * D;

  auto load_w = [&](int32_t slot, int32_t ki_idx, int32_t ti_idx, int32_t ch) {
    char* dst = wram_reuse + (slot & 3) * slot_stride;
    const bfloat16_t* src = w_base + static_cast<int64_t>(ti_idx * CO) * D +
                            static_cast<int64_t>(ki_idx) * KBlk;
    if constexpr (CO == 128) {
      const bfloat16_t* src1 = src + static_cast<int64_t>(64) * D;
      if (ch == 0) {
        ln_ld3d_rm_io1(dst, src, KBlk * 2, d_bytes, rd_bytes);
        ln_ld3d_rm_io1(dst + 4 * KBlk * 2, src1, KBlk * 2, d_bytes, rd_bytes);
      } else {
        ln_ld3d_rm_io0(dst, src, KBlk * 2, d_bytes, rd_bytes);
        ln_ld3d_rm_io0(dst + 4 * KBlk * 2, src1, KBlk * 2, d_bytes, rd_bytes);
      }
    } else {
      if (ch == 0)
        ln_ld3d_rm_io1(dst, src, KBlk * 2, d_bytes, rd_bytes);
      else
        ln_ld3d_rm_io0(dst, src, KBlk * 2, d_bytes, rd_bytes);
    }
  };

  auto load_a = [&](int32_t ab, int32_t ki_idx) {
    if (T == 1) {
      __memcpy_async(a_buf[ab],
                     sram_xnorm + ki_idx * KBlk,
                     static_cast<size_t>(KBlk) * 2,
                     SRAM2NRAM);
    } else {
      __memcpy_async(a_buf[ab],
                     sram_xnorm + ki_idx * KBlk,
                     static_cast<size_t>(KBlk) * 2,
                     SRAM2NRAM,
                     static_cast<size_t>(KBlk) * 2,
                     static_cast<size_t>(D) * 2,
                     T - 1);
    }
  };

  LnWideCursor wc;
  wc.init(my_tpc, n_grp_max);
  load_w(0, wc.ki, wc.ti(), 0);
  wc.advance(my_tpc, ks, n_grp_max);
  if (total_steps > 1) {
    load_w(1, wc.ki, wc.ti(), 1);
    wc.advance(my_tpc, ks, n_grp_max);
  }

  load_a(0, 0);
  __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
  if (ks > 1) {
    load_a(1, 1);
  }

  const uint32_t out_row_bytes = static_cast<uint32_t>(CO * 2);
  const uint32_t out_stride_bytes = static_cast<uint32_t>(N_qkvz * 2);
  const uint32_t out_seg = static_cast<uint32_t>(T - 1);

  int32_t s = 0;
  for (int32_t t0 = 0; t0 < my_tpc; t0 += n_grp_max) {
    const int32_t ng = (t0 + n_grp_max <= my_tpc) ? n_grp_max : (my_tpc - t0);
    const bool is_last_grp = (t0 + ng >= my_tpc);
    if (t0 > 0) {
      __sync_io();
      load_a(0, 0);
      __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
      if (ks > 1) {
        load_a(1, 1);
      }
    }

    for (int32_t ki = 0; ki < ks; ++ki) {
      if (ki > 0) {
        __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        if (ki + 1 < ks) {
          __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
          load_a((ki + 1) & 1, ki + 1);
        }
      }
      bfloat16_t* a_cur = a_buf[ki & 1];
#pragma clang loop unroll(disable)
      for (int32_t ti_loc = 0; ti_loc < ng; ++ti_loc, ++s) {
        const int32_t ch = s & 1;
        const int32_t slot = s & 3;
        const int32_t nxt_slot = (s + 2) & 3;
        if (ch == 0)
          __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
        else
          __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
        if (s + 2 < total_steps) {
          load_w(nxt_slot, wc.ki, wc.ti(), ch);
          wc.advance(my_tpc, ks, n_grp_max);
        }

        bfloat16_t* w_cur =
            reinterpret_cast<bfloat16_t*>(wram_reuse + slot * slot_stride);
        float* acc_ti =
            acc_all + static_cast<int64_t>(ti_loc) * (acc_tile_bytes / 4);
        if (ki == 0) {
          __bang_conv(acc_ti, a_cur, w_cur, KBlk, T, 1, 1, 1, 1, 1, CO);
        } else {
          __bang_conv_partial(
              acc_ti, a_cur, w_cur, acc_ti, KBlk, T, 1, 1, 1, 1, 1, CO);
        }
        if (s + 4 < total_steps) {
          if (ch == 0)
            __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
        }
        if (ki == ks - 1) {
          bfloat16_t* bf_slot =
              (ti_loc == 0) ? bf_scratch
                            : reinterpret_cast<bfloat16_t*>(
                                  acc_all + static_cast<int64_t>(ti_loc - 1) *
                                                (acc_tile_bytes / 4));
          __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
          ln_move_cvt_f32_bf16(bf_slot, acc_ti, T * CO);
        }
      }
    }

    if (is_last_grp) {
      __asm__ volatile("sync.pmv.cio1;\n\t" ::: "memory");
      for (int32_t j = 0; j < ng; ++j) {
        bfloat16_t* bf_s = (j == 0)
                               ? bf_scratch
                               : reinterpret_cast<bfloat16_t*>(
                                     acc_all + static_cast<int64_t>(j - 1) *
                                                   (acc_tile_bytes / 4));
        bfloat16_t* dst_ptr = qkvz_out + my_col_base + (t0 + j) * CO;
        ln_store_2d_io1(dst_ptr,
                        bf_s,
                        out_row_bytes,
                        out_stride_bytes,
                        out_row_bytes,
                        out_seg);
      }
    } else {
      __asm__ volatile("sync.pmv.cio0;\n\t" ::: "memory");
      __asm__ volatile("sync.pmv.cio1;\n\t" ::: "memory");
      for (int32_t j = 0; j < ng; ++j) {
        bfloat16_t* bf_s = (j == 0)
                               ? bf_scratch
                               : reinterpret_cast<bfloat16_t*>(
                                     acc_all + static_cast<int64_t>(j - 1) *
                                                   (acc_tile_bytes / 4));
        bfloat16_t* dst_ptr = qkvz_out + my_col_base + (t0 + j) * CO;
        if ((j & 1) == 0)
          ln_store_2d_io0(dst_ptr,
                          bf_s,
                          out_row_bytes,
                          out_stride_bytes,
                          out_row_bytes,
                          out_seg);
        else
          ln_store_2d_io1(dst_ptr,
                          bf_s,
                          out_row_bytes,
                          out_stride_bytes,
                          out_row_bytes,
                          out_seg);
      }
    }
  }
}

template <typename MetaFn, typename Job0Fn>
__mlu_func__ __attribute__((always_inline)) void run_ln_inproj_wide_rm(
    char* nram_reuse,
    int32_t nram_bytes,
    char* wram_reuse,
    char* sram_reuse,
    float* dummy_nram,
    bfloat16_t* __restrict__ qkvz_out,
    bfloat16_t* __restrict__ b_out,
    bfloat16_t* __restrict__ a_out,
    bfloat16_t* __restrict__ residual_out,
    const bfloat16_t* __restrict__ x,
    const bfloat16_t* __restrict__ residual,
    const void* __restrict__ in_norm_w,
    const bfloat16_t* __restrict__ w_qkvz_rm,
    const bfloat16_t* __restrict__ w_b_packed,
    const bfloat16_t* __restrict__ w_a_packed,
    const bfloat16_t* __restrict__ w_ba_rm,
    int32_t T,
    int32_t D,
    int32_t N_qkvz,
    float eps,
    int32_t in_nw_f32,
    int32_t ba_combined,
    MetaFn&& issue_p2_meta_io0,
    Job0Fn&& issue_p2_job0_io0_and_finalize) {
  const int32_t cid = clusterId;
  const int32_t lid = coreId;
  bfloat16_t* sram_xnorm = reinterpret_cast<bfloat16_t*>(sram_reuse);
  const int32_t sram_xnorm_bytes = ln_align64(T * D * 2);
  float* sram_ba_part = reinterpret_cast<float*>(sram_reuse + sram_xnorm_bytes);

  const int32_t base_r = T / 4;
  const int32_t rem_r = T % 4;
  const int32_t my_r0 = lid * base_r + (lid < rem_r ? lid : rem_r);
  const int32_t my_rows = base_r + (lid < rem_r ? 1 : 0);
  const bool write_res = (cid == 7);

  // ---- Phase 1A: 4-IPU-per-cluster GemmaRMSNorm + Residual into sram_xnorm
  // ---- cid == 7 streams residual_out directly on io1 (zero res_save_buf
  // NRAM!).
  if (__is_ipu()) {
    int32_t off = 0;
    float* w_plus1 = reinterpret_cast<float*>(nram_reuse + off);
    off += ln_align64(D * 4);
    bfloat16_t* nw_bf16 = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
    off += ln_align64(D * 2);
    float* scalar_buf = reinterpret_cast<float*>(nram_reuse + off);
    off += 128;

    const int32_t rem_nram = nram_bytes - off - 256;
    const int32_t per_r = write_res ? (D * 14) : (D * 12);
    int32_t R = rem_nram / per_r;
    if (R > 8) R = 8;
    if (R < 1) R = 1;

    bfloat16_t* x_in = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
    off += ln_align64(R * D * 2);
    bfloat16_t* res_in = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
    off += ln_align64(R * D * 2);
    bfloat16_t* res_out_b =
        write_res ? reinterpret_cast<bfloat16_t*>(nram_reuse + off) : x_in;
    if (write_res) off += ln_align64(R * D * 2);
    float* r_f32 = reinterpret_cast<float*>(nram_reuse + off);
    off += ln_align64(R * D * 4);
    float* sq_f32 = reinterpret_cast<float*>(nram_reuse + off);

    if (my_rows > 0) {
      if (in_nw_f32) {
        __memcpy_async(w_plus1,
                       reinterpret_cast<const float*>(in_norm_w),
                       static_cast<size_t>(D) * 4,
                       GDRAM2NRAM);
      } else {
        __memcpy_async(nw_bf16,
                       reinterpret_cast<const bfloat16_t*>(in_norm_w),
                       static_cast<size_t>(D) * 2,
                       GDRAM2NRAM);
      }
      const int32_t cur0 = (my_rows < R) ? my_rows : R;
      const size_t b0 = static_cast<size_t>(cur0) * D * 2;
      __memcpy_async(x_in, x + static_cast<int64_t>(my_r0) * D, b0, GDRAM2NRAM);
      __memcpy_async(
          res_in, residual + static_cast<int64_t>(my_r0) * D, b0, GDRAM2NRAM);
      __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");

      if (!in_nw_f32) {
        __bang_bfloat162float(w_plus1, nw_bf16, D);
      }
      __bang_add_scalar(w_plus1, w_plus1, 1.0f, D);
    }
    const float inv_D = 1.0f / static_cast<float>(D);

    for (int32_t r_off = 0; r_off < my_rows; r_off += R) {
      const int32_t cur_r = (r_off + R <= my_rows) ? R : (my_rows - r_off);
      const int32_t cur_elems = cur_r * D;
      if (r_off > 0) {
        const size_t cb = static_cast<size_t>(cur_elems) * 2;
        __memcpy_async(
            x_in, x + static_cast<int64_t>(my_r0 + r_off) * D, cb, GDRAM2NRAM);
        __memcpy_async(res_in,
                       residual + static_cast<int64_t>(my_r0 + r_off) * D,
                       cb,
                       GDRAM2NRAM);
        __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
        if (write_res) {
          __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
        }
      }
      __bang_bfloat162float(r_f32, x_in, cur_elems);
      __bang_bfloat162float(sq_f32, res_in, cur_elems);
      __bang_add(r_f32, r_f32, sq_f32, cur_elems);
      __bang_float2bfloat16_rn(res_out_b, r_f32, cur_elems);
      if (write_res) {
        __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
        ln_store_2d_io1(residual_out + static_cast<int64_t>(my_r0 + r_off) * D,
                        res_out_b,
                        static_cast<uint32_t>(cur_elems * 2),
                        0,
                        0,
                        0);
      }
      __bang_bfloat162float(r_f32, res_out_b, cur_elems);
      __bang_square(sq_f32, r_f32, cur_elems);

      for (int32_t i = 0; i < cur_r; ++i) {
        __asm__ volatile(
            "sum.nram.f32 [%0], [%1], %2;\n\t" ::"r"(scalar_buf + i),
            "r"(sq_f32 + i * D),
            "r"(D)
            : "memory");
      }
      __sync_compute();
      for (int32_t i = 0; i < cur_r; ++i) {
        const float s = __load_nram(scalar_buf + i);
        const float inv_rms = 1.0f / sqrtf(s * inv_D + eps);
        float* ri = r_f32 + i * D;
        __bang_mul_scalar(ri, ri, inv_rms, D);
        __bang_mul(ri, ri, w_plus1, D);
      }
      __bang_float2bfloat16_rn(res_in, r_f32, cur_elems);
      __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
      __memcpy_async(sram_xnorm + static_cast<int64_t>(my_r0 + r_off) * D,
                     res_in,
                     static_cast<size_t>(cur_elems) * 2,
                     NRAM2SRAM);
      if (r_off + R < my_rows) {
        __sync_move();
      }
    }
    if (write_res && my_rows > 0) {
      __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
      __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
    }
    ln_sync_cluster_mv();
  }

  // ---- Phase 1B: Zero-repack 4-slot WRAM GEMM (CO=128 or CO=64) ----
  int32_t a_buf_total = 0;
  if (__is_ipu()) {
    const bool use_co128 = ((N_qkvz % (32 * 128)) == 0);
    if (use_co128) {
      const int32_t tpc128 = (N_qkvz / 128) / 32;
      const int32_t need_k512 = 2 * ln_align64(T * 512 * 2) +
                                tpc128 * ln_align64(T * 128 * 4) +
                                ln_align64(T * 128 * 2);
      if ((D % 512) == 0 && need_k512 <= nram_bytes) {
        ln_wide_gemm_core<128, 512>(nram_reuse,
                                    nram_bytes,
                                    wram_reuse,
                                    sram_xnorm,
                                    qkvz_out,
                                    w_qkvz_rm,
                                    T,
                                    D,
                                    N_qkvz,
                                    a_buf_total);
      } else {
        ln_wide_gemm_core<128, 256>(nram_reuse,
                                    nram_bytes,
                                    wram_reuse,
                                    sram_xnorm,
                                    qkvz_out,
                                    w_qkvz_rm,
                                    T,
                                    D,
                                    N_qkvz,
                                    a_buf_total);
      }
    } else {
      ln_wide_gemm_core<64, 512>(nram_reuse,
                                 nram_bytes,
                                 wram_reuse,
                                 sram_xnorm,
                                 qkvz_out,
                                 w_qkvz_rm,
                                 T,
                                 D,
                                 N_qkvz,
                                 a_buf_total);
    }
  }

  // ---- Phase 1C: Cluster-distributed BA projection overlapped with qkvz_out
  // io1 stores! ----
  const int32_t k_ba = D / 4;
  const int32_t n_grp_ba = ba_combined ? 8 : 4;
  const int32_t grp_id_ba = ba_combined ? cid : (cid >> 1);
  const int32_t c_base = T / n_grp_ba;
  const int32_t c_rem = T % n_grp_ba;
  const int32_t c_r0 =
      grp_id_ba * c_base + (grp_id_ba < c_rem ? grp_id_ba : c_rem);
  const int32_t c_rows = c_base + (grp_id_ba < c_rem ? 1 : 0);

  if (__is_ipu()) {
    if (c_rows > 0) {
      const int32_t a_ba_bytes = ln_align64(c_rows * k_ba * 2);
      const int32_t ba_acc_bytes = ln_align64(c_rows * 64 * 4);
      const int32_t ba_red_bytes =
          4 * ba_acc_bytes + ln_align64(c_rows * 64 * 2);
      const int32_t ba_need = (a_ba_bytes + ba_acc_bytes > ba_red_bytes)
                                  ? (a_ba_bytes + ba_acc_bytes)
                                  : ba_red_bytes;
      if (ba_need > a_buf_total) {
        __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
        __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
      }
      __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
      if (w_b_packed != nullptr) {
        const bfloat16_t* w_ba_base =
            (ba_combined || ((cid & 1) == 0)) ? w_b_packed : w_a_packed;
        const bfloat16_t* w_ba_src =
            w_ba_base + static_cast<int64_t>(lid) * 64 * k_ba;
        ln_load_tile64_io0(wram_reuse, w_ba_src, k_ba);
      } else {
        ln_ld3d_rm_io0(
            wram_reuse, w_ba_rm + lid * k_ba, k_ba * 2, D * 2, 4 * D * 2);
      }
      bfloat16_t* a_ba = reinterpret_cast<bfloat16_t*>(nram_reuse);
      float* ba_acc = reinterpret_cast<float*>(nram_reuse + a_ba_bytes);
      if (c_rows == 1) {
        __memcpy_async(a_ba,
                       sram_xnorm + static_cast<int64_t>(c_r0) * D + lid * k_ba,
                       static_cast<size_t>(k_ba) * 2,
                       SRAM2NRAM);
      } else {
        __memcpy_async(a_ba,
                       sram_xnorm + static_cast<int64_t>(c_r0) * D + lid * k_ba,
                       static_cast<size_t>(k_ba) * 2,
                       SRAM2NRAM,
                       static_cast<size_t>(k_ba) * 2,
                       static_cast<size_t>(D) * 2,
                       c_rows - 1);
      }
      __asm__ volatile("sync.pio0.pmv.csimd;\n\t" ::: "memory");
      __bang_conv(ba_acc,
                  a_ba,
                  reinterpret_cast<bfloat16_t*>(wram_reuse),
                  k_ba,
                  c_rows,
                  1,
                  1,
                  1,
                  1,
                  1,
                  64);
      __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
      issue_p2_meta_io0();
      __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
      __memcpy_async(sram_ba_part + static_cast<int64_t>(lid) * c_rows * 64,
                     ba_acc,
                     static_cast<size_t>(c_rows) * 64 * 4,
                     NRAM2SRAM);
    } else {
      __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
      issue_p2_meta_io0();
    }
    if (c_rows > 0) {
      ln_sync_cluster_mv();
    }
  }

  if (__is_ipu()) {
    if (c_rows > 0) {
      const bool par4 = (c_rows >= 4) && ((c_rows & 3) == 0);
      if (par4 || lid == 0) {
        const int32_t elems = c_rows * 64;
        const int32_t sub_elems = par4 ? ((c_rows >> 2) * 64) : elems;
        const int32_t sub_off = par4 ? (lid * sub_elems) : 0;
        const int32_t f_bytes = ln_align64(sub_elems * 4);
        float* p0 = reinterpret_cast<float*>(nram_reuse);
        float* p1 = reinterpret_cast<float*>(nram_reuse + f_bytes);
        float* p2 = reinterpret_cast<float*>(nram_reuse + 2 * f_bytes);
        float* p3 = reinterpret_cast<float*>(nram_reuse + 3 * f_bytes);
        bfloat16_t* bf_ba =
            reinterpret_cast<bfloat16_t*>(nram_reuse + 4 * f_bytes);

        __memcpy_async(p0,
                       sram_ba_part + 0 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p1,
                       sram_ba_part + 1 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p2,
                       sram_ba_part + 2 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p3,
                       sram_ba_part + 3 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        __bang_add(p0, p0, p1, sub_elems);
        __bang_add(p2, p2, p3, sub_elems);
        __bang_add(p0, p0, p2, sub_elems);
        __bang_float2bfloat16_rn(bf_ba, p0, sub_elems);
        __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
        bfloat16_t* dst_ba = (ba_combined || ((cid & 1) == 0)) ? b_out : a_out;
        ln_store_2d_io1(dst_ba + static_cast<int64_t>(c_r0) * 64 + sub_off,
                        bf_ba,
                        static_cast<uint32_t>(sub_elems * 2),
                        0,
                        0,
                        0);
      }
    }
    __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
    issue_p2_job0_io0_and_finalize();
    asm volatile("sync.p.io1 15;" ::: "memory");
    asm volatile("sync.v.mv 15;" ::: "memory");
    __memcpy_async(dummy_nram + 8, dummy_nram, 32, NRAM2NRAM);
    __sync_move();
    __sync_all_ipu();
  }
}

template <bool IsT1 = false,
          bool WideD = false,
          bool AllowWideRm = WideD,
          typename MetaFn,
          typename Job0Fn>
__mlu_func__ __attribute__((always_inline)) void run_ln_inproj_prologue(
    char* nram_reuse,
    int32_t nram_bytes,
    char* wram_reuse,
    char* sram_reuse,
    float* dummy_nram,
    bfloat16_t* __restrict__ qkvz_out,
    bfloat16_t* __restrict__ b_out,
    bfloat16_t* __restrict__ a_out,
    bfloat16_t* __restrict__ residual_out,
    const bfloat16_t* __restrict__ x,
    const bfloat16_t* __restrict__ residual,
    const void* __restrict__ in_norm_w,
    const bfloat16_t* __restrict__ w_qkvz_packed,
    const bfloat16_t* __restrict__ w_b_packed,
    const bfloat16_t* __restrict__ w_a_packed,
    int32_t T_arg,
    int32_t D,
    int32_t N_qkvz,
    int32_t k_blk,
    float eps,
    int32_t in_nw_f32,
    int32_t ba_combined,
    MetaFn&& issue_p2_meta_io0,
    Job0Fn&& issue_p2_job0_io0_and_finalize,
    const bfloat16_t* __restrict__ w_qkvz_rm = nullptr,
    const bfloat16_t* __restrict__ w_ba_rm = nullptr) {
  const int32_t T = IsT1 ? 1 : T_arg;
  if constexpr (AllowWideRm) {
    if (w_qkvz_rm != nullptr &&
        (w_qkvz_packed == nullptr || (!IsT1 && (T > 32 || D >= 4096)))) {
      run_ln_inproj_wide_rm(nram_reuse,
                            nram_bytes,
                            wram_reuse,
                            sram_reuse,
                            dummy_nram,
                            qkvz_out,
                            b_out,
                            a_out,
                            residual_out,
                            x,
                            residual,
                            in_norm_w,
                            w_qkvz_rm,
                            w_b_packed,
                            w_a_packed,
                            w_ba_rm,
                            T,
                            D,
                            N_qkvz,
                            eps,
                            in_nw_f32,
                            ba_combined,
                            issue_p2_meta_io0,
                            issue_p2_job0_io0_and_finalize);
      return;
    }
  }
  const int32_t cid = clusterId;
  const int32_t lid = coreId;
  const int32_t tid = cid * 4 + lid;
  const int32_t ks = D / k_blk;
  const int32_t tiles_per_core = (N_qkvz / 64) / 32;
  const int32_t total_steps = tiles_per_core * ks;
  const int32_t slot_stride = 4 * k_blk * 2;
  const int32_t n_slots =
      (slot_stride <= 8192) ? 4 : ((slot_stride <= 10922) ? 3 : 2);
  const int64_t step_elems = static_cast<int64_t>(64) * k_blk;
  const bool do_ba = (cid == 0) || (!ba_combined && cid == 1);

  auto step_w_ptr = [&](int32_t s) -> const bfloat16_t* {
    return w_qkvz_packed + (static_cast<int64_t>(s) * 32 + tid) * step_elems;
  };

  bfloat16_t* sram_xnorm = reinterpret_cast<bfloat16_t*>(sram_reuse);
  const int32_t sram_xnorm_bytes = ln_align64(T * D * 2);
  float* sram_ba_part = reinterpret_cast<float*>(sram_reuse + sram_xnorm_bytes);

  int32_t my_r0 = 0;
  int32_t my_rows = T;
  if constexpr (!IsT1) {
    if (T > 1) {
      const int32_t base_r = T / 4;
      const int32_t rem_r = T % 4;
      my_r0 = lid * base_r + (lid < rem_r ? lid : rem_r);
      my_rows = base_r + (lid < rem_r ? 1 : 0);
    }
  }
  const bool write_res = IsT1 ? (cid >= 4 && (lid & 1) == 0)
                              : ((T == 1) ? (tid == 31) : (cid == 7));
  const int32_t res_col_w = IsT1 ? (D >> 3) : D;
  const int32_t res_col_off =
      IsT1 ? (((cid - 4) * 2 + (lid >> 1)) * res_col_w) : 0;
  const int32_t a_total_bytes = ln_align64(T * D * 2);
  bfloat16_t* a_slices = reinterpret_cast<bfloat16_t*>(nram_reuse);
  const int32_t res_save_bytes =
      (write_res && my_rows > 0)
          ? (IsT1 ? ln_align64(res_col_w * 2) : ln_align64(my_rows * D * 2))
          : 0;
  bfloat16_t* res_save_buf =
      reinterpret_cast<bfloat16_t*>(nram_reuse + nram_bytes - res_save_bytes);

  if (__is_ipu()) {
    ln_load_tile64_io1(wram_reuse + 0 * slot_stride, step_w_ptr(0), k_blk);

    if constexpr (IsT1) {
      int32_t off = a_total_bytes;
      float* w_plus1 = reinterpret_cast<float*>(nram_reuse + off);
      off += ln_align64(D * 4);
      bfloat16_t* nw_bf16 = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
      off += ln_align64(D * 2);
      float* scalar_buf = reinterpret_cast<float*>(nram_reuse + off);
      off += 128;
      bfloat16_t* x_in = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
      off += ln_align64(D * 2);
      bfloat16_t* res_in = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
      off += ln_align64(D * 2);
      float* r_f32 = reinterpret_cast<float*>(nram_reuse + off);
      off += ln_align64(D * 4);
      float* sq_f32 = reinterpret_cast<float*>(nram_reuse + off);

      if (in_nw_f32) {
        __memcpy_async(w_plus1,
                       reinterpret_cast<const float*>(in_norm_w),
                       static_cast<size_t>(D) * 4,
                       GDRAM2NRAM);
      } else {
        __memcpy_async(nw_bf16,
                       reinterpret_cast<const bfloat16_t*>(in_norm_w),
                       static_cast<size_t>(D) * 2,
                       GDRAM2NRAM);
      }
      const size_t b0 = static_cast<size_t>(D) * 2;
      __memcpy_async(x_in, x, b0, GDRAM2NRAM);
      __memcpy_async(res_in, residual, b0, GDRAM2NRAM);
      __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");

      if (total_steps > 1) {
        ln_load_tile64_io0(wram_reuse + 1 * slot_stride, step_w_ptr(1), k_blk);
      }

      if (!in_nw_f32) {
        __bang_bfloat162float(w_plus1, nw_bf16, D);
      }
      __bang_add_scalar(w_plus1, w_plus1, 1.0f, D);
      const float inv_D = 1.0f / static_cast<float>(D);

      __bang_bfloat162float(r_f32, x_in, D);
      __bang_bfloat162float(sq_f32, res_in, D);
      __bang_add(r_f32, r_f32, sq_f32, D);
      __bang_float2bfloat16_rn(x_in, r_f32, D);
      if (write_res) {
        __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
        __memcpy_async(res_save_buf,
                       x_in + res_col_off,
                       static_cast<size_t>(res_col_w) * 2,
                       NRAM2NRAM);
      }
      __bang_bfloat162float(r_f32, x_in, D);
      __bang_square(sq_f32, r_f32, D);
      const float s = ln_nram_sum_f32(sq_f32, D, scalar_buf);
      const float inv_rms = 1.0f / sqrtf(s * inv_D + eps);
      __bang_mul_scalar(r_f32, r_f32, inv_rms, D);
      __bang_mul(r_f32, r_f32, w_plus1, D);
      __bang_float2bfloat16_rn(a_slices, r_f32, D);
    } else {
      int32_t off = (T == 1) ? a_total_bytes : 0;
      float* w_plus1 = reinterpret_cast<float*>(nram_reuse + off);
      off += ln_align64(D * 4);
      bfloat16_t* nw_bf16 = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
      off += ln_align64(D * 2);
      float* scalar_buf = reinterpret_cast<float*>(nram_reuse + off);
      off += 128;

      const int32_t rem_nram = (nram_bytes - res_save_bytes) - off - 256;
      int32_t R = rem_nram / (D * 12);
      if (R > 8) R = 8;
      if (R < 1) R = 1;

      bfloat16_t* x_in = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
      off += ln_align64(R * D * 2);
      bfloat16_t* res_in = reinterpret_cast<bfloat16_t*>(nram_reuse + off);
      off += ln_align64(R * D * 2);
      float* r_f32 = reinterpret_cast<float*>(nram_reuse + off);
      off += ln_align64(R * D * 4);
      float* sq_f32 = reinterpret_cast<float*>(nram_reuse + off);

      if (my_rows > 0) {
        if (in_nw_f32) {
          __memcpy_async(w_plus1,
                         reinterpret_cast<const float*>(in_norm_w),
                         static_cast<size_t>(D) * 4,
                         GDRAM2NRAM);
        } else {
          __memcpy_async(nw_bf16,
                         reinterpret_cast<const bfloat16_t*>(in_norm_w),
                         static_cast<size_t>(D) * 2,
                         GDRAM2NRAM);
        }
        const int32_t cur0 = (my_rows < R) ? my_rows : R;
        const size_t b0 = static_cast<size_t>(cur0) * D * 2;
        __memcpy_async(
            x_in, x + static_cast<int64_t>(my_r0) * D, b0, GDRAM2NRAM);
        __memcpy_async(
            res_in, residual + static_cast<int64_t>(my_r0) * D, b0, GDRAM2NRAM);
        __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
      }

      bool step1_fired = false;
      if (my_rows <= R && total_steps > 1) {
        ln_load_tile64_io0(wram_reuse + 1 * slot_stride, step_w_ptr(1), k_blk);
        step1_fired = true;
      }

      if (my_rows > 0) {
        if (!in_nw_f32) {
          __bang_bfloat162float(w_plus1, nw_bf16, D);
        }
        __bang_add_scalar(w_plus1, w_plus1, 1.0f, D);
      }
      const float inv_D = 1.0f / static_cast<float>(D);

      for (int32_t r_off = 0; r_off < my_rows; r_off += R) {
        const int32_t cur_r = (r_off + R <= my_rows) ? R : (my_rows - r_off);
        const int32_t cur_elems = cur_r * D;
        if (r_off > 0) {
          const size_t cb = static_cast<size_t>(cur_elems) * 2;
          __memcpy_async(x_in,
                         x + static_cast<int64_t>(my_r0 + r_off) * D,
                         cb,
                         GDRAM2NRAM);
          __memcpy_async(res_in,
                         residual + static_cast<int64_t>(my_r0 + r_off) * D,
                         cb,
                         GDRAM2NRAM);
          __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
        }

        __bang_bfloat162float(r_f32, x_in, cur_elems);
        __bang_bfloat162float(sq_f32, res_in, cur_elems);
        __bang_add(r_f32, r_f32, sq_f32, cur_elems);
        bfloat16_t* res_dst_nram =
            write_res ? (res_save_buf + static_cast<int64_t>(r_off) * D) : x_in;
        __bang_float2bfloat16_rn(res_dst_nram, r_f32, cur_elems);
        __bang_bfloat162float(r_f32, res_dst_nram, cur_elems);
        __bang_square(sq_f32, r_f32, cur_elems);

        if (!step1_fired && (r_off + cur_r >= my_rows) && total_steps > 1) {
          ln_load_tile64_io0(
              wram_reuse + 1 * slot_stride, step_w_ptr(1), k_blk);
          step1_fired = true;
        }

        for (int32_t i = 0; i < cur_r; ++i) {
          __asm__ volatile(
              "sum.nram.f32 [%0], [%1], %2;\n\t" ::"r"(scalar_buf + i),
              "r"(sq_f32 + i * D),
              "r"(D)
              : "memory");
        }
        __sync_compute();
        for (int32_t i = 0; i < cur_r; ++i) {
          const float s = __load_nram(scalar_buf + i);
          const float inv_rms = 1.0f / sqrtf(s * inv_D + eps);
          float* ri = r_f32 + i * D;
          __bang_mul_scalar(ri, ri, inv_rms, D);
          __bang_mul(ri, ri, w_plus1, D);
        }

        if (T == 1) {
          __bang_float2bfloat16_rn(a_slices, r_f32, D);
        } else {
          __bang_float2bfloat16_rn(res_in, r_f32, cur_elems);
          __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
          __memcpy_async(sram_xnorm + static_cast<int64_t>(my_r0 + r_off) * D,
                         res_in,
                         static_cast<size_t>(cur_elems) * 2,
                         NRAM2SRAM);
          if (r_off + R < my_rows) {
            __sync_move();
          }
        }
      }

      if (!step1_fired && total_steps > 1) {
        ln_load_tile64_io0(wram_reuse + 1 * slot_stride, step_w_ptr(1), k_blk);
      }
    }
  }

  // Wave-6: Overlap do_ba conv + __sync_cluster() + reduce + b_out/a_out store
  // behind W_qkvz[last]! Wave-9: Compile-time WideD template (WideD=false ->
  // 100% zero-bloat mainline; WideD=true -> ba_fits_slot + 2-slice stream_a)!
  const int32_t k_ba = D / 4;
  const bool ba_fits_slot = WideD ? (k_ba <= k_blk) : true;
  const bool split_last_step =
      ba_fits_slot && (total_steps >= 2) && ((total_steps & 1) == 0);
  const bool early_ba = do_ba && split_last_step;
  const int32_t main_steps = split_last_step ? (total_steps - 1) : total_steps;
  const int32_t acc_bytes = ln_align64(T * 64 * 4);
  const int32_t bf_tile_bytes = ln_align64(T * 64 * 2);
  const int32_t a_slice_bytes = ln_align64(T * k_blk * 2);
  bool stream_a = false;
  bool defer_a_tail = false;
  if constexpr (WideD && !IsT1) {
    const int32_t ba_a_bytes = ln_align64(T * k_ba * 2);
    const int32_t ba_r_bytes = 4 * acc_bytes + bf_tile_bytes;
    const int32_t ba_work_bytes =
        do_ba ? ((ba_a_bytes > ba_r_bytes) ? ba_a_bytes : ba_r_bytes) : 0;
    const int32_t tail_need = 2 * acc_bytes + tiles_per_core * bf_tile_bytes +
                              ba_work_bytes + res_save_bytes;
    stream_a = (T > 1) && (ks > 2) && (a_total_bytes + tail_need > nram_bytes);
  }
  const int32_t a_buf_bytes =
      (WideD && !IsT1 && stream_a) ? (2 * a_slice_bytes) : a_total_bytes;
  const int32_t ba_red_off =
      a_buf_bytes + 2 * acc_bytes + tiles_per_core * bf_tile_bytes;

  if constexpr (!IsT1) {
    if (T > 1) {
      if (__is_ipu()) {
        ln_sync_cluster_mv();
        if (ks == 1) {
          __memcpy_async(
              a_slices, sram_xnorm, static_cast<size_t>(T) * D * 2, SRAM2NRAM);
        } else if (WideD && stream_a) {
          for (int32_t ki = 0; ki < 2; ++ki) {
            __memcpy_async(
                a_slices + static_cast<int64_t>(ki) * (a_slice_bytes / 2),
                sram_xnorm + ki * k_blk,
                static_cast<size_t>(k_blk) * 2,
                SRAM2NRAM,
                static_cast<size_t>(k_blk) * 2,
                static_cast<size_t>(D) * 2,
                T - 1);
          }
        } else if (main_steps >= 2) {
          __memcpy_async(a_slices,
                         sram_xnorm,
                         static_cast<size_t>(k_blk) * 2,
                         SRAM2NRAM,
                         static_cast<size_t>(k_blk) * 2,
                         static_cast<size_t>(D) * 2,
                         T - 1);
          __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
          for (int32_t ki = 1; ki < ks; ++ki) {
            __memcpy_async(a_slices + static_cast<int64_t>(ki) * T * k_blk,
                           sram_xnorm + ki * k_blk,
                           static_cast<size_t>(k_blk) * 2,
                           SRAM2NRAM,
                           static_cast<size_t>(k_blk) * 2,
                           static_cast<size_t>(D) * 2,
                           T - 1);
          }
          defer_a_tail = true;
        } else {
          for (int32_t ki = 0; ki < ks; ++ki) {
            __memcpy_async(a_slices + static_cast<int64_t>(ki) * T * k_blk,
                           sram_xnorm + ki * k_blk,
                           static_cast<size_t>(k_blk) * 2,
                           SRAM2NRAM,
                           static_cast<size_t>(k_blk) * 2,
                           static_cast<size_t>(D) * 2,
                           T - 1);
          }
        }
        if (!defer_a_tail) {
          __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        }
      }
    }
  }
  int32_t slot3 = 0;
  int32_t tile_i = 0;
  int32_t k_i = 0;

  if (__is_ipu()) {
    float* acc[2] = {
        reinterpret_cast<float*>(nram_reuse + a_buf_bytes),
        reinterpret_cast<float*>(nram_reuse + a_buf_bytes + acc_bytes)};
    bfloat16_t* bf_all =
        reinterpret_cast<bfloat16_t*>(nram_reuse + a_buf_bytes + 2 * acc_bytes);

    for (int32_t s = 0; s < main_steps; ++s) {
      const int32_t ch = s & 1;
      const int32_t slot =
          (n_slots == 4) ? (s & 3) : ((n_slots == 3) ? slot3 : ch);
      const int32_t nxt_slot =
          (n_slots == 4)
              ? ((s + 2) & 3)
              : ((n_slots == 3) ? ((slot3 == 0) ? 2 : (slot3 - 1)) : ch);
      const int32_t ab = tile_i & 1;

      if (ch == 0)
        __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
      else
        __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");

      if (n_slots >= 3) {
        if (s + 2 < total_steps) {
          if (ch == 0)
            ln_load_tile64_io1(
                wram_reuse + nxt_slot * slot_stride, step_w_ptr(s + 2), k_blk);
          else
            ln_load_tile64_io0(
                wram_reuse + nxt_slot * slot_stride, step_w_ptr(s + 2), k_blk);
        } else if (do_ba && ba_fits_slot && (s + 2 == total_steps)) {
          const bfloat16_t* w_ba_src = (cid == 0 ? w_b_packed : w_a_packed) +
                                       static_cast<int64_t>(lid) * 64 * k_ba;
          if (ch == 0)
            ln_load_tile64_io1(
                wram_reuse + nxt_slot * slot_stride, w_ba_src, k_ba);
          else
            ln_load_tile64_io0(
                wram_reuse + nxt_slot * slot_stride, w_ba_src, k_ba);
        }
      }

      if constexpr (WideD && !IsT1) {
        if (stream_a
                ? (s >= 2 || (k_i == 0 && tile_i >= 2))
                : ((s == 1 && defer_a_tail) || (k_i == 0 && tile_i >= 2))) {
          __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        }
      } else if ((s == 1 && defer_a_tail) || (k_i == 0 && tile_i >= 2)) {
        __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
      }

      bfloat16_t* a_cur =
          (WideD && !IsT1 && stream_a)
              ? (a_slices + static_cast<int64_t>(s & 1) * (a_slice_bytes / 2))
              : (a_slices + static_cast<int64_t>(k_i) * T * k_blk);
      bfloat16_t* w_cur =
          reinterpret_cast<bfloat16_t*>(wram_reuse + slot * slot_stride);
      if (k_i == 0) {
        __bang_conv(acc[ab], a_cur, w_cur, k_blk, T, 1, 1, 1, 1, 1, 64);
      } else {
        __bang_conv_partial(
            acc[ab], a_cur, w_cur, acc[ab], k_blk, T, 1, 1, 1, 1, 1, 64);
      }
      if constexpr (WideD && !IsT1) {
        if (stream_a && (s + 2 < total_steps)) {
          const int32_t nxt_ki = (k_i + 2 >= ks) ? (k_i + 2 - ks) : (k_i + 2);
          __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
          __memcpy_async(a_cur,
                         sram_xnorm + nxt_ki * k_blk,
                         static_cast<size_t>(k_blk) * 2,
                         SRAM2NRAM,
                         static_cast<size_t>(k_blk) * 2,
                         static_cast<size_t>(D) * 2,
                         T - 1);
        }
      }

      if (n_slots >= 3) {
        if ((s + n_slots < total_steps) ||
            (do_ba && ba_fits_slot && (s + n_slots == total_steps))) {
          if (((s + n_slots) & 1) == 0)
            __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
        }
        slot3 = (slot3 == 2) ? 0 : (slot3 + 1);
      } else {
        if (s + 2 < total_steps) {
          if (ch == 0) {
            __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
            ln_load_tile64_io1(
                wram_reuse + 0 * slot_stride, step_w_ptr(s + 2), k_blk);
          } else {
            __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
            ln_load_tile64_io0(
                wram_reuse + 1 * slot_stride, step_w_ptr(s + 2), k_blk);
          }
        } else if (do_ba && ba_fits_slot && (s + 2 == total_steps)) {
          const bfloat16_t* w_ba_src = (cid == 0 ? w_b_packed : w_a_packed) +
                                       static_cast<int64_t>(lid) * 64 * k_ba;
          if (ch == 0) {
            __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
            ln_load_tile64_io1(wram_reuse + 0 * slot_stride, w_ba_src, k_ba);
          } else {
            __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
            ln_load_tile64_io0(wram_reuse + 1 * slot_stride, w_ba_src, k_ba);
          }
        }
      }

      if (k_i == ks - 1) {
        __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
        ln_move_cvt_f32_bf16(
            bf_all + tile_i * (bf_tile_bytes / 2), acc[ab], T * 64);
        k_i = 0;
        ++tile_i;
      } else {
        ++k_i;
      }
    }
  }

  // Run do_ba (conv + cluster reduce + b_out/a_out io1 store) 100% overlapped
  // with W_qkvz[last] on io0!
  if (early_ba) {
    if (__is_ipu()) {
      float* acc[2] = {
          reinterpret_cast<float*>(nram_reuse + a_buf_bytes),
          reinterpret_cast<float*>(nram_reuse + a_buf_bytes + acc_bytes)};
      const int32_t ba_acc = ((tiles_per_core - 1) & 1) ^ 1;
      const int32_t ba_slot =
          (n_slots == 4)
              ? (total_steps & 3)
              : ((n_slots == 3) ? ((slot3 == 2) ? 0 : (slot3 + 1)) : 0);
      bfloat16_t* w_ba_wram =
          reinterpret_cast<bfloat16_t*>(wram_reuse + ba_slot * slot_stride);
      if constexpr (IsT1) {
        __asm__ volatile("sync.pio1.pmv.csimd;\n\t" ::: "memory");
        __bang_conv(acc[ba_acc],
                    a_slices + lid * k_ba,
                    w_ba_wram,
                    k_ba,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    64);
      } else if (T == 1) {
        __asm__ volatile("sync.pio1.pmv.csimd;\n\t" ::: "memory");
        __bang_conv(acc[ba_acc],
                    a_slices + lid * k_ba,
                    w_ba_wram,
                    k_ba,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    64);
      } else {
        bfloat16_t* a_ba =
            reinterpret_cast<bfloat16_t*>(nram_reuse + ba_red_off);
        __memcpy_async(a_ba,
                       sram_xnorm + lid * k_ba,
                       static_cast<size_t>(k_ba) * 2,
                       SRAM2NRAM,
                       static_cast<size_t>(k_ba) * 2,
                       static_cast<size_t>(D) * 2,
                       T - 1);
        __asm__ volatile("sync.pio1.pmv.csimd;\n\t" ::: "memory");
        __bang_conv(acc[ba_acc], a_ba, w_ba_wram, k_ba, T, 1, 1, 1, 1, 1, 64);
      }
      __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
      __memcpy_async(sram_ba_part + static_cast<int64_t>(lid) * T * 64,
                     acc[ba_acc],
                     static_cast<size_t>(T) * 64 * 4,
                     NRAM2SRAM);
      ln_sync_cluster_mv();
      const bool par4_ba = (!IsT1) && (T >= 4) && ((T & 3) == 0);
      if (par4_ba || lid == 0) {
        const int32_t elems = T * 64;
        const int32_t sub_elems = par4_ba ? ((T >> 2) * 64) : elems;
        const int32_t sub_off = par4_ba ? (lid * sub_elems) : 0;
        const int32_t f_bytes = ln_align64(sub_elems * 4);
        float* p0 = reinterpret_cast<float*>(nram_reuse + ba_red_off);
        float* p1 = reinterpret_cast<float*>(nram_reuse + ba_red_off + f_bytes);
        float* p2 =
            reinterpret_cast<float*>(nram_reuse + ba_red_off + 2 * f_bytes);
        float* p3 =
            reinterpret_cast<float*>(nram_reuse + ba_red_off + 3 * f_bytes);
        bfloat16_t* bf_ba = reinterpret_cast<bfloat16_t*>(
            nram_reuse + ba_red_off + 4 * f_bytes);

        __memcpy_async(p0,
                       sram_ba_part + 0 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p1,
                       sram_ba_part + 1 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p2,
                       sram_ba_part + 2 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p3,
                       sram_ba_part + 3 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        __bang_add(p0, p0, p1, sub_elems);
        __bang_add(p2, p2, p3, sub_elems);
        __bang_add(p0, p0, p2, sub_elems);
        __bang_float2bfloat16_rn(bf_ba, p0, sub_elems);
        __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
        bfloat16_t* dst_ba = (cid == 0) ? b_out : a_out;
        ln_store_2d_io1(dst_ba + sub_off,
                        bf_ba,
                        static_cast<uint32_t>(sub_elems * 2),
                        0,
                        0,
                        0);
      }
    }
  }

  if (__is_ipu()) {
    float* acc[2] = {
        reinterpret_cast<float*>(nram_reuse + a_buf_bytes),
        reinterpret_cast<float*>(nram_reuse + a_buf_bytes + acc_bytes)};
    bfloat16_t* bf_all =
        reinterpret_cast<bfloat16_t*>(nram_reuse + a_buf_bytes + 2 * acc_bytes);
    const int32_t my_col_base = tid * tiles_per_core * 64;

    auto store_qkvz_tiles_io1 = [&]() {
      if constexpr (IsT1) {
        ln_store_2d_io1(qkvz_out + my_col_base,
                        bf_all,
                        static_cast<uint32_t>(tiles_per_core * 64 * 2),
                        0,
                        0,
                        0);
      } else if (T == 1) {
        ln_store_2d_io1(qkvz_out + my_col_base,
                        bf_all,
                        static_cast<uint32_t>(tiles_per_core * 64 * 2),
                        0,
                        0,
                        0);
      } else {
#pragma clang loop unroll(disable)
        for (int32_t ti = 0; ti < tiles_per_core; ++ti) {
          ln_store_2d_io1(qkvz_out + my_col_base + ti * 64,
                          bf_all + ti * (bf_tile_bytes / 2),
                          64 * 2,
                          static_cast<uint32_t>(N_qkvz * 2),
                          64 * 2,
                          static_cast<uint32_t>(T - 1));
        }
      }
    };

    if (split_last_step) {
      // Final step s = total_steps - 1 (always odd -> io0!): overlap
      // issue_p2_meta_io0() BEFORE conv!
      const int32_t last_slot = (n_slots == 4) ? ((total_steps - 1) & 3)
                                               : ((n_slots == 3) ? slot3 : 1);
      const int32_t ab = tile_i & 1;
      __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
      issue_p2_meta_io0();
      if ((WideD && !IsT1 && stream_a) || (k_i == 0 && tile_i >= 2)) {
        __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
      }
      bfloat16_t* a_cur =
          (WideD && !IsT1 && stream_a)
              ? (a_slices + static_cast<int64_t>((total_steps - 1) & 1) *
                                (a_slice_bytes / 2))
              : (a_slices + static_cast<int64_t>(k_i) * T * k_blk);
      bfloat16_t* w_cur =
          reinterpret_cast<bfloat16_t*>(wram_reuse + last_slot * slot_stride);
      if (k_i == 0) {
        __bang_conv(acc[ab], a_cur, w_cur, k_blk, T, 1, 1, 1, 1, 1, 64);
      } else {
        __bang_conv_partial(
            acc[ab], a_cur, w_cur, acc[ab], k_blk, T, 1, 1, 1, 1, 1, 64);
      }
      __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
      ln_move_cvt_f32_bf16(
          bf_all + tile_i * (bf_tile_bytes / 2), acc[ab], T * 64);
      __asm__ volatile("sync.pmv.cio1;\n\t" ::: "memory");
      if (write_res && my_rows > 0) {
        if constexpr (IsT1) {
          ln_store_2d_io1(residual_out + res_col_off,
                          res_save_buf,
                          static_cast<uint32_t>(res_col_w * 2),
                          0,
                          0,
                          0);
        } else {
          ln_store_2d_io1(residual_out + static_cast<int64_t>(my_r0) * D,
                          res_save_buf,
                          static_cast<uint32_t>(my_rows * D * 2),
                          0,
                          0,
                          0);
        }
      }
      store_qkvz_tiles_io1();
      // Guarantee last conv finished reading WRAM before single unified job0
      // below!
      __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
    } else if constexpr (IsT1) {
      if (do_ba) {
        bfloat16_t* w_ba_wram;
        if constexpr (!WideD) {
          const int32_t ba_ch = total_steps & 1;
          const int32_t ba_slot = (n_slots == 4)
                                      ? (total_steps & 3)
                                      : ((n_slots == 3) ? slot3 : ba_ch);
          w_ba_wram =
              reinterpret_cast<bfloat16_t*>(wram_reuse + ba_slot * slot_stride);
          if (ba_ch == 0)
            __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
        } else if (ba_fits_slot) {
          const int32_t ba_ch = total_steps & 1;
          const int32_t ba_slot = (n_slots == 4)
                                      ? (total_steps & 3)
                                      : ((n_slots == 3) ? slot3 : ba_ch);
          w_ba_wram =
              reinterpret_cast<bfloat16_t*>(wram_reuse + ba_slot * slot_stride);
          if (ba_ch == 0)
            __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
        } else {
          const bfloat16_t* w_ba_src = (cid == 0 ? w_b_packed : w_a_packed) +
                                       static_cast<int64_t>(lid) * 64 * k_ba;
          __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
          ln_load_tile64_io0(wram_reuse, w_ba_src, k_ba);
          __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
          w_ba_wram = reinterpret_cast<bfloat16_t*>(wram_reuse);
        }
        __bang_conv(acc[0],
                    a_slices + lid * k_ba,
                    w_ba_wram,
                    k_ba,
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    64);
        __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
        __memcpy_async(sram_ba_part + static_cast<int64_t>(lid) * 64,
                       acc[0],
                       static_cast<size_t>(64) * 4,
                       NRAM2SRAM);
      }
      __asm__ volatile("sync.pmv.cio1;\n\t" ::: "memory");
      if (write_res) {
        ln_store_2d_io1(residual_out + res_col_off,
                        res_save_buf,
                        static_cast<uint32_t>(res_col_w * 2),
                        0,
                        0,
                        0);
      }
      store_qkvz_tiles_io1();
      __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
      issue_p2_meta_io0();
      if (do_ba) {
        __sync_move();
      }
    } else {
      if (do_ba) {
        const int32_t ba_ch = total_steps & 1;
        const int32_t ba_slot = (n_slots == 4)
                                    ? (total_steps & 3)
                                    : ((n_slots == 3) ? slot3 : ba_ch);
        if (ba_fits_slot && ba_ch == 0) {
          __asm__ volatile("sync.pmv.cio0;\n\t" ::: "memory");
          if (T == 1) {
            ln_store_2d_io0(qkvz_out + my_col_base,
                            bf_all,
                            static_cast<uint32_t>(tiles_per_core * 64 * 2),
                            0,
                            0,
                            0);
          } else {
#pragma clang loop unroll(disable)
            for (int32_t ti = 0; ti < tiles_per_core; ++ti) {
              ln_store_2d_io0(qkvz_out + my_col_base + ti * 64,
                              bf_all + ti * (bf_tile_bytes / 2),
                              64 * 2,
                              static_cast<uint32_t>(N_qkvz * 2),
                              64 * 2,
                              static_cast<uint32_t>(T - 1));
            }
          }
        } else {
          __asm__ volatile("sync.pmv.cio1;\n\t" ::: "memory");
          store_qkvz_tiles_io1();
        }

        bfloat16_t* w_ba_wram = reinterpret_cast<bfloat16_t*>(
            wram_reuse + (ba_fits_slot ? (ba_slot * slot_stride) : 0));
        bfloat16_t* a_ba =
            reinterpret_cast<bfloat16_t*>(nram_reuse + ba_red_off);
        if constexpr (WideD) {
          if (!ba_fits_slot) {
            const bfloat16_t* w_ba_src = (cid == 0 ? w_b_packed : w_a_packed) +
                                         static_cast<int64_t>(lid) * 64 * k_ba;
            __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
            ln_load_tile64_io0(wram_reuse, w_ba_src, k_ba);
          }
        }
        if (T == 1) {
          if (!ba_fits_slot || ba_ch != 0)
            __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.pio1.csimd;\n\t" ::: "memory");
          __bang_conv(acc[0],
                      a_slices + lid * k_ba,
                      w_ba_wram,
                      k_ba,
                      1,
                      1,
                      1,
                      1,
                      1,
                      1,
                      64);
        } else {
          __memcpy_async(a_ba,
                         sram_xnorm + lid * k_ba,
                         static_cast<size_t>(k_ba) * 2,
                         SRAM2NRAM,
                         static_cast<size_t>(k_ba) * 2,
                         static_cast<size_t>(D) * 2,
                         T - 1);
          if (!ba_fits_slot || ba_ch != 0)
            __asm__ volatile("sync.pio0.pmv.csimd;\n\t" ::: "memory");
          else
            __asm__ volatile("sync.pio1.pmv.csimd;\n\t" ::: "memory");
          __bang_conv(acc[0], a_ba, w_ba_wram, k_ba, T, 1, 1, 1, 1, 1, 64);
        }
        __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
        issue_p2_meta_io0();

        __asm__ volatile("sync.psimd.cmv;\n\t" ::: "memory");
        __memcpy_async(sram_ba_part + static_cast<int64_t>(lid) * T * 64,
                       acc[0],
                       static_cast<size_t>(T) * 64 * 4,
                       NRAM2SRAM);
      } else {
        __asm__ volatile("sync.pmv.cio1;\n\t" ::: "memory");
        if (write_res && my_rows > 0) {
          ln_store_2d_io1(residual_out + static_cast<int64_t>(my_r0) * D,
                          res_save_buf,
                          static_cast<uint32_t>(my_rows * D * 2),
                          0,
                          0,
                          0);
        }
        store_qkvz_tiles_io1();
        __asm__ volatile("sync.psimd.cio0;\n\t" ::: "memory");
        issue_p2_meta_io0();
      }
    }
  }

  if (do_ba && !early_ba) {
    if (__is_ipu()) {
      ln_sync_cluster_mv();
      const bool par4_ba = (!IsT1) && (T >= 4) && ((T & 3) == 0);
      if (par4_ba || lid == 0) {
        const int32_t elems = T * 64;
        const int32_t sub_elems = par4_ba ? ((T >> 2) * 64) : elems;
        const int32_t sub_off = par4_ba ? (lid * sub_elems) : 0;
        const int32_t f_bytes = ln_align64(sub_elems * 4);
        float* p0 = reinterpret_cast<float*>(nram_reuse + ba_red_off);
        float* p1 = reinterpret_cast<float*>(nram_reuse + ba_red_off + f_bytes);
        float* p2 =
            reinterpret_cast<float*>(nram_reuse + ba_red_off + 2 * f_bytes);
        float* p3 =
            reinterpret_cast<float*>(nram_reuse + ba_red_off + 3 * f_bytes);
        bfloat16_t* bf_ba = reinterpret_cast<bfloat16_t*>(
            nram_reuse + ba_red_off + 4 * f_bytes);

        __memcpy_async(p0,
                       sram_ba_part + 0 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p1,
                       sram_ba_part + 1 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p2,
                       sram_ba_part + 2 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __memcpy_async(p3,
                       sram_ba_part + 3 * elems + sub_off,
                       static_cast<size_t>(sub_elems) * 4,
                       SRAM2NRAM);
        __asm__ volatile("sync.pmv.csimd;\n\t" ::: "memory");
        __bang_add(p0, p0, p1, sub_elems);
        __bang_add(p2, p2, p3, sub_elems);
        __bang_add(p0, p0, p2, sub_elems);
        __bang_float2bfloat16_rn(bf_ba, p0, sub_elems);
        __asm__ volatile("sync.psimd.cio1;\n\t" ::: "memory");
        bfloat16_t* dst_ba = (cid == 0) ? b_out : a_out;
        ln_store_2d_io1(dst_ba + sub_off,
                        bf_ba,
                        static_cast<uint32_t>(sub_elems * 2),
                        0,
                        0,
                        0);
      }
    }
  }

  // Single unified Phase-2 job0 prefetch + weight finalize (eliminates 2-3x
  // inline bloat across ALL Mega-GDN kernels!) Drain ONLY io1 (qkvz_out, b_out,
  // a_out, residual_out) WITHOUT stalling io0 (ssm_state[0])!
  if (__is_ipu()) {
    __asm__ volatile("sync.pio0.csimd;\n\t" ::: "memory");
    issue_p2_job0_io0_and_finalize();
    asm volatile("sync.p.io1 15;" ::: "memory");
    asm volatile("sync.v.mv 15;" ::: "memory");
    __memcpy_async(dummy_nram + 8, dummy_nram, 32, NRAM2NRAM);
    __sync_move();
    __sync_all_ipu();
  }
}

}  // namespace gdn_lnip_pro
