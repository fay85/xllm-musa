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
// Unified Pure BF16 + FP32 (ZERO FP16) MLU Union8
// Mega-Kernels. Covers all 9 HC readout scenes: regular, first, ready,
// draft_post, main_final, main_packed, main_buffer, mtp_final, mtp_packed.

#include <type_traits>

#include "kernels/mlu/bangc/src/qwen4_hc_bw/hc_primitives.h"

namespace hc_bw {

using namespace hc;

template <int H, int H_cl, bool Transient, bool kPacked>
__mlu_func__ inline void mpu_st_Y_tile(bfloat16_t* Y_cl,
                                       const bfloat16_t* sram_Y,
                                       int m_deal) {
  if constexpr (!kPacked) {
    const int rows4 = 4 * m_deal;
    const int r0 = rows4 >> 1;
    const int r1 = rows4 - r0;
    mpu_st_sram_2d_io0<Transient>(
        Y_cl, sram_Y, H_cl * 2, H * 2, H_cl * 2, r0 - 1);
    mpu_st_sram_2d_io1<Transient>(Y_cl + (int64_t)r0 * H,
                                  sram_Y + r0 * H_cl,
                                  H_cl * 2,
                                  H * 2,
                                  H_cl * 2,
                                  r1 - 1);
  } else {
    if (m_deal == 1) {
      mpu_st_sram_2d_io0<Transient>(Y_cl, sram_Y, H_cl * 2, H * 2, H_cl * 2, 1);
      mpu_st_sram_2d_io1<Transient>(Y_cl + (int64_t)2 * H,
                                    sram_Y + 2 * H_cl,
                                    H_cl * 2,
                                    H * 2,
                                    H_cl * 2,
                                    1);
    } else {
      constexpr int kYRowBytes = 5 * H * 2;
      constexpr int kSramTokBytes = 4 * H_cl * 2;
      mpu_st_sram_2d_io0<Transient>(Y_cl + (int64_t)0 * H,
                                    sram_Y + 0 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
      mpu_st_sram_2d_io0<Transient>(Y_cl + (int64_t)1 * H,
                                    sram_Y + 1 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
      mpu_st_sram_2d_io1<Transient>(Y_cl + (int64_t)2 * H,
                                    sram_Y + 2 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
      mpu_st_sram_2d_io1<Transient>(Y_cl + (int64_t)3 * H,
                                    sram_Y + 3 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
    }
  }
}

template <int H, int H_cl, bool Transient, bool kPacked>
__mlu_func__ inline void mpu_st_Y_tile_io0(bfloat16_t* Y_cl,
                                           const bfloat16_t* sram_Y,
                                           int m_deal) {
  if constexpr (!kPacked) {
    const int rows4 = 4 * m_deal;
    mpu_st_sram_2d_io0<Transient>(
        Y_cl, sram_Y, H_cl * 2, H * 2, H_cl * 2, rows4 - 1);
  } else {
    if (m_deal == 1) {
      mpu_st_sram_2d_io0<Transient>(Y_cl, sram_Y, H_cl * 2, H * 2, H_cl * 2, 3);
    } else {
      constexpr int kYRowBytes = 5 * H * 2;
      constexpr int kSramTokBytes = 4 * H_cl * 2;
      mpu_st_sram_2d_io0<Transient>(Y_cl + (int64_t)0 * H,
                                    sram_Y + 0 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
      mpu_st_sram_2d_io0<Transient>(Y_cl + (int64_t)1 * H,
                                    sram_Y + 1 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
      mpu_st_sram_2d_io0<Transient>(Y_cl + (int64_t)2 * H,
                                    sram_Y + 2 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
      mpu_st_sram_2d_io0<Transient>(Y_cl + (int64_t)3 * H,
                                    sram_Y + 3 * H_cl,
                                    H_cl * 2,
                                    kYRowBytes,
                                    kSramTokBytes,
                                    m_deal - 1);
    }
  }
}

template <int H, int H_cl, bool Transient>
__mlu_func__ inline void mpu_st_first_Y_tile(bfloat16_t* Y_cl,
                                             const bfloat16_t* sram_E,
                                             int m_deal) {
  constexpr int kYRowBytes = 4 * H * 2;
  const int seg = m_deal - 1;
  mpu_st_sram_2d_io0<Transient>(
      Y_cl + (int64_t)0 * H, sram_E, H_cl * 2, kYRowBytes, H_cl * 2, seg);
  mpu_st_sram_2d_io0<Transient>(
      Y_cl + (int64_t)1 * H, sram_E, H_cl * 2, kYRowBytes, H_cl * 2, seg);
  mpu_st_sram_2d_io1<Transient>(
      Y_cl + (int64_t)2 * H, sram_E, H_cl * 2, kYRowBytes, H_cl * 2, seg);
  mpu_st_sram_2d_io1<Transient>(
      Y_cl + (int64_t)3 * H, sram_E, H_cl * 2, kYRowBytes, H_cl * 2, seg);
}

// Helper: FP32 readout reduction (4 streams sum -> BF16; * 0.25f already folded
// into sigmoid_f32_hp_qtr!) + 2D GDRAM store
template <int H, int H_c, int kUStride, bool Transient, bool UseIO1>
__mlu_func__ inline void readout_reduce_and_store(
    bfloat16_t* U_dst_base,
    bfloat16_t* nram_U_bf16,
    float* nram_U_f32,
    const float* nram_up_mul_N_f32,
    int mb,
    int cid) {
  if constexpr (H == 2560) {
    const int off64 = (cid & 1) ? 16 : 0;
    const int off16 = (cid & 1) ? 0 : 64;
    float* ua_f32 = nram_U_f32;
    float* ub_f32 = nram_U_f32 + mb * 64;
    bfloat16_t* ua_bf16 = nram_U_bf16;
    bfloat16_t* ub_bf16 = nram_U_bf16 + mb * 64;
    __bang_sumpool(ua_f32, nram_up_mul_N_f32, 64, mb, 5, 1, 4, 5, 1);
    __bang_float2bfloat16_rn(ua_bf16, ua_f32, mb * 64);
    __bang_sumpool(ub_f32, nram_up_mul_N_f32 + 256, 16, mb, 20, 1, 4, 20, 1);
    __bang_float2bfloat16_rn(ub_bf16, ub_f32, mb * 16);
    if constexpr (UseIO1) {
      sync_psimd_cio1();
      st_nram_2d_io1<Transient>(
          U_dst_base + off64, ua_bf16, 64 * 2, kUStride * 2, 64 * 2, mb - 1);
      st_nram_2d_io1<false>(
          U_dst_base + off16, ub_bf16, 16 * 2, kUStride * 2, 16 * 2, mb - 1);
    } else {
      sync_psimd_cio0();
      st_nram_2d_io0<Transient>(
          U_dst_base + off64, ua_bf16, 64 * 2, kUStride * 2, 64 * 2, mb - 1);
      st_nram_2d_io0<false>(
          U_dst_base + off16, ub_bf16, 16 * 2, kUStride * 2, 16 * 2, mb - 1);
    }
  } else {
    __bang_sumpool(nram_U_f32, nram_up_mul_N_f32, H_c, mb, 4, 1, 4, 4, 1);
    __bang_float2bfloat16_rn(nram_U_bf16, nram_U_f32, mb * H_c);
    if constexpr (UseIO1) {
      sync_psimd_cio1();
      st_nram_2d_io1<Transient>(
          U_dst_base, nram_U_bf16, H_c * 2, kUStride * 2, H_c * 2, mb - 1);
    } else {
      sync_psimd_cio0();
      st_nram_2d_io0<Transient>(
          U_dst_base, nram_U_bf16, H_c * 2, kUStride * 2, H_c * 2, mb - 1);
    }
  }
}

// ============================================================================
// KERNEL 1: Single-Token Decode (M == 1, always kEarlyDownBf16 = true)
// ============================================================================
template <int H,
          int R,
          bool kHasB,
          bool kHasJ,
          bool kWriteY,
          bool kHasInject,
          bool kPacked,
          bool kFirst>
__mlu_global__ void hc_bw_decode_m1_kernel(
    const bfloat16_t* __restrict__ X,
    const bfloat16_t* __restrict__ B,
    const bfloat16_t* __restrict__ J_prev,
    const float* __restrict__ norm_w_f32,
    const bfloat16_t* __restrict__ W_down_packed,
    const bfloat16_t* __restrict__ W_inj_core,
    const bfloat16_t* __restrict__ W_up_packed,
    bfloat16_t* __restrict__ Y,
    bfloat16_t* __restrict__ U,
    bfloat16_t* __restrict__ J_new,
    float* __restrict__ ws_sumsq,
    float* __restrict__ ws_down,
    float* __restrict__ ws_j) {
  constexpr int H_c = H / 32;
  constexpr int H_cl = H / 8;
  constexpr int K_c = 4 * H_c;
  constexpr int R_sub = R / 4;
  constexpr int WDOWN_CHUNK = (R / 16) * K_c * (int)sizeof(bfloat16_t);
  constexpr int WINJ_BYTES = 4 * K_c * (int)sizeof(bfloat16_t);
  constexpr int WUP_CHUNK = (K_c / 16) * R * (int)sizeof(bfloat16_t);
  constexpr float kInvH = 1.0f / (float)H;
  constexpr int kUStride = kPacked ? (5 * H) : H;

  const int cl = clusterId;
  float* sram_norm_w = reinterpret_cast<float*>(sram_buf + 0);  // 5 KiB
  bfloat16_t* sram_X =
      reinterpret_cast<bfloat16_t*>(sram_buf + 8192);  // 2.5 KiB
  bfloat16_t* sram_B =
      reinterpret_cast<bfloat16_t*>(sram_buf + 16384);  // 640 B
  bfloat16_t* sram_J_in =
      reinterpret_cast<bfloat16_t*>(sram_buf + 20480);  // 64 B
  bfloat16_t* sram_Y =
      reinterpret_cast<bfloat16_t*>(sram_buf + 24576);  // 2.5 KiB
  float* sram_P =
      reinterpret_cast<float*>(sram_buf + 32768);  // 4*320*4 = 5 KiB
  float* sram_J = reinterpret_cast<float*>(sram_buf + 49152);  // 4*4*4 = 64 B
  bfloat16_t* sram_A =
      reinterpret_cast<bfloat16_t*>(sram_buf + 57344);  // 320*2 = 640 B

  if (__is_mpu()) {
    const bfloat16_t* X_cl = X + cl * H_cl;
    mpu_ld_sram_1d_io1(
        sram_norm_w, norm_w_f32 + (cl * 4) * K_c, 4 * K_c * (int)sizeof(float));
    if constexpr (kFirst) {
      mpu_ld_sram_2d_io0(sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, 0);
      barrier_arrive_local_pio0_pio1_5(20);
      __sync_io();
      mpu_st_first_Y_tile<H, H_cl, false>(Y + cl * H_cl, sram_X, 1);
      __sync_io();
      return;
    } else if constexpr (!kHasB) {
      mpu_ld_sram_2d_io0(sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, 3);
      barrier_arrive_local_pio0_pio1_5(20);
      __sync_io();
      return;
    } else {
      mpu_ld_sram_2d_io0(sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, 3);
      mpu_ld_sram_1d_io1(sram_B, B + cl * H_cl, H_cl * 2);
      if constexpr (kHasJ) {
        mpu_ld_sram_1d_io1(sram_J_in, J_prev, 8);
      }
      barrier_arrive_local_pio0_pio1_5(20);
      if constexpr (kWriteY) {
        barrier_sync_local_cio0_cio1_5(25);
        mpu_st_Y_tile<H, H_cl, false, kPacked>(Y + cl * H_cl, sram_Y, 1);
      }
      __sync_io();
      return;
    }
  }

  const int cid = coreId;
  const int gcore = cl * 4 + cid;

  bfloat16_t* nram_N_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 0);                 // 640 B
  float* nram_norm_w = reinterpret_cast<float*>(nram_buf + 2048);  // 1280 B
  float* nram_gain = reinterpret_cast<float*>(nram_buf + 4096);    // 64 B
  bfloat16_t* nram_J_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 4352);  // 64 B
  bfloat16_t* nram_X_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 8192);  // 640 B
  bfloat16_t* nram_B_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 10240);  // 160 B
  bfloat16_t* nram_Y_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 12288);               // 640 B
  float* nram_Y_f32 = reinterpret_cast<float*>(nram_buf + 16384);    // 1280 B
  float* nram_tmp_f32 = reinterpret_cast<float*>(nram_buf + 20480);  // 1280 B
  float* nram_B_f32 = reinterpret_cast<float*>(nram_buf + 24576);    // 320 B
  float* nram_local_sumsq = reinterpret_cast<float*>(nram_buf + 28672);  // 64 B
  float* nram_sumsq_32 =
      reinterpret_cast<float*>(nram_buf + 32768);  // 32*16*4 = 2 KiB
  float* nram_rstd = reinterpret_cast<float*>(nram_buf + 36864);     // 64 B
  float* nram_P_f32 = reinterpret_cast<float*>(nram_buf + 40960);    // 1280 B
  float* nram_J_pad64 = reinterpret_cast<float*>(nram_buf + 45056);  // 256 B
  float* nram_red_8 =
      reinterpret_cast<float*>(nram_buf + 49152);  // 8*80*4 = 2560 B
  float* nram_sig_f32 = reinterpret_cast<float*>(nram_buf + 57344);  // 320 B
  bfloat16_t* nram_A_sub_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 61440);  // 160 B
  bfloat16_t* nram_A_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 65536);           // 640 B
  float* nram_j_8 = reinterpret_cast<float*>(nram_buf + 69632);  // 512 B
  bfloat16_t* nram_jout_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 71680);
  float* nram_up_f32 = reinterpret_cast<float*>(nram_buf + 73728);  // 1280 B
  float* nram_N_f32 = reinterpret_cast<float*>(nram_buf + 77824);   // 1280 B
  float* nram_U_f32 = reinterpret_cast<float*>(nram_buf + 81920);   // 320 B
  bfloat16_t* nram_U_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 86016);  // 160 B

  bfloat16_t* wram_wdown = reinterpret_cast<bfloat16_t*>(wram_buf);
  bfloat16_t* wram_winj = reinterpret_cast<bfloat16_t*>(wram_buf + WDOWN_CHUNK);
  bfloat16_t* wram_wup =
      reinterpret_cast<bfloat16_t*>(wram_buf + kWramUpOffset);

  const bfloat16_t* w_down_core =
      W_down_packed + (int64_t)gcore * 16 * (WDOWN_CHUNK / 2);
  const bfloat16_t* w_up_core =
      W_up_packed + (int64_t)gcore * 16 * (WUP_CHUNK / 2);

  // Model-tuned Dual-IO W_down & W_up splits for M=1:
  //   Flash: 10+6 W_down, 12+4 W_up | Qwen4: 9+7 W_down, 13+3 W_up
  if constexpr (H == 2560) {
    ld_wram_ltN_io0<9>(wram_wdown, w_down_core, WDOWN_CHUNK);
  } else {
    ld_wram_ltN_io0<8>(wram_wdown, w_down_core, WDOWN_CHUNK);
  }
  if constexpr (kHasInject) {
    const bfloat16_t* w_inj_core = W_inj_core + (int64_t)gcore * (4 * K_c);
    ld_wram_lt0_io0(wram_winj, w_inj_core, WINJ_BYTES);
  }

  barrier_sync_local_cmv_5(20);
  __memcpy_async(
      nram_norm_w, sram_norm_w + cid * K_c, K_c * sizeof(float), SRAM2NRAM);

  // Stage 1: Combine (FP32 -> BF16 Y -> widen BF16 Y back to FP32 for RMSNorm!)
  if constexpr (kFirst) {
    __memcpy_async(
        nram_X_bf16, sram_X + cid * H_c, H_c * sizeof(bfloat16_t), SRAM2NRAM);
    sync_pmv_csimd();
    __bang_bfloat162float(nram_Y_f32, nram_X_bf16, H_c);
    __bang_mul(nram_tmp_f32, nram_Y_f32, nram_Y_f32, H_c);
    __bang_sumpool(nram_local_sumsq, nram_tmp_f32, 1, 1, H_c, 1, H_c, H_c, 1);
  } else if constexpr (!kHasB) {
    __memcpy_async(nram_X_bf16,
                   sram_X + cid * H_c,
                   H_c * sizeof(bfloat16_t),
                   SRAM2NRAM,
                   H_c * sizeof(bfloat16_t),
                   H_cl * sizeof(bfloat16_t),
                   3);
    sync_pmv_csimd();
    __bang_bfloat162float(nram_Y_f32, nram_X_bf16, K_c);
    __bang_mul(nram_tmp_f32, nram_Y_f32, nram_Y_f32, K_c);
    __bang_sumpool(nram_local_sumsq, nram_tmp_f32, 1, 4, H_c, 1, H_c, H_c, 1);
  } else {
    if constexpr (kHasJ) {
      __memcpy_async(nram_J_bf16, sram_J_in, 4 * sizeof(bfloat16_t), SRAM2NRAM);
    }
    __memcpy_async(
        nram_B_bf16, sram_B + cid * H_c, H_c * sizeof(bfloat16_t), SRAM2NRAM);
    __memcpy_async(nram_X_bf16,
                   sram_X + cid * H_c,
                   H_c * sizeof(bfloat16_t),
                   SRAM2NRAM,
                   H_c * sizeof(bfloat16_t),
                   H_cl * sizeof(bfloat16_t),
                   3);
    sync_pmv_csimd();
    if constexpr (kHasJ) {
      __bang_bfloat162float(nram_gain, nram_J_bf16, 16);
      compute_gain_f32(nram_gain, 16);
    }
    __bang_bfloat162float(nram_B_f32, nram_B_bf16, H_c);
    __bang_bfloat162float(nram_Y_f32, nram_X_bf16, K_c);
    if constexpr (kHasJ) {
      __sync_compute();
      for (int s = 0; s < 4; ++s) {
        float g = __load_nram(nram_gain + s);
        bang::experimental::fusor<float>(nram_Y_bf16 + s * H_c, nram_B_f32, H_c)
            .mul(g)
            .add(nram_Y_f32 + s * H_c)
            .cvt_rn<bfloat16_t>();
      }
    } else {
      for (int s = 0; s < 4; ++s) {
        bang::experimental::fusor<float>(nram_Y_bf16 + s * H_c, nram_B_f32, H_c)
            .mul(1.0f)
            .add(nram_Y_f32 + s * H_c)
            .cvt_rn<bfloat16_t>();
      }
    }
    // BF16 rounding requirement: round V -> BF16(Y), store Y, AND widen BF16(Y)
    // back to FP32 for RMSNorm!
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      __memcpy_async(sram_Y + cid * H_c,
                     nram_Y_bf16,
                     H_c * sizeof(bfloat16_t),
                     NRAM2SRAM,
                     H_cl * sizeof(bfloat16_t),
                     H_c * sizeof(bfloat16_t),
                     3);
      barrier_arrive_local_pmv_5(25);
    }
    __bang_bfloat162float(nram_Y_f32, nram_Y_bf16, K_c);
    __bang_mul(nram_tmp_f32, nram_Y_f32, nram_Y_f32, K_c);
    __bang_sumpool(nram_local_sumsq, nram_tmp_f32, 1, 4, H_c, 1, H_c, H_c, 1);
  }

  // Stage 2: Global FP32 sumsq reduction -> rstd -> N = BF16(unit + unit *
  // FP32(w))
  sync_psimd_cio1();
  st_nram_1d_io1(ws_sumsq + gcore * 16,
                 nram_local_sumsq,
                 (kFirst ? 1 : 4) * (int)sizeof(float));
  barrier_global_io1_only(11);
  ld_nram_1d_io1(nram_sumsq_32, ws_sumsq, 32 * 16 * (int)sizeof(float));
  sync_pio1_csimd();
  if constexpr (H == 2560) {
    ld_wram_ltN_io1<5>(wram_wdown + 10 * (kWramLtStride / 2),
                       w_down_core + 10 * (WDOWN_CHUNK / 2),
                       WDOWN_CHUNK);
  } else {
    ld_wram_ltN_io1<6>(wram_wdown + 9 * (kWramLtStride / 2),
                       w_down_core + 9 * (WDOWN_CHUNK / 2),
                       WDOWN_CHUNK);
  }
  addadd_nram_f32(nram_sumsq_32,
                  nram_sumsq_32,
                  nram_sumsq_32 + 128,
                  nram_sumsq_32 + 256,
                  128);
  __bang_add(nram_sumsq_32, nram_sumsq_32, nram_sumsq_32 + 384, 128);
  reduce8_inplace_f32(nram_sumsq_32, 16);
  bang::experimental::fusor<float>(nram_rstd, nram_sumsq_32, 16)
      .mul(kInvH)
      .add(1e-6f)
      .rsqrt();
  __sync_compute();

  if constexpr (kFirst) {
    float inv_rms = __load_nram(nram_rstd);
    __bang_mul_scalar(nram_Y_f32, nram_Y_f32, inv_rms, H_c);
    sync_psimd_cmv();
    for (int s = 1; s < 4; ++s) {
      __memcpy_async(
          nram_Y_f32 + s * H_c, nram_Y_f32, H_c * sizeof(float), NRAM2NRAM);
    }
    sync_pmv_csimd();
  } else {
    for (int s = 0; s < 4; ++s) {
      float inv_rms = __load_nram(nram_rstd + s);
      __bang_mul_scalar(
          nram_Y_f32 + s * H_c, nram_Y_f32 + s * H_c, inv_rms, H_c);
    }
  }

  float* unit_ptr = nram_Y_f32;
  if constexpr (H == 2560) {
    const int off64 = (cid & 1) ? 16 : 0;
    const int off16 = (cid & 1) ? 0 : 64;
    sync_psimd_cmv();
    __memcpy_async(nram_tmp_f32,
                   nram_Y_f32 + off64,
                   64 * sizeof(float),
                   NRAM2NRAM,
                   64 * sizeof(float),
                   80 * sizeof(float),
                   3);
    __memcpy_async(nram_tmp_f32 + 256,
                   nram_Y_f32 + off16,
                   16 * sizeof(float),
                   NRAM2NRAM,
                   16 * sizeof(float),
                   80 * sizeof(float),
                   3);
    sync_pmv_csimd();
    unit_ptr = nram_tmp_f32;
  }
  // N = BF16(unit + unit * FP32(w)) in 1 fused pass!
  bang::experimental::fusor<float>(nram_N_bf16, unit_ptr, K_c)
      .mul(nram_norm_w)
      .add(unit_ptr)
      .cvt_rn<bfloat16_t>();

  // Stage 3: Down + Injection GEMM (BF16 x BF16 -> FP32!)
  sync_pio0_csimd();
  sync_pio1_csimd();
  if constexpr (H == 2560) {
    ld_wram_ltN_io1<11>(wram_wup, w_up_core, WUP_CHUNK);
  } else {
    ld_wram_ltN_io1<12>(wram_wup, w_up_core, WUP_CHUNK);
  }
  conv_nram_bf16_f32(nram_P_f32, nram_N_bf16, wram_wdown, K_c, 1, R);
  sync_psimd_cmv();
  for (int d = 0; d < 4; ++d) {
    if (d != cid) {
      const int slot = (cid < d) ? cid : (cid - 1);
      __memcpy_async(sram_P + (d * 3 + slot) * R_sub,
                     nram_P_f32 + d * R_sub,
                     R_sub * sizeof(float),
                     NRAM2SRAM);
    }
  }
  if constexpr (kHasInject) {
    conv_nram_bf16_f32(nram_J_pad64, nram_N_bf16, wram_winj, K_c, 1, 64);
    sync_psimd_cmv();
    __memcpy_async(
        sram_J + cid * 4, nram_J_pad64, 4 * sizeof(float), NRAM2SRAM);
  }
  barrier_local_pmv_cmv_4(12);

  // Stage 4: FP32 Reduce-Scatter (compact 3-slot sram_P, 25% less MV traffic!)
  __memcpy_async(nram_red_8 + 0 * R_sub,
                 sram_P + (cid * 3 + 0) * R_sub,
                 R_sub * sizeof(float),
                 SRAM2NRAM);
  __memcpy_async(nram_red_8 + 1 * R_sub,
                 sram_P + (cid * 3 + 1) * R_sub,
                 R_sub * sizeof(float),
                 SRAM2NRAM);
  __memcpy_async(nram_red_8 + 2 * R_sub,
                 sram_P + (cid * 3 + 2) * R_sub,
                 R_sub * sizeof(float),
                 SRAM2NRAM);
  if constexpr (kHasInject) {
    if (cid == 3) {
      __memcpy_async(nram_j_8, sram_J, 16 * sizeof(float), SRAM2NRAM);
    }
  }
  sync_pmv_csimd();
  addadd_nram_f32(nram_red_8,
                  nram_P_f32 + cid * R_sub,
                  nram_red_8,
                  nram_red_8 + R_sub,
                  R_sub);
  __bang_add(nram_red_8, nram_red_8, nram_red_8 + 2 * R_sub, R_sub);
  sync_psimd_cio0();
  float* ws_cid = ws_down + cid * 8 * R_sub;
  st_nram_1d_io0(ws_cid + cl * R_sub, nram_red_8, R_sub * (int)sizeof(float));
  if constexpr (kHasInject) {
    if (cid == 3) {
      reduce4_inplace_f32(nram_j_8, 4);
      sync_psimd_cio0();
      st_nram_1d_io0(ws_j + cl * 4, nram_j_8, 4 * (int)sizeof(float));
    }
  }
  barrier_global_io0_only(13);

  ld_nram_1d_io0(nram_red_8, ws_cid, 8 * R_sub * (int)sizeof(float));
  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      ld_nram_1d_io0(nram_j_8, ws_j, 8 * 4 * (int)sizeof(float));
    }
  }
  sync_pio0_csimd();
  if constexpr (H == 2560) {
    ld_wram_ltN_io0<3>(wram_wup + 12 * (kWramLtStride / 2),
                       w_up_core + 12 * (WUP_CHUNK / 2),
                       WUP_CHUNK);
  } else {
    ld_wram_ltN_io0<2>(wram_wup + 13 * (kWramLtStride / 2),
                       w_up_core + 13 * (WUP_CHUNK / 2),
                       WUP_CHUNK);
  }
  reduce8_inplace_f32(nram_red_8, R_sub);

  // M=1 ALWAYS rounds D to BF16 before SiLU (both final & non-final M<=8/19)!
  __bang_float2bfloat16_rn(nram_A_sub_bf16, nram_red_8, R_sub);
  __bang_bfloat162float(nram_red_8, nram_A_sub_bf16, R_sub);
  sigmoid_f32_hp_qtr_div4(nram_sig_f32, nram_red_8, R_sub);
  mult_nram_bf16_f32(nram_A_sub_bf16, nram_red_8, nram_sig_f32, R_sub);

  sync_psimd_cmv();
  __memcpy_async(sram_A + cid * R_sub,
                 nram_A_sub_bf16,
                 R_sub * sizeof(bfloat16_t),
                 NRAM2SRAM);
  barrier_local_pmv_cmv_4(14);
  __memcpy_async(nram_A_bf16, sram_A, R * sizeof(bfloat16_t), SRAM2NRAM);
  // Hide b2f(N) behind sram_A MV copy + W_up IO0/IO1 wait!
  __bang_bfloat162float(nram_N_f32, nram_N_bf16, K_c);

  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      reduce8_inplace_f32(nram_j_8, 4);
      __bang_float2bfloat16_rn(nram_jout_bf16, nram_j_8, 4);
    }
  }

  // Stage 5: Up GEMM (BF16 x BF16 -> FP32) -> FP32 Sigmoid -> FP32 Readout ->
  // BF16 U
  sync_pmv_csimd();
  sync_pio0_csimd();
  sync_pio1_csimd();
  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      sync_psimd_cio1();
      st_nram_1d_io1(J_new, nram_jout_bf16, 4 * (int)sizeof(bfloat16_t));
    }
  }
  conv_nram_bf16_f32(nram_up_f32, nram_A_bf16, wram_wup, R, 1, K_c);
  sigmoid_f32_hp_qtr(nram_up_f32, nram_up_f32, K_c);
  __bang_mul(nram_up_f32, nram_up_f32, nram_N_f32, K_c);
  readout_reduce_and_store<H, H_c, kUStride, false, false>(
      U + gcore * H_c, nram_U_bf16, nram_U_f32, nram_up_f32, 1, cid);
  __sync_io();
}

// ============================================================================
// KERNEL 2: Small-M Single-Tile Decode (2 <= M <= 64)
//   Pure BF16+FP32, flat-slice Stage 4 (no M<4 corner cases!), exact
//   kEarlyDownBf16!
// ============================================================================
template <int H,
          int R,
          bool kHasB,
          bool kHasJ,
          bool kWriteY,
          bool kHasInject,
          bool kPacked,
          bool kFirst,
          bool kEarlyDownBf16,
          bool kStage5Split,
          bool kDirectSumsq>
__mlu_global__ void hc_bw_decode_small_kernel(
    const bfloat16_t* __restrict__ X,
    const bfloat16_t* __restrict__ B,
    const bfloat16_t* __restrict__ J_prev,
    const float* __restrict__ norm_w_f32,
    const bfloat16_t* __restrict__ W_down_packed,
    const bfloat16_t* __restrict__ W_inj_core,
    const bfloat16_t* __restrict__ W_up_packed,
    bfloat16_t* __restrict__ Y,
    bfloat16_t* __restrict__ U,
    bfloat16_t* __restrict__ J_new,
    float* __restrict__ ws_sumsq,
    float* __restrict__ ws_down,
    float* __restrict__ ws_j,
    int M,
    int j_stride) {
  constexpr int H_c = H / 32;
  constexpr int H_cl = H / 8;
  constexpr int K_c = 4 * H_c;
  constexpr int R_sub = R / 4;
  constexpr int WDOWN_CHUNK = (R / 16) * K_c * (int)sizeof(bfloat16_t);
  constexpr int WINJ_BYTES = 4 * K_c * (int)sizeof(bfloat16_t);
  constexpr int WUP_CHUNK = (K_c / 16) * R * (int)sizeof(bfloat16_t);
  constexpr float kInvH = 1.0f / (float)H;
  constexpr int kUStride = kPacked ? (5 * H) : H;

  const int cl = clusterId;
  const int m_deal = M;
  const int ms = (m_deal + 15) & ~15;
  const int rows4 = 4 * m_deal;
  const int rows4_pad = (rows4 + 15) & ~15;
  const int sumsq_rows = kFirst ? ms : (4 * ms);

  // SRAM map (fits easily in 1984 KiB for M <= 64, Flash peak ~740 KiB):
  float* sram_norm_w = reinterpret_cast<float*>(sram_buf + 0);          // 8K
  bfloat16_t* sram_X = reinterpret_cast<bfloat16_t*>(sram_buf + 8192);  // 160K
  bfloat16_t* sram_B = reinterpret_cast<bfloat16_t*>(sram_buf + 172032);  // 40K
  bfloat16_t* sram_J_in =
      reinterpret_cast<bfloat16_t*>(sram_buf + 212992);  // 4K
  bfloat16_t* sram_Y =
      reinterpret_cast<bfloat16_t*>(sram_buf + 217088);  // 160K
  float* sram_sumsq_local = reinterpret_cast<float*>(sram_buf + 380928);  // 8K
  float* sram_P =
      reinterpret_cast<float*>(sram_buf + 389120);  // 320K (4*64*320*4)
  float* sram_J = reinterpret_cast<float*>(sram_buf + 716800);            // 8K
  bfloat16_t* sram_A = reinterpret_cast<bfloat16_t*>(sram_buf + 724992);  // 40K

  if (__is_mpu()) {
    const bfloat16_t* X_cl = X + cl * H_cl;
    mpu_ld_sram_1d_io1(
        sram_norm_w, norm_w_f32 + (cl * 4) * K_c, 4 * K_c * (int)sizeof(float));
    if constexpr (kFirst) {
      mpu_ld_sram_2d_io0(sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, m_deal - 1);
      barrier_arrive_local_pio0_pio1_5(20);
      __sync_io();
      mpu_st_first_Y_tile<H, H_cl, false>(Y + cl * H_cl, sram_X, m_deal);
      __sync_io();
      return;
    } else if constexpr (!kHasB) {
      const int r0 = rows4 >> 1;
      const int r1 = rows4 - r0;
      mpu_ld_sram_2d_io0(sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, r0 - 1);
      mpu_ld_sram_2d_io1(sram_X + r0 * H_cl,
                         X_cl + (int64_t)r0 * H,
                         H_cl * 2,
                         H_cl * 2,
                         H * 2,
                         r1 - 1);
      barrier_arrive_local_pio0_pio1_5(20);
      __sync_io();
      return;
    } else {
      const bfloat16_t* B_cl = B + cl * H_cl;
      const int r0 = rows4 >> 1;
      const int r1 = rows4 - r0;
      mpu_ld_sram_2d_io0(sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, r0 - 1);
      mpu_ld_sram_2d_io1(sram_B, B_cl, H_cl * 2, H_cl * 2, H * 2, m_deal - 1);
      if constexpr (kHasJ) {
        mpu_ld_sram_2d_io1(sram_J_in, J_prev, 8, 8, j_stride * 2, m_deal - 1);
      }
      mpu_ld_sram_2d_io1(sram_X + r0 * H_cl,
                         X_cl + (int64_t)r0 * H,
                         H_cl * 2,
                         H_cl * 2,
                         H * 2,
                         r1 - 1);
      barrier_arrive_local_pio0_pio1_5(20);
      if constexpr (kWriteY) {
        barrier_sync_local_cio0_cio1_5(25);
        mpu_st_Y_tile<H, H_cl, false, kPacked>(Y + cl * H_cl, sram_Y, m_deal);
      }
      __sync_io();
      return;
    }
  }

  const int cid = coreId;
  const int gcore = cl * 4 + cid;
  const int h_elems = ms * H_c;
  const int n_elems_pad = 4 * h_elems;
  const int n_elems = m_deal * K_c;
  const int flat_total = m_deal * R;
  const int f_own = m_deal * R_sub;

  // Persistent NRAM header (44 KiB -> 452 KiB scratch)
  bfloat16_t* nram_N_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 0);  // 40K
  float* nram_norm_w = reinterpret_cast<float*>(nram_buf + 40960);  // 1280B
  float* nram_gainT = reinterpret_cast<float*>(nram_buf + 43008);   // 1K
  int8_t* scratch = nram_buf + 45056;                               // 452 KiB!

  // Stage 1+2 scratch
  float* nram_V_f32 = reinterpret_cast<float*>(scratch + 0);              // 80K
  float* nram_tmp_f32 = reinterpret_cast<float*>(scratch + 81920);        // 80K
  float* nram_unit_row_f32 = reinterpret_cast<float*>(scratch + 163840);  // 80K
  bfloat16_t* nram_YT_bf16 =
      reinterpret_cast<bfloat16_t*>(scratch + 245760);                   // 40K
  float* nram_BT_f32 = reinterpret_cast<float*>(scratch + 286720);       // 20K
  float* nram_local_sumsq = reinterpret_cast<float*>(scratch + 311296);  // 2K
  float* nram_sumsq_8 = reinterpret_cast<float*>(scratch + 315392);      // 16K
  float* nram_rstd = reinterpret_cast<float*>(scratch + 331776);         // 2K

  // Stage 3+4 scratch
  float* nram_P_f32 = reinterpret_cast<float*>(scratch + 0);        // 80K
  float* nram_J_pad64 = reinterpret_cast<float*>(scratch + 81920);  // 16K
  float* nram_red_8 =
      reinterpret_cast<float*>(scratch + 98304);  // 160K (8*64*80*4)
  float* nram_sig_f32 = reinterpret_cast<float*>(scratch + 262144);  // 20K
  bfloat16_t* nram_A_sub_bf16 =
      reinterpret_cast<bfloat16_t*>(scratch + 286720);           // 10K
  float* nram_j_8 = reinterpret_cast<float*>(scratch + 299008);  // 8K
  bfloat16_t* nram_jout_bf16 =
      reinterpret_cast<bfloat16_t*>(scratch + 307200);  // 1K

  // Stage 5 scratch
  bfloat16_t* nram_A_bf16 = reinterpret_cast<bfloat16_t*>(scratch + 0);  // 40K
  float* nram_up_f32 = reinterpret_cast<float*>(scratch + 40960);        // 80K
  float* nram_N_f32 = reinterpret_cast<float*>(scratch + 122880);        // 80K
  float* nram_U_f32 = reinterpret_cast<float*>(scratch + 204800);        // 20K
  bfloat16_t* nram_U_bf16 =
      reinterpret_cast<bfloat16_t*>(scratch + 229376);  // 10K

  bfloat16_t* wram_wdown = reinterpret_cast<bfloat16_t*>(wram_buf);
  bfloat16_t* wram_winj = reinterpret_cast<bfloat16_t*>(wram_buf + WDOWN_CHUNK);
  bfloat16_t* wram_wup =
      reinterpret_cast<bfloat16_t*>(wram_buf + kWramUpOffset);

  const bfloat16_t* w_down_core =
      W_down_packed + (int64_t)gcore * 16 * (WDOWN_CHUNK / 2);
  const bfloat16_t* w_up_core =
      W_up_packed + (int64_t)gcore * 16 * (WUP_CHUNK / 2);
  const bool small_m = (m_deal <= 16);

  // M-adaptive Dual-IO W_down & W_up split:
  //   small_m (M<=16 Flash, M<=12 Qwen4): 10+6 W_down & 10+6 W_up
  //   larger M (17..64 Flash, 13..64 Qwen4): 12+4 W_down & 16+0 W_up
  if (small_m) {
    ld_wram_ltN_io0<8>(wram_wdown, w_down_core, WDOWN_CHUNK);
  } else {
    ld_wram_ltN_io0<11>(wram_wdown, w_down_core, WDOWN_CHUNK);
  }
  if constexpr (kHasInject) {
    const bfloat16_t* w_inj_core = W_inj_core + (int64_t)gcore * (4 * K_c);
    ld_wram_lt0_io0(wram_winj, w_inj_core, WINJ_BYTES);
  }

  barrier_sync_local_cmv_5(20);
  __memcpy_async(
      nram_norm_w, sram_norm_w + cid * K_c, K_c * sizeof(float), SRAM2NRAM);

  // Stage 1: Load + Combine + Exact BF16(Y) round + sumsq
  if constexpr (kFirst) {
    trans_sramB_to_BT_f32_async<H_c, 0>(
        nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
    sync_pmv_csimd();
    __bang_mul(nram_tmp_f32, nram_V_f32, nram_V_f32, h_elems);
    __bang_sumpool(nram_local_sumsq, nram_tmp_f32, ms, 1, H_c, 1, H_c, H_c, 1);
  } else if constexpr (!kHasB) {
    // Overlap trans_sramX(2,3) MV WITH mul(0,1)+sumpool(0,1) SIMD!
    trans_sramX_2streams_f32_async<H_c, 0>(
        nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
    sync_pmv_csimd();
    trans_sramX_2streams_f32_async<H_c, 0>(nram_V_f32 + 2 * h_elems,
                                           sram_X + 2 * H_cl + cid * H_c,
                                           m_deal,
                                           ms,
                                           cid & 1);
    __bang_mul(nram_tmp_f32, nram_V_f32, nram_V_f32, 2 * h_elems);
    __bang_sumpool(
        nram_local_sumsq + 0 * ms, nram_tmp_f32, ms, 2, H_c, 1, H_c, H_c, 1);
    sync_pmv_csimd();
    __bang_mul(nram_tmp_f32,
               nram_V_f32 + 2 * h_elems,
               nram_V_f32 + 2 * h_elems,
               2 * h_elems);
    __bang_sumpool(
        nram_local_sumsq + 2 * ms, nram_tmp_f32, ms, 2, H_c, 1, H_c, H_c, 1);
  } else if constexpr (kHasJ) {
    // Overlap 4-stream X MV transpose-convert WITH compute_gain_f32 + 4x
    // cycle_mul(B, gain)!
    trans_sramJ_to_gainT_f32_async<0>(nram_gainT, sram_J_in, m_deal, ms);
    trans_sramB_to_BT_f32_async<H_c, 0>(
        nram_BT_f32, sram_B + cid * H_c, m_deal, ms, cid & 1);
    sync_pmv_csimd();
    trans_sramX_2streams_f32_async<H_c, 0>(
        nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
    trans_sramX_2streams_f32_async<H_c, 0>(nram_V_f32 + 2 * h_elems,
                                           sram_X + 2 * H_cl + cid * H_c,
                                           m_deal,
                                           ms,
                                           cid & 1);
    compute_gain_f32(nram_gainT, 4 * ms);
    for (int s = 0; s < 4; ++s) {
      __bang_cycle_mul(nram_tmp_f32 + s * h_elems,
                       nram_BT_f32,
                       nram_gainT + s * ms,
                       h_elems,
                       ms);
    }
    sync_pmv_csimd();
    bang::experimental::fusor<float>(nram_YT_bf16, nram_tmp_f32, n_elems_pad)
        .mul(1.0f)
        .add(nram_V_f32)
        .cvt_rn<bfloat16_t>();
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      trans_YT_bf16_to_sramY_bf16_async<H_c, 4>(
          sram_Y + cid * H_c, nram_YT_bf16, m_deal, ms);
      barrier_arrive_local_pmv_5(25);
    }
    __bang_bfloat162float(nram_V_f32, nram_YT_bf16, n_elems_pad);
    __bang_mul(nram_tmp_f32, nram_V_f32, nram_V_f32, n_elems_pad);
    __bang_sumpool(nram_local_sumsq, nram_tmp_f32, ms, 4, H_c, 1, H_c, H_c, 1);
  } else {
    // Overlap trans_sramX(2,3) MV WITH fusor(0,1) SIMD for draft_post (kHasB &&
    // !kHasJ)!
    trans_sramB_to_BT_f32_async<H_c, 0>(
        nram_BT_f32, sram_B + cid * H_c, m_deal, ms, cid & 1);
    trans_sramX_2streams_f32_async<H_c, 0>(
        nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
    sync_pmv_csimd();
    trans_sramX_2streams_f32_async<H_c, 0>(nram_V_f32 + 2 * h_elems,
                                           sram_X + 2 * H_cl + cid * H_c,
                                           m_deal,
                                           ms,
                                           cid & 1);
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 0 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 0 * h_elems)
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 1 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 1 * h_elems)
        .cvt_rn<bfloat16_t>();
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      trans_YT_bf16_to_sramY_bf16_async<H_c, 2>(
          sram_Y + cid * H_c, nram_YT_bf16, m_deal, ms);
    }
    // Hide b2f(0,1)+mul(0,1)+sumpool(0,1) behind trans_sramX(2,3) MV!
    __bang_bfloat162float(nram_V_f32, nram_YT_bf16, 2 * h_elems);
    __bang_mul(nram_tmp_f32, nram_V_f32, nram_V_f32, 2 * h_elems);
    __bang_sumpool(
        nram_local_sumsq + 0 * ms, nram_tmp_f32, ms, 2, H_c, 1, H_c, H_c, 1);
    sync_pmv_csimd();
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 2 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 2 * h_elems)
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 3 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 3 * h_elems)
        .cvt_rn<bfloat16_t>();
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      trans_YT_bf16_to_sramY_bf16_async<H_c, 2>(sram_Y + 2 * H_cl + cid * H_c,
                                                nram_YT_bf16 + 2 * h_elems,
                                                m_deal,
                                                ms);
      barrier_arrive_local_pmv_5(25);
    }
    __bang_bfloat162float(
        nram_V_f32 + 2 * h_elems, nram_YT_bf16 + 2 * h_elems, 2 * h_elems);
    __bang_mul(nram_tmp_f32,
               nram_V_f32 + 2 * h_elems,
               nram_V_f32 + 2 * h_elems,
               2 * h_elems);
    __bang_sumpool(
        nram_local_sumsq + 2 * ms, nram_tmp_f32, ms, 2, H_c, 1, H_c, H_c, 1);
  }

  // Stage 2: FP32 sumsq reduction -> rstd -> unit -> N_bf16
  if constexpr (kDirectSumsq) {
    // Direct 32-core ws_sumsq for M <= 16 (sumsq_rows <= 64): ELIMINATES local
    // barrier 21 + 2 MV copies!
    sync_psimd_cio1();
    st_nram_1d_io1(ws_sumsq + gcore * sumsq_rows,
                   nram_local_sumsq,
                   sumsq_rows * (int)sizeof(float));
    barrier_global_io1_only(11);
    ld_nram_1d_io1(
        nram_sumsq_8, ws_sumsq, 32 * sumsq_rows * (int)sizeof(float));
    sync_pio1_csimd();
    if (small_m) {
      ld_wram_ltN_io1<6>(wram_wdown + 9 * (kWramLtStride / 2),
                         w_down_core + 9 * (WDOWN_CHUNK / 2),
                         WDOWN_CHUNK);
    } else {
      ld_wram_ltN_io1<3>(wram_wdown + 12 * (kWramLtStride / 2),
                         w_down_core + 12 * (WDOWN_CHUNK / 2),
                         WDOWN_CHUNK);
    }
    addadd_nram_f32(nram_sumsq_8,
                    nram_sumsq_8,
                    nram_sumsq_8 + 8 * sumsq_rows,
                    nram_sumsq_8 + 16 * sumsq_rows,
                    8 * sumsq_rows);
    __bang_add(nram_sumsq_8,
               nram_sumsq_8,
               nram_sumsq_8 + 24 * sumsq_rows,
               8 * sumsq_rows);
    reduce8_inplace_f32(nram_sumsq_8, sumsq_rows);
  } else {
    sync_psimd_cmv();
    if (cid != 0) {
      __memcpy_async(sram_sumsq_local + cid * sumsq_rows,
                     nram_local_sumsq,
                     sumsq_rows * sizeof(float),
                     NRAM2SRAM);
    }
    barrier_local_pmv_cmv_4(21);
    if (cid == 0) {
      __memcpy_async(nram_sumsq_8,
                     sram_sumsq_local + sumsq_rows,
                     3 * sumsq_rows * sizeof(float),
                     SRAM2NRAM);
      sync_pmv_csimd();
      addadd_nram_f32(nram_sumsq_8,
                      nram_local_sumsq,
                      nram_sumsq_8,
                      nram_sumsq_8 + sumsq_rows,
                      sumsq_rows);
      __bang_add(nram_sumsq_8,
                 nram_sumsq_8,
                 nram_sumsq_8 + 2 * sumsq_rows,
                 sumsq_rows);
      sync_psimd_cio1();
      st_nram_1d_io1(ws_sumsq + cl * sumsq_rows,
                     nram_sumsq_8,
                     sumsq_rows * (int)sizeof(float));
    }
    barrier_global_io1_only(11);
    ld_nram_1d_io1(nram_sumsq_8, ws_sumsq, 8 * sumsq_rows * (int)sizeof(float));
    sync_pio1_csimd();
    if (small_m) {
      ld_wram_ltN_io1<6>(wram_wdown + 9 * (kWramLtStride / 2),
                         w_down_core + 9 * (WDOWN_CHUNK / 2),
                         WDOWN_CHUNK);
    } else {
      ld_wram_ltN_io1<3>(wram_wdown + 12 * (kWramLtStride / 2),
                         w_down_core + 12 * (WDOWN_CHUNK / 2),
                         WDOWN_CHUNK);
    }
    reduce8_inplace_f32(nram_sumsq_8, sumsq_rows);
  }
  bang::experimental::fusor<float>(nram_rstd, nram_sumsq_8, sumsq_rows)
      .mul(kInvH)
      .add(1e-6f)
      .rsqrt();

  if constexpr (kFirst) {
    __bang_cycle_mul(nram_V_f32, nram_V_f32, nram_rstd, h_elems, ms);
    sync_psimd_cmv();
    for (int s = 1; s < 4; ++s) {
      __memcpy_async(nram_V_f32 + s * h_elems,
                     nram_V_f32,
                     h_elems * sizeof(float),
                     NRAM2NRAM);
    }
    sync_pmv_csimd();
  } else {
    for (int s = 0; s < 4; ++s) {
      __bang_cycle_mul(nram_V_f32 + s * h_elems,
                       nram_V_f32 + s * h_elems,
                       nram_rstd + s * ms,
                       h_elems,
                       ms);
    }
  }

  // Exact FP32 transpose [4, H_c, ms] -> [m_deal, K_c] + HC RMSNorm affine
  // (2-way MV || VPU for M>=32!)
  if constexpr (kStage5Split) {
    const int m0 = (m_deal >> 5) << 4;
    const int m1 = m_deal - m0;
    const int e0 = m0 * K_c;
    const int e1 = m1 * K_c;
    sync_psimd_cmv();
    trans_unit_f32_to_row_f32_async<H_c>(
        nram_unit_row_f32, nram_V_f32, m0, ms, cid);
    sync_pmv_csimd();
    trans_unit_f32_to_row_f32_async<H_c>(
        nram_unit_row_f32 + e0, nram_V_f32 + m0, m1, ms, cid);
    __bang_cycle_mul(nram_tmp_f32, nram_unit_row_f32, nram_norm_w, e0, K_c);
    bang::experimental::fusor<float>(nram_N_bf16, nram_tmp_f32, e0)
        .mul(1.0f)
        .add(nram_unit_row_f32)
        .cvt_rn<bfloat16_t>();
    sync_pmv_csimd();
    __bang_cycle_mul(
        nram_tmp_f32 + e0, nram_unit_row_f32 + e0, nram_norm_w, e1, K_c);
    bang::experimental::fusor<float>(nram_N_bf16 + e0, nram_tmp_f32 + e0, e1)
        .mul(1.0f)
        .add(nram_unit_row_f32 + e0)
        .cvt_rn<bfloat16_t>();
  } else {
    sync_psimd_cmv();
    trans_unit_f32_to_row_f32_async<H_c>(
        nram_unit_row_f32, nram_V_f32, m_deal, ms, cid);
    sync_pmv_csimd();
    __bang_cycle_mul(
        nram_tmp_f32, nram_unit_row_f32, nram_norm_w, n_elems, K_c);
    bang::experimental::fusor<float>(nram_N_bf16, nram_tmp_f32, n_elems)
        .mul(1.0f)
        .add(nram_unit_row_f32)
        .cvt_rn<bfloat16_t>();
  }

  // Stage 3: Down + Injection GEMM (BF16 x BF16 -> FP32!)
  sync_pio0_csimd();
  sync_pio1_csimd();
  if (small_m) {
    ld_wram_ltN_io1<12>(wram_wup, w_up_core, WUP_CHUNK);
  } else {
    ld_wram_lt16_io1(wram_wup, w_up_core, WUP_CHUNK);
  }
  conv_nram_bf16_f32_auto2d(
      nram_P_f32, nram_N_bf16, wram_wdown, K_c, m_deal, R);
  sync_psimd_cmv();
  if constexpr (kStage5Split) {
    for (int d = 0; d < 4; ++d) {
      if (d != cid) {
        const int slot = (cid < d) ? cid : (cid - 1);
        __memcpy_async(sram_P + (d * 3 + slot) * f_own,
                       nram_P_f32 + d * f_own,
                       f_own * sizeof(float),
                       NRAM2SRAM);
      }
    }
  } else {
    __memcpy_async(sram_P + cid * flat_total,
                   nram_P_f32,
                   flat_total * sizeof(float),
                   NRAM2SRAM);
  }
  if constexpr (kHasInject) {
    conv_nram_bf16_f32(nram_J_pad64, nram_N_bf16, wram_winj, K_c, m_deal, 64);
    sync_psimd_cmv();
    __memcpy_async(sram_J + cid * rows4_pad,
                   nram_J_pad64,
                   4 * sizeof(float),
                   NRAM2SRAM,
                   4 * sizeof(float),
                   64 * sizeof(float),
                   m_deal - 1);
  }
  barrier_local_pmv_cmv_4(12);

  // Stage 4: Flat-slice FP32 Reduce-Scatter (each core owns f_own = m_deal *
  // R_sub floats!)
  const int f_off = cid * f_own;
  if constexpr (kStage5Split) {
    __memcpy_async(nram_red_8 + 0 * f_own,
                   sram_P + (cid * 3 + 0) * f_own,
                   f_own * sizeof(float),
                   SRAM2NRAM);
    __memcpy_async(nram_red_8 + 1 * f_own,
                   sram_P + (cid * 3 + 1) * f_own,
                   f_own * sizeof(float),
                   SRAM2NRAM);
    __memcpy_async(nram_red_8 + 2 * f_own,
                   sram_P + (cid * 3 + 2) * f_own,
                   f_own * sizeof(float),
                   SRAM2NRAM);
  } else {
    const int k0 = (cid + 1) & 3;
    const int k1 = (cid + 2) & 3;
    const int k2 = (cid + 3) & 3;
    __memcpy_async(nram_red_8 + 0 * f_own,
                   sram_P + k0 * flat_total + f_off,
                   f_own * sizeof(float),
                   SRAM2NRAM);
    __memcpy_async(nram_red_8 + 1 * f_own,
                   sram_P + k1 * flat_total + f_off,
                   f_own * sizeof(float),
                   SRAM2NRAM);
    __memcpy_async(nram_red_8 + 2 * f_own,
                   sram_P + k2 * flat_total + f_off,
                   f_own * sizeof(float),
                   SRAM2NRAM);
  }
  if constexpr (kHasInject) {
    if (cid == 3) {
      __memcpy_async(
          nram_j_8, sram_J, 4 * rows4_pad * sizeof(float), SRAM2NRAM);
    }
  }
  sync_pmv_csimd();

  addadd_nram_f32(
      nram_red_8, nram_P_f32 + f_off, nram_red_8, nram_red_8 + f_own, f_own);
  __bang_add(nram_red_8, nram_red_8, nram_red_8 + 2 * f_own, f_own);
  sync_psimd_cio0();
  float* ws_cid = ws_down + cid * 8 * f_own;
  st_nram_1d_io0(ws_cid + cl * f_own, nram_red_8, f_own * (int)sizeof(float));
  if constexpr (kHasInject) {
    if (cid == 3) {
      reduce4_inplace_f32(nram_j_8, rows4_pad);
      sync_psimd_cio0();
      st_nram_1d_io0(
          ws_j + cl * rows4_pad, nram_j_8, rows4_pad * (int)sizeof(float));
    }
  }
  barrier_global_io0_only(13);

  ld_nram_1d_io0(nram_red_8, ws_cid, 4 * f_own * (int)sizeof(float));
  sync_pio0_csimd();
  ld_nram_1d_io0(nram_red_8 + 4 * f_own,
                 ws_cid + 4 * f_own,
                 4 * f_own * (int)sizeof(float));
  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      ld_nram_1d_io0(nram_j_8, ws_j, 8 * rows4_pad * (int)sizeof(float));
    }
  }
  reduce4_inplace_f32(nram_red_8, f_own);
  sync_pio0_csimd();
  if (small_m) {
    ld_wram_ltN_io0<2>(wram_wup + 13 * (kWramLtStride / 2),
                       w_up_core + 13 * (WUP_CHUNK / 2),
                       WUP_CHUNK);
  }
  reduce4_inplace_f32(nram_red_8 + 4 * f_own, f_own);
  __bang_add(nram_red_8, nram_red_8, nram_red_8 + 4 * f_own, f_own);

  // Exact BF16 Down rounding dispatch:
  //   kEarlyDownBf16 == true: final scenes (all M), Flash M<=8, Qwen4 M<=19
  //   kEarlyDownBf16 == false: non-final Flash M>=9, Qwen4 M>=20 (keep FP32 D
  //   directly!)
  if constexpr (kEarlyDownBf16) {
    __bang_float2bfloat16_rn(nram_A_sub_bf16, nram_red_8, f_own);
    __bang_bfloat162float(nram_red_8, nram_A_sub_bf16, f_own);
  }
  sigmoid_f32_hp_qtr_div4(nram_sig_f32, nram_red_8, f_own);
  mult_nram_bf16_f32(nram_A_sub_bf16, nram_red_8, nram_sig_f32, f_own);

  sync_psimd_cmv();
  __memcpy_async(
      sram_A + f_off, nram_A_sub_bf16, f_own * sizeof(bfloat16_t), NRAM2SRAM);
  barrier_local_pmv_cmv_4(14);
  __memcpy_async(
      nram_A_bf16, sram_A, flat_total * sizeof(bfloat16_t), SRAM2NRAM);
  // Hide b2f(N) behind sram_A MV copy + W_up IO0/IO1 wait (nram_N_f32
  // [122880..204800) is dead after SiLU)!
  __bang_bfloat162float(nram_N_f32, nram_N_bf16, n_elems);

  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      reduce8_inplace_f32(nram_j_8, rows4_pad);
      __bang_float2bfloat16_rn(nram_jout_bf16, nram_j_8, rows4_pad);
    }
  }

  // Stage 5: Up GEMM (BF16 x BF16 -> FP32) -> FP32 Sigmoid -> FP32 Readout ->
  // BF16 U
  sync_pmv_csimd();
  sync_pio0_csimd();
  sync_pio1_csimd();
  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      sync_psimd_cio1();
      st_nram_1d_io1(J_new, nram_jout_bf16, rows4 * (int)sizeof(bfloat16_t));
    }
  }
  if constexpr (kStage5Split) {
    const int m0 = m_deal >> 1;
    const int m1 = m_deal - m0;
    float* up0 = nram_up_f32;
    float* up1 = nram_up_f32 + m0 * K_c;
    bfloat16_t* u0 = nram_U_bf16;
    bfloat16_t* u1 = nram_U_bf16 + m0 * H_c;
    conv_nram_bf16_f32_auto2d(up0, nram_A_bf16, wram_wup, R, m0, K_c);
    conv_nram_bf16_f32_auto2d(up1, nram_A_bf16 + m0 * R, wram_wup, R, m1, K_c);
    sigmoid_f32_hp_qtr(up0, up0, m0 * K_c);
    __bang_mul(up0, up0, nram_N_f32, m0 * K_c);
    readout_reduce_and_store<H, H_c, kUStride, false, false>(
        U + gcore * H_c, u0, nram_U_f32, up0, m0, cid);
    sigmoid_f32_hp_qtr(up1, up1, m1 * K_c);
    __bang_mul(up1, up1, nram_N_f32 + m0 * K_c, m1 * K_c);
    readout_reduce_and_store<H, H_c, kUStride, false, true>(
        U + (int64_t)m0 * kUStride + gcore * H_c, u1, nram_U_f32, up1, m1, cid);
  } else {
    conv_nram_bf16_f32_auto2d(
        nram_up_f32, nram_A_bf16, wram_wup, R, m_deal, K_c);
    sigmoid_f32_hp_qtr(nram_up_f32, nram_up_f32, n_elems);
    __bang_mul(nram_up_f32, nram_up_f32, nram_N_f32, n_elems);
    readout_reduce_and_store<H, H_c, kUStride, false, false>(
        U + gcore * H_c, nram_U_bf16, nram_U_f32, nram_up_f32, m_deal, cid);
  }
  __sync_io();
}

// ============================================================================
// KERNEL 2b: Qwen4 Midrange Single-Tile Decode (H=2048, R=256, 32 <= M <= 128)
//   - All W_down on IO0 at launch, all MPU activation loads on IO1 (zero
//     IO0/IO1 contention); early W_up IO1 launch immediately after ws_sumsq.
//   - Zero-bubble long-vector Stage 1 combine (replaces 256 short fusor calls).
//   - 1-stream-at-a-time Stage 2b (cycle_mul(s+1) || trans(s)) + 32-row
//     pipelined stream-3 transpose || 1-pass affine + single-call Down GEMM.
//   - Sharded 32-core Stage 4b + deferred J_new + dual-IO ws_lr load overlapped
//     with b2f(N) + 1-shot Stage 5 Up GEMM + Sigmoid + Readout (exact
//     BF16/FP32).
// ============================================================================
template <bool kHasB,
          bool kHasJ,
          bool kWriteY,
          bool kHasInject,
          bool kPacked,
          bool kFirst,
          bool kEarlyDownBf16>
__mlu_global__ void hc_bw_qwen4_mid_kernel(
    const bfloat16_t* __restrict__ X,
    const bfloat16_t* __restrict__ B,
    const bfloat16_t* __restrict__ J_prev,
    const float* __restrict__ norm_w_f32,
    const bfloat16_t* __restrict__ W_down_packed,
    const bfloat16_t* __restrict__ W_inj_core,
    const bfloat16_t* __restrict__ W_up_packed,
    bfloat16_t* __restrict__ Y,
    bfloat16_t* __restrict__ U,
    bfloat16_t* __restrict__ J_new,
    float* __restrict__ ws_sumsq,
    float* __restrict__ ws_down,
    float* __restrict__ ws_j,
    int32_t M,
    int32_t j_stride) {
  constexpr int32_t kH = 2048;
  constexpr int32_t kR = 256;
  constexpr int32_t kBm = 128;
  constexpr int32_t kHc = 64;
  constexpr int32_t kHcl = 256;
  constexpr int32_t kKc = 256;
  constexpr int32_t kRsub = 64;
  constexpr int32_t kWdownChunk =
      (kR / 16) * kKc * static_cast<int32_t>(sizeof(bfloat16_t));
  constexpr int32_t kWinjBytes =
      4 * kKc * static_cast<int32_t>(sizeof(bfloat16_t));
  constexpr int32_t kWupChunk =
      (kKc / 16) * kR * static_cast<int32_t>(sizeof(bfloat16_t));
  constexpr float kInvH = 1.0f / static_cast<float>(kH);
  constexpr int32_t kUStride = kPacked ? (5 * kH) : kH;
  constexpr int32_t kWsLrBaseFloats = 16 * 256 * kR;

  const int32_t cl = clusterId;
  constexpr int32_t kInBase = 8192;
  constexpr int32_t kSramXBytes =
      kFirst ? (kBm * kHcl * 2) : (kBm * 4 * kHcl * 2);
  constexpr int32_t kSramBBytes = kHasB ? (kBm * kHcl * 2) : 0;
  constexpr int32_t kSramJBytes = kHasJ ? 4096 : 0;
  constexpr int32_t kInSlotBytes =
      (kSramXBytes + kSramBBytes + kSramJBytes + 1023) & ~1023;
  constexpr int32_t kYOff = kInBase + kInSlotBytes;
  constexpr int32_t kYBytes = (kWriteY && !kFirst) ? (kBm * 4 * kHcl * 2) : 0;
  constexpr int32_t kPOff = kYOff + kYBytes;
  constexpr int32_t kPBytes = 3 * kBm * kR * 4;
  constexpr int32_t kIntraBase = kPOff + kPBytes;
  constexpr int32_t kIntraSlot = 16384;
  static_assert(kIntraBase + 2 * kIntraSlot <= 1984 * 1024,
                "Qwen4 mid SRAM overflow");

  float* sram_norm_w = reinterpret_cast<float*>(sram_buf + 0);
  bfloat16_t* sram_X = reinterpret_cast<bfloat16_t*>(sram_buf + kInBase);
  bfloat16_t* sram_B =
      reinterpret_cast<bfloat16_t*>(sram_buf + kInBase + kSramXBytes);
  bfloat16_t* sram_J_in = reinterpret_cast<bfloat16_t*>(
      sram_buf + kInBase + kSramXBytes + kSramBBytes);
  bfloat16_t* sram_Y = reinterpret_cast<bfloat16_t*>(sram_buf + kYOff);
  float* sram_P = reinterpret_cast<float*>(sram_buf + kPOff);
  float* sram_sumsq_local = reinterpret_cast<float*>(sram_buf + kIntraBase);
  float* sram_J = reinterpret_cast<float*>(sram_buf + kIntraBase + kIntraSlot);

  if (__is_mpu()) {
    const int32_t m_deal = M;
    const int32_t rows4 = 4 * m_deal;
    const bfloat16_t* x_cl = X + cl * kHcl;
    mpu_ld_sram_1d_io1(sram_norm_w,
                       norm_w_f32 + (cl * 4) * kKc,
                       4 * kKc * static_cast<int32_t>(sizeof(float)));
    if constexpr (kFirst) {
      mpu_ld_sram_2d_io1<false>(
          sram_X, x_cl, kHcl * 2, kHcl * 2, kH * 2, m_deal - 1);
      barrier_arrive_local_pio1_5(20);
      __sync_io();
      mpu_st_first_Y_tile<kH, kHcl, false>(Y + cl * kHcl, sram_X, m_deal);
      __sync_io();
      return;
    } else if constexpr (!kHasB) {
      mpu_ld_sram_2d_io1<false>(
          sram_X, x_cl, kHcl * 2, kHcl * 2, kH * 2, rows4 - 1);
      barrier_arrive_local_pio1_5(20);
      __sync_io();
      return;
    } else {
      mpu_ld_sram_2d_io1<false>(
          sram_B, B + cl * kHcl, kHcl * 2, kHcl * 2, kH * 2, m_deal - 1);
      if constexpr (kHasJ) {
        mpu_ld_sram_2d_io1<false>(
            sram_J_in, J_prev, 8, 8, j_stride * 2, m_deal - 1);
      }
      mpu_ld_sram_2d_io1<false>(
          sram_X, x_cl, kHcl * 2, kHcl * 2, kH * 2, rows4 - 1);
      barrier_arrive_local_pio1_5(20);
      if constexpr (kWriteY) {
        barrier_sync_local_cio0_cio1_5(24);
        mpu_st_Y_tile<kH, kHcl, false, kPacked>(Y + cl * kHcl, sram_Y, m_deal);
      }
      __sync_io();
      return;
    }
  }

  const int32_t cid = coreId;
  const int32_t gcore = cl * 4 + cid;
  const int32_t m_deal = M;
  const int32_t ms = (m_deal + 15) & ~15;
  const int32_t rows4 = 4 * m_deal;
  const int32_t rows4_pad = (rows4 + 15) & ~15;
  const int32_t sumsq_rows = kFirst ? ms : (4 * ms);
  const int32_t h_elems = ms * kHc;
  const int32_t n_elems = m_deal * kKc;
  const int32_t flat_total = m_deal * kR;
  const int32_t f_own = m_deal * kRsub;
  const int32_t f_off = cid * f_own;

  // NRAM layout (peak 482 KiB <= 496 KiB for M <= 128):
  //   Header [0..18K), YT/N_bf16 [18K..82K) (64K),
  //   S1+2: V_f32 [82K..210K), tmp01/unit_row [210K..274K/338K),
  //         tmp23 [274K..338K), sq2 [338K..402K), BT/sumsq_8 [402K..434K),
  //         nw_tile(32x) [434K..466K)
  //   S3+4a: P_f32 [82K..210K), J_pad64 [210K..242K), red_3 [242K..290K),
  //          j_4 [290K..306K)
  //   S4b+5: N_f32 [82K..210K), red_8 [210K..242K), A_sub [242K..246K),
  //          j_8 [466K..482K), A_full [210K..274K), up_full [274K..402K),
  //          U_f32 [402K..434K), U_bf16 [434K..450K)
  float* nram_norm_w = reinterpret_cast<float*>(nram_buf + 0);
  float* nram_gainT = reinterpret_cast<float*>(nram_buf + 3072);
  float* nram_local_sumsq = reinterpret_cast<float*>(nram_buf + 7168);
  float* nram_rstd = reinterpret_cast<float*>(nram_buf + 11264);
  bfloat16_t* nram_jout_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 15360);

  bfloat16_t* nram_YT_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 18432);
  bfloat16_t* nram_N_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 18432);

  float* nram_V_f32 = reinterpret_cast<float*>(nram_buf + 83968);
  float* tmp01 = reinterpret_cast<float*>(nram_buf + 215040);
  float* tmp23 = reinterpret_cast<float*>(nram_buf + 280576);
  float* sq2 = reinterpret_cast<float*>(nram_buf + 346112);
  float* nram_BT_f32 = reinterpret_cast<float*>(nram_buf + 411648);
  float* nram_sumsq_8 = reinterpret_cast<float*>(nram_buf + 411648);
  float* nw_tile = reinterpret_cast<float*>(nram_buf + 444416);
  float* unit_row = reinterpret_cast<float*>(nram_buf + 215040);

  float* nram_P_f32 = reinterpret_cast<float*>(nram_buf + 83968);
  float* nram_J_pad64 = reinterpret_cast<float*>(nram_buf + 215040);
  float* nram_red_3 = reinterpret_cast<float*>(nram_buf + 247808);
  float* nram_j_4 = reinterpret_cast<float*>(nram_buf + 296960);

  float* nram_N_f32_perm = reinterpret_cast<float*>(nram_buf + 83968);
  float* nram_red_8 = reinterpret_cast<float*>(nram_buf + 215040);
  bfloat16_t* nram_A_sub_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 247808);
  float* nram_j_8 = reinterpret_cast<float*>(nram_buf + 477184);

  bfloat16_t* nram_A_full = reinterpret_cast<bfloat16_t*>(nram_buf + 215040);
  float* nram_up_full = reinterpret_cast<float*>(nram_buf + 280576);
  float* nram_U_f32 = reinterpret_cast<float*>(nram_buf + 411648);
  bfloat16_t* nram_U_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 444416);

  bfloat16_t* wram_wdown = reinterpret_cast<bfloat16_t*>(wram_buf);
  bfloat16_t* wram_winj = reinterpret_cast<bfloat16_t*>(wram_buf + kWdownChunk);
  bfloat16_t* wram_wup =
      reinterpret_cast<bfloat16_t*>(wram_buf + kWramUpOffset);

  const bfloat16_t* w_down_core =
      W_down_packed + static_cast<int64_t>(gcore) * 16 * (kWdownChunk / 2);
  const bfloat16_t* w_up_core =
      W_up_packed + static_cast<int64_t>(gcore) * 16 * (kWupChunk / 2);

  ld_wram_lt16_io0(wram_wdown, w_down_core, kWdownChunk);
  if constexpr (kHasInject) {
    const bfloat16_t* w_inj_core =
        W_inj_core + static_cast<int64_t>(gcore) * (4 * kKc);
    ld_wram_lt0_io0(wram_winj, w_inj_core, kWinjBytes);
  }

  barrier_sync_local_cmv_5(20);
  __memcpy_async(
      nram_norm_w, sram_norm_w + cid * kKc, kKc * sizeof(float), SRAM2NRAM);

  // Stage 1: Load + Long-Vector Combine + Exact BF16(Y) + sumsq
  if constexpr (kFirst) {
    trans_sramB_to_BT_f32_async<kHc, 0>(
        nram_V_f32, sram_X + cid * kHc, m_deal, ms, cid & 1);
    sync_pmv_csimd();
    __bang_mul(sq2, nram_V_f32, nram_V_f32, h_elems);
    __bang_sumpool(nram_local_sumsq, sq2, ms, 1, kHc, 1, kHc, kHc, 1);
  } else if constexpr (!kHasB) {
    trans_sramX_2streams_f32_async<kHc, 0>(
        nram_V_f32, sram_X + cid * kHc, m_deal, ms, cid & 1);
    sync_pmv_csimd();
    trans_sramX_2streams_f32_async<kHc, 0>(nram_V_f32 + 2 * h_elems,
                                           sram_X + 2 * kHcl + cid * kHc,
                                           m_deal,
                                           ms,
                                           cid & 1);
    __bang_mul(sq2, nram_V_f32, nram_V_f32, 2 * h_elems);
    __bang_sumpool(nram_local_sumsq + 0 * ms, sq2, ms, 2, kHc, 1, kHc, kHc, 1);
    sync_pmv_csimd();
    __bang_mul(
        sq2, nram_V_f32 + 2 * h_elems, nram_V_f32 + 2 * h_elems, 2 * h_elems);
    __bang_sumpool(nram_local_sumsq + 2 * ms, sq2, ms, 2, kHc, 1, kHc, kHc, 1);
  } else if constexpr (kHasJ) {
    trans_sramJ_to_gainT_f32_async<0>(nram_gainT, sram_J_in, m_deal, ms);
    sync_pmv_csimd();
    trans_sramB_to_BT_f32_async<kHc, 0>(
        nram_BT_f32, sram_B + cid * kHc, m_deal, ms, cid & 1);
    compute_gain_f32(nram_gainT, 4 * ms);
    sync_pmv_csimd();
    trans_sramX_2streams_f32_async<kHc, 0>(
        nram_V_f32, sram_X + cid * kHc, m_deal, ms, cid & 1);
    __bang_cycle_mul(
        tmp01 + 0 * h_elems, nram_BT_f32, nram_gainT + 0 * ms, h_elems, ms);
    __bang_cycle_mul(
        tmp01 + 1 * h_elems, nram_BT_f32, nram_gainT + 1 * ms, h_elems, ms);
    __bang_cycle_mul(
        tmp23 + 0 * h_elems, nram_BT_f32, nram_gainT + 2 * ms, h_elems, ms);
    __bang_cycle_mul(
        tmp23 + 1 * h_elems, nram_BT_f32, nram_gainT + 3 * ms, h_elems, ms);
    sync_pmv_csimd();
    trans_sramX_2streams_f32_async<kHc, 0>(nram_V_f32 + 2 * h_elems,
                                           sram_X + 2 * kHcl + cid * kHc,
                                           m_deal,
                                           ms,
                                           cid & 1);
    bang::experimental::fusor<float>(nram_YT_bf16, tmp01, 2 * h_elems)
        .mul(1.0f)
        .add(nram_V_f32)
        .cvt_rn<bfloat16_t>();
    __bang_bfloat162float(nram_V_f32, nram_YT_bf16, 2 * h_elems);
    __bang_mul(sq2, nram_V_f32, nram_V_f32, 2 * h_elems);
    __bang_sumpool(nram_local_sumsq + 0 * ms, sq2, ms, 2, kHc, 1, kHc, kHc, 1);
    sync_pmv_csimd();
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      trans_YT_bf16_to_sramY_bf16_async<kHc, 2>(
          sram_Y + cid * kHc, nram_YT_bf16, m_deal, ms);
    }
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 2 * h_elems, tmp23, 2 * h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 2 * h_elems)
        .cvt_rn<bfloat16_t>();
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      trans_YT_bf16_to_sramY_bf16_async<kHc, 2>(sram_Y + 2 * kHcl + cid * kHc,
                                                nram_YT_bf16 + 2 * h_elems,
                                                m_deal,
                                                ms);
      barrier_arrive_local_pmv_5(24);
    }
    __bang_bfloat162float(
        nram_V_f32 + 2 * h_elems, nram_YT_bf16 + 2 * h_elems, 2 * h_elems);
    __bang_mul(
        sq2, nram_V_f32 + 2 * h_elems, nram_V_f32 + 2 * h_elems, 2 * h_elems);
    __bang_sumpool(nram_local_sumsq + 2 * ms, sq2, ms, 2, kHc, 1, kHc, kHc, 1);
  } else {
    trans_sramB_to_BT_f32_async<kHc, 0>(
        nram_BT_f32, sram_B + cid * kHc, m_deal, ms, cid & 1);
    trans_sramX_2streams_f32_async<kHc, 0>(
        nram_V_f32, sram_X + cid * kHc, m_deal, ms, cid & 1);
    sync_pmv_csimd();
    trans_sramX_2streams_f32_async<kHc, 0>(nram_V_f32 + 2 * h_elems,
                                           sram_X + 2 * kHcl + cid * kHc,
                                           m_deal,
                                           ms,
                                           cid & 1);
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 0 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 0 * h_elems)
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 1 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 1 * h_elems)
        .cvt_rn<bfloat16_t>();
    __bang_bfloat162float(nram_V_f32, nram_YT_bf16, 2 * h_elems);
    __bang_mul(sq2, nram_V_f32, nram_V_f32, 2 * h_elems);
    __bang_sumpool(nram_local_sumsq + 0 * ms, sq2, ms, 2, kHc, 1, kHc, kHc, 1);
    sync_pmv_csimd();
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      trans_YT_bf16_to_sramY_bf16_async<kHc, 2>(
          sram_Y + cid * kHc, nram_YT_bf16, m_deal, ms);
    }
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 2 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 2 * h_elems)
        .cvt_rn<bfloat16_t>();
    bang::experimental::fusor<float>(
        nram_YT_bf16 + 3 * h_elems, nram_BT_f32, h_elems)
        .mul(1.0f)
        .add(nram_V_f32 + 3 * h_elems)
        .cvt_rn<bfloat16_t>();
    if constexpr (kWriteY) {
      sync_psimd_cmv();
      trans_YT_bf16_to_sramY_bf16_async<kHc, 2>(sram_Y + 2 * kHcl + cid * kHc,
                                                nram_YT_bf16 + 2 * h_elems,
                                                m_deal,
                                                ms);
      barrier_arrive_local_pmv_5(24);
    }
    __bang_bfloat162float(
        nram_V_f32 + 2 * h_elems, nram_YT_bf16 + 2 * h_elems, 2 * h_elems);
    __bang_mul(
        sq2, nram_V_f32 + 2 * h_elems, nram_V_f32 + 2 * h_elems, 2 * h_elems);
    __bang_sumpool(nram_local_sumsq + 2 * ms, sq2, ms, 2, kHc, 1, kHc, kHc, 1);
  }

  // Stage 2a: Global FP32 sumsq reduction -> rstd + early W_up IO1 launch
  const int32_t n_rep = (m_deal < 32) ? m_deal : 32;
  sync_psimd_cmv();
  if (cid != 0) {
    __memcpy_async(sram_sumsq_local + cid * sumsq_rows,
                   nram_local_sumsq,
                   sumsq_rows * sizeof(float),
                   NRAM2SRAM);
  }
  barrier_local_pmv_cmv_4(2);
  if (cid == 0) {
    __memcpy_async(nram_sumsq_8,
                   sram_sumsq_local + sumsq_rows,
                   3 * sumsq_rows * sizeof(float),
                   SRAM2NRAM);
    sync_pmv_csimd();
    addadd_nram_f32(nram_sumsq_8,
                    nram_local_sumsq,
                    nram_sumsq_8,
                    nram_sumsq_8 + sumsq_rows,
                    sumsq_rows);
    __bang_add(
        nram_sumsq_8, nram_sumsq_8, nram_sumsq_8 + 2 * sumsq_rows, sumsq_rows);
    sync_psimd_cio1();
    st_nram_1d_io1(ws_sumsq + cl * sumsq_rows,
                   nram_sumsq_8,
                   sumsq_rows * static_cast<int32_t>(sizeof(float)));
  }
  __memcpy_async(nw_tile,
                 nram_norm_w,
                 kKc * sizeof(float),
                 NRAM2NRAM,
                 kKc * sizeof(float),
                 0,
                 n_rep - 1);
  barrier_global_io1_only(4);
  ld_nram_1d_io1(nram_sumsq_8,
                 ws_sumsq,
                 8 * sumsq_rows * static_cast<int32_t>(sizeof(float)));
  sync_pio1_csimd();
  ld_wram_lt16_io1(wram_wup, w_up_core, kWupChunk);
  reduce8_inplace_f32(nram_sumsq_8, sumsq_rows);
  bang::experimental::fusor<float>(nram_rstd, nram_sumsq_8, sumsq_rows)
      .mul(kInvH)
      .add(1e-6f)
      .rsqrt();

  // Stage 2b: 1-stream-at-a-time cycle_mul(s+1) || trans(s) + 32-row pipelined
  // stream-3 transpose || 1-pass affine
  const float* src_s3 = nullptr;
  if constexpr (kFirst) {
    __bang_cycle_mul(nram_V_f32, nram_V_f32, nram_rstd, h_elems, ms);
    sync_psimd_cmv();
    trans_unit_1stream_qwen4_async(unit_row + 0 * 64, nram_V_f32, m_deal, ms);
    trans_unit_1stream_qwen4_async(unit_row + 1 * 64, nram_V_f32, m_deal, ms);
    trans_unit_1stream_qwen4_async(unit_row + 2 * 64, nram_V_f32, m_deal, ms);
    src_s3 = nram_V_f32;
  } else {
    __bang_cycle_mul(nram_V_f32, nram_V_f32, nram_rstd, h_elems, ms);
    sync_psimd_cmv();
    trans_unit_1stream_qwen4_async(
        unit_row + 0 * 64, nram_V_f32 + 0 * h_elems, m_deal, ms);
    __bang_cycle_mul(nram_V_f32 + 1 * h_elems,
                     nram_V_f32 + 1 * h_elems,
                     nram_rstd + 1 * ms,
                     h_elems,
                     ms);
    sync_psimd_cmv();
    trans_unit_1stream_qwen4_async(
        unit_row + 1 * 64, nram_V_f32 + 1 * h_elems, m_deal, ms);
    __bang_cycle_mul(nram_V_f32 + 2 * h_elems,
                     nram_V_f32 + 2 * h_elems,
                     nram_rstd + 2 * ms,
                     h_elems,
                     ms);
    sync_psimd_cmv();
    trans_unit_1stream_qwen4_async(
        unit_row + 2 * 64, nram_V_f32 + 2 * h_elems, m_deal, ms);
    __bang_cycle_mul(nram_V_f32 + 3 * h_elems,
                     nram_V_f32 + 3 * h_elems,
                     nram_rstd + 3 * ms,
                     h_elems,
                     ms);
    sync_psimd_cmv();
    src_s3 = nram_V_f32 + 3 * h_elems;
  }
  const int32_t m_first = (m_deal < 32) ? m_deal : 32;
  trans_unit_1stream_qwen4_async(unit_row + 3 * 64, src_s3, m_first, ms);
  sync_pmv_csimd();
  for (int32_t r = 0; r < m_deal; r += 32) {
    const int32_t rm = (m_deal - r < 32) ? (m_deal - r) : 32;
    const int32_t r_next = r + 32;
    if (r_next < m_deal) {
      const int32_t rm_next = (m_deal - r_next < 32) ? (m_deal - r_next) : 32;
      trans_unit_1stream_qwen4_async(
          unit_row + r_next * kKc + 3 * 64, src_s3 + r_next, rm_next, ms);
    }
    bang::experimental::fusor<float>(
        nram_N_bf16 + r * kKc, unit_row + r * kKc, rm * kKc)
        .mul(nw_tile)
        .add(unit_row + r * kKc)
        .cvt_rn<bfloat16_t>();
    if (r_next < m_deal) {
      sync_pmv_csimd();
    }
  }

  // Stage 3: Single-call Down GEMM + Compact 3-slot sram_P + Injection GEMM
  sync_pio0_csimd();
  conv_nram_bf16_f32_auto2d(
      nram_P_f32, nram_N_bf16, wram_wdown, kKc, m_deal, kR);
  sync_psimd_cmv();
  for (int32_t d = 0; d < 4; ++d) {
    if (d != cid) {
      const int32_t slot = (cid < d) ? cid : (cid - 1);
      __memcpy_async(sram_P + (d * 3 + slot) * f_own,
                     nram_P_f32 + d * f_own,
                     f_own * sizeof(float),
                     NRAM2SRAM);
    }
  }
  if constexpr (kHasInject) {
    conv_nram_bf16_f32_auto2d(
        nram_J_pad64, nram_N_bf16, wram_winj, kKc, m_deal, 64);
    sync_psimd_cmv();
    __memcpy_async(sram_J + cid * rows4_pad,
                   nram_J_pad64,
                   4 * sizeof(float),
                   NRAM2SRAM,
                   4 * sizeof(float),
                   64 * sizeof(float),
                   m_deal - 1);
  }
  barrier_local_pmv_cmv_4(6);

  // Stage 4a: Double-buffered streaming 4-core FP32 Reduce-Scatter
  float* ws_dn_cur = ws_down + cid * 8 * f_own;
  constexpr int32_t kRedChunk = 2048;
  constexpr int32_t kRedSlotFloats = 3 * kRedChunk;
  const int32_t n_red = (f_own + kRedChunk - 1) / kRedChunk;
  auto issue_red_mv = [&](int32_t c, int32_t slot) {
    const int32_t off = c * kRedChunk;
    const int32_t len = (f_own - off < kRedChunk) ? (f_own - off) : kRedChunk;
    float* dst = nram_red_3 + slot * kRedSlotFloats;
    __memcpy_async(dst + 0 * kRedChunk,
                   sram_P + (cid * 3 + 0) * f_own + off,
                   len * sizeof(float),
                   SRAM2NRAM);
    __memcpy_async(dst + 1 * kRedChunk,
                   sram_P + (cid * 3 + 1) * f_own + off,
                   len * sizeof(float),
                   SRAM2NRAM);
    __memcpy_async(dst + 2 * kRedChunk,
                   sram_P + (cid * 3 + 2) * f_own + off,
                   len * sizeof(float),
                   SRAM2NRAM);
  };
  issue_red_mv(0, 0);
  for (int32_t c = 0; c < n_red; ++c) {
    const int32_t rcur = c & 1;
    const int32_t rnxt = rcur ^ 1;
    const int32_t off = c * kRedChunk;
    const int32_t len = (f_own - off < kRedChunk) ? (f_own - off) : kRedChunk;
    sync_pmv_csimd();
    if (c + 1 < n_red) {
      if (c >= 1) {
        sync_psimd_cmv();
      }
      issue_red_mv(c + 1, rnxt);
    } else if constexpr (kHasInject) {
      if (cid == 3) {
        __memcpy_async(
            nram_j_4, sram_J, 4 * rows4_pad * sizeof(float), SRAM2NRAM);
      }
    }
    float* src = nram_red_3 + rcur * kRedSlotFloats;
    float* own_ptr = nram_P_f32 + f_off + off;
    addadd_nram_f32(
        own_ptr, own_ptr, src + 0 * kRedChunk, src + 1 * kRedChunk, len);
    __bang_add(own_ptr, own_ptr, src + 2 * kRedChunk, len);
    sync_psimd_cio0();
    st_nram_1d_io0(ws_dn_cur + cl * f_own + off,
                   own_ptr,
                   len * static_cast<int32_t>(sizeof(float)));
  }
  if constexpr (kHasInject) {
    if (cid == 3) {
      sync_pmv_csimd();
      reduce4_inplace_f32(nram_j_4, rows4_pad);
      sync_psimd_cio0();
      st_nram_1d_io0(ws_j + cl * rows4_pad,
                     nram_j_4,
                     rows4_pad * static_cast<int32_t>(sizeof(float)));
    }
  }
  barrier_global_io0_only(8);

  // Stage 4b: 32-core sharded Reduce-Scatter -> ws_lr BF16
  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      ld_nram_1d_io0(
          nram_j_8, ws_j, 8 * rows4_pad * static_cast<int32_t>(sizeof(float)));
    }
  }
  bfloat16_t* ws_lr_cur =
      reinterpret_cast<bfloat16_t*>(ws_down + kWsLrBaseFloats);
  {
    const int32_t f_shard = ((f_own + 255) >> 8) << 5;
    const int32_t my_off = cl * f_shard;
    const int32_t my_len =
        (my_off < f_own)
            ? ((f_own - my_off < f_shard) ? (f_own - my_off) : f_shard)
            : 0;
    if (my_len > 0) {
      ld_nram_2d_io0(nram_red_8,
                     ws_dn_cur + my_off,
                     my_len * static_cast<int32_t>(sizeof(float)),
                     my_len * static_cast<int32_t>(sizeof(float)),
                     f_own * static_cast<int32_t>(sizeof(float)),
                     7);
      sync_pio0_csimd();
      reduce8_inplace_f32(nram_red_8, my_len);
      if constexpr (kEarlyDownBf16) {
        __bang_float2bfloat16_rn(nram_A_sub_bf16, nram_red_8, my_len);
        __bang_bfloat162float(nram_red_8, nram_A_sub_bf16, my_len);
      }
      float* nram_sig_tmp = nram_red_8 + my_len;
      sigmoid_f32_hp_qtr_div4(nram_sig_tmp, nram_red_8, my_len);
      mult_nram_bf16_f32(nram_A_sub_bf16, nram_red_8, nram_sig_tmp, my_len);
      sync_psimd_cio0();
      st_nram_1d_io0(ws_lr_cur + f_off + my_off,
                     nram_A_sub_bf16,
                     my_len * static_cast<int32_t>(sizeof(bfloat16_t)));
    } else if constexpr (kHasInject) {
      if (cl == 0 && cid == 2) {
        sync_pio0_csimd();
      }
    }
    barrier_global_pio0_cio0_cio1(10);
  }

  // Stage 5: Dual-IO ws_lr load overlapped with b2f(N) + deferred J_new +
  // 1-shot Up GEMM + Sigmoid + Readout -> BF16 U
  const int32_t half_a = (m_deal >> 1) * kR;
  ld_nram_1d_io0(nram_A_full,
                 ws_lr_cur,
                 half_a * static_cast<int32_t>(sizeof(bfloat16_t)));
  ld_nram_1d_io1(
      nram_A_full + half_a,
      ws_lr_cur + half_a,
      (flat_total - half_a) * static_cast<int32_t>(sizeof(bfloat16_t)));
  __bang_bfloat162float(nram_N_f32_perm, nram_N_bf16, n_elems);
  if constexpr (kHasInject) {
    if (cl == 0 && cid == 2) {
      reduce8_inplace_f32(nram_j_8, rows4_pad);
      __bang_float2bfloat16_rn(nram_jout_bf16, nram_j_8, rows4_pad);
      sync_psimd_cio1();
      st_nram_1d_io1(J_new,
                     nram_jout_bf16,
                     rows4 * static_cast<int32_t>(sizeof(bfloat16_t)));
    }
  }
  sync_pio0_csimd();
  sync_pio1_csimd();
  conv_nram_bf16_f32_auto2d(
      nram_up_full, nram_A_full, wram_wup, kR, m_deal, kKc);
  sigmoid_f32_hp_qtr(nram_up_full, nram_up_full, n_elems);
  __bang_mul(nram_up_full, nram_up_full, nram_N_f32_perm, n_elems);
  readout_reduce_and_store<kH, kHc, kUStride, false, false>(
      U + gcore * kHc, nram_U_bf16, nram_U_f32, nram_up_full, m_deal, cid);
  __sync_io();
}

// ============================================================================
// KERNEL 3: Persistent Tiled Prefill / Midrange Kernel v2 (M >= 65)
//   - BM = 192 (Flash) / BM = 256 (Qwen4)
//   - 1-buf sram_X/B/J + dedicated sram_Y (full-duplex IO0 st Y || IO1 ld next
//   X/B/J)
//   - Compact 3-slot FP32 sram_P (25% less SRAM traffic + fits BM=192/256 in
//   1984 KiB!)
//   - Low-scratch FUSION_FMA sumsq + FUSION_FMA affine + 2-stream pipelined
//   pure .b16 transpose
//   - Single-call Down GEMM + streaming 4-core reduce + 32-core Sharded
//   Reduce-Scatter Stage 4b
//     (8x less ws_down L2 read & 8x less SiLU!) with chunked tail fallback for
//     (m_deal & 31) != 0
//   - Overlapped ws_lr load + double-buffered IO0/IO1 U store in Stage 5
//   - 100% pure BF16+FP32, ZERO FP16, exact BF16 rounding semantics!
// ============================================================================
template <int H,
          int R,
          int BM,
          bool kHasB,
          bool kHasJ,
          bool kWriteY,
          bool kHasInject,
          bool kPacked,
          bool kFirst,
          bool kEarlyDownBf16,
          bool kSingleTile,
          bool Exact96 = false>
__mlu_global__ void hc_bw_prefill_kernel(
    const bfloat16_t* __restrict__ X,
    const bfloat16_t* __restrict__ B,
    const bfloat16_t* __restrict__ J_prev,
    const float* __restrict__ norm_w_f32,
    const bfloat16_t* __restrict__ W_down_packed,
    const bfloat16_t* __restrict__ W_inj_core,
    const bfloat16_t* __restrict__ W_up_packed,
    bfloat16_t* __restrict__ Y,
    bfloat16_t* __restrict__ U,
    bfloat16_t* __restrict__ J_new,
    float* __restrict__ ws_sumsq,
    float* __restrict__ ws_down,
    float* __restrict__ ws_j,
    int M,
    int j_stride) {
  if constexpr (Exact96) {
    static_assert(H == 2560 && R == 320 && BM == 192 && kSingleTile);
    M = 96;
  }
  static_assert(BM == 192 || BM == 256,
                "BM must be 192 (Flash) or 256 (Qwen4)");
  constexpr int H_c = H / 32;
  constexpr int H_cl = H / 8;
  constexpr int K_c = 4 * H_c;
  constexpr int R_sub = R / 4;
  constexpr int WDOWN_CHUNK = (R / 16) * K_c * (int)sizeof(bfloat16_t);
  constexpr int WINJ_BYTES = 4 * K_c * (int)sizeof(bfloat16_t);
  constexpr int WUP_CHUNK = (K_c / 16) * R * (int)sizeof(bfloat16_t);
  constexpr float kInvH = 1.0f / (float)H;
  constexpr int kUStride = kPacked ? (5 * H) : H;
  constexpr int kYRowElems = kPacked ? (5 * H) : (4 * H);
  constexpr bool kTransientU = (((H_c * 2) % 64) == 0);
  constexpr int kWsSumsqSlot = 8 * BM * 4;
  constexpr int kWsDownSlot = 8 * BM * R;
  constexpr int kWsJSlot = 8 * BM * 4;
  constexpr int kWsLrBaseFloats = 16 * BM * R;

  const int cl = clusterId;
  const int num_tiles =
      kSingleTile ? 1 : (int)(((uint32_t)(M + BM - 1)) / (uint32_t)BM);
  const int tile_step =
      (!kSingleTile && !kFirst && num_tiles == 2 && H == 2048 && M <= 320)
          ? ((M + 1) / 2)
          : BM;

  // SRAM Layout (Flash BM=192: 1844 KiB <= 1984 KiB; Qwen4 BM=256: 1964 KiB <=
  // 1984 KiB):
  constexpr int kSramXBytes = kFirst ? (BM * H_cl * 2) : (BM * 4 * H_cl * 2);
  constexpr int kSramBBytes = kHasB ? (BM * H_cl * 2) : 0;
  constexpr int kSramJBytes = kHasJ ? 4096 : 0;
  constexpr int kInSlotBytes =
      (kSramXBytes + kSramBBytes + kSramJBytes + 1023) & ~1023;
  constexpr int kInBase = 8192;
  constexpr int kYOff = kInBase + kInSlotBytes;
  constexpr int kYBytes = (kWriteY && !kFirst) ? (BM * 4 * H_cl * 2) : 0;
  constexpr int kPOff = kYOff + kYBytes;
  constexpr int kPBytes = 3 * BM * R * 4;  // Compact 3-slot mailbox!
  constexpr int kIntraBase = kPOff + kPBytes;
  constexpr int kIntraSlot = 16384;
  static_assert(kIntraBase + 2 * kIntraSlot <= 1984 * 1024,
                "Prefill v2 SRAM overflow");

  float* sram_norm_w = reinterpret_cast<float*>(sram_buf + 0);
  bfloat16_t* sram_X = reinterpret_cast<bfloat16_t*>(sram_buf + kInBase);
  bfloat16_t* sram_B =
      reinterpret_cast<bfloat16_t*>(sram_buf + kInBase + kSramXBytes);
  bfloat16_t* sram_J_in = reinterpret_cast<bfloat16_t*>(
      sram_buf + kInBase + kSramXBytes + kSramBBytes);
  bfloat16_t* sram_Y = reinterpret_cast<bfloat16_t*>(sram_buf + kYOff);
  float* sram_P = reinterpret_cast<float*>(sram_buf + kPOff);
  bfloat16_t* sram_A = reinterpret_cast<bfloat16_t*>(
      sram_buf + kPOff);  // aliases dead sram_P on tail!
  float* sram_sumsq_local = reinterpret_cast<float*>(sram_buf + kIntraBase);
  float* sram_J = reinterpret_cast<float*>(sram_buf + kIntraBase + kIntraSlot);

  if (__is_mpu()) {
    auto load_tile_dualio = [&](int t) {
      const int m_base = t * tile_step;
      const int m_deal = (M - m_base < tile_step) ? (M - m_base) : tile_step;
      const int rows4 = 4 * m_deal;
      if constexpr (kFirst) {
        const bfloat16_t* E_cl = X + (int64_t)m_base * H + cl * H_cl;
        const int r0 = m_deal >> 1;
        const int r1 = m_deal - r0;
        if (r0 > 0) {
          mpu_ld_sram_2d_io0<true>(
              sram_X, E_cl, H_cl * 2, H_cl * 2, H * 2, r0 - 1);
        }
        mpu_ld_sram_2d_io1<true>(sram_X + r0 * H_cl,
                                 E_cl + (int64_t)r0 * H,
                                 H_cl * 2,
                                 H_cl * 2,
                                 H * 2,
                                 r1 - 1);
      } else {
        const bfloat16_t* X_cl = X + (int64_t)m_base * 4 * H + cl * H_cl;
        if constexpr (kHasB) {
          mpu_ld_sram_2d_io1<true>(sram_B,
                                   B + (int64_t)m_base * H + cl * H_cl,
                                   H_cl * 2,
                                   H_cl * 2,
                                   H * 2,
                                   m_deal - 1);
        }
        if constexpr (kHasJ) {
          mpu_ld_sram_2d_io1<true>(sram_J_in,
                                   J_prev + (int64_t)m_base * j_stride,
                                   8,
                                   8,
                                   j_stride * 2,
                                   m_deal - 1);
        }
        const int r0 = (rows4 * 5) >> 3;
        const int r1 = rows4 - r0;
        if (r0 > 0) {
          mpu_ld_sram_2d_io0<true>(
              sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, r0 - 1);
        }
        mpu_ld_sram_2d_io1<true>(sram_X + r0 * H_cl,
                                 X_cl + (int64_t)r0 * H,
                                 H_cl * 2,
                                 H_cl * 2,
                                 H * 2,
                                 r1 - 1);
      }
    };

    auto load_tile_io1 = [&](int t) {
      const int m_base = t * tile_step;
      const int m_deal = (M - m_base < tile_step) ? (M - m_base) : tile_step;
      const int rows4 = 4 * m_deal;
      const bfloat16_t* X_cl = X + (int64_t)m_base * 4 * H + cl * H_cl;
      if constexpr (kHasB) {
        mpu_ld_sram_2d_io1<true>(sram_B,
                                 B + (int64_t)m_base * H + cl * H_cl,
                                 H_cl * 2,
                                 H_cl * 2,
                                 H * 2,
                                 m_deal - 1);
      }
      if constexpr (kHasJ) {
        mpu_ld_sram_2d_io1<true>(sram_J_in,
                                 J_prev + (int64_t)m_base * j_stride,
                                 8,
                                 8,
                                 j_stride * 2,
                                 m_deal - 1);
      }
      mpu_ld_sram_2d_io1<true>(
          sram_X, X_cl, H_cl * 2, H_cl * 2, H * 2, rows4 - 1);
    };

    mpu_ld_sram_1d_io1(
        sram_norm_w, norm_w_f32 + (cl * 4) * K_c, 4 * K_c * (int)sizeof(float));
    load_tile_dualio(0);
    barrier_arrive_local_pio0_pio1_5(20);

    for (int t = 0; t < num_tiles; ++t) {
      const int cur = kSingleTile ? 0 : (t & 1);
      const int nxt = cur ^ 1;
      const int m_base = kSingleTile ? 0 : (t * tile_step);
      const int m_deal =
          kSingleTile ? M
                      : ((M - m_base < tile_step) ? (M - m_base) : tile_step);

      if constexpr (kFirst) {
        __sync_io();
        mpu_st_first_Y_tile<H, H_cl, true>(
            Y + (int64_t)m_base * 4 * H + cl * H_cl, sram_X, m_deal);
        if constexpr (!kSingleTile) {
          if (t + 1 < num_tiles) {
            __sync_io();
            barrier_sync_local_cio0_cio1_5(22 + cur);
            load_tile_dualio(t + 1);
            barrier_arrive_local_pio0_pio1_5(20 + nxt);
          }
        }
      } else if constexpr (kWriteY) {
        barrier_sync_local_cio0_cio1_5(24 + cur);
        if constexpr (!kSingleTile) {
          if (t + 1 < num_tiles) {
            mpu_st_Y_tile_io0<H, H_cl, true, kPacked>(
                Y + (int64_t)m_base * kYRowElems + cl * H_cl, sram_Y, m_deal);
            load_tile_io1(t + 1);
            barrier_arrive_local_pio0_pio1_5(20 + nxt);
          } else {
            mpu_st_Y_tile<H, H_cl, true, kPacked>(
                Y + (int64_t)m_base * kYRowElems + cl * H_cl, sram_Y, m_deal);
          }
        } else {
          mpu_st_Y_tile<H, H_cl, true, kPacked>(
              Y + (int64_t)m_base * kYRowElems + cl * H_cl, sram_Y, m_deal);
        }
      } else {
        if constexpr (!kSingleTile) {
          if (t + 1 < num_tiles) {
            barrier_sync_local_cio0_cio1_5(22 + cur);
            load_tile_dualio(t + 1);
            barrier_arrive_local_pio0_pio1_5(20 + nxt);
          }
        }
      }
    }
    __sync_io();
    return;
  }

  const int cid = coreId;
  const int gcore = cl * 4 + cid;

  // Permanent NRAM Header [0 .. 18 KiB)
  float* nram_norm_w =
      reinterpret_cast<float*>(nram_buf + 0);  // 1280 B (unpermuted for Flash)
  float* nram_norm_w_raw =
      reinterpret_cast<float*>(nram_buf + 1536);  // 1280 B (temp at t==0)
  float* nram_gainT = reinterpret_cast<float*>(nram_buf + 3072);  // 4096 B
  float* nram_local_sumsq =
      reinterpret_cast<float*>(nram_buf + 7168);                  // 4096 B
  float* nram_rstd = reinterpret_cast<float*>(nram_buf + 11264);  // 4096 B
  bfloat16_t* nram_jout_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 15360);  // 2048 B

  // Region A [18 KiB .. 146 KiB): 128 KiB (nram_YT_bf16 in Stage 1 ->
  // nram_N_bf16 in Stage 2b..5)
  bfloat16_t* nram_YT_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 18432);
  bfloat16_t* nram_N_bf16 = reinterpret_cast<bfloat16_t*>(nram_buf + 18432);

  // Region B [146 KiB .. 496 KiB): 350 KiB
  //   Stage 1+2:
  float* nram_V_f32 =
      reinterpret_cast<float*>(nram_buf + 149504);  // 256K [146K..402K)
  float* nram_BT_f32 =
      reinterpret_cast<float*>(nram_buf + 411648);  // 64K  [402K..466K)
  float* nram_sumsq_8 =
      reinterpret_cast<float*>(nram_buf + 411648);  // 32K  aliases BT
  bfloat16_t* nram_NT_bf16_a =
      reinterpret_cast<bfloat16_t*>(nram_buf + 411648);  // 64K aliases BT
  bfloat16_t* nram_NT_bf16_b = reinterpret_cast<bfloat16_t*>(
      nram_buf + 149504);  // 64K aliases dead V[0..1]
  float* nram_sumsq_acc =
      reinterpret_cast<float*>(nram_buf + 477184);  // 2K   [466K..470K)

  //   Stage 3+4a:
  float* nram_P_f32 =
      reinterpret_cast<float*>(nram_buf + 149504);  // <=256K [146K..402K)
  float* nram_J_pad64 =
      reinterpret_cast<float*>(nram_buf + 411648);  // <=64K  [402K..466K)
  float* nram_red_3 = reinterpret_cast<float*>(
      nram_buf + 411648);  // 72K DB [402K..474K) (2 * 3 * 3072 f32)
  float* nram_j_4 = reinterpret_cast<float*>(
      nram_buf + 411648);  // 16K    [402K..418K) (used after Stage 4a loop)

  //   Stage 4b (P_f32 is dead!):
  float* nram_red_8 =
      reinterpret_cast<float*>(nram_buf + 149504);  // <=256K [146K..402K)
  float* nram_j_8 =
      reinterpret_cast<float*>(nram_buf + 411648);  // 32K    [402K..434K)
  bfloat16_t* nram_A_sub_bf16 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 444416);  // 32K [434K..466K)

  //   Stage 5 (double-buffered LTU||VPU overlap: conv(c+1) ||
  //   sigmoid(c)+mul+readout!):
  constexpr int kS5MC = (H == 2560) ? 48 : 64;
  constexpr int kS5ABytes = kS5MC * R * 2;
  constexpr int kS5UpBytes = kS5MC * K_c * 4;
  constexpr int kS5UBytes = kS5MC * H_c * 4;
  static_assert(149504 + 2 * kS5ABytes + 3 * kS5UpBytes + kS5UBytes <= 485376,
                "Prefill Stage 5 DB NRAM overflow");
  bfloat16_t* nram_A_0 = reinterpret_cast<bfloat16_t*>(nram_buf + 149504);
  bfloat16_t* nram_A_1 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 149504 + kS5ABytes);
  float* nram_up_0 =
      reinterpret_cast<float*>(nram_buf + 149504 + 2 * kS5ABytes);
  float* nram_up_1 =
      reinterpret_cast<float*>(nram_buf + 149504 + 2 * kS5ABytes + kS5UpBytes);
  float* nram_N_f32 = reinterpret_cast<float*>(nram_buf + 149504 +
                                               2 * kS5ABytes + 2 * kS5UpBytes);
  float* nram_U_f32 = reinterpret_cast<float*>(nram_buf + 149504 +
                                               2 * kS5ABytes + 3 * kS5UpBytes);

  //   Permanent Stage 5 double-buffered U store buffers [474K .. 494K)
  bfloat16_t* nram_U_bf16_0 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 485376);  // 10K [474K..484K)
  bfloat16_t* nram_U_bf16_1 =
      reinterpret_cast<bfloat16_t*>(nram_buf + 495616);  // 10K [484K..494K)

  bfloat16_t* wram_wdown = reinterpret_cast<bfloat16_t*>(wram_buf);
  bfloat16_t* wram_winj = reinterpret_cast<bfloat16_t*>(wram_buf + WDOWN_CHUNK);
  bfloat16_t* wram_wup =
      reinterpret_cast<bfloat16_t*>(wram_buf + kWramUpOffset);

  const bfloat16_t* w_down_core =
      W_down_packed + (int64_t)gcore * 16 * (WDOWN_CHUNK / 2);
  const bfloat16_t* w_up_core =
      W_up_packed + (int64_t)gcore * 16 * (WUP_CHUNK / 2);

  // For the 96-row regular scene, balance the shorter activation loads
  // with five down-projection chunks on IO0 and eleven on IO1. The load
  // helpers take the repeat count minus one.
  constexpr int32_t kDownIo0Chunks = Exact96 ? 5 : 12;
  ld_wram_ltN_io0<kDownIo0Chunks - 1>(wram_wdown, w_down_core, WDOWN_CHUNK);
  if constexpr (kHasInject) {
    const bfloat16_t* w_inj_core = W_inj_core + (int64_t)gcore * (4 * K_c);
    ld_wram_lt0_io0(wram_winj, w_inj_core, WINJ_BYTES);
  }

  for (int t = 0; t < num_tiles; ++t) {
    const int cur = t & 1;
    const int m_base = t * tile_step;
    const int m_deal = (M - m_base < tile_step) ? (M - m_base) : tile_step;
    const int ms = (m_deal + 15) & ~15;
    const int rows4 = 4 * m_deal;
    const int rows4_pad = (rows4 + 15) & ~15;
    const int sumsq_rows = kFirst ? ms : (4 * ms);
    const int h_elems = ms * H_c;
    const int n_elems_pad = 4 * h_elems;
    const int flat_total = m_deal * R;
    const int f_own = m_deal * R_sub;
    const int f_off = cid * f_own;
    const bool use_sharded_lr = (m_deal >= 32) && ((m_deal & 31) == 0);

    barrier_sync_local_cmv_5(20 + cur);
    if (t == 0) {
      if constexpr (H == 2560) {
        __memcpy_async(nram_norm_w_raw,
                       sram_norm_w + cid * K_c,
                       K_c * sizeof(float),
                       SRAM2NRAM);
      } else {
        __memcpy_async(nram_norm_w,
                       sram_norm_w + cid * K_c,
                       K_c * sizeof(float),
                       SRAM2NRAM);
      }
    }

    // Stage 1: Load + FUSION_FMA Combine + Exact BF16(Y) + Long-Vector sumsq!
    float* sq_1s_f32 =
        nram_BT_f32;  // 64 KiB >= H_c * ms * 4 (dead after combine!)
    if constexpr (kFirst) {
      trans_sramB_to_BT_f32_async<H_c, 0>(
          nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
      if (t + 1 < num_tiles) {
        barrier_arrive_local_pmv_5(22 + cur);
      }
      sync_pmv_csimd();
      __bang_mul(sq_1s_f32, nram_V_f32, nram_V_f32, h_elems);
      __bang_sumpool(nram_local_sumsq, sq_1s_f32, ms, 1, H_c, 1, H_c, H_c, 1);
    } else if constexpr (!kHasB) {
      // Overlap trans_sramX(2,3) MV WITH mul(0,1)+sumpool(0,1) SIMD!
      trans_sramX_2streams_f32_async<H_c, 0>(
          nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
      sync_pmv_csimd();
      trans_sramX_2streams_f32_async<H_c, 0>(nram_V_f32 + 2 * h_elems,
                                             sram_X + 2 * H_cl + cid * H_c,
                                             m_deal,
                                             ms,
                                             cid & 1);
      if (t + 1 < num_tiles) {
        barrier_arrive_local_pmv_5(22 + cur);
      }
      if (m_deal <= ((H == 2048) ? 160 : 128)) {
        float* sq2 =
            reinterpret_cast<float*>(nram_buf + 313344);  // 160K [306K..466K)
        __bang_mul(sq2, nram_V_f32, nram_V_f32, 2 * h_elems);
        __bang_sumpool(
            nram_local_sumsq + 0 * ms, sq2, ms, 2, H_c, 1, H_c, H_c, 1);
        sync_pmv_csimd();
        __bang_mul(sq2,
                   nram_V_f32 + 2 * h_elems,
                   nram_V_f32 + 2 * h_elems,
                   2 * h_elems);
        __bang_sumpool(
            nram_local_sumsq + 2 * ms, sq2, ms, 2, H_c, 1, H_c, H_c, 1);
      } else if constexpr (H == 2048) {
        float* sq2 = reinterpret_cast<float*>(
            nram_buf + 18432);  // 128K dead YT [18K..146K)
        __bang_mul(sq2, nram_V_f32, nram_V_f32, 2 * h_elems);
        __bang_sumpool(
            nram_local_sumsq + 0 * ms, sq2, ms, 2, H_c, 1, H_c, H_c, 1);
        sync_pmv_csimd();
        __bang_mul(sq2,
                   nram_V_f32 + 2 * h_elems,
                   nram_V_f32 + 2 * h_elems,
                   2 * h_elems);
        __bang_sumpool(
            nram_local_sumsq + 2 * ms, sq2, ms, 2, H_c, 1, H_c, H_c, 1);
      } else {
        for (int s = 0; s < 2; ++s) {
          __bang_mul(sq_1s_f32,
                     nram_V_f32 + s * h_elems,
                     nram_V_f32 + s * h_elems,
                     h_elems);
          __bang_sumpool(
              nram_local_sumsq + s * ms, sq_1s_f32, ms, 1, H_c, 1, H_c, H_c, 1);
        }
        sync_pmv_csimd();
        for (int s = 2; s < 4; ++s) {
          __bang_mul(sq_1s_f32,
                     nram_V_f32 + s * h_elems,
                     nram_V_f32 + s * h_elems,
                     h_elems);
          __bang_sumpool(
              nram_local_sumsq + s * ms, sq_1s_f32, ms, 1, H_c, 1, H_c, H_c, 1);
        }
      }
    } else {
      // Double MV||SIMD overlap in Stage 1:
      //   1) trans_sramX(0,1) || compute_gain_f32 (when kHasJ)
      //   2) trans_sramX(2,3) || combine(0,1)
      if constexpr (kHasJ) {
        trans_sramJ_to_gainT_f32_async<0>(nram_gainT, sram_J_in, m_deal, ms);
        trans_sramB_to_BT_f32_async<H_c, 0>(
            nram_BT_f32, sram_B + cid * H_c, m_deal, ms, cid & 1);
        sync_pmv_csimd();
        trans_sramX_2streams_f32_async<H_c, 0>(
            nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
        compute_gain_f32(nram_gainT, 4 * ms);
        sync_pmv_csimd();
      } else {
        trans_sramB_to_BT_f32_async<H_c, 0>(
            nram_BT_f32, sram_B + cid * H_c, m_deal, ms, cid & 1);
        trans_sramX_2streams_f32_async<H_c, 0>(
            nram_V_f32, sram_X + cid * H_c, m_deal, ms, cid & 1);
        sync_pmv_csimd();
      }
      trans_sramX_2streams_f32_async<H_c, 0>(nram_V_f32 + 2 * h_elems,
                                             sram_X + 2 * H_cl + cid * H_c,
                                             m_deal,
                                             ms,
                                             cid & 1);
      if constexpr (!kWriteY) {
        if (t + 1 < num_tiles) {
          barrier_arrive_local_pmv_5(22 + cur);
        }
      }
      if constexpr (kHasJ) {
        fuse_stream_combine_to_bf16_u4<H_c>(nram_YT_bf16 + 0 * h_elems,
                                            nram_V_f32 + 0 * h_elems,
                                            nram_BT_f32,
                                            nram_gainT + 0 * ms,
                                            ms);
        fuse_stream_combine_to_bf16_u4<H_c>(nram_YT_bf16 + 1 * h_elems,
                                            nram_V_f32 + 1 * h_elems,
                                            nram_BT_f32,
                                            nram_gainT + 1 * ms,
                                            ms);
      } else {
        bang::experimental::fusor<float>(
            nram_YT_bf16 + 0 * h_elems, nram_BT_f32, h_elems)
            .mul(1.0f)
            .add(nram_V_f32 + 0 * h_elems)
            .cvt_rn<bfloat16_t>();
        bang::experimental::fusor<float>(
            nram_YT_bf16 + 1 * h_elems, nram_BT_f32, h_elems)
            .mul(1.0f)
            .add(nram_V_f32 + 1 * h_elems)
            .cvt_rn<bfloat16_t>();
      }
      if constexpr (kWriteY) {
        sync_psimd_cmv();
        trans_YT_bf16_to_sramY_bf16_async<H_c, 2>(
            sram_Y + cid * H_c, nram_YT_bf16, m_deal, ms);
      }
      // Hide b2f(0,1) (+ mul/sumpool(0,1) when sq4 is disjoint from BT!) behind
      // trans_sramX(2,3) MV!
      __bang_bfloat162float(nram_V_f32, nram_YT_bf16, 2 * h_elems);
      if (m_deal <= ((H == 2048) ? 160 : 128)) {
        float* sq4 = reinterpret_cast<float*>(nram_buf + 313344);
        __bang_mul(sq4, nram_V_f32, nram_V_f32, 2 * h_elems);
        __bang_sumpool(
            nram_local_sumsq + 0 * ms, sq4, ms, 2, H_c, 1, H_c, H_c, 1);
      }
      sync_pmv_csimd();
      if constexpr (kHasJ) {
        fuse_stream_combine_to_bf16_u4<H_c>(nram_YT_bf16 + 2 * h_elems,
                                            nram_V_f32 + 2 * h_elems,
                                            nram_BT_f32,
                                            nram_gainT + 2 * ms,
                                            ms);
        fuse_stream_combine_to_bf16_u4<H_c>(nram_YT_bf16 + 3 * h_elems,
                                            nram_V_f32 + 3 * h_elems,
                                            nram_BT_f32,
                                            nram_gainT + 3 * ms,
                                            ms);
      } else {
        bang::experimental::fusor<float>(
            nram_YT_bf16 + 2 * h_elems, nram_BT_f32, h_elems)
            .mul(1.0f)
            .add(nram_V_f32 + 2 * h_elems)
            .cvt_rn<bfloat16_t>();
        bang::experimental::fusor<float>(
            nram_YT_bf16 + 3 * h_elems, nram_BT_f32, h_elems)
            .mul(1.0f)
            .add(nram_V_f32 + 3 * h_elems)
            .cvt_rn<bfloat16_t>();
      }
      if constexpr (kWriteY) {
        sync_psimd_cmv();
        trans_YT_bf16_to_sramY_bf16_async<H_c, 2>(sram_Y + 2 * H_cl + cid * H_c,
                                                  nram_YT_bf16 + 2 * h_elems,
                                                  m_deal,
                                                  ms);
        barrier_arrive_local_pmv_5(24 + cur);
      }
      __bang_bfloat162float(
          nram_V_f32 + 2 * h_elems, nram_YT_bf16 + 2 * h_elems, 2 * h_elems);
      if (m_deal <= ((H == 2048) ? 160 : 128)) {
        float* sq4 = reinterpret_cast<float*>(nram_buf + 313344);
        __bang_mul(sq4,
                   nram_V_f32 + 2 * h_elems,
                   nram_V_f32 + 2 * h_elems,
                   2 * h_elems);
        __bang_sumpool(
            nram_local_sumsq + 2 * ms, sq4, ms, 2, H_c, 1, H_c, H_c, 1);
      } else {
        for (int s = 0; s < 4; ++s) {
          __bang_mul(sq_1s_f32,
                     nram_V_f32 + s * h_elems,
                     nram_V_f32 + s * h_elems,
                     h_elems);
          __bang_sumpool(
              nram_local_sumsq + s * ms, sq_1s_f32, ms, 1, H_c, 1, H_c, H_c, 1);
        }
      }
    }

    // One-time un-permutation of Flash norm_w from [4,64]++[4,16] -> [4,80] for
    // pre-transpose affine (only needed if m_deal > 128)
    if (t == 0 && !(kSingleTile && m_deal <= 128)) {
      if constexpr (H == 2560) {
        const int off64 = (cid & 1) ? 16 : 0;
        const int off16 = (cid & 1) ? 0 : 64;
        sync_psimd_cmv();
        __memcpy_async(nram_norm_w + off64,
                       nram_norm_w_raw,
                       64 * sizeof(float),
                       NRAM2NRAM,
                       80 * sizeof(float),
                       64 * sizeof(float),
                       3);
        __memcpy_async(nram_norm_w + off16,
                       nram_norm_w_raw + 256,
                       16 * sizeof(float),
                       NRAM2NRAM,
                       80 * sizeof(float),
                       16 * sizeof(float),
                       3);
      }
    }

    // Stage 2a: Global FP32 sumsq reduction -> rstd -> unit_f32
    sync_psimd_cmv();
    if (cid != 0) {
      __memcpy_async(sram_sumsq_local + cid * sumsq_rows,
                     nram_local_sumsq,
                     sumsq_rows * sizeof(float),
                     NRAM2SRAM);
    }
    // Note: barrier_local_pmv_cmv_4(2 + cur) ALSO guarantees trans_YT_bf16 ->
    // sram_Y AND norm_w unperm finished!
    barrier_local_pmv_cmv_4(2 + cur);
    float* ws_sum_cur = ws_sumsq + cur * kWsSumsqSlot;
    if (cid == 0) {
      __memcpy_async(nram_sumsq_8,
                     sram_sumsq_local + sumsq_rows,
                     3 * sumsq_rows * sizeof(float),
                     SRAM2NRAM);
      sync_pmv_csimd();
      addadd_nram_f32(nram_sumsq_8,
                      nram_local_sumsq,
                      nram_sumsq_8,
                      nram_sumsq_8 + sumsq_rows,
                      sumsq_rows);
      __bang_add(nram_sumsq_8,
                 nram_sumsq_8,
                 nram_sumsq_8 + 2 * sumsq_rows,
                 sumsq_rows);
      sync_psimd_cio1();
      st_nram_1d_io1(ws_sum_cur + cl * sumsq_rows,
                     nram_sumsq_8,
                     sumsq_rows * (int)sizeof(float));
    }
    if (m_deal <= ((H == 2048) ? 160 : 128)) {
      // Hide norm_w tiling behind global barrier 4!
      // M<=96: nw_48x at [80K..140K) (N_bf16 ends <=78K);
      // Flash 97..128 / Qwen4 97..160: nw_32x at [100K..140K) (N_bf16 ends
      // <=98K)!
      float* nw_tile = reinterpret_cast<float*>(
          nram_buf + ((m_deal <= 96) ? 81920 : 102400));
      const float* nw_src = (H == 2560) ? nram_norm_w_raw : nram_norm_w;
      const int max_rep = (m_deal <= 96) ? 48 : 32;
      const int n_rep = (m_deal < max_rep) ? m_deal : max_rep;
      for (int i = 0; i < n_rep; ++i) {
        __memcpy_async(
            nw_tile + i * K_c, nw_src, K_c * sizeof(float), NRAM2NRAM);
      }
    }
    barrier_global_io1_only(4 + cur);
    ld_nram_1d_io1(
        nram_sumsq_8, ws_sum_cur, 8 * sumsq_rows * (int)sizeof(float));
    sync_pio1_csimd();
    if (t == 0) {
      ld_wram_ltN_io1<16 - kDownIo0Chunks - 1>(
          wram_wdown + kDownIo0Chunks * (kWramLtStride / 2),
          w_down_core + kDownIo0Chunks * (WDOWN_CHUNK / 2),
          WDOWN_CHUNK);
    }
    reduce8_inplace_f32(nram_sumsq_8, sumsq_rows);
    bang::experimental::fusor<float>(nram_rstd, nram_sumsq_8, sumsq_rows)
        .mul(kInvH)
        .add(1e-6f)
        .rsqrt();

    // Stage 2b + optional Stage 3 3-way MV || VPU || LTU pipeline (Qwen4
    // M=80..96)
    bool down_done = false;
    if (m_deal <= ((H == 2048) ? 160 : 128)) {
      // Fast long-vector path for Flash M<=128 / Qwen4 M<=160: .b32 transpose +
      // 1-pass nw_48x/32x affine!
      if constexpr (kFirst) {
        __bang_cycle_mul(nram_V_f32, nram_V_f32, nram_rstd, h_elems, ms);
        sync_psimd_cmv();
        for (int s = 1; s < 4; ++s) {
          __memcpy_async(nram_V_f32 + s * h_elems,
                         nram_V_f32,
                         h_elems * sizeof(float),
                         NRAM2NRAM);
        }
        sync_pmv_csimd();
      } else {
        for (int s = 0; s < 4; ++s) {
          __bang_cycle_mul(nram_V_f32 + s * h_elems,
                           nram_V_f32 + s * h_elems,
                           nram_rstd + s * ms,
                           h_elems,
                           ms);
        }
      }
      // unit_row at [306K .. 466K) (160 KiB >= Flash 128*320*4 == Qwen4
      // 160*256*4), disjoint from V_f32 [146K .. 306K)!
      float* unit_row = reinterpret_cast<float*>(nram_buf + 313344);
      float* nw_tile = reinterpret_cast<float*>(
          nram_buf + ((m_deal <= 96) ? 81920 : 102400));
      const int aff_step = (m_deal <= 96) ? 48 : 32;
      auto apply_aff = [&](bfloat16_t* dst_N, float* src_u, int rows) {
        for (int r = 0; r < rows; r += aff_step) {
          const int rm = (rows - r < aff_step) ? (rows - r) : aff_step;
          bang::experimental::fusor<float>(
              dst_N + r * K_c, src_u + r * K_c, rm * K_c)
              .mul(nw_tile)
              .add(src_u + r * K_c)
              .cvt_rn<bfloat16_t>();
        }
      };
      if (H == 2048 && m_deal >= 80) {
        // Qwen4 M=80..160: 3-way MV || VPU(1-pass!) || LTU pipeline!
        const int m0 = (m_deal > 128) ? 80 : ((m_deal > 96) ? 64 : 48);
        const int m1 = m_deal - m0;
        const int e0 = m0 * K_c;
        sync_psimd_cmv();
        trans_unit_f32_to_row_f32_async<H_c>(unit_row, nram_V_f32, m0, ms, cid);
        sync_pmv_csimd();
        trans_unit_f32_to_row_f32_async<H_c>(
            unit_row + e0, nram_V_f32 + m0, m1, ms, cid);
        apply_aff(nram_N_bf16, unit_row, m0);
        sync_pmv_csimd();
        if (t == 0) {
          sync_pio0_csimd();
          sync_pio1_csimd();
          ld_wram_lt16_io1(wram_wup, w_up_core, WUP_CHUNK);
        }
        conv_nram_bf16_f32_auto2d(
            nram_P_f32, nram_N_bf16, wram_wdown, K_c, m0, R);
        apply_aff(nram_N_bf16 + e0, unit_row + e0, m1);
        conv_nram_bf16_f32_auto2d(
            nram_P_f32 + m0 * R, nram_N_bf16 + e0, wram_wdown, K_c, m1, R);
        down_done = true;
      } else if (H == 2560) {
        // Flash M=65..128: 2-way MV || VPU(1-pass!) Stage 2b overlap!
        const int m0 =
            (m_deal > 96) ? 64 : ((m_deal >= 96) ? 48 : ((m_deal / 2) & ~15));
        const int m1 = m_deal - m0;
        const int e0 = m0 * K_c;
        sync_psimd_cmv();
        trans_unit_f32_to_row_f32_async<H_c>(unit_row, nram_V_f32, m0, ms, cid);
        sync_pmv_csimd();
        trans_unit_f32_to_row_f32_async<H_c>(
            unit_row + e0, nram_V_f32 + m0, m1, ms, cid);
        apply_aff(nram_N_bf16, unit_row, m0);
        sync_pmv_csimd();
        apply_aff(nram_N_bf16 + e0, unit_row + e0, m1);
      } else {
        // Qwen4 M=65..79: 1-shot transpose + 1-pass nw_48x affine!
        sync_psimd_cmv();
        trans_unit_f32_to_row_f32_async<H_c>(
            unit_row, nram_V_f32, m_deal, ms, cid);
        sync_pmv_csimd();
        apply_aff(nram_N_bf16, unit_row, m_deal);
      }
    } else if constexpr (kFirst) {
      __bang_cycle_mul(nram_V_f32, nram_V_f32, nram_rstd, h_elems, ms);
      // 1-stream-at-a-time Stage 2b pipeline across 4 disjoint BF16 slots
      // (halves exposed prologue/epilogue bubbles!)
      bfloat16_t* nt_first_b =
          reinterpret_cast<bfloat16_t*>(nram_V_f32 + 3 * h_elems);
      for (int s = 0; s < 4; ++s) {
        bfloat16_t* nt_s = (s < 2) ? (nram_NT_bf16_a + s * h_elems)
                                   : (nt_first_b + (s - 2) * h_elems);
        float* tmp_s = nram_V_f32 + (1 + (s & 1)) * h_elems;
        fuse_stream_affine_bf16<H_c>(
            nt_s, tmp_s, nram_V_f32, nram_norm_w + s * H_c, ms);
        sync_psimd_cmv();
        trans_NT_bf16_to_N_bf16_async<H_c, 1>(nram_N_bf16 + s * 64,
                                              nram_N_bf16 + 256 + s * 16,
                                              nt_s,
                                              m_deal,
                                              ms,
                                              cid);
      }
      sync_pmv_csimd();
    } else {
      // 1-stream-at-a-time Stage 2b pipeline across 4 disjoint BF16 slots
      // (halves exposed prologue/epilogue bubbles!)
      for (int s = 0; s < 4; ++s) {
        bfloat16_t* nt_s = (s < 2) ? (nram_NT_bf16_a + s * h_elems)
                                   : (nram_NT_bf16_b + (s - 2) * h_elems);
        __bang_cycle_mul(nram_V_f32 + s * h_elems,
                         nram_V_f32 + s * h_elems,
                         nram_rstd + s * ms,
                         h_elems,
                         ms);
        fuse_stream_affine_bf16<H_c>(nt_s,
                                     nram_V_f32 + s * h_elems,
                                     nram_V_f32 + s * h_elems,
                                     nram_norm_w + s * H_c,
                                     ms);
        sync_psimd_cmv();
        trans_NT_bf16_to_N_bf16_async<H_c, 1>(nram_N_bf16 + s * 64,
                                              nram_N_bf16 + 256 + s * 16,
                                              nt_s,
                                              m_deal,
                                              ms,
                                              cid);
      }
      sync_pmv_csimd();
    }

    // Stage 3: Single-call Down GEMM + Compact 3-slot sram_P mailbox write +
    // Injection GEMM
    if (!down_done) {
      if (t == 0) {
        sync_pio0_csimd();
        sync_pio1_csimd();
        ld_wram_lt16_io1(wram_wup, w_up_core, WUP_CHUNK);
      }
      conv_nram_bf16_f32_auto2d(
          nram_P_f32, nram_N_bf16, wram_wdown, K_c, m_deal, R);
    }
    sync_psimd_cmv();
    for (int d = 0; d < 4; ++d) {
      if (d != cid) {
        const int slot = (cid < d) ? cid : (cid - 1);
        __memcpy_async(sram_P + (d * 3 + slot) * f_own,
                       nram_P_f32 + d * f_own,
                       f_own * sizeof(float),
                       NRAM2SRAM);
      }
    }
    if constexpr (kHasInject) {
      conv_nram_bf16_f32(nram_J_pad64, nram_N_bf16, wram_winj, K_c, m_deal, 64);
      sync_psimd_cmv();
      __memcpy_async(sram_J + cid * rows4_pad,
                     nram_J_pad64,
                     4 * sizeof(float),
                     NRAM2SRAM,
                     4 * sizeof(float),
                     64 * sizeof(float),
                     m_deal - 1);
    }
    barrier_local_pmv_cmv_4(6 + cur);

    // Stage 4a: Double-Buffered Streaming 4-core FP32 Reduce-Scatter (MV(c+1)
    // || SIMD(c) + IO0(c)!)
    float* ws_dn_cur = ws_down + cur * kWsDownSlot + cid * 8 * f_own;
    constexpr int kRedChunk =
        3072;  // 3 * 3072 * 4 = 36 KiB/slot -> 2 slots = 72 KiB in [402K..474K)
    constexpr int kRedSlotFloats = 3 * kRedChunk;
    const int n_red = (f_own + kRedChunk - 1) / kRedChunk;
    auto issue_red_mv = [&](int c, int slot) {
      const int off = c * kRedChunk;
      const int len = (f_own - off < kRedChunk) ? (f_own - off) : kRedChunk;
      float* dst = nram_red_3 + slot * kRedSlotFloats;
      __memcpy_async(dst + 0 * kRedChunk,
                     sram_P + (cid * 3 + 0) * f_own + off,
                     len * sizeof(float),
                     SRAM2NRAM);
      __memcpy_async(dst + 1 * kRedChunk,
                     sram_P + (cid * 3 + 1) * f_own + off,
                     len * sizeof(float),
                     SRAM2NRAM);
      __memcpy_async(dst + 2 * kRedChunk,
                     sram_P + (cid * 3 + 2) * f_own + off,
                     len * sizeof(float),
                     SRAM2NRAM);
    };
    issue_red_mv(0, 0);
    for (int c = 0; c < n_red; ++c) {
      const int rcur = c & 1;
      const int rnxt = rcur ^ 1;
      const int off = c * kRedChunk;
      const int len = (f_own - off < kRedChunk) ? (f_own - off) : kRedChunk;
      sync_pmv_csimd();
      if (c + 1 < n_red) {
        if (c >= 1) sync_psimd_cmv();
        issue_red_mv(c + 1, rnxt);
      }
      float* src = nram_red_3 + rcur * kRedSlotFloats;
      float* own_ptr = nram_P_f32 + f_off + off;
      addadd_nram_f32(
          own_ptr, own_ptr, src + 0 * kRedChunk, src + 1 * kRedChunk, len);
      __bang_add(own_ptr, own_ptr, src + 2 * kRedChunk, len);
      sync_psimd_cio0();
      st_nram_1d_io0(
          ws_dn_cur + cl * f_own + off, own_ptr, len * (int)sizeof(float));
    }
    if constexpr (kHasInject) {
      if (cid == 3) {
        sync_psimd_cmv();
        __memcpy_async(
            nram_j_4, sram_J, 4 * rows4_pad * sizeof(float), SRAM2NRAM);
        sync_pmv_csimd();
        reduce4_inplace_f32(nram_j_4, rows4_pad);
        sync_psimd_cio0();
        st_nram_1d_io0(ws_j + cur * kWsJSlot + cl * rows4_pad,
                       nram_j_4,
                       rows4_pad * (int)sizeof(float));
      }
    }
    barrier_global_io0_only(8 + cur);

    // Stage 4b: Universal 32-core Sharded Reduce-Scatter -> ws_lr BF16 (works
    // for ALL M, including M=96, M=225!)
    if constexpr (kHasInject) {
      if (cl == 0 && cid == 2) {
        ld_nram_1d_io0(nram_j_8,
                       ws_j + cur * kWsJSlot,
                       8 * rows4_pad * (int)sizeof(float));
      }
    }

    bfloat16_t* ws_lr_cur =
        reinterpret_cast<bfloat16_t*>(ws_down + kWsLrBaseFloats) +
        cur * (BM * R);
    {
      const int f_shard = ((f_own + 255) >> 8) << 5;
      const int my_off = cl * f_shard;
      const int my_len =
          (my_off < f_own)
              ? ((f_own - my_off < f_shard) ? (f_own - my_off) : f_shard)
              : 0;
      if (my_len > 0) {
        ld_nram_2d_io0(nram_red_8,
                       ws_dn_cur + my_off,
                       my_len * (int)sizeof(float),
                       my_len * (int)sizeof(float),
                       f_own * (int)sizeof(float),
                       7);
        sync_pio0_csimd();
        reduce8_inplace_f32(nram_red_8, my_len);
        if constexpr (kEarlyDownBf16) {
          __bang_float2bfloat16_rn(nram_A_sub_bf16, nram_red_8, my_len);
          __bang_bfloat162float(nram_red_8, nram_A_sub_bf16, my_len);
        }
        float* nram_sig_tmp = nram_red_8 + my_len;
        sigmoid_f32_hp_qtr_div4(nram_sig_tmp, nram_red_8, my_len);
        mult_nram_bf16_f32(nram_A_sub_bf16, nram_red_8, nram_sig_tmp, my_len);
        sync_psimd_cio0();
        st_nram_1d_io0(ws_lr_cur + f_off + my_off,
                       nram_A_sub_bf16,
                       my_len * (int)sizeof(bfloat16_t));
      }
      if constexpr (kHasInject) {
        if (cl == 0 && cid == 2) {
          if (my_len == 0) sync_pio0_csimd();
          reduce8_inplace_f32(nram_j_8, rows4_pad);
          __bang_float2bfloat16_rn(nram_jout_bf16, nram_j_8, rows4_pad);
          sync_psimd_cio1();
          st_nram_1d_io1(J_new + (int64_t)m_base * 4,
                         nram_jout_bf16,
                         rows4 * (int)sizeof(bfloat16_t));
        }
      }
      barrier_global_pio0_cio0_cio1(10 + cur);
    }

    // Stage 5: Double-buffered LTU||VPU + IO0||IO1 full-duplex
    // Up+Sigmoid+Readout!
    //   - Qwen4 (K_c=256): kS5MC=64 (fits double-buffered up0/1 + early A(c+2)
    //   load!)
    //   - Flash (K_c=320): kS5MC=48 for M<=128 (2 exact chunks for M=96, zero
    //   c+2 stall!),
    //                      64-row single-up with b2f(N) overlapped behind conv
    //                      for M>128!
    if (t == 0) {
      sync_pio1_csimd();
    }
    if (H == 2048 || m_deal <= 128) {
      const int n_chunks = (m_deal + kS5MC - 1) / kS5MC;
      auto issue_A_load = [&](int c) {
        const int mo = c * kS5MC;
        const int mc = (m_deal - mo < kS5MC) ? (m_deal - mo) : kS5MC;
        if ((c & 1) == 0) {
          ld_nram_1d_io0(
              nram_A_0, ws_lr_cur + mo * R, mc * R * (int)sizeof(bfloat16_t));
        } else {
          ld_nram_1d_io1(
              nram_A_1, ws_lr_cur + mo * R, mc * R * (int)sizeof(bfloat16_t));
        }
      };
      issue_A_load(0);
      sync_pio0_csimd();
      if (n_chunks > 1) {
        issue_A_load(1);
      }
      {
        const int mc0 = (m_deal < kS5MC) ? m_deal : kS5MC;
        conv_nram_bf16_f32_auto2d(nram_up_0, nram_A_0, wram_wup, R, mc0, K_c);
      }
      for (int c = 0; c < n_chunks; ++c) {
        const int mo = c * kS5MC;
        const int mc = (m_deal - mo < kS5MC) ? (m_deal - mo) : kS5MC;
        const int abuf = c & 1;
        const int nbuf = abuf ^ 1;
        __bang_bfloat162float(nram_N_f32, nram_N_bf16 + mo * K_c, mc * K_c);
        if (c + 1 < n_chunks) {
          if (nbuf == 0)
            sync_pio0_csimd();
          else
            sync_pio1_csimd();
          if (c + 2 < n_chunks) {
            if (abuf == 0)
              sync_psimd_cio0();
            else
              sync_psimd_cio1();
            issue_A_load(c + 2);
          }
          const int mo_nxt = (c + 1) * kS5MC;
          const int mc_nxt =
              (m_deal - mo_nxt < kS5MC) ? (m_deal - mo_nxt) : kS5MC;
          conv_nram_bf16_f32_auto2d(nbuf ? nram_up_1 : nram_up_0,
                                    nbuf ? nram_A_1 : nram_A_0,
                                    wram_wup,
                                    R,
                                    mc_nxt,
                                    K_c);
        }
        float* up_cur = abuf ? nram_up_1 : nram_up_0;
        sigmoid_f32_hp_qtr(up_cur, up_cur, mc * K_c);
        __bang_mul(up_cur, up_cur, nram_N_f32, mc * K_c);
        if (abuf == 0) {
          readout_reduce_and_store<H, H_c, kUStride, kTransientU, false>(
              U + (int64_t)(m_base + mo) * kUStride + gcore * H_c,
              nram_U_bf16_0,
              nram_U_f32,
              up_cur,
              mc,
              cid);
        } else {
          readout_reduce_and_store<H, H_c, kUStride, kTransientU, true>(
              U + (int64_t)(m_base + mo) * kUStride + gcore * H_c,
              nram_U_bf16_1,
              nram_U_f32,
              up_cur,
              mc,
              cid);
        }
      }
    } else {
      bfloat16_t* a64_0 = reinterpret_cast<bfloat16_t*>(nram_buf + 149504);
      bfloat16_t* a64_1 = a64_0 + 64 * R;
      float* up64 = reinterpret_cast<float*>(nram_buf + 280576);
      float* nf64 = reinterpret_cast<float*>(nram_buf + 362496);
      float* uf64 = reinterpret_cast<float*>(nram_buf + 444416);
      const int n_chunks = (m_deal + 63) >> 6;
      auto issue_A64 = [&](int c) {
        const int mo = c * 64;
        const int mc = (m_deal - mo < 64) ? (m_deal - mo) : 64;
        if ((c & 1) == 0)
          ld_nram_1d_io0(
              a64_0, ws_lr_cur + mo * R, mc * R * (int)sizeof(bfloat16_t));
        else
          ld_nram_1d_io1(
              a64_1, ws_lr_cur + mo * R, mc * R * (int)sizeof(bfloat16_t));
      };
      issue_A64(0);
      for (int c = 0; c < n_chunks; ++c) {
        const int mo = c * 64;
        const int mc = (m_deal - mo < 64) ? (m_deal - mo) : 64;
        const int abuf = c & 1;
        if (abuf == 0)
          sync_pio0_csimd();
        else
          sync_pio1_csimd();
        if (c + 1 < n_chunks) {
          if (c >= 1) {
            if (abuf == 0)
              sync_psimd_cio1();
            else
              sync_psimd_cio0();
          }
          issue_A64(c + 1);
        }
        conv_nram_bf16_f32_auto2d(
            up64, abuf ? a64_1 : a64_0, wram_wup, R, mc, K_c);
        __bang_bfloat162float(nf64, nram_N_bf16 + mo * K_c, mc * K_c);
        sigmoid_f32_hp_qtr(up64, up64, mc * K_c);
        __bang_mul(up64, up64, nf64, mc * K_c);
        if (abuf == 0) {
          readout_reduce_and_store<H, H_c, kUStride, kTransientU, false>(
              U + (int64_t)(m_base + mo) * kUStride + gcore * H_c,
              nram_U_bf16_0,
              uf64,
              up64,
              mc,
              cid);
        } else {
          readout_reduce_and_store<H, H_c, kUStride, kTransientU, true>(
              U + (int64_t)(m_base + mo) * kUStride + gcore * H_c,
              nram_U_bf16_1,
              uf64,
              up64,
              mc,
              cid);
        }
      }
    }
    // Ensure Stage 5 SIMD finished before next tile's Stage 1 MV writes Region
    // B!
    sync_psimd_cmv();
  }
  __sync_io();
}
// Unified launcher helper for any scene
template <int H,
          int R,
          bool kHasB,
          bool kHasJ,
          bool kWriteY,
          bool kHasInject,
          bool kPacked,
          bool kFirst>
inline int launch_scene_typed(cnrtQueue_t queue,
                              const bfloat16_t* X,
                              const bfloat16_t* B,
                              const bfloat16_t* J_prev,
                              const float* norm_w_f32,
                              const bfloat16_t* W_down_packed,
                              const bfloat16_t* W_inj_core,
                              const bfloat16_t* W_up_packed,
                              bfloat16_t* Y,
                              bfloat16_t* U,
                              bfloat16_t* J_new,
                              float* ws_sumsq,
                              float* ws_down,
                              float* ws_j,
                              int M,
                              int j_stride) {
  if (M <= 0) return 0;
  cnrtDim3_t dim = {32, 1, 1};
  constexpr bool kIsFinal = !kHasInject;
  constexpr int kDownFp32Cut = (H == 2560) ? 9 : 20;
  constexpr int kPrefillBM = (H == 2560) ? 192 : 256;
  const bool early_down = kIsFinal || (M < kDownFp32Cut);

  if (M == 1) {
    hc_bw_decode_m1_kernel<H,
                           R,
                           kHasB,
                           kHasJ,
                           kWriteY,
                           kHasInject,
                           kPacked,
                           kFirst>
        <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                             B,
                                             J_prev,
                                             norm_w_f32,
                                             W_down_packed,
                                             W_inj_core,
                                             W_up_packed,
                                             Y,
                                             U,
                                             J_new,
                                             ws_sumsq,
                                             ws_down,
                                             ws_j);
    return 0;
  }
  if constexpr (H == 2048 && R == 256) {
    if (M >= 32 && M <= 128) {
      hc_bw_qwen4_mid_kernel<kHasB,
                             kHasJ,
                             kWriteY,
                             kHasInject,
                             kPacked,
                             kFirst,
                             kIsFinal>
          <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                               B,
                                               J_prev,
                                               norm_w_f32,
                                               W_down_packed,
                                               W_inj_core,
                                               W_up_packed,
                                               Y,
                                               U,
                                               J_new,
                                               ws_sumsq,
                                               ws_down,
                                               ws_j,
                                               M,
                                               j_stride);
      return 0;
    }
  }
  if (M <= 64) {
    auto launch_s = [&](auto e_tag) {
      constexpr bool kE = decltype(e_tag)::value;
      if (M <= 8) {
        hc_bw_decode_small_kernel<H,
                                  R,
                                  kHasB,
                                  kHasJ,
                                  kWriteY,
                                  kHasInject,
                                  kPacked,
                                  kFirst,
                                  kE,
                                  false,
                                  true>
            <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                                 B,
                                                 J_prev,
                                                 norm_w_f32,
                                                 W_down_packed,
                                                 W_inj_core,
                                                 W_up_packed,
                                                 Y,
                                                 U,
                                                 J_new,
                                                 ws_sumsq,
                                                 ws_down,
                                                 ws_j,
                                                 M,
                                                 j_stride);
      } else if (M >= 32) {
        hc_bw_decode_small_kernel<H,
                                  R,
                                  kHasB,
                                  kHasJ,
                                  kWriteY,
                                  kHasInject,
                                  kPacked,
                                  kFirst,
                                  kE,
                                  true,
                                  false>
            <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                                 B,
                                                 J_prev,
                                                 norm_w_f32,
                                                 W_down_packed,
                                                 W_inj_core,
                                                 W_up_packed,
                                                 Y,
                                                 U,
                                                 J_new,
                                                 ws_sumsq,
                                                 ws_down,
                                                 ws_j,
                                                 M,
                                                 j_stride);
      } else {
        hc_bw_decode_small_kernel<H,
                                  R,
                                  kHasB,
                                  kHasJ,
                                  kWriteY,
                                  kHasInject,
                                  kPacked,
                                  kFirst,
                                  kE,
                                  false,
                                  false>
            <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                                 B,
                                                 J_prev,
                                                 norm_w_f32,
                                                 W_down_packed,
                                                 W_inj_core,
                                                 W_up_packed,
                                                 Y,
                                                 U,
                                                 J_new,
                                                 ws_sumsq,
                                                 ws_down,
                                                 ws_j,
                                                 M,
                                                 j_stride);
      }
    };
    if (early_down)
      launch_s(std::true_type{});
    else
      launch_s(std::false_type{});
    return 0;
  }
  if constexpr (H == 2560 && R == 320 && kHasB && kHasJ && kWriteY &&
                kHasInject && !kPacked && !kFirst) {
    if (M == 96) {
      hc_bw_prefill_kernel<H,
                           R,
                           kPrefillBM,
                           kHasB,
                           kHasJ,
                           kWriteY,
                           kHasInject,
                           kPacked,
                           kFirst,
                           false,
                           true,
                           true>
          <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                               B,
                                               J_prev,
                                               norm_w_f32,
                                               W_down_packed,
                                               W_inj_core,
                                               W_up_packed,
                                               Y,
                                               U,
                                               J_new,
                                               ws_sumsq,
                                               ws_down,
                                               ws_j,
                                               M,
                                               j_stride);
      return 0;
    }
  }
  if constexpr (kIsFinal) {
    if (M <= kPrefillBM) {
      hc_bw_prefill_kernel<H,
                           R,
                           kPrefillBM,
                           kHasB,
                           kHasJ,
                           kWriteY,
                           kHasInject,
                           kPacked,
                           kFirst,
                           true,
                           true>
          <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                               B,
                                               J_prev,
                                               norm_w_f32,
                                               W_down_packed,
                                               W_inj_core,
                                               W_up_packed,
                                               Y,
                                               U,
                                               J_new,
                                               ws_sumsq,
                                               ws_down,
                                               ws_j,
                                               M,
                                               j_stride);
    } else {
      hc_bw_prefill_kernel<H,
                           R,
                           kPrefillBM,
                           kHasB,
                           kHasJ,
                           kWriteY,
                           kHasInject,
                           kPacked,
                           kFirst,
                           true,
                           false>
          <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                               B,
                                               J_prev,
                                               norm_w_f32,
                                               W_down_packed,
                                               W_inj_core,
                                               W_up_packed,
                                               Y,
                                               U,
                                               J_new,
                                               ws_sumsq,
                                               ws_down,
                                               ws_j,
                                               M,
                                               j_stride);
    }
  } else {
    if (M <= kPrefillBM) {
      hc_bw_prefill_kernel<H,
                           R,
                           kPrefillBM,
                           kHasB,
                           kHasJ,
                           kWriteY,
                           kHasInject,
                           kPacked,
                           kFirst,
                           false,
                           true>
          <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                               B,
                                               J_prev,
                                               norm_w_f32,
                                               W_down_packed,
                                               W_inj_core,
                                               W_up_packed,
                                               Y,
                                               U,
                                               J_new,
                                               ws_sumsq,
                                               ws_down,
                                               ws_j,
                                               M,
                                               j_stride);
    } else {
      hc_bw_prefill_kernel<H,
                           R,
                           kPrefillBM,
                           kHasB,
                           kHasJ,
                           kWriteY,
                           kHasInject,
                           kPacked,
                           kFirst,
                           false,
                           false>
          <<<dim, cnrtFuncTypeUnion8, queue>>>(X,
                                               B,
                                               J_prev,
                                               norm_w_f32,
                                               W_down_packed,
                                               W_inj_core,
                                               W_up_packed,
                                               Y,
                                               U,
                                               J_new,
                                               ws_sumsq,
                                               ws_down,
                                               ws_j,
                                               M,
                                               j_stride);
    }
  }
  return 0;
}

}  // namespace hc_bw
