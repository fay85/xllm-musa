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

#ifdef __cplusplus
extern "C" {
#endif

// Regular HC: (X [M,4H], B [M,H], J_prev [M,4]) -> (Y [M,4H], U [M,H], J_new
// [M,4])
int hc_regular_launch(void* stream,
                      const void* X,
                      const void* B,
                      const void* J_prev,
                      const void* norm_w_f32,
                      const void* W_down_packed,
                      const void* W_inj_core,
                      const void* W_up_packed,
                      void* Y,
                      void* U,
                      void* J_new,
                      void* ws_sumsq,
                      void* ws_down,
                      void* ws_j,
                      int M,
                      int H,
                      int R,
                      int j_stride);

// Final / Layout HC: main_final, mtp_final, main_buffer (packed=0);
// main_packed, mtp_packed (packed=1)
int hc_final_launch(void* stream,
                    const void* X,
                    const void* B,
                    const void* J_prev,
                    const void* norm_w_f32,
                    const void* W_down_packed,
                    const void* W_up_packed,
                    void* Y,
                    void* U,
                    void* ws_sumsq,
                    void* ws_down,
                    int M,
                    int H,
                    int R,
                    int j_stride,
                    int packed);

// Ready HC: (X=Y_ple [M,4H]) -> (Y aliases X, U [M,H], J_new [M,4])
int hc_ready_launch(void* stream,
                    const void* X,
                    const void* norm_w_f32,
                    const void* W_down_packed,
                    const void* W_inj_core,
                    const void* W_up_packed,
                    void* U,
                    void* J_new,
                    void* ws_sumsq,
                    void* ws_down,
                    void* ws_j,
                    int M,
                    int H,
                    int R);

// First HC: (E [M,H]) -> (Y=4x bitwise E [M,4H], U [M,H], J_new [M,4])
int hc_first_launch(void* stream,
                    const void* E,
                    const void* norm_w_f32,
                    const void* W_down_packed,
                    const void* W_inj_core,
                    const void* W_up_packed,
                    void* Y,
                    void* U,
                    void* J_new,
                    void* ws_sumsq,
                    void* ws_down,
                    void* ws_j,
                    int M,
                    int H,
                    int R);

// Draft-Post HC: (S_fc [M,4H], E_fc [M,H]) -> (Y [M,4H], U [M,H], J_new [M,4]),
// V_s = S_fc_s + E_fc
int hc_draft_post_launch(void* stream,
                         const void* X,
                         const void* B,
                         const void* norm_w_f32,
                         const void* W_down_packed,
                         const void* W_inj_core,
                         const void* W_up_packed,
                         void* Y,
                         void* U,
                         void* J_new,
                         void* ws_sumsq,
                         void* ws_down,
                         void* ws_j,
                         int M,
                         int H,
                         int R);

// Draft-Full Pre-FC Dual Gemma RMSNorm (pure FP32 + BF16):
//   S [M, 4H] -> S_norm [4M, H] (norm over 4H with nh_scale = 1 + nh)
//   E [M, H]  -> E_norm [M, H]  (norm over H with ne_scale = 1 + ne)
int hc_draft_prefc_norm_dual_launch(void* stream,
                                    const void* S,
                                    const void* E,
                                    const void* nh_scale_f32,
                                    const void* ne_scale_f32,
                                    void* S_norm,
                                    void* E_norm,
                                    int M,
                                    int H);

// Draft-Full Mega-Fused Decode (1 <= M <= 32, pure BF16+FP32, ZERO FP16, ZERO
// ne fold!):
//   (S [M,4H], E [M,H]) -> (Y [M,4H], U [M,H], J_new [M,4]) in ONE single
//   kernel launch!
int hc_draft_full_mega_decode_launch(void* stream,
                                     const void* S,
                                     const void* E,
                                     const void* nh_scale_f32,
                                     const void* ne_scale_f32,
                                     const void* wh_packed,
                                     const void* we_packed,
                                     const void* norm_w_f32,
                                     const void* W_down_packed,
                                     const void* W_inj_core,
                                     const void* W_up_packed,
                                     void* Y,
                                     void* U,
                                     void* J_new,
                                     void* ws_sumsq,
                                     void* ws_down,
                                     void* ws_j,
                                     int M,
                                     int H,
                                     int R);

// Combine-Only HC (pre-PLE): (X [M,4H], B [M,H], J_prev [M,4]) -> (Y [M,4H])
int hc_combine_only_launch(void* stream,
                           const void* X,
                           const void* B,
                           const void* J_prev,
                           void* Y,
                           int M,
                           int H,
                           int x_stride,
                           int b_stride,
                           int j_stride);

// Hybrid Prefill Strategy C1 (Zero global barriers, pure BF16+FP32, ZERO
// FP16!):
//   1. hc_prefill_combnorm_launch: mode 0=regular/final/buf, 1=packed,
//   2=draft_post, 3=ready, 4=first
//   2. at::linear(N, W_down) (final -> BF16) or at::mm(N, W_di_T, fp32)
//   (non-final -> FP32)
//   3. hc_silu_jout_launch: high-acc FP32 SiLU (+ optional J_new BF16 cast)
//   4. hc_up_readout_launch: W_up WRAM-resident Up GEMM + FP32 Sigmoid + FP32
//   Readout -> BF16 U
int hc_prefill_combnorm_launch(void* stream,
                               const void* X,
                               const void* B,
                               const void* J_prev,
                               const void* norm_w_flat_f32,
                               void* Y,
                               void* N_out,
                               int M,
                               int H,
                               int j_stride,
                               int mode);

int hc_silu_jout_launch(void* stream,
                        const void* D_or_DJ,
                        void* A_out,
                        void* J_out,
                        int M,
                        int R,
                        int early_down_bf16);

int hc_up_readout_launch(void* stream,
                         const void* N_in,
                         const void* A_in,
                         const void* W_up_unperm_packed,
                         void* U_out,
                         int M,
                         int H,
                         int R,
                         int packed);

#ifdef __cplusplus
}
#endif
