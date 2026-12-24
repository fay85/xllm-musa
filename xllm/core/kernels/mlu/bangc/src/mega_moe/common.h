/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once
#ifdef XLLM66_HOST_ONLY
#include <cnrt.h>
#include <stdint.h>
struct __bang_bfloat16;
typedef __bang_bfloat16 bfloat16_t;
#else
#include <bang.h>
#include <cnrt.h>
#include <stdint.h>
#endif

namespace xllm66 {

constexpr int32_t kBankStride = 32 * 1024;
constexpr int32_t kMaxELoc = 512;
constexpr int32_t kMaxE = 512;
constexpr int32_t kElocBits = 10;
constexpr uint32_t kElocMask = (1u << kElocBits) - 1u;
constexpr uint32_t kSlotMask = 0xFFFFFu;
constexpr int32_t kMaxK = 10;
constexpr int32_t kMaxD = 2560;
constexpr int32_t kMaxI = 768;

// Split gate GEMMs use the packed buffer as temporary logits storage.
constexpr int32_t kGateSplitPrefillMinRows = 129;
constexpr int32_t kGateSplitPrefillMaxRows = 1024;

constexpr int32_t kDirectSmallRows = 64;

struct RowTokens8 {
  int32_t n[8];
};

struct MoeWsPtrs {
  int32_t* e_cnt;           // [E_loc]
  int32_t* e_off;           // [E_loc + 1]
  int32_t* tok_id;          // [T_global * K]
  float* tok_rw;            // [T_global * K]
  int32_t* tok_nhit;        // [T_global]
  int32_t* tok_yrow;        // [T_global * K]
  float* tok_local_rw;      // [T_global * K]
  int32_t* compact_to_out;  // [T_global]
  void* compact_x;  // [T_global, D] (bfloat16_t for bf16, int8_t for w8a8/w4a8)
  float* compact_scale;  // [T_global] (for w8a8/w4a8)
  bfloat16_t* y_loc;     // [T_global * K, D]
  // Zero-copy wire-gather metadata (active when wire_stride_bytes > 0)
  const void* wire_bg;        // gathered_bg (STRICTLY READ-ONLY!)
  const void* wire_loc;       // packed_local (STRICTLY READ-ONLY!)
  int32_t wire_stride_bytes;  // 0 = legacy compact_x; > 0 = direct wire-gather
  int32_t wire_ep_row0;  // ep_rank * T_pad (for O(1) monotonic wire_bg/wire_loc
                         // fastpath)
  int32_t compact_cap;  // Row capacity of compact_x / y_loc (for e_off==nullptr
                        // clamp)
};

#ifndef XLLM66_HOST_ONLY

__mlu_func__ inline int32_t align_up(int32_t x, int32_t a) {
  return (x + a - 1) & ~(a - 1);
}

// 16-bank WRAM load for [N_tile, K_chunk] from row-major W [N_total,
// K_stride_bytes] row_bytes = bytes per K_chunk (bf16: K_chunk*2, int8:
// K_chunk, int4: K_chunk/2) full_row_bytes = bytes per full K row (bf16: K*2,
// int8: K, int4: K/2) Requires N_tile multiple of 64.
__mlu_func__ inline void load_wram_16bank(int8_t* wram_slot,
                                          const int8_t* W_src,
                                          int32_t n_tile,
                                          int32_t row_bytes,
                                          int32_t full_row_bytes) {
  const int32_t lt_groups = static_cast<uint32_t>(n_tile) >> 6;
  if (row_bytes == full_row_bytes) {
    __memcpy_async(wram_slot,
                   W_src,
                   4 * row_bytes,
                   GDRAM2WRAM,
                   kBankStride,
                   15,
                   4 * row_bytes,
                   lt_groups - 1,
                   4 * row_bytes,
                   15,
                   64 * row_bytes,
                   lt_groups - 1);
  } else {
    for (int32_t grp = 0; grp < lt_groups; ++grp) {
      __memcpy_async(wram_slot + grp * 4 * row_bytes,
                     W_src + static_cast<int64_t>(grp * 64) * full_row_bytes,
                     row_bytes,
                     GDRAM2WRAM,
                     row_bytes,
                     3,
                     kBankStride,
                     15,
                     full_row_bytes,
                     3,
                     4 * full_row_bytes,
                     15);
    }
  }
}

// Fast exact FP32 sigmoid via hardware active_sigmoid (or exp)
__mlu_func__ inline void vec_sigmoid_fp32(float* dst,
                                          const float* src,
                                          int32_t n) {
  __bang_active_sigmoid(dst, src, n);
}

#endif  // XLLM66_HOST_ONLY

// Section entrypoints (called by csrc/api.mlu)
bool try_launch_mega_gate_decode_fast(const bfloat16_t* x_local,
                                      const bfloat16_t* gate_w,
                                      const float* score_bias,
                                      const float* input_smooth,
                                      float* packed_out,
                                      float* direct_rw,
                                      int32_t* direct_eid,
                                      float* ws_logits_split,
                                      int32_t T_local,
                                      int32_t T_pad,
                                      int32_t D,
                                      int32_t E,
                                      int32_t K,
                                      int32_t scoring_mode,
                                      int32_t norm_topk_prob,
                                      float route_scale,
                                      int32_t quantized,
                                      cnrtQueue_t stream);

void launch_mega_gate(const bfloat16_t* x_local,
                      const bfloat16_t* gate_w,
                      const float* score_bias,
                      const float* input_smooth,
                      float* packed,
                      float* direct_rw,
                      int32_t* direct_eid,
                      int32_t T_local,
                      int32_t T_pad,
                      int32_t D,
                      int32_t E,
                      int32_t K,
                      int32_t scoring_mode,
                      int32_t norm_topk_prob,
                      float route_scale,
                      int32_t quantized,
                      cnrtQueue_t stream);

bool try_launch_gate_dispatch_fast(const bfloat16_t* x_local,
                                   const bfloat16_t* gate_w,
                                   const float* score_bias,
                                   const float* input_smooth,
                                   int8_t* out_dispatch,
                                   float* out_rw,
                                   int32_t* out_combine_idx,
                                   int32_t* out_token_count,
                                   float* ws_logits_split,
                                   int32_t* eid_scratch,
                                   int32_t T_local,
                                   int32_t D,
                                   int32_t E,
                                   int32_t K,
                                   int32_t scoring_mode,
                                   int32_t norm_topk,
                                   float route_scale,
                                   int32_t quantized,
                                   int32_t smooth_per_expert,
                                   cnrtQueue_t stream);

void launch_mega_gate_dispatch(const bfloat16_t* x_local,
                               const bfloat16_t* gate_w,
                               const float* score_bias,
                               const float* input_smooth,
                               float* ws_scratch,
                               int32_t* eid_scratch,
                               int8_t* out_dispatch,
                               float* out_rw,
                               int32_t* out_combine_idx,
                               int32_t* out_token_count,
                               int32_t T_local,
                               int32_t D,
                               int32_t E,
                               int32_t K,
                               int32_t scoring_mode,
                               int32_t norm_topk_prob,
                               float route_scale,
                               int32_t quantized,
                               int32_t smooth_per_expert,
                               cnrtQueue_t stream);

void launch_moe_unpack_and_csr(const float* gathered_bg,
                               const float* packed_local,
                               const bfloat16_t* direct_x,
                               const float* direct_rw,
                               const int32_t* direct_eid,
                               const float* input_smooth,
                               RowTokens8 row_tokens,
                               int32_t ep_size,
                               int32_t ep_rank,
                               int32_t T_local,
                               int32_t T_pad,
                               int32_t T_global,
                               int32_t D,
                               int32_t E,
                               int32_t K,
                               int32_t quantized,
                               int32_t direct_unpacked,
                               MoeWsPtrs ws,
                               cnrtQueue_t stream);

void launch_mega_moe_bf16_routed(const bfloat16_t* x,
                                 const bfloat16_t* w13,
                                 const bfloat16_t* w2,
                                 int32_t E_loc,
                                 int32_t D,
                                 int32_t I,
                                 int32_t T_global,
                                 MoeWsPtrs ws,
                                 cnrtQueue_t stream);

void launch_mega_moe_w8a8_routed(const int8_t* w13,
                                 const float* w13_scale,
                                 const float* act_smooth,
                                 const int8_t* w2,
                                 const float* w2_scale,
                                 int32_t E_loc,
                                 int32_t D,
                                 int32_t I,
                                 int32_t T_global,
                                 MoeWsPtrs ws,
                                 cnrtQueue_t stream);

void launch_mega_moe_w4a8_routed(const int8_t* w13,
                                 const float* w13_scale,
                                 const float* act_smooth,
                                 const int8_t* w2,
                                 const float* w2_scale,
                                 int32_t E_loc,
                                 int32_t D,
                                 int32_t I,
                                 int32_t group_size,
                                 int32_t T_global,
                                 MoeWsPtrs ws,
                                 cnrtQueue_t stream);

void launch_shared_expert(const bfloat16_t* x_local,
                          const void* sh_w13,
                          const float* sh_w13_scale,
                          const void* sh_w2,
                          const float* sh_w2_scale,
                          const float* sh_input_smooth,
                          const float* sh_act_smooth,
                          const bfloat16_t* sh_gate_w,
                          bfloat16_t* sh_out,
                          int32_t T_local,
                          int32_t D,
                          int32_t I_sh,
                          int32_t quantized,
                          int32_t has_shared_gate,
                          cnrtQueue_t stream,
                          int32_t max_clusters = 8);

void launch_mega_wire_unpack(const float* gathered_bg,
                             const float* packed_local,
                             RowTokens8 row_tokens,
                             int32_t ep_size,
                             int32_t ep_rank,
                             int32_t T_pad,
                             int32_t T_global,
                             int32_t D,
                             int32_t K,
                             int32_t quantized,
                             void* out_x,
                             float* out_scale,
                             float* out_rw,
                             int32_t* out_eid,
                             cnrtQueue_t stream);

void launch_moe_combine_repad(bfloat16_t* moe_out,
                              const bfloat16_t* sh_out,
                              RowTokens8 row_tokens,
                              int32_t ep_size,
                              int32_t ep_rank,
                              int32_t T_local,
                              int32_t T_pad,
                              int32_t T_global,
                              int32_t gathered_rows,
                              int32_t D,
                              int32_t K,
                              int32_t direct_unpacked,
                              MoeWsPtrs ws,
                              cnrtQueue_t stream);

bool try_launch_macro_decode(const bfloat16_t* x_local,
                             const float* input_smooth,
                             const float* gathered_bg,
                             const float* packed_local,
                             const bfloat16_t* direct_x,
                             const float* direct_rw,
                             const int32_t* direct_eid,
                             const bfloat16_t* external_sh_out,
                             const void* w13,
                             const float* w13_scale,
                             const float* act_smooth,
                             const void* w2,
                             const float* w2_scale,
                             const void* sh_w13,
                             const float* sh_w13_scale,
                             const void* sh_w2,
                             const float* sh_w2_scale,
                             const float* sh_input_smooth,
                             const float* sh_act_smooth,
                             const bfloat16_t* sh_gate_w,
                             bfloat16_t* moe_out,
                             bfloat16_t* sh_out_buf,
                             RowTokens8 row_tokens,
                             int32_t dtype_code,
                             int32_t has_shared_gate,
                             int32_t ep_size,
                             int32_t ep_rank,
                             int32_t T_local,
                             int32_t T_pad,
                             int32_t T_global,
                             int32_t gathered_rows,
                             int32_t D,
                             int32_t I,
                             int32_t I_sh,
                             int32_t E,
                             int32_t K,
                             int32_t w4_group_size,
                             int32_t direct_unpacked,
                             int32_t use_external_sh_out,
                             MoeWsPtrs ws,
                             cnrtQueue_t stream);

}  // namespace xllm66
