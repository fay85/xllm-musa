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
#include "kernels/mlu/bangc/src/qwen_qsa/qsa_host.h"

#include <cnrt.h>

#include <algorithm>

#include "kernels/mlu/bangc/src/qwen_qsa/qsa_attn.h"
#include "kernels/mlu/bangc/src/qwen_qsa/qsa_prepare.h"
#include "kernels/mlu/bangc/src/qwen_qsa/qsa_proj.h"
#include "kernels/mlu/bangc/src/qwen_qsa/qsa_select.h"

extern "C" {

int32_t qsa_init() { return qsa::proj_init(); }

size_t qsa_workspace_bytes(int32_t valid,
                           int32_t hidden_size,
                           int32_t num_q_heads,
                           int32_t num_kv_heads,
                           int32_t is_reuse) {
  int32_t z_cols = num_q_heads * 512 + num_kv_heads * 512;
  int32_t o_cols = num_q_heads * 256;
  size_t ws = 0;
  ws = std::max(ws,
                qsa::proj_matmul_workspace_bytes(valid, z_cols, hidden_size));
  ws = std::max(ws,
                qsa::proj_matmul_workspace_bytes(
                    valid, is_reuse ? 128 : 640, hidden_size));
  ws = std::max(ws,
                qsa::proj_matmul_workspace_bytes(valid, hidden_size, o_cols));
  if (!is_reuse) {
    // Dense attention can skip selection and project only the 128 key
    // columns. CNNL may need more workspace for this narrower projection.
    if (valid >= 64) {
      ws = std::max(ws,
                    qsa::proj_matmul_workspace_bytes(valid, 128, hidden_size));
    }
    ws = std::max(ws, qsa::select_workspace_bytes(valid));
  }
  ws =
      std::max(ws, qsa::attn_workspace_bytes(valid, num_q_heads, num_kv_heads));
  return ws;
}

int32_t qsa_forward(void* stream_ptr,
                    const void* x,
                    const void* wqkv,
                    const void* wo,
                    const void* wi,
                    const void* wq,
                    const void* wk,
                    const void* wiq,
                    const void* wik,
                    const int32_t* position,
                    const int32_t* rope_pos,
                    const float* freqs,
                    const int64_t* request,
                    const int64_t* table,
                    const int64_t* ctable,
                    const int64_t* main_slot,
                    void* cache,
                    void* value_cache,
                    void* comp,
                    int32_t* ids,
                    int32_t* tail,
                    void* output_parallel,
                    void* z_buf,
                    void* q_buf,
                    void* proj_buf,
                    void* iq_buf,
                    void* attn_buf,
                    void* workspace,
                    size_t workspace_bytes,
                    int32_t rows,
                    int32_t valid,
                    int32_t hidden_size,
                    int32_t num_q_heads,
                    int32_t num_kv_heads,
                    int32_t page_size,
                    int64_t cache_slots,
                    int32_t comp_pg,
                    int32_t max_pages,
                    int32_t max_visible,
                    int32_t is_reuse,
                    int32_t single_h0,
                    int32_t num_runs,
                    float eps) {
  cnrtQueue_t queue = reinterpret_cast<cnrtQueue_t>(stream_ptr);
  const int32_t z_cols = num_q_heads * 512 + num_kv_heads * 512;
  const int32_t o_cols = num_q_heads * 256;

  const bool run_s1 = (wqkv != nullptr);
  const bool run_s6 = (wo != nullptr);
  const bool dense_direct =
      (position != nullptr) &&
      qsa_use_dense_direct(
          valid, num_q_heads, num_kv_heads, page_size, max_pages, max_visible);
  const bool skip_s4 = (is_reuse != 0) || (dense_direct && ids == nullptr);
  // prep_reuse == 1 reads packed 128-column IK projections (stride 128, offset
  // 0), which only matches S1b when run_s1 executes with s1b_n == 128.
  const int32_t prep_reuse = (skip_s4 && run_s1) ? 1 : 0;
  const int32_t s1b_n = (!prep_reuse) ? 640 : 128;
  int32_t rc = 0;
  if (run_s1) {
    const void* s1b_w = (!prep_reuse)
                            ? wi
                            : (reinterpret_cast<const char*>(wi) +
                               static_cast<size_t>(512) * hidden_size * 2);
    const bool use_fused_s1 =
        (valid > 0 && valid <= 128 && s1b_n > 0 && hidden_size <= 2048 &&
         (hidden_size % 64) == 0 && (z_cols % 64) == 0 && (s1b_n % 64) == 0 &&
         (z_cols + s1b_n) >= 2048 &&
         static_cast<int64_t>(z_cols + s1b_n) * hidden_size <= 25165824);
    if (use_fused_s1) {
      rc = qsa::proj_bf16_smallm_dual_k2048(queue,
                                            valid,
                                            z_cols,
                                            s1b_n,
                                            hidden_size,
                                            x,
                                            wqkv,
                                            s1b_w,
                                            z_buf,
                                            proj_buf);
      if (rc != 0) {
        return rc;
      }
    } else {
      // S1a: Main QKV projection: z[valid, z_cols] = x[:valid] @ wqkv.T
      rc = qsa::proj_bf16_matmul(queue,
                                 valid,
                                 z_cols,
                                 hidden_size,
                                 x,
                                 wqkv,
                                 z_buf,
                                 workspace,
                                 workspace_bytes);
      if (rc != 0) {
        return rc;
      }

      // S1b: Indexer QK projection
      if (s1b_n > 0) {
        rc = qsa::proj_bf16_matmul(queue,
                                   valid,
                                   s1b_n,
                                   hidden_size,
                                   x,
                                   s1b_w,
                                   proj_buf,
                                   workspace,
                                   workspace_bytes);
        if (rc != 0) {
          return rc;
        }
      }
    }
  }

  void* pad_zero_buf = run_s6 ? output_parallel : attn_buf;
  const int32_t pad_zero_cols = run_s6 ? hidden_size : o_cols;
  rc = qsa::prepare_native(queue,
                           z_buf,
                           proj_buf,
                           wq,
                           wk,
                           wiq,
                           wik,
                           rope_pos,
                           freqs,
                           main_slot,
                           request,
                           q_buf,
                           cache,
                           value_cache,
                           iq_buf,
                           comp,
                           valid,
                           num_q_heads,
                           num_kv_heads,
                           page_size,
                           cache_slots,
                           eps,
                           prep_reuse,
                           pad_zero_buf,
                           rows,
                           pad_zero_cols);
  if (rc != 0) {
    return rc;
  }

  // S4: Indexer scoring + exact Top-512 selection + open tail (skipped on
  // reuse or dense-causal direct!)
  if (!skip_s4) {
    rc = qsa::launch_indexer_select(queue,
                                    iq_buf,
                                    comp,
                                    ctable,
                                    request,
                                    position,
                                    ids,
                                    tail,
                                    workspace,
                                    valid,
                                    max_pages,
                                    comp_pg,
                                    max_visible,
                                    num_runs);
    if (rc != 0) {
      return rc;
    }
  }

  // S5: Paged sparse GQA online softmax + sigmoid(gate) epilogue
  rc = qsa::launch_sparse_attn_gate(queue,
                                    q_buf,
                                    z_buf,
                                    cache,
                                    value_cache,
                                    table,
                                    request,
                                    ids,
                                    tail,
                                    attn_buf,
                                    workspace,
                                    valid,
                                    num_q_heads,
                                    num_kv_heads,
                                    max_pages,
                                    page_size,
                                    max_visible,
                                    single_h0,
                                    position,
                                    num_runs);
  if (rc != 0) {
    return rc;
  }

  // S6: Local row-parallel output projection: output_parallel[:valid] =
  // attn[:valid] @ wo.T
  if (run_s6) {
    const bool use_smallm_s6 =
        (valid > 0 && valid <= 24 && o_cols <= 2048 && (o_cols % 64) == 0 &&
         (hidden_size % 64) == 0 && hidden_size >= 2048 &&
         static_cast<int64_t>(hidden_size) * o_cols <= 4194304);
    if (use_smallm_s6) {
      rc = qsa::proj_bf16_smallm_dual_k2048(queue,
                                            valid,
                                            hidden_size,
                                            /*n2=*/0,
                                            o_cols,
                                            attn_buf,
                                            wo,
                                            nullptr,
                                            output_parallel,
                                            nullptr);
    } else {
      rc = qsa::proj_bf16_matmul(queue,
                                 valid,
                                 hidden_size,
                                 o_cols,
                                 attn_buf,
                                 wo,
                                 output_parallel,
                                 workspace,
                                 workspace_bytes);
    }
    if (rc != 0) {
      return rc;
    }
  }

  // Padded rows [valid..rows) already zeroed in launch_prepare_fused!
  return 0;
}

}  // extern "C"
