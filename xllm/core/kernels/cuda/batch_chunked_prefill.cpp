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

#include <glog/logging.h>

#include <unordered_map>

#include "core/common/global_flags.h"
#include "cuda_ops_api.h"
#include "utils.h"

namespace xllm::kernel::cuda {

void batch_chunked_prefill(const std::string& uri,
                           ffi::Array<int64_t> plan_info,
                           torch::Tensor float_workspace_buffer,
                           torch::Tensor int_workspace_buffer,
                           torch::Tensor page_locked_int_workspace_buffer,
                           torch::Tensor query,
                           torch::Tensor k_cache,
                           torch::Tensor v_cache,
                           torch::Tensor paged_kv_indptr,
                           torch::Tensor paged_kv_indices,
                           torch::Tensor paged_kv_last_page_len,
                           int64_t window_left,
                           double sm_scale,
                           torch::Tensor output,
                           std::optional<torch::Tensor>& output_lse,
                           std::optional<torch::Tensor> qo_indptr,
                           bool causal) {
  VLOG(kGraphExecutorLogVerboseLevel) << "plan_info: " << plan_info;

  torch::Tensor qo_indptr_to_use;
  if (qo_indptr.has_value()) {
    // Use provided qo_indptr from attn_metadata
    // TODO: consturct qo_indptr in CUDA graph execution
    qo_indptr_to_use = qo_indptr.value();
    VLOG(kGraphExecutorLogVerboseLevel)
        << "use provided qo_indptr in CUDA graph execution";
  } else {
    // Create qo_indptr if not provided (backward compatibility)
    const int64_t batch_size = paged_kv_last_page_len.size(0);
    torch::Tensor qo_indptr_host =
        get_cache_buffer(batch_size + 1, torch::kCPU);
    qo_indptr_to_use = qo_indptr_host.to(query.device());
  }

  torch::Tensor v_scale = torch::Tensor();
  auto [scale_v_tensor, scale_v_scalar] = split_scale_param(v_scale);

  auto tdesc = [](const torch::Tensor& t) {
    std::ostringstream os;
    if (!t.defined()) os << "<undef>";
    else os << t.sizes() << "@" << t.device() << ":" << t.scalar_type();
    return os.str();
  };
  LOG(INFO) << "[FFI-TRACE] paged_run uri=" << uri
            << " plan_info.size=" << plan_info.size()
            << " causal=" << causal << " window_left=" << window_left
            << " sm_scale=" << sm_scale
            << " | q=" << tdesc(query) << " k=" << tdesc(k_cache)
            << " v=" << tdesc(v_cache) << " out=" << tdesc(output)
            << " qo_indptr=" << tdesc(qo_indptr_to_use)
            << " paged_kv_indptr=" << tdesc(paged_kv_indptr)
            << " paged_kv_indices=" << tdesc(paged_kv_indices)
            << " paged_kv_last_page_len=" << tdesc(paged_kv_last_page_len)
            << " lse.has_value=" << output_lse.has_value();

  MusaTvmffiStreamGuard stream_guard(query.device());
  try {
  get_function(uri, "paged_run")(
      to_ffi_tensor(float_workspace_buffer),
      to_ffi_tensor(int_workspace_buffer),
      plan_info,
      to_ffi_tensor(query),
      to_ffi_tensor(k_cache),
      to_ffi_tensor(v_cache),
      to_ffi_tensor(qo_indptr_to_use),
      to_ffi_tensor(paged_kv_indptr),
      to_ffi_tensor(paged_kv_indices),
      to_ffi_tensor(paged_kv_last_page_len),
      to_ffi_tensor(output),
      output_lse.has_value() ? to_ffi_tensor(output_lse.value())
                             : ffi::Optional<ffi::Tensor>(),
      /*mask_mode_code=*/causal ? 1 : 0,  // CAUSAL or NON_CAUSAL
      /*kv_layout_code=*/0,               // NHD layout
      window_left,
      support_pdl(),
      /*maybe_custom_mask=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_mask_indptr=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_alibi_slopes=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_prefix_len_ptr=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_token_pos_in_items_ptr=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_max_item_len_ptr=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_k_cache_sf=*/ffi::Optional<ffi::Tensor>(),
      /*maybe_v_cache_sf=*/ffi::Optional<ffi::Tensor>(),
      /*logits_soft_cap=*/0.0,
      sm_scale,
      /*rope_rcp_scale=*/1.0,
      /*rope_rcp_theta=*/1.0 / 10000.0,
      /*token_pos_in_items_len=*/0);
  } catch (const std::exception& e) {
    LOG(FATAL) << "[FFI-TRACE] paged_run THREW: " << e.what()
               << " | uri=" << uri
               << " plan_info.size=" << plan_info.size();
  }
  LOG(INFO) << "[FFI-TRACE] paged_run OK";
}

void batch_chunked_prefill_musa(const std::string& uri,
                                torch::Tensor query,
                                torch::Tensor k_cache,
                                torch::Tensor v_cache,
                                torch::Tensor cu_seqlens_q,
                                torch::Tensor seqused_k,
                                torch::Tensor page_table,
                                int max_seqlen_q,
                                int max_seqlen_kv,
                                double sm_scale,
                                torch::Tensor output,
                                std::optional<torch::Tensor>& output_lse,
                                bool causal) {
  if (!output_lse.has_value()) {
    output_lse = torch::empty({query.size(1), query.size(0)}, output.dtype())
                     .to(query.device());
  }
  auto q_descale = torch::ones({1, 8}, output.dtype()).to(query.device());
  auto k_descale = torch::ones({1, 8}, output.dtype()).to(query.device());
  auto v_descale = torch::ones({1, 8}, output.dtype()).to(query.device());
  MusaTvmffiStreamGuard stream_guard(query.device());
  get_function(uri, "run")(to_ffi_tensor(query),
                           to_ffi_tensor(k_cache),
                           to_ffi_tensor(v_cache),
                           /*k_new*/ ffi::Optional<ffi::Tensor>(),
                           /*v_new*/ ffi::Optional<ffi::Tensor>(),
                           /*q_v*/ ffi::Optional<ffi::Tensor>(),
                           to_ffi_tensor(cu_seqlens_q),
                           /*cu_seqlens_k*/ ffi::Optional<ffi::Tensor>(),
                           /*cu_seqlens_k_new*/ ffi::Optional<ffi::Tensor>(),
                           /*seqused_q*/ ffi::Optional<ffi::Tensor>(),
                           to_ffi_tensor(seqused_k),
                           max_seqlen_q,
                           max_seqlen_kv,
                           to_ffi_tensor(page_table),
                           /*kv_batch_idx*/ ffi::Optional<ffi::Tensor>(),
                           /*leftpad_k*/ ffi::Optional<ffi::Tensor>(),
                           /*rotary_cos*/ ffi::Optional<ffi::Tensor>(),
                           /*rotary_sin*/ ffi::Optional<ffi::Tensor>(),
                           /*seqlens_rotary*/ ffi::Optional<ffi::Tensor>(),
                           /*q_descale*/ ffi::Optional<ffi::Tensor>(),
                           /*k_descale*/ ffi::Optional<ffi::Tensor>(),
                           /*v_descale*/ ffi::Optional<ffi::Tensor>(),
                           //  /*q_descale*/to_ffi_tensor(q_descale),
                           //  /*k_descale*/to_ffi_tensor(k_descale),
                           //  /*v_descale*/to_ffi_tensor(v_descale),
                           sm_scale,
                           causal,
                           /*window_size_left*/ 1023,
                           /*window_size_right*/ 0,
                           /*attention_chunk*/ 0,
                           /*softcap*/ 0.0,
                           /*mp_margin*/ 0,
                           /*num_splits*/ 0,
                           /*num_splits_dynamic*/ ffi::Optional<ffi::Tensor>(),
                           /*batch_table*/ ffi::Optional<ffi::Tensor>(),
                           /*num_m_blocks*/ ffi::Optional<ffi::Tensor>(),
                           /*learnable_sink*/ ffi::Optional<ffi::Tensor>(),
                           to_ffi_tensor(output),
                           to_ffi_tensor(output_lse.value()),
                           /*cp_world_size*/ 1,
                           /*cp_rank*/ 0,
                           /*cp_tot_seqused_k*/ ffi::Optional<ffi::Tensor>());
}

}  // namespace xllm::kernel::cuda
