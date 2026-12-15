/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <musa_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce_policy.h"
#include "core/framework/parallel_state/musa_process_group.h"
#include "core/util/env_var.h"
#include "torch_musa/csrc/core/MUSAStream.h"

namespace xllm {

void register_musa_custom_all_reduce_kernel();

namespace {

std::mutex g_custom_allreduce_instances_mutex;
std::mutex g_custom_allreduce_algorithm_mutex;
std::unordered_set<MusaCustomAllReduce*> g_custom_allreduce_instances;
std::unordered_map<MusaCustomAllReduce*, uint64_t> g_long_prefill_generations;

int64_t op_meta_size() {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_custom_ar::meta_size", "")
                       .typed<int64_t()>();
  return op.call();
}

std::tuple<int64_t, torch::Tensor> op_allocate_shared_buffer_and_handle(
    int64_t size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::allocate_shared_buffer_and_handle",
                             "")
          .typed<std::tuple<int64_t, torch::Tensor>(int64_t)>();
  return op.call(size);
}

int64_t op_open_mem_handle(torch::Tensor& handle) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_custom_ar::open_mem_handle", "")
                       .typed<int64_t(torch::Tensor&)>();
  return op.call(handle);
}

int64_t op_init_custom_ar(const std::vector<int64_t>& ipc_ptrs,
                          torch::Tensor& rank_data,
                          int64_t rank,
                          bool fully_connected) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::init_custom_ar", "")
          .typed<int64_t(
              const std::vector<int64_t>&, torch::Tensor&, int64_t, bool)>();
  return op.call(ipc_ptrs, rank_data, rank, fully_connected);
}

void op_set_algorithm(int64_t custom_ar_handle, int64_t algorithm) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_custom_ar::set_algorithm", "")
                       .typed<void(int64_t, int64_t)>();
  op.call(custom_ar_handle, algorithm);
}

void op_register_buffer(int64_t custom_ar_handle,
                        const std::vector<int64_t>& ipc_ptrs) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_custom_ar::register_buffer", "")
                       .typed<void(int64_t, const std::vector<int64_t>&)>();
  op.call(custom_ar_handle, ipc_ptrs);
}

void op_all_reduce(int64_t custom_ar_handle,
                   torch::Tensor& input,
                   torch::Tensor& output,
                   int64_t registered_buffer,
                   int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::all_reduce", "")
          .typed<void(
              int64_t, torch::Tensor&, torch::Tensor&, int64_t, int64_t)>();
  op.call(custom_ar_handle,
          input,
          output,
          registered_buffer,
          registered_buffer_size);
}

void op_dispose(int64_t custom_ar_handle) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_custom_ar::dispose", "")
                       .typed<void(int64_t)>();
  op.call(custom_ar_handle);
}

void op_all_gather(int64_t custom_ar_handle,
                   torch::Tensor& input,
                   torch::Tensor& output,
                   int64_t registered_buffer,
                   int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::all_gather", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, int64_t, int64_t)>();
  op.call(custom_ar_handle,
          input,
          output,
          registered_buffer,
          registered_buffer_size);
}

bool op_all_gather_topk_u16(int64_t custom_ar_handle,
                            torch::Tensor& input,
                            torch::Tensor& output,
                            int64_t registered_buffer,
                            int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::all_gather_topk_u16", "")
          .typed<bool(int64_t, torch::Tensor&, torch::Tensor&, int64_t, int64_t)>();
  return op.call(custom_ar_handle, input, output, registered_buffer, registered_buffer_size);
}

void op_reduce_scatter(int64_t custom_ar_handle,
                       torch::Tensor& input,
                       torch::Tensor& output,
                       int64_t registered_buffer,
                       int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::reduce_scatter", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, int64_t, int64_t)>();
  op.call(custom_ar_handle,
          input,
          output,
          registered_buffer,
          registered_buffer_size);
}


void op_all_reduce_mhc_post_norm(int64_t custom_ar_handle,
                                 torch::Tensor& input,
                                 torch::Tensor& opt_addend,
                                 torch::Tensor& residual,
                                 torch::Tensor& h_post,
                                 torch::Tensor& h_comb,
                                 torch::Tensor& h_pre,
                                 torch::Tensor& norm_w,
                                 double eps,
                                 torch::Tensor& res1_out,
                                 torch::Tensor& norm_out,
                                 int64_t registered_buffer,
                                 int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::all_reduce_mhc_post_norm", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, double, torch::Tensor&, torch::Tensor&,
                      int64_t, int64_t)>();
  op.call(custom_ar_handle, input, opt_addend, residual, h_post, h_comb, h_pre,
          norm_w, eps, res1_out, norm_out, registered_buffer, registered_buffer_size);
}

void op_reduce_scatter_add_mhc_post_norm(int64_t custom_ar_handle,
                                         torch::Tensor& input,
                                         torch::Tensor& opt_local_addend,
                                         torch::Tensor& residual,
                                         torch::Tensor& h_post,
                                         torch::Tensor& h_comb,
                                         torch::Tensor& h_pre,
                                         torch::Tensor& norm_w,
                                         double eps,
                                         torch::Tensor& res1_out,
                                         torch::Tensor& norm_out,
                                         int64_t registered_buffer,
                                         int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::reduce_scatter_add_mhc_post_norm", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, double, torch::Tensor&, torch::Tensor&,
                      int64_t, int64_t)>();
  op.call(custom_ar_handle, input, opt_local_addend, residual, h_post, h_comb,
          h_pre, norm_w, eps, res1_out, norm_out, registered_buffer,
          registered_buffer_size);
}

void op_pair_all_reduce_add(int64_t custom_ar_handle,
                            torch::Tensor& input,
                            torch::Tensor& residual,
                            torch::Tensor& opt_bias,
                            torch::Tensor& out,
                            int64_t registered_buffer,
                            int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::pair_all_reduce_add", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, int64_t, int64_t)>();
  op.call(custom_ar_handle, input, residual, opt_bias, out, registered_buffer,
          registered_buffer_size);
}

void op_persistent_dspark_markov_ksteps(
    int64_t custom_ar_handle,
    const torch::Tensor& local_logits,
    torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    torch::Tensor& tokens_out,
    int64_t vocab_offset,
    int64_t start_step,
    int64_t num_steps,
    int64_t start_dst_col,
    int64_t col_mode,
    bool fp32_logits,
    int64_t registered_buffer,
    int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::persistent_dspark_markov_ksteps", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, torch::Tensor&, int64_t, int64_t, int64_t,
                      int64_t, int64_t, bool, int64_t, int64_t)>();
  torch::Tensor local_logits_ref = local_logits;
  torch::Tensor markov_embed_ref = markov_embed;
  torch::Tensor markov_head_shard_ref = markov_head_shard;
  op.call(custom_ar_handle, local_logits_ref, prev_ids, markov_embed_ref,
          markov_head_shard_ref, tokens_out, vocab_offset, start_step, num_steps,
          start_dst_col, col_mode, fp32_logits, registered_buffer,
          registered_buffer_size);
}

void op_all_gather_argmax(int64_t custom_ar_handle,
                          torch::Tensor& packed_in,
                          torch::Tensor& prev_out,
                          torch::Tensor& tokens_out,
                          int64_t step_col,
                          int64_t registered_buffer,
                          int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::all_gather_argmax", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      int64_t, int64_t, int64_t)>();
  op.call(custom_ar_handle, packed_in, prev_out, tokens_out, step_col,
          registered_buffer, registered_buffer_size);
}


void op_w4a8_combine_ar_mhc(int64_t custom_ar_handle,
                            torch::Tensor& expert_output,
                            torch::Tensor& expert_ids,
                            torch::Tensor& route_rows,
                            torch::Tensor& route_weights,
                            int64_t first_expert,
                            torch::Tensor& opt_addend,
                            torch::Tensor& residual,
                            torch::Tensor& h_post,
                            torch::Tensor& h_comb,
                            torch::Tensor& h_pre,
                            torch::Tensor& norm_w,
                            double eps,
                            torch::Tensor& res1_out,
                            torch::Tensor& norm_out,
                            int64_t registered_buffer,
                            int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::w4a8_combine_ar_mhc", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, int64_t, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, double, torch::Tensor&, torch::Tensor&,
                      int64_t, int64_t)>();
  op.call(custom_ar_handle, expert_output, expert_ids, route_rows, route_weights,
          first_expert, opt_addend, residual, h_post, h_comb, h_pre, norm_w, eps,
          res1_out, norm_out, registered_buffer, registered_buffer_size);
}

void op_w4a8_combine_rs_mhc(int64_t custom_ar_handle,
                            torch::Tensor& expert_output,
                            torch::Tensor& expert_ids,
                            torch::Tensor& route_rows,
                            torch::Tensor& route_weights,
                            int64_t first_expert,
                            torch::Tensor& opt_local_addend,
                            torch::Tensor& residual,
                            torch::Tensor& h_post,
                            torch::Tensor& h_comb,
                            torch::Tensor& h_pre,
                            torch::Tensor& norm_w,
                            double eps,
                            torch::Tensor& res1_out,
                            torch::Tensor& norm_out,
                            int64_t registered_buffer,
                            int64_t registered_buffer_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::w4a8_combine_rs_mhc", "")
          .typed<void(int64_t, torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, int64_t, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, torch::Tensor&, torch::Tensor&,
                      torch::Tensor&, double, torch::Tensor&, torch::Tensor&,
                      int64_t, int64_t)>();
  op.call(custom_ar_handle, expert_output, expert_ids, route_rows, route_weights,
          first_expert, opt_local_addend, residual, h_post, h_comb, h_pre, norm_w, eps,
          res1_out, norm_out, registered_buffer, registered_buffer_size);
}

void op_free_shared_buffer(int64_t ptr) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::free_shared_buffer", "")
          .typed<void(int64_t)>();
  op.call(ptr);
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>>
op_get_graph_buffer_ipc_meta(int64_t custom_ar_handle) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::get_graph_buffer_ipc_meta", "")
          .typed<std::tuple<std::vector<int64_t>, std::vector<int64_t>>(
              int64_t)>();
  return op.call(custom_ar_handle);
}

void op_register_graph_buffers(
    int64_t custom_ar_handle,
    const std::vector<std::vector<int64_t>>& handles,
    const std::vector<std::vector<int64_t>>& offsets) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::register_graph_buffers", "")
          .typed<void(int64_t,
                      const std::vector<std::vector<int64_t>>&,
                      const std::vector<std::vector<int64_t>>&)>();
  op.call(custom_ar_handle, handles, offsets);
}

bool supported_world_size(int32_t world_size) {
  return world_size == 2 || world_size == 4 || world_size == 6 ||
         world_size == 8;
}

bool supported_dtype(torch::ScalarType dtype) {
  return dtype == torch::kFloat32 || dtype == torch::kFloat16 ||
         dtype == torch::kBFloat16;
}

bool is_weak_contiguous(const torch::Tensor& tensor) {
  if (tensor.is_contiguous()) {
    return true;
  }
  const int64_t storage_nbytes =
      static_cast<int64_t>(tensor.storage().nbytes());
  return storage_nbytes - tensor.storage_offset() * tensor.element_size() ==
         tensor.numel() * tensor.element_size();
}

bool is_16_byte_aligned(const torch::Tensor& tensor) {
  return reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

}  // namespace

bool musa_custom_allreduce_enabled(ProcessGroup* process_group) {
  auto* musa_process_group = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return false;
  }
  return musa_process_group->custom_allreduce_enabled();
}

std::optional<torch::Tensor> musa_allreduce_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output) {
  const char* disable_dsv4_custom_ar =
      std::getenv("XLLM_DSV4_DISABLE_CUSTOM_AR");
  if (disable_dsv4_custom_ar != nullptr &&
      std::string(disable_dsv4_custom_ar) == "1") {
    return std::nullopt;
  }
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->allreduce_custom(input, output);
}

std::optional<torch::Tensor> musa_allreduce_tp_custom(
    ProcessGroup* process_group,
    torch::Tensor& input) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->allreduce_tp_custom(input);
}

std::optional<torch::Tensor> musa_allgather_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->allgather_custom(input, output);
}

std::optional<torch::Tensor> musa_allgather_topk_u16_custom(
    ProcessGroup* process_group,
    torch::Tensor& input) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) {
    return std::nullopt;
  }
  return pg->custom_allreduce_ptr()->allgather_topk_u16(input);
}

std::optional<torch::Tensor> musa_reduce_scatter_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->reduce_scatter_custom(input, output);
}


std::optional<std::pair<torch::Tensor, torch::Tensor>>
musa_allreduce_mhc_post_norm_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) {
    return std::nullopt;
  }
  return pg->custom_allreduce_ptr()->allreduce_mhc_post_norm(
      input, opt_addend, residual, h_post, h_comb, h_pre, norm_w, eps);
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
musa_reduce_scatter_add_mhc_post_norm_custom(
    ProcessGroup* process_group,
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_local_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) {
    return std::nullopt;
  }
  return pg->custom_allreduce_ptr()->reduce_scatter_add_mhc_post_norm(
      input, opt_local_addend, residual, h_post, h_comb, h_pre, norm_w, eps);
}

std::optional<torch::Tensor> musa_pair_allreduce_add_custom(
    ProcessGroup* process_group,
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const std::optional<torch::Tensor>& opt_bias) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) {
    return std::nullopt;
  }
  return pg->custom_allreduce_ptr()->pair_allreduce_add(
      input, residual, opt_bias);
}

bool musa_allgather_argmax_custom(
    ProcessGroup* process_group,
    torch::Tensor& packed_in,
    torch::Tensor& prev_out,
    torch::Tensor& tokens_out,
    int64_t step_col) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) {
    return false;
  }
  return pg->custom_allreduce_ptr()->allgather_argmax(
      packed_in, prev_out, tokens_out, step_col);
}

bool musa_persistent_dspark_markov_ksteps_custom(
    ProcessGroup* process_group,
    const torch::Tensor& local_logits,
    torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    torch::Tensor& tokens_out,
    int64_t vocab_offset,
    int64_t start_step,
    int64_t num_steps,
    int64_t start_dst_col,
    int64_t col_mode,
    bool fp32_logits) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) {
    return false;
  }
  return pg->custom_allreduce_ptr()->persistent_dspark_markov_ksteps(
      local_logits, prev_ids, markov_embed, markov_head_shard, tokens_out,
      vocab_offset, start_step, num_steps, start_dst_col, col_mode,
      fp32_logits);
}


std::optional<std::pair<torch::Tensor, torch::Tensor>>
musa_w4a8_combine_ar_mhc_custom(
    ProcessGroup* process_group,
    const torch::Tensor& expert_output,
    const torch::Tensor& expert_ids,
    const torch::Tensor& route_rows,
    const torch::Tensor& route_weights,
    int64_t first_expert,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) return std::nullopt;
  return pg->custom_allreduce_ptr()->w4a8_combine_ar_mhc(
      expert_output, expert_ids, route_rows, route_weights, first_expert,
      opt_addend, residual, h_post, h_comb, h_pre, norm_w, eps);
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
musa_w4a8_combine_rs_mhc_custom(
    ProcessGroup* process_group,
    const torch::Tensor& expert_output,
    const torch::Tensor& expert_ids,
    const torch::Tensor& route_rows,
    const torch::Tensor& route_weights,
    int64_t first_expert,
    const std::optional<torch::Tensor>& opt_local_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  auto* pg = dynamic_cast<ProcessGroupImpl*>(process_group);
  if (pg == nullptr || pg->custom_allreduce_ptr() == nullptr) return std::nullopt;
  return pg->custom_allreduce_ptr()->w4a8_combine_rs_mhc(
      expert_output, expert_ids, route_rows, route_weights, first_expert,
      opt_local_addend, residual, h_post, h_comb, h_pre, norm_w, eps);
}

MusaCustomAllReduce::MusaCustomAllReduce(int32_t rank,
                                         int32_t world_size,
                                         const std::string& group_name,
                                         const torch::Device& device,
                                         c10::intrusive_ptr<c10d::Store> store)
    : rank_(rank),
      world_size_(world_size),
      group_name_(group_name),
      device_(device),
      store_(std::move(store)),
      enable_tp_allreduce_(
          util::get_bool_env("XLLM_MUSA_ENABLE_TP_CUSTOM_AR", true)) {
  if (const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_MAX_BYTES");
      e != nullptr && e[0] != '\0') {
    const int64_t req = std::stoll(e);
    if (req >= 8 * 1024 * 1024 && (req % (8 * 1024 * 1024)) == 0 &&
        req <= 128 * 1024 * 1024) {
      max_size_bytes_ = req;
    }
  }
  if (group_name_ == "tp_group" && world_size_ > 1) {
    CHECK(store_ != nullptr);
    const std::string prefix = "xllm_custom_ar/tp_group/generic_policy/";
    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(world_size_));
    for (int32_t peer = 0; peer < world_size_; ++peer) {
      keys.emplace_back(prefix + std::to_string(peer));
    }
    const uint8_t selected = enable_tp_allreduce_ ? 1 : 0;
    store_->set(keys[rank_], std::vector<uint8_t>{selected});
    store_->wait(keys);
    for (const std::string& key : keys) {
      CHECK(store_->get(key) == std::vector<uint8_t>{selected})
          << "MUSA TP custom-allreduce policy must match on every rank";
    }
    LOG(INFO) << "[MUSA_TP_REDUCE_POLICY] group=" << group_name_
              << ", rank=" << rank_ << ", world_size=" << world_size_
              << ", enabled=" << enable_tp_allreduce_
              << ", max_bytes=" << max_size_bytes_;
  }
  // cp_group is the prefill context-parallel pair. It uses the same two-stage
  // algorithm as the world group; one-stage stays limited to non-generic TP.
  if (group_name_ != "tp_group" && group_name_ != "world_group" &&
      group_name_ != "moe_tp_group" && group_name_ != "cp_group" &&
      group_name_ != "dp_group") {
    return;
  }
  if (!supported_world_size(world_size_)) {
    CHECK(!enable_tp_allreduce_ || group_name_ != "tp_group" ||
          world_size_ <= 1)
        << "Requested MUSA TP custom all-reduce has an unsupported group size";
    LOG(WARNING) << "Custom all-reduce disabled for " << group_name_
                 << ": unsupported world size " << world_size_;
    return;
  }
  if (enable_tp_allreduce_ && group_name_ == "tp_group") {
    // An explicitly selected collective must not silently change backend on
    // only one rank after an IPC/device initialization failure.
    init();
    return;
  }
  try {
    init();
  } catch (const std::exception& e) {
    LOG(WARNING) << "Custom all-reduce disabled for " << group_name_ << ": "
                 << e.what();
    enabled_ = false;
  }
}

MusaCustomAllReduce::~MusaCustomAllReduce() {
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    g_custom_allreduce_instances.erase(this);
    g_long_prefill_generations.erase(this);
  }
  const c10::DeviceGuard device_guard(device_);
  if (custom_ar_handle_ != 0) {
    op_dispose(custom_ar_handle_);
    custom_ar_handle_ = 0;
  }
  if (!meta_ptrs_.empty() && rank_ < static_cast<int32_t>(meta_ptrs_.size()) &&
      meta_ptrs_[rank_] != 0) {
    op_free_shared_buffer(meta_ptrs_[rank_]);
  }
  if (!buffer_ptrs_.empty() &&
      rank_ < static_cast<int32_t>(buffer_ptrs_.size()) &&
      buffer_ptrs_[rank_] != 0) {
    op_free_shared_buffer(buffer_ptrs_[rank_]);
  }
}

void MusaCustomAllReduce::long_prefill_host_barrier() {
  CHECK(store_ != nullptr);
  CHECK_GE(rank_, 0);
  CHECK_LT(rank_, world_size_);
  uint64_t generation = 0;
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    generation = ++g_long_prefill_generations[this];
  }
  const std::string base = "xllm_long_prefill/" + group_name_ + "/";
  const std::string prefix = base + std::to_string(generation) + "/";
  std::vector<std::string> keys;
  keys.reserve(world_size_);
  for (int32_t rank = 0; rank < world_size_; ++rank) {
    keys.emplace_back(prefix + std::to_string(rank));
  }
  store_->set(keys[rank_], std::vector<uint8_t>{1});
  store_->wait(keys, std::chrono::seconds(120));
  // Arrival in generation N proves every peer has finished waiting for N-1.
  // Keep only the current round; do not leak millions of keys in long runs.
  if (rank_ == 0 && generation > 1) {
    const std::string previous = base + std::to_string(generation - 1) + "/";
    for (int32_t rank = 0; rank < world_size_; ++rank) {
      store_->deleteKey(previous + std::to_string(rank));
    }
  }
}

void musa_long_prefill_host_barrier(ProcessGroup* process_group) {
  auto* musa_group = dynamic_cast<ProcessGroupImpl*>(process_group);
  CHECK(musa_group != nullptr)
      << "Long-prefill rendezvous requires a MUSA group";
  musa_group->long_prefill_host_barrier();
}

void MusaCustomAllReduce::init() {
  // Keep the native dispatcher registrations when linking static archives.
  register_musa_custom_all_reduce_kernel();
  const c10::DeviceGuard device_guard(device_);
  CHECK(store_ != nullptr) << "Custom all-reduce requires a c10d store.";

  const int64_t meta_bytes = op_meta_size();
  meta_ptrs_ = create_shared_buffer(meta_bytes + max_size_bytes_, "meta");
  buffer_ptrs_ = create_shared_buffer(max_size_bytes_, "buffer");

  rank_data_ =
      torch::empty({8 * 1024 * 1024},
                   torch::TensorOptions().dtype(torch::kUInt8).device(device_));
  // TP2 generic reductions use two-stage communication. The one-stage MUSA
  // path produced malformed outputs in mixed-request Qwen3.8 MTP evaluation;
  // the existing world-group policy also uses two-stage communication.
  const bool tp2_generic =
      enable_tp_allreduce_ && group_name_ == "tp_group" && world_size_ == 2;
  // Wave 5A: use auto size-based dispatch (algorithm=0: 1stage < 256KB,
  // 2stage >= 256KB) on world_group so BF16 decode EP AR uses 1-stage!
  static const bool world_auto =
      util::get_bool_env("XLLM_MUSA_WORLD_CUSTOM_AR_AUTO", true);
  // Wave 5B-3: auto 1stage (<256KB) / 2stage (>=256KB) on BOTH tp_group and world_group!
  const int64_t algorithm =
      world_auto ? 0 : (group_name_ == "tp_group" && !tp2_generic ? 1 : 2);
  custom_ar_handle_ =
      op_init_custom_ar(meta_ptrs_, rank_data_, rank_, fully_connected_);
  op_set_algorithm(custom_ar_handle_, algorithm);
  op_register_buffer(custom_ar_handle_, buffer_ptrs_);
  enabled_ = true;
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    g_custom_allreduce_instances.insert(this);
  }

  LOG(INFO) << "Custom all-reduce enabled for group " << group_name_
            << ", rank=" << rank_ << ", world_size=" << world_size_
            << ", algorithm=" << algorithm << ", max_bytes=" << max_size_bytes_;
}

std::vector<int64_t> MusaCustomAllReduce::create_shared_buffer(
    int64_t size_in_bytes,
    const std::string& name) {
  const c10::DeviceGuard device_guard(device_);
  auto [local_ptr, local_handle] =
      op_allocate_shared_buffer_and_handle(size_in_bytes);

  const std::string key_prefix =
      "xllm_custom_ar/" + group_name_ + "/" + name + "/";
  const std::string local_key = key_prefix + std::to_string(rank_);
  store_->set(local_key, tensor_to_bytes(local_handle));

  std::vector<std::string> keys;
  keys.reserve(world_size_);
  for (int32_t i = 0; i < world_size_; ++i) {
    keys.push_back(key_prefix + std::to_string(i));
  }
  store_->wait(keys);

  std::vector<int64_t> ptrs(world_size_, 0);
  for (int32_t i = 0; i < world_size_; ++i) {
    if (i == rank_) {
      ptrs[i] = local_ptr;
      continue;
    }
    std::vector<uint8_t> bytes = store_->get(keys[i]);
    torch::Tensor handle_tensor = bytes_to_tensor(bytes);
    ptrs[i] = op_open_mem_handle(handle_tensor);
  }
  return ptrs;
}

std::vector<uint8_t> MusaCustomAllReduce::tensor_to_bytes(
    const torch::Tensor& tensor) const {
  torch::Tensor cpu_tensor = tensor.to(torch::kCPU).contiguous();
  std::vector<uint8_t> bytes(cpu_tensor.numel() * cpu_tensor.element_size());
  std::memcpy(bytes.data(), cpu_tensor.data_ptr<uint8_t>(), bytes.size());
  return bytes;
}

torch::Tensor MusaCustomAllReduce::bytes_to_tensor(
    const std::vector<uint8_t>& bytes) const {
  torch::Tensor tensor = torch::empty(
      {static_cast<int64_t>(bytes.size())},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  std::memcpy(tensor.data_ptr<uint8_t>(), bytes.data(), bytes.size());
  return tensor;
}

bool MusaCustomAllReduce::should_use(const torch::Tensor& input) const {
  if (!enabled_ || !input.defined() || input.numel() == 0) {
    return false;
  }
  if (input.device() != device_) {
    return false;
  }
  if (!supported_dtype(input.scalar_type())) {
    return false;
  }
  if (!is_weak_contiguous(input) || !is_16_byte_aligned(input)) {
    return false;
  }
  // Wave 5D-2: Keep all 2-barrier collectives strictly inside [0..max_size_bytes_/2)
  // when FUSED_1BARRIER uses the upper half [max_size_bytes_/2 .. max_size_bytes_).
  const int64_t input_bytes = input.numel() * input.element_size();
  if (input_bytes % 16 != 0) {
    return false;
  }
  // Wave 5Y-1b: ALWAYS keep 2-barrier collectives strictly inside [0..max_size_bytes_/2)
  // because DECODE_AR_MHC_FUSED, ag_argmax_1barrier, and AR/AG/RS_1BARRIER use [4MB..8MB).
  const int64_t limit =
      (max_size_bytes_ >= 8 * 1024 * 1024)
          ? (max_size_bytes_ / 2)
          : max_size_bytes_;
  return input_bytes <= limit;
}

std::optional<torch::Tensor> MusaCustomAllReduce::allreduce(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output_workspace) {
  if (!should_use(input)) {
    return std::nullopt;
  }
  // MUSA runs kernels launched during stream capture. DPxCP prefill piecewise
  // capture skips custom all-reduce, while DS-V4 decode full-graph capture
  // registers and finalizes custom all-reduce buffers via
  // finalize_musa_custom_allreduce_graphs() (matching T08).
  {
    const char* custom_ar_in_graph_env =
        std::getenv("XLLM_MUSA_CUSTOM_AR_IN_GRAPH");
    const char* graph_two_shot_env =
        std::getenv("XLLM_DSV4_GRAPH_TP_BF16_TWO_SHOT");
    const bool allow_custom_ar_in_graph =
        (custom_ar_in_graph_env != nullptr &&
         std::string(custom_ar_in_graph_env) == "1") ||
        ((custom_ar_in_graph_env == nullptr ||
          std::string(custom_ar_in_graph_env) != "0") &&
         group_name_ == "tp_group" && graph_two_shot_env != nullptr &&
         std::string(graph_two_shot_env) == "1");
    if (!allow_custom_ar_in_graph) {
      musaStreamCaptureStatus capture_status = musaStreamCaptureStatusNone;
      const musaError_t capture_err = musaStreamIsCapturing(
          c10::musa::getCurrentMUSAStream(device_.index()), &capture_status);
      if (capture_err == musaSuccess &&
          capture_status == musaStreamCaptureStatusActive) {
        return std::nullopt;
      }
    }
  }
  torch::Tensor output = output_workspace.has_value()
                             ? *output_workspace
                             : torch::empty_like(input);
  if (!output.defined() || output.sizes() != input.sizes() ||
      output.scalar_type() != input.scalar_type() ||
      output.device() != device_ || !is_weak_contiguous(output) ||
      !is_16_byte_aligned(output) || output.is_alias_of(input)) {
    return std::nullopt;
  }
  const char* graph_two_shot = std::getenv("XLLM_DSV4_GRAPH_TP_BF16_TWO_SHOT");
  const bool enable_graph_two_shot = group_name_ == "tp_group" &&
                                     graph_two_shot != nullptr &&
                                     std::string(graph_two_shot) == "1";
  auto reduce = [&]() {
    op_all_reduce(
        custom_ar_handle_, input, output, buffer_ptrs_[rank_], max_size_bytes_);
  };
  if (!enable_graph_two_shot) {
    reduce();
    return output;
  }
  // Serialize selection + launch + restore, including small/eager TP calls,
  // so another host thread cannot observe the temporary capture algorithm.
  std::lock_guard<std::mutex> algorithm_lock(
      g_custom_allreduce_algorithm_mutex);
  bool capture_two_shot = false;
  if (input.dim() == 2 &&
      musa_graph_tp_bf16_two_shot_shape(group_name_,
                                        world_size_,
                                        input.scalar_type() == torch::kBFloat16,
                                        input.size(0),
                                        input.size(1))) {
    musaStreamCaptureStatus capture_status = musaStreamCaptureStatusNone;
    CHECK_EQ(
        musaStreamIsCapturing(c10::musa::getCurrentMUSAStream(device_.index()),
                              &capture_status),
        musaSuccess);
    capture_two_shot = capture_status == musaStreamCaptureStatusActive;
  }
  musa_with_tp_two_shot(
      capture_two_shot,
      [&](int64_t algorithm) {
        op_set_algorithm(custom_ar_handle_, algorithm);
      },
      reduce);
  if (capture_two_shot && input.size(0) == 112) {
    LOG_FIRST_N(INFO, 1)
        << "[DSV4_GRAPH_TP_TWO_SHOT_B16] rows=112 width=4096 bf16=1 "
           "capture_algorithm=2 restored_host_algorithm=1";
  }
  return output;
}

std::optional<torch::Tensor> MusaCustomAllReduce::allgather(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output_workspace) {
  if (!enabled_ || custom_ar_handle_ == 0 || !input.defined() ||
      input.device() != device_ || !input.is_contiguous() ||
      !is_16_byte_aligned(input)) {
    return std::nullopt;
  }
  const int64_t bytes = static_cast<int64_t>(input.nbytes());
  const int64_t ag_limit =
      (max_size_bytes_ >= 8 * 1024 * 1024) ? (max_size_bytes_ / 2) : max_size_bytes_;
  if (bytes <= 0 || bytes % 16 != 0 || bytes > ag_limit) {
    return std::nullopt;
  }
  auto out_shape = input.sizes().vec();
  out_shape.insert(out_shape.begin(), world_size_);
  torch::Tensor output = output_workspace.has_value()
                             ? *output_workspace
                             : torch::empty(out_shape, input.options());
  if (!output.defined() || output.sizes() != torch::IntArrayRef(out_shape) ||
      output.scalar_type() != input.scalar_type() ||
      output.device() != device_ || !output.is_contiguous() ||
      !is_16_byte_aligned(output) || output.is_alias_of(input)) {
    return std::nullopt;
  }
  op_all_gather(
      custom_ar_handle_, input, output, buffer_ptrs_[rank_], max_size_bytes_);
  return output;
}

std::optional<torch::Tensor> MusaCustomAllReduce::allgather_topk_u16(
    torch::Tensor& input) {
  if (!enabled_ || custom_ar_handle_ == 0 || world_size_ != 8 ||
      !input.defined() || input.device() != device_ ||
      input.scalar_type() != torch::kInt32 || !input.is_contiguous() ||
      !is_16_byte_aligned(input) || input.numel() <= 0 ||
      (input.numel() % 8) != 0) {
    return std::nullopt;
  }
  const int64_t u16_bytes = input.numel() * 2;
  if (max_size_bytes_ < 8 * 1024 * 1024 ||
      u16_bytes * 8 > (max_size_bytes_ / 8)) {
    return std::nullopt;
  }
  auto out_shape = input.sizes().vec();
  out_shape.insert(out_shape.begin(), world_size_);
  torch::Tensor output = torch::empty(out_shape, input.options());
  if (!is_16_byte_aligned(output)) {
    return std::nullopt;
  }
  if (!op_all_gather_topk_u16(
          custom_ar_handle_, input, output, buffer_ptrs_[rank_], max_size_bytes_)) {
    return std::nullopt;
  }
  return output;
}

std::optional<torch::Tensor> MusaCustomAllReduce::reduce_scatter(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output_workspace) {
  if (!enabled_ || custom_ar_handle_ == 0 || !input.defined() ||
      input.device() != device_ || !supported_dtype(input.scalar_type()) ||
      !input.is_contiguous() || !is_16_byte_aligned(input) ||
      input.dim() == 0 || input.size(0) % world_size_ != 0) {
    return std::nullopt;
  }
  const int64_t bytes = static_cast<int64_t>(input.nbytes());
  const int64_t slice_bytes = bytes / world_size_;
  static const bool w9f_push_coll_rs =
      util::get_bool_env("XLLM_DSV41_W9F_PUSH_COLL", false);
  const int64_t rs_limit =
      (max_size_bytes_ >= 8 * 1024 * 1024)
          ? (w9f_push_coll_rs ? max_size_bytes_ : (max_size_bytes_ / 2))
          : max_size_bytes_;
  if (slice_bytes <= 0 || slice_bytes % 16 != 0 || bytes > rs_limit) {
    return std::nullopt;
  }
  auto out_shape = input.sizes().vec();
  out_shape[0] /= world_size_;
  torch::Tensor output = output_workspace.has_value()
                             ? *output_workspace
                             : torch::empty(out_shape, input.options());
  if (!output.defined() || output.sizes() != torch::IntArrayRef(out_shape) ||
      output.scalar_type() != input.scalar_type() ||
      output.device() != device_ || !output.is_contiguous() ||
      !is_16_byte_aligned(output) || output.is_alias_of(input)) {
    return std::nullopt;
  }
  op_reduce_scatter(
      custom_ar_handle_, input, output, buffer_ptrs_[rank_], max_size_bytes_);
  return output;
}

std::optional<torch::Tensor> MusaCustomAllReduce::allreduce_in_slices(
    torch::Tensor& input) {
  // W8P_FIX_AR_SLICE_LIMIT: match should_use() upper-half reservation limit
  const int64_t slice_limit =
      (max_size_bytes_ >= 8 * 1024 * 1024) ? (max_size_bytes_ / 2) : max_size_bytes_;
  const int64_t bytes = static_cast<int64_t>(input.nbytes());
  if (!enabled_ || !input.defined() || input.device() != device_ ||
      !supported_dtype(input.scalar_type()) || !input.is_contiguous() ||
      !is_16_byte_aligned(input) || bytes <= slice_limit ||
      bytes % 16 != 0) {
    return std::nullopt;
  }
  const int64_t align_elems = 16 / static_cast<int64_t>(input.element_size());
  const int64_t num_slices = (bytes + slice_limit - 1) / slice_limit;
  const int64_t slice_elems =
      ((input.numel() + num_slices - 1) / num_slices + align_elems - 1) /
      align_elems * align_elems;
  torch::Tensor flat_input = input.view({-1});
  torch::Tensor output = torch::empty_like(input);
  torch::Tensor flat_output = output.view({-1});
  for (int64_t offset = 0; offset < flat_input.numel();
       offset += slice_elems) {
    const int64_t count = std::min(slice_elems, flat_input.numel() - offset);
    torch::Tensor in_slice = flat_input.narrow(/*dim=*/0, offset, count);
    const std::optional<torch::Tensor> reduced =
        allreduce(in_slice, flat_output.narrow(/*dim=*/0, offset, count));
    if (!reduced.has_value()) {
      CHECK_EQ(offset, 0) << "TP custom all-reduce failed after a slice";
      return std::nullopt;
    }
  }
  return output;
}

std::optional<torch::Tensor> MusaCustomAllReduce::allreduce_tp(
    torch::Tensor& input) {
  if (!enable_tp_allreduce_ || group_name_ != "tp_group" || world_size_ <= 1) {
    return std::nullopt;
  }
  CHECK(enabled_) << "Explicit MUSA TP custom all-reduce was not initialized";
  std::optional<torch::Tensor> output = allreduce(input);
  if (!output.has_value()) {
    output = allreduce_in_slices(input);
    if (output.has_value()) {
      LOG_FIRST_N(INFO, 1) << "[MUSA_TP_REDUCE] backend=custom_slices, group="
                           << group_name_ << ", rank=" << rank_
                           << ", world_size=" << world_size_
                           << ", dtype=" << input.scalar_type()
                           << ", shape=" << input.sizes()
                           << ", bytes=" << input.nbytes();
      return output;
    }
  }
  if (output.has_value()) {
    LOG_FIRST_N(INFO, 1) << "[MUSA_TP_REDUCE] backend=custom, group="
                         << group_name_ << ", rank=" << rank_
                         << ", world_size=" << world_size_
                         << ", dtype=" << input.scalar_type()
                         << ", shape=" << input.sizes()
                         << ", bytes=" << input.nbytes()
                         << ", out_of_place=true";
  } else {
    LOG_FIRST_N(INFO, 1)
        << "[MUSA_TP_REDUCE] backend=mccl, reason=unsupported_tensor, group="
        << group_name_ << ", rank=" << rank_ << ", world_size=" << world_size_
        << ", dtype=" << input.scalar_type() << ", shape=" << input.sizes()
        << ", bytes=" << input.nbytes();
  }
  return output;
}


std::optional<std::pair<torch::Tensor, torch::Tensor>>
MusaCustomAllReduce::allreduce_mhc_post_norm(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (!enabled_ || custom_ar_handle_ == 0 || !fully_connected_ ||
      max_size_bytes_ < 8 * 1024 * 1024 ||
      (world_size_ != 2 && world_size_ != 4 && world_size_ != 8)) {
    return std::nullopt;
  }
  if (!input.defined() || input.device() != device_ ||
      input.scalar_type() != torch::kBFloat16 || input.dim() != 2 ||
      !is_weak_contiguous(input) || !is_16_byte_aligned(input)) {
    return std::nullopt;
  }
  const int64_t M = input.size(0);
  const int64_t hidden = input.size(1);
  const int64_t input_bytes = M * hidden * 2;
  // W6S5_SLOT_LIMIT_1: scales up to 2MB when max_size_bytes_=16MB (keeps 1MB at 8MB)
  const int64_t slot_limit = std::min(int64_t{2097152}, max_size_bytes_ / 8);
  if (M <= 0 || hidden % 8 != 0 || input_bytes > slot_limit) {
    return std::nullopt;
  }
  torch::Tensor empty_bf16 = input.narrow(0, 0, 0);
  torch::Tensor empty_f32 = h_post.narrow(0, 0, 0);
  torch::Tensor add_t = (opt_addend.has_value() && opt_addend->defined())
      ? opt_addend->contiguous()
      : empty_bf16;
  torch::Tensor res_t = residual.contiguous();
  torch::Tensor hp_t = h_post.contiguous();
  torch::Tensor hc_t = h_comb.contiguous();
  const bool do_norm = norm_w.has_value() && norm_w->defined() &&
                       h_pre.has_value() && h_pre->defined();
  torch::Tensor hpre_t = do_norm ? h_pre->contiguous() : empty_f32;
  torch::Tensor nw_t = do_norm ? norm_w->contiguous() : empty_bf16;
  torch::Tensor res1_out = torch::empty_like(res_t);
  torch::Tensor norm_out = do_norm ? torch::empty({M, hidden}, res_t.options()) : empty_bf16;
  op_all_reduce_mhc_post_norm(
      custom_ar_handle_, input, add_t, res_t, hp_t, hc_t, hpre_t, nw_t,
      eps, res1_out, norm_out, buffer_ptrs_[rank_], max_size_bytes_);
  return std::make_pair(std::move(res1_out), do_norm ? std::move(norm_out) : torch::Tensor{});
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
MusaCustomAllReduce::reduce_scatter_add_mhc_post_norm(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_local_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (!enabled_ || custom_ar_handle_ == 0 || !fully_connected_ ||
      max_size_bytes_ < 8 * 1024 * 1024 ||
      (world_size_ != 2 && world_size_ != 4 && world_size_ != 8)) {
    return std::nullopt;
  }
  if (!input.defined() || input.device() != device_ ||
      input.scalar_type() != torch::kBFloat16 || input.dim() != 2 ||
      !is_weak_contiguous(input) || !is_16_byte_aligned(input)) {
    return std::nullopt;
  }
  const int64_t total_M = input.size(0);
  const int64_t hidden = input.size(1);
  if (total_M <= 0 || total_M % world_size_ != 0 || hidden % 8 != 0) {
    return std::nullopt;
  }
  const int64_t local_M = total_M / world_size_;
  if (residual.size(0) != local_M || residual.size(2) != hidden) {
    return std::nullopt;
  }
  const int64_t input_bytes = total_M * hidden * 2;
  // W6S5_SLOT_LIMIT_2
  const int64_t slot_limit = std::min(int64_t{2097152}, max_size_bytes_ / 8);
  if (input_bytes > slot_limit) {
    return std::nullopt;
  }
  torch::Tensor empty_bf16 = input.narrow(0, 0, 0);
  torch::Tensor empty_f32 = h_post.narrow(0, 0, 0);
  torch::Tensor add_t = (opt_local_addend.has_value() && opt_local_addend->defined())
      ? opt_local_addend->contiguous()
      : empty_bf16;
  torch::Tensor res_t = residual.contiguous();
  torch::Tensor hp_t = h_post.contiguous();
  torch::Tensor hc_t = h_comb.contiguous();
  const bool do_norm = norm_w.has_value() && norm_w->defined() &&
                       h_pre.has_value() && h_pre->defined();
  torch::Tensor hpre_t = do_norm ? h_pre->contiguous() : empty_f32;
  torch::Tensor nw_t = do_norm ? norm_w->contiguous() : empty_bf16;
  torch::Tensor res1_out = torch::empty_like(res_t);
  torch::Tensor norm_out = do_norm ? torch::empty({local_M, hidden}, res_t.options()) : empty_bf16;
  op_reduce_scatter_add_mhc_post_norm(
      custom_ar_handle_, input, add_t, res_t, hp_t, hc_t, hpre_t, nw_t,
      eps, res1_out, norm_out, buffer_ptrs_[rank_], max_size_bytes_);
  return std::make_pair(std::move(res1_out), do_norm ? std::move(norm_out) : torch::Tensor{});
}

std::optional<torch::Tensor> MusaCustomAllReduce::pair_allreduce_add(
    const torch::Tensor& input,
    const torch::Tensor& residual,
    const std::optional<torch::Tensor>& opt_bias) {
  if (!enabled_ || custom_ar_handle_ == 0 || !fully_connected_ ||
      max_size_bytes_ < 8 * 1024 * 1024 || (world_size_ & 1) != 0) {
    return std::nullopt;
  }
  if (!input.defined() || !residual.defined() || input.device() != device_ ||
      residual.device() != device_ || input.scalar_type() != torch::kBFloat16 ||
      residual.scalar_type() != torch::kBFloat16 || input.dim() != 2 ||
      input.sizes() != residual.sizes() || (input.size(1) % 8) != 0) {
    return std::nullopt;
  }
  const int64_t nbytes = input.numel() * static_cast<int64_t>(input.element_size());
  if (nbytes <= 0 || nbytes > (max_size_bytes_ / 2) - 4096) {
    return std::nullopt;
  }
  torch::Tensor in_c = input.contiguous();
  torch::Tensor res_c = residual.contiguous();
  torch::Tensor bias_c =
      (opt_bias.has_value() && opt_bias->defined())
          ? opt_bias->contiguous()
          : torch::empty({0}, input.options());
  torch::Tensor out = torch::empty_like(in_c);
  op_pair_all_reduce_add(custom_ar_handle_, in_c, res_c, bias_c, out,
                         buffer_ptrs_[rank_], max_size_bytes_);
  return out;
}

bool MusaCustomAllReduce::allgather_argmax(
    torch::Tensor& packed_in,
    torch::Tensor& prev_out,
    torch::Tensor& tokens_out,
    int64_t step_col) {
  if (!enabled_ || custom_ar_handle_ == 0 || !fully_connected_ ||
      max_size_bytes_ < 8 * 1024 * 1024 ||
      (world_size_ != 2 && world_size_ != 4 && world_size_ != 8)) {
    return false;
  }
  if (!packed_in.defined() || packed_in.device() != device_ ||
      packed_in.dim() != 2 || packed_in.size(0) <= 0 || packed_in.size(0) > 1024 ||
      packed_in.size(1) != 4 || !is_weak_contiguous(packed_in) ||
      !is_16_byte_aligned(packed_in)) {
    return false;
  }
  op_all_gather_argmax(custom_ar_handle_, packed_in, prev_out, tokens_out,
                       step_col, buffer_ptrs_[rank_], max_size_bytes_);
  return true;
}

bool MusaCustomAllReduce::persistent_dspark_markov_ksteps(
    const torch::Tensor& local_logits,
    torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    torch::Tensor& tokens_out,
    int64_t vocab_offset,
    int64_t start_step,
    int64_t num_steps,
    int64_t start_dst_col,
    int64_t col_mode,
    bool fp32_logits) {
  if (!enabled_ || custom_ar_handle_ == 0 || !fully_connected_ ||
      max_size_bytes_ < 8 * 1024 * 1024 ||
      (world_size_ != 2 && world_size_ != 4 && world_size_ != 8)) {
    return false;
  }
  if (!local_logits.defined() || local_logits.device() != device_ ||
      local_logits.dim() != 3 || local_logits.size(0) <= 0 ||
      local_logits.size(0) > 16 || local_logits.stride(2) != 1 ||
      (local_logits.scalar_type() != torch::kBFloat16 &&
       local_logits.scalar_type() != torch::kFloat32) ||
      !prev_ids.defined() || !prev_ids.is_contiguous() ||
      prev_ids.scalar_type() != torch::kInt64 ||
      !markov_embed.defined() || !markov_embed.is_contiguous() ||
      markov_embed.scalar_type() != torch::kBFloat16 ||
      !markov_head_shard.defined() || !markov_head_shard.is_contiguous() ||
      markov_head_shard.scalar_type() != torch::kBFloat16 ||
      markov_head_shard.size(1) != 256 ||
      !tokens_out.defined() || !tokens_out.is_contiguous() ||
      tokens_out.scalar_type() != torch::kInt64 || num_steps <= 0) {
    return false;
  }
  op_persistent_dspark_markov_ksteps(
      custom_ar_handle_, local_logits, prev_ids, markov_embed,
      markov_head_shard, tokens_out, vocab_offset, start_step, num_steps,
      start_dst_col, col_mode, fp32_logits, buffer_ptrs_[rank_],
      max_size_bytes_);
  return true;
}


std::optional<std::pair<torch::Tensor, torch::Tensor>>
MusaCustomAllReduce::w4a8_combine_ar_mhc(
    const torch::Tensor& expert_output,
    const torch::Tensor& expert_ids,
    const torch::Tensor& route_rows,
    const torch::Tensor& route_weights,
    int64_t first_expert,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (!enabled_ || custom_ar_handle_ == 0 || !fully_connected_ ||
      max_size_bytes_ < 8 * 1024 * 1024 ||
      (world_size_ != 2 && world_size_ != 4 && world_size_ != 8)) {
    return std::nullopt;
  }
  const int64_t M = expert_ids.size(0);
  const int64_t hidden = expert_output.size(2);
  const int64_t slot_limit = std::min(int64_t{2097152}, max_size_bytes_ / 8);
  if (M <= 0 || hidden % 8 != 0 || M * hidden * 2 > slot_limit ||
      expert_output.scalar_type() != torch::kBFloat16 ||
      expert_ids.size(1) > 16) {
    return std::nullopt;
  }
  torch::Tensor eo = expert_output.contiguous();
  torch::Tensor ei = expert_ids.contiguous();
  torch::Tensor rr = route_rows.contiguous();
  torch::Tensor rw = route_weights.contiguous();
  torch::Tensor empty_bf16 = eo.view({-1}).narrow(0, 0, 0);
  torch::Tensor empty_f32 = h_post.narrow(0, 0, 0);
  torch::Tensor add_t = (opt_addend.has_value() && opt_addend->defined())
      ? opt_addend->contiguous() : empty_bf16;
  torch::Tensor res_t = residual.contiguous();
  torch::Tensor hp_t = h_post.contiguous();
  torch::Tensor hc_t = h_comb.contiguous();
  const bool do_norm = norm_w.has_value() && norm_w->defined() &&
                       h_pre.has_value() && h_pre->defined();
  torch::Tensor hpre_t = do_norm ? h_pre->contiguous() : empty_f32;
  torch::Tensor nw_t = do_norm ? norm_w->contiguous() : empty_bf16;
  torch::Tensor res1_out = torch::empty_like(res_t);
  torch::Tensor norm_out = do_norm ? torch::empty({M, hidden}, res_t.options()) : empty_bf16;
  op_w4a8_combine_ar_mhc(
      custom_ar_handle_, eo, ei, rr, rw, first_expert, add_t, res_t, hp_t, hc_t,
      hpre_t, nw_t, eps, res1_out, norm_out, buffer_ptrs_[rank_], max_size_bytes_);
  return std::make_pair(std::move(res1_out), do_norm ? std::move(norm_out) : torch::Tensor{});
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
MusaCustomAllReduce::w4a8_combine_rs_mhc(
    const torch::Tensor& expert_output,
    const torch::Tensor& expert_ids,
    const torch::Tensor& route_rows,
    const torch::Tensor& route_weights,
    int64_t first_expert,
    const std::optional<torch::Tensor>& opt_local_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (!enabled_ || custom_ar_handle_ == 0 || !fully_connected_ ||
      max_size_bytes_ < 8 * 1024 * 1024 ||
      (world_size_ != 2 && world_size_ != 4 && world_size_ != 8)) {
    return std::nullopt;
  }
  const int64_t total_M = expert_ids.size(0);
  const int64_t hidden = expert_output.size(2);
  const int64_t slot_limit = std::min(int64_t{1048576}, max_size_bytes_ / 8);
  if (total_M <= 0 || total_M % world_size_ != 0 || hidden % 8 != 0 ||
      total_M * hidden * 2 > slot_limit ||
      expert_output.scalar_type() != torch::kBFloat16 ||
      expert_ids.size(1) > 16) {
    return std::nullopt;
  }
  const int64_t local_M = total_M / world_size_;
  if (residual.size(0) != local_M || residual.size(2) != hidden) return std::nullopt;
  torch::Tensor eo = expert_output.contiguous();
  torch::Tensor ei = expert_ids.contiguous();
  torch::Tensor rr = route_rows.contiguous();
  torch::Tensor rw = route_weights.contiguous();
  torch::Tensor empty_bf16 = eo.view({-1}).narrow(0, 0, 0);
  torch::Tensor empty_f32 = h_post.narrow(0, 0, 0);
  torch::Tensor add_t = (opt_local_addend.has_value() && opt_local_addend->defined())
      ? opt_local_addend->contiguous() : empty_bf16;
  torch::Tensor res_t = residual.contiguous();
  torch::Tensor hp_t = h_post.contiguous();
  torch::Tensor hc_t = h_comb.contiguous();
  const bool do_norm = norm_w.has_value() && norm_w->defined() &&
                       h_pre.has_value() && h_pre->defined();
  torch::Tensor hpre_t = do_norm ? h_pre->contiguous() : empty_f32;
  torch::Tensor nw_t = do_norm ? norm_w->contiguous() : empty_bf16;
  torch::Tensor res1_out = torch::empty_like(res_t);
  torch::Tensor norm_out = do_norm ? torch::empty({local_M, hidden}, res_t.options()) : empty_bf16;
  op_w4a8_combine_rs_mhc(
      custom_ar_handle_, eo, ei, rr, rw, first_expert, add_t, res_t, hp_t, hc_t,
      hpre_t, nw_t, eps, res1_out, norm_out, buffer_ptrs_[rank_], max_size_bytes_);
  return std::make_pair(std::move(res1_out), do_norm ? std::move(norm_out) : torch::Tensor{});
}

std::vector<uint8_t> MusaCustomAllReduce::serialize_graph_metadata(
    const std::vector<int64_t>& handles,
    const std::vector<int64_t>& offsets) const {
  const uint64_t handle_count = handles.size();
  const uint64_t offset_count = offsets.size();
  const uint64_t header_bytes = 2 * sizeof(uint64_t);
  CHECK_LE(handle_count, std::numeric_limits<uint64_t>::max() - offset_count);
  const uint64_t payload_count = handle_count + offset_count;
  CHECK_LE(
      payload_count,
      (std::numeric_limits<size_t>::max() - header_bytes) / sizeof(int64_t));
  std::vector<uint8_t> bytes(
      static_cast<size_t>(header_bytes + payload_count * sizeof(int64_t)));
  std::memcpy(bytes.data(), &handle_count, sizeof(handle_count));
  std::memcpy(
      bytes.data() + sizeof(handle_count), &offset_count, sizeof(offset_count));
  size_t cursor = static_cast<size_t>(header_bytes);
  if (!handles.empty()) {
    std::memcpy(bytes.data() + cursor,
                handles.data(),
                handles.size() * sizeof(int64_t));
    cursor += handles.size() * sizeof(int64_t);
  }
  if (!offsets.empty()) {
    std::memcpy(bytes.data() + cursor,
                offsets.data(),
                offsets.size() * sizeof(int64_t));
  }
  return bytes;
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>>
MusaCustomAllReduce::deserialize_graph_metadata(
    const std::vector<uint8_t>& bytes) const {
  CHECK_GE(bytes.size(), 2 * sizeof(uint64_t));
  uint64_t handle_count = 0;
  uint64_t offset_count = 0;
  std::memcpy(&handle_count, bytes.data(), sizeof(handle_count));
  std::memcpy(
      &offset_count, bytes.data() + sizeof(handle_count), sizeof(offset_count));
  CHECK_LE(handle_count, std::numeric_limits<uint64_t>::max() - offset_count);
  const uint64_t payload_count = handle_count + offset_count;
  const uint64_t expected_size =
      2 * sizeof(uint64_t) + payload_count * sizeof(int64_t);
  CHECK_EQ(bytes.size(), expected_size);
  CHECK_LE(handle_count,
           static_cast<uint64_t>(std::numeric_limits<size_t>::max()));
  CHECK_LE(offset_count,
           static_cast<uint64_t>(std::numeric_limits<size_t>::max()));

  std::vector<int64_t> handles(static_cast<size_t>(handle_count));
  std::vector<int64_t> offsets(static_cast<size_t>(offset_count));
  size_t cursor = 2 * sizeof(uint64_t);
  if (!handles.empty()) {
    std::memcpy(handles.data(),
                bytes.data() + cursor,
                handles.size() * sizeof(int64_t));
    cursor += handles.size() * sizeof(int64_t);
  }
  if (!offsets.empty()) {
    std::memcpy(offsets.data(),
                bytes.data() + cursor,
                offsets.size() * sizeof(int64_t));
  }
  return std::make_tuple(std::move(handles), std::move(offsets));
}

void MusaCustomAllReduce::finalize_graph_buffers() {
  if (!enabled_ || custom_ar_handle_ == 0 || store_ == nullptr) {
    return;
  }

  const c10::DeviceGuard device_guard(device_);
  auto [local_handles, local_offsets] =
      op_get_graph_buffer_ipc_meta(custom_ar_handle_);
  if (local_handles.empty() && local_offsets.empty()) {
    return;
  }
  const std::string key_prefix = "xllm_custom_ar/" + group_name_ + "/graph/" +
                                 std::to_string(graph_capture_generation_) +
                                 "/";
  const std::string local_key = key_prefix + std::to_string(rank_);
  store_->set(local_key,
              serialize_graph_metadata(local_handles, local_offsets));

  std::vector<std::string> keys;
  keys.reserve(world_size_);
  for (int32_t i = 0; i < world_size_; ++i) {
    keys.push_back(key_prefix + std::to_string(i));
  }
  store_->wait(keys);

  std::vector<std::vector<int64_t>> all_handles(world_size_);
  std::vector<std::vector<int64_t>> all_offsets(world_size_);
  for (int32_t i = 0; i < world_size_; ++i) {
    auto [handles, offsets] = deserialize_graph_metadata(store_->get(keys[i]));
    all_handles[i] = std::move(handles);
    all_offsets[i] = std::move(offsets);
  }

  const size_t expected_handle_count = all_handles[rank_].size();
  const size_t expected_offset_count = all_offsets[rank_].size();
  for (int32_t i = 0; i < world_size_; ++i) {
    CHECK_EQ(all_handles[i].size(), expected_handle_count)
        << "Graph custom-allreduce handle count mismatch for rank " << i;
    CHECK_EQ(all_offsets[i].size(), expected_offset_count)
        << "Graph custom-allreduce offset count mismatch for rank " << i;
  }
  CHECK_EQ(expected_offset_count == 0, expected_handle_count == 0)
      << "Graph custom-allreduce metadata has an invalid handle payload";
  if (expected_offset_count != 0) {
    CHECK_EQ(expected_handle_count % expected_offset_count, 0)
        << "Graph custom-allreduce IPC handle payload is not divisible by the "
           "number of captured buffers";
    op_register_graph_buffers(custom_ar_handle_, all_handles, all_offsets);
    LOG(INFO) << "Registered " << expected_offset_count
              << " custom-allreduce graph buffers for group " << group_name_
              << ", generation=" << graph_capture_generation_;
  }
  ++graph_capture_generation_;
}

std::vector<c10::DeviceIndex> musa_custom_allreduce_devices() {
  std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
  std::vector<c10::DeviceIndex> devices;
  devices.reserve(g_custom_allreduce_instances.size());
  for (MusaCustomAllReduce* instance : g_custom_allreduce_instances) {
    devices.emplace_back(instance->device_index());
  }
  return devices;
}

MusaTpCaptureReadLock::MusaTpCaptureReadLock(
    std::optional<c10::DeviceIndex> extra_device) {
  std::vector<c10::DeviceIndex> devices = musa_custom_allreduce_devices();
  if (extra_device.has_value()) {
    devices.emplace_back(*extra_device);
  }
  std::sort(devices.begin(), devices.end());
  devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
  locks_.reserve(devices.size());
  for (const c10::DeviceIndex device : devices) {
    locks_.emplace_back(
        cuda::DeviceCaptureLock::get_instance().get_read_lock(device));
  }
}

void finalize_musa_custom_allreduce_graphs() {
  std::vector<MusaCustomAllReduce*> instances;
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    instances.assign(g_custom_allreduce_instances.begin(),
                     g_custom_allreduce_instances.end());
  }
  std::sort(
      instances.begin(), instances.end(), [](const auto* lhs, const auto* rhs) {
        return lhs->group_name_ < rhs->group_name_;
      });
  for (auto* instance : instances) {
    instance->finalize_graph_buffers();
  }
}

}  // namespace xllm
