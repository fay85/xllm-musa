/* Copyright 2026 The xLLM Authors.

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

#include "framework/kv_cache/musa/gdn_ckpt_estimation.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>

#include "core/platform/platform.h"
#include "framework/model/model_args.h"

namespace xllm::musa {

bool is_gdn_int8_checkpoint_enabled(bool enable_prefix_cache,
                                    InstanceRole instance_role,
                                    bool is_draft_engine,
                                    bool has_linear_attention,
                                    bool has_kpool_tail) {
  if (!Platform::is_musa() || !enable_prefix_cache ||
      instance_role == InstanceRole::DECODE || is_draft_engine ||
      !has_linear_attention || has_kpool_tail) {
    return false;
  }
  return true;
}

int64_t resolve_gdn_int8_ckpt_slots(bool enable_prefix_cache,
                                    InstanceRole instance_role,
                                    bool is_draft_engine,
                                    bool has_linear_attention,
                                    bool has_kpool_tail,
                                    int64_t max_linear_state_cache_slots) {
  if (!is_gdn_int8_checkpoint_enabled(enable_prefix_cache,
                                      instance_role,
                                      is_draft_engine,
                                      has_linear_attention,
                                      has_kpool_tail)) {
    return 0;
  }
  if (max_linear_state_cache_slots > 0) {
    return max_linear_state_cache_slots;
  }
  return 64;
}

int64_t resolve_gdn_active_slots(int64_t max_seqs_per_batch) {
  return std::max<int64_t>(2 * max_seqs_per_batch + 4, 36);
}

bool try_init_gdn_int8_checkpoint_counts(const ModelArgs& model_args,
                                         const KVCacheEstimateOptions& options,
                                         int64_t total_state_bytes,
                                         int64_t full_cache_block_size_in_bytes,
                                         KVCacheCapacity* kv_cache_cap) {
  if (!is_gdn_int8_checkpoint_enabled(
          options.enable_prefix_cache,
          options.instance_role,
          options.is_draft_engine,
          kv_cache_cap->num_linear_attention_layers() > 0,
          kv_cache_cap->kpool_tail_slot_size() > 0)) {
    return false;
  }
  const int64_t active_slots =
      resolve_gdn_active_slots(options.max_seqs_per_batch);
  int64_t ckpt_slots =
      resolve_gdn_int8_ckpt_slots(options.enable_prefix_cache,
                                  options.instance_role,
                                  options.is_draft_engine,
                                  true,
                                  false,
                                  options.max_linear_state_cache_slots);
  const int64_t head_k_dim = model_args.linear_key_head_dim();
  const int64_t head_v_dim = model_args.linear_value_head_dim();
  const int64_t conv_bytes =
      static_cast<int64_t>(torch::elementSize(options.dtype)) *
      (head_k_dim * options.n_local_linear_k_heads * 2 +
       head_v_dim * options.n_local_linear_v_heads) *
      kv_cache_cap->linear_conv_state_len();
  const int64_t per_layer_ckpt_bytes =
      options.n_local_linear_v_heads * head_v_dim * head_k_dim +
      static_cast<int64_t>(sizeof(uint16_t)) * options.n_local_linear_v_heads *
          head_k_dim +
      conv_bytes;
  const int64_t ckpt_slot_total_bytes =
      kv_cache_cap->num_linear_attention_layers() * per_layer_ckpt_bytes;
  const int64_t active_total_bytes = active_slots * total_state_bytes;
  if (ckpt_slot_total_bytes > 0 &&
      active_total_bytes + ckpt_slots * ckpt_slot_total_bytes >=
          kv_cache_cap->cache_size_in_bytes()) {
    const int64_t remain = std::max<int64_t>(
        0,
        kv_cache_cap->cache_size_in_bytes() - active_total_bytes -
            full_cache_block_size_in_bytes);
    ckpt_slots = std::max<int64_t>(0, remain / ckpt_slot_total_bytes);
  }
  kv_cache_cap->num_linear_state_blocks(active_slots);
  kv_cache_cap->linear_cache_size_in_bytes(active_total_bytes +
                                           ckpt_slots * ckpt_slot_total_bytes);
  LOG(INFO) << "MUSA GDN Int8 checkpoint capacity: state_slots=" << active_slots
            << ", linear_ckpt_slots: " << ckpt_slots
            << ", reserved_state_bytes="
            << (active_total_bytes + ckpt_slots * ckpt_slot_total_bytes)
            << ", kv_cache_dtype: " << options.kv_cache_dtype;
  return true;
}

uint32_t resolve_gdn_int8_ckpt_slots_for_pool(
    bool enable_prefix_cache,
    InstanceRole instance_role,
    bool is_draft_engine,
    int64_t max_linear_slots,
    uint32_t linear_blocks,
    const std::string& kv_cache_dtype) {
  const int64_t gdn_ckpt_slots =
      resolve_gdn_int8_ckpt_slots(enable_prefix_cache,
                                  instance_role,
                                  is_draft_engine,
                                  /*has_linear_attention=*/true,
                                  /*has_kpool_tail=*/false,
                                  max_linear_slots);
  LOG(INFO) << "kv cache capacity (linear): linear_blocks=" << linear_blocks
            << ", linear_ckpt_slots: " << gdn_ckpt_slots
            << ", kv_cache_dtype: " << kv_cache_dtype;
  return static_cast<uint32_t>(gdn_ckpt_slots);
}

}  // namespace xllm::musa
