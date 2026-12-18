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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "core/framework/kv_cache/kv_cache.h"
#include "core/framework/kv_cache/kv_cache_shape.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/runtime/options.h"

namespace xllm::gdn_singlepass {

struct InteriorTarget {
  int32_t live_slot_id = -1;
  int32_t ckpt_logical_id = -1;
  int32_t offset_tokens = 0;
};

class ScopedCheckpointPlan final {
 public:
  explicit ScopedCheckpointPlan(std::vector<InteriorTarget> targets);
  ~ScopedCheckpointPlan();

  ScopedCheckpointPlan(const ScopedCheckpointPlan&) = delete;
  ScopedCheckpointPlan& operator=(const ScopedCheckpointPlan&) = delete;

  const std::vector<InteriorTarget>& targets() const;
  bool was_written_locally(int32_t ckpt_logical_id) const;
  bool try_get_cp2_ownership(int32_t ckpt_logical_id,
                             int32_t* w0,
                             int32_t* w1) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class ScopedMusaPyExecuteGuard final {
 public:
  ScopedMusaPyExecuteGuard(const ModelInputParams& params,
                           const std::vector<KVCache>& kv_caches,
                           ProcessGroup* cp_group,
                           const torch::Device& device);
  ~ScopedMusaPyExecuteGuard();

  ScopedMusaPyExecuteGuard(const ScopedMusaPyExecuteGuard&) = delete;
  ScopedMusaPyExecuteGuard& operator=(const ScopedMusaPyExecuteGuard&) = delete;

  void finalize();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

void parse_checkpoints(const ModelInputParams& params,
                       std::vector<InteriorTarget>* interior,
                       std::vector<std::pair<int32_t, int32_t>>* end_of_step);

void drain_python_pcp_deferred_sync();

void drain_pending_gdn_checkpoint_works();

void finalize_checkpoints(
    const std::vector<KVCache>& kv_caches,
    ProcessGroup* cp_group,
    const torch::Device& device,
    const ScopedCheckpointPlan* interior_plan,
    const std::vector<std::pair<int32_t, int32_t>>& end_of_step,
    bool defer_sync);

void maybe_unregister_gdn_checkpoint_pool(
    const std::vector<KVCache>& kv_caches);

void maybe_init_gdn_checkpoint_pool(std::vector<KVCache>& kv_caches,
                                    const runtime::Options& options,
                                    bool is_spec_draft,
                                    bool enable_linear_attention,
                                    const KVCacheShape& kv_cache_shape,
                                    bool is_cpu_device);

bool maybe_prepare_musa_gdn_checkpoint_cache(std::vector<KVCache>& kv_caches,
                                             ModelInputParams& params,
                                             bool reads_distinct_state);

bool filter_musa_private_swaps(
    const std::vector<BlockTransferInfo>& input_swaps,
    std::vector<BlockTransferInfo>* regular_swaps,
    bool* has_private_transfers);

}  // namespace xllm::gdn_singlepass
