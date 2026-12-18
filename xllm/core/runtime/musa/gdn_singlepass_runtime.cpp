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

#include "core/runtime/musa/gdn_singlepass_runtime.h"

#include <pybind11/pybind11.h>
#include <torch/python.h>

#include <functional>
#include <mutex>
#include <optional>
#include <string>

#include "core/framework/block/musa/gdn_prefix_transfer.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/kv_cache/linear_state_restore.h"
#include "core/platform/platform.h"
#include "framework/kv_cache/musa/gdn_ckpt_estimation.h"
#if defined(USE_MUSA)
#include "core/kernels/musa/gdn_int8_checkpoint.h"
#include "core/kernels/musa/musa_ops_api.h"
#endif

namespace py = pybind11;

namespace xllm::gdn_singlepass {
namespace {

struct PendingGdnCheckpointWork {
  c10::intrusive_ptr<c10d::Work> work;
  torch::Tensor packet;
  std::function<void()> post_wait;
};

std::mutex& pending_gdn_ckpt_mutex() {
  static std::mutex mu;
  return mu;
}

std::vector<PendingGdnCheckpointWork>& pending_gdn_ckpt_works() {
  static std::vector<PendingGdnCheckpointWork> works;
  return works;
}

py::module_ import_python_pcp_module() {
  return py::module_::import(
      "xllm.python_v2.platforms.musa.ops.distributed.pcp_context");
}

#if defined(USE_MUSA)
void broadcast_gdn_checkpoint_packet(const std::vector<KVCache>& kv_caches,
                                     ProcessGroup* cp_group,
                                     py::module_* py_pcp_mod,
                                     int32_t owner_rank,
                                     int32_t my_rank,
                                     int32_t ckpt_id,
                                     bool defer_sync) {
  torch::Tensor packet =
      (my_rank == owner_rank)
          ? xllm::kernel::musa::pack_gdn_int8_checkpoint_slot(kv_caches,
                                                              ckpt_id)
          : xllm::kernel::musa::allocate_gdn_int8_checkpoint_packet(kv_caches);
  if (py_pcp_mod != nullptr) {
    py::object post_wait = py::none();
    if (my_rank != owner_rank) {
      const std::vector<KVCache>* kv_caches_ptr = &kv_caches;
      post_wait = py::cpp_function([kv_caches_ptr, ckpt_id, packet]() {
        xllm::kernel::musa::unpack_gdn_int8_checkpoint_slot(
            *kv_caches_ptr, ckpt_id, packet);
      });
    }
    py_pcp_mod->attr("cp_broadcast_and_defer")(
        packet,
        owner_rank,
        py::arg("defer_sync") = defer_sync,
        py::arg("post_wait") = post_wait);
    return;
  }
  py::gil_scoped_release release_gil;
  if (defer_sync) {
    auto work = cp_group->broadcast_async(packet, owner_rank);
    std::function<void()> post_wait;
    if (my_rank != owner_rank) {
      const std::vector<KVCache>* kv_caches_ptr = &kv_caches;
      post_wait = [kv_caches_ptr, ckpt_id, packet]() {
        xllm::kernel::musa::unpack_gdn_int8_checkpoint_slot(
            *kv_caches_ptr, ckpt_id, packet);
      };
    }
    std::lock_guard<std::mutex> lock(pending_gdn_ckpt_mutex());
    pending_gdn_ckpt_works().push_back(
        {std::move(work), packet, std::move(post_wait)});
  } else {
    cp_group->broadcast(packet, owner_rank);
    if (my_rank != owner_rank) {
      xllm::kernel::musa::unpack_gdn_int8_checkpoint_slot(
          kv_caches, ckpt_id, packet);
    }
  }
}
#endif

}  // namespace

struct ScopedCheckpointPlan::Impl {
#if defined(USE_MUSA)
  explicit Impl(std::vector<InteriorTarget> raw_targets) {
    targets.swap(raw_targets);
    std::vector<xllm::kernel::musa::GdnSinglepassInteriorTarget> musa_targets;
    musa_targets.reserve(targets.size());
    for (const auto& t : targets) {
      musa_targets.push_back(xllm::kernel::musa::GdnSinglepassInteriorTarget{
          t.live_slot_id, t.ckpt_logical_id, t.offset_tokens});
    }
    plan =
        std::make_unique<xllm::kernel::musa::ScopedGdnSinglepassCheckpointPlan>(
            std::move(musa_targets));
  }
  std::vector<InteriorTarget> targets;
  std::unique_ptr<xllm::kernel::musa::ScopedGdnSinglepassCheckpointPlan> plan;
#else
  explicit Impl(std::vector<InteriorTarget> raw_targets)
      : targets(std::move(raw_targets)) {}
  std::vector<InteriorTarget> targets;
#endif
};

ScopedCheckpointPlan::ScopedCheckpointPlan(std::vector<InteriorTarget> targets)
    : impl_(std::make_unique<Impl>(std::move(targets))) {}

ScopedCheckpointPlan::~ScopedCheckpointPlan() = default;

const std::vector<InteriorTarget>& ScopedCheckpointPlan::targets() const {
  return impl_->targets;
}

bool ScopedCheckpointPlan::was_written_locally(int32_t ckpt_logical_id) const {
#if defined(USE_MUSA)
  return impl_->plan && impl_->plan->was_written_locally(ckpt_logical_id);
#else
  (void)ckpt_logical_id;
  return false;
#endif
}

bool ScopedCheckpointPlan::try_get_cp2_ownership(int32_t ckpt_logical_id,
                                                 int32_t* w0,
                                                 int32_t* w1) const {
#if defined(USE_MUSA)
  return impl_->plan &&
         impl_->plan->try_get_cp2_ownership(ckpt_logical_id, w0, w1);
#else
  (void)ckpt_logical_id;
  (void)w0;
  (void)w1;
  return false;
#endif
}

void parse_checkpoints(const ModelInputParams& params,
                       std::vector<InteriorTarget>* interior,
                       std::vector<std::pair<int32_t, int32_t>>* end_of_step) {
  for (const auto& transfer : params.block_copy.swap_blocks) {
    const auto decoded = xllm::musa::decode_gdn_prefix_transfer(transfer);
    if (decoded.kind !=
        xllm::musa::GdnPrefixTransferKind::GDN_SINGLEPASS_CHECKPOINT) {
      continue;
    }
    if (decoded.gdn_ckpt_is_end_of_step) {
      if (end_of_step != nullptr) {
        end_of_step->emplace_back(decoded.src_block_id, decoded.dst_block_id);
      }
    } else if (interior != nullptr) {
      interior->push_back(InteriorTarget{decoded.src_block_id,
                                         decoded.dst_block_id,
                                         decoded.gdn_ckpt_offset_tokens});
    }
  }
}

void drain_python_pcp_deferred_sync() {
  import_python_pcp_module().attr("drain_pending_deferred_sync")();
}

void drain_pending_gdn_checkpoint_works() {
  std::vector<PendingGdnCheckpointWork> works;
  {
    std::lock_guard<std::mutex> lock(pending_gdn_ckpt_mutex());
    if (pending_gdn_ckpt_works().empty()) {
      return;
    }
    works.swap(pending_gdn_ckpt_works());
  }
  for (auto& item : works) {
    if (item.work.defined()) {
      item.work->wait();
    }
    if (item.post_wait) {
      item.post_wait();
    }
  }
}

void finalize_checkpoints(
    const std::vector<KVCache>& kv_caches,
    ProcessGroup* cp_group,
    const torch::Device& device,
    const ScopedCheckpointPlan* interior_plan,
    const std::vector<std::pair<int32_t, int32_t>>& end_of_step,
    bool defer_sync) {
#if defined(USE_MUSA)
  if (xllm::kernel::musa::get_gdn_int8_checkpoint_slots(kv_caches) <= 0) {
    return;
  }
  std::optional<py::module_> py_pcp_mod;
  bool use_py_cp = false;
  if (cp_group != nullptr && cp_group->world_size() == 2) {
    py_pcp_mod.emplace(import_python_pcp_module());
    use_py_cp =
        py_pcp_mod->attr("has_python_cp_group")(c10::str(device)).cast<bool>();
  }
  py::module_* active_py_pcp = use_py_cp ? &*py_pcp_mod : nullptr;
  if (interior_plan != nullptr && !interior_plan->targets().empty() &&
      cp_group != nullptr && cp_group->world_size() == 2) {
    const auto& targets = interior_plan->targets();
    const int64_t m = static_cast<int64_t>(targets.size());
    const int32_t my_rank = cp_group->rank();
    std::vector<int32_t> w0_vec(static_cast<size_t>(m), 0);
    std::vector<int32_t> w1_vec(static_cast<size_t>(m), 0);
    bool have_cpu_ownership = true;
    for (int64_t i = 0; i < m; ++i) {
      const int32_t ckpt_id = targets[static_cast<size_t>(i)].ckpt_logical_id;
      const int32_t local_w =
          interior_plan->was_written_locally(ckpt_id) ? 1 : 0;
      if (!interior_plan->try_get_cp2_ownership(
              ckpt_id,
              &w0_vec[static_cast<size_t>(i)],
              &w1_vec[static_cast<size_t>(i)]) ||
          (my_rank == 0 ? w0_vec[static_cast<size_t>(i)]
                        : w1_vec[static_cast<size_t>(i)]) != local_w) {
        have_cpu_ownership = false;
        break;
      }
    }
    if (!have_cpu_ownership) {
      std::vector<int32_t> wrote_host(static_cast<size_t>(m), 0);
      for (int64_t i = 0; i < m; ++i) {
        wrote_host[static_cast<size_t>(i)] =
            interior_plan->was_written_locally(
                targets[static_cast<size_t>(i)].ckpt_logical_id)
                ? 1
                : 0;
      }
      torch::Tensor local_flags =
          torch::tensor(wrote_host, torch::TensorOptions().dtype(torch::kInt32))
              .to(device);
      torch::Tensor gathered;
      if (active_py_pcp != nullptr) {
        gathered = active_py_pcp->attr("cp_all_gather_tensor")(local_flags)
                       .cast<torch::Tensor>()
                       .to(torch::kCPU)
                       .contiguous();
      } else {
        py::gil_scoped_release release_gil;
        gathered = cp_group->allgather_base_sync(local_flags)
                       .to(torch::kCPU)
                       .contiguous();
      }
      const int32_t* gptr = gathered.data_ptr<int32_t>();
      for (int64_t i = 0; i < m; ++i) {
        w0_vec[static_cast<size_t>(i)] = gptr[i];
        w1_vec[static_cast<size_t>(i)] = gptr[m + i];
      }
    }
    for (int64_t i = 0; i < m; ++i) {
      const int32_t w0 = w0_vec[static_cast<size_t>(i)];
      const int32_t w1 = w1_vec[static_cast<size_t>(i)];
      if (w0 == w1) {
        continue;
      }
      const int32_t owner_rank = (w0 != 0) ? 0 : 1;
      const int32_t ckpt_id = targets[static_cast<size_t>(i)].ckpt_logical_id;
      broadcast_gdn_checkpoint_packet(kv_caches,
                                      cp_group,
                                      active_py_pcp,
                                      owner_rank,
                                      my_rank,
                                      ckpt_id,
                                      defer_sync);
    }
  }
  for (const auto& [live_slot_id, ckpt_id] : end_of_step) {
    if (cp_group != nullptr && cp_group->world_size() == 2) {
      const int32_t owner_rank = cp_group->world_size() - 1;
      const int32_t my_rank = cp_group->rank();
      if (my_rank == owner_rank) {
        xllm::kernel::musa::store_gdn_int8_checkpoint(
            kv_caches, live_slot_id, ckpt_id);
      }
      broadcast_gdn_checkpoint_packet(kv_caches,
                                      cp_group,
                                      active_py_pcp,
                                      owner_rank,
                                      my_rank,
                                      ckpt_id,
                                      defer_sync);
    } else {
      xllm::kernel::musa::store_gdn_int8_checkpoint(
          kv_caches, live_slot_id, ckpt_id);
    }
  }
#else
  (void)kv_caches;
  (void)cp_group;
  (void)device;
  (void)interior_plan;
  (void)end_of_step;
  (void)defer_sync;
#endif
}

struct ScopedMusaPyExecuteGuard::Impl {
  Impl(const ModelInputParams& params,
       const std::vector<KVCache>& kv_caches,
       ProcessGroup* cp_group,
       const torch::Device& device)
      : kv_caches(&kv_caches),
        cp_group(cp_group),
        device(device),
        defer_pcp_state_sync(params.defer_pcp_state_sync),
        is_prefill_or_chunked(
            params.meta.batch_forward_type.is_prefill() ||
            params.meta.batch_forward_type.is_chunked_prefill()) {
    if (!Platform::is_musa()) {
      return;
    }
#if defined(USE_MUSA)
    const bool is_prefill_ckpt_step =
        (params.meta.batch_forward_type.is_prefill() ||
         (params.meta.batch_forward_type.is_chunked_prefill() &&
          !params.is_spec_verify)) &&
        xllm::kernel::musa::get_gdn_int8_checkpoint_slots(kv_caches) > 0;
    if (is_prefill_ckpt_step) {
      drain_python_pcp_deferred_sync();
      {
        py::gil_scoped_release release_gil;
        drain_pending_gdn_checkpoint_works();
      }
      std::vector<InteriorTarget> interior_ckpts;
      parse_checkpoints(params, &interior_ckpts, &end_of_step_ckpts);
      if (!interior_ckpts.empty()) {
        ckpt_scope.emplace(std::move(interior_ckpts));
      }
    }
    xllm::kernel::musa::MusaPcpStepConfig pcp_cfg;
    pcp_cfg.skip_pcp_gather = params.skip_pcp_gather;
    pcp_cfg.pcp_input_is_sharded = params.pcp_input_is_sharded;
    pcp_cfg.defer_pcp_state_sync = params.defer_pcp_state_sync;
    pcp_cfg.is_final_prefill_chunk = params.is_final_prefill_chunk;
    pcp_cfg.selected_token_idxes = params.pcp_selected_token_idxes_host;
    pcp_scope.emplace(std::move(pcp_cfg));
#else
    (void)params;
#endif
  }

  const std::vector<KVCache>* kv_caches = nullptr;
  ProcessGroup* cp_group = nullptr;
  torch::Device device = torch::kCPU;
  bool defer_pcp_state_sync = false;
  bool is_prefill_or_chunked = false;
  bool finalized = false;
  std::vector<std::pair<int32_t, int32_t>> end_of_step_ckpts;
  std::optional<ScopedCheckpointPlan> ckpt_scope;
#if defined(USE_MUSA)
  std::optional<xllm::kernel::musa::ScopedMusaPcpStepConfig> pcp_scope;
#endif
};

ScopedMusaPyExecuteGuard::ScopedMusaPyExecuteGuard(
    const ModelInputParams& params,
    const std::vector<KVCache>& kv_caches,
    ProcessGroup* cp_group,
    const torch::Device& device)
    : impl_(std::make_unique<Impl>(params, kv_caches, cp_group, device)) {}

ScopedMusaPyExecuteGuard::~ScopedMusaPyExecuteGuard() = default;

void ScopedMusaPyExecuteGuard::finalize() {
  if (!Platform::is_musa() || impl_->finalized) {
    return;
  }
  impl_->finalized = true;
  if (impl_->ckpt_scope.has_value() || !impl_->end_of_step_ckpts.empty() ||
      (!impl_->defer_pcp_state_sync && impl_->is_prefill_or_chunked)) {
    if (impl_->ckpt_scope.has_value() || !impl_->end_of_step_ckpts.empty()) {
      finalize_checkpoints(
          *impl_->kv_caches,
          impl_->cp_group,
          impl_->device,
          impl_->ckpt_scope.has_value() ? &*impl_->ckpt_scope : nullptr,
          impl_->end_of_step_ckpts,
          impl_->defer_pcp_state_sync);
    }
    if (!impl_->defer_pcp_state_sync && impl_->is_prefill_or_chunked) {
      drain_python_pcp_deferred_sync();
      {
        py::gil_scoped_release release_gil;
        drain_pending_gdn_checkpoint_works();
      }
    }
  }
}

void maybe_unregister_gdn_checkpoint_pool(
    const std::vector<KVCache>& kv_caches) {
#if defined(USE_MUSA)
  if (Platform::is_musa() && !kv_caches.empty()) {
    xllm::kernel::musa::unregister_gdn_int8_checkpoint_pool(kv_caches);
  }
#else
  (void)kv_caches;
#endif
}

void maybe_init_gdn_checkpoint_pool(std::vector<KVCache>& kv_caches,
                                    const runtime::Options& options,
                                    bool is_spec_draft,
                                    bool enable_linear_attention,
                                    const KVCacheShape& kv_cache_shape,
                                    bool is_cpu_device) {
#if defined(USE_MUSA)
  if (Platform::is_musa() && enable_linear_attention &&
      kv_cache_shape.has_conv_cache_shape() &&
      kv_cache_shape.has_ssm_cache_shape() && !is_cpu_device) {
    const int64_t max_linear_slots =
        options.max_linear_state_cache_slots() > 0
            ? options.max_linear_state_cache_slots()
            : ::xllm::KVCacheConfig::get_instance()
                  .max_linear_state_cache_slots();
    const int64_t gdn_ckpt_slots = musa::resolve_gdn_int8_ckpt_slots(
        ::xllm::KVCacheConfig::get_instance().enable_prefix_cache(),
        options.instance_role(),
        options.is_draft_engine() || is_spec_draft,
        enable_linear_attention,
        kv_cache_shape.has_kpool_tail_shape(),
        max_linear_slots);
    if (gdn_ckpt_slots > 0) {
      xllm::kernel::musa::init_gdn_int8_checkpoint_pool(kv_caches,
                                                        gdn_ckpt_slots);
    }
  }
#else
  (void)kv_caches;
  (void)options;
  (void)is_spec_draft;
  (void)enable_linear_attention;
  (void)kv_cache_shape;
  (void)is_cpu_device;
#endif
}

bool maybe_prepare_musa_gdn_checkpoint_cache(std::vector<KVCache>& kv_caches,
                                             ModelInputParams& params,
                                             bool reads_distinct_state) {
#if defined(USE_MUSA)
  const int64_t gdn_ckpt_slots =
      Platform::is_musa()
          ? xllm::kernel::musa::get_gdn_int8_checkpoint_slots(kv_caches)
          : 0;
  if (gdn_ckpt_slots <= 0) {
    return false;
  }
  for (const BlockTransferInfo& transfer : params.block_copy.swap_blocks) {
    const xllm::musa::GdnPrefixTransfer decoded =
        xllm::musa::decode_gdn_prefix_transfer(transfer);
    if (decoded.kind == xllm::musa::GdnPrefixTransferKind::GDN_HOST_DEMOTE) {
      xllm::kernel::musa::demote_gdn_int8_checkpoint_to_host(
          kv_caches, decoded.src_block_id, decoded.dst_block_id);
    }
  }
  if (!params.embedding.linear_state_read_ids.empty() &&
      params.embedding.linear_state_read_ids.size() ==
          params.embedding.linear_state_ids.size() &&
      !params.linear_state_validity_mask.empty()) {
    int64_t active_slots = 0;
    for (const KVCache& kv : kv_caches) {
      const torch::Tensor conv = kv.get_conv_cache();
      if (conv.defined() && conv.numel() > 0) {
        active_slots = conv.size(0);
        break;
      }
    }
    std::vector<int32_t> effective_read_ids =
        params.embedding.linear_state_read_ids;
    const size_t repeat = params.linear_state_validity_mask.size() /
                          params.embedding.linear_state_ids.size();
    for (size_t row = 0; row < effective_read_ids.size(); ++row) {
      const int32_t read_id = effective_read_ids[row];
      if (active_slots > 0 && read_id >= active_slots) {
        const int32_t write_id = params.embedding.linear_state_ids[row];
        xllm::kernel::musa::restore_gdn_int8_checkpoint(
            kv_caches, write_id, read_id);
        effective_read_ids[row] = write_id;
        const auto mbegin =
            params.linear_state_validity_mask.begin() + row * repeat;
        std::fill(mbegin, mbegin + repeat, 1);
      }
    }
    if (effective_read_ids != params.embedding.linear_state_read_ids) {
      params.embedding.linear_state_read_ids = effective_read_ids;
      if (params.embedding.linear_state_read_indices.defined()) {
        if (effective_read_ids == params.embedding.linear_state_ids &&
            params.embedding.linear_state_indices.defined()) {
          params.embedding.linear_state_read_indices =
              params.embedding.linear_state_indices;
        } else {
          params.embedding.linear_state_read_indices =
              torch::tensor(effective_read_ids, torch::kInt32)
                  .to(params.embedding.linear_state_read_indices.options());
        }
      }
      LOG_FIRST_N(INFO, 4)
          << "MUSA GDN Int8 direct-read indices normalized to active slots";
    }
    restore_linear_state_slots(kv_caches,
                               params.embedding.linear_state_ids,
                               effective_read_ids,
                               params.linear_state_validity_mask,
                               reads_distinct_state);
    return true;
  }
  return false;
#else
  (void)kv_caches;
  (void)params;
  (void)reads_distinct_state;
  return false;
#endif
}

bool filter_musa_private_swaps(
    const std::vector<BlockTransferInfo>& input_swaps,
    std::vector<BlockTransferInfo>* regular_swaps,
    bool* has_private_transfers) {
  regular_swaps->clear();
  regular_swaps->reserve(input_swaps.size());
  for (const auto& block : input_swaps) {
    if (xllm::musa::decode_gdn_prefix_transfer(block).kind ==
        xllm::musa::GdnPrefixTransferKind::NONE) {
      regular_swaps->push_back(block);
    }
  }
  if (regular_swaps->empty()) {
    return false;
  }
  *has_private_transfers = regular_swaps->size() != input_swaps.size();
  return true;
}

}  // namespace xllm::gdn_singlepass
