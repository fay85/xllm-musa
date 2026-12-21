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

#include "lora_runtime.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <set>
#include <string>

#include "core/util/utils.h"
#include "lora_metrics.h"

#if defined(USE_NPU)
#include <acl/acl.h>

#include "framework/lora/ascendc/ascendc_lora_storage.h"
#endif

namespace xllm {

namespace {

// Projections that the current build has a LoRA consumer for. An adapter may
// legally target a subset of them (including only one half of fused gate_up),
// but a projection outside this set has no wrapper to apply its delta and
// would otherwise load successfully and run the base model silently.
bool is_known_lora_proj(const std::string& proj) {
  return proj_id_from_name(proj) != ProjId::kCount;
}

// Guard against an adapter whose canonical key carries an absurd layer index
// (e.g. a malformed tensor name) before resizing the per-layer slot vector.
constexpr int32_t kMaxLoraLayerIndex = 4096;

}  // namespace

ProjId proj_id_from_name(std::string_view name) {
  if (name == "q_proj") return ProjId::kQ;
  if (name == "k_proj") return ProjId::kK;
  if (name == "v_proj") return ProjId::kV;
  if (name == "o_proj") return ProjId::kO;
  if (name == "gate_proj") return ProjId::kGate;
  if (name == "up_proj") return ProjId::kUp;
  if (name == "down_proj") return ProjId::kDown;
  return ProjId::kCount;
}

LoRARuntime& LoRARuntime::instance() {
  static LoRARuntime g;
  return g;
}

bool LoRARuntime::exceeds_install_budget(const std::set<uint64_t>& dense_ids,
                                         const std::set<uint64_t>& expert_ids,
                                         int32_t max_loras) {
  if (max_loras <= 0) return false;
  std::set<uint64_t> installed = dense_ids;
  installed.insert(expert_ids.begin(), expert_ids.end());
  return static_cast<int32_t>(installed.size()) >= max_loras;
}

bool LoRARuntime::moe_expert_load_rejected_for_dp(
    int32_t dp_size,
    int64_t total_expert_tensors) {
  return dp_size > 1 && total_expert_tensors > 0;
}

LoRARuntime::~LoRARuntime() {
  std::queue<LoadTask> pending;
  {
    std::lock_guard<std::mutex> lk(task_mu_);
    executor_stop_.store(true);
    pending.swap(task_queue_);
  }
  task_cv_.notify_all();
  while (!pending.empty()) {
    pending.front().result.set_value(std::nullopt);
    pending.pop();
  }
  if (executor_thread_.joinable()) {
    executor_thread_.join();
  }
}

void LoRARuntime::init(const LoRAConfig& config) {
  {
    std::lock_guard g(materialise_mu_);
    if (std::atomic_load_explicit(&snapshot_, std::memory_order_acquire) !=
        nullptr) {
      LOG(WARNING) << "[LoRARuntime] init called more than once; keeping the "
                      "existing snapshot and registry state.";
      return;
    }
    config_ = config;
    loader_ = std::make_unique<LoRAAdapterLoader>(config_);
    std::shared_ptr<const StoreSnapshot> empty =
        std::make_shared<StoreSnapshot>();
    std::atomic_store_explicit(
        &snapshot_, std::move(empty), std::memory_order_release);
    std::shared_ptr<const MoePoolMap> empty_moe =
        std::make_shared<MoePoolMap>();
    std::atomic_store_explicit(
        &moe_snapshot_, std::move(empty_moe), std::memory_order_release);
  }
  // Bind the final-removal callback so the per-proj snapshot frees its
  // per-adapter tensors at the exact moment the registry drops the last
  // reference (either synchronous unregister with pin=0, or the deferred
  // unpin after a drain).
  registry_.set_on_register([](uint64_t int_id, const std::string& lora_name) {
    LoRAMetrics::instance().add_adapter(int_id, lora_name);
    // Newly registered but not yet installed -> pending (0). Actual
    // active_state flip to 1 happens when install_*_on_device succeeds.
    LoRAMetrics::instance().set_state(int_id, 0);
  });
  registry_.set_on_final_removal([this](uint64_t int_id) {
    {
      std::lock_guard g(materialise_mu_);
      remove_from_snapshot_locked(int_id);
      // Also drop the whole-block dummy pool entry if the same int_id sits
      // there.
      auto dp = device_pool_.find(int_id);
      if (dp != device_pool_.end()) {
        device_pool_.erase(dp);
      }
      // Erase the MoE expert pool too: otherwise each hot-swap of a
      // MoE-experts adapter (Qwen3-30B-A3B) accumulates ~1.6 GB per rank, and
      // ~2 churns exhaust the 61 GB NPU and crash the process with a PTA
      // memory error.
      auto mp = moe_expert_lora_pool_.find(int_id);
      if (mp != moe_expert_lora_pool_.end()) {
        const size_t layers = mp->second.size();
        moe_expert_lora_pool_.erase(mp);
        publish_moe_snapshot_locked();
        LOG(INFO) << "[LoRARuntime] freed MoE expert pool for id=" << int_id
                  << " layers=" << layers;
      }
    }
    // Drop metrics bvars AFTER releasing materialise_mu_ (LoRAMetrics
    // takes its own shared_mutex; keep locks disjoint).
    LoRAMetrics::instance().remove_adapter(int_id);
#if defined(USE_NPU)
    // Retire the kernel slab slot after the pools are gone. New forwards stop
    // routing here once the lookup entry is cleared; an in-flight kernel that
    // already resolved this slot keeps reading its own data (the slab is
    // zeroed, not freed).
    AscendCLoRAStorage::instance().unregister_adapter(int_id);
#endif
  });
  LOG(INFO) << "[LoRARuntime] initialised, enable=" << config_.enable_lora;
}

void LoRARuntime::remove_from_snapshot_locked(uint64_t int_id) {
  const auto current =
      std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
  if (current == nullptr) {
    return;
  }
  const auto& int_id_to_slot = current->int_id_to_slot;
  if (int_id >= int_id_to_slot.size() ||
      int_id_to_slot[int_id] == StoreSnapshot::kInvalidSlot) {
    return;
  }
  auto next = std::make_shared<StoreSnapshot>(*current);
  const uint32_t slot_index = int_id_to_slot[int_id];
  next->slots.erase(next->slots.begin() + slot_index);
  next->int_id_to_slot.clear();
  uint64_t max_id = 0;
  for (const auto& slot : next->slots) {
    max_id = std::max(max_id, slot.int_id);
  }
  next->int_id_to_slot.assign(static_cast<size_t>(max_id + 1),
                              StoreSnapshot::kInvalidSlot);
  for (size_t i = 0; i < next->slots.size(); ++i) {
    next->int_id_to_slot[next->slots[i].int_id] = static_cast<uint32_t>(i);
  }
  const size_t remaining = next->slots.size();
  std::shared_ptr<const StoreSnapshot> published = std::move(next);
  std::atomic_store_explicit(
      &snapshot_, std::move(published), std::memory_order_release);
  LOG(INFO) << "[LoRARuntime] freed per_proj snapshot for id=" << int_id
            << " remaining_adapters=" << remaining;
}

bool LoRARuntime::enabled() const { return config_.enable_lora; }

std::shared_ptr<const LoRARuntime::StoreSnapshot> LoRARuntime::snapshot()
    const {
  return std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
}

void LoRARuntime::register_consumer(int32_t layer_index, ProjId proj) {
  const int32_t proj_index = static_cast<int32_t>(proj);
  if (layer_index < 0 || proj_index < 0 || proj_index >= kProjIdCount) {
    return;
  }
  std::lock_guard<std::mutex> lk(consumer_mu_);
  const size_t idx = static_cast<size_t>(layer_index);
  if (consumer_mask_.size() <= idx) {
    consumer_mask_.resize(idx + 1, 0);
  }
  consumer_mask_[idx] |= 1u << static_cast<uint32_t>(proj_index);
  consumer_plan_set_ = true;
}

bool LoRARuntime::has_consumer(int32_t layer_index, ProjId proj) const {
  const int32_t proj_index = static_cast<int32_t>(proj);
  if (layer_index < 0 || proj_index < 0 || proj_index >= kProjIdCount) {
    return false;
  }
  std::lock_guard<std::mutex> lk(consumer_mu_);
  const size_t idx = static_cast<size_t>(layer_index);
  return idx < consumer_mask_.size() &&
         (consumer_mask_[idx] & (1u << static_cast<uint32_t>(proj_index))) != 0;
}

bool LoRARuntime::has_consumer_plan() const {
  std::lock_guard<std::mutex> lk(consumer_mu_);
  return consumer_plan_set_;
}

void LoRARuntime::register_expert_consumer(int32_t layer_index, ProjId proj) {
  const int32_t proj_index = static_cast<int32_t>(proj);
  if (layer_index < 0 || proj_index < 0 || proj_index >= kProjIdCount) {
    return;
  }
  std::lock_guard<std::mutex> lk(consumer_mu_);
  const size_t idx = static_cast<size_t>(layer_index);
  if (expert_consumer_mask_.size() <= idx) {
    expert_consumer_mask_.resize(idx + 1, 0);
  }
  expert_consumer_mask_[idx] |= 1u << static_cast<uint32_t>(proj_index);
  expert_consumer_plan_set_ = true;
}

bool LoRARuntime::has_expert_consumer(int32_t layer_index, ProjId proj) const {
  const int32_t proj_index = static_cast<int32_t>(proj);
  if (layer_index < 0 || proj_index < 0 || proj_index >= kProjIdCount) {
    return false;
  }
  std::lock_guard<std::mutex> lk(consumer_mu_);
  const size_t idx = static_cast<size_t>(layer_index);
  return idx < expert_consumer_mask_.size() &&
         (expert_consumer_mask_[idx] &
          (1u << static_cast<uint32_t>(proj_index))) != 0;
}

bool LoRARuntime::has_expert_consumer_plan() const {
  std::lock_guard<std::mutex> lk(consumer_mu_);
  return expert_consumer_plan_set_;
}

void LoRARuntime::set_model_device_dtype(torch::Device device,
                                         torch::ScalarType dtype) {
  {
    std::lock_guard g(materialise_mu_);
    model_device_ = device;
    model_dtype_ = dtype;
  }
  LOG(INFO) << "[LoRARuntime] model registered device=" << device
            << " dtype=" << dtype;

  // Spawn the pinned executor thread here so it inherits our aclrtSetDevice
  // state (ModelContext ctor called aclrtSetDevice(device_id) earlier on this
  // same thread). exchange(true) is the single test-and-set point, so two
  // concurrent callers cannot both observe false and spawn two threads.
  if (!executor_started_.exchange(true)) {
    const int32_t device_index = device.index();
    executor_thread_ =
        std::thread(&LoRARuntime::executor_loop, this, device_index, dtype);
    LOG(INFO) << "[LoRARuntime] spawned hot-swap executor thread for "
              << device;
  }
}

// Set the hot-swap install config so the pinned executor thread
// knows whether to run per-proj-only or per-proj + moe-experts (and with
// what TP + MoE args). Called from model ctor.
void LoRARuntime::set_hotswap_config(const HotswapConfig& cfg) {
  std::lock_guard<std::mutex> lk(materialise_mu_);
  hotswap_config_ = cfg;
  hotswap_config_set_ = true;
  LOG(INFO) << "[LoRARuntime] hotswap config set: tp={" << cfg.tp.tp_size << ","
            << cfg.tp.tp_rank << "} install_per_proj=" << cfg.install_per_proj
            << " install_moe=" << cfg.install_moe_experts
            << " num_experts_total=" << cfg.num_experts_total
            << " per_rank=" << cfg.num_experts_per_rank
            << " start_expert_id=" << cfg.start_expert_id
            << " moe_inter=" << cfg.moe_intermediate_size;
}

void LoRARuntime::executor_loop(int32_t device_index, torch::ScalarType dtype) {
#if defined(USE_NPU)
  aclError ret = aclrtSetDevice(device_index);
  if (ret != 0) {
    LOG(ERROR) << "[LoRARuntime] executor_loop aclrtSetDevice(" << device_index
               << ") failed, err=" << ret;
    // This thread is the sole consumer of task_queue_. If it exits here, any
    // task already enqueued (and any that races in before executor_failed_ is
    // observed) would block forever on fut.get(). Mark the failure and drain
    // the queue under task_mu_ so the flag flip and the drain are atomic
    // against load_and_activate_hotswap's check-and-enqueue; fulfil every
    // pending promise with nullopt so callers fail fast.
    std::queue<LoadTask> pending;
    {
      std::lock_guard<std::mutex> lk(task_mu_);
      executor_failed_.store(true);
      pending.swap(task_queue_);
    }
    while (!pending.empty()) {
      pending.front().result.set_value(std::nullopt);
      pending.pop();
    }
    return;
  }
#endif
  LOG(INFO) << "[LoRARuntime] executor_loop entered on device=" << device_index;

  while (!executor_stop_.load()) {
    LoadTask task;
    {
      std::unique_lock<std::mutex> lk(task_mu_);
      task_cv_.wait(
          lk, [this] { return executor_stop_.load() || !task_queue_.empty(); });
      if (executor_stop_.load() && task_queue_.empty()) break;
      task = std::move(task_queue_.front());
      task_queue_.pop();
    }

    try {
      LOG(INFO) << "[LoRARuntime] executor picked up task name='" << task.name
                << "'";
      torch::Device dev(torch::kPrivateUse1, device_index);

      // Read the hotswap config: prefer the per-proj installer (+ optional
      // MoE experts), falling back to the whole-block installer when no
      // config was set.
      HotswapConfig cfg;
      bool have_cfg = false;
      {
        std::lock_guard<std::mutex> lk(materialise_mu_);
        cfg = hotswap_config_;
        have_cfg = hotswap_config_set_;
      }

      // Whether this task is about to create the registry entry. A failed MoE
      // half must not leave a registry/snapshot entry behind, but an
      // idempotent reload of an already-loaded adapter must not roll back the
      // valid existing one.
      const bool adapter_was_registered =
          registry_.lookup(task.name).has_value();

      std::optional<uint64_t> id_opt;
      if (have_cfg && cfg.install_per_proj) {
        bool rejected_by_consumer = false;
        id_opt =
            install_static_adapter_on_device_per_proj(task.name,
                                                      task.path,
                                                      task.base_model_name,
                                                      dev,
                                                      dtype,
                                                      cfg.tp,
                                                      task.forced_int_id,
                                                      &rejected_by_consumer);
        if (rejected_by_consumer) {
          // A reachability refusal is final: do not let the (possibly empty)
          // MoE-expert install turn it into a successful load. The registry
          // entry is only created after this point, so nothing to roll back.
          LOG(ERROR) << "[LoRARuntime] adapter '" << task.name
                     << "' rejected: its targets have no LoRA consumer in "
                        "this model";
          task.result.set_value(std::nullopt);
          continue;
        }
        if (id_opt.has_value()) {
          LOG(INFO) << "[LoRARuntime] hot-swap per-proj installed '"
                    << task.name << "' id=" << *id_opt;
        } else {
          LOG(WARNING)
              << "[LoRARuntime] hot-swap per-proj install returned "
              << "nullopt for '" << task.name
              << "'; MoE-only adapters can still succeed via next step";
        }
        // MoE experts install: shares int_id with per-proj via registry
        // idempotency. Real MoE fine-tuned adapters have both attn (per-proj)
        // and experts tensors; attn-only adapters are handled by per-proj only.
        if (cfg.install_moe_experts) {
          // Expert weights are sliced by the MoE TP group, not the attention
          // TP group (they differ under EP).
          const TPInfo moe_tp_cfg =
              cfg.moe_tp.tp_size > 0 ? cfg.moe_tp : cfg.tp;
          bool moe_rejected = false;
          bool had_expert_tensors = false;
          auto moe_id =
              install_static_adapter_on_moe_experts(task.name,
                                                    task.path,
                                                    task.base_model_name,
                                                    dev,
                                                    dtype,
                                                    moe_tp_cfg,
                                                    cfg.dp_size,
                                                    cfg.num_experts_total,
                                                    cfg.num_experts_per_rank,
                                                    cfg.start_expert_id,
                                                    cfg.moe_intermediate_size,
                                                    task.forced_int_id,
                                                    &moe_rejected,
                                                    &had_expert_tensors);
          // Expert tensors that failed to install (reachability refusal,
          // partial coverage, admission ceiling, device copy) must fail the
          // whole load: keeping the per-proj half would register an adapter
          // whose routed experts silently run base.
          if (moe_rejected || (had_expert_tensors && !moe_id.has_value())) {
            LOG(ERROR) << "[LoRARuntime] adapter '" << task.name
                       << "' failed its MoE expert install; refusing the "
                          "whole load";
            // The per-proj installer may already have published the dense
            // half, and an expert-only adapter may have registered a name
            // before its H2D copy failed. If this task created the registry
            // entry, drop it even when id_opt is empty: a stale name->id
            // binding makes every retry reuse the old id on the worker while
            // the API allocates a fresh one. The final-removal callback
            // clears the snapshot slot, MoE pool and metrics. Installs run on
            // the serialised executor thread and are not pinned yet.
            if (!adapter_was_registered) {
              registry_.unregister(task.name);
            }
            task.result.set_value(std::nullopt);
            continue;
          }
          if (moe_id.has_value()) {
            LOG(INFO) << "[LoRARuntime] hot-swap MoE-experts installed '"
                      << task.name << "' id=" << *moe_id;
            // If per-proj skipped (e.g. attn-only refused because adapter
            // contains only experts), surface moe id as the result.
            if (!id_opt.has_value()) id_opt = moe_id;
          }
        }
      } else {
        id_opt = install_static_adapter_on_device(task.name,
                                                  task.path,
                                                  task.base_model_name,
                                                  dev,
                                                  dtype,
                                                  task.forced_int_id);
      }
      // Keep observability failures from changing the load result or escaping
      // the executor thread after an adapter was installed successfully.
      if (id_opt.has_value()) {
        try {
          LoRAMetrics::instance().set_state(*id_opt, 1);
        } catch (const std::exception& e) {
          LOG(ERROR)
              << "[LoRARuntime] failed to update active-state metric for '"
              << task.name << "': " << e.what();
        }
      }
      task.result.set_value(id_opt);
    } catch (const std::exception& e) {
      LOG(ERROR) << "[LoRARuntime] hot-swap task failed for '" << task.name
                 << "': " << e.what();
      task.result.set_value(std::nullopt);
    } catch (...) {
      LOG(ERROR) << "[LoRARuntime] hot-swap task failed for '" << task.name
                 << "' with an unknown exception";
      task.result.set_value(std::nullopt);
    }
  }

  LOG(INFO) << "[LoRARuntime] executor_loop exiting";
}

std::optional<uint64_t> LoRARuntime::load_and_activate_hotswap(
    const std::string& lora_name,
    const std::string& lora_path,
    const std::string& base_model_name,
    uint64_t forced_int_id) {
  if (!enabled()) {
    LOG(ERROR) << "[LoRARuntime] not enabled; refuse hot-swap for '"
               << lora_name << "'";
    return std::nullopt;
  }
  if (!executor_started_) {
    LOG(ERROR) << "[LoRARuntime] executor not started; the model has not "
                  "called set_model_device_dtype yet";
    return std::nullopt;
  }

  LoadTask task;
  task.name = lora_name;
  task.path = lora_path;
  task.base_model_name = base_model_name;
  task.forced_int_id = forced_int_id;
  auto fut = task.result.get_future();

  {
    std::lock_guard<std::mutex> lk(task_mu_);
    // Check-and-enqueue under task_mu_ so it is serialized against
    // executor_loop's failure drain (which sets executor_failed_ and empties
    // the queue under the same lock). Without this a task enqueued after the
    // drain would wait on fut.get() forever.
    if (executor_failed_.load()) {
      LOG(ERROR) << "[LoRARuntime] executor thread failed to start; refuse "
                    "hot-swap for '"
                 << lora_name << "'";
      return std::nullopt;
    }
    if (executor_stop_.load()) {
      LOG(ERROR) << "[LoRARuntime] executor is stopping; refuse hot-swap for '"
                 << lora_name << "'";
      return std::nullopt;
    }
    task_queue_.push(std::move(task));
  }
  task_cv_.notify_one();

  LOG(INFO) << "[LoRARuntime] hot-swap enqueued '" << lora_name << "', waiting";
  auto id_opt = fut.get();
  LOG(INFO) << "[LoRARuntime] hot-swap completed '" << lora_name << "' id="
            << (id_opt.has_value() ? std::to_string(*id_opt) : "nullopt");
  return id_opt;
}

bool LoRARuntime::pick_whole_block_ab(const LoRAAdapter& adapter,
                                      torch::ScalarType dtype,
                                      torch::Tensor* A_out,
                                      torch::Tensor* B_out) const {
  // Whole-block delta: one A/B pair for the entire model. A real PEFT adapter
  // carries A/B per (layer, module); this fallback picks a first pair whose
  // shapes match [rank, hidden] / [hidden, rank] and treats it as the
  // model-level delta. It is only used when the per-proj installer is not
  // configured.
  //
  // Preference order: q_proj > gate_proj > any first pair.
  static const std::vector<std::string> kPreferSubstr = {
      "layers.0.self_attn.q_proj",
      "self_attn.q_proj",
      "layers.0",
  };
  auto find_pair = [&](const std::string& subkey_hint,
                       torch::Tensor* A,
                       torch::Tensor* B) -> bool {
    for (const auto& [key, tensor] : adapter.tensors) {
      if (key.size() < 2) continue;
      const std::string subkey = key.substr(0, key.size() - 2);
      const std::string tail = key.substr(key.size() - 2);
      if (!subkey_hint.empty() && subkey.find(subkey_hint) == std::string::npos)
        continue;
      if (tail == "#A") {
        auto it = adapter.tensors.find(subkey + "#B");
        if (it == adapter.tensors.end()) continue;
        *A = tensor;
        *B = it->second;
        return true;
      }
    }
    return false;
  };
  for (const auto& hint : kPreferSubstr) {
    if (find_pair(hint, A_out, B_out)) break;
  }
  if (!A_out->defined() || !B_out->defined()) {
    if (!find_pair("", A_out, B_out)) {
      LOG(ERROR) << "[LoRARuntime] adapter '" << adapter.request.lora_name
                 << "' has no usable A/B pair";
      return false;
    }
  }

  // Do not cast in place here: .to(dtype) on a safetensors mmap tensor
  // crashes torch_npu's opapi allocator on the ctor thread. Callers clone the
  // tensor first and then cast.
  return true;
}

std::optional<uint64_t> LoRARuntime::load_and_activate(
    const std::string& lora_name,
    const std::string& lora_path,
    const std::string& base_model_name) {
  if (!enabled()) {
    LOG(ERROR) << "[LoRARuntime] not enabled; refuse to load '" << lora_name
               << "'";
    return std::nullopt;
  }
  torch::ScalarType dtype = torch::kFloat32;
  {
    std::lock_guard g(materialise_mu_);
    if (!model_dtype_.has_value()) {
      LOG(ERROR) << "[LoRARuntime] model has not registered dtype yet; "
                    "reject load '"
                 << lora_name << "'";
      return std::nullopt;
    }
    dtype = *model_dtype_;
  }

  LoRARequest req{lora_name, /*int_id=*/0, lora_path, base_model_name};
  if (!loader_) {
    LOG(ERROR) << "[LoRARuntime] loader not initialised";
    return std::nullopt;
  }
  auto adapter_opt = loader_->load(req);
  if (!adapter_opt) return std::nullopt;

  torch::Tensor A_cpu, B_cpu;
  if (!pick_whole_block_ab(*adapter_opt, dtype, &A_cpu, &B_cpu)) {
    return std::nullopt;
  }

  const auto id_opt = registry_.register_adapter(req);
  if (!id_opt) return std::nullopt;

  {
    std::lock_guard g(materialise_mu_);
    pending_ =
        PendingDelta{A_cpu, B_cpu, adapter_opt->scaling, lora_name, *id_opt};
    // Clear the previous active adapter -- next forward will materialise
    // the new one on device.
    active_.reset();
  }
  LOG(INFO) << "[LoRARuntime] queued '" << lora_name << "' id=" << *id_opt
            << " A_cpu.shape=" << A_cpu.sizes()
            << " B_cpu.shape=" << B_cpu.sizes()
            << " scaling=" << adapter_opt->scaling
            << " (device migration deferred to first forward)";
  return id_opt;
}

std::optional<uint64_t> LoRARuntime::install_static_adapter_on_device(
    const std::string& lora_name,
    const std::string& lora_path,
    const std::string& base_model_name,
    torch::Device device,
    torch::ScalarType dtype,
    uint64_t forced_int_id) {
  if (!enabled()) {
    LOG(ERROR) << "[LoRARuntime] not enabled; refuse to install '" << lora_name
               << "'";
    return std::nullopt;
  }
  if (!loader_) {
    LOG(ERROR) << "[LoRARuntime] loader not initialised";
    return std::nullopt;
  }

  LoRARequest req{
      lora_name, /*int_id=*/forced_int_id, lora_path, base_model_name};
  auto adapter_opt = loader_->load(req);
  if (!adapter_opt) return std::nullopt;

  // PICK_BRACKET_APPLIED: log before/after to isolate the crash location.
  LOG(INFO) << "[LoRARuntime] BEFORE pick_whole_block_ab for '" << lora_name
            << "'";
  torch::Tensor A_cpu, B_cpu;
  if (!pick_whole_block_ab(*adapter_opt, dtype, &A_cpu, &B_cpu)) {
    LOG(ERROR) << "[LoRARuntime] pick_whole_block_ab returned false";
    return std::nullopt;
  }
  LOG(INFO) << "[LoRARuntime] AFTER pick_whole_block_ab: A=" << A_cpu.sizes()
            << " B=" << B_cpu.sizes() << " A.dtype=" << A_cpu.dtype()
            << " A.device=" << A_cpu.device();

  // Migrate on this thread: it is the model ctor thread and therefore has a
  // valid NPU context.
  //
  // Safetensors tensors are mmap-backed, and both .to(dtype) and .clone() on
  // them crash torch_npu's opapi copy when issued from the ctor thread.
  // Materialize into a fresh heap tensor with torch::empty + copy_; .to(device)
  // then proceeds.
  LOG(INFO) << "[LoRARuntime] static preload '" << lora_name
            << "' A_cpu.dtype=" << A_cpu.dtype() << " sizes=" << A_cpu.sizes()
            << " storage=" << A_cpu.storage().nbytes() << "B";
  torch::Tensor A_dev, B_dev;
  try {
    LOG(INFO) << "[LoRARuntime] materializing A_cpu via torch::empty+copy_";
    auto cpu_opts =
        torch::TensorOptions().dtype(A_cpu.dtype()).device(torch::kCPU);
    torch::Tensor A_cpu_owned = torch::empty(A_cpu.sizes(), cpu_opts);
    A_cpu_owned.copy_(A_cpu);
    torch::Tensor B_cpu_owned = torch::empty(B_cpu.sizes(), cpu_opts);
    B_cpu_owned.copy_(B_cpu);
    LOG(INFO) << "[LoRARuntime] materialized; casting + moving to " << device;
    A_dev = A_cpu_owned.to(device, dtype);
    LOG(INFO) << "[LoRARuntime] A_dev on " << A_dev.device()
              << " dtype=" << A_dev.dtype() << " sizes=" << A_dev.sizes();
    B_dev = B_cpu_owned.to(device, dtype);
    LOG(INFO) << "[LoRARuntime] B_dev on " << B_dev.device()
              << " dtype=" << B_dev.dtype() << " sizes=" << B_dev.sizes();
  } catch (const std::exception& e) {
    LOG(ERROR) << "[LoRARuntime] .to(device) failed for static adapter '"
               << lora_name << "': " << e.what();
    return std::nullopt;
  }

  const auto id_opt = registry_.register_adapter(req);
  if (!id_opt) return std::nullopt;

  {
    std::lock_guard g(materialise_mu_);
    ActiveDelta ad;
    ad.A = A_dev;
    ad.B = B_dev;
    ad.scaling = adapter_opt->scaling;
    ad.name = lora_name;
    ad.int_id = *id_opt;
    device_pool_[*id_opt] = ad;
    active_ = std::move(ad);
    // Static preload wins over any pending -- unload() and future
    // load_and_activate() calls behave normally.
    pending_.reset();
  }
  LOG(INFO) << "[LoRARuntime] installed static adapter '" << lora_name
            << "' id=" << *id_opt << " A_device=" << A_dev.device()
            << " A.shape=" << A_dev.sizes() << " B.shape=" << B_dev.sizes()
            << " scaling=" << adapter_opt->scaling;
  return id_opt;
}

// TP-aware overload. The whole-block delta path does not shard A/B: every
// rank keeps the full copy and runs the delta locally on its own slice of h
// (which atb has already all_reduce'd back to full hidden by the time we get
// here). The TPInfo is stored on the resulting ActiveDelta for per-proj
// consumers; the code path is otherwise identical to the non-TP overload.
std::optional<uint64_t> LoRARuntime::install_static_adapter_on_device(
    const std::string& lora_name,
    const std::string& lora_path,
    const std::string& base_model_name,
    torch::Device device,
    torch::ScalarType dtype,
    TPInfo tp,
    uint64_t forced_int_id) {
  if (tp.tp_size > 1) {
    LOG(WARNING) << "[LoRARuntime] TP shard skeleton engaged (tp_size="
                 << tp.tp_size << " tp_rank=" << tp.tp_rank
                 << ") but whole-block delta ignores it -- delta stays "
                    "kReplicated.";
  }
  auto id = install_static_adapter_on_device(
      lora_name, lora_path, base_model_name, device, dtype, forced_int_id);
  if (id.has_value()) {
    std::lock_guard g(materialise_mu_);
    auto it = device_pool_.find(*id);
    if (it != device_pool_.end()) {
      it->second.tp = tp;
      it->second.shard = LoRAShardStrategy::kReplicated;
    }
  }
  return id;
}

bool LoRARuntime::unload(const std::string& lora_name) {
  bool ok = registry_.unregister(lora_name);
  {
    std::lock_guard g(materialise_mu_);
    if (active_ && active_->name == lora_name) {
      active_.reset();
      LOG(INFO) << "[LoRARuntime] deactivated active '" << lora_name << "'";
    }
    if (pending_ && pending_->name == lora_name) {
      pending_.reset();
      LOG(INFO) << "[LoRARuntime] deactivated pending '" << lora_name << "'";
    }
  }
  return ok;
}

std::optional<LoRARuntime::ActiveDelta> LoRARuntime::active_delta() {
  std::lock_guard g(materialise_mu_);

  // Fast path: nothing to do.
  if (!pending_ && !active_) return std::nullopt;

  // Promote pending -> active. We DELIBERATELY leave the tensors on CPU
  // here even though the model wants them on device: the actual .to(npu)
  // has to happen on the worker's forward thread AND under the atb path
  // which has aclrtSetDevice set. Doing it here (from the LoRARuntime
  // mutex) even on the forward thread crashes with aclrtMemcpy 107017
  // because torch_npu's opapi copy stream is not attached.
  //
  // The caller (qwen3.h forward loop) does the .to(h.device()) inline:
  // that copy runs in the atb-managed NPU stream and works.
  if (pending_) {
    ActiveDelta ad;
    ad.A = pending_->A_cpu;  // still on CPU
    ad.B = pending_->B_cpu;  // still on CPU
    ad.scaling = pending_->scaling;
    ad.name = pending_->name;
    ad.int_id = pending_->int_id;
    active_ = std::move(ad);
    pending_.reset();
    LOG(INFO) << "[LoRARuntime] promoted '" << active_->name
              << "' id=" << active_->int_id
              << " (CPU-side; caller performs .to(device))";
  }
  return active_;
}

std::optional<LoRARuntime::ActiveDelta> LoRARuntime::get_delta_by_int_id(
    uint64_t int_id) {
  if (int_id == 0) return std::nullopt;
  std::lock_guard g(materialise_mu_);
  auto it = device_pool_.find(int_id);
  if (it == device_pool_.end()) return std::nullopt;
  return it->second;
}

// Per-proj installer. Loads full adapter, then walks every tensor in
// adapter.tensors (canonicalized keys like "layers.5.self_attn.q_proj#A"),
// parses (layer_index, proj_name), .to(device), and populates the pool.
std::optional<uint64_t> LoRARuntime::install_static_adapter_on_device_per_proj(
    const std::string& lora_name,
    const std::string& lora_path,
    const std::string& base_model_name,
    torch::Device device,
    torch::ScalarType dtype,
    TPInfo tp,
    uint64_t forced_int_id,
    bool* rejected_by_consumer) {
  if (!enabled()) {
    LOG(ERROR) << "[LoRARuntime] not enabled; refuse per-proj install '"
               << lora_name << "'";
    return std::nullopt;
  }
  if (!loader_) {
    LOG(ERROR) << "[LoRARuntime] loader not initialised";
    return std::nullopt;
  }

  // Idempotent guard before the disk load: checking after loader_->load()
  // still paid the full safetensors read on reload. Callers that install the
  // same name+path resolve through the registry first; a pool hit means the
  // adapter is already materialised.
  //
  // Resolve the registry id OUTSIDE materialise_mu_. Holding materialise_mu_
  // while calling registry_.lookup() (which takes the registry lock)
  // establishes the order materialise_mu_ -> registry_mu_, while the unload
  // path holds registry_mu_ and fires on_final_removal_, which takes
  // materialise_mu_ (registry_mu_ -> materialise_mu_). Those opposite orders
  // deadlock. Looking up first, then entering materialise_mu_ only for the
  // pool check, keeps the two locks from ever nesting in conflicting orders.
  const auto existing = registry_.lookup(lora_name);
  if (existing.has_value()) {
    std::lock_guard g(materialise_mu_);
    const auto snapshot =
        std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
    if (snapshot != nullptr &&
        existing->lora_int_id < snapshot->int_id_to_slot.size() &&
        snapshot->int_id_to_slot[existing->lora_int_id] !=
            StoreSnapshot::kInvalidSlot) {
      LOG(INFO) << "[LoRARuntime] per-proj install: idempotent skip '"
                << lora_name << "' id=" << existing->lora_int_id
                << " (already installed)";
      return existing->lora_int_id;
    }
  }

  // Enforce the configured device slot budget before paying the disk-load and
  // H2D cost. Installs are serialised by the pinned executor, and only unload
  // can shrink the pool, so this check cannot race with another install.
  // Eviction is intentionally not implicit: a full pool is a deployment
  // decision, not something the forward path should guess at.
  //
  // Count distinct adapter ids across both stores. Dense adapters occupy a
  // snapshot slot, but expert-only adapters live solely in
  // moe_expert_lora_pool_; counting only snapshot slots would let them bypass
  // max_loras entirely and exhaust HBM.
  if (config_.max_loras > 0) {
    std::lock_guard g(materialise_mu_);
    const auto snapshot =
        std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
    std::set<uint64_t> dense_ids;
    if (snapshot != nullptr) {
      for (const auto& slot : snapshot->slots) {
        dense_ids.insert(slot.int_id);
      }
    }
    std::set<uint64_t> expert_ids;
    for (const auto& entry : moe_expert_lora_pool_) {
      expert_ids.insert(entry.first);
    }
    if (exceeds_install_budget(dense_ids, expert_ids, config_.max_loras)) {
      LOG(ERROR) << "[LoRARuntime] device LoRA pool is full (max_loras="
                 << config_.max_loras << ", dense=" << dense_ids.size()
                 << ", expert=" << expert_ids.size()
                 << "); refusing to load '" << lora_name
                 << "' until an adapter is unloaded.";
      return std::nullopt;
    }
  }

  // Snapshot the install-time shard plan. The model ctor publishes it before
  // any adapter load, and installs are serialised by the pinned executor, so
  // a copy is enough and avoids holding materialise_mu_ during the disk read.
  HotswapConfig shard_cfg;
  {
    std::lock_guard g(materialise_mu_);
    shard_cfg = hotswap_config_;
  }

  LoRARequest req{
      lora_name, /*int_id=*/forced_int_id, lora_path, base_model_name};
  auto adapter_opt = loader_->load(req);
  if (!adapter_opt) return std::nullopt;

  // Parse canonical keys "layers.{L}.{module_path}.{proj}#A|#B" into
  // (layer_index, proj_name) and pair the A/B tensors up.
  //
  // For Qwen family, module_path values we care about are:
  //   self_attn.q_proj / self_attn.k_proj / self_attn.v_proj / self_attn.o_proj
  //   mlp.gate_proj    / mlp.up_proj      / mlp.down_proj
  // We keep only the final proj token in the ProjKey; the parent
  // (self_attn vs mlp) is implied by the proj name.
  std::unordered_map<ProjKey,
                     std::pair<torch::Tensor, torch::Tensor>,
                     ProjKeyHash>
      pairs;

  auto parse_key = [](const std::string& canon)
      -> std::optional<std::tuple<int32_t, std::string, bool /*is_a*/>> {
    // Trailing "#A" / "#B"
    if (canon.size() < 2) return std::nullopt;
    const std::string tail = canon.substr(canon.size() - 2);
    if (tail != "#A" && tail != "#B") return std::nullopt;
    const bool is_a = (tail == "#A");
    const std::string prefix = canon.substr(0, canon.size() - 2);
    // Expect "layers.{L}.<module>.<proj>" or "model.layers.{L}.<module>.<proj>"
    // (canonicalize_weight_name strips "base_model.model." but the
    // remaining "model." from PEFT paths like
    // "base_model.model.model.layers.5.self_attn.q_proj.lora_A.weight"
    // is left as-is). VL / hybrid models add "model.language_model." prefix,
    // e.g. Qwen3.5-122B PEFT adapters use
    // "base_model.model.model.language_model.layers.3.self_attn.q_proj...".
    const std::string kLayersPrefix = "layers.";
    const std::string kModelLayersPrefix = "model.layers.";
    const std::string kModelLangLayersPrefix = "model.language_model.layers.";
    const std::string kLangLayersPrefix = "language_model.layers.";
    std::string after_layers;
    if (prefix.rfind(kModelLangLayersPrefix, 0) == 0) {
      after_layers = prefix.substr(kModelLangLayersPrefix.size());
    } else if (prefix.rfind(kLangLayersPrefix, 0) == 0) {
      after_layers = prefix.substr(kLangLayersPrefix.size());
    } else if (prefix.rfind(kModelLayersPrefix, 0) == 0) {
      after_layers = prefix.substr(kModelLayersPrefix.size());
    } else if (prefix.rfind(kLayersPrefix, 0) == 0) {
      after_layers = prefix.substr(kLayersPrefix.size());
    } else {
      return std::nullopt;
    }
    const auto dot = after_layers.find('.');
    if (dot == std::string::npos) return std::nullopt;
    int32_t layer_index;
    if (!util::parse_int32_prefix(after_layers.substr(0, dot), layer_index)) {
      return std::nullopt;
    }
    // last-dot split: proj is the tail after the final '.'
    const auto last_dot = prefix.rfind('.');
    if (last_dot == std::string::npos) return std::nullopt;
    const std::string proj = prefix.substr(last_dot + 1);
    return std::make_tuple(layer_index, proj, is_a);
  };

  // Routed-expert keys ("layers.N.mlp.experts.M.{gate,up,down}_proj") must
  // not go through the per-proj installer: its store is keyed by (layer,
  // proj), so 128 experts would collide on one key. They are installed by
  // install_static_adapter_on_moe_experts instead, which the executor runs
  // right after this installer. Skip them here so an adapter that carries
  // both attention and expert tensors still installs its dense deltas.

  for (const auto& [key, tensor] : adapter_opt->tensors) {
    if (key.find(".experts.") != std::string::npos ||
        key.find(".experts_") != std::string::npos) {
      continue;
    }
    auto parsed = parse_key(key);
    if (!parsed) continue;
    auto [layer_index, proj_name, is_a] = *parsed;
    ProjKey pk{layer_index, proj_name};
    auto& slot = pairs[pk];
    if (is_a)
      slot.first = tensor;
    else
      slot.second = tensor;
  }

  // Reachability: every (layer, proj) the adapter targets must have a real
  // consumer registered by the model ctor. Without this check an unsupported
  // architecture (or a layer outside the LoRA-wrapped set) loads fine and
  // silently runs base. A model family that has not registered a plan yet is
  // reported loudly instead of rejected, so existing deployments keep working
  // while they migrate to registering their consumers.
  if (!has_consumer_plan()) {
    if (!FLAGS_lora_allow_partial_consumers) {
      LOG(ERROR) << "[LoRARuntime] refusing adapter '" << lora_name
                 << "': model registered no LoRA consumers, so every target "
                    "would silently run base (pass "
                    "--lora_allow_partial_consumers=true to override)";
      if (rejected_by_consumer != nullptr) {
        *rejected_by_consumer = true;
      }
      return std::nullopt;
    }
    LOG(WARNING) << "[LoRARuntime] model registered no LoRA consumers; "
                    "loading adapter '"
                 << lora_name << "' anyway (override)";
  } else {
    std::vector<std::string> missing;
    for (const auto& [pk, ab] : pairs) {
      const ProjId proj = proj_id_from_name(pk.proj_name);
      if (proj == ProjId::kCount || !has_consumer(pk.layer_index, proj)) {
        missing.push_back("layers." + std::to_string(pk.layer_index) + "." +
                          pk.proj_name);
      }
    }
    if (!missing.empty()) {
      constexpr size_t kMaxListed = 8;
      std::string listed;
      for (size_t i = 0; i < missing.size() && i < kMaxListed; ++i) {
        if (!listed.empty()) listed += ",";
        listed += missing[i];
      }
      if (missing.size() > kMaxListed) listed += ",...";
      if (!FLAGS_lora_allow_partial_consumers) {
        LOG(ERROR) << "[LoRARuntime] refusing adapter '" << lora_name
                   << "': " << missing.size()
                   << " target(s) have no LoRA consumer in this model: "
                   << listed
                   << " (pass --lora_allow_partial_consumers=true to load "
                      "anyway; those deltas would never be applied)";
        if (rejected_by_consumer != nullptr) {
          *rejected_by_consumer = true;
        }
        return std::nullopt;
      }
      LOG(WARNING) << "[LoRARuntime] adapter '" << lora_name << "' has "
                   << missing.size()
                   << " target(s) with no LoRA consumer: " << listed
                   << "; loading anyway (lora_allow_partial_consumers=true)";
    }
  }

  // Materialize each (A, B) pair on device.
  int32_t installed = 0;
  std::unordered_map<ProjKey, ProjDelta, ProjKeyHash> per_proj;
  std::set<std::string> sharded_projs;
  std::set<std::string> logged_shapes;
  for (auto& [pk, ab] : pairs) {
    if (!ab.first.defined() || !ab.second.defined()) {
      LOG(ERROR) << "[LoRARuntime] incomplete A/B pair for '" << lora_name
                 << "' at layer=" << pk.layer_index << " proj=" << pk.proj_name;
      return std::nullopt;
    }
    torch::Tensor A_cpu = ab.first;
    torch::Tensor B_cpu = ab.second;

    // Store only this rank's local TP shard when the model supplied a shard
    // plan. The wrappers' forward-time slicers are guarded by
    // `full_size > local_size`, so a pre-sharded tensor is left untouched.
    const auto shard_it = shard_cfg.proj_shards.find(pk.proj_name);
    if (shard_it != shard_cfg.proj_shards.end()) {
      const auto& shard = shard_it->second;
      if (shard.shard_a) {
        if (shard.in_local > 0 && shard.in_full == A_cpu.size(1) &&
            tp.tp_size > 0 && shard.in_local * tp.tp_size == shard.in_full) {
          A_cpu = A_cpu
                      .narrow(1,
                              static_cast<int64_t>(tp.tp_rank) * shard.in_local,
                              shard.in_local)
                      .contiguous();
          sharded_projs.insert(pk.proj_name);
        } else {
          LOG(WARNING) << "[LoRARuntime] per-proj A shard skipped for '"
                       << lora_name << "' proj=" << pk.proj_name
                       << " (adapter in_dim=" << A_cpu.size(1)
                       << " plan in_full=" << shard.in_full
                       << " in_local=" << shard.in_local << ")";
        }
      }
      if (shard.shard_b) {
        if (shard.out_local > 0 && shard.out_full == B_cpu.size(0) &&
            shard.b_num_shards > 0 && shard.b_shard_index >= 0 &&
            shard.b_shard_index < shard.b_num_shards) {
          B_cpu = B_cpu
                      .narrow(0,
                              static_cast<int64_t>(shard.b_shard_index) *
                                  shard.out_local,
                              shard.out_local)
                      .contiguous();
          sharded_projs.insert(pk.proj_name);
        } else {
          LOG(WARNING) << "[LoRARuntime] per-proj B shard skipped for '"
                       << lora_name << "' proj=" << pk.proj_name
                       << " (adapter out_dim=" << B_cpu.size(0)
                       << " plan out_full=" << shard.out_full
                       << " out_local=" << shard.out_local << ")";
        }
      }
    }

    // .to(device, dtype)
    torch::Tensor A_dev, B_dev;
    try {
      A_dev = A_cpu.to(device, dtype).contiguous();
      B_dev = B_cpu.to(device, dtype).contiguous();
    } catch (const std::exception& e) {
      LOG(ERROR) << "[LoRARuntime] per-proj .to(device) failed for '"
                 << lora_name << "' key=layers." << pk.layer_index << "."
                 << pk.proj_name << ": " << e.what();
      return std::nullopt;
    }

    if (logged_shapes.insert(pk.proj_name).second) {
      LOG(INFO) << "[LoRARuntime] per-proj shape proj=" << pk.proj_name
                << " A=" << A_dev.sizes() << " B=" << B_dev.sizes();
    }

    ProjDelta pd;
    pd.A = A_dev;
    pd.B = B_dev;
    pd.scaling = adapter_opt->scaling;
    pd.r = adapter_opt->r;
    per_proj.emplace(pk, std::move(pd));
    ++installed;
  }

  if (per_proj.empty()) {
    LOG(ERROR) << "[LoRARuntime] no usable per-proj weights for '" << lora_name
               << "'";
    return std::nullopt;
  }

  // Coverage summary: make it obvious which (layer, proj) slots the adapter
  // actually installed. An adapter can legitimately target only a subset
  // (e.g. attention-only, or only the gate half of a fused gate_up), so this
  // is informational rather than fatal. A projection outside the known set is
  // fatal-free but loud: no wrapper in this build can consume it.
  std::map<std::string, int32_t> proj_counts;
  std::set<int32_t> coverage_layers;
  for (const auto& [pk, pd] : per_proj) {
    ++proj_counts[pk.proj_name];
    coverage_layers.insert(pk.layer_index);
  }
  std::string coverage;
  for (const auto& [proj, count] : proj_counts) {
    coverage += " ";
    coverage += proj;
    coverage += "=";
    coverage += std::to_string(count);
    if (!is_known_lora_proj(proj)) {
      LOG(WARNING) << "[LoRARuntime] adapter '" << lora_name
                   << "' targets projection '" << proj
                   << "' which has no LoRA consumer in this build; its "
                      "delta will never be applied.";
    }
  }
  std::string sharded;
  for (const auto& proj : sharded_projs) {
    sharded += " ";
    sharded += proj;
  }
  LOG(INFO) << "[LoRARuntime] coverage adapter='" << lora_name
            << "' layers=" << coverage_layers.size() << coverage
            << " tp=" << tp.tp_size << "/" << tp.tp_rank
            << " sharded=" << (sharded.empty() ? "none" : sharded);

  // Validate the layer range before publishing the name. Registering first and
  // bailing out afterwards would leave a registry entry with no snapshot slot
  // (a name that can never resolve), which is exactly the leak this install
  // must avoid.
  int32_t max_layer = -1;
  for (const auto& [pk, pd] : per_proj) {
    max_layer = std::max(max_layer, pk.layer_index);
  }
  if (max_layer > kMaxLoraLayerIndex) {
    LOG(ERROR) << "[LoRARuntime] adapter '" << lora_name
               << "' has layer_index=" << max_layer
               << " above the supported maximum " << kMaxLoraLayerIndex;
    return std::nullopt;
  }

  // Publish the name only after every requested projection is materialized.
  const auto id_opt = registry_.register_adapter(req);
  if (!id_opt) return std::nullopt;
  const uint64_t int_id = *id_opt;

  // Build the immutable per-adapter slot and publish it atomically. Copying
  // the ProjDelta handles is cheap (refcount bump) and keeps `per_proj`
  // available for the AscendC registration below.
  AdapterSlot adapter_slot;
  adapter_slot.int_id = int_id;
  adapter_slot.layers.resize(static_cast<size_t>(max_layer + 1));
  for (const auto& [pk, pd] : per_proj) {
    const ProjId proj = proj_id_from_name(pk.proj_name);
    if (proj == ProjId::kCount) {
      continue;
    }
    adapter_slot.layers[static_cast<size_t>(pk.layer_index)]
                       [static_cast<size_t>(proj)] = pd;
  }
  {
    std::lock_guard g(materialise_mu_);
    auto current =
        std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
    if (current == nullptr) {
      current = std::make_shared<StoreSnapshot>();
    }
    auto next = std::make_shared<StoreSnapshot>(*current);
    const uint32_t slot_index = static_cast<uint32_t>(next->slots.size());
    next->slots.push_back(std::move(adapter_slot));
    if (next->int_id_to_slot.size() <= int_id) {
      next->int_id_to_slot.resize(static_cast<size_t>(int_id + 1),
                                  StoreSnapshot::kInvalidSlot);
    }
    next->int_id_to_slot[int_id] = slot_index;
    std::shared_ptr<const StoreSnapshot> published = std::move(next);
    std::atomic_store_explicit(
        &snapshot_, std::move(published), std::memory_order_release);
  }
#if defined(USE_NPU)
  // Publish the adapter into the kernel-side slab so the AscendC slow path can
  // dispatch it. Registration failure (bucket full, shape mismatch) is not
  // fatal: the wrappers check AscendCLoRAStorage::has_adapter() on the host
  // side and take the ATen fallback for that adapter. A partial registration
  // is rolled back as a whole so the adapter is never half-dispatchable.
  if (std::getenv("USE_ASCENDC_LORA") != nullptr &&
      std::getenv("DISABLE_ASCENDC_SPRINT_GAMMA") == nullptr) {
    auto& storage = AscendCLoRAStorage::instance();
    bool registered_all = true;
    for (const auto& [key, pd] : per_proj) {
      if (storage.register_adapter(
              int_id, key.layer_index, key.proj_name, pd.A, pd.B, pd.scaling) <
          0) {
        registered_all = false;
        break;
      }
    }
    if (!registered_all) {
      storage.unregister_adapter(int_id);
      LOG(WARNING) << "[LoRARuntime] AscendC registration incomplete for id="
                   << int_id << "; the adapter stays on the ATen path";
    }
  }
#endif
  LOG(INFO) << "[LoRARuntime] installed per-proj adapter '" << lora_name
            << "' id=" << int_id << " slots=" << installed
            << " r=" << adapter_opt->r << " scaling=" << adapter_opt->scaling;
  // Adapter is now active on device.
  LoRAMetrics::instance().set_state(int_id, 1);
  LoRAMetrics::instance().set_device_slots(int_id, installed);
  return int_id;
}

const LoRARuntime::ProjDelta* LoRARuntime::find_per_proj_delta(
    const StoreSnapshot& snapshot,
    uint64_t int_id,
    int32_t layer_index,
    ProjId proj) {
  if (int_id == 0 || layer_index < 0 || proj == ProjId::kCount) {
    return nullptr;
  }
  if (int_id >= snapshot.int_id_to_slot.size()) {
    return nullptr;
  }
  const uint32_t slot_index = snapshot.int_id_to_slot[int_id];
  if (slot_index == StoreSnapshot::kInvalidSlot ||
      slot_index >= snapshot.slots.size()) {
    return nullptr;
  }
  const AdapterSlot& slot = snapshot.slots[slot_index];
  if (static_cast<size_t>(layer_index) >= slot.layers.size()) {
    return nullptr;
  }
  const auto& delta =
      slot.layers[static_cast<size_t>(layer_index)][static_cast<size_t>(proj)];
  return delta.has_value() ? &*delta : nullptr;
}

std::optional<LoRARuntime::ProjDelta> LoRARuntime::get_per_proj_delta(
    uint64_t int_id,
    int32_t layer_index,
    ProjId proj) {
  const auto snapshot = LoRARuntime::snapshot();
  if (snapshot == nullptr) {
    return std::nullopt;
  }
  const ProjDelta* delta =
      find_per_proj_delta(*snapshot, int_id, layer_index, proj);
  if (delta == nullptr) {
    return std::nullopt;
  }
  return *delta;
}

// ---------------------------------------------------------------------
// MoE expert LoRA install path.
// ---------------------------------------------------------------------
//
// Parses adapter tensors keyed like
//    layers.{L}.mlp.experts.{E}.{proj}#A or #B
// (proj in {gate_proj, up_proj, down_proj}), stacks them across E into
// 3D tensors laid out to match fused_moe.cpp's group_gemm inputs after
// its lazy [E, out, in] -> [E, in, out] transpose, applies TP shard on
// out_dim for gate/up B and in_dim for down A, moves to device, and
// stores in moe_expert_lora_pool_.
//
// Only this rank's experts (start_expert_id .. start_expert_id +
// num_experts_per_rank) are kept. Other experts' A/B tensors are
// dropped after materialize.

namespace {

// Parse "layers.{L}.mlp.experts.{E}.{proj}#{A|B}" into (L, E, proj, is_a).
// Returns nullopt for non-expert keys.
struct MoeKey {
  int32_t layer_index;
  int32_t expert_index;
  std::string proj;
  bool is_a;
};

std::optional<MoeKey> parse_moe_expert_key(const std::string& canon) {
  if (canon.size() < 2) return std::nullopt;
  const std::string tail = canon.substr(canon.size() - 2);
  if (tail != "#A" && tail != "#B") return std::nullopt;
  const bool is_a = (tail == "#A");
  const std::string prefix = canon.substr(0, canon.size() - 2);

  // Strip optional "model." / "model.language_model." / "language_model."
  // leader (VL / hybrid models add these).
  std::string p = prefix;
  if (p.rfind("model.language_model.layers.", 0) == 0) {
    p = p.substr(std::string("model.language_model.").size());
  } else if (p.rfind("language_model.layers.", 0) == 0) {
    p = p.substr(std::string("language_model.").size());
  } else if (p.rfind("model.layers.", 0) == 0) {
    p = p.substr(std::string("model.").size());
  }
  if (p.rfind("layers.", 0) != 0) return std::nullopt;
  p = p.substr(std::string("layers.").size());  // "{L}.mlp.experts.{E}.{proj}"

  auto dot1 = p.find('.');
  if (dot1 == std::string::npos) return std::nullopt;
  int32_t layer;
  if (!util::parse_int32_prefix(p.substr(0, dot1), layer)) {
    return std::nullopt;
  }
  const std::string rest = p.substr(dot1 + 1);  // "mlp.experts.{E}.{proj}"

  // We require the exact "mlp.experts." prefix. Some adapters may use
  // "mlp.experts." vs "mlp.experts_" depending on training toolchain;
  // the mainline PEFT format uses the former.
  const std::string kExpertsPrefix = "mlp.experts.";
  if (rest.rfind(kExpertsPrefix, 0) != 0) return std::nullopt;
  const std::string rest2 = rest.substr(kExpertsPrefix.size());  // "{E}.{proj}"

  auto dot2 = rest2.find('.');
  if (dot2 == std::string::npos) return std::nullopt;
  int32_t expert;
  if (!util::parse_int32_prefix(rest2.substr(0, dot2), expert)) {
    return std::nullopt;
  }
  const std::string proj = rest2.substr(dot2 + 1);
  if (proj != "gate_proj" && proj != "up_proj" && proj != "down_proj") {
    return std::nullopt;
  }

  return MoeKey{layer, expert, proj, is_a};
}

}  // namespace

std::optional<uint64_t> LoRARuntime::install_static_adapter_on_moe_experts(
    const std::string& lora_name,
    const std::string& lora_path,
    const std::string& base_model_name,
    torch::Device device,
    torch::ScalarType dtype,
    TPInfo tp,
    int32_t dp_size,
    int32_t num_experts_total,
    int32_t num_experts_per_rank,
    int32_t start_expert_id,
    int32_t intermediate_size,
    uint64_t forced_int_id,
    bool* rejected,
    bool* had_expert_tensors) {
  if (!enabled()) {
    LOG(ERROR) << "[LoRARuntime] not enabled; refuse MoE install '" << lora_name
               << "'";
    return std::nullopt;
  }
  if (!loader_) {
    LOG(ERROR) << "[LoRARuntime] loader not initialised";
    return std::nullopt;
  }

  LoRARequest req{
      lora_name, /*int_id=*/forced_int_id, lora_path, base_model_name};
  auto adapter_opt = loader_->load(req);
  if (!adapter_opt) return std::nullopt;

  // Resolve an existing binding outside materialise_mu_ (the registry's
  // final-removal callback takes the opposite lock order). A name that already
  // has experts is an idempotent re-install; a name registered only by the
  // dense half continues below and reuses the same id.
  const auto existing = registry_.lookup(lora_name);
  if (existing.has_value()) {
    std::lock_guard g(materialise_mu_);
    if (moe_expert_lora_pool_.count(existing->lora_int_id) > 0) {
      LOG(INFO) << "[LoRARuntime] MoE install: idempotent skip '" << lora_name
                << "' id=" << existing->lora_int_id << " (already installed)";
      if (had_expert_tensors != nullptr) *had_expert_tensors = true;
      return existing->lora_int_id;
    }
  }

  // Bucket adapter tensors by (layer, proj) -> vec<expert_idx, is_a, tensor>.
  struct Slot {
    int32_t expert_index = -1;
    bool is_a = false;
    torch::Tensor tensor;
  };
  std::unordered_map<
      int32_t /*layer*/,
      std::unordered_map<std::string /*proj*/, std::vector<Slot>>>
      by_layer_proj;

  int32_t total_expert_tensors = 0;
  int64_t local_bytes = 0;
  for (const auto& [key, tensor] : adapter_opt->tensors) {
    auto parsed = parse_moe_expert_key(key);
    if (!parsed) continue;
    ++total_expert_tensors;
    // Keep only this rank's experts.
    if (parsed->expert_index < start_expert_id ||
        parsed->expert_index >= start_expert_id + num_experts_per_rank) {
      continue;
    }
    local_bytes += tensor.numel() * tensor.element_size();
    Slot slot{parsed->expert_index, parsed->is_a, tensor};
    by_layer_proj[parsed->layer_index][parsed->proj].push_back(std::move(slot));
  }
  if (had_expert_tensors != nullptr) {
    *had_expert_tensors = total_expert_tensors > 0;
  }

  // FusedMoE gathers hidden states across the data-parallel group before the
  // routed-expert path, but the LoRA frame only carries this rank's per-token
  // adapter ids. Applying a rank-local adapter to the gathered tokens would
  // adapt other ranks' requests, so refuse expert adapters outright on DP>1
  // deployments instead of producing silently wrong outputs.
  if (moe_expert_load_rejected_for_dp(dp_size, total_expert_tensors)) {
    LOG(ERROR) << "[LoRARuntime] refusing MoE expert adapter '" << lora_name
               << "': routed-expert LoRA is not supported with dp_size="
               << dp_size
               << " (FusedMoE gathers DP tokens but adapter ids are rank-"
                  "local); use dp_size=1 or an attention-only adapter";
    if (rejected != nullptr) *rejected = true;
    return std::nullopt;
  }

  if (by_layer_proj.empty()) {
    // Distinguish a legitimate empty (the adapter carries no expert tensors at
    // all -- e.g. an attn-only adapter that was routed here) from a real
    // failure (the adapter HAS expert tensors but none landed in this rank's
    // expert range while this rank is supposed to own some). The latter is a
    // mis-configured expert range: returning success would leave this rank's
    // MoE experts silently running on base weights with no signal for the
    // caller to roll back.
    if (total_expert_tensors > 0 && num_experts_per_rank > 0) {
      LOG(ERROR) << "[LoRARuntime] MoE install '" << lora_name
                 << "': adapter has " << total_expert_tensors
                 << " expert tensors but none matched this rank's range "
                 << "(start_expert_id=" << start_expert_id
                 << " num_per_rank=" << num_experts_per_rank
                 << "); refusing to report success for an unloaded rank";
      return std::nullopt;
    }
    // No expert tensors at all: this is not an expert install. Return
    // nullopt without registering anything so a dense install that failed
    // earlier (e.g. a full device pool) cannot be masked by a phantom
    // success here.
    LOG(INFO) << "[LoRARuntime] MoE install '" << lora_name
              << "': no experts.* tensors matched this rank (start_expert_id="
              << start_expert_id << " num_per_rank=" << num_experts_per_rank
              << " total_expert_tensors_seen=" << total_expert_tensors << ")";
    return std::nullopt;
  }

  // Reachability: every (layer, proj) with local expert tensors must have a
  // routed-expert consumer registered by the model ctor. A model that has not
  // registered an expert plan is reported loudly but not rejected, matching
  // the dense/shared path.
  if (!has_expert_consumer_plan()) {
    if (!FLAGS_lora_allow_partial_consumers) {
      LOG(ERROR) << "[LoRARuntime] refusing MoE expert adapter '" << lora_name
                 << "': model registered no routed-expert consumers, so its "
                    "expert deltas would never apply (pass "
                    "--lora_allow_partial_consumers=true to override)";
      if (rejected != nullptr) *rejected = true;
      return std::nullopt;
    }
    LOG(WARNING) << "[LoRARuntime] model registered no routed-expert "
                    "consumers; loading MoE expert adapter '"
                 << lora_name << "' anyway (override)";
  } else {
    std::vector<std::string> missing;
    for (const auto& [layer, projs] : by_layer_proj) {
      for (const auto& [proj, slots] : projs) {
        const ProjId pid = proj_id_from_name(proj);
        if (pid == ProjId::kCount || !has_expert_consumer(layer, pid)) {
          missing.push_back("layers." + std::to_string(layer) +
                            ".mlp.experts." + proj);
        }
      }
    }
    if (!missing.empty()) {
      constexpr size_t kMaxListed = 8;
      std::string listed;
      for (size_t i = 0; i < missing.size() && i < kMaxListed; ++i) {
        if (!listed.empty()) listed += ",";
        listed += missing[i];
      }
      if (missing.size() > kMaxListed) listed += ",...";
      if (!FLAGS_lora_allow_partial_consumers) {
        LOG(ERROR) << "[LoRARuntime] refusing MoE expert adapter '" << lora_name
                   << "': " << missing.size()
                   << " (layer, proj) pair(s) have no routed-expert consumer: "
                   << listed;
        if (rejected != nullptr) *rejected = true;
        return std::nullopt;
      }
      LOG(WARNING) << "[LoRARuntime] MoE expert adapter '" << lora_name
                   << "' has " << missing.size()
                   << " (layer, proj) pair(s) without a routed-expert "
                      "consumer: "
                   << listed
                   << "; loading anyway (lora_allow_partial_consumers=true)";
    }
  }

  // Admission ceiling: sum this rank's kept expert tensors before any device
  // copy. M0 sizing:
  //   layers x experts_per_rank x 3 x (hidden + intermediate/tp) x r x 2B.
  if (local_bytes > FLAGS_lora_moe_expert_max_bytes_per_rank) {
    LOG(ERROR)
        << "[LoRARuntime] refusing MoE expert adapter '" << lora_name
        << "': " << local_bytes
        << " bytes per rank exceeds --lora_moe_expert_max_bytes_per_rank="
        << FLAGS_lora_moe_expert_max_bytes_per_rank
        << "; shard with EP or reduce rank/coverage";
    if (rejected != nullptr) *rejected = true;
    return std::nullopt;
  }

  // Distinct-adapter quota. Expert-only adapters live only in
  // moe_expert_lora_pool_, so this installer must enforce max_loras too;
  // otherwise an expert-only load bypasses the dense pool's budget. A name
  // that already has a registry entry is the same adapter (dense half or a
  // retry), not a new distinct adapter, so it is exempt.
  if (!existing.has_value() && config_.max_loras > 0) {
    std::lock_guard g(materialise_mu_);
    const auto snapshot =
        std::atomic_load_explicit(&snapshot_, std::memory_order_acquire);
    std::set<uint64_t> dense_ids;
    if (snapshot != nullptr) {
      for (const auto& slot : snapshot->slots) {
        dense_ids.insert(slot.int_id);
      }
    }
    std::set<uint64_t> expert_ids;
    for (const auto& entry : moe_expert_lora_pool_) {
      expert_ids.insert(entry.first);
    }
    if (exceeds_install_budget(dense_ids, expert_ids, config_.max_loras)) {
      LOG(ERROR) << "[LoRARuntime] device LoRA pool is full (max_loras="
                 << config_.max_loras << ", dense=" << dense_ids.size()
                 << ", expert=" << expert_ids.size()
                 << "); refusing MoE expert load '" << lora_name
                 << "' until an adapter is unloaded.";
      if (rejected != nullptr) *rejected = true;
      return std::nullopt;
    }
  }

  const int32_t r = adapter_opt->r;
  const float scaling = adapter_opt->scaling;
  const int32_t tp_world = std::max(1, tp.tp_size);
  const int32_t tp_rank = std::max(0, tp.tp_rank);
  const int32_t local_intermediate = intermediate_size / tp_world;

  // A slot whose expert-tensor count does not match this rank's quota is a
  // real partial load, not something to silently drop. stack_experts flips
  // this flag; after the layer loop we refuse the whole install (nullopt) so
  // the caller rolls back instead of registering an adapter whose MoE experts
  // are half-materialised.
  bool slot_count_mismatch = false;
  // Set when any projection's H2D copy throws. The per-projection catch below
  // clears that projection, but a layer whose other projections succeeded
  // must still abort the whole install: publishing it would report success
  // while part of the expert delta is silently missing.
  bool device_copy_failed = false;

  auto stack_experts = [&](const std::vector<Slot>& slots,
                           bool is_a) -> torch::Tensor {
    // Build a map expert_index -> tensor, ordered by expert_index within
    // this rank (we already filtered to this rank's expert range).
    std::vector<Slot> filtered;
    for (const auto& s : slots) {
      if (s.is_a != is_a) continue;
      filtered.push_back(s);
    }
    if (filtered.empty()) return torch::Tensor();
    std::sort(
        filtered.begin(), filtered.end(), [](const Slot& a, const Slot& b) {
          return a.expert_index < b.expert_index;
        });
    if (static_cast<int32_t>(filtered.size()) != num_experts_per_rank) {
      LOG(ERROR) << "[LoRARuntime] MoE install '" << lora_name << "': got "
                 << filtered.size()
                 << " expert tensors for a slot but expected "
                 << num_experts_per_rank << " (is_a=" << is_a
                 << "); partial expert load, refusing the whole install";
      slot_count_mismatch = true;
      return torch::Tensor();
    }
    std::vector<torch::Tensor> tensors;
    tensors.reserve(filtered.size());
    for (auto& s : filtered) tensors.push_back(s.tensor);
    // Stack across expert dim -> [E_per_rank, ...].
    return torch::stack(tensors, /*dim=*/0);
  };

  int32_t layers_installed = 0;
  int32_t layers_skipped = 0;
  std::unordered_map<int32_t, MoeExpertDelta> pool_layers;

  for (auto& [layer, projs] : by_layer_proj) {
    MoeExpertDelta med;
    med.r = r;
    med.scaling = scaling;

    // gate_proj.
    if (auto it = projs.find("gate_proj"); it != projs.end()) {
      auto A_stacked = stack_experts(it->second, /*is_a=*/true);
      auto B_stacked = stack_experts(it->second, /*is_a=*/false);
      if (A_stacked.defined() && B_stacked.defined()) {
        // PEFT layout kept end to end: A [E, r, hidden], B [E, out_local, r].
        // The grouped consumer gathers A/B per expanded token and treats them
        // as [r, in] and [out, r] respectively.
        auto B_shard = B_stacked
                           .slice(1,
                                  tp_rank * local_intermediate,
                                  (tp_rank + 1) * local_intermediate)
                           .contiguous();
        try {
          med.A_gate = A_stacked.to(device, dtype).contiguous();
          med.B_gate = B_shard.to(device, dtype).contiguous();
        } catch (const std::exception& e) {
          LOG(ERROR) << "[LoRARuntime] MoE .to(device) gate_proj L=" << layer
                     << ": " << e.what();
          device_copy_failed = true;
          med.A_gate = torch::Tensor();
          med.B_gate = torch::Tensor();
        }
      }
    }

    // up_proj.
    if (auto it = projs.find("up_proj"); it != projs.end()) {
      auto A_stacked = stack_experts(it->second, /*is_a=*/true);
      auto B_stacked = stack_experts(it->second, /*is_a=*/false);
      if (A_stacked.defined() && B_stacked.defined()) {
        // PEFT layout: A [E, r, hidden], B [E, out_local, r].
        auto B_shard = B_stacked
                           .slice(1,
                                  tp_rank * local_intermediate,
                                  (tp_rank + 1) * local_intermediate)
                           .contiguous();
        try {
          med.A_up = A_stacked.to(device, dtype).contiguous();
          med.B_up = B_shard.to(device, dtype).contiguous();
        } catch (const std::exception& e) {
          LOG(ERROR) << "[LoRARuntime] MoE .to(device) up_proj L=" << layer
                     << ": " << e.what();
          device_copy_failed = true;
          med.A_up = torch::Tensor();
          med.B_up = torch::Tensor();
        }
      }
    }

    // down_proj.
    if (auto it = projs.find("down_proj"); it != projs.end()) {
      auto A_stacked = stack_experts(it->second, /*is_a=*/true);
      auto B_stacked = stack_experts(it->second, /*is_a=*/false);
      if (A_stacked.defined() && B_stacked.defined()) {
        // PEFT layout: A [E, r, inter_full] sliced on the in-dim to
        // [E, r, inter_local]; B stays [E, hidden, r].
        auto A_shard = A_stacked
                           .slice(2,
                                  tp_rank * local_intermediate,
                                  (tp_rank + 1) * local_intermediate)
                           .contiguous();
        try {
          med.A_down = A_shard.to(device, dtype).contiguous();
          med.B_down = B_stacked.to(device, dtype).contiguous();
        } catch (const std::exception& e) {
          LOG(ERROR) << "[LoRARuntime] MoE .to(device) down_proj L=" << layer
                     << ": " << e.what();
          device_copy_failed = true;
          med.A_down = torch::Tensor();
          med.B_down = torch::Tensor();
        }
      }
    }

    // Only keep the layer if at least one proj is defined.
    if (med.A_gate.defined() || med.A_up.defined() || med.A_down.defined()) {
      pool_layers.emplace(layer, std::move(med));
      ++layers_installed;
    } else {
      ++layers_skipped;
    }
  }

  // A partial expert load (a slot with the wrong tensor count, or a failed
  // H2D copy on any projection) must not register as a successful adapter.
  // Refuse before touching the pool so the caller's rollback path runs instead
  // of silently serving half-materialised MoE experts on base weights.
  if (slot_count_mismatch || device_copy_failed) {
    LOG(ERROR) << "[LoRARuntime] MoE install '" << lora_name
               << "' aborted: "
               << (slot_count_mismatch ? "expert tensor count mismatch"
                                       : "device copy failed")
               << " on at least one slot (see earlier ERROR)";
    return std::nullopt;
  }

  // Register only after every admission, coverage and device check passed: a
  // failed install must not leave a name->id binding behind. A retry would
  // otherwise reuse the worker's stale id while the API allocates a fresh one.
  const auto id_opt = registry_.register_adapter(req);
  if (!id_opt) {
    LOG(ERROR) << "[LoRARuntime] MoE install: register failed for '"
               << lora_name << "'";
    return std::nullopt;
  }
  const uint64_t int_id = *id_opt;

  {
    std::lock_guard g(materialise_mu_);
    moe_expert_lora_pool_[int_id] = std::move(pool_layers);
    publish_moe_snapshot_locked();
  }
  LOG(INFO) << "[LoRARuntime] installed MoE expert adapter '" << lora_name
            << "' id=" << int_id << " layers=" << layers_installed
            << " skipped=" << layers_skipped << " r=" << r
            << " scaling=" << scaling << " E_per_rank=" << num_experts_per_rank
            << " tensors=" << total_expert_tensors
            << " bytes_per_rank=" << local_bytes
            << " start_expert=" << start_expert_id
            << " intermediate_local=" << local_intermediate
            << " tp=" << tp_world;
  return int_id;
}

std::optional<LoRARuntime::MoeExpertDelta> LoRARuntime::get_moe_expert_delta(
    uint64_t int_id,
    int32_t layer_index) {
  if (int_id == 0) return std::nullopt;
  const auto snapshot =
      std::atomic_load_explicit(&moe_snapshot_, std::memory_order_acquire);
  if (snapshot == nullptr) return std::nullopt;
  auto it = snapshot->find(int_id);
  if (it == snapshot->end()) return std::nullopt;
  auto lit = it->second.find(layer_index);
  if (lit == it->second.end()) return std::nullopt;
  // Value copy, no lock: the refcounted tensor handles keep this layer's
  // weights alive even if an unload publishes a snapshot without them.
  return lit->second;
}

std::shared_ptr<const LoRARuntime::MoePoolMap> LoRARuntime::moe_snapshot()
    const {
  return std::atomic_load_explicit(&moe_snapshot_, std::memory_order_acquire);
}

void LoRARuntime::publish_moe_snapshot_locked() {
  std::shared_ptr<const MoePoolMap> next =
      std::make_shared<MoePoolMap>(moe_expert_lora_pool_);
  std::atomic_store_explicit(
      &moe_snapshot_, std::move(next), std::memory_order_release);
}

}  // namespace xllm
