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

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "adapter_loader.h"
#include "lora_config.h"
#include "lora_registry.h"

namespace xllm {

// Stable identifiers for the projections the LoRA wrappers consume. The
// forward path indexes a fixed-size array instead of hashing the PEFT string
// name once per layer per projection.
enum class ProjId : int32_t {
  kQ = 0,
  kK,
  kV,
  kO,
  kGate,
  kUp,
  kDown,
  kCount,
};

constexpr int32_t kProjIdCount = static_cast<int32_t>(ProjId::kCount);

// PEFT target module name -> ProjId. Unknown names map to kCount.
ProjId proj_id_from_name(std::string_view name);

// LoRARuntime is the process-global singleton that ties the LoRA modules
// together for the model forward path: the adapter registry, the per-layer
// routing context, and the device-resident A/B pools.
//
// The forward path calls get_per_proj_delta() for the (int_id, layer, proj)
// it is executing; a null result means the adapter contributes no delta
// there and the layer keeps its base output.
//
// Adapters are installed either from the model ctor (install_static_adapter_*
// on a thread that owns the NPU context) or at runtime through the pinned
// executor thread (load_and_activate_hotswap).
//
// TP shard strategy for a per-proj delta. When TP > 1, A/B are sharded
// according to the xllm Linear the delta hooks into:
//   - ColumnParallelLinear (Q/K/V/gate/up):
//       A [rank, hidden]         replicated on every rank
//       B [hidden/tp, rank]      column-sharded (each rank owns a slice)
//   - RowParallelLinear (o_proj, down_proj):
//       A [rank, hidden/tp]      row-sharded
//       B [hidden, rank]         replicated, delta gets all_reduce'd
//
// The whole-block delta (atb output is already all-reduced back to full
// hidden) uses kReplicated for both A and B: each rank keeps the full tensor
// and computes the same delta locally, so no cross-rank comm is needed.
enum class LoRAShardStrategy {
  kReplicated = 0,     // whole tensor on every rank (current whole-block)
  kColumnSharded = 1,  // dim-shard on last dim (for Column-parallel proj)
  kRowSharded = 2,     // dim-shard on second-to-last (for Row-parallel proj)
};

struct TPInfo {
  int32_t tp_size = 1;
  int32_t tp_rank = 0;
};

// How one PEFT projection maps onto this rank's base Linear. The installer
// uses it to store only the local TP shard instead of the full tensor; the
// wrappers already skip their forward-time slicing when the stored shape is
// already local.
struct ProjShard {
  int64_t in_full = 0;
  int64_t in_local = 0;
  int64_t out_full = 0;
  int64_t out_local = 0;
  bool shard_a = false;  // row-parallel: slice A on its input dim
  bool shard_b = false;  // column-parallel: slice B on its output dim
  int32_t b_shard_index = 0;
  int32_t b_num_shards = 1;
};

class LoRARuntime {
 public:
  static LoRARuntime& instance();
  ~LoRARuntime();

  // One-time init; must be called before any adapter API is used. Copies
  // config by value so later registry / cache modules can inspect it
  // without another lookup.
  void init(const LoRAConfig& config);

  bool enabled() const;

  // Called once by the model (QWen3ModelImpl ctor) so subsequent HTTP
  // calls to /v1/load_lora_adapter know what device / dtype to
  // materialise weights on. Idempotent; last caller wins (single model
  // per engine today).
  void set_model_device_dtype(torch::Device device, torch::ScalarType dtype);

  // Hot-swap install config. Passed from the model ctor so that
  // load_and_activate_hotswap knows whether to run per-proj + moe-experts
  // installers (and with what TP + MoE args) or only per-proj (dense).
  // Idempotent; last caller wins (single model per engine today).
  //
  // ProjShard describes how one PEFT projection maps onto this rank's base
  // Linear. The installer uses it to store only the local TP shard instead of
  // the full tensor; the wrappers already skip their forward-time slicing when
  // the stored shape is already local.
  struct HotswapConfig {
    TPInfo tp;  // TP {world_size, rank}
    // Expert MLP shard: FusedMoE uses moe_tp_group_ when present, else the
    // attention TP group. Under EP these differ (e.g. tp=8, ep=8 -> moe_tp=1),
    // which changes how the expert intermediate dim is sliced.
    TPInfo moe_tp;
    // Data-parallel size. FusedMoE gathers hidden states across DP before the
    // routed-expert path, while the LoRA frame only carries this rank's
    // per-token adapter ids. Expert adapters are refused when dp_size > 1 so a
    // rank never applies its local adapter to another rank's tokens.
    int32_t dp_size = 1;
    bool install_per_proj = true;      // always install per-proj attn/MLP
    bool install_moe_experts = false;  // set true for qwen3_moe
    // Per-projection local-shard plan. Empty means "store the full tensor"
    // and let the wrapper slice at forward time (legacy behaviour).
    std::unordered_map<std::string, ProjShard> proj_shards;
    // MoE args (ignored when install_moe_experts=false)
    int32_t num_experts_total = 0;
    int32_t num_experts_per_rank = 0;
    int32_t start_expert_id = 0;
    int32_t moe_intermediate_size = 0;
  };
  void set_hotswap_config(const HotswapConfig& cfg);

  // Load an adapter from a filesystem path, parse its PEFT files, pick a
  // whole-block A/B pair, cast to the model's dtype, and register it.
  //
  // The tensors stay on CPU here -- the actual device migration happens
  // lazily on the first active_delta() call from the model forward
  // thread, which owns the correct NPU context.
  //
  // The most recently loaded adapter becomes the pending one and will
  // be promoted to active on the next forward.
  std::optional<uint64_t> load_and_activate(const std::string& lora_name,
                                            const std::string& lora_path,
                                            const std::string& base_model_name);

  // Static preload path.
  //
  // Load a PEFT adapter from disk, pick a whole-block A/B pair, cast to
  // the given dtype, .to(device) IN THIS THREAD, register it with the
  // registry, and install it as the currently active adapter with
  // *device-side* tensors. Callable ONLY from a thread with a valid NPU
  // context (in practice: QWen3ModelImpl ctor). If called after
  // model init has completed the .to(device) will crash with
  // aclrtMemcpy 107017 -- see docs/lora_investigation.
  //
  // Distinct from load_and_activate(), which keeps tensors on CPU and
  // defers migration to the forward thread.
  std::optional<uint64_t> install_static_adapter_on_device(
      const std::string& lora_name,
      const std::string& lora_path,
      const std::string& base_model_name,
      torch::Device device,
      torch::ScalarType dtype,
      uint64_t forced_int_id = 0);

  // TP-aware overload. Same as above, but the caller provides tp_size/tp_rank
  // so A/B can be sharded before .to(device). The current whole-block delta
  // path stores the full tensor on every rank (kReplicated); per-proj deltas
  // use the tp info to pick their LoRAShardStrategy.
  std::optional<uint64_t> install_static_adapter_on_device(
      const std::string& lora_name,
      const std::string& lora_path,
      const std::string& base_model_name,
      torch::Device device,
      torch::ScalarType dtype,
      TPInfo tp,
      uint64_t forced_int_id = 0);

  // Unregister the adapter and drop it from the active/pending slots if it is
  // the one currently installed. Returns false when the name is unknown.
  bool unload(const std::string& lora_name);

  // Hot-swap: enqueue a load task to the pinned executor
  // thread which owns the NPU device context. Blocks until the executor
  // completes the install. Returns the assigned int_id, or nullopt on
  // failure. Callable from any thread (HTTP handler etc.).
  //
  // forced_int_id: when > 0, the adapter is registered under exactly this
  // id instead of a locally-allocated one. The API process assigns ids
  // and broadcasts them so the name->id binding is identical on every
  // rank; a mismatch (id already taken by a different adapter) fails
  // loudly instead of silently diverging.
  std::optional<uint64_t> load_and_activate_hotswap(
      const std::string& lora_name,
      const std::string& lora_path,
      const std::string& base_model_name,
      uint64_t forced_int_id = 0);

  LoRARegistry& registry() { return registry_; }
  const LoRARegistry& registry() const { return registry_; }
  const LoRAConfig& config() const { return config_; }

  // Distinct-adapter budget check shared by the dense snapshot and the
  // routed-expert pool. Expert-only adapters do not occupy a dense slot, so
  // both id sets must be unioned before comparing against max_loras; counting
  // dense slots alone lets them bypass the cap. Returns false when
  // max_loras <= 0 (unlimited).
  static bool exceeds_install_budget(const std::set<uint64_t>& dense_ids,
                                     const std::set<uint64_t>& expert_ids,
                                     int32_t max_loras);

  // Routed-expert LoRA is only safe without FusedMoE's DP gather: the gather
  // brings other ranks' tokens into this forward while the LoRA frame only
  // carries local adapter ids. Attention-only adapters are unaffected because
  // they carry no expert tensors.
  static bool moe_expert_load_rejected_for_dp(int32_t dp_size,
                                              int64_t total_expert_tensors);

  // The active whole-block delta tensors. std::nullopt = no adapter, the
  // forward path should just skip its delta step.
  //
  // Note: tensors are populated on CPU by the load path (which typically
  // runs on the API thread, without an NPU context) and lazily migrated
  // to device on the first active_delta() call from the model forward
  // thread (which owns the correct NPU context). This avoids the
  // aclrtMemcpy-invalid-handle failure you hit when a background thread
  // tries to allocate device memory it does not own.
  struct ActiveDelta {
    torch::Tensor A;  // [rank, hidden] (or shard thereof) on model_device
    torch::Tensor B;  // [hidden, rank] (or shard thereof) on model_device
    float scaling;
    std::string name;
    uint64_t int_id;
    // TP shard tag. kReplicated is the whole-block default.
    LoRAShardStrategy shard = LoRAShardStrategy::kReplicated;
    TPInfo tp{};
  };
  std::optional<ActiveDelta> active_delta();

  // Look up the device-resident A/B for a specific adapter by its int_id.
  // Populated by install_static_adapter_on_device on the ctor thread.
  // Returns nullopt if the int_id is not known (base-model request or
  // adapter installed without device weights).
  std::optional<ActiveDelta> get_delta_by_int_id(uint64_t int_id);

  // ---- Per-proj/per-layer delta support ----
  //
  // ProjKey identifies a specific weight in a decoder layer, e.g.
  // (layer=5, proj="q_proj"). PEFT convention: proj is one of
  // {q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj}.
  //
  // ProjDelta holds the device-resident A/B for that specific slot.
  // scaling is per-adapter (alpha/rank, or alpha/sqrt(rank) for rslora).
  struct ProjKey {
    int32_t layer_index;
    std::string proj_name;
    bool operator==(const ProjKey& other) const {
      return layer_index == other.layer_index && proj_name == other.proj_name;
    }
  };
  struct ProjKeyHash {
    size_t operator()(const ProjKey& k) const noexcept {
      return std::hash<int32_t>()(k.layer_index) ^
             (std::hash<std::string>()(k.proj_name) << 1);
    }
  };
  struct ProjDelta {
    torch::Tensor A;  // [rank, in_features]  or shard thereof
    torch::Tensor B;  // [out_features, rank]  or shard thereof
    float scaling = 0.0f;
    int32_t r = 0;
  };

  // One adapter's per-layer deltas. `layers[layer][ProjId]` is the installed
  // A/B for that projection, or nullopt when the adapter did not target it.
  struct AdapterSlot {
    uint64_t int_id = 0;
    std::vector<
        std::array<std::optional<ProjDelta>, static_cast<size_t>(kProjIdCount)>>
        layers;
  };

  // Immutable read-side view. Writers build a new snapshot and publish it
  // atomically; in-flight forwards keep the old shared_ptr (and therefore its
  // refcounted tensors) alive, so unload cannot free a tensor mid-forward.
  struct StoreSnapshot {
    static constexpr uint32_t kInvalidSlot =
        std::numeric_limits<uint32_t>::max();
    std::vector<AdapterSlot> slots;
    // int_id is a small monotonic id assigned by the registry, so a direct
    // vector index is cheaper than a hash lookup on the forward path.
    std::vector<uint32_t> int_id_to_slot;
  };

  // Atomically load the current immutable snapshot. Callers that need more
  // than one projection per forward should hold this shared_ptr once and use
  // find_per_proj_delta() for each lookup, so the snapshot (and its refcounted
  // tensors) stays alive for the whole forward.
  std::shared_ptr<const StoreSnapshot> snapshot() const;

  // Pointer lookup into an already-loaded snapshot. The returned pointer is
  // valid for as long as the caller holds the shared_ptr. Returns nullptr when
  // the adapter/layer/proj has no delta.
  static const ProjDelta* find_per_proj_delta(const StoreSnapshot& snapshot,
                                              uint64_t int_id,
                                              int32_t layer_index,
                                              ProjId proj);

  // ---- Consumer registration (load-time reachability check) ----
  // The model ctor registers every (layer, proj) that this build actually
  // consumes. install_static_adapter_on_device_per_proj then compares the
  // adapter's targets against that plan and refuses adapters whose deltas
  // would never be applied, instead of loading them and silently running
  // base. Registration is idempotent and may run before init().
  void register_consumer(int32_t layer_index, ProjId proj);
  bool has_consumer(int32_t layer_index, ProjId proj) const;
  bool has_consumer_plan() const;

  // Routed-expert consumers are tracked separately from the dense/shared
  // consumers above: an adapter may target experts.{gate,up,down}_proj only
  // for layers whose FusedMoE actually routes tokens through them.
  void register_expert_consumer(int32_t layer_index, ProjId proj);
  bool has_expert_consumer(int32_t layer_index, ProjId proj) const;
  bool has_expert_consumer_plan() const;

  // Materialize every (layer, proj) tensor of the adapter onto device and
  // register in the per-proj pool. Callable only from a thread that owns the
  // NPU context (in practice the model ctor).
  std::optional<uint64_t> install_static_adapter_on_device_per_proj(
      const std::string& lora_name,
      const std::string& lora_path,
      const std::string& base_model_name,
      torch::Device device,
      torch::ScalarType dtype,
      TPInfo tp,
      uint64_t forced_int_id = 0,
      bool* rejected_by_consumer = nullptr);

  // Look up a single per-proj delta by the stable projection id. This is the
  // forward hot path: it reads an immutable snapshot without taking
  // materialise_mu_ and without hashing the projection name.
  //
  // Returns a VALUE copy, not a pointer into the snapshot. The ProjDelta's A/B
  // are refcounted torch::Tensors, so the copy keeps the device storage alive
  // even if a concurrent unload publishes a snapshot that no longer has this
  // adapter.
  std::optional<ProjDelta> get_per_proj_delta(uint64_t int_id,
                                              int32_t layer_index,
                                              ProjId proj);

  // PEFT-name convenience overload for tests and non-hot callers. Unknown
  // names return nullopt; the wrapper hot path uses the ProjId overload.
  std::optional<ProjDelta> get_per_proj_delta(uint64_t int_id,
                                              int32_t layer_index,
                                              const std::string& proj_name) {
    const ProjId proj = proj_id_from_name(proj_name);
    if (proj == ProjId::kCount) {
      return std::nullopt;
    }
    return get_per_proj_delta(int_id, layer_index, proj);
  }

  // ---- MoE expert LoRA ----
  //
  // For MoE models like Qwen3-30B-A3B, adapter safetensors carry per-expert
  // LoRA weights, e.g.
  // base_model.model.model.layers.{L}.mlp.experts.{E}.gate_proj.lora_A.weight
  // These cannot use ProjDelta (single 2D pair per slot) -- we need to stack
  // over the E dim so FusedMoEImpl::forward_expert can consume them via one
  // grouped-gemm call per proj.
  //
  // MoeExpertDelta holds device-resident 3D tensors in PEFT layout, one
  // entry per local expert (sorted by expert index):
  //   A_gate/A_up: [E_per_rank, r, hidden]
  //   B_gate/B_up: [E_per_rank, out_local, r]   (out_local = intermediate/tp)
  //   A_down:      [E_per_rank, r, in_local]    (in_local  = intermediate/tp)
  //   B_down:      [E_per_rank, hidden, r]
  // Empty (undefined) tensor means "adapter did not target that proj".
  struct MoeExpertDelta {
    torch::Tensor A_gate;
    torch::Tensor B_gate;
    torch::Tensor A_up;
    torch::Tensor B_up;
    torch::Tensor A_down;
    torch::Tensor B_down;
    float scaling = 0.0f;
    int32_t r = 0;
  };

  // Materialize an adapter's experts.{E}.{proj} tensors onto device and
  // register in the MoE expert pool. Callable only from a thread that owns
  // the NPU context (in practice the model ctor), the only place where the
  // CPU->NPU .to() is valid.
  //
  // Preconditions: (1) the same adapter has already been installed via
  // install_static_adapter_on_device_per_proj (which parses adapter_config,
  // registers name->int_id, and canonicalises tensor keys); or a fresh
  // adapter with no attention LoRA tensors is being registered by this call.
  //
  // Only the experts.{E}.{proj} keys are consumed here. Attention keys
  // (self_attn.q_proj etc.) are ignored -- the sister call handles them.
  //
  // Fails silently (returns nullopt) if the adapter has zero experts.*
  // tensors. This lets callers install attention-only adapters unchanged.
  //
  // num_experts_total: the base model's total expert count (128 for
  //   Qwen3-30B-A3B). num_experts_per_rank: how many experts this rank owns
  //   (32 when tp=4, ep=1). start_expert_id: this rank's first expert
  //   (rank * num_experts_per_rank when ep=1). intermediate_size: base
  //   model's per-expert intermediate dim (768 for Qwen3-30B-A3B, before
  //   TP shard). tp: as usual.
  std::optional<uint64_t> install_static_adapter_on_moe_experts(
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
      uint64_t forced_int_id = 0,
      bool* rejected = nullptr,
      bool* had_expert_tensors = nullptr);

  // Look up the MoE expert delta for a decoder layer. Called from
  // FusedMoEImpl::forward_expert once per forward per layer. Returns
  // std::nullopt if the adapter has no MoE tensors for this layer (or the
  // adapter id is unknown).
  //
  // Returns a VALUE copy for the same lifetime reason as get_per_proj_delta:
  // the refcounted tensor handles keep the storage alive across a concurrent
  // unload that erases the pool entry.
  using MoePoolMap =
      std::unordered_map<uint64_t, std::unordered_map<int32_t, MoeExpertDelta>>;
  std::optional<MoeExpertDelta> get_moe_expert_delta(uint64_t int_id,
                                                     int32_t layer_index);

  // Lock-free read view of the routed-expert pool. Writers publish a fresh
  // map under materialise_mu_; readers atomic_load without taking that mutex,
  // matching the per-proj StoreSnapshot contract.
  std::shared_ptr<const MoePoolMap> moe_snapshot() const;

 private:
  LoRARuntime() = default;

  // Called with materialise_mu_ held. Picks a plausible A/B pair from the
  // adapter's canonicalised tensor set. Result is CPU-side, dtype-cast to
  // the model dtype but kept off-device.
  bool pick_whole_block_ab(const LoRAAdapter& adapter,
                           torch::ScalarType dtype,
                           torch::Tensor* A_out,
                           torch::Tensor* B_out) const;

  // Pending / not-yet-migrated CPU tensors, seeded by load_and_activate.
  // active_delta() moves these to device on the forward thread.
  struct PendingDelta {
    torch::Tensor A_cpu;
    torch::Tensor B_cpu;
    float scaling;
    std::string name;
    uint64_t int_id;
  };
  std::optional<PendingDelta> pending_;

  mutable std::mutex materialise_mu_;
  LoRAConfig config_;
  LoRARegistry registry_;
  std::unique_ptr<LoRAAdapterLoader> loader_;

  // Recorded by the model at forward-init time so the HTTP handler knows
  // where to place freshly-loaded LoRA tensors. std::nullopt means no
  // model has registered yet.
  std::optional<torch::Device> model_device_;
  std::optional<torch::ScalarType> model_dtype_;

  // Currently-active adapter's device tensors. Guarded by materialise_mu_.
  std::optional<ActiveDelta> active_;

  // Hot-swap: pinned executor thread + task queue.
  struct LoadTask {
    std::string name;
    std::string path;
    std::string base_model_name;
    // > 0: register under exactly this API-assigned id (see
    // load_and_activate_hotswap). 0: allocate locally.
    uint64_t forced_int_id = 0;
    std::promise<std::optional<uint64_t>> result;
  };
  std::mutex task_mu_;
  std::condition_variable task_cv_;
  std::queue<LoadTask> task_queue_;
  std::atomic<bool> executor_stop_{false};
  std::thread executor_thread_;
  // Test-and-set under concurrency: written in set_model_device_dtype, read in
  // load_and_activate_hotswap. A plain bool there is a data race that could
  // spawn two executor threads.
  std::atomic<bool> executor_started_{false};
  // Set by executor_loop when it cannot start (e.g. aclrtSetDevice fails) and
  // exits. load_and_activate_hotswap checks it before enqueuing so callers
  // fail fast with nullopt instead of blocking forever on a promise no live
  // consumer will ever fulfil.
  std::atomic<bool> executor_failed_{false};

  // Hot-swap install config. Guarded by materialise_mu_ (writes
  // are rare from model ctor; reads from executor_loop task pickup).
  HotswapConfig hotswap_config_{};
  bool hotswap_config_set_ = false;

  void executor_loop(int32_t device_index, torch::ScalarType dtype);

  // Remove an adapter from the published snapshot. Caller must hold
  // materialise_mu_. Builds a new snapshot (copying the remaining slots) and
  // atomically publishes it, so readers never observe a partially removed
  // adapter.
  void remove_from_snapshot_locked(uint64_t int_id);

  // int_id -> device-resident A/B/scaling.
  // Written by install_static_adapter_on_device from ctor thread.
  // Read by get_delta_by_int_id from forward thread. Guarded by
  // materialise_mu_.
  std::unordered_map<uint64_t, ActiveDelta> device_pool_;

  // Per-proj device weights, published as an immutable snapshot. Writers hold
  // materialise_mu_; readers use atomic_load on the shared_ptr and never take
  // that mutex.
  std::shared_ptr<const StoreSnapshot> snapshot_;

  // MoE expert LoRA pool. int_id -> (layer_index -> MoeExpertDelta).
  // Populated by install_static_adapter_on_moe_experts at ctor time. Read by
  // get_moe_expert_delta from FusedMoEImpl::forward. Guarded by
  // materialise_mu_.
  MoePoolMap moe_expert_lora_pool_;

  // Immutable copy of the pool, published after every write (install /
  // unload). The inline forward path atomic_loads this instead of taking
  // materialise_mu_. In-flight forwards keep the old snapshot (and its
  // refcounted tensors) alive across a concurrent unload.
  std::shared_ptr<const MoePoolMap> moe_snapshot_;

  // Rebuild and publish moe_snapshot_ from moe_expert_lora_pool_. Caller must
  // hold materialise_mu_.
  void publish_moe_snapshot_locked();

  // Per-layer bitmask of ProjId values with a real consumer in this build.
  // Written by the model ctor (register_consumer) and read by the installer;
  // consumer_mu_ guards all three fields. Kept separate from materialise_mu_
  // so registration never participates in the install/unload lock order.
  mutable std::mutex consumer_mu_;
  std::vector<uint32_t> consumer_mask_;
  bool consumer_plan_set_ = false;
  // Same layout for routed-expert consumers. Guarded by consumer_mu_.
  std::vector<uint32_t> expert_consumer_mask_;
  bool expert_consumer_plan_set_ = false;
};

}  // namespace xllm
