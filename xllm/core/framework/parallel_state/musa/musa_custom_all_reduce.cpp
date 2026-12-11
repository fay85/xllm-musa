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
#include <cstdlib>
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
thread_local bool g_capturing_verify_graph = false;
constexpr bool supported_verify_graph_tp_size(int32_t world_size) {
  return world_size == 2 || world_size == 4;
}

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
                   int64_t registered_buffer_size,
                   bool pre_registered_graph_buffer = false) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_custom_ar::all_reduce", "")
                       .typed<void(int64_t,
                                   torch::Tensor&,
                                   torch::Tensor&,
                                   int64_t,
                                   int64_t,
                                   bool)>();
  op.call(custom_ar_handle,
          input,
          output,
          registered_buffer,
          registered_buffer_size,
          pre_registered_graph_buffer);
}

void op_dispose(int64_t custom_ar_handle) {
  static auto op = c10::Dispatcher::singleton()
                       .findSchemaOrThrow("_C_custom_ar::dispose", "")
                       .typed<void(int64_t)>();
  op.call(custom_ar_handle);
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

std::optional<torch::Tensor> musa_get_tp_custom_allreduce_input_buffer(
    ProcessGroup* process_group,
    torch::IntArrayRef sizes,
    torch::ScalarType dtype) {
  ProcessGroupImpl* musa_process_group =
      dynamic_cast<ProcessGroupImpl*>(process_group);
  if (musa_process_group == nullptr) {
    return std::nullopt;
  }
  return musa_process_group->get_tp_custom_allreduce_input_buffer(sizes, dtype);
}

ScopedMusaVerifyGraphCustomAllReduce::ScopedMusaVerifyGraphCustomAllReduce(
    bool is_verify_graph)
    : previous_(g_capturing_verify_graph) {
  g_capturing_verify_graph = is_verify_graph;
}

ScopedMusaVerifyGraphCustomAllReduce::~ScopedMusaVerifyGraphCustomAllReduce() {
  g_capturing_verify_graph = previous_;
}

struct MusaCustomAllReduce::VerifyGraphBuffers {
  int64_t handle = 0;
  std::vector<int64_t> signals;
  std::vector<int64_t> staging;
  torch::Tensor rank_data;
};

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
  if (group_name_ == "tp_group" && enable_tp_allreduce_ &&
      supported_verify_graph_tp_size(world_size_)) {
    tp_eager_max_bytes_ = 4 * 1024 * 1024;
    if (const char* env_max =
            std::getenv("XLLM_MUSA_TP_CUSTOM_AR_EAGER_MAX_BYTES")) {
      char* end = nullptr;
      const long long parsed = std::strtoll(env_max, &end, 10);
      CHECK(end != env_max && *end == '\0' && parsed >= 0)
          << "Invalid XLLM_MUSA_TP_CUSTOM_AR_EAGER_MAX_BYTES: " << env_max;
      tp_eager_max_bytes_ = static_cast<int64_t>(parsed);
    }
  } else {
    tp_eager_max_bytes_ = max_size_bytes_;
  }
  if (group_name_ == "tp_group" && world_size_ > 1) {
    CHECK(store_ != nullptr);
    const std::string prefix = "xllm_custom_ar/tp_group/generic_policy/";
    std::vector<std::string> keys;
    keys.reserve(static_cast<size_t>(world_size_));
    for (int32_t peer = 0; peer < world_size_; ++peer) {
      keys.emplace_back(prefix + std::to_string(peer));
    }
    std::vector<uint8_t> policy{
        static_cast<uint8_t>(enable_tp_allreduce_),
        static_cast<uint8_t>(enable_tp_allreduce_ &&
                             supported_verify_graph_tp_size(world_size_))};
    for (int i = 0; i < 8; ++i) {
      policy.push_back(static_cast<uint8_t>(
          (static_cast<uint64_t>(tp_eager_max_bytes_) >> (i * 8)) & 0xff));
    }
    store_->set(keys[rank_], policy);
    store_->wait(keys);
    for (const std::string& key : keys) {
      CHECK(store_->get(key) == policy)
          << "MUSA TP custom-allreduce policy must match on every rank";
    }
    LOG(INFO) << "[MUSA_TP_REDUCE_POLICY] group=" << group_name_
              << ", rank=" << rank_ << ", world_size=" << world_size_
              << ", enabled=" << enable_tp_allreduce_
              << ", max_bytes=" << max_size_bytes_
              << ", eager_max_bytes=" << tp_eager_max_bytes_;
  }
  // cp_group is the prefill context-parallel pair. It uses the same two-stage
  // algorithm as the world group; one-stage stays limited to non-generic TP.
  if (group_name_ != "tp_group" && group_name_ != "world_group" &&
      group_name_ != "moe_tp_group" && group_name_ != "cp_group") {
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
  for (auto* graph :
       {verify_graph_buffers_.get(), prefill_graph_buffers_.get()}) {
    if (graph == nullptr) {
      continue;
    }
    op_dispose(graph->handle);
    for (const auto* buffers : {&graph->staging, &graph->signals}) {
      for (int32_t peer = 0; peer < world_size_; ++peer) {
        if (peer != rank_) {
          CHECK_EQ(
              musaIpcCloseMemHandle(reinterpret_cast<void*>((*buffers)[peer])),
              musaSuccess);
        }
      }
      op_free_shared_buffer((*buffers)[rank_]);
    }
  }
  verify_graph_buffers_.reset();
  prefill_graph_buffers_.reset();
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

void MusaCustomAllReduce::broadcast_host_metadata(torch::Tensor& tensor,
                                                  int32_t root_rank) {
  CHECK(store_ != nullptr);
  CHECK(tensor.device().is_cpu() && tensor.is_contiguous());
  CHECK_GE(root_rank, 0);
  CHECK_LT(root_rank, world_size_);
  constexpr auto timeout = std::chrono::seconds(30);

  uint64_t sequence;
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    sequence = ++host_metadata_sequence_;
  }
  const std::string prefix = "xllm_host_metadata/" + group_name_ + "/" +
                             std::to_string(sequence) + "/";
  const std::string payload_key = prefix + "data";
  if (rank_ != root_rank) {
    store_->wait({payload_key}, timeout);
    const auto payload = store_->get(payload_key);
    CHECK_EQ(payload.size(), tensor.nbytes()) << "CP token count mismatch";
    std::memcpy(tensor.data_ptr(), payload.data(), payload.size());
    store_->set(prefix + std::to_string(rank_), std::vector<uint8_t>{1});
    return;
  }

  const auto* bytes = static_cast<const uint8_t*>(tensor.const_data_ptr());
  store_->set(payload_key,
              std::vector<uint8_t>(bytes, bytes + tensor.nbytes()));
  std::vector<std::string> acknowledgements;
  for (int32_t rank = 0; rank < world_size_; ++rank) {
    if (rank != root_rank) {
      acknowledgements.emplace_back(prefix + std::to_string(rank));
    }
  }
  store_->wait(acknowledgements, timeout);
  for (const auto& key : acknowledgements) {
    store_->deleteKey(key);
  }
  store_->deleteKey(payload_key);
}

void musa_broadcast_host_metadata(ProcessGroup* process_group,
                                  torch::Tensor& tensor,
                                  int32_t root_rank) {
  auto* musa_group = dynamic_cast<ProcessGroupImpl*>(process_group);
  CHECK(musa_group != nullptr)
      << "Host metadata broadcast requires a MUSA group";
  musa_group->broadcast_host_metadata(tensor, root_rank);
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
  const bool tp4_generic =
      enable_tp_allreduce_ && group_name_ == "tp_group" && world_size_ == 4;
  // TP4 uses size-based dispatch (0): <512KB -> 1-stage (decode), >=512KB ->
  // 2-stage.
  const int64_t algorithm =
      tp4_generic ? 0 : (group_name_ == "tp_group" && !tp2_generic ? 1 : 2);
  custom_ar_handle_ =
      op_init_custom_ar(meta_ptrs_, rank_data_, rank_, fully_connected_);
  op_set_algorithm(custom_ar_handle_, algorithm);
  op_register_buffer(custom_ar_handle_, buffer_ptrs_);
  if (enable_tp_allreduce_ && group_name_ == "tp_group" &&
      supported_verify_graph_tp_size(world_size_)) {
    // Verify graphs share the target compute stream. Keep their IPC buffers
    // and inter-rank barriers independent of the eager and draft paths.
    auto graph = std::make_unique<VerifyGraphBuffers>();
    graph->signals = create_shared_buffer(meta_bytes + max_size_bytes_,
                                          "verify_graph_signals");
    graph->staging =
        create_shared_buffer(max_size_bytes_, "verify_graph_staging");
    // A single rank-pointer table is shared by all verify buckets.
    graph->rank_data = torch::empty(
        {256}, torch::TensorOptions().dtype(torch::kUInt8).device(device_));
    graph->handle = op_init_custom_ar(
        graph->signals, graph->rank_data, rank_, fully_connected_);
    op_set_algorithm(graph->handle, algorithm);
    op_register_buffer(graph->handle, graph->staging);
    LOG(INFO) << "[MUSA_TP4_VERIFY_GRAPH_CUSTOM_AR] registered rank=" << rank_
              << " staging_bytes=" << max_size_bytes_;
    verify_graph_buffers_ = std::move(graph);

    // Prefill piecewise capture records the same TP reduction. Give it a
    // second communicator so replay does not share verify or eager barriers,
    // and so capture does not fall back to MCCL.
    auto prefill = std::make_unique<VerifyGraphBuffers>();
    prefill->signals = create_shared_buffer(meta_bytes + max_size_bytes_,
                                            "prefill_graph_signals");
    prefill->staging =
        create_shared_buffer(max_size_bytes_, "prefill_graph_staging");
    prefill->rank_data = torch::empty(
        {256}, torch::TensorOptions().dtype(torch::kUInt8).device(device_));
    prefill->handle = op_init_custom_ar(
        prefill->signals, prefill->rank_data, rank_, fully_connected_);
    op_set_algorithm(prefill->handle, algorithm);
    op_register_buffer(prefill->handle, prefill->staging);
    LOG(INFO) << "[MUSA_TP4_PREFILL_GRAPH_CUSTOM_AR] registered rank=" << rank_
              << " staging_bytes=" << max_size_bytes_;
    prefill_graph_buffers_ = std::move(prefill);
  }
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
  const int64_t input_bytes = input.numel() * input.element_size();
  if (input_bytes % 16 != 0) {
    return false;
  }
  return input_bytes <= max_size_bytes_;
}

std::optional<torch::Tensor> MusaCustomAllReduce::allreduce(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output_workspace) {
  if (!should_use(input)) {
    return std::nullopt;
  }
  // MUSA executes the recorded kernels during capture. Only the verify
  // path can use custom AR because its peer pointers are already published.
  musaStreamCaptureStatus capture_status = musaStreamCaptureStatusNone;
  CHECK_EQ(
      musaStreamIsCapturing(c10::musa::getCurrentMUSAStream(device_.index()),
                            &capture_status),
      musaSuccess);
  const bool capturing = capture_status == musaStreamCaptureStatusActive;
  VerifyGraphBuffers* capture_buffers = nullptr;
  if (capturing) {
    if (g_capturing_verify_graph && verify_graph_buffers_ != nullptr) {
      capture_buffers = verify_graph_buffers_.get();
    } else {
      capture_buffers = prefill_graph_buffers_.get();
    }
    if (capture_buffers == nullptr) {
      return std::nullopt;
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
  if (capturing) {
    op_all_reduce(capture_buffers->handle,
                  input,
                  output,
                  capture_buffers->staging[rank_],
                  max_size_bytes_,
                  /*pre_registered_graph_buffer=*/true);
    LOG_FIRST_N(INFO, 1) << (g_capturing_verify_graph
                                 ? "[MUSA_TP4_VERIFY_GRAPH_CUSTOM_AR] "
                                 : "[MUSA_TP4_PREFILL_GRAPH_CUSTOM_AR] ")
                         << "capturing rank=" << rank_
                         << " shape=" << input.sizes();
    return output;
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

std::optional<torch::Tensor> MusaCustomAllReduce::allreduce_in_slices(
    torch::Tensor& input) {
  const int64_t bytes = static_cast<int64_t>(input.nbytes());
  if (!enabled_ || !input.defined() || input.device() != device_ ||
      !supported_dtype(input.scalar_type()) || !input.is_contiguous() ||
      !is_16_byte_aligned(input) || bytes <= max_size_bytes_ ||
      bytes % 16 != 0) {
    return std::nullopt;
  }
  const int64_t align_elems = 16 / static_cast<int64_t>(input.element_size());
  const int64_t num_slices = (bytes + max_size_bytes_ - 1) / max_size_bytes_;
  const int64_t slice_elems =
      ((input.numel() + num_slices - 1) / num_slices + align_elems - 1) /
      align_elems * align_elems;
  torch::Tensor flat_input = input.view({-1});
  torch::Tensor output = torch::empty_like(input);
  torch::Tensor flat_output = output.view({-1});
  for (int64_t offset = 0; offset < flat_input.numel(); offset += slice_elems) {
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

std::optional<torch::Tensor> MusaCustomAllReduce::get_tp_input_buffer(
    torch::IntArrayRef sizes,
    torch::ScalarType dtype) const {
  if (!enable_tp_allreduce_ || !enabled_ || group_name_ != "tp_group" ||
      world_size_ <= 1) {
    return std::nullopt;
  }
  if (buffer_ptrs_.empty() || rank_ < 0 ||
      rank_ >= static_cast<int32_t>(buffer_ptrs_.size()) ||
      buffer_ptrs_[rank_] == 0 || (buffer_ptrs_[rank_] % 16 != 0)) {
    return std::nullopt;
  }
  if (!supported_dtype(dtype) || sizes.empty()) {
    return std::nullopt;
  }
  int64_t numel = 1;
  for (const int64_t dim : sizes) {
    if (dim <= 0 || numel > std::numeric_limits<int64_t>::max() / dim) {
      return std::nullopt;
    }
    numel *= dim;
  }
  const int64_t elem_size = static_cast<int64_t>(c10::elementSize(dtype));
  if (numel > std::numeric_limits<int64_t>::max() / elem_size) {
    return std::nullopt;
  }
  const int64_t bytes = numel * elem_size;
  if (bytes <= 0 || bytes > max_size_bytes_ || bytes > tp_eager_max_bytes_ ||
      bytes % 16 != 0) {
    return std::nullopt;
  }
  musaStreamCaptureStatus capture_status = musaStreamCaptureStatusNone;
  CHECK_EQ(
      musaStreamIsCapturing(c10::musa::getCurrentMUSAStream(device_.index()),
                            &capture_status),
      musaSuccess);
  if (capture_status != musaStreamCaptureStatusNone) {
    return std::nullopt;
  }
  return torch::from_blob(
      reinterpret_cast<void*>(buffer_ptrs_[rank_]),
      sizes,
      [](void* /*unused*/) {},
      torch::TensorOptions().dtype(dtype).device(device_));
}

std::optional<torch::Tensor> MusaCustomAllReduce::allreduce_tp(
    torch::Tensor& input) {
  if (!enable_tp_allreduce_ || group_name_ != "tp_group" || world_size_ <= 1) {
    return std::nullopt;
  }
  CHECK(enabled_) << "Explicit MUSA TP custom all-reduce was not initialized";
  musaStreamCaptureStatus capture_status = musaStreamCaptureStatusNone;
  CHECK_EQ(
      musaStreamIsCapturing(c10::musa::getCurrentMUSAStream(device_.index()),
                            &capture_status),
      musaSuccess);
  const bool capturing = capture_status == musaStreamCaptureStatusActive;
  const int64_t input_bytes = static_cast<int64_t>(input.nbytes());
  if (!capturing && supported_verify_graph_tp_size(world_size_) &&
      input_bytes > tp_eager_max_bytes_) {
    LOG_FIRST_N(INFO, 1)
        << "[MUSA_TP_REDUCE] backend=mccl, reason=large_eager_tensor, group="
        << group_name_ << ", rank=" << rank_ << ", world_size=" << world_size_
        << ", dtype=" << input.scalar_type() << ", shape=" << input.sizes()
        << ", bytes=" << input_bytes
        << ", eager_max_bytes=" << tp_eager_max_bytes_;
    return std::nullopt;
  }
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
