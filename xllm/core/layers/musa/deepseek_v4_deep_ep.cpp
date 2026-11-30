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

#include "deepseek_v4_deep_ep.h"

#include <c10/musa/MUSAGuard.h>
#include <dlfcn.h>
#include <glog/logging.h>
#include <limits.h>
#include <musa_runtime.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <deep_ep_native.hpp>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xllm::layer {
namespace {

constexpr int32_t kNumRanks = 8;
constexpr int32_t kNumExperts = 256;
constexpr int32_t kTopK = 6;
constexpr int32_t kHidden = 4096;
constexpr int32_t kMaxPrefillTokens = 4096;
constexpr size_t kIpcHandleBytes = MUSA_IPC_HANDLE_SIZE;
static_assert(kIpcHandleBytes % sizeof(int32_t) == 0);
constexpr size_t kIpcHandleWords = kIpcHandleBytes / sizeof(int32_t);
constexpr char kDeepEpPluginName[] = "libdeep_ep_native.so";

std::string runtime_plugin_path(const char* plugin_name) {
  std::array<char, PATH_MAX> executable_path{};
  const ssize_t path_length =
      readlink("/proc/self/exe", executable_path.data(), executable_path.size());
  if (path_length <= 0 ||
      static_cast<size_t>(path_length) >= executable_path.size()) {
    return plugin_name;
  }
  std::string path(executable_path.data(), static_cast<size_t>(path_length));
  const size_t separator = path.find_last_of('/');
  if (separator == std::string::npos) {
    return plugin_name;
  }
  path.resize(separator + 1);
  path.append(plugin_name);
  return path;
}

class DeepEpNativeApi final {
 public:
  using Buffer = deep_ep::native::NormalBuffer;
  using Event = deep_ep::native::NormalEvent;
  using DispatchResult = deep_ep::native::NormalDispatchResult;
  using Create = Buffer* (*)(int32_t, int32_t, int32_t, int32_t);
  using Destroy = void (*)(Buffer*);
  using GetIpcHandle = void (*)(const Buffer*, std::vector<uint8_t>*);
  using Sync = void (*)(
      Buffer*, const std::vector<std::vector<uint8_t>>*);
  using Dispatch = void (*)(Buffer*,
                            const torch::Tensor*,
                            const torch::Tensor*,
                            const torch::Tensor*,
                            const torch::Tensor*,
                            DispatchResult*);
  using CaptureCurrentEvent = Event* (*)(Buffer*);
  using DispatchAsync = void (*)(Buffer*,
                                 const torch::Tensor*,
                                 const torch::Tensor*,
                                 const torch::Tensor*,
                                 const torch::Tensor*,
                                 const Event*,
                                 DispatchResult*,
                                 Event**);
  using EventCurrentStreamWait = void (*)(const Event*);
  using EventDestroy = void (*)(Event*);
  using Combine = void (*)(Buffer*,
                           const torch::Tensor*,
                           const DispatchResult*,
                           torch::Tensor*);
  DeepEpNativeApi() {
    const std::string path = runtime_plugin_path(kDeepEpPluginName);
    library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library_ == nullptr) {
      const char* loader_error = dlerror();
      error_ = loader_error == nullptr ? "unknown dlopen failure" : loader_error;
      return;
    }
    available_ = load_symbol("deep_ep_native_normal_create", &create) &&
                 load_symbol("deep_ep_native_normal_destroy", &destroy) &&
                 load_symbol("deep_ep_native_normal_get_ipc_handle",
                             &get_ipc_handle) &&
                 load_symbol("deep_ep_native_normal_sync", &sync) &&
                 load_symbol("deep_ep_native_normal_dispatch", &dispatch) &&
                 load_symbol("deep_ep_native_normal_capture_current_event",
                             &capture_current_event) &&
                 load_symbol("deep_ep_native_normal_dispatch_async",
                             &dispatch_async) &&
                 load_symbol(
                     "deep_ep_native_normal_event_current_stream_wait",
                     &event_current_stream_wait) &&
                 load_symbol("deep_ep_native_normal_event_destroy",
                             &event_destroy) &&
                 load_symbol("deep_ep_native_normal_combine", &combine);
  }

  ~DeepEpNativeApi() = default;

  DeepEpNativeApi(const DeepEpNativeApi&) = delete;
  DeepEpNativeApi& operator=(const DeepEpNativeApi&) = delete;

  bool available() const { return available_; }
  const std::string& error() const { return error_; }

  Create create = nullptr;
  Destroy destroy = nullptr;
  GetIpcHandle get_ipc_handle = nullptr;
  Sync sync = nullptr;
  Dispatch dispatch = nullptr;
  CaptureCurrentEvent capture_current_event = nullptr;
  DispatchAsync dispatch_async = nullptr;
  EventCurrentStreamWait event_current_stream_wait = nullptr;
  EventDestroy event_destroy = nullptr;
  Combine combine = nullptr;

 private:
  template <typename Function>
  bool load_symbol(const char* name, Function* output) {
    dlerror();
    *output = reinterpret_cast<Function>(dlsym(library_, name));
    const char* loader_error = dlerror();
    if (loader_error == nullptr && *output != nullptr) {
      return true;
    }
    error_ = loader_error == nullptr ? name : loader_error;
    return false;
  }

  // Keep the plugin loaded until process exit. Unregistering MUSA fatbins
  // before all tensor destructors run is unsafe during worker teardown.
  void* library_ = nullptr;
  bool available_ = false;
  std::string error_;
};

DeepEpNativeApi& get_deep_ep_native_api() {
  static DeepEpNativeApi api;
  return api;
}

struct RegistryKey {
  ProcessGroup* process_group = nullptr;
  int32_t device = -1;

  bool operator==(const RegistryKey& other) const {
    return process_group == other.process_group && device == other.device;
  }
};

struct RegistryKeyHash {
  size_t operator()(const RegistryKey& key) const {
    size_t value = std::hash<ProcessGroup*>{}(key.process_group);
    value ^= std::hash<int32_t>{}(key.device) + 0x9e3779b9 + (value << 6) +
             (value >> 2);
    return value;
  }
};

bool has_supported_contract(const torch::Tensor& input,
                            const torch::Tensor& input_scale,
                            const torch::Tensor& topk_ids,
                            const torch::Tensor& topk_weights) {
  if (!input.defined() || !input_scale.defined() || !topk_ids.defined() ||
      !topk_weights.defined() || !input.is_contiguous() ||
      !input_scale.is_contiguous() || !topk_ids.is_contiguous() ||
      !topk_weights.is_contiguous()) {
    return false;
  }
  if (input.scalar_type() != torch::kFloat8_e4m3fn ||
      input_scale.scalar_type() != torch::kFloat32 ||
      (topk_ids.scalar_type() != torch::kInt32 &&
       topk_ids.scalar_type() != torch::kInt64) ||
      topk_weights.scalar_type() != torch::kFloat32) {
    return false;
  }
  if (input.dim() != 2 || input.size(0) <= 1 ||
      input.size(0) > kMaxPrefillTokens || input.size(1) != kHidden ||
      input_scale.sizes() !=
          torch::IntArrayRef({input.size(0), input.size(1) / 128}) ||
      topk_ids.sizes() != torch::IntArrayRef({input.size(0), kTopK}) ||
      topk_weights.sizes() != torch::IntArrayRef({input.size(0), kTopK})) {
    return false;
  }
  const torch::Device device = input.device();
  return input_scale.device() == device && topk_ids.device() == device &&
         topk_weights.device() == device;
}

bool all_ranks_ready(ProcessGroup* process_group,
                     const torch::Tensor& status,
                     bool local_ready,
                     const char* stage) {
  status.fill_(local_ready ? 1 : 0);
  torch::Tensor gathered = process_group->allgather_base_sync(status);
  torch::Tensor gathered_cpu = gathered.to(torch::kCPU).contiguous();
  const int32_t* ready_by_rank = gathered_cpu.data_ptr<int32_t>();
  bool all_ready = true;
  std::ostringstream failed_ranks;
  for (int32_t rank = 0; rank < process_group->world_size(); ++rank) {
    if (ready_by_rank[rank] != 0) {
      continue;
    }
    if (!all_ready) {
      failed_ranks << ',';
    }
    failed_ranks << rank;
    all_ready = false;
  }
  if (!all_ready) {
    LOG(WARNING) << "[DSV4_MUSA_DEEPEP] " << stage
                 << " rejected by ranks=" << failed_ranks.str();
  }
  return all_ready;
}

std::vector<std::vector<uint8_t>> exchange_ipc_handles(
    ProcessGroup* process_group,
    const torch::Tensor& handle_device) {
  torch::Tensor gathered = process_group->allgather_base_sync(handle_device);
  CHECK_EQ(gathered.size(0), process_group->world_size());
  torch::Tensor gathered_cpu = gathered.to(torch::kCPU).contiguous();
  std::vector<std::vector<uint8_t>> handles(
      process_group->world_size(), std::vector<uint8_t>(kIpcHandleBytes));
  const auto* bytes = static_cast<const uint8_t*>(gathered_cpu.data_ptr());
  for (int32_t rank = 0; rank < process_group->world_size(); ++rank) {
    std::memcpy(handles[rank].data(),
                bytes + rank * kIpcHandleBytes,
                kIpcHandleBytes);
  }
  return handles;
}

}  // namespace

class DeepseekV4DeepEpBuffer::Impl final {
 public:
  Impl(ProcessGroup* process_group, const torch::Device& device)
      : process_group(process_group), device(device) {}

  bool initialize() {
    c10::musa::MUSAGuard device_guard(device.index());
    const torch::TensorOptions int_options =
        torch::TensorOptions().device(device).dtype(torch::kInt32);
    torch::Tensor status;
    try {
      // Allocate the consensus tensor before any rank can enter native
      // initialization. An allocation failure here cannot be made collective,
      // but all subsequent local failures participate in the same preflight.
      status = torch::empty({1}, int_options);
    } catch (const c10::Error& error) {
      LOG(WARNING) << "[DSV4_MUSA_DEEPEP] status allocation failed: "
                   << error.what_without_backtrace();
      return false;
    }

    bool local_ready = true;
    std::string local_error;
    torch::Tensor handle_device;
    try {
      native_api = &get_deep_ep_native_api();
      if (!native_api->available()) {
        local_ready = false;
        local_error = "DeepEP native plugin unavailable: " +
                      native_api->error();
      } else {
        buffer = native_api->create(
            process_group->rank(),
            process_group->world_size(),
            kHidden,
            kNumExperts);

        std::vector<uint8_t> local_handle;
        native_api->get_ipc_handle(buffer, &local_handle);
        if (local_handle.size() != kIpcHandleBytes) {
          local_ready = false;
          local_error = "unexpected MUSA IPC-handle size";
        }
        std::array<int32_t, kIpcHandleWords> words{};
        if (local_ready) {
          std::memcpy(words.data(), local_handle.data(), kIpcHandleBytes);
        }
        torch::Tensor handle_cpu =
            torch::from_blob(words.data(),
                             {static_cast<int64_t>(kIpcHandleWords)},
                             torch::TensorOptions().dtype(torch::kInt32))
                .clone();
        handle_device = handle_cpu.to(device);
      }
    } catch (const c10::Error& error) {
      local_ready = false;
      local_error = error.what_without_backtrace();
    } catch (const std::exception& error) {
      local_ready = false;
      local_error = error.what();
    }

    if (!local_ready) {
      LOG(WARNING) << "[DSV4_MUSA_DEEPEP] local preflight failed rank="
                   << process_group->rank() << ": " << local_error;
    }
    if (!all_ranks_ready(
            process_group, status, local_ready, "native preflight")) {
      release_buffer();
      return false;
    }

    bool sync_ready = true;
    try {
      const std::vector<std::vector<uint8_t>> handles =
          exchange_ipc_handles(process_group, handle_device);
      native_api->sync(buffer, &handles);
    } catch (const c10::Error& error) {
      sync_ready = false;
      LOG(WARNING) << "[DSV4_MUSA_DEEPEP] native sync failed rank="
                   << process_group->rank() << ": "
                   << error.what_without_backtrace();
    } catch (const std::exception& error) {
      sync_ready = false;
      LOG(WARNING) << "[DSV4_MUSA_DEEPEP] native sync failed rank="
                   << process_group->rank() << ": " << error.what();
    }
    if (!all_ranks_ready(process_group, status, sync_ready, "native sync")) {
      release_buffer();
      return false;
    }
    return true;
  }

  ~Impl() {
    try {
      release_buffer();
    } catch (const std::exception& error) {
      LOG(ERROR) << "DeepEP native teardown failed: " << error.what();
    }
  }

  void release_buffer() {
    if (buffer == nullptr || native_api == nullptr ||
        native_api->destroy == nullptr) {
      return;
    }
    native_api->destroy(buffer);
    buffer = nullptr;
  }

  ProcessGroup* process_group;
  torch::Device device;
  DeepEpNativeApi* native_api = nullptr;
  deep_ep::native::NormalBuffer* buffer = nullptr;
  deep_ep::native::NormalDispatchResult dispatch_result;
  std::shared_ptr<void> dispatch_completion_event;
  bool dispatch_pending = false;
};

DeepseekV4DeepEpBuffer::DeepseekV4DeepEpBuffer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DeepseekV4DeepEpBuffer::~DeepseekV4DeepEpBuffer() = default;

std::shared_ptr<void> DeepseekV4DeepEpBuffer::capture_current_event() {
  auto* event = impl_->native_api->capture_current_event(impl_->buffer);
  CHECK(event != nullptr) << "DeepEP failed to capture input-ready event";
  DeepEpNativeApi* native_api = impl_->native_api;
  return std::shared_ptr<void>(event, [native_api](void* raw_event) {
    native_api->event_destroy(
        static_cast<deep_ep::native::NormalEvent*>(raw_event));
  });
}

bool DeepseekV4DeepEpBuffer::dispatch(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const std::shared_ptr<void>& input_ready_event,
    torch::Tensor* recv_input,
    torch::Tensor* recv_input_scale,
    torch::Tensor* recv_topk_ids,
    torch::Tensor* recv_topk_weights,
    int64_t* padded_assignment_rows) {
  CHECK(!impl_->dispatch_pending)
      << "DeepEP normal dispatch called before the previous combine";
  CHECK(!impl_->dispatch_completion_event)
      << "DeepEP normal dispatch completion was not consumed";
  if (!has_supported_contract(input, input_scale, topk_ids, topk_weights)) {
    return false;
  }

  const torch::Tensor ids_long =
      topk_ids.scalar_type() == torch::kInt64
          ? topk_ids
          : topk_ids.to(torch::kInt64);
  if (input_ready_event) {
    deep_ep::native::NormalEvent* completion_event = nullptr;
    impl_->native_api->dispatch_async(
        impl_->buffer,
        &input,
        &input_scale,
        &ids_long,
        &topk_weights,
        static_cast<const deep_ep::native::NormalEvent*>(
            input_ready_event.get()),
        &impl_->dispatch_result,
        &completion_event);
    CHECK(completion_event != nullptr)
        << "DeepEP async dispatch returned no completion event";
    impl_->dispatch_completion_event = std::shared_ptr<void>(
        completion_event, [native_api = impl_->native_api](void* raw_event) {
          native_api->event_destroy(
              static_cast<deep_ep::native::NormalEvent*>(raw_event));
        });
  } else {
    impl_->native_api->dispatch(impl_->buffer,
                                &input,
                                &input_scale,
                                &ids_long,
                                &topk_weights,
                                &impl_->dispatch_result);
  }
  impl_->dispatch_pending = true;
  *recv_input = impl_->dispatch_result.recv_x;
  *recv_input_scale = impl_->dispatch_result.recv_x_scales;
  *recv_topk_ids = impl_->dispatch_result.recv_topk_idx;
  *recv_topk_weights = impl_->dispatch_result.recv_topk_weights;
  *padded_assignment_rows = 0;
  for (const int count :
       impl_->dispatch_result.num_recv_tokens_per_expert) {
    CHECK_GE(count, 0);
    *padded_assignment_rows += count;
  }
  CHECK_GT(*padded_assignment_rows, 0)
      << "DeepEP normal dispatch returned no aligned expert rows";
  return true;
}

void DeepseekV4DeepEpBuffer::wait_dispatch() {
  if (!impl_->dispatch_completion_event) {
    return;
  }
  impl_->native_api->event_current_stream_wait(
      static_cast<const deep_ep::native::NormalEvent*>(
          impl_->dispatch_completion_event.get()));
  impl_->dispatch_completion_event.reset();
}

torch::Tensor DeepseekV4DeepEpBuffer::combine(
    const torch::Tensor& expert_output) {
  CHECK(impl_->dispatch_pending)
      << "DeepEP normal combine called without a matching dispatch";
  CHECK(!impl_->dispatch_completion_event)
      << "DeepEP normal combine called before dispatch completion wait";
  torch::Tensor combined;
  impl_->native_api->combine(impl_->buffer,
                             &expert_output,
                             &impl_->dispatch_result,
                             &combined);
  impl_->dispatch_pending = false;
  return combined;
}

std::shared_ptr<DeepseekV4DeepEpBuffer> get_deepseek_v4_deep_ep_buffer(
    ProcessGroup* process_group,
    const torch::Device& device) {
  if (process_group == nullptr || process_group->world_size() != kNumRanks ||
      device.type() != torch::kMUSA) {
    return nullptr;
  }

  static std::mutex registry_mutex;
  static std::unordered_map<RegistryKey,
                            std::weak_ptr<DeepseekV4DeepEpBuffer>,
                            RegistryKeyHash>
      registry;
  const RegistryKey key{process_group, device.index()};
  std::lock_guard<std::mutex> lock(registry_mutex);
  if (auto existing = registry[key].lock()) {
    return existing;
  }

  try {
    auto impl =
        std::make_unique<DeepseekV4DeepEpBuffer::Impl>(process_group, device);
    if (!impl->initialize()) {
      return nullptr;
    }
    auto created = std::shared_ptr<DeepseekV4DeepEpBuffer>(
        new DeepseekV4DeepEpBuffer(std::move(impl)));
    registry[key] = created;
    LOG(INFO) << "[DSV4_MUSA_DEEPEP] native normal/bulk EP8 initialized "
              << "rank=" << process_group->rank()
              << " device=" << device.index();
    return created;
  } catch (const c10::Error& error) {
    LOG(WARNING) << "[DSV4_MUSA_DEEPEP] initialization fallback: "
                 << error.what_without_backtrace();
  } catch (const std::exception& error) {
    LOG(WARNING) << "[DSV4_MUSA_DEEPEP] initialization fallback: "
                 << error.what();
  }
  return nullptr;
}

}  // namespace xllm::layer
