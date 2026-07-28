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

#include "kernels/musa/musa_ops_api.h"

namespace xllm::layer {
namespace {

constexpr int32_t kNumRanks = 8;
constexpr int32_t kNumExperts = 256;
constexpr int32_t kNumLocalExperts = kNumExperts / kNumRanks;
constexpr int32_t kTopK = 6;
constexpr int32_t kHidden = 4096;
constexpr int32_t kIntermediate = 2048;
constexpr int32_t kMaxDispatchTokens = 1;
constexpr int32_t kPackedTokens = kNumRanks * kMaxDispatchTokens;
constexpr size_t kUniqueIdBytes = 128;
constexpr size_t kUniqueIdWords = kUniqueIdBytes / sizeof(int32_t);
constexpr char kDeepEpPluginName[] = "libdeep_ep_native.so";
constexpr char kDeepEpBootstrapPluginName[] = "nvshmem_bootstrap_uid.so.3";
constexpr char kDeepEpIbgdaPluginName[] = "nvshmem_transport_ibgda.so.3";
constexpr char kDeepEpIbrcPluginName[] = "nvshmem_transport_ibrc.so.3";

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
  using Buffer = deep_ep::native::LowLatencyBuffer;
  using DispatchResult = deep_ep::native::LowLatencyDispatchResult;
  using Create = Buffer* (*)(int32_t, int32_t, int32_t, int32_t, int32_t);
  using Destroy = void (*)(Buffer*);
  using GetUniqueId = void (*)(const Buffer*, std::vector<uint8_t>*);
  using Sync = void (*)(Buffer*, const std::vector<uint8_t>*);
  using Dispatch = void (*)(Buffer*,
                            const torch::Tensor*,
                            const torch::Tensor*,
                            DispatchResult*);
  using Combine = void (*)(Buffer*,
                           const torch::Tensor*,
                           const torch::Tensor*,
                           const torch::Tensor*,
                           const DispatchResult*,
                           const std::optional<torch::Tensor>*,
                           torch::Tensor*);
  using ExpectedTokens = int32_t (*)(const Buffer*, int32_t, int32_t);

  DeepEpNativeApi() {
    const std::string bootstrap_path =
        runtime_plugin_path(kDeepEpBootstrapPluginName);
    bootstrap_library_ =
        dlopen(bootstrap_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (bootstrap_library_ == nullptr) {
      const char* loader_error = dlerror();
      error_ = loader_error == nullptr ? "unknown bootstrap dlopen failure"
                                       : loader_error;
      return;
    }
    const std::string ibgda_path = runtime_plugin_path(kDeepEpIbgdaPluginName);
    ibgda_library_ = dlopen(ibgda_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (ibgda_library_ == nullptr) {
      const char* loader_error = dlerror();
      error_ = loader_error == nullptr ? "unknown IBGDA dlopen failure"
                                       : loader_error;
      return;
    }
    const std::string ibrc_path = runtime_plugin_path(kDeepEpIbrcPluginName);
    ibrc_library_ = dlopen(ibrc_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (ibrc_library_ == nullptr) {
      const char* loader_error = dlerror();
      error_ = loader_error == nullptr ? "unknown IBRC dlopen failure"
                                       : loader_error;
      return;
    }
    const std::string path = runtime_plugin_path(kDeepEpPluginName);
    library_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (library_ == nullptr) {
      const char* loader_error = dlerror();
      error_ = loader_error == nullptr ? "unknown dlopen failure" : loader_error;
      return;
    }
    available_ = load_symbol("deep_ep_native_low_latency_create", &create) &&
                 load_symbol("deep_ep_native_low_latency_destroy", &destroy) &&
                 load_symbol("deep_ep_native_low_latency_get_unique_id",
                             &get_unique_id) &&
                 load_symbol("deep_ep_native_low_latency_sync", &sync) &&
                 load_symbol("deep_ep_native_low_latency_dispatch", &dispatch) &&
                 load_symbol("deep_ep_native_low_latency_combine", &combine) &&
                 load_symbol("deep_ep_native_low_latency_expected_tokens",
                             &expected_tokens);
  }

  ~DeepEpNativeApi() = default;

  DeepEpNativeApi(const DeepEpNativeApi&) = delete;
  DeepEpNativeApi& operator=(const DeepEpNativeApi&) = delete;

  bool available() const { return available_; }
  const std::string& error() const { return error_; }

  Create create = nullptr;
  Destroy destroy = nullptr;
  GetUniqueId get_unique_id = nullptr;
  Sync sync = nullptr;
  Dispatch dispatch = nullptr;
  Combine combine = nullptr;
  ExpectedTokens expected_tokens = nullptr;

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
  void* bootstrap_library_ = nullptr;
  void* ibgda_library_ = nullptr;
  void* ibrc_library_ = nullptr;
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

bool is_fp8(const torch::Tensor& tensor) {
  return tensor.scalar_type() == torch::kFloat8_e4m3fn;
}

bool has_supported_contract(const torch::Tensor& input,
                            const torch::Tensor& topk_ids,
                            const torch::Tensor& topk_weights,
                            const torch::Tensor& w13,
                            const torch::Tensor& w13_scale,
                            const torch::Tensor& w2,
                            const torch::Tensor& w2_scale) {
  if (!input.defined() || !topk_ids.defined() || !topk_weights.defined() ||
      !w13.defined() || !w13_scale.defined() || !w2.defined() ||
      !w2_scale.defined() || !input.is_contiguous() ||
      !topk_ids.is_contiguous() || !topk_weights.is_contiguous() ||
      !w13.is_contiguous() || !w13_scale.is_contiguous() ||
      !w2.is_contiguous() || !w2_scale.is_contiguous()) {
    return false;
  }
  if (input.scalar_type() != torch::kBFloat16 ||
      (topk_ids.scalar_type() != torch::kInt32 &&
       topk_ids.scalar_type() != torch::kInt64) ||
      topk_weights.scalar_type() != torch::kFloat32 || !is_fp8(w13) ||
      !is_fp8(w2) || w13_scale.scalar_type() != torch::kFloat32 ||
      w2_scale.scalar_type() != torch::kFloat32) {
    return false;
  }
  if (input.sizes() != torch::IntArrayRef({1, kHidden}) ||
      topk_ids.sizes() != torch::IntArrayRef({1, kTopK}) ||
      topk_weights.sizes() != torch::IntArrayRef({1, kTopK}) ||
      w13.sizes() !=
          torch::IntArrayRef({kNumLocalExperts, kIntermediate * 2, kHidden}) ||
      w13_scale.sizes() !=
          torch::IntArrayRef(
              {kNumLocalExperts, (kIntermediate * 2) / 128, kHidden / 128}) ||
      w2.sizes() !=
          torch::IntArrayRef({kNumLocalExperts, kHidden, kIntermediate}) ||
      w2_scale.sizes() !=
          torch::IntArrayRef(
              {kNumLocalExperts, kHidden / 128, kIntermediate / 128})) {
    return false;
  }
  const torch::Device device = input.device();
  return topk_ids.device() == device && topk_weights.device() == device &&
         w13.device() == device && w13_scale.device() == device &&
         w2.device() == device && w2_scale.device() == device;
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

std::vector<uint8_t> exchange_unique_id(ProcessGroup* process_group,
                                        const torch::Tensor& id_device) {
  torch::Tensor gathered = process_group->allgather_base_sync(id_device);
  CHECK_EQ(gathered.size(0), process_group->world_size());
  torch::Tensor root_cpu =
      gathered.select(/*dim=*/0, /*index=*/0).to(torch::kCPU).contiguous();
  std::vector<uint8_t> root_unique_id(kUniqueIdBytes);
  std::memcpy(root_unique_id.data(), root_cpu.data_ptr(), kUniqueIdBytes);
  return root_unique_id;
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
    torch::Tensor id_device;
    try {
      native_api = &get_deep_ep_native_api();
      if (!native_api->available()) {
        local_ready = false;
        local_error = "DeepEP native plugin unavailable: " +
                      native_api->error();
      } else if (!kernel::musa::deepseek_v4_masked_fp8_moe_available()) {
        local_ready = false;
        local_error = "Mate masked FP8 MoE AOT is unavailable";
      } else {
        buffer = native_api->create(
            process_group->rank(),
            process_group->world_size(),
            kMaxDispatchTokens,
            kHidden,
            kNumExperts);
        const torch::TensorOptions bf16_options =
            torch::TensorOptions().device(device).dtype(torch::kBFloat16);
        expert_workspace = torch::empty(
            {kNumLocalExperts, kPackedTokens, kHidden}, bf16_options);
        output_workspace = torch::empty({1, kHidden}, bf16_options);
        topk_ids_workspace = torch::empty(
            {1, kTopK},
            torch::TensorOptions().device(device).dtype(torch::kInt64));

        std::array<int32_t, kUniqueIdWords> words{};
        if (process_group->rank() == 0) {
          std::vector<uint8_t> root_unique_id;
          native_api->get_unique_id(buffer, &root_unique_id);
          if (root_unique_id.size() != kUniqueIdBytes) {
            local_ready = false;
            local_error = "unexpected MTShmem unique-id size";
          } else {
            std::memcpy(words.data(), root_unique_id.data(), kUniqueIdBytes);
          }
        }
        torch::Tensor id_cpu =
            torch::from_blob(words.data(),
                             {static_cast<int64_t>(kUniqueIdWords)},
                             torch::TensorOptions().dtype(torch::kInt32))
                .clone();
        id_device = id_cpu.to(device);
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
      const std::vector<uint8_t> root_unique_id =
          exchange_unique_id(process_group, id_device);
      native_api->sync(buffer, &root_unique_id);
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
  deep_ep::native::LowLatencyBuffer* buffer = nullptr;
  torch::Tensor expert_workspace;
  torch::Tensor output_workspace;
  torch::Tensor topk_ids_workspace;
};

DeepseekV4DeepEpBuffer::DeepseekV4DeepEpBuffer(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

DeepseekV4DeepEpBuffer::~DeepseekV4DeepEpBuffer() = default;

torch::Tensor DeepseekV4DeepEpBuffer::forward(
    const torch::Tensor& input,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& w13,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w2,
    const torch::Tensor& w2_scale,
    double swiglu_limit) {
  if (!has_supported_contract(input,
                              topk_ids,
                              topk_weights,
                              w13,
                              w13_scale,
                              w2,
                              w2_scale)) {
    return torch::Tensor();
  }

  torch::Tensor ids_long = topk_ids;
  if (topk_ids.scalar_type() != torch::kInt64) {
    impl_->topk_ids_workspace.copy_(topk_ids);
    ids_long = impl_->topk_ids_workspace;
  }
  deep_ep::native::LowLatencyDispatchResult dispatch_result;
  impl_->native_api->dispatch(
      impl_->buffer, &input, &ids_long, &dispatch_result);
  const int64_t expected_tokens =
      impl_->native_api->expected_tokens(impl_->buffer,
                                         input.size(0),
                                         topk_ids.size(1));

  torch::Tensor gate_up = kernel::musa::deepseek_v4_masked_fp8_moe_gemm(
      dispatch_result.packed_x,
      dispatch_result.packed_x_scale,
      w13,
      w13_scale,
      dispatch_result.masked_tokens,
      expected_tokens,
      impl_->expert_workspace);
  CHECK(gate_up.defined())
      << "DeepEP W13 failed after dispatch; distributed fallback is unsafe";

  auto [down_input, down_input_scale] =
      kernel::musa::deepseek_v4_masked_swiglu_quantize(
          gate_up, dispatch_result.masked_tokens, swiglu_limit);
  torch::Tensor expert_output = kernel::musa::deepseek_v4_masked_fp8_moe_gemm(
      down_input,
      down_input_scale,
      w2,
      w2_scale,
      dispatch_result.masked_tokens,
      expected_tokens,
      impl_->expert_workspace);
  CHECK(expert_output.defined())
      << "DeepEP W2 failed after dispatch; distributed fallback is unsafe";

  const std::optional<torch::Tensor> output_workspace =
      impl_->output_workspace;
  torch::Tensor combined;
  impl_->native_api->combine(impl_->buffer,
                             &expert_output,
                             &ids_long,
                             &topk_weights,
                             &dispatch_result,
                             &output_workspace,
                             &combined);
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
    LOG(INFO) << "[DSV4_MUSA_DEEPEP] native low-latency EP8 initialized "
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
