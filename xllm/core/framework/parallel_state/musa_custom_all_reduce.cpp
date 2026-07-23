#include "musa_custom_all_reduce.h"

#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceGuard.h>
#include <dlfcn.h>
#include <glog/logging.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_set>
#endif

namespace xllm {

#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
namespace {

bool env_truthy(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr) {
    return false;
  }
  std::string s(value);
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s == "1" || s == "true" || s == "on" || s == "yes";
}

std::string env_string(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

bool custom_group_selected(const std::string& group_name) {
  std::string selected = env_string("XLLM_CUSTOM_ALLREDUCE_GROUPS");
  if (selected.empty()) {
    selected = "tp";
  }

  std::transform(selected.begin(), selected.end(), selected.begin(),
                 [](unsigned char c) {
                   return static_cast<char>(std::tolower(c));
                 });
  if (selected == "tp") {
    return group_name == "tp_group";
  }
  if (selected == "moe_ep") {
    return group_name == "moe_ep_group";
  }

  LOG(WARNING) << "Invalid XLLM_CUSTOM_ALLREDUCE_GROUPS='" << selected
               << "'; select exactly one of tp or moe_ep. Falling back to tp.";
  return group_name == "tp_group";
}

int64_t env_int64(const char* name, int64_t default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') {
    return default_value;
  }
  char* end = nullptr;
  const int64_t parsed = std::strtoll(value, &end, 10);
  return end != value && parsed > 0 ? parsed : default_value;
}

void load_custom_ar_library(const std::string& so_path) {
  static std::mutex mutex;
  static std::unordered_set<std::string> loaded_paths;

  std::lock_guard<std::mutex> lock(mutex);
  if (loaded_paths.count(so_path) != 0) {
    return;
  }

  void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* error = dlerror();
    throw std::runtime_error("Failed to load custom all-reduce library " +
                             so_path + ": " +
                             (error == nullptr ? "unknown error" : error));
  }
  loaded_paths.insert(so_path);
}

int64_t op_meta_size() {
  static auto op =
      c10::Dispatcher::singleton()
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
  static auto op =
      c10::Dispatcher::singleton()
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
          .typed<int64_t(const std::vector<int64_t>&,
                         torch::Tensor&,
                         int64_t,
                         bool)>();
  return op.call(ipc_ptrs, rank_data, rank, fully_connected);
}

void op_register_buffer(int64_t custom_ar_handle,
                        const std::vector<int64_t>& ipc_ptrs) {
  static auto op =
      c10::Dispatcher::singleton()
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
          .typed<void(int64_t,
                      torch::Tensor&,
                      torch::Tensor&,
                      int64_t,
                      int64_t)>();
  op.call(custom_ar_handle,
          input,
          output,
          registered_buffer,
          registered_buffer_size);
}

void op_dispose(int64_t custom_ar_handle) {
  static auto op =
      c10::Dispatcher::singleton()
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

}  // namespace
#endif

MusaCustomAllReduce::MusaCustomAllReduce(
    int32_t rank,
    int32_t world_size,
    const std::string& group_name,
    const torch::Device& device,
    c10::intrusive_ptr<c10d::Store> store)
    : rank_(rank),
      world_size_(world_size),
      group_name_(group_name),
      device_(device),
      store_(std::move(store)) {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  if (!env_truthy("XLLM_USE_CUSTOM_ALLREDUCE")) {
    return;
  }
  if (!custom_group_selected(group_name_)) {
    return;
  }
  if (!supported_world_size(world_size_)) {
    LOG(WARNING) << "Custom all-reduce disabled for " << group_name_
                 << ": unsupported world size " << world_size_;
    return;
  }
  const std::string so_path = env_string("XLLM_CUSTOM_ALLREDUCE_SO");
  if (so_path.empty()) {
    LOG(WARNING) << "Custom all-reduce requested but "
                    "XLLM_CUSTOM_ALLREDUCE_SO is not set.";
    return;
  }
  max_size_bytes_ =
      env_int64("XLLM_CUSTOM_ALLREDUCE_MAX_BYTES", max_size_bytes_);
  fully_connected_ = !env_truthy("XLLM_CUSTOM_ALLREDUCE_PCIE_ONLY");

  try {
    init(so_path);
  } catch (const std::exception& e) {
    LOG(WARNING) << "Custom all-reduce disabled for " << group_name_
                 << ": " << e.what();
    enabled_ = false;
  }
#else
  (void)rank_;
  (void)world_size_;
  (void)group_name_;
  (void)device_;
  (void)store_;
#endif
}

MusaCustomAllReduce::~MusaCustomAllReduce() {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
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
#endif
}

void MusaCustomAllReduce::init(const std::string& so_path) {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  const c10::DeviceGuard device_guard(device_);
  CHECK(store_ != nullptr) << "Custom all-reduce requires a c10d store.";
  load_custom_ar_library(so_path);

  const int64_t meta_bytes = op_meta_size();
  meta_ptrs_ = create_shared_buffer(meta_bytes + max_size_bytes_, "meta");
  buffer_ptrs_ = create_shared_buffer(max_size_bytes_, "buffer");

  rank_data_ = torch::empty({8 * 1024 * 1024},
                            torch::TensorOptions()
                                .dtype(torch::kUInt8)
                                .device(device_));
  custom_ar_handle_ =
      op_init_custom_ar(meta_ptrs_, rank_data_, rank_, fully_connected_);
  op_register_buffer(custom_ar_handle_, buffer_ptrs_);
  enabled_ = true;

  LOG(INFO) << "Custom all-reduce enabled for group " << group_name_
            << ", rank=" << rank_ << ", world_size=" << world_size_
            << ", max_bytes=" << max_size_bytes_;
#else
  (void)so_path;
#endif
}

std::vector<int64_t> MusaCustomAllReduce::create_shared_buffer(
    int64_t size_in_bytes,
    const std::string& name) {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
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
#else
  (void)size_in_bytes;
  (void)name;
  return {};
#endif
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
  torch::Tensor tensor =
      torch::empty({static_cast<int64_t>(bytes.size())},
                   torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  std::memcpy(tensor.data_ptr<uint8_t>(), bytes.data(), bytes.size());
  return tensor;
}

bool MusaCustomAllReduce::should_use(const torch::Tensor& input) const {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  if (!enabled_ || !input.defined() || input.numel() == 0) {
    return false;
  }
  if (!supported_dtype(input.scalar_type())) {
    return false;
  }
  if (!is_weak_contiguous(input)) {
    return false;
  }
  const int64_t input_bytes = input.numel() * input.element_size();
  if (input_bytes % 16 != 0) {
    return false;
  }
  return input_bytes <= max_size_bytes_;
#else
  (void)input;
  return false;
#endif
}

std::optional<torch::Tensor> MusaCustomAllReduce::allreduce(
    torch::Tensor& input) {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  if (!should_use(input)) {
    return std::nullopt;
  }
  torch::Tensor output = torch::empty_like(input);
  op_all_reduce(custom_ar_handle_,
                input,
                output,
                buffer_ptrs_[rank_],
                max_size_bytes_);
  return output;
#else
  (void)input;
  return std::nullopt;
#endif
}

}  // namespace xllm
