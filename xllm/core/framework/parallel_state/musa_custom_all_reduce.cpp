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
#include <limits>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

#include "kernels/musa/piecewise_capture_hooks.h"
#endif

namespace xllm {

#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
namespace {

std::mutex g_custom_allreduce_instances_mutex;
std::unordered_set<MusaCustomAllReduce*> g_custom_allreduce_instances;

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

bool group_list_contains(std::string selected,
                         const std::string& group_name) {
  std::transform(selected.begin(), selected.end(), selected.begin(),
                 [](unsigned char c) {
                   return static_cast<char>(std::tolower(c));
                 });
  const std::string short_name =
      group_name == "tp_group"       ? "tp"
      : group_name == "world_group"  ? "world"
      : group_name == "moe_tp_group" ? "moe_tp"
      : group_name == "moe_ep_group" ? "moe_ep"
                                      : group_name;
  size_t start = 0;
  while (start <= selected.size()) {
    const size_t comma = selected.find(',', start);
    const size_t end =
        comma == std::string::npos ? selected.size() : comma;
    size_t item_start = start;
    size_t item_end = end;
    while (item_start < item_end &&
           std::isspace(static_cast<unsigned char>(selected[item_start]))) {
      ++item_start;
    }
    while (item_end > item_start &&
           std::isspace(static_cast<unsigned char>(selected[item_end - 1]))) {
      --item_end;
    }
    const std::string item =
        selected.substr(item_start, item_end - item_start);
    if (item == "all" || item == short_name || item == group_name) {
      return true;
    }
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }
  return false;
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
  // DeepSeek-V4 uses tp_group for attention.  Its routed+shared expert
  // reduction uses world_group at EP1 and moe_tp_group when EP is split.
  // Accept an explicit comma-separated set so both collectives can use the
  // same custom-AR backend. The graph-buffer finalizer sorts instances by
  // group name, so all ranks enter the stores in a stable order after capture.
  bool select_tp = false;
  bool select_world = false;
  bool select_moe_tp = false;
  bool select_moe_ep = false;
  bool saw_valid = false;
  bool saw_invalid = false;
  size_t start = 0;
  while (start <= selected.size()) {
    const size_t comma = selected.find(',', start);
    const size_t end =
        comma == std::string::npos ? selected.size() : comma;
    size_t item_start = start;
    size_t item_end = end;
    while (item_start < item_end &&
           std::isspace(static_cast<unsigned char>(selected[item_start]))) {
      ++item_start;
    }
    while (item_end > item_start &&
           std::isspace(static_cast<unsigned char>(selected[item_end - 1]))) {
      --item_end;
    }
    const std::string item =
        selected.substr(item_start, item_end - item_start);
    if (item == "tp") {
      select_tp = true;
      saw_valid = true;
    } else if (item == "world") {
      select_world = true;
      saw_valid = true;
    } else if (item == "moe_tp") {
      select_moe_tp = true;
      saw_valid = true;
    } else if (item == "moe_ep") {
      select_moe_ep = true;
      saw_valid = true;
    } else if (item == "all") {
      select_tp = true;
      select_world = true;
      select_moe_tp = true;
      select_moe_ep = true;
      saw_valid = true;
    } else if (!item.empty()) {
      saw_invalid = true;
    }
    if (comma == std::string::npos) {
      break;
    }
    start = comma + 1;
  }

  if (saw_invalid) {
    LOG(WARNING) << "XLLM_CUSTOM_ALLREDUCE_GROUPS='" << selected
                 << "' contains an unknown group; supported values are "
                    "tp, world, moe_tp, moe_ep, and all.";
  }
  if (!saw_valid) {
    LOG(WARNING) << "Invalid XLLM_CUSTOM_ALLREDUCE_GROUPS='" << selected
                 << "'; falling back to tp.";
    select_tp = true;
  }
  return (select_tp && group_name == "tp_group") ||
         (select_world && group_name == "world_group") ||
         (select_moe_tp && group_name == "moe_tp_group") ||
         (select_moe_ep && group_name == "moe_ep_group");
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

void op_set_algorithm(int64_t custom_ar_handle, int64_t algorithm) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::set_algorithm", "")
          .typed<void(int64_t, int64_t)>();
  op.call(custom_ar_handle, algorithm);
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

std::tuple<std::vector<int64_t>, std::vector<int64_t>>
op_get_graph_buffer_ipc_meta(int64_t custom_ar_handle) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow("_C_custom_ar::get_graph_buffer_ipc_meta", "")
          .typed<std::tuple<std::vector<int64_t>, std::vector<int64_t>>(int64_t)>();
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
                     const std::vector<std::vector<int64_t>>&) >();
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
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    g_custom_allreduce_instances.erase(this);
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
  const std::string one_stage_groups =
      env_string("XLLM_CUSTOM_ALLREDUCE_1STAGE_GROUPS");
  const std::string size_aware_groups =
      env_string("XLLM_CUSTOM_ALLREDUCE_SIZE_AWARE_GROUPS");
  const std::string graph_one_stage_groups =
      env_string("XLLM_CUSTOM_ALLREDUCE_GRAPH_1STAGE_GROUPS");
  const std::string graph_warp8_eager_one_stage_groups =
      env_string("XLLM_CUSTOM_ALLREDUCE_GRAPH_WARP8_EAGER_1STAGE_GROUPS");
  if (!size_aware_groups.empty() &&
      group_list_contains(size_aware_groups, group_name_)) {
    size_aware_algorithm_ = true;
    one_stage_max_bytes_ = env_int64(
        "XLLM_CUSTOM_ALLREDUCE_1STAGE_MAX_BYTES", one_stage_max_bytes_);
    // Start from the safe choice. allreduce() changes the host-side dispatch
    // to two-shot only for messages above the threshold. During Graph capture
    // the selected kernel launch is recorded in the graph, so replay does not
    // depend on later host-side changes to this field.
    selected_algorithm_ = 1;
    op_set_algorithm(custom_ar_handle_, selected_algorithm_);
    LOG(INFO) << "Custom all-reduce size-aware algorithm selected for group "
              << group_name_ << ", rank=" << rank_
              << ", one_stage_max_bytes=" << one_stage_max_bytes_;
  } else if (!one_stage_groups.empty() &&
      group_list_contains(one_stage_groups, group_name_)) {
    selected_algorithm_ = 1;
    op_set_algorithm(custom_ar_handle_, selected_algorithm_);
    LOG(INFO) << "Custom all-reduce one-stage kernel selected for group "
              << group_name_ << ", rank=" << rank_;
  } else if (!graph_one_stage_groups.empty() &&
             group_list_contains(graph_one_stage_groups, group_name_)) {
    op_set_algorithm(custom_ar_handle_, 3);
    LOG(INFO) << "Custom all-reduce Graph-only one-stage kernel selected for "
              << "group " << group_name_ << ", rank=" << rank_;
  } else if (!graph_warp8_eager_one_stage_groups.empty() &&
             group_list_contains(graph_warp8_eager_one_stage_groups,
                                 group_name_)) {
    selected_algorithm_ = 4;
    op_set_algorithm(custom_ar_handle_, selected_algorithm_);
    LOG(INFO) << "Custom all-reduce Graph-warp8/eager-one-stage kernel "
              << "selected for group " << group_name_ << ", rank=" << rank_;
  }
  op_register_buffer(custom_ar_handle_, buffer_ptrs_);
  enabled_ = true;
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    g_custom_allreduce_instances.insert(this);
  }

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
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output_workspace) {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  if (!should_use(input)) {
    return std::nullopt;
  }
  if (size_aware_algorithm_) {
    const int64_t input_bytes = input.numel() * input.element_size();
    const int32_t desired_algorithm =
        input_bytes <= one_stage_max_bytes_ ? 1 : 2;
    if (desired_algorithm != selected_algorithm_) {
      op_set_algorithm(custom_ar_handle_, desired_algorithm);
      selected_algorithm_ = desired_algorithm;
      LOG_FIRST_N(INFO, 16)
          << "Custom all-reduce switched group " << group_name_
          << " to algorithm " << selected_algorithm_
          << " for input_bytes=" << input_bytes;
    }
  }
  torch::Tensor output;
  if (output_workspace.has_value()) {
    output = *output_workspace;
    CHECK(output.defined());
    CHECK_EQ(output.sizes(), input.sizes());
    CHECK_EQ(output.scalar_type(), input.scalar_type());
    CHECK_EQ(output.device(), input.device());
    CHECK(is_weak_contiguous(output));
    CHECK(!output.is_alias_of(input));
  } else {
    output = torch::empty_like(input);
  }
  if (::xllm::runtime::musa::is_piecewise_capture_active() &&
      !::xllm::runtime::musa::piecewise_moe_only_enabled()) {
    // MUSA Graph replay makes the spin-waiting custom-AR kernel orders of
    // magnitude slower.  Materialize the producer segment once during
    // capture, run the collective eagerly, and retain the stable graph-pool
    // input/output tensors in an eager replay closure.  The ordinary eager
    // path and full-Graph path are unchanged; this branch is reachable only
    // through the explicit piecewise-Graph experiment.
    ::xllm::runtime::musa::end_piecewise_capture_segment();
    op_all_reduce(custom_ar_handle_,
                  input,
                  output,
                  buffer_ptrs_[rank_],
                  max_size_bytes_);
    auto stable_input = input;
    auto stable_output = output;
    ::xllm::runtime::musa::register_piecewise_eager_runner(
        [this, stable_input, stable_output]() mutable {
          op_all_reduce(custom_ar_handle_,
                        stable_input,
                        stable_output,
                        buffer_ptrs_[rank_],
                        max_size_bytes_);
        });
    ::xllm::runtime::musa::synchronize_piecewise_capture_eager_work();
    ::xllm::runtime::musa::begin_piecewise_capture_segment();
    LOG_FIRST_N(INFO, 1)
        << "Custom all-reduce piecewise eager runner active for group "
        << group_name_ << ", rank=" << rank_;
    return output;
  }
  op_all_reduce(custom_ar_handle_,
                input,
                output,
                buffer_ptrs_[rank_],
                max_size_bytes_);
  return output;
#else
  (void)input;
  (void)output_workspace;
  return std::nullopt;
#endif
}

std::vector<uint8_t> MusaCustomAllReduce::serialize_graph_metadata(
    const std::vector<int64_t>& handles,
    const std::vector<int64_t>& offsets) const {
  const uint64_t handle_count = handles.size();
  const uint64_t offset_count = offsets.size();
  const uint64_t header_bytes = 2 * sizeof(uint64_t);
  CHECK_LE(handle_count,
           std::numeric_limits<uint64_t>::max() - offset_count);
  const uint64_t payload_count = handle_count + offset_count;
  CHECK_LE(payload_count,
           (std::numeric_limits<size_t>::max() - header_bytes) /
               sizeof(int64_t));
  std::vector<uint8_t> bytes(
      static_cast<size_t>(header_bytes + payload_count * sizeof(int64_t)));
  std::memcpy(bytes.data(), &handle_count, sizeof(handle_count));
  std::memcpy(bytes.data() + sizeof(handle_count),
              &offset_count,
              sizeof(offset_count));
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
  std::memcpy(&offset_count,
              bytes.data() + sizeof(handle_count),
              sizeof(offset_count));
  CHECK_LE(handle_count,
           std::numeric_limits<uint64_t>::max() - offset_count);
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
    std::memcpy(handles.data(), bytes.data() + cursor,
                handles.size() * sizeof(int64_t));
    cursor += handles.size() * sizeof(int64_t);
  }
  if (!offsets.empty()) {
    std::memcpy(offsets.data(), bytes.data() + cursor,
                offsets.size() * sizeof(int64_t));
  }
  return std::make_tuple(std::move(handles), std::move(offsets));
}

void MusaCustomAllReduce::finalize_graph_buffers() {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  if (!enabled_ || custom_ar_handle_ == 0 || store_ == nullptr) {
    return;
  }

  const c10::DeviceGuard device_guard(device_);
  auto [local_handles, local_offsets] =
      op_get_graph_buffer_ipc_meta(custom_ar_handle_);
  const std::string key_prefix =
      "xllm_custom_ar/" + group_name_ + "/graph/" +
      std::to_string(graph_capture_generation_) + "/";
  const std::string local_key = key_prefix + std::to_string(rank_);
  store_->set(local_key, serialize_graph_metadata(local_handles, local_offsets));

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
  }

  if (expected_offset_count != 0) {
    op_register_graph_buffers(custom_ar_handle_, all_handles, all_offsets);
    LOG(INFO) << "Registered " << expected_offset_count
              << " custom-allreduce graph buffers for group " << group_name_
              << ", generation=" << graph_capture_generation_;
  } else {
    VLOG(1) << "No custom-allreduce graph buffers captured for group "
            << group_name_ << ", generation=" << graph_capture_generation_;
  }
  ++graph_capture_generation_;
#else
  // Keep the symbol available for non-MUSA builds; no custom backend exists.
#endif
}

void finalize_musa_custom_allreduce_graphs() {
#if defined(USE_MUSA) || defined(XLLM_TORCH_MUSA)
  std::vector<MusaCustomAllReduce*> instances;
  {
    std::lock_guard<std::mutex> lock(g_custom_allreduce_instances_mutex);
    instances.reserve(g_custom_allreduce_instances.size());
    for (auto* instance : g_custom_allreduce_instances) {
      instances.push_back(instance);
    }
  }
  // Every rank must enter TCPStore waits in the same communicator order when
  // more than one custom process group is enabled.
  std::sort(instances.begin(),
            instances.end(),
            [](const auto* lhs, const auto* rhs) {
              return lhs->group_name_ < rhs->group_name_;
            });
  for (auto* instance : instances) {
    instance->finalize_graph_buffers();
  }
#endif
}

}  // namespace xllm
