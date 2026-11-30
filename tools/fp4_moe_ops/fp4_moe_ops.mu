#include <musa_runtime.h>
#include <musa_fp8.h>
#include <mutlass/numeric_types.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "dlpack/dlpack.h"

namespace ffi = tvm::ffi;

void ragged_moe_gemm_16bit(ffi::TensorView a,
                           ffi::TensorView b,
                           ffi::TensorView ragged_tokens_info,
                           ffi::TensorView out,
                           bool use_psum_layout,
                           std::optional<int64_t> expected_m_for_psum_layout,
                           int64_t alignment_m);

void ragged_moe_gemm_8bit(
    const std::tuple<ffi::TensorView, ffi::TensorView>& input_a,
    const std::tuple<ffi::TensorView, ffi::TensorView>& input_b,
    ffi::TensorView ragged_tokens_info,
    const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
    ffi::TensorView out,
    int64_t alignment_m);

namespace {

constexpr int32_t kBlockSize = 256;
constexpr DLDataType kUInt8 = DLDataType{kDLUInt, 8, 1};
constexpr DLDataType kInt32 = DLDataType{kDLInt, 32, 1};
constexpr DLDataType kFloat16 = DLDataType{kDLFloat, 16, 1};
constexpr DLDataType kBFloat16 = DLDataType{kDLBfloat, 16, 1};
constexpr DLDataType kFloat8E4M3FN =
    DLDataType{kDLFloat8_e4m3fn, 8, 1};
constexpr DLDataType kFloat32 = DLDataType{kDLFloat, 32, 1};
constexpr int64_t kMateAlignmentM = 128;
constexpr float kFp8E4M3Max = 448.0f;

std::mutex g_mate8_ragged_gemm_mutex;
std::mutex g_mate8_op_mutex;

struct Mate8WeightWorkspaceKey {
  int32_t device_id;
  int64_t num_experts;
  int64_t hidden_size;
  int64_t local_intermediate_size;
  int64_t hidden_scale_cols;
  int64_t inter_scale_cols;
  int64_t w13_n_blocks;
  int64_t w2_n_blocks;

  bool operator==(const Mate8WeightWorkspaceKey& other) const {
    return device_id == other.device_id && num_experts == other.num_experts &&
           hidden_size == other.hidden_size &&
           local_intermediate_size == other.local_intermediate_size &&
           hidden_scale_cols == other.hidden_scale_cols &&
           inter_scale_cols == other.inter_scale_cols &&
           w13_n_blocks == other.w13_n_blocks &&
           w2_n_blocks == other.w2_n_blocks;
  }
};

struct Mate8WeightWorkspaceKeyHash {
  static void combine(size_t& seed, size_t value) {
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
  }

  size_t operator()(const Mate8WeightWorkspaceKey& key) const {
    size_t seed = 0;
    combine(seed, static_cast<size_t>(key.device_id));
    combine(seed, static_cast<size_t>(key.num_experts));
    combine(seed, static_cast<size_t>(key.hidden_size));
    combine(seed, static_cast<size_t>(key.local_intermediate_size));
    combine(seed, static_cast<size_t>(key.hidden_scale_cols));
    combine(seed, static_cast<size_t>(key.inter_scale_cols));
    combine(seed, static_cast<size_t>(key.w13_n_blocks));
    combine(seed, static_cast<size_t>(key.w2_n_blocks));
    return seed;
  }
};

struct Mate8WeightWorkspace {
  ffi::Tensor w13_fp8;
  ffi::Tensor w13_scale_f32;
  ffi::Tensor w2_fp8;
  ffi::Tensor w2_scale_f32;
  std::mutex mutex;
};

std::mutex g_mate8_weight_workspace_cache_mutex;
std::unordered_map<Mate8WeightWorkspaceKey,
                   std::shared_ptr<Mate8WeightWorkspace>,
                   Mate8WeightWorkspaceKeyHash>
    g_mate8_weight_workspace_cache;

struct Mate8PersistentWeightCacheKey {
  uintptr_t w13_packed;
  uintptr_t w13_scale;
  uintptr_t w2_packed;
  uintptr_t w2_scale;
  int32_t device_id;
  int64_t num_experts;
  int64_t hidden_size;
  int64_t local_intermediate_size;
  int64_t slots;

  bool operator==(const Mate8PersistentWeightCacheKey& other) const {
    return w13_packed == other.w13_packed && w13_scale == other.w13_scale &&
           w2_packed == other.w2_packed && w2_scale == other.w2_scale &&
           device_id == other.device_id && num_experts == other.num_experts &&
           hidden_size == other.hidden_size &&
           local_intermediate_size == other.local_intermediate_size &&
           slots == other.slots;
  }
};

struct Mate8PersistentWeightCacheKeyHash {
  size_t operator()(const Mate8PersistentWeightCacheKey& key) const {
    size_t seed = 0;
    Mate8WeightWorkspaceKeyHash::combine(seed, key.w13_packed);
    Mate8WeightWorkspaceKeyHash::combine(seed, key.w13_scale);
    Mate8WeightWorkspaceKeyHash::combine(seed, key.w2_packed);
    Mate8WeightWorkspaceKeyHash::combine(seed, key.w2_scale);
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.device_id));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.num_experts));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.hidden_size));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.local_intermediate_size));
    Mate8WeightWorkspaceKeyHash::combine(seed,
                                         static_cast<size_t>(key.slots));
    return seed;
  }
};

struct Mate8PersistentWeightCache {
  ffi::Tensor w13_fp8;
  ffi::Tensor w13_scale_f32;
  ffi::Tensor w2_fp8;
  ffi::Tensor w2_scale_f32;
  ffi::Tensor expert_to_slot;
  ffi::Tensor slot_to_expert;
  ffi::Tensor next_victim;
  int64_t slots{0};
};

std::mutex g_mate8_persistent_weight_cache_mutex;
std::unordered_map<Mate8PersistentWeightCacheKey,
                   std::shared_ptr<Mate8PersistentWeightCache>,
                   Mate8PersistentWeightCacheKeyHash>
    g_mate8_persistent_weight_cache;

struct Mate8ExecutionWorkspaceKey {
  int32_t device_id;
  int64_t grouped_rows;
  int64_t num_assignments;
  int64_t num_experts;
  int64_t hidden_size;
  int64_t local_intermediate_size;
  int64_t hidden_scale_cols;
  int64_t inter_scale_cols;
  uint8_t dtype_code;
  uint8_t dtype_bits;

  bool operator==(const Mate8ExecutionWorkspaceKey& other) const {
    return device_id == other.device_id &&
           grouped_rows == other.grouped_rows &&
           num_assignments == other.num_assignments &&
           num_experts == other.num_experts &&
           hidden_size == other.hidden_size &&
           local_intermediate_size == other.local_intermediate_size &&
           hidden_scale_cols == other.hidden_scale_cols &&
           inter_scale_cols == other.inter_scale_cols &&
           dtype_code == other.dtype_code && dtype_bits == other.dtype_bits;
  }
};

struct Mate8ExecutionWorkspaceKeyHash {
  size_t operator()(const Mate8ExecutionWorkspaceKey& key) const {
    size_t seed = 0;
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.device_id));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.grouped_rows));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.num_assignments));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.num_experts));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.hidden_size));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.local_intermediate_size));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.hidden_scale_cols));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.inter_scale_cols));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.dtype_code));
    Mate8WeightWorkspaceKeyHash::combine(
        seed, static_cast<size_t>(key.dtype_bits));
    return seed;
  }
};

struct Mate8ExecutionWorkspace {
  ffi::Tensor active_experts;
  ffi::Tensor active_slots;
  ffi::Tensor cache_miss_flags;
  ffi::Tensor aligned_active_offsets;
  ffi::Tensor sorted_grouped_rows;
  ffi::Tensor assignment_input;
  ffi::Tensor m_indices;
  ffi::Tensor assignment_to_row;
  ffi::Tensor assignment_input_fp8;
  ffi::Tensor assignment_input_scale;
  ffi::Tensor gate_up;
  ffi::Tensor activated;
  ffi::Tensor activated_fp8;
  ffi::Tensor activated_scale;
  ffi::Tensor assignment_output;
};

std::mutex g_mate8_execution_workspace_cache_mutex;
std::unordered_map<Mate8ExecutionWorkspaceKey,
                   std::shared_ptr<Mate8ExecutionWorkspace>,
                   Mate8ExecutionWorkspaceKeyHash>
    g_mate8_execution_workspace_cache;

inline bool dtype_equal(DLDataType lhs, DLDataType rhs) {
  return lhs.code == rhs.code && lhs.bits == rhs.bits && lhs.lanes == rhs.lanes;
}

inline void check_musa(ffi::TensorView tensor, const char* name) {
  TVM_FFI_ICHECK_EQ(tensor.device().device_type, kDLExtDev)
      << name << " must be a MUSA tensor";
}

inline void check_same_device(ffi::TensorView lhs,
                              ffi::TensorView rhs,
                              const char* lhs_name,
                              const char* rhs_name) {
  TVM_FFI_ICHECK_EQ(lhs.device().device_type, rhs.device().device_type)
      << lhs_name << " and " << rhs_name << " device type mismatch";
  TVM_FFI_ICHECK_EQ(lhs.device().device_id, rhs.device().device_id)
      << lhs_name << " and " << rhs_name << " device id mismatch";
}

inline void check_contiguous(ffi::TensorView tensor, const char* name) {
  TVM_FFI_ICHECK(tensor.IsContiguous()) << name << " must be contiguous";
}

inline void check_dtype(ffi::TensorView tensor,
                        DLDataType expected,
                        const char* name) {
  TVM_FFI_ICHECK(dtype_equal(tensor.dtype(), expected))
      << name << " has unexpected dtype";
}

inline musaStream_t get_stream(DLDevice device) {
  return static_cast<musaStream_t>(
      TVMFFIEnvGetStream(device.device_type, device.device_id));
}

inline ffi::Tensor alloc_tensor(ffi::Shape shape,
                                DLDataType dtype,
                                DLDevice device) {
  return ffi::Tensor::FromEnvAlloc(TVMFFIEnvTensorAlloc, shape, dtype, device);
}

inline ffi::TensorView view_with_dtype(const ffi::Tensor& tensor,
                                       DLDataType dtype) {
  DLTensor dl_tensor = *tensor.GetDLTensorPtr();
  dl_tensor.dtype = dtype;
  return ffi::TensorView(&dl_tensor);
}

inline void check_launch(const char* kernel_name) {
  const auto err = musaGetLastError();
  TVM_FFI_ICHECK_EQ(err, musaSuccess)
      << kernel_name << " launch failed: " << musaGetErrorString(err);
}

inline bool env_flag_enabled(const char* name, bool default_value) {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') {
    return default_value;
  }
  return std::string(env) != "0" && std::string(env) != "false" &&
         std::string(env) != "FALSE";
}

inline void sync_stream_if_enabled(musaStream_t stream,
                                   const char* env_name,
                                   const char* stage_name) {
  if (!env_flag_enabled(env_name, false)) {
    return;
  }
  const auto status = musaStreamSynchronize(stream);
  TVM_FFI_ICHECK_EQ(status, musaSuccess)
      << stage_name << " stream sync failed: " << musaGetErrorString(status);
}

inline void log_mate8_stage_if_enabled(int64_t logical_device_id,
                                       const char* event,
                                       const char* stage_name,
                                       int64_t num_tokens,
                                       int64_t grouped_rows,
                                       int64_t active_count) {
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT_LOG_STAGES", false)) {
    return;
  }
  int runtime_device_id = -1;
  const auto status = musaGetDevice(&runtime_device_id);
  if (status != musaSuccess) {
    runtime_device_id = -2;
  }
  std::fprintf(stderr,
               "[fp4_grouped_moe Mate8 stage] event=%s stage=%s logical_dev=%ld "
               "runtime_dev=%d T=%ld grouped_rows=%ld active=%ld\n",
               event,
               stage_name,
               static_cast<long>(logical_device_id),
               runtime_device_id,
               static_cast<long>(num_tokens),
               static_cast<long>(grouped_rows),
               static_cast<long>(active_count));
  std::fflush(stderr);
}

inline void run_mate8_ragged_gemm(
    const std::tuple<ffi::TensorView, ffi::TensorView>& input_a,
    const std::tuple<ffi::TensorView, ffi::TensorView>& input_b,
    ffi::TensorView ragged_tokens_info,
    const std::tuple<int64_t, int64_t, int64_t>& scale_granularity_mnk,
    ffi::TensorView out,
    int64_t alignment_m,
    musaStream_t stream,
    const char* stage_name) {
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT_SERIALIZE_RAGGED", false)) {
    ragged_moe_gemm_8bit(input_a,
                         input_b,
                         ragged_tokens_info,
                         scale_granularity_mnk,
                         out,
                         alignment_m);
    const auto launch_status = musaGetLastError();
    TVM_FFI_ICHECK_EQ(launch_status, musaSuccess)
        << stage_name << " post-call status failed: "
        << musaGetErrorString(launch_status);
    return;
  }

  std::lock_guard<std::mutex> lock(g_mate8_ragged_gemm_mutex);
  ragged_moe_gemm_8bit(input_a,
                       input_b,
                       ragged_tokens_info,
                       scale_granularity_mnk,
                       out,
                       alignment_m);
  const auto launch_status = musaGetLastError();
  TVM_FFI_ICHECK_EQ(launch_status, musaSuccess)
      << stage_name << " serialized post-call status failed: "
      << musaGetErrorString(launch_status);
  const auto status = musaStreamSynchronize(stream);
  TVM_FFI_ICHECK_EQ(status, musaSuccess)
      << stage_name << " serialized stream sync failed: "
      << musaGetErrorString(status);
}

inline int64_t env_int64(const char* name, int64_t default_value) {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') {
    return default_value;
  }
  char* end = nullptr;
  const int64_t value = std::strtoll(env, &end, 10);
  return end == env ? default_value : value;
}

inline std::shared_ptr<Mate8WeightWorkspace> get_or_create_mate8_weight_workspace(
    DLDevice device,
    int64_t num_experts,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t hidden_scale_cols,
    int64_t inter_scale_cols,
    int64_t w13_n_blocks,
    int64_t w2_n_blocks) {
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT_WEIGHT_WORKSPACE_CACHE",
                        true)) {
    return nullptr;
  }

  const Mate8WeightWorkspaceKey key{device.device_id,
                                    num_experts,
                                    hidden_size,
                                    local_intermediate_size,
                                    hidden_scale_cols,
                                    inter_scale_cols,
                                    w13_n_blocks,
                                    w2_n_blocks};

  std::lock_guard<std::mutex> lock(g_mate8_weight_workspace_cache_mutex);
  auto it = g_mate8_weight_workspace_cache.find(key);
  if (it != g_mate8_weight_workspace_cache.end()) {
    return it->second;
  }

  auto workspace = std::make_shared<Mate8WeightWorkspace>();
  workspace->w13_fp8 =
      alloc_tensor(ffi::Shape{num_experts, 2 * local_intermediate_size,
                              hidden_size},
                   kUInt8,
                   device);
  workspace->w13_scale_f32 =
      alloc_tensor(ffi::Shape{num_experts, w13_n_blocks, hidden_scale_cols},
                   kFloat32,
                   device);
  workspace->w2_fp8 =
      alloc_tensor(ffi::Shape{num_experts, hidden_size,
                              local_intermediate_size},
                   kUInt8,
                   device);
  workspace->w2_scale_f32 =
      alloc_tensor(ffi::Shape{num_experts, w2_n_blocks, inter_scale_cols},
                   kFloat32,
                   device);
  g_mate8_weight_workspace_cache.emplace(key, workspace);
  return workspace;
}

inline std::shared_ptr<Mate8PersistentWeightCache>
get_or_create_mate8_persistent_weight_cache(
    ffi::TensorView w13_packed,
    ffi::TensorView w13_scale,
    ffi::TensorView w2_packed,
    ffi::TensorView w2_scale,
    int64_t num_experts,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t slots,
    int64_t hidden_scale_cols,
    int64_t inter_scale_cols,
    int64_t w13_n_blocks,
    int64_t w2_n_blocks,
    musaStream_t stream) {
  const Mate8PersistentWeightCacheKey key{
      reinterpret_cast<uintptr_t>(w13_packed.data_ptr()),
      reinterpret_cast<uintptr_t>(w13_scale.data_ptr()),
      reinterpret_cast<uintptr_t>(w2_packed.data_ptr()),
      reinterpret_cast<uintptr_t>(w2_scale.data_ptr()),
      w13_packed.device().device_id,
      num_experts,
      hidden_size,
      local_intermediate_size,
      slots};

  std::lock_guard<std::mutex> lock(g_mate8_persistent_weight_cache_mutex);
  auto it = g_mate8_persistent_weight_cache.find(key);
  if (it != g_mate8_persistent_weight_cache.end()) {
    return it->second;
  }

  auto cache = std::make_shared<Mate8PersistentWeightCache>();
  cache->slots = slots;
  cache->w13_fp8 =
      alloc_tensor(ffi::Shape{slots, 2 * local_intermediate_size, hidden_size},
                   kUInt8,
                   w13_packed.device());
  cache->w13_scale_f32 =
      alloc_tensor(ffi::Shape{slots, w13_n_blocks, hidden_scale_cols},
                   kFloat32,
                   w13_packed.device());
  cache->w2_fp8 =
      alloc_tensor(ffi::Shape{slots, hidden_size, local_intermediate_size},
                   kUInt8,
                   w13_packed.device());
  cache->w2_scale_f32 =
      alloc_tensor(ffi::Shape{slots, w2_n_blocks, inter_scale_cols},
                   kFloat32,
                   w13_packed.device());
  cache->expert_to_slot =
      alloc_tensor(ffi::Shape{num_experts}, kInt32, w13_packed.device());
  cache->slot_to_expert =
      alloc_tensor(ffi::Shape{slots}, kInt32, w13_packed.device());
  cache->next_victim =
      alloc_tensor(ffi::Shape{1}, kInt32, w13_packed.device());

  const auto map_status = musaMemsetAsync(cache->expert_to_slot.data_ptr(),
                                          0xff,
                                          sizeof(int32_t) * num_experts,
                                          stream);
  TVM_FFI_ICHECK_EQ(map_status, musaSuccess)
      << "Mate8 persistent expert_to_slot init failed: "
      << musaGetErrorString(map_status);
  const auto slots_status = musaMemsetAsync(cache->slot_to_expert.data_ptr(),
                                            0xff,
                                            sizeof(int32_t) * slots,
                                            stream);
  TVM_FFI_ICHECK_EQ(slots_status, musaSuccess)
      << "Mate8 persistent slot_to_expert init failed: "
      << musaGetErrorString(slots_status);
  const auto victim_status = musaMemsetAsync(
      cache->next_victim.data_ptr(), 0, sizeof(int32_t), stream);
  TVM_FFI_ICHECK_EQ(victim_status, musaSuccess)
      << "Mate8 persistent next_victim init failed: "
      << musaGetErrorString(victim_status);

  g_mate8_persistent_weight_cache.emplace(key, cache);
  return cache;
}

inline std::shared_ptr<Mate8ExecutionWorkspace>
get_or_create_mate8_execution_workspace(DLDevice device,
                                        DLDataType input_dtype,
                                        int64_t grouped_rows,
                                        int64_t num_assignments,
                                        int64_t num_experts,
                                        int64_t hidden_size,
                                        int64_t local_intermediate_size,
                                        int64_t hidden_scale_cols,
                                        int64_t inter_scale_cols) {
  const Mate8ExecutionWorkspaceKey key{
      device.device_id,
      grouped_rows,
      num_assignments,
      num_experts,
      hidden_size,
      local_intermediate_size,
      hidden_scale_cols,
      inter_scale_cols,
      input_dtype.code,
      input_dtype.bits};

  std::lock_guard<std::mutex> lock(
      g_mate8_execution_workspace_cache_mutex);
  auto it = g_mate8_execution_workspace_cache.find(key);
  if (it != g_mate8_execution_workspace_cache.end()) {
    return it->second;
  }

  auto workspace = std::make_shared<Mate8ExecutionWorkspace>();
  workspace->active_experts =
      alloc_tensor(ffi::Shape{num_experts}, kInt32, device);
  workspace->active_slots =
      alloc_tensor(ffi::Shape{num_assignments}, kInt32, device);
  workspace->cache_miss_flags =
      alloc_tensor(ffi::Shape{num_assignments}, kInt32, device);
  workspace->aligned_active_offsets =
      alloc_tensor(ffi::Shape{num_experts + 1}, kInt32, device);
  workspace->sorted_grouped_rows =
      alloc_tensor(ffi::Shape{num_assignments}, kInt32, device);
  workspace->assignment_input =
      alloc_tensor(ffi::Shape{grouped_rows, hidden_size}, input_dtype, device);
  workspace->m_indices =
      alloc_tensor(ffi::Shape{grouped_rows}, kInt32, device);
  workspace->assignment_to_row =
      alloc_tensor(ffi::Shape{num_assignments}, kInt32, device);
  workspace->assignment_input_fp8 =
      alloc_tensor(ffi::Shape{grouped_rows, hidden_size}, kUInt8, device);
  workspace->assignment_input_scale =
      alloc_tensor(ffi::Shape{grouped_rows, hidden_scale_cols},
                   kFloat32,
                   device);
  workspace->gate_up =
      alloc_tensor(ffi::Shape{grouped_rows, 2 * local_intermediate_size},
                   input_dtype,
                   device);
  workspace->activated =
      alloc_tensor(ffi::Shape{grouped_rows, local_intermediate_size},
                   input_dtype,
                   device);
  workspace->activated_fp8 =
      alloc_tensor(ffi::Shape{grouped_rows, local_intermediate_size},
                   kUInt8,
                   device);
  workspace->activated_scale =
      alloc_tensor(ffi::Shape{grouped_rows, inter_scale_cols},
                   kFloat32,
                   device);
  workspace->assignment_output =
      alloc_tensor(ffi::Shape{grouped_rows, hidden_size}, input_dtype, device);
  g_mate8_execution_workspace_cache.emplace(key, workspace);
  return workspace;
}

inline void log_mate8_counts_if_enabled(
    int64_t device_id,
    int64_t num_tokens,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t topk,
    int64_t num_experts,
    int64_t active_count,
    int64_t grouped_rows,
    int64_t max_rows_per_expert,
    const std::vector<int32_t>& host_counts) {
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT_LOG_COUNTS", false)) {
    return;
  }
  std::vector<std::pair<int32_t, int32_t>> counts;
  counts.reserve(host_counts.size());
  int64_t total_local_assignments = 0;
  for (int64_t expert = 0; expert < static_cast<int64_t>(host_counts.size());
       ++expert) {
    const int32_t count = host_counts[expert];
    total_local_assignments += count;
    if (count > 0) {
      counts.emplace_back(count, static_cast<int32_t>(expert));
    }
  }
  std::sort(counts.begin(),
            counts.end(),
            [](const auto& lhs, const auto& rhs) {
              if (lhs.first != rhs.first) {
                return lhs.first > rhs.first;
              }
              return lhs.second < rhs.second;
            });
  std::string line =
      "[fp4_grouped_moe Mate8 counts] dev=" + std::to_string(device_id) +
      " T=" + std::to_string(num_tokens) +
      " H=" + std::to_string(hidden_size) +
      " I=" + std::to_string(local_intermediate_size) +
      " topk=" + std::to_string(topk) +
      " E=" + std::to_string(num_experts) +
      " active=" + std::to_string(active_count) +
      " grouped_rows=" + std::to_string(grouped_rows) +
      " max_rows=" + std::to_string(max_rows_per_expert) +
      " local_assignments=" + std::to_string(total_local_assignments) +
      " top=";
  const size_t limit = std::min<size_t>(counts.size(), 8);
  for (size_t i = 0; i < limit; ++i) {
    if (i != 0) {
      line += ",";
    }
    line += std::to_string(counts[i].second) + ":" +
            std::to_string(counts[i].first);
  }
  line += " counts=";
  for (size_t i = 0; i < host_counts.size(); ++i) {
    if (i != 0) {
      line += ",";
    }
    line += std::to_string(host_counts[i]);
  }
  std::fprintf(stderr, "%s\n", line.c_str());
}

inline int64_t ceil_div_int64(int64_t value, int64_t divisor) {
  return (value + divisor - 1) / divisor;
}

inline int64_t align_up_int64(int64_t value, int64_t alignment) {
  return ceil_div_int64(value, alignment) * alignment;
}

inline int64_t clamp_chunk(int64_t value, int64_t default_value) {
  if (value <= 0) {
    value = default_value;
  }
  return std::max<int64_t>(32, value);
}

__device__ __forceinline__ float e8m0_to_float(uint8_t value) {
  return __uint_as_float(static_cast<uint32_t>(value) << 23);
}

__device__ __forceinline__ float fp4_value(uint8_t code) {
  const uint8_t mag = code & 0x7;
  float value = 0.0f;
  if (mag <= 4) {
    value = 0.5f * static_cast<float>(mag);
  } else if (mag == 5) {
    value = 3.0f;
  } else if (mag == 6) {
    value = 4.0f;
  } else {
    value = 6.0f;
  }
  return (code & 0x8) ? -value : value;
}

__device__ __forceinline__ float load_fp4_weight(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scale,
    int64_t row,
    int64_t logical_col,
    int64_t packed_cols,
    int64_t scale_cols) {
  const int64_t packed_col = logical_col >> 1;
  const uint8_t byte = packed[row * packed_cols + packed_col];
  const uint8_t code = (logical_col & 1) ? (byte >> 4) : (byte & 0x0f);
  const uint8_t scale_byte = scale[row * scale_cols + logical_col / 32];
  return fp4_value(code) * e8m0_to_float(scale_byte);
}

__device__ __forceinline__ uint8_t float_to_e4m3(float value) {
  return static_cast<uint8_t>(
      __musa_cvt_float_to_fp8(value, __MT_SATFINITE, __MT_E4M3));
}

template <typename scalar_t>
__global__ void init_assignment_to_row_kernel(int32_t* __restrict__ assignment_to_row,
                                              int64_t num_assignments) {
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
       idx < num_assignments;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    assignment_to_row[idx] = -1;
  }
}

__global__ void build_static_mate8_offsets_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ aligned_active_offsets,
    int64_t num_experts) {
  if (blockIdx.x != 0 || threadIdx.x != 0) {
    return;
  }
  int64_t offset = 0;
  for (int64_t expert = 0; expert < num_experts; ++expert) {
    active_experts[expert] = static_cast<int32_t>(expert);
    aligned_active_offsets[expert] = static_cast<int32_t>(offset);
    const int64_t count = max(static_cast<int64_t>(expert_counts[expert]), 0L);
    if (count > 0) {
      offset += ((count + kMateAlignmentM - 1) / kMateAlignmentM) *
                kMateAlignmentM;
    }
  }
  aligned_active_offsets[num_experts] = static_cast<int32_t>(offset);
}

__global__ void build_static_mate8_assignment_rows_kernel(
    const int32_t* __restrict__ assignment_indices,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ aligned_active_offsets,
    int32_t* __restrict__ sorted_grouped_rows,
    int32_t* __restrict__ m_indices,
    int32_t* __restrict__ assignment_to_row,
    int64_t num_assignments,
    int64_t num_experts) {
  for (int64_t sorted_row = blockIdx.x * blockDim.x + threadIdx.x;
       sorted_row < num_assignments;
       sorted_row += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    int64_t expert = -1;
    int64_t row_in_expert = -1;
    for (int64_t candidate = 0; candidate < num_experts; ++candidate) {
      const int64_t count =
          max(static_cast<int64_t>(expert_counts[candidate]), 0L);
      const int64_t begin = expert_offsets[candidate];
      if (sorted_row >= begin && sorted_row < begin + count) {
        expert = candidate;
        row_in_expert = sorted_row - begin;
        break;
      }
    }
    if (expert < 0) {
      continue;
    }

    const int64_t grouped_row =
        static_cast<int64_t>(aligned_active_offsets[expert]) + row_in_expert;
    const int32_t assignment = assignment_indices[sorted_row];
    if (assignment < 0 || assignment >= num_assignments) {
      continue;
    }
    sorted_grouped_rows[sorted_row] = static_cast<int32_t>(grouped_row);
    m_indices[grouped_row] = static_cast<int32_t>(expert);
    assignment_to_row[assignment] = static_cast<int32_t>(grouped_row);
  }
}

template <typename scalar_t>
__global__ void scatter_static_mate8_assignments_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ assignment_indices,
    const int32_t* __restrict__ sorted_grouped_rows,
    scalar_t* __restrict__ assignment_input,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden_size) {
  const int64_t num_assignments = num_tokens * topk;
  const int64_t total = num_assignments * hidden_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t sorted_row = idx / hidden_size;
    const int64_t grouped_row = sorted_grouped_rows[sorted_row];
    if (grouped_row < 0) {
      continue;
    }
    const int64_t assignment = assignment_indices[sorted_row];
    if (assignment < 0 || assignment >= num_assignments) {
      continue;
    }
    const int64_t hidden_idx = idx - sorted_row * hidden_size;
    assignment_input[grouped_row * hidden_size + hidden_idx] =
        input[(assignment / topk) * hidden_size + hidden_idx];
  }
}

template <typename scalar_t>
__global__ void prepare_t1_mate8_assignments_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ local_expert_ids,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ aligned_active_offsets,
    scalar_t* __restrict__ assignment_input,
    int32_t* __restrict__ m_indices,
    int32_t* __restrict__ assignment_to_row,
    int64_t topk,
    int64_t hidden_size) {
  const int64_t assignment = blockIdx.x;
  if (assignment >= topk) {
    return;
  }

  const int32_t expert = local_expert_ids[assignment];
  const int64_t grouped_row = assignment * kMateAlignmentM;
  if (threadIdx.x == 0) {
    active_experts[assignment] = expert;
    aligned_active_offsets[assignment] = static_cast<int32_t>(grouped_row);
    if (assignment + 1 == topk) {
      aligned_active_offsets[topk] =
          static_cast<int32_t>(topk * kMateAlignmentM);
    }
    if (expert >= 0) {
      m_indices[grouped_row] = static_cast<int32_t>(assignment);
      assignment_to_row[assignment] = static_cast<int32_t>(grouped_row);
    }
  }

  if (expert < 0) {
    return;
  }
  for (int64_t h = threadIdx.x; h < hidden_size; h += blockDim.x) {
    assignment_input[grouped_row * hidden_size + h] = input[h];
  }
}

template <typename scalar_t>
__global__ void prepare_t1_mate8_persistent_assignments_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ local_expert_ids,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ active_slots,
    int32_t* __restrict__ cache_miss_flags,
    int32_t* __restrict__ aligned_active_offsets,
    scalar_t* __restrict__ assignment_input,
    int32_t* __restrict__ m_indices,
    int32_t* __restrict__ assignment_to_row,
    int32_t* __restrict__ expert_to_slot,
    int32_t* __restrict__ slot_to_expert,
    int32_t* __restrict__ next_victim,
    int64_t topk,
    int64_t hidden_size,
    int64_t num_experts,
    int64_t cache_slots) {
  __shared__ int32_t used_slots[64];
  for (int64_t slot = threadIdx.x; slot < cache_slots; slot += blockDim.x) {
    used_slots[slot] = 0;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int32_t victim = next_victim[0];
    for (int64_t assignment = 0; assignment < topk; ++assignment) {
      const int32_t expert = local_expert_ids[assignment];
      const int64_t grouped_row = assignment * kMateAlignmentM;
      active_experts[assignment] = expert;
      active_slots[assignment] = -1;
      cache_miss_flags[assignment] = 0;
      aligned_active_offsets[assignment] =
          static_cast<int32_t>(grouped_row);

      if (expert < 0 || expert >= num_experts) {
        continue;
      }

      int32_t slot = expert_to_slot[expert];
      if (slot < 0 || slot >= cache_slots ||
          slot_to_expert[slot] != expert) {
        slot = -1;
        for (int64_t candidate = 0; candidate < cache_slots; ++candidate) {
          if (slot_to_expert[candidate] < 0 && !used_slots[candidate]) {
            slot = static_cast<int32_t>(candidate);
            break;
          }
        }
        if (slot < 0) {
          for (int64_t offset = 0; offset < cache_slots; ++offset) {
            const int32_t candidate =
                static_cast<int32_t>((victim + offset) % cache_slots);
            if (!used_slots[candidate]) {
              slot = candidate;
              break;
            }
          }
        }
        if (slot < 0) {
          continue;
        }

        const int32_t old_expert = slot_to_expert[slot];
        if (old_expert >= 0 && old_expert < num_experts) {
          expert_to_slot[old_expert] = -1;
        }
        slot_to_expert[slot] = expert;
        expert_to_slot[expert] = slot;
        cache_miss_flags[assignment] = 1;
        victim = (slot + 1) % cache_slots;
      }

      used_slots[slot] = 1;
      active_slots[assignment] = slot;
      m_indices[grouped_row] = slot;
      assignment_to_row[assignment] = static_cast<int32_t>(grouped_row);
    }
    aligned_active_offsets[topk] =
        static_cast<int32_t>(topk * kMateAlignmentM);
    next_victim[0] = victim;
  }
  __syncthreads();

  const int64_t total = topk * hidden_size;
  for (int64_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const int64_t assignment = idx / hidden_size;
    const int64_t h = idx - assignment * hidden_size;
    if (active_slots[assignment] >= 0) {
      assignment_input[assignment * kMateAlignmentM * hidden_size + h] =
          input[h];
    }
  }
}

template <typename scalar_t>
__global__ void prepare_grouped_ragged_assignments_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ assignment_indices,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ aligned_active_offsets,
    scalar_t* __restrict__ assignment_input,
    int32_t* __restrict__ m_indices,
    int32_t* __restrict__ assignment_to_row,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden_size,
    int64_t active_count,
    int64_t max_rows_per_expert,
    bool m_indices_use_expert_id) {
  const int64_t total = active_count * max_rows_per_expert * hidden_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t h = idx % hidden_size;
    const int64_t row_in_expert = (idx / hidden_size) % max_rows_per_expert;
    const int64_t active_idx = idx / (max_rows_per_expert * hidden_size);
    const int64_t expert = active_experts[active_idx];
    const int64_t count = expert_counts[expert];
    const int64_t aligned_count =
        count > 0 ? ((count + kMateAlignmentM - 1) / kMateAlignmentM) *
                        kMateAlignmentM
                  : 0;
    if (row_in_expert >= aligned_count) {
      continue;
    }

    const int64_t grouped_row = aligned_active_offsets[active_idx] + row_in_expert;
    if (h == 0) {
      m_indices[grouped_row] =
          row_in_expert < count
              ? static_cast<int32_t>(m_indices_use_expert_id ? expert
                                                             : active_idx)
              : -1;
    }

    scalar_t value = static_cast<scalar_t>(0.0f);
    if (row_in_expert < count) {
      const int64_t assignment =
          assignment_indices[expert_offsets[expert] + row_in_expert];
      if (assignment >= 0 && assignment < num_tokens * topk) {
        value = input[(assignment / topk) * hidden_size + h];
        if (h == 0) {
          assignment_to_row[assignment] = static_cast<int32_t>(grouped_row);
        }
      }
    }
    assignment_input[grouped_row * hidden_size + h] = value;
  }
}

template <typename scalar_t>
__global__ void dequant_w13_chunk_kernel(
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    const int32_t* __restrict__ active_experts,
    scalar_t* __restrict__ w13_dequant,
    int64_t active_count,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t inter_start,
    int64_t inter_chunk,
    int64_t w13_packed_cols,
    int64_t w13_scale_cols) {
  const int64_t rows_per_expert = inter_chunk * 2;
  const int64_t total = active_count * rows_per_expert * hidden_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t h = idx % hidden_size;
    const int64_t row_in_expert = (idx / hidden_size) % rows_per_expert;
    const int64_t active_idx = idx / (rows_per_expert * hidden_size);
    const int64_t expert = active_experts[active_idx];
    const int64_t logical_row =
        row_in_expert < inter_chunk
            ? inter_start + row_in_expert
            : local_intermediate_size + inter_start +
                  (row_in_expert - inter_chunk);
    const int64_t expert_offset =
        expert * 2 * local_intermediate_size * w13_packed_cols;
    const int64_t scale_offset =
        expert * 2 * local_intermediate_size * w13_scale_cols;
    const float value = load_fp4_weight(w13_packed + expert_offset,
                                        w13_scale + scale_offset,
                                        logical_row,
                                        h,
                                        w13_packed_cols,
                                        w13_scale_cols);
    w13_dequant[idx] = static_cast<scalar_t>(value);
  }
}

template <typename scalar_t>
__global__ void swiglu_chunk_kernel(const scalar_t* __restrict__ gate_up,
                                    const int32_t* __restrict__ m_indices,
                                    scalar_t* __restrict__ activated,
                                    int64_t grouped_rows,
                                    int64_t local_intermediate_size,
                                    int64_t inter_start,
                                    int64_t inter_chunk,
                                    float swiglu_limit) {
  const int64_t total = grouped_rows * inter_chunk;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t assignment = idx / inter_chunk;
    const int64_t i = idx - assignment * inter_chunk;
    float value = 0.0f;
    if (m_indices[assignment] >= 0) {
      float gate = static_cast<float>(gate_up[assignment * (2 * inter_chunk) + i]);
      float up =
          static_cast<float>(gate_up[assignment * (2 * inter_chunk) +
                                    inter_chunk + i]);
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      value = (gate / (1.0f + expf(-gate))) * up;
    }
    activated[assignment * local_intermediate_size + inter_start + i] =
        static_cast<scalar_t>(value);
  }
}

template <typename scalar_t>
__global__ void swiglu_t1_assignment_rows_kernel(
    const scalar_t* __restrict__ gate_up,
    const int32_t* __restrict__ assignment_to_row,
    scalar_t* __restrict__ activated,
    int64_t topk,
    int64_t local_intermediate_size,
    float swiglu_limit) {
  const int64_t assignment = blockIdx.x;
  if (assignment >= topk) {
    return;
  }
  const int32_t row = assignment_to_row[assignment];
  if (row < 0) {
    return;
  }

  for (int64_t i = threadIdx.x; i < local_intermediate_size;
       i += blockDim.x) {
    float gate = static_cast<float>(
        gate_up[static_cast<int64_t>(row) *
                    (2 * local_intermediate_size) +
                i]);
    float up = static_cast<float>(
        gate_up[static_cast<int64_t>(row) *
                    (2 * local_intermediate_size) +
                local_intermediate_size + i]);
    if (swiglu_limit > 0.0f) {
      gate = fminf(gate, swiglu_limit);
      up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
    }
    const float value = (gate / (1.0f + expf(-gate))) * up;
    activated[static_cast<int64_t>(row) * local_intermediate_size + i] =
        static_cast<scalar_t>(value);
  }
}

template <typename scalar_t>
__global__ void dequant_w2_chunk_kernel(
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    const int32_t* __restrict__ active_experts,
    scalar_t* __restrict__ w2_dequant,
    int64_t active_count,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t hidden_start,
    int64_t hidden_chunk,
    int64_t w2_packed_cols,
    int64_t w2_scale_cols) {
  const int64_t total = active_count * hidden_chunk * local_intermediate_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t i = idx % local_intermediate_size;
    const int64_t row_in_expert =
        (idx / local_intermediate_size) % hidden_chunk;
    const int64_t active_idx = idx / (hidden_chunk * local_intermediate_size);
    const int64_t expert = active_experts[active_idx];
    const int64_t logical_row = hidden_start + row_in_expert;
    const int64_t expert_offset = expert * hidden_size * w2_packed_cols;
    const int64_t scale_offset = expert * hidden_size * w2_scale_cols;
    const float value = load_fp4_weight(w2_packed + expert_offset,
                                        w2_scale + scale_offset,
                                        logical_row,
                                        i,
                                        w2_packed_cols,
                                        w2_scale_cols);
    w2_dequant[idx] = static_cast<scalar_t>(value);
  }
}

template <typename scalar_t>
__global__ void dequant_w13_all_kernel(
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    scalar_t* __restrict__ w13_dequant,
    int64_t num_experts,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t w13_packed_cols,
    int64_t w13_scale_cols) {
  const int64_t rows_per_expert = 2 * local_intermediate_size;
  const int64_t total = num_experts * rows_per_expert * hidden_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t h = idx % hidden_size;
    const int64_t row = (idx / hidden_size) % rows_per_expert;
    const int64_t expert = idx / (rows_per_expert * hidden_size);
    const int64_t expert_offset = expert * rows_per_expert * w13_packed_cols;
    const int64_t scale_offset = expert * rows_per_expert * w13_scale_cols;
    const float value = load_fp4_weight(w13_packed + expert_offset,
                                        w13_scale + scale_offset,
                                        row,
                                        h,
                                        w13_packed_cols,
                                        w13_scale_cols);
    w13_dequant[idx] = static_cast<scalar_t>(value);
  }
}

template <typename scalar_t>
__global__ void dequant_w2_all_kernel(
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    scalar_t* __restrict__ w2_dequant,
    int64_t num_experts,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t w2_packed_cols,
    int64_t w2_scale_cols) {
  const int64_t total = num_experts * hidden_size * local_intermediate_size;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t i = idx % local_intermediate_size;
    const int64_t row = (idx / local_intermediate_size) % hidden_size;
    const int64_t expert = idx / (hidden_size * local_intermediate_size);
    const int64_t expert_offset = expert * hidden_size * w2_packed_cols;
    const int64_t scale_offset = expert * hidden_size * w2_scale_cols;
    const float value = load_fp4_weight(w2_packed + expert_offset,
                                        w2_scale + scale_offset,
                                        row,
                                        i,
                                        w2_packed_cols,
                                        w2_scale_cols);
    w2_dequant[idx] = static_cast<scalar_t>(value);
  }
}

template <typename scalar_t>
__global__ void reduce_topk_chunk_kernel(
    const scalar_t* __restrict__ assignment_output,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ assignment_to_row,
    scalar_t* __restrict__ output,
    int64_t num_tokens,
    int64_t topk,
    int64_t hidden_size,
    int64_t hidden_start,
    int64_t hidden_chunk) {
  const int64_t total = num_tokens * hidden_chunk;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t token = idx / hidden_chunk;
    const int64_t h = idx - token * hidden_chunk;
    float acc = 0.0f;
    for (int64_t k = 0; k < topk; ++k) {
      const int64_t assignment = token * topk + k;
      const int32_t grouped_row = assignment_to_row[assignment];
      if (grouped_row >= 0) {
        acc += topk_weights[assignment] *
               static_cast<float>(
                   assignment_output[static_cast<int64_t>(grouped_row) *
                                     hidden_chunk + h]);
      }
    }
    output[token * hidden_size + hidden_start + h] = static_cast<scalar_t>(acc);
  }
}

__global__ void fill_float_kernel(float* __restrict__ data,
                                  int64_t numel,
                                  float value) {
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < numel;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    data[idx] = value;
  }
}

template <typename scalar_t>
__global__ void quantize_rows_to_fp8_kernel(
    const scalar_t* __restrict__ input,
    uint8_t* __restrict__ output,
    float* __restrict__ scale,
    int64_t rows,
    int64_t cols,
    int64_t scale_cols) {
  const int64_t row = blockIdx.x;
  const int64_t scale_col = blockIdx.y;
  const int64_t col_start = scale_col * 128;
  const int64_t col_end =
      cols < col_start + 128 ? cols : col_start + 128;

  __shared__ float max_parts[kBlockSize];
  float max_abs = 0.0f;
  if (row < rows) {
    for (int64_t col = col_start + threadIdx.x; col < col_end;
         col += blockDim.x) {
      max_abs = fmaxf(max_abs,
                      fabsf(static_cast<float>(input[row * cols + col])));
    }
  }
  max_parts[threadIdx.x] = max_abs;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      max_parts[threadIdx.x] =
          fmaxf(max_parts[threadIdx.x], max_parts[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  const float block_scale =
      max_parts[0] > 0.0f ? max_parts[0] / kFp8E4M3Max : 1.0f;
  if (threadIdx.x == 0 && row < rows) {
    scale[row * scale_cols + scale_col] = block_scale;
  }
  __syncthreads();

  if (row < rows) {
    for (int64_t col = col_start + threadIdx.x; col < col_end;
         col += blockDim.x) {
      const float value =
          static_cast<float>(input[row * cols + col]) / block_scale;
      output[row * cols + col] = float_to_e4m3(value);
    }
  }
}

template <typename scalar_t>
__global__ void quantize_t1_assignment_rows_to_fp8_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ assignment_to_row,
    uint8_t* __restrict__ output,
    float* __restrict__ scale,
    int64_t topk,
    int64_t cols,
    int64_t scale_cols) {
  const int64_t assignment = blockIdx.x;
  const int64_t scale_col = blockIdx.y;
  if (assignment >= topk || scale_col >= scale_cols) {
    return;
  }
  const int32_t row = assignment_to_row[assignment];
  if (row < 0) {
    return;
  }

  const int64_t col_start = scale_col * 128;
  const int64_t col_end =
      cols < col_start + 128 ? cols : col_start + 128;
  __shared__ float max_parts[kBlockSize];
  float max_abs = 0.0f;
  for (int64_t col = col_start + threadIdx.x; col < col_end;
       col += blockDim.x) {
    max_abs = fmaxf(
        max_abs, fabsf(static_cast<float>(input[row * cols + col])));
  }
  max_parts[threadIdx.x] = max_abs;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      max_parts[threadIdx.x] =
          fmaxf(max_parts[threadIdx.x], max_parts[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  const float block_scale =
      max_parts[0] > 0.0f ? max_parts[0] / kFp8E4M3Max : 1.0f;
  if (threadIdx.x == 0) {
    scale[static_cast<int64_t>(row) * scale_cols + scale_col] = block_scale;
  }
  __syncthreads();

  for (int64_t col = col_start + threadIdx.x; col < col_end;
       col += blockDim.x) {
    const float value =
        static_cast<float>(input[static_cast<int64_t>(row) * cols + col]) /
        block_scale;
    output[static_cast<int64_t>(row) * cols + col] =
        float_to_e4m3(value);
  }
}

__global__ void fp4_weight_to_fp8_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ fp4_scale,
    const int32_t* __restrict__ active_experts,
    uint8_t* __restrict__ output,
    int64_t active_count,
    int64_t rows_per_expert,
    int64_t logical_cols,
    int64_t packed_cols,
    int64_t scale_cols) {
  const int64_t total = active_count * rows_per_expert * logical_cols;
  for (int64_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    const int64_t col = idx % logical_cols;
    const int64_t row = (idx / logical_cols) % rows_per_expert;
    const int64_t active_idx = idx / (rows_per_expert * logical_cols);
    const int64_t expert = active_experts[active_idx];
    const int64_t expert_offset = expert * rows_per_expert * packed_cols;
    const int64_t scale_offset = expert * rows_per_expert * scale_cols;
    const float value = load_fp4_weight(packed + expert_offset,
                                        fp4_scale + scale_offset,
                                        row,
                                        col,
                                        packed_cols,
                                        scale_cols);
    output[idx] = float_to_e4m3(value);
  }
}

__global__ void fp4_weight_blockwise_to_fp8_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ fp4_scale,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ destination_slots,
    const int32_t* __restrict__ cache_miss_flags,
    uint8_t* __restrict__ output,
    float* __restrict__ output_scale,
    int64_t active_count,
    int64_t rows_per_expert,
    int64_t logical_cols,
    int64_t packed_cols,
    int64_t scale_cols,
    int64_t n_blocks,
    int64_t k_blocks) {
  const int64_t active_idx = blockIdx.x;
  const int64_t n_block = blockIdx.y;
  const int64_t k_block = blockIdx.z;
  if (active_idx >= active_count || n_block >= n_blocks ||
      k_block >= k_blocks) {
    return;
  }

  const int64_t row_start = n_block * 128;
  const int64_t row_end = rows_per_expert < row_start + 128
                              ? rows_per_expert
                              : row_start + 128;
  const int64_t col_start = k_block * 128;
  const int64_t col_end =
      logical_cols < col_start + 128 ? logical_cols : col_start + 128;
  const int64_t expert = active_experts[active_idx];
  if (expert < 0 ||
      (cache_miss_flags != nullptr && cache_miss_flags[active_idx] == 0)) {
    return;
  }
  const int64_t output_expert = destination_slots == nullptr
                                    ? active_idx
                                    : destination_slots[active_idx];
  if (output_expert < 0) {
    return;
  }
  const int64_t expert_offset = expert * rows_per_expert * packed_cols;
  const int64_t fp4_scale_offset = expert * rows_per_expert * scale_cols;

  __shared__ float max_parts[kBlockSize];
  float max_abs = 0.0f;
  for (int64_t linear = threadIdx.x;
       linear < (row_end - row_start) * (col_end - col_start);
       linear += blockDim.x) {
    const int64_t row = row_start + linear / (col_end - col_start);
    const int64_t col = col_start + linear % (col_end - col_start);
    const float value = load_fp4_weight(packed + expert_offset,
                                        fp4_scale + fp4_scale_offset,
                                        row,
                                        col,
                                        packed_cols,
                                        scale_cols);
    max_abs = fmaxf(max_abs, fabsf(value));
  }
  max_parts[threadIdx.x] = max_abs;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      max_parts[threadIdx.x] =
          fmaxf(max_parts[threadIdx.x], max_parts[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  const float block_scale =
      max_parts[0] > 0.0f ? max_parts[0] / kFp8E4M3Max : 1.0f;
  if (threadIdx.x == 0) {
    output_scale[(output_expert * n_blocks + n_block) * k_blocks + k_block] =
        block_scale;
  }
  __syncthreads();

  for (int64_t linear = threadIdx.x;
       linear < (row_end - row_start) * (col_end - col_start);
       linear += blockDim.x) {
    const int64_t row = row_start + linear / (col_end - col_start);
    const int64_t col = col_start + linear % (col_end - col_start);
    const float value = load_fp4_weight(packed + expert_offset,
                                        fp4_scale + fp4_scale_offset,
                                        row,
                                        col,
                                        packed_cols,
                                        scale_cols);
    output[(output_expert * rows_per_expert + row) * logical_cols + col] =
        float_to_e4m3(value / block_scale);
  }
}

__device__ __forceinline__ float fp4_byte_max_abs(uint8_t value) {
  return fmaxf(fabsf(fp4_value(value & 0x0f)),
               fabsf(fp4_value(value >> 4)));
}

// Process one native FP4 scale group per iteration. Compared with the scalar
// kernel, this reuses one E8M0 scale for 32 weights and decodes both nibbles of
// each packed byte together while preserving the same 128x128 FP8 block scale.
__global__ void fp4_weight_blockwise_to_fp8_vectorized_kernel(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ fp4_scale,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ destination_slots,
    const int32_t* __restrict__ cache_miss_flags,
    uint8_t* __restrict__ output,
    float* __restrict__ output_scale,
    int64_t active_count,
    int64_t rows_per_expert,
    int64_t logical_cols,
    int64_t packed_cols,
    int64_t scale_cols,
    int64_t n_blocks,
    int64_t k_blocks) {
  const int64_t active_idx = blockIdx.x;
  const int64_t n_block = blockIdx.y;
  const int64_t k_block = blockIdx.z;
  if (active_idx >= active_count || n_block >= n_blocks ||
      k_block >= k_blocks) {
    return;
  }

  constexpr int64_t kFp4GroupSize = 32;
  constexpr int64_t kPackedBytesPerGroup = kFp4GroupSize / 2;
  const int64_t row_start = n_block * 128;
  const int64_t row_end = rows_per_expert < row_start + 128
                              ? rows_per_expert
                              : row_start + 128;
  const int64_t col_start = k_block * 128;
  const int64_t col_end =
      logical_cols < col_start + 128 ? logical_cols : col_start + 128;
  const int64_t rows_in_block = row_end - row_start;
  const int64_t cols_in_block = col_end - col_start;
  const int64_t groups_per_row =
      (cols_in_block + kFp4GroupSize - 1) / kFp4GroupSize;
  const int64_t groups_in_block = rows_in_block * groups_per_row;
  const int64_t expert = active_experts[active_idx];
  if (expert < 0 ||
      (cache_miss_flags != nullptr && cache_miss_flags[active_idx] == 0)) {
    return;
  }
  const int64_t output_expert = destination_slots == nullptr
                                    ? active_idx
                                    : destination_slots[active_idx];
  if (output_expert < 0) {
    return;
  }
  const int64_t expert_offset = expert * rows_per_expert * packed_cols;
  const int64_t fp4_scale_offset = expert * rows_per_expert * scale_cols;

  __shared__ float max_parts[kBlockSize];
  float max_abs = 0.0f;
  for (int64_t group_idx = threadIdx.x; group_idx < groups_in_block;
       group_idx += blockDim.x) {
    const int64_t row = row_start + group_idx / groups_per_row;
    const int64_t group_in_row = group_idx % groups_per_row;
    const int64_t group_col = col_start + group_in_row * kFp4GroupSize;
    const int64_t remaining_cols = col_end - group_col;
    const int64_t valid_cols = remaining_cols < kFp4GroupSize
                                   ? remaining_cols
                                   : kFp4GroupSize;
    const int64_t valid_bytes = (valid_cols + 1) / 2;
    const uint8_t scale_byte =
        fp4_scale[fp4_scale_offset + row * scale_cols + group_col / 32];
    const float group_scale = e8m0_to_float(scale_byte);
    const uint8_t* group_packed =
        packed + expert_offset + row * packed_cols + group_col / 2;

    if (valid_bytes == kPackedBytesPerGroup &&
        (reinterpret_cast<uintptr_t>(group_packed) & 0x0f) == 0) {
      const uint4 packed4 = *reinterpret_cast<const uint4*>(group_packed);
      const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed4);
#pragma unroll
      for (int byte_idx = 0; byte_idx < kPackedBytesPerGroup; ++byte_idx) {
        max_abs = fmaxf(max_abs,
                        fp4_byte_max_abs(bytes[byte_idx]) * group_scale);
      }
    } else {
      for (int64_t byte_idx = 0; byte_idx < valid_bytes; ++byte_idx) {
        max_abs = fmaxf(max_abs,
                        fp4_byte_max_abs(group_packed[byte_idx]) * group_scale);
      }
    }
  }
  max_parts[threadIdx.x] = max_abs;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      max_parts[threadIdx.x] =
          fmaxf(max_parts[threadIdx.x], max_parts[threadIdx.x + stride]);
    }
    __syncthreads();
  }

  const float block_scale =
      max_parts[0] > 0.0f ? max_parts[0] / kFp8E4M3Max : 1.0f;
  if (threadIdx.x == 0) {
    output_scale[(output_expert * n_blocks + n_block) * k_blocks + k_block] =
        block_scale;
  }
  __syncthreads();

  for (int64_t group_idx = threadIdx.x; group_idx < groups_in_block;
       group_idx += blockDim.x) {
    const int64_t row = row_start + group_idx / groups_per_row;
    const int64_t group_in_row = group_idx % groups_per_row;
    const int64_t group_col = col_start + group_in_row * kFp4GroupSize;
    const int64_t remaining_cols = col_end - group_col;
    const int64_t valid_cols = remaining_cols < kFp4GroupSize
                                   ? remaining_cols
                                   : kFp4GroupSize;
    const int64_t valid_bytes = (valid_cols + 1) / 2;
    const uint8_t scale_byte =
        fp4_scale[fp4_scale_offset + row * scale_cols + group_col / 32];
    const float multiplier = e8m0_to_float(scale_byte) / block_scale;
    const uint8_t* group_packed =
        packed + expert_offset + row * packed_cols + group_col / 2;
    uint8_t* group_output =
        output + (output_expert * rows_per_expert + row) * logical_cols +
        group_col;

    if (valid_bytes == kPackedBytesPerGroup &&
        (reinterpret_cast<uintptr_t>(group_packed) & 0x0f) == 0 &&
        (reinterpret_cast<uintptr_t>(group_output) & 0x01) == 0) {
      const uint4 packed4 = *reinterpret_cast<const uint4*>(group_packed);
      const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&packed4);
      uint16_t* output2 = reinterpret_cast<uint16_t*>(group_output);
#pragma unroll
      for (int byte_idx = 0; byte_idx < kPackedBytesPerGroup; ++byte_idx) {
        const uint8_t packed_byte = bytes[byte_idx];
        const uint8_t lo = float_to_e4m3(
            fp4_value(packed_byte & 0x0f) * multiplier);
        const uint8_t hi =
            float_to_e4m3(fp4_value(packed_byte >> 4) * multiplier);
        output2[byte_idx] =
            static_cast<uint16_t>(lo) | (static_cast<uint16_t>(hi) << 8);
      }
    } else {
      for (int64_t byte_idx = 0; byte_idx < valid_bytes; ++byte_idx) {
        const uint8_t packed_byte = group_packed[byte_idx];
        const int64_t col = byte_idx * 2;
        group_output[col] = float_to_e4m3(
            fp4_value(packed_byte & 0x0f) * multiplier);
        if (col + 1 < valid_cols) {
          group_output[col + 1] =
              float_to_e4m3(fp4_value(packed_byte >> 4) * multiplier);
        }
      }
    }
  }
}

struct DequantWeightCacheKey {
  uintptr_t w13_packed;
  uintptr_t w13_scale;
  uintptr_t w2_packed;
  uintptr_t w2_scale;
  int32_t device_id;
  int32_t dtype_code;
  int32_t dtype_bits;
  int32_t dtype_lanes;
  int64_t num_experts;
  int64_t hidden_size;
  int64_t local_intermediate_size;
  int64_t w13_packed_cols;
  int64_t w13_scale_cols;
  int64_t w2_packed_cols;
  int64_t w2_scale_cols;

  bool operator==(const DequantWeightCacheKey& other) const {
    return w13_packed == other.w13_packed &&
           w13_scale == other.w13_scale &&
           w2_packed == other.w2_packed &&
           w2_scale == other.w2_scale &&
           device_id == other.device_id &&
           dtype_code == other.dtype_code &&
           dtype_bits == other.dtype_bits &&
           dtype_lanes == other.dtype_lanes &&
           num_experts == other.num_experts &&
           hidden_size == other.hidden_size &&
           local_intermediate_size == other.local_intermediate_size &&
           w13_packed_cols == other.w13_packed_cols &&
           w13_scale_cols == other.w13_scale_cols &&
           w2_packed_cols == other.w2_packed_cols &&
           w2_scale_cols == other.w2_scale_cols;
  }
};

struct DequantWeightCacheKeyHash {
  static void combine(size_t& seed, size_t value) {
    seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
  }

  size_t operator()(const DequantWeightCacheKey& key) const {
    size_t seed = 0;
    combine(seed, static_cast<size_t>(key.w13_packed));
    combine(seed, static_cast<size_t>(key.w13_scale));
    combine(seed, static_cast<size_t>(key.w2_packed));
    combine(seed, static_cast<size_t>(key.w2_scale));
    combine(seed, static_cast<size_t>(key.device_id));
    combine(seed, static_cast<size_t>(key.dtype_code));
    combine(seed, static_cast<size_t>(key.dtype_bits));
    combine(seed, static_cast<size_t>(key.dtype_lanes));
    combine(seed, static_cast<size_t>(key.num_experts));
    combine(seed, static_cast<size_t>(key.hidden_size));
    combine(seed, static_cast<size_t>(key.local_intermediate_size));
    combine(seed, static_cast<size_t>(key.w13_packed_cols));
    combine(seed, static_cast<size_t>(key.w13_scale_cols));
    combine(seed, static_cast<size_t>(key.w2_packed_cols));
    combine(seed, static_cast<size_t>(key.w2_scale_cols));
    return seed;
  }
};

struct DequantWeightCacheEntry {
  ffi::Tensor w13;
  ffi::Tensor w2;
  int64_t bytes{0};
  std::mutex mutex;
  std::condition_variable cv;
  bool ready{false};
  bool failed{false};
};

std::mutex g_dequant_weight_cache_mutex;
std::unordered_map<DequantWeightCacheKey,
                   std::shared_ptr<DequantWeightCacheEntry>,
                   DequantWeightCacheKeyHash>
    g_dequant_weight_cache;
int64_t g_dequant_weight_cache_bytes = 0;

inline int64_t dtype_bytes(DLDataType dtype) {
  return (static_cast<int64_t>(dtype.bits) * dtype.lanes + 7) / 8;
}

inline int64_t dequant_weight_cache_entry_bytes(ffi::TensorView input,
                                                ffi::TensorView w13_packed) {
  const int64_t num_experts = w13_packed.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;
  const int64_t w13_elements =
      num_experts * 2 * local_intermediate_size * hidden_size;
  const int64_t w2_elements =
      num_experts * hidden_size * local_intermediate_size;
  return (w13_elements + w2_elements) * dtype_bytes(input.dtype());
}

inline bool dequant_weight_cache_has_capacity(int64_t entry_bytes) {
  const int64_t default_max_entry_bytes = 1LL * 1024 * 1024 * 1024;
  const int64_t max_entry_bytes =
      env_int64("XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_MAX_ENTRY_BYTES",
                default_max_entry_bytes);
  if (max_entry_bytes > 0 && entry_bytes > max_entry_bytes) {
    return false;
  }

  const int64_t max_entries =
      env_int64("XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_MAX_ENTRIES", 1);
  if (max_entries > 0 &&
      static_cast<int64_t>(g_dequant_weight_cache.size()) >= max_entries) {
    return false;
  }

  const int64_t default_max_bytes = 4LL * 1024 * 1024 * 1024;
  const int64_t max_bytes =
      env_int64("XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_MAX_BYTES",
                default_max_bytes);
  if (max_bytes > 0 &&
      g_dequant_weight_cache_bytes + entry_bytes > max_bytes) {
    return false;
  }

  return true;
}

inline DequantWeightCacheKey make_dequant_weight_cache_key(
    ffi::TensorView input,
    ffi::TensorView w13_packed,
    ffi::TensorView w13_scale,
    ffi::TensorView w2_packed,
    ffi::TensorView w2_scale) {
  DequantWeightCacheKey key{};
  key.w13_packed = reinterpret_cast<uintptr_t>(w13_packed.data_ptr());
  key.w13_scale = reinterpret_cast<uintptr_t>(w13_scale.data_ptr());
  key.w2_packed = reinterpret_cast<uintptr_t>(w2_packed.data_ptr());
  key.w2_scale = reinterpret_cast<uintptr_t>(w2_scale.data_ptr());
  key.device_id = input.device().device_id;
  key.dtype_code = input.dtype().code;
  key.dtype_bits = input.dtype().bits;
  key.dtype_lanes = input.dtype().lanes;
  key.num_experts = w13_packed.size(0);
  key.hidden_size = input.size(1);
  key.local_intermediate_size = w13_packed.size(1) / 2;
  key.w13_packed_cols = w13_packed.size(2);
  key.w13_scale_cols = w13_scale.size(2);
  key.w2_packed_cols = w2_packed.size(2);
  key.w2_scale_cols = w2_scale.size(2);
  return key;
}

template <typename scalar_t>
void populate_dequant_weight_cache_entry(
    const std::shared_ptr<DequantWeightCacheEntry>& entry,
    ffi::TensorView input,
    ffi::TensorView w13_packed,
    ffi::TensorView w13_scale,
    ffi::TensorView w2_packed,
    ffi::TensorView w2_scale,
    musaStream_t stream) {
  const int64_t num_experts = w13_packed.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;

  entry->w13 =
      alloc_tensor(ffi::Shape{num_experts, 2 * local_intermediate_size,
                              hidden_size},
                   input.dtype(),
                   input.device());
  entry->w2 = alloc_tensor(
      ffi::Shape{num_experts, hidden_size, local_intermediate_size},
      input.dtype(),
      input.device());

  const int64_t w13_total =
      num_experts * 2 * local_intermediate_size * hidden_size;
  const int64_t w13_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(w13_total, kBlockSize), 4096));
  dequant_w13_all_kernel<scalar_t>
      <<<static_cast<unsigned int>(w13_blocks), kBlockSize, 0, stream>>>(
          static_cast<const uint8_t*>(w13_packed.data_ptr()),
          static_cast<const uint8_t*>(w13_scale.data_ptr()),
          static_cast<scalar_t*>(entry->w13.data_ptr()),
          num_experts,
          hidden_size,
          local_intermediate_size,
          w13_packed.size(2),
          w13_scale.size(2));
  check_launch("dequant_w13_all_kernel");

  const int64_t w2_total =
      num_experts * hidden_size * local_intermediate_size;
  const int64_t w2_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(w2_total, kBlockSize), 4096));
  dequant_w2_all_kernel<scalar_t>
      <<<static_cast<unsigned int>(w2_blocks), kBlockSize, 0, stream>>>(
          static_cast<const uint8_t*>(w2_packed.data_ptr()),
          static_cast<const uint8_t*>(w2_scale.data_ptr()),
          static_cast<scalar_t*>(entry->w2.data_ptr()),
          num_experts,
          hidden_size,
          local_intermediate_size,
          w2_packed.size(2),
          w2_scale.size(2));
  check_launch("dequant_w2_all_kernel");

  const auto sync_status = musaStreamSynchronize(stream);
  TVM_FFI_ICHECK_EQ(sync_status, musaSuccess)
      << "fp4_grouped_moe cached weight dequant sync failed: "
      << musaGetErrorString(sync_status);
}

template <typename scalar_t>
std::shared_ptr<DequantWeightCacheEntry> get_or_create_dequant_weight_cache(
    ffi::TensorView input,
    ffi::TensorView w13_packed,
    ffi::TensorView w13_scale,
    ffi::TensorView w2_packed,
    ffi::TensorView w2_scale,
    musaStream_t stream) {
  const DequantWeightCacheKey key =
      make_dequant_weight_cache_key(input, w13_packed, w13_scale, w2_packed,
                                    w2_scale);

  std::shared_ptr<DequantWeightCacheEntry> entry;
  bool should_populate = false;
  {
    std::lock_guard<std::mutex> lock(g_dequant_weight_cache_mutex);
    auto it = g_dequant_weight_cache.find(key);
    if (it != g_dequant_weight_cache.end()) {
      entry = it->second;
    } else {
      const int64_t entry_bytes =
          dequant_weight_cache_entry_bytes(input, w13_packed);
      if (!dequant_weight_cache_has_capacity(entry_bytes)) {
        return nullptr;
      }
      entry = std::make_shared<DequantWeightCacheEntry>();
      entry->bytes = entry_bytes;
      g_dequant_weight_cache.emplace(key, entry);
      g_dequant_weight_cache_bytes += entry->bytes;
      should_populate = true;
    }
  }

  if (!should_populate) {
    std::unique_lock<std::mutex> lock(entry->mutex);
    entry->cv.wait(lock, [&entry]() { return entry->ready || entry->failed; });
    return entry->failed ? nullptr : entry;
  }

  try {
    populate_dequant_weight_cache_entry<scalar_t>(entry,
                                                  input,
                                                  w13_packed,
                                                  w13_scale,
                                                  w2_packed,
                                                  w2_scale,
                                                  stream);
    {
      std::lock_guard<std::mutex> lock(entry->mutex);
      entry->ready = true;
    }
    entry->cv.notify_all();
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(entry->mutex);
      entry->failed = true;
    }
    entry->cv.notify_all();
    throw;
  }

  return entry;
}

template <typename scalar_t>
__global__ void fp4_swiglu_stage_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ local_expert_ids,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    float* __restrict__ activated,
    int64_t topk,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t w13_packed_cols,
    int64_t w13_scale_cols,
    float swiglu_limit) {
  const int64_t assignment = blockIdx.x;
  const int64_t intermediate_idx = blockIdx.y;
  const int64_t token = assignment / topk;
  const int32_t expert = local_expert_ids[assignment];

  __shared__ float gate_partials[kBlockSize];
  __shared__ float up_partials[kBlockSize];

  float gate = 0.0f;
  float up = 0.0f;
  if (expert >= 0) {
    const scalar_t* input_row = input + token * hidden_size;
    const int64_t expert_w13_offset =
        static_cast<int64_t>(expert) * 2 * local_intermediate_size *
        w13_packed_cols;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * 2 * local_intermediate_size *
        w13_scale_cols;
    const uint8_t* expert_w13 = w13_packed + expert_w13_offset;
    const uint8_t* expert_scale = w13_scale + expert_scale_offset;
    const int64_t gate_row = intermediate_idx;
    const int64_t up_row = local_intermediate_size + intermediate_idx;

    for (int64_t h = threadIdx.x; h < hidden_size; h += blockDim.x) {
      const float x = static_cast<float>(input_row[h]);
      gate += x * load_fp4_weight(
                      expert_w13, expert_scale, gate_row, h, w13_packed_cols,
                      w13_scale_cols);
      up += x * load_fp4_weight(expert_w13,
                                expert_scale,
                                up_row,
                                h,
                                w13_packed_cols,
                                w13_scale_cols);
    }
  }

  gate_partials[threadIdx.x] = gate;
  up_partials[threadIdx.x] = up;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      gate_partials[threadIdx.x] += gate_partials[threadIdx.x + stride];
      up_partials[threadIdx.x] += up_partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float value = 0.0f;
    if (expert >= 0) {
      gate = gate_partials[0];
      up = up_partials[0];
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      value = (gate / (1.0f + expf(-gate))) * up;
    }
    activated[assignment * local_intermediate_size + intermediate_idx] = value;
  }
}

template <typename scalar_t>
__global__ void fp4_output_stage_kernel(
    const float* __restrict__ activated,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ local_expert_ids,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    scalar_t* __restrict__ output,
    int64_t topk,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t w2_packed_cols,
    int64_t w2_scale_cols) {
  const int64_t token = blockIdx.x;
  const int64_t hidden_idx = blockIdx.y;

  __shared__ float partials[kBlockSize];
  float acc = 0.0f;

  for (int64_t k = 0; k < topk; ++k) {
    const int64_t assignment = token * topk + k;
    const int32_t expert = local_expert_ids[assignment];
    if (expert < 0) {
      continue;
    }

    const int64_t expert_w2_offset =
        static_cast<int64_t>(expert) * hidden_size * w2_packed_cols;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * hidden_size * w2_scale_cols;
    const uint8_t* expert_w2 = w2_packed + expert_w2_offset;
    const uint8_t* expert_scale = w2_scale + expert_scale_offset;
    const float* activated_row =
        activated + assignment * local_intermediate_size;
    const float route_weight = topk_weights[assignment];

    for (int64_t i = threadIdx.x; i < local_intermediate_size;
         i += blockDim.x) {
      acc += route_weight * activated_row[i] *
             load_fp4_weight(expert_w2,
                             expert_scale,
                             hidden_idx,
                             i,
                             w2_packed_cols,
                             w2_scale_cols);
    }
  }

  partials[threadIdx.x] = acc;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[token * hidden_size + hidden_idx] =
        static_cast<scalar_t>(partials[0]);
  }
}

template <typename scalar_t>
bool launch_fp4_grouped_moe_mate_16bit_cached(
    ffi::TensorView out,
    ffi::TensorView input,
    ffi::TensorView topk_weights,
    ffi::TensorView local_expert_ids,
    ffi::TensorView w13_packed,
    ffi::TensorView w13_scale,
    ffi::TensorView w2_packed,
    ffi::TensorView w2_scale,
    ffi::TensorView assignment_indices,
    ffi::TensorView expert_counts,
    ffi::TensorView expert_offsets,
    float swiglu_limit) {
  (void)local_expert_ids;
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE", false)) {
    return false;
  }
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_UNSAFE", false)) {
    return false;
  }

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t num_experts = w13_packed.size(0);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;
  const int64_t max_tokens =
      env_int64("XLLM_FP4_MOE_OPS_MATE_16BIT_CACHE_MAX_TOKENS", 1);
  if (max_tokens > 0 && num_tokens > max_tokens) {
    return false;
  }
  if (num_tokens == 0 || topk == 0 || hidden_size == 0 ||
      local_intermediate_size == 0 || num_experts == 0) {
    return false;
  }
  if (hidden_size != 2 * local_intermediate_size) {
    return false;
  }

  std::unique_lock<std::mutex> mate8_op_lock;
  if (env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT_SERIALIZE_OP", false)) {
    mate8_op_lock = std::unique_lock<std::mutex>(g_mate8_op_mutex);
  }

  const int64_t num_assignments = num_tokens * topk;
  ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = get_stream(input.device());

  const auto metadata_sync_status = musaDeviceSynchronize();
  TVM_FFI_ICHECK_EQ(metadata_sync_status, musaSuccess)
      << "fp4_grouped_moe Mate16 cached metadata sync failed: "
      << musaGetErrorString(metadata_sync_status);

  std::vector<int32_t> host_counts(static_cast<size_t>(num_experts), 0);
  const auto copy_status =
      musaMemcpyAsync(host_counts.data(),
                      expert_counts.data_ptr(),
                      sizeof(int32_t) * static_cast<size_t>(num_experts),
                      musaMemcpyDeviceToHost,
                      stream);
  TVM_FFI_ICHECK_EQ(copy_status, musaSuccess)
      << "expert_counts copy failed: " << musaGetErrorString(copy_status);
  const auto sync_status = musaStreamSynchronize(stream);
  TVM_FFI_ICHECK_EQ(sync_status, musaSuccess)
      << "expert_counts sync failed: " << musaGetErrorString(sync_status);

  std::vector<int32_t> host_active_experts;
  host_active_experts.reserve(
      static_cast<size_t>(std::min<int64_t>(num_experts, num_assignments)));
  for (int64_t expert = 0; expert < num_experts; ++expert) {
    if (host_counts[expert] > 0) {
      host_active_experts.push_back(static_cast<int32_t>(expert));
    }
  }

  const int64_t active_count =
      static_cast<int64_t>(host_active_experts.size());
  if (active_count == 0) {
    return false;
  }

  std::vector<int32_t> host_aligned_offsets(
      static_cast<size_t>(active_count + 1), 0);
  int64_t grouped_rows = 0;
  int64_t max_rows_per_expert = 0;
  for (int64_t active_idx = 0; active_idx < active_count; ++active_idx) {
    const int64_t expert = host_active_experts[active_idx];
    const int64_t count = std::max<int64_t>(host_counts[expert], 0);
    const int64_t aligned_count =
        count > 0 ? align_up_int64(count, kMateAlignmentM) : 0;
    host_aligned_offsets[active_idx] = static_cast<int32_t>(grouped_rows);
    grouped_rows += aligned_count;
    max_rows_per_expert = std::max(max_rows_per_expert, aligned_count);
  }
  host_aligned_offsets[active_count] = static_cast<int32_t>(grouped_rows);
  if (grouped_rows == 0) {
    return false;
  }
  log_mate8_counts_if_enabled(input.device().device_id,
                              num_tokens,
                              hidden_size,
                              local_intermediate_size,
                              topk,
                              num_experts,
                              active_count,
                              grouped_rows,
                              max_rows_per_expert,
                              host_counts);
  auto active_experts =
      alloc_tensor(ffi::Shape{active_count}, kInt32, input.device());
  const auto active_copy_status =
      musaMemcpyAsync(active_experts.data_ptr(),
                      host_active_experts.data(),
                      sizeof(int32_t) * static_cast<size_t>(active_count),
                      musaMemcpyHostToDevice,
                      stream);
  TVM_FFI_ICHECK_EQ(active_copy_status, musaSuccess)
      << "active_experts copy failed: "
      << musaGetErrorString(active_copy_status);

  auto aligned_active_offsets =
      alloc_tensor(ffi::Shape{active_count + 1}, kInt32, input.device());
  const auto offsets_copy_status =
      musaMemcpyAsync(aligned_active_offsets.data_ptr(),
                      host_aligned_offsets.data(),
                      sizeof(int32_t) *
                          static_cast<size_t>(active_count + 1),
                      musaMemcpyHostToDevice,
                      stream);
  TVM_FFI_ICHECK_EQ(offsets_copy_status, musaSuccess)
      << "aligned_active_offsets copy failed: "
      << musaGetErrorString(offsets_copy_status);

  auto assignment_input =
      alloc_tensor(ffi::Shape{grouped_rows, hidden_size},
                   input.dtype(),
                   input.device());
  auto m_indices =
      alloc_tensor(ffi::Shape{grouped_rows}, kInt32, input.device());
  auto assignment_to_row =
      alloc_tensor(ffi::Shape{num_assignments}, kInt32, input.device());

  const int64_t init_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(num_assignments, kBlockSize),
                               4096));
  init_assignment_to_row_kernel<scalar_t>
      <<<static_cast<unsigned int>(init_blocks), kBlockSize, 0, stream>>>(
          static_cast<int32_t*>(assignment_to_row.data_ptr()),
          num_assignments);
  check_launch("init_assignment_to_row_kernel");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 init_assignment_to_row");

  const int64_t prep_total = active_count * max_rows_per_expert * hidden_size;
  const int64_t prep_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(prep_total, kBlockSize), 4096));
  prepare_grouped_ragged_assignments_kernel<scalar_t>
      <<<static_cast<unsigned int>(prep_blocks), kBlockSize, 0, stream>>>(
          static_cast<const scalar_t*>(input.data_ptr()),
          static_cast<const int32_t*>(assignment_indices.data_ptr()),
          static_cast<const int32_t*>(expert_counts.data_ptr()),
          static_cast<const int32_t*>(expert_offsets.data_ptr()),
          static_cast<const int32_t*>(active_experts.data_ptr()),
          static_cast<const int32_t*>(aligned_active_offsets.data_ptr()),
          static_cast<scalar_t*>(assignment_input.data_ptr()),
          static_cast<int32_t*>(m_indices.data_ptr()),
          static_cast<int32_t*>(assignment_to_row.data_ptr()),
          num_tokens,
          topk,
          hidden_size,
          active_count,
          max_rows_per_expert,
          true);
  check_launch("prepare_grouped_ragged_assignments_kernel[cached]");

  auto weight_cache =
      get_or_create_dequant_weight_cache<scalar_t>(input,
                                                  w13_packed,
                                                  w13_scale,
                                                  w2_packed,
                                                  w2_scale,
                                                  stream);
  if (weight_cache == nullptr) {
    return false;
  }

  auto gate_up =
      alloc_tensor(ffi::Shape{grouped_rows, 2 * local_intermediate_size},
                   input.dtype(),
                   input.device());
  ragged_moe_gemm_16bit(assignment_input,
                        weight_cache->w13,
                        m_indices,
                        gate_up,
                        false,
                        std::nullopt,
                        kMateAlignmentM);

  auto activated =
      alloc_tensor(ffi::Shape{grouped_rows, local_intermediate_size},
                   input.dtype(),
                   input.device());
  const int64_t swiglu_total = grouped_rows * local_intermediate_size;
  const int64_t swiglu_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(swiglu_total, kBlockSize),
                               4096));
  swiglu_chunk_kernel<scalar_t>
      <<<static_cast<unsigned int>(swiglu_blocks), kBlockSize, 0, stream>>>(
          static_cast<const scalar_t*>(gate_up.data_ptr()),
          static_cast<const int32_t*>(m_indices.data_ptr()),
          static_cast<scalar_t*>(activated.data_ptr()),
          grouped_rows,
          local_intermediate_size,
          0,
          local_intermediate_size,
          swiglu_limit);
  check_launch("swiglu_chunk_kernel[cached]");

  const bool reuse_gate_up_for_w2_output =
      env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT_REUSE_GATE_UP_OUTPUT",
                       true) &&
      hidden_size == 2 * local_intermediate_size;
  auto assignment_output =
      reuse_gate_up_for_w2_output
          ? gate_up
          : alloc_tensor(ffi::Shape{grouped_rows, hidden_size},
                         input.dtype(),
                         input.device());
  ragged_moe_gemm_16bit(activated,
                        weight_cache->w2,
                        m_indices,
                        assignment_output,
                        false,
                        std::nullopt,
                        kMateAlignmentM);

  const int64_t reduce_total = num_tokens * hidden_size;
  const int64_t reduce_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(reduce_total, kBlockSize),
                               4096));
  reduce_topk_chunk_kernel<scalar_t>
      <<<static_cast<unsigned int>(reduce_blocks), kBlockSize, 0, stream>>>(
          static_cast<const scalar_t*>(assignment_output.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<const int32_t*>(assignment_to_row.data_ptr()),
          static_cast<scalar_t*>(out.data_ptr()),
          num_tokens,
          topk,
          hidden_size,
          0,
          hidden_size);
  check_launch("reduce_topk_chunk_kernel[cached]");

  const auto final_sync_status = musaStreamSynchronize(stream);
  TVM_FFI_ICHECK_EQ(final_sync_status, musaSuccess)
      << "fp4_grouped_moe Mate16 cached stream sync failed: "
      << musaGetErrorString(final_sync_status);
  return true;
}

template <typename scalar_t>
bool launch_fp4_grouped_moe_mate_8bit(ffi::TensorView out,
                                      ffi::TensorView input,
                                      ffi::TensorView topk_weights,
                                      ffi::TensorView local_expert_ids,
                                      ffi::TensorView w13_packed,
                                      ffi::TensorView w13_scale,
                                      ffi::TensorView w2_packed,
                                      ffi::TensorView w2_scale,
                                      ffi::TensorView assignment_indices,
                                      ffi::TensorView expert_counts,
                                      ffi::TensorView expert_offsets,
                                      float swiglu_limit) {
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT", true)) {
    return false;
  }

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t num_experts = w13_packed.size(0);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;
  const int64_t min_tokens =
      env_int64("XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS", 64);
  const int64_t max_tokens =
      env_int64("XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS", 0);
  if (min_tokens > 0 && num_tokens < min_tokens) {
    return false;
  }
  if (max_tokens > 0 && num_tokens > max_tokens) {
    return false;
  }
  if (num_tokens == 0 || topk == 0 || hidden_size == 0 ||
      local_intermediate_size == 0 || num_experts == 0) {
    return false;
  }

  const int64_t num_assignments = num_tokens * topk;
  ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = get_stream(input.device());
  const int64_t hidden_scale_cols = ceil_div_int64(hidden_size, 128);
  const int64_t inter_scale_cols =
      ceil_div_int64(local_intermediate_size, 128);
  const int64_t w13_n_blocks =
      ceil_div_int64(2 * local_intermediate_size, 128);
  const int64_t w2_n_blocks = ceil_div_int64(hidden_size, 128);
  const std::tuple<int64_t, int64_t, int64_t> scale_granularity{1, 1, 128};

  const bool t1_static_route =
      num_tokens == 1 && env_flag_enabled(
                             "XLLM_FP4_MOE_OPS_MATE_8BIT_T1_STATIC_ROUTE",
                             false);
  const bool t1_persistent_cache =
      t1_static_route && env_flag_enabled(
                             "XLLM_FP4_MOE_OPS_MATE_8BIT_T1_PERSISTENT_CACHE",
                             false);
  const int64_t persistent_cache_slots =
      t1_persistent_cache
          ? std::max<int64_t>(
                topk,
                std::min<int64_t>(
                    64,
                    env_int64(
                        "XLLM_FP4_MOE_OPS_MATE_8BIT_T1_CACHE_SLOTS", 8)))
          : 0;
  const bool async_static_metadata =
      t1_static_route || env_flag_enabled(
                             "XLLM_FP4_MOE_OPS_MATE_8BIT_ASYNC_STATIC_METADATA",
                             false);
  int64_t active_count = 0;
  int64_t grouped_rows = 0;
  int64_t max_rows_per_expert = 0;
  ffi::Tensor active_experts;
  ffi::Tensor aligned_active_offsets;
  ffi::Tensor assignment_input;
  ffi::Tensor m_indices;
  ffi::Tensor assignment_to_row;
  std::shared_ptr<Mate8ExecutionWorkspace> execution_workspace;
  std::shared_ptr<Mate8PersistentWeightCache> persistent_weight_cache;
  if (t1_persistent_cache) {
    persistent_weight_cache = get_or_create_mate8_persistent_weight_cache(
        w13_packed,
        w13_scale,
        w2_packed,
        w2_scale,
        num_experts,
        hidden_size,
        local_intermediate_size,
        persistent_cache_slots,
        hidden_scale_cols,
        inter_scale_cols,
        w13_n_blocks,
        w2_n_blocks,
        stream);
  }

  if (async_static_metadata) {
    const int64_t max_active_experts =
        std::min<int64_t>(num_experts, num_assignments);
    active_count = t1_static_route ? topk : num_experts;
    grouped_rows = t1_static_route
                       ? topk * kMateAlignmentM
                       : align_up_int64(
                             num_assignments +
                                 max_active_experts * (kMateAlignmentM - 1),
                             kMateAlignmentM);
    max_rows_per_expert = kMateAlignmentM;
    execution_workspace = get_or_create_mate8_execution_workspace(
        input.device(),
        input.dtype(),
        grouped_rows,
        num_assignments,
        num_experts,
        hidden_size,
        local_intermediate_size,
        hidden_scale_cols,
        inter_scale_cols);
    active_experts = execution_workspace->active_experts;
    aligned_active_offsets = execution_workspace->aligned_active_offsets;
    assignment_input = execution_workspace->assignment_input;
    m_indices = execution_workspace->m_indices;
    assignment_to_row = execution_workspace->assignment_to_row;

    auto check_memset = [](musaError_t status, const char* name) {
      TVM_FFI_ICHECK_EQ(status, musaSuccess)
          << name << " failed: " << musaGetErrorString(status);
    };
    check_memset(musaMemsetAsync(assignment_input.data_ptr(),
                                 0,
                                 static_cast<size_t>(grouped_rows * hidden_size) *
                                     input.dtype().bits / 8,
                                 stream),
                 "Mate8 assignment_input memset");
    check_memset(musaMemsetAsync(m_indices.data_ptr(),
                                 0xff,
                                 sizeof(int32_t) *
                                     static_cast<size_t>(grouped_rows),
                                 stream),
                 "Mate8 m_indices memset");
    check_memset(musaMemsetAsync(assignment_to_row.data_ptr(),
                                 0xff,
                                 sizeof(int32_t) *
                                     static_cast<size_t>(num_assignments),
                                 stream),
                 "Mate8 assignment_to_row memset");
    check_memset(musaMemsetAsync(
                     execution_workspace->sorted_grouped_rows.data_ptr(),
                     0xff,
                     sizeof(int32_t) * static_cast<size_t>(num_assignments),
                     stream),
                 "Mate8 sorted_grouped_rows memset");

    if (t1_static_route) {
      if (t1_persistent_cache) {
        prepare_t1_mate8_persistent_assignments_kernel<scalar_t>
            <<<1, kBlockSize, 0, stream>>>(
                static_cast<const scalar_t*>(input.data_ptr()),
                static_cast<const int32_t*>(local_expert_ids.data_ptr()),
                static_cast<int32_t*>(active_experts.data_ptr()),
                static_cast<int32_t*>(
                    execution_workspace->active_slots.data_ptr()),
                static_cast<int32_t*>(
                    execution_workspace->cache_miss_flags.data_ptr()),
                static_cast<int32_t*>(aligned_active_offsets.data_ptr()),
                static_cast<scalar_t*>(assignment_input.data_ptr()),
                static_cast<int32_t*>(m_indices.data_ptr()),
                static_cast<int32_t*>(assignment_to_row.data_ptr()),
                static_cast<int32_t*>(
                    persistent_weight_cache->expert_to_slot.data_ptr()),
                static_cast<int32_t*>(
                    persistent_weight_cache->slot_to_expert.data_ptr()),
                static_cast<int32_t*>(
                    persistent_weight_cache->next_victim.data_ptr()),
                topk,
                hidden_size,
                num_experts,
                persistent_cache_slots);
        check_launch("prepare_t1_mate8_persistent_assignments_kernel");
      } else {
        prepare_t1_mate8_assignments_kernel<scalar_t>
            <<<static_cast<unsigned int>(topk), kBlockSize, 0, stream>>>(
                static_cast<const scalar_t*>(input.data_ptr()),
                static_cast<const int32_t*>(local_expert_ids.data_ptr()),
                static_cast<int32_t*>(active_experts.data_ptr()),
                static_cast<int32_t*>(aligned_active_offsets.data_ptr()),
                static_cast<scalar_t*>(assignment_input.data_ptr()),
                static_cast<int32_t*>(m_indices.data_ptr()),
                static_cast<int32_t*>(assignment_to_row.data_ptr()),
                topk,
                hidden_size);
        check_launch("prepare_t1_mate8_assignments_kernel");
      }
    } else {
      build_static_mate8_offsets_kernel<<<1, 1, 0, stream>>>(
          static_cast<const int32_t*>(expert_counts.data_ptr()),
          static_cast<int32_t*>(active_experts.data_ptr()),
          static_cast<int32_t*>(aligned_active_offsets.data_ptr()),
          num_experts);
      check_launch("build_static_mate8_offsets_kernel");

      const int64_t metadata_blocks = std::max<int64_t>(
          1,
          std::min<int64_t>(ceil_div_int64(num_assignments, kBlockSize),
                            4096));
      build_static_mate8_assignment_rows_kernel
          <<<static_cast<unsigned int>(metadata_blocks),
             kBlockSize,
             0,
             stream>>>(
              static_cast<const int32_t*>(assignment_indices.data_ptr()),
              static_cast<const int32_t*>(expert_counts.data_ptr()),
              static_cast<const int32_t*>(expert_offsets.data_ptr()),
              static_cast<const int32_t*>(aligned_active_offsets.data_ptr()),
              static_cast<int32_t*>(
                  execution_workspace->sorted_grouped_rows.data_ptr()),
              static_cast<int32_t*>(m_indices.data_ptr()),
              static_cast<int32_t*>(assignment_to_row.data_ptr()),
              num_assignments,
              num_experts);
      check_launch("build_static_mate8_assignment_rows_kernel");

      const int64_t scatter_total = num_assignments * hidden_size;
      const int64_t scatter_blocks = std::max<int64_t>(
          1,
          std::min<int64_t>(ceil_div_int64(scatter_total, kBlockSize), 4096));
      scatter_static_mate8_assignments_kernel<scalar_t>
          <<<static_cast<unsigned int>(scatter_blocks),
             kBlockSize,
             0,
             stream>>>(
              static_cast<const scalar_t*>(input.data_ptr()),
              static_cast<const int32_t*>(assignment_indices.data_ptr()),
              static_cast<const int32_t*>(
                  execution_workspace->sorted_grouped_rows.data_ptr()),
              static_cast<scalar_t*>(assignment_input.data_ptr()),
              num_tokens,
              topk,
              hidden_size);
      check_launch("scatter_static_mate8_assignments_kernel");
    }
  } else {
    if (env_flag_enabled(
            "XLLM_FP4_MOE_OPS_MATE_8BIT_DEVICE_SYNC_METADATA", false)) {
      const auto metadata_sync_status = musaDeviceSynchronize();
      TVM_FFI_ICHECK_EQ(metadata_sync_status, musaSuccess)
          << "fp4_grouped_moe Mate8 metadata sync failed: "
          << musaGetErrorString(metadata_sync_status);
    }

    std::vector<int32_t> host_counts(static_cast<size_t>(num_experts), 0);
    const auto copy_status =
        musaMemcpyAsync(host_counts.data(),
                        expert_counts.data_ptr(),
                        sizeof(int32_t) * static_cast<size_t>(num_experts),
                        musaMemcpyDeviceToHost,
                        stream);
    TVM_FFI_ICHECK_EQ(copy_status, musaSuccess)
        << "expert_counts copy failed: " << musaGetErrorString(copy_status);
    const auto sync_status = musaStreamSynchronize(stream);
    TVM_FFI_ICHECK_EQ(sync_status, musaSuccess)
        << "expert_counts sync failed: " << musaGetErrorString(sync_status);

    std::vector<int32_t> host_active_experts;
    host_active_experts.reserve(
        static_cast<size_t>(std::min<int64_t>(num_experts, num_assignments)));
    for (int64_t expert = 0; expert < num_experts; ++expert) {
      if (host_counts[expert] > 0) {
        host_active_experts.push_back(static_cast<int32_t>(expert));
      }
    }

    active_count = static_cast<int64_t>(host_active_experts.size());
    if (active_count == 0) {
      return false;
    }

    std::vector<int32_t> host_aligned_offsets(
        static_cast<size_t>(active_count + 1), 0);
    for (int64_t active_idx = 0; active_idx < active_count; ++active_idx) {
      const int64_t expert = host_active_experts[active_idx];
      const int64_t count = std::max<int64_t>(host_counts[expert], 0);
      const int64_t aligned_count =
          count > 0 ? align_up_int64(count, kMateAlignmentM) : 0;
      host_aligned_offsets[active_idx] = static_cast<int32_t>(grouped_rows);
      grouped_rows += aligned_count;
      max_rows_per_expert = std::max(max_rows_per_expert, aligned_count);
    }
    host_aligned_offsets[active_count] = static_cast<int32_t>(grouped_rows);
    if (grouped_rows == 0) {
      return false;
    }
    log_mate8_counts_if_enabled(input.device().device_id,
                                num_tokens,
                                hidden_size,
                                local_intermediate_size,
                                topk,
                                num_experts,
                                active_count,
                                grouped_rows,
                                max_rows_per_expert,
                                host_counts);

    active_experts =
        alloc_tensor(ffi::Shape{active_count}, kInt32, input.device());
    const auto active_copy_status =
        musaMemcpyAsync(active_experts.data_ptr(),
                        host_active_experts.data(),
                        sizeof(int32_t) * static_cast<size_t>(active_count),
                        musaMemcpyHostToDevice,
                        stream);
    TVM_FFI_ICHECK_EQ(active_copy_status, musaSuccess)
        << "active_experts copy failed: "
        << musaGetErrorString(active_copy_status);

    aligned_active_offsets =
        alloc_tensor(ffi::Shape{active_count + 1}, kInt32, input.device());
    const auto offsets_copy_status =
        musaMemcpyAsync(aligned_active_offsets.data_ptr(),
                        host_aligned_offsets.data(),
                        sizeof(int32_t) *
                            static_cast<size_t>(active_count + 1),
                        musaMemcpyHostToDevice,
                        stream);
    TVM_FFI_ICHECK_EQ(offsets_copy_status, musaSuccess)
        << "aligned_active_offsets copy failed: "
        << musaGetErrorString(offsets_copy_status);

    assignment_input =
        alloc_tensor(ffi::Shape{grouped_rows, hidden_size},
                     input.dtype(),
                     input.device());
    m_indices =
        alloc_tensor(ffi::Shape{grouped_rows}, kInt32, input.device());
    assignment_to_row =
        alloc_tensor(ffi::Shape{num_assignments}, kInt32, input.device());

    const int64_t init_blocks = std::max<int64_t>(
        1,
        std::min<int64_t>(ceil_div_int64(num_assignments, kBlockSize), 4096));
    init_assignment_to_row_kernel<scalar_t>
        <<<static_cast<unsigned int>(init_blocks), kBlockSize, 0, stream>>>(
            static_cast<int32_t*>(assignment_to_row.data_ptr()),
            num_assignments);
    check_launch("init_assignment_to_row_kernel");

    const int64_t prep_total =
        active_count * max_rows_per_expert * hidden_size;
    const int64_t prep_blocks = std::max<int64_t>(
        1,
        std::min<int64_t>(ceil_div_int64(prep_total, kBlockSize), 4096));
    prepare_grouped_ragged_assignments_kernel<scalar_t>
        <<<static_cast<unsigned int>(prep_blocks), kBlockSize, 0, stream>>>(
            static_cast<const scalar_t*>(input.data_ptr()),
            static_cast<const int32_t*>(assignment_indices.data_ptr()),
            static_cast<const int32_t*>(expert_counts.data_ptr()),
            static_cast<const int32_t*>(expert_offsets.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            static_cast<const int32_t*>(aligned_active_offsets.data_ptr()),
            static_cast<scalar_t*>(assignment_input.data_ptr()),
            static_cast<int32_t*>(m_indices.data_ptr()),
            static_cast<int32_t*>(assignment_to_row.data_ptr()),
            num_tokens,
            topk,
            hidden_size,
            active_count,
            max_rows_per_expert,
            false);
    check_launch("prepare_grouped_ragged_assignments_kernel");
  }

  auto log_stage = [&](const char* event, const char* stage_name) {
    log_mate8_stage_if_enabled(input.device().device_id,
                               event,
                               stage_name,
                               num_tokens,
                               grouped_rows,
                               active_count);
  };

  std::shared_ptr<Mate8WeightWorkspace> weight_workspace;
  if (!t1_persistent_cache) {
    weight_workspace = get_or_create_mate8_weight_workspace(
        input.device(),
        num_experts,
        hidden_size,
        local_intermediate_size,
        hidden_scale_cols,
        inter_scale_cols,
        w13_n_blocks,
        w2_n_blocks);
  }
  std::unique_lock<std::mutex> weight_workspace_lock;
  ffi::Tensor w13_fp8;
  ffi::Tensor w13_scale_f32;
  ffi::Tensor w2_fp8;
  ffi::Tensor w2_scale_f32;
  if (persistent_weight_cache != nullptr) {
    w13_fp8 = persistent_weight_cache->w13_fp8;
    w13_scale_f32 = persistent_weight_cache->w13_scale_f32;
    w2_fp8 = persistent_weight_cache->w2_fp8;
    w2_scale_f32 = persistent_weight_cache->w2_scale_f32;
  } else if (weight_workspace != nullptr) {
    weight_workspace_lock = std::unique_lock<std::mutex>(weight_workspace->mutex);
    w13_fp8 = weight_workspace->w13_fp8;
    w13_scale_f32 = weight_workspace->w13_scale_f32;
    w2_fp8 = weight_workspace->w2_fp8;
    w2_scale_f32 = weight_workspace->w2_scale_f32;
  } else {
    w13_fp8 =
        alloc_tensor(ffi::Shape{active_count, 2 * local_intermediate_size,
                                hidden_size},
                     kUInt8,
                     input.device());
    w13_scale_f32 =
        alloc_tensor(ffi::Shape{active_count, w13_n_blocks, hidden_scale_cols},
                     kFloat32,
                     input.device());
    w2_fp8 =
        alloc_tensor(ffi::Shape{active_count, hidden_size,
                                local_intermediate_size},
                     kUInt8,
                     input.device());
    w2_scale_f32 =
        alloc_tensor(ffi::Shape{active_count, w2_n_blocks, inter_scale_cols},
                     kFloat32,
                     input.device());
  }

  auto assignment_input_fp8 =
      async_static_metadata
          ? execution_workspace->assignment_input_fp8
          : alloc_tensor(ffi::Shape{grouped_rows, hidden_size},
                         kUInt8,
                         input.device());
  auto assignment_input_scale =
      async_static_metadata
          ? execution_workspace->assignment_input_scale
          : alloc_tensor(ffi::Shape{grouped_rows, hidden_scale_cols},
                         kFloat32,
                         input.device());
  const bool use_vectorized_weight_quant = env_flag_enabled(
      "XLLM_FP4_MOE_OPS_MATE_8BIT_VECTORIZED_WEIGHT_QUANT", true);
  log_stage("begin", "quantize_input");
  if (t1_static_route) {
    quantize_t1_assignment_rows_to_fp8_kernel<scalar_t>
        <<<dim3(static_cast<unsigned int>(topk),
                static_cast<unsigned int>(hidden_scale_cols)),
           kBlockSize,
           0,
           stream>>>(
            static_cast<const scalar_t*>(assignment_input.data_ptr()),
            static_cast<const int32_t*>(assignment_to_row.data_ptr()),
            static_cast<uint8_t*>(assignment_input_fp8.data_ptr()),
            static_cast<float*>(assignment_input_scale.data_ptr()),
            topk,
            hidden_size,
            hidden_scale_cols);
  } else {
    quantize_rows_to_fp8_kernel<scalar_t>
        <<<dim3(static_cast<unsigned int>(grouped_rows),
                static_cast<unsigned int>(hidden_scale_cols)),
           kBlockSize,
           0,
           stream>>>(static_cast<const scalar_t*>(assignment_input.data_ptr()),
                     static_cast<uint8_t*>(assignment_input_fp8.data_ptr()),
                     static_cast<float*>(assignment_input_scale.data_ptr()),
                     grouped_rows,
                     hidden_size,
                     hidden_scale_cols);
  }
  check_launch("quantize_rows_to_fp8_kernel[input]");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 quantize_input");
  log_stage("end", "quantize_input");

  log_stage("begin", "fp4_to_fp8_w13");
  const int32_t* persistent_destination_slots =
      t1_persistent_cache
          ? static_cast<const int32_t*>(
                execution_workspace->active_slots.data_ptr())
          : nullptr;
  const int32_t* persistent_cache_miss_flags =
      t1_persistent_cache
          ? static_cast<const int32_t*>(
                execution_workspace->cache_miss_flags.data_ptr())
          : nullptr;
  const dim3 w13_quant_grid(static_cast<unsigned int>(active_count),
                            static_cast<unsigned int>(w13_n_blocks),
                            static_cast<unsigned int>(hidden_scale_cols));
  if (use_vectorized_weight_quant) {
    fp4_weight_blockwise_to_fp8_vectorized_kernel
        <<<w13_quant_grid, kBlockSize, 0, stream>>>(
            static_cast<const uint8_t*>(w13_packed.data_ptr()),
            static_cast<const uint8_t*>(w13_scale.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            persistent_destination_slots,
            persistent_cache_miss_flags,
            static_cast<uint8_t*>(w13_fp8.data_ptr()),
            static_cast<float*>(w13_scale_f32.data_ptr()),
            active_count,
            2 * local_intermediate_size,
            hidden_size,
            w13_packed.size(2),
            w13_scale.size(2),
            w13_n_blocks,
            hidden_scale_cols);
  } else {
    fp4_weight_blockwise_to_fp8_kernel
        <<<w13_quant_grid, kBlockSize, 0, stream>>>(
            static_cast<const uint8_t*>(w13_packed.data_ptr()),
            static_cast<const uint8_t*>(w13_scale.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            persistent_destination_slots,
            persistent_cache_miss_flags,
            static_cast<uint8_t*>(w13_fp8.data_ptr()),
            static_cast<float*>(w13_scale_f32.data_ptr()),
            active_count,
            2 * local_intermediate_size,
            hidden_size,
            w13_packed.size(2),
            w13_scale.size(2),
            w13_n_blocks,
            hidden_scale_cols);
  }
  check_launch("fp4_weight_blockwise_to_fp8_kernel[w13]");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 fp4_to_fp8_w13");
  log_stage("end", "fp4_to_fp8_w13");

  auto gate_up =
      async_static_metadata
          ? execution_workspace->gate_up
          : alloc_tensor(
                ffi::Shape{grouped_rows, 2 * local_intermediate_size},
                input.dtype(),
                input.device());
  log_stage("begin", "ragged_gemm_w13");
  run_mate8_ragged_gemm(
      std::tuple<ffi::TensorView, ffi::TensorView>{
          view_with_dtype(assignment_input_fp8, kFloat8E4M3FN),
          ffi::TensorView(assignment_input_scale)},
      std::tuple<ffi::TensorView, ffi::TensorView>{
          view_with_dtype(w13_fp8, kFloat8E4M3FN),
          ffi::TensorView(w13_scale_f32)},
      m_indices,
      scale_granularity,
      gate_up,
      kMateAlignmentM,
      stream,
      "fp4_grouped_moe Mate8 ragged_gemm_w13");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 ragged_gemm_w13");
  log_stage("end", "ragged_gemm_w13");

  auto activated =
      async_static_metadata
          ? execution_workspace->activated
          : alloc_tensor(ffi::Shape{grouped_rows, local_intermediate_size},
                         input.dtype(),
                         input.device());
  const int64_t swiglu_total = grouped_rows * local_intermediate_size;
  const int64_t swiglu_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(swiglu_total, kBlockSize),
                               4096));
  log_stage("begin", "swiglu");
  if (t1_static_route) {
    swiglu_t1_assignment_rows_kernel<scalar_t>
        <<<static_cast<unsigned int>(topk), kBlockSize, 0, stream>>>(
            static_cast<const scalar_t*>(gate_up.data_ptr()),
            static_cast<const int32_t*>(assignment_to_row.data_ptr()),
            static_cast<scalar_t*>(activated.data_ptr()),
            topk,
            local_intermediate_size,
            swiglu_limit);
  } else {
    swiglu_chunk_kernel<scalar_t>
        <<<static_cast<unsigned int>(swiglu_blocks), kBlockSize, 0, stream>>>(
            static_cast<const scalar_t*>(gate_up.data_ptr()),
            static_cast<const int32_t*>(m_indices.data_ptr()),
            static_cast<scalar_t*>(activated.data_ptr()),
            grouped_rows,
            local_intermediate_size,
            0,
            local_intermediate_size,
            swiglu_limit);
  }
  check_launch("swiglu_chunk_kernel[mate8]");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 swiglu");
  log_stage("end", "swiglu");

  auto activated_fp8 =
      async_static_metadata
          ? execution_workspace->activated_fp8
          : alloc_tensor(ffi::Shape{grouped_rows, local_intermediate_size},
                         kUInt8,
                         input.device());
  auto activated_scale =
      async_static_metadata
          ? execution_workspace->activated_scale
          : alloc_tensor(ffi::Shape{grouped_rows, inter_scale_cols},
                         kFloat32,
                         input.device());
  log_stage("begin", "quantize_activated");
  if (t1_static_route) {
    quantize_t1_assignment_rows_to_fp8_kernel<scalar_t>
        <<<dim3(static_cast<unsigned int>(topk),
                static_cast<unsigned int>(inter_scale_cols)),
           kBlockSize,
           0,
           stream>>>(static_cast<const scalar_t*>(activated.data_ptr()),
                     static_cast<const int32_t*>(
                         assignment_to_row.data_ptr()),
                     static_cast<uint8_t*>(activated_fp8.data_ptr()),
                     static_cast<float*>(activated_scale.data_ptr()),
                     topk,
                     local_intermediate_size,
                     inter_scale_cols);
  } else {
    quantize_rows_to_fp8_kernel<scalar_t>
        <<<dim3(static_cast<unsigned int>(grouped_rows),
                static_cast<unsigned int>(inter_scale_cols)),
           kBlockSize,
           0,
           stream>>>(static_cast<const scalar_t*>(activated.data_ptr()),
                     static_cast<uint8_t*>(activated_fp8.data_ptr()),
                     static_cast<float*>(activated_scale.data_ptr()),
                     grouped_rows,
                     local_intermediate_size,
                     inter_scale_cols);
  }
  check_launch("quantize_rows_to_fp8_kernel[activated]");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 quantize_activated");
  log_stage("end", "quantize_activated");

  log_stage("begin", "fp4_to_fp8_w2");
  const dim3 w2_quant_grid(static_cast<unsigned int>(active_count),
                           static_cast<unsigned int>(w2_n_blocks),
                           static_cast<unsigned int>(inter_scale_cols));
  if (use_vectorized_weight_quant) {
    fp4_weight_blockwise_to_fp8_vectorized_kernel
        <<<w2_quant_grid, kBlockSize, 0, stream>>>(
            static_cast<const uint8_t*>(w2_packed.data_ptr()),
            static_cast<const uint8_t*>(w2_scale.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            persistent_destination_slots,
            persistent_cache_miss_flags,
            static_cast<uint8_t*>(w2_fp8.data_ptr()),
            static_cast<float*>(w2_scale_f32.data_ptr()),
            active_count,
            hidden_size,
            local_intermediate_size,
            w2_packed.size(2),
            w2_scale.size(2),
            w2_n_blocks,
            inter_scale_cols);
  } else {
    fp4_weight_blockwise_to_fp8_kernel
        <<<w2_quant_grid, kBlockSize, 0, stream>>>(
            static_cast<const uint8_t*>(w2_packed.data_ptr()),
            static_cast<const uint8_t*>(w2_scale.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            persistent_destination_slots,
            persistent_cache_miss_flags,
            static_cast<uint8_t*>(w2_fp8.data_ptr()),
            static_cast<float*>(w2_scale_f32.data_ptr()),
            active_count,
            hidden_size,
            local_intermediate_size,
            w2_packed.size(2),
            w2_scale.size(2),
            w2_n_blocks,
            inter_scale_cols);
  }
  check_launch("fp4_weight_blockwise_to_fp8_kernel[w2]");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 fp4_to_fp8_w2");
  log_stage("end", "fp4_to_fp8_w2");

  const bool reuse_gate_up_for_w2_output =
      env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_8BIT_REUSE_GATE_UP_OUTPUT",
                       true) &&
      hidden_size == 2 * local_intermediate_size;
  auto assignment_output =
      reuse_gate_up_for_w2_output
          ? gate_up
          : (async_static_metadata
                 ? execution_workspace->assignment_output
                 : alloc_tensor(ffi::Shape{grouped_rows, hidden_size},
                                input.dtype(),
                                input.device()));
  log_stage("begin", "ragged_gemm_w2");
  run_mate8_ragged_gemm(
      std::tuple<ffi::TensorView, ffi::TensorView>{
          view_with_dtype(activated_fp8, kFloat8E4M3FN),
          ffi::TensorView(activated_scale)},
      std::tuple<ffi::TensorView, ffi::TensorView>{
          view_with_dtype(w2_fp8, kFloat8E4M3FN),
          ffi::TensorView(w2_scale_f32)},
      m_indices,
      scale_granularity,
      assignment_output,
      kMateAlignmentM,
      stream,
      "fp4_grouped_moe Mate8 ragged_gemm_w2");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 ragged_gemm_w2");
  log_stage("end", "ragged_gemm_w2");

  const int64_t reduce_total = num_tokens * hidden_size;
  const int64_t reduce_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(reduce_total, kBlockSize),
                               4096));
  log_stage("begin", "reduce_topk");
  reduce_topk_chunk_kernel<scalar_t>
      <<<static_cast<unsigned int>(reduce_blocks), kBlockSize, 0, stream>>>(
          static_cast<const scalar_t*>(assignment_output.data_ptr()),
          static_cast<const float*>(topk_weights.data_ptr()),
          static_cast<const int32_t*>(assignment_to_row.data_ptr()),
          static_cast<scalar_t*>(out.data_ptr()),
          num_tokens,
          topk,
          hidden_size,
          0,
          hidden_size);
  check_launch("reduce_topk_chunk_kernel[mate8]");
  sync_stream_if_enabled(stream,
                         "XLLM_FP4_MOE_OPS_MATE_8BIT_SYNC_STAGES",
                         "fp4_grouped_moe Mate8 reduce_topk");
  log_stage("end", "reduce_topk");

  if (!async_static_metadata) {
    log_stage("begin", "final_sync");
    const auto final_sync_status = musaStreamSynchronize(stream);
    TVM_FFI_ICHECK_EQ(final_sync_status, musaSuccess)
        << "fp4_grouped_moe Mate8 stream sync failed: "
        << musaGetErrorString(final_sync_status);
    log_stage("end", "final_sync");
  }
  return true;
}

template <typename scalar_t>
bool launch_fp4_grouped_moe_mate_16bit(ffi::TensorView out,
                                       ffi::TensorView input,
                                       ffi::TensorView topk_weights,
                                       ffi::TensorView local_expert_ids,
                                       ffi::TensorView w13_packed,
                                       ffi::TensorView w13_scale,
                                       ffi::TensorView w2_packed,
                                       ffi::TensorView w2_scale,
                                       ffi::TensorView assignment_indices,
                                       ffi::TensorView expert_counts,
                                       ffi::TensorView expert_offsets,
                                       float swiglu_limit) {
  if (!env_flag_enabled("XLLM_FP4_MOE_OPS_MATE_16BIT", false)) {
    return false;
  }

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t num_experts = w13_packed.size(0);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;
  const int64_t max_tokens =
      env_int64("XLLM_FP4_MOE_OPS_MATE_16BIT_MAX_TOKENS", 1);
  if (max_tokens > 0 && num_tokens > max_tokens) {
    return false;
  }
  if (num_tokens == 0 || topk == 0 || hidden_size == 0 ||
      local_intermediate_size == 0 || num_experts == 0) {
    return false;
  }

  const int64_t num_assignments = num_tokens * topk;
  const int64_t inter_chunk_default =
      env_int64("XLLM_FP4_MOE_OPS_MATE_16BIT_INTER_CHUNK", 128);
  const int64_t hidden_chunk_default =
      env_int64("XLLM_FP4_MOE_OPS_MATE_16BIT_HIDDEN_CHUNK", 128);
  const int64_t inter_chunk_size =
      clamp_chunk(inter_chunk_default, 128);
  const int64_t hidden_chunk_size =
      clamp_chunk(hidden_chunk_default, 128);

  ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = get_stream(input.device());

  const auto metadata_sync_status = musaDeviceSynchronize();
  TVM_FFI_ICHECK_EQ(metadata_sync_status, musaSuccess)
      << "fp4_grouped_moe metadata sync failed: "
      << musaGetErrorString(metadata_sync_status);

  std::vector<int32_t> host_counts(static_cast<size_t>(num_experts), 0);
  const auto copy_status =
      musaMemcpyAsync(host_counts.data(),
                      expert_counts.data_ptr(),
                      sizeof(int32_t) * static_cast<size_t>(num_experts),
                      musaMemcpyDeviceToHost,
                      stream);
  TVM_FFI_ICHECK_EQ(copy_status, musaSuccess)
      << "expert_counts copy failed: " << musaGetErrorString(copy_status);
  const auto sync_status = musaStreamSynchronize(stream);
  TVM_FFI_ICHECK_EQ(sync_status, musaSuccess)
      << "expert_counts sync failed: " << musaGetErrorString(sync_status);

  std::vector<int32_t> host_active_experts;
  host_active_experts.reserve(static_cast<size_t>(std::min<int64_t>(num_experts,
                                                                    num_assignments)));
  for (int64_t expert = 0; expert < num_experts; ++expert) {
    if (host_counts[expert] > 0) {
      host_active_experts.push_back(static_cast<int32_t>(expert));
    }
  }

  const int64_t active_count =
      static_cast<int64_t>(host_active_experts.size());
  if (active_count == 0) {
    return false;
  }

  std::vector<int32_t> host_aligned_offsets(
      static_cast<size_t>(active_count + 1), 0);
  int64_t grouped_rows = 0;
  int64_t max_rows_per_expert = 0;
  for (int64_t active_idx = 0; active_idx < active_count; ++active_idx) {
    const int64_t expert = host_active_experts[active_idx];
    const int64_t count = std::max<int64_t>(host_counts[expert], 0);
    const int64_t aligned_count =
        count > 0 ? align_up_int64(count, kMateAlignmentM) : 0;
    host_aligned_offsets[active_idx] = static_cast<int32_t>(grouped_rows);
    grouped_rows += aligned_count;
    max_rows_per_expert = std::max(max_rows_per_expert, aligned_count);
  }
  host_aligned_offsets[active_count] = static_cast<int32_t>(grouped_rows);
  if (grouped_rows == 0) {
    return false;
  }

  auto active_experts =
      alloc_tensor(ffi::Shape{active_count}, kInt32, input.device());
  const auto active_copy_status =
      musaMemcpyAsync(active_experts.data_ptr(),
                      host_active_experts.data(),
                      sizeof(int32_t) * static_cast<size_t>(active_count),
                      musaMemcpyHostToDevice,
                      stream);
  TVM_FFI_ICHECK_EQ(active_copy_status, musaSuccess)
      << "active_experts copy failed: "
      << musaGetErrorString(active_copy_status);

  auto aligned_active_offsets =
      alloc_tensor(ffi::Shape{active_count + 1}, kInt32, input.device());
  const auto offsets_copy_status =
      musaMemcpyAsync(aligned_active_offsets.data_ptr(),
                      host_aligned_offsets.data(),
                      sizeof(int32_t) *
                          static_cast<size_t>(active_count + 1),
                      musaMemcpyHostToDevice,
                      stream);
  TVM_FFI_ICHECK_EQ(offsets_copy_status, musaSuccess)
      << "aligned_active_offsets copy failed: "
      << musaGetErrorString(offsets_copy_status);

  auto assignment_input =
      alloc_tensor(ffi::Shape{grouped_rows, hidden_size},
                   input.dtype(),
                   input.device());
  auto m_indices =
      alloc_tensor(ffi::Shape{grouped_rows}, kInt32, input.device());
  auto assignment_to_row =
      alloc_tensor(ffi::Shape{num_assignments}, kInt32, input.device());
  auto activated =
      alloc_tensor(ffi::Shape{grouped_rows, local_intermediate_size},
                   input.dtype(),
                   input.device());

  const int64_t init_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(num_assignments, kBlockSize),
                               4096));
  init_assignment_to_row_kernel<scalar_t>
      <<<static_cast<unsigned int>(init_blocks), kBlockSize, 0, stream>>>(
          static_cast<int32_t*>(assignment_to_row.data_ptr()),
          num_assignments);
  check_launch("init_assignment_to_row_kernel");

  const int64_t prep_total = active_count * max_rows_per_expert * hidden_size;
  const int64_t prep_blocks =
      std::max<int64_t>(1, std::min<int64_t>(
                               ceil_div_int64(prep_total, kBlockSize), 4096));
  prepare_grouped_ragged_assignments_kernel<scalar_t>
      <<<static_cast<unsigned int>(prep_blocks), kBlockSize, 0, stream>>>(
          static_cast<const scalar_t*>(input.data_ptr()),
          static_cast<const int32_t*>(assignment_indices.data_ptr()),
          static_cast<const int32_t*>(expert_counts.data_ptr()),
          static_cast<const int32_t*>(expert_offsets.data_ptr()),
          static_cast<const int32_t*>(active_experts.data_ptr()),
          static_cast<const int32_t*>(aligned_active_offsets.data_ptr()),
          static_cast<scalar_t*>(assignment_input.data_ptr()),
          static_cast<int32_t*>(m_indices.data_ptr()),
          static_cast<int32_t*>(assignment_to_row.data_ptr()),
          num_tokens,
          topk,
          hidden_size,
          active_count,
          max_rows_per_expert,
          false);
  check_launch("prepare_grouped_ragged_assignments_kernel");

  for (int64_t inter_start = 0; inter_start < local_intermediate_size;
       inter_start += inter_chunk_size) {
    const int64_t inter_chunk =
        std::min<int64_t>(inter_chunk_size,
                          local_intermediate_size - inter_start);
    auto w13_dequant =
        alloc_tensor(ffi::Shape{active_count, 2 * inter_chunk, hidden_size},
                     input.dtype(),
                     input.device());
    auto gate_up =
        alloc_tensor(ffi::Shape{grouped_rows, 2 * inter_chunk},
                     input.dtype(),
                     input.device());

    const int64_t dequant_total = active_count * 2 * inter_chunk * hidden_size;
    const int64_t dequant_blocks =
        std::max<int64_t>(1, std::min<int64_t>(
                                 ceil_div_int64(dequant_total, kBlockSize),
                                 4096));
    dequant_w13_chunk_kernel<scalar_t>
        <<<static_cast<unsigned int>(dequant_blocks), kBlockSize, 0, stream>>>(
            static_cast<const uint8_t*>(w13_packed.data_ptr()),
            static_cast<const uint8_t*>(w13_scale.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            static_cast<scalar_t*>(w13_dequant.data_ptr()),
            active_count,
            hidden_size,
            local_intermediate_size,
            inter_start,
            inter_chunk,
            w13_packed.size(2),
            w13_scale.size(2));
    check_launch("dequant_w13_chunk_kernel");

    ragged_moe_gemm_16bit(assignment_input,
                          w13_dequant,
                          m_indices,
                          gate_up,
                          false,
                          std::nullopt,
                          kMateAlignmentM);

    const int64_t swiglu_total = grouped_rows * inter_chunk;
    const int64_t swiglu_blocks =
        std::max<int64_t>(1, std::min<int64_t>(
                                 ceil_div_int64(swiglu_total, kBlockSize),
                                 4096));
    swiglu_chunk_kernel<scalar_t>
        <<<static_cast<unsigned int>(swiglu_blocks), kBlockSize, 0, stream>>>(
            static_cast<const scalar_t*>(gate_up.data_ptr()),
            static_cast<const int32_t*>(m_indices.data_ptr()),
            static_cast<scalar_t*>(activated.data_ptr()),
            grouped_rows,
            local_intermediate_size,
            inter_start,
            inter_chunk,
            swiglu_limit);
    check_launch("swiglu_chunk_kernel");
  }

  for (int64_t hidden_start = 0; hidden_start < hidden_size;
       hidden_start += hidden_chunk_size) {
    const int64_t hidden_chunk =
        std::min<int64_t>(hidden_chunk_size, hidden_size - hidden_start);
    auto w2_dequant =
        alloc_tensor(
            ffi::Shape{active_count, hidden_chunk, local_intermediate_size},
            input.dtype(),
            input.device());
    auto assignment_output =
        alloc_tensor(ffi::Shape{grouped_rows, hidden_chunk},
                     input.dtype(),
                     input.device());

    const int64_t dequant_total =
        active_count * hidden_chunk * local_intermediate_size;
    const int64_t dequant_blocks =
        std::max<int64_t>(1, std::min<int64_t>(
                                 ceil_div_int64(dequant_total, kBlockSize),
                                 4096));
    dequant_w2_chunk_kernel<scalar_t>
        <<<static_cast<unsigned int>(dequant_blocks), kBlockSize, 0, stream>>>(
            static_cast<const uint8_t*>(w2_packed.data_ptr()),
            static_cast<const uint8_t*>(w2_scale.data_ptr()),
            static_cast<const int32_t*>(active_experts.data_ptr()),
            static_cast<scalar_t*>(w2_dequant.data_ptr()),
            active_count,
            hidden_size,
            local_intermediate_size,
            hidden_start,
            hidden_chunk,
            w2_packed.size(2),
            w2_scale.size(2));
    check_launch("dequant_w2_chunk_kernel");

    ragged_moe_gemm_16bit(activated,
                          w2_dequant,
                          m_indices,
                          assignment_output,
                          false,
                          std::nullopt,
                          kMateAlignmentM);

    const int64_t reduce_total = num_tokens * hidden_chunk;
    const int64_t reduce_blocks =
        std::max<int64_t>(1, std::min<int64_t>(
                                 ceil_div_int64(reduce_total, kBlockSize),
                                 4096));
    reduce_topk_chunk_kernel<scalar_t>
        <<<static_cast<unsigned int>(reduce_blocks), kBlockSize, 0, stream>>>(
            static_cast<const scalar_t*>(assignment_output.data_ptr()),
            static_cast<const float*>(topk_weights.data_ptr()),
            static_cast<const int32_t*>(assignment_to_row.data_ptr()),
            static_cast<scalar_t*>(out.data_ptr()),
            num_tokens,
            topk,
            hidden_size,
            hidden_start,
            hidden_chunk);
    check_launch("reduce_topk_chunk_kernel");
  }

  const auto final_sync_status = musaStreamSynchronize(stream);
  TVM_FFI_ICHECK_EQ(final_sync_status, musaSuccess)
      << "fp4_grouped_moe Mate16 stream sync failed: "
      << musaGetErrorString(final_sync_status);
  return true;
}

template <typename scalar_t>
void launch_fp4_grouped_moe(ffi::TensorView out,
                            ffi::TensorView input,
                            ffi::TensorView topk_weights,
                            ffi::TensorView local_expert_ids,
                            ffi::TensorView w13_packed,
                            ffi::TensorView w13_scale,
                            ffi::TensorView w2_packed,
                            ffi::TensorView w2_scale,
                            ffi::TensorView assignment_indices,
                            ffi::TensorView expert_counts,
                            ffi::TensorView expert_offsets,
                            float swiglu_limit) {
  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;

  if (num_tokens == 0 || topk == 0 || hidden_size == 0 ||
      local_intermediate_size == 0) {
    return;
  }

  ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = get_stream(input.device());

  if (launch_fp4_grouped_moe_mate_16bit_cached<scalar_t>(
          out,
          input,
          topk_weights,
          local_expert_ids,
          w13_packed,
          w13_scale,
          w2_packed,
          w2_scale,
          assignment_indices,
          expert_counts,
          expert_offsets,
          swiglu_limit)) {
    return;
  }

  if (launch_fp4_grouped_moe_mate_8bit<scalar_t>(out,
                                                 input,
                                                 topk_weights,
                                                 local_expert_ids,
                                                 w13_packed,
                                                 w13_scale,
                                                 w2_packed,
                                                 w2_scale,
                                                 assignment_indices,
                                                 expert_counts,
                                                 expert_offsets,
                                                 swiglu_limit)) {
    return;
  }

  if (launch_fp4_grouped_moe_mate_16bit<scalar_t>(out,
                                                  input,
                                                  topk_weights,
                                                  local_expert_ids,
                                                  w13_packed,
                                                  w13_scale,
                                                  w2_packed,
                                                  w2_scale,
                                                  assignment_indices,
                                                  expert_counts,
                                                  expert_offsets,
                                                  swiglu_limit)) {
    return;
  }

  auto activated = alloc_tensor(
      ffi::Shape{num_tokens * topk, local_intermediate_size},
      kFloat32,
      input.device());

  const dim3 swiglu_grid(num_tokens * topk, local_intermediate_size);
  fp4_swiglu_stage_kernel<scalar_t><<<swiglu_grid, kBlockSize, 0, stream>>>(
      static_cast<const scalar_t*>(input.data_ptr()),
      static_cast<const int32_t*>(local_expert_ids.data_ptr()),
      static_cast<const uint8_t*>(w13_packed.data_ptr()),
      static_cast<const uint8_t*>(w13_scale.data_ptr()),
      static_cast<float*>(activated.data_ptr()),
      topk,
      hidden_size,
      local_intermediate_size,
      w13_packed.size(2),
      w13_scale.size(2),
      swiglu_limit);
  check_launch("fp4_swiglu_stage_kernel");

  const dim3 output_grid(num_tokens, hidden_size);
  fp4_output_stage_kernel<scalar_t><<<output_grid, kBlockSize, 0, stream>>>(
      static_cast<const float*>(activated.data_ptr()),
      static_cast<const float*>(topk_weights.data_ptr()),
      static_cast<const int32_t*>(local_expert_ids.data_ptr()),
      static_cast<const uint8_t*>(w2_packed.data_ptr()),
      static_cast<const uint8_t*>(w2_scale.data_ptr()),
      static_cast<scalar_t*>(out.data_ptr()),
      topk,
      hidden_size,
      local_intermediate_size,
      w2_packed.size(2),
      w2_scale.size(2));
  check_launch("fp4_output_stage_kernel");
}

}  // namespace

void fp4_grouped_moe(ffi::TensorView out,
                     ffi::TensorView input,
                     ffi::TensorView topk_weights,
                     ffi::TensorView global_expert_ids,
                     ffi::TensorView local_expert_ids,
                     ffi::TensorView w13_packed,
                     ffi::TensorView w13_scale,
                     ffi::TensorView w2_packed,
                     ffi::TensorView w2_scale,
                     ffi::TensorView assignment_indices,
                     ffi::TensorView expert_counts,
                     ffi::TensorView expert_offsets,
                     ffi::TensorView blockscale_offsets,
                     ffi::TensorView problem_sizes1,
                     ffi::TensorView problem_sizes2,
                     double swiglu_limit,
                     int64_t num_total_experts,
                     int64_t local_expert_offset,
                     int64_t local_num_experts) {
  (void)global_expert_ids;
  (void)blockscale_offsets;
  (void)problem_sizes1;
  (void)problem_sizes2;
  (void)num_total_experts;
  (void)local_expert_offset;
  (void)local_num_experts;

  check_musa(out, "out");
  check_musa(input, "input");
  check_musa(topk_weights, "topk_weights");
  check_musa(local_expert_ids, "local_expert_ids");
  check_musa(w13_packed, "w13_packed");
  check_musa(w13_scale, "w13_scale");
  check_musa(w2_packed, "w2_packed");
  check_musa(w2_scale, "w2_scale");
  check_musa(assignment_indices, "assignment_indices");
  check_musa(expert_counts, "expert_counts");
  check_musa(expert_offsets, "expert_offsets");

  check_same_device(input, out, "input", "out");
  check_same_device(input, topk_weights, "input", "topk_weights");
  check_same_device(input, local_expert_ids, "input", "local_expert_ids");
  check_same_device(input, w13_packed, "input", "w13_packed");
  check_same_device(input, w13_scale, "input", "w13_scale");
  check_same_device(input, w2_packed, "input", "w2_packed");
  check_same_device(input, w2_scale, "input", "w2_scale");
  check_same_device(input, assignment_indices, "input", "assignment_indices");
  check_same_device(input, expert_counts, "input", "expert_counts");
  check_same_device(input, expert_offsets, "input", "expert_offsets");

  check_contiguous(out, "out");
  check_contiguous(input, "input");
  check_contiguous(topk_weights, "topk_weights");
  check_contiguous(local_expert_ids, "local_expert_ids");
  check_contiguous(w13_packed, "w13_packed");
  check_contiguous(w13_scale, "w13_scale");
  check_contiguous(w2_packed, "w2_packed");
  check_contiguous(w2_scale, "w2_scale");
  check_contiguous(assignment_indices, "assignment_indices");
  check_contiguous(expert_counts, "expert_counts");
  check_contiguous(expert_offsets, "expert_offsets");

  TVM_FFI_ICHECK_EQ(input.ndim(), 2) << "input must be [T, H]";
  TVM_FFI_ICHECK_EQ(topk_weights.ndim(), 2)
      << "topk_weights must be [T, topk]";
  TVM_FFI_ICHECK_EQ(local_expert_ids.ndim(), 2)
      << "local_expert_ids must be [T, topk]";
  TVM_FFI_ICHECK_EQ(w13_packed.ndim(), 3)
      << "w13_packed must be [E, 2I, H/2]";
  TVM_FFI_ICHECK_EQ(w13_scale.ndim(), 3)
      << "w13_scale must be [E, 2I, H/32]";
  TVM_FFI_ICHECK_EQ(w2_packed.ndim(), 3)
      << "w2_packed must be [E, H, I/2]";
  TVM_FFI_ICHECK_EQ(w2_scale.ndim(), 3)
      << "w2_scale must be [E, H, I/32]";
  TVM_FFI_ICHECK_EQ(out.ndim(), 2) << "out must be [T, H]";
  TVM_FFI_ICHECK_EQ(assignment_indices.ndim(), 1)
      << "assignment_indices must be [T * topk]";
  TVM_FFI_ICHECK_EQ(expert_counts.ndim(), 1)
      << "expert_counts must be [E]";
  TVM_FFI_ICHECK_EQ(expert_offsets.ndim(), 1)
      << "expert_offsets must be [E + 1]";

  check_dtype(topk_weights, kFloat32, "topk_weights");
  check_dtype(local_expert_ids, kInt32, "local_expert_ids");
  check_dtype(w13_packed, kUInt8, "w13_packed");
  check_dtype(w13_scale, kUInt8, "w13_scale");
  check_dtype(w2_packed, kUInt8, "w2_packed");
  check_dtype(w2_scale, kUInt8, "w2_scale");
  check_dtype(assignment_indices, kInt32, "assignment_indices");
  check_dtype(expert_counts, kInt32, "expert_counts");
  check_dtype(expert_offsets, kInt32, "expert_offsets");
  TVM_FFI_ICHECK(dtype_equal(input.dtype(), out.dtype()))
      << "input and out dtype must match";

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t num_experts = w13_packed.size(0);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;

  TVM_FFI_ICHECK_EQ(out.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out.size(1), hidden_size);
  TVM_FFI_ICHECK_EQ(topk_weights.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(local_expert_ids.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(local_expert_ids.size(1), topk);
  TVM_FFI_ICHECK_EQ(assignment_indices.size(0), num_tokens * topk);
  TVM_FFI_ICHECK_EQ(w13_packed.size(1) % 2, 0);
  TVM_FFI_ICHECK_EQ(w13_packed.size(2) * 2, hidden_size);
  TVM_FFI_ICHECK_EQ(w13_scale.size(0), num_experts);
  TVM_FFI_ICHECK_EQ(w13_scale.size(1), w13_packed.size(1));
  TVM_FFI_ICHECK_EQ(w13_scale.size(2) * 32, hidden_size);
  TVM_FFI_ICHECK_EQ(w2_packed.size(0), num_experts);
  TVM_FFI_ICHECK_EQ(w2_packed.size(1), hidden_size);
  TVM_FFI_ICHECK_EQ(w2_packed.size(2) * 2, local_intermediate_size);
  TVM_FFI_ICHECK_EQ(w2_scale.size(0), num_experts);
  TVM_FFI_ICHECK_EQ(w2_scale.size(1), hidden_size);
  TVM_FFI_ICHECK_EQ(w2_scale.size(2) * 32, local_intermediate_size);
  TVM_FFI_ICHECK_EQ(expert_counts.size(0), num_experts);
  TVM_FFI_ICHECK_EQ(expert_offsets.size(0), num_experts + 1);

  const float swiglu_limit_f = static_cast<float>(swiglu_limit);
  if (dtype_equal(input.dtype(), kBFloat16)) {
    launch_fp4_grouped_moe<mutlass::bfloat16_t>(out,
                                                input,
                                                topk_weights,
                                                local_expert_ids,
                                                w13_packed,
                                                w13_scale,
                                                w2_packed,
                                                w2_scale,
                                                assignment_indices,
                                                expert_counts,
                                                expert_offsets,
                                                swiglu_limit_f);
  } else if (dtype_equal(input.dtype(), kFloat16)) {
    launch_fp4_grouped_moe<mutlass::half_t>(out,
                                            input,
                                            topk_weights,
                                            local_expert_ids,
                                            w13_packed,
                                            w13_scale,
                                            w2_packed,
                                            w2_scale,
                                            assignment_indices,
                                            expert_counts,
                                            expert_offsets,
                                            swiglu_limit_f);
  } else {
    TVM_FFI_ICHECK(false) << "fp4_grouped_moe only supports bf16/fp16 input";
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_grouped_moe, fp4_grouped_moe);
