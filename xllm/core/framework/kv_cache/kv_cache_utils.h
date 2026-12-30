/* Copyright 2025-2026 The xLLM Authors.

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

#include <glog/logging.h>
#include <torch/torch.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "common/macros.h"
#include "core/common/constants.h"
#include "core/common/types.h"
#include "util/tensor_helper.h"

#if defined(USE_NPU)
#ifdef TORCH_HIGHER_THAN_PTA6
#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#else
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/framework/utils/OpPreparation.h>
#endif
#endif

#include "framework/block/block.h"
#include "framework/kv_cache/cache_layout_types.h"
#include "framework/kv_cache/kv_cache_capacity.h"
#include "framework/kv_cache/kv_cache_tensor_allocator.h"
#include "framework/kv_cache/kv_cache_tensor_role.h"

namespace xllm {

class KVCacheShape;
class ProcessGroup;
#if defined(USE_MLU)
namespace mlu {
class MLUHostMemoryRegion;
}
#endif
#if defined(USE_MUSA)
namespace musa {
class MUSAHostMemoryRegion;
}
#endif

struct KVCacheCreateOptions {
  PROPERTY(BlockType, kv_block_type) = BlockType::KV;
  PROPERTY(torch::Device, device) = torch::Device(torch::kCPU);
  // kvcache dtype for key/value cache, index cache
  PROPERTY(torch::ScalarType, dtype) = torch::kBFloat16;
  // ssm dtype for linear attention layers
  PROPERTY(torch::ScalarType, ssm_dtype) = torch::kBFloat16;
  PROPERTY(int64_t, host_block_count) = 0;
  PROPERTY(int64_t, num_layers) = 0;
  // full attention interval for linear attention layers
  PROPERTY(int64_t, full_attention_interval) = 1;
  // Per-layer attention type ("full_attention"/"attention" vs linear-attention
  // types). When non-empty it drives the linear-layer decision per layer
  // instead of the periodic full_attention_interval.
  PROPERTY(std::vector<std::string>, layer_types) = {};
  PROPERTY(std::string, model_id);
  PROPERTY(std::string, model_type);
  // RL deep-sleep mode: build KV cache over a VMM-backed SleepableAllocator
  // region so it can be released/re-acquired by sleep()/wake_up().
  PROPERTY(bool, enable_sleep_mode) = false;
  PROPERTY(bool, enable_linear_attention) = false;
  PROPERTY(bool, enable_lighting_indexer) = false;
  // Empty keeps the legacy full allocation. Otherwise false means that the
  // layer holds no blocks of its own and instead views the shared layerwise
  // scratch cache.
  PROPERTY(std::vector<bool>, layer_cache_owned);
  // Empty keeps the legacy all-layer behavior. Otherwise each entry controls
  // whether that layer owns indexer cache tensors.
  PROPERTY(std::vector<bool>, indexer_cache_enabled_layers);
  PROPERTY(bool, enable_kv_cache_quant) = false;
  // Mate FMHA FP8 KV. Key/value tensors only; conv/SSM stay on dtype.
  PROPERTY(bool, fp8_kv_cache) = false;
  PROPERTY(torch::ScalarType, fp8_kv_dtype) = torch::kFloat8_e4m3fn;
  PROPERTY(std::shared_ptr<KVCacheTensorAllocator>, tensor_allocator);

  // Convenience: true when this options set drives the SFA C8 packed KV cache
  // (int8 nope + bf16 rope + fp32 scale in one row, K==V). Every call site was
  // previously spelling out `util::enable_mla_packed_c8(enable_kv_cache_quant,
  // model_type)`; centralize it so the gate cannot drift by call site.
  bool mla_packed_c8() const;
#if defined(USE_NPU)
  PROPERTY(bool, enable_kv_cache_huge_page_allocator) = false;
#endif
  PROPERTY(bool, enable_indexer_cache_quant) = false;

  // DeepSeek V4 cache allocation metadata.
  PROPERTY(int64_t, block_size) = 0;
  PROPERTY(bool, is_decode) = false;
  PROPERTY(int64_t, head_dim) = 0;
  PROPERTY(int64_t, index_head_dim) = 0;
  PROPERTY(int64_t, window_size) = 0;
  PROPERTY(std::vector<int32_t>, compress_ratios);
  // DeepSeek V4.1: layers that own a Compressor and publish the shared
  // compressed main-KV / index caches. Only kv-source layers allocate TOKEN
  // group tensors; reuse layers read them (contract §2: allocation is driven
  // solely by the kv-source layers' entries).
  PROPERTY(std::vector<int32_t>, kv_source_layer_ids);
};

struct KVCacheTensors {
  torch::Tensor key_cache;
  torch::Tensor value_cache;
};

struct IndexedKVCacheTensors {
  KVCacheTensors kv_cache_tensors;
  torch::Tensor index_cache;
  std::optional<torch::Tensor> index_cache_scale;
  std::optional<torch::Tensor> key_cache_scale;
  std::optional<torch::Tensor> value_cache_scale;
  torch::Tensor kpool_tail;
};

struct QuantizedKVCacheTensors {
  KVCacheTensors kv_cache_tensors;
  torch::Tensor key_cache_scale;
  torch::Tensor value_cache_scale;
};

struct LinearAttentionKVCacheTensors {
  torch::Tensor conv_cache;
  torch::Tensor ssm_cache;
};

struct HostCacheValidationOptions {
  bool enable_host_cache = false;
  bool supports_host_kv_offload = false;
  bool enable_prefix_cache = true;
  bool enable_disagg_pd = false;
  bool enable_kvcache_store = false;
  InstanceRole instance_role = InstanceRole::DEFAULT;
  bool has_key_cache_shape = true;
  bool has_grouped_cache_layout = false;
  bool supports_grouped_cache_offload = false;
  bool has_conv_cache_shape = false;
  bool has_ssm_cache_shape = false;
  std::string kv_cache_dtype = "auto";
  std::string indexer_cache_dtype = "auto";
  std::string model_type;
  // The worker's caches run on an NPU device and at least one registered role
  // would fold more than one physical row per logical block for host transfer
  // (kv split indexer pages or a replicated draft pool). Together these gate
  // the FRACTAL_NZ offload rejection in validate_host_cache_options().
  bool is_npu_platform = false;
  bool needs_transfer_folding = false;
  bool supports_unscaled_fp8_kv_offload = false;
};

struct UnscaledFp8KVCacheValidationOptions {
  bool platform_supports_unscaled_fp8_kv_cache = false;
  bool is_python_v2_model_impl = false;
  bool executor_supports_unscaled_fp8_kv_cache = false;
  bool enable_mla = false;
  torch::ScalarType model_dtype = torch::kBFloat16;
  std::string kv_cache_dtype = "auto";
  std::string model_type;
  std::string model_impl;
};

struct KVCacheTensor {
  KVCacheTensorRole role;
  torch::Tensor tensor;
  int32_t group_id = cache_group_id(BlockType::KV);
  bool sequence_scoped = false;
  std::optional<LogicalShardDescriptor> shard_descriptor;
};

using BlockTypeTensorMap = std::map<KVCacheTensorRole::Value, torch::Tensor>;

// Page size used to round HostPageAlignedRegion allocations.
inline int64_t host_page_size() {
  const int64_t page_size = sysconf(_SC_PAGESIZE);
  CHECK_GT(page_size, 0) << "Failed to query system page size.";
  return page_size;
}

// Byte size of one logical block in a block-dimensioned tensor. Both the
// Host KV layout and the layerwise Host pool derive their per-block geometry
// from this, so callers stay independent of either ownership path.
inline size_t get_block_bytes(const torch::Tensor& tensor) {
  CHECK_GT(tensor.dim(), 1) << "device tensor must contain block dimensions.";
  const torch::Tensor block = tensor[0];
  const int64_t elements = block.numel();
  CHECK_GT(elements, 0) << "tensor must contain elements.";
  const size_t element_size = block.element_size();
  CHECK_GT(element_size, static_cast<size_t>(0)) << "tensor dtype is invalid.";
  CHECK_LE(static_cast<uint64_t>(elements),
           std::numeric_limits<size_t>::max() / element_size)
      << "tensor byte count overflows.";
  return static_cast<size_t>(elements) * element_size;
}

struct HostPageAlignedRegion {
  void* base_ptr = nullptr;
  size_t total_bytes = 0;

  HostPageAlignedRegion();
  explicit HostPageAlignedRegion(size_t bytes);
  HostPageAlignedRegion(const HostPageAlignedRegion&) = delete;
  HostPageAlignedRegion& operator=(const HostPageAlignedRegion&) = delete;
  HostPageAlignedRegion(HostPageAlignedRegion&& other) noexcept;
  HostPageAlignedRegion& operator=(HostPageAlignedRegion&& other) noexcept;
  ~HostPageAlignedRegion();

 private:
#if defined(USE_MLU)
  std::unique_ptr<mlu::MLUHostMemoryRegion> mlu_region_;
#endif
#if defined(USE_MUSA)
  std::unique_ptr<musa::MUSAHostMemoryRegion> musa_region_;
#endif
};

struct DeepSeekV4KVCacheTensors {
  torch::Tensor key_cache;
  torch::Tensor index_cache;
  torch::Tensor indexer_cache_scale;
  torch::Tensor swa_cache;
  torch::Tensor compress_kv_state;
  torch::Tensor compress_score_state;
  torch::Tensor compress_index_kv_state;
  torch::Tensor compress_index_score_state;
  // Packed KV and score states, populated only on MLU.
  torch::Tensor compress_state;
  torch::Tensor compress_index_state;
};

// Whether NPU KV cache should use FRACTAL_NZ layout for a model type.
bool use_npu_nz_kv_cache_layout(const std::string& model_type);

// Cold KPool tail state: zero every element, then mark the circular-tail gate
// row invalid. A finite gate marks a row as initialized; unwritten rows stay
// at -inf so pool completion can reject stale slots. `gate_axis` is the
// dimension holding the gate row: 1 for a full [slots, 2, ...] tensor, 0 for
// a single-slot [2, ...] view.
void reset_kpool_tail_cold(const torch::Tensor& kpool_tail, int64_t gate_axis);

KVCacheTensors create_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options);

IndexedKVCacheTensors create_indexed_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options);

QuantizedKVCacheTensors create_quantized_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options);

LinearAttentionKVCacheTensors create_linear_attention_kv_cache_tensors(
    const KVCacheShape& kv_cache_shape,
    const KVCacheCreateOptions& create_options);

// Return an actionable error for an unsupported host prefix-cache
// configuration, or std::nullopt when the configuration is valid.
std::optional<std::string> validate_host_cache_options(
    const HostCacheValidationOptions& options);

// Return an actionable error when --kv_cache_dtype=fp8_e4m3 is requested
// for an unsupported platform, model, or executor, or std::nullopt if valid.
std::optional<std::string> validate_unscaled_fp8_kv_cache_options(
    const UnscaledFp8KVCacheValidationOptions& options);

// Build [host_blocks, layer_count, ...per_block_dims] from a device shape.
std::vector<int64_t> build_host_group_tensor_shape(
    const std::vector<int64_t>& base_shape,
    int64_t host_block_count,
    int64_t layer_count);

// Fold a per-layer cache shape [blocks * pages, page_tokens, ...] into
// [blocks, pages * page_tokens, ...] so one dim0 row covers one logical block
// and the host transfer's "block id == dim0 row" contract holds. Roles that
// store one row per logical block are returned unchanged. The pages-per-block
// rule is the one physical_rows_per_resource() encodes (cache_layout_builder)
// so the host transfer and the Mooncake manifest path stay in lockstep.
std::vector<int64_t> fold_shape_for_host_transfer(
    const std::vector<int64_t>& shape,
    KVCacheTensorRole::Value role,
    int64_t replicated_block_pages);

// Zero-copy view counterpart of fold_shape_for_host_transfer() for a device
// cache tensor. Requires a contiguous tensor whose dim0 is divisible by the
// role's pages-per-block.
torch::Tensor fold_tensor_rows_for_transfer(const torch::Tensor& tensor,
                                            KVCacheTensorRole::Value role,
                                            int64_t replicated_block_pages);

// Touch one byte per OS page in [address, address + bytes) so backing
// physical pages are faulted in before mlock/aclrtHostRegister and do not
// trigger cold-start minor page faults on the first live requests.
void prefault_host_pages(void* address, size_t bytes);

// Allocate a page-aligned, mlock'd (and NPU-registered) host tensor over a
// HostPageAlignedRegion. The region owns the memory; the tensor is a view.
void create_host_page_aligned_tensor(const std::vector<int64_t>& dims,
                                     torch::ScalarType dtype,
                                     torch::Tensor* tensor,
                                     HostPageAlignedRegion* region);

// Co-located peer cohort discovered within a ProcessGroup (same host boot_id,
// PID namespace, and caller-specified subgroup_id).
struct LocalHostCohort {
  int32_t leader = -1;
  int32_t local_rank = 0;
  int32_t rank_count = 1;
  bool is_owner = true;

  bool shared() const { return rank_count > 1; }
};

// Cross-process shared host memory region with optional per-slice NPU
// mlock + aclrtHostRegister(ACL_HOST_REGISTER_MAPPED) registration.
class SharedHostKVRegion final {
 public:
  SharedHostKVRegion(int32_t descriptor,
                     int64_t bytes,
                     const torch::Device& device);
  ~SharedHostKVRegion();

  SharedHostKVRegion(const SharedHostKVRegion&) = delete;
  SharedHostKVRegion& operator=(const SharedHostKVRegion&) = delete;

  void* at(int64_t offset) const { return static_cast<char*>(data_) + offset; }

  void pin(int64_t offset, int64_t bytes, bool prefault);
  void pin_on_device(int64_t offset,
                     int64_t bytes,
                     const torch::Device& device,
                     bool prefault);

 private:
  const int32_t descriptor_;
  const int64_t bytes_;
  torch::Device device_;
  void* data_ = nullptr;
  std::vector<void*> pinned_;
};

torch::Tensor gather_shared_host_metadata(ProcessGroup& group,
                                          const torch::Tensor& metadata);

LocalHostCohort discover_local_host_cohort(ProcessGroup& group,
                                           int64_t layout_tag,
                                           int64_t expected_bytes,
                                           int64_t subgroup_id,
                                           const char* label);

// Opens a shared host KV region across co-located ranks in `group`. Always
// participates in the collective metadata exchange; returns nullptr when
// `!cohort.shared()`.
std::shared_ptr<SharedHostKVRegion> open_shared_host_kv_region(
    ProcessGroup& group,
    const LocalHostCohort& cohort,
    int64_t mapping_bytes,
    const torch::Device& device,
    const char* region_name,
    const char* label);

#if defined(USE_NPU)
aclFormat get_npu_kv_cache_format(const std::string& model_type);

// Allocate an NPU tensor from the huge-page device allocator. The returned
// tensor owns the ACL allocation and carries the requested NPU format.
torch::Tensor alloc_npu_huge_page_tensor(const std::vector<int64_t>& dims,
                                         torch::ScalarType dtype,
                                         aclFormat format);
#endif

}  // namespace xllm
