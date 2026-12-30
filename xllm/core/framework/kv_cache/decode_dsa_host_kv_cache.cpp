/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "framework/kv_cache/decode_dsa_host_kv_cache.h"

#if defined(USE_NPU)
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <cstdint>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "framework/kv_cache/kv_cache_shape.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/parallel_state/process_group.h"
#include "platform/npu/npu_host_registration.h"
#endif

namespace xllm {

#if defined(USE_NPU)
namespace {

size_t dsa_host_tensor_nbytes(const std::vector<int64_t>& shape,
                              torch::ScalarType dtype) {
  CHECK(!shape.empty()) << "Decode DSA Host tensor shape must be non-empty.";
  size_t count = 1;
  for (int64_t dim : shape) {
    CHECK_GT(dim, 0) << "tensor dim must be positive";
    const size_t dim_size = static_cast<size_t>(dim);
    CHECK_LE(count, std::numeric_limits<size_t>::max() / dim_size);
    count *= dim_size;
  }
  const size_t elem_size = static_cast<size_t>(torch::elementSize(dtype));
  CHECK_GT(elem_size, static_cast<size_t>(0));
  CHECK_LE(count, std::numeric_limits<size_t>::max() / elem_size);
  return count * elem_size;
}

size_t page_aligned_host_bytes(size_t bytes) {
  const size_t alignment = static_cast<size_t>(host_page_size());
  CHECK_LE(bytes, std::numeric_limits<size_t>::max() - (alignment - 1));
  return (bytes + alignment - 1) / alignment * alignment;
}

void validate_dsa_host_tensor_role(KVCacheTensorRole role) {
  CHECK(role == KVCacheTensorRole::KEY || role == KVCacheTensorRole::VALUE);
}

class DsaDecodeHostKVAllocator final : public KVCacheTensorAllocator {
 public:
  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override {
    validate_dsa_host_tensor_role(role);
    CHECK(device.is_privateuseone());
    const c10::DeviceGuard guard(device);
    const size_t bytes = dsa_host_tensor_nbytes(shape, dtype);
    const size_t alignment = static_cast<size_t>(host_page_size());
    CHECK_LE(bytes, std::numeric_limits<size_t>::max() - 2 * (alignment - 1));
    const size_t mapped_bytes = (bytes + alignment - 1) / alignment * alignment;
    void* allocation = nullptr;
    CHECK_EQ(aclrtMallocHost(&allocation, mapped_bytes + alignment - 1),
             ACL_SUCCESS)
        << "Cannot allocate DSA Host KV, bytes=" << bytes;
    const uintptr_t base = reinterpret_cast<uintptr_t>(allocation);
    void* address = reinterpret_cast<void*>(
        base + (alignment - base % alignment) % alignment);
    prefault_host_pages(address, mapped_bytes);
    void* alias = nullptr;
    CHECK_EQ(aclrtHostRegister(
                 address, mapped_bytes, ACL_HOST_REGISTER_MAPPED, &alias),
             ACL_SUCCESS)
        << "Cannot map DSA Host KV, bytes=" << mapped_bytes;
    CHECK_NE(alias, nullptr);
    std::shared_ptr<void> storage(address, [device, allocation](void* mapped) {
      const c10::DeviceGuard release_guard(device);
      CHECK_EQ(aclrtHostUnregister(mapped), ACL_SUCCESS)
          << "Cannot release DSA Host KV with a live device mapping.";
      CHECK_EQ(aclrtFreeHost(allocation), ACL_SUCCESS);
    });
    return torch::from_blob(
        address,
        shape,
        [storage = std::move(storage)](void* /*unused*/) {},
        torch::dtype(dtype).device(torch::kCPU));
  }
};

class SharedDsaDecodeHostKVAllocator final : public KVCacheTensorAllocator {
 public:
  SharedDsaDecodeHostKVAllocator(std::shared_ptr<SharedHostKVRegion> mapping,
                                 int64_t mapping_bytes)
      : mapping_(std::move(mapping)), mapping_bytes_(mapping_bytes) {
    CHECK(mapping_ != nullptr);
  }

  torch::Tensor allocate(KVCacheTensorRole role,
                         const std::vector<int64_t>& shape,
                         torch::ScalarType dtype,
                         const torch::Device& device) override {
    validate_dsa_host_tensor_role(role);
    CHECK(device.is_privateuseone() || device.is_cpu());
    const int64_t aligned_bytes = static_cast<int64_t>(
        page_aligned_host_bytes(dsa_host_tensor_nbytes(shape, dtype)));
    CHECK_LE(aligned_bytes, mapping_bytes_ - next_offset_)
        << "Shared Decode DSA Host KV mapping exhausted: offset="
        << next_offset_ << ", aligned_bytes=" << aligned_bytes
        << ", mapping_bytes=" << mapping_bytes_;
    const int64_t offset = next_offset_;
    next_offset_ += aligned_bytes;
    mapping_->pin_on_device(offset, aligned_bytes, device, /*prefault=*/false);
    return torch::from_blob(
        mapping_->at(offset),
        shape,
        [mapping = mapping_](void* /*unused*/) {},
        torch::dtype(dtype).device(torch::kCPU));
  }

 private:
  std::shared_ptr<SharedHostKVRegion> mapping_;
  const int64_t mapping_bytes_;
  int64_t next_offset_ = 0;
};

}  // namespace

std::shared_ptr<KVCacheTensorAllocator> dsa_decode_host_kv_allocator(
    ProcessGroup* host_group,
    const KVCacheShape* kv_cache_shape,
    int64_t num_full_attention_layers,
    torch::ScalarType dtype,
    bool* owns_shared_pool) {
  if (owns_shared_pool != nullptr) {
    *owns_shared_pool = true;
  }
  if (host_group == nullptr || host_group->world_size() <= 1) {
    return std::make_shared<DsaDecodeHostKVAllocator>();
  }

  CHECK(kv_cache_shape != nullptr);
  CHECK_GT(num_full_attention_layers, 0);
  const size_t key_aligned = page_aligned_host_bytes(
      dsa_host_tensor_nbytes(kv_cache_shape->key_cache_shape(), dtype));
  const size_t value_aligned =
      kv_cache_shape->has_value_cache_shape()
          ? page_aligned_host_bytes(dsa_host_tensor_nbytes(
                kv_cache_shape->value_cache_shape(), dtype))
          : 0;
  const size_t per_layer_bytes = key_aligned + value_aligned;
  const size_t full_layers = static_cast<size_t>(num_full_attention_layers);
  CHECK_LE(per_layer_bytes, std::numeric_limits<size_t>::max() / full_layers);
  const size_t total_bytes = per_layer_bytes * full_layers;
  CHECK_LE(total_bytes,
           static_cast<size_t>(std::numeric_limits<int64_t>::max()));
  const int64_t mapping_bytes = static_cast<int64_t>(total_bytes);

  std::ostringstream layout;
  layout << num_full_attention_layers << '|' << static_cast<int32_t>(dtype)
         << '|' << c10::IntArrayRef(kv_cache_shape->key_cache_shape()) << '|'
         << c10::IntArrayRef(kv_cache_shape->value_cache_shape());
  const int64_t layout_tag =
      static_cast<int64_t>(std::hash<std::string>{}(layout.str()));
  const LocalHostCohort cohort =
      discover_local_host_cohort(*host_group,
                                 layout_tag,
                                 mapping_bytes,
                                 /*subgroup_id=*/0,
                                 "Decode DSA Host KV");
  if (owns_shared_pool != nullptr) {
    *owns_shared_pool = cohort.is_owner;
  }
  std::shared_ptr<SharedHostKVRegion> mapping =
      open_shared_host_kv_region(*host_group,
                                 cohort,
                                 mapping_bytes,
                                 torch::Device(torch::kCPU),
                                 "xllm-decode-dsa-host-kv",
                                 "Decode DSA Host KV");
  if (mapping != nullptr && cohort.is_owner) {
    prefault_host_pages(mapping->at(0), total_bytes);
    LOG(INFO) << "Decode DSA shared Host KV pool: local_ranks="
              << cohort.rank_count
              << ", full_layers=" << num_full_attention_layers
              << ", mapping_bytes=" << mapping_bytes;
  }
  // Keep collective order identical across all ranks in host_group (including
  // singleton cohorts on split nodes) while ensuring peers have opened the
  // shared region and owners have prefaulted pages.
  gather_shared_host_metadata(*host_group, torch::ones({1}, torch::kInt64));
  if (mapping == nullptr) {
    return std::make_shared<DsaDecodeHostKVAllocator>();
  }
  return std::make_shared<SharedDsaDecodeHostKVAllocator>(std::move(mapping),
                                                          mapping_bytes);
}
#endif

}  // namespace xllm
