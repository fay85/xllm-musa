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

#include "core/util/registered_slab_pool.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#if defined(USE_NPU)
#include <torch_npu/csrc/core/NPUStorageImpl.h>
#endif

#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace xllm {
namespace {

// First-fit allocation within one fixed address range. Callers synchronize
// access. A multi-range allocation either succeeds completely or restores the
// free list, and releasing adjacent ranges coalesces them automatically.
class RangeAllocator final {
 public:
  using Range = RegisteredSlabPool::Range;

  RangeAllocator(int64_t capacity, uint64_t base_address)
      : capacity_(capacity), base_address_(base_address) {
    free_ranges_.emplace(0, capacity_);
  }

  std::optional<std::vector<Range>> allocate(
      const std::vector<int64_t>& lengths) {
    std::vector<Range> ranges;
    ranges.reserve(lengths.size());
    for (int64_t length : lengths) {
      const auto range = allocate_one(length);
      if (!range) {
        for (auto allocated = ranges.rbegin(); allocated != ranges.rend();
             ++allocated) {
          release(allocated->offset, allocated->length);
        }
        return std::nullopt;
      }
      ranges.emplace_back(*range);
    }
    return ranges;
  }

  bool release(int64_t offset, int64_t length) {
    if (offset < 0 || length <= 0 || offset > capacity_ ||
        length > capacity_ - offset) {
      return false;
    }
    auto next = free_ranges_.lower_bound(offset);
    if (next != free_ranges_.end() && offset + length > next->first) {
      return false;
    }
    if (next != free_ranges_.begin()) {
      const auto previous = std::prev(next);
      const int64_t previous_end = previous->first + previous->second;
      if (previous_end > offset) {
        return false;
      }
      if (previous_end == offset) {
        offset = previous->first;
        length += previous->second;
        free_ranges_.erase(previous);
      }
    }
    if (next != free_ranges_.end() && offset + length == next->first) {
      length += next->second;
      free_ranges_.erase(next);
    }
    free_ranges_.emplace(offset, length);
    return true;
  }

 private:
  std::optional<Range> allocate_one(int64_t length) {
    for (auto range = free_ranges_.begin(); range != free_ranges_.end();
         ++range) {
      const uint64_t address = base_address_ + range->first;
      constexpr uint64_t alignment = RegisteredSlabPool::kAlignment;
      const uint64_t padding = (alignment - address % alignment) % alignment;
      if (padding > static_cast<uint64_t>(range->second) ||
          length > range->second - static_cast<int64_t>(padding)) {
        continue;
      }
      const int64_t begin = range->first;
      const int64_t end = begin + range->second;
      const int64_t offset = begin + static_cast<int64_t>(padding);
      free_ranges_.erase(range);
      if (offset > begin) {
        free_ranges_.emplace(begin, offset - begin);
      }
      if (offset + length < end) {
        free_ranges_.emplace(offset + length, end - offset - length);
      }
      return Range{offset, length};
    }
    return std::nullopt;
  }

  int64_t capacity_;
  uint64_t base_address_;
  std::map<int64_t, int64_t> free_ranges_;
};

}  // namespace

class RegisteredSlabPool::State final {
 public:
  State(std::shared_ptr<const void> owner,
        torch::Tensor bytes,
        std::shared_ptr<const void> registration)
      : owner_(std::move(owner)),
        bytes_(std::move(bytes)),
        registration_(std::move(registration)),
        ranges_(bytes_.numel(), reinterpret_cast<uint64_t>(bytes_.data_ptr())) {
  }

  void release(int64_t offset, int64_t length) {
    std::lock_guard<std::mutex> lock(mutex_);
    CHECK(ranges_.release(offset, length));
  }

  // Destruction order: registration, slab, then platform/backend owner.
  std::shared_ptr<const void> owner_;
  torch::Tensor bytes_;
  std::shared_ptr<const void> registration_;
  mutable std::mutex mutex_;
  RangeAllocator ranges_;
};

RegisteredSlabPool::RegisteredSlabPool(Options options) {
  CHECK_GT(options.capacity_bytes, 0)
      << "Registered slab pool requires positive capacity";
  CHECK(options.register_memory)
      << "Registered slab pool requires memory registration";
  const torch::DeviceGuard guard(options.device);
  auto bytes = torch::empty({options.capacity_bytes},
                            torch::dtype(torch::kUInt8).device(options.device));
  const uint64_t base_address = reinterpret_cast<uint64_t>(bytes.data_ptr());
  CHECK_LE(static_cast<uint64_t>(options.capacity_bytes),
           std::numeric_limits<uint64_t>::max() - base_address)
      << "Registered slab address range overflows";
  auto registration = options.register_memory(bytes);
  CHECK(registration.error_code == 0 && registration.owner)
      << "Registered slab memory registration failed: "
      << registration.error_code;
  state_ = std::make_shared<State>(std::move(options.owner),
                                   std::move(bytes),
                                   std::move(registration.owner));
}

RegisteredSlabPool::Allocation::Allocation(std::shared_ptr<State> state,
                                           RegisteredSlabPool::Range range)
    : state_(std::move(state)), range_(range) {}

RegisteredSlabPool::Allocation::~Allocation() {
  state_->release(range_.offset, range_.length);
}

uint64_t RegisteredSlabPool::Allocation::address() const {
  return reinterpret_cast<uint64_t>(state_->bytes_.data_ptr()) + range_.offset;
}

torch::Tensor RegisteredSlabPool::Allocation::tensor(
    torch::IntArrayRef sizes,
    const torch::TensorOptions& options) {
  std::vector<int64_t> strides(sizes.size());
  int64_t stride = 1;
  for (size_t dimension = sizes.size(); dimension-- > 0;) {
    strides[dimension] = stride;
    stride *= sizes[dimension];
  }
#if defined(USE_NPU)
  if (options.device().is_privateuseone()) {
    const torch::DeviceGuard guard(options.device());
    // On NPU, torch::from_blob creates a plain c10::StorageImpl rather than
    // torch_npu::NPUStorageImpl, so NPU/HCCL ops that read NPUStorageDesc
    // access out-of-bounds format metadata. Build an NPUStorageImpl backed by
    // the registered slab address and bind it via set_() so the tensor stays
    // zero-copy with valid ACL_FORMAT_ND storage metadata.
    torch::Tensor tensor = torch::empty({0}, options);
    const size_t tensor_nbytes = at::detail::computeStorageNbytesContiguous(
        sizes, tensor.dtype().itemsize());
    CHECK_LE(tensor_nbytes, static_cast<size_t>(range_.length))
        << "Registered slab tensor exceeds allocated range";
    void* raw_ptr = reinterpret_cast<void*>(address());
    auto* owner = new std::shared_ptr<Allocation>(shared_from_this());
    torch::DataPtr data_ptr(
        raw_ptr,
        owner,
        [](void* ctx) {
          delete static_cast<std::shared_ptr<Allocation>*>(ctx);
        },
        options.device());
    auto storage_impl_create =
        c10::GetStorageImplCreate(c10::DeviceType::PrivateUse1);
    c10::Allocator* allocator = c10::GetAllocator(c10::DeviceType::PrivateUse1);
    torch::Storage storage(
        storage_impl_create(c10::StorageImpl::use_byte_size_t(),
                            c10::SymInt(tensor_nbytes),
                            std::move(data_ptr),
                            allocator,
                            /*resizable=*/false));
    tensor.set_(storage, /*storage_offset=*/0, sizes, strides);
    auto* npu_storage = static_cast<torch_npu::NPUStorageImpl*>(
        tensor.storage().unsafeGetStorageImpl());
    npu_storage->npu_desc_.origin_format_ = ACL_FORMAT_ND;
    npu_storage->npu_desc_.npu_format_ = ACL_FORMAT_ND;
    CHECK_EQ(tensor.data_ptr(), raw_ptr)
        << "Registered slab NPU tensor must preserve the registered address";
    return tensor;
  }
#endif
  return torch::from_blob(
      reinterpret_cast<void*>(address()),
      sizes,
      strides,
      [allocation = shared_from_this()](void* /*unused*/) {},
      options);
}

std::optional<std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>>>
RegisteredSlabPool::allocate(const std::vector<int64_t>& lengths) {
  std::optional<std::vector<RegisteredSlabPool::Range>> ranges;
  {
    std::lock_guard<std::mutex> lock(state_->mutex_);
    ranges = state_->ranges_.allocate(lengths);
  }
  if (!ranges) {
    return std::nullopt;
  }
  std::vector<std::shared_ptr<Allocation>> allocations;
  allocations.reserve(ranges->size());
  for (const auto& range : *ranges) {
    allocations.emplace_back(new Allocation(state_, range));
  }
  return allocations;
}

void RegisteredSlabPool::release(int64_t offset, int64_t length) {
  state_->release(offset, length);
}

}  // namespace xllm
