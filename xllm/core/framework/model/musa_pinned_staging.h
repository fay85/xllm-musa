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

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "util/tensor_helper.h"

// Generic MUSA hardware optimization for small H2D transfers (applies to all
// MUSA models, including Qwen and DeepSeek-V4.1).
//
// Each helper uses a thread-local 8-slot pinned host ring to coalesce small
// payloads and avoid per-step pinned allocation overhead. Callers must ensure
// the thread does not have more than 8 unconsumed async H2D copies in flight
// on the current stream from the same thread.
namespace xllm::musa_pinned_staging {

#if defined(USE_MUSA)
struct Int32PairPinRing final {
  torch::Tensor slots[8];
  uint32_t seq = 0;
};

struct Int32VecPinRing final {
  torch::Tensor slots[8];
  uint32_t seq = 0;
};

struct AttentionHostPinRing final {
  torch::Tensor slots[8];
  uint32_t seq = 0;
};
#endif

inline bool try_stage_packed_int32_pair(const std::vector<int32_t>& first,
                                        const std::vector<int32_t>& second,
                                        torch::Tensor& first_host_out,
                                        torch::Tensor& second_host_out,
                                        torch::Tensor& first_device_inout,
                                        torch::Tensor& second_device_inout) {
#if defined(USE_MUSA)
  constexpr size_t kMaxPackedBytes = 16384;
  if (first.empty() || second.empty() || first_device_inout.device().is_cpu() ||
      first_device_inout.device() != second_device_inout.device() ||
      first_device_inout.scalar_type() != torch::kInt) {
    return false;
  }
  const torch::ScalarType second_dtype = second_device_inout.scalar_type();
  const bool second_is_i64 = second_dtype == torch::kLong;
  if (!second_is_i64 && second_dtype != torch::kInt) {
    return false;
  }
  const size_t first_bytes = first.size() * sizeof(int32_t);
  const size_t second_offset = (first_bytes + 7u) & ~size_t{7u};
  const size_t second_bytes =
      second.size() * (second_is_i64 ? sizeof(int64_t) : sizeof(int32_t));
  const size_t total_bytes = second_offset + second_bytes;
  if (total_bytes > kMaxPackedBytes) {
    return false;
  }
  static thread_local Int32PairPinRing ring;
  torch::Tensor& pin = ring.slots[(ring.seq++) & 7u];
  if (!pin.defined()) {
    pin = torch::empty({static_cast<int64_t>(kMaxPackedBytes)},
                       torch::TensorOptions()
                           .dtype(torch::kUInt8)
                           .device(torch::kCPU)
                           .pinned_memory(true));
  }
  uint8_t* host_base = pin.data_ptr<uint8_t>();
  std::memcpy(host_base, first.data(), first_bytes);
  if (second_offset > first_bytes) {
    std::memset(host_base + first_bytes, 0, second_offset - first_bytes);
  }
  if (second_is_i64) {
    int64_t* dst = reinterpret_cast<int64_t*>(host_base + second_offset);
    for (size_t i = 0; i < second.size(); ++i) {
      dst[i] = static_cast<int64_t>(second[i]);
    }
  } else {
    std::memcpy(host_base + second_offset, second.data(), second_bytes);
  }
  first_host_out = make_cpu_tensor(first);
  second_host_out = make_cpu_tensor(second);
  const torch::TensorOptions byte_opts =
      first_device_inout.options().dtype(torch::kUInt8);
  torch::Tensor packed =
      pin.narrow(/*dim=*/0,
                 /*start=*/0,
                 /*length=*/static_cast<int64_t>(total_bytes))
          .to(byte_opts, /*non_blocking=*/true);
  const uint8_t* dev_base = packed.data_ptr<uint8_t>();
  first_device_inout = get_tensor_from_blob(
      {static_cast<int64_t>(first.size())}, torch::kInt, dev_base, packed);
  second_device_inout =
      get_tensor_from_blob({static_cast<int64_t>(second.size())},
                           second_dtype,
                           dev_base + second_offset,
                           packed);
  return true;
#else
  (void)first;
  (void)second;
  (void)first_host_out;
  (void)second_host_out;
  (void)first_device_inout;
  (void)second_device_inout;
  return false;
#endif
}

inline bool try_stage_int64_vector(const std::vector<int64_t>& values,
                                   const torch::TensorOptions& options,
                                   torch::Tensor& device_out) {
#if defined(USE_MUSA)
  constexpr size_t kMaxElements = 1024;
  if (values.empty() || values.size() > kMaxElements ||
      options.device().is_cpu()) {
    return false;
  }
  const torch::ScalarType dtype = c10::typeMetaToScalarType(options.dtype());
  if (dtype != torch::kLong) {
    return false;
  }
  static thread_local Int32VecPinRing ring;
  torch::Tensor& pin = ring.slots[(ring.seq++) & 7u];
  const int64_t max_bytes =
      static_cast<int64_t>(kMaxElements * sizeof(int64_t));
  if (!pin.defined()) {
    pin = torch::empty({max_bytes},
                       torch::TensorOptions()
                           .dtype(torch::kUInt8)
                           .device(torch::kCPU)
                           .pinned_memory(true));
  }
  const int64_t count = static_cast<int64_t>(values.size());
  const int64_t bytes = count * static_cast<int64_t>(sizeof(int64_t));
  std::memcpy(
      pin.data_ptr<uint8_t>(), values.data(), static_cast<size_t>(bytes));
  torch::Tensor dev_bytes =
      pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/bytes)
          .to(options.dtype(torch::kUInt8), /*non_blocking=*/true);
  device_out = get_tensor_from_blob(
      {count}, torch::kLong, dev_bytes.data_ptr<uint8_t>(), dev_bytes);
  return true;
#else
  (void)values;
  (void)options;
  (void)device_out;
  return false;
#endif
}

inline bool try_stage_int32_vector(const std::vector<int32_t>& values,
                                   const torch::TensorOptions& options,
                                   torch::Tensor& device_out) {
#if defined(USE_MUSA)
  constexpr size_t kMaxElements = 1024;
  if (values.empty() || values.size() > kMaxElements ||
      options.device().is_cpu()) {
    return false;
  }
  const torch::ScalarType dtype = c10::typeMetaToScalarType(options.dtype());
  const bool is_i64 = dtype == torch::kLong;
  if (!is_i64 && dtype != torch::kInt) {
    return false;
  }
  static thread_local Int32VecPinRing ring;
  torch::Tensor& pin = ring.slots[(ring.seq++) & 7u];
  const int64_t max_bytes =
      static_cast<int64_t>(kMaxElements * sizeof(int64_t));
  if (!pin.defined()) {
    pin = torch::empty({max_bytes},
                       torch::TensorOptions()
                           .dtype(torch::kUInt8)
                           .device(torch::kCPU)
                           .pinned_memory(true));
  }
  const int64_t count = static_cast<int64_t>(values.size());
  uint8_t* host_base = pin.data_ptr<uint8_t>();
  if (is_i64) {
    int64_t* dst = reinterpret_cast<int64_t*>(host_base);
    for (size_t i = 0; i < values.size(); ++i) {
      dst[i] = static_cast<int64_t>(values[i]);
    }
    const int64_t bytes = count * static_cast<int64_t>(sizeof(int64_t));
    torch::Tensor dev_bytes =
        pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/bytes)
            .to(options.dtype(torch::kUInt8), /*non_blocking=*/true);
    device_out = get_tensor_from_blob(
        {count}, torch::kLong, dev_bytes.data_ptr<uint8_t>(), dev_bytes);
  } else {
    const int64_t bytes = count * static_cast<int64_t>(sizeof(int32_t));
    std::memcpy(host_base, values.data(), static_cast<size_t>(bytes));
    torch::Tensor dev_bytes =
        pin.narrow(/*dim=*/0, /*start=*/0, /*length=*/bytes)
            .to(options.dtype(torch::kUInt8), /*non_blocking=*/true);
    device_out = get_tensor_from_blob(
        {count}, torch::kInt, dev_bytes.data_ptr<uint8_t>(), dev_bytes);
  }
  return true;
#else
  (void)values;
  (void)options;
  (void)device_out;
  return false;
#endif
}

template <typename EntryVec, typename DetachFn>
inline bool try_stage_attention_entries(const EntryVec& entries,
                                        uint64_t total_bytes,
                                        bool fixed_capacity,
                                        const torch::Device& target_device,
                                        torch::Tensor& attention_host_buffer,
                                        torch::Tensor& attention_device_buffer,
                                        uint64_t& attention_buffer_capacity,
                                        uint64_t& attention_buffer_bytes,
                                        DetachFn&& detach_if_shared) {
#if defined(USE_MUSA)
  if (fixed_capacity || target_device.is_cpu() || total_bytes > 65536) {
    return false;
  }
  for (const auto& entry : entries) {
    if (entry.host_target != nullptr) {
      return false;
    }
  }
  detach_if_shared();
  static thread_local AttentionHostPinRing pin_ring;
  torch::Tensor& pin = pin_ring.slots[(pin_ring.seq++) & 7u];
  if (!pin.defined()) {
    pin = torch::empty({65536},
                       torch::TensorOptions()
                           .dtype(torch::kUInt8)
                           .device(torch::kCPU)
                           .pinned_memory(true));
  }
  if (!attention_device_buffer.defined() ||
      attention_device_buffer.device() != target_device ||
      attention_buffer_capacity < total_bytes) {
    const uint64_t new_capacity = std::max(
        total_bytes, std::max<uint64_t>(attention_buffer_capacity * 2, 1024));
    attention_device_buffer = torch::empty(
        {static_cast<int64_t>(new_capacity)},
        torch::TensorOptions().dtype(torch::kUInt8).device(target_device));
    attention_buffer_capacity = new_capacity;
  }
  // Do not store the shared 64KiB ring slot in attention_host_buffer, or
  // a subsequent larger rebuild can reuse and overflow it.
  attention_host_buffer = torch::Tensor();
  attention_buffer_bytes = total_bytes;
  char* host_base = static_cast<char*>(pin.data_ptr());
  for (const auto& entry : entries) {
    if (entry.bytes == 0) {
      continue;
    }
    std::memcpy(host_base + entry.offset, entry.source, entry.bytes);
    if (entry.aligned_bytes > entry.bytes) {
      std::memset(host_base + entry.offset + entry.bytes,
                  0,
                  static_cast<size_t>(entry.aligned_bytes - entry.bytes));
    }
  }
  attention_device_buffer
      .narrow(
          /*dim=*/0, /*start=*/0, /*length=*/static_cast<int64_t>(total_bytes))
      .copy_(pin.narrow(/*dim=*/0,
                        /*start=*/0,
                        /*length=*/static_cast<int64_t>(total_bytes)),
             /*non_blocking=*/true);
  const char* device_base =
      static_cast<const char*>(attention_device_buffer.data_ptr());
  for (const auto& entry : entries) {
    if (entry.target == nullptr) {
      continue;
    }
    const void* ptr = device_base + entry.offset;
    if (target_device.type() == torch::kPrivateUse1) {
      *entry.target = get_tensor_from_blob(
          entry.sizes, entry.dtype, ptr, attention_device_buffer);
    }
  }
  return true;
#else
  (void)entries;
  (void)total_bytes;
  (void)fixed_capacity;
  (void)target_device;
  (void)attention_host_buffer;
  (void)attention_device_buffer;
  (void)attention_buffer_capacity;
  (void)attention_buffer_bytes;
  (void)detach_if_shared;
  return false;
#endif
}

class ForwardInputPinRing final {
 public:
  torch::Tensor try_acquire(uint64_t payload_size) {
    if (payload_size > (32ULL << 20)) {
      return {};
    }
    torch::Tensor& backing = slots_[next_++ % slots_.size()];
    if (backing.defined() && backing.storage().use_count() != 1) {
      return {};
    }
    if (!backing.defined() ||
        static_cast<uint64_t>(backing.numel()) < payload_size) {
      uint64_t capacity = 256ULL << 10;
      while (capacity < payload_size) {
        capacity <<= 1;
      }
      backing = torch::empty({static_cast<int64_t>(capacity)},
                             torch::TensorOptions()
                                 .dtype(torch::kUInt8)
                                 .device(torch::kCPU)
                                 .pinned_memory(true));
    }
    return backing.narrow(0, 0, static_cast<int64_t>(payload_size));
  }

 private:
  std::array<torch::Tensor, 4> slots_;
  uint32_t next_ = 0;
};

}  // namespace xllm::musa_pinned_staging
