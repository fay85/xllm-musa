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
#pragma once

// Copyright 2026 The xLLM Authors. All Rights Reserved.
// Licensed under the Apache License, Version 2.0.
// Included after integer_at(), inside the implementation namespace.
struct RequestMetadataGeometry {
  static constexpr int32_t kBudgetBytes = 2 * 1024;
  static constexpr int32_t kAlignmentBytes = 64;
  static constexpr int32_t kAlignmentElements =
      kAlignmentBytes / sizeof(int64_t);
  // Each request needs one offset and two bounds; offsets also has an end
  // element. Reserve worst-case padding for both independently aligned arrays.
  static constexpr int32_t kCapacity =
      (kBudgetBytes / sizeof(int64_t) - 2 * (kAlignmentElements - 1) - 1) / 3;
};

__mlu_func__ bool cache_request_metadata(const PoolScoreParams& p,
                                         uint8_t* offsets,
                                         uint8_t* bounds) {
  if (p.batch <= 0 || p.batch > RequestMetadataGeometry::kCapacity) {
    return false;
  }
  const int32_t offset_bytes =
      p.offsets.int64 ? sizeof(int64_t) : sizeof(int32_t);
  const int32_t bound_bytes =
      p.commit_bounds.int64 ? sizeof(int64_t) : sizeof(int32_t);
  // Keep the original scalar path for descriptors outside the common DMA
  // stride range. This is a dispatch decision, not an input restriction.
  if (p.offsets.stride[0] < 0 ||
      p.offsets.stride[0] > INT32_MAX / offset_bytes ||
      p.commit_bounds.stride[0] < 0 ||
      p.commit_bounds.stride[0] > INT32_MAX / bound_bytes ||
      p.commit_bounds.stride[1] < 0 ||
      p.commit_bounds.stride[1] > INT32_MAX / bound_bytes) {
    return false;
  }
  if (p.offsets.stride[0] == 1) {
    __memcpy_async(
        offsets, p.offsets.data, (p.batch + 1) * offset_bytes, GDRAM2NRAM);
  } else {
    __memcpy_async(offsets,
                   p.offsets.data,
                   offset_bytes,
                   GDRAM2NRAM,
                   offset_bytes,
                   p.offsets.stride[0] * offset_bytes,
                   p.batch);
  }
  if (p.commit_bounds.stride[1] == 1) {
    if (p.commit_bounds.stride[0] == 2) {
      __memcpy_async(
          bounds, p.commit_bounds.data, p.batch * 2 * bound_bytes, GDRAM2NRAM);
    } else {
      __memcpy_async(bounds,
                     p.commit_bounds.data,
                     2 * bound_bytes,
                     GDRAM2NRAM,
                     2 * bound_bytes,
                     p.commit_bounds.stride[0] * bound_bytes,
                     p.batch - 1);
    }
  } else {
    __memcpy_async(bounds,
                   p.commit_bounds.data,
                   bound_bytes,
                   GDRAM2NRAM,
                   bound_bytes,
                   1,
                   2 * bound_bytes,
                   p.batch - 1,
                   p.commit_bounds.stride[1] * bound_bytes,
                   1,
                   p.commit_bounds.stride[0] * bound_bytes,
                   p.batch - 1);
  }
  __sync();  // RAW: descriptor IO must finish before NRAM scalar reads.
  return true;
}

__mlu_func__ int64_t request_integer_at(View source,
                                        const uint8_t* cached,
                                        int64_t packed_index,
                                        int64_t source_index,
                                        bool ready) {
  if (!ready) {
    return integer_at(source, source_index);
  }
  // Preserve the source integer width; no FP32 conversion or narrowing.
  return source.int64 ? reinterpret_cast<const int64_t*>(cached)[packed_index]
                      : reinterpret_cast<const int32_t*>(cached)[packed_index];
}
