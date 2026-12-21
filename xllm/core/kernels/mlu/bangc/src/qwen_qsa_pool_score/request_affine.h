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
constexpr int32_t kRequestAffineCoreCapacity = 64;
constexpr int32_t kRequestAffineFlagStride = 128;
constexpr int32_t kRequestAffineFlagWords =
    kRequestAffineFlagStride / sizeof(int32_t);
constexpr int32_t kRequestAffineSharedBytes =
    kRequestAffineCoreCapacity * kRequestAffineFlagStride;

template <int32_t ScratchBytes>
__mlu_func__ bool prove_request_affine(uint8_t* workspace,
                                       float* reduction,
                                       const PoolScoreParams& p,
                                       int64_t full_begin,
                                       int64_t full_end,
                                       int64_t first) {
  constexpr int64_t kExactLimit = int64_t{1}
                                  << std::numeric_limits<float>::digits;
  const int64_t count = full_end - full_begin;
  if (p.visible.int64 || first <= -kExactLimit ||
      first + count - 1 >= kExactLimit) {
    return false;
  }
  constexpr int32_t kAlignment = 128 / sizeof(int32_t);
  constexpr int32_t kBlockRows =
      ScratchBytes / (3 * sizeof(int32_t)) / kAlignment * kAlignment;
  static_assert(kBlockRows > 0,
                "Affine proof must have a positive chunk capacity");
  auto* integers = reinterpret_cast<int32_t*>(workspace);
  auto* floats = reinterpret_cast<float*>(integers + kBlockRows);
  auto* differences = floats + kBlockRows;
  const int64_t span = (count + coreDim - 1) / coreDim;
  const int64_t begin = full_begin + int64_t{coreId} * span;
  const int64_t end = std::min(full_end, begin + span);
  for (int64_t row = begin; row < end; row += kBlockRows) {
    const int32_t rows =
        static_cast<int32_t>(std::min<int64_t>(kBlockRows, end - row));
    const auto* source =
        static_cast<const int32_t*>(p.visible.data) + row * p.visible.stride[0];
    if (p.visible.stride[0] == 1) {
      __memcpy(integers, source, rows * sizeof(int32_t), GDRAM2NRAM);
    } else {
      __memcpy(integers,
               source,
               sizeof(int32_t),
               GDRAM2NRAM,
               sizeof(int32_t),
               p.visible.stride[0] * sizeof(int32_t),
               rows - 1);
    }
    // Endpoints alone are insufficient: verify every converted adjacent pair.
    const int64_t expected = first + row - full_begin;
    if (integers[0] != expected || integers[rows - 1] != expected + rows - 1) {
      return false;
    }
    if (rows > 1) {
      __bang_int322float(floats, integers, rows, 0);
      __bang_sub(differences, floats + 1, floats, rows - 1);
      __bang_add_scalar(differences, differences, -1.0f, rows - 1);
      __bang_abs(differences, differences, rows - 1);
      __bang_maxpool(reduction, differences, 1, 1, rows - 1, 1, rows - 1, 1, 1);
      __sync();  // Close the proof producer before the scalar flag is
                 // inspected.
      const uint32_t bits = *reinterpret_cast<const uint32_t*>(reduction);
      if ((bits & 0x7fffffffU) != 0) {
        return false;
      }
    }
  }
  return true;
}

template <int32_t Columns>
__mlu_func__ void apply_proved_affine_mask(float* scores,
                                           float* mask_scratch,
                                           const int32_t* pattern,
                                           int32_t pattern_zeros,
                                           int32_t rows,
                                           int32_t pool_size,
                                           int64_t group_start,
                                           int64_t first_visibility) {
  auto* keep = reinterpret_cast<int32_t*>(mask_scratch);
  for (int32_t residue = 0; residue < pool_size && residue < rows; ++residue) {
    const int32_t count = (rows - 1 - residue) / pool_size + 1;
    const int64_t valid =
        (first_visibility + residue) / pool_size - group_start;
    __memcpy(keep + residue * Columns,
             pattern + pattern_zeros - valid,
             Columns * sizeof(int32_t),
             NRAM2NRAM,
             pool_size * Columns * sizeof(int32_t),
             -static_cast<int32_t>(sizeof(int32_t)),
             count - 1);
  }
  const int32_t elements = rows * Columns;
  auto* bits = reinterpret_cast<int32_t*>(scores);
  constexpr int32_t kNegativeInfinityBits = -8388608;
  __bang_band(bits, bits, keep, elements);
  __bang_bnot(keep, keep, elements);
  __bang_band_scalar(keep, keep, kNegativeInfinityBits, elements);
  __bang_bor(bits, bits, keep, elements);
}
