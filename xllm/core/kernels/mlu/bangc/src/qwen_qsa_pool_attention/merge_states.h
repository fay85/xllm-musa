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
#include "kernels/mlu/bangc/src/qwen_qsa_pool_attention/gating.h"

// Per-owner online softmax states are merged across key parts; shared by the
// per-row and the request-union kernels. Included inside their namespace.

// Owner state slots hold up to this many query heads.
constexpr int32_t kHeadCapacity = 16;

struct MergeBuffers {
  float* maxima;
  float* sums;
  float* slices;
  float* weights;
  float* new_max;
  float* denominator;
  float* accum;
  bfloat16_t* result;
  // Optional sigmoid already computed by the owner before key processing.
  // The surrounding cluster barriers protect this shared SRAM round.
  const bfloat16_t* sigmoid_in_sram = nullptr;
  bfloat16_t* gate_values = nullptr;
};

// Merges the online states of all parts of one owner for one feature slice
// (a multiple of 64 wide). States are [part][head_stride][FeatureTile].
// Without stat_stride, maxima and sums are [part][head_stride]; with it both
// sit in one [part][stat_stride] block (maxima then sums at sums - maxima),
// loaded whole and split on chip.
template <int32_t FeatureTile, mluMemcpyDirection_t Load>
__mlu_func__ void merge_slice(bfloat16_t* output,
                              const float* states,
                              const float* maxima,
                              const float* sums,
                              int32_t slice,
                              int32_t parts,
                              int32_t group,
                              int32_t dim,
                              const QsaFusedArgs& args,
                              int64_t row,
                              int32_t first_head,
                              int32_t feature_start,
                              const MergeBuffers& b,
                              int32_t head_stride = kHeadCapacity,
                              int32_t stat_stride = 0,
                              bool reuse_normalized_weights = false) {
  const int32_t count = parts * group;
  if (!reuse_normalized_weights) {
    if (stat_stride > 0) {
      __memcpy_async(
          b.weights, maxima, parts * stat_stride * sizeof(float), Load);
    } else {
      __memcpy_async(b.maxima,
                     maxima,
                     group * sizeof(float),
                     Load,
                     group * sizeof(float),
                     head_stride * sizeof(float),
                     parts - 1);
      __memcpy_async(b.sums,
                     sums,
                     group * sizeof(float),
                     Load,
                     group * sizeof(float),
                     head_stride * sizeof(float),
                     parts - 1);
    }
  }
  if (head_stride == group && slice == FeatureTile) {
    __memcpy_async(b.slices, states, count * slice * sizeof(float), Load);
  } else {
    // [parts][group][slice] from [part][head_stride][FeatureTile].
    __memcpy_async(b.slices,
                   states,
                   slice * sizeof(float),
                   Load,
                   slice * sizeof(float),
                   group - 1,
                   group * slice * sizeof(float),
                   parts - 1,
                   FeatureTile * sizeof(float),
                   group - 1,
                   head_stride * FeatureTile * sizeof(float),
                   parts - 1);
  }
  if (!reuse_normalized_weights && stat_stride > 0) {
    __sync_io();
    __memcpy(b.maxima,
             b.weights,
             group * sizeof(float),
             NRAM2NRAM,
             group * sizeof(float),
             stat_stride * sizeof(float),
             parts - 1);
    __memcpy(b.sums,
             b.weights + (sums - maxima),
             group * sizeof(float),
             NRAM2NRAM,
             group * sizeof(float),
             stat_stride * sizeof(float),
             parts - 1);
  }
  __sync_io_move_compute();
  // Serial feature slices share these normalized part weights. The caller
  // may retain b.maxima after the first slice; all numerator and gate scratch
  // is independent of that buffer. Other merge paths reload their statistics.
  if (!reuse_normalized_weights) {
    __bang_maxpool(b.new_max, b.maxima, group, parts, 1, parts, 1, 1, 1);
    __bang_maximum_scalar(b.new_max, b.new_max, -3.4028234663852886e38f, group);
    __bang_cycle_sub(b.maxima, b.maxima, b.new_max, count, group);
    __bang_pow2(b.maxima, b.maxima, count);
    __bang_mul(b.sums, b.sums, b.maxima, count);
    __bang_sumpool(b.denominator, b.sums, group, parts, 1, parts, 1, 1, 1);
    __bang_maximum_scalar(b.denominator, b.denominator, 1.f, group);
    __bang_recip(b.denominator, b.denominator, group);
    // Normalized weight of every (part, head) state; features are transposed
    // to the lowest dimension for the cycle multiply.
    __bang_cycle_mul(b.maxima, b.maxima, b.denominator, count, group);
  }
  __bang_transpose(b.weights, b.slices, count, slice);
  __bang_cycle_mul(b.weights, b.weights, b.maxima, slice * count, count);
  __bang_transpose(b.slices, b.weights, slice, count);
  __bang_sumpool(b.accum, b.slices, group * slice, 1, parts, 1, parts, 1, 1);
  __bang_float2bfloat16_rn(b.result, b.accum, group * slice);
  if (b.sigmoid_in_sram != nullptr) {
    __memcpy(b.gate_values,
             b.sigmoid_in_sram,
             slice * sizeof(bfloat16_t),
             SRAM2NRAM,
             slice * sizeof(bfloat16_t),
             FeatureTile * sizeof(bfloat16_t),
             group - 1);
    __bang_mul(b.result, b.result, b.gate_values, group * slice);
  } else {
    apply_gate_values(args,
                      row,
                      first_head,
                      feature_start,
                      slice,
                      group,
                      b.result,
                      reinterpret_cast<bfloat16_t*>(b.weights),
                      b.slices);
  }
  __sync_compute();
  __memcpy(output,
           b.result,
           slice * sizeof(bfloat16_t),
           NRAM2GDRAM,
           dim * sizeof(bfloat16_t),
           slice * sizeof(bfloat16_t),
           group - 1);
}
