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
// Valid historical prefixes are inputs, never read from this step's write set.
struct HistoricalPreparationGeometry {
  // FP32 feature-major pooling channels occupy complete 128-byte units.
  // Keep preparation independent of the wider retained scoring pool.
  static constexpr int32_t kPoolAlignmentBytes = 128;
  static constexpr int32_t kCompactPools = kPoolAlignmentBytes / sizeof(float);
};

template <int32_t Pools, int32_t MaxDim, bool Expanded>
__mlu_func__ void prepare_new_cache_groups(bfloat16_t* workspace,
                                           bfloat16_t* pooled_bf,
                                           bfloat16_t* raw_bf,
                                           bfloat16_t* rope_bf,
                                           float* raw,
                                           float* even,
                                           float* odd,
                                           float* squares,
                                           float* gamma,
                                           float* auxiliary,
                                           float* product,
                                           const PoolScoreParams& p,
                                           int64_t request,
                                           int64_t fresh_start,
                                           int32_t fresh_count,
                                           int64_t commit_begin,
                                           int64_t complete_end,
                                           int32_t dpad,
                                           bool commit_new) {
  constexpr int32_t kPoolTile = Pools;
  constexpr int32_t kMaxDim = MaxDim;
  const int32_t elements = Pools * dpad;
  __bang_write_value(even, elements, 0.0f);
  __bang_write_value(odd, elements, 0.0f);
  const bool rope_ready =
      prepare_cache_groups_joint<kPoolTile, kMaxDim, Expanded>(
          Expanded ? reinterpret_cast<bfloat16_t*>(workspace) : raw_bf,
          rope_bf,
          Expanded ? squares : raw,
          even,
          odd,
          p,
          request,
          fresh_start,
          dpad,
          fresh_count);
  if (!rope_ready) {
    accumulate_cache_groups<kPoolTile, kMaxDim>(raw_bf,
                                                rope_bf,
                                                raw,
                                                even,
                                                odd,
                                                p,
                                                request,
                                                fresh_start,
                                                dpad,
                                                fresh_count);
  }
  __bang_add(even, even, odd, elements);
  __bang_mul_scalar(even, even, 1.0f / p.pool_size, elements);
  // BF16 mean and BF16 normalized keys are real MR !78 boundaries.
  __bang_float2bfloat16_rn(pooled_bf, even, elements);
  __bang_bfloat162float(even, pooled_bf, elements);
  // Raw-token staging reused this storage. Invalid rows must be defined
  // before applying the whole-tile rotary transform.
  if (!rope_ready) {
    __bang_write_value(
        rope_bf, kPoolTile * 2 * p.rotary_dim, static_cast<bfloat16_t>(0));
    load_cache_groups(rope_bf,
                      p,
                      request,
                      fresh_start * p.pool_size,
                      p.dim,
                      2 * p.rotary_dim,
                      2 * p.rotary_dim,
                      fresh_count);
  }
  // Padded feature columns are zero; reduce complete rows without scalar
  // NRAM-to-GPR round trips. Keep the real feature count as the divisor.
  // Feature-major layout makes pools independent SIMD channels. Reducing
  // dpad windows with channel=1 serializes short rows in the pooling unit.
  __bang_transpose(raw, even, kPoolTile, dpad);
  __bang_mul(squares, raw, raw, elements);
  __bang_sumpool(product, squares, kPoolTile, 1, dpad, 1, dpad, dpad, 1);
  __bang_mul_scalar(product, product, 1.0f / p.dim, kPoolTile);
  __bang_add_scalar(product, product, p.eps, kPoolTile);
  __bang_rsqrt(product, product, kPoolTile);
  __bang_cycle_mul(raw, raw, product, elements, kPoolTile);
  __bang_transpose(even, raw, dpad, kPoolTile);
  __bang_cycle_mul(even, even, gamma, elements, dpad);
  __bang_float2bfloat16_rn(pooled_bf, even, elements);
  // The normalized BF16 boundary is retained in place. Transform only the
  // rotary prefix; nonrotary features need no FP32 round trip.
  apply_pool_rope_bf16<kPoolTile>(pooled_bf,
                                  raw_bf,
                                  rope_bf,
                                  raw,
                                  even,
                                  odd,
                                  squares,
                                  auxiliary,
                                  dpad,
                                  p.rotary_dim);

  if (p.commit_summaries && commit_new) {
    commit_cache_summaries(p,
                           pooled_bf,
                           request,
                           fresh_start,
                           fresh_count,
                           commit_begin,
                           complete_end,
                           dpad);
  }
}

template <int32_t Pools, int32_t MaxDim, bool Expanded>
__mlu_func__ void prepare_historical_cache_groups_compact(
    bfloat16_t* workspace,
    bfloat16_t* pooled_bf,
    bfloat16_t* raw_bf,
    bfloat16_t* rope_bf,
    float* raw,
    float* even,
    float* odd,
    float* squares,
    float* gamma,
    float* auxiliary,
    float* product,
    const PoolScoreParams& p,
    int64_t request,
    int64_t group_start,
    int32_t valid_groups,
    int64_t commit_begin,
    int64_t complete_end,
    int32_t dpad,
    bool commit_new) {
  const int32_t elements = Pools * dpad;
  const int32_t old_count = static_cast<int32_t>(std::min<int64_t>(
      valid_groups, std::max<int64_t>(0, commit_begin - group_start)));
  const int32_t fresh_count = valid_groups - old_count;
  const int64_t fresh_start = group_start + old_count;
  if (fresh_count > 0) {
    constexpr int32_t kCompactPools =
        Pools < HistoricalPreparationGeometry::kCompactPools
            ? Pools
            : HistoricalPreparationGeometry::kCompactPools;
    if (fresh_count <= kCompactPools) {
      prepare_new_cache_groups<kCompactPools, MaxDim, Expanded>(workspace,
                                                                pooled_bf,
                                                                raw_bf,
                                                                rope_bf,
                                                                raw,
                                                                even,
                                                                odd,
                                                                squares,
                                                                gamma,
                                                                auxiliary,
                                                                product,
                                                                p,
                                                                request,
                                                                fresh_start,
                                                                fresh_count,
                                                                commit_begin,
                                                                complete_end,
                                                                dpad,
                                                                commit_new);
      if constexpr (kCompactPools < Pools) {
        if (old_count == 0) {
          // No prefix merge follows to define the remaining scoring rows.
          // Preserve the original zero padding before packing the full K tile.
          __bang_write_value(pooled_bf + kCompactPools * dpad,
                             (Pools - kCompactPools) * dpad,
                             static_cast<bfloat16_t>(0));
          __sync();  // RAW: padding Compute -> K packing/score consumer.
        }
      }
    } else {
      prepare_new_cache_groups<Pools, MaxDim, Expanded>(workspace,
                                                        pooled_bf,
                                                        raw_bf,
                                                        rope_bf,
                                                        raw,
                                                        even,
                                                        odd,
                                                        squares,
                                                        gamma,
                                                        auxiliary,
                                                        product,
                                                        p,
                                                        request,
                                                        fresh_start,
                                                        fresh_count,
                                                        commit_begin,
                                                        complete_end,
                                                        dpad,
                                                        commit_new);
    }
  }
  if (old_count > 0) {
    // The scoring views overwrite raw_bf, so the merged K must end in the
    // original pooled_bf. Save fresh rows before filling the historical prefix;
    // an upward overlapping in-place copy is not safe for this Move path.
    if (fresh_count > 0) {
      __memcpy(raw_bf,
               pooled_bf,
               fresh_count * dpad * sizeof(bfloat16_t),
               NRAM2NRAM);
      __sync();  // RAW/WAR: finish saving fresh K before pooled is overwritten.
    }
    __bang_write_value(pooled_bf, elements, static_cast<bfloat16_t>(0));
    load_historical_cache_groups<Pools, MaxDim>(
        pooled_bf, squares, p, request, group_start, dpad, old_count);
    if (fresh_count > 0) {
      __memcpy(pooled_bf + old_count * dpad,
               raw_bf,
               fresh_count * dpad * sizeof(bfloat16_t),
               NRAM2NRAM);
    }
  } else if (fresh_count == 0) {
    __bang_write_value(pooled_bf, elements, static_cast<bfloat16_t>(0));
  }
}
