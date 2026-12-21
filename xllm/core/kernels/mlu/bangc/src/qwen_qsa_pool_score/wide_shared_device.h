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
// Namespace fragment, included after the validated wide geometry/helpers.
struct SharedQueryGeometry {
  static constexpr int32_t kMaxHeads = 8;
  static constexpr int32_t kBytes = 2 * WideScoreGeometry::kRows * kMaxHeads *
                                    WideScoreGeometry::kDim *
                                    sizeof(bfloat16_t);
};

template <int32_t Rows>
__mlu_func__ void stage_wide_shared_query(bfloat16_t* shared,
                                          const PoolScoreParams& p,
                                          int64_t row,
                                          int32_t count) {
  const auto* source =
      static_cast<const bfloat16_t*>(p.query.data) + row * p.query.stride[0];
  // Dense [row,head,D] -> shared [head,row,D], fixed Rows head pitch.
  __memcpy_async(shared,
                 source,
                 p.dim * sizeof(bfloat16_t),
                 GDRAM2SRAM,
                 Rows * p.dim * sizeof(bfloat16_t),
                 p.heads - 1,
                 p.dim * sizeof(bfloat16_t),
                 count - 1,
                 p.dim * sizeof(bfloat16_t),
                 p.heads - 1,
                 p.heads * p.dim * sizeof(bfloat16_t),
                 count - 1);
}

template <int32_t Pools, int32_t QueryRows, bool Historical = false>
__mlu_global__ void pool_score_device_wide_shared(PoolScoreParams p,
                                                  int64_t cohort_jobs,
                                                  WideTaskPlan plan) {
  constexpr int32_t kPoolTile = Pools;
  constexpr int32_t kMaxDim = WideScoreGeometry::kDim;
  constexpr int32_t kQueryRows = QueryRows;
  constexpr int32_t kPoolElements = kPoolTile * kMaxDim;
  constexpr int32_t kRawBytes = kPoolElements * sizeof(bfloat16_t);
  constexpr int32_t kRopeBytes = 2 * kRawBytes;
  constexpr int32_t kFloatBytes = kPoolElements * sizeof(float);
  constexpr int32_t kPrepBytes = 2 * kRawBytes + kRopeBytes + 4 * kFloatBytes;
  constexpr int32_t kQueryBytes = kQueryRows * kMaxDim * sizeof(bfloat16_t);
  constexpr int32_t kScoreBytes = kQueryRows * kPoolTile * sizeof(float);
  constexpr int32_t kScoringBytes = 2 * kQueryBytes + 2 * kScoreBytes;
  constexpr int32_t kWorkspaceBytes =
      kPrepBytes > kScoringBytes ? kPrepBytes : kScoringBytes;
  constexpr int32_t kSharedHeads = 8;
  constexpr int32_t kSharedHalf = kQueryRows * kSharedHeads * kMaxDim;
  __mlu_shared__ uint8_t shared_storage[2 * kSharedHalf * sizeof(bfloat16_t)]
      __attribute__((aligned(128)));
  auto* shared_queries = reinterpret_cast<bfloat16_t*>(shared_storage);
  const bool compute_core = !__is_mpu();
  __nram__ uint8_t workspace[kWorkspaceBytes] __attribute__((aligned(128)));
  auto* raw_bf = reinterpret_cast<bfloat16_t*>(workspace);
  auto* pooled_bf = reinterpret_cast<bfloat16_t*>(workspace + kRawBytes);
  auto* rope_bf = reinterpret_cast<bfloat16_t*>(workspace + 2 * kRawBytes);
  auto* raw = reinterpret_cast<float*>(workspace + 2 * kRawBytes + kRopeBytes);
  auto* even = raw + kPoolElements;
  auto* odd = even + kPoolElements;
  auto* squares = odd + kPoolElements;
  // These views become live only after all preparation and K packing finish.
  auto* queries = reinterpret_cast<bfloat16_t*>(workspace);
  auto* dots = reinterpret_cast<float*>(workspace + 2 * kQueryBytes);
  auto* results =
      reinterpret_cast<float*>(workspace + 2 * kQueryBytes + kScoreBytes);
  __wram__ bfloat16_t filters[kPoolElements];
  __nram__ int32_t visible32[kQueryRows];
  __nram__ int64_t visible64[kQueryRows];
  __nram__ float metadata[3 * kQueryRows];
  __nram__ uint8_t request_offsets[(RequestMetadataGeometry::kCapacity + 1) *
                                   sizeof(int64_t)]
      __attribute__((aligned(RequestMetadataGeometry::kAlignmentBytes)));
  __nram__ uint8_t
      request_bounds[2 * RequestMetadataGeometry::kCapacity * sizeof(int64_t)]
      __attribute__((aligned(RequestMetadataGeometry::kAlignmentBytes)));
  __nram__ float gamma[kMaxDim];
  __nram__ float rotary_sign[kMaxDim];
  __nram__ float product[kMaxDim];
  const int32_t dpad = (p.dim + 31) / 32 * 32;
  const int32_t elements = kPoolTile * dpad;
  const int64_t pool_tiles = (p.groups + kPoolTile - 1) / kPoolTile;
  const float score_scale = 1.0f / sqrtf(static_cast<float>(p.dim));
  bool request_metadata_ready = false;
  if (compute_core) {
    __bang_write_value(gamma, kMaxDim, 1.0f);
    __memcpy(gamma, p.norm_weight, p.dim * sizeof(float), GDRAM2NRAM);
    __bang_add_scalar(gamma, gamma, 1.0f, p.dim);
    request_metadata_ready =
        cache_request_metadata(p, request_offsets, request_bounds);
  }

  // One job owns a cohort of contiguous K owners and a common Query shard.
  // taskIdY is the logical cluster lane; MPU coreId is not a K owner.
  for (int64_t job = taskIdY; job < cohort_jobs; job += taskDimY) {
    int64_t owner_start = 0;
    int32_t query_shards = plan.query_shards;
    int32_t shard = 0;
    const int64_t whole_cohorts = plan.whole_owners / coreDim;
    if (plan.tail_shards > 0) {
      if (job < whole_cohorts) {
        owner_start = job * coreDim;
        query_shards = 1;
      } else {
        const int64_t tail_job = job - whole_cohorts;
        query_shards = plan.tail_shards;
        owner_start = plan.whole_owners + (tail_job / query_shards) * coreDim;
        shard = tail_job % query_shards;
      }
    } else {
      owner_start = (job / query_shards) * coreDim;
      shard = job % query_shards;
      if (query_shards > 1 && taskDimY % query_shards == 0) {
        shard = (shard + job / taskDimY) % query_shards;
      }
    }
    const int64_t owner = owner_start + (compute_core ? coreId : 0);
    const int64_t request = owner / pool_tiles;
    const int64_t full_begin = request_integer_at(p.offsets,
                                                  request_offsets,
                                                  request,
                                                  request * p.offsets.stride[0],
                                                  request_metadata_ready);
    const int64_t full_end =
        request_integer_at(p.offsets,
                           request_offsets,
                           request + 1,
                           (request + 1) * p.offsets.stride[0],
                           request_metadata_ready);
    const int64_t span =
        (full_end - full_begin + query_shards - 1) / query_shards;
    const int64_t row_begin = full_begin + shard * span;
    const int64_t row_end = std::min(full_end, row_begin + span);
    if (row_begin >= row_end) {
      continue;
    }
    if (!compute_core) {
      stage_wide_shared_query<kQueryRows>(
          shared_queries,
          p,
          row_begin,
          std::min<int64_t>(p.query_tile, row_end - row_begin));
    }
    const int64_t group_start = (owner % pool_tiles) * kPoolTile;
    const int32_t group_count =
        std::min<int64_t>(kPoolTile, p.groups - group_start);
    if (compute_core) {
      const int64_t commit_begin =
          request_integer_at(p.commit_bounds,
                             request_bounds,
                             2 * request,
                             request * p.commit_bounds.stride[0],
                             request_metadata_ready);
      const int64_t complete_end = request_integer_at(
          p.commit_bounds,
          request_bounds,
          2 * request + 1,
          request * p.commit_bounds.stride[0] + p.commit_bounds.stride[1],
          request_metadata_ready);
      const int32_t valid_groups = static_cast<int32_t>(std::min<int64_t>(
          group_count, std::max<int64_t>(0, complete_end - group_start)));

      if constexpr (Historical) {
        prepare_historical_cache_groups<kPoolTile, kMaxDim, true>(
            reinterpret_cast<bfloat16_t*>(workspace),
            pooled_bf,
            raw_bf,
            rope_bf,
            raw,
            even,
            odd,
            squares,
            gamma,
            rotary_sign,
            product,
            p,
            request,
            group_start,
            valid_groups,
            commit_begin,
            complete_end,
            dpad,
            shard == 0);
      } else {
        __bang_write_value(even, elements, 0.0f);
        __bang_write_value(odd, elements, 0.0f);
        const bool rope_ready =
            prepare_cache_groups_joint<kPoolTile, kMaxDim, true>(
                reinterpret_cast<bfloat16_t*>(workspace),
                rope_bf,
                squares,
                even,
                odd,
                p,
                request,
                group_start,
                dpad,
                valid_groups);
        if (!rope_ready) {
          accumulate_cache_groups<kPoolTile, kMaxDim>(raw_bf,
                                                      rope_bf,
                                                      raw,
                                                      even,
                                                      odd,
                                                      p,
                                                      request,
                                                      group_start,
                                                      dpad,
                                                      valid_groups);
        }
        __bang_add(even, even, odd, elements);
        __bang_mul_scalar(even, even, 1.0f / p.pool_size, elements);
        // BF16 mean and BF16 normalized keys are real MR !78 boundaries.
        __bang_float2bfloat16_rn(pooled_bf, even, elements);
        __bang_bfloat162float(even, pooled_bf, elements);
        // Raw-token staging reused this storage. Invalid rows must be defined
        // before applying the whole-tile rotary transform.
        if (!rope_ready) {
          __bang_write_value(rope_bf,
                             kPoolTile * 2 * p.rotary_dim,
                             static_cast<bfloat16_t>(0));
          load_cache_groups(rope_bf,
                            p,
                            request,
                            group_start * p.pool_size,
                            p.dim,
                            2 * p.rotary_dim,
                            2 * p.rotary_dim,
                            valid_groups);
        }
        // Padded feature columns are zero; reduce complete rows without scalar
        // NRAM-to-GPR round trips. Keep the real feature count as the divisor.
        // Feature-major layout makes pools independent SIMD channels. Reducing
        // dpad windows with channel=1 serializes short rows in the pooling
        // unit.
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
        // Preserve the normalized BF16 boundary and nonrotary columns in place.
        apply_pool_rope_bf16<kPoolTile>(pooled_bf,
                                        raw_bf,
                                        rope_bf,
                                        raw,
                                        even,
                                        odd,
                                        squares,
                                        rotary_sign,
                                        dpad,
                                        p.rotary_dim);

        if (p.commit_summaries && shard == 0) {
          commit_cache_summaries(p,
                                 pooled_bf,
                                 request,
                                 group_start,
                                 group_count,
                                 commit_begin,
                                 complete_end,
                                 dpad);
        }
      }

      // Retain prepared K in WRAM across every Query/head contraction.
      __bang_load_matrix(filters,
                         pooled_bf,
                         NRAM2WRAM,
                         kPoolTile,
                         dpad,
                         dpad * sizeof(bfloat16_t));
      // The aliased preparation views must be dead before Query overwrites
      // them.
      __sync();
    }
    // RAW: first MPU tile is ready; IPU preparation and WRAM pack are complete.
    __sync_cluster();
    for (int64_t row_start = row_begin; row_start < row_end;
         row_start += p.query_tile) {
      const int32_t row_count =
          std::min<int64_t>(p.query_tile, row_end - row_start);
      const int64_t tile = (row_start - row_begin) / p.query_tile;
      auto* shared = shared_queries + (tile % 2) * kSharedHalf;
      const int64_t next_row = row_start + p.query_tile;
      if (!compute_core && next_row < row_end) {
        stage_wide_shared_query<kQueryRows>(
            shared_queries + (1 - tile % 2) * kSharedHalf,
            p,
            next_row,
            std::min<int64_t>(p.query_tile, row_end - next_row));
      }
      if (compute_core) {
        // Keep live visibility on chip for the entire output tile. Both widths
        // retain their exact integer representation before division and
        // masking.
        const int32_t visible_bytes =
            p.visible.int64 ? sizeof(int64_t) : sizeof(int32_t);
        const auto* visible_source =
            static_cast<const char*>(p.visible.data) +
            row_start * p.visible.stride[0] * visible_bytes;
        void* visible_tile = p.visible.int64 ? static_cast<void*>(visible64)
                                             : static_cast<void*>(visible32);
        const bool tiled_visibility =
            p.visible.stride[0] <= INT32_MAX / visible_bytes;
        if (tiled_visibility) {
          if (p.visible.stride[0] == 1) {
            __memcpy(visible_tile,
                     visible_source,
                     row_count * visible_bytes,
                     GDRAM2NRAM);
          } else {
            __memcpy(visible_tile,
                     visible_source,
                     visible_bytes,
                     GDRAM2NRAM,
                     visible_bytes,
                     p.visible.stride[0] * visible_bytes,
                     row_count - 1);
          }
        }
        // Scalar metadata is resolved before the matrix work. This avoids
        // repeatedly draining the Compute stream to inspect one mask row.
        int64_t min_visibility = INT64_MAX;
        int64_t max_visibility = INT64_MIN;
        if (tiled_visibility && !p.visible.int64 &&
            row_count >= kVectorVisibilityRows) {
          // Use disjoint regions for conversion and reduction outputs.
          __bang_int322float(metadata, visible32, row_count, 0);
          __bang_minpool(metadata + kQueryRows,
                         metadata,
                         1,
                         1,
                         row_count,
                         1,
                         row_count,
                         1,
                         1);
          __bang_maxpool(metadata + 2 * kQueryRows,
                         metadata,
                         1,
                         1,
                         row_count,
                         1,
                         row_count,
                         1,
                         1);
          const float minimum = metadata[kQueryRows];
          const float maximum = metadata[2 * kQueryRows];
          constexpr float exact_limit = static_cast<float>(
              int64_t{1} << std::numeric_limits<float>::digits);
          constexpr int64_t conversion_bound =
              int64_t{1} << (std::numeric_limits<int32_t>::digits -
                             std::numeric_limits<float>::digits);
          const bool exact = minimum > -exact_limit && maximum < exact_limit;
          const int64_t margin = exact ? 0 : conversion_bound;
          // Outward bounds only classify whole tiles. A rounded value can
          // never incorrectly remove a valid score or expose an invalid one.
          min_visibility = static_cast<int64_t>(minimum) - margin;
          max_visibility = static_cast<int64_t>(maximum) + margin;
        } else {
          for (int32_t row = 0; row < row_count; ++row) {
            const int64_t visibility =
                tiled_visibility
                    ? (p.visible.int64 ? visible64[row] : visible32[row])
                    : integer_at(p.visible,
                                 (row_start + row) * p.visible.stride[0]);
            min_visibility = std::min(min_visibility, visibility);
            max_visibility = std::max(max_visibility, visibility);
          }
        }
        // Every score is still written. Only contractions proven invisible to
        // all rows are skipped; pool preparation and cache commits remain.
        if (max_visibility < (group_start + 1) * p.pool_size) {
          __bang_write_value(results, row_count * kPoolTile, -INFINITY);
          __sync();
          store_scores(p,
                       results,
                       row_start,
                       row_count,
                       group_start,
                       group_count,
                       kPoolTile);
          __sync_cluster();
          continue;
        }
        const bool all_visible =
            min_visibility >= (group_start + group_count) * p.pool_size;
        const int32_t result_count = row_count * kPoolTile;
        __memcpy_async(
            queries, shared, row_count * dpad * sizeof(bfloat16_t), SRAM2NRAM);
        __sync();
        for (int32_t head = 0; head < p.heads; ++head) {
          const int32_t current = head & 1;
          auto* query = queries + current * kQueryBytes / sizeof(bfloat16_t);
          float* head_output = head == 0 ? results : dots;
          // A complete BF16 dot produces FP32 [Query,Pool]. Apply this head's
          // ReLU in the tensor epilogue, before the unchanged sequential head
          // sum. The default convolution rounding is RN, made explicit here.
          asm volatile(
              "conv.nram.rn.f32.bf16.bf16 [%[dst]], [%[src]], [%[filter]], "
              "%[dim], %[rows], 1, 1, 1, 1, 1, %[cols], .relu();\n\t"
              :
              : [dst] "r"(head_output),
                [src] "r"(query),
                [filter] "r"(filters),
                [dim] "r"(dpad),
                [rows] "r"(row_count),
                [cols] "r"(kPoolTile)
              : "memory");
          if (head > 0) {
            __bang_add(results, results, head_output, result_count);
          }
          // Same conv/ReLU -> head sum -> next-head prefetch order as047.
          // Only the Query delivery changes from strided G2N to contiguous S2N.
          if (head + 1 < p.heads) {
            auto* next_query =
                queries + (current ^ 1) * kQueryBytes / sizeof(bfloat16_t);
            __memcpy_async(next_query,
                           shared + (head + 1) * kQueryRows * dpad,
                           row_count * dpad * sizeof(bfloat16_t),
                           SRAM2NRAM);
            __sync();
          }
        }
        __bang_mul_scalar(results, results, score_scale, result_count);
        const bool affine_mask =
            !all_visible && tiled_visibility && !p.visible.int64 &&
            min_visibility >= 0 &&
            max_visibility <
                (int64_t{1} << std::numeric_limits<float>::digits) &&
            apply_affine_causal_mask<kQueryRows, kPoolTile>(results,
                                                            dots,
                                                            metadata,
                                                            row_count,
                                                            p.pool_size,
                                                            group_start,
                                                            min_visibility);
        if (!all_visible && !affine_mask) {
          for (int32_t row = 0; row < row_count; ++row) {
            float* result = results + row * kPoolTile;
            const int64_t visibility =
                tiled_visibility
                    ? (p.visible.int64 ? visible64[row] : visible32[row])
                    : integer_at(p.visible,
                                 (row_start + row) * p.visible.stride[0]);
            // Metadata division is repeated for every Query/pool tile. For an
            // exact power-of-two divisor use its host-derived shift. Preserve
            // truncating division for negative metadata and general pool sizes.
            const int64_t complete = p.pool_shift >= 0 && visibility >= 0
                                         ? visibility >> p.pool_shift
                                         : visibility / p.pool_size;
            // Causal visibility is a prefix of this contiguous pool tile.
            const int32_t valid_groups = static_cast<int32_t>(std::min<int64_t>(
                group_count, std::max<int64_t>(0, complete - group_start)));
            if (valid_groups < group_count) {
              __bang_write_value(
                  result + valid_groups, group_count - valid_groups, -INFINITY);
            }
          }
        }
        __sync();
        store_scores(p,
                     results,
                     row_start,
                     row_count,
                     group_start,
                     group_count,
                     kPoolTile);
      }
      // Current SRAM WAR and future SRAM RAW, also for invisible IPUs/MPU.
      __sync_cluster();
    }
  }
}
