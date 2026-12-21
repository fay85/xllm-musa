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

// Candidate short-history kernel implementation.
// Included inside namespace xllm::kernel::mlu::bangc::(anonymous).

struct ShortHistoricalGeometry {
  static constexpr int32_t kDim = 128;
  static constexpr int32_t kQueryColumns = 64;
  static constexpr int32_t kQueryRows = 16;
  static constexpr int32_t kFreshPools = 32;
  static constexpr int32_t kTensorColumns = 64;
  static constexpr int32_t kStackReserve = 32 * 1024;
  static constexpr int32_t kAuxiliaryReserve = 4 * 1024;
  static constexpr int32_t kCompilationNramBudget = 512 * 1024;
  static constexpr int32_t kFreshBytesPerElement =
      4 * sizeof(bfloat16_t) + 4 * sizeof(float);
  static constexpr int32_t kFreshBytes =
      kFreshPools * kDim * kFreshBytesPerElement;
  static constexpr int32_t kWorkspaceBudget =
      kCompilationNramBudget - kStackReserve - kAuxiliaryReserve;
  static constexpr int32_t kPoolsByPreparation =
      (kWorkspaceBudget - kFreshBytes) / (kDim * sizeof(bfloat16_t));
  static constexpr int32_t kPoolsByScoring =
      (kWorkspaceBudget - 2 * kQueryColumns * kDim * sizeof(bfloat16_t)) /
      ((kQueryColumns + kQueryRows) * sizeof(float));
  static constexpr int32_t kMaximumPools =
      (kPoolsByPreparation < kPoolsByScoring ? kPoolsByPreparation
                                             : kPoolsByScoring) /
      kTensorColumns * kTensorColumns;
};

template <int32_t Pools>
struct ShortHistoricalStorage {
  static constexpr int32_t kKeyBytes =
      Pools * ShortHistoricalGeometry::kDim * sizeof(bfloat16_t);
  static constexpr int32_t kFreshBytes = ShortHistoricalGeometry::kFreshBytes;
  static constexpr int32_t kQueryBytes =
      ShortHistoricalGeometry::kQueryColumns * ShortHistoricalGeometry::kDim *
      sizeof(bfloat16_t);
  static constexpr int32_t kDotBytes =
      Pools * ShortHistoricalGeometry::kQueryColumns * sizeof(float);
  static constexpr int32_t kResultBytes =
      Pools * ShortHistoricalGeometry::kQueryRows * sizeof(float);
  static constexpr int32_t kScoringBytes =
      2 * kQueryBytes + kDotBytes + kResultBytes;
  static constexpr int32_t kPreparationBytes = kKeyBytes + kFreshBytes;
  static constexpr int32_t kWorkspaceBytes =
      kPreparationBytes > kScoringBytes ? kPreparationBytes : kScoringBytes;
};

// Cold general fresh-pool preparation fallback (kept out of hot I-cache).
template <int32_t FreshPools, int32_t MaxDim>
__attribute__((noinline)) __mlu_func__ void prepare_fresh_general_fallback(
    bfloat16_t* pooled_bf,
    bfloat16_t* preparation,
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
    int32_t old_count,
    int32_t fresh_count,
    int64_t commit_begin,
    int64_t complete_end,
    int32_t dpad) {
  for (int32_t first = 0; first < fresh_count; first += FreshPools) {
    const int32_t count = std::min(FreshPools, fresh_count - first);
    const int64_t fresh_start = group_start + old_count + first;
    prepare_new_cache_groups<FreshPools, MaxDim, false>(preparation,
                                                        preparation,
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
                                                        count,
                                                        commit_begin,
                                                        complete_end,
                                                        dpad,
                                                        true);
    __memcpy(pooled_bf + (old_count + first) * dpad,
             preparation,
             count * dpad * sizeof(bfloat16_t),
             NRAM2NRAM);
    __sync();
  }
}

// Fast exact-row fresh-pool preparation for small fresh_count (1..4) in
// standard Qwen3.8-Flash-Next geometry (dim=128, pool_size=4, rotary_dim=64,
// contiguous feature dim, page_size % 4 == 0).
// Eliminates 32-row padding, two 32x128 transposes, and RoPE scratch copies.
// Returns true if handled; commits asynchronously on IO1 (caller must ensure
// IO1 finishes before overwriting pooled_bf).
__mlu_func__ bool prepare_fresh_small_fast(bfloat16_t* pooled_bf,
                                           uint8_t* scratch,
                                           float* gamma,
                                           bool& gamma_ready,
                                           const PoolScoreParams& p,
                                           int64_t request,
                                           int64_t fresh_start,
                                           int32_t old_count,
                                           int32_t fresh_count,
                                           int64_t commit_begin,
                                           int64_t complete_end) {
  if (fresh_count <= 0 || fresh_count > 4 || p.dim != 128 || p.pool_size != 4 ||
      p.rotary_dim != 64 || p.cache.stride[3] != 1 || (p.page_size & 3) != 0 ||
      p.cache.stride[2] >
          INT32_MAX / static_cast<int32_t>(sizeof(bfloat16_t))) {
    return false;
  }
  // Scratch layout (all 128-byte aligned, total < 4 KB inside preparation
  // tail):
  //   tok0_bf  : 256 bf16 (512 B)  [raw_k0 (128), cos (64), sin (64)]
  //   raw_bf   : 512 bf16 (1024 B) [raw_k0..raw_k3]
  //   tmp_f32  : 128 float (512 B)
  //   sq_f32   : 128 float (512 B)
  //   work0    : 64 float (256 B)
  //   work1    : 64 float (256 B)
  auto* tok0_bf = reinterpret_cast<bfloat16_t*>(scratch);
  auto* raw_bf = reinterpret_cast<bfloat16_t*>(scratch + 512);
  auto* tmp_f32 = reinterpret_cast<float*>(scratch + 1536);
  auto* sq_f32 = reinterpret_cast<float*>(scratch + 2048);
  auto* work0 = reinterpret_cast<float*>(scratch + 2560);
  auto* work1 = reinterpret_cast<float*>(scratch + 2816);

  if (!gamma_ready) {
    __memcpy_io1_async(gamma, p.norm_weight, 128 * sizeof(float), GDRAM2NRAM);
  }
  for (int32_t g = 0; g < fresh_count; ++g) {
    if (g > 0) {
      asm volatile("sync.psimd.cio0;\n\t" ::: "memory");
    }
    const int64_t grp = fresh_start + g;
    const int64_t logical0 = grp << 2;
    const int64_t base = cache_offset(p, request, logical0);
    const auto* src_ptr = static_cast<const bfloat16_t*>(p.cache.data) + base;
    __memcpy_io0_async(tok0_bf, src_ptr, 256 * sizeof(bfloat16_t), GDRAM2NRAM);
    __memcpy_io0_async(
        raw_bf + 128,
        src_ptr + p.cache.stride[2],
        128 * sizeof(bfloat16_t),
        GDRAM2NRAM,
        128 * sizeof(bfloat16_t),
        static_cast<uint32_t>(p.cache.stride[2] * sizeof(bfloat16_t)),
        2);
    if (!gamma_ready) {
      asm volatile("sync.pio1.csimd;\n\t" ::: "memory");
      __bang_add_scalar(gamma, gamma, 1.0f, 128);
      gamma_ready = true;
    }
    asm volatile("sync.pio0.csimd.cmv;\n\t" ::: "memory");
    // Copy raw_k0 into raw_bf[0..127] (256B).
    __memcpy_async(raw_bf, tok0_bf, 128 * sizeof(bfloat16_t), NRAM2NRAM);
    asm volatile("sync.pmv.csimd;\n\t" ::: "memory");
    // Exact FP32 sum of 4 BF16 raw K tokens -> mean -> BF16 -> FP32.
    asm volatile(
        "pool.sum.nram.precvt.f32.bf16 [%[dst]], [%[src]], 128, 1, 4, "
        "1, 4, 4, 1;\n\t"
        :
        : [dst] "r"(tmp_f32), [src] "r"(raw_bf)
        : "memory");
    __bang_mul_scalar(tmp_f32, tmp_f32, 0.25f, 128);
    bfloat16_t* dst_row = pooled_bf + (old_count + g) * 128;
    __bang_float2bfloat16_rn(dst_row, tmp_f32, 128);
    __bang_bfloat162float(tmp_f32, dst_row, 128);
    // Zero-transpose RMSNorm on 128 floats:
    __bang_mul(sq_f32, tmp_f32, tmp_f32, 128);
    const float sum_sq = __bang_sum(sq_f32, 128);
    const float inv_rms = 1.0f / sqrtf(sum_sq * (1.0f / 128.0f) + p.eps);
    __bang_mul_scalar(tmp_f32, tmp_f32, inv_rms, 128);
    __bang_mul(tmp_f32, tmp_f32, gamma, 128);
    __bang_float2bfloat16_rn(dst_row, tmp_f32, 128);
    // Partial RoPE on dst_row[0..63] without copies or sign buffers:
    // y[0..31]  = dst[0..31]*cos[0..31]  - dst[32..63]*sin[0..31]
    // y[32..63] = dst[32..63]*cos[32..63] + dst[0..31]*sin[32..63]
    const bfloat16_t* cos_bf = tok0_bf + 128;
    const bfloat16_t* sin_bf = tok0_bf + 192;
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[c]], 64;\n\t"
                 :
                 : [dst] "r"(work0), [x] "r"(dst_row), [c] "r"(cos_bf)
                 : "memory");
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[s]], 32;\n\t"
                 :
                 : [dst] "r"(work1), [x] "r"(dst_row + 32), [s] "r"(sin_bf)
                 : "memory");
    asm volatile("mult.nram.f32.bf16 [%[dst]], [%[x]], [%[s]], 32;\n\t"
                 :
                 : [dst] "r"(work1 + 32), [x] "r"(dst_row), [s] "r"(sin_bf + 32)
                 : "memory");
    __bang_sub(work0, work0, work1, 32);
    __bang_add(work0 + 32, work0 + 32, work1 + 32, 32);
    __bang_float2bfloat16_rn(dst_row, work0, 64);

    if (p.commit_summaries && grp >= commit_begin && grp < complete_end) {
      asm volatile("sync.psimd.cio1;\n\t" ::: "memory");
      auto* commit_dst = static_cast<bfloat16_t*>(p.cache.data) + base +
                         3 * p.cache.stride[2] + 128;
      __memcpy_io1_async(
          commit_dst, dst_row, 128 * sizeof(bfloat16_t), NRAM2GDRAM);
    }
  }
  return true;
}

template <int32_t PoolTile, bool RotateWaves = false>
__mlu_global__ void pool_score_device_short_history(PoolScoreParams p,
                                                    int64_t tasks) {
  constexpr int32_t kPoolTile = PoolTile;
  constexpr int32_t kMaxDim = ShortHistoricalGeometry::kDim;
  constexpr int32_t kQueryColumns = ShortHistoricalGeometry::kQueryColumns;
  constexpr int32_t kQueryRows = ShortHistoricalGeometry::kQueryRows;
  constexpr int32_t kFreshPools = ShortHistoricalGeometry::kFreshPools;
  using Storage = ShortHistoricalStorage<PoolTile>;
  static_assert(Storage::kWorkspaceBytes +
                        ShortHistoricalGeometry::kAuxiliaryReserve +
                        ShortHistoricalGeometry::kStackReserve <=
                    ShortHistoricalGeometry::kCompilationNramBudget,
                "Short historical kernel exceeds its compiled resource budget");
  static_assert(
      3 * PoolTile * sizeof(uint64_t) <= Storage::kFreshBytes,
      "Historical descriptor regions must fit the dead preparation tail");
  constexpr int32_t kFreshRawBytes = kFreshPools * kMaxDim * sizeof(bfloat16_t);
  constexpr int32_t kFreshElements = kFreshPools * kMaxDim;
  __nram__ uint8_t workspace[Storage::kWorkspaceBytes]
      __attribute__((aligned(128)));
  auto* pooled_bf = reinterpret_cast<bfloat16_t*>(workspace);
  auto* preparation =
      reinterpret_cast<bfloat16_t*>(workspace + Storage::kKeyBytes);
  auto* raw_bf = reinterpret_cast<bfloat16_t*>(
      reinterpret_cast<uint8_t*>(preparation) + kFreshRawBytes);
  auto* rope_bf = raw_bf + kFreshElements;
  auto* raw = reinterpret_cast<float*>(rope_bf + 2 * kFreshElements);
  auto* even = raw + kFreshElements;
  auto* odd = even + kFreshElements;
  auto* squares = odd + kFreshElements;
  auto* queries = reinterpret_cast<bfloat16_t*>(workspace);
  auto* packed_queries =
      reinterpret_cast<bfloat16_t*>(workspace + Storage::kQueryBytes);
  auto* dots = reinterpret_cast<float*>(workspace + 2 * Storage::kQueryBytes);
  auto* results = reinterpret_cast<float*>(
      workspace + 2 * Storage::kQueryBytes + Storage::kDotBytes);
  __wram__ bfloat16_t filters[kPoolTile * kMaxDim];
  __nram__ int32_t visible32[kQueryRows];
  __nram__ int64_t visible64[kQueryRows];
  __nram__ uint8_t request_offsets[(RequestMetadataGeometry::kCapacity + 1) *
                                   sizeof(int64_t)]
      __attribute__((aligned(RequestMetadataGeometry::kAlignmentBytes)));
  __nram__ uint8_t
      request_bounds[2 * RequestMetadataGeometry::kCapacity * sizeof(int64_t)]
      __attribute__((aligned(RequestMetadataGeometry::kAlignmentBytes)));
  __nram__ float gamma[kMaxDim];
  __nram__ float auxiliary[kMaxDim];
  __nram__ float product[kMaxDim];

  const int32_t dpad = (static_cast<uint32_t>(p.dim) + 31u) / 32u * 32u;
  const int64_t pool_tiles = (p.groups + kPoolTile - 1) / kPoolTile;
  const float score_scale = 1.0f / sqrtf(static_cast<float>(p.dim));
  bool gamma_ready = false;
  const bool request_metadata_ready =
      cache_request_metadata(p, request_offsets, request_bounds);

  int64_t wave = 0;
  for (int64_t task = taskId; task < tasks; task += taskDim, ++wave) {
    const int64_t request = task / pool_tiles;
    int64_t pool_index = task % pool_tiles;
    if constexpr (RotateWaves) {
      pool_index = (pool_index + wave) & (pool_tiles - 1);
    }
    const int64_t group_start = pool_index * kPoolTile;
    const int64_t row_begin = request_integer_at(p.offsets,
                                                 request_offsets,
                                                 request,
                                                 request * p.offsets.stride[0],
                                                 request_metadata_ready);
    const int64_t row_end =
        request_integer_at(p.offsets,
                           request_offsets,
                           request + 1,
                           (request + 1) * p.offsets.stride[0],
                           request_metadata_ready);
    if (row_begin >= row_end) {
      continue;
    }
    const int32_t group_count =
        std::min<int64_t>(kPoolTile, p.groups - group_start);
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

    const int32_t old_count = static_cast<int32_t>(std::min<int64_t>(
        valid_groups, std::max<int64_t>(0, commit_begin - group_start)));
    const int32_t fresh_count = valid_groups - old_count;
    // Zero only padding tail [valid_groups, kPoolTile) or full buffer if
    // dim<dpad.
    if (p.dim < dpad) {
      __bang_write_value(
          pooled_bf, kPoolTile * dpad, static_cast<bfloat16_t>(0));
    } else if (valid_groups < kPoolTile) {
      __bang_write_value(pooled_bf + valid_groups * dpad,
                         (kPoolTile - valid_groups) * dpad,
                         static_cast<bfloat16_t>(0));
    }
    bool pending_commit_io1 = false;
    if (fresh_count > 0) {
      if (prepare_fresh_small_fast(pooled_bf,
                                   reinterpret_cast<uint8_t*>(preparation),
                                   gamma,
                                   gamma_ready,
                                   p,
                                   request,
                                   group_start + old_count,
                                   old_count,
                                   fresh_count,
                                   commit_begin,
                                   complete_end)) {
        pending_commit_io1 = p.commit_summaries;
      } else {
        if (!gamma_ready) {
          __bang_write_value(gamma, kMaxDim, 1.0f);
          __memcpy(gamma, p.norm_weight, p.dim * sizeof(float), GDRAM2NRAM);
          __bang_add_scalar(gamma, gamma, 1.0f, p.dim);
          gamma_ready = true;
        }
        prepare_fresh_general_fallback<kFreshPools, kMaxDim>(pooled_bf,
                                                             preparation,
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
                                                             group_start,
                                                             old_count,
                                                             fresh_count,
                                                             commit_begin,
                                                             complete_end,
                                                             dpad);
      }
    }
    load_historical_cache_groups<kPoolTile, kMaxDim>(
        pooled_bf,
        reinterpret_cast<float*>(preparation),
        p,
        request,
        group_start,
        dpad,
        old_count);
    if (old_count == 0) {
      // Ensure SIMD writes (fresh_small or zero-pad) complete before Move.
      asm volatile("sync.psimd.cmv;\n\t" ::: "memory");
    }

    __bang_load_matrix(filters,
                       pooled_bf,
                       NRAM2WRAM,
                       kPoolTile,
                       dpad,
                       dpad * sizeof(bfloat16_t));
    if (pending_commit_io1) {
      // Wait for async IO1 cache commit to finish reading pooled_bf before
      // scoring reuses workspace.
      asm volatile("sync.pio1.csimd.cio0;\n\t" ::: "memory");
    }
    __sync();
    for (int64_t row_start = row_begin; row_start < row_end;
         row_start += p.query_tile) {
      const int32_t row_count =
          std::min<int64_t>(p.query_tile, row_end - row_start);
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
      int64_t min_visibility = INT64_MAX;
      int64_t max_visibility = INT64_MIN;
      if (tiled_visibility && !p.visible.int64 &&
          row_count >= kVectorVisibilityRows) {
        __bang_int322float(auxiliary, visible32, row_count, 0);
        __bang_minpool(auxiliary + kQueryRows,
                       auxiliary,
                       1,
                       1,
                       row_count,
                       1,
                       row_count,
                       1,
                       1);
        __bang_maxpool(auxiliary + 2 * kQueryRows,
                       auxiliary,
                       1,
                       1,
                       row_count,
                       1,
                       row_count,
                       1,
                       1);
        const float minimum = auxiliary[kQueryRows];
        const float maximum = auxiliary[2 * kQueryRows];
        constexpr float exact_limit = static_cast<float>(
            int64_t{1} << std::numeric_limits<float>::digits);
        constexpr int64_t conversion_bound =
            int64_t{1} << (std::numeric_limits<int32_t>::digits -
                           std::numeric_limits<float>::digits);
        const bool exact = minimum > -exact_limit && maximum < exact_limit;
        const int64_t margin = exact ? 0 : conversion_bound;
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
      if (max_visibility < (group_start + 1) * p.pool_size) {
        __bang_write_value(results, row_count * kPoolTile, -INFINITY);
        store_scores(p,
                     results,
                     row_start,
                     row_count,
                     group_start,
                     group_count,
                     kPoolTile);
        continue;
      }
      const bool all_visible =
          min_visibility >= (group_start + group_count) * p.pool_size;
      if (p.dim == dpad && p.query.stride[2] == 1 &&
          p.query.stride[1] == p.dim && p.query.stride[0] == p.heads * p.dim) {
        const auto* source = static_cast<const bfloat16_t*>(p.query.data) +
                             row_start * p.query.stride[0];
        __memcpy(queries,
                 source,
                 row_count * p.heads * dpad * sizeof(bfloat16_t),
                 GDRAM2NRAM);
      } else {
        __bang_write_value(
            queries, row_count * p.heads * dpad, static_cast<bfloat16_t>(0));
        for (int32_t row = 0; row < row_count; ++row) {
          for (int32_t head = 0; head < p.heads; ++head) {
            load_bf16(queries + (row * p.heads + head) * dpad,
                      p.query,
                      (row_start + row) * p.query.stride[0] +
                          head * p.query.stride[1],
                      p.query.stride[2],
                      p.dim);
          }
        }
      }
      const bool head_major = row_count > 1;
      const int32_t query_span = row_count;
      auto* packed_query = packed_queries;
      const bfloat16_t* filter_source = queries;
      if (head_major) {
        __memcpy(packed_query,
                 queries,
                 dpad * sizeof(bfloat16_t),
                 NRAM2NRAM,
                 dpad * sizeof(bfloat16_t),
                 query_span - 1,
                 query_span * dpad * sizeof(bfloat16_t),
                 p.heads - 1,
                 p.heads * dpad * sizeof(bfloat16_t),
                 query_span - 1,
                 dpad * sizeof(bfloat16_t),
                 p.heads - 1);
        filter_source = packed_query;
      }
      __bang_conv(dots,
                  filter_source,
                  filters,
                  dpad,
                  row_count * p.heads,
                  1,
                  1,
                  1,
                  1,
                  1,
                  kPoolTile);
      __bang_maximum_scalar(dots, dots, 0.0f, row_count * p.heads * kPoolTile);
      const float* head_values = dots;
      const int32_t head_stride = (head_major ? query_span : 1) * kPoolTile;
      const int32_t result_count = row_count * kPoolTile;
      __memcpy(results, head_values, result_count * sizeof(float), NRAM2NRAM);
      for (int32_t head = 1; head < p.heads; ++head) {
        __bang_add(
            results, results, head_values + head * head_stride, result_count);
      }
      __bang_mul_scalar(results, results, score_scale, result_count);
      if (!all_visible) {
        for (int32_t row = 0; row < row_count; ++row) {
          float* result = results + row * kPoolTile;
          const int64_t visibility =
              tiled_visibility
                  ? (p.visible.int64 ? visible64[row] : visible32[row])
                  : integer_at(p.visible,
                               (row_start + row) * p.visible.stride[0]);
          const int64_t complete = p.pool_shift >= 0 && visibility >= 0
                                       ? visibility >> p.pool_shift
                                       : visibility / p.pool_size;
          const int32_t valid_groups = static_cast<int32_t>(std::min<int64_t>(
              group_count, std::max<int64_t>(0, complete - group_start)));
          if (valid_groups < group_count) {
            __bang_write_value(
                result + valid_groups, group_count - valid_groups, -INFINITY);
          }
        }
      }
      store_scores(p,
                   results,
                   row_start,
                   row_count,
                   group_start,
                   group_count,
                   kPoolTile);
    }
  }
}
