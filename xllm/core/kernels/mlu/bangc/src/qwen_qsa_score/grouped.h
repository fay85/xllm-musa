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
#include <limits>

#include "kernels/mlu/bangc/src/qwen_qsa_score/index.h"
#include "kernels/mlu/bangc/src/qwen_qsa_score/mask.h"
#include "kernels/mlu/bangc/src/qwen_qsa_score/prefetch.h"
#include "kernels/mlu/bangc/src/qwen_qsa_score/reduce.h"

// BF16 finite values are exactly representable in TF32. NaN input encoding
// differs on device, so use a NaN-propagating reduction and preserve FP32 for
// that case. No full-size intermediate is needed for the check.
__mlu_func__ bool score_tf32_inputs_supported(const bfloat16_t* source,
                                              int32_t count) {
  constexpr int32_t kResultBytes = 128;
  __nram__ bfloat16_t result[kResultBytes / sizeof(bfloat16_t)];
  __bang_nan_argmax(result, source, count);
  __sync_compute();
  constexpr int32_t kFractionBits = 7;
  constexpr int32_t kExponentBits = 8;
  constexpr uint16_t kInfinity = ((1u << kExponentBits) - 1) << kFractionBits;
  constexpr uint16_t kMagnitudeMask = std::numeric_limits<uint16_t>::max() >> 1;
  return (reinterpret_cast<const uint16_t*>(result)[0] & kMagnitudeMask) <=
         kInfinity;
}

__mlu_func__ void score_contract(float* output,
                                 const float* input,
                                 const float* filter,
                                 int32_t features,
                                 int32_t rows,
                                 int32_t columns,
                                 bool safe) {
  if (safe) {
    __bang_conv_tf32(
        output, input, filter, features, rows, 1, 1, 1, 1, 1, columns);
  } else {
    __bang_conv(output, input, filter, features, rows, 1, 1, 1, 1, 1, columns);
  }
}

// Native BF16 operands retain FP32 accumulation. Final storage is independent.
__mlu_func__ void score_contract(float* output,
                                 const bfloat16_t* input,
                                 const bfloat16_t* filter,
                                 int32_t features,
                                 int32_t rows,
                                 int32_t columns,
                                 bool /*safe*/) {
  __bang_conv(output, input, filter, features, rows, 1, 1, 1, 1, 1, columns);
}
__mlu_func__ void prepare_score_operand(float* output,
                                        const bfloat16_t* input,
                                        int32_t count) {
  __bang_bfloat162float(output, input, count);
}
__mlu_func__ void prepare_score_operand(bfloat16_t* output,
                                        const bfloat16_t* input,
                                        int32_t count) {
  __memcpy(output, input, count * sizeof(bfloat16_t), NRAM2NRAM);
  // The next gather can overwrite raw input only after this Move reader.
  __sync_move();
}

// One summary tile is shared by consecutive query rows in the same request.
// The first resource class pads features to128; other feature/layout classes
// retain score_device. All index values remain live device inputs for graphs.
// Query packing is independent of summary addresses and cache gathers.
template <int32_t kColumns,
          int32_t kFeatures,
          bool PrefetchIo1 = false,
          bool CheckTf32 = false,
          typename Operand = float>
__mlu_func__ bool load_score_query_tile(bfloat16_t* query_raw,
                                        Operand* query_operand,
                                        View query,
                                        int64_t flat_row,
                                        int32_t count_r,
                                        int32_t heads,
                                        int32_t dim) {
  const int32_t channels = count_r * heads;
  // Only live query channels are consumed. Feature padding remains explicit;
  // no conversion reads uninitialized, unused channel rows.
  if (dim < kFeatures) {
    __bang_write_value(
        query_raw, channels * kFeatures, static_cast<bfloat16_t>(0));
    if constexpr (PrefetchIo1) {
      __sync_io0_io1_move_compute<false,
                                  false,
                                  false,
                                  true,
                                  false,
                                  true,
                                  false,
                                  false>();
    }
  }
  if (dim == kFeatures && query.stride[1] == dim &&
      query.stride[0] == heads * dim) {
    const auto* source =
        static_cast<const bfloat16_t*>(query.data) + flat_row * query.stride[0];
    if constexpr (PrefetchIo1) {
      __memcpy_io1_async(query_raw,
                         source,
                         channels * kFeatures * sizeof(bfloat16_t),
                         GDRAM2NRAM);
    } else {
      __memcpy(query_raw,
               source,
               channels * kFeatures * sizeof(bfloat16_t),
               GDRAM2NRAM);
    }
  } else {
    for (int32_t r = 0; r < count_r; ++r) {
      const auto* source = static_cast<const bfloat16_t*>(query.data) +
                           (flat_row + r) * query.stride[0];
      if constexpr (PrefetchIo1) {
        __memcpy_io1_async(query_raw + r * heads * kFeatures,
                           source,
                           dim * sizeof(bfloat16_t),
                           GDRAM2NRAM,
                           kFeatures * sizeof(bfloat16_t),
                           query.stride[1] * sizeof(bfloat16_t),
                           heads - 1);
      } else {
        __memcpy(query_raw + r * heads * kFeatures,
                 source,
                 dim * sizeof(bfloat16_t),
                 GDRAM2NRAM,
                 kFeatures * sizeof(bfloat16_t),
                 query.stride[1] * sizeof(bfloat16_t),
                 heads - 1);
      }
    }
  }
  if constexpr (!PrefetchIo1) {
    const bool safe = CheckTf32 && score_tf32_inputs_supported(
                                       query_raw, channels * kFeatures);
    prepare_score_operand(query_operand, query_raw, channels * kFeatures);
    return safe;
  }
  return false;
}

// K conversion and every previous tensor reader precede this writer.
// Successor metadata IO1 is independent of both filter inputs and readers.
// Gate only the cross-stream dependencies instead of draining unrelated IO.
template <int32_t Rows, int32_t Features, typename Operand>
__mlu_func__ void pack_score_filter_async(Operand* filter,
                                          const Operand* keys) {
  __sync_io0_io1_move_compute<false,
                              false,
                              false,
                              true,
                              false,
                              false,
                              true,
                              false>();
  __bang_reshape_filter_async(filter, keys, Rows, 1, 1, Features, NRAM2WRAM);
  __sync_io0_io1_move_compute<false,
                              false,
                              true,
                              false,
                              false,
                              false,
                              false,
                              true>();
}

template <int32_t PoolTile,
          int32_t ColumnTile,
          bool Mirrored = false,
          bool EnableTf32 = false,
          bool NativeBf16 = false,
          typename ScoreOutput = float>
__mlu_global__ void score_grouped(View query,
                                  View cache,
                                  View table,
                                  View complete,
                                  ScoreOutput* output,
                                  int64_t batch,
                                  int32_t rows,
                                  int32_t heads,
                                  int32_t dim,
                                  int32_t page_shift,
                                  int32_t ratio,
                                  int32_t groups,
                                  int32_t row_tile,
                                  float scale,
                                  int32_t visibility_divisor) {
  // Union1 includes an MPU, which has no private NRAM/WRAM or tensor pipe.
  if (__is_mpu()) {
    return;
  }
  using Operand = std::conditional_t<NativeBf16, bfloat16_t, float>;
  constexpr int32_t kFeatures = 128;
  constexpr int32_t kColumns = ColumnTile;
  constexpr int32_t kKeyRows = (PoolTile + 63) / 64 * 64;
  // Compact wide-query classes pack one head at a time. Host dispatches
  // four-head inputs; tail tiles contain at most32 queries.
  constexpr bool kCompactQuery = ColumnTile > 256;
  constexpr int32_t kQueryChannels =
      kCompactQuery ? ColumnTile / 4 : ColumnTile;
  constexpr int32_t kRows = kCompactQuery ? ColumnTile / 4 : 64;
  constexpr bool kReuseQueryRaw = kColumns >= 256;
  constexpr int32_t kValueScratch =
      kKeyRows * kFeatures >
              (kCompactQuery ? 2 * PoolTile * kRows : PoolTile * kColumns)
          ? kKeyRows * kFeatures
          : (kCompactQuery ? 2 * PoolTile * kRows : PoolTile * kColumns);
  constexpr int32_t kKeyScratch = kValueScratch > kQueryChannels * kFeatures
                                      ? kValueScratch
                                      : kQueryChannels * kFeatures;
  __nram__ uint16_t query_storage[kQueryChannels * kFeatures];
  auto* query_raw = reinterpret_cast<bfloat16_t*>(query_storage);
  // The prepared query operand no longer needs its raw input storage.
  // The256-column class has room for the128-row raw summary tile there.
  __nram__ uint16_t keys_storage[kReuseQueryRaw ? 1 : kKeyRows * kFeatures];
  auto* keys_raw =
      kReuseQueryRaw ? query_raw : reinterpret_cast<bfloat16_t*>(keys_storage);
  __nram__ float keys[kKeyScratch];
  auto* keys_operand = reinterpret_cast<Operand*>(keys);
  __nram__ Operand query_operand[kQueryChannels * kFeatures];
  __wram__ Operand
      filter[(kKeyRows > kColumns ? kKeyRows : kColumns) * kFeatures];
  __nram__ float head_values[PoolTile * kColumns];
  __nram__ float group_float[PoolTile];
  __nram__ float mask_float[PoolTile > kRows ? PoolTile : kRows];
  __nram__ int32_t group_ids[PoolTile];
  __nram__ uint32_t logical[PoolTile];
  __nram__ uint32_t page_offsets[PoolTile];
  __nram__ uint32_t cache_offsets[PoolTile];
  __nram__ uint32_t token_offsets[PoolTile];
  __nram__ uint32_t pages[PoolTile];
  __nram__ uint32_t sign[PoolTile];
  __nram__ int64_t pages64[PoolTile];
  __nram__ uint32_t page_words[PoolTile * 2];
  __nram__ uint32_t packed_mask[PoolTile / 32];
  __nram__ int64_t completed64[kRows];
  __nram__ int32_t completed32[kRows];
  const int32_t row_tiles = (rows + row_tile - 1) / row_tile;
  const int32_t pool_tiles = (groups + PoolTile - 1) / PoolTile;
  const uint32_t page_mask = (static_cast<uint32_t>(1) << page_shift) - 1;
  const int64_t row_jobs = batch * row_tiles;
  // Give each row owner a bounded number of pool shards. One core keeps its
  // query/completion tile live while consuming all summaries in that shard.
  // Mirrored waves pair light and heavy causal query owners on each core.
  // Pool shards remain disjoint, and every output element has one writer.
  const int32_t pool_workers = std::min<int64_t>(
      pool_tiles, std::max<int64_t>(Mirrored ? 2 : 1, taskDim / row_jobs));
  const int64_t tasks = row_jobs * pool_workers;
  for (int64_t ordinal = taskId; ordinal < tasks; ordinal += taskDim) {
    const int64_t wave = ordinal / taskDim;
    const int64_t task =
        Mirrored && (wave % 2 == 1)
            ? std::min<int64_t>(tasks, (wave + 1) * taskDim) - 1 - taskId
            : ordinal;
    const int64_t owner = task / pool_workers;
    const int32_t pool_worker = task % pool_workers;
    const int32_t pool_end = pool_tiles;
    const int64_t request = owner / row_tiles;
    const int32_t owner_row = (owner % row_tiles) * row_tile;
    const int32_t owner_rows = std::min(row_tile, rows - owner_row);
    for (int32_t subrow = 0; subrow < owner_rows;) {
      const int32_t row_begin = owner_row + subrow;
      const int32_t count_r = kCompactQuery && owner_rows < row_tile
                                  ? std::min(32, owner_rows - subrow)
                                  : owner_rows;
      subrow += count_r;
      const int32_t channels = count_r * heads;
      const bool summaries_left =
          PoolTile < ColumnTile && channels == ColumnTile && count_r > 1;
      // A full64-row head maps exactly to one complete output-channel group.
      // Independent head contractions avoid transposing their full4-D output.
      const bool head_major_dot = summaries_left && count_r % 64 == 0;

      const int64_t flat_row = request * rows + row_begin;
      const auto* complete_source = static_cast<const char*>(complete.data);
      const int32_t complete_bytes =
          complete.int64 ? sizeof(int64_t) : sizeof(int32_t);
      void* completed_destination = complete.int64
                                        ? static_cast<void*>(completed64)
                                        : static_cast<void*>(completed32);
      complete_source += flat_row * complete.stride[0] * complete_bytes;
      if (complete.stride[0] == 1) {
        // Dense row metadata is a single contiguous payload. The general view
        // path keeps its element stride; neither path changes any live value.
        __memcpy(completed_destination,
                 complete_source,
                 count_r * complete_bytes,
                 GDRAM2NRAM);
      } else {
        __memcpy(completed_destination,
                 complete_source,
                 complete_bytes,
                 GDRAM2NRAM,
                 complete_bytes,
                 complete.stride[0] * complete_bytes,
                 count_r - 1);
      }
      int32_t max_complete = 0;
      int32_t min_complete = groups;
      for (int32_t r = 0; r < count_r; ++r) {
        const int64_t metadata =
            complete.int64 ? completed64[r] : completed32[r];
        const int64_t completed = metadata / visibility_divisor;
        const int32_t clamped =
            std::max<int64_t>(0, std::min<int64_t>(groups, completed));
        completed32[r] = clamped;
        max_complete = std::max(max_complete, clamped);
        min_complete = std::min(min_complete, clamped);
      }
      bool query_loaded = false;
      bool query_tf32_safe = EnableTf32;
      bool query_converted = false;
      bool page_table_prefetched = false;
      bool keys_prefetched = false;
      for (int32_t pool_tile = pool_worker; pool_tile < pool_end;
           pool_tile += pool_workers) {
        const int32_t first = pool_tile * PoolTile;
        const int32_t count_k = std::min(PoolTile, groups - first);
        if (max_complete <= first) {
          __bang_write_value(head_values, count_r * PoolTile, -INFINITY);
          store_scores(output + flat_row * groups + first,
                       head_values,
                       count_r,
                       count_k,
                       groups,
                       PoolTile);
          continue;
        }

        if (!query_loaded && !summaries_left) {
          if constexpr (kReuseQueryRaw) {
            query_tf32_safe =
                load_score_query_tile<kColumns, kFeatures, false, EnableTf32>(
                    query_raw,
                    query_operand,
                    query,
                    flat_row,
                    count_r,
                    heads,
                    dim);
            // Query raw storage becomes K raw only after its Compute reader.
            __sync_compute();
            query_converted = true;
          } else {
            load_score_query_tile<kColumns, kFeatures, true>(
                query_raw, query_operand, query, flat_row, count_r, heads, dim);
          }
        }

        // Produce the query-side WRAM filter before summary metadata and
        // gathers. Their independent IO/Compute can overlap this Move stream.
        if constexpr (PoolTile < ColumnTile && ColumnTile % 64 == 0) {
          if (!query_loaded && summaries_left) {
            if constexpr (kCompactQuery) {
              for (int32_t h = 0; h < heads; ++h) {
                if (dim < kFeatures) {
                  __bang_write_value(query_raw,
                                     count_r * kFeatures,
                                     static_cast<bfloat16_t>(0));
                  __sync_compute();
                }
                const auto* source =
                    static_cast<const bfloat16_t*>(query.data) +
                    flat_row * query.stride[0] + h * query.stride[1];
                __memcpy_io1_async(query_raw,
                                   source,
                                   dim * sizeof(bfloat16_t),
                                   GDRAM2NRAM,
                                   kFeatures * sizeof(bfloat16_t),
                                   query.stride[0] * sizeof(bfloat16_t),
                                   count_r - 1);
                __sync_io0_io1_move_compute<false,
                                            true,
                                            false,
                                            false,
                                            false,
                                            false,
                                            false,
                                            true>();
                if constexpr (EnableTf32) {
                  query_tf32_safe = score_tf32_inputs_supported(
                                        query_raw, count_r * kFeatures) &&
                                    query_tf32_safe;
                }
                prepare_score_operand(
                    query_operand, query_raw, count_r * kFeatures);
                __sync_compute();
                __bang_reshape_filter_async(
                    filter + h * count_r * kFeatures / 16,
                    query_operand,
                    count_r,
                    1,
                    1,
                    kFeatures,
                    NRAM2WRAM);
                // WAR: the next head reuses query_operand and query_raw.
                __sync_move();
              }
            } else {
              query_tf32_safe =
                  load_score_query_tile<kColumns, kFeatures, false, EnableTf32>(
                      query_raw,
                      query_operand,
                      query,
                      flat_row,
                      count_r,
                      heads,
                      dim);
              // Complete the query conversion and previous filter readers
              // before issuing Move. Metadata IO/Compute below use disjoint
              // storage.
              __sync_compute();
              // Pack [head,row,feature] once per owner. The query-filter output
              // then supports a wide transpose instead of
              // [pool*row,small_head].
              for (int32_t h = 0; h < heads; ++h) {
                __memcpy_async(keys_operand + h * count_r * kFeatures,
                               query_operand + h * kFeatures,
                               kFeatures * sizeof(Operand),
                               NRAM2NRAM,
                               kFeatures * sizeof(Operand),
                               heads * kFeatures * sizeof(Operand),
                               count_r - 1);
              }
              if (head_major_dot) {
                // WRAM addresses advance per LT; one logical64-channel block
                // occupies count_r*kFeatures/16 floats in each of the16 LTs.
                const int32_t head_filter_stride = count_r * kFeatures / 16;
                for (int32_t h = 0; h < heads; ++h) {
                  __bang_reshape_filter_async(
                      filter + h * head_filter_stride,
                      keys_operand + h * count_r * kFeatures,
                      count_r,
                      1,
                      1,
                      kFeatures,
                      NRAM2WRAM);
                }
              } else {
                __bang_reshape_filter_async(
                    filter, keys_operand, kColumns, 1, 1, kFeatures, NRAM2WRAM);
              }
              // WAR: this Move reads keys before the first K conversion reuses
              // it.
              __sync_move();
            }
          }
        }

        query_loaded = true;

        const int32_t pools_per_page =
            static_cast<int32_t>((page_mask + 1) / ratio);
        // Adjacent summary slots often share one page-table entry. Load each
        // distinct entry once when it forms a sufficiently wide contiguous
        // tile. Other page/ratio layouts retain the arbitrary per-slot gather.
        // Use a full64-byte bulk-copy payload before paying for on-chip
        // expansion. The number of IDs depends on their actual storage dtype.
        constexpr int32_t kMinimumPageCopyBytes = 64;
        const bool bulk_pages =
            (page_mask + 1) % ratio == 0 && pools_per_page > 0 &&
            pools_per_page <= 16 && PoolTile % pools_per_page == 0 &&
            (PoolTile / pools_per_page) *
                    (table.int64 ? sizeof(int64_t) : sizeof(int32_t)) >=
                kMinimumPageCopyBytes;
        const int32_t metadata_count =
            bulk_pages ? PoolTile / pools_per_page : PoolTile;
        const int32_t valid_pages =
            bulk_pages ? (count_k + pools_per_page - 1) / pools_per_page
                       : count_k;
        const int64_t table_row = request * table.stride[0];
        const int32_t key_rows = summaries_left ? PoolTile : kKeyRows;
        const bool fully_overwritten =
            key_rows == PoolTile && dim == kFeatures && count_k == PoolTile &&
            max_complete >= first + PoolTile;
        const bool keys_loaded = keys_prefetched;
        keys_prefetched = false;
        if (!keys_loaded) {
          __bang_incseq(group_ids, PoolTile);
          __bang_add_scalar(
              group_ids, group_ids, static_cast<int32_t>(first), PoolTile);
          __bang_int322float(group_float, group_ids, PoolTile, 0);
          __bang_lt_bitindex(reinterpret_cast<float*>(packed_mask),
                             group_float,
                             static_cast<float>(max_complete),
                             PoolTile);
          logical_summary_slots(logical,
                                reinterpret_cast<const uint32_t*>(group_ids),
                                PoolTile,
                                static_cast<uint32_t>(ratio));
          if (bulk_pages) {
            if (!page_table_prefetched) {
              void* target = table.int64 ? static_cast<void*>(pages64)
                                         : static_cast<void*>(pages);
              const int32_t bytes =
                  table.int64 ? sizeof(int64_t) : sizeof(int32_t);
              __bang_write_value(reinterpret_cast<int32_t*>(target),
                                 metadata_count * bytes / sizeof(int32_t),
                                 static_cast<int32_t>(0));
              const char* source =
                  static_cast<const char*>(table.data) +
                  (table_row + static_cast<int64_t>(first / pools_per_page) *
                                   table.stride[1]) *
                      bytes;
              if (table.stride[1] == 1) {
                __memcpy(target, source, valid_pages * bytes, GDRAM2NRAM);
              } else {
                __memcpy(target,
                         source,
                         bytes,
                         GDRAM2NRAM,
                         bytes,
                         table.stride[1] * bytes,
                         valid_pages - 1);
              }
            }
          } else {
            summary_page_offsets(
                page_offsets,
                logical,
                PoolTile,
                page_shift,
                static_cast<uint32_t>(table.stride[1] * (table.int64 ? 8 : 4)));
            if (table.int64) {
              __bang_write_value(reinterpret_cast<int32_t*>(pages64),
                                 PoolTile * 2,
                                 static_cast<int32_t>(0));
              __gather(pages64,
                       static_cast<const int64_t*>(table.data) + table_row,
                       page_offsets,
                       packed_mask,
                       sizeof(int64_t),
                       GDRAM2NRAM,
                       sizeof(int64_t),
                       PoolTile);
            } else {
              __bang_write_value(reinterpret_cast<int32_t*>(pages),
                                 PoolTile,
                                 static_cast<int32_t>(0));
              __gather(pages,
                       static_cast<const int32_t*>(table.data) + table_row,
                       page_offsets,
                       packed_mask,
                       sizeof(int32_t),
                       GDRAM2NRAM,
                       sizeof(int32_t),
                       PoolTile);
            }
          }
          // Complete only metadata IO. Query-filter Move is independent and may
          // remain in flight. Every following metadata producer/consumer uses
          // the ordered Compute stream, preserving all integer bits without
          // Move waits.
          __sync_io();
          page_table_prefetched = false;
          if (table.int64) {
            __bang_transpose(reinterpret_cast<float*>(page_words),
                             reinterpret_cast<float*>(pages64),
                             metadata_count,
                             2);
            __bang_bor_scalar(
                pages, page_words, static_cast<uint32_t>(0), metadata_count);
            __bang_bor_scalar(sign,
                              page_words + metadata_count,
                              static_cast<uint32_t>(0),
                              metadata_count);
          } else {
            __bang_bor_scalar(
                sign, pages, static_cast<uint32_t>(0), metadata_count);
          }
          summary_valid_pages(pages, sign, metadata_count);
          const uint32_t* expanded_pages = pages;
          if (bulk_pages && pools_per_page > 1) {
            // [repeat,page] -> [page,repeat]. Bitwise broadcast stays on
            // Compute, so address generation need not wait for unrelated
            // query-filter Move.
            __bang_write_value(page_words, PoolTile, static_cast<uint32_t>(0));
            __bang_cycle_bor(
                page_words, page_words, pages, PoolTile, metadata_count);
            __bang_transpose(reinterpret_cast<float*>(cache_offsets),
                             reinterpret_cast<float*>(page_words),
                             pools_per_page,
                             metadata_count);
            expanded_pages = cache_offsets;
          }
          summary_token_bytes(
              token_offsets,
              logical,
              PoolTile,
              page_mask,
              static_cast<uint32_t>(cache.stride[2] * sizeof(bfloat16_t)),
              static_cast<uint32_t>(dim * sizeof(bfloat16_t)));
          summary_cache_bytes(
              cache_offsets,
              expanded_pages,
              token_offsets,
              PoolTile,
              static_cast<uint32_t>(cache.stride[0] * sizeof(bfloat16_t)));
          // Summaries-left consumes only logical pool rows. Its WRAM filter is
          // the separately packed query tile, so keys need no Cout storage pad.
          // Keep the full allocation for later reduction/mask scratch reuse.
          if (fully_overwritten) {
            // Every physical row and feature lane is overwritten by this
            // gather. Per-query completion masks are applied after the
            // unchanged head tree.
            __gather(keys_raw,
                     cache.data,
                     cache_offsets,
                     dim * sizeof(bfloat16_t),
                     GDRAM2NRAM,
                     kFeatures * sizeof(bfloat16_t),
                     PoolTile);
          } else {
            __bang_write_value(
                keys_raw, key_rows * kFeatures, static_cast<bfloat16_t>(0));
            __gather(keys_raw,
                     cache.data,
                     cache_offsets,
                     packed_mask,
                     dim * sizeof(bfloat16_t),
                     GDRAM2NRAM,
                     kFeatures * sizeof(bfloat16_t),
                     PoolTile);
          }
        } else {
          // The prior IO0 gather precedes the prior blocking output store;
          // retain an explicit IO0->Compute witness for this raw consumer.
          __sync_io0_io1_move_compute<true,
                                      false,
                                      false,
                                      false,
                                      false,
                                      false,
                                      false,
                                      true>();
        }
        // Capture the query's existing IO1 producer before posting the next
        // metadata IO1. Its later conversion must not wait for that future IO.
        if (!summaries_left && !query_converted) {
          __sync_io0_io1_move_compute<false,
                                      true,
                                      false,
                                      false,
                                      false,
                                      false,
                                      false,
                                      true>();
        }
        const int32_t next_pool_tile = pool_tile + pool_workers;
        const int64_t next_first =
            static_cast<int64_t>(next_pool_tile) * PoolTile;
        if (bulk_pages && table.stride[1] == 1 && next_pool_tile < pool_end &&
            next_first + PoolTile <= groups && max_complete > next_first) {
          // Current page arrays have no remaining consumers: cache_offsets,
          // group_float and the gathered keys are disjoint. A full successor
          // overwrites every page entry, so no speculative zero-fill is needed.
          // Protect the previous Compute readers/writers before IO1 reuses
          // them.
          __sync_io0_io1_move_compute<false,
                                      false,
                                      false,
                                      true,
                                      false,
                                      true,
                                      false,
                                      false>();
          const int32_t bytes = table.int64 ? sizeof(int64_t) : sizeof(int32_t);
          void* target = table.int64 ? static_cast<void*>(pages64)
                                     : static_cast<void*>(pages);
          const auto* source =
              static_cast<const char*>(table.data) +
              (table_row + next_first / pools_per_page) * bytes;
          __memcpy_io1_async(
              target, source, metadata_count * bytes, GDRAM2NRAM);
          page_table_prefetched = true;
          asm volatile("" ::: "memory");
        }
        const bool keys_tf32_safe =
            EnableTf32 &&
            score_tf32_inputs_supported(keys_raw, key_rows * kFeatures);
        prepare_score_operand(keys_operand, keys_raw, key_rows * kFeatures);

        if (!summaries_left && !query_converted) {
          // Query readiness was captured before successor metadata IO above.
          query_tf32_safe = EnableTf32 && score_tf32_inputs_supported(
                                              query_raw, channels * kFeatures);
          prepare_score_operand(query_operand, query_raw, channels * kFeatures);
          query_converted = true;
        }
        if (!summaries_left) {
          pack_score_filter_async<kKeyRows, kFeatures>(filter, keys_operand);
        }
        // K raw is dead after operand preparation in either orientation. The
        // successor gather consumes separate address scratch and writes only
        // raw storage; prefetch_score_keys captures Compute->IO0 before raw
        // reuse. Current tensor inputs are widened K/query and the independent
        // WRAM filter.
        if (page_table_prefetched && dim == kFeatures &&
            min_complete >= next_first + PoolTile) {
          // Reuse offset/page scratch only after current K gather completed.
          // Every row sees this complete successor, so neither the current
          // nor successor score mask consumes the overwritten group metadata.
          prefetch_score_keys<PoolTile, kFeatures>(
              keys_raw,
              cache,
              table,
              static_cast<int32_t>(next_first),
              ratio,
              page_mask,
              pools_per_page,
              metadata_count,
              group_ids,
              logical,
              cache_offsets,
              token_offsets,
              pages,
              sign,
              pages64,
              page_words);
          keys_prefetched = true;
          page_table_prefetched = false;
        }
        const bool contraction_safe = query_tf32_safe && keys_tf32_safe;
        // Choose matrix orientation by packed resource geometry. For a fully
        // populated query column tile wider than the pool tile, query columns
        // become output channels, avoiding a narrow output-channel contraction.
        if constexpr (PoolTile < ColumnTile && ColumnTile % 64 == 0) {
          if (summaries_left) {
            // Query-filter Move must finish before the first matrix read.
            __sync_move();
            if (head_major_dot) {
              const int32_t head_filter_stride = count_r * kFeatures / 16;
              for (int32_t h = 0; h < heads; ++h) {
                score_contract(head_values + h * PoolTile * count_r,
                               keys_operand,
                               filter + h * head_filter_stride,
                               kFeatures,
                               PoolTile,
                               count_r,
                               contraction_safe);
              }
            } else {
              score_contract(head_values,
                             keys_operand,
                             filter,
                             kFeatures,
                             PoolTile,
                             kColumns,
                             contraction_safe);
            }
          } else {
            score_contract(head_values,
                           query_operand,
                           filter,
                           kFeatures,
                           channels,
                           PoolTile,
                           contraction_safe);
          }
        } else {
          score_contract(head_values,
                         query_operand,
                         filter,
                         kFeatures,
                         channels,
                         PoolTile,
                         contraction_safe);
        }
        __bang_maximum_scalar(
            head_values, head_values, 0.0f, PoolTile * channels);
        const int32_t row_values = count_r * PoolTile;
        float* reduced = count_r == 1 || head_major_dot ? head_values : keys;
        if (summaries_left && !head_major_dot) {
          // [pool,head,row] -> [head,row,pool]. Each head remains contiguous
          // for the same reduction tree, and the reduced output is row-major.
          __bang_transpose(reduced, head_values, PoolTile, heads * count_r);
        } else if (count_r > 1 && !head_major_dot) {
          __bang_transpose(reduced, head_values, count_r, heads * PoolTile);
        }
        if (heads >= 2 && heads <= 4) {
          reduce_small_head_tree(reduced, heads, row_values, scale);
        } else {
          for (int32_t active = heads; active > 1; active = (active + 1) / 2) {
            const int32_t upper = (active + 1) / 2;
            for (int32_t h = 0; h < active - upper; ++h) {
              __bang_add(reduced + h * row_values,
                         reduced + h * row_values,
                         reduced + (h + upper) * row_values,
                         row_values);
            }
          }
          __bang_mul_scalar(reduced, reduced, scale, row_values);
        }
        if (min_complete < first + count_k) {
          // Only the reduced first head remains live. A second disjoint region
          // of the former key tile supplies the [pool,row] validity matrix.
          float* mask = keys + row_values;
          const float* group_grid = group_float;
          if (count_r > 1) {
            float* grid_scratch = head_major_dot ? keys : head_values;
            __bang_write_value(grid_scratch, row_values, 0.0f);
            __bang_cycle_add(
                grid_scratch, grid_scratch, group_float, row_values, PoolTile);
            __bang_transpose(mask, grid_scratch, count_r, PoolTile);
            group_grid = mask;
          }
          __bang_int322float(mask_float, completed32, count_r, 0);
          summary_invalid_mask(reinterpret_cast<int32_t*>(mask),
                               group_grid,
                               mask_float,
                               row_values,
                               count_r);
          if (summaries_left && !head_major_dot) {
            // Existing mask construction is [pool,row]; transpose flag bits
            // only.
            __bang_transpose(head_values, mask, PoolTile, count_r);
            select_score_with_invalid_mask(
                reduced,
                reinterpret_cast<const int32_t*>(head_values),
                row_values);
          } else {
            select_score_with_invalid_mask(
                reduced, reinterpret_cast<const int32_t*>(mask), row_values);
          }
        }
        if (head_major_dot) {
          // Reduce[head,pool,row] first, then transpose only[pool,row].
          __bang_transpose(keys, reduced, PoolTile, count_r);
        } else if (count_r > 1 && !summaries_left) {
          __bang_transpose(head_values, reduced, PoolTile, count_r);
        }
        float* ready_output =
            head_major_dot ? keys : (summaries_left ? reduced : head_values);
        store_scores(output + flat_row * groups + first,
                     ready_output,
                     count_r,
                     count_k,
                     groups,
                     PoolTile);
      }
    }
  }
}

template <int32_t PoolTile,
          int32_t ColumnTile,
          bool Mirrored = false,
          bool EnableTf32 = false,
          bool NativeBf16 = false,
          typename ScoreOutput = float>
void launch_score_grouped(cnrtQueue_t queue,
                          View query,
                          View cache,
                          View table,
                          View complete,
                          ScoreOutput* output,
                          int64_t batch,
                          int32_t rows,
                          int32_t heads,
                          int32_t dim,
                          int32_t page_shift,
                          int32_t ratio,
                          int32_t groups,
                          int32_t row_tile,
                          float scale,
                          int32_t visibility_divisor) {
  cnrtDim3_t launch = {4, 8, 1};
  score_grouped<PoolTile,
                ColumnTile,
                Mirrored,
                EnableTf32,
                NativeBf16,
                ScoreOutput>
      <<<launch, cnrtFuncTypeUnion1, queue>>>(query,
                                              cache,
                                              table,
                                              complete,
                                              output,
                                              batch,
                                              rows,
                                              heads,
                                              dim,
                                              page_shift,
                                              ratio,
                                              groups,
                                              row_tile,
                                              scale,
                                              visibility_divisor);
}
