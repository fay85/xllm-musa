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
#include "kernels/mlu/bangc/src/qwen_qsa_score/index.h"

// The caller proved a complete tile visible to every row, and issued its
// independent page-table IO1. Current offset readers have finished, current
// BF16 raw data was converted, and current tensor operands are query/WRAM.
template <int32_t PoolTile, int32_t Features>
__mlu_func__ void prefetch_score_keys(bfloat16_t* raw,
                                      View cache,
                                      View table,
                                      int32_t first,
                                      int32_t ratio,
                                      uint32_t page_mask,
                                      int32_t pools_per_page,
                                      int32_t metadata_count,
                                      int32_t* group_ids,
                                      uint32_t* logical,
                                      uint32_t* cache_offsets,
                                      uint32_t* token_offsets,
                                      uint32_t* pages,
                                      uint32_t* sign,
                                      int64_t* pages64,
                                      uint32_t* page_words) {
  constexpr int32_t kFeatures = Features;
  __bang_incseq(group_ids, PoolTile);
  __bang_add_scalar(
      group_ids, group_ids, static_cast<int32_t>(first), PoolTile);
  logical_summary_slots(logical,
                        reinterpret_cast<const uint32_t*>(group_ids),
                        PoolTile,
                        static_cast<uint32_t>(ratio));
  __sync_io0_io1_move_compute<false,
                              true,
                              false,
                              false,
                              false,
                              false,
                              false,
                              true>();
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
    __bang_bor_scalar(sign, pages, static_cast<uint32_t>(0), metadata_count);
  }
  summary_valid_pages(pages, sign, metadata_count);
  const uint32_t* expanded_pages = pages;
  if (pools_per_page > 1) {
    // [repeat,page] -> [page,repeat]. Bitwise broadcast stays on Compute,
    // so address generation need not wait for unrelated query-filter Move.
    __bang_write_value(page_words, PoolTile, static_cast<uint32_t>(0));
    __bang_cycle_bor(page_words, page_words, pages, PoolTile, metadata_count);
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
      static_cast<uint32_t>(kFeatures * sizeof(bfloat16_t)));
  summary_cache_bytes(
      cache_offsets,
      expanded_pages,
      token_offsets,
      PoolTile,
      static_cast<uint32_t>(cache.stride[0] * sizeof(bfloat16_t)));

  // RAW: the new offsets; WAR: current BF16-to-FP32 conversion has read raw.
  // Capture this Compute prefix before the current tensor contraction posts.
  __sync_io0_io1_move_compute<false,
                              false,
                              false,
                              true,
                              true,
                              false,
                              false,
                              false>();
  __gather_async(raw,
                 cache.data,
                 cache_offsets,
                 Features * sizeof(bfloat16_t),
                 GDRAM2NRAM,
                 Features * sizeof(bfloat16_t),
                 PoolTile);
}
