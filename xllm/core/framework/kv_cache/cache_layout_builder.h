/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "framework/kv_cache/kv_cache.h"
#include "framework/kv_cache/kv_cache_utils.h"
#include "framework/model/model_args.h"
#include "platform/platform.h"
#include "util/utils.h"

namespace xllm {

// Records each cache pool's physical token-axis span from the tensors that
// carry a token axis, so later describe and manifest steps validate a tensor
// against its own pool geometry instead of the uniform scheduler block size.
void record_group_block_capacities(const std::vector<KVCache>& kv_caches,
                                   CacheTensorLayoutContext* tensor_layout);

// Returns the physical token-axis span a pool's resources cover: the pool's
// recorded span when present, block_token_capacity otherwise.
int64_t effective_block_token_capacity(const CacheTensorLayoutContext& context,
                                       int32_t group_id);

// Adds an explicit logical descriptor to a cache tensor produced by KVCache.
// Returns false with an actionable error when the tensor cannot be represented
// without guessing an unsupported layout.
bool describe_cache_tensor(const CacheTensorLayoutContext& context,
                           KVCacheTensor* cache_tensor,
                           std::string* error);

// Three int32 M-RoPE coordinates are stored losslessly in six 16-bit lanes.
inline constexpr int64_t kQwen4IndexPositionColumns = 6;

// The Qwen4 experimental cache shares regular KV pages. Use the model's QSA
// key dimension; the generic DSA fields describe a different indexer.
inline bool use_qwen4_paged_indexer(const ModelArgs& args) {
#if defined(USE_MUSA)
  static const bool enabled = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_PAGED");
    return env == nullptr || std::string_view(env) != "0";
  }();
  return enabled && is_qwen4_moe_model_type(args.model_type()) &&
         args.model_type() != "qwen4_moe_mtp" &&
         args.indexer_n_heads() > 0;
#else
  return false;
#endif
}

// Capture sparse decode by KV length so replay can read variable lengths
// within the bucket without scanning the model's entire context capacity.
inline int64_t qwen4_paged_indexer_graph_tokens(int64_t tokens) {
  constexpr int64_t kBucketSize = 8192;
  return kBucketSize *
         ((std::max(tokens, int64_t{1}) + kBucketSize - 1) / kBucketSize);
}

// Coarse bucket for decode and spec-verify graphs so startup warmup covers
// 1..64K context lengths in a single bucket per batch size without runtime
// lazy graph-capture stalls (qwen4_qsa_paged_index_score early-exits past
// max_q_pos).
inline int64_t qwen4_paged_indexer_decode_graph_tokens(int64_t tokens) {
  static const int64_t kDecodeBucketSize = [] {
    const char* env = std::getenv("XLLM_QWEN4_QSA_DECODE_GRAPH_BUCKET");
    if (env != nullptr && env[0] != '\0') {
      const int64_t parsed = std::strtoll(env, nullptr, 10);
      if (parsed >= 8192 && (parsed % 8192) == 0) {
        return parsed;
      }
    }
    return int64_t{65536};
  }();
  return kDecodeBucketSize *
         ((std::max(tokens, int64_t{1}) + kDecodeBucketSize - 1) /
          kDecodeBucketSize);
}

// Physical index pages owned by one logical cache block. The NPU keeps the
// whole DSA indexer cache on every rank, so a logical block B maps to index
// pages [B * split, (B + 1) * split) (see platform.h). Every other backend
// allocates a single index page per block. This is the allocation predicate of
// KVCacheShape::init_index_cache_shape() and the transfer geometry of
// describe_cache_tensor(), so both consume this one definition. Defined inline
// here on purpose: kv_cache_estimation.cpp lives in :kv_cache_estimation, which
// :kv_cache already depends on, so a .cpp definition in this library would make
// the dependency a cycle. Both callees below are header-only.
inline int64_t indexer_pages_per_block() {
  if (!Platform::requires_dsa_indexer_cache_replication()) {
    return 1;
  }
  return std::max<int32_t>(util::kv_split_size_effective(), 1);
}

// Physical tensor rows one logical cache block spans for `role`, the row-count
// companion of the logical descriptor describe_cache_tensor() writes for the
// same role: SSM packs its checkpoint stride into one block, the NPU indexer
// cache covers every kv_split page, and a replicated pool (a standalone
// drafter) covers the whole logical block. Every other role stores one row per
// logical block.
int64_t physical_rows_per_resource(KVCacheTensorRole role,
                                   int64_t replicated_block_pages,
                                   int64_t ssm_checkpoint_stride);

}  // namespace xllm
