/* Copyright 2026 The xLLM Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
==============================================================================*/
#pragma once
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "core/util/env_var.h"
namespace xllm::layer {
// MUSA supplies cumulative host lengths. Accept only one actual token per
// request; q>1 prefill and speculative verification are different contracts.
inline std::optional<std::vector<int64_t>> parse_deepseek_v41_decode_batch(
    const std::vector<int32_t>& query,
    const std::vector<int32_t>& context,
    int64_t requests,
    int64_t tokens) {
  if (requests < 2 || requests > 64 || tokens != requests ||
      query.size() != static_cast<size_t>(requests + 1) ||
      context.size() != static_cast<size_t>(requests + 1) ||
      query.front() != 0 || context.front() != 0) {
    return std::nullopt;
  }
  std::vector<int64_t> lengths;
  lengths.reserve(requests);
  for (int64_t row = 0; row < requests; ++row) {
    if (query[row] != row || query[row + 1] != row + 1) {
      return std::nullopt;
    }
    const int64_t length =
        static_cast<int64_t>(context[row + 1]) - context[row];
    if (length <= 0) {
      return std::nullopt;
    }
    lengths.emplace_back(length);
  }
  return lengths;
}

// Parse B>=2 uniform-q batches (q=1 decode, q=5 draft, q=6 verify).
inline std::optional<std::pair<int64_t, std::vector<int64_t>>>
parse_deepseek_v41_uniform_batch(const std::vector<int32_t>& query,
                                 const std::vector<int32_t>& context,
                                 int64_t requests,
                                 int64_t tokens) {
  if (requests < 2 || requests > 64 || tokens <= 0 ||
      tokens % requests != 0 ||
      query.size() != static_cast<size_t>(requests + 1) ||
      context.size() != static_cast<size_t>(requests + 1) ||
      query.front() != 0 || context.front() != 0) {
    return std::nullopt;
  }
  const int64_t per_req_q = tokens / requests;
  if (per_req_q < 1 || per_req_q > 16) {
    return std::nullopt;
  }
  std::vector<int64_t> lengths;
  lengths.reserve(requests);
  for (int64_t row = 0; row < requests; ++row) {
    if (query[row] != row * per_req_q ||
        query[row + 1] != (row + 1) * per_req_q) {
      return std::nullopt;
    }
    const int64_t length =
        static_cast<int64_t>(context[row + 1]) - context[row];
    if (length < per_req_q) {
      return std::nullopt;
    }
    lengths.emplace_back(length);
  }
  return std::make_pair(per_req_q, std::move(lengths));
}

// Resolve DP1 DecodeGraph / DraftGraph bucket target batch size.
// - When b32_row128_guard == false: preserves original B<=16 behavior unchanged.
// - When b32_row128_guard == true: unlocks requests in [2, 32], enforces
//   requests <= target_b <= 32, aligns B in [17, 32] onto {20, 24, 28, 32}
//   (or a bounded hybrid precapture bucket <= 32), and enforces
//   target_b * per_req_q <= 128 (refusing padding without mutating oversized
//   batches).
inline int64_t resolve_deepseek_v41_dp1_bucket_target_b(
    int64_t requests,
    int64_t per_req_q,
    bool pad_decode_pow2,
    bool w7a_hybrid_bucket_pad,
    const std::vector<int64_t>& precap_buckets,
    bool b32_row128_guard,
    int64_t unguarded_max_pad_rows,
    bool allow_pow2_b32_when_unguarded) {
  if (requests < 2 || per_req_q <= 0) {
    return requests;
  }
  const int64_t max_requests =
      (b32_row128_guard || (pad_decode_pow2 && allow_pow2_b32_when_unguarded))
          ? 32
          : 16;
  if (requests > max_requests) {
    return requests;
  }
  auto find_smallest_ge = [&](int64_t min_v, int64_t max_v) -> int64_t {
    int64_t best = 0;
    for (int64_t v : precap_buckets) {
      if (v >= min_v && (max_v <= 0 || v <= max_v)) {
        if (best == 0 || v < best) {
          best = v;
        }
      }
    }
    return best;
  };
  int64_t target_b = requests;
  if (pad_decode_pow2) {
    target_b = 1;
    while (target_b < requests) {
      target_b <<= 1;
    }
  } else if (requests <= 16) {
    if (w7a_hybrid_bucket_pad) {
      const int64_t found = find_smallest_ge(requests, b32_row128_guard ? 16 : 0);
      target_b = (found > 0)
                     ? found
                     : (requests <= 4 ? requests
                                      : (requests <= 8 ? 8
                                                       : (requests <= 12 ? 12 : 16)));
    } else {
      target_b = requests <= 2
                     ? 2
                     : (requests <= 4 ? 4
                                      : (requests <= 8 ? 8
                                                       : (requests <= 12 ? 12 : 16)));
    }
  } else if (b32_row128_guard && requests <= 32) {
    const int64_t snap =
        requests <= 20 ? 20 : (requests <= 24 ? 24 : (requests <= 28 ? 28 : 32));
    if (w7a_hybrid_bucket_pad) {
      const int64_t found = find_smallest_ge(requests, 32);
      target_b = (found > 0) ? found : snap;
    } else {
      target_b = snap;
    }
  }
  if (b32_row128_guard && target_b > 32) {
    return requests;
  }
  const int64_t max_pad_rows = b32_row128_guard ? 128 : unguarded_max_pad_rows;
  if (target_b > requests && target_b * per_req_q <= max_pad_rows) {
    return target_b;
  }
  return requests;
}

// Single process-wide cached accessor for XLLM_DSV41_B32_ROW128_GUARD.
inline bool deepseek_v41_b32_row128_guard_enabled() {
  static const bool enabled =
      util::get_bool_env("XLLM_DSV41_B32_ROW128_GUARD", false);
  return enabled;
}

// Unified DP1 row limit for graph execution and draft chunking.
inline int64_t deepseek_v41_dp1_row_limit(bool b32_row128_guard) {
  return b32_row128_guard ? int64_t{128} : int64_t{384};
}

// Pure predicate for W9 target precapture spec entries (b:k -> qv=k+1).
// Validates k in [1, 12] before adding 1 (avoiding signed overflow), allows
// b in [17, 32] when b32_row128_guard is enabled (even when qv == per_req_q,
// since the primary bucket loop skips b > 16), and respects W9Z_41216_ONLY_Q6.
inline bool should_precapture_deepseek_v41_w9_target_spec(
    int64_t b,
    int64_t k,
    int64_t per_req_q,
    int64_t cap,
    bool batched_decode,
    bool b32_row128_guard,
    bool w9z_41216_only_q6) {
  const int64_t max_spec_b = b32_row128_guard ? 32 : 16;
  if (b < 1 || b > max_spec_b || k < 1 || k > 12) {
    return false;
  }
  const int64_t qv = k + 1;
  if (b * qv > 128) {
    return false;
  }
  if (b > 16 && w9z_41216_only_q6 && cap > 32768) {
    return false;
  }
  if (b > 1 && !batched_decode) {
    return false;
  }
  if (b <= 16 && qv == per_req_q) {
    return false;
  }
  return true;
}

// Pure predicate for W9 draft precapture spec entries against a deduplicated
// column bucket carrying whether any originating capacity was <= 32768.
inline bool should_precapture_deepseek_v41_w9_draft_spec(
    int64_t b,
    int64_t k,
    bool has_cap_le_32768,
    bool b32_row128_guard,
    bool w9z_41216_only_q6) {
  const int64_t max_spec_b = b32_row128_guard ? 32 : 16;
  if (b < 1 || b > max_spec_b || k < 1 || k > 12 || b * k > 128) {
    return false;
  }
  if (b > 16 && w9z_41216_only_q6 && !has_cap_le_32768) {
    return false;
  }
  return true;
}
}  // namespace xllm::layer
