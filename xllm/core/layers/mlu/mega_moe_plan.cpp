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

#include "core/layers/mlu/mega_moe_plan.h"

#include <algorithm>
#include <numeric>
#include <span>
#include <utility>

namespace xllm::layer {
namespace {

constexpr int64_t kMaxDirectRows = 4096;
constexpr int64_t kMaxRowsPerExpert = 128;
constexpr int64_t kMinPipelineRows = 8192;
constexpr int64_t kMaxFusedRows = 256;
constexpr int64_t kMaxFusedRowsPerRank = 64;
constexpr int64_t kWideW4Intermediate = 640;
constexpr int64_t kMaxWideW4Rows = 32;

MegaMoeChunk make_chunk(const MegaMoeConfig& config,
                        std::vector<int32_t> rows,
                        int64_t offset) {
  const int64_t total = std::accumulate(rows.begin(), rows.end(), int64_t{0});
  const int64_t padded = *std::max_element(rows.begin(), rows.end());
  return {std::move(rows), padded, offset, !prefer_mega_moe(config, total)};
}

}  // namespace

bool prefer_mega_moe(const MegaMoeConfig& config, int64_t rows) {
  return rows <= kMaxDirectRows ||
         rows * config.topk <= config.total_experts * kMaxRowsPerExpert;
}

bool prefer_mega_moe_expanded(const MegaMoeConfig& config, int64_t rows) {
  // Standalone expanded FFN (e.g. DeepEP All2All post-dispatch) replaces
  // group_gemm1 + activation/quant + group_gemm2. Route to MegaMoE only where
  // its on-chip 32-IPU decode / macro SRAM path strictly beats TMO.
  const int64_t ep = std::max<int64_t>(1, config.ep_size);
  const int64_t total_hits = rows * config.topk;
  if (config.weight_bits == 4) {
    // W4A8: compact shapes (D <= 2048, I <= 512) run unlocked 32-IPU decode up
    // to avg_m_e <= 32 (hits <= 2048); wider shapes stay in proven avg_m_e
    // <= 16.
    const bool compact =
        (config.hidden_size <= 2048 && config.intermediate_size <= 512);
    const int64_t max_avg = compact ? 32 : 16;
    const int64_t max_local_hits = compact ? 2048 : 512;
    return total_hits <= config.total_experts * max_avg &&
           total_hits <= ep * max_local_hits;
  }
  if (config.weight_bits == 8) {
    // W8A8: unlocked 32-IPU decode with W13 nt=128 beats TMO up to avg_m_e <=
    // 64 (hits <= 4096) for compact shapes (D <= 2048, I <= 512), else avg_m_e
    // <= 32.
    const bool compact =
        (config.hidden_size <= 2048 && config.intermediate_size <= 512);
    const int64_t max_avg = compact ? 64 : 32;
    const int64_t max_local_hits = compact ? 4096 : 2048;
    return total_hits <= config.total_experts * max_avg &&
           total_hits <= ep * max_local_hits;
  }
  if (config.hidden_size >= 2560) {
    // Wide BF16 (e.g. D=2560, I=640): on-chip SwiGLU + Macro SRAM beats TMO
    // across Decode and Prefill up to avg_m_e <= 80.
    return total_hits <= config.total_experts * 80;
  }
  // Standard BF16 (D < 2560): wins in low-batch Decode where launch and HBM
  // intermediate savings outweigh TMO GEMM (per-rank hits <= 64 -> strict
  // 0-reg).
  return total_hits <= ep * 64;
}

MegaMoePlan make_mega_moe_plan(const MegaMoeConfig& config,
                               const std::vector<int32_t>& rows,
                               int64_t rank,
                               bool has_shared_weights) {
  MegaMoePlan plan;
  const int64_t total = std::accumulate(rows.begin(), rows.end(), int64_t{0});
  if (total == 0) {
    return plan;
  }
  const int64_t padded = *std::max_element(rows.begin(), rows.end());
  if (config.ep_size > 1 && total >= kMinPipelineRows) {
    // Split each rank at rounded cumulative fractions. Wider expert shards
    // need more tokens to amortize the third read of the expert weights.
    const int64_t threshold = config.total_experts / config.ep_size *
                              config.intermediate_size * config.weight_bits / 8;
    constexpr int32_t kHalves[] = {2, 4};
    constexpr int32_t kAsymmetric[] = {1, 3, 4};
    const std::span<const int32_t> ends =
        total >= threshold ? std::span<const int32_t>(kAsymmetric)
                           : std::span<const int32_t>(kHalves);
    int64_t offset = 0;
    int32_t start = 0;
    plan.chunks.reserve(ends.size());
    for (int32_t end : ends) {
      std::vector<int32_t> counts;
      counts.reserve(rows.size());
      for (int64_t n : rows) {
        counts.emplace_back(
            static_cast<int32_t>((n * end + 2) / 4 - (n * start + 2) / 4));
      }
      plan.chunks.emplace_back(make_chunk(config, std::move(counts), offset));
      offset += plan.chunks.back().rows[rank];
      start = end;
    }
    return plan;
  }
  const bool wide_w4 = config.weight_bits == 4 &&
                       config.intermediate_size > kWideW4Intermediate &&
                       padded > kMaxWideW4Rows;
  plan.fuse_shared = has_shared_weights && !wide_w4 &&
                     padded <= kMaxFusedRowsPerRank &&
                     config.ep_size * padded <= kMaxFusedRows;
  plan.chunks.emplace_back(make_chunk(config, rows, /*offset=*/0));
  return plan;
}
bool prefer_mega_gate_geom(int64_t hidden_size, int64_t total_experts) {
  return hidden_size > 0 && (hidden_size & 255) == 0 && total_experts > 0 &&
         (total_experts & (total_experts - 1)) == 0;
}

}  // namespace xllm::layer
