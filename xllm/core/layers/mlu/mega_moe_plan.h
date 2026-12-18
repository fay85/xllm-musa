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

#include <cstdint>
#include <vector>

namespace xllm::layer {

struct MegaMoeConfig {
  int64_t hidden_size;
  int64_t intermediate_size;
  int64_t total_experts;
  int64_t topk;
  int64_t ep_size;
  int64_t weight_bits;
  int64_t shared_experts;
};

struct MegaMoeChunk {
  std::vector<int32_t> rows;
  int64_t padded_rows = 0;
  int64_t local_offset = 0;
  bool use_tmo = false;
};

struct MegaMoePlan {
  std::vector<MegaMoeChunk> chunks;
  bool fuse_shared = false;
};

bool prefer_mega_moe(const MegaMoeConfig& config, int64_t rows);
bool prefer_mega_moe_expanded(const MegaMoeConfig& config, int64_t rows);
bool prefer_mega_gate_geom(int64_t hidden_size, int64_t total_experts);

// All ranks derive the same collective sequence. Only local offsets vary.
MegaMoePlan make_mega_moe_plan(const MegaMoeConfig& config,
                               const std::vector<int32_t>& rows,
                               int64_t rank,
                               bool has_shared_weights);

}  // namespace xllm::layer
