/* Copyright 2026 The xLLM Authors.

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
#include <string>
#include <vector>

#include "framework/kv_cache_transfer/kv_cache_transfer.h"
#include "framework/kv_cache_transfer/mooncake_transfer_engine.h"

namespace xllm::musa {

bool pull_kv_blocks_musa(MooncakeTransferEngine* mooncake_te,
                         int32_t device_id,
                         bool main_registered,
                         bool has_main_layers,
                         bool has_spec_layout,
                         uint64_t src_cluster_id,
                         const std::string& src_addr,
                         const std::vector<KVTransferMapping>& mappings,
                         MooncakeTransferEngine::MoveObservation* observation,
                         bool* success);

}  // namespace xllm::musa
