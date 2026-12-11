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
#include <string>
#include <vector>

namespace xllm {

// Protocol-neutral Store probe metadata shared by the worker, cache, and
// provider-registration layers. Prefixes remain opaque binary strings.
struct StoreProbeKeyGroups final {
  std::vector<std::string> kv;
  std::vector<std::string> linear;
  std::vector<std::string> swa;
};

// Geometry needed to interpret StoreProbeKeyGroups at a restore boundary.
// Required prefixes and grouped_keys are mutually exclusive report formats.
struct StoreProbeManifest final {
  std::vector<std::string> required_key_prefixes;
  StoreProbeKeyGroups grouped_keys;
  uint32_t physical_block_size = 0;
  uint32_t linear_checkpoint_alignment = 0;
  uint32_t swa_block_size = 0;
  uint32_t swa_window_blocks = 0;
};

inline bool store_probe_key_groups_empty(const StoreProbeKeyGroups& groups) {
  return groups.kv.empty() && groups.linear.empty() && groups.swa.empty();
}

inline bool has_grouped_store_probe_keys(const StoreProbeManifest& manifest) {
  return !store_probe_key_groups_empty(manifest.grouped_keys);
}

inline bool store_probe_manifest_has_report(
    const StoreProbeManifest& manifest) {
  return !manifest.required_key_prefixes.empty() ||
         has_grouped_store_probe_keys(manifest);
}

}  // namespace xllm
