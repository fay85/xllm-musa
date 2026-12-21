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
#include <cnrt.h>

#include <cstdint>

namespace xllm::kernel::mlu::bangc {
namespace {
struct DeviceTopology {
  int32_t device = -1;
  int32_t clusters = 8;
  int32_t cores_per_cluster = 4;
};

// Workers may submit concurrently and switch devices. Cache only immutable
// hardware attributes; cluster visibility is a mutable context setting.
inline DeviceTopology device_topology() {
  static thread_local DeviceTopology cached;
  int device = -1;
  if (cnrtGetDevice(&device) != cnrtSuccess) {
    return {};
  }
  if (cached.device == device) {
    return cached;
  }
  DeviceTopology topology;
  if (cnrtDeviceGetAttribute(
          &topology.clusters, cnrtAttrClusterCount, device) == cnrtSuccess &&
      cnrtDeviceGetAttribute(&topology.cores_per_cluster,
                             cnrtAttrMcorePerCluster,
                             device) == cnrtSuccess &&
      topology.clusters > 0 && topology.cores_per_cluster > 0) {
    topology.device = device;
    cached = topology;
    return topology;
  }
  return {};
}
}  // namespace
}  // namespace xllm::kernel::mlu::bangc
