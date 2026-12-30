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
#include <memory>

#include "framework/kv_cache/kv_cache_tensor_allocator.h"

namespace xllm {

class KVCacheShape;
class ProcessGroup;

#if defined(USE_NPU)
// Allocator for Decode DSA Host KV (full-attention latent and optional RoPE64
// tensors). When host_group contains multiple local ranks on the same host and
// PID namespace, those ranks share one memfd-backed physical region while each
// rank registers its own ACL_HOST_REGISTER_MAPPED device alias.
std::shared_ptr<KVCacheTensorAllocator> dsa_decode_host_kv_allocator(
    ProcessGroup* host_group = nullptr,
    const KVCacheShape* kv_cache_shape = nullptr,
    int64_t num_full_attention_layers = 0,
    torch::ScalarType dtype = torch::kBFloat16,
    bool* owns_shared_pool = nullptr);
#endif

}  // namespace xllm
