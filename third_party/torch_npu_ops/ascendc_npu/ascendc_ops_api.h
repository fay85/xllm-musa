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
<<<<<<<< HEAD:xllm/core/runtime/musa/graph_memory_policy.h
========

#include <torch/torch.h>
>>>>>>>> multibatch:third_party/torch_npu_ops/ascendc_npu/ascendc_ops_api.h

#include "core/platform/musa_graph_handle.h"

<<<<<<<< HEAD:xllm/core/runtime/musa/graph_memory_policy.h
namespace xllm::runtime::musa {

// Both full Decode and piecewise Prefill captures use a fresh logical MemPool.
// Physical storage is shared only within the same executor and phase.
inline constexpr bool supports_graph_vmm_pool() {
  return MusaGraphHandle::supports_user_pool_refs();
}

}  // namespace xllm::runtime::musa
========
namespace npu_ops {

void npu_gemma_rms_norm(
    const torch::Tensor& x,
    const torch::Tensor& gamma,
    double epsilon,
    torch::Tensor &rstdOut,
    torch::Tensor &yOut);

}  // namespace npu_ops
>>>>>>>> multibatch:third_party/torch_npu_ops/ascendc_npu/ascendc_ops_api.h
