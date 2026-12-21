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

#include "kernels/mlu/bangc/src/qwen_qsa_pool_attention/launchers.h"

namespace xllm::kernel::mlu::bangc {

// Returns the scratch float count required by launch_fast_opt (0 if cluster
// SRAM mode is used and no GDRAM scratch is needed).
int64_t fast_opt_scratch_floats(const QsaFusedArgs& args);

// Lean specialized fast path for Qwen3.8-Flash-Next Decode/Verify
// (dim=256, group<=4, pool_size=4, block_size=16, contiguous metadata/Q/gate,
// 32-bit K/V offsets).
void launch_fast_opt(cnrtQueue_t queue,
                     const QsaFusedArgs& args,
                     void* output,
                     float* scratch);

}  // namespace xllm::kernel::mlu::bangc
