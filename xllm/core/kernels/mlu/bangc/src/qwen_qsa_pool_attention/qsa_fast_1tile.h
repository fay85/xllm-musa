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

// Returns scratch float count for the 1-tile-per-part (parts=16) engine.
int64_t fast_1tile_scratch_floats(const QsaFusedArgs& args);

// Ultra-lean 1-tile-per-part engine for span==1 (parts=16, <=33 runs/part):
// - Zero exp_sum, zero exact-softmax retry loop, tiny I-cache footprint.
// - Continuous ping-pong overlap across consecutive parts per core (no drain).
// - Union4/Union8 global split for B<=4, Union1 cluster SRAM split for B>=5.
void launch_fast_1tile(cnrtQueue_t queue,
                       const QsaFusedArgs& args,
                       void* output,
                       float* scratch);

// Returns true if launch_fast_1tile_quant can fuse per-token symmetric INT8
// quantization into the cluster 1-tile-per-part attention kernel.
bool supports_fast_1tile_quant(const QsaFusedArgs& args);

// Fused 1-tile-per-part cluster attention + per-token symmetric INT8
// quantization (optional FP32 smooth). Outputs y_q [rows, heads * dim] int8
// and y_scale [rows] fp32.
void launch_fast_1tile_quant(cnrtQueue_t queue,
                             const QsaFusedArgs& args,
                             void* y_q,
                             float* y_scale,
                             const float* smooth);

}  // namespace xllm::kernel::mlu::bangc
