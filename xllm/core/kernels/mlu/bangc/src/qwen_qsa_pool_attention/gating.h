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

// Input gate_raw has completed its IO producer. Same BF16 sigmoid and
// product boundaries for both early-read and late-read attention paths.
__mlu_func__ void sigmoid_gate_values(bfloat16_t* gate_raw,
                                      float* gate_float,
                                      int32_t count) {
  __bang_bfloat162float(gate_float, gate_raw, count);
  // Avoid active_sigmoid's documented cutoff at +/-7.75.
  __bang_mul_scalar(gate_float, gate_float, -1.4426950408889634f, count);
  __bang_pow2(gate_float, gate_float, count);
  __bang_add_scalar(gate_float, gate_float, 1.0f, count);
  __bang_recip(gate_float, gate_float, count);
  __bang_float2bfloat16_rn(gate_raw, gate_float, count);
}

__mlu_func__ void multiply_gate_values(bfloat16_t* values,
                                       bfloat16_t* gate_raw,
                                       float* gate_float,
                                       int32_t count) {
  sigmoid_gate_values(gate_raw, gate_float, count);
  __bang_mul(values, values, gate_raw, count);
}

// Reuse dead attention buffers only after all old producers/consumers finish.
// values is BF16 attention, before the model's BF16 sigmoid and product.
__mlu_func__ void apply_gate_values(const QsaFusedArgs& a,
                                    int64_t row,
                                    int32_t first_head,
                                    int32_t feature_start,
                                    int32_t width,
                                    int32_t heads,
                                    bfloat16_t* values,
                                    bfloat16_t* gate_raw,
                                    float* gate_float) {
  // The public attention interface also supports callers without a gate.
  if (a.gate.data == nullptr) {
    return;
  }
  const int32_t valid = std::min(width, a.dim - feature_start);
  if (valid <= 0) {
    return;
  }
  const int32_t count = heads * width;
  __sync();
  if (valid < width) {
    __bang_write_value(gate_raw, count, static_cast<bfloat16_t>(0.0f));
    __sync_compute();
  }
  const auto* base = static_cast<const bfloat16_t*>(a.gate.data) +
                     row * a.gate.stride[0] +
                     int64_t{first_head} * a.gate.stride[1] +
                     int64_t{feature_start} * a.gate.stride[2];
  if (a.gate.stride[2] == 1 &&
      a.gate.stride[1] <= INT32_MAX / sizeof(bfloat16_t)) {
    __memcpy_async(gate_raw,
                   base,
                   valid * sizeof(bfloat16_t),
                   GDRAM2NRAM,
                   width * sizeof(bfloat16_t),
                   a.gate.stride[1] * sizeof(bfloat16_t),
                   heads - 1);
  } else {
    for (int32_t h = 0; h < heads; ++h) {
      const auto* source = base + int64_t{h} * a.gate.stride[1];
      if (a.gate.stride[2] <= INT32_MAX / sizeof(bfloat16_t)) {
        __memcpy_async(gate_raw + h * width,
                       source,
                       sizeof(bfloat16_t),
                       GDRAM2NRAM,
                       sizeof(bfloat16_t),
                       a.gate.stride[2] * sizeof(bfloat16_t),
                       valid - 1);
      } else {
        for (int32_t d = 0; d < valid; ++d) {
          __memcpy_async(gate_raw + h * width + d,
                         source + int64_t{d} * a.gate.stride[2],
                         sizeof(bfloat16_t),
                         GDRAM2NRAM);
        }
      }
    }
  }
  __sync_io();
  multiply_gate_values(values, gate_raw, gate_float, count);
}
