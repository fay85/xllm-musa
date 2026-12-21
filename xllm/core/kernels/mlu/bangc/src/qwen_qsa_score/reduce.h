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

__mlu_func__ void reduce_small_head_tree(float* values,
                                         int32_t heads,
                                         int32_t count,
                                         float scale) {
  if (heads == 4) {
    // Original tree: (h0+h2)+(h1+h3). Independent h1+h3 may run first.
    __bang_add(values + count, values + count, values + 3 * count, count);
    asm volatile(
        "fuse.nram.f32 [%[dst]], %[count], [%[dst]], .add([%[h2]]), "
        ".add([%[h1]]), .mul(%[scale]);\n\t"
        :
        : [dst] "r"(values),
          [count] "r"(count),
          [h2] "r"(values + 2 * count),
          [h1] "r"(values + count),
          [scale] "r"(scale)
        : "memory");
  } else if (heads == 3) {
    asm volatile(
        "fuse.nram.f32 [%[dst]], %[count], [%[dst]], .add([%[h2]]), "
        ".add([%[h1]]), .mul(%[scale]);\n\t"
        :
        : [dst] "r"(values),
          [count] "r"(count),
          [h2] "r"(values + 2 * count),
          [h1] "r"(values + count),
          [scale] "r"(scale)
        : "memory");
  } else {
    asm volatile(
        "fuse.nram.f32 [%[dst]], %[count], [%[dst]], .add([%[h1]]), "
        ".mul(%[scale]);\n\t"
        :
        : [dst] "r"(values),
          [count] "r"(count),
          [h1] "r"(values + count),
          [scale] "r"(scale)
        : "memory");
  }
}
