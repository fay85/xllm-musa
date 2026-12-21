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

__mlu_func__ void logical_summary_slots(uint32_t* dst,
                                        const uint32_t* groups,
                                        int32_t count,
                                        uint32_t ratio) {
  const uint32_t last = ratio - 1;
  asm volatile("fuse.nram.u32 [%[d]], %[n], [%[s]], .mul(%[r]), .add(%[last]);"
               :
               : [d] "r"(dst),
                 [n] "r"(count),
                 [s] "r"(groups),
                 [r] "r"(ratio),
                 [last] "r"(last)
               : "memory");
}

__mlu_func__ void summary_page_offsets(uint32_t* dst,
                                       const uint32_t* logical,
                                       int32_t count,
                                       int32_t shift,
                                       uint32_t stride) {
  asm volatile(
      "fuse.nram.u32 [%[d]], %[n], [%[s]], .srl(%[shift]), .mul(%[stride]);"
      :
      : [d] "r"(dst),
        [n] "r"(count),
        [s] "r"(logical),
        [shift] "r"(shift),
        [stride] "r"(stride)
      : "memory");
}

__mlu_func__ void summary_valid_pages(uint32_t* pages,
                                      const uint32_t* sign_words,
                                      int32_t count) {
  asm volatile(
      "fuse.nram.u32 [%[d]], %[n], [%[s]], .srl(31), "
      ".add(%[minus_one]), .and([%[d]]);"
      :
      : [d] "r"(pages),
        [n] "r"(count),
        [s] "r"(sign_words),
        [minus_one] "r"(static_cast<uint32_t>(-1))
      : "memory");
}

__mlu_func__ void summary_token_bytes(uint32_t* dst,
                                      const uint32_t* logical,
                                      int32_t count,
                                      uint32_t page_mask,
                                      uint32_t stride,
                                      uint32_t offset) {
  asm volatile(
      "fuse.nram.u32 [%[d]], %[n], [%[s]], .and(%[mask]), "
      ".mul(%[stride]), .add(%[offset]);"
      :
      : [d] "r"(dst),
        [n] "r"(count),
        [s] "r"(logical),
        [mask] "r"(page_mask),
        [stride] "r"(stride),
        [offset] "r"(offset)
      : "memory");
}

__mlu_func__ void summary_cache_bytes(uint32_t* dst,
                                      const uint32_t* pages,
                                      const uint32_t* tokens,
                                      int32_t count,
                                      uint32_t stride) {
  asm volatile(
      "fuse.nram.u32 [%[d]], %[n], [%[s]], .mul(%[stride]), .add([%[t]]);"
      :
      : [d] "r"(dst),
        [n] "r"(count),
        [s] "r"(pages),
        [t] "r"(tokens),
        [stride] "r"(stride)
      : "memory");
}

__mlu_func__ void summary_invalid_mask(int32_t* dst,
                                       const float* group_grid,
                                       const float* completed,
                                       int32_t count,
                                       int32_t rows) {
  // Inputs are finite nonnegative integer metadata converted to FP32.
  // Preserve the original FP32 subtraction/comparison; only its exact0/-1
  // result is converted to int32. Inversion is therefore bit-exact here.
  asm volatile(
      "fuse.nram.s32.f32 [%[d]], %[n], %[rows], [%[g]], "
      ".sub.cycle([%[c]]), .ge(%[zero]), .neg();"
      :
      : [d] "r"(dst),
        [n] "r"(count),
        [rows] "r"(rows),
        [g] "r"(group_grid),
        [c] "r"(completed),
        [zero] "r"(0.0f)
      : "memory");
}
