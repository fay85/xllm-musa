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
// Non-owning device pointers. Strides are in elements; data includes storage
// offset.
struct View {
  void* data;
  int64_t stride[4];
  bool int64;
  bool offset_u32;
};

}  // namespace xllm::kernel::mlu::bangc
