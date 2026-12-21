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

namespace qsa {

int prepare_native(cnrtQueue_t queue,
                   const void* z,
                   const void* proj,
                   const void* wq,
                   const void* wk,
                   const void* wiq,
                   const void* wik,
                   const int32_t* rope,
                   const float* freq,
                   const int64_t* slots,
                   const int64_t* req,
                   void* q,
                   void* k,
                   void* v,
                   void* iq,
                   void* index,
                   int n,
                   int a,
                   int heads,
                   int page,
                   int64_t cache_slots,
                   float eps,
                   int reuse,
                   void* pad_output = nullptr,
                   int rows = 0,
                   int pad_cols = 0);
}
