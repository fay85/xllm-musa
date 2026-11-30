/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <torch/extension.h>

#include "kernels/musa/musa_ops_api.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run",
             &xllm::kernel::musa::deepseek_v4_fp8_moe_gemv_decode,
             "DeepSeek-V4 MUSA FP8 MoE GEMV decode");
}
