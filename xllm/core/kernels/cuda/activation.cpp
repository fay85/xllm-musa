/* Copyright 2025 The xLLM Authors. All Rights Reserved.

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
// #include <ATen/DLConvertor.h>
// #include <torch/torch.h>
// #include <c10/core/Device.h>
// #include <torch/torch.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/module.h>
#include <ATen/DLConvertor.h>

#include "cuda_ops_api.h"
#include "function_factory.h"

namespace ffi = tvm::ffi;

namespace xllm::kernel::cuda {

void act_and_mul(torch::Tensor out,
                 torch::Tensor input,
                 const std::string& act_mode) {
  if (act_mode != "silu" && act_mode != "gelu" && act_mode != "gelu_tanh") {
    LOG(FATAL) << "Unsupported act mode: " << act_mode
               << ", only support silu, gelu, gelu_tanh";
  }

  std::string uri = act_mode + "_and_mul";
  // printf("calling %s\n", uri.c_str());
  //   FunctionFactory::get_instance().act_and_mul(uri).call(
  //       out, input, support_pdl());
  ffi::Module mod = ffi::Module::LoadFromFile(path_to_uri_so_lib(uri).c_str());
  ffi::Function act_and_mul_func = mod->GetFunction(uri).value();

  auto dlpack_out = torch::toDLPack(out);
  auto ffi_out = ffi::Tensor::FromDLPack(dlpack_out);

  auto dlpack_input = torch::toDLPack(input);
  auto ffi_input = ffi::Tensor::FromDLPack(dlpack_input);

  act_and_mul_func(ffi_out, ffi_input, support_pdl());
  // printf("called activation\n");
}
}  // namespace xllm::kernel::cuda
