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
#include <iostream>
using namespace std;
#include "cuda_ops_api.h"
#include "function_factory.h"

namespace ffi = tvm::ffi;

namespace xllm::kernel::cuda {

void rmsnorm(torch::Tensor output,
             torch::Tensor input,
             torch::Tensor weight,
             double eps) {
  //   FunctionFactory::get_instance().rmsnorm_func("norm").call(
  //       output, input, weight, eps, support_pdl());
  std::string uri = "norm";
  ffi::Module mod = ffi::Module::LoadFromFile(path_to_uri_so_lib(uri).c_str());
  ffi::Function rmsnorm_func = mod->GetFunction("rmsnorm").value();
  // printf("calling %s\n", uri.c_str());
  // cout << "input:" << input.strides() << " " << input.device() << endl;
  // cout << "output:" << output.strides() << endl;

  auto dlpack_output = torch::toDLPack(output);
  auto ffi_output = ffi::Tensor::FromDLPack(dlpack_output);

  auto dlpack_input = torch::toDLPack(input);
  auto ffi_input = ffi::Tensor::FromDLPack(dlpack_input);

  auto dlpack_weight = torch::toDLPack(weight);
  auto ffi_weight = ffi::Tensor::FromDLPack(dlpack_weight);

  rmsnorm_func(ffi_output, ffi_input, ffi_weight, eps, support_pdl());
  // printf("called norm\n");
}

}  // namespace xllm::kernel::cuda