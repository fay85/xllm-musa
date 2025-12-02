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

void apply_rope_pos_ids_cos_sin_cache(torch::Tensor q,
                                      torch::Tensor k,
                                      torch::Tensor cos_sin_cache,
                                      torch::Tensor pos_ids,
                                      bool interleave) {
  const int64_t head_dim = cos_sin_cache.size(-1) / 2;
  q = q.view({q.size(0), -1, head_dim});
  k = k.view({k.size(0), -1, head_dim});

  //   FunctionFactory::get_instance().rope_func("rope").call(
  //       q, k, q, k, cos_sin_cache, pos_ids, interleave);

  ffi::Module mod =
      ffi::Module::LoadFromFile(path_to_uri_so_lib("rope").c_str());
  ffi::Function rope_func =
      mod->GetFunction("apply_rope_pos_ids_cos_sin_cache").value();

  auto dlpack_q = torch::toDLPack(q);
  auto ffi_q = ffi::Tensor::FromDLPack(dlpack_q);
  auto dlpack_k = torch::toDLPack(k);
  auto ffi_k = ffi::Tensor::FromDLPack(dlpack_k);
  auto dlpack_cos_sin_cache = torch::toDLPack(cos_sin_cache);
  auto ffi_cos_sin_cache = ffi::Tensor::FromDLPack(dlpack_cos_sin_cache);
  auto dlpack_pos_ids = torch::toDLPack(pos_ids);
  auto ffi_pos_ids = ffi::Tensor::FromDLPack(dlpack_pos_ids);

  rope_func(
      ffi_q, ffi_k, ffi_q, ffi_k, ffi_cos_sin_cache, ffi_pos_ids, interleave);

  //   printf("called rope\n");
}

}  // namespace xllm::kernel::cuda
