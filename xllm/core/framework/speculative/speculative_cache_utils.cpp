/* Copyright 2026 The xLLM Authors.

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

#include "core/framework/speculative/speculative_cache_utils.h"

#include <glog/logging.h>

#if defined(USE_MUSA)
#include <musa.h>

#if (MUSA_VERSION == 40308 || MUSA_VERSION == 40310)
#include <torch_musa/csrc/core/MUSAGuard.h>
#endif
#endif

namespace xllm::speculative {

torch::Tensor copy_prefill_metadata_to_cpu(const torch::Tensor& tensor,
                                           torch::ScalarType dtype) {
#if defined(USE_MUSA) && \
    (MUSA_VERSION == 40308 || MUSA_VERSION == 40310)
  if (tensor.device().is_privateuseone() && tensor.numel() > 0) {
    // MUSA 4.3 can stall on a pageable D2H immediately after a CP
    // collective. Use a pinned destination and preserve the current stream's
    // ordering with the broadcast and any device-side index selection.
    const c10::musa::MUSAGuard device_guard(tensor.device());
    const auto source = tensor.contiguous();
    auto host = torch::empty(
        source.sizes(), source.options().device(torch::kCPU).pinned_memory(true));
    const auto stream = c10::musa::getCurrentMUSAStream(tensor.get_device());
    auto status = musaMemcpyAsync(host.data_ptr(),
                                  source.const_data_ptr(),
                                  source.nbytes(),
                                  musaMemcpyDeviceToHost,
                                  stream.stream());
    CHECK_EQ(status, musaSuccess)
        << "MTP prefill metadata D2H failed: " << musaGetErrorString(status);
    status = musaStreamSynchronize(stream.stream());
    CHECK_EQ(status, musaSuccess)
        << "MTP prefill metadata stream failed: " << musaGetErrorString(status);
    return host.to(dtype);
  }
#endif
  return tensor.to(torch::TensorOptions().dtype(dtype).device(torch::kCPU))
      .contiguous();
}

torch::Tensor map_positions_to_cache_slots(const torch::Tensor& block_tables,
                                           const torch::Tensor& positions,
                                           int64_t block_size) {
  CHECK_EQ(positions.dim(), 2);
  CHECK(block_tables.defined());
  CHECK_EQ(block_tables.dim(), 2);
  CHECK_GE(block_tables.size(0), positions.size(0));
  CHECK_GT(block_size, 0);
  const int64_t batch_size = positions.size(0);
  torch::Tensor position_long =
      positions.to(torch::dtype(torch::kLong).device(positions.device()));
  torch::Tensor block_indices =
      torch::floor_divide(position_long, block_size)
          .to(torch::dtype(torch::kLong).device(position_long.device()));
  torch::Tensor block_ids = block_tables.slice(/*dim=*/0, 0, batch_size)
                                .gather(/*dim=*/1, block_indices)
                                .to(torch::kLong);
  return (block_ids * block_size + position_long.remainder(block_size))
      .to(torch::kInt)
      .flatten();
}

}  // namespace xllm::speculative
