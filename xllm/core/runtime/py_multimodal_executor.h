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

#pragma once

#include <pybind11/pybind11.h>
#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#if defined(USE_NPU)
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#endif

#include "core/framework/model/model_input_params.h"
#include "core/runtime/encoder_executor.h"

namespace xllm {

// One sample covers the actual miss batch on a representative Python VLM
// rank. Device timing is best effort and never waits for pending work.
class ImageEncodeStats final {
 public:
  ImageEncodeStats(uint64_t batch_id, int32_t dp_rank, size_t images);
  ImageEncodeStats(const ImageEncodeStats&) = delete;
  ImageEncodeStats& operator=(const ImageEncodeStats&) = delete;

  void set_host_elapsed_ms(double elapsed_ms) { host_elapsed_ms_ = elapsed_ms; }
#if defined(USE_NPU)
  void record_device_start(const c10_npu::NPUStream& stream);
  void record_device_end(const c10_npu::NPUStream& stream);
#endif
  // Called at the existing VLM step boundary, after any normal worker sync.
  void log() const;

 private:
  uint64_t batch_id_;
  int32_t dp_rank_;
  size_t images_;
  double host_elapsed_ms_ = 0.0;
#if defined(USE_NPU)
  c10_npu::NPUEvent device_start_{ACL_EVENT_TIME_LINE};
  c10_npu::NPUEvent device_end_{ACL_EVENT_TIME_LINE};
  bool start_recorded_ = false;
  bool end_recorded_ = false;
#endif
};

class __attribute__((visibility("hidden"))) PyMultimodalExecutor final {
 public:
  PyMultimodalExecutor(pybind11::object model,
                       int64_t max_cache_bytes,
                       bool single_rank,
                       const torch::Device& device,
                       bool log_image_encode_stats,
                       int32_t dp_rank);
  ~PyMultimodalExecutor();

  pybind11::object prepare(const torch::Tensor& tokens,
                           const ModelInputParams& params);

 private:
  MMDict encode(const ModelInputParams& params);

  pybind11::object model_;
  [[maybe_unused]] torch::Device device_;
  bool log_image_encode_stats_;
  int32_t dp_rank_;
  std::unique_ptr<EncoderExecutor> executor_;
};

}  // namespace xllm
