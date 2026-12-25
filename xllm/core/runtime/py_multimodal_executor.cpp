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

#include "core/runtime/py_multimodal_executor.h"

#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <chrono>
#include <exception>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(USE_NPU)
#include "core/platform/stream.h"
#endif
#include "core/util/pybind_helper.h"

namespace py = pybind11;

namespace xllm {
namespace {

using EncoderTokenCounts =
    std::unordered_map<std::string, std::vector<int32_t>>;

EncoderTokenCounts collect_encoder_token_counts(const MMBatchData& data) {
  EncoderTokenCounts token_counts;
  for (const auto& entry : data.mm_data_vec()) {
    CHECK(entry.hold<MMItemVec>())
        << "Python VLM requires scheduled multimodal items";
    for (const auto& item : entry.items<MMItemVec>()) {
      if (item.is_embedded()) {
        continue;
      }
      const auto modality = item.type().to_string();
      CHECK(modality.has_value())
          << "unexpected multimodal item type: " << item.type();
      token_counts[modality.value()].emplace_back(item.state().mm_token_num());
    }
  }
  return token_counts;
}

}  // namespace

ImageEncodeStats::ImageEncodeStats(uint64_t batch_id,
                                   int32_t dp_rank,
                                   size_t images)
    : batch_id_(batch_id), dp_rank_(dp_rank), images_(images) {}

#if defined(USE_NPU)
void ImageEncodeStats::record_device_start(const c10_npu::NPUStream& stream) {
  try {
    // Use the Torch-NPU queue instead of raw aclrtRecordEvent: when task
    // queueing is enabled, the event must not jump ahead of queued operators.
    device_start_.record(stream);
    start_recorded_ = true;
  } catch (const std::exception&) {
    LOG_FIRST_N(WARNING, 1) << "Unable to record image encoder start event";
  }
}

void ImageEncodeStats::record_device_end(const c10_npu::NPUStream& stream) {
  if (!start_recorded_) {
    return;
  }
  try {
    device_end_.record(stream);
    end_recorded_ = true;
  } catch (const std::exception&) {
    LOG_FIRST_N(WARNING, 1) << "Unable to record image encoder stop event";
  }
}
#endif

void ImageEncodeStats::log() const {
  // Use the host duration if the device events aren't ready; never wait.
  double duration_ms = host_elapsed_ms_;
  const char* duration_field = ", encode_host_ms: ";
#if defined(USE_NPU)
  try {
    if (end_recorded_ && device_start_.query() && device_end_.query()) {
      float elapsed_ms = 0.0f;
      // Both queue-aware events are ready. Read the timestamp without a wait.
      if (aclrtEventElapsedTime(&elapsed_ms,
                                device_start_.event(),
                                device_end_.event()) == ACL_SUCCESS) {
        duration_ms = elapsed_ms;
        duration_field = ", encode_npu_stream_ms: ";
      }
    }
  } catch (const std::exception&) {
    LOG_FIRST_N(WARNING, 1) << "Unable to query image encoder event timing";
  }
#endif
  LOG(INFO) << "record_type: image_encode_batch, batch_id: " << batch_id_
            << ", dp_rank: " << dp_rank_
            << ", uncached_image_count: " << images_ << duration_field
            << duration_ms;
}

PyMultimodalExecutor::PyMultimodalExecutor(py::object model,
                                           int64_t max_cache_bytes,
                                           bool single_rank,
                                           const torch::Device& device,
                                           bool log_image_encode_stats,
                                           int32_t dp_rank)
    : model_(std::move(model)),
      device_(device),
      log_image_encode_stats_(log_image_encode_stats),
      dp_rank_(dp_rank) {
  py::gil_scoped_acquire gil;
  py::object protocol = py::module_::import("xllm.python.models.multimodal")
                            .attr("SupportsMultimodal");
  CHECK(py::isinstance(model_, protocol))
      << "Python VLM requires encode_multimodal and prepare_multimodal_inputs";
  std::unordered_set<MMKey> no_concat_keys;
  py::object key_source = py::none();
  if (py::hasattr(model_, "unconcatenated_input_keys")) {
    key_source = model_.attr("unconcatenated_input_keys");
  }
  if (key_source.is_none() && py::hasattr(model_, "vision_model")) {
    py::object vision_model = model_.attr("vision_model");
    if (!vision_model.is_none() &&
        py::hasattr(vision_model, "unconcatenated_input_keys")) {
      key_source = vision_model.attr("unconcatenated_input_keys");
    }
  }
  if (!key_source.is_none()) {
    CHECK(!py::isinstance<py::str>(key_source) &&
          !py::isinstance<py::bytes>(key_source) &&
          !py::isinstance<py::dict>(key_source))
        << "unconcatenated_input_keys must be a sequence or set of key names";
    for (const py::handle key : key_source) {
      no_concat_keys.insert(key.cast<std::string>());
    }
  }
  executor_ = std::make_unique<EncoderExecutor>(
      max_cache_bytes, single_rank, std::move(no_concat_keys));
}

PyMultimodalExecutor::~PyMultimodalExecutor() { clear_python_object(model_); }

MMDict PyMultimodalExecutor::encode(const ModelInputParams& params) {
  const auto& data = params.multimodal.mm_data;
  const EncoderTokenCounts token_counts = collect_encoder_token_counts(data);
  const auto run_encoder = [&] {
    return model_
        .attr("encode_multimodal")(py::cast(data.data()),
                                   py::cast(token_counts))
        .cast<MMDict>();
  };
  using Timing = MultiModalInput::ImageEncodeTiming;
  const Timing timing = params.multimodal.image_encode_timing;
  if (timing == Timing::DISABLED || !log_image_encode_stats_ ||
      params.meta.is_graph_warmup) {
    return run_encoder();
  }
  static const std::string kImageModality =
      MMType(MMType::IMAGE).to_string().value();
  const auto images = token_counts.find(kImageModality);
  if (images == token_counts.end() || images->second.empty()) {
    return run_encoder();
  }
  auto stats = std::make_shared<ImageEncodeStats>(
      params.meta.batch_id, dp_rank_, images->second.size());
#if defined(USE_NPU)
  std::optional<c10_npu::NPUStream> stream;
  if (timing == Timing::DEVICE_IF_READY &&
      device_.type() == torch::kPrivateUse1) {
    stream.emplace(c10_npu::getCurrentNPUStream(device_.index()));
    stats->record_device_start(*stream);
  }
#endif
  const auto started = std::chrono::steady_clock::now();
  auto outputs = run_encoder();
  stats->set_host_elapsed_ms(std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - started)
                                 .count());
#if defined(USE_NPU)
  if (stream) {
    stats->record_device_end(*stream);
  }
#endif
  params.multimodal.image_encode_stats = std::move(stats);
  return outputs;
}

py::object PyMultimodalExecutor::prepare(const torch::Tensor& tokens,
                                         const ModelInputParams& params) {
  py::gil_scoped_acquire gil;
  auto& data = params.multimodal.mm_data;
  if (!data.valid()) {
    return py::none();
  }
  executor_->prepare(params, [this](const ModelInputParams& inputs) {
    return encode(inputs);
  });
  return model_.attr("prepare_multimodal_inputs")(tokens,
                                                  py::cast(data.data()));
}

}  // namespace xllm
