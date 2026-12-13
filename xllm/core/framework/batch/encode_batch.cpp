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

#include "core/framework/batch/encode_batch.h"

#include <glog/logging.h>

#include <utility>

#include "core/framework/multimodal/mm_batch_data.h"

namespace xllm {

void EncodeBatch::add(const std::shared_ptr<EncodeRequest>& request) {
  CHECK(request != nullptr);
  requests_.emplace_back(request);
}

std::pair<EncodeBatch, EncodeBatch> EncodeBatch::split_halves() const {
  CHECK_GE(requests_.size(), 2u);
  const size_t mid = requests_.size() / 2;
  EncodeBatch first;
  EncodeBatch second;
  first.requests_.assign(requests_.begin(),
                         requests_.begin() + static_cast<ptrdiff_t>(mid));
  second.requests_.assign(requests_.begin() + static_cast<ptrdiff_t>(mid),
                          requests_.end());
  return {std::move(first), std::move(second)};
}

ForwardInput EncodeBatch::prepare_forward_input() const {
  std::vector<MMData> items;
  items.reserve(requests_.size());
  // Keep request ids aligned with the multimodal entries.
  std::vector<std::string> request_ids;
  request_ids.reserve(requests_.size());
  for (const auto& request : requests_) {
    items.emplace_back(request->item());
    request_ids.emplace_back(request->request_uid());
  }
  ForwardInput input;
  // The master only serializes the entries; workers materialize tensors.
  input.input_params.multimodal.mm_data.batch(std::move(items),
                                              /*materialize_tensors=*/false);
  input.input_params.embedding.request_ids = std::move(request_ids);
  return input;
}

void EncodeBatch::process_forward_output(RawForwardOutput output) {
  // A mismatched count breaks the positional contract; fail instead of
  // mapping untrusted rows.
  if (output.outputs.size() != requests_.size()) {
    LOG(WARNING) << "Encoder output count " << output.outputs.size()
                 << " differs from the batch of " << requests_.size();
    fail(Status(StatusCode::UNKNOWN,
                "Encoder output count differs from the batch"));
    return;
  }
  for (size_t index = 0; index < requests_.size(); ++index) {
    auto& result = output.outputs[index].encoder_result;
    if (!result.has_value()) {
      requests_[index]->fail(Status(
          StatusCode::UNKNOWN, "Encoder output is missing its encoder result"));
      continue;
    }
    requests_[index]->set_result(std::move(*result));
  }
}

void EncodeBatch::fail(const Status& status) {
  for (const auto& request : requests_) {
    request->fail(status);
  }
}

}  // namespace xllm
