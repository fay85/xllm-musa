/* Copyright 2025-2026 The xLLM Authors.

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

#include "processors/multimodal_processor.h"

#include <algorithm>
#include <utility>

#include "common/metrics.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/observability/request_phase_timer.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "models/model_registry.h"
#include "processors/cacheable_multimodal_processor.h"
#include "util/timer.h"

namespace xllm {

MultimodalProcessorBase::MultimodalProcessorBase(
    std::shared_ptr<Tokenizer> tokenizer,
    const TokenizerArgs& tokenizer_args)
    : tokenizer_(std::move(tokenizer)), tokenizer_args_(tokenizer_args) {}

MultimodalProcessorBase::~MultimodalProcessorBase() = default;

MMInputTransfer& MultimodalProcessorBase::transfer() const {
  std::call_once(transfer_once_, [this] {
    transfer_ = std::make_unique<MMInputTransfer>(video_frame_selector());
  });
  return *transfer_;
}

namespace {
Status finish_transfer(MMErrCode code, double elapsed_ms) {
  HISTOGRAM_OBSERVE(mm_transfer_latency_milliseconds,
                    static_cast<int64_t>(elapsed_ms));
  MULTI_COUNTER_ADD(mm_input_stage_failures_total,
                    "transfer",
                    code == MMErrCode::SUCCESS ? 0 : 1);
  if (code == MMErrCode::SUCCESS) {
    return {};
  }
  const std::string error = MMErrToString(code);
  LOG(ERROR) << error;
  if (code == MMErrCode::VIDEO_DECODE_BUSY) {
    return {StatusCode::RESOURCE_EXHAUSTED,
            error,
            FailureReason::TEMPORARY_OVERLOAD};
  }
  return {StatusCode::INVALID_ARGUMENT, error};
}

const MMContentVec* raw_media(const std::vector<Message>& messages) {
  if (messages.size() != 1) {
    return nullptr;
  }
  const auto* media = std::get_if<MMContentVec>(&messages.front().content);
  if (!media || media->empty()) {
    return nullptr;
  }
  for (const auto& source : *media) {
    if (source.uuid ||
        (source.type != "image_url" && source.type != "video_url" &&
         source.type != "audio_url")) {
      return nullptr;
    }
  }
  return media;
}

bool project_media(const MultimodalProcessorBase& processor,
                   const MMContentVec& media,
                   const MMInput& inputs,
                   MMData& result) {
  MMItemVec items;
  items.reserve(media.size());
  uint32_t types = MMType::NONE;
  for (size_t i = 0; i < media.size(); ++i) {
    const auto& raw = inputs.items()[i];
    auto item = processor.compute_metadata(
        raw_content_type_to_mm_type(media[i].type), raw.header);
    if (!item || !raw.hash_key) {
      return false;
    }
    item->mutable_state().mutable_schedule_data().key = *raw.hash_key;
    types |= item->modalities();
    items.emplace_back(std::move(*item));
  }
  result.set(types, std::move(items));
  return true;
}
}  // namespace

Status MultimodalProcessorBase::transfer_mm_input(
    const std::vector<Message>& messages,
    MMInput& inputs,
    const std::vector<MMInputTransfer::Action>* actions,
    const MMInputTransfer::EarlyCacheHitFn& early_cache_hit) const {
  if (actions && std::all_of(actions->begin(), actions->end(), [](auto a) {
        return a == MMInputTransfer::Action::SKIP;
      })) {
    return {};
  }
  const bool has_mm_content =
      std::any_of(messages.begin(), messages.end(), [](const Message& message) {
        return message.has_mm_content();
      });
  if (!has_mm_content) {
    return {};
  }
  Timer timer;
  const auto code =
      transfer().trans(messages, inputs, actions, early_cache_hit);
  return finish_transfer(code, timer.elapsed_milliseconds());
}

void MultimodalProcessorBase::record_processor_metrics(const Timer& timer,
                                                       bool ok) const {
  HISTOGRAM_OBSERVE(mm_processor_latency_milliseconds,
                    static_cast<int64_t>(timer.elapsed_milliseconds()));
  MULTI_COUNTER_ADD(mm_input_stage_failures_total, "processor", ok ? 0 : 1);
}

Status MultimodalProcessorBase::process_mm_metadata(
    const std::vector<Message>& messages,
    BinaryPayload payload,
    MMData& out) const {
  const auto* media = raw_media(messages);
  if (!media) {
    return process_mm_input(messages, std::move(payload), out);
  }
  MMInput inputs(std::move(payload));
  std::vector<MMInputTransfer::Action> actions(media->size(),
                                               MMInputTransfer::Action::PROBE);
  // Probe and any missing decodes form one transfer sample. Exclude
  // model-specific layout computation from its duration.
  Timer timer;
  auto code = transfer().trans(messages, inputs, &actions);
  const double probe_ms = timer.elapsed_milliseconds();
  if (code != MMErrCode::SUCCESS) {
    return finish_transfer(code, probe_ms);
  }

  timer.reset();
  if (project_media(*this, *media, inputs, out)) {
    record_processor_metrics(timer, true);
    VLOG(2) << "Prepared compact media layouts: items=" << out.size();
    return finish_transfer(code, probe_ms);
  }

  timer.reset();
  code = transfer().decode_loaded(*media, inputs);
  const auto status =
      finish_transfer(code, probe_ms + timer.elapsed_milliseconds());
  if (!status.ok()) {
    return status;
  }
  // Only decoded tensors and keys are needed when collecting cache misses.
  for (auto& item : inputs.mutable_items()) {
    std::string().swap(item.raw_data);
  }
  return process_loaded(inputs, out);
}

Status MultimodalProcessorBase::process_mm_input(
    const std::vector<Message>& messages,
    BinaryPayload payload,
    MMData& out,
    const MMItemVec* /*prepared*/) const {
  MMInput inputs(std::move(payload));
  Status status = transfer_mm_input(messages, inputs);
  if (!status.ok() || inputs.empty()) {
    return status;
  }

  return process_loaded(inputs, out);
}

Status MultimodalProcessorBase::process_loaded(const MMInput& inputs,
                                               MMData& out) const {
  Timer preprocess_timer;
  bool ok = process_multimodal(inputs, out);
  record_processor_metrics(preprocess_timer, ok);
  if (!ok) {
    return {StatusCode::INVALID_ARGUMENT,
            "Failed to process multimodal input."};
  }
  return {};
}

bool MultimodalProcessorBase::tokenize(const std::string& prompt,
                                       std::vector<int32_t>& token_ids,
                                       std::optional<double>* encode_ms) const {
  Timer timer;
  RequestPhaseTimer encode(encode_ms != nullptr);
  if (!tokenizer_->encode(prompt, &token_ids)) {
    LOG(ERROR) << "Failed to encode prompt: " + prompt;
    return false;
  }

  if (encode_ms) {
    *encode_ms = encode.mark_us() / 1000.0;
  }
  pad_to_max_length(token_ids);
  COUNTER_ADD(tokenization_latency_seconds, timer.elapsed_seconds());
  return true;
}

void MultimodalProcessorBase::assign_mm_hash_keys(const MMInput& mm_input,
                                                  MMData& mm_data) const {
  const std::vector<MMInputItem>& input_items = mm_input.items();
  MMItemVec& output_items = mm_data.items<MMItemVec>();
  CHECK_EQ(input_items.size(), output_items.size());
  for (size_t index = 0; index < input_items.size(); ++index) {
    const std::optional<XXH3Key>& hash_key = input_items[index].hash_key;
    if (hash_key.has_value()) {
      output_items[index].mutable_state().mutable_schedule_data().key =
          hash_key.value();
    }
  }
}

void MultimodalProcessorBase::pad_to_max_length(
    std::vector<int32_t>& token_ids) const {
  const int32_t max_sequence_length =
      DiTConfig::get_instance().max_sequence_length();
  if (max_sequence_length <= 0 || tokenizer_args_.pad_token().empty()) {
    return;
  }

  const auto pad_id = tokenizer_->token_to_id(tokenizer_args_.pad_token());
  if (!pad_id.has_value() ||
      static_cast<int32_t>(token_ids.size()) >= max_sequence_length) {
    return;
  }

  const int32_t pad_count =
      max_sequence_length - static_cast<int32_t>(token_ids.size());
  token_ids.insert(token_ids.begin(), pad_count, pad_id.value());
}

std::unique_ptr<MultimodalProcessorBase> create_multimodal_processor(
    const ModelArgs& model_args,
    std::shared_ptr<Tokenizer> tokenizer,
    int64_t max_cache_items,
    const TokenizerArgs& tokenizer_args) {
  const std::string& model_type = model_args.model_type();
  std::string resolved_name;
  std::string error_message;
  CHECK(resolve_model_registration_name(
      model_type, &resolved_name, &error_message))
      << error_message;

  MultimodalProcessorFactory multimodal_processor_factory =
      ModelRegistry::get_multimodal_processor_factory(resolved_name);
  CHECK(multimodal_processor_factory != nullptr)
      << "Missing multimodal processor for model type: " << model_type;
  std::unique_ptr<MultimodalProcessorBase> processor =
      multimodal_processor_factory(
          model_args, std::move(tokenizer), tokenizer_args);
  if (max_cache_items == 0) {
    return processor;
  }
  return std::make_unique<CacheableMultimodalProcessor>(std::move(processor),
                                                        max_cache_items);
}

}  // namespace xllm
