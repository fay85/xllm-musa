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

#include "core/framework/request/vlm_request_factory.h"

#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "api_service/call.h"
#include "common/macros.h"
#include "common/metrics.h"
#include "core/common/message.h"
#include "core/framework/chat_template/thinking_mode_resolver.h"
#include "core/framework/chat_template/tool_call_arguments.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/observability/request_phase_timer.h"
#include "core/util/blocking_counter.h"
#include "core/util/threadpool.h"
#include "framework/tokenizer/tokenizer.h"
#include "parser/detector_registry.h"
#include "util/hash_util.h"
#include "util/scope_guard.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {

bool has_valid_pretokenized_text(const std::vector<int32_t>& token_ids,
                                 const Tokenizer& tokenizer) {
  // Reject a negative first token before FastTokenizer materializes its vocab.
  if (token_ids.empty() || token_ids.front() < 0) {
    return false;
  }
  const int64_t vocab_size = static_cast<int64_t>(tokenizer.vocab_size());
  return vocab_size > 0 &&
         !util::find_out_of_vocab_token(token_ids, vocab_size).has_value();
}

// Extracts the final prompt from a single message, concatenating its text
// contents in order and skipping non-text (image/video/audio) contents.
//
// The offline "prompt as-is" contract expects the caller to hand in exactly
// one message whose text is the final prompt already assembled with the
// chat template (images may ride along as non-text contents). Multi-turn
// conversations must go through the chat template path instead; joining
// their texts would silently mash the roles together, so any other message
// shape returns std::nullopt and fails the request.
std::optional<std::string> join_message_texts(
    const std::vector<Message>& messages) {
  if (messages.size() != 1) {
    return std::nullopt;
  }
  const auto& message = messages.front();
  if (auto text = std::get_if<std::string>(&message.content)) {
    return *text;
  }
  if (auto contents = std::get_if<MMContentVec>(&message.content)) {
    std::string prompt;
    for (const auto& content : *contents) {
      if (content.type == "text") {
        prompt += content.text;
      }
    }
    return prompt;
  }
  return std::nullopt;
}

// Throws std::invalid_argument describing the violation when messages do not
// satisfy the offline "prompt as-is" contract (see join_message_texts).
// Offline-only: raised on the caller thread so pybind surfaces it to the
// Python caller at the call site, instead of returning an empty prompt that
// is hard to trace.
[[noreturn]] void throw_prompt_as_is_error(
    const std::vector<Message>& messages) {
  std::string roles;
  for (const auto& message : messages) {
    if (!roles.empty()) {
      roles += ", ";
    }
    roles += message.role;
  }
  throw std::invalid_argument(
      "use_prompt_as_is expects exactly 1 message holding the final prompt "
      "(images allowed as non-text contents), got " +
      std::to_string(messages.size()) + " messages [" + roles +
      "]; apply the chat template for multi-turn conversations");
}

}  // namespace

VLMRequestFactory::VLMRequestFactory(MultimodalProcessorBase* processor,
                                     ChatTemplate* chat_template,
                                     const Tokenizer* tokenizer,
                                     const ModelArgs* model_args,
                                     const Options* options,
                                     RateLimiter* rate_limiter,
                                     OutputsFunc rpc_response_handler)
    : rpc_response_handler_(std::move(rpc_response_handler)),
      processor_(processor),
      chat_template_(chat_template),
      tokenizer_(tokenizer),
      model_args_(model_args),
      options_(options),
      rate_limiter_(rate_limiter) {
  CHECK(processor_ != nullptr);
  CHECK(chat_template_ != nullptr);
  CHECK(tokenizer_ != nullptr);
  CHECK(model_args_ != nullptr);
  CHECK(options_ != nullptr);
  CHECK(rate_limiter_ != nullptr);
  defer_media_processing_ =
      options_->enable_disagg_pd() &&
      options_->instance_role() == InstanceRole::PREFILL &&
      !options_->enable_offline_inference();
  if (defer_media_processing_) {
    LOG(INFO) << "Prepared media decode backend="
              << MultimodalConfig::get_instance().media_backend();
  }
  structured_output_ = std::make_unique<StructuredOutputCompiler>(
      *tokenizer_, *model_args_, *options_);
  int64_t proc_cache_items = options_->max_processor_cache_items();
  if (proc_cache_items <= 0) {
    const char* env_pc = std::getenv("XLLM_VLM_DEFAULT_PROCESSOR_CACHE_ITEMS");
    if (env_pc != nullptr && env_pc[0] != '\0') {
      proc_cache_items = std::strtoll(env_pc, nullptr, 10);
    }
  }
  if (proc_cache_items > 0) {
    dataurl_cache_ = std::make_unique<ProcessorCache>(proc_cache_items);
    LOG(INFO) << "V41_W5B_PROCESSOR_CACHE_ACTIVE items=" << proc_cache_items;
  }
  CHECK(!options_->enable_service_routing() || rpc_response_handler_);
}

Status VLMRequestFactory::preprocess(PreparedMultimodalInput& input) const {
  if (input.media.empty()) {
    if (!input.prompt || !input.metadata.hold<MMItemVec>() ||
        input.metadata.size() == 0) {
      return {StatusCode::INVALID_ARGUMENT,
              "Prompt expansion requires preprocessed metadata."};
    }
  } else {
    // Only locally derived layouts may satisfy a raw-media preprocess request.
    input.metadata = MMData();
    std::vector<Message> messages;
    messages.emplace_back("user", std::move(input.media));
    Status status =
        defer_media_processing_ && input.prompt
            ? processor_->process_mm_metadata(
                  messages, std::move(input.payload), input.metadata)
            : process_media(messages, std::move(input.payload), input.metadata);
    if (!status.ok()) {
      return status;
    }
  }
  if (input.prompt && !processor_->process_prompt(
                          *input.prompt, input.metadata, input.token_ids)) {
    return {StatusCode::INVALID_ARGUMENT, "Failed to process prompt."};
  }
  return {};
}

Status VLMRequestFactory::prepare_media(const std::vector<Message>& messages,
                                        const std::optional<XXH3Key>& media_key,
                                        MMData& mm_data) const {
  if (!media_key) {
    return process_media(messages, BinaryPayload(), mm_data);
  }
  const XXH3Key& key = *media_key;
  if (processor_->lookup_processed(key, mm_data)) {
    return {};
  }
  Status status = process_media(messages, BinaryPayload(), mm_data);
  if (!status.ok()) {
    return status;
  }
  if (!mm_data.hold<MMItemVec>() || mm_data.size() != 1 ||
      !(mm_data.items<MMItemVec>().front().state().schedule_data().key ==
        key)) {
    return {StatusCode::INVALID_ARGUMENT,
            "Encoder media hash does not match the preprocessed media"};
  }
  return {};
}

Status VLMRequestFactory::process_media(const std::vector<Message>& messages,
                                        BinaryPayload payload,
                                        MMData& mm_data) const {
  if (dataurl_cache_ == nullptr) {
    return processor_->process_mm_input(messages, std::move(payload), mm_data);
  }

  const auto& mm_cfg = MultimodalConfig::get_instance();
  // Keep strict per-request pixel budget enforcement intact when tests or
  // callers configure a tiny decode request budget.
  if (mm_cfg.image_decode_request_mib() > 0 &&
      mm_cfg.image_decode_request_mib() < 64) {
    return processor_->process_mm_input(messages, std::move(payload), mm_data);
  }

  struct MissSlot {
    size_t flat_idx = 0;
    std::optional<XXH3Key> url_key;
  };

  Timer media_timer;
  std::vector<const MMContent*> flat_items;
  std::vector<size_t> hashable_indices;
  uint64_t total_est_image_bytes = 0;
  bool has_uuid_item = false;

  for (const auto& message : messages) {
    const auto* mmc = std::get_if<MMContentVec>(&message.content);
    if (mmc == nullptr) {
      continue;
    }
    for (const auto& item : *mmc) {
      if (item.type == "text") {
        continue;
      }
      if (item.uuid.has_value()) {
        has_uuid_item = true;
      }
      const size_t flat_idx = flat_items.size();
      flat_items.push_back(&item);
      if ((item.type == "image" || item.type == "image_url") &&
          !item.binary.has_value() && !item.uuid.has_value()) {
        const std::string& url = item.image_url.url;
        if (url.compare(0, 10, "data:image") == 0) {
          const size_t b64_pos = url.find(";base64,");
          if (b64_pos != std::string::npos) {
            const uint64_t b64_len =
                static_cast<uint64_t>(url.size() - (b64_pos + 8));
            total_est_image_bytes += (b64_len * 3 + 3) / 4;
            hashable_indices.push_back(flat_idx);
          }
        }
      }
    }
  }

  const size_t total_mm_items = flat_items.size();
  if (total_mm_items == 0) {
    return {};
  }
  if (has_uuid_item || hashable_indices.empty()) {
    return processor_->process_mm_input(messages, std::move(payload), mm_data);
  }
  const uint64_t img_req_limit_bytes =
      mm_cfg.image_encoded_request_mib() > 0
          ? static_cast<uint64_t>(mm_cfg.image_encoded_request_mib()) *
                1024ULL * 1024ULL
          : UINT64_MAX;
  const uint64_t media_req_limit_bytes =
      mm_cfg.media_encoded_request_mib() > 0
          ? static_cast<uint64_t>(mm_cfg.media_encoded_request_mib()) *
                1024ULL * 1024ULL
          : UINT64_MAX;
  if (total_est_image_bytes > img_req_limit_bytes ||
      total_est_image_bytes > media_req_limit_bytes) {
    return processor_->process_mm_input(messages, std::move(payload), mm_data);
  }

  // Mix active image decode/preprocessing config into the XXH3 seed so
  // config changes never serve stale cached tensors.
  struct DataUrlCfgFingerprint {
    std::array<uint8_t, 3> bg;
    uint8_t media_backend;
    int32_t image_encoded_max_mib;
    int64_t image_decode_max_pixels;
    uint64_t mm_args_hash;
  };
  const DataUrlCfgFingerprint cfg_fp{
      mm_cfg.image_background(),
      static_cast<uint8_t>(mm_cfg.media_backend_type()),
      mm_cfg.image_encoded_max_mib(),
      mm_cfg.image_decode_max_pixels(),
      XXH3_64bits(mm_cfg.mm_args().data(), mm_cfg.mm_args().size()),
  };
  const uint64_t cfg_seed = XXH3_64bits(&cfg_fp, sizeof(cfg_fp));
  auto hash_data_url = [cfg_seed](const std::string& url) -> XXH3Key {
    const XXH128_hash_t h =
        XXH3_128bits_withSeed(url.data(), url.size(), cfg_seed);
    XXH3Key key;
    std::memcpy(key.data, &h, sizeof(h));
    return key;
  };

  std::vector<std::optional<XXH3Key>> computed_keys(total_mm_items);
  if (hashable_indices.size() >= 2) {
    static ThreadPool kUrlHashPool(16, /*cpu_binding=*/false, "VlmUrlHash");
    BlockingCounter counter(static_cast<int32_t>(hashable_indices.size() - 1));
    for (size_t k = 1; k < hashable_indices.size(); ++k) {
      const size_t idx = hashable_indices[k];
      kUrlHashPool.schedule([&, idx]() {
        computed_keys[idx] = hash_data_url(flat_items[idx]->image_url.url);
        counter.decrement_count();
      });
    }
    computed_keys[hashable_indices[0]] =
        hash_data_url(flat_items[hashable_indices[0]]->image_url.url);
    counter.wait();
  } else {
    for (size_t idx : hashable_indices) {
      computed_keys[idx] = hash_data_url(flat_items[idx]->image_url.url);
    }
  }

  std::vector<std::optional<MMDataItem>> hits;
  hits.reserve(total_mm_items);
  std::vector<MissSlot> miss_slots;
  MMContentVec miss_mmc;
  size_t cache_hit_count = 0;

  for (size_t flat_idx = 0; flat_idx < total_mm_items; ++flat_idx) {
    const MMContent& item = *flat_items[flat_idx];
    if (computed_keys[flat_idx].has_value()) {
      const XXH3Key& url_key = *computed_keys[flat_idx];
      std::optional<MMDataItem> cached = dataurl_cache_->lookup(url_key);
      if (cached.has_value()) {
        MULTI_COUNTER_ADD_2_LABELS(
            mm_cache_lookups_total, "processor", "hit", 1);
        hits.emplace_back(std::move(cached));
        ++cache_hit_count;
        continue;
      }
      hits.emplace_back(std::nullopt);
      miss_slots.emplace_back(MissSlot{flat_idx, url_key});
      miss_mmc.emplace_back(item);
    } else {
      hits.emplace_back(std::nullopt);
      miss_slots.emplace_back(MissSlot{flat_idx, std::nullopt});
      miss_mmc.emplace_back(item);
    }
  }

  if (!miss_mmc.empty()) {
    std::vector<Message> miss_messages;
    miss_messages.reserve(1);
    miss_messages.emplace_back("user", std::move(miss_mmc));
    MMData miss_data;
    Status miss_status = processor_->process_mm_input(
        miss_messages, std::move(payload), miss_data);
    if (!miss_status.ok()) {
      return miss_status;
    }
    if (miss_data.hold<MMItemVec>() &&
        miss_data.items<MMItemVec>().size() == miss_slots.size()) {
      auto& produced_items = miss_data.items<MMItemVec>();
      for (size_t i = 0; i < miss_slots.size(); ++i) {
        if (miss_slots[i].url_key.has_value() &&
            !produced_items[i].is_embedded()) {
          dataurl_cache_->insert(*miss_slots[i].url_key, produced_items[i]);
        }
        hits[miss_slots[i].flat_idx] = std::move(produced_items[i]);
      }
    } else if (miss_slots.size() == total_mm_items) {
      mm_data = std::move(miss_data);
      return {};
    } else {
      return {StatusCode::INVALID_ARGUMENT,
              "Multimodal processor returned mismatched item count."};
    }
  } else {
    HISTOGRAM_OBSERVE(
        mm_transfer_latency_milliseconds,
        static_cast<int64_t>(media_timer.elapsed_milliseconds()));
    MULTI_COUNTER_ADD(mm_input_stage_failures_total, "transfer", 0);
    HISTOGRAM_OBSERVE(mm_processor_latency_milliseconds, 0);
    MULTI_COUNTER_ADD(mm_input_stage_failures_total, "processor", 0);
  }

  static const int vlm_stage_prof = []() {
    const char* e = std::getenv("XLLM_VLM_STAGE_PROFILE");
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
  }();
  if (vlm_stage_prof > 0) {
    LOG_FIRST_N(INFO, 40) << "VLM_PROF_MEDIA total=" << total_mm_items
                          << " hits=" << cache_hit_count
                          << " misses=" << miss_slots.size()
                          << " total_ms=" << media_timer.elapsed_milliseconds();
  }

  uint32_t full_type = MMType::NONE;
  MMItemVec full_items;
  full_items.reserve(total_mm_items);
  for (auto& hit : hits) {
    CHECK(hit.has_value());
    full_type |= hit->modalities();
    full_items.emplace_back(std::move(*hit));
  }
  mm_data.set(full_type, std::move(full_items));
  return {};
}

Status VLMRequestFactory::process_prepared_input(PreparedMultimodalInput& input,
                                                 std::optional<Call*> call,
                                                 MMData& mm_data) const {
  const auto interrupted = [&]() {
    return call.has_value() && *call != nullptr && (*call)->is_disconnected();
  };
  const Status cancelled{StatusCode::CANCELLED, "Image request cancelled"};
  if (interrupted()) {
    return cancelled;
  }

  const auto process = [&]() -> Status {
    // Only a raw prompt can be expanded again using the local processor.
    // Legacy pretokenized images still use the supplied grid below.
    const MMItemVec* prepared = nullptr;
    if (defer_media_processing_ && input.prompt) {
      if (!input.metadata.hold<MMItemVec>() ||
          input.metadata.size() != input.media.size()) {
        return {StatusCode::INVALID_ARGUMENT, "Prepared media/source mismatch"};
      }
      prepared = &input.metadata.items<MMItemVec>();
    }
    std::vector<Message> messages;
    messages.emplace_back("user", std::move(input.media));
    Timer timer;
    Status media_status = processor_->process_mm_input(
        messages, std::move(input.payload), mm_data, prepared);
    if (prepared && media_status.ok()) {
      VLOG(2) << "Prepared media restore_us= "
              << static_cast<int64_t>(timer.elapsed_microseconds());
    }
    if (!media_status.ok()) {
      return media_status;
    }
    if (input.prompt) {
      std::vector<int32_t> tokens;
      if (!processor_->process_prompt(*input.prompt, mm_data, tokens) ||
          tokens != input.token_ids) {
        return {StatusCode::INVALID_ARGUMENT, "Prepared media tokens changed"};
      }
    }
    if (!mm_data.hold<MMItemVec>() || !input.metadata.hold<MMItemVec>() ||
        mm_data.size() != input.metadata.size()) {
      return {StatusCode::INVALID_ARGUMENT, "Prepared media count changed"};
    }
    const auto& expected_items = input.metadata.items<MMItemVec>();
    for (size_t index = 0; index < mm_data.size(); ++index) {
      const auto& item = mm_data.items<MMItemVec>()[index];
      const auto& expected = expected_items[index];
      if (item.type() != expected.type() ||
          item.state().schedule_data().key !=
              expected.state().schedule_data().key) {
        return {StatusCode::INVALID_ARGUMENT,
                "Local media key differs from prepared metadata"};
      }
      if (!input.prompt) {
        const auto grid = item.get<torch::Tensor>("image_grid_thw");
        const auto expected_grid =
            expected.get<torch::Tensor>("image_grid_thw");
        if (!grid || !expected_grid || !torch::equal(*grid, *expected_grid)) {
          return {StatusCode::INVALID_ARGUMENT,
                  "Local processed image grid differs from prepared metadata"};
        }
      }
    }
    if (!input.prompt &&
        !processor_->bind_prompt_tokens(input.token_ids, mm_data)) {
      return {StatusCode::INVALID_ARGUMENT,
              "Failed to bind authoritative image tokens"};
    }
    for (size_t index = 0; index < mm_data.size(); ++index) {
      const auto& state = mm_data.items<MMItemVec>()[index].state();
      const auto& expected = expected_items[index].state();
      if (state.token_pos().offset != expected.token_pos().offset ||
          state.token_pos().length != expected.token_pos().length ||
          state.mm_token_num() != expected.mm_token_num()) {
        return {StatusCode::INVALID_ARGUMENT, "Prepared media spans changed"};
      }
    }
    return {};
  };
  Status status = process();
  return interrupted() ? cancelled : status;
}

std::shared_ptr<Request> VLMRequestFactory::create_request(
    PreparedMultimodalInput input,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback) {
  ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });
  const bool remote_pd_prefill =
      options_->enable_disagg_pd() &&
      options_->instance_role() == InstanceRole::PREFILL &&
      !sp.decode_address.empty();
  const bool receives_embeddings =
      has_remote_embeddings(input.embedding_receive);
  // Serving Preprocess does not make a Decode instance a prompt consumer.
  const bool aggregated = !options_->enable_disagg_pd() &&
                          options_->instance_role() == InstanceRole::DEFAULT;
  if (!options_->enable_service_routing() ||
      (!remote_pd_prefill && !aggregated)) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        "Multimodal prompts require a remote VLM Prefill "
                        "or an aggregated VLM instance",
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  if (receives_embeddings) {
    if (sp.service_request_id.empty()) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Embedding sources require a service request ID",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    rate_limit_guard.dismiss();
    return build_request({},
                         std::move(input.token_ids),
                         std::move(input.metadata),
                         std::move(input.embedding_receive),
                         sp,
                         call,
                         std::move(callback),
                         /*generation_mode=*/std::nullopt);
  }

  MMData mm_data;
  Status status = process_prepared_input(input, call, mm_data);
  if (!status.ok()) {
    callback(
        {std::move(status), sp.service_request_id, sp.source_xservice_addr});
    return nullptr;
  }
  rate_limit_guard.dismiss();
  return build_request(std::move(input.prompt).value_or(std::string{}),
                       std::move(input.token_ids),
                       std::move(mm_data),
                       EmbeddingReceiveRequest{},
                       sp,
                       call,
                       std::move(callback),
                       /*generation_mode=*/std::nullopt);
}

bool VLMRequestFactory::apply_json_object_grammar(
    RequestState& req_state,
    const RequestParams& sp,
    std::optional<ChatTemplateGenerationMode> generation_mode,
    const OutputCallback& callback) {
  bool reasoning_enabled = false;
  if (generation_mode == ChatTemplateGenerationMode::REASONING) {
    reasoning_enabled = true;
  } else if (generation_mode == ChatTemplateGenerationMode::CHAT) {
    reasoning_enabled = false;
  } else {
    // Multimodal chat templates such as Qwen3-VL do not end the rendered
    // prompt with a think marker, so the generation mode is unknown. Fall
    // back to the request's thinking switch, mirroring the no-mode path.
    reasoning_enabled = thinking_mode::is_enabled(
        sp.chat_template_kwargs,
        ModelConfig::get_instance().reasoning_parser());
  }
  return structured_output_->apply_json_object_grammar(
      req_state, sp, reasoning_enabled, callback);
}

std::shared_ptr<Request> VLMRequestFactory::create_request(
    std::string prompt,
    MMData mm_data,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback,
    std::optional<ChatTemplateGenerationMode> generation_mode) {
  return create_request_from_prompt(std::move(prompt),
                                    std::move(mm_data),
                                    sp,
                                    call,
                                    std::move(callback),
                                    generation_mode);
}

std::shared_ptr<Request> VLMRequestFactory::create_request_from_prompt(
    std::string prompt,
    MMData mm_data,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback,
    std::optional<ChatTemplateGenerationMode> generation_mode) {
  // Guard the rate-limit slot acquired at the service entry. build_request
  // installs its own guard, so we dismiss ours before forwarding.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  std::vector<int32_t> prompt_tokens;
  std::optional<double> encode_ms;
  if (sp.prompt_tokens) {
    // Tokens are authoritative only for text. Media must carry typed spans or
    // pass through the processor so its mRoPE and embedding metadata agree.
    if (mm_data.valid() ||
        !has_valid_pretokenized_text(*sp.prompt_tokens, *tokenizer_)) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Invalid pretokenized VLM text input",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    if (!processor_->bind_prompt_tokens(*sp.prompt_tokens, mm_data)) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Unbound media marker in pretokenized VLM text input",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    prompt_tokens = *sp.prompt_tokens;
  } else {
    if (prompt.empty() && mm_data.empty()) {
      LOG(ERROR) << "Prompt and multimodal data cannot be both empty.";
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Prompt and multimodal data are both empty.",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    if (!processor_->process_prompt(
            prompt,
            mm_data,
            prompt_tokens,
            sp.trace_frontend() ? &encode_ms : nullptr)) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Failed to process prompt.",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
  }
  rate_limit_guard.dismiss();
  auto request = build_request(std::move(prompt),
                               std::move(prompt_tokens),
                               std::move(mm_data),
                               EmbeddingReceiveRequest{},
                               sp,
                               call,
                               std::move(callback),
                               generation_mode);
  if (request) {
    request->state().tokenizer_encode_ms = encode_ms;
  }
  return request;
}

std::shared_ptr<Request> VLMRequestFactory::build_request(
    std::string prompt,
    std::vector<int32_t> prompt_tokens,
    MMData mm_data,
    EmbeddingReceiveRequest embedding_receive,
    const RequestParams& sp,
    std::optional<Call*> call,
    OutputCallback callback,
    std::optional<ChatTemplateGenerationMode> generation_mode) {
  // Guard the rate-limit slot acquired at the service entry. Any early
  // return below releases it; success path dismisses right before Request
  // takes ownership.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  // Callers constructing RequestParams directly must obey the same query
  // admission contract.
  if (!sp.logprob_token_ids.empty() && !sp.verify_params(callback)) {
    return nullptr;
  }
  if (const auto error =
          query_vocab_error(sp.logprob_token_ids, model_args_->vocab_size())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        *error,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }
  // Reject queries unsupported by this instance's speculative configuration.
  if (const auto error = query_capability_error(
          sp.logprob_token_ids, options_->num_speculative_tokens())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        *error,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  // Only a template that explicitly rendered the reasoning phase may leave the
  // thinking region unconstrained. A multimodal template without a mode marker
  // keeps the previous plain-grammar compilation: guessing the phase from the
  // request switch here would change the constrained body of existing VLM
  // requests.
  const bool reasoning_for_compile =
      generation_mode == ChatTemplateGenerationMode::REASONING;
  std::shared_ptr<const CompiledXGrammar> xgrammar_constraint;
  GrammarSpec response_format_spec;
  if (!structured_output_->build_response_format_constraint(
          sp,
          reasoning_for_compile,
          callback,
          xgrammar_constraint,
          response_format_spec)) {
    return nullptr;
  }

  int32_t max_context_len = model_args_->max_position_embeddings();
#if defined(USE_MUSA)
  if (util::is_deepseek_v41_model_type(model_args_->model_type())) {
    constexpr int32_t kDsv41RopeMaxPos = 163840;
    max_context_len = std::min(max_context_len, kDsv41RopeMaxPos);
  }
#endif
  int32_t prompt_token_limit = max_context_len;
  if (!options_->enable_chunked_prefill()) {
    prompt_token_limit =
        std::min(prompt_token_limit, options_->max_tokens_per_batch());
  }
  if (prompt_tokens.size() >= static_cast<size_t>(prompt_token_limit)) {
    const ImagePromptStats stats = mm_data.image_prompt_stats();
    if (stats.image_count > 0) {
      const bool has_client_id = !sp.x_request_id.empty();
      LOG(ERROR) << "Prompt is too long: " << prompt_tokens.size()
                 << (has_client_id ? ", x-request-id: " : ", request_id: ")
                 << (has_client_id ? sp.x_request_id : sp.request_id) << stats;
    } else {
      LOG(ERROR) << "Prompt is too long: " << prompt_tokens.size();
    }
    callback({Status{StatusCode::INVALID_ARGUMENT,
                     "Prompt is too long",
                     FailureReason::PROMPT_TOO_LONG},
              sp.service_request_id,
              sp.source_xservice_addr});
    return nullptr;
  }

  uint32_t max_tokens = sp.max_tokens;
  if (max_tokens == 0) {
    const uint32_t kDefaultMaxTokens = 5120;
    max_tokens = kDefaultMaxTokens;
  }

  // allocate enough capacity for prompt tokens, max tokens, and speculative
  // tokens, TODO: add image token size as well.
  size_t capacity = prompt_tokens.size() + max_tokens +
                    options_->num_speculative_tokens() + /*bonus_token*/ 1;
  if (options_->enable_schedule_overlap()) {
    capacity += options_->num_speculative_tokens() + 1;
  }
  const size_t best_of = sp.best_of.value_or(sp.n);

  RequestSamplingParam sampling_param = sp.to_sampling_param(best_of);
  sampling_param.json_object = structured_output_->uses_builtin_json_object(sp);
  const bool json_object = sampling_param.json_object;
  // Model-aware complement to verify_params' 2000 cap: an oversized top-k
  // would throw inside the sampler and take the whole batch down with it.
  if (const auto error =
          sampling_param.top_logprobs_vocab_error(model_args_->vocab_size())) {
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        *error,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  std::optional<StoppingChecker> stopping_checker =
      build_stopping_checker(sp, max_tokens, max_context_len, callback);
  if (!stopping_checker.has_value()) {
    return nullptr;
  }

  // results cannot be streamed when best_of != n
  bool stream = sp.streaming;
  if (best_of != sp.n) {
    stream = false;
  }

  OutputsFunc batch_callback;
  if (options_->enable_service_routing()) {
    // Requests can outlive the factory while the scheduler drains responses.
    batch_callback = [handler = rpc_response_handler_](
                         const std::vector<RequestOutput>& outputs) {
      for (const auto& output : outputs) {
        output.log_request_status();
      }
      return handler(outputs);
    };
  }

  RequestState req_state(std::move(prompt),
                         std::move(prompt_tokens),
                         std::move(mm_data),
                         std::move(sampling_param),
                         std::move(stopping_checker.value()),
                         capacity,
                         sp.n,
                         best_of,
                         sp.logprobs,
                         stream,
                         sp.echo,
                         sp.skip_special_tokens,
                         options_->enable_schedule_overlap(),
                         callback,
                         batch_callback,
                         /*decode_address=*/sp.decode_address,
                         call);
  req_state.include_stop_str_in_output = sp.include_stop_str_in_output;
  req_state.publish_usage = sp.publish_usage;
  req_state.scheduler_param = sp.to_scheduler_param();
  req_state.timing = sp.timing;
  req_state.prefill_attempt_seq = sp.prefill_attempt_seq;
  req_state.speculative_metrics = sp.speculative_metrics;
  if (json_object &&
      !apply_json_object_grammar(req_state, sp, generation_mode, callback)) {
    return nullptr;
  }
  structured_output_->attach_xgrammar_constraint(
      req_state,
      std::move(xgrammar_constraint),
      std::move(response_format_spec));
  // Keep the VLM path on the same split contract as the text factory: only a
  // compiled XGrammar constraint with a rendered reasoning phase arms split.
  const bool xgrammar_constrained = req_state.xgrammar_constraint != nullptr;
  if (xgrammar_constrained && reasoning_for_compile) {
    req_state.split_reasoning_body = true;
    req_state.json_reasoning_enabled = true;
    const std::string* marker =
        DetectorRegistry::get_instance().think_end_token(
            ModelConfig::get_instance().reasoning_parser());
    if (marker != nullptr) {
      req_state.split_reasoning_end_marker = *marker;
    }
  }
  req_state.embedding_receive = std::move(embedding_receive);

  rate_limit_guard.dismiss();
  // add one sequence, rest will be added by scheduler
  return std::make_shared<Request>(sp.request_id,
                                   sp.x_request_id,
                                   sp.x_request_time,
                                   std::move(req_state),
                                   sp.service_request_id,
                                   sp.source_xservice_addr,
                                   rate_limiter_,
                                   sp.observation);
}

std::optional<StoppingChecker> VLMRequestFactory::build_stopping_checker(
    const RequestParams& sp,
    uint32_t max_tokens,
    int32_t max_context_len,
    const OutputCallback& callback) {
  std::unordered_set<int32_t> stop_tokens;
  if (sp.stop_token_ids.has_value()) {
    const auto& stop_token_ids = sp.stop_token_ids.value();
    stop_tokens.insert(stop_token_ids.begin(), stop_token_ids.end());
  } else if (!sp.ignore_eos) {
    stop_tokens = model_args_->stop_token_ids();
  }
  std::vector<std::vector<int32_t>> stop_sequences;
  if (sp.stop.has_value()) {
    for (const auto& s : sp.stop.value()) {
      std::vector<int32_t> tmp_tokens;
      if (!tokenizer_->encode(s, &tmp_tokens)) {
        CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                            "Failed to encode stop sequence",
                            sp.service_request_id,
                            sp.source_xservice_addr);
        LOG(ERROR) << "Failed to encode stop sequence: " << s;
        return std::nullopt;
      }
      stop_sequences.push_back(std::move(tmp_tokens));
    }
  }

  return StoppingChecker(max_tokens,
                         max_context_len,
                         model_args_->eos_token_id(),
                         sp.ignore_eos,
                         std::move(stop_tokens),
                         std::move(stop_sequences));
}

std::shared_ptr<Request> VLMRequestFactory::create_request(
    std::vector<Message> messages,
    const RequestParams& sp,
    BinaryPayload payload,
    std::optional<Call*> call,
    OutputCallback callback,
    bool use_prompt_as_is) {
  return create_request_from_messages(std::move(messages),
                                      sp,
                                      std::move(payload),
                                      call,
                                      std::move(callback),
                                      use_prompt_as_is);
}

std::shared_ptr<EncodeRequest> VLMRequestFactory::create_encode_request(
    EncodeInput input,
    Call* call,
    EncodeRequest::Callback callback) {
  // Guard the rate-limit slot acquired at the service entry until the request
  // takes it over.
  ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });
  const auto fail = [&callback](Status status) {
    callback(EncoderResult{.status = std::move(status)});
  };

  MMData mm_data;
  Status media_status = prepare_media(input.messages, input.media_key, mm_data);
  if (!media_status.ok()) {
    fail(std::move(media_status));
    return nullptr;
  }
  if (!mm_data.hold<MMItemVec>() || mm_data.size() != 1) {
    fail({StatusCode::INVALID_ARGUMENT,
          "Encoder input must contain one multimodal item"});
    return nullptr;
  }
  MMDataItem& item = mm_data.items<MMItemVec>().front();
  item.mutable_state().mutable_mm_item_index() = input.mm_item_index;
  item.mutable_state().trace = input.trace;
  const int64_t cost = item.state().mm_token_num();

  rate_limit_guard.dismiss();
  return std::make_shared<EncodeRequest>(
      EncodeRequestState{.item = std::move(mm_data),
                         .request_uid = std::move(input.request_uid),
                         .cost = cost,
                         .call = call,
                         .rate_limiter = rate_limiter_},
      std::move(callback));
}

std::shared_ptr<Request> VLMRequestFactory::create_request_from_messages(
    std::vector<Message> messages,
    const RequestParams& sp,
    BinaryPayload payload,
    std::optional<Call*> call,
    OutputCallback callback,
    bool use_prompt_as_is) {
  // Guard the rate-limit slot acquired at the service entry. The next hop
  // (create_request(prompt, ...)) installs its own guard, so we dismiss ours
  // before forwarding.
  xllm::ScopeGuard rate_limit_guard(
      [this] { rate_limiter_->decrease_one_request(); });

  Status arguments_status = validate_tool_call_arguments(messages);
  if (!arguments_status.ok()) {
    callback({std::move(arguments_status),
              sp.service_request_id,
              sp.source_xservice_addr});
    return nullptr;
  }

  const bool has_mm_content =
      std::any_of(messages.begin(), messages.end(), [](const Message& message) {
        return message.has_mm_content();
      });
  if (sp.prompt_tokens) {
    if (has_mm_content || !payload.empty()) {
      CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                          "Pretokenized VLM text cannot include legacy media",
                          sp.service_request_id,
                          sp.source_xservice_addr);
      return nullptr;
    }
    rate_limit_guard.dismiss();
    return create_request_from_prompt("",
                                      {},
                                      sp,
                                      call,
                                      std::move(callback),
                                      /*generation_mode=*/std::nullopt);
  }
  MMData mm_data;
  std::future<Status> media_future;
  std::optional<Status> media_status;
  if (has_mm_content && !use_prompt_as_is) {
    static ThreadPool front_media_pool(/*num_threads=*/8,
                                       /*cpu_binding=*/false,
                                       /*name=*/"VLMFrontMedia");
    auto media_prom = std::make_shared<std::promise<Status>>();
    media_future = media_prom->get_future();
    auto payload_ptr = std::make_shared<BinaryPayload>(std::move(payload));
    front_media_pool.schedule(
        [this, &messages, &mm_data, payload_ptr, media_prom]() {
          try {
            media_prom->set_value(
                process_media(messages, std::move(*payload_ptr), mm_data));
          } catch (...) {
            media_prom->set_exception(std::current_exception());
          }
        });
  } else {
    media_status = process_media(messages, std::move(payload), mm_data);
    if (!media_status->ok()) {
      callback({std::move(*media_status),
                sp.service_request_id,
                sp.source_xservice_addr});
      return nullptr;
    }
  }
  ScopeGuard media_wait_guard([&media_future] {
    if (media_future.valid()) {
      media_future.wait();
    }
  });

  std::optional<std::string> prompt;
  std::optional<ChatTemplateGenerationMode> generation_mode;
  std::optional<double> template_elapsed_seconds;
  std::optional<double> render_ms;
  if (use_prompt_as_is) {
    // The request hands in a final prompt that is already assembled with
    // the chat template; reuse it as-is to avoid double assembly.
    VLOG(1) << "Offline request: use the prompt as-is, skip chat template "
               "application.";
    prompt = join_message_texts(messages);
    if (!prompt.has_value()) {
      // Loud failure for direct callers; the request entry validates the
      // shape earlier, so this only fires on a missed contract violation.
      throw_prompt_as_is_error(messages);
    }
  } else {
    const auto template_start = std::chrono::steady_clock::now();
    // Server-side template context for audio models (audio_token_id set):
    // the CTC region follows --use_ctc, so the rendered prompt and the
    // embedding injection cannot disagree. A request kwarg of the same name
    // is overridden on purpose.
    nlohmann::json chat_template_kwargs = sp.chat_template_kwargs;
    if (model_args_->audio_token_id() != 0) {
      chat_template_kwargs["use_ctc"] =
          MultimodalConfig::get_instance().use_ctc();
    }
    // Render with the generation mode so structured-output constraints can
    // pick the reasoning or plain grammar variant, mirroring the LLM path.
    RequestPhaseTimer render(sp.trace_frontend());
    const std::optional<ChatTemplateRenderResult> render_result =
        chat_template_->apply_with_generation_mode(
            messages, sp.tools, chat_template_kwargs);
    if (render.enabled()) {
      render_ms = render.mark_us() / 1000.0;
    }
    if (render_result.has_value()) {
      prompt = render_result->prompt;
      generation_mode = render_result->generation_mode;
    }
    template_elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      template_start)
            .count();
  }
  if (media_future.valid() && media_future.wait_for(std::chrono::seconds(0)) ==
                                  std::future_status::ready) {
    media_status = media_future.get();
  }
  if (media_future.valid() && prompt.has_value() && processor_ != nullptr) {
    const size_t max_prewarm_bytes =
        std::min<size_t>(4 * 1024 * 1024,
                         static_cast<size_t>(std::max<int32_t>(
                             1, model_args_->max_position_embeddings())) *
                             8);
    if (prompt->size() <= max_prewarm_bytes) {
      processor_->prewarm_prompt_segments(*prompt);
    }
  }
  if (media_future.valid()) {
    media_status = media_future.get();
  }
  if (!media_status->ok()) {
    callback({std::move(*media_status),
              sp.service_request_id,
              sp.source_xservice_addr});
    return nullptr;
  }
  if (template_elapsed_seconds.has_value()) {
    COUNTER_ADD(chat_template_latency_seconds, *template_elapsed_seconds);
  }
  if (!prompt.has_value()) {
    std::string error_message = "Failed to construct prompt from messages";
    LOG(ERROR) << error_message;
    CALLBACK_WITH_ERROR(StatusCode::INVALID_ARGUMENT,
                        error_message,
                        sp.service_request_id,
                        sp.source_xservice_addr);
    return nullptr;
  }

  rate_limit_guard.dismiss();
  auto request = create_request_from_prompt(std::move(*prompt),
                                            std::move(mm_data),
                                            sp,
                                            call,
                                            std::move(callback),
                                            generation_mode);
  if (request && render_ms) {
    request->state().record_template_render(*render_ms);
  }
  return request;
}

}  // namespace xllm
