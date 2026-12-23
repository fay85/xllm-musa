/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/multimodal/mm_data_item.h"

namespace xllm {

enum class SamplingMode : int8_t { GREEDY, RANDOM, MIXED };
// Validate vector and protobuf ranges before copying or allocating query data.
template <typename TokenIds>
std::optional<std::string> query_token_ids_error(const TokenIds& ids) {
  if (ids.size() > 256) {
    return "logprob_token_ids must contain at most 256 IDs";
  }
  std::unordered_set<int32_t> unique_ids;
  for (int32_t id : ids) {
    if (id < 0 || !unique_ids.insert(id).second) {
      return "logprob_token_ids must be nonnegative and unique";
    }
  }
  return std::nullopt;
}

// Keep request constraints separate from local model compatibility checks.
inline std::optional<std::pair<std::string, std::string>> query_request_error(
    bool stream,
    int64_t max_tokens,
    int64_t n,
    int64_t best_of,
    int64_t beam_width = 0,
    int64_t return_sequences = 0) {
  if (stream) {
    return std::make_pair("stream", "logprob_token_ids requires stream=false");
  }
  if (max_tokens != 1) {
    return std::make_pair("max_tokens",
                          "logprob_token_ids requires max_tokens=1");
  }
  if (beam_width > 1 || return_sequences > 1) {
    return std::make_pair("beam_width",
                          "logprob_token_ids does not support beam search");
  }
  if (n != 1) {
    return std::make_pair("n", "logprob_token_ids requires n=1");
  }
  if (best_of < 0 || best_of > 1) {
    return std::make_pair("best_of", "logprob_token_ids requires best_of<=1");
  }
  return std::nullopt;
}

// Vocabulary bounds are a property of the request itself: no retry against a
// different engine instance can turn an out-of-range ID into a valid one.
template <typename TokenIds>
std::optional<std::string> query_vocab_error(const TokenIds& ids,
                                             int64_t vocab_size) {
  if (ids.empty()) {
    return std::nullopt;
  }
  for (int32_t id : ids) {
    if (vocab_size <= 0 || id < 0 || id >= vocab_size) {
      return "logprob_token_ids contains an out-of-vocabulary ID: " +
             std::to_string(id);
    }
  }
  return std::nullopt;
}

// Token logprob queries do not support speculative decoding.
// Reject unsupported requests permanently to avoid repeated retries.
template <typename TokenIds>
std::optional<std::string> query_capability_error(const TokenIds& ids,
                                                  int64_t speculative_tokens) {
  if (ids.empty()) {
    return std::nullopt;
  }
  if (speculative_tokens > 0) {
    return "logprob_token_ids is not supported with speculative decoding";
  }
  return std::nullopt;
}

struct RequestSamplingParam {
  float frequency_penalty = 0.0;
  float presence_penalty = 0.0;
  float repetition_penalty = 1.0;
  float temperature = 0.0;
  float top_p = 1.0;
  int64_t top_k = -1;
  bool logprobs = false;
  int64_t top_logprobs = 0;
  std::vector<int32_t> logprob_token_ids;
  bool do_sample = false;
  bool is_embeddings = false;
  bool json_object = false;
  int32_t beam_width = 0;
  int32_t num_return_sequences = 0;

  // Turns on beam search with the given width and enforces what the beam
  // machinery needs. Both the on-device BeamSearcher kernel and the host-side
  // SequencesGroup::process_beam_search() pick the next beams from the
  // sampler's top-k candidates, and the sampler produces exactly top_logprobs
  // of them per sequence (the batch takes max(top_logprobs) as its top-k). So
  // logprobs must be on, and top_logprobs must be at least beam_width: the
  // search starts from a single sequence, so with fewer candidates the first
  // step can only fan out to top_logprobs beams and the lower-ranked initial
  // candidates are discarded for good, yielding a narrower search than asked
  // for. A smaller explicit value is therefore raised to the width (the client
  // still receives at least the logprob count it requested); an unset one is
  // derived from it, matching the RequestParams-level default. Every factory
  // that enables beam search goes through here so the invariant lives in one
  // place. Out-of-range counts are rejected up front by
  // RequestParams::verify_params. A width <= 1 just records the value (no beam
  // search).
  void enable_beam_search(int32_t width) {
    beam_width = width;
    if (beam_width > 1) {
      logprobs = true;
      top_logprobs =
          std::max<int64_t>(top_logprobs, static_cast<int64_t>(beam_width));
    }
  }

  // Whenever logprobs are on, the sampler runs topk(top_logprobs) over the
  // vocabulary, and torch::topk throws for k > vocab. The batch uses
  // max(top_logprobs) across its requests, so a single oversized request would
  // take down every request in the batch. RequestParams::verify_params only
  // knows the model-agnostic 2000 cap; this is the model-aware check for the
  // factories, which know the vocabulary. Returns an error message when the
  // effective top-k exceeds it, std::nullopt when it fits or the vocabulary is
  // unknown (vocab_size <= 0). Call after enable_beam_search so the beam-raised
  // value is what gets checked.
  std::optional<std::string> top_logprobs_vocab_error(
      int64_t vocab_size) const {
    if (!logprobs || vocab_size <= 0 || top_logprobs <= vocab_size) {
      return std::nullopt;
    }
    std::string error = "top_logprobs (" + std::to_string(top_logprobs) + ")";
    if (beam_width > 1 && top_logprobs == static_cast<int64_t>(beam_width)) {
      // The value came from beam_width (unset or smaller top_logprobs was
      // raised to the width), so point the client at the field it actually set.
      error = "beam_width (" + std::to_string(beam_width) + ")";
    }
    return error + " must not exceed the model vocabulary size (" +
           std::to_string(vocab_size) + ")";
  }
};

struct SamplingSelection {
  torch::Tensor selected_token_idxes;
  torch::Tensor sample_idxes;
  torch::Tensor do_sample;
  SamplingMode sampling_mode = SamplingMode::GREEDY;
};

struct SamplingDistribution {
  // Worker-local execution policy; requests do not select this optimization.
  bool use_top_p_gather = false;
  torch::Tensor temperatures;
  torch::Tensor top_p;
  torch::Tensor top_k;
  // Host-cached top_k bounds for zero-sync fast fused sampling dispatch.
  int64_t max_top_k = -1;
  bool all_valid_small_topk = false;
};

struct SamplingPenalties {
  torch::Tensor frequency_penalties;
  torch::Tensor presence_penalties;
  torch::Tensor repetition_penalties;
  torch::Tensor unique_token_ids;
  torch::Tensor unique_token_counts;
  torch::Tensor unique_token_ids_lens;
  // Master-assigned GPU penalty table slots [num_seqs] Int32
  // (-1 = unpenalized) and one-shot init mask [num_seqs] UInt8.
  torch::Tensor penalty_slot_ids;
  torch::Tensor penalty_init_mask;
};

struct SamplingConstraints {
  torch::Tensor filter_mask;
  torch::Tensor filter_bitmask;
};

struct SamplingOutput {
  bool logprobs = false;
  bool is_embeddings = false;
  torch::Tensor logprob_token_ids;
  int64_t max_top_logprobs = 0;
  torch::Tensor acc_logprob;
  int32_t num_return_sequences = 0;
  bool use_beam_search = false;
};

class SamplingParameters final : public SamplingSelection,
                                 public SamplingDistribution,
                                 public SamplingPenalties,
                                 public SamplingConstraints,
                                 public SamplingOutput {
 public:
  void init(const std::vector<const RequestSamplingParam*>& req_sampling_params,
            const std::vector<int32_t>& selected_token_idxes,
            const std::vector<int32_t>& sample_idxes,
            const std::vector<std::vector<int64_t>>& unique_token_ids_vec,
            const std::vector<std::vector<int32_t>>& unique_token_counts_vec,
            const std::vector<int32_t>& unique_token_lens_vec,
            const std::vector<torch::Tensor>& filter_mask_rows = {},
            const std::vector<int32_t>& penalty_slot_ids_vec = {},
            const std::vector<uint8_t>& penalty_init_mask_vec = {});

  SamplingParameters to(const torch::Device& device,
                        torch::ScalarType dtype) const;

  // concat two SamplingParameters into one
  void concat(const SamplingParameters& param);
};

struct SpeculativeTokenStats {
  int64_t accepted_tokens = 0;
  int64_t proposed_tokens = 0;
};

struct SampleOutput {
  // [num_seq, ...] LongTensor
  torch::Tensor next_tokens;

  // [num_seq, ...] FloatTensor
  torch::Tensor draft_logits;

  // [num_seq, ...] FloatTensor
  torch::Tensor logprobs;

  // [num_seq, ..., top_k] FloatTensor
  torch::Tensor top_logprobs;
  // [num_seq, ..., top_k] LongTensor
  torch::Tensor top_tokens;

  // Independent raw-model queries, padded with -1 IDs by sampling row.
  torch::Tensor queried_token_ids;
  torch::Tensor queried_token_logprobs;

  // [num_seq, ..., embed_dim] FloatTensor
  torch::Tensor embeddings;

  // Per-sequence selected target hidden states for speculative decoding. Under
  // context parallelism the prefill `embeddings` above holds the full LOCAL
  // hidden shard (rows = local token count) for the draft input_embedding,
  // whose rows cannot be indexed by the CP all-gather-space selected indices.
  // This field carries the already-gathered per-sequence hidden (rows =
  // num_seq) produced by the LmHead, so the embedding cache can store it
  // directly without re-selecting. Only set on the CP target prefill path.
  torch::Tensor selected_embeddings;

  std::vector<std::vector<torch::Tensor>> mm_embeddings;
  std::vector<SpeculativeTokenStats> speculative_token_stats;

  // Multimodal side outputs indexed by batch position; an empty dict means
  // the sequence has none this step.
  std::vector<MMDict> mm_dict_vec;
};

}  // namespace xllm
