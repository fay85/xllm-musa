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

#include "core/framework/speculative/embedding_cache.h"

#include <glog/logging.h>

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#if defined(USE_MUSA)
#include "core/kernels/musa/musa_ops_api.h"
#endif
#include "util/tensor_helper.h"

namespace xllm {

namespace {
#if defined(USE_MUSA)
bool supports_batched_clone_embeddings(const torch::Tensor& embeddings,
                                       int32_t num_ids) {
  return num_ids > 1 && embeddings.dim() == 3 &&
         embeddings.device().type() == torch::kPrivateUse1;
}

bool try_clone_embeddings(const torch::Tensor& accepted_embeddings,
                          const std::vector<int32_t>& accepted_lens,
                          bool retain_replay_span,
                          std::vector<torch::Tensor>& per_slot_out) {
  return kernel::musa::try_clone_target_embeddings(
      accepted_embeddings, accepted_lens, retain_replay_span, per_slot_out);
}
#else
bool supports_batched_clone_embeddings(const torch::Tensor& embeddings,
                                       int32_t num_ids) {
  (void)embeddings;
  (void)num_ids;
  return false;
}

bool try_clone_embeddings(const torch::Tensor& accepted_embeddings,
                          const std::vector<int32_t>& accepted_lens,
                          bool retain_replay_span,
                          std::vector<torch::Tensor>& per_slot_out) {
  (void)accepted_embeddings;
  (void)accepted_lens;
  (void)retain_replay_span;
  (void)per_slot_out;
  return false;
}
#endif
}  // namespace

EmbeddingCache::EmbeddingCache(int32_t total_nums, bool retain_replay_span)
    : retain_replay_span_(retain_replay_span) {
  CHECK_GT(total_nums, 0) << "No embeddings to allocate";
  decode_tails_.resize(total_nums);
}

torch::Tensor EmbeddingCache::write_prefill_target_context(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids,
    const torch::Tensor& next_tokens,
    const torch::Tensor& embeddings,
    const torch::Tensor& selected_token_idxes,
    const torch::Tensor& target_positions) {
  CHECK(next_tokens.defined()) << "prefill target tokens are undefined";
  CHECK(embeddings.defined()) << "prefill target embeddings are undefined";
  CHECK_EQ(next_tokens.dim(), 1) << "prefill target tokens should be [batch]";
  CHECK_EQ(embeddings.dim(), 2)
      << "prefill target embeddings should be [batch, hidden]";
  CHECK_EQ(next_tokens.size(0), static_cast<int64_t>(ids.size()))
      << "prefill target token count mismatch";
  CHECK(request_ids.empty() || request_ids.size() == ids.size())
      << "prefill target request id count mismatch";

  torch::Tensor target_embeddings = embeddings;
  if (target_embeddings.size(0) != static_cast<int64_t>(ids.size())) {
    CHECK(selected_token_idxes.defined())
        << "prefill target embedding selection index is undefined";
    CHECK_EQ(selected_token_idxes.numel(), static_cast<int64_t>(ids.size()))
        << "prefill target embedding selection count mismatch";
    torch::Tensor embedding_idxes = selected_token_idxes.to(
        torch::dtype(torch::kLong).device(target_embeddings.device()));
    target_embeddings =
        target_embeddings.index_select(/*dim=*/0, embedding_idxes);
  }
  torch::Tensor selected_positions;
  if (retain_replay_span_ && target_positions.defined() &&
      target_positions.dim() == 2) {
    CHECK_EQ(target_positions.size(0), 3);
    selected_positions = target_positions;
    if (selected_positions.size(1) != static_cast<int64_t>(ids.size())) {
      CHECK(selected_token_idxes.defined());
      torch::Tensor position_idxes = selected_token_idxes.to(
          torch::dtype(torch::kLong).device(selected_positions.device()));
      selected_positions =
          selected_positions.index_select(/*dim=*/1, position_idxes);
    }
    CHECK_EQ(selected_positions.size(1), static_cast<int64_t>(ids.size()));
    selected_positions = selected_positions.to(
        torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU));
  }

  const torch::Tensor next_tokens_cpu =
      to_cpu_contiguous(next_tokens, /*dtype=*/torch::kInt64);
  const int64_t* next_tokens_data = next_tokens_cpu.const_data_ptr<int64_t>();
  const int32_t num_ids = static_cast<int32_t>(ids.size());
  for (int32_t i = 0; i < num_ids; ++i) {
    const int64_t token = next_tokens_data[i];
    CHECK_GE(token, 0) << "prefill target token should be valid";
    CHECK_LE(token, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
        << "prefill target token overflow";

    DecodeState state;
    state.valid = true;
    if (!request_ids.empty()) {
      state.request_id = request_ids[i];
    }
    state.token_id = static_cast<int32_t>(token);
    state.embedding = clone_contiguous_detached_tensor(
        target_embeddings.select(/*dim=*/0, i));
    if (retain_replay_span_) {
      state.replay_token_ids = {state.token_id};
      state.replay_embeddings = state.embedding.unsqueeze(0);
      if (selected_positions.defined()) {
        state.replay_mrope_positions =
            selected_positions.select(1, i).unsqueeze(1).contiguous().clone();
      }
    }

    DecodeState& tail = mutable_tail(ids[i]);
    tail = std::move(state);
  }
  return target_embeddings;
}

void EmbeddingCache::write_mtp_bootstrap_context(
    int32_t embedding_id,
    const std::string& request_id,
    int32_t token_id,
    const torch::Tensor& embedding,
    const torch::Tensor& target_position) {
  CHECK(embedding.defined()) << "MTP bootstrap embedding is undefined";
  CHECK_GE(token_id, 0) << "MTP bootstrap token should be valid";

  DecodeState& tail = mutable_tail(embedding_id);
  if (tail.valid && !request_id.empty() && tail.request_id == request_id) {
    return;
  }

  DecodeState state;
  state.valid = true;
  state.request_id = request_id;
  state.token_id = token_id;
  state.embedding = clone_contiguous_detached_tensor(embedding);
  if (retain_replay_span_) {
    state.replay_token_ids = {state.token_id};
    state.replay_embeddings = state.embedding.unsqueeze(0);
    if (target_position.defined() && target_position.dim() == 1 &&
        target_position.numel() == 3) {
      state.replay_mrope_positions = target_position
                                         .to(torch::TensorOptions()
                                                 .dtype(torch::kInt32)
                                                 .device(torch::kCPU))
                                         .reshape({3, 1})
                                         .contiguous()
                                         .clone();
    }
  }

  tail = std::move(state);
}

void EmbeddingCache::write_target_context(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids,
    const torch::Tensor& accepted_tokens,
    const torch::Tensor& accepted_embeddings) {
  CHECK(accepted_tokens.defined()) << "accepted target tokens are undefined";
  CHECK(accepted_embeddings.defined())
      << "accepted target embeddings are undefined";
  CHECK_EQ(accepted_tokens.dim(), 2)
      << "accepted target tokens should be [batch, width]";
  CHECK_EQ(accepted_embeddings.dim(), 3)
      << "accepted target embeddings should be [batch, width, hidden]";
  CHECK_EQ(accepted_tokens.size(0), static_cast<int64_t>(ids.size()))
      << "accepted token batch mismatch";
  CHECK(request_ids.empty() || request_ids.size() == ids.size())
      << "accepted request id count mismatch";
  CHECK_EQ(accepted_embeddings.size(0), static_cast<int64_t>(ids.size()))
      << "accepted embedding batch mismatch";
  CHECK_EQ(accepted_tokens.size(1), accepted_embeddings.size(1))
      << "accepted token/embedding width mismatch";

  const torch::Tensor accepted_tokens_cpu =
      to_cpu_contiguous(accepted_tokens, /*dtype=*/torch::kInt64);
  const int64_t* accepted_tokens_data =
      accepted_tokens_cpu.const_data_ptr<int64_t>();
  const int32_t num_ids = static_cast<int32_t>(ids.size());
  const int32_t token_width =
      static_cast<int32_t>(accepted_tokens_cpu.size(/*dim=*/1));
  const auto parse_accepted = [&](int32_t i) -> std::pair<int32_t, int32_t> {
    int32_t accepted_len = 0;
    int32_t last_token_id = -1;
    const int64_t row_offset = static_cast<int64_t>(i) * token_width;
    for (int32_t j = 0; j < token_width; ++j) {
      const int64_t token = accepted_tokens_data[row_offset + j];
      if (token < 0) {
        break;
      }
      CHECK_LE(token, static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
          << "accepted token overflow";
      last_token_id = static_cast<int32_t>(token);
      ++accepted_len;
    }
    CHECK_GT(accepted_len, 0)
        << "each sequence must have at least one accepted target token";
    return {accepted_len, last_token_id};
  };
  const auto write_state = [&](int32_t i,
                               int32_t accepted_len,
                               int32_t last_token_id,
                               torch::Tensor precloned_slot) {
    const int64_t row_offset = static_cast<int64_t>(i) * token_width;
    const int32_t last_idx = accepted_len - 1;
    DecodeState state;
    state.valid = true;
    if (!request_ids.empty()) {
      state.request_id = request_ids[i];
    }
    state.token_id = last_token_id;
    state.position_offset = last_idx;
    if (retain_replay_span_) {
      state.replay_token_ids.assign(
          accepted_tokens_data + row_offset,
          accepted_tokens_data + row_offset + accepted_len);
      state.replay_embeddings =
          precloned_slot.defined()
              ? std::move(precloned_slot)
              : clone_contiguous_detached_tensor(
                    accepted_embeddings.select(/*dim=*/0, i)
                        .narrow(0, 0, accepted_len));
      state.embedding = state.replay_embeddings.select(0, last_idx);
    } else {
      state.embedding = precloned_slot.defined()
                            ? std::move(precloned_slot)
                            : clone_contiguous_detached_tensor(
                                  accepted_embeddings.select(/*dim=*/0, i)
                                      .select(/*dim=*/0, last_idx));
    }
    DecodeState& tail = mutable_tail(ids[i]);
    tail = std::move(state);
  };

  if (!supports_batched_clone_embeddings(accepted_embeddings, num_ids)) {
    for (int32_t i = 0; i < num_ids; ++i) {
      const auto [accepted_len, last_token_id] = parse_accepted(i);
      write_state(i, accepted_len, last_token_id, {});
    }
    return;
  }

  std::vector<int32_t> accepted_lens(static_cast<size_t>(num_ids), 0);
  std::vector<int32_t> last_token_ids(static_cast<size_t>(num_ids), -1);
  for (int32_t i = 0; i < num_ids; ++i) {
    const auto [accepted_len, last_token_id] = parse_accepted(i);
    accepted_lens[static_cast<size_t>(i)] = accepted_len;
    last_token_ids[static_cast<size_t>(i)] = last_token_id;
  }
  std::vector<torch::Tensor> per_slot_clones;
  const bool cloned = try_clone_embeddings(
      accepted_embeddings, accepted_lens, retain_replay_span_, per_slot_clones);
  for (int32_t i = 0; i < num_ids; ++i) {
    write_state(i,
                accepted_lens[static_cast<size_t>(i)],
                last_token_ids[static_cast<size_t>(i)],
                cloned ? std::move(per_slot_clones[static_cast<size_t>(i)])
                       : torch::Tensor{});
  }
}

void EmbeddingCache::set_placeholder(
    const torch::Tensor& embedding_placeholder) {
  embedding_placeholder_ = embedding_placeholder;
}

const torch::Tensor& EmbeddingCache::embedding_placeholder() const {
  return embedding_placeholder_;
}

std::vector<EmbeddingCache::DecodeState> EmbeddingCache::read_decode_states(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids) const {
  CHECK(!ids.empty()) << "decode ids should not be empty";
  const bool match_request = !request_ids.empty();
  CHECK(!match_request || request_ids.size() == ids.size())
      << "decode request id count mismatch";
  std::vector<DecodeState> states;
  states.reserve(ids.size());
  for (int32_t i = 0; i < static_cast<int32_t>(ids.size()); ++i) {
    const int32_t id = ids[i];
    const auto& state = get_tail(id);
    if (state.valid && (!match_request || state.request_id == request_ids[i])) {
      states.push_back(state);
    } else {
      states.emplace_back().token_id = 0;
    }
  }
  return states;
}

std::vector<int32_t> EmbeddingCache::read_accepted_prefix_lengths(
    const std::vector<int32_t>& ids,
    const std::vector<std::string>& request_ids,
    int32_t max_accepted_tokens) const {
  CHECK(!ids.empty()) << "decode ids should not be empty";
  CHECK(request_ids.empty() || request_ids.size() == ids.size())
      << "embedding_id / request_id count mismatch";
  CHECK_GT(max_accepted_tokens, 0)
      << "speculative checkpoint capacity must be positive";
  std::vector<int32_t> accepted_prefix_lengths;
  accepted_prefix_lengths.reserve(ids.size());
  for (int32_t i = 0; i < static_cast<int32_t>(ids.size()); ++i) {
    const DecodeState& state = get_tail(ids[i]);
    int32_t accepted_length = 1;
    if (state.valid &&
        (request_ids.empty() || state.request_id == request_ids[i])) {
      accepted_length = state.position_offset + 1;
    }
    CHECK_LE(accepted_length, max_accepted_tokens)
        << "accepted prefix length exceeds speculative checkpoint capacity, "
        << "accepted_length=" << accepted_length
        << ", checkpoint_capacity=" << max_accepted_tokens;
    accepted_prefix_lengths.emplace_back(accepted_length);
  }
  return accepted_prefix_lengths;
}

void EmbeddingCache::clear(const std::vector<int32_t>& ids) {
  for (int32_t id : ids) {
    DecodeState& tail = mutable_tail(id);
    tail = DecodeState();
  }
}

EmbeddingCache::DecodeState& EmbeddingCache::mutable_tail(
    int32_t embedding_id) {
  CHECK_GE(embedding_id, 0);
  CHECK_LT(static_cast<size_t>(embedding_id), decode_tails_.size());
  return decode_tails_[embedding_id];
}

const EmbeddingCache::DecodeState& EmbeddingCache::get_tail(
    int32_t embedding_id) const {
  CHECK_GE(embedding_id, 0);
  CHECK_LT(static_cast<size_t>(embedding_id), decode_tails_.size());
  return decode_tails_[embedding_id];
}

}  // namespace xllm
