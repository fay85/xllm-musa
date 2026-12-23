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

#include "sequence.h"

#include <absl/strings/escaping.h>
#include <absl/strings/match.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/common/global_flags.h"
#include "core/common/metrics.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/xgrammar_machine.h"
#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/embedding_output.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/framework/observability/request_phase_timer.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/util/log_field.h"
#include "core/util/slice.h"
#include "core/util/tensor_helper.h"
#include "core/util/verbose_trace_logger.h"

namespace xllm {

namespace {
constexpr char kEmptyLogprobsFinishReason[] = "empty_logprobs";
constexpr uint32_t kSuffixHashSize = 32768u;
constexpr uint32_t kSuffixHashMask = kSuffixHashSize - 1u;
constexpr size_t kSuffixRecentWindow = 2048;
constexpr int32_t kSuffixOldMinMatch = 4;

struct SuffixCandidate final {
  int32_t token_id = -1;
  int32_t first_pos = -1;
  int32_t votes = 0;
};

uint32_t hash_trigram(int32_t tok_a, int32_t tok_b, int32_t tok_c) {
  uint64_t hash_val = static_cast<uint64_t>(static_cast<uint32_t>(tok_a)) *
                      0x9e3779b97f4a7c15ULL;
  hash_val ^= static_cast<uint64_t>(static_cast<uint32_t>(tok_b)) *
              0xbf58476d1ce4e5b9ULL;
  hash_val ^= static_cast<uint64_t>(static_cast<uint32_t>(tok_c)) *
              0x94d049bb133111ebULL;
  return static_cast<uint32_t>((hash_val ^ (hash_val >> 32)) & kSuffixHashMask);
}

void record_candidate_vote(SuffixCandidate* cands,
                           int32_t* num_cands,
                           int32_t next_tok,
                           int32_t match_pos) {
  for (int32_t cand_idx = 0; cand_idx < *num_cands; ++cand_idx) {
    if (cands[cand_idx].token_id == next_tok) {
      ++cands[cand_idx].votes;
      return;
    }
  }
  if (*num_cands < 8) {
    cands[(*num_cands)++] = SuffixCandidate{next_tok, match_pos, 1};
  }
}

uint64_t next_host_kv_sequence_id() {
  if (KVCacheConfig::get_instance().decode_dsa_host_memory_gb() == 0) {
    return 0;
  }
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

PenaltySlotAllocator& PenaltySlotAllocator::instance() {
  static PenaltySlotAllocator inst;
  return inst;
}

uint64_t PenaltySlotAllocator::next_seq_uid() {
  static std::atomic<uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

PenaltySlotAllocator::Allocation PenaltySlotAllocator::acquire_or_reuse(
    uint64_t seq_uid,
    int32_t current_slot,
    bool table_synced,
    const uint64_t* protected_uids,
    size_t num_protected) {
  std::lock_guard<std::mutex> lock(mu_);
  const uint64_t now = ++tick_;
  if (current_slot >= 0 && current_slot < kMaxSlots &&
      owner_uid_[static_cast<size_t>(current_slot)] == seq_uid) {
    last_use_tick_[static_cast<size_t>(current_slot)] = now;
    return Allocation{current_slot, !table_synced};
  }
  for (int32_t i = 0; i < kMaxSlots; ++i) {
    if (owner_uid_[static_cast<size_t>(i)] == 0) {
      owner_uid_[static_cast<size_t>(i)] = seq_uid;
      last_use_tick_[static_cast<size_t>(i)] = now;
      return Allocation{i, true};
    }
  }
  auto is_protected = [&](uint64_t uid) {
    for (size_t k = 0; k < num_protected; ++k) {
      if (protected_uids[k] == uid) {
        return true;
      }
    }
    return false;
  };
  int32_t victim = -1;
  uint64_t oldest_tick = UINT64_MAX;
  for (int32_t i = 0; i < kMaxSlots; ++i) {
    const uint64_t uid = owner_uid_[static_cast<size_t>(i)];
    if (is_protected(uid)) {
      continue;
    }
    if (last_use_tick_[static_cast<size_t>(i)] < oldest_tick) {
      oldest_tick = last_use_tick_[static_cast<size_t>(i)];
      victim = i;
    }
  }
  if (victim >= 0) {
    owner_uid_[static_cast<size_t>(victim)] = seq_uid;
    last_use_tick_[static_cast<size_t>(victim)] = now;
    return Allocation{victim, true};
  }
  return Allocation{-1, false};
}

void PenaltySlotAllocator::release(int32_t slot_id, uint64_t seq_uid) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slot_id >= 0 && slot_id < kMaxSlots &&
      owner_uid_[static_cast<size_t>(slot_id)] == seq_uid) {
    owner_uid_[static_cast<size_t>(slot_id)] = 0;
    last_use_tick_[static_cast<size_t>(slot_id)] = 0;
  }
}

Sequence::Sequence(size_t index,
                   const std::vector<int32_t>& prompt_token_ids,
                   torch::Tensor input_embedding,
                   const MMData& mm_data,
                   const IncrementalDecoder& decoder,
                   const SequenceParams& seq_params)
    : index_(index),
      instance_id_(next_host_kv_sequence_id()),
      mm_data_(mm_data),
      latest_generate_time_(absl::Now()),
      sequence_params_(seq_params),
      decoder_(std::move(decoder)),
      stream_output_token_offset_(decoder_.output_offset()) {
  if (sequence_params_.request_failure_state == nullptr) {
    sequence_params_.request_failure_state =
        std::make_shared<RequestFailureState>();
  }
  constraint_machine_ =
      sequence_params_.constraint_machine != nullptr
          ? sequence_params_.constraint_machine
          : wrap_builtin_machine(sequence_params_.json_object_grammar);
  if (constraint_machine_ != nullptr &&
      dynamic_cast<const BuiltinJsonConstraintMachine*>(
          constraint_machine_.get()) != nullptr) {
    // Only the builtin machine produces a JsonObjectGrammarState payload; the
    // xgrammar machine's state lives in xgrammar_state_ below, and asking it
    // for a JsonObjectGrammarState would trip the payload-type CHECK.
    json_object_state_ =
        constraint_machine_
            ->initial_state(sequence_params_.json_reasoning_enabled)
            .shared<JsonObjectGrammarState>();
  }
  if (sequence_params_.xgrammar_constraint != nullptr) {
    // Pass the machine's cached grammar id so constructing the per-sequence
    // matcher does not re-serialize the grammar on every new sequence. Use
    // the interface, not a dynamic_cast (whose typeinfo is absent in
    // non-XGrammar builds). The machine must exist: the factory CHECKs that
    // a compiled xgrammar constraint always comes with one, so a null here
    // is a wiring error that must fail loudly, not dereference.
    CHECK(constraint_machine_ != nullptr)
        << "an xgrammar constraint requires its state machine";
    xgrammar_state_ =
        std::make_unique<XGrammarState>(*sequence_params_.xgrammar_constraint,
                                        constraint_machine_->grammar_id());
  }
  if (sequence_params_.split_reasoning_body) {
    // The end marker is non-empty exactly when the composed grammar wraps a
    // thinking phase (the factory resolves it only then); an empty marker
    // degrades the splitter to fail-closed body-only passthrough.
    reasoning_splitter_ =
        ReasoningSplitter(sequence_params_.split_reasoning_end_marker,
                          !sequence_params_.split_reasoning_end_marker.empty());
  }
  CHECK(!prompt_token_ids.empty()) << "empty prompt token ids";
  auto capacity = sequence_params_.seq_capacity;
  CHECK_GT(capacity, prompt_token_ids.size()) << "capacity too small";

  num_prompt_tokens_ = prompt_token_ids.size();
  volatile_num_prompt_tokens_ = num_prompt_tokens_;

  // Build the token buffer in a single allocation: memcpy the prompt in, then
  // zero-fill only the generation tail (capacity - n). The previous
  // resize(capacity) + per-token store loop zero-initialized every slot and
  // then overwrote the first n one at a time -- two O(n) passes where one
  // memcpy suffices. The resulting state is identical: size() == capacity, the
  // first n slots hold the prompt, the rest are 0.
  tokens_.reserve(capacity);
  tokens_.assign(prompt_token_ids.begin(), prompt_token_ids.end());
  tokens_.resize(capacity);
  num_tokens_ = num_prompt_tokens_;

  // init logprob state. Only allocate the per-position buffers when they will
  // actually be read. The beam readers (SequencesGroup::process_beam_search and
  // Batch::process_beam_search_output) index both the logprob and top-k buffers
  // by token position, so a beam request must have them allocated. The request
  // factories already force logprobs/top_logprobs on for beam
  // (RequestSamplingParam::enable_beam_search); tying the allocation to
  // beam_width itself as well keeps the readers' requirement enforced where the
  // buffers are created, independent of any upstream normalization. best_of>n
  // forces logprobs on upstream, so it is already covered.
  const bool is_beam_search = sequence_params_.sampling_param->beam_width > 1;
  const bool enable_logprobs =
      sequence_params_.sampling_param->logprobs || is_beam_search;
  const bool enable_top_logprobs =
      sequence_params_.sampling_param->top_logprobs > 0 || is_beam_search;
  logprob_state_ = LogprobState(
      num_prompt_tokens_, capacity, enable_logprobs, enable_top_logprobs);

  if (sequence_params_.sampling_param->frequency_penalty != 0 ||
      sequence_params_.sampling_param->presence_penalty != 0 ||
      sequence_params_.sampling_param->repetition_penalty != 1) {
    need_unique_tokens_ = true;
  }

  // The prompt tokens were already copied into tokens_ above; only walk them
  // again to seed the unique-token map when a penalty actually needs it.
  if (need_unique_tokens_) {
    for (const auto token_id : prompt_token_ids) {
      token_to_count_map_[token_id] = 0;
    }
  }
  // need one token to padding even dont need token count
  token_to_count_map_[prompt_token_ids.back()] = 0;
  input_embedding_ = input_embedding;
  cur_generated_token_idx_ = num_prompt_tokens_;
}

Sequence::Sequence(const Sequence& other) : Sequence(other, other.index_) {}

Sequence::Sequence(const Sequence& other, size_t index)
    : index_(index),
      instance_id_(next_host_kv_sequence_id()),
      kv_state_(other.kv_state_),
      host_kv_state_(other.host_kv_state_),
      pending_host_restore_tokens_(other.pending_host_restore_tokens_),
      accepted_length_(other.accepted_length_),
      latest_generate_time_(other.latest_generate_time_),
      time_to_first_token_latency_seconds_(
          other.time_to_first_token_latency_seconds_),
      is_first_token_(other.is_first_token_),
      is_engram_history_restored_(other.is_engram_history_restored_),
      is_cache_block_for_prefill_(other.is_cache_block_for_prefill_),
      sequence_params_(other.sequence_params_),
      decoder_(other.decoder_),
      stream_output_token_offset_(other.stream_output_token_offset_),
      tokens_(other.tokens_),
      input_embedding_(other.input_embedding_),
      mm_data_(other.mm_data_),
      embedding_receive_state_(other.embedding_receive_state_),
      mrope_position_delta_(other.mrope_position_delta_),
      mrope_positions_(other.mrope_positions_),
      output_embedding_(other.output_embedding_),
      mtp_bootstrap_embedding_(other.mtp_bootstrap_embedding_),
      num_tokens_(other.num_tokens_),
      token_to_count_map_(other.token_to_count_map_),
      num_prompt_tokens_(other.num_prompt_tokens_),
      imported_output_tokens_(other.imported_output_tokens_),
      block_hashes_(other.block_hashes_),
      linear_prefix_checkpoint_(other.linear_prefix_checkpoint_),
      // Beam candidates diverge: copy the matcher state, never share it.
      json_object_state_(other.json_object_state_ == nullptr
                             ? nullptr
                             : std::make_shared<JsonObjectGrammarState>(
                                   *other.json_object_state_)),
      constraint_machine_(other.constraint_machine_),
      reasoning_splitter_(other.reasoning_splitter_),
      volatile_num_prompt_tokens_(other.volatile_num_prompt_tokens_),
      cache_allocation_mode_(other.cache_allocation_mode_),
      finished_(other.finished_),
      finish_status_invalidated_(other.finish_status_invalidated_),
      finish_reason_(other.finish_reason_),
      matched_stop_token_count_(other.matched_stop_token_count_),
      closed_(other.closed_),
      dp_rank_(other.dp_rank_),
      dp_rank_pinned_(other.dp_rank_pinned_),
      cur_generated_token_idx_(other.cur_generated_token_idx_),
      first_token_(other.first_token_),
      is_pre_scheduled_step_prefill_(other.is_pre_scheduled_step_prefill_),
      updated_since_last_beam_search_(other.updated_since_last_beam_search_),
      // A beam/best_of child shares the parent's step history up to the fork
      // point, so its scheduling count starts where the parent's was.
      num_scheduled_(other.num_scheduled()) {
  logprob_state_ = other.logprob_state_;
  mm_dict_ = other.mm_dict_;
  // A forked sequence (beam / best_of) shares the prompt KV prefix by
  // ref-counting those blocks, but its linear-state / embedding resource block
  // is private: drop the copied Embedding and Linear blocks so this sequence
  // allocates its own on the next allocate. Preserves the pre-map behavior
  // where the private slot was never copied by this constructor.
  // TODO: Linear-attention beam search is not supported yet. A beam child that
  // keeps its parent's KV progress must clone the parent's recurrent state into
  // its newly allocated private LINEAR slot before the next forward.
  kv_state_.erase_blocks(BlockType::EMBEDDING);
  kv_state_.erase_blocks(BlockType::LINEAR);
  host_kv_state_.erase_blocks(BlockType::EMBEDDING);
  host_kv_state_.erase_blocks(BlockType::LINEAR);
  if (other.should_collect_core_output_times()) {
    std::lock_guard<std::mutex> lock(other.core_output_marks_mutex_);
    core_output_marks_ = other.core_output_marks_;
  }
}

void Sequence::record_speculative_token_stats(
    uint64_t batch_id,
    const SpeculativeTokenStats& stats) {
  if (stats.proposed_tokens > 0 && step_history_) {
    step_history_->add_speculative_tokens(
        batch_id, stats.accepted_tokens, stats.proposed_tokens);
  }
  // Per-sequence totals first: the request-level object below is shared by
  // every sequence of the request, so it cannot answer "how much did this
  // sequence accept".
  speculative_accepted_tokens_.fetch_add(stats.accepted_tokens,
                                         std::memory_order_relaxed);
  speculative_proposed_tokens_.fetch_add(stats.proposed_tokens,
                                         std::memory_order_relaxed);
  if (sequence_params_.speculative_metrics != nullptr) {
    sequence_params_.speculative_metrics->record(stats);
  }
  if (sequence_params_.speculative_token_stats == nullptr) {
    return;
  }
  sequence_params_.speculative_token_stats->accepted_tokens +=
      stats.accepted_tokens;
  sequence_params_.speculative_token_stats->proposed_tokens +=
      stats.proposed_tokens;
}

// The first token will be only used in disagg pd mode.
void Sequence::record_first_token(const Token& token) {
  if (!::xllm::DisaggPDConfig::get_instance().enable_disagg_pd() ||
      !is_first_token_) {
    return;
  }
  RemoteToken t;
  t.token_id = token.id;
  if (token.logprob.has_value()) {
    t.token_logprob = token.logprob.value();
  }
  t.token_top_tokens = token.top_tokens;
  t.token_top_logprobs = token.top_logprobs;
  t.queried_token_ids = token.queried_token_ids;
  t.queried_token_logprobs = token.queried_token_logprobs;
  first_token_ = std::move(t);
}

void Sequence::update_query_logprobs(size_t index, const Token& token) {
  if (sequence_params_.sampling_param->logprob_token_ids.empty() ||
      token.id < 0) {
    return;
  }
  queried_token_index_ = index;
  queried_token_ids_ = token.queried_token_ids;
  queried_token_logprobs_ = token.queried_token_logprobs;
}

void Sequence::generate_query_logprobs(SequenceOutput& output) const {
  const auto& query_ids = sequence_params_.sampling_param->logprob_token_ids;
  if (query_ids.empty()) {
    return;
  }
  if (num_committed_generated_tokens() != 1 ||
      queried_token_index_ != std::optional<size_t>(num_prompt_tokens_)) {
    output.error_status = Status(
        StatusCode::UNKNOWN,
        "logprob_token_ids requires one generated token with query logprobs");
    return;
  }
  if (queried_token_ids_.size() != query_ids.size() ||
      queried_token_logprobs_.size() != query_ids.size()) {
    output.error_status =
        Status(StatusCode::UNKNOWN,
               "logprob_token_ids result count does not match the request");
    return;
  }
  if (!std::equal(
          query_ids.begin(), query_ids.end(), queried_token_ids_.begin())) {
    output.error_status =
        Status(StatusCode::UNKNOWN,
               "logprob_token_ids result order does not match the request");
    return;
  }
  output.queried_token_ids.assign(query_ids.begin(), query_ids.end());
  output.queried_token_logprobs = queried_token_logprobs_;
}

bool Sequence::try_commit_json_object_token(int32_t token_id,
                                            int64_t token_offset) {
  if (json_object_state_ == nullptr || token_id < 0) {
    return true;
  }
  ConstraintState live(json_object_state_, constraint_machine_);
  if (constraint_machine_->can_accept(live, token_id)) {
    CHECK(constraint_machine_->advance(live, token_id, HaltPolicy::IGNORE));
    return true;
  }

  const JsonObjectGrammarSnapshot snapshot = json_object_state_->snapshot();
  const bool is_overlap_commit = token_offset >= 0;
  if (is_overlap_commit) {
    const JsonObjectGrammar* grammar = json_object_state_->grammar();
    LOG(ERROR)
        << "MTP JSON grammar mismatch: token_offset=" << token_offset
        << ", request_id=" << request_id() << ", sequence_index=" << index_
        << ", output_row=-1"
        << ", token_id=" << token_id
        << ", committed_tokens=" << snapshot.token_ids.size()
        << ", state_fingerprint=" << json_object_state_->fingerprint()
        << ", allowed_tokens="
        << (grammar == nullptr
                ? 0
                : grammar->allowed_token_ids(*json_object_state_).size());
  } else {
    LOG(ERROR) << "JSON grammar commit mismatch: request_id=" << request_id()
               << ", sequence_index=" << index_
               << ", output_row=-1, token_offset=-1"
               << ", token_id=" << token_id
               << ", committed_tokens=" << snapshot.token_ids.size()
               << ", state_fingerprint=" << json_object_state_->fingerprint();
  }
  const std::string token_source =
      is_overlap_commit ? "accepted MTP token" : "generated token";
  fail(Status(StatusCode::UNKNOWN,
              token_source + " violates json_object grammar, token_id=" +
                  std::to_string(token_id)));
  return false;
}

bool Sequence::restore_json_object_state(
    const JsonObjectGrammarSnapshot& snapshot) {
  if (json_object_state_ == nullptr) {
    return true;
  }
  const JsonObjectGrammar* grammar = json_object_state_->grammar();
  // Every failure branch clears the live state first: a failed sequence must
  // not keep handing its stale matcher out through json_constraint_state()
  // while the request is being torn down.
  const auto fail_restore = [&](const std::string& detail,
                                const std::string& status) {
    json_object_state_.reset();
    LOG(ERROR) << detail << ": request_id=" << request_id()
               << ", sequence_index=" << index_;
    fail(Status(StatusCode::UNKNOWN, status));
    return false;
  };
  if (grammar == nullptr) {
    return fail_restore("cannot restore an uninitialized json_object grammar",
                        "cannot restore an uninitialized json_object grammar "
                        "state");
  }
  // A disabled snapshot legitimately means unconstrained, regardless of
  // backend - do not judge it by the restored state's validity.
  if (!snapshot.enabled) {
    json_object_state_.reset();
    return true;
  }
  // An enabled snapshot that restores to nothing is a real failure (the typed
  // extraction would otherwise trip the payload-type CHECK or a null deref).
  ConstraintState restored =
      constraint_machine_->restore(to_constraint_snapshot(snapshot));
  if (!restored.initialized()) {
    return fail_restore("JSON grammar restore returned an empty state",
                        "json_object grammar restore failed");
  }
  std::shared_ptr<JsonObjectGrammarState> restored_state =
      restored.shared<JsonObjectGrammarState>();
  if (!restored_state->is_valid()) {
    return fail_restore(
        "JSON grammar replay failed during beam state restoration "
        "(committed_tokens=" +
            std::to_string(snapshot.token_ids.size()) + ")",
        "beam candidate violates json_object grammar");
  }
  // The machine must wrap the same compiled grammar as the live state;
  // divergence would silently mix vocabularies across the restore. A
  // divergence is a data or wiring error, but it must fail the request
  // through the Status path like the other restore failures instead of
  // aborting the whole engine with a CHECK.
  if (restored_state->grammar() != grammar) {
    return fail_restore("JSON grammar restore diverged from the live grammar",
                        "json_object grammar restore diverged");
  }
  json_object_state_ = std::move(restored_state);
  return true;
}

void Sequence::prepare_mrope_text_suffix() {
  CHECK_EQ(num_generated_tokens(), 0u);
  CHECK_GT(kv_cache_tokens_num(), 0u);
  CHECK(mm_data_.hold<MMItemVec>());
  const size_t cached_tokens = kv_cache_tokens_num();
  for (const MMDataItem& item : mm_data_.items<MMItemVec>()) {
    const auto& span = item.state().token_pos();
    CHECK_GE(span.offset, 0);
    CHECK_GT(span.length, 0);
    CHECK_LE(static_cast<size_t>(span.offset) + span.length, cached_tokens);
  }
  // BatchInputBuilder slices [cached_tokens, num_tokens). Earlier positions
  // are never forwarded: the cached media cannot be recomputed without pixels.
  // Keep the existing full-prompt cache shape so PreparedForwardInput can use
  // its normal staged slicing and commit path without invoking a generator.
  set_mrope_positions(
      torch::arange(mrope_position_delta_,
                    mrope_position_delta_ + static_cast<int64_t>(num_tokens_),
                    torch::kInt32)
          .expand({3, -1}));
}

void Sequence::append_token(const Token& token) {
  CHECK_LT(num_tokens_, tokens_.size())
      << "exceed the token capacity of the sequence";
  CHECK(!finished_ && !error_status().has_value())
      << "cannot append token to a finished sequence";
  CHECK(kv_state_.kv_cache_tokens_num() > 0 && !is_chunked_prefill_stage())
      << "cannot append token to a prefill sequence";

  const int32_t token_id = static_cast<int32_t>(token.id);
  if (!try_commit_json_object_token(token_id, /*token_offset=*/-1)) {
    return;
  }
  if (xgrammar_state_ != nullptr && token_id >= 0 &&
      !xgrammar_state_->accept_token(token_id)) {
    LOG(ERROR) << "XGrammar token commit failed: request_id=" << request_id()
               << ", sequence_index=" << index_ << ", token_id=" << token_id;
    fail(Status(StatusCode::UNKNOWN,
                "Generated token violates XGrammar constraint, token_id=" +
                    std::to_string(token_id)));
    return;
  }

  // The real token was generated in function
  // `Sequence::update_last_step_token` when enable_schedule_overlap.
  // So here we only consider the case when we disable enable_schedule_overlap.
  if (!sequence_params_.enable_schedule_overlap) {
    // check if the token is the first token after the prompt
    is_first_token_ = num_tokens_ == num_prompt_tokens_;
  }
  record_first_token(token);

  // append the token id and update the token count
  const auto cur_idx = num_tokens_++;
  kv_state_.set_kv_cache_tokens_num(cur_idx);
  tokens_[cur_idx] = token_id;

  // skip update in enable_schedule_overlap
  if (sequence_params_.enable_schedule_overlap && token_id < 0) {
    finish_status_invalidated_ = true;
    return;
  }

  // A real token was committed (overlap-fake placeholders returned above).
  if (counts_as_generated_event(token_id)) {
    sequence_params_.request_timing->note_generated_token();
  }
  ++generated_tokens_since_latency_;
  if (need_unique_tokens_) {
    token_to_count_map_[token_id]++;
  }
  update_query_logprobs(cur_idx, token);
  // update logprobs if needed
  if (sequence_params_.sampling_param->logprobs) {
    logprob_state_.update_logprob(
        cur_idx, token, sequence_params_.sampling_param->top_logprobs);
  }

  // invalidate the finish status once a new token is appended
  finish_status_invalidated_ = true;
  updated_since_last_beam_search_ = true;
}

void Sequence::update_last_step_token(const Token& token, size_t token_offset) {
  CHECK(sequence_params_.enable_schedule_overlap)
      << "update_last_step_token should only be called when "
         "enable_schedule_overlap";
  if (error_status().has_value()) {
    return;
  }
  // A preempted sequence can still receive the previous overlap result after
  // its KV state was reset. The target token at offset zero remains valid
  // output, but additional MTP tokens have no committed recurrent state.
  if (token_offset > 0 && kv_state_.current_max_tokens_capacity() == 0) {
    return;
  }
  const int32_t token_id = static_cast<int32_t>(token.id);
  if (!try_commit_json_object_token(token_id,
                                    static_cast<int64_t>(token_offset))) {
    return;
  }
  // Mirror the json commit on the xgrammar matcher: the worker advances only
  // its forked copy, so the live matcher must be advanced here exactly once
  // (symmetric with append_token's xgrammar accept_token).
  if (xgrammar_state_ != nullptr && token_id >= 0 &&
      !xgrammar_state_->accept_token(token_id)) {
    LOG(ERROR) << "XGrammar overlap commit failed: request_id=" << request_id()
               << ", sequence_index=" << index_
               << ", token_offset=" << token_offset
               << ", token_id=" << token_id;
    fail(Status(
        StatusCode::UNKNOWN,
        "accepted overlap token violates XGrammar constraint, token_id=" +
            std::to_string(token_id)));
    return;
  }
  // check if the token is the first token
  is_first_token_ = cur_generated_token_idx_ == num_prompt_tokens_;
  record_first_token(token);

  // for mtp, currently only support multi-nodes task.
  if (token_offset > 0) {
    kv_state_.incr_kv_cache_tokens_num(1);
    num_tokens_++;
    // when enable speculative decoding, fake token id will be covered.
    tokens_[cur_generated_token_idx_ + 2] =
        tokens_[cur_generated_token_idx_ + 1];
    tokens_[cur_generated_token_idx_ + 1] = tokens_[cur_generated_token_idx_];
  }

  // A real token is committed here (one per call, including the extra accepted
  // MTP token when token_offset > 0); preempted MTP steps returned above.
  if (counts_as_generated_event(token_id)) {
    sequence_params_.request_timing->note_generated_token();
  }
  ++generated_tokens_since_latency_;

  tokens_[cur_generated_token_idx_] = token_id;
  // Overlap/MTP may rewrite tokens at decode positions; drop any cached block
  // hash from this position onward so it is recomputed when next needed.
  invalidate_block_hashes_from(cur_generated_token_idx_);
  if (need_unique_tokens_) {
    token_to_count_map_[token_id]++;
  }
  update_query_logprobs(cur_generated_token_idx_, token);
  // update logprobs if needed
  if (sequence_params_.sampling_param->logprobs) {
    logprob_state_.update_logprob(
        cur_generated_token_idx_,
        token,
        sequence_params_.sampling_param->top_logprobs);
  }
  ++cur_generated_token_idx_;
  set_accepted_length(token_offset);
  finish_status_invalidated_ = true;
  updated_since_last_beam_search_ = true;
}

void Sequence::update_token(size_t index, const Token& token) {
  // TODO: not record in non-disagg pd mode.
  record_first_token(token);

  const int32_t origin_token_id = tokens_[index];
  const int32_t token_id = static_cast<int32_t>(token.id);
  tokens_[index] = token_id;
  // A rewritten token invalidates the cached hash of its block and all
  // subsequent blocks; recompute lazily on the next block_hashes().
  invalidate_block_hashes_from(index);
  if (need_unique_tokens_) {
    --token_to_count_map_[origin_token_id];
    ++token_to_count_map_[token_id];
    invalidate_penalty_table();
  }
  update_query_logprobs(index, token);
  // update logprobs if needed
  if (sequence_params_.sampling_param->logprobs) {
    logprob_state_.update_logprob(
        index, token, sequence_params_.sampling_param->top_logprobs);
  }
  // logprobs_[index] = token.logprob;
  finish_status_invalidated_ = true;
}

torch::Tensor Sequence::generate_mm_embeddings_tags(
    const ModelArgs& model_args) const {
  const int32_t vision_start_token_id = model_args.vision_start_token_id();
  const int32_t vision_end_token_id = model_args.vision_end_token_id();
  const int32_t image_token_id = model_args.image_token_id();
  const int32_t video_token_id = model_args.video_token_id();

  std::vector<int64_t> modality_tags;
  modality_tags.reserve(num_prompt_tokens_);
  for (size_t index = 0; index < num_prompt_tokens_; ++index) {
    const int32_t token_id = tokens_[index];
    const bool is_vision_token =
        token_id == vision_start_token_id || token_id == vision_end_token_id ||
        token_id == image_token_id || token_id == video_token_id;
    modality_tags.emplace_back(is_vision_token ? 0 : 1);
  }
  return torch::tensor(modality_tags, torch::kInt64);
}

void Sequence::update_mm_embeddings(
    const std::vector<torch::Tensor>& mm_embeddings,
    OptionalModelArgsRef model_args) {
  // cannot update embeddings to a finished sequence
  if (finished_) {
    return;
  }
  output_mm_embeddings_ = mm_embeddings;
  if (model_args.has_value() && MultimodalConfig::get_instance()
                                    .enable_return_embedding_modality_tags()) {
    output_mm_embeddings_tags_ = generate_mm_embeddings_tags(model_args->get());
  }
  CHECK(sequence_params_.sampling_param->is_embeddings);
  // invalidate the finish status once a new token is appended
  finish_status_invalidated_ = false;
  finished_ = true;
  finish_reason_ = FinishReason::STOP;
}

void Sequence::update_embeddings(const torch::Tensor& embeddings) {
  // cannot update embeddings to a finished sequence
  if (finished_) {
    return;
  }
  if (embeddings.defined()) {
    output_embedding_ = embeddings;
  }
  if (sequence_params_.sampling_param->is_embeddings) {
    // invalidate the finish status once a new token is appended
    finish_status_invalidated_ = false;
    finished_ = true;
    finish_reason_ = FinishReason::STOP;
  } else {
    if (output_embedding_.dim() == 1) {
      output_embedding_ = output_embedding_.unsqueeze(0);
    }
  }
}

void Sequence::record_core_output_time(RequestTiming::TimePoint now) {
  if (!should_collect_core_output_times()) {
    return;
  }
  std::lock_guard<std::mutex> lock(core_output_marks_mutex_);
  const size_t token_end = num_valid_tokens();
  if (!core_output_marks_.empty() &&
      core_output_marks_.back().token_end == token_end) {
    return;
  }
  core_output_marks_.push_back({token_end, now});
}

void Sequence::update_mtp_bootstrap_embedding(const torch::Tensor& embedding) {
  if (embedding.defined()) {
    mtp_bootstrap_embedding_ = embedding.detach().clone();
  }
}

namespace {

// The first callback can span multiple tokens without emitting text.
bool trace_first_decode(size_t begin, size_t end, size_t prompt) {
  return begin <= prompt && end > prompt &&
         VerboseTraceLogger::get_instance().enabled();
}

void log_first_decode(RequestPhaseTimer& timer,
                      const Sequence& sequence,
                      std::optional<int64_t> lock_us,
                      int64_t lookup_us,
                      bool empty_delta) {
  if (!timer.enabled()) {
    return;
  }
  const auto decode_us = timer.mark_us();
  XLLM_VERBOSE_TRACE() << "event=stream_first_detokenize request_id="
                       << encode_log_field(sequence.request_id())
                       << " sequence=" << sequence.sample_sequence_slot()
                       << " marks_lock_us=" << lock_us.value_or(-1)
                       << " marks_lookup_us=" << (lock_us ? lookup_us : -1)
                       << " detokenize_us=" << decode_us
                       << " empty_delta=" << empty_delta;
}

}  // namespace

std::optional<SequenceOutput> Sequence::generate_streaming_output(
    const Tokenizer& tokenizer) {
  // Delayed callbacks can drain tokens accumulated across multiple steps.
  const size_t size = num_valid_tokens();
  if (size < stream_output_token_offset_) {
    return std::nullopt;
  }
  AUTO_COUNTER(detokenization_latency_seconds_stream);
  const auto ids = Slice<int32_t>(tokens_, size);

  SequenceOutput output;
  output.generated_token_count = num_committed_generated_tokens();
  // Hold back a potential multi-token stop suffix. The max with the decoder
  // offset also keeps delayed streaming callbacks from moving it backwards.
  const size_t decodable_token_count =
      std::max(get_decodable_token_count(size), decoder_.output_offset());
  const auto decodable_ids = ids.slice(0, decodable_token_count);

  const size_t token_start = stream_output_token_offset_;
  std::optional<RequestTiming::TimePoint> core_output_time;
  RequestPhaseTimer first_decode(
      trace_first_decode(token_start, size, num_prompt_tokens()));
  // A negative duration in the verbose log denotes an uncollected mark.
  std::optional<int64_t> lock_us;
  if (should_collect_core_output_times()) {
    std::lock_guard<std::mutex> lock(core_output_marks_mutex_);
    lock_us = first_decode.mark_us();
    while (!core_output_marks_.empty() &&
           core_output_marks_.front().token_end <= token_start) {
      core_output_marks_.pop_front();
    }
    if (!core_output_marks_.empty()) {
      core_output_time = core_output_marks_.front().time;
    }
  }
  const auto lookup_us = first_decode.mark_us();
  auto delta = decoder_.decode(decodable_ids, tokenizer);
  log_first_decode(first_decode, *this, lock_us, lookup_us, delta.empty());
  const size_t token_end = size;
  if (delta.empty() && token_start == token_end) {
    return std::nullopt;
  }

  output.index = index_;
  if (sequence_params_.split_reasoning_body) {
    // Split contract: route the decoded delta through the reasoning/body
    // splitter; token_ids/logprobs below stay legacy metadata without any
    // channel alignment promise.
    reasoning_splitter_.feed(delta, &output.reasoning_text, &output.text);
    if (finished()) {
      // Emit a truncated thinking tail instead of silently dropping it.
      reasoning_splitter_.flush(&output.reasoning_text);
    }
  } else {
    output.text = std::move(delta);
  }
  output.core_output_time = core_output_time;
  output.token_ids = ids.slice(token_start, token_end);
  generate_output_tokens_logprobs(
      token_start, token_end, tokenizer, output.logprobs);
  stream_output_token_offset_ = token_end;

  return output;
}

SequenceOutput Sequence::generate_output() {
  SequenceOutput output;
  output.index = index_;
  if (finish_reason_ != FinishReason::NONE) {
    output.finish_reason = finish_reason_.to_string();
  }

  return output;
}

void Sequence::generate_sample_outputs(std::vector<SequenceOutput>& outputs,
                                       const Tokenizer& tokenizer) {
  const auto& slots = sample_slots();
  if (slots.empty()) {
    outputs.push_back(generate_output(tokenizer));
    return;
  }

  outputs.reserve(outputs.size() + slots.size());
  for (size_t slot_idx = 0; slot_idx < slots.size(); ++slot_idx) {
    SequenceOutput output;
    output.index = slots[slot_idx].sample_id;

    const size_t token_idx = num_prompt_tokens_ + slot_idx;
    if (token_idx >= num_tokens_ || tokens_[token_idx] < 0) {
      output.finish_reason = kEmptyLogprobsFinishReason;
      outputs.push_back(std::move(output));
      continue;
    }

    output.token_ids.push_back(tokens_[token_idx]);
    generate_output_tokens_logprobs(
        token_idx, token_idx + 1, tokenizer, output.logprobs);
    if (!output.logprobs.has_value() || output.logprobs->empty()) {
      output.token_ids.clear();
      output.finish_reason = kEmptyLogprobsFinishReason;
      outputs.push_back(std::move(output));
      continue;
    }

    output.text = output.logprobs->front().token;
    // Sample slots are one-shot outputs keyed by sample_id, not decode steps.
    output.generated_token_count = 1;
    fill_ctc_output(tokenizer, output);
    outputs.push_back(std::move(output));
  }
}

SequenceOutputType Sequence::output_type() {
  if (sequence_params_.sampling_param->is_embeddings) {
    if (output_mm_embeddings_.size() > 0) {
      return SequenceOutputType::MM_EMBEDDINGS;
    }
    return SequenceOutputType::EMBEDDINGS;
  }
  return SequenceOutputType::TOKENS;
}

void Sequence::generate_embeddings_output(SequenceOutput& output) {
  Slice<float> embedding_slice = {
      output_embedding_.data_ptr<float>(),
      static_cast<size_t>(output_embedding_.size(0))};
  output.embeddings = embedding_slice;
}

void Sequence::generate_mm_embeddings_output(SequenceOutput& output) {
  // task=embed can use this container for a full-sequence embedding. Only
  // task=mm_embed maps output tensors one-to-one to multimodal input items.
  const bool is_mm_embed = ModelConfig::get_instance().task() == "mm_embed";
  if (is_mm_embed) {
    CHECK(mm_data_.hold<MMItemVec>());
    CHECK_EQ(mm_data_.size(), output_mm_embeddings_.size());
  }
  std::vector<EmbeddingOutput> embedding_outputs;
  embedding_outputs.reserve(output_mm_embeddings_.size());
  std::unordered_map<MMKey, std::vector<torch::Tensor>> metadata;
  CollectItemTensorVisitor visitor(metadata, {"pixel_values"});
  mm_data_.foreach (visitor);
  for (size_t emb_idx = 0; emb_idx < output_mm_embeddings_.size(); ++emb_idx) {
    const auto& output_mm_embedding = output_mm_embeddings_[emb_idx];
    EmbeddingOutput embedding_output;
    embedding_output.embedding = output_mm_embedding;
    for (const auto& [key, value] : metadata) {
      embedding_output.metadata[key] = value[emb_idx];
    }
    if (output_mm_embeddings_tags_.defined()) {
      CHECK_EQ(output_mm_embedding.size(0), output_mm_embeddings_tags_.numel());
      embedding_output.metadata["token_tags"] = output_mm_embeddings_tags_;
    }
    if (is_mm_embed) {
      const XXH3Key& hash_key =
          mm_data_.items<MMItemVec>()[emb_idx].state().schedule_data().key;
      embedding_output.hash_key = absl::BytesToHexString(absl::string_view(
          reinterpret_cast<const char*>(hash_key.data), sizeof(hash_key.data)));
    }
    embedding_outputs.emplace_back(std::move(embedding_output));
  }
  output.mm_embeddings = std::move(embedding_outputs);
}

SequenceOutput Sequence::generate_output(const Tokenizer& tokenizer) {
  SequenceOutput output;
  output.index = index_;
  generate_query_logprobs(output);
  if (output.error_status.has_value()) {
    return output;
  }
  switch (output_type()) {
    case SequenceOutputType::MM_EMBEDDINGS:
      generate_mm_embeddings_output(output);
      return output;
    case SequenceOutputType::EMBEDDINGS:
      generate_embeddings_output(output);
      return output;
    case SequenceOutputType::TOKENS:
      break;
  }

  AUTO_COUNTER(detokenization_latency_seconds_non_stream);

  // NOTE: enable_schedule_overlap will generate an extra '-1' token.
  // we need to ignore these '-1' tokens.
  const auto ids = tokens();
  const size_t size = num_valid_tokens();

  output.generated_token_count = num_committed_generated_tokens();

  const size_t decodable_token_count = get_decodable_token_count(size);

  if (output_embedding_.defined()) {
    output.embedding = output_embedding_;
  }
  if (finish_reason_ != FinishReason::NONE) {
    output.finish_reason = finish_reason_.to_string();
  }

  // record the start index of token ids
  const size_t start = decoder_.output_offset();

  // decide which position to start incremental decoding
  // leave 6 tokens for potential unfinished byte sequence
  size_t incremental_start =
      decodable_token_count <= 6 ? 0 : decodable_token_count - 6;
  // at least start from the first generated token
  if (incremental_start < num_prompt_tokens_) {
    incremental_start = num_prompt_tokens_;
  }
  // incrementally decode tokens between [incremental_start,
  // decodable_token_count)
  std::stringstream ss;
  for (size_t end = incremental_start; end <= decodable_token_count; ++end) {
    ss << decoder_.decode(ids.slice(0, end), tokenizer);
  }

  if (sequence_params_.split_reasoning_body) {
    // Split contract: one pass over the accumulated text routes the
    // reasoning and the body into their own channels. Use a fresh splitter
    // with the streaming member's configuration: the whole text must always
    // be split from its beginning, while the member may already be in body
    // phase after streaming deltas of the same sequence.
    const std::string& marker = sequence_params_.split_reasoning_end_marker;
    ReasoningSplitter splitter(marker, !marker.empty());
    const std::string full_text = ss.str();
    splitter.feed(full_text, &output.reasoning_text, &output.text);
    splitter.flush(&output.reasoning_text);
  } else {
    output.text = ss.str();
  }

  const size_t end = size;
  output.token_ids = ids.slice(start, end);
  generate_output_tokens_logprobs(start, end, tokenizer, output.logprobs);

  fill_ctc_output(tokenizer, output);

  return output;
}

void Sequence::fill_ctc_output(const Tokenizer& tokenizer,
                               SequenceOutput& output) const {
  if (mm_dict_.empty()) {
    return;
  }
  // Report only the last (current-turn) clip.
  const auto ids_it = mm_dict_.find("audio|ctc_ids");
  if (ids_it == mm_dict_.end()) {
    return;
  }
  // The shm codec collapses a one-element vector into a single tensor on the
  // wire; accept both shapes.
  torch::Tensor ids;
  if (std::holds_alternative<std::vector<torch::Tensor>>(ids_it->second)) {
    const auto& ids_vec = std::get<std::vector<torch::Tensor>>(ids_it->second);
    if (ids_vec.empty()) {
      return;
    }
    ids = ids_vec.back();
  } else {
    ids = std::get<torch::Tensor>(ids_it->second);
  }
  if (ids.defined() && ids.numel() > 0) {
    const auto cpu = ids.to(torch::kCPU).contiguous();
    const Slice<int32_t> slice{cpu.data_ptr<int32_t>(),
                               static_cast<size_t>(cpu.numel())};
    const std::string text =
        tokenizer.decode(slice, /*skip_special_tokens=*/true);
    if (!text.empty()) {
      output.text_ctc = text;
    }
  }
  const auto conf_it = mm_dict_.find("audio|ctc_conf");
  if (conf_it != mm_dict_.end()) {
    torch::Tensor confs;
    if (std::holds_alternative<std::vector<torch::Tensor>>(conf_it->second)) {
      const auto& conf_vec =
          std::get<std::vector<torch::Tensor>>(conf_it->second);
      if (conf_vec.empty()) {
        return;
      }
      confs = conf_vec.back();
    } else {
      confs = std::get<torch::Tensor>(conf_it->second);
    }
    if (confs.defined() && confs.numel() > 0) {
      output.confidence_ctc = confs.reshape({-1})[-1].item<float>();
    }
  }
}

std::vector<Block> Sequence::get_inflight_blocks() const {
  const size_t token_boundary =
      std::min(kv_state_.kv_cache_tokens_num(), num_valid_tokens());
  // Allow one token for overlap advancing the KV cursor past an in-flight
  // write and one for MTP's preceding draft row; retain all future slots.
  constexpr size_t kInflightTokenLookback = 2;
  const size_t token_begin = token_boundary > kInflightTokenLookback
                                 ? token_boundary - kInflightTokenLookback
                                 : 0;
  std::vector<Block> retained;
  retained.reserve(kv_state_.blocks().size());
  for (const auto& [type, blocks] : kv_state_.blocks()) {
    size_t first_block = 0;
    if (type == BlockType::KV || type == BlockType::SWA) {
      const auto owned_block =
          std::find_if(blocks.begin(), blocks.end(), [](const Block& block) {
            return block.is_valid() && block.manager() != nullptr;
          });
      if (owned_block == blocks.end()) {
        continue;
      }
      first_block = token_begin / owned_block->size();
    }
    for (size_t block_index = first_block; block_index < blocks.size();
         ++block_index) {
      const Block& block = blocks[block_index];
      if (block.is_valid() && block.manager() != nullptr) {
        retained.emplace_back(block);
      }
    }
  }
  return retained;
}

size_t Sequence::num_prefix_cache_tokens() const {
  const size_t cached_tokens = std::max(kv_state_.prefix_cached_tokens(),
                                        host_kv_state_.prefix_cached_tokens());
  // This is the scheduler's logical cursor, including the matched Host restore
  // before H2D completes, not merely the device's execution progress.
  // A preempted restore can also match generation, which is not prompt usage.
  const size_t usable_tokens = kv_cache_tokens_num();
  return std::min({cached_tokens, num_prompt_tokens_, usable_tokens});
}

void Sequence::record_step(const SequenceStepRecord& record) {
  if (step_history_ == nullptr) {
    step_history_ = std::make_unique<SequenceStepHistory>();
  }
  step_history_->record(record);
}

SequenceStepHistorySnapshot Sequence::snapshot_step_history() const {
  return step_history_ != nullptr ? step_history_->snapshot()
                                  : SequenceStepHistorySnapshot{};
}

const char* preemption_reason_name(PreemptionReason reason) {
  switch (reason) {
    case PreemptionReason::PAUSE:
      return "pause";
    case PreemptionReason::KV_CAPACITY:
      return "kv_capacity";
    case PreemptionReason::BEAM_ALLOCATE_FAILED:
      return "beam_allocate_failed";
    case PreemptionReason::KV_LOST:
      return "kv_lost";
    case PreemptionReason::UNKNOWN:
      break;
  }
  return "unknown";
}

void Sequence::note_scheduled_stage(SequenceStage stage) {
  switch (stage) {
    case SequenceStage::PREFILL:
      num_scheduled_prefill_.fetch_add(1, std::memory_order_relaxed);
      return;
    case SequenceStage::CHUNKED_PREFILL:
      num_scheduled_chunked_prefill_.fetch_add(1, std::memory_order_relaxed);
      return;
    case SequenceStage::DECODE:
      num_scheduled_decode_.fetch_add(1, std::memory_order_relaxed);
      return;
  }
}

void Sequence::note_rescheduled(PreemptionReason reason) {
  num_rescheduled_.fetch_add(1, std::memory_order_relaxed);
  switch (reason) {
    case PreemptionReason::PAUSE:
      num_rescheduled_pause_.fetch_add(1, std::memory_order_relaxed);
      return;
    case PreemptionReason::KV_CAPACITY:
      num_rescheduled_kv_capacity_.fetch_add(1, std::memory_order_relaxed);
      return;
    case PreemptionReason::BEAM_ALLOCATE_FAILED:
      num_rescheduled_beam_allocate_failed_.fetch_add(
          1, std::memory_order_relaxed);
      return;
    case PreemptionReason::UNKNOWN:
    case PreemptionReason::KV_LOST:
      // A restart with no recorded decision is labelled kv_lost so the four
      // buckets always sum to num_rescheduled().
      num_rescheduled_kv_lost_.fetch_add(1, std::memory_order_relaxed);
      return;
  }
}

uint32_t Sequence::num_rescheduled(PreemptionReason reason) const {
  switch (reason) {
    case PreemptionReason::PAUSE:
      return num_rescheduled_pause_.load(std::memory_order_relaxed);
    case PreemptionReason::KV_CAPACITY:
      return num_rescheduled_kv_capacity_.load(std::memory_order_relaxed);
    case PreemptionReason::BEAM_ALLOCATE_FAILED:
      return num_rescheduled_beam_allocate_failed_.load(
          std::memory_order_relaxed);
    case PreemptionReason::UNKNOWN:
    case PreemptionReason::KV_LOST:
      return num_rescheduled_kv_lost_.load(std::memory_order_relaxed);
  }
  return 0;
}

void Sequence::reset() {
  is_engram_history_restored_ = false;
  invalidate_penalty_table();
  kv_state_.reset();
  host_kv_state_.reset();
  pending_host_restore_tokens_.reset();
  accepted_length_ = 0;
  volatile_num_prompt_tokens_ = num_tokens_;
}

Slice<int32_t> Sequence::hash_tokens() const {
  if (!sequence_params_.enable_schedule_overlap) {
    return tokens();
  }
  return tokens().slice(
      0, std::min(num_tokens_, static_cast<size_t>(cur_generated_token_idx_)));
}

Slice<XXH3Key> Sequence::block_hashes(uint32_t block_size,
                                      size_t num_lookahead_tokens) {
  if (block_size == 0) {
    return {};
  }
  PrefixCacheAdapterIdScope adapter_scope(adapter_id());
  auto& hashes = block_hashes_[{block_size, num_lookahead_tokens}];
  extend_prefix_hashes(
      mm_data_, hash_tokens(), block_size, hashes, num_lookahead_tokens);
  return hashes;
}

void Sequence::invalidate_block_hashes_from(size_t token_index) {
  for (auto& [key, hashes] : block_hashes_) {
    const auto [block_size, num_lookahead_tokens] = key;
    const size_t first_stale_block =
        num_hash_blocks(num_lookahead_tokens, token_index, block_size);
    if (first_stale_block < hashes.size()) {
      hashes.resize(first_stale_block);
    }
  }
}

bool Sequence::finished() const {
  if (error_status().has_value()) {
    return true;
  }
  // return the cached finish status
  if (!finish_status_invalidated_) {
    return finished_;
  }

  // Embedding sequence never be finished until it updates its embeddings
  if (finish_status_invalidated_ &&
      sequence_params_.sampling_param->is_embeddings) {
    return false;
  }

  // reset the finish status invalidation flag
  finish_status_invalidated_ = false;

  size_t matched_stop_token_count = 0;
  const FinishReason finish_reason = sequence_params_.stopping_checker->check(
      tokens(), num_prompt_tokens_, &matched_stop_token_count);
  matched_stop_token_count_ = matched_stop_token_count;
  if (finish_reason != FinishReason::NONE) {
    finish_reason_ = finish_reason;
    finished_ = true;
    return true;
  }
  return false;
}

size_t Sequence::get_decodable_token_count(size_t size) const {
  CHECK_GE(size, num_prompt_tokens_);
  if (sequence_params_.include_stop_str_in_output) {
    return size;
  }

  const size_t num_generated_tokens = size - num_prompt_tokens_;
  size_t withheld_token_count = matched_stop_token_count_;
  if (!finished_) {
    const size_t max_stop_sequence_token_count =
        sequence_params_.stopping_checker->get_max_stop_sequence_token_count();
    if (max_stop_sequence_token_count > 0) {
      withheld_token_count =
          std::min(max_stop_sequence_token_count - 1, num_generated_tokens);
    }
  }

  CHECK_LE(withheld_token_count, num_generated_tokens);
  return size - withheld_token_count;
}

int64_t Sequence::tbt(const absl::Time& now) {
  return (tbt_microseconds(now) + 500) / 1000;
}

int64_t Sequence::tbt_microseconds(const absl::Time& now) {
  const int64_t latency =
      absl::ToInt64Microseconds(now - latest_generate_time_);
  latest_generate_time_ = now;
  // Reset the committed-token counter so the next tbt interval amortizes only
  // the tokens generated within that interval.
  generated_tokens_since_latency_ = 0;
  return latency;
}

float Sequence::get_acc_logprob() {
  return logprob_state_.get_acc_logprob(num_tokens_);
}

float Sequence::get_base_logprob() {
  return logprob_state_.get_base_logprob(num_tokens_);
}

void Sequence::generate_output_tokens_logprobs(
    size_t start_idx,
    size_t end_idx,
    const Tokenizer& tokenizer,
    std::optional<std::vector<LogProb>>& out_logprobs) {
  if (!sequence_params_.logprobs || start_idx >= end_idx) {
    return;
  }

  logprob_state_.generate_output_tokens_logprobs(
      start_idx,
      end_idx,
      tokenizer,
      out_logprobs,
      sequence_params_.skip_special_tokens,
      tokens_,
      !sequence_params_.sampling_param->logprob_token_ids.empty());
}

Slice<int32_t> Sequence::get_generated_tokens() const {
  // Return a slice of generated token IDs (excluding prompt tokens)
  if (num_tokens_ > num_prompt_tokens_) {
    return {tokens_.data() + num_prompt_tokens_,
            num_tokens_ - num_prompt_tokens_};
  }
  return {tokens_.data(), 0};
}

void Sequence::finish() {
  finished_ = true;
  finish_status_invalidated_ = false;
  matched_stop_token_count_ = 0;
  if (finish_reason_ == FinishReason::NONE) {
    finish_reason_ = FinishReason::STOP;
  }
}

const std::optional<Status>& pd_decode_preemption_error() {
  static const std::optional<Status> error{std::in_place,
                                           StatusCode::RESOURCE_EXHAUSTED,
                                           "Request preempted on PD Decode",
                                           FailureReason::TEMPORARY_OVERLOAD};
  return error;
}

void Sequence::fail(Status status) {
  CHECK(!status.ok());
  if (pd_decode_preempted()) {
    return;
  }
  if (!sequence_params_.request_failure_state->status.has_value()) {
    sequence_params_.request_failure_state->status = std::move(status);
  }
  finished_ = true;
  finish_status_invalidated_ = false;
  finish_reason_ = FinishReason::NONE;
}

void Sequence::reset_finish_state_for_beam_search() {
  if (error_status().has_value()) {
    return;
  }
  finished_ = false;
  finish_reason_ = FinishReason::NONE;
  matched_stop_token_count_ = 0;
  finish_status_invalidated_ = true;
  finished();
}

struct Sequence::LocalSuffixIndex final {
  std::vector<int32_t> head;
  std::vector<int32_t> prev_same;
  size_t indexed_len = 0;
};

Sequence::LocalSuffixHolder::LocalSuffixHolder() = default;
Sequence::LocalSuffixHolder::~LocalSuffixHolder() = default;
Sequence::LocalSuffixHolder::LocalSuffixHolder(const LocalSuffixHolder&) {}
Sequence::LocalSuffixHolder& Sequence::LocalSuffixHolder::operator=(
    const LocalSuffixHolder&) {
  index_.reset();
  return *this;
}
Sequence::LocalSuffixHolder::LocalSuffixHolder(LocalSuffixHolder&&) noexcept =
    default;
Sequence::LocalSuffixHolder& Sequence::LocalSuffixHolder::operator=(
    LocalSuffixHolder&&) noexcept = default;

Sequence::LocalSuffixIndex& Sequence::LocalSuffixHolder::ensure_index() {
  if (!index_) {
    index_ = std::make_unique<LocalSuffixIndex>();
    index_->head.assign(kSuffixHashSize, -1);
  }
  return *index_;
}

namespace {

void extend_trigram_index(const int32_t* token_data,
                          size_t limit_len,
                          std::vector<int32_t>* head,
                          std::vector<int32_t>* prev_same,
                          size_t* indexed_len) {
  if (prev_same->size() < limit_len) {
    prev_same->resize(std::max<size_t>(limit_len + 128, prev_same->size() * 2),
                      -1);
  }
  for (size_t pos = std::max<size_t>(2, *indexed_len); pos < limit_len; ++pos) {
    const int32_t tok_a = token_data[pos - 2];
    const int32_t tok_b = token_data[pos - 1];
    const int32_t tok_c = token_data[pos];
    if (tok_a < 0 || tok_b < 0 || tok_c < 0) {
      continue;
    }
    if (tok_a == tok_b && tok_b == tok_c && (pos + 1 < limit_len) &&
        token_data[pos + 1] == tok_c) {
      continue;
    }
    const uint32_t hash_val = hash_trigram(tok_a, tok_b, tok_c);
    (*prev_same)[pos] = (*head)[hash_val];
    (*head)[hash_val] = static_cast<int32_t>(pos);
  }
  *indexed_len = limit_len;
}

}  // namespace

int32_t Sequence::speculate_local_suffix(int32_t max_spec,
                                         int32_t min_match,
                                         int32_t* out_toks) const {
  if (max_spec <= 0 || out_toks == nullptr) {
    return 0;
  }
  for (int32_t offset = 0; offset < max_spec; ++offset) {
    out_toks[offset] = -1;
  }
  const size_t num_valid = num_valid_tokens();
  const int32_t eff_min = std::max<int32_t>(3, min_match);
  if (num_valid < static_cast<size_t>(eff_min) + 2) {
    return 0;
  }
  const int32_t* token_data = tokens_.data();
  LocalSuffixIndex& index = local_suffix_holder_.ensure_index();
  extend_trigram_index(token_data,
                       num_valid - 1,
                       &index.head,
                       &index.prev_same,
                       &index.indexed_len);

  const int32_t query_a = token_data[num_valid - 3];
  const int32_t query_b = token_data[num_valid - 2];
  const int32_t query_c = token_data[num_valid - 1];
  if (query_a < 0 || query_b < 0 || query_c < 0) {
    return 0;
  }
  int32_t cand_pos = index.head[hash_trigram(query_a, query_b, query_c)];

  int32_t best_len = 0;
  int32_t total_at_best = 0;
  SuffixCandidate cands[8];
  int32_t num_cands = 0;
  int32_t steps = 0;
  while (cand_pos >= 2 && steps < 64) {
    ++steps;
    const int32_t prev_pos = index.prev_same[static_cast<size_t>(cand_pos)];
    if (token_data[cand_pos] == query_c &&
        token_data[cand_pos - 1] == query_b &&
        token_data[cand_pos - 2] == query_a &&
        static_cast<size_t>(cand_pos + 1) < num_valid) {
      const int32_t next_tok = token_data[cand_pos + 1];
      if (next_tok >= 0) {
        int32_t mlen = 3;
        const int32_t max_back = std::min<int32_t>(
            64,
            std::min<int32_t>(cand_pos + 1, static_cast<int32_t>(num_valid)));
        while (mlen < max_back && token_data[cand_pos - mlen] ==
                                      token_data[num_valid - 1 - mlen]) {
          ++mlen;
        }
        if (mlen > best_len) {
          best_len = mlen;
          total_at_best = 1;
          num_cands = 1;
          cands[0] = SuffixCandidate{next_tok, cand_pos, 1};
        } else if (mlen == best_len) {
          ++total_at_best;
          record_candidate_vote(cands, &num_cands, next_tok, cand_pos);
        }
      }
    }
    cand_pos = prev_pos;
  }
  if (num_cands == 0 || best_len < eff_min) {
    return 0;
  }
  int32_t winner_idx = 0;
  for (int32_t cand_idx = 1; cand_idx < num_cands; ++cand_idx) {
    if (cands[cand_idx].votes > cands[winner_idx].votes) {
      winner_idx = cand_idx;
    }
  }
  const int32_t best_pos = cands[winner_idx].first_pos;
  const int32_t win_votes = cands[winner_idx].votes;

  if (best_len < kSuffixOldMinMatch) {
    const bool is_recent =
        (static_cast<size_t>(best_pos) >= num_prompt_tokens_) ||
        ((num_valid - 1 - static_cast<size_t>(best_pos)) <=
         kSuffixRecentWindow);
    const bool is_repeated = (win_votes >= 2 && win_votes * 2 >= total_at_best);
    const bool majority_ok =
        (total_at_best == 1) || (win_votes * 2 >= total_at_best);
    if ((!is_recent && !is_repeated) || !majority_ok) {
      return 0;
    }
  }
  const int32_t avail =
      static_cast<int32_t>((num_valid - 1) - static_cast<size_t>(best_pos));
  const int32_t take = std::min<int32_t>(max_spec, avail);
  int32_t actual = 0;
  for (int32_t offset = 0; offset < take; ++offset) {
    const int32_t tok = token_data[best_pos + 1 + offset];
    if (tok < 0) {
      break;
    }
    out_toks[offset] = tok;
    ++actual;
  }
  return actual;
}

}  // namespace xllm
