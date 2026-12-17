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

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <folly/futures/Future.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/framework/constraint/state_machine.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/framework/prefix_cache/block_hasher.h"
#include "core/framework/request/request_timing.h"
#include "core/framework/sampling/json_object_grammar.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/sampling/xgrammar_constraint.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "core/util/slice.h"
#include "finish_reason.h"
#include "framework/block/block.h"
#include "incremental_decoder.h"
#include "rec_type.h"
#include "request_output.h"
#include "sample_slot.h"
#include "sequence_kv_state.h"
#include "sequence_logprob_state.h"
#include "stopping_checker.h"

namespace xllm {

struct ModelArgs;

using OptionalModelArgsRef =
    std::optional<std::reference_wrapper<const ModelArgs>>;

enum class SequenceOutputType : int8_t {
  TOKENS = 0,
  EMBEDDINGS = 1,
  MM_EMBEDDINGS = 2,
};

enum class SequenceStage : int8_t {
  // Prefill without using kv cache.
  PREFILL = 0,
  // Chunked prefill using kv cache.
  CHUNKED_PREFILL = 1,
  // Decode one token.
  DECODE = 2
};

enum class CacheAllocationMode : uint8_t {
  LOCAL_COMPUTE,
  DECODE_RECEIVE,
};

struct RequestFailureState final {
  std::optional<Status> status;
  // The request's PUSH transfer ended without proof that the destination
  // buffers stopped being written. Releasing its Decode reservation must lease
  // the blocks instead of returning them to the pool.
  bool kv_push_unsafe = false;
};

struct SequenceParams {
  // max tokens count in the sequence.
  size_t seq_capacity = 0;

  // whether to skip special tokens in the output text. default = true.
  bool skip_special_tokens = true;

  // whether to include stop strings or stop tokens in the output text.
  // default = false.
  bool include_stop_str_in_output = false;

  // whether to echo the prompt in the output text. default = false.
  bool echo = false;

  // whether to return the log probabilities of the tokens. default = false.
  bool logprobs = false;

  // the num of outputs.
  size_t n = 1;

  // the num of sequences to generate for each prompt and select the best
  // among.
  size_t best_of = 1;

  // whether the request is streaming
  bool streaming = false;

  // enable_schedule_overlap or not. default = false.
  bool enable_schedule_overlap = false;

  bool is_graph_warmup = false;

  RecType rec_type = RecType::kNone;

  int32_t bos_token_id = 0;

  // LoRA adapter int_id for this sequence (0 = base model, no adapter).
  // Propagated from RequestState::adapter_id via
  // Request::create_sequences_group.
  uint64_t adapter_id = 0;

  // request id for suffix-decoding request identity
  std::string request_id;

  const std::vector<SampleSlot>* sample_slots = nullptr;

  // sampling params
  // reference from request
  RequestSamplingParam* sampling_param;  // not owned

  // stopping checker
  // reference from request
  StoppingChecker* stopping_checker;  // not owned

  std::shared_ptr<const JsonObjectGrammar> json_object_grammar;
  std::shared_ptr<ConstraintStateMachine> constraint_machine;
  std::shared_ptr<const CompiledXGrammar> xgrammar_constraint;
  bool json_reasoning_enabled = false;
  std::shared_ptr<RequestFailureState> request_failure_state;
  std::shared_ptr<SpeculativeTokenStats> speculative_token_stats;
  std::shared_ptr<RequestTiming> request_timing;
};

// Wave 5D: Master-owned 256-slot allocator for GPU-resident per-sequence
// penalty tables on TP workers. Uses monotonic uint64 sequence UIDs so
// destroyed/reallocated Sequence objects can never alias stale slots, and
// LRU eviction never touches any sequence in the active batch.
class PenaltySlotAllocator final {
 public:
  static constexpr int32_t kMaxSlots = 256;

  struct Allocation {
    int32_t slot_id = -1;
    bool needs_init = true;
  };

  static PenaltySlotAllocator& instance();
  static uint64_t next_seq_uid();

  Allocation acquire_or_reuse(uint64_t seq_uid,
                              int32_t current_slot,
                              bool table_synced,
                              const uint64_t* protected_uids,
                              size_t num_protected);

  void release(int32_t slot_id, uint64_t seq_uid);

 private:
  PenaltySlotAllocator() = default;
  std::mutex mu_;
  std::array<uint64_t, kMaxSlots> owner_uid_{};
  std::array<uint64_t, kMaxSlots> last_use_tick_{};
  uint64_t tick_ = 0;
};

class Sequence final {
 public:
  CacheAllocationMode cache_allocation_mode() const {
    return cache_allocation_mode_;
  }
  void set_cache_allocation_mode(CacheAllocationMode mode) {
    cache_allocation_mode_ = mode;
  }

  Sequence(size_t index,
           const std::vector<int32_t>& prompt_token_ids,
           torch::Tensor input_embedding,
           const MMData& mm_data,
           const IncrementalDecoder& incremental_decoder,
           const SequenceParams& seq_params);

  Sequence(const Sequence& other);
  Sequence(const Sequence& other, size_t index);

  // get mm data
  const MMData& mm_data() const { return mm_data_; }
  MMData& mutable_mm_data() { return mm_data_; }
  void set_mrope_position_delta(int val) { mrope_position_delta_ = val; }
  int get_mrope_position_delta() { return mrope_position_delta_; }

  // For a new candidate whose device KV covers every media span. Only the
  // text suffix is forwarded; its positions use the transferred final delta.
  // Cached media positions are deliberately not reconstructed without pixels.
  void prepare_mrope_text_suffix();

  // Full-prompt mRoPE positions cache, see `mrope_positions_`.
  void set_mrope_positions(const torch::Tensor& positions) {
    CHECK(!positions.defined() || positions.dim() == 2)
        << "mrope_positions must be 2-D [3, num_tokens], got dim="
        << (positions.defined() ? positions.dim() : -1);
    mrope_positions_ = positions;
  }
  const torch::Tensor& mrope_positions() const { return mrope_positions_; }
  bool has_mrope_positions() const {
    return mrope_positions_.defined() && mrope_positions_.dim() == 2 &&
           mrope_positions_.size(1) == static_cast<int64_t>(num_tokens_);
  }

  // get token ids to count map
  const std::unordered_map<int32_t, int32_t>& token_to_count_map() const {
    return token_to_count_map_;
  }

  // check if in prefill stage
  bool is_chunked_prefill_stage() const {
    return stage() == SequenceStage::CHUNKED_PREFILL;
  }
  bool is_prefill_stage() const { return stage() != SequenceStage::DECODE; }
  // get the sequence stage
  SequenceStage stage() const {
    const size_t cached_tokens = kv_cache_tokens_num();
    if (cached_tokens <
        std::max(volatile_num_prompt_tokens_, num_prompt_tokens())) {
      if (cached_tokens > 0) {
        return SequenceStage::CHUNKED_PREFILL;
      }
      return SequenceStage::PREFILL;
    }
    return SequenceStage::DECODE;
  }

  // whether the new added token is the first token
  bool is_first_token() const { return is_first_token_; }
  std::optional<RemoteToken>& first_token() { return first_token_; }

  bool is_engram_history_restored() const {
    return is_engram_history_restored_;
  }
  void mark_engram_history_restored() { is_engram_history_restored_ = true; }

  // W8N-1: Strictly per-request (own prompt + own response only, zero cross-request cache)
  // zero-fragmentation O(1) flat hash-linked-list longest-suffix speculative lookup.
  int32_t speculate_local_suffix(int32_t max_spec,
                                 int32_t min_match,
                                 int32_t* out_toks,
                                 int32_t* out_match_len = nullptr,
                                 int32_t* out_avail_len = nullptr) const {
    if (out_match_len) *out_match_len = 0;
    if (out_avail_len) *out_avail_len = 0;
    if (max_spec <= 0 || out_toks == nullptr) return 0;
    for (int32_t j = 0; j < max_spec; ++j) out_toks[j] = -1;
    const size_t n = num_valid_tokens();
    const int32_t eff_min = std::max<int32_t>(3, min_match);
    if (n < static_cast<size_t>(eff_min) + 2) return 0;
    const int32_t* t = tokens_.data();
    if (!local_suffix_holder_.ptr) {
      local_suffix_holder_.ptr = std::make_unique<LocalSuffixIndex>();
      local_suffix_holder_.ptr->head.assign(LocalSuffixIndex::kHashSize, -1);
    }
    auto& idx = *local_suffix_holder_.ptr;
    auto hash3 = [](int32_t a, int32_t b, int32_t c) -> uint32_t {
      uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b97f4a7c15ULL;
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL;
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebULL;
      return static_cast<uint32_t>((h ^ (h >> 32)) & LocalSuffixIndex::kHashMask);
    };
    const size_t limit_i = n - 1;  // strictly < n-1 so p+1 < n always exists
    if (idx.prev_same.size() < limit_i) {
      idx.prev_same.resize(std::max<size_t>(limit_i + 128, idx.prev_same.size() * 2), -1);
    }
    size_t i = std::max<size_t>(2, idx.indexed_len);
    for (; i < limit_i; ++i) {
      const int32_t a = t[i - 2], b = t[i - 1], c = t[i];
      if (a < 0 || b < 0 || c < 0) continue;
      // Skip interior of long identical token runs (e.g. image placeholder pads)
      if (a == b && b == c && (i + 1 < limit_i) && t[i + 1] == c) continue;
      const uint32_t h = hash3(a, b, c);
      idx.prev_same[i] = idx.head[h];
      idx.head[h] = static_cast<int32_t>(i);
    }
    idx.indexed_len = limit_i;

    const int32_t qa = t[n - 3], qb = t[n - 2], qc = t[n - 1];
    if (qa < 0 || qb < 0 || qc < 0) return 0;
    int32_t p = idx.head[hash3(qa, qb, qc)];
    // W8R_SEQ_2GRAM_EARLY_MISS: don't early return before try_2gram when p<2!

    int32_t best_len = 0;
    int32_t total_at_best = 0;
    struct Cand {
      int32_t tok;
      int32_t first_p;
      int32_t votes;
    };
    Cand cands[8];
    int32_t num_cands = 0;
    int32_t steps = 0;
    while (p >= 2 && steps < 64) {
      ++steps;
      const int32_t prev_p = idx.prev_same[static_cast<size_t>(p)];
      if (t[p] == qc && t[p - 1] == qb && t[p - 2] == qa &&
          static_cast<size_t>(p + 1) < n) {
        const int32_t nxt = t[p + 1];
        if (nxt >= 0) {
          int32_t mlen = 3;
          const int32_t max_back =
              std::min<int32_t>(64, std::min<int32_t>(p + 1, static_cast<int32_t>(n)));
          while (mlen < max_back && t[p - mlen] == t[n - 1 - mlen]) {
            ++mlen;
          }
          if (mlen > best_len) {
            best_len = mlen;
            total_at_best = 1;
            num_cands = 1;
            cands[0] = Cand{nxt, p, 1};
          } else if (mlen == best_len) {
            ++total_at_best;
            bool found = false;
            for (int32_t ci = 0; ci < num_cands; ++ci) {
              if (cands[ci].tok == nxt) {
                ++cands[ci].votes;
                found = true;
                break;
              }
            }
            if (!found && num_cands < 8) {
              cands[num_cands++] = Cand{nxt, p, 1};
            }
          }
        }
      }
      p = prev_p;
    }
    // W8R_SEQ_2GRAM_FALLBACK: when 3-gram misses & min_match==2, search own-sequence 2-gram -> cap to 3 toks (ALWAYS Hybrid Tree!)
    auto try_2gram = [&]() -> int32_t {
      if (min_match > 2 || n < 4) return 0;
      auto hash2 = [](int32_t b, int32_t c) -> uint32_t {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94d049bb133111ebULL;
        return static_cast<uint32_t>((h ^ (h >> 32)) & LocalSuffixIndex::kHashMask);
      };
      if (idx.head2.empty()) idx.head2.assign(LocalSuffixIndex::kHashSize, -1);
      if (idx.prev_same2.size() < limit_i) {
        idx.prev_same2.resize(std::max<size_t>(limit_i + 128, idx.prev_same2.size() * 2), -1);
      }
      size_t i2 = std::max<size_t>(1, idx.indexed_len2);
      for (; i2 < limit_i; ++i2) {
        const int32_t b = t[i2 - 1], c = t[i2];
        if (b < 0 || c < 0) continue;
        if (b == c && (i2 + 1 < limit_i) && t[i2 + 1] == c) continue;
        const uint32_t h2 = hash2(b, c);
        idx.prev_same2[i2] = idx.head2[h2];
        idx.head2[h2] = static_cast<int32_t>(i2);
      }
      idx.indexed_len2 = limit_i;
      const int32_t q2b = t[n - 2], q2c = t[n - 1];
      if (q2b < 0 || q2c < 0) return 0;
      int32_t p2 = idx.head2[hash2(q2b, q2c)];
      if (p2 < 1) return 0;
      Cand c2[8];
      int32_t nc2 = 0, tot2 = 0, st2 = 0;
      static const size_t w8r_2g_win = []() {
        const char* e = std::getenv("XLLM_DSV41_W8N_RECENT_WIN");
        return (e && e[0]) ? static_cast<size_t>(std::max(0, std::atoi(e))) : size_t{2048};
      }();
      while (p2 >= 1 && st2 < 32) {
        ++st2;
        const int32_t prev2 = idx.prev_same2[static_cast<size_t>(p2)];
        if (t[p2] == q2c && t[p2 - 1] == q2b && static_cast<size_t>(p2 + 1) < n) {
          const int32_t nxt = t[p2 + 1];
          if (nxt >= 0) {
            ++tot2;
            bool f = false;
            for (int32_t ci = 0; ci < nc2; ++ci) {
              if (c2[ci].tok == nxt) { ++c2[ci].votes; f = true; break; }
            }
            if (!f && nc2 < 8) c2[nc2++] = Cand{nxt, p2, 1};
          }
        }
        p2 = prev2;
      }
      if (nc2 == 0) return 0;
      int32_t w2 = 0;
      for (int32_t ci = 1; ci < nc2; ++ci) {
        if (c2[ci].votes > c2[w2].votes) w2 = ci;
      }
      const int32_t bp2 = c2[w2].first_p;
      const bool recent_ok = (static_cast<size_t>(bp2) >= num_prompt_tokens_) ||
                             ((n - 1 - static_cast<size_t>(bp2)) <= w8r_2g_win);
      const bool maj_ok = (c2[w2].votes >= 2 && c2[w2].votes * 2 >= tot2) ||
                          (static_cast<size_t>(bp2) >= num_prompt_tokens_ && tot2 <= 2);
      if (!recent_ok || !maj_ok) return 0;
      const int32_t cap2 = std::min<int32_t>(3, max_spec);
      int32_t emitted = 0;
      for (int32_t j = 0; j < cap2; ++j) {
        const size_t pos = static_cast<size_t>(bp2) + 1 + static_cast<size_t>(j);
        if (pos >= n || t[pos] < 0) break;
        out_toks[j] = t[pos];
        ++emitted;
      }
      if (out_match_len) *out_match_len = 2;
      if (out_avail_len) *out_avail_len = emitted;
      return emitted;
    };
    if (num_cands == 0 || best_len < eff_min) return try_2gram();
    int32_t win = 0;
    for (int32_t ci = 1; ci < num_cands; ++ci) {
      if (cands[ci].votes > cands[win].votes) win = ci;
    }
    const int32_t best_p = cands[win].first_p;
    const int32_t win_votes = cands[win].votes;

    static const int32_t w8n_old_min_m = []() {
      const char* e = std::getenv("XLLM_DSV41_W8N_OLD_MIN_MATCH");
      return (e && e[0]) ? std::max(3, std::atoi(e)) : 4;
    }();
    static const size_t w8n_recent_win = []() {
      const char* e = std::getenv("XLLM_DSV41_W8N_RECENT_WIN");
      return (e && e[0]) ? static_cast<size_t>(std::max(0, std::atoi(e))) : size_t{2048};
    }();
    if (best_len < w8n_old_min_m) {
      const bool is_recent =
          (static_cast<size_t>(best_p) >= num_prompt_tokens_) ||
          ((n - 1 - static_cast<size_t>(best_p)) <= w8n_recent_win);
      const bool is_repeated = (win_votes >= 2 && win_votes * 2 >= total_at_best);
      const bool majority_ok = (total_at_best == 1) || (win_votes * 2 >= total_at_best);
      if ((!is_recent && !is_repeated) || !majority_ok) {
        return try_2gram();  // W8R_SEQ_2GRAM_GUARD_FALLBACK
      }
    }
    const int32_t avail = static_cast<int32_t>((n - 1) - static_cast<size_t>(best_p));
    int32_t take = std::min<int32_t>(max_spec, avail);
    int32_t actual = 0;
    for (int32_t j = 0; j < take; ++j) {
      const int32_t tok = t[best_p + 1 + j];
      if (tok < 0) break;
      out_toks[j] = tok;
      ++actual;
    }
    if (out_match_len) *out_match_len = best_len;
    if (out_avail_len) *out_avail_len = avail;
    return actual;
  }

  // get the total number of tokens
  size_t num_tokens() const { return num_tokens_; }
  // get the number of prompt tokens
  size_t num_prompt_tokens() const { return num_prompt_tokens_; }
  // get the number of generated tokens
  // returns 0 in prefill stage
  size_t num_generated_tokens() const {
    return num_tokens_ - num_prompt_tokens_;
  }
  // Overlap may leave zero, one, or more uncommitted placeholders at the end.
  size_t num_valid_tokens() const {
    size_t size = num_tokens_;
    while (size > num_prompt_tokens_ && tokens_[size - 1] < 0) {
      --size;
    }
    return size;
  }
  size_t num_committed_generated_tokens() const {
    return num_valid_tokens() - num_prompt_tokens_;
  }
  Slice<int32_t> tokens() const { return {tokens_, num_tokens_}; }
  // get tokens in kv cache
  Slice<int32_t> cached_tokens() const {
    return {tokens_, kv_state_.kv_cache_tokens_num()};
  }

  // get token ids in host kv cache
  Slice<int32_t> cached_host_tokens() const {
    return {tokens_, host_kv_state_.kv_cache_tokens_num()};
  }

  // get the number of tokens need compute
  size_t num_need_compute_tokens() const {
    return num_tokens_ - kv_cache_tokens_num();
  }

  size_t kv_cache_tokens_num() const {
    return std::max({kv_state_.kv_cache_tokens_num(),
                     host_kv_state_.kv_cache_tokens_num(),
                     effective_restore_tokens_.value_or(0)});
  }

  size_t accepted_length() const { return accepted_length_; }
  void set_accepted_length(size_t length) { accepted_length_ = length; }

  size_t num_prefix_cache_tokens() const;

  // add a new token id to the sequence and update the count
  // the token would be discarded if the sequence is still in prefill stage
  void append_token(const Token& token);
  void append_token(int64_t token_id) { append_token(Token(token_id)); }
  void update_token(size_t index, const Token& token);
  bool restore_json_object_state(const JsonObjectGrammarSnapshot& snapshot);
  void update_last_step_token(const Token& token, size_t token_offset = 0);
  bool has_new_tokens_generated() const {
    return num_tokens_ > stream_output_token_offset_;
  }

  // update mm embeddings to the sequence
  void update_mm_embeddings(const std::vector<torch::Tensor>& mm_embeddings,
                            OptionalModelArgsRef model_args = std::nullopt);
  void set_mm_dict(MMDict mm_dict) { mm_dict_ = std::move(mm_dict); }
  // update embeddings to the sequence
  void update_embeddings(const torch::Tensor& embedding);
  void update_mtp_bootstrap_embedding(const torch::Tensor& embedding);
  void record_speculative_token_stats(const SpeculativeTokenStats& stats);
  torch::Tensor get_mtp_bootstrap_embedding() const {
    return mtp_bootstrap_embedding_;
  }
  void clear_mtp_bootstrap_embedding() {
    mtp_bootstrap_embedding_ = torch::Tensor();
  }

  int32_t get_embedding_block_id() const {
    return kv_state_.get_embedding_block_id();
  }

  // Linear-state (Qwen3.5 GDN) live slot, stored in composite_blocks_ under
  // BlockType::LINEAR. Drawn from the dedicated LinearStateBlockManager id
  // space.
  bool has_linear_state_slot() const {
    return kv_state_.get_linear_block_id() >= 0;
  }
  int32_t get_linear_state_slot_id() const {
    return kv_state_.get_linear_block_id();
  }

  int32_t get_recurrent_state_slot_id() const {
    return get_linear_state_slot_id();
  }

  // The request id already lives in sequence_params_; don't keep a second
  // copy per sequence (a heap allocation each for UUID-length ids).
  const std::string& request_id() const { return sequence_params_.request_id; }
  const std::shared_ptr<RequestTiming>& request_timing() const {
    return sequence_params_.request_timing;
  }
  // LoRA adapter int_id assigned to this sequence. Reads through
  // sequence_params_ like request_id() -- the value already lives there.
  uint64_t adapter_id() const { return sequence_params_.adapter_id; }
  std::string sample_sequence_id() const {
    return sequence_params_.request_id + "#" + std::to_string(index_);
  }

  bool is_graph_warmup() const { return sequence_params_.is_graph_warmup; }
  // get input embedding
  torch::Tensor get_input_embedding() const { return input_embedding_; }

  void add_shared_host_blocks(BlockType type, std::vector<Block>&& blocks);

  std::vector<Block> get_inflight_blocks() const;

  // Precomputed chained block hashes used by the prefix cache. Covers all full
  // blocks with available token dependencies; reused by match()/insert() so the
  // hash is computed once per sequence instead of recomputed on every call.
  // Returns the chain stored for `block_size`, including the LINEAR checkpoint
  // chain when that leaf uses the same stride.
  Slice<XXH3Key> block_hashes(uint32_t block_size) const;

  // MTP identity must never include overlap placeholders or unverified tokens.
  Slice<int32_t> hash_tokens(BlockHasherType hasher_type) const;

  // Extend the per-stride chain for `block_size` to cover any newly completed
  // full blocks. Cheap (no-op) when no new full block is available, so it is
  // safe to call before every match()/cache(). KV and SWA may use different
  // block sizes; each stride keeps its own chain so switching no longer
  // discards and
  // rebuilds the whole chain. LINEAR checkpoints use this same table.
  void update_block_hashes(uint32_t block_size, BlockHasherType hasher_type);

  // Extend the chain for `block_size`, then return the hash at `block_index`.
  // Empty when that block is not complete yet. The reference stays valid until
  // this stride is invalidated or the hasher type changes.
  const std::optional<const XXH3Key*> block_hash_at(BlockHasherType hasher_type,
                                                    size_t block_index,
                                                    uint32_t block_size);

  std::optional<size_t> linear_prefix_checkpoint_tokens() const {
    return linear_prefix_checkpoint_;
  }

  void set_linear_prefix_checkpoint_tokens(size_t token_count) {
    linear_prefix_checkpoint_ = token_count;
  }

  // Whether the prefill stage has been cached.
  bool if_cache_block_for_prefill() {
    bool if_cache =
        !is_cache_block_for_prefill_ && num_tokens() > num_prompt_tokens();
    is_cache_block_for_prefill_ |= if_cache;
    return if_cache;
  }

  FinishReason finish_reason() const { return finish_reason_; }
  const std::optional<Status>& error_status() const {
    return sequence_params_.request_failure_state->status;
  }
  bool kv_push_unsafe() const {
    return sequence_params_.request_failure_state->kv_push_unsafe;
  }
  void mark_kv_push_unsafe() {
    sequence_params_.request_failure_state->kv_push_unsafe = true;
  }
  // check finish status, use cached value if not invalidated
  bool finished() const;
  // mark sequence as finished (used by rec model multi-round decoding)
  void finish();
  void fail(Status status);

  // get the output of the sequence until the specified number of tokens,
  // returns nullopt if no delta text and not finished
  std::optional<SequenceOutput> generate_streaming_output(
      size_t size,
      const Tokenizer& tokenizer);
  // get the full output of the sequence
  SequenceOutput generate_output(const Tokenizer& tokenizer);
  SequenceOutput generate_output();
  void generate_sample_outputs(std::vector<SequenceOutput>& outputs,
                               const Tokenizer& tokenizer);

  // get the sampling parameters
  const RequestSamplingParam* sampling_param() const {
    return sequence_params_.sampling_param;
  }

  const JsonObjectGrammarState* json_object_state() const {
    return json_object_state_.get();
  }

  // Machine-backed state for the constraint channels; empty when
  // unconstrained or when no machine is attached. The xgrammar state is a
  // non-owning view: the sequence keeps owning the matcher.
  ConstraintState json_constraint_state() const {
    if (constraint_machine_ == nullptr) {
      return ConstraintState();
    }
    if (xgrammar_state_ != nullptr) {
      // Fork an independent copy for the channel, matching the builtin branch:
      // the worker advances the copy while the scheduler commits the live
      // matcher via update_last_step_token's accept_token. A non-owning
      // aliasing view would be advanced by both threads (a data race) and
      // would dangle if the sequence is released before the worker drains it.
      ConstraintState live(
          std::shared_ptr<XGrammarState>(std::shared_ptr<XGrammarState>(),
                                         xgrammar_state_.get()),
          constraint_machine_);
      return live.fork();
    }
    if (json_object_state_ != nullptr) {
      // Fork an independent copy for the channel: the worker advances the copy
      // while the scheduler commits the live state exactly once. Returning the
      // shared payload would double-advance it under schedule overlap (worker
      // advance + scheduler try_commit on the same token) and race the
      // non-atomic matcher between the two threads.
      ConstraintState live(json_object_state_, constraint_machine_);
      return live.fork();
    }
    return ConstraintState();
  }

  // get the stopping criteria
  const StoppingChecker* stopping_checker() const {
    return sequence_params_.stopping_checker;
  }

  // close the sequence once all outputs have been sent
  void close() { closed_ = true; }
  bool is_closed() const { return closed_; }

  // time between two tokens
  int64_t tbt(const absl::Time& now);
  int64_t tbt_microseconds(const absl::Time& now);

  // Number of real tokens committed to this sequence since the last tbt/tbt_us
  // reset. Speculative/MTP steps commit multiple tokens per step, so this is
  // used to amortize the per-step inter-token latency into a per-token value.
  size_t generated_tokens_since_latency() const {
    return generated_tokens_since_latency_;
  }

  void set_wait_time_ms() {
    wait_time_ms_ = static_cast<int32_t>(
        absl::ToDoubleSeconds(absl::Now() - latest_generate_time_) * 1000);
  }
  int32_t get_wait_time_ms() const { return wait_time_ms_; }

  // set sequence ttft
  void set_time_to_first_token_latency_seconds(
      double time_to_first_token_latency_seconds) {
    time_to_first_token_latency_seconds_ = time_to_first_token_latency_seconds;
  }
  double time_to_first_token_latency_seconds() const {
    return time_to_first_token_latency_seconds_;
  }

  void set_dp_rank(int32_t dp_rank) { dp_rank_ = dp_rank; }

  int32_t dp_rank() const { return dp_rank_; }

  // P uses the same stop-suppression bound as generate_streaming_output(),
  // excluding overlap placeholders via num_valid_tokens(). D consumes the
  // transferred flag instead of recomputing this bound from its local tokens.
  bool prefill_text_withheld() const {
    return get_decodable_token_count(num_valid_tokens()) <= num_prompt_tokens_;
  }

  void enable_checking_prefill_token(bool prefill_text_withheld) {
    if (!prefill_text_withheld) {
      decoder_.enable_checking_prefill_token();
    }
    // Prefill already emitted this token's metadata. Keep the text decoder
    // independent so it can still complete an unfinished byte sequence.
    stream_output_token_offset_ =
        std::max(stream_output_token_offset_, num_prompt_tokens_ + 1);
  }

  // get all generated token IDs (excluding prompt tokens)
  Slice<int32_t> get_generated_tokens() const;

  std::queue<bool>& pre_scheduled_step_prefill_queue() {
    return is_pre_scheduled_step_prefill_;
  }

  KVCacheState& kv_state() { return kv_state_; }
  const KVCacheState& kv_state() const { return kv_state_; }

  bool has_any_blocks() const {
    return kv_state_.has_any_blocks() || host_kv_state_.has_any_blocks();
  }

  KVCacheState& host_kv_state() { return host_kv_state_; }
  const KVCacheState& host_kv_state() const { return host_kv_state_; }

  void set_host_cache_match(size_t restore_tokens, size_t copy_units);
  void set_host_cache_restore(size_t restore_tokens, size_t copy_units);
  void clear_host_cache_match();
  bool has_host_cache_match() const {
    return effective_restore_tokens_.has_value();
  }
  size_t host_cache_copy_units() const { return host_cache_copy_units_; }

  // for generated tokens
  float get_acc_logprob();
  // Returns the beam base score: accumulated logprob excluding last token.
  float get_base_logprob();
  void generate_output_tokens_logprobs(
      size_t start_idx,
      size_t end_idx,
      const Tokenizer& tokenizer,
      std::optional<std::vector<LogProb>>& out_logprobs);

  void reset();

  bool check_beam_search() {
    return sequence_params_.sampling_param->beam_width > 1;
  }

  const std::vector<SampleSlot>& sample_slots() const {
    static const std::vector<SampleSlot> kEmpty;
    return sequence_params_.sample_slots == nullptr
               ? kEmpty
               : *sequence_params_.sample_slots;
  }

  bool check_need_unique_tokens() { return need_unique_tokens_; }

  bool enable_schedule_overlap() const {
    return sequence_params_.enable_schedule_overlap;
  }

  // Wave 5D: GPU-resident penalty table slot tracking (Master-owned).
  uint64_t penalty_seq_uid() const { return penalty_slot_state_.seq_uid; }
  int32_t penalty_slot_id() const { return penalty_slot_state_.slot_id; }
  bool penalty_table_synced() const { return penalty_slot_state_.table_synced; }
  void mark_penalty_slot_synced(int32_t slot_id) {
    penalty_slot_state_.slot_id = slot_id;
    penalty_slot_state_.table_synced = (slot_id >= 0);
  }
  void invalidate_penalty_table() {
    penalty_slot_state_.table_synced = false;
  }

  // True if this sequence received token updates after the previous
  // SequencesGroup::process_beam_search() round.
  bool updated_since_last_beam_search() const {
    return updated_since_last_beam_search_;
  }

  void clear_updated_since_last_beam_search() {
    updated_since_last_beam_search_ = false;
  }

  // Beam search may clone a finished sequence and then rewrite tokens to a
  // non-finished candidate. Reset cached finish state so finished() is
  // re-evaluated from current tokens.
  void reset_finish_state_for_beam_search();

  // Multi-round beam search result caching
  void set_beam_result(int32_t bw,
                       int32_t total_rounds,
                       const std::vector<std::vector<int32_t>>& flat,
                       const std::vector<float>& last_logprobs) {
    beam_width_cached_ = bw;
    total_rounds_cached_ = total_rounds;
    beam_seq_group_flat_ = flat;
    beam_last_logprobs_ = last_logprobs;
    // Device-internal rounds are returned together, without first/last local
    // generation events. A prior single token cannot prove complete Decode.
    if (sequence_params_.request_timing) {
      sequence_params_.request_timing->mark_generation_events_incomplete();
    }
  }
  bool has_beam_result() const {
    return beam_width_cached_ > 0 && total_rounds_cached_ > 0 &&
           !beam_seq_group_flat_.empty();
  }
  const std::vector<std::vector<int32_t>>& beam_seq_group_flat() const {
    return beam_seq_group_flat_;
  }
  const std::vector<float>& beam_last_logprobs() const {
    return beam_last_logprobs_;
  }
  int32_t beam_width_cached() const { return beam_width_cached_; }
  int32_t total_rounds_cached() const { return total_rounds_cached_; }

  LogprobState* logprob_state() { return &logprob_state_; }
  void set_estimated_latency(double estimated_latency) {
    estimated_latency_ = estimated_latency;
  }

  double estimated_latency() const { return estimated_latency_; }

  // set sequence id
  void set_seq_id(int32_t seq_id) { seq_id_ = seq_id; }

  // get sequence id
  int32_t seq_id() const { return seq_id_; }

  const std::vector<int32_t>& encoder_tokens() const {
    static const std::vector<int32_t> kEmpty;
    if (!onerec_state_.has_value()) {
      return kEmpty;
    }
    return onerec_state_->encoder_tokens;
  }

  size_t encoder_seq_len() const {
    return onerec_state_.has_value() ? onerec_state_->num_encoder_tokens : 0;
  }

  size_t num_decoder_embeddings() const {
    return onerec_state_.has_value() ? onerec_state_->num_decoder_embeddings
                                     : 0;
  }

  RecType rec_type() const { return sequence_params_.rec_type; }
  bool is_onerec_model() const {
    return sequence_params_.rec_type == RecType::kOneRec;
  }

  static const std::string ENCODER_SPARSE_EMBEDDING_NAME;
  static const std::string DECODER_CONTEXT_EMBEDDING_NAME;

  void set_cancel() { cancelled_.store(true, std::memory_order_relaxed); }

  bool cancelled() const { return cancelled_.load(std::memory_order_relaxed); }

  void handle_last_token() {
    last_token_handled_.store(true, std::memory_order_relaxed);
  }

  bool last_token_handled() const {
    return last_token_handled_.load(std::memory_order_relaxed);
  }

 private:
  void record_first_token(const Token& token);
  // Sample-slot results and their positive-id placeholders are not generation.
  bool counts_as_generated_event(int32_t token_id) const {
    return token_id >= 0 && !cancelled() && sample_slots().empty() &&
           !sequence_params_.sampling_param->is_embeddings &&
           sequence_params_.request_timing;
  }
  bool try_commit_json_object_token(int32_t token_id, int64_t token_offset);

  // Drop cached block hashes that may be stale after the token at
  // `token_index` was rewritten (beam search / speculative / disagg PD).
  void invalidate_block_hashes_from(size_t token_index);

  // Number of tokens available to the decoder after applying stop-output
  // suppression and streaming buffering. The underlying sequence retains all
  // generated tokens for usage and scheduling accounting.
  size_t get_decodable_token_count(size_t size) const;

  SequenceOutputType output_type();
  void generate_embeddings_output(SequenceOutput& output);
  void generate_mm_embeddings_output(SequenceOutput& output);
  void fill_ctc_output(const Tokenizer& tokenizer,
                       SequenceOutput& output) const;
  torch::Tensor generate_mm_embeddings_tags(const ModelArgs& model_args) const;

  void init_onerec_sequence(const std::vector<int32_t>& prompt_token_ids,
                            torch::Tensor input_embedding);

  void generate_onerec_streaming_output(const Slice<int32_t>& ids,
                                        size_t size,
                                        SequenceOutput& output) const;

  void generate_onerec_output(const Slice<int32_t>& ids,
                              size_t size,
                              const Tokenizer& tokenizer,
                              SequenceOutput& output) const;

  struct OneRecState {
    size_t num_encoder_tokens = 0;
    size_t num_decoder_embeddings = 0;
    std::vector<int32_t> encoder_tokens;
  };
  int32_t wait_time_ms_ = 0;
  double estimated_latency_ = 0.0;

  // the index of the sequence in the request
  size_t index_ = 0;

  KVCacheState kv_state_;

  KVCacheState host_kv_state_;

  std::optional<size_t> effective_restore_tokens_;
  size_t host_cache_copy_units_ = 0;

  // Maximum accepted draft offset in the most recent sample. A regular decode
  // target occupies offset zero, so it records zero here.
  size_t accepted_length_ = 0;

  // Held by value: it is always present after construction, so a unique_ptr
  // only added a heap allocation per sequence and an indirection on the
  // per-token update_logprob() path.
  LogprobState logprob_state_;

  // latest token generate time
  absl::Time latest_generate_time_;

  // number of real tokens committed since the last tbt() reset
  size_t generated_tokens_since_latency_ = 0;

  // sequence ttft latency
  double time_to_first_token_latency_seconds_ = 0.0;

  // whether the added token is the first generated token
  bool is_first_token_ = false;
  // Local batch construction has emitted the initial Engram history.
  bool is_engram_history_restored_ = false;

  // whether the prefill stage has been cached.
  bool is_cache_block_for_prefill_ = false;

  SequenceParams sequence_params_;

  // incremental decoder to decode the tokens
  IncrementalDecoder decoder_;

  // All tokens before this offset have been returned in streaming output.
  // This is independent from the decoder offset because hidden stop tokens
  // remain present in token_ids and logprobs.
  size_t stream_output_token_offset_ = 0;

  // token ids generated for the sequence
  std::vector<int32_t> tokens_;

  torch::Tensor input_embedding_;

  MMData mm_data_;
  int mrope_position_delta_ = 0;

  // Full-prompt mRoPE positions [3, num_tokens], generated once on the first
  // prefill chunk and sliced per chunk afterwards. Cached here so chunked
  // prefill and prefix-cache hits do not regenerate the whole sequence's
  // positions on every step. Only valid during the prefill stage; the decode
  // stage derives positions from mrope_position_delta_ instead.
  torch::Tensor mrope_positions_;

  // mm embedding of the sequence
  std::vector<torch::Tensor> output_mm_embeddings_;
  torch::Tensor output_mm_embeddings_tags_;

  MMDict mm_dict_;

  // embeddings of the sequence
  torch::Tensor output_embedding_;

  // temporary PD handoff bootstrap hidden state for first MTP decode.
  torch::Tensor mtp_bootstrap_embedding_;

  // number of tokens in the sequence
  size_t num_tokens_ = 0;

  // the count of each token id
  std::unordered_map<int32_t, int32_t> token_to_count_map_;
  bool need_unique_tokens_ = false;

  // the length of the prompt tokens
  size_t num_prompt_tokens_ = 0;

  // Precomputed chained block hashes covering dependency-complete blocks,
  // keyed by block-size stride. DSV4 admission probes multiple strides (base /
  // 4*base / 128*base) per tick; each keeps its own chain so a stride switch
  // extends incrementally instead of discarding and rebuilding. Extended
  // incrementally; consumed by the prefix cache. std::map node storage is
  // pointer-stable, so a Slice handed out by block_hashes() survives inserts of
  // other strides.
  std::map<uint32_t, std::vector<XXH3Key>> block_hashes_by_stride_;

  BlockHasherType hash_type_ = BlockHasherType::TEXT;

  std::optional<size_t> linear_prefix_checkpoint_;

  std::optional<OneRecState> onerec_state_;

  std::shared_ptr<JsonObjectGrammarState> json_object_state_;
  std::shared_ptr<ConstraintStateMachine> constraint_machine_;
  std::unique_ptr<XGrammarState> xgrammar_state_;

  // NOTE: MUST FIXME Later
  // record all tokens num in last turn when the request is
  // interrupted due to the lack of kv cache capacity.
  // All block tables are released when request be interrupted,
  // but the generated tokens are retained for the next execution.
  // In the next execution, we should treat these generated tokens as prompts.
  size_t volatile_num_prompt_tokens_ = 0;
  CacheAllocationMode cache_allocation_mode_ =
      CacheAllocationMode::LOCAL_COMPUTE;

  // is the sequence finished
  mutable bool finished_ = false;

  // is the finish status invalidated
  mutable bool finish_status_invalidated_ = true;

  // the reason why the sequence is finished
  mutable FinishReason finish_reason_ = FinishReason::NONE;

  // Number of trailing tokens that matched the stopping criterion. These
  // tokens remain in `tokens_` and are omitted from decoded output when
  // `include_stop_str_in_output` is false.
  mutable size_t matched_stop_token_count_ = 0;

  // is the sequence closed.
  bool closed_ = false;

  // dp_rank
  int32_t dp_rank_ = -1;

  // seq id in the batch
  int32_t seq_id_ = -1;

  // for enable_schedule_overlap case
  uint32_t cur_generated_token_idx_;

  // record first token in disaggregated PD mode.
  std::optional<RemoteToken> first_token_;

  // when enable_schedule_overlap, use this to record whether is the
  // "prefill" stage at the execution of appending the fake token id.
  // In the appending stage, we push the state into the queue, in the
  // update stage, we pop the state from the queue.
  // 2 valid elements at most, maximum 2 steps pre scheduled.
  std::queue<bool> is_pre_scheduled_step_prefill_;

  std::atomic<bool> cancelled_{false};

  // whether the last token is handled
  std::atomic<bool> last_token_handled_{false};

  // Multi-round beam search result caching
  int32_t beam_width_cached_ = 0;
  int32_t total_rounds_cached_ = 0;
  std::vector<std::vector<int32_t>> beam_seq_group_flat_;
  std::vector<float> beam_last_logprobs_;

  // Mark whether the sequence has new token updates in current decode step.
  // This is only consumed by software beam search to distinguish:
  // 1) beams that were already finished before current step and
  // 2) beams that just became finished in current step.
  bool updated_since_last_beam_search_ = false;

  // W8R_SEQ_2GRAM_STRUCT
  struct LocalSuffixIndex {
    static constexpr uint32_t kHashSize = 32768u;
    static constexpr uint32_t kHashMask = kHashSize - 1u;
    std::vector<int32_t> head;
    std::vector<int32_t> prev_same;
    std::vector<int32_t> head2;
    std::vector<int32_t> prev_same2;
    size_t indexed_len = 0;
    size_t indexed_len2 = 0;
  };
  struct LocalSuffixHolder {
    std::unique_ptr<LocalSuffixIndex> ptr;
    LocalSuffixHolder() = default;
    LocalSuffixHolder(const LocalSuffixHolder&) {}
    LocalSuffixHolder& operator=(const LocalSuffixHolder&) {
      ptr.reset();
      return *this;
    }
    LocalSuffixHolder(LocalSuffixHolder&&) noexcept = default;
    LocalSuffixHolder& operator=(LocalSuffixHolder&&) noexcept = default;
  };
  mutable LocalSuffixHolder local_suffix_holder_;

  // Wave 5D: RAII lease for Master-owned GPU penalty table slot.
  struct PenaltySlotState {
    uint64_t seq_uid = PenaltySlotAllocator::next_seq_uid();
    int32_t slot_id = -1;
    bool table_synced = false;
    PenaltySlotState() = default;
    ~PenaltySlotState() {
      if (slot_id >= 0) {
        PenaltySlotAllocator::instance().release(slot_id, seq_uid);
      }
    }
    PenaltySlotState(const PenaltySlotState&)
        : seq_uid(PenaltySlotAllocator::next_seq_uid()),
          slot_id(-1),
          table_synced(false) {}
    PenaltySlotState& operator=(const PenaltySlotState&) {
      if (slot_id >= 0) {
        PenaltySlotAllocator::instance().release(slot_id, seq_uid);
      }
      seq_uid = PenaltySlotAllocator::next_seq_uid();
      slot_id = -1;
      table_synced = false;
      return *this;
    }
    PenaltySlotState(PenaltySlotState&& other) noexcept
        : seq_uid(other.seq_uid),
          slot_id(other.slot_id),
          table_synced(other.table_synced) {
      other.slot_id = -1;
      other.table_synced = false;
    }
    PenaltySlotState& operator=(PenaltySlotState&& other) noexcept {
      if (this != &other) {
        if (slot_id >= 0) {
          PenaltySlotAllocator::instance().release(slot_id, seq_uid);
        }
        seq_uid = other.seq_uid;
        slot_id = other.slot_id;
        table_synced = other.table_synced;
        other.slot_id = -1;
        other.table_synced = false;
      }
      return *this;
    }
  };
  PenaltySlotState penalty_slot_state_;
};

}  // namespace xllm
