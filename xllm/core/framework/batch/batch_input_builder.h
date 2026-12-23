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

// batch_input_builder.h
#pragma once

#include <torch/torch.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/multimodal/mm_data.h"
#include "framework/request/sequence.h"
#include "runtime/forward_params.h"
#include "util/threadpool.h"

namespace xllm {

struct ModelArgs;
namespace runtime {
class Options;
}  // namespace runtime

TransferKVInfo build_step_transfer_info(
    const TransferKVInfo& full_info,
    Sequence& sequence,
    uint32_t seq_len,
    uint32_t kv_split_size,
    std::vector<std::function<void()>>* sequence_updates = nullptr);

// A transport candidate owns its input and deferred sequence updates. Dropping
// it leaves sequences untouched; commit materializes and applies the updates.
// Sequence pointers in deferred updates are non-owning. Keep their owners alive
// and commit before result processing can replace the Sequence objects.
class PreparedForwardInput final {
 public:
  PreparedForwardInput() = default;
  PreparedForwardInput(PreparedForwardInput&&) = default;
  PreparedForwardInput& operator=(PreparedForwardInput&&) = default;
  PreparedForwardInput(const PreparedForwardInput&) = delete;
  PreparedForwardInput& operator=(const PreparedForwardInput&) = delete;

  ForwardInput& input() { return input_; }
  const ForwardInput& input() const { return input_; }
  ForwardInput commit_sequence_updates() &&;

 private:
  friend class BatchInputBuilder;
  ForwardInput input_;
  std::vector<std::function<void()>> sequence_updates_;
  bool committed_ = false;
};

class BatchInputBuilder {
 public:
  explicit BatchInputBuilder(
      const std::vector<Sequence*>& sequences,
      const std::vector<uint32_t>& allowed_max_tokens,
      const std::vector<torch::Tensor>& input_embeddings_vec,
      const std::vector<MMData>& mm_data_vec,
      // for beam-search
      std::vector<BlockTransferInfo>* swap_block_transfer_infos,
      const uint64_t batch_id,
      const ModelArgs* args,
      BatchForwardType batch_forward_type,
      int32_t cp_size = 1,
      ThreadPool* thread_pool = nullptr,
      bool commit_sequence_state = true,
      std::string_view speculative_algorithm = {},
      const runtime::Options* runtime_options = nullptr);

  ForwardInput build_forward_input(uint32_t num_decoding_tokens,
                                   uint32_t min_decoding_batch_size);

  PreparedForwardInput build_prepared_forward_input();

 private:
  bool commit_sequence_state_ = true;
  int32_t block_table_padding_ = 0;
  bool dsv41_local_suffix_enabled_ = false;

  // Core building methods
  void process_sequences_multithreaded();
  ForwardInput state_to_forward_input();
  void padding_decode_batch_size(uint32_t num_decoding_tokens,
                                 uint32_t min_decoding_batch_size);

  void process_swap_block_infos(ForwardInput& forward_input);

  struct BuilderState {
    std::vector<std::function<void()>> sequence_updates;
    // Token and position data
    std::vector<int32_t> flatten_tokens_vec;
    std::vector<int32_t> flatten_positions_vec;
    std::vector<torch::Tensor> mrope_positions_vec;

    // Sampling data
    std::vector<const RequestSamplingParam*> sampling_params;
    std::vector<ConstraintState> json_object_states;
    std::vector<std::string> sample_sequence_ids;
    std::vector<int32_t> sample_prior_output_rows;
    std::vector<int32_t> selected_token_idxes;
    std::vector<int32_t> sample_idxes;

    // LoRA adapter int_id per sequence, index-aligned with q_seq_lens.
    // Consumed by ModelInputParams::to(device) to build adapter_ids_per_token.
    std::vector<uint64_t> adapter_ids;

    // Unique token tracking
    std::vector<std::vector<int64_t>> unique_token_ids_vec;
    std::vector<std::vector<int32_t>> unique_token_counts_vec;
    std::vector<int32_t> unique_token_lens_vec;
    // GPU-resident penalty table slot ids + one-shot init mask.
    std::vector<int32_t> penalty_slot_ids;
    std::vector<uint8_t> penalty_init_mask;

    // Sequence metadata
    BatchForwardType batch_forward_type;
    uint32_t max_seq_len = 0;
    uint32_t q_max_seq_len = 0;
    // Authoritative request-scoped execution counts. Keep these independent
    // from backend-specific attention layouts such as q_seq_lens.
    std::vector<int32_t> num_scheduled_tokens;
    std::vector<int32_t> num_computed_tokens;
    std::vector<int32_t> engram_lookback_token_ids;
    std::vector<uint8_t> is_prefilling;
    std::vector<uint64_t> sequence_instance_ids;
    // Tracking token counts in KV cache for linear-attention state setup.
    std::vector<int32_t> kv_cache_tokens_nums;
#if defined(USE_NPU)
    std::vector<int32_t> seq_lens;
    std::vector<int32_t> q_seq_lens;
#elif defined(USE_MLU) || defined(USE_CUDA) || defined(USE_ILU) || \
    defined(USE_DCU) || defined(USE_MUSA)
    std::vector<int32_t> seq_lens = {0};    // cu_seq_lens
    std::vector<int32_t> q_seq_lens = {0};  // q_cu_seq_len
#endif

    // Cache and block data
    std::vector<int32_t> new_token_slot_ids;
    // Unified per-BlockType 2D block tables:
    //   KV / SWA: [batch_size][block_ids]
    //   LINEAR: [batch_size][2] ({write_id, read_id})
    //   EMBEDDING: [last_chunk_or_decode_seqs][1] ({embedding_id})
    std::map<BlockType, std::vector<std::vector<int32_t>>> typed_block_tables;

    // Additional data
    std::vector<std::string> request_ids;
    std::vector<std::string> sequence_attach_ids;
    std::vector<int32_t> extra_token_ids;
    std::vector<int32_t> engram_history;
    std::vector<int32_t> local_suffix_draft_tokens;
    std::vector<int32_t> eplb_decode_token_mask;
    std::vector<int32_t> mtp_bootstrap_row_idxes;
    std::vector<torch::Tensor> mtp_bootstrap_embeddings;
    std::vector<TransferKVInfo> transfer_kv_infos;
    std::vector<MMData> scheduled_mm_data_vec;

    // for continuous kvcache
    std::vector<int64_t> new_cache_slot_offsets;  //[n_tokens]
    std::vector<int64_t> kv_cache_start_offsets;  //[n_seq]

    // for flashinfer
    std::vector<int32_t> paged_kv_indptr = {0};
    std::vector<int32_t> paged_kv_indices;
    std::vector<int32_t> paged_kv_last_page_len;
  };

  void apply_or_defer(BuilderState& state, std::function<void()> update);

  // Helper methods for sequence processing
  void process_single_sequence(int32_t seq_index,
                               BuilderState* state_ptr = nullptr);
  void process_multi_modal_inputs(Sequence* sequence,
                                  uint32_t n_kv_cache_tokens,
                                  uint32_t q_seq_len,
                                  int32_t seq_index,
                                  BuilderState* state_ptr = nullptr);
  void extract_tokens_and_positions(Sequence* sequence,
                                    uint32_t n_kv_cache_tokens,
                                    uint32_t seq_len,
                                    BuilderState* state_ptr = nullptr);
  void append_linear_state_row(Sequence* sequence, BuilderState& state);
  torch::Tensor get_mrope_positions(Sequence* sequence,
                                    uint32_t start,
                                    uint32_t end,
                                    BuilderState& state);

  void handle_sampling_parameters(Sequence* sequence,
                                  BuilderState* state_ptr = nullptr);
  void init_musa_gpu_penalty_table();
  void populate_gpu_penalty_table_entry(Sequence* sequence,
                                        BuilderState& state);
  // Turns the sequence's full request-scoped PD mapping into this step's
  // chunk and queues it when it carries blocks to push.
  void append_pd_transfer(Sequence* sequence,
                          uint32_t seq_len,
                          BuilderState& state) const;
  void setup_kv_cache_info(Sequence* sequence,
                           uint32_t n_kv_cache_tokens,
                           uint32_t seq_len,
                           uint32_t q_seq_len,
                           BuilderState* state_ptr = nullptr);

  const std::vector<Sequence*>& sequences_;
  const std::vector<uint32_t>& allowed_max_tokens_;
  const std::vector<torch::Tensor>& input_embeddings_vec_;
  std::vector<MMData> mm_data_vec_;
  const ModelArgs* args_;
  // Engine Options that actually drives the Worker; null means "unknown" and
  // keeps constraint snapshots conservatively.
  const runtime::Options* runtime_options_ = nullptr;
  // Explicit algorithm passed by the engine (empty means unspecified). It is
  // kept as a conservative legacy signal in addition to the Options snapshot.
  std::string speculative_algorithm_;

  // Builder state
  BuilderState state_;

  // Configuration
  const bool enable_xgrammar_output_;
  bool enable_json_object_output_ = true;
  bool use_mrope_ = false;
  uint32_t num_sequences_ = 0;
  bool need_unique_tokens_ = false;
  bool use_gpu_penalty_table_ = false;
  std::vector<uint64_t> protected_penalty_uids_;
  bool build_eplb_decode_token_mask_ = false;
  int32_t cp_size_ = 1;

  // copy in and out cache contents
  std::vector<BlockTransferInfo>* swap_block_transfer_infos_ = nullptr;

  // thread pool for multithreaded processing, not owned
  ThreadPool* thread_pool_ = nullptr;
  uint64_t batch_id_;
};

}  // namespace xllm
