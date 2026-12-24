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
#include <memory>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/types.h"
#include "core/framework/constraint/json_object_grammar.h"
#include "core/framework/constraint/output_rows.h"
#include "core/framework/encoder_result.h"
#include "core/framework/model/model_input_params.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/platform/stream_event.h"
#include "framework/config/execution_config.h"
#include "framework/sampling/beam_searcher.h"
#include "framework/sampling/sampling_params.h"
#include "platform/device.h"
#include "runtime/dit_forward_params.h"

namespace xllm {

class HostKVLoadTask;
class KVTransferCompletion;
class PrefillLayerwiseForwardContext;

struct PendingKVTransfer {
  std::shared_ptr<KVTransferCompletion> completion;
  std::vector<std::string> canonical_request_ids;
  std::string kv_cache_transfer_mode;
  InstanceRole instance_role = InstanceRole::DEFAULT;
};

enum class KvSlotLayout : int8_t {
  LOGICAL_REAL = 0,  // Builder slots; input to prepare_cache_slots.
  NPU_CP_RECOVERED_PHYSICAL = 1,  // Already CP-expanded; skip re-prepare.
};

struct ForwardRuntimeState {
  torch::Tensor input_host_buffer;
  torch::Tensor device_input_buffer;
  bool input_host_buffer_has_layout = false;
  bool device_tensors_ready = false;
  KvSlotLayout kv_slot_layout = KvSlotLayout::LOGICAL_REAL;
  StreamEventPtr metadata_ready_event;
  std::vector<torch::Tensor> retained_device_tensors;
};

class ForwardInput;
class Stream;

namespace detail {

// The caller must retain any pinned input buffer until the asynchronous
// device upload has completed.
bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   const torch::Device& device,
                                   torch::ScalarType dtype,
                                   ForwardInput& output,
                                   bool materialize_device_buffer,
                                   bool non_blocking_device_upload);

bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   const torch::Device& device,
                                   ForwardInput& output);

bool unpack_from_input_host_buffer(const ForwardInput& input,
                                   const torch::Device& device,
                                   torch::ScalarType dtype,
                                   ForwardInput& output,
                                   bool materialize_device_buffer);

torch::Tensor normalize_positions_for_device(const torch::Tensor& positions);

}  // namespace detail

class WorkerType {
 public:
  enum Value : int8_t {
    INVALID = 0,
    LLM,      // LLM
    VLM,      // VLM
    DIT,      // DIT
    ELM,      // Embedding LM
    EVLM,     // Embedding VLM
    REC,      // Rec
    MMEVLM,   // Encoder Embedding VLM
    ENCODER,  // Disaggregated multimodal encoder (EPD E stage)
  };

  constexpr WorkerType(Value v) : value_(v) {}
  WorkerType(const std::string& str) {
    if (str == "LLM") {
      value_ = LLM;
    } else if (str == "VLM") {
      value_ = VLM;
    } else if (str == "DIT") {
      value_ = DIT;
    } else if (str == "ELM") {
      value_ = ELM;
    } else if (str == "EVLM") {
      value_ = EVLM;
    } else if (str == "REC") {
      value_ = REC;
    } else if (str == "MMEVLM") {
      value_ = MMEVLM;
    } else if (str == "ENCODER") {
      value_ = ENCODER;
    } else {
      value_ = INVALID;
    }
  }

  WorkerType() = delete;

  constexpr operator Value() const { return value_; }
  explicit operator bool() = delete;

  bool operator==(WorkerType rhs) const { return value_ == rhs.value_; }
  bool operator!=(WorkerType rhs) const { return value_ != rhs.value_; }
  bool operator==(Value rhs) const { return value_ == rhs; }
  bool operator!=(Value rhs) const { return value_ != rhs; }

  constexpr const char* to_string() const {
    if (this->value_ == LLM) {
      return "LLM";
    } else if (this->value_ == VLM) {
      return "VLM";
    } else if (this->value_ == DIT) {
      return "DIT";
    } else if (this->value_ == ELM) {
      return "ELM";
    } else if (this->value_ == EVLM) {
      return "EVLM";
    } else if (this->value_ == REC) {
      return "REC";
    } else if (this->value_ == MMEVLM) {
      return "MMEVLM";
    } else if (this->value_ == ENCODER) {
      return "ENCODER";
    } else {
      return "INVALID";
    }
  }

 private:
  Value value_;
};

class ForwardInput final {
 public:
  void wait_for_metadata(const Stream& stream) const;
  static bool supports_contiguous_buffer(const torch::Device& device);
  ForwardInput to(const torch::Device& device, torch::ScalarType dtype) const;
  bool to_contiguous_input_buffer(const torch::Device& device,
                                  ForwardInput& inputs) const;
  const torch::Tensor& host_token_ids() const;
  const torch::Tensor& host_positions() const;

  // flatten token ids
  torch::Tensor token_ids;
  // flatten positions
  torch::Tensor positions;
  torch::Tensor token_ids_host;
  torch::Tensor positions_host;
  ModelInputParams input_params;
  SamplingParameters sampling_params;
  std::vector<std::string> sample_sequence_ids;
  std::vector<int32_t> sample_prior_output_rows;
  std::vector<ConstraintState> json_object_states;
  std::vector<JsonObjectGrammarSnapshot> json_object_state_snapshots;
  // Flattened [sequence][draft position] flags produced during MTP
  // validation. This is execution-local metadata and is not transported.
  std::vector<uint8_t> json_object_invalid_draft;
  // Errors detected while aligning prior overlap output with grammar rows.
  std::vector<JsonObjectOutputError> json_object_errors;

  // If true, skip sampler forward and only keep logits.
  bool skip_sampling_for_logits_only = false;
  // Defer non-greedy fast_topk_sample to fused SampleVerifyGraph.
  bool defer_fast_topk_to_spec_verify = false;
  // If true, populate ForwardOutput.selected_hidden with hidden states matching
  // the `logits` selection layout. Used by DSpark ConfidenceHead which needs
  // pre-lm_head hidden states of the draft tokens.
  bool return_selected_hidden = false;

  // kv info for disaggregated prefill/decode
  std::vector<TransferKVInfo> transfer_kv_infos;

  ForwardRuntimeState runtime_;
};

ForwardInput make_llm_draft_input(const ForwardInput& target);

// output after forward execution
struct ForwardOutput {
  std::vector<std::string> encoder_traces;
  // Local runtime handle, not in proto/shm; metrics recording skips warmup.
  bool is_graph_warmup = false;
  // sample parameters for speculative decoding
  torch::Tensor do_sample;
  // whether to return logprobs
  bool logprobs = false;
  // max number of top logprobs in the batch
  int64_t max_top_logprobs = 0;
  SampleOutput sample_output;
  torch::Tensor next_tokens_host;
  // Local DFlash2 prefill metadata consumed before RPC or SHM serialization.
  torch::Tensor aux_hidden_restore_index;
  std::vector<std::optional<EncoderResult>> encoder_results;
  // Optional rows of the returned embeddings with live draft context KV.
  torch::Tensor draft_context_rows;
  // Actual layout of sample_output.embeddings returned by target prefill.
  PcpHiddenLayout hidden_layout;
  std::vector<JsonObjectOutputError> json_object_errors;
  std::vector<std::string> failed_request_ids;
  // Requests whose PUSH transfer ended without proof that the destination
  // buffers stopped being written. Always a subset of failed_request_ids; the
  // scheduler leases their Decode blocks when it releases the reservation.
  std::vector<std::string> unsafe_request_ids;
  // Keep no-sync inputs alive through every device use. Before releasing the
  // final references on a stream not ordered after their consumers, wait for
  // ready_event to complete on the host. Destroying ready_event is not a wait.
  // Composite workers append child outputs' retained inputs here. Local runtime
  // handles; not in proto/shm.
  std::vector<std::shared_ptr<ForwardInput>> retained_inputs;
  // Device-side readiness dependency for no-sync outputs. This local runtime
  // handle is intentionally not included in proto or shared-memory transport.
  StreamEventPtr ready_event;
  bool requires_host_retirement = false;
  // Worker-local async side-channel retirement handles (Host KV H2D, RDMA
  // PUSH, and layerwise Prefill KV writeback/PUSH). Never serialized into
  // proto or shared memory; retired by WorkerService::GetLastStepResult.
  std::shared_ptr<HostKVLoadTask> pending_host_kv_load;
  std::vector<PendingKVTransfer> pending_kv_transfers;
  std::vector<std::shared_ptr<PrefillLayerwiseForwardContext>>
      pending_prefill_kv_contexts;
  // Local marker consumed after verified tokens are available on the host.
  bool is_speculative_verify = false;
  std::vector<char> speculative_constrained_mask;
  // Sampling publishes processed logits, possibly with a promoted dtype.
  // Logits-only execution returns raw model logits instead.
  torch::Tensor logits;
  // Sparse top-K target distribution [M, K] (int32 ids, fp32 probs) from
  // TP-sharded fused non-greedy sampling for sparse speculative verification.
  torch::Tensor sparse_target_ids;
  torch::Tensor sparse_target_probs;
  // Zero-copy precomputed local vocab logits for SampleVerifyGraph.
  torch::Tensor precomputed_local_logits;
  bool precomputed_local_logits_is_static = false;
  torch::Tensor draft_token_ids;
  torch::Tensor draft_logits;
  // Local-only speculative tree-verify metadata (not serialized via proto/SHM).
  // When defined, draft_verify_positions is 1-D contiguous int32/int64 of
  // length B * (num_speculative_tokens + 1); full-suffix skip may leave it
  // undefined with draft_tree_verify == true.
  torch::Tensor draft_verify_positions;
  bool draft_tree_verify = false;
  torch::Tensor draft_confidence_probs;
  torch::Tensor embedding;
  // Selected hidden states matching `logits` layout: [num_selected,
  // hidden_dim]. Populated when a speculative worker asks for the pre-lm_head
  // hidden (e.g. DSpark's ConfidenceHead needs the draft-step hidden). Only
  // computed when `input.return_selected_hidden` is true.
  torch::Tensor selected_hidden;
  // Backend-neutral state for the next MTP draft step.
  MtpTopkStatePtr mtp_topk_state;

  // for eplb, collect the tokens load of experts on each worker.
  torch::Tensor expert_load_data;
  // EPLB prepare-attempt token completed by this worker.
  int64_t prepared_token = -1;

  BeamSearchOutput beam_search_output;

  // dit output data
  DiTForwardOutput dit_forward_output;
};

inline ForwardOutput make_failed_output(
    std::vector<std::string> failed_request_ids,
    std::vector<std::string> unsafe_request_ids) {
  ForwardOutput output;
  output.failed_request_ids = std::move(failed_request_ids);
  output.unsafe_request_ids = std::move(unsafe_request_ids);
  return output;
}

inline std::optional<ForwardOutput> make_non_driver_forward_output(
    ForwardOutput output,
    std::vector<std::string> failed_request_ids,
    std::vector<std::string> unsafe_request_ids,
    bool eplb_enabled) {
  output.failed_request_ids = std::move(failed_request_ids);
  output.unsafe_request_ids = std::move(unsafe_request_ids);
  if (eplb_enabled || !output.failed_request_ids.empty() ||
      !output.unsafe_request_ids.empty()) {
    return output;
  }
  return std::nullopt;
}

inline void copy_retained_inputs(ForwardOutput& destination,
                                 const ForwardOutput& source) {
  destination.retained_inputs.insert(destination.retained_inputs.end(),
                                     source.retained_inputs.begin(),
                                     source.retained_inputs.end());
}

inline void transfer_retained_inputs(ForwardOutput& destination,
                                     ForwardOutput& source) {
  CHECK_NE(&destination, &source)
      << "transfer_retained_inputs cannot alias source and destination";
  destination.retained_inputs.insert(
      destination.retained_inputs.end(),
      std::make_move_iterator(source.retained_inputs.begin()),
      std::make_move_iterator(source.retained_inputs.end()));
  source.retained_inputs.clear();
  destination.pending_kv_transfers.insert(
      destination.pending_kv_transfers.end(),
      std::make_move_iterator(source.pending_kv_transfers.begin()),
      std::make_move_iterator(source.pending_kv_transfers.end()));
  source.pending_kv_transfers.clear();
  destination.pending_prefill_kv_contexts.insert(
      destination.pending_prefill_kv_contexts.end(),
      std::make_move_iterator(source.pending_prefill_kv_contexts.begin()),
      std::make_move_iterator(source.pending_prefill_kv_contexts.end()));
  source.pending_prefill_kv_contexts.clear();
}

struct RawSampleOutput {
  std::vector<RawToken> tokens;  // num tokens
  // multimodal embedding output for this sequence
  std::vector<torch::Tensor> mm_embeddings;
  std::optional<EncoderResult> encoder_result;
  // Presence is distinct from a legitimate {0, 0} verify round.
  std::optional<SpeculativeTokenStats> speculative_token_stats;
};

struct RawForwardOutput {
  std::vector<std::string> encoder_traces;
  std::vector<RawSampleOutput> outputs;  // num seqs
  // CTC outputs indexed by batch position, independent of sampled rows.
  std::vector<MMDict> mm_dict_vec;
  std::vector<JsonObjectOutputError> json_object_errors;
  std::vector<std::string> failed_request_ids;
  std::vector<std::string> unsafe_request_ids;
  std::vector<int64_t> expert_load_data;
  int64_t prepared_token = -1;
  // beam search kernel output
  std::vector<int32_t> src_seq_idxes;
  std::vector<int32_t> out_tokens;
  std::vector<float> out_logprobs;

  // dit output data
  DiTForwardOutput dit_forward_output;
};

}  // namespace xllm
