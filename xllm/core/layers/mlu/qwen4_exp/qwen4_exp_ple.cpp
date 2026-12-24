/* Copyright 2026 The xLLM Authors. All Rights Reserved.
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
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ple.h"

#include <cnrt.h>
#include <framework/core/MLUEvent.h>
#include <framework/core/stream_guard.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <optional>
#include <span>

#include "core/common/constants.h"
#include "core/kernels/mlu/bangc/include/ple.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ops.h"
#include "core/layers/mlu/qwen4_exp/qwen4_exp_ple_cpu.h"
namespace xllm::layer {
class Qwen4ExpPLEImpl::DecodeState final {
 public:
  const std::vector<int32_t>& read_slots() const {
    return commit_read_slots_.empty() ? commit_write_slots_
                                      : commit_read_slots_;
  }

  bool supports_batched_history() const {
    const size_t batch = commit_write_slots_.size();
    return !commit_is_spec_verify_ && batched_histories_.defined() &&
           commit_totals_.size() == batch && read_slots().size() == batch &&
           q_lens_.size() == batch && batch >= 2 && batch <= 128 &&
           std::all_of(q_lens_.begin(), q_lens_.end(), [](int32_t q) {
             return q == 1;
           });
  }

  torch::Tensor device_tokens_;
  torch::Tensor host_tokens_;
  torch::Tensor host_history_;
  torch::Tensor host_lengths_;
  torch::Tensor host_embeddings_;
  torch::Tensor embeddings_;
  torch::Tensor multipliers_;
  torch::Tensor sizes_;
  torch::Tensor offsets_;
  std::vector<torch::Tensor> shards_;
  std::vector<torch::Tensor> histories_;
  torch::Tensor batched_histories_;
  // Graphs retain these weight buffers until their DecodeState is destroyed.
  torch::Tensor bangc_projection_weight_;
  torch::Tensor bangc_head_scales_;
  torch::Tensor bangc_tap_weights_;
  torch::Tensor bangc_projection_;
  torch::Tensor bangc_values_;
  torch::Tensor bangc_normalized_;
  torch::Tensor bangc_output_;
  // The generic path uses FP32 intermediates and arbitrary positive Q.
  torch::Tensor bangc_general_histories_;
  torch::Tensor bangc_general_values_;
  torch::Tensor bangc_general_normalized_;
  torch::Tensor bangc_general_output_;
  torch::Tensor bangc_key_scale_;
  torch::Tensor bangc_query_scale_;
  torch::Tensor bangc_conv_scale_;
  int64_t weight_version_ = 0;
  std::vector<int32_t> q_lens_;
  std::vector<int32_t> commit_totals_;
  std::vector<int32_t> commit_write_slots_;
  std::vector<int32_t> commit_read_slots_;
  bool commit_is_spec_verify_ = false;
  std::vector<int64_t> expected_lengths_;
  std::vector<int64_t> source_slots_;
  int64_t ngram_size_ = 0;
  int64_t heads_per_ngram_ = 0;
  int64_t eos_ = 0;
  std::unique_ptr<qwen4_exp::PleCpuLookup> lookup_;
  std::optional<torch_mlu::MLUStream> lookup_stream_;
  torch_mlu::MLUEvent tokens_ready_;
  torch_mlu::MLUEvent lookup_ready_;
  std::atomic<bool> failed_{false};
  char error_[512] = {};

  void prepare_lookup() {
    auto& ple = *this;
    const int64_t tokens = host_tokens_.numel();
    auto integers = [](const torch::Tensor& tensor) {
      CHECK(tensor.device().is_cpu());
      CHECK_EQ(tensor.scalar_type(), torch::kInt64);
      CHECK(tensor.is_contiguous());
      const int64_t* values = tensor.data_ptr<int64_t>();
      return std::vector<int64_t>(values, values + tensor.numel());
    };
    std::vector<qwen4_exp::PleCpuEmbeddingShard> shards;
    shards.reserve(ple.shards_.size());
    for (const torch::Tensor& shard : ple.shards_) {
      CHECK(shard.device().is_cpu());
      CHECK_EQ(shard.dim(), 2);
      CHECK(shard.is_contiguous());
      shards.emplace_back(qwen4_exp::PleCpuEmbeddingShard{
          shard.data_ptr(),
          shard.size(0),
          shard.size(1) * static_cast<int64_t>(shard.element_size()),
          std::make_shared<torch::Tensor>(shard)});
    }
    ple.lookup_ =
        std::make_unique<qwen4_exp::PleCpuLookup>(std::move(shards),
                                                  integers(ple.multipliers_),
                                                  integers(ple.sizes_),
                                                  integers(ple.offsets_),
                                                  ple.heads_per_ngram_,
                                                  ple.eos_,
                                                  tokens);
  }

  static void lookup(void* data) noexcept {
    auto& state = *static_cast<DecodeState*>(data);
    // This is a C ABI boundary: record an exception, then fail after the queue
    // finishes. Never launch device operations or recover with neutral rows.
    try {
      torch::NoGradGuard guard;
      if (state.host_lengths_.defined()) {
        const int64_t* lengths = state.host_lengths_.data_ptr<int64_t>();
        for (size_t seq = 0; seq < state.expected_lengths_.size(); ++seq) {
          CHECK_EQ(lengths[seq], state.expected_lengths_[seq])
              << "PLE PD state is missing or has an inconsistent committed "
                 "length, row="
              << seq << ", source_slot=" << state.source_slots_[seq];
        }
      }
      state.lookup_->lookup_batch(
          {state.host_tokens_.data_ptr<int64_t>(),
           static_cast<size_t>(state.host_tokens_.numel())},
          {state.host_history_.data_ptr<int64_t>(),
           static_cast<size_t>(state.host_history_.numel())},
          state.q_lens_,
          {static_cast<std::byte*>(state.host_embeddings_.data_ptr()),
           static_cast<size_t>(state.host_embeddings_.numel()) *
               state.host_embeddings_.element_size()});
    } catch (const std::exception& error) {
      std::snprintf(state.error_, sizeof(state.error_), "%s", error.what());
      state.failed_.store(true, std::memory_order_release);
    }
  }
};

Qwen4ExpPLEImpl::Qwen4ExpPLEImpl(const ModelContext& context)
    : args_(context.get_model_args()), options_(context.get_tensor_options()) {
  embedding_shards_.resize(args_.split_ngram_parts());
}
Qwen4ExpPLEImpl::~Qwen4ExpPLEImpl() = default;
void Qwen4ExpPLEImpl::load_state_dict(const StateDict& dict) {
  bool projection_changed = false;
  bool head_scales_changed = false;
  for (const auto& [name, unused] : dict) {
    auto value = dict.get_tensor(name);
    const std::string shard_prefix = "ple_embedding.ngram_embedding.shard_";
    if (name.starts_with(shard_prefix)) {
      const int64_t shard = std::stoll(name.substr(shard_prefix.size()));
      CHECK_GE(shard, 0);
      CHECK_LT(shard, embedding_shards_.size());
      // Borrow mmap storage. The model retains its loader for this lifetime.
      embedding_shards_[shard] = value;
      continue;
    }
    const bool host = name.starts_with("ple_embedding.");
    if (!host) {
      CHECK(!name.ends_with(".weight_scale") && !name.ends_with(".qweight"))
          << "Qwen4ExpPLE does not support quantized weight " << name;
      CHECK(value.is_floating_point())
          << "Qwen4ExpPLE does not support quantized weight " << name
          << " with dtype " << value.scalar_type();
    }
    weights_[name] = value
                         .to(host ? torch::TensorOptions()
                                        .device(torch::kCPU)
                                        .dtype(value.scalar_type())
                                  : options_)
                         .clone();
    projection_changed |=
        name == "key_proj.weight" || name == "value_proj.weight";
    if (name.starts_with("norm_")) {
      head_scales_changed = true;
      norms_[name].load_weight(
          weights_.at(name), args_.hidden_size(), args_.rms_norm_eps());
    } else if (name == "conv1d.weight") {
      conv_weight_ = weights_.at(name)
                         .select(/*dim=*/1, /*index=*/0)
                         .to(torch::kFloat32)
                         .transpose(/*dim0=*/0, /*dim1=*/1)
                         .contiguous();
    }
  }
  ++weight_version_;
  const int64_t hidden = args_.hidden_size();
  const int64_t width = args_.hc_mult() * hidden;
  const bool supported = (hidden == 2560 || hidden == 2048) &&
                         args_.hc_mult() == 4 && args_.ngram_size() == 3 &&
                         args_.ple_conv_kernel_size() == 4 &&
                         static_cast<float>(args_.rms_norm_eps()) == 1.0e-6f &&
                         options_.dtype() == torch::kBFloat16 &&
                         options_.device().is_privateuseone() &&
                         weights_.contains("key_proj.weight") &&
                         weights_.contains("value_proj.weight");
  if (!supported) {
    return;
  }
  const torch::Tensor& key_weight = weights_.at("key_proj.weight");
  const torch::Tensor& value_weight = weights_.at("value_proj.weight");
  int32_t clusters = 0;
  int32_t cores = 0;
  CHECK_EQ(cnrtDeviceGetAttribute(
               &clusters, cnrtAttrClusterCount, key_weight.get_device()),
           cnrtSuccess);
  CHECK_EQ(cnrtDeviceGetAttribute(
               &cores, cnrtAttrMcorePerCluster, key_weight.get_device()),
           cnrtSuccess);
  if (clusters < 8 || cores != 4) {
    return;
  }
  // Other embedding widths continue through the existing model implementation.
  if (key_weight.sizes() != torch::IntArrayRef({width, hidden}) ||
      value_weight.sizes() != torch::IntArrayRef({hidden, hidden})) {
    bangc_projection_weight_ = torch::Tensor();
    bangc_head_scales_ = torch::Tensor();
    return;
  }
  torch::DeviceGuard guard(key_weight.device());
  if (projection_changed) {
    const torch::Tensor combined = torch::cat({key_weight, value_weight}, 0);
    bangc_projection_weight_ = torch::empty_like(combined);
    kernel::mlu::bangc::ple_pack_projection_out(combined,
                                                bangc_projection_weight_);
    // combined is temporary; preparation completes before it is released.
    torch_mlu::getCurrentMLUStream(key_weight.get_device()).synchronize();
  }
  if ((projection_changed || head_scales_changed) &&
      norms_.contains("norm_key.weight") &&
      norms_.contains("norm_query.weight") &&
      norms_.contains("norm_conv.weight")) {
    bangc_head_scales_ = torch::Tensor();
    if (norms_.at("norm_key.weight").scale().numel() != width ||
        norms_.at("norm_query.weight").scale().numel() != width ||
        norms_.at("norm_conv.weight").scale().numel() != width) {
      return;
    }
    bangc_head_scales_ = torch::empty({4, 2, hidden}, key_weight.options());
    kernel::mlu::bangc::ple_prepare_head_out(
        norms_.at("norm_key.weight").scale(),
        norms_.at("norm_query.weight").scale(),
        norms_.at("norm_conv.weight").scale(),
        bangc_head_scales_);
    torch_mlu::getCurrentMLUStream(key_weight.get_device()).synchronize();
  }
}
void Qwen4ExpPLEImpl::verify_loaded_weights(const std::string& prefix) const {
  for (const auto& shard : embedding_shards_) {
    CHECK(shard.defined()) << prefix << "missing PLE shard";
  }
  for (const std::string& name : {"key_proj.weight",
                                  "value_proj.weight",
                                  "norm_key.weight",
                                  "norm_query.weight",
                                  "norm_conv.weight",
                                  "conv1d.weight",
                                  "ple_embedding.layer_multipliers",
                                  "ple_embedding.ngram_heads_vocab_sizes",
                                  "ple_embedding.ngram_heads_offsets"}) {
    CHECK(weights_.contains(name)) << prefix << name;
  }
}
void Qwen4ExpPLEImpl::initialize_request_state(KVCache& cache) {
  CHECK(!request_tokens_.defined());
  // Binding only: framework allocation and slot operations own the storage.
  request_cache_ = &cache;
  request_tokens_ = cache.get_request_state(KVCacheTensorRole::PLE_TOKENS);
  request_conv_ = cache.get_request_state(KVCacheTensorRole::PLE_CONV);
  request_length_ = cache.get_request_state(KVCacheTensorRole::PLE_LENGTH);
}

Qwen4ExpPLEImpl::PleState Qwen4ExpPLEImpl::prepare_ple_state(
    int64_t slot,
    int64_t read_slot,
    int64_t length,
    int64_t total,
    const torch::TensorOptions& options) {
  const int64_t history_len =
      (args_.ple_conv_kernel_size() - 1) * args_.ngram_size();
  const int64_t streams = args_.hc_mult();
  const int64_t width = args_.hidden_size();
  if (request_tokens_.defined()) {
    CHECK_GE(slot, 0);
    CHECK_LT(slot, request_tokens_.size(0));
    if (total == length) {
      // Keep prepare read-only so a new prefill reusing a slot cannot wipe
      // another row's source slot before it is read.
      return {torch::full(
                  {args_.ngram_size() - 1}, args_.eos_token_id(), torch::kLong),
              torch::zeros({history_len, streams * width}, options),
              0};
    }
    CHECK_GE(read_slot, 0);
    CHECK_LT(read_slot, request_tokens_.size(0));
    // Absolute lengths select a bounded ring of accepted-prefix checkpoints.
    // Read registered storage after every transfer or slot reuse; the host
    // lookup validates the exact length, including across ring wraparound.
    const int64_t checkpoint = (total - length) % request_length_.size(1);
    return {request_tokens_[read_slot][checkpoint],
            request_conv_[read_slot][checkpoint],
            total - length};
  }
  PleState state;
  if (total == length) {
    state.tokens = torch::full(
        {args_.ngram_size() - 1}, args_.eos_token_id(), torch::kLong);
    state.conv = torch::zeros({history_len, streams * width}, options);
    state.length = 0;
  } else {
    state = ple_states_.at(read_slot);
  }
  CHECK(state.tokens.defined())
      << "PLE continuation has no committed request state";
  const int64_t committed_length = total - length;
  const int64_t accepted = committed_length - state.length;
  CHECK_GE(accepted, 0);
  CHECK_LE(accepted, state.conv.size(0) - history_len)
      << "Missing accepted PLE prefix checkpoint";
  state.tokens = state.tokens.slice(
      /*dim=*/0, accepted, accepted + args_.ngram_size() - 1);
  state.conv = state.conv.slice(/*dim=*/0, accepted, accepted + history_len);
  state.length = committed_length;
  return state;
}
void Qwen4ExpPLEImpl::prepare_ple_decode(DecodeState& state,
                                         const ModelInputParams& params) {
  CHECK_EQ(state.weight_version_, weight_version_)
      << "PLE weights changed; recreate decode state and recapture its graph";
  const auto totals = qwen4_exp::request_lengths(params, false);
  CHECK_EQ(params.embedding.linear_state_ids.size(), state.q_lens_.size());
  state.commit_totals_ = totals;
  state.commit_write_slots_ = params.embedding.linear_state_ids;
  state.commit_read_slots_ = params.embedding.linear_state_read_ids;
  state.commit_is_spec_verify_ = params.has_verification_queries();
  const auto& slots = state.commit_write_slots_;
  if (request_tokens_.defined() && state.supports_batched_history() &&
      state.host_lengths_.defined() &&
      state.expected_lengths_.size() == slots.size() &&
      state.source_slots_.size() == slots.size() &&
      std::all_of(
          totals.begin(), totals.end(), [](int32_t t) { return t > 1; }) &&
      std::all_of(slots.begin(),
                  slots.end(),
                  [capacity = request_tokens_.size(0)](int32_t slot) {
                    return slot > kPaddingLinearStateId && slot < capacity;
                  })) {
    const auto& sources = state.read_slots();
    const torch::Tensor metadata =
        kernel::mlu::bangc::try_ple_prepare_decode(request_conv_,
                                                   request_tokens_,
                                                   request_length_,
                                                   state.batched_histories_,
                                                   sources);
    if (metadata.defined()) {
      const int64_t batch = slots.size();
      state.host_history_.copy_(
          metadata.narrow(0, 0, 2 * batch).view({batch, 2}),
          /*non_blocking=*/true);
      state.host_lengths_.copy_(metadata.narrow(0, 2 * batch, batch),
                                /*non_blocking=*/true);
      for (size_t i = 0; i < slots.size(); ++i) {
        state.expected_lengths_[i] = totals[i] - 1;
        state.source_slots_[i] = sources[i];
      }
      return;
    }
  }

  for (size_t seq = 0; seq < state.q_lens_.size(); ++seq) {
    const int64_t slot = params.embedding.linear_state_ids[seq];
    if (slot <= kPaddingLinearStateId) {
      state.host_history_[seq].fill_(state.eos_);
      state.histories_[seq].zero_();
      if (state.host_lengths_.defined()) {
        state.host_lengths_[seq].zero_();
        state.expected_lengths_[seq] = 0;
        state.source_slots_[seq] = slot;
      }
      continue;
    }
    const int64_t read_slot =
        params.embedding.linear_state_read_ids.empty()
            ? slot
            : params.embedding.linear_state_read_ids.at(seq);
    auto source = prepare_ple_state(slot,
                                    read_slot,
                                    state.q_lens_[seq],
                                    totals[seq],
                                    state.embeddings_.options());
    state.host_history_[seq].copy_(source.tokens, /*non_blocking=*/true);
    if (state.host_lengths_.defined()) {
      if (totals[seq] == state.q_lens_[seq]) {
        state.host_lengths_[seq].zero_();
        state.expected_lengths_[seq] = 0;
        state.source_slots_[seq] = slot;
      } else {
        state.host_lengths_.narrow(0, seq, 1).copy_(
            request_length_[read_slot].narrow(
                0, source.length % request_length_.size(1), 1),
            /*non_blocking=*/true);
        state.expected_lengths_[seq] = source.length;
        state.source_slots_[seq] = read_slot;
      }
    }
    state.histories_[seq]
        .slice(/*dim=*/0, /*start=*/0, source.conv.size(0))
        .copy_(source.conv);
  }
}

void Qwen4ExpPLEImpl::prefetch_ple_decode(DecodeState& state,
                                          const torch::Tensor& tokens) {
  CHECK(state.lookup_stream_.has_value());
  const torch_mlu::MLUStream main_stream = torch_mlu::getCurrentMLUStream();
  state.device_tokens_.copy_(tokens);
  state.tokens_ready_.place(main_stream);
  state.tokens_ready_.wait(*state.lookup_stream_);
  {
    torch_mlu::mlu::MLUStreamGuard guard(*state.lookup_stream_);
    state.host_tokens_.copy_(state.device_tokens_, /*non_blocking=*/true);
    CHECK_EQ(cnrtInvokeHostFunc(
                 state.lookup_stream_->stream(), DecodeState::lookup, &state),
             cnrtSuccess);
    state.embeddings_.copy_(state.host_embeddings_, /*non_blocking=*/true);
    state.lookup_ready_.place(*state.lookup_stream_);
  }
}

torch::Tensor Qwen4ExpPLEImpl::ple_decode_compute(const torch::Tensor& x,
                                                  DecodeState& state,
                                                  bool add_outer_residual) {
  state.lookup_ready_.wait(torch_mlu::getCurrentMLUStream());
  auto w = [&](const std::string& key) { return weights_.at(key); };
  if (add_outer_residual && state.bangc_output_.defined() &&
      x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
      x.sizes() == state.bangc_output_.sizes()) {
    CHECK_EQ(state.weight_version_, weight_version_);
    kernel::mlu::bangc::ple_forward_out(state.embeddings_,
                                        x,
                                        state.bangc_projection_weight_,
                                        state.bangc_head_scales_,
                                        state.bangc_tap_weights_,
                                        state.batched_histories_,
                                        state.bangc_projection_,
                                        state.bangc_values_,
                                        state.bangc_normalized_,
                                        state.bangc_output_);
    return state.bangc_output_;
  }
  if (add_outer_residual && state.bangc_general_output_.defined() &&
      x.is_contiguous() && x.scalar_type() == torch::kBFloat16 &&
      x.sizes() == state.bangc_general_output_.sizes()) {
    CHECK_EQ(state.weight_version_, weight_version_);
    const torch::Tensor keys =
        torch::linear(state.embeddings_, w("key_proj.weight"));
    const torch::Tensor values =
        torch::linear(state.embeddings_, w("value_proj.weight"));
    kernel::mlu::bangc::ple_head_general_out(keys,
                                             values,
                                             x,
                                             state.bangc_key_scale_,
                                             state.bangc_query_scale_,
                                             state.bangc_conv_scale_,
                                             state.bangc_general_values_,
                                             state.bangc_general_normalized_);
    if (state.bangc_general_histories_.defined()) {
      kernel::mlu::bangc::ple_tail_general_out(state.bangc_general_values_,
                                               state.bangc_general_normalized_,
                                               state.bangc_general_histories_,
                                               state.bangc_tap_weights_,
                                               x,
                                               state.bangc_general_output_);
    } else {
      int64_t begin = 0;
      for (size_t seq = 0; seq < state.q_lens_.size(); ++seq) {
        const int64_t end = begin + state.q_lens_[seq];
        const torch::Tensor seq_values =
            state.bangc_general_values_.slice(/*dim=*/0, begin, end);
        const torch::Tensor seq_normalized =
            state.bangc_general_normalized_.slice(/*dim=*/0, begin, end);
        const torch::Tensor seq_hidden = x.slice(/*dim=*/0, begin, end);
        torch::Tensor seq_output =
            state.bangc_general_output_.slice(/*dim=*/0, begin, end);
        torch::Tensor seq_history = state.histories_[seq].unsqueeze(/*dim=*/0);
        kernel::mlu::bangc::ple_tail_general_out(seq_values,
                                                 seq_normalized,
                                                 seq_history,
                                                 state.bangc_tap_weights_,
                                                 seq_hidden,
                                                 seq_output);
        begin = end;
      }
    }
    return state.bangc_general_output_;
  }
  // Preserve the unfused BF16 intermediates for configurations and callers
  // outside the prepared BangC paths, including forward() without a residual.
  const torch::Tensor values = project_values(x, state.embeddings_);
  const torch::Tensor normalized =
      norms_.at("norm_conv.weight").forward(values);
  torch::Tensor output = torch::empty_like(x);
  if (add_outer_residual && args_.hidden_size() == 2048 &&
      args_.hc_mult() == 4 &&
      kernel::mlu::bangc::try_ple_update_decode(values,
                                                normalized,
                                                state.batched_histories_,
                                                conv_weight_,
                                                x,
                                                output)) {
    return output;
  }
  int64_t begin = 0;
  for (size_t seq = 0; seq < state.q_lens_.size(); ++seq) {
    const int64_t length = state.q_lens_[seq];
    auto value = values.slice(0, begin, begin + length);
    auto normed = normalized.slice(0, begin, begin + length);
    auto history = state.histories_[seq];
    history.slice(/*dim=*/0, history.size(0) - length).copy_(normed);
    auto conv =
        torch::zeros_like(value, value.options().dtype(torch::kFloat32));
    for (int64_t tap = 0; tap < args_.ple_conv_kernel_size(); ++tap) {
      conv += history
                  .slice(0,
                         tap * args_.ngram_size(),
                         tap * args_.ngram_size() + length)
                  .to(torch::kFloat32) *
              conv_weight_.select(/*dim=*/0, tap);
    }
    output.slice(0, begin, begin + length)
        .copy_(value + torch::silu(conv.to(value.scalar_type())));
    begin += length;
  }
  return add_outer_residual ? x + output : output;
}

void Qwen4ExpPLEImpl::commit_ple_decode(DecodeState& graph) {
  const auto& totals = graph.commit_totals_;
  if (request_tokens_.defined() && graph.supports_batched_history() &&
      std::all_of(
          totals.begin(), totals.end(), [](int32_t t) { return t > 1; }) &&
      kernel::mlu::bangc::try_ple_commit_decode(graph.batched_histories_,
                                                graph.device_tokens_,
                                                request_conv_,
                                                request_tokens_,
                                                request_length_,
                                                graph.commit_write_slots_,
                                                graph.read_slots(),
                                                totals)) {
    return;
  }
  std::vector<torch::Tensor> source_tokens;
  if (request_tokens_.defined()) {
    const int64_t checkpoints = request_length_.size(1);
    source_tokens.resize(graph.q_lens_.size());
    for (size_t seq = 0; seq < graph.q_lens_.size(); ++seq) {
      const int64_t slot = graph.commit_write_slots_[seq];
      if (slot <= kPaddingLinearStateId) {
        continue;
      }
      const int64_t length = graph.q_lens_[seq];
      const int64_t base = totals[seq] - length;
      if (base == 0) {
        source_tokens[seq] = torch::full({args_.ngram_size() - 1},
                                         args_.eos_token_id(),
                                         request_tokens_.options());
        continue;
      }
      const int64_t read_slot = graph.commit_read_slots_.empty()
                                    ? slot
                                    : graph.commit_read_slots_.at(seq);
      source_tokens[seq] =
          request_tokens_[read_slot][base % checkpoints].clone();
    }
  }
  int64_t begin = 0;
  for (size_t seq = 0; seq < graph.q_lens_.size(); ++seq) {
    const int64_t length = graph.q_lens_[seq];
    const int64_t slot = graph.commit_write_slots_[seq];
    if (slot <= kPaddingLinearStateId) {
      begin += length;
      continue;
    }
    const auto& history = graph.histories_[seq];
    if (request_tokens_.defined()) {
      const int64_t checkpoints = request_length_.size(1);
      CHECK(!graph.commit_is_spec_verify_ || length <= checkpoints);
      const int64_t base = totals[seq] - length;
      if (base == 0) {
        request_cache_->reset_request_state_slot(slot);
      }
      auto token_history =
          torch::cat({source_tokens[seq],
                      graph.device_tokens_.slice(0, begin, begin + length)},
                     0);
      // Retain each candidate prefix until rejection sampling selects the
      // next committed length. Copies own their storage across graph replay.
      const int64_t first = graph.commit_is_spec_verify_ ? 1 : length;
      for (int64_t prefix = first; prefix <= length; ++prefix) {
        const int64_t checkpoint = (base + prefix) % checkpoints;
        request_tokens_[slot][checkpoint].copy_(
            token_history.narrow(0, prefix, args_.ngram_size() - 1));
        request_conv_[slot][checkpoint].copy_(
            history.narrow(0, prefix, request_conv_.size(2)));
        request_length_[slot][checkpoint].fill_(base + prefix);
      }
      begin += length;
      continue;
    }
    auto token_history =
        torch::cat({graph.host_history_[seq],
                    graph.host_tokens_.slice(0, begin, begin + length)},
                   0);
    // Keep all candidate prefixes in the unbound caller's slot history.
    // Graph buffers are overwritten on replay, so retain an owned snapshot.
    const int64_t offset = graph.commit_is_spec_verify_ ? 0 : length;
    auto& state = ple_states_[slot];
    state.tokens = token_history.slice(/*dim=*/0, offset).clone();
    state.conv = history.slice(/*dim=*/0, offset).clone();
    state.length = totals[seq] - length + offset;
    begin += length;
  }
}

torch::Tensor Qwen4ExpPLEImpl::forward(const torch::Tensor& x,
                                       const torch::Tensor& tokens,
                                       const KVCache& cache,
                                       const ModelInputParams& params,
                                       DecodeState* ple_state) {
  return forward_impl(x,
                      tokens,
                      cache,
                      params,
                      ple_state,
                      /*add_outer_residual=*/false);
}

torch::Tensor Qwen4ExpPLEImpl::forward_with_residual(
    const torch::Tensor& x,
    const torch::Tensor& tokens,
    const KVCache& cache,
    const ModelInputParams& params,
    DecodeState* ple_state) {
  return forward_impl(x,
                      tokens,
                      cache,
                      params,
                      ple_state,
                      /*add_outer_residual=*/true);
}

torch::Tensor Qwen4ExpPLEImpl::forward_impl(const torch::Tensor& x,
                                            const torch::Tensor& tokens,
                                            const KVCache& cache,
                                            const ModelInputParams& params,
                                            DecodeState* ple_state,
                                            bool add_outer_residual) {
  std::shared_ptr<DecodeState> eager_state;
  if (ple_state == nullptr) {
    const auto conv_cache = cache.get_conv_cache();
    const auto slot_count = cache.request_state_slots();
    for (int64_t slot : params.embedding.linear_state_ids) {
      CHECK_GE(slot, 0);
      if (slot_count > 0) {
        CHECK_LT(slot, slot_count);
      } else if (conv_cache.defined()) {
        CHECK_LT(slot, conv_cache.size(0));
      }
    }
    eager_state = create_ple_decode_state(params, tokens.numel());
    ple_state = eager_state.get();
    prepare_ple_decode(*ple_state, params);
    prefetch_ple_decode(*ple_state, tokens);
  }
  auto output = ple_decode_compute(x, *ple_state, add_outer_residual);
  if (eager_state) {
    finish_ple_decode(*ple_state);
  }
  return output;
}
torch::Tensor Qwen4ExpPLEImpl::project_values(const torch::Tensor& x,
                                              const torch::Tensor& embeddings) {
  const int64_t width = args_.hidden_size();
  const int64_t streams = args_.hc_mult();
  auto w = [&](const std::string& key) { return weights_.at(key); };
  const int64_t count = x.size(0);
  auto keys = norms_.at("norm_key.weight")
                  .forward(torch::linear(embeddings, w("key_proj.weight")))
                  .reshape({count, streams, width});
  auto queries = norms_.at("norm_query.weight")
                     .forward(x)
                     .reshape({count, streams, width});
  auto gate =
      (keys * queries).sum(-1, true) / std::sqrt(static_cast<double>(width));
  gate = torch::sqrt(gate.abs().clamp_min(1e-6)) * gate.sign();
  auto values = (torch::sigmoid(gate) *
                 torch::linear(embeddings, w("value_proj.weight")).unsqueeze(1))
                    .flatten(1);
  return values;
}

torch::Tensor Qwen4ExpPLEImpl::forward_pcp(const torch::Tensor& x,
                                           const torch::Tensor& tokens,
                                           const ModelInputParams& params,
                                           const prefill_cp::Context& context) {
  CHECK(!params.has_verification_queries());
  const auto lengths = qwen4_exp::request_lengths(params, true);
  const auto totals = qwen4_exp::request_lengths(params, false);
  const int64_t requests = lengths.size();
  const int64_t history_size =
      (args_.ple_conv_kernel_size() - 1) * args_.ngram_size();
  const int64_t token_history = args_.ngram_size() - 1;
  const int64_t width = args_.hc_mult() * args_.hidden_size();
  const int64_t columns = token_history * args_.heads_per_ngram() *
                          embedding_shards_.front().size(1);
  auto host_options =
      torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
  auto host_tokens =
      torch::empty(tokens.sizes(), host_options.dtype(torch::kLong));
  host_tokens.copy_(tokens, /*non_blocking=*/true);
  auto initial_tokens =
      torch::empty({requests, token_history}, host_options.dtype(torch::kLong));
  DecodeState lookup;
  lookup.host_tokens_ =
      torch::empty({x.size(0)}, host_options.dtype(torch::kLong));
  lookup.host_history_ =
      torch::empty({requests, token_history}, host_options.dtype(torch::kLong));
  lookup.host_embeddings_ =
      torch::empty({x.size(0), columns},
                   host_options.dtype(embedding_shards_.front().scalar_type()));
  lookup.q_lens_ = context.local_query_lengths;
  lookup.ngram_size_ = args_.ngram_size();
  lookup.heads_per_ngram_ = args_.heads_per_ngram();
  lookup.eos_ = args_.eos_token_id();
  lookup.shards_ = embedding_shards_;
  lookup.multipliers_ = weights_.at("ple_embedding.layer_multipliers");
  lookup.sizes_ = weights_.at("ple_embedding.ngram_heads_vocab_sizes");
  lookup.offsets_ = weights_.at("ple_embedding.ngram_heads_offsets");
  lookup.prepare_lookup();
  if (request_tokens_.defined()) {
    lookup.host_lengths_ =
        torch::empty({requests}, host_options.dtype(torch::kLong));
    lookup.expected_lengths_.resize(requests);
    lookup.source_slots_.resize(requests);
  }
  std::vector<torch::Tensor> initial_histories;
  std::vector<torch::Tensor> final_tokens;
  initial_histories.reserve(requests);
  final_tokens.reserve(requests);
  for (int64_t seq = 0; seq < requests; ++seq) {
    const int64_t slot = params.embedding.linear_state_ids.at(seq);
    if (slot <= kPaddingLinearStateId) {
      initial_histories.emplace_back(
          torch::zeros({history_size, width}, x.options()));
      initial_tokens[seq].fill_(args_.eos_token_id());
      if (request_tokens_.defined()) {
        lookup.host_lengths_[seq].zero_();
        lookup.expected_lengths_[seq] = 0;
        lookup.source_slots_[seq] = slot;
      }
      continue;
    }
    const int64_t read_slot =
        params.embedding.linear_state_read_ids.empty()
            ? slot
            : params.embedding.linear_state_read_ids.at(seq);
    auto state = prepare_ple_state(
        slot, read_slot, lengths[seq], totals[seq], x.options());
    initial_histories.emplace_back(state.conv);
    initial_tokens[seq].copy_(state.tokens, /*non_blocking=*/true);
    if (request_tokens_.defined()) {
      if (totals[seq] == lengths[seq]) {
        lookup.host_lengths_[seq].zero_();
        lookup.expected_lengths_[seq] = 0;
        lookup.source_slots_[seq] = slot;
      } else {
        lookup.host_lengths_.narrow(0, seq, 1).copy_(
            request_length_[read_slot].narrow(
                0, state.length % request_length_.size(1), 1),
            /*non_blocking=*/true);
        lookup.expected_lengths_[seq] = state.length;
        lookup.source_slots_[seq] = read_slot;
      }
    }
  }
  // PCP already needs host token IDs for the CPU embedding table. Complete
  // all token/history copies together rather than synchronizing per request.
  torch_mlu::getCurrentMLUStream().synchronize();
  int64_t global_begin = 0;
  int64_t local_begin = 0;
  for (int64_t seq = 0; seq < requests; ++seq) {
    auto complete_tokens =
        torch::cat({initial_tokens[seq],
                    host_tokens.narrow(0, global_begin, lengths[seq])},
                   0);
    int64_t prefix = 0;
    for (int32_t rank = 0; rank < context.cp_rank; ++rank) {
      prefix += context.geometry.lengths_by_rank[rank][seq];
    }
    const int64_t length = context.local_query_lengths[seq];
    lookup.host_history_[seq].copy_(
        complete_tokens.narrow(0, prefix, token_history));
    lookup.host_tokens_.narrow(0, local_begin, length)
        .copy_(host_tokens.narrow(0, global_begin + prefix, length));
    const int64_t slot = params.embedding.linear_state_ids.at(seq);
    if (slot <= kPaddingLinearStateId) {
      final_tokens.emplace_back();
    } else if (request_tokens_.defined()) {
      const int64_t read_slot =
          params.embedding.linear_state_read_ids.empty()
              ? slot
              : params.embedding.linear_state_read_ids.at(seq);
      const torch::Tensor prefix_tokens =
          totals[seq] == lengths[seq]
              ? torch::full({token_history},
                            args_.eos_token_id(),
                            request_tokens_.options())
              : request_tokens_[read_slot][(totals[seq] - lengths[seq]) %
                                           request_length_.size(1)];
      auto device_tokens = torch::cat(
          {prefix_tokens, tokens.narrow(0, global_begin, lengths[seq])}, 0);
      final_tokens.emplace_back(
          device_tokens.narrow(0, lengths[seq], token_history));
    } else {
      final_tokens.emplace_back(
          complete_tokens.narrow(0, lengths[seq], token_history).clone());
    }
    global_begin += lengths[seq];
    local_begin += length;
  }
  DecodeState::lookup(&lookup);
  CHECK(!lookup.failed_.load(std::memory_order_acquire)) << lookup.error_;
  auto embeddings =
      lookup.host_embeddings_.to(x.device(), /*non_blocking=*/true);
  auto values = project_values(x, embeddings);
  auto normalized = norms_.at("norm_conv.weight").forward(values);
  auto tails = torch::zeros({requests, history_size, width}, x.options());
  local_begin = 0;
  for (int64_t seq = 0; seq < requests; ++seq) {
    const int64_t length = context.local_query_lengths[seq];
    const int64_t count = std::min(length, history_size);
    tails[seq]
        .narrow(0, history_size - count, count)
        .copy_(normalized.narrow(0, local_begin + length - count, count));
    local_begin += length;
  }
  auto gathered = context.cp_group->allgather_base_sync(tails);
  auto output = torch::empty_like(x);
  std::vector<torch::Tensor> final_histories;
  final_histories.reserve(requests);
  local_begin = 0;
  for (int64_t seq = 0; seq < requests; ++seq) {
    auto history = initial_histories[seq];
    torch::Tensor local_history;
    for (int32_t rank = 0; rank < context.cp_group->world_size(); ++rank) {
      if (rank == context.cp_rank) {
        local_history = history;
      }
      const int64_t count = std::min<int64_t>(
          context.geometry.lengths_by_rank[rank][seq], history_size);
      history =
          torch::cat(
              {history,
               gathered[rank][seq].narrow(0, history_size - count, count)},
              0)
              .narrow(0, count, history_size);
    }
    const int64_t length = context.local_query_lengths[seq];
    auto extended = torch::cat(
        {local_history, normalized.narrow(0, local_begin, length)}, 0);
    auto convolved =
        torch::zeros({length, width}, x.options().dtype(torch::kFloat32));
    for (int64_t tap = 0; tap < args_.ple_conv_kernel_size(); ++tap) {
      convolved += extended.narrow(0, tap * args_.ngram_size(), length)
                       .to(torch::kFloat32) *
                   conv_weight_.select(/*dim=*/0, tap);
    }
    output.narrow(0, local_begin, length)
        .copy_(values.narrow(0, local_begin, length) +
               torch::silu(convolved.to(values.scalar_type())));
    final_histories.emplace_back(std::move(history));
    local_begin += length;
  }
  for (int64_t seq = 0; seq < requests; ++seq) {
    const int64_t slot = params.embedding.linear_state_ids.at(seq);
    if (slot <= kPaddingLinearStateId) {
      continue;
    }
    if (request_tokens_.defined()) {
      if (totals[seq] == lengths[seq]) {
        request_cache_->reset_request_state_slot(slot);
      }
      const int64_t checkpoint = totals[seq] % request_length_.size(1);
      request_tokens_[slot][checkpoint].copy_(final_tokens[seq]);
      request_conv_[slot][checkpoint].copy_(final_histories[seq]);
      request_length_[slot][checkpoint].fill_(totals[seq]);
    } else {
      auto& committed = ple_states_[slot];
      committed.tokens = final_tokens[seq];
      committed.conv = final_histories[seq].clone();
      committed.length = totals[seq];
    }
  }
  return output;
}

std::shared_ptr<Qwen4ExpPLEImpl::DecodeState>
Qwen4ExpPLEImpl::create_ple_decode_state(const ModelInputParams& params,
                                         int64_t num_tokens) {
  auto state = std::make_shared<DecodeState>();
  auto& ple = *state;
  ple.weight_version_ = weight_version_;
  ple.ngram_size_ = args_.ngram_size();
  ple.heads_per_ngram_ = args_.heads_per_ngram();
  ple.eos_ = args_.eos_token_id();
  ple.q_lens_ = qwen4_exp::request_lengths(params, true);
  ple.shards_ = embedding_shards_;
  ple.multipliers_ = weights_.at("ple_embedding.layer_multipliers");
  ple.sizes_ = weights_.at("ple_embedding.ngram_heads_vocab_sizes");
  ple.offsets_ = weights_.at("ple_embedding.ngram_heads_offsets");
  const int64_t columns = (ple.ngram_size_ - 1) * ple.heads_per_ngram_ *
                          ple.shards_.front().size(1);
  const int64_t tokens = num_tokens < 0
                             ? params.attention.device.new_cache_slots.numel()
                             : num_tokens;
  const int64_t width = args_.hc_mult() * args_.hidden_size();
  auto host = torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
  ple.host_tokens_ = torch::empty({tokens}, host.dtype(torch::kLong));
  ple.host_history_ =
      torch::empty({params.meta.num_sequences, ple.ngram_size_ - 1},
                   host.dtype(torch::kLong));
  if (request_tokens_.defined()) {
    ple.host_lengths_ =
        torch::empty({params.meta.num_sequences}, host.dtype(torch::kLong));
    ple.expected_lengths_.resize(params.meta.num_sequences);
    ple.source_slots_.resize(params.meta.num_sequences);
  }
  ple.host_embeddings_ = torch::empty(
      {tokens, columns}, host.dtype(embedding_shards_.front().scalar_type()));
  ple.device_tokens_ = torch::empty({tokens}, options_.dtype(torch::kLong));
  ple.embeddings_ = torch::empty({tokens, columns}, options_);
  ple.lookup_stream_ = torch_mlu::getStreamFromPool(
      /*isHighPriority=*/false, ple.embeddings_.get_device());
  ple.prepare_lookup();
  const int64_t history_len =
      (args_.ple_conv_kernel_size() - 1) * ple.ngram_size_;
  ple.histories_.reserve(ple.q_lens_.size());
  const int64_t query_length = ple.q_lens_.empty() ? 0 : ple.q_lens_.front();
  const bool uniform = std::all_of(
      ple.q_lens_.begin(), ple.q_lens_.end(), [query_length](int32_t length) {
        return length == query_length;
      });
  const bool batched_conv =
      uniform && (query_length == 1 || query_length == 4) &&
      args_.ple_conv_kernel_size() == 4 && args_.ngram_size() == 3 &&
      options_.dtype() == torch::kBFloat16 &&
      tokens == query_length * ple.q_lens_.size();
  const bool general_bangc =
      bangc_projection_weight_.defined() && bangc_head_scales_.defined() &&
      conv_weight_.defined() && !ple.q_lens_.empty() &&
      std::all_of(ple.q_lens_.begin(),
                  ple.q_lens_.end(),
                  [](int32_t length) { return length > 0; }) &&
      std::accumulate(ple.q_lens_.begin(), ple.q_lens_.end(), int64_t{0}) ==
          tokens;
  if (batched_conv || (general_bangc && uniform)) {
    ple.batched_histories_ =
        torch::empty({static_cast<int64_t>(ple.q_lens_.size()),
                      history_len + query_length,
                      width},
                     options_);
    for (size_t seq = 0; seq < ple.q_lens_.size(); ++seq) {
      ple.histories_.emplace_back(
          ple.batched_histories_.select(/*dim=*/0, seq));
    }
    const int64_t batch = static_cast<int64_t>(ple.q_lens_.size());
    const bool supported_batch = batch == 1 || batch == 2 || batch == 4 ||
                                 batch == 8 || batch == 16 || batch == 32;
    if (query_length == 4 && supported_batch &&
        bangc_projection_weight_.defined() && bangc_head_scales_.defined()) {
      ple.bangc_projection_weight_ = bangc_projection_weight_;
      ple.bangc_head_scales_ = bangc_head_scales_;
      ple.bangc_tap_weights_ = conv_weight_;
      ple.bangc_projection_ =
          torch::empty({tokens, 5 * args_.hidden_size()}, options_);
      ple.bangc_values_ = torch::empty({tokens, width}, options_);
      ple.bangc_normalized_ = torch::empty({tokens, width}, options_);
      ple.bangc_output_ = torch::empty({tokens, width}, options_);
    }
    if (general_bangc) {
      ple.bangc_general_histories_ = ple.batched_histories_;
    }
  } else {
    for (int32_t length : ple.q_lens_) {
      ple.histories_.emplace_back(
          torch::empty({history_len + length, width}, options_));
    }
  }
  if (general_bangc && !ple.bangc_output_.defined()) {
    ple.bangc_key_scale_ = norms_.at("norm_key.weight").scale();
    ple.bangc_query_scale_ = norms_.at("norm_query.weight").scale();
    ple.bangc_conv_scale_ = norms_.at("norm_conv.weight").scale();
    ple.bangc_tap_weights_ = conv_weight_;
    ple.bangc_general_values_ =
        torch::empty({tokens, width}, options_.dtype(torch::kFloat32));
    ple.bangc_general_normalized_ =
        torch::empty({tokens, width}, options_.dtype(torch::kFloat32));
    ple.bangc_general_output_ = torch::empty({tokens, width}, options_);
  }
  return state;
}

void Qwen4ExpPLEImpl::finish_ple_decode(DecodeState& state) {
  torch_mlu::getCurrentMLUStream().synchronize();
  CHECK(!state.failed_.load(std::memory_order_acquire))
      << "Qwen4Exp PLE graph lookup failed: " << state.error_;
  commit_ple_decode(state);
}
}  // namespace xllm::layer
