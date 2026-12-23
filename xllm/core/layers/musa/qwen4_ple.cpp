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

#include "layers/musa/qwen4_ple.h"

#include <glog/logging.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>

#include "core/common/metrics.h"
#include "kernels/musa/gdn_int8_checkpoint.h"
#include "kernels/musa/musa_ops_api.h"

namespace xllm {
namespace layer {
namespace {

DEFINE_COUNTER(musa_qwen4_ple_async_total,
               "Qwen4 PLE lookups submitted to the MUSA stream");
DEFINE_COUNTER(musa_qwen4_ple_callback_total,
               "Qwen4 PLE lookups completed by the MUSA callback");
DEFINE_COUNTER(musa_qwen4_ple_sync_pd_total,
               "Qwen4 PLE synchronous lookups required by PD state");
DEFINE_COUNTER(musa_qwen4_ple_sync_disabled_total,
               "Qwen4 PLE eligible lookups with async disabled");
DEFINE_COUNTER(musa_qwen4_ple_sync_device_total,
               "Qwen4 PLE eligible lookups without MUSA device tokens");

constexpr uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kSplitMixM1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kSplitMixM2 = 0x94D049BB133111EBULL;
constexpr int64_t kLayerPrime = 10007;
thread_local bool g_pd_capture_only = false;
thread_local std::vector<int32_t> g_graph_read_ids;
thread_local std::vector<std::string> g_graph_request_ids;
std::unordered_map<const Qwen4PLEImpl*, std::unordered_map<int32_t, int64_t>>&
ple_pending_conv_pos() {
  static std::unordered_map<const Qwen4PLEImpl*,
                            std::unordered_map<int32_t, int64_t>>
      m;
  return m;
}
std::unordered_map<const Qwen4PLEImpl*,
                   std::unordered_map<int32_t, std::string>>&
ple_slot_request_ids() {
  static std::unordered_map<const Qwen4PLEImpl*,
                            std::unordered_map<int32_t, std::string>>
      m;
  return m;
}

uint64_t splitmix64(uint64_t value) {
  value += kSplitMixGamma;
  value = (value ^ (value >> 30)) * kSplitMixM1;
  value = (value ^ (value >> 27)) * kSplitMixM2;
  return value ^ (value >> 31);
}

bool is_prime(uint64_t value) {
  if (value < 2) {
    return false;
  }
  for (uint64_t prime : {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37}) {
    if (value % prime == 0) {
      return value == prime;
    }
  }
  for (uint64_t factor = 41; factor * factor <= value; factor += 2) {
    if (value % factor == 0) {
      return false;
    }
  }
  return true;
}

uint64_t nth_prime_after(uint64_t start, int count) {
  uint64_t prime = start;
  for (int seen = 0; seen < count; ++seen) {
    uint64_t candidate = prime + 1;
    if (candidate <= 2) {
      prime = 2;
      continue;
    }
    if (candidate % 2 == 0) {
      ++candidate;
    }
    while (!is_prime(candidate)) {
      candidate += 2;
    }
    prime = candidate;
  }
  return prime;
}

torch::Tensor shift_right(const torch::Tensor& tokens,
                          int64_t shift,
                          int64_t eos_token_id) {
  if (shift == 0) {
    return tokens;
  }
  auto positions = torch::arange(tokens.size(0), tokens.options());
  auto eos_positions = torch::where(
      tokens.eq(eos_token_id), positions, torch::full_like(positions, -1));
  auto previous_inclusive = std::get<0>(eos_positions.cummax(/*dim=*/0));
  auto previous = torch::cat(
      {torch::full({1}, -1, positions.options()),
       previous_inclusive.slice(/*dim=*/0, 0, previous_inclusive.size(0) - 1)},
      /*dim=*/0);
  auto position_in_segment = positions - previous - 1;
  auto source = positions - shift;
  auto gathered = tokens.index({source.clamp_min(0)});
  auto valid = source.ge(0) & position_in_segment.ge(shift);
  return torch::where(
      valid, gathered, torch::full({}, eos_token_id, tokens.options()));
}

torch::Tensor gemma_norm_rows(const torch::Tensor& values,
                              const torch::Tensor& weight,
                              double eps) {
  const auto dtype = values.scalar_type();
  auto flat = values.to(torch::kFloat32);
  auto variance = flat.pow(2).mean(/*dim=*/-1, /*keepdim=*/true);
  auto normed = flat * torch::rsqrt(variance + eps);
  return (normed * (1.0 + weight.to(torch::kFloat32))).to(dtype);
}

std::mutex& ple_registry_mutex() {
  static std::mutex m;
  return m;
}

std::vector<Qwen4PLEImpl*>& ple_registry() {
  static std::vector<Qwen4PLEImpl*> reg;
  return reg;
}

}  // namespace

Qwen4PLEImpl::Qwen4PLEImpl(const ModelArgs& args,
                           int32_t ple_dense_layer_id,
                           const torch::TensorOptions& options)
    : hc_count_(args.hc_count()),
      hidden_size_(args.hidden_size()),
      embed_dim_(args.ple_embed_dim()),
      ngram_size_(args.ngram_size()),
      heads_per_ngram_(args.heads_per_ngram()),
      conv_kernel_(args.ple_conv_kernel_size()),
      dilation_(args.ngram_size()),
      eos_token_id_(args.eos_token_id()),
      split_parts_(args.split_ngram_parts()),
      eps_(args.rms_norm_eps()) {
  CHECK_GT(hc_count_, 0);
  CHECK_GT(hidden_size_, 0);
  CHECK_GT(args.vocab_size(), 1);
  CHECK_GT(args.ngram_vocab_size_base(), 1);
  CHECK_GE(ngram_size_, 2);
  CHECK_GT(heads_per_ngram_, 0);
  CHECK_GT(conv_kernel_, 0);
  CHECK_GT(split_parts_, 0);
  ngram_heads_ = (ngram_size_ - 1) * heads_per_ngram_;
  CHECK_EQ(embed_dim_ % ngram_heads_, 0);
  head_dim_ = embed_dim_ / ngram_heads_;
  state_len_ = (conv_kernel_ - 1) * dilation_;

  const int64_t unigram_vocab = args.vocab_size();
  // Match vLLM: ((1 << 63) - 1) // unigram_vocab_size.
  const uint64_t max_multiplier_exact =
      static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 63) - 1) /
      static_cast<uint64_t>(unigram_vocab);
  const uint64_t half_bound = std::max<uint64_t>(1, max_multiplier_exact / 2);
  const uint64_t base_seed = static_cast<uint64_t>(args.ngram_seed()) +
                             static_cast<uint64_t>(kLayerPrime) *
                                 static_cast<uint64_t>(ple_dense_layer_id);
  std::vector<int64_t> multipliers(ngram_size_);
  for (int32_t index = 0; index < ngram_size_; ++index) {
    const uint64_t mixed = splitmix64(
        base_seed + kSplitMixGamma * static_cast<uint64_t>(index + 1));
    multipliers[index] = static_cast<int64_t>(2 * (mixed % half_bound) + 1);
  }
  multipliers_ = register_buffer(
      "layer_multipliers",
      torch::tensor(multipliers,
                    torch::dtype(torch::kLong).device(torch::kCPU)));

  std::vector<int64_t> sizes(ngram_heads_);
  std::vector<int64_t> offsets(ngram_heads_);
  int64_t offset = 0;
  const uint64_t prime_start =
      static_cast<uint64_t>(args.ngram_vocab_size_base() - 1);
  for (int32_t head = 0; head < ngram_heads_; ++head) {
    const int global_head = ple_dense_layer_id * ngram_heads_ + head;
    const int64_t size =
        static_cast<int64_t>(nth_prime_after(prime_start, global_head + 1));
    sizes[head] = size;
    offsets[head] = offset;
    offset += size;
  }
  org_rows_ = offset;
  const int64_t divisor = args.make_ngram_vocab_size_divisible_by();
  padded_rows_ = ((org_rows_ + divisor - 1) / divisor) * divisor;
  CHECK_EQ(padded_rows_ % split_parts_, 0)
      << "Qwen4 PLE padded rows " << padded_rows_
      << " are not divisible by split_ngram_parts " << split_parts_;
  // The checkpoint splits the padded table into equal shards. The last shard
  // holds the padding past org_rows_.
  shard_rows_ = padded_rows_ / split_parts_;
  shard_loaded_.assign(split_parts_, false);
  vocab_sizes_ = register_buffer(
      "ngram_heads_vocab_sizes",
      torch::tensor(sizes, torch::dtype(torch::kLong).device(torch::kCPU)));
  vocab_offsets_ = register_buffer(
      "ngram_heads_offsets",
      torch::tensor(offsets, torch::dtype(torch::kLong).device(torch::kCPU)));

  // The table is about 20B parameters. Keep it in host memory and gather the
  // few rows touched by the current tokens, matching vLLM's PLE host offload.
  auto cpu = torch::TensorOptions().dtype(options.dtype()).device(torch::kCPU);
  embedding_ = register_parameter("ngram_embedding_weight",
                                  torch::empty({padded_rows_, head_dim_}, cpu),
                                  false);
  LOG(INFO) << "Qwen4 PLE layer " << ple_dense_layer_id << " keeps "
            << padded_rows_ << " x " << head_dim_ << " embedding rows on CPU";

  const int64_t hyper = hc_count_ * hidden_size_;
  kv_weight_ = register_parameter(
      "kv_proj_weight",
      torch::empty({hyper + hidden_size_, embed_dim_}, options),
      false);
  norm_key_ = register_parameter(
      "norm_key_weight", torch::empty({hyper}, options), false);
  norm_query_ = register_parameter(
      "norm_query_weight", torch::empty({hyper}, options), false);
  norm_conv_ = register_parameter(
      "norm_conv_weight", torch::empty({hyper}, options), false);
  conv_weight_ = register_parameter(
      "conv1d_weight", torch::empty({hyper, 1, conv_kernel_}, options), false);
  {
    std::lock_guard<std::mutex> lock(ple_registry_mutex());
    ple_registry().push_back(this);
  }
}

torch::Tensor Qwen4PLEImpl::compute_ngram_ids_for_seq(
    const torch::Tensor& token_ids,
    const torch::Tensor& context) const {
  auto tids =
      token_ids.reshape({-1}).to(torch::kLong).to(torch::kCPU).clamp_min(0);
  const int64_t len = tids.size(0);
  const int64_t context_len = ngram_size_ - 1;
  auto multipliers = multipliers_.to(torch::kCPU);
  auto sizes = vocab_sizes_.to(torch::kCPU);
  auto offsets = vocab_offsets_.to(torch::kCPU);
  auto context_ids =
      context.defined()
          ? context.reshape({-1}).to(torch::kLong).to(torch::kCPU)
          : torch::full({context_len}, eos_token_id_, tids.options());
  auto sequence = torch::cat({context_ids, tids}, /*dim=*/0);
  std::vector<torch::Tensor> shifted;
  shifted.reserve(ngram_size_);
  for (int32_t shift = 0; shift < ngram_size_; ++shift) {
    shifted.push_back(shift_right(sequence, shift, eos_token_id_));
  }
  auto columns =
      torch::arange(context_len, context_len + len, sequence.options());
  std::vector<torch::Tensor> blocks;
  blocks.reserve(ngram_size_ - 1);
  for (int32_t ngram = 2; ngram <= ngram_size_; ++ngram) {
    const int32_t start = (ngram - 2) * heads_per_ngram_;
    auto mixed = shifted[0] * multipliers[0];
    for (int32_t index = 1; index < ngram; ++index) {
      mixed = torch::bitwise_xor(mixed, shifted[index] * multipliers[index]);
    }
    auto head_sizes = sizes.slice(0, start, start + heads_per_ngram_);
    auto head_offsets = offsets.slice(0, start, start + heads_per_ngram_);
    auto ngram_ids =
        torch::remainder(mixed.unsqueeze(-1), head_sizes) + head_offsets;
    blocks.push_back(ngram_ids.index({columns}));
  }
  return torch::cat(blocks, /*dim=*/-1);
}

torch::Tensor Qwen4PLEImpl::embed(const torch::Tensor& ngram_ids) const {
  auto rows = embedding_.index_select(0, ngram_ids.reshape({-1}));
  return rows.view({ngram_ids.size(0), embed_dim_});
}

torch::Tensor Qwen4PLEImpl::gate(const torch::Tensor& key,
                                 const torch::Tensor& value,
                                 const torch::Tensor& streams,
                                 torch::Tensor* conv_input) const {
  const auto dtype = streams.scalar_type();
  const int64_t tokens = streams.size(0);
  static const bool use_fused_ple = []() {
    const char* e = std::getenv("XLLM_QWEN4_FUSED_PLE");
    return e == nullptr || e[0] != '0';
  }();
  if (use_fused_ple && dtype == torch::kBFloat16 && streams.is_cuda() &&
      key.scalar_type() == torch::kBFloat16 &&
      value.scalar_type() == torch::kBFloat16 &&
      norm_key_.scalar_type() == torch::kBFloat16 &&
      norm_query_.scalar_type() == torch::kBFloat16 &&
      norm_conv_.scalar_type() == torch::kBFloat16) {
    auto [gated, conv_in] = xllm::kernel::musa::qwen4_ple_gate_and_conv_norm(
        key, value, streams, norm_key_, norm_query_, norm_conv_, hc_count_, eps_);
    *conv_input = std::move(conv_in);
    return gated;
  }
  auto key_streams =
      key.view({tokens, hc_count_, hidden_size_}).to(torch::kFloat32);
  auto query_streams =
      streams.view({tokens, hc_count_, hidden_size_}).to(torch::kFloat32);
  auto key_weight =
      norm_key_.view({hc_count_, hidden_size_}).to(torch::kFloat32);
  auto query_weight =
      norm_query_.view({hc_count_, hidden_size_}).to(torch::kFloat32);
  auto key_norm = key_streams *
                  torch::rsqrt(key_streams.pow(2).mean(-1, true) + eps_) *
                  (1.0 + key_weight);
  auto query_norm = query_streams *
                    torch::rsqrt(query_streams.pow(2).mean(-1, true) + eps_) *
                    (1.0 + query_weight);
  auto dot = (key_norm * query_norm).sum(/*dim=*/-1) /
             std::sqrt(static_cast<double>(hidden_size_));
  auto sign = torch::sign(dot);
  auto magnitude = torch::sqrt(dot.abs() + eps_);
  auto gate_value =
      torch::sigmoid(sign * magnitude).to(dtype).to(torch::kFloat32);
  auto gated =
      (gate_value.unsqueeze(-1) * value.unsqueeze(1).to(torch::kFloat32))
          .to(dtype);
  auto conv_weight =
      norm_conv_.view({hc_count_, hidden_size_}).to(torch::kFloat32);
  auto conv = gemma_norm_rows(
      gated.view({tokens, hc_count_, hidden_size_}), conv_weight, eps_);
  *conv_input = conv.view({tokens, hc_count_ * hidden_size_});
  return gated.view({tokens, hc_count_ * hidden_size_});
}

torch::Tensor Qwen4PLEImpl::short_conv_seq(const torch::Tensor& conv_input,
                                           const torch::Tensor& gated,
                                           const torch::Tensor& streams,
                                           const torch::Tensor& history) const {
  const int64_t channels = conv_input.size(-1);
  auto weight = conv_weight_.view({channels, 1, conv_kernel_});
  auto rows = conv_input.transpose(0, 1).unsqueeze(0);
  torch::Tensor padded;
  if (history.defined() && history.size(0) == state_len_) {
    auto hist = history.transpose(0, 1).unsqueeze(0).to(rows.options());
    padded = torch::cat({hist, rows}, /*dim=*/-1);
  } else {
    padded = torch::constant_pad_nd(
        rows, {static_cast<int64_t>(state_len_), static_cast<int64_t>(0)});
  }
  auto conv = torch::conv1d(
      padded,
      weight,
      /*bias=*/std::nullopt,
      /*stride=*/at::IntArrayRef({1}),
      /*padding=*/at::IntArrayRef({0}),
      /*dilation=*/at::IntArrayRef({static_cast<int64_t>(dilation_)}),
      /*groups=*/channels);
  auto conv_rows = conv.squeeze(0).transpose(0, 1).contiguous();
  auto activated = (conv_rows.to(torch::kFloat32) *
                    torch::sigmoid(conv_rows.to(torch::kFloat32)))
                       .to(conv_input.scalar_type());
  auto summed = (gated + activated).to(conv_input.scalar_type());
  return (summed.to(torch::kFloat32) + streams.to(torch::kFloat32))
      .to(conv_input.scalar_type());
}

torch::Tensor Qwen4PLEImpl::short_conv_batched(const torch::Tensor& conv_input,
                                               const torch::Tensor& gated,
                                               const torch::Tensor& streams,
                                               const torch::Tensor& history_3d,
                                               int32_t num_seqs,
                                               int32_t tokens_per_seq) const {
  const int64_t channels = conv_input.size(-1);
  static const bool use_fused_ple_conv = []() {
    const char* e = std::getenv("XLLM_QWEN4_FUSED_PLE");
    return e == nullptr || e[0] != '0';
  }();
  if (use_fused_ple_conv && conv_input.scalar_type() == torch::kBFloat16 &&
      conv_input.is_cuda() && gated.scalar_type() == torch::kBFloat16 &&
      streams.scalar_type() == torch::kBFloat16 &&
      conv_weight_.scalar_type() == torch::kBFloat16) {
    return xllm::kernel::musa::qwen4_ple_short_conv_silu_add(
        conv_input,
        gated,
        streams,
        history_3d,
        conv_weight_.view({channels, conv_kernel_}),
        num_seqs,
        tokens_per_seq,
        conv_kernel_,
        dilation_);
  }
  auto weight = conv_weight_.view({channels, 1, conv_kernel_});
  auto rows =
      conv_input.view({num_seqs, tokens_per_seq, channels}).permute({0, 2, 1});
  auto hist = history_3d.permute({0, 2, 1}).to(rows.options());
  auto padded = torch::cat({hist, rows}, /*dim=*/-1);
  auto conv = torch::conv1d(
      padded,
      weight,
      /*bias=*/std::nullopt,
      /*stride=*/at::IntArrayRef({1}),
      /*padding=*/at::IntArrayRef({0}),
      /*dilation=*/at::IntArrayRef({static_cast<int64_t>(dilation_)}),
      /*groups=*/channels);
  auto conv_rows =
      conv.permute({0, 2, 1}).reshape({num_seqs * tokens_per_seq, channels});
  auto activated = (conv_rows.to(torch::kFloat32) *
                    torch::sigmoid(conv_rows.to(torch::kFloat32)))
                       .to(conv_input.scalar_type());
  auto summed = (gated + activated).to(conv_input.scalar_type());
  return (summed.to(torch::kFloat32) + streams.to(torch::kFloat32))
      .to(conv_input.scalar_type());
}

void Qwen4PLEImpl::remember_context(SlotState& st,
                                    const torch::Tensor& token_ids) {
  const int64_t context_len = ngram_size_ - 1;
  auto ids = token_ids.reshape({-1}).to(torch::kLong).to(torch::kCPU);
  torch::Tensor combined = st.context_tokens.defined()
                               ? torch::cat({st.context_tokens, ids}, /*dim=*/0)
                               : ids;
  if (combined.size(0) >= context_len) {
    st.context_tokens =
        combined.slice(0, combined.size(0) - context_len, combined.size(0))
            .contiguous();
    return;
  }
  auto pad = torch::full(
      {context_len - combined.size(0)}, eos_token_id_, ids.options());
  st.context_tokens = torch::cat({pad, combined}, /*dim=*/0);
}

void Qwen4PLEImpl::remember_conv(SlotState& st,
                                 const torch::Tensor& conv_input) {
  auto rows = conv_input.detach();
  torch::Tensor joined = st.conv_history.defined()
                             ? torch::cat({st.conv_history, rows}, /*dim=*/0)
                             : rows;
  if (joined.size(0) >= state_len_) {
    st.conv_history =
        joined.slice(0, joined.size(0) - state_len_, joined.size(0)).clone();
    return;
  }
  auto pad = torch::zeros({state_len_ - joined.size(0), joined.size(1)},
                          joined.options());
  st.conv_history = torch::cat({pad, joined}, /*dim=*/0);
}

void Qwen4PLEImpl::restore_cache(SlotState& state,
                                 const torch::Tensor& cache,
                                 int32_t read_id,
                                 int32_t slot,
                                 int64_t position,
                                 bool verify,
                                 bool is_graph_warmup) {
  CHECK_GE(position, 0);
  if (position == 0) {
    state = SlotState{};
    return;
  }
  CHECK_GE(read_id, 0);
  CHECK_LT(read_id, cache.size(0));
  const int64_t header_bytes = ngram_size_ * sizeof(int64_t);
  const torch::Tensor row = cache[read_id];
  const torch::Tensor header =
      row.narrow(0, 0, header_bytes).view(torch::kInt64).cpu();
  const int64_t checkpoint = header[0].item<int64_t>();
  // A synthetic one-token graph warmup has no preceding PD handoff.
  // Never consume its dummy checkpoint as history for a real sequence.
  if (is_graph_warmup && !verify && checkpoint != position) {
    state = SlotState{};
    return;
  }
  // First verify sees the Prefill checkpoint at the exact prompt length.
  // Later steps may only advance through rows from the previous verify.
  if (verify && checkpoint < position) {
    if (read_id != slot) {
      const auto source = slot_states_.find(read_id);
      CHECK(source != slot_states_.end())
          << "No PLE source for slot " << read_id;
      state = source->second;
      LOG_FIRST_N(INFO, 6) << "PD PLE verify slot transition " << read_id
                           << " -> " << slot << " checkpoint=" << checkpoint
                           << " position=" << position;
    }
    // Synthetic warmup can run without a preceding PD pull. A live verify
    // must advance every accepted token, including after a slot move.
    // Replaying an older checkpoint would silently lose that history.
    if (!state.pending_tokens.defined() || !state.pending_conv.defined() ||
        checkpoint != state.pending_position ||
        state.pending_tokens.size(0) != state.pending_conv.size(0) ||
        position - checkpoint > state.pending_tokens.size(0)) {
      CHECK(is_graph_warmup)
          << "Qwen4 PLE cannot advance a live verify from checkpoint="
          << checkpoint << " position=" << position << " read=" << read_id
          << " write=" << slot << " pending_position=" << state.pending_position
          << " tokens=" << state.pending_tokens.defined()
          << " conv=" << state.pending_conv.defined();
      LOG_FIRST_N(WARNING, 8)
          << "Qwen4 PLE warmup state/cache mismatch, restoring checkpoint "
          << checkpoint << " at position " << position << " read=" << read_id
          << " write=" << slot << " pending_position=" << state.pending_position
          << " tokens=" << state.pending_tokens.defined()
          << " conv=" << state.pending_conv.defined();
      state = SlotState{};
      state.context_tokens = header.narrow(0, 1, ngram_size_ - 1);
      state.conv_history = row.slice(0, header_bytes)
                               .view(kv_weight_.scalar_type())
                               .view({state_len_, hc_count_ * hidden_size_})
                               .clone();
      return;
    }
    CHECK_EQ(state.pending_tokens.size(0), state.pending_conv.size(0));
    CHECK_LE(position - checkpoint, state.pending_tokens.size(0));
    advance_history(state, position);
    save_cache(state, cache, slot, position);
    return;
  }
  state = SlotState{};
  CHECK_EQ(checkpoint, position) << "Qwen4 PLE checkpoint is missing at slot "
                                 << read_id << ", destination slot " << slot;
  VLOG(1) << "Qwen4 PLE cache restore: read_slot=" << read_id
          << " write_slot=" << slot << " tokens=" << position;
  state.context_tokens = header.narrow(0, 1, ngram_size_ - 1);
  state.conv_history = row.slice(0, header_bytes)
                           .view(kv_weight_.scalar_type())
                           .view({state_len_, hc_count_ * hidden_size_});
  if (verify && read_id != slot) {
    state.conv_history = state.conv_history.clone();
    save_cache(state, cache, slot, position);
  }
}

void Qwen4PLEImpl::save_cache(const SlotState& state,
                              const torch::Tensor& cache,
                              int32_t slot,
                              int64_t position) const {
  CHECK_GE(slot, 0);
  CHECK_LT(slot, cache.size(0));
  const int64_t header_bytes = ngram_size_ * sizeof(int64_t);
  const torch::Tensor row = cache[slot];
  torch::Tensor header =
      torch::empty({ngram_size_}, state.context_tokens.options());
  header[0].fill_(position);
  header.narrow(0, 1, ngram_size_ - 1).copy_(state.context_tokens);
  row.narrow(0, 0, header_bytes).view(torch::kInt64).copy_(header);
  row.slice(0, header_bytes)
      .view(state.conv_history.scalar_type())
      .view_as(state.conv_history)
      .copy_(state.conv_history);
}

void Qwen4PLEImpl::advance_history(SlotState& st, int64_t position) {
  if (position == 0) {
    st.context_tokens = torch::Tensor();
    st.conv_history = torch::Tensor();
  } else if (st.pending_tokens.defined()) {
    const int64_t accepted = position - st.pending_position;
    if (accepted > 0 && accepted <= st.pending_tokens.size(0)) {
      remember_context(st, st.pending_tokens.slice(0, 0, accepted));
      remember_conv(st, st.pending_conv.slice(0, 0, accepted));
    }
  }
  st.pending_tokens = torch::Tensor();
  st.pending_conv = torch::Tensor();
}

namespace {

std::mutex& ple_async_mutex() {
  static std::mutex mu;
  return mu;
}

bool qwen4_async_ple_enabled() {
  static const bool enabled = [] {
    // Ordinary MUSA tensors previously always took the synchronous path.
    // Keep that default until callback ordering has been qualified beyond PD.
    const char* env = std::getenv("XLLM_QWEN4_ASYNC_PLE");
    return env != nullptr && std::strcmp(env, "1") == 0;
  }();
  return enabled;
}

struct AsyncPleJob {
  Qwen4PLEImpl* ple = nullptr;
  uint64_t key = 0;
  std::vector<int32_t> slot_ids;
  std::vector<int64_t> seq_positions;
  int32_t tokens_per_seq = 1;
  int32_t padded_num_tokens = 1;
  int32_t tok_numel = 0;
  bool tok_is_i32 = false;
  std::vector<int64_t> previous_positions;
};

std::unordered_map<const Qwen4PLEImpl*, std::deque<AsyncPleJob>>&
ple_pending_jobs() {
  static std::unordered_map<const Qwen4PLEImpl*, std::deque<AsyncPleJob>> jobs;
  return jobs;
}

std::unordered_map<const Qwen4PLEImpl*, int64_t>& ple_inflight_callbacks() {
  static std::unordered_map<const Qwen4PLEImpl*, int64_t> inflight;
  return inflight;
}

void drain_pending_async_ple(const Qwen4PLEImpl* ple) {
  int64_t pending = 0;
  {
    std::lock_guard<std::mutex> lk(ple_async_mutex());
    auto it = ple_inflight_callbacks().find(ple);
    if (it != ple_inflight_callbacks().end()) {
      pending = it->second;
    }
  }
  if (pending > 0) {
    musaStreamSynchronize(c10::musa::getCurrentMUSAStream().stream());
  }
}

void ple_async_lookup_trampoline(void* user_data) {
  auto* ple = static_cast<Qwen4PLEImpl*>(user_data);
  if (ple == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(ple_async_mutex());
  ple->run_ple_lookup();
  COUNTER_INC(musa_qwen4_ple_callback_total);
  auto& cnt = ple_inflight_callbacks()[ple];
  if (cnt > 0) {
    --cnt;
  }
}

}  // namespace

void Qwen4PLEImpl::copy_live_state(int32_t src_slot_id,
                                   int32_t dst_slot_id,
                                   bool preserve_pending) {
  if (src_slot_id == dst_slot_id) {
    return;
  }
  drain_pending_async_ple(this);
  auto& dst = slot_states_[dst_slot_id];
  const auto src = slot_states_.find(src_slot_id);
  dst = SlotState{};
  if (src == slot_states_.end() || !src->second.context_tokens.defined() ||
      !src->second.conv_history.defined()) {
    LOG(WARNING) << "Qwen4 PLE live state missing: src_slot_id=" << src_slot_id
                 << " dst_slot_id=" << dst_slot_id;
    return;
  }
  // PLE replaces history tensors when advancing a slot. The shared snapshots
  // stay valid when either slot advances.
  dst.context_tokens = src->second.context_tokens;
  dst.conv_history = src->second.conv_history;
  // Decode rolls the LINEAR slot before the next position commits the
  // previous verify window. Leave acceptance to the normal history advance.
  if (preserve_pending) {
    dst.pending_position = src->second.pending_position;
    dst.pending_tokens = src->second.pending_tokens;
    dst.pending_conv = src->second.pending_conv;
  }
}

void Qwen4PLEImpl::save_prefix_checkpoint(int32_t src_slot_id,
                                          int32_t dst_ckpt_id) {
  drain_pending_async_ple(this);
  if (dst_ckpt_id < 0) {
    return;
  }
  auto it = slot_states_.find(src_slot_id);
  if (it == slot_states_.end() || !it->second.context_tokens.defined() ||
      !it->second.conv_history.defined()) {
    LOG(WARNING) << "Qwen4 PLE prefix checkpoint save skipped: src_slot_id="
                 << src_slot_id << " dst_ckpt_id=" << dst_ckpt_id;
    return;
  }
  prefix_checkpoints_[dst_ckpt_id] = PrefixCheckpoint{
      it->second.context_tokens.clone(),
      it->second.conv_history.detach().clone(),
  };
}

void Qwen4PLEImpl::copy_prefix_checkpoint(int32_t src_ckpt_id,
                                          int32_t dst_ckpt_id) {
  drain_pending_async_ple(this);
  if (src_ckpt_id < 0 || dst_ckpt_id < 0 || src_ckpt_id == dst_ckpt_id) {
    return;
  }
  auto it = prefix_checkpoints_.find(src_ckpt_id);
  if (it == prefix_checkpoints_.end()) {
    LOG(WARNING) << "Qwen4 PLE prefix checkpoint copy skipped: src_ckpt_id="
                 << src_ckpt_id << " dst_ckpt_id=" << dst_ckpt_id;
    return;
  }
  prefix_checkpoints_[dst_ckpt_id] = PrefixCheckpoint{
      it->second.context_tokens.clone(),
      it->second.conv_history.detach().clone(),
  };
}

void Qwen4PLEImpl::restore_prefix_checkpoint(int32_t src_ckpt_id,
                                             int32_t dst_slot_id) {
  drain_pending_async_ple(this);
  if (src_ckpt_id < 0 || dst_slot_id < 0) {
    return;
  }
  auto& dst = slot_states_[dst_slot_id];
  dst.pending_tokens = torch::Tensor();
  dst.pending_conv = torch::Tensor();
  auto it = prefix_checkpoints_.find(src_ckpt_id);
  if (it != prefix_checkpoints_.end()) {
    dst.context_tokens = it->second.context_tokens.clone();
    dst.conv_history = it->second.conv_history;
    return;
  }
  // Checkpoint block ids and live slot ids are separate pools, so a numeric
  // match must never copy another sequence's history. Start fresh and make
  // the miss visible instead.
  dst.context_tokens = torch::Tensor();
  dst.conv_history = torch::Tensor();
  LOG(WARNING) << "Qwen4 PLE prefix checkpoint miss: src_ckpt_id="
               << src_ckpt_id << " dst_slot_id=" << dst_slot_id;
}

void Qwen4PLEImpl::save_interior_checkpoints(const SlotState& st,
                                             int32_t slot_id,
                                             bool context_continues,
                                             bool conv_continues,
                                             const torch::Tensor& seq_ids,
                                             const torch::Tensor& seq_conv) {
  const auto targets =
      xllm::kernel::musa::get_active_gdn_singlepass_checkpoints_for_slot(
          slot_id);
  if (targets.empty()) {
    return;
  }
  const int64_t len = seq_ids.size(0);
  const int64_t context_len = ngram_size_ - 1;
  // Mirror what forward actually used for this chunk: the live history when
  // the sequence continues, otherwise the EOS / zero padding.
  const torch::Tensor pre_ctx =
      context_continues
          ? st.context_tokens
          : torch::full({context_len}, eos_token_id_, seq_ids.options());
  const torch::Tensor pre_conv =
      conv_continues
          ? st.conv_history
          : torch::zeros({state_len_, seq_conv.size(1)}, seq_conv.options());
  const auto all_ctx = torch::cat({pre_ctx, seq_ids}, /*dim=*/0);
  const auto all_conv = torch::cat({pre_conv, seq_conv}, /*dim=*/0);
  const int64_t ctx_base = pre_ctx.size(0);
  const int64_t conv_base = pre_conv.size(0);
  for (const auto& target : targets) {
    // target.offset_tokens is encoded relative to the start of the current
    // prefill chunk (target_pos - start_pos), matching GDN singlepass cuts.
    const int64_t local = static_cast<int64_t>(target.offset_tokens);
    if (target.ckpt_logical_id < 0 || local <= 0 || local > len) {
      continue;
    }
    auto ctx = all_ctx.slice(0, 0, ctx_base + local);
    ctx =
        ctx.slice(
               0, std::max<int64_t>(0, ctx.size(0) - context_len), ctx.size(0))
            .contiguous();
    auto conv = all_conv.slice(0, 0, conv_base + local);
    conv = conv.slice(0,
                      std::max<int64_t>(0, conv.size(0) - state_len_),
                      conv.size(0))
               .clone();
    prefix_checkpoints_[target.ckpt_logical_id] =
        PrefixCheckpoint{ctx.clone(), conv};
  }
}

void qwen4_ple_copy_live_state(int32_t src_slot_id,
                               int32_t dst_slot_id,
                               bool preserve_pending) {
  std::lock_guard<std::mutex> lock(ple_registry_mutex());
  for (auto* ple : ple_registry()) {
    ple->copy_live_state(src_slot_id, dst_slot_id, preserve_pending);
  }
}

void qwen4_ple_save_prefix_checkpoint(int32_t src_slot_id,
                                      int32_t dst_ckpt_id) {
  std::lock_guard<std::mutex> lock(ple_registry_mutex());
  for (auto* ple : ple_registry()) {
    ple->save_prefix_checkpoint(src_slot_id, dst_ckpt_id);
  }
}

void qwen4_ple_copy_prefix_checkpoint(int32_t src_ckpt_id,
                                      int32_t dst_ckpt_id) {
  std::lock_guard<std::mutex> lock(ple_registry_mutex());
  for (auto* ple : ple_registry()) {
    ple->copy_prefix_checkpoint(src_ckpt_id, dst_ckpt_id);
  }
}

void qwen4_ple_restore_prefix_checkpoint(int32_t src_ckpt_id,
                                         int32_t dst_slot_id) {
  std::lock_guard<std::mutex> lock(ple_registry_mutex());
  for (auto* ple : ple_registry()) {
    ple->restore_prefix_checkpoint(src_ckpt_id, dst_slot_id);
  }
}

int64_t qwen4_ple_cache_row_bytes(const ModelArgs& args,
                                  torch::ScalarType dtype) {
  const int64_t header_bytes = args.ngram_size() * sizeof(int64_t);
  const int64_t history_rows =
      (args.ple_conv_kernel_size() - 1) * args.ngram_size();
  return header_bytes + history_rows * args.hc_count() * args.hidden_size() *
                            c10::elementSize(dtype);
}

torch::Tensor Qwen4PLEImpl::forward(const torch::Tensor& streams,
                                    const torch::Tensor& input_ids,
                                    const std::vector<int32_t>& cu_seqlens,
                                    const torch::Tensor& positions,
                                    bool is_spec_verify,
                                    const std::vector<int32_t>& slot_ids) {
  return forward_impl(streams,
                      input_ids,
                      cu_seqlens,
                      positions,
                      is_spec_verify,
                      slot_ids,
                      {},
                      {},
                      {},
                      /*is_graph_warmup=*/false);
}

torch::Tensor Qwen4PLEImpl::forward_with_cache(
    const torch::Tensor& streams,
    const torch::Tensor& input_ids,
    const std::vector<int32_t>& cu_seqlens,
    const torch::Tensor& positions,
    const std::vector<int32_t>& write_ids,
    const std::vector<int32_t>& read_ids,
    const std::vector<int32_t>& kv_cu_seqlens,
    const torch::Tensor& cache,
    bool is_spec_verify,
    bool is_graph_warmup) {
  return forward_impl(streams,
                      input_ids,
                      is_spec_verify ? std::vector<int32_t>{} : cu_seqlens,
                      positions,
                      is_spec_verify,
                      write_ids,
                      read_ids,
                      kv_cu_seqlens,
                      cache,
                      is_graph_warmup);
}

torch::Tensor Qwen4PLEImpl::forward_impl(
    const torch::Tensor& streams,
    const torch::Tensor& input_ids,
    const std::vector<int32_t>& cu_seqlens,
    const torch::Tensor& positions,
    bool is_spec_verify,
    const std::vector<int32_t>& slot_ids,
    const std::vector<int32_t>& read_ids,
    const std::vector<int32_t>& kv_cu_seqlens,
    const torch::Tensor& cache,
    bool is_graph_warmup) {
  drain_pending_async_ple(this);
  const int64_t total_tokens = streams.size(0);
  CHECK_EQ(input_ids.numel(), total_tokens)
      << "Qwen4 PLE token rows must match the hyper-connection rows";

  // host.q_cu_seq_lens is cumulative without the leading zero on MUSA
  // (build_q_cu_seq_lens_vec drops it), so restore it before using the
  // vector as per-sequence row bounds. Packed verify passes no host lengths;
  // every sequence then contributes the same number of rows.
  std::vector<int32_t> bounds = cu_seqlens;
  if (bounds.empty()) {
    if (slot_ids.empty()) {
      bounds = {0, static_cast<int32_t>(total_tokens)};
    } else {
      CHECK_EQ(total_tokens % static_cast<int64_t>(slot_ids.size()), int64_t{0})
          << "Qwen4 PLE rows do not divide evenly across linear state slots";
      const int32_t nseq = static_cast<int32_t>(slot_ids.size());
      const int32_t tps = static_cast<int32_t>(total_tokens / nseq);
      bounds.reserve(static_cast<size_t>(nseq + 1));
      for (int32_t i = 0; i <= nseq; ++i) {
        bounds.push_back(i * tps);
      }
    }
  } else {
    if (bounds.front() != 0) {
      bounds.insert(bounds.begin(), 0);
    }
    CHECK_EQ(bounds.back(), static_cast<int32_t>(total_tokens))
        << "Qwen4 PLE cu_seqlens must cover every token row";
  }
  const size_t num_seqs = bounds.size() - 1;
  if (!slot_ids.empty()) {
    CHECK_EQ(static_cast<int64_t>(slot_ids.size()),
             static_cast<int64_t>(num_seqs))
        << "Qwen4 PLE slot ids must match the sequence count";
  }
  const bool use_cache = cache.defined();
  const int64_t header_bytes = ngram_size_ * sizeof(int64_t);
  const int64_t hyper_size = hc_count_ * hidden_size_;
  if (use_cache) {
    CHECK_EQ(slot_ids.size(), num_seqs);
    CHECK_EQ(read_ids.size(), num_seqs);
    CHECK_EQ(kv_cu_seqlens.size(), num_seqs + 1);
    CHECK_EQ(kv_cu_seqlens.front(), 0);
    CHECK_EQ(cache.size(1),
             header_bytes + state_len_ * hyper_size * streams.element_size());
  }
  auto cpu_ids = input_ids.reshape({-1}).to(torch::kLong).to(torch::kCPU);
  torch::Tensor pos_1d;
  if (positions.defined() && positions.numel() > 0) {
    pos_1d = (positions.dim() == 1 ? positions : positions.select(0, 0))
                 .reshape({-1})
                 .to(torch::kLong)
                 .to(torch::kCPU);
  }

  auto all_ngram_ids =
      torch::zeros({total_tokens, ngram_heads_},
                   torch::dtype(torch::kLong).device(torch::kCPU));
  std::vector<int32_t> resolved_slots(num_seqs, 0);
  std::vector<int64_t> first_positions(num_seqs, 0);

  for (size_t s = 0; s < num_seqs; ++s) {
    const int32_t begin = bounds[s];
    const int32_t end = bounds[s + 1];
    if (end <= begin) {
      continue;
    }
    const int32_t slot =
        (s < slot_ids.size()) ? slot_ids[s] : static_cast<int32_t>(s);
    resolved_slots[s] = slot;
    auto& st = slot_states_[slot];
    const int64_t first_pos = (pos_1d.defined() && begin < pos_1d.size(0))
                                  ? pos_1d[begin].item<int64_t>()
                                  : 0;
    const int64_t first_token =
        use_cache ? kv_cu_seqlens[s + 1] - kv_cu_seqlens[s] - (end - begin)
                  : first_pos;
    first_positions[s] = first_token;
    if (use_cache) {
      restore_cache(st,
                    cache,
                    read_ids[s],
                    slot,
                    first_token,
                    is_spec_verify,
                    is_graph_warmup);
    } else {
      advance_history(st, first_pos);
    }
    const bool continue_seq = first_token > 0 && st.context_tokens.defined();
    auto seq_ngrams = compute_ngram_ids_for_seq(
        cpu_ids.slice(0, begin, end),
        continue_seq ? st.context_tokens : torch::Tensor());
    all_ngram_ids.slice(0, begin, end).copy_(seq_ngrams);
  }

  auto embedded = embed(all_ngram_ids).to(streams.options());
  auto projected =
      xllm::kernel::musa::matmul(embedded, kv_weight_, std::nullopt);
  auto key = projected.slice(-1, 0, hc_count_ * hidden_size_);
  auto value = projected.slice(-1, hc_count_ * hidden_size_);
  torch::Tensor conv_input;
  auto gated = gate(key, value, streams, &conv_input);

  auto output = gated.clone();
  for (size_t s = 0; s < num_seqs; ++s) {
    const int32_t begin = bounds[s];
    const int32_t end = bounds[s + 1];
    if (end <= begin) {
      continue;
    }
    const int32_t slot = resolved_slots[s];
    auto& st = slot_states_[slot];
    const bool continue_seq =
        first_positions[s] > 0 && st.conv_history.defined();
    auto seq_out =
        short_conv_seq(conv_input.slice(0, begin, end),
                       gated.slice(0, begin, end),
                       streams.slice(0, begin, end),
                       continue_seq ? st.conv_history : torch::Tensor());
    output.slice(0, begin, end).copy_(seq_out);

    auto seq_ids = cpu_ids.slice(0, begin, end);
    auto seq_conv = conv_input.slice(0, begin, end).detach();
    if (!is_spec_verify &&
        xllm::kernel::musa::has_active_gdn_singlepass_checkpoints()) {
      save_interior_checkpoints(
          st,
          slot,
          first_positions[s] > 0 && st.context_tokens.defined(),
          continue_seq,
          seq_ids,
          seq_conv);
    }
    if (is_spec_verify) {
      st.pending_position = first_positions[s];
      st.pending_tokens = seq_ids.clone();
      st.pending_conv = seq_conv;
    } else {
      remember_context(st, seq_ids);
      remember_conv(st, seq_conv);
      if (use_cache) {
        save_cache(st, cache, slot, first_positions[s] + end - begin);
      }
    }
  }
  return output;
}

torch::Tensor Qwen4PLEImpl::warmup_prefill(
    const torch::Tensor& streams,
    const torch::Tensor& tokens,
    const std::vector<int32_t>& cu_seqlens,
    const torch::Tensor& positions,
    const std::vector<int32_t>& slot_ids) {
  CHECK_EQ(slot_ids.size(), 1);
  const int32_t slot = slot_ids.front();
  const SlotState saved = slot_states_[slot];
  auto output = forward(streams,
                        tokens,
                        cu_seqlens,
                        positions,
                        /*is_spec_verify=*/false,
                        slot_ids);
  slot_states_[slot] = saved;
  return output;
}

void Qwen4PLEImpl::run_ple_lookup() {
  auto& q = ple_pending_jobs()[this];
  const bool async = !q.empty();
  AsyncPleJob job;
  if (async) {
    job = std::move(q.front());
    q.pop_front();
    async_lookup_state_.key = job.key;
    async_lookup_state_.slot_ids = std::move(job.slot_ids);
    async_lookup_state_.seq_positions = std::move(job.seq_positions);
    async_lookup_state_.tokens_per_seq = job.tokens_per_seq;
    async_lookup_state_.padded_num_tokens = job.padded_num_tokens;
    async_lookup_state_.tok_numel = job.tok_numel;
    async_lookup_state_.tok_is_i32 = job.tok_is_i32;
  }
  const auto& meta = async_lookup_state_;
  auto it = graph_buffers_.find(meta.key);
  if (it == graph_buffers_.end()) {
    return;
  }
  auto& buf = it->second;
  const int32_t padded_seqs = meta.padded_num_tokens / meta.tokens_per_seq;
  const int32_t active_seqs = static_cast<int32_t>(meta.seq_positions.size());
  const int64_t tok_numel = meta.tok_numel;
  const int64_t* tok_i64_ptr =
      meta.tok_is_i32 ? nullptr : buf.tokens_pinned.data_ptr<int64_t>();
  const int32_t* tok_i32_ptr =
      meta.tok_is_i32
          ? reinterpret_cast<const int32_t*>(buf.tokens_pinned.data_ptr())
          : nullptr;

  // Normalize pinned tokens in-place to int64 if they arrived as int32.
  int64_t local_toks[64];
  int64_t* tok_ptr =
      (tok_numel <= 64) ? local_toks : buf.tokens_pinned.data_ptr<int64_t>();
  if (meta.tok_is_i32) {
    for (int64_t i = tok_numel - 1; i >= 0; --i) {
      int64_t v = static_cast<int64_t>(tok_i32_ptr[i]);
      buf.tokens_pinned.data_ptr<int64_t>()[i] = v;
      if (tok_numel <= 64) {
        local_toks[i] = v;
      }
    }
  } else if (tok_numel <= 64) {
    for (int64_t i = 0; i < tok_numel; ++i) {
      local_toks[i] = tok_i64_ptr[i];
    }
  }

  const int64_t ctx_len = ngram_size_ - 1;
  const int64_t* mult = multipliers_.data_ptr<int64_t>();
  const int64_t* sizes = vocab_sizes_.data_ptr<int64_t>();
  const int64_t* offsets = vocab_offsets_.data_ptr<int64_t>();
  const size_t elem_bytes = static_cast<size_t>(embedding_.element_size());
  const size_t head_bytes = static_cast<size_t>(head_dim_) * elem_bytes;
  const uint8_t* emb_base = static_cast<const uint8_t*>(embedding_.data_ptr());
  uint8_t* dst_base = static_cast<uint8_t*>(buf.embedding_pinned.data_ptr());

  for (int32_t s = 0; s < padded_seqs; ++s) {
    const bool is_active = s < active_seqs;
    SlotState* st = nullptr;
    if (is_active) {
      const int32_t slot = (static_cast<size_t>(s) < meta.slot_ids.size())
                               ? meta.slot_ids[s]
                               : s;
      st = &slot_states_[slot];
      // Update CPU context_tokens from previous step pending_tokens (already
      // populated).
      if (meta.seq_positions[s] == 0) {
        st->context_tokens = torch::Tensor();
      } else if (st->pending_tokens.defined()) {
        const int64_t previous =
            (async && static_cast<size_t>(s) < job.previous_positions.size())
                ? job.previous_positions[static_cast<size_t>(s)]
                : st->pending_position;
        const int64_t accepted = meta.seq_positions[s] - previous;
        if (accepted > 0 && accepted <= st->pending_tokens.size(0)) {
          remember_context(*st, st->pending_tokens.slice(0, 0, accepted));
        }
      }
      st->pending_tokens = torch::Tensor();
    }

    std::vector<int64_t> seq(static_cast<size_t>(ctx_len + meta.tokens_per_seq),
                             eos_token_id_);
    if (st != nullptr && st->context_tokens.defined()) {
      const int64_t* ctx_ptr = st->context_tokens.data_ptr<int64_t>();
      const int64_t copy_n = std::min(ctx_len, st->context_tokens.numel());
      for (int64_t i = 0; i < copy_n; ++i) {
        seq[static_cast<size_t>(ctx_len - copy_n + i)] = ctx_ptr[i];
      }
    }
    for (int32_t t = 0; t < meta.tokens_per_seq; ++t) {
      const int64_t flat_idx =
          static_cast<int64_t>(s) * meta.tokens_per_seq + t;
      const int64_t raw_tok = (is_active && flat_idx < tok_numel)
                                  ? tok_ptr[flat_idx]
                                  : eos_token_id_;
      seq[static_cast<size_t>(ctx_len + t)] = std::max<int64_t>(0, raw_tok);
    }

    const int64_t total_len = ctx_len + meta.tokens_per_seq;
    std::vector<int64_t> pos_in_seg(static_cast<size_t>(total_len), 0);
    int64_t last_eos = -1;
    for (int64_t i = 0; i < total_len; ++i) {
      pos_in_seg[static_cast<size_t>(i)] = i - last_eos - 1;
      if (seq[static_cast<size_t>(i)] == eos_token_id_) {
        last_eos = i;
      }
    }

    for (int32_t t = 0; t < meta.tokens_per_seq; ++t) {
      const int64_t r = static_cast<int64_t>(s) * meta.tokens_per_seq + t;
      const int64_t p = ctx_len + t;
      const int64_t seg_pos = pos_in_seg[static_cast<size_t>(p)];
      int64_t shifted[8];
      for (int32_t sh = 0; sh < ngram_size_; ++sh) {
        shifted[sh] = (p >= sh && seg_pos >= sh)
                          ? seq[static_cast<size_t>(p - sh)]
                          : eos_token_id_;
      }
      int32_t col = 0;
      for (int32_t ng = 2; ng <= ngram_size_; ++ng) {
        int64_t mixed = shifted[0] * mult[0];
        for (int32_t k = 1; k < ng; ++k) {
          mixed ^= (shifted[k] * mult[k]);
        }
        const int32_t start = (ng - 2) * heads_per_ngram_;
        for (int32_t h = 0; h < heads_per_ngram_; ++h, ++col) {
          const int64_t sz = sizes[start + h];
          int64_t rem = mixed % sz;
          if (rem < 0) {
            rem += sz;
          }
          const int64_t row_id = rem + offsets[start + h];
          std::memcpy(dst_base + (static_cast<size_t>(r) * ngram_heads_ + col) *
                                     head_bytes,
                      emb_base + static_cast<size_t>(row_id) * head_bytes,
                      head_bytes);
        }
      }
    }

    if (st != nullptr) {
      const int64_t begin = static_cast<int64_t>(s) * meta.tokens_per_seq;
      const int64_t end = begin + meta.tokens_per_seq;
      if (end <= tok_numel) {
        auto seq_toks = torch::empty({meta.tokens_per_seq}, torch::kLong);
        std::memcpy(seq_toks.data_ptr<int64_t>(),
                    buf.tokens_pinned.data_ptr<int64_t>() + begin,
                    static_cast<size_t>(meta.tokens_per_seq) * sizeof(int64_t));
        if (!async) {
          st->pending_position = meta.seq_positions[s];
        }
        st->pending_tokens = std::move(seq_toks);
      }
    }
  }
}

void Qwen4PLEImpl::prepare_decode_graph_step(
    const torch::Tensor& tokens,
    const std::vector<int32_t>& slot_ids,
    const std::vector<int64_t>& seq_positions,
    int32_t tokens_per_seq,
    int32_t padded_num_tokens,
    bool is_graph_warmup) {
  CHECK_GT(tokens_per_seq, 0);
  CHECK_GT(padded_num_tokens, 0);
  CHECK_EQ(padded_num_tokens % tokens_per_seq, 0);
  const int32_t padded_seqs = padded_num_tokens / tokens_per_seq;
  const int32_t active_seqs = static_cast<int32_t>(seq_positions.size());
  CHECK_LE(active_seqs, padded_seqs);

  const uint64_t key =
      (static_cast<uint64_t>(static_cast<uint32_t>(padded_num_tokens)) << 32) |
      static_cast<uint32_t>(tokens_per_seq);
  active_graph_key_ = key;
  std::unique_lock<std::mutex> prep_lock(ple_async_mutex());
  auto& buf = graph_buffers_[key];
  const int64_t hyper = hc_count_ * hidden_size_;
  if (!buf.embedding.defined()) {
    buf.embedding =
        torch::empty({padded_num_tokens, embed_dim_}, kv_weight_.options());
    buf.embedding_pinned = torch::empty({padded_num_tokens, embed_dim_},
                                        torch::TensorOptions()
                                            .dtype(kv_weight_.scalar_type())
                                            .device(torch::kCPU)
                                            .pinned_memory(true));
    buf.tokens_pinned = torch::empty({padded_num_tokens},
                                     torch::TensorOptions()
                                         .dtype(torch::kLong)
                                         .device(torch::kCPU)
                                         .pinned_memory(true));
    buf.history =
        torch::zeros({padded_seqs, state_len_, hyper}, kv_weight_.options());
    buf.conv_input =
        torch::empty({padded_num_tokens, hyper}, kv_weight_.options());
    buf.tokens_per_seq = tokens_per_seq;
    buf.num_seqs = padded_seqs;
  }

  // Lazy capture of a new batch shape must not consume pending verify rows.
  if (g_pd_capture_only) {
    buf.embedding.zero_();
    buf.history.zero_();
    return;
  }
  // Capture binds the transferred cache, but only replay may consume it.
  // Read it every step: a reused slot and length do not identify a request.
  static const bool fast_pd_ple = [] {
    const char* env = std::getenv("XLLM_QWEN4_FAST_PD_PLE");
    return env == nullptr || env[0] != '0';
  }();
  if (buf.pd_cache.defined()) {
    CHECK_EQ(slot_ids.size(), seq_positions.size());
    CHECK_EQ(g_graph_read_ids.size(), slot_ids.size());
    const bool verify = tokens_per_seq > 1;
    if (VLOG_IS_ON(1) && verify && !is_graph_warmup) {
      for (int32_t s = 0; s < active_seqs; ++s) {
        const int32_t slot = slot_ids[s];
        VLOG(1) << "PD PLE graph read=" << g_graph_read_ids[s]
                << " write=" << slot << " position=" << seq_positions[s]
                << " request_id="
                << (static_cast<size_t>(s) < g_graph_request_ids.size()
                        ? g_graph_request_ids[s]
                        : std::string());
      }
    }
    if (fast_pd_ple && verify) {
      auto& req_map = ple_slot_request_ids()[this];
      auto is_in_memory = [&](int32_t s, int32_t read_id, int64_t pos) {
        if (static_cast<size_t>(s) >= g_graph_request_ids.size() ||
            g_graph_request_ids[s].empty()) {
          return false;
        }
        auto rit = req_map.find(read_id);
        if (rit == req_map.end() || rit->second != g_graph_request_ids[s]) {
          return false;
        }
        auto it_st = slot_states_.find(read_id);
        auto& cpos_map = ple_pending_conv_pos()[this];
        const int64_t cpos =
            (cpos_map.count(read_id) > 0)
                ? cpos_map[read_id]
                : (it_st != slot_states_.end() ? it_st->second.pending_position
                                               : -1);
        return (it_st != slot_states_.end()) &&
               it_st->second.pending_conv.defined() && (pos > cpos) &&
               (pos - cpos <= it_st->second.pending_conv.size(0));
      };
      bool any_needs_restore = false;
      bool any_slot_move = false;
      for (int32_t s = 0; s < active_seqs; ++s) {
        const int64_t pos = seq_positions[s];
        if (pos == 0) continue;
        if (!is_in_memory(s, g_graph_read_ids[s], pos)) {
          any_needs_restore = true;
        } else if (g_graph_read_ids[s] != slot_ids[s]) {
          any_slot_move = true;
        }
      }
      if (any_needs_restore || any_slot_move) {
        prep_lock.unlock();
        drain_pending_async_ple(this);
        prep_lock.lock();
        // Snapshot any source states that are moving slots (handles swap
        // aliasing).
        std::vector<SlotState> moved_states(static_cast<size_t>(active_seqs));
        std::vector<int64_t> moved_positions(static_cast<size_t>(active_seqs),
                                             -1);
        auto& positions = ple_pending_conv_pos()[this];
        std::vector<bool> is_moved(static_cast<size_t>(active_seqs), false);
        for (int32_t s = 0; s < active_seqs; ++s) {
          const int32_t slot = slot_ids[s];
          const int32_t read_id = g_graph_read_ids[s];
          const int64_t pos = seq_positions[s];
          if (pos > 0 && read_id != slot && is_in_memory(s, read_id, pos)) {
            moved_states[static_cast<size_t>(s)] = slot_states_[read_id];
            auto it = positions.find(read_id);
            moved_positions[static_cast<size_t>(s)] =
                it == positions.end()
                    ? moved_states[static_cast<size_t>(s)].pending_position
                    : it->second;
            is_moved[static_cast<size_t>(s)] = true;
          }
        }
        for (int32_t s = 0; s < active_seqs; ++s) {
          const int32_t slot = slot_ids[s];
          const int32_t read_id = g_graph_read_ids[s];
          const int64_t pos = seq_positions[s];
          const std::string req_id =
              (static_cast<size_t>(s) < g_graph_request_ids.size())
                  ? g_graph_request_ids[s]
                  : std::string();
          if (pos == 0) {
            slot_states_[slot] = SlotState{};
            ple_pending_conv_pos()[this].erase(slot);
            if (!req_id.empty()) req_map[slot] = req_id;
          } else if (is_moved[static_cast<size_t>(s)]) {
            slot_states_[slot] =
                std::move(moved_states[static_cast<size_t>(s)]);
            positions[slot] = moved_positions[static_cast<size_t>(s)];
            if (!req_id.empty()) req_map[slot] = req_id;
          } else if (read_id == slot && is_in_memory(s, read_id, pos)) {
            // Already in place; conv_history & context_tokens advance below.
          } else {
            // Newly arrived request from Prefill: restore from pd_cache.
            prep_lock.unlock();
            restore_cache(slot_states_[slot],
                          buf.pd_cache,
                          read_id,
                          slot,
                          pos,
                          /*verify=*/true,
                          is_graph_warmup);
            prep_lock.lock();
            ple_pending_conv_pos()[this].erase(slot);
            if (!req_id.empty()) req_map[slot] = req_id;
          }
        }
      }
    } else {
      prep_lock.unlock();
      drain_pending_async_ple(this);
      for (int32_t s = 0; s < active_seqs; ++s) {
        const int32_t slot = slot_ids[s];
        restore_cache(slot_states_[slot],
                      buf.pd_cache,
                      g_graph_read_ids[s],
                      slot,
                      seq_positions[s],
                      verify,
                      is_graph_warmup);
      }
      prep_lock.lock();
    }
  }
  for (int32_t s = 0; s < padded_seqs; ++s) {
    const bool is_active = s < active_seqs;
    SlotState* st = nullptr;
    if (is_active) {
      const int32_t slot =
          (static_cast<size_t>(s) < slot_ids.size()) ? slot_ids[s] : s;
      st = &slot_states_[slot];
      if (seq_positions[s] == 0) {
        st->conv_history = torch::Tensor();
      } else if (st->pending_conv.defined()) {
        auto& cpos_map = ple_pending_conv_pos()[this];
        const int64_t ppos =
            (cpos_map.count(slot) > 0) ? cpos_map[slot] : st->pending_position;
        const int64_t accepted = seq_positions[s] - ppos;
        if (accepted > 0 && accepted <= st->pending_conv.size(0)) {
          remember_conv(*st, st->pending_conv.slice(0, 0, accepted));
        }
      }
      st->pending_conv = torch::Tensor();
    }
    if (st != nullptr && st->conv_history.defined()) {
      buf.history.select(0, s).copy_(st->conv_history, /*non_blocking=*/true);
    } else {
      buf.history.select(0, s).zero_();
    }
  }

  prep_lock.unlock();
  auto flat_tok = tokens.reshape({-1}).contiguous();
  const int32_t tok_numel = static_cast<int32_t>(
      std::min<int64_t>(flat_tok.numel(), padded_num_tokens));
  const bool tok_is_i32 = (flat_tok.scalar_type() == torch::kInt32);
  CHECK(tok_is_i32 || flat_tok.scalar_type() == torch::kLong)
      << "Unsupported PLE token dtype: " << flat_tok.scalar_type();

  const bool eligible =
      !buf.pd_cache.defined() || (fast_pd_ple && tokens_per_seq > 1);
  // torch_musa registers MUSA as PrivateUse1. CPU tokens must stay on the
  // synchronous path because the stream copy below is device-to-host.
  const auto device_type = flat_tok.device().type();
  const bool musa_tokens = device_type == c10::DeviceType::PrivateUse1;
  const bool use_async = eligible && qwen4_async_ple_enabled() && musa_tokens;
  LOG_FIRST_N(INFO, 1) << "Qwen4 PLE graph lookup: device_type="
                       << static_cast<int>(device_type)
                       << " is_cuda=" << flat_tok.is_cuda()
                       << " pd_cache=" << buf.pd_cache.defined()
                       << " fast_pd=" << fast_pd_ple
                       << " tokens_per_seq=" << tokens_per_seq
                       << " async_enabled=" << qwen4_async_ple_enabled()
                       << " use_async=" << use_async;
  if (use_async) {
    AsyncPleJob job;
    job.ple = this;
    job.key = key;
    job.slot_ids = slot_ids;
    job.seq_positions = seq_positions;
    job.tokens_per_seq = tokens_per_seq;
    job.padded_num_tokens = padded_num_tokens;
    job.tok_numel = tok_numel;
    job.tok_is_i32 = tok_is_i32;
    job.previous_positions.reserve(active_seqs);
    {
      std::lock_guard<std::mutex> lk(ple_async_mutex());
      for (int32_t s = 0; s < active_seqs; ++s) {
        const int32_t slot =
            static_cast<size_t>(s) < slot_ids.size() ? slot_ids[s] : s;
        auto& st = slot_states_[slot];
        job.previous_positions.push_back(st.pending_position);
        st.pending_position = seq_positions[s];
      }
      ple_pending_jobs()[this].push_back(std::move(job));
      ++ple_inflight_callbacks()[this];
    }
    musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
    const size_t tok_bytes = static_cast<size_t>(tok_numel) *
                             (tok_is_i32 ? sizeof(int32_t) : sizeof(int64_t));
    if (tok_bytes > 0) {
      CHECK_EQ(musaMemcpyAsync(buf.tokens_pinned.data_ptr(),
                               flat_tok.data_ptr(),
                               tok_bytes,
                               musaMemcpyDeviceToHost,
                               stream),
               musaSuccess);
    }
    CHECK_EQ(musaLaunchHostFunc(stream, ple_async_lookup_trampoline, this),
             musaSuccess);
    const size_t emb_bytes = static_cast<size_t>(buf.embedding.numel()) *
                             static_cast<size_t>(buf.embedding.element_size());
    CHECK_EQ(musaMemcpyAsync(buf.embedding.data_ptr(),
                             buf.embedding_pinned.data_ptr(),
                             emb_bytes,
                             musaMemcpyHostToDevice,
                             stream),
             musaSuccess);
    COUNTER_INC(musa_qwen4_ple_async_total);
  } else {
    if (!eligible) {
      COUNTER_INC(musa_qwen4_ple_sync_pd_total);
    } else if (!qwen4_async_ple_enabled()) {
      COUNTER_INC(musa_qwen4_ple_sync_disabled_total);
    } else {
      COUNTER_INC(musa_qwen4_ple_sync_device_total);
    }
    drain_pending_async_ple(this);
    std::lock_guard<std::mutex> lk(ple_async_mutex());
    async_lookup_state_.key = key;
    async_lookup_state_.slot_ids = slot_ids;
    async_lookup_state_.seq_positions = seq_positions;
    async_lookup_state_.tokens_per_seq = tokens_per_seq;
    async_lookup_state_.padded_num_tokens = padded_num_tokens;
    async_lookup_state_.tok_numel = tok_numel;
    async_lookup_state_.tok_is_i32 = false;
    auto cpu_tok = flat_tok.to(torch::kCPU).to(torch::kLong).contiguous();
    std::memcpy(buf.tokens_pinned.data_ptr<int64_t>(),
                cpu_tok.data_ptr<int64_t>(),
                static_cast<size_t>(tok_numel) * sizeof(int64_t));
    run_ple_lookup();
    buf.embedding.copy_(buf.embedding_pinned, /*non_blocking=*/true);
  }
}

torch::Tensor Qwen4PLEImpl::forward_decode_graph(const torch::Tensor& streams,
                                                 const torch::Tensor& cache) {
  auto it = graph_buffers_.find(active_graph_key_);
  CHECK(it != graph_buffers_.end())
      << "Qwen4 PLE decode graph buffer not prepared for key="
      << active_graph_key_;
  auto& buf = it->second;
  buf.pd_cache = cache;
  CHECK_EQ(streams.size(0), buf.embedding.size(0));
  auto projected =
      xllm::kernel::musa::matmul(buf.embedding, kv_weight_, std::nullopt);
  auto key = projected.slice(-1, 0, hc_count_ * hidden_size_);
  auto value = projected.slice(-1, hc_count_ * hidden_size_);
  torch::Tensor conv_input;
  auto gated = gate(key, value, streams, &conv_input);
  auto output = short_conv_batched(conv_input,
                                   gated,
                                   streams,
                                   buf.history,
                                   buf.num_seqs,
                                   buf.tokens_per_seq);
  buf.conv_input.copy_(conv_input);
  return output;
}

void Qwen4PLEImpl::commit_decode_graph_step(
    const std::vector<int32_t>& slot_ids,
    const std::vector<int64_t>& seq_positions,
    int32_t tokens_per_seq,
    bool is_spec_verify) {
  std::unique_lock<std::mutex> commit_lock(ple_async_mutex());
  auto it = graph_buffers_.find(active_graph_key_);
  if (it == graph_buffers_.end()) {
    return;
  }
  auto& buf = it->second;
  static const bool fast_pd_ple_commit = [] {
    const char* env = std::getenv("XLLM_QWEN4_FAST_PD_PLE");
    return env == nullptr || env[0] != '0';
  }();
  if (buf.pd_cache.defined() && (!fast_pd_ple_commit || !is_spec_verify)) {
    CHECK_EQ(is_spec_verify, tokens_per_seq > 1);
    // PD lookup was synchronous. Never hold the callback mutex across a
    // blocking host-to-device header copy.
    commit_lock.unlock();
  }
  const int32_t active_seqs = static_cast<int32_t>(seq_positions.size());
  for (int32_t s = 0; s < active_seqs; ++s) {
    const int32_t slot =
        (static_cast<size_t>(s) < slot_ids.size()) ? slot_ids[s] : s;
    auto& st = slot_states_[slot];
    const int64_t begin = static_cast<int64_t>(s) * tokens_per_seq;
    const int64_t end = begin + tokens_per_seq;
    auto seq_conv = buf.conv_input.slice(0, begin, end).detach();
    if (is_spec_verify) {
      ple_pending_conv_pos()[this][slot] = seq_positions[s];
      if (!fast_pd_ple_commit || !buf.pd_cache.defined()) {
        st.pending_position = seq_positions[s];
      }
      st.pending_conv = seq_conv.clone();
    } else {
      remember_conv(st, seq_conv);
      if (buf.pd_cache.defined()) {
        remember_context(st, st.pending_tokens);
        st.pending_tokens = torch::Tensor();
        save_cache(st, buf.pd_cache, slot, seq_positions[s] + tokens_per_seq);
      }
      // For non-spec-verify decode, pending_tokens is committed on next step
      // via seq_positions advancing by tokens_per_seq.
    }
  }
}

void Qwen4PLEImpl::load_state_dict(const StateDict& state_dict) {
  auto load =
      [&](const std::string& name, torch::Tensor& weight, bool& loaded) {
        auto tensor = state_dict.get_tensor(name);
        if (!tensor.defined()) {
          return;
        }
        CHECK(!loaded) << "Qwen4 PLE weight already loaded: "
                       << state_dict.prefix() << name;
        if (weight.sizes() != tensor.sizes() && name == "conv1d.weight" &&
            tensor.dim() == 2) {
          tensor = tensor.unsqueeze(1);
        }
        CHECK_EQ(weight.sizes(), tensor.sizes())
            << "Qwen4 PLE shape mismatch for " << state_dict.prefix() << name;
        weight.copy_(tensor.to(weight.options()));
        loaded = true;
      };
  load("kv_proj.weight", kv_weight_, kv_loaded_);
  const int64_t hyper = hc_count_ * hidden_size_;
  if (auto key = state_dict.get_tensor("key_proj.weight"); key.defined()) {
    CHECK_EQ(key.size(0), hyper);
    CHECK_EQ(key.size(1), embed_dim_);
    kv_weight_.slice(0, 0, hyper).copy_(key.to(kv_weight_.options()));
    key_proj_loaded_ = true;
  }
  if (auto value = state_dict.get_tensor("value_proj.weight");
      value.defined()) {
    CHECK_EQ(value.size(0), hidden_size_);
    CHECK_EQ(value.size(1), embed_dim_);
    kv_weight_.slice(0, hyper, hyper + hidden_size_)
        .copy_(value.to(kv_weight_.options()));
    value_proj_loaded_ = true;
  }
  kv_loaded_ = kv_loaded_ || (key_proj_loaded_ && value_proj_loaded_);
  load("norm_key.weight", norm_key_, norm_key_loaded_);
  load("norm_query.weight", norm_query_, norm_query_loaded_);
  load("norm_conv.weight", norm_conv_, norm_conv_loaded_);
  load("conv1d.weight", conv_weight_, conv_loaded_);

  auto multipliers = state_dict.get_tensor("ple_embedding.layer_multipliers");
  if (multipliers.defined()) {
    CHECK_EQ(multipliers.numel(), multipliers_.numel());
    multipliers_.copy_(multipliers.to(multipliers_.options()));
  }
  auto vocab_sizes =
      state_dict.get_tensor("ple_embedding.ngram_heads_vocab_sizes");
  if (vocab_sizes.defined()) {
    CHECK_EQ(vocab_sizes.numel(), vocab_sizes_.numel());
    CHECK_EQ(vocab_sizes.sum().item<int64_t>(), org_rows_)
        << "PLE vocab sizes do not match the computed table";
    vocab_sizes_.copy_(vocab_sizes.to(vocab_sizes_.options()));
  }
  auto vocab_offsets =
      state_dict.get_tensor("ple_embedding.ngram_heads_offsets");
  if (vocab_offsets.defined()) {
    CHECK_EQ(vocab_offsets.numel(), vocab_offsets_.numel());
    vocab_offsets_.copy_(vocab_offsets.to(vocab_offsets_.options()));
  }
  auto embedding_scale =
      state_dict.get_tensor("ple_embedding.ngram_embedding.weight_scale");
  if (embedding_scale.defined()) {
    embedding_scale_ = embedding_scale.to(torch::kFloat32).cpu();
  }
  auto to_embedding = [&](const torch::Tensor& raw) {
    torch::Tensor values = raw;
    const auto dtype = raw.scalar_type();
    if (dtype == torch::kFloat8_e4m3fn || dtype == torch::kFloat8_e4m3fnuz ||
        dtype == torch::kFloat8_e5m2 || dtype == torch::kFloat8_e5m2fnuz) {
      CHECK(embedding_scale_.defined())
          << "FP8 PLE embedding is missing ngram_embedding.weight_scale";
      values = raw.to(torch::kFloat32) * embedding_scale_.to(torch::kFloat32);
    }
    return values.to(embedding_.options());
  };
  for (int32_t shard = 0; shard < split_parts_; ++shard) {
    const std::string name = "ple_embedding.ngram_embedding.shard_" +
                             std::to_string(shard) + ".weight";
    auto tensor = state_dict.get_tensor(name);
    if (!tensor.defined()) {
      continue;
    }
    CHECK(!shard_loaded_[shard]) << "Duplicate PLE shard " << shard;
    const int64_t begin = static_cast<int64_t>(shard) * shard_rows_;
    const int64_t valid =
        std::min(shard_rows_, std::max<int64_t>(0, org_rows_ - begin));
    CHECK_EQ(tensor.size(1), head_dim_);
    CHECK_GE(tensor.size(0), valid);
    CHECK_LE(tensor.size(0), shard_rows_)
        << "PLE shard " << shard << " is wider than the padded shard";
    if (valid > 0) {
      embedding_.slice(0, begin, begin + valid)
          .copy_(to_embedding(tensor.slice(0, 0, valid)));
    }
    shard_loaded_[shard] = true;
  }
  auto whole = state_dict.get_tensor("ple_embedding.ngram_embedding.weight");
  if (whole.defined()) {
    CHECK_EQ(whole.size(1), head_dim_);
    CHECK_LE(whole.size(0), embedding_.size(0));
    embedding_.slice(0, 0, whole.size(0)).copy_(whole.to(embedding_.options()));
    embedding_loaded_ = true;
  }
  embedding_loaded_ =
      embedding_loaded_ || std::all_of(shard_loaded_.begin(),
                                       shard_loaded_.end(),
                                       [](bool loaded) { return loaded; });
}

void Qwen4PLEImpl::verify_loaded_weights(const std::string& prefix) const {
  CHECK(embedding_loaded_) << "Missing " << prefix << "ple_embedding rows";
  CHECK(kv_loaded_)
      << "Missing " << prefix
      << "kv_proj.weight (or key_proj.weight and value_proj.weight)";
  CHECK(norm_key_loaded_) << "Missing " << prefix << "norm_key.weight";
  CHECK(norm_query_loaded_) << "Missing " << prefix << "norm_query.weight";
  CHECK(norm_conv_loaded_) << "Missing " << prefix << "norm_conv.weight";
  CHECK(conv_loaded_) << "Missing " << prefix << "conv1d.weight";
}

namespace {
thread_local int32_t g_qwen4_graph_padded_num_tokens = 0;
}  // namespace

void set_qwen4_graph_padded_num_tokens(int32_t padded_num_tokens,
                                       bool capture_only,
                                       const std::vector<int32_t>& read_ids) {
  g_qwen4_graph_padded_num_tokens = padded_num_tokens;
  g_pd_capture_only = capture_only;
  g_graph_read_ids = read_ids;
}

int32_t qwen4_graph_padded_num_tokens() {
  return g_qwen4_graph_padded_num_tokens;
}

void set_qwen4_graph_request_ids(const std::vector<std::string>& request_ids) {
  g_graph_request_ids = request_ids;
}

}  // namespace layer
}  // namespace xllm
