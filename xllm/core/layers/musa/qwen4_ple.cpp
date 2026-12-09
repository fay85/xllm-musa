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
#include "kernels/musa/musa_ops_api.h"

#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

namespace xllm {
namespace layer {
namespace {

constexpr uint64_t kSplitMixGamma = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t kSplitMixM1 = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t kSplitMixM2 = 0x94D049BB133111EBULL;
constexpr int64_t kLayerPrime = 10007;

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
  auto eos_positions =
      torch::where(tokens.eq(eos_token_id),
                   positions,
                   torch::full_like(positions, -1));
  auto previous_inclusive = std::get<0>(eos_positions.cummax(/*dim=*/0));
  auto previous = torch::cat(
      {torch::full({1}, -1, positions.options()),
       previous_inclusive.slice(/*dim=*/0, 0, previous_inclusive.size(0) - 1)},
      /*dim=*/0);
  auto position_in_segment = positions - previous - 1;
  auto source = positions - shift;
  auto gathered = tokens.index({source.clamp_min(0)});
  auto valid = source.ge(0) & position_in_segment.ge(shift);
  return torch::where(valid, gathered, torch::full({}, eos_token_id, tokens.options()));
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
    multipliers[index] =
        static_cast<int64_t>(2 * (mixed % half_bound) + 1);
  }
  multipliers_ = register_buffer(
      "layer_multipliers",
      torch::tensor(multipliers, torch::dtype(torch::kLong).device(torch::kCPU)));

  std::vector<int64_t> sizes(ngram_heads_);
  std::vector<int64_t> offsets(ngram_heads_);
  int64_t offset = 0;
  const uint64_t prime_start =
      static_cast<uint64_t>(args.ngram_vocab_size_base() - 1);
  for (int32_t head = 0; head < ngram_heads_; ++head) {
    const int global_head = ple_dense_layer_id * ngram_heads_ + head;
    const int64_t size = static_cast<int64_t>(
        nth_prime_after(prime_start, global_head + 1));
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
  embedding_ = register_parameter(
      "ngram_embedding_weight",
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
      "conv1d_weight",
      torch::empty({hyper, 1, conv_kernel_}, options),
      false);
  {
    std::lock_guard<std::mutex> lock(ple_registry_mutex());
    ple_registry().push_back(this);
  }
}

torch::Tensor Qwen4PLEImpl::compute_ngram_ids(
    const torch::Tensor& input_ids,
    const std::vector<int32_t>& cu_seqlens,
    const torch::Tensor& context) const {
  auto ids = input_ids.reshape({-1}).to(torch::kLong).to(torch::kCPU);
  const int64_t tokens = ids.size(0);
  auto output = torch::empty({tokens, ngram_heads_},
                             torch::dtype(torch::kLong).device(torch::kCPU));
  std::vector<int32_t> bounds = cu_seqlens;
  if (bounds.size() < 2) {
    bounds = {0, static_cast<int32_t>(tokens)};
  }
  const int64_t context_len = ngram_size_ - 1;
  auto multipliers = multipliers_.to(torch::kCPU);
  auto sizes = vocab_sizes_.to(torch::kCPU);
  auto offsets = vocab_offsets_.to(torch::kCPU);
  for (size_t request = 0; request + 1 < bounds.size(); ++request) {
    const int32_t begin = bounds[request];
    const int32_t end = bounds[request + 1];
    if (end <= begin) {
      continue;
    }
    auto token_ids = ids.slice(0, begin, end);
    auto context_ids =
        context.defined()
            ? context.reshape({-1}).to(torch::kLong).to(torch::kCPU)
            : torch::full({context_len}, eos_token_id_, token_ids.options());
    auto sequence = torch::cat({context_ids, token_ids}, /*dim=*/0);
    std::vector<torch::Tensor> shifted;
    shifted.reserve(ngram_size_);
    for (int32_t shift = 0; shift < ngram_size_; ++shift) {
      shifted.push_back(shift_right(sequence, shift, eos_token_id_));
    }
    auto columns = torch::arange(context_len,
                                 context_len + (end - begin),
                                 sequence.options());
    std::vector<torch::Tensor> blocks;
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
    output.slice(0, begin, end).copy_(torch::cat(blocks, /*dim=*/-1));
  }
  return output;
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
  auto key_streams =
      key.view({tokens, hc_count_, hidden_size_}).to(torch::kFloat32);
  auto query_streams =
      streams.view({tokens, hc_count_, hidden_size_}).to(torch::kFloat32);
  auto key_weight =
      norm_key_.view({hc_count_, hidden_size_}).to(torch::kFloat32);
  auto query_weight =
      norm_query_.view({hc_count_, hidden_size_}).to(torch::kFloat32);
  auto key_norm =
      key_streams *
      torch::rsqrt(key_streams.pow(2).mean(-1, true) + eps_) * (1.0 + key_weight);
  auto query_norm = query_streams *
                    torch::rsqrt(query_streams.pow(2).mean(-1, true) + eps_) *
                    (1.0 + query_weight);
  key_norm = key_norm.to(dtype).to(torch::kFloat32);
  query_norm = query_norm.to(dtype).to(torch::kFloat32);
  auto dot = (key_norm * query_norm).sum(-1).to(dtype).to(torch::kFloat32);
  auto score = (dot / std::sqrt(static_cast<double>(hidden_size_)))
                   .to(dtype)
                   .to(torch::kFloat32);
  auto sign = torch::where(
      score.lt(0),
      torch::full_like(score, -1),
      torch::where(score.gt(0), torch::ones_like(score), torch::zeros_like(score)));
  auto magnitude = torch::sqrt(score.abs().clamp_min(1e-6));
  auto gate_value = torch::sigmoid(sign * magnitude).to(dtype).to(torch::kFloat32);
  auto gated = (gate_value.unsqueeze(-1) * value.unsqueeze(1).to(torch::kFloat32))
                   .to(dtype);
  auto conv_weight =
      norm_conv_.view({hc_count_, hidden_size_}).to(torch::kFloat32);
  auto conv = gemma_norm_rows(gated.view({tokens, hc_count_, hidden_size_}),
                              conv_weight,
                              eps_);
  *conv_input = conv.view({tokens, hc_count_ * hidden_size_});
  return gated.view({tokens, hc_count_ * hidden_size_});
}

torch::Tensor Qwen4PLEImpl::short_conv(
    const torch::Tensor& conv_input,
    const torch::Tensor& gated,
    const torch::Tensor& streams,
    const std::vector<int32_t>& cu_seqlens,
    const torch::Tensor& history) const {
  const int64_t channels = conv_input.size(-1);
  auto output = gated.clone();
  std::vector<int32_t> bounds = cu_seqlens;
  if (bounds.size() < 2) {
    bounds = {0, static_cast<int32_t>(conv_input.size(0))};
  }
  auto weight = conv_weight_.view({channels, 1, conv_kernel_});
  for (size_t request = 0; request + 1 < bounds.size(); ++request) {
    const int32_t begin = bounds[request];
    const int32_t end = bounds[request + 1];
    if (end <= begin) {
      continue;
    }
    auto rows = conv_input.slice(0, begin, end).transpose(0, 1).unsqueeze(0);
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
    auto summed = (gated.slice(0, begin, end) + activated)
                      .to(conv_input.scalar_type());
    auto with_residual =
        (summed.to(torch::kFloat32) +
         streams.slice(0, begin, end).to(torch::kFloat32))
            .to(conv_input.scalar_type());
    output.slice(0, begin, end).copy_(with_residual);
  }
  return output;
}

void Qwen4PLEImpl::remember_context(const torch::Tensor& token_ids) {
  const int64_t context_len = ngram_size_ - 1;
  auto ids = token_ids.reshape({-1}).to(torch::kLong).to(torch::kCPU);
  torch::Tensor combined = context_tokens_.defined()
                               ? torch::cat({context_tokens_, ids}, /*dim=*/0)
                               : ids;
  if (combined.size(0) >= context_len) {
    context_tokens_ =
        combined.slice(0, combined.size(0) - context_len, combined.size(0))
            .contiguous();
    return;
  }
  auto pad = torch::full({context_len - combined.size(0)},
                         eos_token_id_,
                         combined.options());
  context_tokens_ = torch::cat({pad, combined}, /*dim=*/0);
}

void Qwen4PLEImpl::remember_conv(const torch::Tensor& conv_input) {
  torch::Tensor joined = conv_history_.defined()
                             ? torch::cat({conv_history_, conv_input}, /*dim=*/0)
                             : conv_input;
  if (joined.size(0) >= state_len_) {
    conv_history_ =
        joined.slice(0, joined.size(0) - state_len_, joined.size(0)).contiguous();
    return;
  }
  auto pad = torch::zeros({state_len_ - joined.size(0), joined.size(1)},
                          joined.options());
  conv_history_ = torch::cat({pad, joined}, /*dim=*/0);
}

void Qwen4PLEImpl::advance_history(int64_t position) {
  if (position == 0) {
    context_tokens_ = torch::Tensor();
    conv_history_ = torch::Tensor();
  } else if (pending_tokens_.defined()) {
    const int64_t accepted = position - pending_position_;
    CHECK_GT(accepted, 0);
    CHECK_LE(accepted, pending_tokens_.size(0));
    remember_context(pending_tokens_.slice(0, 0, accepted));
    remember_conv(pending_conv_.slice(0, 0, accepted));
  }
  pending_tokens_ = torch::Tensor();
  pending_conv_ = torch::Tensor();
}

void Qwen4PLEImpl::save_prefix_checkpoint(int32_t ckpt_id) {
  if (ckpt_id < 0 || !context_tokens_.defined() || !conv_history_.defined()) {
    return;
  }
  // conv_history_ is never mutated in-place (remember_conv replaces it via cat),
  // so storing a detached tensor avoids cross-stream GPU clone races when
  // prepare_linear_state_cache runs on a different host thread.
  prefix_checkpoints_[ckpt_id] = PrefixCheckpoint{
      context_tokens_.clone(),
      conv_history_.detach(),
  };
}

void Qwen4PLEImpl::restore_prefix_checkpoint(int32_t ckpt_id) {
  if (ckpt_id < 0) {
    return;
  }
  pending_tokens_ = torch::Tensor();
  pending_conv_ = torch::Tensor();
  auto it = prefix_checkpoints_.find(ckpt_id);
  if (it != prefix_checkpoints_.end()) {
    context_tokens_ = it->second.context_tokens.clone();
    conv_history_ = it->second.conv_history;
  } else {
    LOG(WARNING) << "Qwen4 PLE prefix checkpoint miss: ckpt_id=" << ckpt_id;
  }
}

void qwen4_ple_save_prefix_checkpoint(int32_t ckpt_id) {
  std::lock_guard<std::mutex> lock(ple_registry_mutex());
  for (auto* ple : ple_registry()) {
    ple->save_prefix_checkpoint(ckpt_id);
  }
}

void qwen4_ple_restore_prefix_checkpoint(int32_t ckpt_id) {
  std::lock_guard<std::mutex> lock(ple_registry_mutex());
  for (auto* ple : ple_registry()) {
    ple->restore_prefix_checkpoint(ckpt_id);
  }
}

torch::Tensor Qwen4PLEImpl::forward(const torch::Tensor& streams,
                                    const torch::Tensor& input_ids,
                                    const std::vector<int32_t>& cu_seqlens,
                                    const torch::Tensor& positions,
                                    bool is_spec_verify,
                                    int32_t restore_ckpt_id,
                                    int32_t save_ckpt_id) {
  CHECK_EQ(input_ids.numel(), streams.size(0))
      << "Qwen4 PLE token rows must match the hyper-connection rows";
  std::vector<int32_t> bounds = cu_seqlens;
  if (bounds.size() < 2) {
    bounds = {0, static_cast<int32_t>(input_ids.numel())};
  }
  const bool one_sequence = bounds.size() == 2 && bounds[1] > bounds[0];
  int64_t first_position = 0;
  if (positions.defined() && positions.numel() > 0) {
    first_position = positions.flatten()[0].item<int64_t>();
  }
  CHECK(!is_spec_verify || one_sequence);
  if (one_sequence) {
    if (restore_ckpt_id >= 0) {
      auto it = prefix_checkpoints_.find(restore_ckpt_id);
      if (it != prefix_checkpoints_.end()) {
        context_tokens_ = it->second.context_tokens.clone();
        conv_history_ = it->second.conv_history.clone();
        pending_tokens_ = torch::Tensor();
        pending_conv_ = torch::Tensor();
      } else {
        advance_history(first_position);
      }
    } else {
      advance_history(first_position);
    }
  }
  const bool continue_sequence =
      one_sequence && first_position > 0 && context_tokens_.defined();
  auto ngram_ids = compute_ngram_ids(
      input_ids,
      cu_seqlens,
      continue_sequence ? context_tokens_ : torch::Tensor());
  auto embedded = embed(ngram_ids).to(streams.options());
  torch::Tensor conv_input;
  auto output =
      apply_embedding(streams,
                      embedded,
                      cu_seqlens,
                      continue_sequence ? conv_history_ : torch::Tensor(),
                      &conv_input);
  if (is_spec_verify) {
    // Only the next live position determines which verify rows enter history.
    pending_position_ = first_position;
    pending_tokens_ =
        input_ids.to(torch::kCPU, /*non_blocking=*/false, /*copy=*/true);
    pending_conv_ = conv_input.detach();
  } else if (one_sequence) {
    remember_context(input_ids);
    remember_conv(conv_input.detach());
    if (save_ckpt_id >= 0) {
      save_prefix_checkpoint(save_ckpt_id);
    }
  }
  return output;
}

torch::Tensor Qwen4PLEImpl::apply_embedding(
    const torch::Tensor& streams,
    const torch::Tensor& embedded,
    const std::vector<int32_t>& cu_seqlens,
    const torch::Tensor& history,
    torch::Tensor* conv_input) const {
  auto projected = xllm::kernel::musa::matmul(embedded, kv_weight_, std::nullopt);
  auto key = projected.slice(-1, 0, hc_count_ * hidden_size_);
  auto value = projected.slice(-1, hc_count_ * hidden_size_);
  auto gated = gate(key, value, streams, conv_input);
  return short_conv(*conv_input, gated, streams, cu_seqlens, history);
}

void Qwen4PLEImpl::prepare_decode_graph_step(const torch::Tensor& cpu_tokens,
                                             int64_t position) {
  advance_history(position);
  const int64_t rows = cpu_tokens.numel();
  if (!graph_embedding_.defined()) {
    graph_embedding_ = torch::empty({rows, embed_dim_}, kv_weight_.options());
    graph_embedding_pinned_ = torch::empty(
        {rows, embed_dim_},
        torch::TensorOptions()
            .dtype(kv_weight_.scalar_type())
            .device(torch::kCPU)
            .pinned_memory(true));
    graph_history_ = torch::empty({state_len_, hc_count_ * hidden_size_},
                                  kv_weight_.options());
    graph_conv_input_ =
        torch::empty({rows, hc_count_ * hidden_size_}, kv_weight_.options());
  }
  CHECK_EQ(graph_embedding_.size(0), rows);

  // Fast scalar CPU ngram hash + direct memcpy into pinned buffer
  // (avoids ~25 PyTorch tensor allocations/ops per decode round).
  auto tok_i64 = cpu_tokens.reshape({-1}).to(torch::kLong).contiguous();
  const int64_t* tok_ptr = tok_i64.data_ptr<int64_t>();
  const int64_t ctx_len = ngram_size_ - 1;
  std::vector<int64_t> seq(static_cast<size_t>(ctx_len + rows), eos_token_id_);
  if (context_tokens_.defined()) {
    auto ctx_i64 = context_tokens_.reshape({-1}).to(torch::kLong).contiguous();
    const int64_t* ctx_ptr = ctx_i64.data_ptr<int64_t>();
    const int64_t copy_n = std::min(ctx_len, ctx_i64.numel());
    for (int64_t i = 0; i < copy_n; ++i) {
      seq[static_cast<size_t>(ctx_len - copy_n + i)] = ctx_ptr[i];
    }
  }
  for (int64_t i = 0; i < rows; ++i) {
    seq[static_cast<size_t>(ctx_len + i)] = tok_ptr[i];
  }
  const int64_t total_len = ctx_len + rows;
  std::vector<int64_t> pos_in_seg(static_cast<size_t>(total_len), 0);
  int64_t last_eos = -1;
  for (int64_t i = 0; i < total_len; ++i) {
    pos_in_seg[static_cast<size_t>(i)] = i - last_eos - 1;
    if (seq[static_cast<size_t>(i)] == eos_token_id_) {
      last_eos = i;
    }
  }
  const int64_t* mult = multipliers_.data_ptr<int64_t>();
  const int64_t* sizes = vocab_sizes_.data_ptr<int64_t>();
  const int64_t* offsets = vocab_offsets_.data_ptr<int64_t>();
  const size_t elem_bytes = static_cast<size_t>(embedding_.element_size());
  const size_t head_bytes = static_cast<size_t>(head_dim_) * elem_bytes;
  const uint8_t* emb_base = static_cast<const uint8_t*>(embedding_.data_ptr());
  uint8_t* dst_base = static_cast<uint8_t*>(graph_embedding_pinned_.data_ptr());

  for (int64_t r = 0; r < rows; ++r) {
    const int64_t p = ctx_len + r;
    const int64_t seg_pos = pos_in_seg[static_cast<size_t>(p)];
    int64_t shifted[8];
    for (int32_t s = 0; s < ngram_size_; ++s) {
      shifted[s] = (p >= s && seg_pos >= s) ? seq[static_cast<size_t>(p - s)]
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
  graph_embedding_.copy_(graph_embedding_pinned_, /*non_blocking=*/true);
  if (conv_history_.defined()) {
    graph_history_.copy_(conv_history_, /*non_blocking=*/true);
  } else {
    graph_history_.zero_();
  }
}

torch::Tensor Qwen4PLEImpl::forward_decode_graph(const torch::Tensor& streams) {
  CHECK(graph_embedding_.defined());
  CHECK_EQ(streams.size(0), graph_embedding_.size(0));
  torch::Tensor conv_input;
  auto output = apply_embedding(
      streams, graph_embedding_, {}, graph_history_, &conv_input);
  graph_conv_input_.copy_(conv_input);
  return output;
}

void Qwen4PLEImpl::commit_decode_graph_step(const torch::Tensor& cpu_tokens,
                                            int64_t position,
                                            bool is_spec_verify) {
  if (is_spec_verify) {
    pending_position_ = position;
    pending_tokens_ = cpu_tokens;
    pending_conv_ = graph_conv_input_;
  } else {
    remember_context(cpu_tokens);
    remember_conv(graph_conv_input_);
  }
}

void Qwen4PLEImpl::load_state_dict(const StateDict& state_dict) {
  auto load = [&](const std::string& name, torch::Tensor& weight, bool& loaded) {
    auto tensor = state_dict.get_tensor(name);
    if (!tensor.defined()) {
      return;
    }
    CHECK(!loaded) << "Qwen4 PLE weight already loaded: " << state_dict.prefix()
                   << name;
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
  if (auto value = state_dict.get_tensor("value_proj.weight"); value.defined()) {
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
    const std::string name =
        "ple_embedding.ngram_embedding.shard_" + std::to_string(shard) +
        ".weight";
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
  embedding_loaded_ = embedding_loaded_ ||
                      std::all_of(shard_loaded_.begin(),
                                  shard_loaded_.end(),
                                  [](bool loaded) { return loaded; });
}

void Qwen4PLEImpl::verify_loaded_weights(const std::string& prefix) const {
  CHECK(embedding_loaded_) << "Missing " << prefix << "ple_embedding rows";
  CHECK(kv_loaded_) << "Missing " << prefix
                    << "kv_proj.weight (or key_proj.weight and value_proj.weight)";
  CHECK(norm_key_loaded_) << "Missing " << prefix << "norm_key.weight";
  CHECK(norm_query_loaded_) << "Missing " << prefix << "norm_query.weight";
  CHECK(norm_conv_loaded_) << "Missing " << prefix << "norm_conv.weight";
  CHECK(conv_loaded_) << "Missing " << prefix << "conv1d.weight";
}

}  // namespace layer
}  // namespace xllm
