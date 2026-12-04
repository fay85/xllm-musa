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

#include <algorithm>
#include <cmath>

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
  const int64_t padded_rows = ((org_rows_ + divisor - 1) / divisor) * divisor;
  shard_rows_ = (org_rows_ + split_parts_ - 1) / split_parts_;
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
      "ngram_embedding.weight",
      torch::empty({padded_rows, head_dim_}, cpu),
      false);
  LOG(INFO) << "Qwen4 PLE layer " << ple_dense_layer_id << " keeps "
            << padded_rows << " x " << head_dim_ << " embedding rows on CPU";

  const int64_t hyper = hc_count_ * hidden_size_;
  kv_weight_ = register_parameter(
      "kv_proj.weight",
      torch::empty({hyper + hidden_size_, embed_dim_}, options),
      false);
  norm_key_ = register_parameter(
      "norm_key.weight", torch::empty({hyper}, options), false);
  norm_query_ = register_parameter(
      "norm_query.weight", torch::empty({hyper}, options), false);
  norm_conv_ = register_parameter(
      "norm_conv.weight", torch::empty({hyper}, options), false);
  conv_weight_ = register_parameter(
      "conv1d.weight",
      torch::empty({hyper, 1, conv_kernel_}, options),
      false);
}

torch::Tensor Qwen4PLEImpl::compute_ngram_ids(
    const torch::Tensor& input_ids,
    const std::vector<int32_t>& cu_seqlens) const {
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
    auto context = torch::full(
        {context_len}, eos_token_id_, token_ids.options());
    auto sequence = torch::cat({context, token_ids}, /*dim=*/0);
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
    const std::vector<int32_t>& cu_seqlens) const {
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
    auto padded = torch::constant_pad_nd(
        rows, {static_cast<int64_t>(state_len_), static_cast<int64_t>(0)});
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

torch::Tensor Qwen4PLEImpl::forward(
    const torch::Tensor& streams,
    const torch::Tensor& input_ids,
    const std::vector<int32_t>& cu_seqlens) const {
  CHECK_EQ(input_ids.numel(), streams.size(0))
      << "Qwen4 PLE token rows must match the hyper-connection rows";
  auto ngram_ids = compute_ngram_ids(input_ids, cu_seqlens);
  auto embedded = embed(ngram_ids).to(streams.device()).to(streams.scalar_type());
  auto projected = torch::nn::functional::linear(embedded, kv_weight_);
  auto key = projected.slice(-1, 0, hc_count_ * hidden_size_);
  auto value = projected.slice(-1, hc_count_ * hidden_size_);
  torch::Tensor conv_input;
  auto gated = gate(key, value, streams, &conv_input);
  return short_conv(conv_input, gated, streams, cu_seqlens);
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
  load("norm_key.weight", norm_key_, norm_key_loaded_);
  load("norm_query.weight", norm_query_, norm_query_loaded_);
  load("norm_conv.weight", norm_conv_, norm_conv_loaded_);
  load("conv1d.weight", conv_weight_, conv_loaded_);

  auto multipliers = state_dict.get_tensor("ple_embedding.layer_multipliers");
  if (multipliers.defined()) {
    CHECK_EQ(multipliers.numel(), multipliers_.numel());
    multipliers_.copy_(multipliers.to(multipliers_.options()));
  }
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
    const int64_t rows =
        std::min(shard_rows_, std::max<int64_t>(0, org_rows_ - begin));
    CHECK_EQ(tensor.size(0), rows);
    CHECK_EQ(tensor.size(1), head_dim_);
    embedding_.slice(0, begin, begin + rows).copy_(tensor.to(embedding_.options()));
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
  CHECK(kv_loaded_) << "Missing " << prefix << "kv_proj.weight";
  CHECK(norm_key_loaded_) << "Missing " << prefix << "norm_key.weight";
  CHECK(norm_query_loaded_) << "Missing " << prefix << "norm_query.weight";
  CHECK(norm_conv_loaded_) << "Missing " << prefix << "norm_conv.weight";
  CHECK(conv_loaded_) << "Missing " << prefix << "conv1d.weight";
}

}  // namespace layer
}  // namespace xllm
