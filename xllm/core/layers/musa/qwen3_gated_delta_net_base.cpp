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

#include "layers/musa/qwen3_gated_delta_net_base.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "core/kernels/musa/gdn_int8_checkpoint.h"
#include "core/kernels/musa/global_capture_instance.h"
#include "core/layers/musa/pcp_context.h"
#include "core/util/env_var.h"
#include "kernels/musa/attention_runner.h"
#include "kernels/musa/gdn_ops.h"
#include "kernels/ops_api.h"

namespace xllm {
namespace layer {

namespace {

// Spec-verify state indices depend only on the logical state ids and the
// accepted counts, which are the same for every GDN layer of one forward.
struct MtpVerifyStateIndicesEntry {
  uint64_t generation = 0;
  uint64_t checkpoint_generation = 0;
  uint64_t base_generation = 0;
  uint64_t conv_generation = 0;
  torch::Tensor base_indices;
  torch::Tensor indices;
  torch::Tensor checkpoint_indices;
  torch::Tensor conv_state_indices;
  torch::Tensor conv_accepted;
};

struct MtpVerifyForwardContext {
  bool active = false;
  const GdnMtpVerifyCache* cache = nullptr;
  uint64_t generation = 0;
  std::unordered_map<const GdnMtpVerifyCache*, MtpVerifyStateIndicesEntry>
      state_indices;
};

MtpVerifyForwardContext& mtp_verify_forward_context() {
  static thread_local MtpVerifyForwardContext context;
  return context;
}

}  // namespace

GdnMtpVerifyForwardScope::GdnMtpVerifyForwardScope(
    const GdnMtpVerifyCache* cache) {
  if (cache == nullptr || !cache->enabled) {
    return;
  }
  MtpVerifyForwardContext& context = mtp_verify_forward_context();
  CHECK(!context.active) << "nested GDN MTP verify forward scopes are invalid";
  context.active = true;
  context.cache = cache;
  ++context.generation;
  active_ = true;
}

GdnMtpVerifyForwardScope::~GdnMtpVerifyForwardScope() {
  if (!active_) {
    return;
  }
  MtpVerifyForwardContext& context = mtp_verify_forward_context();
  context.active = false;
  context.cache = nullptr;
}

bool use_mate_gdn_mtp_kernel() {
  const char* value = std::getenv("XLLM_MATE_GDN_MTP");
  return value == nullptr || value[0] != '0';
}

namespace {
constexpr bool kEnableFusedGdnDecode = true;
constexpr bool kEnableMateGdnDecode = true;
constexpr bool kEnableMateGdnPrefill = true;
constexpr int64_t kDefaultMaxGraphBatchSize = 256;

torch::Tensor l2norm(const torch::Tensor& x, int64_t dim, double eps = 1e-6) {
  auto norm =
      torch::sqrt(torch::sum(torch::square(x), dim, /*keepdim=*/true) + eps);
  return x / norm;
}

torch::Tensor repeat_tensor_heads(const torch::Tensor& tensor,
                                  int64_t target_heads,
                                  int64_t head_dim) {
  const int64_t current_heads = tensor.size(head_dim);
  if (current_heads == target_heads) {
    return tensor;
  }
  CHECK_GT(current_heads, 0) << "current heads must be positive";
  CHECK_EQ(target_heads % current_heads, 0)
      << "target heads must be divisible by current heads, target_heads="
      << target_heads << ", current_heads=" << current_heads;

  const int64_t repeats = target_heads / current_heads;
  std::vector<int64_t> view_shape = tensor.sizes().vec();
  view_shape.insert(view_shape.begin() + head_dim + 1, 1);
  std::vector<int64_t> expand_shape = view_shape;
  expand_shape[head_dim + 1] = repeats;
  std::vector<int64_t> output_shape = tensor.sizes().vec();
  output_shape[head_dim] = target_heads;
  return tensor.unsqueeze(head_dim + 1)
      .expand(expand_shape)
      .reshape(output_shape)
      .contiguous();
}

std::tuple<torch::Tensor, torch::Tensor> torch_recurrent_gated_delta_rule(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor g,
    torch::Tensor beta,
    std::optional<torch::Tensor> initial_state,
    bool use_qk_l2norm_in_kernel = true) {
  auto initial_dtype = query.dtype();

  if (use_qk_l2norm_in_kernel) {
    query = l2norm(query, /*dim=*/-1, /*eps=*/1e-6);
    key = l2norm(key, /*dim=*/-1, /*eps=*/1e-6);
  }

  auto to_float32_and_transpose = [](torch::Tensor x) {
    return x.transpose(1, 2).contiguous().to(torch::kFloat32);
  };
  query = to_float32_and_transpose(query);
  key = to_float32_and_transpose(key);
  value = to_float32_and_transpose(value);
  beta = to_float32_and_transpose(beta);
  g = to_float32_and_transpose(g);
  const int64_t value_num_heads = value.size(1);
  query = repeat_tensor_heads(query, value_num_heads, /*head_dim=*/1);
  key = repeat_tensor_heads(key, value_num_heads, /*head_dim=*/1);

  int64_t batch_size = key.size(0);
  int64_t num_heads = key.size(1);
  int64_t sequence_length = key.size(2);
  int64_t k_head_dim = key.size(3);
  int64_t v_head_dim = value.size(3);

  float scale_val = 1.0 / std::sqrt(static_cast<float>(query.size(-1)));
  query = query * scale_val;
  torch::Tensor core_attn_out = torch::zeros(
      {batch_size, num_heads, sequence_length, v_head_dim},
      torch::TensorOptions().dtype(torch::kFloat32).device(value.device()));
  torch::Tensor last_recurrent_state;
  if (!initial_state.has_value()) {
    last_recurrent_state = torch::zeros(
        {batch_size, num_heads, k_head_dim, v_head_dim},
        torch::TensorOptions().dtype(torch::kFloat32).device(value.device()));
  } else {
    last_recurrent_state =
        initial_state.value().to(value.device(), torch::kFloat32);
  }

  for (int64_t i = 0; i < sequence_length; ++i) {
    torch::Tensor q_t = query.select(/*dim=*/2, i);
    torch::Tensor k_t = key.select(/*dim=*/2, i);
    torch::Tensor v_t = value.select(/*dim=*/2, i);
    torch::Tensor g_t = g.select(/*dim=*/2, i)
                            .exp()
                            .unsqueeze(/*dim=*/-1)
                            .unsqueeze(/*dim=*/-1);
    torch::Tensor beta_t = beta.select(/*dim=*/2, i).unsqueeze(/*dim=*/-1);
    last_recurrent_state = last_recurrent_state * g_t;
    torch::Tensor kv_mem =
        torch::sum(last_recurrent_state * k_t.unsqueeze(-1), -2);
    torch::Tensor delta = (v_t - kv_mem) * beta_t;
    last_recurrent_state =
        last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2);
    core_attn_out.select(2, i) =
        torch::sum(last_recurrent_state * q_t.unsqueeze(-1), -2);
  }

  core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype);
  return std::make_tuple(core_attn_out, last_recurrent_state);
}

// Host-side equivalent of expand_sequence_tensor_to_batch for a small int
// vector. Used for num_accepted_tokens in the spec-verify loops so we avoid a
// per-GDN-layer device->host copy + implicit stream sync (the host values are
// already available in ModelInputParams::num_accepted_tokens_host).
std::vector<int64_t> expand_int_vector_to_batch(const std::vector<int64_t>& src,
                                                int64_t target_batch,
                                                const char* name) {
  const int64_t source = static_cast<int64_t>(src.size());
  CHECK_GT(source, 0) << name << " must not be empty";
  CHECK_EQ(target_batch % source, 0) << name << " cannot be expanded from "
                                     << source << " to " << target_batch;
  const int64_t repeat = target_batch / source;
  std::vector<int64_t> out(static_cast<size_t>(target_batch));
  for (int64_t j = 0; j < target_batch; ++j) {
    out[static_cast<size_t>(j)] = src[static_cast<size_t>(j / repeat)];
  }
  return out;
}

int64_t get_checkpoint_stride(const torch::Tensor& conv_cache,
                              const torch::Tensor& ssm_cache) {
  if (!conv_cache.defined() || !ssm_cache.defined() ||
      conv_cache.numel() == 0 || ssm_cache.numel() == 0) {
    return 1;
  }
  CHECK_GT(conv_cache.size(0), 0) << "conv cache must have positive batch dim";
  CHECK_EQ(ssm_cache.size(0) % conv_cache.size(0), 0)
      << "ssm cache checkpoint layout mismatch, ssm_rows=" << ssm_cache.size(0)
      << ", conv_rows=" << conv_cache.size(0);
  return ssm_cache.size(0) / conv_cache.size(0);
}

torch::Tensor build_linear_state_base_indices(
    const torch::Tensor& logical_state_indices,
    int64_t checkpoint_stride) {
  if (checkpoint_stride == 1) {
    return logical_state_indices;
  }
  return logical_state_indices * checkpoint_stride;
}

torch::Tensor expand_sequence_tensor_to_batch(const torch::Tensor& tensor,
                                              int64_t target_batch,
                                              const char* tensor_name) {
  CHECK(tensor.defined()) << tensor_name << " must be defined";
  CHECK_EQ(tensor.dim(), 1) << tensor_name << " must be a 1D tensor.";
  const int64_t source_batch = tensor.size(0);
  if (source_batch == target_batch) {
    return tensor.contiguous();
  }
  CHECK_GT(source_batch, 0) << tensor_name << " must not be empty.";
  CHECK_EQ(target_batch % source_batch, 0)
      << tensor_name << " cannot be expanded from " << source_batch << " to "
      << target_batch;
  const int64_t repeat_count = target_batch / source_batch;
  return tensor.unsqueeze(1)
      .expand({source_batch, repeat_count})
      .reshape({target_batch})
      .contiguous();
}

torch::Tensor get_mtp_base_state_indices(
    const GdnMtpVerifyCache* cache,
    const torch::Tensor& logical_state_indices,
    const torch::Device& device,
    int64_t checkpoint_stride,
    int64_t batch_size) {
  MtpVerifyForwardContext& context = mtp_verify_forward_context();
  if (!context.active || context.cache != cache) {
    return expand_sequence_tensor_to_batch(
               build_linear_state_base_indices(logical_state_indices,
                                               checkpoint_stride),
               batch_size,
               "linear_state_indices")
        .to(device, torch::kInt32);
  }
  MtpVerifyStateIndicesEntry& entry = context.state_indices[cache];
  if (!entry.base_indices.defined() ||
      entry.base_generation != context.generation) {
    entry.base_indices = expand_sequence_tensor_to_batch(
                             build_linear_state_base_indices(
                                 logical_state_indices, checkpoint_stride),
                             batch_size,
                             "linear_state_indices")
                             .to(device, torch::kInt32);
    entry.base_generation = context.generation;
  }
  return entry.base_indices;
}

std::pair<torch::Tensor, torch::Tensor> get_mtp_conv_state_and_accepted(
    const GdnMtpVerifyCache* cache,
    const torch::Tensor& logical_state_indices,
    const torch::Tensor& num_accepted_tokens,
    const torch::Device& device,
    int64_t batch_size) {
  auto build_pair = [&]() {
    auto state_indices =
        expand_sequence_tensor_to_batch(
            logical_state_indices, batch_size, "logical_state_indices")
            .to(device, torch::kInt32)
            .contiguous();
    torch::Tensor accepted =
        expand_sequence_tensor_to_batch(
            num_accepted_tokens, batch_size, "num_accepted_tokens")
            .to(device)
            .contiguous();
    if (accepted.scalar_type() != torch::kInt32 &&
        accepted.scalar_type() != torch::kLong) {
      accepted = accepted.to(torch::kInt32);
    }
    return std::make_pair(std::move(state_indices), std::move(accepted));
  };
  MtpVerifyForwardContext& context = mtp_verify_forward_context();
  if (!context.active || context.cache != cache) {
    return build_pair();
  }
  MtpVerifyStateIndicesEntry& entry = context.state_indices[cache];
  if (!entry.conv_state_indices.defined() || !entry.conv_accepted.defined() ||
      entry.conv_generation != context.generation) {
    std::tie(entry.conv_state_indices, entry.conv_accepted) = build_pair();
    entry.conv_generation = context.generation;
  }
  return {entry.conv_state_indices, entry.conv_accepted};
}

// MTP validation starts from the state after the previously accepted prefix,
// not from the logical row base.  The checkpoint kernel then writes each
// validated token to consecutive expanded SSM rows.
torch::Tensor build_mtp_state_indices(
    const GdnMtpVerifyCache* cache,
    const torch::Tensor& logical_state_indices,
    const torch::Tensor& num_accepted_tokens,
    const torch::Device& device,
    int64_t checkpoint_stride,
    int64_t batch_size,
    int64_t sequence_length) {
  auto base = get_mtp_base_state_indices(
      cache, logical_state_indices, device, checkpoint_stride, batch_size);
  auto accepted =
      get_mtp_conv_state_and_accepted(
          cache, logical_state_indices, num_accepted_tokens, device, batch_size)
          .second.to(device, torch::kInt32);
  return base + accepted.clamp(1, sequence_length) - 1;
}

torch::Tensor build_mtp_checkpoint_state_indices(
    const GdnMtpVerifyCache* cache,
    const torch::Tensor& logical_state_indices,
    const torch::Device& device,
    int64_t checkpoint_stride,
    int64_t batch_size,
    int64_t sequence_length) {
  CHECK_EQ(checkpoint_stride, sequence_length)
      << "MTP checkpoint stride must equal validate sequence length";
  auto base = get_mtp_base_state_indices(
      cache, logical_state_indices, device, checkpoint_stride, batch_size);
  auto offsets = torch::arange(sequence_length, base.options());
  return (base.unsqueeze(1) + offsets).contiguous();
}

// Within a verify forward scope the first GDN layer builds the indices and
// later layers reuse them, so a captured verify graph computes them once.
torch::Tensor get_mtp_state_indices(const GdnMtpVerifyCache* cache,
                                    const torch::Tensor& logical_state_indices,
                                    const torch::Tensor& num_accepted_tokens,
                                    const torch::Device& device,
                                    int64_t checkpoint_stride,
                                    int64_t batch_size,
                                    int64_t sequence_length) {
  MtpVerifyForwardContext& context = mtp_verify_forward_context();
  if (!context.active || context.cache != cache) {
    return build_mtp_state_indices(cache,
                                   logical_state_indices,
                                   num_accepted_tokens,
                                   device,
                                   checkpoint_stride,
                                   batch_size,
                                   sequence_length);
  }
  MtpVerifyStateIndicesEntry& entry = context.state_indices[cache];
  if (!entry.indices.defined() || entry.generation != context.generation) {
    entry.indices = build_mtp_state_indices(cache,
                                            logical_state_indices,
                                            num_accepted_tokens,
                                            device,
                                            checkpoint_stride,
                                            batch_size,
                                            sequence_length);
    entry.generation = context.generation;
  }
  return entry.indices;
}

torch::Tensor get_mtp_checkpoint_state_indices(
    const GdnMtpVerifyCache* cache,
    const torch::Tensor& logical_state_indices,
    const torch::Device& device,
    int64_t checkpoint_stride,
    int64_t batch_size,
    int64_t sequence_length) {
  MtpVerifyForwardContext& context = mtp_verify_forward_context();
  if (!context.active || context.cache != cache) {
    return build_mtp_checkpoint_state_indices(cache,
                                              logical_state_indices,
                                              device,
                                              checkpoint_stride,
                                              batch_size,
                                              sequence_length);
  }
  MtpVerifyStateIndicesEntry& entry = context.state_indices[cache];
  if (!entry.checkpoint_indices.defined() ||
      entry.checkpoint_generation != context.generation) {
    entry.checkpoint_indices =
        build_mtp_checkpoint_state_indices(cache,
                                           logical_state_indices,
                                           device,
                                           checkpoint_stride,
                                           batch_size,
                                           sequence_length);
    entry.checkpoint_generation = context.generation;
  }
  return entry.checkpoint_indices;
}

torch::Tensor run_spec_verify_conv(const torch::Tensor& mixed_qkv,
                                   torch::Tensor& conv_cache,
                                   const torch::Tensor& logical_state_indices,
                                   const torch::Tensor& num_accepted_tokens,
                                   const torch::Tensor& q_cu_seq_lens,
                                   const torch::Tensor& conv_weight,
                                   int32_t conv_kernel_size,
                                   GdnMtpVerifyCache* verify_cache,
                                   int32_t layer_id,
                                   const torch::Tensor& ba_input,
                                   const torch::Tensor& ba_weight,
                                   const torch::Tensor& ba_output) {
  const int64_t batch_size = mixed_qkv.size(0);
  const int64_t dim = mixed_qkv.size(1);
  const int64_t seq_len = mixed_qkv.size(2);
  // conv_cache layout: [num_blocks, dim, state_len].
  const int64_t expanded_state_len = conv_cache.size(2);
  CHECK_EQ(q_cu_seq_lens.numel(), batch_size + 1)
      << "spec conv q_cu_seq_lens must be cumulative.";
  CHECK_EQ(expanded_state_len, conv_kernel_size - 1 + seq_len - 1)
      << "unexpected speculative conv cache len, expected "
      << (conv_kernel_size - 1 + seq_len - 1) << ", got " << expanded_state_len;
  CHECK_GE(conv_kernel_size, 2)
      << "Qwen3.5 speculative conv expects kernel size >= 2";
  CHECK_EQ(conv_cache.size(1), dim) << "spec conv cache dim mismatch";

  torch::Tensor weight = conv_weight;
  if (weight.dim() == 3) {
    CHECK_EQ(weight.size(1), 1)
        << "spec conv expects weight [dim, 1, width] or [dim, width]";
    weight = weight.squeeze(1);
  }
  CHECK_EQ(weight.dim(), 2)
      << "spec conv expects weight [dim, width], got " << weight.sizes();
  CHECK_EQ(weight.size(0), dim) << "spec conv weight dim mismatch";
  CHECK_EQ(weight.size(1), conv_kernel_size)
      << "spec conv weight width mismatch";

  auto [state_indices, accepted] =
      get_mtp_conv_state_and_accepted(verify_cache,
                                      logical_state_indices,
                                      num_accepted_tokens,
                                      mixed_qkv.device(),
                                      batch_size);
  // Downstream reshapes rely on a dense token-major [batch, seq, dim] buffer
  // even when the input is a strided column slice of the projection output.
  torch::Tensor output =
      torch::empty({batch_size, seq_len, dim}, mixed_qkv.options())
          .transpose(1, 2);
  // The expanded conv row keeps the whole verify window, and the next verify
  // reads its history at the accepted offset, so rejection needs no rollback.
  if (ba_weight.defined()) {
    xllm::kernel::musa::causal_conv1d_mtp_verify_with_projection(
        mixed_qkv,
        weight.to(mixed_qkv.scalar_type()).contiguous(),
        conv_cache,
        state_indices,
        accepted,
        output,
        ba_input,
        ba_weight,
        ba_output);
  } else {
    xllm::kernel::musa::causal_conv1d_mtp_verify(
        mixed_qkv,
        weight.to(mixed_qkv.scalar_type()).contiguous(),
        conv_cache,
        state_indices,
        accepted,
        output,
        /*intermediate=*/torch::Tensor(),
        /*silu_activation=*/true,
        /*write_superstate=*/true);
  }
  if (verify_cache != nullptr && verify_cache->enabled) {
    // Spec-verify graph capture records the GDN layers it ran.
    verify_cache->layer_states[layer_id].conv_intermediate = torch::Tensor();
  }
  return output;
}

torch::Tensor run_spec_verify_gated_delta_rule(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor& ssm_cache,
    const torch::Tensor& checkpoint_indices,
    const std::vector<int64_t>& num_accepted_host,
    const torch::Tensor& cu_seq_lens,
    const std::vector<int32_t>& q_seq_lens_vec,
    bool fla_ssm_state_layout,
    double scale,
    GdnMtpVerifyCache* verify_cache,
    int32_t layer_id) {
  const auto device = value.device();
  const int64_t batch_size = value.size(0);
  const int64_t seq_len = value.size(1);
  CHECK_EQ(cu_seq_lens.numel(), batch_size + 1)
      << "GDN spec verify cu_seq_lens must be cumulative.";
  CHECK_EQ(q_seq_lens_vec.size(), static_cast<size_t>(batch_size))
      << "GDN spec verify q_seq_lens_vec must be per sequence.";
  for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
    CHECK_EQ(q_seq_lens_vec[batch_idx], seq_len)
        << "Qwen3.5 spec verify fused recurrent path expects dense "
           "same-length validate tokens.";
  }

  const int64_t value_num_heads = value.size(-2);
  CHECK_EQ(ssm_cache.size(1), value_num_heads)
      << "GDN spec verify ssm cache head mismatch";
  if (fla_ssm_state_layout) {
    CHECK_EQ(ssm_cache.size(2), key.size(-1))
        << "GDN spec verify ssm cache key dim mismatch";
    CHECK_EQ(ssm_cache.size(3), value.size(-1))
        << "GDN spec verify ssm cache value dim mismatch";
  } else {
    CHECK_EQ(ssm_cache.size(2), value.size(-1))
        << "GDN spec verify legacy ssm cache value dim mismatch";
    CHECK_EQ(ssm_cache.size(3), key.size(-1))
        << "GDN spec verify legacy ssm cache key dim mismatch";
  }

  auto checkpoint_indices_long =
      checkpoint_indices.to(device, torch::kLong).contiguous();
  const std::vector<int64_t> accepted_host = expand_int_vector_to_batch(
      num_accepted_host, batch_size, "num_accepted_tokens");

  auto output = torch::empty_like(value);
  torch::Tensor verify_states = verify_cache != nullptr && verify_cache->enabled
                                    ? torch::empty({batch_size,
                                                    seq_len,
                                                    ssm_cache.size(1),
                                                    ssm_cache.size(2),
                                                    ssm_cache.size(3)},
                                                   ssm_cache.options())
                                    : torch::Tensor();
  const double l2_eps = 1e-6;
  for (int64_t seq_idx = 0; seq_idx < batch_size; ++seq_idx) {
    const int64_t accepted_count = accepted_host[static_cast<size_t>(seq_idx)];
    CHECK_GE(accepted_count, 1)
        << "num_accepted_tokens must be >= 1 for spec verify";
    CHECK_LE(accepted_count, seq_len)
        << "num_accepted_tokens must be <= validate token count";

    auto init_state_index = checkpoint_indices_long.select(0, seq_idx)
                                .select(0, accepted_count - 1)
                                .reshape({1});
    // The fused GDN kernels persist the recurrent state transposed relative to
    // the [HV, K, V] layout used by the reference recurrence.
    const bool transpose_state = fla_ssm_state_layout;
    auto recurrent_state = ssm_cache.index_select(/*dim=*/0, init_state_index)
                               .to(torch::kFloat32)
                               .contiguous();
    if (transpose_state) {
      recurrent_state = recurrent_state.transpose(-1, -2).contiguous();
    }

    for (int64_t token_idx = 0; token_idx < seq_len; ++token_idx) {
      auto q_t = query.select(0, seq_idx).select(0, token_idx).unsqueeze(0);
      auto k_t = key.select(0, seq_idx).select(0, token_idx).unsqueeze(0);
      auto v_t = value.select(0, seq_idx)
                     .select(0, token_idx)
                     .unsqueeze(0)
                     .to(torch::kFloat32);
      q_t = l2norm(q_t, /*dim=*/-1, /*eps=*/l2_eps).to(torch::kFloat32);
      k_t = l2norm(k_t, /*dim=*/-1, /*eps=*/l2_eps).to(torch::kFloat32);
      q_t = repeat_tensor_heads(q_t, value_num_heads, /*head_dim=*/1) *
            static_cast<float>(scale);
      k_t = repeat_tensor_heads(k_t, value_num_heads, /*head_dim=*/1);

      auto g_t = g.select(0, seq_idx)
                     .select(0, token_idx)
                     .to(torch::kFloat32)
                     .view({1, value_num_heads, 1, 1});
      auto beta_t = beta.select(0, seq_idx)
                        .select(0, token_idx)
                        .to(torch::kFloat32)
                        .view({1, value_num_heads, 1});

      recurrent_state = recurrent_state * g_t.exp();
      auto kv_mem = (recurrent_state * k_t.unsqueeze(-1)).sum(/*dim=*/-2);
      auto delta = (v_t - kv_mem) * beta_t;
      recurrent_state =
          recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2);
      auto token_out = (recurrent_state * q_t.unsqueeze(-1)).sum(/*dim=*/-2);
      output.select(0, seq_idx)
          .select(0, token_idx)
          .copy_(token_out.select(0, 0).to(output.scalar_type()));

      auto store_index = checkpoint_indices_long.select(0, seq_idx)
                             .select(0, token_idx)
                             .reshape({1});
      torch::Tensor state_to_store =
          transpose_state ? recurrent_state.transpose(-1, -2).contiguous()
                          : recurrent_state;
      if (verify_states.defined()) {
        verify_states.select(0, seq_idx)
            .select(0, token_idx)
            .copy_(state_to_store.select(0, 0).to(ssm_cache.scalar_type()));
      } else {
        ssm_cache.index_copy_(
            /*dim=*/0, store_index, state_to_store.to(ssm_cache.scalar_type()));
      }
    }
  }

  if (verify_states.defined()) {
    verify_cache->layer_states[layer_id].ssm_intermediate =
        std::move(verify_states);
    verify_cache->layer_states[layer_id].ssm_state_transposed =
        fla_ssm_state_layout;
  }
  return output;
}

torch::Tensor get_cached_single_seq_cu_seqlens(int32_t seg_len,
                                               const torch::Device& dev) {
  thread_local std::unordered_map<uint64_t, torch::Tensor> tls_cu_cache;
  const uint64_t cache_key =
      (static_cast<uint64_t>(static_cast<uint32_t>(dev.index())) << 32) |
      static_cast<uint32_t>(seg_len);
  auto it = tls_cu_cache.find(cache_key);
  if (it != tls_cu_cache.end()) {
    return it->second;
  }
  if (tls_cu_cache.size() >= 128) {
    tls_cu_cache.clear();
  }
  torch::Tensor t = torch::tensor({int32_t{0}, seg_len},
                                  torch::TensorOptions().dtype(torch::kInt32))
                        .to(dev);
  tls_cu_cache.emplace(cache_key, t);
  return t;
}

using CheckpointTargets =
    std::vector<std::vector<xllm::kernel::musa::GdnSinglepassInteriorTarget>>;

CheckpointTargets collect_gdn_checkpoint_targets(
    const std::vector<int32_t>& global_offsets,
    const std::vector<int32_t>& valid_query_lengths,
    const std::vector<int32_t>& live_slots,
    int64_t conv_state_len) {
  if (!xllm::kernel::musa::has_active_gdn_singlepass_checkpoints()) {
    return {};
  }
  CHECK_EQ(global_offsets.size(), valid_query_lengths.size());
  bool any = false;
  CheckpointTargets targets(global_offsets.size());
  for (size_t s = 0; s < global_offsets.size() && s < live_slots.size(); ++s) {
    for (const auto& target :
         xllm::kernel::musa::get_active_gdn_singlepass_checkpoints_for_slot(
             live_slots[s])) {
      const int64_t local_cut =
          static_cast<int64_t>(target.offset_tokens) - global_offsets[s];
      if (local_cut >= conv_state_len && local_cut <= valid_query_lengths[s]) {
        targets[s].push_back(target);
        any = true;
      }
    }
  }
  return any ? std::move(targets) : CheckpointTargets{};
}

torch::Tensor get_reusable_inline_ckpt_state(int64_t num_v_heads,
                                             int64_t head_v_dim,
                                             int64_t head_k_dim,
                                             torch::Device device) {
  const auto opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  if (xllm::runtime::musa::GlobalCaptureInstance::get_instance()
          .is_capturing()) {
    return torch::empty({1, num_v_heads, head_v_dim, head_k_dim}, opts);
  }
  static thread_local std::array<torch::Tensor, 2> scratch_ring;
  static thread_local size_t ring_idx = 0;
  torch::Tensor& scratch = scratch_ring[ring_idx];
  ring_idx ^= 1u;
  if (!scratch.defined() || scratch.size(0) != 1 ||
      scratch.size(1) != num_v_heads || scratch.size(2) != head_v_dim ||
      scratch.size(3) != head_k_dim || !scratch.is_contiguous() ||
      scratch.scalar_type() != torch::kFloat32 || scratch.device() != device) {
    scratch = torch::empty({1, num_v_heads, head_v_dim, head_k_dim}, opts);
  }
  return scratch;
}

std::pair<torch::Tensor, torch::Tensor> run_segmented_gdn_prefill(
    const xllm::kernel::musa::MateGatedDeltaRulePrefillParams& mate_params,
    const CheckpointTargets& local_seq_targets,
    const std::vector<int32_t>& global_offsets,
    const torch::Tensor& pre_conv_rows,
    const torch::Tensor& ssm_cache,
    int64_t conv_state_len,
    const torch::Tensor& graph_output = {}) {
  const int64_t num_seqs_in_pack = static_cast<int64_t>(global_offsets.size());
  const torch::Device device = mate_params.q.device();
  torch::Tensor core_attn_out =
      graph_output.defined() ? graph_output : torch::empty_like(mate_params.v);
  std::vector<torch::Tensor> seq_final_states;
  seq_final_states.reserve(static_cast<size_t>(num_seqs_in_pack));
  for (int64_t s = 0; s < num_seqs_in_pack; ++s) {
    const size_t su = static_cast<size_t>(s);
    const int64_t local_start = (*mate_params.cu_seqlens_host)[su];
    const int64_t local_len =
        (*mate_params.cu_seqlens_host)[su + 1] - local_start;
    const int64_t seq_global_offset = global_offsets[su];
    std::optional<torch::Tensor> cur_state =
        mate_params.initial_state.has_value()
            ? std::optional<torch::Tensor>(
                  mate_params.initial_state->narrow(0, s, 1).contiguous())
            : std::nullopt;

    const auto& targets_s = local_seq_targets[su];
    std::vector<int64_t> cut_points;
    cut_points.reserve(targets_s.size() + 1);
    for (const auto& t : targets_s) {
      const int64_t rel_c =
          static_cast<int64_t>(t.offset_tokens) - seq_global_offset;
      if (cut_points.empty() || cut_points.back() != rel_c) {
        cut_points.push_back(rel_c);
      }
    }
    if (cut_points.empty() || cut_points.back() < local_len) {
      cut_points.push_back(local_len);
    }

    constexpr int64_t kGdnChunkSize = 64;
    int64_t prev_c = 0;
    size_t target_cursor = 0;
    auto flush_checkpoints_at = [&](int64_t cut_pos,
                                    const torch::Tensor& state_1hvk) {
      while (target_cursor < targets_s.size()) {
        const int64_t rel_t =
            static_cast<int64_t>(targets_s[target_cursor].offset_tokens) -
            seq_global_offset;
        if (rel_t != cut_pos) {
          break;
        }
        torch::Tensor conv_3 =
            pre_conv_rows
                .narrow(
                    0, local_start + cut_pos - conv_state_len, conv_state_len)
                .t();
        xllm::kernel::musa::store_gdn_int8_checkpoint_from_tensors(
            ssm_cache,
            state_1hvk.squeeze(0),
            conv_3,
            targets_s[target_cursor].ckpt_logical_id);
        ++target_cursor;
      }
    };

    const bool strided_inputs_ok = mate_params.q.stride(-1) == 1 &&
                                   mate_params.k.stride(-1) == 1 &&
                                   mate_params.v.stride(-1) == 1;
    for (size_t cut_idx = 0; cut_idx < cut_points.size();) {
      const bool seg_has_init_mask =
          prev_c == 0 && mate_params.has_initial_state.has_value() &&
          mate_params.has_initial_state->defined() && cur_state.has_value() &&
          cur_state->defined();
      int64_t inline_ckpt_c = -1;
      int64_t next_c = cut_points[cut_idx];
      size_t step_cuts = 1;
      if (cut_idx + 1 < cut_points.size() && strided_inputs_ok) {
        const int64_t ckpt_c = cut_points[cut_idx];
        const int64_t ckpt_seg_len = ckpt_c - prev_c;
        if (ckpt_seg_len > 0 && (ckpt_seg_len % kGdnChunkSize == 0) &&
            xllm::kernel::musa::mate_gdn_prefill_inline_ckpt_available(
                mate_params.q.size(2),
                mate_params.v.size(2),
                mate_params.q.scalar_type(),
                seg_has_init_mask)) {
          inline_ckpt_c = ckpt_c;
          next_c = cut_points[cut_idx + 1];
          step_cuts = 2;
        }
      }

      const int64_t seg_len = next_c - prev_c;
      CHECK_GT(seg_len, 0);
      xllm::kernel::musa::MateGatedDeltaRulePrefillParams seg_params;
      // Keep [1, seg_len, ...] views contiguous (stride(0) updated) so
      // mate_gated_delta_rule_prefill skips redundant .contiguous() copies.
      auto slice_seq_contig = [&](const torch::Tensor& t) {
        if (t.size(0) == 1 && t.is_contiguous()) {
          return t.squeeze(0)
              .narrow(0, local_start + prev_c, seg_len)
              .unsqueeze(0);
        }
        return t.narrow(1, local_start + prev_c, seg_len);
      };
      seg_params.q = slice_seq_contig(mate_params.q);
      seg_params.k = slice_seq_contig(mate_params.k);
      seg_params.v = slice_seq_contig(mate_params.v);
      seg_params.g = slice_seq_contig(mate_params.g);
      seg_params.beta = slice_seq_contig(mate_params.beta);
      seg_params.scale = mate_params.scale;
      seg_params.use_qk_l2norm_in_kernel = mate_params.use_qk_l2norm_in_kernel;
      if (xllm::kernel::musa::has_padded_piecewise_rows()) {
        torch::Tensor segment_cu = torch::zeros(
            {2}, torch::TensorOptions().dtype(torch::kInt32).device(device));
        segment_cu.select(0, 1).fill_(static_cast<int32_t>(seg_len));
        seg_params.cu_seqlens = std::move(segment_cu);
      } else {
        seg_params.cu_seqlens = get_cached_single_seq_cu_seqlens(
            static_cast<int32_t>(seg_len), device);
      }
      seg_params.cu_seqlens_host = {int32_t{0}, static_cast<int32_t>(seg_len)};
      seg_params.initial_state = cur_state;
      if (prev_c == 0 && mate_params.has_initial_state.has_value() &&
          mate_params.has_initial_state->defined()) {
        seg_params.has_initial_state =
            mate_params.has_initial_state->narrow(0, s, 1);
      }
      if (num_seqs_in_pack == 1 && next_c == cut_points.back() &&
          mate_params.final_state.has_value() &&
          mate_params.final_state->defined()) {
        seg_params.final_state = *mate_params.final_state;
      }
      torch::Tensor inline_ckpt_state;
      if (inline_ckpt_c >= 0) {
        // Ensure any prior side-stream quantize reading the ping-pong slot has
        // completed on the GPU before GDN prefill overwrites it (0 stall when
        // overlapped with preceding GEMMs).
        xllm::kernel::musa::wait_gdn_int8_checkpoint_side_stream(ssm_cache);
        inline_ckpt_state =
            get_reusable_inline_ckpt_state(mate_params.v.size(2),
                                           mate_params.v.size(3),
                                           mate_params.k.size(3),
                                           device);
        seg_params.interior_ckpt_chunk_idx =
            static_cast<int32_t>((inline_ckpt_c - prev_c) / kGdnChunkSize - 1);
        seg_params.interior_ckpt_state = inline_ckpt_state;
      }
      torch::Tensor target_out = slice_seq_contig(core_attn_out);
      const bool use_direct_out =
          (seg_len > 0) && target_out.size(0) == 1 &&
          target_out.is_contiguous() &&
          target_out.scalar_type() == seg_params.v.scalar_type() &&
          target_out.device() == seg_params.v.device();
      if (use_direct_out) {
        seg_params.output = target_out;
      }

      torch::Tensor seg_out;
      torch::Tensor seg_final;
      std::tie(seg_out, seg_final) =
          xllm::kernel::musa::mate_gated_delta_rule_prefill(seg_params);
      if (!use_direct_out || seg_out.data_ptr() != target_out.data_ptr()) {
        core_attn_out.narrow(1, local_start + prev_c, seg_len).copy_(seg_out);
      }
      cur_state = seg_final.scalar_type() == ssm_cache.scalar_type()
                      ? seg_final
                      : seg_final.to(ssm_cache.dtype());

      if (inline_ckpt_c >= 0) {
        flush_checkpoints_at(inline_ckpt_c, inline_ckpt_state);
      }
      flush_checkpoints_at(next_c, *cur_state);
      prev_c = next_c;
      cut_idx += step_cuts;
    }
    seq_final_states.push_back(*cur_state);
  }
  torch::Tensor final_state = (seq_final_states.size() == 1)
                                  ? seq_final_states[0]
                                  : torch::cat(seq_final_states, /*dim=*/0);
  return {core_attn_out, final_state};
}

}  // namespace

void scatter_gdn_mtp_verify_ssm_states(const GdnMtpVerifyCache& cache,
                                       const std::vector<KVCache>& kv_caches,
                                       const ModelInputParams& input_params,
                                       const torch::Tensor& accepted_tokens) {
  if (!cache.enabled || cache.layer_states.empty()) {
    return;
  }
  const auto has_deferred_state =
      [](const GdnMtpVerifyCache::LayerState& state) {
        return (state.ssm_intermediate.defined() &&
                state.ssm_intermediate.numel() > 0) ||
               (state.conv_intermediate.defined() &&
                state.conv_intermediate.numel() > 0);
      };
  // The Mate checkpoint kernel and the conv superstate write verify states in
  // place. Return before any device work: this runs between verify and the
  // first draft, where a host sync would leave the GPU idle.
  if (std::none_of(cache.layer_states.begin(),
                   cache.layer_states.end(),
                   [&](const auto& entry) {
                     return has_deferred_state(entry.second);
                   })) {
    return;
  }
  CHECK(accepted_tokens.defined() && accepted_tokens.dim() == 2);
  const torch::Device device = accepted_tokens.device();
  const int64_t batch = accepted_tokens.size(0);
  const torch::Tensor accepted =
      accepted_tokens.to(device, torch::kLong).contiguous();
  torch::Tensor logical = input_params.embedding.linear_state_indices;
  if (!logical.defined()) {
    logical = torch::tensor(input_params.embedding.linear_state_ids,
                            torch::TensorOptions().dtype(torch::kInt32));
  }
  logical = expand_sequence_tensor_to_batch(
                logical.to(device), batch, "linear_state_indices")
                .to(torch::kLong)
                .contiguous();
  for (const auto& [layer_id, state] : cache.layer_states) {
    if (!has_deferred_state(state)) {
      continue;
    }
    CHECK_GE(layer_id, 0);
    CHECK_LT(static_cast<size_t>(layer_id), kv_caches.size());
    auto& kv_cache =
        const_cast<KVCache&>(kv_caches[static_cast<size_t>(layer_id)]);
    torch::Tensor ssm_cache = kv_cache.get_ssm_cache();
    torch::Tensor conv_cache = kv_cache.get_conv_cache();
    // The kernel finds each sequence's accepted step from accepted_tokens on
    // device and skips padding rows whose logical state id is -1.
    xllm::kernel::musa::scatter_gdn_mtp_verify_states(
        ssm_cache,
        state.ssm_intermediate,
        conv_cache,
        state.conv_intermediate,
        logical,
        accepted,
        get_checkpoint_stride(conv_cache, ssm_cache));
  }
}

Qwen3GatedDeltaNetBaseImpl::Qwen3GatedDeltaNetBaseImpl(
    const ModelArgs& args,
    const QuantArgs& quant_args,
    const ParallelArgs& parallel_args,
    const torch::TensorOptions& options) {
  tp_size_ = parallel_args.tp_group_->world_size();
  rank_ = parallel_args.tp_group_->rank();
  num_k_heads_ = args.linear_num_key_heads();
  num_v_heads_ = args.linear_num_value_heads();
  head_k_dim_ = args.linear_key_head_dim();
  head_v_dim_ = args.linear_value_head_dim();
  k_size_ = num_k_heads_ * head_k_dim_;
  v_size_ = num_v_heads_ * head_v_dim_;
  conv_kernel_size_ = args.linear_conv_kernel_dim();

  // Shared causal conv projection over mixed QKV states.
  conv1d_ = register_module("conv1d",
                            ColumnParallelLinear(args.linear_conv_kernel_dim(),
                                                 k_size_ * 2 + v_size_,
                                                 /*bias=*/false,
                                                 /*gather_output=*/false,
                                                 quant_args,
                                                 parallel_args.tp_group_,
                                                 options));

  auto opts = options.dtype(torch::kFloat32);
  dt_bias_ = register_parameter("dt_bias",
                                torch::ones({num_v_heads_ / tp_size_}, opts),
                                /*requires_grad=*/false);

  A_log_ = register_parameter("A_log",
                              torch::empty({num_v_heads_ / tp_size_}, opts),
                              /*requires_grad=*/false);

  // Output projection and gated RMSNorm shared by hybrid variants.
  o_proj_ = register_module("out_proj",
                            RowParallelLinear(v_size_,
                                              args.hidden_size(),
                                              /*bias=*/false,
                                              /*input_is_parallelized=*/true,
                                              /*if_reduce_results=*/true,
                                              quant_args,
                                              parallel_args.tp_group_,
                                              options));

  // Qwen3.5 uses SiLU. Qwen4 sets output_gate_type to sigmoid.
  const bool silu_gate = args.output_gate_type() != "sigmoid";
  norm_ = register_module(
      "norm",
      musa::RmsNormGated(head_v_dim_,
                         kDefaultMaxGraphBatchSize * (num_v_heads_ / tp_size_),
                         args.rms_norm_eps(),
                         options,
                         silu_gate));
}

void Qwen3GatedDeltaNetBaseImpl::load_common_state_dict(
    const StateDict& state_dict) {
  const int64_t rank = rank_;
  const int64_t world_size = tp_size_;
  const int32_t shard_tensor_count = 3;
  const std::vector<int64_t> shard_sizes = {
      k_size_ / tp_size_, k_size_ / tp_size_, v_size_ / tp_size_};

  if (auto w = state_dict.get_tensor("conv1d.weight"); w.defined()) {
    conv1d_->load_state_dict(
        StateDict({{"weight", w.squeeze(1)}}), shard_tensor_count, shard_sizes);
  }
  o_proj_->load_state_dict(state_dict.get_dict_with_prefix("out_proj."));
  if (auto w = state_dict.get_tensor("norm.weight"); w.defined()) {
    norm_->load_state_dict(StateDict({{"weight", w}}));
  }
  LOAD_SHARDED_WEIGHT(dt_bias, 0);
  LOAD_SHARDED_WEIGHT(A_log, 0);
}

void Qwen3GatedDeltaNetBaseImpl::verify_common_loaded_weights(
    const std::string& prefix) const {
  CHECK(dt_bias_is_loaded_)
      << "Missing required weight after all shards loaded: " << prefix
      << "dt_bias";
  CHECK(A_log_is_loaded_) << "Missing required weight after all shards loaded: "
                          << prefix << "A_log";
}

std::pair<torch::Tensor, torch::Tensor>
Qwen3GatedDeltaNetBaseImpl::project_padded_inputs(
    const NormalizedHiddenStates& hidden_states,
    const AttentionMetadata& attn_metadata) {
  if (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) {
    auto [qkvz_flat, ba_flat] = project_flat_inputs(hidden_states);
    return {reshape_qkvz_with_pad(attn_metadata, qkvz_flat),
            reshape_qkvz_with_pad(attn_metadata, ba_flat)};
  }
  return project_decode_inputs(hidden_states);
}

torch::Tensor Qwen3GatedDeltaNetBaseImpl::conv_fused_ba_weight(
    const NormalizedHiddenStates& hidden_states,
    const AttentionMetadata& attn_metadata,
    bool use_spec_verify) const {
  if (!use_spec_verify || !uses_contiguous_qkvzba_layout()) {
    return torch::Tensor();
  }
  const torch::Tensor weight = fusable_ba_weight();
  const torch::Tensor& values = hidden_states.values;
  if (!weight.defined() || !values.defined() || !values.is_contiguous()) {
    return torch::Tensor();
  }
  const int64_t hidden_size = values.size(-1);
  int64_t batch = 0;
  int64_t seq_len = 0;
  if (attn_metadata.is_prefill || attn_metadata.is_chunked_prefill) {
    const bool has_host_lens = !attn_metadata.q_seq_lens_vec.empty();
    batch = has_host_lens
                ? static_cast<int64_t>(attn_metadata.q_seq_lens_vec.size())
                : attn_metadata.q_seq_lens.size(0);
    seq_len = attn_metadata.max_query_len;
    const bool uniform_max_len =
        batch == 1 ||
        (has_host_lens &&
         std::all_of(attn_metadata.q_seq_lens_vec.begin(),
                     attn_metadata.q_seq_lens_vec.begin() + batch,
                     [seq_len](int32_t len) { return len == seq_len; }));
    if (values.dim() != 2 || !uniform_max_len || batch <= 0 ||
        values.size(0) != batch * seq_len) {
      return torch::Tensor();
    }
  } else {
    if (values.dim() != 3) {
      return torch::Tensor();
    }
    batch = values.size(0);
    seq_len = values.size(1);
  }
  const bool supported =
      xllm::kernel::musa::causal_conv1d_mtp_verify_with_projection_supported(
          batch,
          seq_len,
          conv_kernel_size_,
          values.scalar_type(),
          values.view({batch * seq_len, hidden_size}),
          weight);
  return supported ? weight : torch::Tensor();
}

torch::Tensor Qwen3GatedDeltaNetBaseImpl::project_input(
    ColumnParallelLinear& projection,
    const NormalizedHiddenStates& hidden_states) {
  if (hidden_states.has_fp8() &&
      projection->supports_block_fp8_quantized_input()) {
    return projection->forward_block_fp8_quantized(hidden_states.fp8_values,
                                                   hidden_states.fp8_scales);
  }
  return projection->forward(hidden_states.values);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
Qwen3GatedDeltaNetBaseImpl::split_qkvzba(const torch::Tensor& qkvz_flat,
                                         const torch::Tensor& ba_flat) {
  xllm::kernel::FusedQkvzbaSplitReshapeParams fused_params;
  fused_params.mixed_qkvz = qkvz_flat;
  fused_params.mixed_ba = ba_flat;
  fused_params.num_heads_qk = static_cast<int32_t>(num_k_heads_ / tp_size_);
  fused_params.num_heads_v = static_cast<int32_t>(num_v_heads_ / tp_size_);
  fused_params.head_qk = static_cast<int32_t>(head_k_dim_);
  fused_params.head_v = static_cast<int32_t>(head_v_dim_);

  xllm::kernel::musa::FusedQkvzbaSplitReshapeExtras fused_extras;
  fused_extras.contiguous_input_layout = uses_contiguous_qkvzba_layout();
  const int64_t local_nk = num_k_heads_ / tp_size_;
  const int64_t local_nv = num_v_heads_ / tp_size_;
  const int64_t expected_m = qkvz_flat.size(0);
  constexpr int64_t kPersistentMaxRows = 256;
  if (expected_m <= kPersistentMaxRows) {
    const int64_t expected_qkv_dim =
        2 * local_nk * head_k_dim_ + local_nv * head_v_dim_;
    const int64_t expected_z_dim = local_nv * head_v_dim_;
    const auto grow_2d = [kPersistentMaxRows](
                             torch::Tensor& buf,
                             int64_t d,
                             const torch::TensorOptions& options) {
      const bool needs = !buf.defined() || buf.size(0) != kPersistentMaxRows ||
                         buf.size(1) != d ||
                         buf.scalar_type() != options.dtype().toScalarType() ||
                         buf.device() != options.device();
      if (needs) {
        buf = torch::empty({kPersistentMaxRows, d}, options);
      }
    };
    grow_2d(mixed_qkv_out_buf_, expected_qkv_dim, qkvz_flat.options());
    grow_2d(z_out_buf_, expected_z_dim, qkvz_flat.options());
    grow_2d(b_out_buf_, local_nv, ba_flat.options());
    grow_2d(a_out_buf_, local_nv, ba_flat.options());
    fused_extras.mixed_qkv_out_buf = mixed_qkv_out_buf_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/expected_m);
    fused_extras.z_out_buf = z_out_buf_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/expected_m);
    fused_extras.b_out_buf = b_out_buf_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/expected_m);
    fused_extras.a_out_buf = a_out_buf_.narrow(
        /*dim=*/0, /*start=*/0, /*length=*/expected_m);
  }
  return xllm::kernel::musa::fused_qkvzba_split_reshape_cat(fused_params,
                                                            fused_extras);
}

torch::Tensor Qwen3GatedDeltaNetBaseImpl::forward(
    const NormalizedHiddenStates& hidden_states,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params) {
  // Early-return on dummy shards. Under dp>1, an empty shard is padded with a
  // fake token by worker_impl but its GDN state tensors (linear_state_ids,
  // has_initial_states etc.) may be empty/undefined. Entering
  // get_linear_state_indices() would CHECK-fail or write fake index 0 into a
  // real cache slot.
  if (attn_metadata.is_dummy) {
    return torch::zeros_like(hidden_states.values);
  }
  musa_pcp::Context* pcp_context = attn_metadata.pcp_context;
  // Save original hidden_states size for potential padding later
  const int64_t original_num_tokens = hidden_states.values.size(0);
  const bool use_spec_verify = input_params.is_spec_verify;
  const int64_t local_nk = num_k_heads_ / tp_size_;
  const int64_t local_nv = num_v_heads_ / tp_size_;
  const int64_t qkv_dim = 2 * local_nk * head_k_dim_ + local_nv * head_v_dim_;
  const int64_t conv_state_len = conv_kernel_size_ - 1;
  const bool is_any_prefill =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
  const int64_t metadata_num_seqs =
      is_any_prefill && !use_spec_verify &&
              !attn_metadata.q_seq_lens_vec.empty()
          ? static_cast<int64_t>(attn_metadata.q_seq_lens_vec.size())
          : 0;
  // Multi-sequence Mate GDN prefill operates directly on packed [1, total_rows]
  // tokens without padding/unpadding across sequence boundaries.
  const bool use_packed_multiseq_prefill = kEnableMateGdnPrefill &&
                                           !use_spec_verify && is_any_prefill &&
                                           metadata_num_seqs > 1;
  const torch::Tensor conv_ba_weight =
      conv_fused_ba_weight(hidden_states, attn_metadata, use_spec_verify);
  torch::Tensor qkvz_padded;
  torch::Tensor ba_padded;
  if (conv_ba_weight.defined()) {
    const torch::Tensor qkvz = project_qkvz(hidden_states);
    if (is_any_prefill) {
      qkvz_padded = use_packed_multiseq_prefill
                        ? qkvz.unsqueeze(0)
                        : reshape_qkvz_with_pad(attn_metadata, qkvz);
    } else {
      qkvz_padded =
          qkvz.view({hidden_states.values.size(0), -1, qkvz.size(-1)});
    }
  } else if (pcp_context != nullptr || use_packed_multiseq_prefill) {
    const torch::Tensor qkvz = project_qkvz(hidden_states);
    if (pcp_context != nullptr) {
      if (musa_pcp::receives_prefix_state(*pcp_context)) {
        // Post the receive after qkvz_proj_ finishes so the persistent FP8 GEMM
        // runs uncontested on all SMs, and overlap the transfer with ba_proj_ /
        // fused_gdn_gating / causal_conv1d.
        musa_pcp::expect_conv_prefix(
            conv_state_len, qkv_dim, qkvz.options(), *pcp_context);
        musa_pcp::expect_prefix_cache_row(kv_cache.get_ssm_cache(),
                                          *pcp_context);
      } else if (uses_contiguous_qkvzba_layout()) {
        torch::Tensor conv_prefix = musa_pcp::extract_conv_prefix(
            qkvz, conv_state_len, qkv_dim, *pcp_context);
        musa_pcp::send_prefix_rows(conv_prefix, *pcp_context);
      }
    }
    const torch::Tensor ba = project_ba(hidden_states);
    if (use_packed_multiseq_prefill) {
      qkvz_padded = qkvz.unsqueeze(0);
      ba_padded = ba.unsqueeze(0);
    } else {
      qkvz_padded = reshape_qkvz_with_pad(attn_metadata, qkvz);
      ba_padded = reshape_qkvz_with_pad(attn_metadata, ba);
    }
  } else {
    std::tie(qkvz_padded, ba_padded) =
        project_padded_inputs(hidden_states, attn_metadata);
  }
  int64_t batch_size = qkvz_padded.size(0);
  int64_t seq_len = qkvz_padded.size(1);

  torch::Tensor qkvz_flat =
      qkvz_padded.view({batch_size * seq_len, qkvz_padded.size(-1)});
  // With conv_ba_weight the spec-verify convolution launch fills ba_flat.
  torch::Tensor ba_flat =
      conv_ba_weight.defined()
          ? torch::empty({batch_size * seq_len, conv_ba_weight.size(0)},
                         qkvz_flat.options())
          : ba_padded.view({batch_size * seq_len, ba_padded.size(-1)});
  torch::Tensor mixed_qkv, z, b, a;
  if ((use_spec_verify || is_any_prefill) && uses_contiguous_qkvzba_layout()) {
    // Each token row already holds [q | k | v | z] and [b | a], and every
    // spec-verify and prefill consumer accepts strided rows, so no split copy
    // is needed.
    mixed_qkv = qkvz_flat.narrow(/*dim=*/-1, /*start=*/0, /*length=*/qkv_dim);
    z = qkvz_flat.narrow(
        /*dim=*/-1, /*start=*/qkv_dim, /*length=*/local_nv * head_v_dim_);
    b = ba_flat.narrow(/*dim=*/-1, /*start=*/0, /*length=*/local_nv);
    a = ba_flat.narrow(/*dim=*/-1, /*start=*/local_nv, /*length=*/local_nv);
  } else {
    std::tie(mixed_qkv, z, b, a) = split_qkvzba(qkvz_flat, ba_flat);
  }

  mixed_qkv = mixed_qkv.view({batch_size, seq_len, mixed_qkv.size(-1)});
  z = z.view({batch_size, seq_len, local_nv, head_v_dim_});
  b = b.view({batch_size, seq_len, local_nv});
  a = a.view({batch_size, seq_len, local_nv});

  torch::Tensor conv_cache = kv_cache.get_conv_cache();
  torch::Tensor ssm_cache = kv_cache.get_ssm_cache();
  torch::Device device = mixed_qkv.device();
  torch::Tensor conv_weight = conv1d_->weight();
  torch::Tensor logical_state_indices =
      get_linear_state_indices(input_params, device);
  const int64_t checkpoint_stride =
      get_checkpoint_stride(conv_cache, ssm_cache);
  GdnMtpVerifyCache* verify_cache =
      input_params.gdn_mtp_verify_cache != nullptr &&
              input_params.gdn_mtp_verify_cache->enabled
          ? input_params.gdn_mtp_verify_cache.get()
          : nullptr;
  const bool use_mate_mtp =
      use_spec_verify && verify_cache != nullptr && use_mate_gdn_mtp_kernel() &&
      input_params.num_accepted_tokens.defined() &&
      xllm::kernel::musa::mate_gdn_mtp_checkpoint_module_available(
          num_k_heads_ / tp_size_,
          num_v_heads_ / tp_size_,
          mixed_qkv.scalar_type(),
          seq_len);
  torch::Tensor logical_read_state_indices;
  torch::Tensor linear_state_base_indices;
  torch::Tensor linear_state_read_base_indices;
  if (!use_mate_mtp) {
    linear_state_base_indices = build_linear_state_base_indices(
        logical_state_indices, checkpoint_stride);
    if (!use_spec_verify && is_any_prefill) {
      logical_read_state_indices =
          get_linear_state_read_indices(input_params, device);
      linear_state_read_base_indices = build_linear_state_base_indices(
          logical_read_state_indices, checkpoint_stride);
    } else {
      logical_read_state_indices = logical_state_indices;
      linear_state_read_base_indices = linear_state_base_indices;
    }
  }
  const int32_t gdn_layer_id = attn_metadata.plan_info != nullptr
                                   ? attn_metadata.plan_info->layer_id
                                   : 0;
  // Exclude chunked-prefill: seq_len==1 chunked batches must not take the fused
  // decode path (that skips process_mixed_qkv while still hitting prefill
  // attn).
  const bool decode_eligible = !is_any_prefill && !use_spec_verify &&
                               seq_len == 1 && checkpoint_stride == 1;
  // Respect the runtime backend contract: the old master hard-wired fused
  // decode, making XLLM_GDN_DECODE_BACKEND=mate ineffective.
  const std::string gdn_decode_backend = [] {
    const char* env = std::getenv("XLLM_GDN_DECODE_BACKEND");
    return env == nullptr ? std::string("mate") : std::string(env);
  }();
  CHECK(gdn_decode_backend == "mate" || gdn_decode_backend == "fused" ||
        gdn_decode_backend == "reference")
      << "Unsupported XLLM_GDN_DECODE_BACKEND=" << gdn_decode_backend;
  const bool use_fused_gdn_decode =
      kEnableFusedGdnDecode && decode_eligible && gdn_decode_backend == "fused";
  const bool use_mate_gdn_decode =
      kEnableMateGdnDecode && decode_eligible && gdn_decode_backend == "mate";
  // Both fused and mate decode paths consume the flat [tokens, dim] mixed_qkv
  // and split q/k/v via strided reads (no contiguous() copies).
  const bool use_flat_mixed_qkv_decode =
      use_fused_gdn_decode || use_mate_gdn_decode;

  const musa_pcp::BucketInputs* checkpoint_bucket_inputs =
      musa_pcp::get_bucket_inputs();
  if (checkpoint_bucket_inputs != nullptr &&
      !checkpoint_bucket_inputs->gdn_checkpoint_runner) {
    checkpoint_bucket_inputs = nullptr;
  }
  const bool single_checkpoint_runner =
      musa_pcp::single_checkpoint_slots() != nullptr &&
      pcp_context != nullptr && !pcp_context->is_batch;
  // The Mate kernel processes padded rows as live tokens, so chunked prefill
  // with an initial state uses it only when no row is padded.
  const bool use_mate_gdn_chunked_prefill =
      attn_metadata.is_chunked_prefill &&
      (batch_size == 1 || use_packed_multiseq_prefill);
  const bool use_mate_gdn_prefill =
      kEnableMateGdnPrefill && !use_spec_verify &&
      (attn_metadata.is_prefill || use_mate_gdn_chunked_prefill);
  const bool packed_mate_prefill =
      use_mate_gdn_prefill && (use_packed_multiseq_prefill || batch_size == 1);
  static const bool use_direct_prefill_qkv =
      ::xllm::util::get_bool_env("XLLM_GDN_PREFILL_DIRECT_QKV", true);
  bool qk_normalized_by_conv = false;
  xllm::kernel::musa::GdnPrefillQkv split_prefill_qkv;
  torch::Tensor pre_conv_rows;
  torch::Tensor g;
  torch::Tensor beta;
  if (!use_spec_verify && is_any_prefill) {
    torch::Tensor conv_input =
        use_packed_multiseq_prefill
            ? mixed_qkv.squeeze(0)
            : reshape_qkvz_unpad(attn_metadata, mixed_qkv);
    if (checkpoint_bucket_inputs != nullptr || single_checkpoint_runner ||
        xllm::kernel::musa::has_active_gdn_singlepass_checkpoints()) {
      pre_conv_rows = conv_input;
    }
    // Canonical recurrent-state validity from linear_state_validity_mask.
    // Do not derive from kv_cache_tokens_nums: prefix-cached tokens do not
    // imply a valid GDN recurrent state (see AttentionMetadataBuilder tests).
    const torch::Tensor& has_initial_state = attn_metadata.has_initial_states;
    const int64_t expected_state_batch =
        use_packed_multiseq_prefill ? metadata_num_seqs : batch_size;
    CHECK(has_initial_state.defined())
        << "has_initial_states must be populated for Qwen3.5 prefill";
    CHECK_EQ(has_initial_state.dim(), 1);
    CHECK_EQ(has_initial_state.numel(), expected_state_batch);
    CHECK_EQ(has_initial_state.scalar_type(), torch::kBool);
    CHECK(has_initial_state.device() == mixed_qkv.device())
        << "has_initial_states must be on the same device as mixed_qkv";
    if (!use_mate_mtp) {
      // a/b are already ready from ba_proj; run gating before waiting on the
      // CP2 conv_3 receive so Rank 1 fills the ~35us MCCL wait gap for free.
      xllm::kernel::FusedGdnGatingParams gdn_params;
      gdn_params.A_log = A_log_;
      gdn_params.a = a.contiguous().view({-1, a.size(-1)});
      gdn_params.b = b.contiguous().view({-1, b.size(-1)});
      gdn_params.dt_bias = dt_bias_;
      gdn_params.beta = 1.0f;
      gdn_params.threshold = 20.0f;
      std::tie(g, beta) = xllm::kernel::fused_gdn_gating(gdn_params);
      g = g.squeeze(0).contiguous().view({batch_size, seq_len, a.size(-1)});
      beta =
          beta.squeeze(0).contiguous().view({batch_size, seq_len, b.size(-1)});
    }
    std::optional<torch::Tensor> conv_prefix = std::nullopt;
    if (pcp_context != nullptr) {
      if (musa_pcp::receives_prefix_state(*pcp_context)) {
        conv_prefix = musa_pcp::take_prefix_rows(*pcp_context);
      } else if (!uses_contiguous_qkvzba_layout()) {
        torch::Tensor prefix = musa_pcp::extract_conv_prefix(
            conv_input, conv_state_len, qkv_dim, *pcp_context);
        musa_pcp::send_prefix_rows(prefix, *pcp_context);
      }
    }
    const int32_t qk_channels = packed_mate_prefill && head_k_dim_ == 128
                                    ? 2 * local_nk * head_k_dim_
                                    : 0;
    mixed_qkv = xllm::kernel::musa::causal_conv1d_prefill(
        conv_input,
        conv_weight,
        conv_cache,
        std::nullopt,
        attn_metadata.q_cu_seq_lens,
        logical_state_indices,
        has_initial_state,
        /*silu_activation=*/true,
        conv_prefix,
        logical_read_state_indices,
        qk_channels,
        &qk_normalized_by_conv,
        use_direct_prefill_qkv && conv_input.size(0) == seq_len
            ? &split_prefill_qkv
            : nullptr);

    if (!split_prefill_qkv.q.defined()) {
      mixed_qkv = use_packed_multiseq_prefill
                      ? mixed_qkv.unsqueeze(0)
                      : reshape_qkvz_with_pad(attn_metadata, mixed_qkv);
      mixed_qkv = mixed_qkv.transpose(1, 2);
    } else if (expected_state_batch > 1) {
      LOG_FIRST_N(INFO, 1)
          << "GDN prefill direct QKV enabled for multiple sequences: "
          << expected_state_batch;
    }
  } else if (use_spec_verify) {
    CHECK(input_params.num_accepted_tokens.defined())
        << "num_accepted_tokens must be populated for Qwen3.5 spec verify";
    torch::Tensor pre_conv_mixed_qkv = mixed_qkv.transpose(1, 2);
    const torch::Tensor ba_input =
        conv_ba_weight.defined()
            ? hidden_states.values.view(
                  {batch_size * seq_len, hidden_states.values.size(-1)})
            : torch::Tensor();
    mixed_qkv = run_spec_verify_conv(pre_conv_mixed_qkv,
                                     conv_cache,
                                     logical_state_indices,
                                     input_params.num_accepted_tokens,
                                     attn_metadata.q_cu_seq_lens,
                                     conv_weight,
                                     conv_kernel_size_,
                                     verify_cache,
                                     gdn_layer_id,
                                     ba_input,
                                     conv_ba_weight,
                                     ba_flat);
  } else {
    // Decode uses the in-place causal convolution update on the cache layout.
    xllm::kernel::CausalConv1dUpdateParams conv1d_params;
    conv1d_params.x = mixed_qkv.reshape({-1, mixed_qkv.size(-1)});
    torch::Tensor conv_state_for_update = conv_cache;
    const int64_t committed_conv_state_len = conv_kernel_size_ - 1;
    if (conv_cache.defined() &&
        conv_cache.size(2) != committed_conv_state_len) {
      CHECK_GT(committed_conv_state_len, 0);
      CHECK_GE(conv_cache.size(2), committed_conv_state_len)
          << "expanded conv cache is smaller than committed history";
      // MTP reserves trailing speculative history slots. The ordinary
      // single-token update must operate on the committed prefix only; the
      // expanded tail is managed by spec-verify state commit.
      conv_state_for_update =
          conv_cache.narrow(/*dim=*/2,
                            /*start=*/0,
                            /*length=*/committed_conv_state_len);
    }
    conv1d_params.conv_state = conv_state_for_update;
    conv1d_params.weight = conv_weight;
    conv1d_params.conv_state_indices = logical_state_indices;
    conv1d_params.block_idx_last_scheduled_token =
        std::optional<torch::Tensor>();
    conv1d_params.initial_state_idx = std::optional<torch::Tensor>();
    conv1d_params.query_start_loc = attn_metadata.q_cu_seq_lens;
    conv1d_params.max_query_len = attn_metadata.max_query_len;
    std::optional<torch::Tensor> conv1d_output_buf = std::nullopt;
    {
      const auto& x_in = conv1d_params.x;
      const int64_t m = x_in.size(0);
      const int64_t d = x_in.size(1);
      const int64_t capacity = std::max(m, kDefaultMaxGraphBatchSize);
      const bool needs =
          !conv1d_decode_out_buf_.defined() ||
          conv1d_decode_out_buf_.size(0) < m ||
          conv1d_decode_out_buf_.size(1) != d ||
          conv1d_decode_out_buf_.scalar_type() != x_in.scalar_type() ||
          conv1d_decode_out_buf_.device() != x_in.device();
      if (needs) {
        conv1d_decode_out_buf_ = torch::empty({capacity, d}, x_in.options());
      }
      conv1d_output_buf =
          conv1d_decode_out_buf_.narrow(/*dim=*/0, /*start=*/0, /*length=*/m);
    }
    mixed_qkv = xllm::kernel::musa::causal_conv1d_update(conv1d_params,
                                                         conv1d_output_buf);
    if (use_flat_mixed_qkv_decode) {
      // Fused decode kernels consume flat [tokens, dim] inputs.
      CHECK(mixed_qkv.stride(-1) == 1)
          << "GDN decode mixed_qkv last dim must be contiguous";
    } else {
      // Reshape back to 3D [batch_size, seq_len, dim], then transpose for the
      // process_mixed_qkv path which expects [batch_size, dim, seq_len].
      mixed_qkv =
          mixed_qkv.view({batch_size, -1, mixed_qkv.size(-1)}).contiguous();
      mixed_qkv = mixed_qkv.transpose(1, 2);
    }
  }
  const bool fla_ssm_state_layout = use_fla_ssm_state_layout();
  // Compute gated delta net decay and beta terms. The Mate MTP kernel derives
  // both from A_log, a, dt_bias and b itself.
  const bool needs_explicit_gating =
      (use_spec_verify && !use_mate_mtp) ||
      (!use_spec_verify && !is_any_prefill && checkpoint_stride > 1);
  if (needs_explicit_gating) {
    beta = torch::sigmoid(b);
    torch::Tensor A_log_exp = A_log_.exp();
    torch::Tensor a_float = a.to(torch::kFloat32);
    torch::Tensor a_plus_dt = a_float + dt_bias_;
    torch::Tensor softplus_out = torch::nn::functional::softplus(
        a_plus_dt,
        torch::nn::functional::SoftplusFuncOptions().beta(1.0).threshold(20.0));
    g = -A_log_exp * softplus_out;
    g = g.to(a.dtype()).contiguous();
  } else if (is_any_prefill && !use_mate_mtp) {
    if (!g.defined()) {
      xllm::kernel::FusedGdnGatingParams gdn_params;
      gdn_params.A_log = A_log_;
      gdn_params.a = a.contiguous().view({-1, a.size(-1)});
      gdn_params.b = b.contiguous().view({-1, b.size(-1)});
      gdn_params.dt_bias = dt_bias_;
      gdn_params.beta = 1.0f;
      gdn_params.threshold = 20.0f;
      std::tie(g, beta) = xllm::kernel::fused_gdn_gating(gdn_params);
      g = g.squeeze(0).contiguous().view({batch_size, seq_len, a.size(-1)});
      beta =
          beta.squeeze(0).contiguous().view({batch_size, seq_len, b.size(-1)});
    }
  } else if (!use_mate_mtp && !use_flat_mixed_qkv_decode) {
    xllm::kernel::FusedGdnGatingParams gdn_params;
    gdn_params.A_log = A_log_;
    gdn_params.a = a.view({-1, a.size(-1)});
    gdn_params.b = b.view({-1, b.size(-1)});
    gdn_params.dt_bias = dt_bias_;
    gdn_params.beta = 1.0f;
    gdn_params.threshold = 20.0f;
    std::tie(g, beta) = xllm::kernel::fused_gdn_gating(gdn_params);
  }
  torch::Tensor processed_q;
  torch::Tensor processed_k;
  torch::Tensor processed_v;
  if (split_prefill_qkv.q.defined()) {
    processed_q = split_prefill_qkv.q.view({1, seq_len, local_nk, head_k_dim_});
    processed_k = split_prefill_qkv.k.view({1, seq_len, local_nk, head_k_dim_});
    processed_v = split_prefill_qkv.v.view({1, seq_len, local_nv, head_v_dim_});
  } else if (!use_flat_mixed_qkv_decode) {
    std::tie(processed_q, processed_k, processed_v) =
        process_mixed_qkv(mixed_qkv);
  }
  const bool pcp_bucket =
      pcp_context != nullptr && musa_pcp::has_bucket_inputs();
  if (is_any_prefill && !use_spec_verify &&
      (!use_packed_multiseq_prefill || pcp_bucket) && batch_size == 1 &&
      xllm::kernel::musa::has_padded_piecewise_rows()) {
    // A bucketed graph replays sequences shorter than its captured rows.
    // Zeroed rows keep the recurrent state unchanged and their output zero.
    const torch::Tensor padded_rows =
        torch::arange(seq_len, attn_metadata.q_cu_seq_lens.options())
            .ge(attn_metadata.q_cu_seq_lens.narrow(
                /*dim=*/0,
                /*start=*/pcp_bucket ? metadata_num_seqs : 1,
                /*length=*/1));
    const torch::Tensor padded_head_rows = padded_rows.view({1, seq_len, 1, 1});
    const torch::Tensor padded_gate_rows = padded_rows.view({1, seq_len, 1});
    processed_q = processed_q.masked_fill(padded_head_rows, 0);
    processed_k = processed_k.masked_fill(padded_head_rows, 0);
    processed_v = processed_v.masked_fill(padded_head_rows, 0);
    g = g.masked_fill(padded_gate_rows, 0);
    beta = beta.masked_fill(padded_gate_rows, 0);
  }
  torch::Tensor core_attn_out;
  torch::Tensor last_recurrent_state;
  CHECK(pcp_context == nullptr || (use_mate_gdn_prefill && batch_size == 1))
      << "context-parallel prefill requires packed Mate GDN prefill";
  // Apply chunked or recurrent gated-delta attention and update caches.
  if (use_mate_gdn_prefill && batch_size == 1) {
    // Packed [1, total_rows] launches Mate directly without padding/unpadding:
    // single-sequence uses device-resident cu_seqlens for piecewise graphs, and
    // multi-sequence builds host cu_seqlens from q_seq_lens_vec without D2H.
    xllm::kernel::musa::MateGatedDeltaRulePrefillParams mate_params;
    mate_params.q = processed_q;
    mate_params.k = processed_k;
    mate_params.v = processed_v;
    mate_params.g = g;
    mate_params.beta = beta;
    mate_params.scale =
        1.0 / std::sqrt(static_cast<double>(processed_q.size(-1)));
    mate_params.cu_seqlens = attn_metadata.q_cu_seq_lens;
    mate_params.use_fixed_token_capacity = pcp_bucket;
    mate_params.use_qk_l2norm_in_kernel = !qk_normalized_by_conv;
    if (use_packed_multiseq_prefill) {
      std::vector<int32_t> cu_host(static_cast<size_t>(metadata_num_seqs) + 1,
                                   0);
      for (int64_t i = 0; i < metadata_num_seqs; ++i) {
        cu_host[static_cast<size_t>(i) + 1] =
            cu_host[static_cast<size_t>(i)] +
            attn_metadata.q_seq_lens_vec[static_cast<size_t>(i)];
      }
      mate_params.cu_seqlens_host = std::move(cu_host);
    } else {
      mate_params.cu_seqlens_host =
          std::vector<int32_t>{0, static_cast<int32_t>(seq_len)};
    }
    const bool can_direct_ssm_slot =
        !use_packed_multiseq_prefill && batch_size == 1 && !use_spec_verify &&
        checkpoint_bucket_inputs == nullptr && !single_checkpoint_runner &&
        !xllm::runtime::musa::GlobalCaptureInstance::get_instance()
             .is_capturing() &&
        ssm_cache.scalar_type() == torch::kFloat32 &&
        input_params.embedding.linear_state_ids.size() == 1 &&
        input_params.embedding.linear_state_ids[0] >= 0;
    const int64_t direct_write_slot =
        can_direct_ssm_slot
            ? static_cast<int64_t>(input_params.embedding.linear_state_ids[0]) *
                  checkpoint_stride
            : -1;
    int64_t direct_read_slot = -1;
    if (can_direct_ssm_slot) {
      const auto& read_ids =
          input_params.embedding.linear_state_read_ids.empty()
              ? input_params.embedding.linear_state_ids
              : input_params.embedding.linear_state_read_ids;
      if (read_ids.size() == 1 && read_ids[0] >= 0) {
        direct_read_slot =
            static_cast<int64_t>(read_ids[0]) * checkpoint_stride;
      }
    }
    if (use_mate_gdn_chunked_prefill) {
      CHECK(attn_metadata.has_initial_states.defined())
          << "has_initial_states must be populated for Qwen3.5 chunked "
             "prefill";
      if (pcp_context != nullptr &&
          musa_pcp::receives_prefix_state(*pcp_context)) {
        mate_params.initial_state = musa_pcp::take_prefix_rows(*pcp_context);
      } else if (direct_read_slot >= 0 &&
                 direct_read_slot < ssm_cache.size(0)) {
        // Zero-copy view into ssm_cache; masked inside Mate TileLang kernel.
        mate_params.initial_state = ssm_cache.narrow(0, direct_read_slot, 1);
        mate_params.has_initial_state = attn_metadata.has_initial_states;
      } else {
        torch::Tensor initial_state =
            torch::index_select(ssm_cache, 0, linear_state_read_base_indices);
        initial_state.mul_(attn_metadata.has_initial_states.view({-1, 1, 1, 1})
                               .to(initial_state.scalar_type()));
        mate_params.initial_state = initial_state;
      }
    }
    const int64_t num_seqs_in_pack =
        use_packed_multiseq_prefill ? metadata_num_seqs : int64_t{1};
    std::vector<int32_t> global_offsets;
    CheckpointTargets local_seq_targets;
    if (pre_conv_rows.defined() && checkpoint_bucket_inputs == nullptr &&
        !single_checkpoint_runner) {
      global_offsets.resize(static_cast<size_t>(num_seqs_in_pack), 0);
      std::vector<int32_t> valid_query_lengths;
      valid_query_lengths.reserve(static_cast<size_t>(num_seqs_in_pack));
      for (int64_t i = 0; i < num_seqs_in_pack; ++i) {
        const size_t s = static_cast<size_t>(i);
        const int32_t local_len = (*mate_params.cu_seqlens_host)[s + 1] -
                                  (*mate_params.cu_seqlens_host)[s];
        valid_query_lengths.push_back(
            s < attn_metadata.q_seq_lens_vec.size()
                ? std::min(local_len, attn_metadata.q_seq_lens_vec[s])
                : local_len);
        if (pcp_context != nullptr && pcp_context->cp_rank == 1) {
          if (!pcp_context->is_batch) {
            global_offsets[s] = pcp_context->row_offsets[1];
          } else {
            global_offsets[s] =
                pcp_context->rank0_seq_ends[s] -
                (s == 0 ? 0 : pcp_context->rank0_seq_ends[s - 1]);
          }
        }
      }
      local_seq_targets = collect_gdn_checkpoint_targets(
          global_offsets,
          valid_query_lengths,
          input_params.embedding.linear_state_ids,
          conv_state_len);
      if (pcp_context != nullptr && !pcp_context->is_batch &&
          pcp_context->row_offsets.size() == 3 &&
          xllm::kernel::musa::has_active_gdn_singlepass_checkpoints() &&
          input_params.embedding.linear_state_ids.size() == 1) {
        const int32_t r0_len = pcp_context->row_offsets[1];
        const int32_t total_len = pcp_context->row_offsets[2];
        const int32_t r1_len = total_len - r0_len;
        const int32_t live_slot = input_params.embedding.linear_state_ids[0];
        for (const auto& target :
             xllm::kernel::musa::get_active_gdn_singlepass_checkpoints_for_slot(
                 live_slot)) {
          const bool r0_writes = target.offset_tokens >= conv_state_len &&
                                 target.offset_tokens <= r0_len;
          const int64_t r1_cut =
              static_cast<int64_t>(target.offset_tokens) - r0_len;
          const bool r1_writes = r1_cut >= conv_state_len && r1_cut <= r1_len;
          xllm::kernel::musa::record_active_gdn_singlepass_cp2_ownership(
              target.ckpt_logical_id, r0_writes, r1_writes);
        }
      }
    }

    torch::Tensor final_state;
    if (checkpoint_bucket_inputs != nullptr || single_checkpoint_runner) {
      CHECK(pcp_context != nullptr || single_checkpoint_runner);
      CHECK(single_checkpoint_runner || use_packed_multiseq_prefill);
      const int32_t cp_rank = pcp_context != nullptr ? pcp_context->cp_rank : 0;
      const int32_t single_rows =
          single_checkpoint_runner ? static_cast<int32_t>(seq_len) : 0;
      const int32_t single_offset =
          (single_checkpoint_runner && cp_rank == 1 && pcp_context != nullptr)
              ? pcp_context->row_offsets[1]
              : 0;
      const int32_t single_total_bucket_rows =
          single_checkpoint_runner
              ? (pcp_context != nullptr ? pcp_context->row_offsets.back()
                                        : single_rows)
              : 0;
      core_attn_out = torch::empty_like(processed_v);
      final_state = torch::empty({metadata_num_seqs,
                                  processed_v.size(2),
                                  processed_v.size(3),
                                  processed_q.size(3)},
                                 ssm_cache.options());
      using xllm::kernel::musa::piecewise_runner_tensor;
      mate_params.q = piecewise_runner_tensor(processed_q);
      mate_params.k = piecewise_runner_tensor(processed_k);
      mate_params.v = piecewise_runner_tensor(processed_v);
      mate_params.g = piecewise_runner_tensor(g);
      mate_params.beta = piecewise_runner_tensor(beta);
      if (mate_params.initial_state.has_value()) {
        mate_params.initial_state =
            piecewise_runner_tensor(*mate_params.initial_state);
      }
      const torch::Tensor output = piecewise_runner_tensor(core_attn_out);
      const torch::Tensor state = piecewise_runner_tensor(final_state);
      const torch::Tensor conv = piecewise_runner_tensor(pre_conv_rows);
      const torch::Tensor cu =
          piecewise_runner_tensor(attn_metadata.q_cu_seq_lens);
      if (pcp_context != nullptr) {
        musa_pcp::join_pending_sends(*pcp_context);
      }
      xllm::kernel::musa::prefill_with_optional_piecewise_capture(
          [checkpoint_bucket_inputs,
           cp_rank,
           single_rows,
           single_offset,
           single_total_bucket_rows,
           conv_state_len,
           conv,
           cu,
           output,
           state,
           ssm_cache,
           mate_params](
              const xllm::kernel::musa::AttentionReplayParams& replay_params) {
            std::vector<int32_t> lengths;
            std::vector<int32_t> offsets;
            const std::vector<int32_t>* live_slots = nullptr;
            if (checkpoint_bucket_inputs != nullptr) {
              const auto& bucket = *checkpoint_bucket_inputs;
              lengths = cp_rank == 0 ? bucket.front_lens : bucket.back_lens;
              offsets = cp_rank == 0 ? std::vector<int32_t>(lengths.size(), 0)
                                     : bucket.front_lens;
              live_slots = &bucket.linear_state_ids;
            } else {
              const int32_t actual_global_rows =
                  (replay_params.attn_metadata != nullptr &&
                   replay_params.actual_num_tokens > 0)
                      ? static_cast<int32_t>(replay_params.actual_num_tokens)
                      : single_total_bucket_rows;
              const int32_t local_valid_rows =
                  cp_rank == 0
                      ? std::min<int32_t>(single_rows, actual_global_rows)
                      : std::clamp<int32_t>(
                            actual_global_rows - single_offset, 0, single_rows);
              CHECK_GT(local_valid_rows, 0);
              lengths = {local_valid_rows};
              offsets = {single_offset};
              live_slots = musa_pcp::single_checkpoint_slots();
              CHECK(live_slots != nullptr);
            }
            std::vector<int32_t> cu_host;
            cu_host.reserve(lengths.size() + 1);
            cu_host.push_back(0);
            for (int32_t rows : lengths) {
              cu_host.push_back(cu_host.back() + rows);
            }
            const int32_t live_rows = cu_host.back();
            xllm::kernel::musa::MateGatedDeltaRulePrefillParams live =
                mate_params;
            live.q = live.q.narrow(1, 0, live_rows);
            live.k = live.k.narrow(1, 0, live_rows);
            live.v = live.v.narrow(1, 0, live_rows);
            live.g = live.g.narrow(1, 0, live_rows);
            live.beta = live.beta.narrow(1, 0, live_rows);
            live.cu_seqlens = cu;
            live.cu_seqlens_host = std::move(cu_host);
            live.use_fixed_token_capacity = false;
            const CheckpointTargets targets = collect_gdn_checkpoint_targets(
                offsets, lengths, *live_slots, conv_state_len);
            torch::Tensor last_state;
            const torch::Tensor live_output = output.narrow(1, 0, live_rows);
            if (targets.empty()) {
              torch::Tensor values;
              std::tie(values, last_state) =
                  xllm::kernel::musa::mate_gated_delta_rule_prefill(live);
              last_state = last_state.to(ssm_cache.dtype());
              live_output.copy_(values);
            } else {
              std::tie(std::ignore, last_state) =
                  run_segmented_gdn_prefill(live,
                                            targets,
                                            offsets,
                                            conv,
                                            ssm_cache,
                                            conv_state_len,
                                            live_output);
            }
            if (output.size(1) > live_rows) {
              output.narrow(1, live_rows, output.size(1) - live_rows).zero_();
            }
            state.copy_(last_state);
            return std::make_tuple(output, std::optional<torch::Tensor>());
          },
          core_attn_out);
    } else if (local_seq_targets.empty()) {
      torch::Tensor mate_final_state;
      const bool capture_packed_gdn =
          pcp_context != nullptr && pcp_context->is_batch &&
          util::get_bool_env("XLLM_MUSA_PCP_GDN_GRAPH", false);
      if (use_packed_multiseq_prefill &&
          xllm::kernel::musa::has_padded_piecewise_rows() &&
          !capture_packed_gdn) {
        core_attn_out = torch::empty_like(processed_v);
        mate_final_state =
            torch::empty({metadata_num_seqs,
                          processed_v.size(2),
                          processed_v.size(3),
                          processed_q.size(3)},
                         ssm_cache.options().dtype(torch::kFloat32));
        using xllm::kernel::musa::piecewise_runner_tensor;
        mate_params.q = piecewise_runner_tensor(processed_q);
        mate_params.k = piecewise_runner_tensor(processed_k);
        mate_params.v = piecewise_runner_tensor(processed_v);
        mate_params.g = piecewise_runner_tensor(g);
        mate_params.beta = piecewise_runner_tensor(beta);
        mate_params.cu_seqlens =
            piecewise_runner_tensor(attn_metadata.q_cu_seq_lens);
        if (mate_params.initial_state.has_value()) {
          mate_params.initial_state =
              piecewise_runner_tensor(*mate_params.initial_state);
        }
        const torch::Tensor output_saved =
            piecewise_runner_tensor(core_attn_out);
        const torch::Tensor state_saved =
            piecewise_runner_tensor(mate_final_state);
        if (pcp_context != nullptr) {
          musa_pcp::join_pending_sends(*pcp_context);
        }
        xllm::kernel::musa::prefill_with_optional_piecewise_capture(
            [mate_params, output_saved, state_saved](
                const xllm::kernel::musa::AttentionReplayParams&) {
              auto local_mate_params = mate_params;
              const auto [out, state] =
                  xllm::kernel::musa::mate_gated_delta_rule_prefill(
                      local_mate_params);
              output_saved.copy_(out);
              state_saved.copy_(state);
              return std::make_tuple(output_saved,
                                     std::optional<torch::Tensor>());
            },
            core_attn_out);
      } else {
        if (direct_write_slot >= 0 && direct_write_slot < ssm_cache.size(0)) {
          mate_params.final_state = ssm_cache.narrow(0, direct_write_slot, 1);
        }
        std::tie(core_attn_out, mate_final_state) =
            xllm::kernel::musa::mate_gated_delta_rule_prefill(mate_params);
      }
      final_state = mate_final_state.scalar_type() == ssm_cache.scalar_type()
                        ? mate_final_state
                        : mate_final_state.to(ssm_cache.dtype());
    } else {
      if (direct_write_slot >= 0 && direct_write_slot < ssm_cache.size(0)) {
        mate_params.final_state = ssm_cache.narrow(0, direct_write_slot, 1);
      }
      std::tie(core_attn_out, final_state) =
          run_segmented_gdn_prefill(mate_params,
                                    local_seq_targets,
                                    global_offsets,
                                    pre_conv_rows,
                                    ssm_cache,
                                    conv_state_len);
    }
    const bool wrote_final_state_directly =
        direct_write_slot >= 0 && direct_write_slot < ssm_cache.size(0) &&
        mate_params.final_state.has_value() &&
        mate_params.final_state->defined() &&
        final_state.data_ptr() == mate_params.final_state->data_ptr();
    if (!wrote_final_state_directly) {
      ssm_cache.index_put_({linear_state_base_indices}, final_state);
    }
    if (pcp_context != nullptr) {
      musa_pcp::send_prefix_rows(final_state, *pcp_context);
      const bool can_use_direct_slot =
          !pcp_context->is_batch && !use_spec_verify &&
          checkpoint_bucket_inputs == nullptr && !single_checkpoint_runner &&
          !xllm::runtime::musa::GlobalCaptureInstance::get_instance()
               .is_capturing() &&
          input_params.embedding.linear_state_ids.size() == 1 &&
          input_params.embedding.linear_state_ids[0] >= 0;
      const int64_t conv_single_slot =
          can_use_direct_slot
              ? static_cast<int64_t>(input_params.embedding.linear_state_ids[0])
              : -1;
      const int64_t ssm_single_slot =
          can_use_direct_slot ? conv_single_slot * checkpoint_stride : -1;
      musa_pcp::defer_final_state(
          conv_cache, logical_state_indices, *pcp_context, conv_single_slot);
      musa_pcp::defer_final_state(
          ssm_cache, linear_state_base_indices, *pcp_context, ssm_single_slot);
    }
  } else if (use_mate_gdn_prefill) {
    // Multi-sequence prefill packs rows from host lengths, so the recurrence
    // runs between captured segments.
    core_attn_out = torch::empty_like(processed_v);
    torch::Tensor q_saved =
        xllm::kernel::musa::piecewise_runner_tensor(processed_q);
    torch::Tensor k_saved =
        xllm::kernel::musa::piecewise_runner_tensor(processed_k);
    torch::Tensor v_saved =
        xllm::kernel::musa::piecewise_runner_tensor(processed_v);
    torch::Tensor g_saved = xllm::kernel::musa::piecewise_runner_tensor(g);
    torch::Tensor beta_saved =
        xllm::kernel::musa::piecewise_runner_tensor(beta);
    torch::Tensor state_indices_saved =
        xllm::kernel::musa::piecewise_runner_tensor(linear_state_base_indices);
    torch::Tensor output_saved =
        xllm::kernel::musa::piecewise_runner_tensor(core_attn_out);
    const double scale =
        1.0 / std::sqrt(static_cast<double>(processed_q.size(-1)));
    xllm::kernel::musa::prefill_with_optional_piecewise_capture(
        [q_saved,
         k_saved,
         v_saved,
         g_saved,
         beta_saved,
         state_indices_saved,
         output_saved,
         ssm_cache,
         scale](const xllm::kernel::musa::
                    AttentionReplayParams& /*unused*/) mutable {
          xllm::kernel::musa::MateGatedDeltaRulePrefillParams mate_params;
          mate_params.q = q_saved;
          mate_params.k = k_saved;
          mate_params.v = v_saved;
          mate_params.g = g_saved;
          mate_params.beta = beta_saved;
          mate_params.scale = scale;
          auto [output, final_state] =
              xllm::kernel::musa::mate_gated_delta_rule_prefill(mate_params);
          output_saved.copy_(output);
          ssm_cache.index_put_({state_indices_saved},
                               final_state.to(ssm_cache.dtype()));
          return std::make_tuple(output_saved, std::optional<torch::Tensor>());
        },
        core_attn_out);
  } else if (!use_spec_verify && attn_metadata.is_prefill &&
             !attn_metadata.is_chunked_prefill) {
    xllm::kernel::ChunkGatedDeltaRuleParams chunk_gated_delta_params;
    chunk_gated_delta_params.q = processed_q;
    chunk_gated_delta_params.k = processed_k;
    chunk_gated_delta_params.v = processed_v;
    CHECK_GE(attn_metadata.q_seq_lens_vec.size(),
             static_cast<size_t>(processed_q.size(0)))
        << "q_seq_lens_vec must be populated for GDN prefill.";
    for (int64_t batch_idx = 0; batch_idx < processed_q.size(0); ++batch_idx) {
      const int64_t valid_len = attn_metadata.q_seq_lens_vec[batch_idx];
      CHECK_GE(valid_len, 0);
      CHECK_LE(valid_len, processed_q.size(1));
      if (valid_len < processed_q.size(1)) {
        processed_q[batch_idx]
            .narrow(/*dim=*/0,
                    /*start=*/valid_len,
                    /*length=*/processed_q.size(1) - valid_len)
            .zero_();
        processed_k[batch_idx]
            .narrow(/*dim=*/0,
                    /*start=*/valid_len,
                    /*length=*/processed_k.size(1) - valid_len)
            .zero_();
        processed_v[batch_idx]
            .narrow(/*dim=*/0,
                    /*start=*/valid_len,
                    /*length=*/processed_v.size(1) - valid_len)
            .zero_();
        g[batch_idx]
            .narrow(/*dim=*/0,
                    /*start=*/valid_len,
                    /*length=*/processed_q.size(1) - valid_len)
            .zero_();
        beta[batch_idx]
            .narrow(/*dim=*/0,
                    /*start=*/valid_len,
                    /*length=*/processed_q.size(1) - valid_len)
            .zero_();
      }
    }
    chunk_gated_delta_params.g = g;
    chunk_gated_delta_params.beta = beta;
    torch::Tensor initial_state_tensor =
        torch::index_select(ssm_cache, 0, linear_state_base_indices);
    initial_state_tensor.fill_(0.0);
    chunk_gated_delta_params.initial_state = initial_state_tensor;
    chunk_gated_delta_params.output_final_state = true;
    chunk_gated_delta_params.cu_seqlens = attn_metadata.q_cu_seq_lens;
    chunk_gated_delta_params.head_first = false;
    chunk_gated_delta_params.use_qk_l2norm_in_kernel = true;
    std::tie(core_attn_out, last_recurrent_state) =
        xllm::kernel::chunk_gated_delta_rule(chunk_gated_delta_params);
    ssm_cache.index_put_(
        {linear_state_base_indices},
        last_recurrent_state.transpose(-1, -2).to(ssm_cache.dtype()));
  } else if (use_spec_verify) {
    torch::Tensor state_indices =
        get_mtp_state_indices(verify_cache,
                              logical_state_indices,
                              input_params.num_accepted_tokens,
                              device,
                              checkpoint_stride,
                              batch_size,
                              seq_len);
    torch::Tensor checkpoint_indices =
        get_mtp_checkpoint_state_indices(verify_cache,
                                         logical_state_indices,
                                         device,
                                         checkpoint_stride,
                                         batch_size,
                                         seq_len);
    double scale = 1.0 / std::sqrt(static_cast<float>(processed_q.size(-1)));
    if (use_mate_mtp) {
      LOG_FIRST_N(INFO, 1) << "[GDN_MTP] using mate checkpoint kernel nk="
                           << (num_k_heads_ / tp_size_)
                           << " nv=" << (num_v_heads_ / tp_size_)
                           << " seq_len=" << seq_len
                           << " dtype=" << processed_q.scalar_type();
      auto output = torch::empty_like(processed_v);
      xllm::kernel::musa::MateGatedDeltaRuleMtpParams mate_params;
      mate_params.q = processed_q;
      mate_params.k = processed_k;
      mate_params.v = processed_v;
      mate_params.A_log = A_log_;
      mate_params.a = a;
      mate_params.dt_bias = dt_bias_;
      mate_params.b = b;
      mate_params.state = ssm_cache;
      mate_params.state_indices = state_indices;
      mate_params.checkpoint_state_indices = checkpoint_indices;
      mate_params.num_k_heads = num_k_heads_ / tp_size_;
      mate_params.num_v_heads = num_v_heads_ / tp_size_;
      mate_params.head_k_dim = head_k_dim_;
      mate_params.head_v_dim = head_v_dim_;
      mate_params.scale = scale;
      mate_params.output = output;
      core_attn_out =
          xllm::kernel::musa::mate_gated_delta_rule_mtp(mate_params);

      // Each verified step already has its own SSM checkpoint row, and the
      // next verify starts from the accepted row, so there is nothing to
      // commit after rejection.
      verify_cache->layer_states[gdn_layer_id].ssm_intermediate =
          torch::Tensor();
      verify_cache->layer_states[gdn_layer_id].ssm_state_transposed = false;
    } else {
      LOG_FIRST_N(WARNING, 3)
          << "[GDN_MTP] FALLBACK run_spec_verify_gated_delta_rule nk="
          << (num_k_heads_ / tp_size_) << " nv=" << (num_v_heads_ / tp_size_)
          << " seq_len=" << seq_len << " mate_env=" << use_mate_gdn_mtp_kernel()
          << " num_acc_def=" << input_params.num_accepted_tokens.defined()
          << " ckpt_avail="
          << xllm::kernel::musa::mate_gdn_mtp_checkpoint_module_available(
                 num_k_heads_ / tp_size_,
                 num_v_heads_ / tp_size_,
                 processed_q.scalar_type(),
                 seq_len);
      core_attn_out = run_spec_verify_gated_delta_rule(
          processed_q,
          processed_k,
          processed_v,
          g,
          beta,
          ssm_cache,
          checkpoint_indices,
          input_params.num_accepted_tokens_host,
          attn_metadata.q_cu_seq_lens,
          attn_metadata.q_seq_lens_vec,
          fla_ssm_state_layout,
          scale,
          verify_cache,
          gdn_layer_id);
    }
  } else if (is_any_prefill) {
    CHECK_GE(attn_metadata.q_seq_lens_vec.size(),
             static_cast<size_t>(batch_size))
        << "q_seq_lens_vec must be populated for Qwen3.5 prefill.";
    torch::Tensor initial_state_tensor =
        torch::index_select(ssm_cache, 0, linear_state_read_base_indices);
    CHECK_EQ(input_params.linear_state_validity_mask.size(),
             input_params.embedding.linear_state_ids.size())
        << "linear state validity mask must be sequence-scoped.";
    for (size_t i = 0; i < input_params.linear_state_validity_mask.size();
         ++i) {
      if (input_params.linear_state_validity_mask[i] == 0) {
        initial_state_tensor.select(0, static_cast<int64_t>(i)).fill_(0.0);
      }
    }
    // The MUSA decode cache is stored as [V, K]; the chunk kernel consumes
    // and returns [K, V] states.
    initial_state_tensor = initial_state_tensor.transpose(-1, -2).contiguous();

    core_attn_out = torch::zeros_like(processed_v);
    std::vector<torch::Tensor> final_states;
    final_states.reserve(static_cast<size_t>(batch_size));
    for (int64_t batch_idx = 0; batch_idx < batch_size; ++batch_idx) {
      const int64_t valid_len = attn_metadata.q_seq_lens_vec[batch_idx];
      CHECK_GE(valid_len, 0);
      CHECK_LE(valid_len, processed_q.size(1));
      if (valid_len == 0) {
        final_states.emplace_back(initial_state_tensor[batch_idx]);
        continue;
      }

      xllm::kernel::ChunkGatedDeltaRuleParams chunk_gated_delta_params;
      chunk_gated_delta_params.q =
          processed_q[batch_idx]
              .narrow(/*dim=*/0, /*start=*/0, valid_len)
              .unsqueeze(0);
      chunk_gated_delta_params.k =
          processed_k[batch_idx]
              .narrow(/*dim=*/0, /*start=*/0, valid_len)
              .unsqueeze(0);
      chunk_gated_delta_params.v =
          processed_v[batch_idx]
              .narrow(/*dim=*/0, /*start=*/0, valid_len)
              .unsqueeze(0);
      chunk_gated_delta_params.g =
          g[batch_idx].narrow(/*dim=*/0, /*start=*/0, valid_len).unsqueeze(0);
      chunk_gated_delta_params.beta =
          beta[batch_idx]
              .narrow(/*dim=*/0, /*start=*/0, valid_len)
              .unsqueeze(0);
      chunk_gated_delta_params.initial_state =
          initial_state_tensor[batch_idx].unsqueeze(0);
      chunk_gated_delta_params.output_final_state = true;
      chunk_gated_delta_params.head_first = false;
      chunk_gated_delta_params.use_qk_l2norm_in_kernel = true;

      torch::Tensor sequence_output;
      torch::Tensor final_state;
      std::tie(sequence_output, final_state) =
          xllm::kernel::chunk_gated_delta_rule(chunk_gated_delta_params);
      core_attn_out[batch_idx]
          .narrow(/*dim=*/0, /*start=*/0, valid_len)
          .copy_(sequence_output[0]);
      final_states.emplace_back(final_state[0]);
    }

    last_recurrent_state = torch::stack(final_states, /*dim=*/0);
    torch::Tensor state_to_store =
        last_recurrent_state.transpose(-1, -2).contiguous();
    ssm_cache.index_put_({linear_state_base_indices},
                         state_to_store.to(ssm_cache.dtype()));
  } else if (checkpoint_stride > 1) {
    auto ssm_state =
        torch::index_select(ssm_cache, 0, linear_state_base_indices);
    if (!fla_ssm_state_layout) {
      ssm_state = ssm_state.transpose(-1, -2);
    }
    ssm_state = ssm_state.contiguous();
    std::tie(core_attn_out, last_recurrent_state) =
        torch_recurrent_gated_delta_rule(
            processed_q, processed_k, processed_v, g, beta, ssm_state);
    torch::Tensor state_to_store = fla_ssm_state_layout
                                       ? last_recurrent_state
                                       : last_recurrent_state.transpose(-1, -2);
    ssm_cache.index_put_({linear_state_base_indices},
                         state_to_store.to(ssm_cache.dtype()));
  } else if (use_fused_gdn_decode) {
    // Fuse QKV split, gating, normalization, and the recurrent update.
    xllm::kernel::musa::MateGatedDeltaRuleDecodeParams fused_params;
    fused_params.mixed_qkv = mixed_qkv;
    fused_params.state = ssm_cache;
    fused_params.A_log = A_log_;
    fused_params.a = a.dim() == 3 ? a.select(1, 0) : a.squeeze(1);
    fused_params.dt_bias = dt_bias_;
    fused_params.b = b.dim() == 3 ? b.select(1, 0) : b.squeeze(1);
    fused_params.state_indices = logical_state_indices;
    fused_params.num_k_heads = num_k_heads_ / tp_size_;
    fused_params.num_v_heads = num_v_heads_ / tp_size_;
    fused_params.head_k_dim = head_k_dim_;
    fused_params.head_v_dim = head_v_dim_;
    fused_params.scale = 1.0 / std::sqrt(static_cast<double>(head_k_dim_));
    fused_params.use_qk_l2norm = true;
    {
      const int64_t b = fused_params.mixed_qkv.size(0);
      const int64_t hv = num_v_heads_ / tp_size_;
      const int64_t v = head_v_dim_;
      const int64_t capacity = std::max(b, kDefaultMaxGraphBatchSize);
      const auto opts = mixed_qkv.options();
      const bool needs = !fused_gdn_decode_out_buf_.defined() ||
                         fused_gdn_decode_out_buf_.size(0) < b ||
                         fused_gdn_decode_out_buf_.size(1) != hv ||
                         fused_gdn_decode_out_buf_.size(2) != v ||
                         fused_gdn_decode_out_buf_.scalar_type() !=
                             opts.dtype().toScalarType() ||
                         fused_gdn_decode_out_buf_.device() != opts.device();
      if (needs) {
        fused_gdn_decode_out_buf_ = torch::empty({capacity, hv, v}, opts);
      }
      fused_params.decode_output = fused_gdn_decode_out_buf_.narrow(
          /*dim=*/0, /*start=*/0, /*length=*/b);
    }
    core_attn_out =
        xllm::kernel::musa::fused_gated_delta_rule_decode(fused_params)
            .unsqueeze(0);
  } else if (use_mate_gdn_decode) {
    xllm::kernel::musa::MateGatedDeltaRuleDecodeParams mate_params;
    mate_params.mixed_qkv = mixed_qkv;
    mate_params.state = ssm_cache;
    mate_params.A_log = A_log_;
    mate_params.a = a.dim() == 3 ? a.select(1, 0) : a.squeeze(1);
    mate_params.dt_bias = dt_bias_;
    mate_params.b = b.dim() == 3 ? b.select(1, 0) : b.squeeze(1);
    mate_params.state_indices = logical_state_indices;
    mate_params.num_k_heads = num_k_heads_ / tp_size_;
    mate_params.num_v_heads = num_v_heads_ / tp_size_;
    mate_params.head_k_dim = head_k_dim_;
    mate_params.head_v_dim = head_v_dim_;
    mate_params.scale = 1.0 / std::sqrt(static_cast<double>(head_k_dim_));
    mate_params.use_qk_l2norm = true;
    core_attn_out =
        xllm::kernel::musa::mate_gated_delta_rule_decode(mate_params)
            .unsqueeze(0);
  } else {
    double scale = 1.0 / std::sqrt(static_cast<float>(processed_q.size(-1)));
    if (fla_ssm_state_layout) {
      xllm::kernel::FusedSigmoidGatingDeltaRuleUpdateParams params;
      params.A_log = A_log_.contiguous();
      params.a = a.contiguous();
      params.dt_bias = dt_bias_.contiguous();
      params.q = processed_q.contiguous();
      params.k = processed_k.contiguous();
      params.v = processed_v.contiguous();
      params.b = b.contiguous();
      params.initial_state_source = ssm_cache;
      params.initial_state_indices = linear_state_base_indices.contiguous();
      params.cu_seqlens = attn_metadata.q_cu_seq_lens.contiguous();
      params.scale = static_cast<float>(scale);
      params.use_qk_l2norm_in_kernel = true;
      params.softplus_beta = 1.0f;
      params.softplus_threshold = 20.0f;
      core_attn_out =
          xllm::kernel::fused_sigmoid_gating_delta_rule_update(params);
    } else {
      core_attn_out = xllm::kernel::recurrent_gated_delta_rule(
                          processed_q.reshape(
                              {-1, processed_q.size(-2), processed_q.size(-1)}),
                          processed_k.reshape(
                              {-1, processed_k.size(-2), processed_k.size(-1)}),
                          processed_v.reshape(
                              {-1, processed_v.size(-2), processed_v.size(-1)}),
                          ssm_cache,
                          beta.squeeze(0).contiguous(),
                          scale,
                          std::nullopt,
                          logical_state_indices,
                          std::nullopt,
                          g.squeeze(0).contiguous(),
                          std::nullopt)
                          .unsqueeze(0)
                          .contiguous();
    }
  }
  auto core_attn_out_reshaped =
      core_attn_out.view({-1, core_attn_out.size(-1)});
  if (can_fuse_output_norm_quant(
          attn_metadata, core_attn_out_reshaped, original_num_tokens)) {
    auto [quantized, scales] = norm_->forward_quant_fp8(
        core_attn_out_reshaped, z.view({-1, z.size(-2), z.size(-1)}));
    return o_proj_->forward_block_fp8_quantized(
        quantized.view({original_num_tokens, -1}),
        scales.view({original_num_tokens, -1}));
  }
  auto z_reshaped = z.reshape({-1, z.size(-1)});
  auto norm_out = norm_->forward(core_attn_out_reshaped, z_reshaped);
  auto z_shape_og = z.sizes().vec();
  norm_out = norm_out.view(z_shape_og);
  norm_out = norm_out.view({-1, norm_out.size(2), norm_out.size(3)});

  // Project the normalized attention output back to hidden size.
  auto rearranged_norm =
      norm_out.reshape({norm_out.size(0), norm_out.size(1) * norm_out.size(2)});
  if (!use_packed_multiseq_prefill) {
    rearranged_norm = reshape_qkvz_unpad(attn_metadata, rearranged_norm);
  }
  // For chunked prefill or spec verify, reshape_qkvz_with_pad may pad each
  // batch to max_len, causing output tokens > original_num_tokens. We need to
  // slice back to original_num_tokens to match residual shape for add_rms_norm.
  if (rearranged_norm.size(0) > original_num_tokens) {
    // Slice excess padding tokens
    rearranged_norm =
        rearranged_norm.slice(0, 0, original_num_tokens).contiguous();
  }
  return o_proj_->forward(rearranged_norm);
}

bool Qwen3GatedDeltaNetBaseImpl::can_fuse_output_norm_quant(
    const AttentionMetadata& attn_metadata,
    const torch::Tensor& head_rows,
    int64_t num_tokens) const {
  if (!o_proj_->supports_block_fp8_quantized_input() ||
      !norm_->supports_quant_fp8(head_rows) ||
      head_rows.size(0) != num_tokens * (num_v_heads_ / tp_size_)) {
    return false;
  }
  if (!attn_metadata.is_prefill && !attn_metadata.is_chunked_prefill) {
    return true;
  }
  // Fused norm+quant is valid whenever head_rows contains no padding rows:
  // either every sequence equals max_query_len or multi-sequence prefill kept
  // the packed [1, num_tokens] layout.
  return !attn_metadata.q_seq_lens_vec.empty();
}

torch::Tensor Qwen3GatedDeltaNetBaseImpl::reshape_qkvz_unpad(
    const AttentionMetadata& attn_metadata,
    const torch::Tensor& padded_qkvz) const {
  const bool has_padded_queries =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
  if (!has_padded_queries) {
    return padded_qkvz;
  }
  std::vector<torch::Tensor> valid_batches;
  const bool has_host_lens = !attn_metadata.q_seq_lens_vec.empty();
  int64_t bs = has_host_lens
                   ? static_cast<int64_t>(attn_metadata.q_seq_lens_vec.size())
                   : attn_metadata.q_seq_lens.size(0);
  valid_batches.reserve(bs);
  int64_t max_len = attn_metadata.max_query_len;
  const bool uniform_max_len =
      bs == 1 ||
      (has_host_lens &&
       static_cast<int64_t>(attn_metadata.q_seq_lens_vec.size()) >= bs &&
       std::all_of(attn_metadata.q_seq_lens_vec.begin(),
                   attn_metadata.q_seq_lens_vec.begin() + bs,
                   [max_len](int32_t len) { return len == max_len; }));
  // Only flat token rows can bypass unpadding. A one-token CP shard also
  // satisfies size(0) == bs * max_len as [1, 1, dim], but convolution and the
  // output projection still require the rank-2 [tokens, dim] layout.
  if (uniform_max_len && padded_qkvz.dim() == 2 &&
      padded_qkvz.is_contiguous() && padded_qkvz.size(0) == bs * max_len) {
    return padded_qkvz;
  }
  const auto& ori_seq_lens = attn_metadata.q_seq_lens;
  auto reshaped_qkvz = padded_qkvz.view({bs, max_len, -1});
  // Fallback when host lengths are absent: stage the device q_seq_lens to the
  // host once. Calling .item() per batch on a device tensor issues a separate
  // synchronous device->host copy each iteration, stalling schedule/execute
  // overlap; a single bulk copy avoids the per-iteration syncs.
  const torch::Tensor host_seq_lens =
      has_host_lens ? torch::Tensor() : ori_seq_lens.to(torch::kCPU);
  for (int64_t b = 0; b < bs; ++b) {
    int64_t ori_len = has_host_lens ? attn_metadata.q_seq_lens_vec[b]
                                    : host_seq_lens[b].item<int64_t>();
    torch::Tensor valid_batch =
        reshaped_qkvz[b].slice(/*dim=*/0, /*start=*/0, ori_len);
    valid_batches.emplace_back(valid_batch);
  }
  if (valid_batches.size() == 1) {
    return valid_batches[0];
  }
  return torch::cat(valid_batches, 0).contiguous();
}

torch::Tensor Qwen3GatedDeltaNetBaseImpl::get_linear_state_indices(
    const ModelInputParams& input_params,
    const torch::Device& device) const {
  CHECK(!input_params.embedding.linear_state_ids.empty())
      << "linear_state_ids must be populated for gated delta net";
  if (input_params.embedding.linear_state_indices.defined()) {
    auto indices = input_params.embedding.linear_state_indices;
    if (indices.device() != device || indices.scalar_type() != torch::kInt) {
      indices =
          indices.to(torch::TensorOptions().dtype(torch::kInt).device(device),
                     /*non_blocking=*/true,
                     /*copy=*/true);
    }
    return indices.contiguous();
  }
  return torch::tensor(
      input_params.embedding.linear_state_ids,
      torch::TensorOptions().dtype(torch::kInt).device(device));
}

torch::Tensor Qwen3GatedDeltaNetBaseImpl::get_linear_state_read_indices(
    const ModelInputParams& input_params,
    const torch::Device& device) const {
  if (input_params.embedding.linear_state_read_indices.defined()) {
    torch::Tensor indices = input_params.embedding.linear_state_read_indices;
    if (indices.device() != device || indices.scalar_type() != torch::kInt) {
      indices =
          indices.to(torch::TensorOptions().dtype(torch::kInt).device(device),
                     /*non_blocking=*/true,
                     /*copy=*/true);
    }
    return indices.contiguous();
  }
  if (!input_params.embedding.linear_state_read_ids.empty()) {
    CHECK_EQ(input_params.embedding.linear_state_read_ids.size(),
             input_params.embedding.linear_state_ids.size())
        << "linear_state_read_ids must match linear_state_ids size";
    return torch::tensor(
        input_params.embedding.linear_state_read_ids,
        torch::TensorOptions().dtype(torch::kInt).device(device));
  }
  return get_linear_state_indices(input_params, device);
}

torch::Tensor Qwen3GatedDeltaNetBaseImpl::reshape_qkvz_with_pad(
    const AttentionMetadata& attn_metadata,
    const torch::Tensor& qkvz) const {
  const bool has_host_lens = !attn_metadata.q_seq_lens_vec.empty();
  int64_t bs = has_host_lens
                   ? static_cast<int64_t>(attn_metadata.q_seq_lens_vec.size())
                   : attn_metadata.q_seq_lens.size(0);
  int64_t max_len = attn_metadata.max_query_len;
  const auto& start_loc = attn_metadata.q_seq_lens;
  const bool need_padding =
      attn_metadata.is_prefill || attn_metadata.is_chunked_prefill;
  if (!need_padding) {
    return qkvz.view({bs, -1, qkvz.size(-1)});
  }
  // When all sequences have uniform max_len (e.g. bs == 1, or MTP speculative
  // verification where every sequence has K+1 tokens and qkvz.size(0) ==
  // bs * max_len), preserve storage as a zero-copy view instead of slicing,
  // stacking, and launching KernelConcatNy in every GDN layer.
  const bool uniform_max_len =
      bs == 1 ||
      (has_host_lens &&
       static_cast<int64_t>(attn_metadata.q_seq_lens_vec.size()) >= bs &&
       std::all_of(attn_metadata.q_seq_lens_vec.begin(),
                   attn_metadata.q_seq_lens_vec.begin() + bs,
                   [max_len](int32_t len) { return len == max_len; }));
  if (uniform_max_len && qkvz.is_contiguous() && qkvz.size(0) == bs * max_len) {
    return qkvz.view({bs, max_len, qkvz.size(-1)});
  }
  std::vector<torch::Tensor> batches;
  batches.reserve(bs);
  int64_t idx = 0;
  // See reshape_qkvz_unpad: stage device lengths to host once when host
  // lengths are absent to avoid a per-batch .item() device->host sync.
  const torch::Tensor host_seq_lens =
      has_host_lens ? torch::Tensor() : start_loc.to(torch::kCPU);
  for (int64_t b = 0; b < bs; ++b) {
    int64_t cur_len = has_host_lens ? attn_metadata.q_seq_lens_vec[b]
                                    : host_seq_lens[b].item<int64_t>();
    torch::Tensor batch =
        qkvz.slice(/*dim=*/0, idx, idx + cur_len).contiguous();
    idx = idx + cur_len;
    if (batch.size(0) != max_len) {
      batch = batch.size(0) > max_len
                  ? batch.slice(/*dim=*/0, /*start=*/0, max_len).contiguous()
                  : torch::nn::functional::pad(
                        batch,
                        torch::nn::functional::PadFuncOptions(
                            {0, 0, 0, max_len - batch.size(0)}))
                        .contiguous();
    }
    batches.emplace_back(batch);
  }
  auto ret = torch::stack(batches, 0).contiguous();
  return ret;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
Qwen3GatedDeltaNetBaseImpl::process_mixed_qkv(torch::Tensor& mixed_qkv) const {
  mixed_qkv = mixed_qkv.transpose(1, 2);
  int64_t batch_size = mixed_qkv.size(0);
  int64_t seq_len = mixed_qkv.size(1);
  std::vector<int64_t> split_sizes = {
      k_size_ / tp_size_, k_size_ / tp_size_, v_size_ / tp_size_};
  auto processed_qkv = torch::split(mixed_qkv, split_sizes, 2);
  auto processed_q = processed_qkv[0];
  auto processed_k = processed_qkv[1];
  auto processed_v = processed_qkv[2];
  processed_q = processed_q.view(
      {batch_size, seq_len, num_k_heads_ / tp_size_, head_k_dim_});
  processed_k = processed_k.view(
      {batch_size, seq_len, num_k_heads_ / tp_size_, head_k_dim_});
  processed_v = processed_v.view(
      {batch_size, seq_len, num_v_heads_ / tp_size_, head_v_dim_});
  return std::make_tuple(processed_q, processed_k, processed_v);
}

}  // namespace layer
}  // namespace xllm
