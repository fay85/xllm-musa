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
#include "core/layers/musa/deepseek_v41/deepseek_v41_vision.h"
#include "core/layers/musa/deepseek_v41/graph_pool_shared.h"

#include <glog/logging.h>
#include <torch/nn/functional.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/util/utils.h"
#include "core/util/timer.h"
#include "core/util/env_var.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/platform/cuda/device_capture_lock.h"
#include <c10/core/StreamGuard.h>
#include <torch_musa/csrc/core/MUSACachingAllocator.h>
#include <torch_musa/csrc/core/MUSAStream.h>

namespace xllm::layer {
namespace {

constexpr size_t kMaxShapeCacheEntries = 256;

inline uint64_t pack_hw_key(int64_t h, int64_t w) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(h)) << 32) |
         static_cast<uint64_t>(static_cast<uint32_t>(w));
}

inline torch::Tensor apply_rotary(const torch::Tensor& x,
                                  const torch::Tensor& cos,
                                  const torch::Tensor& sin) {
  const auto parts = x.to(torch::kFloat32).chunk(2, /*dim=*/-1);
  return torch::cat(
             {parts[0] * cos - parts[1] * sin, parts[1] * cos + parts[0] * sin},
             /*dim=*/-1)
      .to(x.scalar_type());
}

}  // namespace

DeepseekV41VisionImpl::DeepseekV41VisionImpl(const ModelContext& context)
    : args_(context.get_model_args()),
      options_(context.get_tensor_options()),
      tp_group_(context.get_parallel_args().tp_group_) {
  const int64_t hidden = args_.mm_hidden_size();
  const int64_t inter = args_.mm_intermediate_size();
  const int64_t output = args_.mm_projection_dim();
  const int64_t patch = args_.mm_patch_size();
  const int64_t ratio = args_.mm_downsample_ratio();
  CHECK_GT(hidden, 0);
  CHECK_GT(inter, 0);
  CHECK_GT(output, 0);
  CHECK_GT(patch, 0);
  CHECK_GT(ratio, 0);
  CHECK_GT(args_.mm_num_hidden_layers(), 0);
  CHECK_GT(args_.mm_num_attention_heads(), 0);
  CHECK_GT(args_.mm_num_channels(), 0);
  CHECK_EQ(args_.mm_num_attention_heads() * args_.mm_head_dim(), hidden);
  CHECK_EQ(args_.mm_head_dim() % 4, 0);
  CHECK_GT(args_.mm_rope_theta(), 0);

  const size_t total_weights =
      static_cast<size_t>(10 + 8 * args_.mm_num_hidden_layers());
  weights_.reserve(total_weights);
  loaded_.reserve(total_weights);
  add_weight("vision.patch_embed.proj.weight",
             {hidden, args_.mm_num_channels() * patch * patch});
  add_weight("vision.patch_embed.proj.bias", {hidden});
  add_weight("vision.norm.weight", {hidden}, /*use_fp32=*/true);
  add_weight("image_start", {output});
  add_weight("image_end", {output});
  add_weight("image_newline", {output});
  add_weight("aligner.w1.weight", {output, hidden * ratio * ratio});
  add_weight("aligner.w1.bias", {output});
  add_weight("aligner.w2.weight", {output, output});
  add_weight("aligner.w2.bias", {output});
  for (int64_t i = 0; i < args_.mm_num_hidden_layers(); ++i) {
    const std::string prefix = "vision.blocks." + std::to_string(i) + ".";
    add_weight(prefix + "attn.wqkv.weight", {3 * hidden, hidden});
    add_weight(prefix + "attn.wqkv.bias", {3 * hidden});
    add_weight(prefix + "attn.wo.weight", {hidden, hidden});
    add_weight(prefix + "attn.wo.bias", {hidden});
    add_weight(prefix + "mlp.w1.weight", {2 * inter, hidden});
    add_weight(prefix + "mlp.w2.weight", {hidden, inter});
    add_weight(prefix + "norm1.weight", {hidden}, /*use_fp32=*/true);
    add_weight(prefix + "norm2.weight", {hidden}, /*use_fp32=*/true);
  }
}

void DeepseekV41VisionImpl::add_weight(const std::string& name,
                                       std::vector<int64_t> shape,
                                       bool use_fp32) {
  std::string parameter_name = name;
  std::replace(parameter_name.begin(), parameter_name.end(), '.', '_');
  // Retain FP32 norm weights even in BF16 mode to match reference vision.py.
  const auto weight_options =
      use_fp32 ? options_.dtype(torch::kFloat32) : options_;
  weights_.emplace(name,
                   register_parameter(parameter_name,
                                      torch::empty(shape, weight_options),
                                      /*requires_grad=*/false));
}

void DeepseekV41VisionImpl::load_state_dict(const StateDict& state) {
  torch::NoGradGuard no_grad;
  for (auto& [name, weight] : weights_) {
    torch::Tensor value = state.get_tensor(name);
    if (!value.defined()) {
      value = state.get_tensor("model." + name);
    }
    if (!value.defined()) {
      continue;
    }
    // Conv2d exports and flattened Linear checkpoints share the same basis.
    if (name == "vision.patch_embed.proj.weight" && value.dim() == 4) {
      CHECK_EQ(value.size(0), args_.mm_hidden_size());
      CHECK_EQ(value.size(1), args_.mm_num_channels());
      CHECK_EQ(value.size(2), args_.mm_patch_size());
      CHECK_EQ(value.size(3), args_.mm_patch_size());
      value = value.flatten(1);
    }
    CHECK_EQ(value.sizes(), weight.sizes()) << "Invalid vision weight " << name;
    weight.copy_(value);
    loaded_.insert(name);
  }
}

void DeepseekV41VisionImpl::verify_loaded_weights() const {
  for (const auto& [name, weight] : weights_) {
    (void)weight;
    CHECK(loaded_.count(name)) << "Missing vision weight: " << name;
  }
}

torch::Tensor DeepseekV41VisionImpl::rms_norm(
    const torch::Tensor& x,
    const torch::Tensor& weight) const {
  torch::Tensor xf = x.to(torch::kFloat32);
  // DeepseekV41VisionConfig uses eps=1e-6 independently of text rms_norm_eps.
  return (xf * torch::rsqrt(xf.square().mean(-1, /*keepdim=*/true) + 1e-6) *
          weight)
      .to(x.scalar_type());
}

std::pair<torch::Tensor, torch::Tensor> DeepseekV41VisionImpl::get_rope_cos_sin(
    int64_t n_h,
    int64_t n_w) const {
  const uint64_t key = pack_hw_key(n_h, n_w);
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    auto it = rope_cache_.find(key);
    if (it != rope_cache_.end()) {
      return it->second;
    }
  }
  const int64_t rope_dim = args_.mm_head_dim() / 2;
  const auto floats = options_.dtype(torch::kFloat32);
  torch::Tensor inv_freq = torch::pow(
      args_.mm_rope_theta(), -torch::arange(0, rope_dim, 2, floats) / rope_dim);
  torch::Tensor hpos =
      torch::arange(n_h, floats).unsqueeze(1).expand({n_h, n_w});
  torch::Tensor wpos =
      torch::arange(n_w, floats).unsqueeze(0).expand({n_h, n_w});
  torch::Tensor freqs =
      (torch::stack({hpos, wpos}, -1).reshape({-1, 2, 1}) * inv_freq)
          .flatten(1);
  auto entry = std::make_pair(freqs.cos().unsqueeze(1).contiguous(),
                              freqs.sin().unsqueeze(1).contiguous());
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if (rope_cache_.size() >= kMaxShapeCacheEntries) {
      LOG_FIRST_N(INFO, 4) << "V41_ROPE_CACHE_CLEARED prev_size="
                           << rope_cache_.size() << " next_grid=" << n_h
                           << "x" << n_w;
      rope_cache_.clear();
    }
    rope_cache_.emplace(key, entry);
  }
  return entry;
}

torch::Tensor DeepseekV41VisionImpl::get_interleave_indices(int64_t h,
                                                            int64_t w) const {
  const uint64_t key = pack_hw_key(h, w);
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    auto it = interleave_cache_.find(key);
    if (it != interleave_cache_.end()) {
      return it->second;
    }
  }
  // Combined table holds [features (0..h*w-1), image_start (h*w),
  // image_newline (h*w+1), image_end (h*w+2)].
  // Reading order matching reference inference/image_processor.py & SGLang 5.3.0:
  //   [IMAGE_START] + ([IMAGE] * w + [IMAGE_NEW_LINE]) * h + [IMAGE_END]
  const int64_t start_idx = h * w;
  const int64_t newline_idx = h * w + 1;
  const int64_t end_idx = h * w + 2;
  std::vector<int64_t> indices;
  indices.reserve(static_cast<size_t>(2 + h * (w + 1)));
  indices.push_back(start_idx);
  for (int64_t row = 0; row < h; ++row) {
    for (int64_t col = 0; col < w; ++col) {
      indices.push_back(row * w + col);
    }
    indices.push_back(newline_idx);
  }
  indices.push_back(end_idx);
  torch::Tensor idx_tensor =
      torch::tensor(indices,
                    torch::TensorOptions().dtype(torch::kInt64).device(
                        options_.device()));
  {
    std::lock_guard<std::mutex> lock(cache_mutex_);
    if (interleave_cache_.size() >= kMaxShapeCacheEntries) {
      interleave_cache_.clear();
    }
    interleave_cache_.emplace(key, idx_tensor);
  }
  return idx_tensor;
}

torch::Tensor DeepseekV41VisionImpl::compute_packed_sdpa(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const std::vector<int64_t>& lengths) const {
  const int64_t total_tokens = q.size(0);
  const int64_t heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  const size_t num_images = lengths.size();

  // Fast path 1: single image -> one [1, H, S, D] fused MUSA SDPA call.
  if (num_images == 1) {
    torch::Tensor out = torch::scaled_dot_product_attention(
        q.transpose(0, 1).unsqueeze(0),
        k.transpose(0, 1).unsqueeze(0),
        v.transpose(0, 1).unsqueeze(0),
        /*attn_mask=*/std::nullopt,
        /*dropout_p=*/0.0,
        /*is_causal=*/false,
        /*scale=*/scale);
    return out.squeeze(0).transpose(0, 1).reshape({total_tokens, -1});
  }

  // Fast path 2: all images have identical patch length -> single batched
  // [B, H, S, D] fused MUSA SDPA launch.
  const int64_t first_len = lengths[0];
  bool all_equal = true;
  for (size_t i = 1; i < num_images; ++i) {
    if (lengths[i] != first_len) {
      all_equal = false;
      break;
    }
  }
  if (all_equal) {
    const int64_t batch = static_cast<int64_t>(num_images);
    torch::Tensor q_b =
        q.reshape({batch, first_len, heads, head_dim}).transpose(1, 2);
    torch::Tensor k_b =
        k.reshape({batch, first_len, heads, head_dim}).transpose(1, 2);
    torch::Tensor v_b =
        v.reshape({batch, first_len, heads, head_dim}).transpose(1, 2);
    torch::Tensor out_b =
        torch::scaled_dot_product_attention(q_b,
                                            k_b,
                                            v_b,
                                            /*attn_mask=*/std::nullopt,
                                            /*dropout_p=*/0.0,
                                            /*is_causal=*/false,
                                            /*scale=*/scale);
    return out_b.transpose(1, 2).reshape({total_tokens, -1});
  }

  // Fast path 3: mixed-length images -> batch contiguous runs of equal length
  // and run fused MUSA SDPA per run (no padding, no extra gather/scatter).
  torch::Tensor output =
      torch::empty({total_tokens, heads * head_dim}, q.options());
  int64_t offset = 0;
  size_t i = 0;
  while (i < num_images) {
    const int64_t run_len = lengths[i];
    size_t j = i + 1;
    while (j < num_images && lengths[j] == run_len) {
      ++j;
    }
    const int64_t run_count = static_cast<int64_t>(j - i);
    const int64_t run_tokens = run_count * run_len;
    torch::Tensor q_run = q.narrow(0, offset, run_tokens)
                              .reshape({run_count, run_len, heads, head_dim})
                              .transpose(1, 2);
    torch::Tensor k_run = k.narrow(0, offset, run_tokens)
                              .reshape({run_count, run_len, heads, head_dim})
                              .transpose(1, 2);
    torch::Tensor v_run = v.narrow(0, offset, run_tokens)
                              .reshape({run_count, run_len, heads, head_dim})
                              .transpose(1, 2);
    torch::Tensor out_run =
        torch::scaled_dot_product_attention(q_run,
                                            k_run,
                                            v_run,
                                            /*attn_mask=*/std::nullopt,
                                            /*dropout_p=*/0.0,
                                            /*is_causal=*/false,
                                            /*scale=*/scale);
    output.narrow(0, offset, run_tokens)
        .copy_(out_run.transpose(1, 2).reshape({run_tokens, heads * head_dim}));
    offset += run_tokens;
    i = j;
  }
  return output;
}

torch::Tensor DeepseekV41VisionImpl::vision_forward_batch_impl(
    const torch::Tensor& patches,
    const std::vector<std::pair<int64_t, int64_t>>& grids,
    const torch::Tensor& pinned_cos,
    const torch::Tensor& pinned_sin) const {
  const int64_t heads = args_.mm_num_attention_heads();
  const int64_t head_dim = args_.mm_head_dim();
  const int64_t total_patches = patches.size(0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

  bool all_equal = !grids.empty();
  for (size_t i = 1; i < grids.size(); ++i) {
    if (grids[i] != grids[0]) {
      all_equal = false;
      break;
    }
  }
  static const bool vit_fused =
      util::get_bool_env("XLLM_DSV41_VIT_FUSED", true);
  const bool use_fused =
      vit_fused && all_equal && patches.scalar_type() == torch::kBFloat16;

  std::vector<int64_t> lengths;
  lengths.reserve(grids.size());
  torch::Tensor cos_all;
  torch::Tensor sin_all;
  const bool has_pinned_rope = pinned_cos.defined() && pinned_sin.defined();
  if (use_fused) {
    // All images share identical [S, 1, D/2] RoPE tables!
    if (has_pinned_rope) {
      cos_all = pinned_cos;
      sin_all = pinned_sin;
    } else {
      std::tie(cos_all, sin_all) =
          get_rope_cos_sin(grids[0].first, grids[0].second);
    }
  } else if (grids.size() == 1) {
    lengths.push_back(grids[0].first * grids[0].second);
    if (has_pinned_rope) {
      cos_all = pinned_cos;
      sin_all = pinned_sin;
    } else {
      std::tie(cos_all, sin_all) =
          get_rope_cos_sin(grids[0].first, grids[0].second);
    }
  } else if (has_pinned_rope && all_equal) {
    for (const auto& [n_h, n_w] : grids) {
      lengths.push_back(n_h * n_w);
    }
    const int64_t n_imgs = static_cast<int64_t>(grids.size());
    cos_all = pinned_cos.repeat({n_imgs, 1, 1});
    sin_all = pinned_sin.repeat({n_imgs, 1, 1});
  } else {
    std::vector<torch::Tensor> cos_list;
    std::vector<torch::Tensor> sin_list;
    cos_list.reserve(grids.size());
    sin_list.reserve(grids.size());
    for (const auto& [n_h, n_w] : grids) {
      lengths.push_back(n_h * n_w);
      auto [c, s] = get_rope_cos_sin(n_h, n_w);
      cos_list.emplace_back(std::move(c));
      sin_list.emplace_back(std::move(s));
    }
    cos_all = torch::cat(cos_list, /*dim=*/0);
    sin_all = torch::cat(sin_list, /*dim=*/0);
  }

  torch::Tensor x = torch::nn::functional::linear(
      patches,
      weights_.at("vision.patch_embed.proj.weight"),
      weights_.at("vision.patch_embed.proj.bias"));

  const int64_t batch = static_cast<int64_t>(grids.size());
  const int64_t seq_len = grids[0].first * grids[0].second;
  if (use_fused) {
    LOG_FIRST_N(INFO, 2) << "V41_W5A_VIT_FUSED_ACTIVE imgs=" << batch
                         << " seq=" << seq_len;
  }

  for (int64_t i = 0; i < args_.mm_num_hidden_layers(); ++i) {
    const std::string prefix = "vision.blocks." + std::to_string(i) + ".";
    torch::Tensor normalized =
        use_fused
            ? kernel::musa::v13_vit_rmsnorm(
                  x.contiguous(), weights_.at(prefix + "norm1.weight"), 1e-6)
            : rms_norm(x, weights_.at(prefix + "norm1.weight"));
    torch::Tensor qkv = torch::nn::functional::linear(
        normalized,
        weights_.at(prefix + "attn.wqkv.weight"),
        weights_.at(prefix + "attn.wqkv.bias"));
    torch::Tensor attention;
    static const bool w6m_fast_vit =
        util::get_bool_env("XLLM_DSV41_W6M_FAST_VIT", true);
    if (use_fused) {
      auto [q_b, k_b, v_b] = kernel::musa::v13_vit_qkv_rope_split(
          qkv.contiguous(), cos_all, sin_all, batch, seq_len, heads, head_dim);
      torch::Tensor out_b = torch::scaled_dot_product_attention(
          q_b, k_b, v_b, std::nullopt, 0.0, false, scale);
      attention = w6m_fast_vit
          ? kernel::musa::v13_vit_bhsd_to_shd(out_b)
          : out_b.transpose(1, 2).reshape({total_patches, heads * head_dim});
    } else {
      qkv = qkv.reshape({total_patches, 3, heads, head_dim});
      torch::Tensor q = apply_rotary(qkv.select(1, 0), cos_all, sin_all);
      torch::Tensor k = apply_rotary(qkv.select(1, 1), cos_all, sin_all);
      torch::Tensor v = qkv.select(1, 2);
      attention = compute_packed_sdpa(q, k, v, lengths);
    }
    if (w6m_fast_vit && use_fused) {
      x = torch::addmm(x, attention, weights_.at(prefix + "attn.wo.weight").t());
      x.add_(weights_.at(prefix + "attn.wo.bias"));
    } else {
      x = x + torch::nn::functional::linear(
                  attention,
                  weights_.at(prefix + "attn.wo.weight"),
                  weights_.at(prefix + "attn.wo.bias"));
    }

    normalized =
        use_fused
            ? kernel::musa::v13_vit_rmsnorm(
                  x.contiguous(), weights_.at(prefix + "norm2.weight"), 1e-6)
            : rms_norm(x, weights_.at(prefix + "norm2.weight"));
    torch::Tensor projected = torch::nn::functional::linear(
        normalized, weights_.at(prefix + "mlp.w1.weight"));
    torch::Tensor activated;
    if (use_fused && (projected.size(1) % 16) == 0) {
      activated = kernel::musa::v13_vit_swiglu(projected.contiguous());
    } else {
      const auto gate_up = projected.to(torch::kFloat32).chunk(2, /*dim=*/-1);
      activated =
          (torch::silu(gate_up[0]) * gate_up[1]).to(projected.scalar_type());
    }
    if (w6m_fast_vit && use_fused) {
      x = torch::addmm(x, activated, weights_.at(prefix + "mlp.w2.weight").t());
    } else {
      x = x + torch::nn::functional::linear(
                  activated, weights_.at(prefix + "mlp.w2.weight"));
    }
  }
  return use_fused
             ? kernel::musa::v13_vit_rmsnorm(
                   x.contiguous(), weights_.at("vision.norm.weight"), 1e-6)
             : rms_norm(x, weights_.at("vision.norm.weight"));
}

torch::Tensor DeepseekV41VisionImpl::vision_forward_batch(
    const torch::Tensor& patches,
    const std::vector<std::pair<int64_t, int64_t>>& grids) const {
  static const bool vit_graph =
      util::get_bool_env("XLLM_DSV41_VIT_GRAPH", true);
  bool all_equal = !grids.empty() && grids.size() <= 4;
  for (size_t i = 1; i < grids.size(); ++i) {
    if (grids[i] != grids[0]) {
      all_equal = false;
      break;
    }
  }
  if (!vit_graph || !all_equal || patches.scalar_type() != torch::kBFloat16) {
    return vision_forward_batch_impl(patches, grids);
  }
  const uint64_t key =
      (static_cast<uint64_t>(grids.size()) << 48) ^
      (static_cast<uint64_t>(static_cast<uint32_t>(grids[0].first)) << 24) ^
      static_cast<uint64_t>(static_cast<uint32_t>(grids[0].second));
  std::lock_guard<std::mutex> glock(vit_graph_mutex_);
  auto it = vit_graph_cache_.find(key);
  if (it != vit_graph_cache_.end()) {
    it->second->static_patches.copy_(patches);
    it->second->graph->replay();
    return it->second->static_out.clone();
  }
  static const size_t vit_graph_max_entries = static_cast<size_t>(
      std::max<int64_t>(8, util::get_int_env("XLLM_DSV41_VIT_GRAPH_MAX_ENTRIES", 48)));
  if (vit_graph_cache_.size() >= vit_graph_max_entries) {
    return vision_forward_batch_impl(patches, grids);
  }
  const int32_t dev_idx = patches.get_device();
  std::unique_lock<std::shared_mutex> cap_lock(
      cuda::DeviceCaptureLock::get_instance().get_write_lock(dev_idx));
  const auto orig_stream = c10::musa::getCurrentMUSAStream(dev_idx);
  if (!vit_capture_stream_.has_value()) {
    vit_capture_stream_ = shared_dsv41_graph_capture_stream(dev_idx);
  }
  const auto& cap_stream = vit_capture_stream_.value();
  // Pin RoPE (cos, sin) tensors on VitGraphEntry and clone static_patches BEFORE
  // synchronizing orig_stream so cap_stream sees initialized buffers and rope_cache_.clear()
  // can never free pointers baked into the captured MUSA graph!
  auto entry = std::make_unique<VitGraphEntry>();
  std::tie(entry->rope_cos, entry->rope_sin) =
      get_rope_cos_sin(grids[0].first, grids[0].second);
  entry->static_patches = patches.clone().contiguous();
  orig_stream.synchronize();
  cap_stream.synchronize();
  {
    c10::StreamGuard guard(cap_stream.unwrap());
    // 2 warmups
    (void)vision_forward_batch_impl(
        entry->static_patches, grids, entry->rope_cos, entry->rope_sin);
    torch::Tensor warmup_out = vision_forward_batch_impl(
        entry->static_patches, grids, entry->rope_cos, entry->rope_sin);
    entry->static_out = torch::empty_like(warmup_out);
    warmup_out = torch::Tensor();
    cap_stream.synchronize();
    if (!vit_graph_pool_.has_value()) {
      vit_graph_pool_ = shared_dsv41_graph_pool_handle(dev_idx);
    }
    entry->graph = std::make_unique<MusaGraphHandle>();
    entry->graph->capture_begin(vit_graph_pool_.value(),
                                musaStreamCaptureModeThreadLocal);
    {
      torch::Tensor cap_out = vision_forward_batch_impl(
          entry->static_patches, grids, entry->rope_cos, entry->rope_sin);
      entry->static_out.copy_(cap_out);
    }
    entry->graph->capture_end();
    cap_stream.synchronize();
  }
  entry->graph->replay();
  torch::Tensor out = entry->static_out.clone();
  LOG(INFO) << "V41_W5A_VIT_GRAPH_CAPTURED imgs=" << grids.size()
            << " grid=" << grids[0].first << "x" << grids[0].second;
  vit_graph_cache_.emplace(key, std::move(entry));
  return out;
}

void DeepseekV41VisionImpl::ensure_tp2_weights_locked() const {
  if (tp2_weights_ready_) return;
  CHECK(tp_group_ != nullptr);
  const int64_t lane = tp_group_->rank() & 1;
  const int64_t heads = args_.mm_num_attention_heads();
  const int64_t half_h = heads / 2;
  const int64_t head_dim = args_.mm_hidden_size() / heads;
  const int64_t hidden = args_.mm_hidden_size();
  const int64_t n_layers = args_.mm_num_hidden_layers();
  tp2_layers_.resize(static_cast<size_t>(n_layers));
  for (int64_t i = 0; i < n_layers; ++i) {
    const std::string prefix = "vision.blocks." + std::to_string(i) + ".";
    const auto& wqkv_w = weights_.at(prefix + "attn.wqkv.weight");
    const auto& wqkv_b = weights_.at(prefix + "attn.wqkv.bias");
    const auto& wo_w = weights_.at(prefix + "attn.wo.weight");
    const auto& w1_w = weights_.at(prefix + "mlp.w1.weight");
    const auto& w2_w = weights_.at(prefix + "mlp.w2.weight");
    const int64_t inter = w2_w.size(1);
    const int64_t half_inter = inter / 2;
    auto& dst = tp2_layers_[static_cast<size_t>(i)];
    dst.wqkv_w = wqkv_w.view({3, heads, head_dim, hidden})
                     .narrow(1, lane * half_h, half_h)
                     .reshape({3 * half_h * head_dim, hidden})
                     .contiguous();
    dst.wqkv_b = wqkv_b.view({3, heads, head_dim})
                     .narrow(1, lane * half_h, half_h)
                     .reshape({3 * half_h * head_dim})
                     .contiguous();
    dst.wo_w = wo_w.narrow(1, lane * half_h * head_dim, half_h * head_dim)
                   .contiguous();
    dst.w1_w = w1_w.view({2, inter, hidden})
                   .narrow(1, lane * half_inter, half_inter)
                   .reshape({2 * half_inter, hidden})
                   .contiguous();
    dst.w2_w = w2_w.narrow(1, lane * half_inter, half_inter).contiguous();
  }
  tp2_weights_ready_ = true;
  LOG(INFO) << "V41_W6O_VIT_TP2_WEIGHTS_READY rank=" << tp_group_->rank()
            << " lane=" << lane << " layers=" << n_layers;
}

torch::Tensor DeepseekV41VisionImpl::vision_forward_batch_tp2_impl(
    const torch::Tensor& patches,
    const std::vector<std::pair<int64_t, int64_t>>& grids,
    const torch::Tensor& pinned_cos,
    const torch::Tensor& pinned_sin) const {
  const int64_t heads = args_.mm_num_attention_heads();
  const int64_t half_h = heads / 2;
  const int64_t head_dim = args_.mm_hidden_size() / heads;
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  const int64_t batch = static_cast<int64_t>(grids.size());
  const int64_t seq_len = grids[0].first * grids[0].second;
  torch::Tensor cos_all;
  torch::Tensor sin_all;
  if (pinned_cos.defined() && pinned_sin.defined()) {
    cos_all = pinned_cos;
    sin_all = pinned_sin;
  } else {
    std::tie(cos_all, sin_all) =
        get_rope_cos_sin(grids[0].first, grids[0].second);
  }

  torch::Tensor x = torch::nn::functional::linear(
      patches,
      weights_.at("vision.patch_embed.proj.weight"),
      weights_.at("vision.patch_embed.proj.bias"));

  for (int64_t i = 0; i < args_.mm_num_hidden_layers(); ++i) {
    const std::string prefix = "vision.blocks." + std::to_string(i) + ".";
    const auto& lw = tp2_layers_[static_cast<size_t>(i)];
    torch::Tensor normalized = kernel::musa::v13_vit_rmsnorm(
        x.contiguous(), weights_.at(prefix + "norm1.weight"), 1e-6);
    torch::Tensor qkv = torch::nn::functional::linear(
        normalized, lw.wqkv_w, lw.wqkv_b);
    auto [q_b, k_b, v_b] = kernel::musa::v13_vit_qkv_rope_split(
        qkv.contiguous(), cos_all, sin_all, batch, seq_len, half_h, head_dim);
    torch::Tensor out_b = torch::scaled_dot_product_attention(
        q_b, k_b, v_b, std::nullopt, 0.0, false, scale);
    torch::Tensor attention = kernel::musa::v13_vit_bhsd_to_shd(out_b);
    torch::Tensor partial_attn =
        torch::nn::functional::linear(attention, lw.wo_w);
    auto ar_attn = xllm::musa_pair_allreduce_add_custom(
        tp_group_, partial_attn, x, weights_.at(prefix + "attn.wo.bias"));
    CHECK(ar_attn.has_value()) << "W6O TP=2 ViT requires pairwise custom AR";
    x = std::move(*ar_attn);

    normalized = kernel::musa::v13_vit_rmsnorm(
        x.contiguous(), weights_.at(prefix + "norm2.weight"), 1e-6);
    torch::Tensor projected =
        torch::nn::functional::linear(normalized, lw.w1_w);
    torch::Tensor activated = kernel::musa::v13_vit_swiglu(projected.contiguous());
    torch::Tensor partial_mlp =
        torch::nn::functional::linear(activated, lw.w2_w);
    auto ar_mlp = xllm::musa_pair_allreduce_add_custom(
        tp_group_, partial_mlp, x, std::nullopt);
    CHECK(ar_mlp.has_value()) << "W6O TP=2 ViT requires pairwise custom AR";
    x = std::move(*ar_mlp);
  }
  return kernel::musa::v13_vit_rmsnorm(
      x.contiguous(), weights_.at("vision.norm.weight"), 1e-6);
}

torch::Tensor DeepseekV41VisionImpl::vision_forward_batch_tp2(
    const torch::Tensor& patches,
    const std::vector<std::pair<int64_t, int64_t>>& grids) const {
  static const bool vit_graph =
      util::get_bool_env("XLLM_DSV41_VIT_GRAPH", true);
  std::lock_guard<std::mutex> glock(vit_graph_mutex_);
  ensure_tp2_weights_locked();
  if (!vit_graph || grids.size() != 1 ||
      patches.scalar_type() != torch::kBFloat16) {
    return vision_forward_batch_tp2_impl(patches, grids);
  }
  const uint64_t key =
      (1ULL << 62) |
      (static_cast<uint64_t>(grids.size()) << 48) ^
      (static_cast<uint64_t>(static_cast<uint32_t>(grids[0].first)) << 24) ^
      static_cast<uint64_t>(static_cast<uint32_t>(grids[0].second));
  auto it = vit_graph_cache_.find(key);
  if (it != vit_graph_cache_.end()) {
    it->second->static_patches.copy_(patches);
    it->second->graph->replay();
    return it->second->static_out.clone();
  }
  static const size_t vit_graph_max_entries = static_cast<size_t>(
      std::max<int64_t>(12, util::get_int_env("XLLM_DSV41_VIT_GRAPH_MAX_ENTRIES", 48)));
  if (vit_graph_cache_.size() >= vit_graph_max_entries) {
    return vision_forward_batch_tp2_impl(patches, grids);
  }
  const int32_t dev_idx = patches.get_device();
  std::unique_lock<std::shared_mutex> cap_lock(
      cuda::DeviceCaptureLock::get_instance().get_write_lock(dev_idx));
  const auto orig_stream = c10::musa::getCurrentMUSAStream(dev_idx);
  if (!vit_capture_stream_.has_value()) {
    vit_capture_stream_ = shared_dsv41_graph_capture_stream(dev_idx);
  }
  const auto& cap_stream = vit_capture_stream_.value();
  auto entry = std::make_unique<VitGraphEntry>();
  std::tie(entry->rope_cos, entry->rope_sin) =
      get_rope_cos_sin(grids[0].first, grids[0].second);
  entry->static_patches = patches.clone().contiguous();
  orig_stream.synchronize();
  cap_stream.synchronize();
  {
    c10::StreamGuard guard(cap_stream.unwrap());
    (void)vision_forward_batch_tp2_impl(
        entry->static_patches, grids, entry->rope_cos, entry->rope_sin);
    torch::Tensor warmup_out = vision_forward_batch_tp2_impl(
        entry->static_patches, grids, entry->rope_cos, entry->rope_sin);
    entry->static_out = torch::empty_like(warmup_out);
    warmup_out = torch::Tensor();
    cap_stream.synchronize();
    if (!vit_graph_pool_.has_value()) {
      vit_graph_pool_ = shared_dsv41_graph_pool_handle(dev_idx);
    }
    entry->graph = std::make_unique<MusaGraphHandle>();
    entry->graph->capture_begin(vit_graph_pool_.value(),
                                musaStreamCaptureModeThreadLocal);
    {
      torch::Tensor cap_out = vision_forward_batch_tp2_impl(
          entry->static_patches, grids, entry->rope_cos, entry->rope_sin);
      entry->static_out.copy_(cap_out);
    }
    entry->graph->capture_end();
    cap_stream.synchronize();
  }
  entry->graph->replay();
  torch::Tensor out = entry->static_out.clone();
  LOG(INFO) << "V41_W6O_VIT_TP2_GRAPH_CAPTURED rank=" << tp_group_->rank()
            << " grid=" << grids[0].first << "x" << grids[0].second;
  vit_graph_cache_.emplace(key, std::move(entry));
  return out;
}

torch::Tensor DeepseekV41VisionImpl::get_special_tokens() const {
  std::lock_guard<std::mutex> lock(cache_mutex_);
  if (!special_tokens_cache_.defined()) {
    special_tokens_cache_ =
        torch::stack({weights_.at("image_start"),
                      weights_.at("image_newline"),
                      weights_.at("image_end")},
                     /*dim=*/0)
            .contiguous();
  }
  return special_tokens_cache_;
}

torch::Tensor DeepseekV41VisionImpl::align_single_image(
    const torch::Tensor& vit_feat,
    int64_t n_h,
    int64_t n_w,
    const torch::Tensor& special_tokens,
    const torch::Tensor& interleave_idx) const {
  const int64_t ratio = args_.mm_downsample_ratio();
  const int64_t hidden = args_.mm_hidden_size();
  const int64_t h = util::ceil_div(n_h, ratio);
  const int64_t w = util::ceil_div(n_w, ratio);
  torch::Tensor feat =
      vit_feat.reshape({n_h, n_w, hidden}).permute({2, 0, 1});
  const int64_t pad_w = w * ratio - n_w;
  const int64_t pad_h = h * ratio - n_h;
  if (pad_w > 0 || pad_h > 0) {
    feat = torch::constant_pad_nd(feat, {0, pad_w, 0, pad_h}, 0);
  }
  feat = feat.reshape({hidden, h, ratio, w, ratio})
             .permute({1, 3, 0, 2, 4})
             .reshape({h * w, hidden * ratio * ratio});
  torch::Tensor aligned = torch::nn::functional::linear(
      torch::gelu(torch::nn::functional::linear(
          feat,
          weights_.at("aligner.w1.weight"),
          weights_.at("aligner.w1.bias"))),
      weights_.at("aligner.w2.weight"),
      weights_.at("aligner.w2.bias"));
  torch::Tensor combined = torch::cat({aligned, special_tokens}, /*dim=*/0);
  return combined.index_select(/*dim=*/0, interleave_idx);
}

torch::Tensor DeepseekV41VisionImpl::vision_align_single(
    const torch::Tensor& patches,
    int64_t n_h,
    int64_t n_w,
    bool use_tp2) const {
  static const bool vit_graph =
      util::get_bool_env("XLLM_DSV41_VIT_GRAPH", true);
  static const size_t vit_graph_max_entries = static_cast<size_t>(
      std::max<int64_t>(12, util::get_int_env("XLLM_DSV41_VIT_GRAPH_MAX_ENTRIES", 48)));
  const int64_t ratio = args_.mm_downsample_ratio();
  const int64_t h = util::ceil_div(n_h, ratio);
  const int64_t w = util::ceil_div(n_w, ratio);
  const std::vector<std::pair<int64_t, int64_t>> one_grid{{n_h, n_w}};

  auto run_eager_fused = [&]() -> torch::Tensor {
    torch::Tensor dev_patches = patches.contiguous().to(options_);
    torch::Tensor vit_feat =
        use_tp2 ? vision_forward_batch_tp2_impl(dev_patches, one_grid)
                : vision_forward_batch_impl(dev_patches, one_grid);
    return align_single_image(
        vit_feat, n_h, n_w, get_special_tokens(), get_interleave_indices(h, w));
  };

  std::lock_guard<std::mutex> glock(vit_graph_mutex_);
  if (use_tp2) {
    ensure_tp2_weights_locked();
  }
  if (!vit_graph || options_.dtype() != torch::kBFloat16) {
    return run_eager_fused();
  }

  const uint64_t key =
      (1ULL << 61) | (use_tp2 ? (1ULL << 62) : 0ULL) |
      (static_cast<uint64_t>(static_cast<uint32_t>(n_h)) << 24) |
      static_cast<uint64_t>(static_cast<uint32_t>(n_w));

  auto upload_patches = [&](VitGraphEntry& entry) {
    if (patches.device().is_cpu()) {
      torch::Tensor cpu_bf16 =
          patches.scalar_type() == options_.dtype()
              ? patches.contiguous()
              : patches.to(options_.dtype()).contiguous();
      if (!entry.pinned_host_patches.defined() ||
          entry.pinned_host_patches.sizes() != cpu_bf16.sizes()) {
        entry.pinned_host_patches = torch::empty(
            cpu_bf16.sizes(),
            torch::TensorOptions()
                .device(torch::kCPU)
                .dtype(options_.dtype())
                .pinned_memory(true));
      }
      if (entry.h2d_done_event == nullptr) {
        CHECK_EQ(musaEventCreateWithFlags(
                     &entry.h2d_done_event, musaEventDisableTiming),
                 musaSuccess);
      }
      if (entry.h2d_event_recorded) {
        CHECK_EQ(musaEventSynchronize(entry.h2d_done_event), musaSuccess);
        entry.h2d_event_recorded = false;
      }
      entry.pinned_host_patches.copy_(cpu_bf16);
      entry.static_patches.copy_(entry.pinned_host_patches, /*non_blocking=*/true);
      auto cur_stream = c10::musa::getCurrentMUSAStream(
          entry.static_patches.get_device());
      CHECK_EQ(musaEventRecord(entry.h2d_done_event, cur_stream.stream()),
               musaSuccess);
      entry.h2d_event_recorded = true;
    } else {
      torch::Tensor dev_bf16 =
          patches.scalar_type() == options_.dtype()
              ? patches
              : patches.to(options_.dtype());
      entry.static_patches.copy_(dev_bf16);
    }
  };

  auto it = vit_graph_cache_.find(key);
  if (it != vit_graph_cache_.end()) {
    upload_patches(*it->second);
    it->second->graph->replay();
    return it->second->static_out.clone();
  }
  if (vit_graph_cache_.size() >= vit_graph_max_entries) {
    return run_eager_fused();
  }

  auto entry = std::make_unique<VitGraphEntry>();
  entry->static_patches = torch::empty(patches.sizes(), options_);
  const int32_t dev_idx = entry->static_patches.get_device();
  std::unique_lock<std::shared_mutex> cap_lock(
      cuda::DeviceCaptureLock::get_instance().get_write_lock(dev_idx));
  const auto orig_stream = c10::musa::getCurrentMUSAStream(dev_idx);
  if (!vit_capture_stream_.has_value()) {
    vit_capture_stream_ = shared_dsv41_graph_capture_stream(dev_idx);
  }
  const auto& cap_stream = vit_capture_stream_.value();
  std::tie(entry->rope_cos, entry->rope_sin) = get_rope_cos_sin(n_h, n_w);
  entry->special_tokens = get_special_tokens();
  entry->interleave_idx = get_interleave_indices(h, w);
  upload_patches(*entry);
  orig_stream.synchronize();
  cap_stream.synchronize();
  {
    c10::StreamGuard guard(cap_stream.unwrap());
    auto run_body = [&]() -> torch::Tensor {
      torch::Tensor vit_feat =
          use_tp2
              ? vision_forward_batch_tp2_impl(
                    entry->static_patches, one_grid, entry->rope_cos, entry->rope_sin)
              : vision_forward_batch_impl(
                    entry->static_patches, one_grid, entry->rope_cos, entry->rope_sin);
      return align_single_image(
          vit_feat, n_h, n_w, entry->special_tokens, entry->interleave_idx);
    };
    (void)run_body();
    torch::Tensor warmup_out = run_body();
    entry->static_out = torch::empty_like(warmup_out);
    warmup_out = torch::Tensor();
    cap_stream.synchronize();
    if (!vit_graph_pool_.has_value()) {
      vit_graph_pool_ = shared_dsv41_graph_pool_handle(dev_idx);
    }
    entry->graph = std::make_unique<MusaGraphHandle>();
    entry->graph->capture_begin(vit_graph_pool_.value(),
                                musaStreamCaptureModeThreadLocal);
    {
      torch::Tensor cap_out = run_body();
      entry->static_out.copy_(cap_out);
    }
    entry->graph->capture_end();
    cap_stream.synchronize();
  }
  entry->graph->replay();
  torch::Tensor out = entry->static_out.clone();
  LOG(INFO) << "V41_W4_VIT_ALIGNER_GRAPH_CAPTURED tp2=" << use_tp2
            << " grid=" << n_h << "x" << n_w
            << " cache_entries=" << (vit_graph_cache_.size() + 1);
  vit_graph_cache_.emplace(key, std::move(entry));
  return out;
}

std::vector<torch::Tensor> DeepseekV41VisionImpl::encode(
    const torch::Tensor& pixels,
    const torch::Tensor& image_grid) const {
  torch::NoGradGuard no_grad;
  CHECK(pixels.dim() == 2 || pixels.dim() == 4);
  CHECK(image_grid.dim() == 1 || image_grid.dim() == 2);
  torch::Tensor grid = image_grid.to(torch::kCPU, torch::kInt64).contiguous();
  if (grid.dim() == 1) {
    grid = grid.reshape({1, -1});
  }
  CHECK_GE(grid.size(1), 2);
  const int64_t patch_area =
      args_.mm_num_channels() * args_.mm_patch_size() * args_.mm_patch_size();
  CHECK_EQ(pixels.numel(), pixels.size(0) * patch_area);
  if (grid.size(0) == 0) {
    return {};
  }

  torch::DeviceGuard device_guard(options_.device());
  static const bool vlm_prof = (std::getenv("XLLM_VLM_STAGE_PROFILE") != nullptr && std::getenv("XLLM_VLM_STAGE_PROFILE")[0] == '1');
  auto sync_if = [&]() { if (vlm_prof) c10::musa::getCurrentMUSAStream().synchronize(); };
  Timer prof_t;
  if (vlm_prof) { sync_if(); prof_t.reset(); }
  const auto dims = grid.accessor<int64_t, 2>();
  std::vector<std::pair<int64_t, int64_t>> all_grids;
  all_grids.reserve(static_cast<size_t>(grid.size(0)));
  int64_t all_total_patches = 0;
  for (int64_t i = 0; i < grid.size(0); ++i) {
    const int64_t n_h = dims[i][grid.size(1) - 2];
    const int64_t n_w = dims[i][grid.size(1) - 1];
    CHECK_GT(n_h, 0);
    CHECK_GT(n_w, 0);
    all_grids.emplace_back(n_h, n_w);
    all_total_patches += n_h * n_w;
  }
  CHECK_EQ(all_total_patches, pixels.size(0)) << "Image grid/patch count mismatch";

  // W6C-3: 100% bit-exact per-image ViT+Aligner embedding cache (keyed by 128-bit CPU patch hash).
  static const int64_t vit_emb_cache_cap = []() {
    const char* e = std::getenv("XLLM_DSV41_W6C_VIT_EMB_CACHE_ITEMS");
    return (e && e[0]) ? std::stoll(e) : int64_t{0};
  }();
  std::vector<torch::Tensor> final_embeddings(all_grids.size());
  std::vector<size_t> miss_indices;
  std::vector<VitEmbKey> miss_keys;
  std::vector<std::pair<int64_t, int64_t>> grids;
  torch::Tensor patches;
  int64_t total_patches = 0;
  if (vit_emb_cache_cap > 0) {
    torch::Tensor pix_2d = pixels.reshape({pixels.size(0), patch_area});
    torch::Tensor pix_cpu =
        (pix_2d.device().is_cpu() ? pix_2d : pix_2d.to(torch::kCPU)).contiguous();
    const uint8_t* base_bytes = static_cast<const uint8_t*>(pix_cpu.data_ptr());
    const size_t row_bytes = static_cast<size_t>(patch_area) * pix_cpu.element_size();
    auto hash_img = [](const uint8_t* ptr, size_t nbytes, int64_t h, int64_t w) -> VitEmbKey {
      uint64_t h1 = 0xcbf29ce484222325ULL ^ static_cast<uint64_t>(nbytes);
      uint64_t h2 = 0x84222325cbf29ce4ULL ^ (static_cast<uint64_t>(h) << 32) ^ static_cast<uint64_t>(w);
      const size_t n64 = nbytes / 8;
      const uint64_t* p64 = reinterpret_cast<const uint64_t*>(ptr);
      for (size_t k = 0; k < n64; ++k) {
        const uint64_t v = p64[k];
        h1 ^= v;
        h1 *= 0x100000001b3ULL;
        h2 += (v ^ (v >> 33)) * 0xff51afd7ed558ccdULL;
        h2 = (h2 << 31) | (h2 >> 33);
      }
      for (size_t k = n64 * 8; k < nbytes; ++k) {
        h1 ^= ptr[k];
        h1 *= 0x100000001b3ULL;
        h2 = (h2 * 1315423911ULL) ^ ptr[k];
      }
      return VitEmbKey{h, w, h1, h2};
    };
    std::vector<torch::Tensor> miss_slices;
    int64_t p_off = 0;
    size_t hits = 0;
    {
      std::lock_guard<std::mutex> lk(vit_emb_cache_mutex_);
      for (size_t i = 0; i < all_grids.size(); ++i) {
        const auto [n_h, n_w] = all_grids[i];
        const int64_t np = n_h * n_w;
        const VitEmbKey key = hash_img(
            base_bytes + static_cast<size_t>(p_off) * row_bytes,
            static_cast<size_t>(np) * row_bytes, n_h, n_w);
        auto it = vit_emb_cache_.find(key);
        if (it != vit_emb_cache_.end()) {
          final_embeddings[i] = it->second;
          ++hits;
        } else {
          miss_indices.push_back(i);
          miss_keys.push_back(key);
          grids.emplace_back(n_h, n_w);
          miss_slices.push_back(pix_2d.narrow(0, p_off, np));
          total_patches += np;
        }
        p_off += np;
      }
    }
    if (miss_indices.empty()) {
      LOG_FIRST_N(INFO, 4) << "V41_W6C_VIT_EMB_CACHE_FULL_HIT imgs=" << all_grids.size();
      if (vlm_prof) {
        LOG_FIRST_N(INFO, 60) << "VLM_PROF_VIT imgs=" << all_grids.size()
                              << " patches=" << all_total_patches
                              << " h2d_ms=0 vit_ms=0 align_ms=0 cache_hit=1";
      }
      return final_embeddings;
    }
    if (hits > 0) {
      LOG_FIRST_N(INFO, 4) << "V41_W6C_VIT_EMB_CACHE_PARTIAL hits=" << hits
                           << " misses=" << miss_indices.size();
    }
    patches =
        miss_slices.size() == 1 ? miss_slices[0] : torch::cat(miss_slices, 0);
  } else {
    grids = all_grids;
    total_patches = all_total_patches;
    patches = pixels.reshape({pixels.size(0), patch_area});
  }

  double prof_h2d_ms = 0.0, prof_vit_ms = 0.0;
  // 1. Run packed ViT (Wave 5A + 6N-4 + 6O-1: TP=2 ViT on GPU pairs for n_imgs<=4 + 2x smaller AllGather!).
  static const bool vit_dp = util::get_bool_env("XLLM_DSV41_VIT_DP", true);
  static const bool vit_tp2 = util::get_bool_env("XLLM_DSV41_W6O_VIT_TP2", true);
  bool all_same_grid = !grids.empty();
  for (size_t i = 1; all_same_grid && i < grids.size(); ++i) {
    if (grids[i] != grids[0]) all_same_grid = false;
  }
  const bool can_tp2 =
      vit_tp2 && all_same_grid && tp_group_ != nullptr &&
      tp_group_->world_size() == 8 && grids.size() >= 1 && grids.size() <= 4 &&
      (args_.mm_num_attention_heads() % 2) == 0 &&
      (args_.mm_hidden_size() % 8) == 0 &&
      options_.dtype() == torch::kBFloat16 &&
      (grids[0].first * grids[0].second * args_.mm_hidden_size() * 2) <= 4100000;
  bool uniform_multi = grids.size() >= 2 && tp_group_ != nullptr &&
                       tp_group_->world_size() > 1 && all_same_grid;
  torch::Tensor vit_out;
  torch::Tensor single_aligned_out;
  std::vector<torch::Tensor> dp_aligned_embeddings;
  if (can_tp2) {
    const int64_t world = tp_group_->world_size();
    const int64_t rank = tp_group_->rank();
    const int64_t n_imgs = static_cast<int64_t>(grids.size());
    const int64_t per_img = grids[0].first * grids[0].second;
    const int64_t hidden_dim = args_.mm_hidden_size();
    if (n_imgs == 1) {
      // All 4 pairs run fused TP=2 ViT+Aligner graph on image 0 -> 0 allgather + pinned async H2D!
      single_aligned_out = vision_align_single(
          patches, grids[0].first, grids[0].second, /*use_tp2=*/true);
      LOG_FIRST_N(INFO, 2) << "V41_W6O_VIT_TP2_ACTIVE imgs=1 per_img=" << per_img;
    } else {
      const int64_t pair_id = rank / 2;
      const int64_t pair_lane = rank & 1;
      torch::Tensor local_patches;
      if (pair_id < n_imgs) {
        local_patches = patches
                            .narrow(0, pair_id * per_img, per_img)
                            .contiguous()
                            .to(options_);
      }
      if (vlm_prof) { sync_if(); prof_h2d_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
      const int64_t half_rows = (per_img + 1) / 2;
      torch::Tensor local_half = torch::zeros({half_rows, hidden_dim}, options_);
      if (pair_id < n_imgs) {
        std::vector<std::pair<int64_t, int64_t>> one_grid{grids[pair_id]};
        torch::Tensor enc = vision_forward_batch_tp2(local_patches, one_grid);
        const int64_t r0 = pair_lane * half_rows;
        const int64_t cnt = std::min<int64_t>(half_rows, per_img - r0);
        if (cnt > 0) {
          local_half.narrow(0, 0, cnt).copy_(enc.narrow(0, r0, cnt));
        }
      }
      // 2x smaller AllGather: 8 x [half_rows, hidden_dim] = 14.8 MB instead of 29.7 MB!
      torch::Tensor gathered =
          tp_group_->allgather_base_sync(local_half.contiguous())
              .reshape({world * half_rows, hidden_dim});
      if ((per_img & 1) == 0) {
        vit_out = gathered.narrow(0, 0, n_imgs * per_img).contiguous();
      } else {
        std::vector<torch::Tensor> parts;
        parts.reserve(static_cast<size_t>(n_imgs));
        for (int64_t k = 0; k < n_imgs; ++k) {
          parts.push_back(gathered.narrow(0, k * 2 * half_rows, per_img));
        }
        vit_out = torch::cat(parts, 0).contiguous();
      }
      LOG_FIRST_N(INFO, 2) << "V41_W6O_VIT_TP2_ACTIVE imgs=" << n_imgs
                           << " per_img=" << per_img << " half_rows=" << half_rows;
    }
  } else if (vit_dp && uniform_multi) {
    const int64_t world = tp_group_->world_size();
    const int64_t rank = tp_group_->rank();
    const int64_t n_imgs = static_cast<int64_t>(grids.size());
    const int64_t per_img = grids[0].first * grids[0].second;
    const int64_t hidden_dim = args_.mm_hidden_size();
    const int64_t chunk = (n_imgs + world - 1) / world;
    const int64_t start_img = std::min<int64_t>(rank * chunk, n_imgs);
    const int64_t end_img = std::min<int64_t>(start_img + chunk, n_imgs);
    const int64_t local_imgs = end_img - start_img;
    static const bool w5p_vit_dp_fused_align =
        util::get_bool_env("XLLM_DSV41_W5P_VIT_DP_FUSED_ALIGN", true);
    if (w5p_vit_dp_fused_align && chunk == 1 &&
        options_.dtype() == torch::kBFloat16) {
      const int64_t n_h = grids[0].first;
      const int64_t n_w = grids[0].second;
      const int64_t ds_ratio = args_.mm_downsample_ratio();
      const int64_t out_h = util::ceil_div(n_h, ds_ratio);
      const int64_t out_w = util::ceil_div(n_w, ds_ratio);
      const int64_t out_toks = get_interleave_indices(out_h, out_w).numel();
      const int64_t aligner_out_dim = weights_.at("aligner.w2.weight").size(0);
      if (vlm_prof) { sync_if(); prof_h2d_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
      torch::Tensor local_aligned;
      if (local_imgs > 0) {
        local_aligned = vision_align_single(
            patches.narrow(0, start_img * per_img, per_img),
            n_h,
            n_w,
            /*use_tp2=*/false);
        CHECK_EQ(local_aligned.size(0), out_toks);
        CHECK_EQ(local_aligned.size(1), aligner_out_dim);
      } else {
        local_aligned = torch::zeros({out_toks, aligner_out_dim}, options_);
      }
      torch::Tensor gathered =
          tp_group_->allgather_base_sync(local_aligned.contiguous())
              .reshape({world, out_toks, aligner_out_dim});
      dp_aligned_embeddings.reserve(static_cast<size_t>(n_imgs));
      for (int64_t i = 0; i < n_imgs; ++i) {
        dp_aligned_embeddings.emplace_back(gathered.select(0, i).contiguous());
      }
      LOG_FIRST_N(INFO, 2) << "V41_W5P_VIT_DP_FUSED_ALIGN_ACTIVE imgs=" << n_imgs
                           << " out_toks=" << out_toks
                           << " dim=" << aligner_out_dim
                           << " world=" << world;
    } else {
      if (vlm_prof) { sync_if(); prof_h2d_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
      torch::Tensor local_out = torch::zeros({chunk * per_img, hidden_dim}, options_);
      if (local_imgs > 0) {
        // Bound per-call ViT patches to prevent VRAM spikes on large uniform batches.
        constexpr int64_t kMaxVitChunkPatches = 8192;
        const int64_t step_imgs =
            std::max<int64_t>(1, kMaxVitChunkPatches / std::max<int64_t>(1, per_img));
        for (int64_t off = 0; off < local_imgs; off += step_imgs) {
          const int64_t cnt = std::min<int64_t>(step_imgs, local_imgs - off);
          torch::Tensor sub_patches =
              patches
                  .narrow(0, (start_img + off) * per_img, cnt * per_img)
                  .contiguous()
                  .to(options_);
          std::vector<std::pair<int64_t, int64_t>> sub_grids(
              grids.begin() + start_img + off,
              grids.begin() + start_img + off + cnt);
          torch::Tensor enc = vision_forward_batch(sub_patches, sub_grids);
          local_out.narrow(0, off * per_img, cnt * per_img).copy_(enc);
        }
      }
      torch::Tensor gathered =
          tp_group_->allgather_base_sync(local_out.contiguous())
              .reshape({world * chunk * per_img, hidden_dim});
      vit_out = gathered.narrow(0, 0, n_imgs * per_img).contiguous();
      LOG_FIRST_N(INFO, 2) << "V41_W5A_VIT_DP_ACTIVE imgs=" << n_imgs
                           << " chunk=" << chunk << " world=" << world;
    }
  } else if (grids.size() == 1) {
    single_aligned_out = vision_align_single(
        patches, grids[0].first, grids[0].second, /*use_tp2=*/false);
  }

  // 2 & 3. Bounded-memory spatial downsample, aligner MLP, and marker interleave.
  const int64_t ratio = args_.mm_downsample_ratio();
  const int64_t hidden = args_.mm_hidden_size();
  torch::Tensor special_tokens = get_special_tokens();
  std::vector<torch::Tensor> embeddings;
  embeddings.reserve(grids.size());

  auto align_and_interleave =
      [&](const torch::Tensor& vit_chunk,
          const std::vector<std::pair<int64_t, int64_t>>& sub_grids) {
        constexpr size_t kMaxAlignerChunkImgs = 4;
        int64_t patch_offset = 0;
        for (size_t base = 0; base < sub_grids.size();
             base += kMaxAlignerChunkImgs) {
          const size_t end =
              std::min(sub_grids.size(), base + kMaxAlignerChunkImgs);
          std::vector<torch::Tensor> unfolded_list;
          std::vector<std::pair<int64_t, int64_t>> out_hw;
          unfolded_list.reserve(end - base);
          out_hw.reserve(end - base);
          for (size_t idx = base; idx < end; ++idx) {
            const auto [n_h, n_w] = sub_grids[idx];
            const int64_t n_patches = n_h * n_w;
            const int64_t h = util::ceil_div(n_h, ratio);
            const int64_t w = util::ceil_div(n_w, ratio);
            torch::Tensor feat = vit_chunk.narrow(0, patch_offset, n_patches)
                                     .reshape({n_h, n_w, hidden})
                                     .permute({2, 0, 1});
            const int64_t pad_w = w * ratio - n_w;
            const int64_t pad_h = h * ratio - n_h;
            if (pad_w > 0 || pad_h > 0) {
              feat = torch::constant_pad_nd(feat, {0, pad_w, 0, pad_h}, 0);
            }
            // Identical channel-major spatial windows as unfold(kernel=ratio, stride=ratio).
            feat = feat.reshape({hidden, h, ratio, w, ratio})
                       .permute({1, 3, 0, 2, 4})
                       .reshape({h * w, hidden * ratio * ratio});
            unfolded_list.emplace_back(std::move(feat));
            out_hw.emplace_back(h, w);
            patch_offset += n_patches;
          }

          torch::Tensor all_unfolded = unfolded_list.size() == 1
                                           ? unfolded_list[0]
                                           : torch::cat(unfolded_list, /*dim=*/0);
          torch::Tensor aligned_all = torch::nn::functional::linear(
              torch::gelu(
                  torch::nn::functional::linear(all_unfolded,
                                                weights_.at("aligner.w1.weight"),
                                                weights_.at("aligner.w1.bias"))),
              weights_.at("aligner.w2.weight"),
              weights_.at("aligner.w2.bias"));

          int64_t feat_offset = 0;
          for (const auto& [h, w] : out_hw) {
            const int64_t count = h * w;
            torch::Tensor combined =
                torch::cat({aligned_all.narrow(0, feat_offset, count),
                            special_tokens},
                           /*dim=*/0);
            torch::Tensor idx_t = get_interleave_indices(h, w);
            embeddings.emplace_back(combined.index_select(/*dim=*/0, idx_t));
            feat_offset += count;
          }
        }
      };

  if (!dp_aligned_embeddings.empty()) {
    if (vlm_prof) { sync_if(); prof_vit_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
    embeddings = std::move(dp_aligned_embeddings);
  } else if (single_aligned_out.defined()) {
    if (vlm_prof) { sync_if(); prof_vit_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
    embeddings.emplace_back(std::move(single_aligned_out));
  } else if (vit_out.defined()) {
    if (vlm_prof) { sync_if(); prof_vit_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
    align_and_interleave(vit_out, grids);
  } else {
    // Mixed-grid multi-image batch (or non-DP multi-image): run per image in
    // original order so every image hits the fused BF16 ViT + Aligner graph path
    // and transient ViT + aligner VRAM stays bounded (<~170 MiB) even for 64 images.
    const bool tp2_capable =
        vit_tp2 && tp_group_ != nullptr && tp_group_->world_size() == 8 &&
        (args_.mm_num_attention_heads() % 2) == 0 &&
        (args_.mm_hidden_size() % 8) == 0 &&
        options_.dtype() == torch::kBFloat16;
    LOG_FIRST_N(INFO, 2) << "V41_VIT_MIXED_MICROBATCH_ACTIVE imgs="
                         << grids.size() << " total_patches=" << total_patches;
    int64_t p_off = 0;
    for (size_t i = 0; i < grids.size(); ++i) {
      const auto [n_h, n_w] = grids[i];
      const int64_t np = n_h * n_w;
      const bool use_tp2_one = tp2_capable && (np * hidden * 2) <= 4100000;
      embeddings.emplace_back(vision_align_single(
          patches.narrow(0, p_off, np), n_h, n_w, use_tp2_one));
      p_off += np;
    }
    if (vlm_prof) { sync_if(); prof_vit_ms = prof_t.elapsed_milliseconds(); prof_t.reset(); }
  }
  if (vlm_prof) {
    sync_if();
    const double prof_align_ms = prof_t.elapsed_milliseconds();
    LOG_FIRST_N(INFO, 60) << "VLM_PROF_VIT imgs=" << grids.size()
                          << " patches=" << total_patches
                          << " h2d_ms=" << prof_h2d_ms
                          << " vit_ms=" << prof_vit_ms
                          << " align_ms=" << prof_align_ms;
  }
  if (!miss_indices.empty()) {
    std::lock_guard<std::mutex> lk(vit_emb_cache_mutex_);
    for (size_t m = 0; m < miss_indices.size(); ++m) {
      final_embeddings[miss_indices[m]] = embeddings[m];
      if (vit_emb_cache_.find(miss_keys[m]) == vit_emb_cache_.end()) {
        if (static_cast<int64_t>(vit_emb_cache_.size()) >= vit_emb_cache_cap &&
            !vit_emb_fifo_.empty()) {
          vit_emb_cache_.erase(vit_emb_fifo_.front());
          vit_emb_fifo_.pop_front();
        }
        vit_emb_cache_.emplace(miss_keys[m], embeddings[m]);
        vit_emb_fifo_.push_back(miss_keys[m]);
      }
    }
    return final_embeddings;
  }
  return embeddings;
}

torch::Tensor DeepseekV41VisionImpl::forward(const torch::Tensor& patches,
                                             int64_t n_h,
                                             int64_t n_w) const {
  CHECK_GT(n_h, 0);
  CHECK_GT(n_w, 0);
  CHECK_EQ(patches.size(0), n_h * n_w);
  torch::Tensor grid =
      torch::tensor({{n_h, n_w}}, torch::TensorOptions().dtype(torch::kInt64));
  auto res = encode(patches, grid);
  CHECK_EQ(res.size(), 1u);
  return std::move(res[0]);
}

}  // namespace xllm::layer
