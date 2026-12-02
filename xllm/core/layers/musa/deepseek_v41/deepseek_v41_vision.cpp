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

#include <glog/logging.h>
#include <torch/nn/functional.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/util/utils.h"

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
    : args_(context.get_model_args()), options_(context.get_tensor_options()) {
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

torch::Tensor DeepseekV41VisionImpl::vision_forward_batch(
    const torch::Tensor& patches,
    const std::vector<std::pair<int64_t, int64_t>>& grids) const {
  const int64_t heads = args_.mm_num_attention_heads();
  const int64_t head_dim = args_.mm_head_dim();
  const int64_t total_patches = patches.size(0);

  std::vector<int64_t> lengths;
  lengths.reserve(grids.size());
  torch::Tensor cos_all;
  torch::Tensor sin_all;
  if (grids.size() == 1) {
    lengths.push_back(grids[0].first * grids[0].second);
    std::tie(cos_all, sin_all) =
        get_rope_cos_sin(grids[0].first, grids[0].second);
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

  for (int64_t i = 0; i < args_.mm_num_hidden_layers(); ++i) {
    const std::string prefix = "vision.blocks." + std::to_string(i) + ".";
    torch::Tensor normalized =
        rms_norm(x, weights_.at(prefix + "norm1.weight"));
    torch::Tensor qkv =
        torch::nn::functional::linear(normalized,
                                      weights_.at(prefix + "attn.wqkv.weight"),
                                      weights_.at(prefix + "attn.wqkv.bias"))
            .reshape({total_patches, 3, heads, head_dim});
    torch::Tensor q = apply_rotary(qkv.select(1, 0), cos_all, sin_all);
    torch::Tensor k = apply_rotary(qkv.select(1, 1), cos_all, sin_all);
    torch::Tensor v = qkv.select(1, 2);

    torch::Tensor attention = compute_packed_sdpa(q, k, v, lengths);
    x = x +
        torch::nn::functional::linear(attention,
                                      weights_.at(prefix + "attn.wo.weight"),
                                      weights_.at(prefix + "attn.wo.bias"));

    normalized = rms_norm(x, weights_.at(prefix + "norm2.weight"));
    torch::Tensor projected = torch::nn::functional::linear(
        normalized, weights_.at(prefix + "mlp.w1.weight"));
    // Match reference fused SwiGLU precision: round once after SiLU * up.
    const auto gate_up = projected.to(torch::kFloat32).chunk(2, /*dim=*/-1);
    torch::Tensor activated =
        (torch::silu(gate_up[0]) * gate_up[1]).to(projected.scalar_type());
    x = x + torch::nn::functional::linear(
                activated, weights_.at(prefix + "mlp.w2.weight"));
  }
  return rms_norm(x, weights_.at("vision.norm.weight"));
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
  torch::Tensor patches =
      pixels.reshape({pixels.size(0), patch_area}).to(options_);
  const auto dims = grid.accessor<int64_t, 2>();
  std::vector<std::pair<int64_t, int64_t>> grids;
  grids.reserve(static_cast<size_t>(grid.size(0)));
  int64_t total_patches = 0;
  for (int64_t i = 0; i < grid.size(0); ++i) {
    const int64_t n_h = dims[i][grid.size(1) - 2];
    const int64_t n_w = dims[i][grid.size(1) - 1];
    CHECK_GT(n_h, 0);
    CHECK_GT(n_w, 0);
    grids.emplace_back(n_h, n_w);
    total_patches += n_h * n_w;
  }
  CHECK_EQ(total_patches, patches.size(0)) << "Image grid/patch count mismatch";

  // 1. Run packed ViT over all images in one pass.
  torch::Tensor vit_out = vision_forward_batch(patches, grids);

  // 2. Spatial downsample (ratio x ratio) per image, then batch aligner MLP
  //    across all images in one GEMM pair.
  const int64_t ratio = args_.mm_downsample_ratio();
  const int64_t hidden = args_.mm_hidden_size();
  std::vector<torch::Tensor> unfolded_list;
  std::vector<std::pair<int64_t, int64_t>> out_hw;
  unfolded_list.reserve(grids.size());
  out_hw.reserve(grids.size());
  int64_t patch_offset = 0;
  for (const auto& [n_h, n_w] : grids) {
    const int64_t n_patches = n_h * n_w;
    const int64_t h = util::ceil_div(n_h, ratio);
    const int64_t w = util::ceil_div(n_w, ratio);
    torch::Tensor feat = vit_out.narrow(0, patch_offset, n_patches)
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

  // 3. Vectorized row-pair interleave + start/newline/end markers per image.
  torch::Tensor special_tokens = torch::stack({weights_.at("image_start"),
                                               weights_.at("image_newline"),
                                               weights_.at("image_end")},
                                              /*dim=*/0);
  std::vector<torch::Tensor> embeddings;
  embeddings.reserve(grids.size());
  int64_t feat_offset = 0;
  for (const auto& [h, w] : out_hw) {
    const int64_t count = h * w;
    torch::Tensor combined =
        torch::cat({aligned_all.narrow(0, feat_offset, count), special_tokens},
                   /*dim=*/0);
    torch::Tensor idx = get_interleave_indices(h, w);
    embeddings.emplace_back(combined.index_select(/*dim=*/0, idx));
    feat_offset += count;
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
