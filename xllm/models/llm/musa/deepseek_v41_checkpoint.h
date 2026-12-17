/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/framework/state_dict/state_dict.h"

namespace xllm {

// Reads original mapped Safetensors, not a converted checkpoint. The caller
// retains the StateDict/mmap lifetime through model construction. CPU math
// here is offline weight loading; no model forward uses this decoder.
class DeepseekV41Checkpoint final {
 public:
  DeepseekV41Checkpoint(const std::vector<std::unique_ptr<StateDict>>& shards,
                        torch::TensorOptions options,
                        int64_t tp_rank,
                        int64_t tp_size)
      : shards_(shards),
        options_(std::move(options)),
        tp_rank_(tp_rank),
        tp_size_(tp_size) {
    CHECK(!shards_.empty());
    CHECK_GT(tp_size_, 0);
    CHECK_GE(tp_rank_, 0);
    CHECK_LT(tp_rank_, tp_size_);
    CHECK(options_.device().type() == torch::kPrivateUse1);
    CHECK(options_.dtype().toScalarType() == torch::kBFloat16);
  }

  torch::Tensor tensor(const std::string& name) const {
    for (const auto& shard : shards_) {
      torch::Tensor value = shard->get_tensor(name);
      if (value.defined()) {
        return value;
      }
    }
    LOG(FATAL) << "Required original V4.1 checkpoint tensor missing: " << name;
    return {};
  }

  bool has(const std::string& name) const {
    for (const auto& shard : shards_) {
      if (shard->has(name)) {
        return true;
      }
    }
    return false;
  }

  torch::Tensor copy(const std::string& name,
                     torch::ScalarType dtype,
                     std::optional<int64_t> shard_dim = std::nullopt) const {
    return shard(tensor(name), shard_dim)
        .to(options_.dtype(dtype))
        .contiguous();
  }

  torch::Tensor dense(const std::string& prefix,
                      std::optional<int64_t> shard_dim = std::nullopt) const {
    // Match the Python loader: original whole-matrix block scales first,
    // then TP slicing. Do not rebase scale blocks after a partial TP slice.
    const torch::Tensor decoded =
        dequant_fp8(tensor(prefix + ".weight"), tensor(prefix + ".scale"));
    return shard(decoded, shard_dim).to(options_).contiguous();
  }

  // Preserve the checkpoint FP8 representation. Slice weights and block scales
  // together on the CPU, before any device allocation or dequantization.
  std::pair<torch::Tensor, torch::Tensor> dense_fp8(
      const std::string& prefix,
      std::optional<int64_t> shard_dim = std::nullopt) const {
    auto [weight, scale] = prepare_dense_fp8(tensor(prefix + ".weight"),
                                             tensor(prefix + ".scale"),
                                             tp_rank_,
                                             tp_size_,
                                             shard_dim);
    return {weight.to(options_.dtype(torch::kFloat8_e4m3fn)).contiguous(),
            scale.to(options_.dtype(torch::kFloat32)).contiguous()};
  }

  static std::pair<torch::Tensor, torch::Tensor> prepare_dense_fp8(
      torch::Tensor weight,
      torch::Tensor scale,
      int64_t rank,
      int64_t size,
      std::optional<int64_t> shard_dim) {
    CHECK(weight.device().is_cpu() && scale.device().is_cpu());
    CHECK_EQ(weight.dim(), 2);
    CHECK_EQ(scale.dim(), 2);
    CHECK(weight.scalar_type() == torch::kUInt8 ||
          weight.scalar_type() == torch::kFloat8_e4m3fn);
    CHECK_EQ(scale.element_size(), 1);
    CHECK_EQ(weight.size(0) % 32, 0);
    CHECK_EQ(weight.size(1) % 32, 0);
    CHECK_EQ(scale.size(0), weight.size(0) / 32);
    CHECK_EQ(scale.size(1), weight.size(1) / 32);
    CHECK_GT(size, 0);
    CHECK_GE(rank, 0);
    CHECK_LT(rank, size);
    if (shard_dim.has_value()) {
      const int64_t dim = shard_dim.value();
      CHECK(dim == 0 || dim == 1);
      CHECK_EQ(weight.size(dim) % size, 0);
      const int64_t width = weight.size(dim) / size;
      CHECK_EQ(width % 32, 0) << "FP8 TP slice must preserve block boundaries";
      weight = weight.narrow(dim, rank * width, width);
      scale = scale.narrow(dim, rank * width / 32, width / 32);
    }
    const torch::Tensor bytes =
        scale.contiguous().view(torch::kUInt8).to(torch::kInt32);
    CHECK(!bytes.eq(255).any().item<bool>()) << "UE8M0 scale 255 is NaN";
    const torch::Tensor bits = torch::where(
        bytes.eq(0), 0x00400000, torch::bitwise_left_shift(bytes, 23));
    return {weight.contiguous().view(torch::kFloat8_e4m3fn),
            bits.contiguous().view(torch::kFloat32)};
  }

  std::pair<torch::Tensor, torch::Tensor> experts(const std::string& prefix,
                                                  const std::string& projection,
                                                  int64_t first,
                                                  int64_t count) const {
    CHECK_GE(first, 0);
    CHECK_GT(count, 0);
    const std::string initial =
        prefix + "." + std::to_string(first) + "." + projection;
    const torch::Tensor first_weight = tensor(initial + ".weight");
    const torch::Tensor first_scale = tensor(initial + ".scale");
    CHECK_EQ(first_weight.dim(), 2);
    CHECK_EQ(first_scale.dim(), 2);
    CHECK_EQ(first_weight.element_size(), 1);
    CHECK_EQ(first_scale.element_size(), 1);
    CHECK_EQ(first_scale.size(0), first_weight.size(0));
    CHECK_EQ(first_scale.size(1) * 16, first_weight.size(1));
    const torch::Tensor weights =
        torch::empty({count, first_weight.size(0), first_weight.size(1)},
                     options_.dtype(torch::kUInt8));
    const torch::Tensor scales =
        torch::empty({count, first_scale.size(0), first_scale.size(1)},
                     options_.dtype(torch::kUInt8));
    for (int64_t index = 0; index < count; ++index) {
      const std::string key =
          prefix + "." + std::to_string(first + index) + "." + projection;
      const torch::Tensor weight = tensor(key + ".weight");
      const torch::Tensor scale = tensor(key + ".scale");
      CHECK_EQ(weight.sizes(), first_weight.sizes());
      CHECK_EQ(scale.sizes(), first_scale.sizes());
      CHECK_EQ(weight.element_size(), 1);
      CHECK_EQ(scale.element_size(), 1);
      // One direct H2D per slice. Never expand the full EP expert set to BF16
      // or materialize a second GPU stack with cat/stack during loading.
      weights.select(0, index).copy_(weight.view(torch::kUInt8));
      scales.select(0, index).copy_(scale.view(torch::kUInt8));
    }
    return {weights, scales};
  }

  // Lossless MXFP4 UE8M0 scale factorization for MP31 MATE FP4FP8 & M32 tail:
  // Given raw UE8M0 scale bytes [N, G] (real scale = 2^(e - 127)):
  //   epilogue[n]     = 2^(row_max_e[n] - 127) / 64 = 2^(row_max_e[n] - 133) (FP32)
  //   residual[n, g]  = e[n, g] - row_max_e[n] + 133 (UE8M0 uint8 in [119..133])
  // Exact reconstruction: 2^(e - 127) == epilogue[n] * 2^(residual[n, g] - 127).
  static std::pair<torch::Tensor, torch::Tensor> factor_fp4_scales_2d(
      const torch::Tensor& raw_scale) {
    CHECK(raw_scale.defined() && raw_scale.device().is_cpu());
    CHECK_EQ(raw_scale.dim(), 2);
    CHECK_EQ(raw_scale.element_size(), 1);
    const torch::Tensor u8 = raw_scale.contiguous().view(torch::kUInt8);
    const int64_t rows = u8.size(0);
    const int64_t groups = u8.size(1);
    const uint8_t* src = u8.data_ptr<uint8_t>();

    torch::Tensor residual = torch::empty(
        {rows, groups}, torch::TensorOptions().dtype(torch::kUInt8));
    torch::Tensor epilogue =
        torch::empty({rows}, torch::TensorOptions().dtype(torch::kFloat32));
    uint8_t* res_ptr = residual.data_ptr<uint8_t>();
    float* epi_ptr = epilogue.data_ptr<float>();

    for (int64_t r = 0; r < rows; ++r) {
      const uint8_t* row_src = src + r * groups;
      uint8_t* row_res = res_ptr + r * groups;
      uint8_t row_max = 0;
      uint8_t row_min = 255;
      for (int64_t g = 0; g < groups; ++g) {
        const uint8_t v = row_src[g];
        CHECK(v != 0 && v != 255)
            << "Invalid UE8M0 FP4 scale byte " << static_cast<int>(v)
            << " at row=" << r << " group=" << g;
        if (v > row_max) row_max = v;
        if (v < row_min) row_min = v;
      }
      const int32_t span =
          static_cast<int32_t>(row_max) - static_cast<int32_t>(row_min);
      CHECK_LE(span, 14)
          << "FP4 row scale exponent span exceeds lossless [-8,+6] window: "
          << span << " (min=" << static_cast<int>(row_min)
          << ", max=" << static_cast<int>(row_max) << ")";
      epi_ptr[r] = std::ldexp(1.0f, static_cast<int>(row_max) - 133);
      const int32_t offset = 133 - static_cast<int32_t>(row_max);
      for (int64_t g = 0; g < groups; ++g) {
        const int32_t res_v = static_cast<int32_t>(row_src[g]) + offset;
        CHECK(res_v >= 119 && res_v <= 133)
            << "Factored FP4 residual out of [119..133]: " << res_v;
        row_res[g] = static_cast<uint8_t>(res_v);
      }
    }
    return {residual, epilogue};
  }

  // Load official MXFP4 E2M1 experts with load-time scale factorization into
  // {packed_int8 [count, combined_rows, K/2], residual_u8 [count, combined_rows, K/32],
  //  epilogue_f32 [count, combined_rows]}.
  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fp4_experts(
      const std::string& prefix,
      const std::vector<std::string>& projections,
      int64_t first,
      int64_t count) const {
    CHECK_GE(first, 0);
    CHECK_GT(count, 0);
    CHECK(!projections.empty());
    CHECK_LE(projections.size(), 2u);
    const std::string initial =
        prefix + "." + std::to_string(first) + "." + projections.front();
    const torch::Tensor first_weight = tensor(initial + ".weight");
    const torch::Tensor first_scale = tensor(initial + ".scale");
    CHECK_EQ(first_weight.dim(), 2);
    CHECK_EQ(first_scale.dim(), 2);
    CHECK_EQ(first_weight.element_size(), 1);
    CHECK_EQ(first_scale.element_size(), 1);
    CHECK_EQ(first_scale.size(0), first_weight.size(0));
    CHECK_EQ(first_scale.size(1) * 16, first_weight.size(1));
    const int64_t rows = first_weight.size(0);
    const int64_t combined_rows =
        rows * static_cast<int64_t>(projections.size());
    torch::Tensor weights =
        torch::empty({count, combined_rows, first_weight.size(1)},
                     options_.dtype(torch::kInt8));
    torch::Tensor residuals =
        torch::empty({count, combined_rows, first_scale.size(1)},
                     options_.dtype(torch::kUInt8));
    torch::Tensor epilogues =
        torch::empty({count, combined_rows}, options_.dtype(torch::kFloat32));
    for (int64_t index = 0; index < count; ++index) {
      for (size_t projection = 0; projection < projections.size(); ++projection) {
        const std::string key = prefix + "." + std::to_string(first + index) +
                                "." + projections[projection];
        const torch::Tensor weight = tensor(key + ".weight");
        const torch::Tensor scale = tensor(key + ".scale");
        CHECK_EQ(weight.sizes(), first_weight.sizes());
        CHECK_EQ(scale.sizes(), first_scale.sizes());
        CHECK_EQ(weight.element_size(), 1);
        CHECK_EQ(scale.element_size(), 1);
        auto [res_cpu, epi_cpu] = factor_fp4_scales_2d(scale);
        const int64_t start = static_cast<int64_t>(projection) * rows;
        weights.select(0, index)
            .narrow(0, start, rows)
            .copy_(weight.contiguous().view(torch::kInt8));
        residuals.select(0, index).narrow(0, start, rows).copy_(res_cpu);
        epilogues.select(0, index).narrow(0, start, rows).copy_(epi_cpu);
      }
    }
    return {weights, residuals, epilogues};
  }

  std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> fp4_experts_strided(
      const std::string& prefix,
      const std::vector<std::string>& projections,
      int64_t rank,
      int64_t world,
      int64_t count) const {
    CHECK_GE(rank, 0);
    CHECK_GT(world, 0);
    CHECK_LT(rank, world);
    CHECK_GT(count, 0);
    CHECK(!projections.empty());
    CHECK_LE(projections.size(), 2u);
    const std::string initial =
        prefix + "." + std::to_string(rank) + "." + projections.front();
    const torch::Tensor first_weight = tensor(initial + ".weight");
    const torch::Tensor first_scale = tensor(initial + ".scale");
    CHECK_EQ(first_weight.dim(), 2);
    CHECK_EQ(first_scale.dim(), 2);
    CHECK_EQ(first_weight.element_size(), 1);
    CHECK_EQ(first_scale.element_size(), 1);
    CHECK_EQ(first_scale.size(0), first_weight.size(0));
    CHECK_EQ(first_scale.size(1) * 16, first_weight.size(1));
    const int64_t rows = first_weight.size(0);
    const int64_t combined_rows =
        rows * static_cast<int64_t>(projections.size());
    torch::Tensor weights =
        torch::empty({count, combined_rows, first_weight.size(1)},
                     options_.dtype(torch::kInt8));
    torch::Tensor residuals =
        torch::empty({count, combined_rows, first_scale.size(1)},
                     options_.dtype(torch::kUInt8));
    torch::Tensor epilogues =
        torch::empty({count, combined_rows}, options_.dtype(torch::kFloat32));
    for (int64_t index = 0; index < count; ++index) {
      const int64_t orig_expert = index * world + rank;
      for (size_t projection = 0; projection < projections.size(); ++projection) {
        const std::string key = prefix + "." + std::to_string(orig_expert) +
                                "." + projections[projection];
        const torch::Tensor weight = tensor(key + ".weight");
        const torch::Tensor scale = tensor(key + ".scale");
        CHECK_EQ(weight.sizes(), first_weight.sizes());
        CHECK_EQ(scale.sizes(), first_scale.sizes());
        CHECK_EQ(weight.element_size(), 1);
        CHECK_EQ(scale.element_size(), 1);
        auto [res_cpu, epi_cpu] = factor_fp4_scales_2d(scale);
        const int64_t start = static_cast<int64_t>(projection) * rows;
        weights.select(0, index)
            .narrow(0, start, rows)
            .copy_(weight.contiguous().view(torch::kInt8));
        residuals.select(0, index).narrow(0, start, rows).copy_(res_cpu);
        epilogues.select(0, index).narrow(0, start, rows).copy_(epi_cpu);
      }
    }
    return {weights, residuals, epilogues};
  }

  // The official mt checkpoint is signed INT4/group128, with ordinary F32
  // scales. It is not the original E2M1/group32 tensor or UE8M0 scale bytes.
  // Concatenate gate/up directly into the final GPU allocation while loading,
  // avoiding retention of a second complete routed-expert weight set.
  std::pair<torch::Tensor, torch::Tensor> int4_experts(
      const std::string& prefix,
      const std::vector<std::string>& projections,
      int64_t first,
      int64_t count) const {
    CHECK_GE(first, 0);
    CHECK_GT(count, 0);
    CHECK(!projections.empty());
    CHECK_LE(projections.size(), 2);
    const std::string initial =
        prefix + "." + std::to_string(first) + "." + projections.front();
    const torch::Tensor first_weight = tensor(initial + ".weight");
    const torch::Tensor first_scale = tensor(initial + ".weight_scale_inv");
    CHECK_EQ(first_weight.scalar_type(), torch::kInt8);
    CHECK_EQ(first_scale.scalar_type(), torch::kFloat32);
    CHECK_EQ(first_weight.dim(), 2);
    CHECK_EQ(first_scale.dim(), 2);
    CHECK_EQ(first_scale.size(0), first_weight.size(0));
    CHECK_EQ(first_scale.size(1) * 64, first_weight.size(1));
    const int64_t rows = first_weight.size(0);
    const int64_t combined_rows =
        rows * static_cast<int64_t>(projections.size());
    torch::Tensor weights =
        torch::empty({count, combined_rows, first_weight.size(1)},
                     options_.dtype(torch::kInt8));
    torch::Tensor scales =
        torch::empty({count, combined_rows, first_scale.size(1)},
                     options_.dtype(torch::kBFloat16));
    for (int64_t index = 0; index < count; ++index) {
      for (size_t projection = 0; projection < projections.size();
           ++projection) {
        const std::string key = prefix + "." + std::to_string(first + index) +
                                "." + projections[projection];
        const torch::Tensor weight = tensor(key + ".weight");
        const torch::Tensor scale = tensor(key + ".weight_scale_inv");
        CHECK_EQ(weight.scalar_type(), torch::kInt8);
        CHECK_EQ(scale.scalar_type(), torch::kFloat32);
        CHECK_EQ(weight.sizes(), first_weight.sizes());
        CHECK_EQ(scale.sizes(), first_scale.sizes());
        const int64_t start = static_cast<int64_t>(projection) * rows;
        weights.select(0, index).narrow(0, start, rows).copy_(weight);
        scales.select(0, index).narrow(0, start, rows).copy_(scale);
      }
    }
    return {weights, scales};
  }

  std::pair<torch::Tensor, torch::Tensor> int4_experts_strided(
      const std::string& prefix,
      const std::vector<std::string>& projections,
      int64_t rank,
      int64_t world,
      int64_t count) const {
    CHECK_GE(rank, 0);
    CHECK_GT(world, 0);
    CHECK_LT(rank, world);
    CHECK_GT(count, 0);
    CHECK(!projections.empty());
    CHECK_LE(projections.size(), 2);
    const std::string initial =
        prefix + "." + std::to_string(rank) + "." + projections.front();
    const torch::Tensor first_weight = tensor(initial + ".weight");
    const torch::Tensor first_scale = tensor(initial + ".weight_scale_inv");
    CHECK_EQ(first_weight.scalar_type(), torch::kInt8);
    CHECK_EQ(first_scale.scalar_type(), torch::kFloat32);
    const int64_t rows = first_weight.size(0);
    const int64_t combined_rows =
        rows * static_cast<int64_t>(projections.size());
    torch::Tensor weights =
        torch::empty({count, combined_rows, first_weight.size(1)},
                     options_.dtype(torch::kInt8));
    torch::Tensor scales =
        torch::empty({count, combined_rows, first_scale.size(1)},
                     options_.dtype(torch::kBFloat16));
    for (int64_t index = 0; index < count; ++index) {
      const int64_t orig_expert = index * world + rank;
      for (size_t projection = 0; projection < projections.size();
           ++projection) {
        const std::string key = prefix + "." + std::to_string(orig_expert) +
                                "." + projections[projection];
        const torch::Tensor weight = tensor(key + ".weight");
        const torch::Tensor scale = tensor(key + ".weight_scale_inv");
        const int64_t start = static_cast<int64_t>(projection) * rows;
        weights.select(0, index).narrow(0, start, rows).copy_(weight);
        scales.select(0, index).narrow(0, start, rows).copy_(scale);
      }
    }
    return {weights, scales};
  }

  // W6A: Strided EP x TP INT4 expert loader (slices w1/w3 rows or w2 K-cols by 256-aligned inter_len).
  std::pair<torch::Tensor, torch::Tensor> int4_experts_strided_tp(
      const std::string& prefix,
      const std::vector<std::string>& projections,
      int64_t ep_group_id,
      int64_t ep_groups,
      int64_t count,
      int64_t inter_offset,
      int64_t inter_len,
      bool is_down) const {
    CHECK_GE(ep_group_id, 0);
    CHECK_GT(ep_groups, 0);
    CHECK_LT(ep_group_id, ep_groups);
    CHECK_GT(count, 0);
    CHECK_EQ(inter_offset % 256, 0);
    CHECK_EQ(inter_len % 256, 0);
    const std::string initial =
        prefix + "." + std::to_string(ep_group_id) + "." + projections.front();
    const torch::Tensor first_weight = tensor(initial + ".weight");
    const torch::Tensor first_scale = tensor(initial + ".weight_scale_inv");
    CHECK_EQ(first_weight.scalar_type(), torch::kInt8);
    CHECK_EQ(first_scale.scalar_type(), torch::kFloat32);
    if (!is_down) {
      CHECK_EQ(projections.size(), 2u);
      CHECK_LE(inter_offset + inter_len, first_weight.size(0));
      torch::Tensor weights =
          torch::empty({count, inter_len * 2, first_weight.size(1)},
                       options_.dtype(torch::kInt8));
      torch::Tensor scales =
          torch::empty({count, inter_len * 2, first_scale.size(1)},
                       options_.dtype(torch::kBFloat16));
      for (int64_t index = 0; index < count; ++index) {
        const int64_t orig_expert = index * ep_groups + ep_group_id;
        for (size_t p = 0; p < 2; ++p) {
          const std::string key = prefix + "." + std::to_string(orig_expert) +
                                  "." + projections[p];
          const torch::Tensor w =
              tensor(key + ".weight").narrow(0, inter_offset, inter_len);
          const torch::Tensor sc =
              tensor(key + ".weight_scale_inv").narrow(0, inter_offset, inter_len);
          const int64_t dst_off = static_cast<int64_t>(p) * inter_len;
          weights.select(0, index).narrow(0, dst_off, inter_len).copy_(w);
          scales.select(0, index).narrow(0, dst_off, inter_len).copy_(sc);
        }
      }
      return {weights, scales};
    } else {
      CHECK_EQ(projections.size(), 1u);
      const int64_t col_off = inter_offset / 2;
      const int64_t col_len = inter_len / 2;
      const int64_t sc_off = inter_offset / 128;
      const int64_t sc_len = inter_len / 128;
      CHECK_LE(col_off + col_len, first_weight.size(1));
      CHECK_LE(sc_off + sc_len, first_scale.size(1));
      torch::Tensor weights =
          torch::empty({count, first_weight.size(0), col_len},
                       options_.dtype(torch::kInt8));
      torch::Tensor scales =
          torch::empty({count, first_scale.size(0), sc_len},
                       options_.dtype(torch::kBFloat16));
      for (int64_t index = 0; index < count; ++index) {
        const int64_t orig_expert = index * ep_groups + ep_group_id;
        const std::string key = prefix + "." + std::to_string(orig_expert) +
                                "." + projections[0];
        const torch::Tensor w =
            tensor(key + ".weight").narrow(1, col_off, col_len);
        const torch::Tensor sc =
            tensor(key + ".weight_scale_inv").narrow(1, sc_off, sc_len);
        weights.select(0, index).copy_(w);
        scales.select(0, index).copy_(sc);
      }
      return {weights, scales};
    }
  }

  double int4_input_scale_strided(const std::string& prefix,
                                  const std::vector<std::string>& projections,
                                  int64_t rank,
                                  int64_t world,
                                  int64_t count) const {
    CHECK_GE(rank, 0);
    CHECK_GT(world, 0);
    CHECK_LT(rank, world);
    CHECK_GT(count, 0);
    double maximum = 0.0;
    for (int64_t index = 0; index < count; ++index) {
      const int64_t orig_expert = index * world + rank;
      for (const std::string& projection : projections) {
        const torch::Tensor scale =
            tensor(prefix + "." + std::to_string(orig_expert) + "." +
                   projection + ".input_scale");
        const double value = scale.item<double>();
        if (value > maximum) maximum = value;
      }
    }
    return maximum;
  }

  // SGLang MusaW4AFP8Backend reduces checkpoint input scales over the
  // local expert partition after loading. These CPU reads happen once;
  // no online model activation or routing is copied to the host.
  double int4_input_scale(const std::string& prefix,
                          const std::vector<std::string>& projections,
                          int64_t first,
                          int64_t count) const {
    CHECK_GE(first, 0);
    CHECK_GT(count, 0);
    CHECK(!projections.empty());
    double maximum = 0.0;
    for (int64_t index = first; index < first + count; ++index) {
      for (const std::string& projection : projections) {
        const torch::Tensor scale =
            tensor(prefix + "." + std::to_string(index) + "." + projection +
                   ".input_scale");
        CHECK(scale.device().is_cpu());
        CHECK_EQ(scale.scalar_type(), torch::kBFloat16);
        CHECK_EQ(scale.numel(), 1);
        const double value = scale.item<double>();
        CHECK(std::isfinite(value) && value > 0.0);
        maximum = std::max(maximum, value);
      }
    }
    return maximum;
  }

  static torch::Tensor dequant_fp8(const torch::Tensor& weight,
                                   const torch::Tensor& scale) {
    CHECK(weight.defined() && scale.defined());
    CHECK(weight.device().is_cpu() && scale.device().is_cpu());
    CHECK_EQ(weight.dim(), 2);
    CHECK_EQ(scale.dim(), 2);
    CHECK_EQ(weight.element_size(), 1);
    CHECK_EQ(scale.element_size(), 1);
    CHECK(weight.scalar_type() == torch::kUInt8 ||
          weight.scalar_type() == torch::kFloat8_e4m3fn);
    CHECK_EQ(scale.size(0), (weight.size(0) + 31) / 32);
    CHECK_EQ(scale.size(1), (weight.size(1) + 31) / 32);
    const torch::Tensor bytes = scale.view(torch::kUInt8).to(torch::kInt32);
    CHECK(!bytes.eq(255).any().item<bool>()) << "UE8M0 scale 255 is NaN";
    const torch::Tensor bits = torch::where(
        bytes.eq(0), 0x00400000, torch::bitwise_left_shift(bytes, 23));
    const torch::Tensor values =
        weight.contiguous().view(torch::kFloat8_e4m3fn).to(torch::kFloat32);
    const torch::Tensor factors = bits.contiguous()
                                      .view(torch::kFloat32)
                                      .repeat_interleave(32, 0)
                                      .repeat_interleave(32, 1)
                                      .narrow(0, 0, weight.size(0))
                                      .narrow(1, 0, weight.size(1));
    return (values * factors).to(torch::kBFloat16);
  }

 private:
  torch::Tensor shard(const torch::Tensor& value,
                      const std::optional<int64_t>& dim) const {
    if (!dim.has_value() || tp_size_ == 1) {
      return value;
    }
    CHECK_GE(dim.value(), 0);
    CHECK_LT(dim.value(), value.dim());
    CHECK_EQ(value.size(dim.value()) % tp_size_, 0);
    const int64_t width = value.size(dim.value()) / tp_size_;
    return value.narrow(dim.value(), tp_rank_ * width, width);
  }

  const std::vector<std::unique_ptr<StateDict>>& shards_;
  torch::TensorOptions options_;
  int64_t tp_rank_;
  int64_t tp_size_;
};

}  // namespace xllm
