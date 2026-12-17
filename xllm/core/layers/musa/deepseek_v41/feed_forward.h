/* Copyright 2026 The xLLM Authors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
==============================================================================*/
#pragma once

#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <glog/logging.h>
#include <c10/core/DeviceGuard.h>
#include <torch/torch.h>
#include <torch/utils.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_dense_block32.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/util/env_var.h"

namespace xllm::layer {

// The main stream supplies immutable inputs before the fork and waits for the
// side result before consumption. Retain storage on cross-stream uses.
class DeepseekV41VerifyOverlap final {
 public:
  explicit DeepseekV41VerifyOverlap(const torch::Device& device)
      : side_(c10::musa::getStreamFromPool(/*isHighPriority=*/false,
                                           device.index())
                  .unwrap()),
        input_ready_(device.type()),
        side_ready_(device.type()) {
    CHECK(device.is_privateuseone());
  }

  bool can_fork() const { return main_stream() != side_; }

  template <typename Forward>
  torch::Tensor launch(const torch::Tensor& input, Forward&& forward) {
    const c10::Stream main = main_stream();
    CHECK(main != side_);
    input_ready_.record(main);
    input_ready_.block(side_);
    const c10::impl::VirtualGuardImpl impl(side_.device_type());
    impl.recordDataPtrOnStream(input.storage().data_ptr(), side_);
    c10::StreamGuard guard(side_);
    torch::Tensor value = std::forward<Forward>(forward)();
    side_ready_.record(side_);
    return value;
  }

  void join(const torch::Tensor& value) {
    const c10::Stream main = main_stream();
    side_ready_.block(main);
    const c10::impl::VirtualGuardImpl impl(main.device_type());
    impl.recordDataPtrOnStream(value.storage().data_ptr(), main);
  }

 private:
  c10::Stream main_stream() const {
    return c10::musa::getCurrentMUSAStream(side_.device_index()).unwrap();
  }

  c10::Stream side_;
  c10::Event input_ready_;
  c10::Event side_ready_;
};

// Native dense projection: the default uses an exact BF16 weight carrier and
// activation QDQ. Explicit FP8 weights/scales select offline-compiled kernels.
class DeepseekV41Dense final {
 public:
  DeepseekV41Dense(torch::Tensor weight,
                   bool original_fp8_activation,
                   bool verify_skinny_projection = false,
                   torch::Tensor fp8_scale = {},
                   std::string prequant_directory = {})
      : weight_(std::move(weight)),
        original_fp8_activation_(original_fp8_activation),
        verify_skinny_projection_(verify_skinny_projection),
        fp8_scale_(std::move(fp8_scale)),
        prequant_directory_(std::move(prequant_directory)) {
    CHECK(weight_.defined());
    CHECK(weight_.device().type() == torch::kPrivateUse1);
    CHECK_EQ(weight_.scalar_type(),
             fp8_scale_.defined() ? torch::kFloat8_e4m3fn : torch::kBFloat16);
    CHECK_EQ(weight_.dim(), 2);
    CHECK_GT(weight_.size(0), 0);
    CHECK_GT(weight_.size(1), 0);
    CHECK(!original_fp8_activation_ || weight_.size(1) % 32 == 0);
    static const bool w5w_prefill_bf16_ctor = []() {
      const char* e = std::getenv("XLLM_DSV41_W5W_PREFILL_BF16_DENSE");
      return !(e && e[0] == '0');
    }();
    if (fp8_scale_.defined()) {
      CHECK(original_fp8_activation_);
      CHECK(!prequant_directory_.empty() || w5w_prefill_bf16_ctor);
      CHECK(weight_.is_contiguous() && fp8_scale_.is_contiguous());
      CHECK_EQ(fp8_scale_.device(), weight_.device());
      CHECK_EQ(fp8_scale_.scalar_type(), torch::kFloat32);
      CHECK_EQ(
          fp8_scale_.sizes(),
          torch::IntArrayRef({weight_.size(0) / 32, weight_.size(1) / 32}));
      CHECK_EQ(weight_.size(0) % 32, 0);
      CHECK_EQ(weight_.size(1) % 32, 0);
    } else {
      CHECK(prequant_directory_.empty());
    }
    const bool enable_mate = mate_mubin_enabled();
    static const std::string decode_prequant_dir = []() {
      const char* p = std::getenv("XLLM_DSV41_DECODE_PREQUANT_DIR");
      return (p != nullptr && p[0] != '\0') ? std::string(p) : std::string();
    }();
    const bool decode_bf16_dense = decode_bf16_dense_enabled();
    if (enable_mate && fp8_scale_.defined() && !prequant_directory_.empty() &&
        kernel::musa::deepseek_v41_dense_mate_available(prequant_directory_)) {
      // Hybrid Wave 2A: optionally preserve 32-block FP8 (or BF16) weights for
      // small-batch decode (rows <= 48) while prefill uses 128-block MATE mubin.
      torch::Tensor orig_w = weight_;
      torch::Tensor orig_s = fp8_scale_;
      auto requantized = kernel::musa::deepseek_v41_dense_mate_requantize(
          weight_, fp8_scale_);
      if (requantized.has_value()) {
        if (decode_bf16_dense) {
          const int64_t n = orig_w.size(0);
          const int64_t k = orig_w.size(1);
          decode_bf16_ =
              (orig_w.to(torch::kFloat32).view({n / 32, 32, k / 32, 32}) *
               orig_s.view({n / 32, 1, k / 32, 1}))
                  .view({n, k})
                  .to(torch::kBFloat16)
                  .contiguous();
        } else if (!decode_prequant_dir.empty()) {
          decode_prequant_dir_ = decode_prequant_dir;
          decode_weight_ = std::move(orig_w);
          decode_scale_ = std::move(orig_s);
        }
        weight_ = std::move(requantized->first);
        fp8_scale_ = std::move(requantized->second);
        mate_active_ = true;
        if (hybrid_mate_dense_prefill_enabled()) {
          LOG_FIRST_N(INFO, 2)
              << "V41_HYBRID_MATE_DENSE_FP8_ACTIVE keep_bf16="
              << decode_bf16_dense
              << " min_rows=" << decode_dense_max_rows();
        }
      }
    }
    if (!mate_active_ && fp8_scale_.defined() &&
        (eager_bf16_dense_enabled() || hybrid_mate_dense_prefill_enabled()) &&
        (reinterpret_cast<uintptr_t>(weight_.data_ptr()) & 15) == 0) {
      c10::DeviceGuard guard(weight_.device());
      weight_ =
          kernel::musa::v13_w5w_dequant_fp8_b32_to_bf16(weight_, fp8_scale_);
      fp8_scale_ = torch::Tensor{};
      prequant_directory_.clear();
      verify_skinny_projection_ = false;
      original_fp8_activation_ =
          util::get_bool_env("XLLM_DSV41_W5W_PREFILL_BF16_QDQ", false);
      LOG_FIRST_N(INFO, 2)
          << "V41_EAGER_BF16_DENSE_DROP_FP8_ACTIVE qdq="
          << original_fp8_activation_;
    }
  }

  static bool hybrid_mate_dense_prefill_enabled() {
    static const bool enabled =
        util::get_bool_env("XLLM_DSV41_HYBRID_MATE_DENSE_PREFILL", false);
    return enabled;
  }

  static bool mate_mubin_enabled() {
    static const bool enabled =
        hybrid_mate_dense_prefill_enabled() ||
        util::get_bool_env("XLLM_DSV41_MATE_MUBIN_ENABLE", true);
    return enabled;
  }

  static bool decode_bf16_dense_enabled() {
    static const bool enabled =
        util::get_bool_env("XLLM_DSV41_DECODE_BF16_DENSE", false) ||
        util::get_bool_env("XLLM_DSV41_HYBRID_MATE_DENSE_KEEP_BF16", false);
    return enabled;
  }

  static int64_t decode_dense_max_rows() {
    static const int64_t v = []() -> int64_t {
      if (const char* p = std::getenv("XLLM_DSV41_HYBRID_MATE_DENSE_MIN_ROWS");
          p != nullptr && p[0] != '\0') {
        return std::stoll(p);
      }
      if (const char* p = std::getenv("XLLM_DSV41_DECODE_DENSE_MAX_ROWS");
          p != nullptr && p[0] != '\0') {
        return std::stoll(p);
      }
      return int64_t{48};
    }();
    return v;
  }

  static bool eager_bf16_dense_enabled() {
    static const bool enabled = []() {
      if (!util::get_bool_env("XLLM_DSV41_EAGER_BF16_DENSE_DROP_FP8", false)) {
        return false;
      }
      const char* w5w = std::getenv("XLLM_DSV41_W5W_PREFILL_BF16_DENSE");
      if (w5w != nullptr && w5w[0] == '0') {
        return false;
      }
      if (mate_mubin_enabled()) {
        return false;
      }
      const int64_t sh_ov =
          util::get_int_env("XLLM_DSV41_W5T_SHARED_OV_MODE", 0);
      const bool any_fp8_decode =
          util::get_bool_env("XLLM_DSV41_DECODE_TP8_FP8_GEMM", false) ||
          util::get_bool_env("XLLM_DSV41_W6M_HW_FP8_ATTN", false) ||
          util::get_bool_env("XLLM_DSV41_W6I_WMMA_FP8_ATTN", false) ||
          util::get_bool_env("XLLM_DSV41_W9G_MUDNN_FP8_ATTN", false) ||
          util::get_int_env("XLLM_DSV41_W5T_TP8_DENSE_BLOCK32", 0) != 0 ||
          util::get_bool_env("XLLM_DSV41_W6R_HW_FP8_QKVA_SK2", false) ||
          sh_ov == 1 || sh_ov == 2 || sh_ov == 4;
      if (any_fp8_decode) {
        LOG(INFO) << "XLLM_DSV41_EAGER_BF16_DENSE_DROP_FP8 disabled because "
                     "an FP8 decode path is enabled";
        return false;
      }
      return true;
    }();
    return enabled;
  }

  void enable_rowwise_fp8_scaled_mm() {
    if (rowwise_fp8_active_ || mate_active_ || fp8_scale_.defined() ||
        !weight_.defined() || weight_.scalar_type() != torch::kBFloat16) {
      return;
    }
    if ((weight_.size(0) % 16) != 0 || (weight_.size(1) % 16) != 0) {
      return;
    }
    c10::DeviceGuard guard(weight_.device());
    n_rows_ = weight_.size(0);
    k_cols_ = weight_.size(1);
    torch::Tensor wf = weight_.to(torch::kFloat32);
    torch::Tensor sc =
        (std::get<0>(wf.abs().max(/*dim=*/1, /*keepdim=*/true)) / 448.0f)
            .clamp_min(1.0e-12f);
    torch::Tensor q =
        (wf / sc).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn).contiguous();
    w_fp8_t_ = q.t();
    w_col_scale_ = sc.t().contiguous();
    weight_ = torch::Tensor{};
    rowwise_fp8_active_ = true;
    LOG_FIRST_N(INFO, 4) << "V41_MK_DENSE_ROWWISE_FP8_READY N=" << n_rows_
                         << " K=" << k_cols_;
  }

  bool rowwise_fp8_active() const { return rowwise_fp8_active_; }

  torch::Tensor forward_rowwise_fp8_prequant(const torch::Tensor& xf,
                                             const torch::Tensor& xs,
                                             int64_t valid_rows) const {
    CHECK(rowwise_fp8_active_);
    torch::DeviceGuard guard(xf.device());
    torch::Tensor out = at::_scaled_mm(
        xf, w_fp8_t_, xs, w_col_scale_,
        std::nullopt, std::nullopt, torch::kBFloat16);
    return (valid_rows < out.size(0)) ? out.narrow(0, 0, valid_rows) : out;
  }

  void reset_bf16_weight(torch::Tensor weight) {
    CHECK(!fp8_scale_.defined());
    CHECK(weight.defined() && weight.is_contiguous());
    CHECK_EQ(weight.scalar_type(), torch::kBFloat16);
    CHECK_EQ(weight.sizes(), weight_.sizes());
    CHECK_EQ(weight.device(), weight_.device());
    weight_ = std::move(weight);
  }

  bool mate_fp8_ready() const { return mate_active_ && fp8_scale_.defined(); }

  torch::Tensor forward_prequant_fp8(const torch::Tensor& quantized,
                                     const torch::Tensor& input_scale) const {
    CHECK(mate_active_ && fp8_scale_.defined());
    return kernel::musa::deepseek_v41_dense_mate_prequant_fp8(
        quantized, input_scale, weight_, fp8_scale_);
  }

  torch::Tensor forward(const torch::Tensor& input) const {
    CHECK(input.defined());
    CHECK_EQ(input.scalar_type(), torch::kBFloat16);
    CHECK_GE(input.dim(), 2);
    if (rowwise_fp8_active_) {
      CHECK_EQ(input.device(), w_fp8_t_.device());
      CHECK_EQ(input.size(-1), k_cols_);
      torch::DeviceGuard guard(input.device());
      std::vector<int64_t> shape = input.sizes().vec();
      shape.back() = n_rows_;
      if (input.numel() == 0) {
        return torch::empty(shape, input.options());
      }
      const torch::Tensor flat = input.reshape({-1, k_cols_});
      const int64_t rows = flat.size(0);
      auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(flat);
      torch::Tensor out = at::_scaled_mm(
          xf, w_fp8_t_, xs, w_col_scale_,
          std::nullopt, std::nullopt, torch::kBFloat16);
      return out.narrow(0, 0, rows).reshape(shape);
    }
    CHECK_EQ(input.device(), weight_.device());
    CHECK_EQ(input.size(-1), weight_.size(1));
    torch::DeviceGuard guard(input.device());
    if (fp8_scale_.defined()) {
      return fp8_forward(input);
    }
    torch::Tensor value = input;
    if (original_fp8_activation_) {
      value =
          std::get<0>(kernel::musa::deepseek_v41_block32_qdq(
                          input.reshape({-1, weight_.size(1)}).contiguous()))
              .reshape(input.sizes());
    }
    return project(value, weight_, verify_skinny_projection_);
  }

  static torch::Tensor project(const torch::Tensor& input,
                               const torch::Tensor& weight,
                               bool verify_skinny_projection) {
    static const bool w5p_gemv =
        util::get_bool_env("XLLM_DSV41_W5P_FAST_GEMV", false);
    if (w5p_gemv && input.scalar_type() == torch::kBFloat16 &&
        weight.scalar_type() == torch::kBFloat16 &&
        (weight.size(1) % 8) == 0 && weight.size(0) <= 8192) {
      const int64_t hidden = weight.size(1);
      const int64_t rows = input.numel() / hidden;
      if (rows > 0 && rows <= 6) {
        std::vector<int64_t> shape = input.sizes().vec();
        shape.back() = weight.size(0);
        return kernel::musa::v13_w5p_bf16_gemv_f32(
                   input.reshape({rows, hidden}), weight)
            .reshape(shape);
      }
    }
    if (verify_skinny_projection &&
        kernel::musa::deepseek_v41_q4_projection_supported(input, weight)) {
      return kernel::musa::deepseek_v41_q4_projection(input, weight);
    }
    return torch::linear(input, weight);
  }

  const torch::Tensor& weight() const { return weight_; }
  bool has_fp8_scale() const { return fp8_scale_.defined(); }

  // Wave 5D-7 (Claude R33): Shared-expert quant128 reuse helpers
  bool mate_active() const { return mate_active_; }
  const std::string& prequant_directory() const {
    return prequant_directory_;
  }
  torch::Tensor fp8_forward_mate_quantized(
      const torch::Tensor& quantized,
      const torch::Tensor& input_scale) const {
    CHECK(mate_active_);
    return kernel::musa::deepseek_v41_dense_mate_block32_quantized(
        quantized, input_scale, weight_, fp8_scale_, prequant_directory_);
  }

 private:
  torch::Tensor fp8_forward(const torch::Tensor& input) const {
    const int64_t columns = weight_.size(0);
    const int64_t hidden = weight_.size(1);
    std::vector<int64_t> shape = input.sizes().vec();
    shape.back() = columns;
    if (input.numel() == 0) {
      return torch::empty(shape, input.options());
    }
    int64_t splits = columns == 1280 || columns == 512 ? 16 : 8;
    if (hidden == 1280 || hidden == 8192 || hidden == 1024) {
      splits = 4;
    }
    while (hidden % (32 * splits) != 0) {
      splits /= 2;
    }
    const torch::Tensor flat = input.reshape({-1, hidden}).contiguous();
    const int64_t rows = flat.size(0);
    // Small decode/verify runs one graph-compatible projection when the
    // static-shape m-dir export exists. Everything else — larger D-side CED
    // replay and the P-side prefill shapes, which have no m-dirs — runs the
    // shape-generic fused split/reduce AOT pair (inline activation
    // quantization), tiled at the carrier's 512-row limit. An asset tree
    // without a root manifest.json (the legacy static-shape exports) keeps
    // the m-dir tiling below.
    const int64_t max_bf16_rows = decode_dense_max_rows();
    static const bool decode_bf16_skip_qdq =
        util::get_bool_env("XLLM_DSV41_DECODE_BF16_SKIP_QDQ", false);
    if (rows <= max_bf16_rows && decode_bf16_.defined()) {
      torch::Tensor act = flat;
      if (!decode_bf16_skip_qdq) {
        act = std::get<0>(kernel::musa::deepseek_v41_block32_qdq(flat));
      }
      static const bool w5p_gemv =
          util::get_bool_env("XLLM_DSV41_W5P_FAST_GEMV", false);
      if (w5p_gemv && rows > 0 && rows <= 6 && (hidden % 8) == 0 &&
          columns <= 8192 && act.scalar_type() == torch::kBFloat16) {
        return kernel::musa::v13_w5p_bf16_gemv_f32(act, decode_bf16_).reshape(shape);
      }
      return torch::linear(act, decode_bf16_).reshape(shape);
    }
    if (rows <= 48 && decode_weight_.defined() && !decode_prequant_dir_.empty() &&
        kernel::musa::deepseek_v41_dense_prequant_shape_exported(
            rows, columns, hidden, splits, decode_prequant_dir_)) {
      return kernel::musa::deepseek_v41_dense_prequant_block32(
                 flat, decode_weight_, decode_scale_, splits, decode_prequant_dir_)
          .reshape(shape);
    }
    if (!mate_active_ && rows <= 48 && !prequant_directory_.empty() &&
        kernel::musa::deepseek_v41_dense_prequant_shape_exported(
            rows, columns, hidden, splits, prequant_directory_)) {
      return kernel::musa::deepseek_v41_dense_prequant_block32(
                 flat, weight_, fp8_scale_, splits, prequant_directory_)
          .reshape(shape);
    }
    // Round 10: the MATE mubin route — 128-block scales, any row count in
    // one launch, no split-K partials.
    if (mate_active_) {
      return kernel::musa::deepseek_v41_dense_mate_block32(
                 flat, weight_, fp8_scale_, prequant_directory_)
          .reshape(shape);
    }
    // W5W_NO_512_TILE: Pure in-repo .cu BF16 dequant + muBLAS runs all rows in
    // one shot without requiring external dense_prequant_fused .mubin/manifest.
    static const bool w5w_prefill_bf16 = []() {
      const char* e = std::getenv("XLLM_DSV41_W5W_PREFILL_BF16_DENSE");
      return !(e && e[0] == '0');
    }();
    if (w5w_prefill_bf16 &&
        (reinterpret_cast<uintptr_t>(weight_.data_ptr()) & 15) == 0) {
      return kernel::musa::deepseek_v41_dense_block32(
                 flat, weight_, fp8_scale_, prequant_directory_)
          .reshape(shape);
    }
    if (!prequant_directory_.empty() &&
        kernel::musa::deepseek_v41_dense_block32_fused_available(
            prequant_directory_)) {
      constexpr int64_t kFusedTileRows = 512;
      std::vector<torch::Tensor> output;
      output.reserve((rows + kFusedTileRows - 1) / kFusedTileRows);
      for (int64_t start = 0; start < rows; start += kFusedTileRows) {
        output.emplace_back(kernel::musa::deepseek_v41_dense_block32(
            flat.narrow(0, start,
                        std::min<int64_t>(kFusedTileRows, rows - start)),
            weight_,
            fp8_scale_,
            prequant_directory_));
      }
      return torch::cat(output, 0).reshape(shape);
    }
    std::vector<torch::Tensor> output;
    output.reserve((rows + 47) / 48);
    for (int64_t start = 0; start < rows; start += 48) {
      output.emplace_back(kernel::musa::deepseek_v41_dense_prequant_block32(
          flat.narrow(0, start, std::min<int64_t>(48, rows - start)),
          weight_,
          fp8_scale_,
          splits,
          prequant_directory_));
    }
    return torch::cat(output, 0).reshape(shape);
  }

  torch::Tensor weight_;
  bool original_fp8_activation_;
  bool verify_skinny_projection_;
  torch::Tensor fp8_scale_;
  std::string prequant_directory_;
  // Round 10: true when the weights/scales were moved to the MATE 128-block
  // contract at construction (deepseek_v41_dense_mate_requantize).
  bool mate_active_ = false;
  std::string decode_prequant_dir_;
  torch::Tensor decode_weight_;
  torch::Tensor decode_scale_;
  torch::Tensor decode_bf16_;
  bool rowwise_fp8_active_ = false;
  int64_t n_rows_ = 0;
  int64_t k_cols_ = 0;
  torch::Tensor w_fp8_t_;
  torch::Tensor w_col_scale_;
};

// Shared/dense expert with BF16 or explicit FP8 projections. Both paths use
// the same SwiGLU semantics; decoder loading retains tensor ownership.
class DeepseekV41SharedMlp final {
 public:
  DeepseekV41SharedMlp(torch::Tensor gate,
                       torch::Tensor up,
                       torch::Tensor down,
                       double limit,
                       bool original_fp8_activation = false,
                       bool decode_packed_gate_up = false,
                       bool verify_skinny_projection = false,
                       const std::vector<torch::Tensor>& fp8_scales = {},
                       const std::string& prequant_directory = {})
      : gate_(std::move(gate)),
        up_(std::move(up)),
        down_(std::move(down)),
        limit_(limit),
        original_fp8_activation_(original_fp8_activation),
        verify_skinny_projection_(verify_skinny_projection) {
    CHECK(gate_.defined() && up_.defined() && down_.defined());
    CHECK(gate_.device().type() == torch::kPrivateUse1);
    const torch::ScalarType dtype =
        fp8_scales.empty() ? torch::kBFloat16 : torch::kFloat8_e4m3fn;
    CHECK_EQ(gate_.scalar_type(), dtype);
    CHECK_EQ(up_.scalar_type(), dtype);
    CHECK_EQ(down_.scalar_type(), dtype);
    CHECK_EQ(gate_.device(), up_.device());
    CHECK_EQ(gate_.device(), down_.device());
    CHECK_EQ(gate_.dim(), 2);
    CHECK_EQ(up_.sizes(), gate_.sizes());
    CHECK_EQ(down_.dim(), 2);
    CHECK_EQ(down_.size(0), gate_.size(1));
    CHECK_EQ(down_.size(1), gate_.size(0));
    CHECK_GT(gate_.size(0), 0);
    CHECK_GT(gate_.size(1), 0);
    CHECK(!original_fp8_activation_ ||
          (gate_.size(0) % 32 == 0 && gate_.size(1) % 32 == 0));
    CHECK(std::isfinite(limit_) && limit_ > 0.0 && limit_ < 1000000.0);
    if (!fp8_scales.empty()) {
      CHECK_EQ(fp8_scales.size(), 3);
      CHECK(!decode_packed_gate_up)
          << "FP8 shared candidate keeps separate gate/up projections";
      fp8_gate_ = std::make_unique<DeepseekV41Dense>(gate_,
                                                     original_fp8_activation_,
                                                     false,
                                                     fp8_scales[0],
                                                     prequant_directory);
      fp8_up_ = std::make_unique<DeepseekV41Dense>(up_,
                                                   original_fp8_activation_,
                                                   false,
                                                   fp8_scales[1],
                                                   prequant_directory);
      fp8_down_ = std::make_unique<DeepseekV41Dense>(down_,
                                                     original_fp8_activation_,
                                                     false,
                                                     fp8_scales[2],
                                                     prequant_directory);
      if (DeepseekV41Dense::eager_bf16_dense_enabled() ||
          DeepseekV41Dense::hybrid_mate_dense_prefill_enabled()) {
        gate_ = fp8_gate_->weight();
        up_ = fp8_up_->weight();
        down_ = fp8_down_->weight();
      }
    } else {
      CHECK(prequant_directory.empty());
    }
    if (decode_packed_gate_up) {
      packed_gate_up_ = torch::cat({gate_, up_}, 0).contiguous();
    }
  }

  const torch::Tensor& gate_weight() const { return gate_; }
  const torch::Tensor& up_weight() const { return up_; }
  const torch::Tensor& down_weight() const { return down_; }

  void enable_rowwise_fp8_scaled_mm() {
    if (rowwise_fp8_active_ ||
        !gate_.defined() || !up_.defined() || !down_.defined() ||
        gate_.scalar_type() != torch::kBFloat16 ||
        up_.scalar_type() != torch::kBFloat16 ||
        down_.scalar_type() != torch::kBFloat16) {
      return;
    }
    if ((gate_.size(0) % 16) != 0 || (gate_.size(1) % 16) != 0) {
      return;
    }
    c10::DeviceGuard guard(gate_.device());
    k_cols_ = gate_.size(1);
    inter_dim_ = gate_.size(0);
    auto quant_col_fp8 = [](const torch::Tensor& w_bf16) {
      torch::Tensor wf = w_bf16.to(torch::kFloat32);
      torch::Tensor sc =
          (std::get<0>(wf.abs().max(/*dim=*/1, /*keepdim=*/true)) / 448.0f)
              .clamp_min(1.0e-12f);
      torch::Tensor q =
          (wf / sc).clamp(-448.0f, 448.0f).to(torch::kFloat8_e4m3fn).contiguous();
      return std::make_pair(q.t(), sc.t().contiguous());
    };
    torch::Tensor gu = torch::cat({gate_, up_}, 0).contiguous();
    std::tie(gu_fp8_t_, gu_col_scale_) = quant_col_fp8(gu);
    std::tie(dn_fp8_t_, dn_col_scale_) = quant_col_fp8(down_);
    gate_ = torch::Tensor{};
    up_ = torch::Tensor{};
    down_ = torch::Tensor{};
    packed_gate_up_ = torch::Tensor{};
    fp8_gate_.reset();
    fp8_up_.reset();
    fp8_down_.reset();
    rowwise_fp8_active_ = true;
    LOG_FIRST_N(INFO, 2) << "V41_MK_SHARED_ROWWISE_FP8_READY K=" << k_cols_
                         << " inter=" << inter_dim_;
  }

  torch::Tensor forward(const torch::Tensor& input) const {
    CHECK(input.defined());
    CHECK_EQ(input.scalar_type(), torch::kBFloat16);
    CHECK_EQ(input.dim(), 2);
    if (rowwise_fp8_active_) {
      CHECK_EQ(input.device(), gu_fp8_t_.device());
      CHECK_EQ(input.size(1), k_cols_);
      torch::DeviceGuard guard(input.device());
      if (input.size(0) == 0) {
        return torch::empty_like(input);
      }
      const int64_t rows = input.size(0);
      auto [xf, xs] = kernel::musa::v13_mk_bf16_to_rowwise_fp8_pad16(input);
      torch::Tensor gu = at::_scaled_mm(
          xf, gu_fp8_t_, xs, gu_col_scale_,
          std::nullopt, std::nullopt, torch::kBFloat16);
      auto [af, as] = kernel::musa::v13_mk_swiglu_rowwise_fp8_pad16(
          gu, rows, limit_);
      torch::Tensor out = at::_scaled_mm(
          af, dn_fp8_t_, as, dn_col_scale_,
          std::nullopt, std::nullopt, torch::kBFloat16);
      return out.narrow(0, 0, rows);
    }
    CHECK_EQ(input.device(), gate_.device());
    CHECK_EQ(input.size(1), gate_.size(1));
    torch::DeviceGuard guard(input.device());
    if (input.size(0) == 0) {
      return torch::empty_like(input);
    }
    if (fp8_gate_ != nullptr) {
      static const bool shared_fused_swiglu =
          util::get_bool_env("XLLM_DSV41_SHARED_FUSED_SWIGLU", true);
      const int64_t shared_mate_min =
          (DeepseekV41Dense::hybrid_mate_dense_prefill_enabled() &&
           DeepseekV41Dense::decode_bf16_dense_enabled())
              ? DeepseekV41Dense::decode_dense_max_rows()
              : int64_t{48};
      if (shared_fused_swiglu && fp8_gate_->mate_active() &&
          fp8_up_->mate_active() && input.size(0) > shared_mate_min) {
        const torch::Tensor flat = input.contiguous();
        const std::pair<torch::Tensor, torch::Tensor> quantized =
            kernel::musa::deepseek_v41_dense_mate_quantize(
                flat, fp8_gate_->prequant_directory());
        const torch::Tensor gate =
            fp8_gate_->fp8_forward_mate_quantized(quantized.first,
                                                  quantized.second);
        const torch::Tensor up = fp8_up_->fp8_forward_mate_quantized(
            quantized.first, quantized.second);
        const torch::Tensor activation =
            torch::empty({input.size(0), gate_.size(0)}, input.options());
        if (kernel::musa::deepseek_v4_shared_swiglu_pair(gate, up, limit_,
                                                         activation)
                .defined()) {
          return fp8_down_->forward(activation);
        }
      }
      const torch::Tensor g_out = fp8_gate_->forward(input);
      const torch::Tensor u_out = fp8_up_->forward(input);
      const torch::Tensor activation =
          torch::empty({input.size(0), gate_.size(0)}, input.options());
      if (!kernel::musa::deepseek_v4_shared_swiglu_pair(g_out, u_out, limit_, activation).defined()) {
        const torch::Tensor packed = torch::cat({g_out, u_out}, -1);
        kernel::musa::deepseek_v4_shared_swiglu(packed, limit_, activation);
      }
      return fp8_down_->forward(activation);
    }
    const torch::Tensor value = quantize(input);
    if (original_fp8_activation_ && input.size(0) >= 128 &&
        util::get_bool_env("XLLM_DSV41_PREFILL_SHARED_SWIGLU_QDQ", true)) {
      const torch::Tensor gate =
          DeepseekV41Dense::project(value, gate_, verify_skinny_projection_);
      const torch::Tensor up =
          DeepseekV41Dense::project(value, up_, verify_skinny_projection_);
      const torch::Tensor activation =
          kernel::musa::deepseek_v41_shared_swiglu_qdq(gate, up, limit_);
      LOG_FIRST_N(INFO, 4) << "V41_PREFILL_SHARED_SWIGLU_QDQ rows="
                           << gate.size(0) << " columns=" << gate.size(1);
      return torch::linear(activation, down_);
    }
    const torch::Tensor activation =
        torch::empty({input.size(0), gate_.size(0)}, input.options());
    if (packed_gate_up_.defined() && input.size(0) == 1) {
      const torch::Tensor packed = torch::linear(value, packed_gate_up_);
      kernel::musa::deepseek_v4_shared_swiglu(packed, limit_, activation);
    } else {
      const torch::Tensor g_out =
          DeepseekV41Dense::project(value, gate_, verify_skinny_projection_);
      const torch::Tensor u_out =
          DeepseekV41Dense::project(value, up_, verify_skinny_projection_);
      if (!kernel::musa::deepseek_v4_shared_swiglu_pair(g_out, u_out, limit_, activation).defined()) {
        const torch::Tensor packed = torch::cat({g_out, u_out}, -1);
        kernel::musa::deepseek_v4_shared_swiglu(packed, limit_, activation);
      }
    }
    return torch::linear(quantize(activation), down_);
  }

 private:
  torch::Tensor quantize(const torch::Tensor& input) const {
    if (original_fp8_activation_) {
      return std::get<0>(
          kernel::musa::deepseek_v41_block32_qdq(input.contiguous()));
    }
    return input;
  }

  torch::Tensor gate_;
  torch::Tensor up_;
  torch::Tensor packed_gate_up_;
  torch::Tensor down_;
  std::unique_ptr<DeepseekV41Dense> fp8_gate_;
  std::unique_ptr<DeepseekV41Dense> fp8_up_;
  std::unique_ptr<DeepseekV41Dense> fp8_down_;
  double limit_;
  bool original_fp8_activation_;
  bool verify_skinny_projection_;
  bool rowwise_fp8_active_ = false;
  int64_t k_cols_ = 0;
  int64_t inter_dim_ = 0;
  torch::Tensor gu_fp8_t_;
  torch::Tensor gu_col_scale_;
  torch::Tensor dn_fp8_t_;
  torch::Tensor dn_col_scale_;
};

// Small-M original-FP4 routed expert. No Python forward is called here.
// Quantization is selected at construction and applied to ALL three linears.
class DeepseekV41PackedRoutedMlp final {
 public:
  DeepseekV41PackedRoutedMlp(torch::Tensor gate,
                             torch::Tensor gate_scale,
                             torch::Tensor up,
                             torch::Tensor up_scale,
                             torch::Tensor down,
                             torch::Tensor down_scale,
                             double limit,
                             bool block32_quant)
      : weights_{std::move(gate), std::move(up), std::move(down)},
        scales_{std::move(gate_scale),
                std::move(up_scale),
                std::move(down_scale)},
        limit_(limit),
        block32_quant_(block32_quant) {
    CHECK(std::isfinite(limit_) && limit_ > 0.0 && limit_ < 1000000.0);
    for (int32_t i = 0; i < 3; ++i) {
      CHECK(weights_[i].defined() && scales_[i].defined());
      CHECK(weights_[i].device().type() == torch::kPrivateUse1);
      CHECK_EQ(weights_[i].device(), weights_[0].device());
      CHECK_EQ(scales_[i].device(), weights_[0].device());
      CHECK_EQ(weights_[i].scalar_type(), torch::kUInt8);
      CHECK_EQ(scales_[i].scalar_type(), torch::kUInt8);
      CHECK_EQ(weights_[i].dim(), 2);
      CHECK_EQ(scales_[i].dim(), 2);
      CHECK(weights_[i].is_contiguous() && scales_[i].is_contiguous());
      CHECK_GT(weights_[i].size(0), 0);
      CHECK_GT(weights_[i].size(1), 0);
      CHECK_EQ(weights_[i].size(1) % 16, 0);
      CHECK_EQ(scales_[i].size(0), weights_[i].size(0));
      CHECK_EQ(scales_[i].size(1) * 16, weights_[i].size(1));
    }
    CHECK_EQ(weights_[0].sizes(), weights_[1].sizes());
    CHECK_EQ(weights_[2].size(0), weights_[0].size(1) * 2);
    CHECK_EQ(weights_[2].size(1) * 2, weights_[0].size(0));
  }

  torch::Tensor forward(const torch::Tensor& input,
                        const torch::Tensor& route_weight) const {
    CHECK(input.defined() && route_weight.defined());
    CHECK_EQ(input.device(), weights_[0].device());
    CHECK_EQ(input.scalar_type(), torch::kBFloat16);
    CHECK_EQ(input.dim(), 2);
    CHECK_EQ(input.size(1), weights_[0].size(1) * 2);
    CHECK_LE(input.size(0), 8);
    CHECK_EQ(route_weight.device(), input.device());
    CHECK_EQ(route_weight.scalar_type(), torch::kFloat32);
    CHECK_EQ(route_weight.dim(), 1);
    CHECK_EQ(route_weight.size(0), input.size(0));
    torch::DeviceGuard guard(input.device());
    if (input.size(0) == 0) {
      return torch::empty_like(input);
    }
    const torch::Tensor quantized = quantize(input);
    const torch::Tensor gate = kernel::musa::deepseek_v41_packed_fp4_gemv(
                                   quantized, weights_[0], scales_[0])
                                   .to(torch::kFloat32);
    const torch::Tensor up = kernel::musa::deepseek_v41_packed_fp4_gemv(
                                 quantized, weights_[1], scales_[1])
                                 .to(torch::kFloat32);
    // Weighting after the down projection changes rounding/quantization.
    const torch::Tensor hidden =
        (torch::silu(torch::clamp_max(gate, limit_)) *
         torch::clamp(up, -limit_, limit_) * route_weight.unsqueeze(-1))
            .to(torch::kBFloat16);
    return kernel::musa::deepseek_v41_packed_fp4_gemv(
        quantize(hidden), weights_[2], scales_[2]);
  }

 private:
  torch::Tensor quantize(const torch::Tensor& input) const {
    const torch::Tensor contiguous = input.contiguous();
    if (block32_quant_) {
      return std::get<0>(kernel::musa::deepseek_v41_block32_qdq(contiguous));
    }
    return contiguous;
  }

  std::array<torch::Tensor, 3> weights_;
  std::array<torch::Tensor, 3> scales_;
  double limit_;
  bool block32_quant_;
};

// Owns a complete local EP slice; executor performs the collective once.
class DeepseekV41PackedRoutedExperts final {
 public:
  DeepseekV41PackedRoutedExperts(torch::Tensor gate,
                                 torch::Tensor gate_scale,
                                 torch::Tensor up,
                                 torch::Tensor up_scale,
                                 torch::Tensor down,
                                 torch::Tensor down_scale,
                                 int64_t first_expert,
                                 double limit,
                                 bool block32_quant)
      : weights_{std::move(gate), std::move(up), std::move(down)},
        scales_{std::move(gate_scale),
                std::move(up_scale),
                std::move(down_scale)},
        first_expert_(first_expert),
        limit_(limit),
        block32_quant_(block32_quant) {}

  torch::Tensor forward(const torch::Tensor& input,
                        const torch::Tensor& expert_ids,
                        const torch::Tensor& route_weights) const {
    return kernel::musa::deepseek_v41_decode_moe(input.contiguous(),
                                                 expert_ids.contiguous(),
                                                 route_weights.contiguous(),
                                                 weights_[0],
                                                 scales_[0],
                                                 weights_[1],
                                                 scales_[1],
                                                 weights_[2],
                                                 scales_[2],
                                                 first_expert_,
                                                 limit_,
                                                 block32_quant_);
  }

 private:
  std::array<torch::Tensor, 3> weights_;
  std::array<torch::Tensor, 3> scales_;
  int64_t first_expert_;
  double limit_;
  bool block32_quant_;
};

// Large-M expert candidate using the SAME native MATE adapter as Python.
class DeepseekV41PartitionRoutedMlp final {
 public:
  DeepseekV41PartitionRoutedMlp(torch::Tensor gate,
                                torch::Tensor gate_scale,
                                torch::Tensor up,
                                torch::Tensor up_scale,
                                torch::Tensor down,
                                torch::Tensor down_scale,
                                double limit,
                                std::string bmm_so_path,
                                int64_t max_partial_bytes)
      : weights_{std::move(gate), std::move(up), std::move(down)},
        scales_{std::move(gate_scale),
                std::move(up_scale),
                std::move(down_scale)},
        limit_(limit),
        bmm_so_path_(std::move(bmm_so_path)),
        max_partial_bytes_(max_partial_bytes) {
    CHECK(std::isfinite(limit_) && limit_ > 0.0 && limit_ < 1000000.0);
    CHECK(!bmm_so_path_.empty());
    CHECK_GT(max_partial_bytes_, 0);
  }

  torch::Tensor forward(const torch::Tensor& input,
                        const torch::Tensor& route_weight) const {
    CHECK(input.defined() && route_weight.defined());
    CHECK_EQ(route_weight.device(), input.device());
    CHECK_EQ(route_weight.scalar_type(), torch::kFloat32);
    CHECK_EQ(route_weight.dim(), 1);
    CHECK_EQ(route_weight.size(0), input.size(0));
    const torch::Tensor gate = linear(input, 0).to(torch::kFloat32);
    const torch::Tensor up = linear(input, 1).to(torch::kFloat32);
    const torch::Tensor hidden =
        (torch::silu(torch::clamp_max(gate, limit_)) *
         torch::clamp(up, -limit_, limit_) * route_weight.unsqueeze(-1))
            .to(torch::kBFloat16);
    return linear(hidden, 2);
  }

 private:
  torch::Tensor linear(const torch::Tensor& input, int32_t index) const {
    return kernel::musa::deepseek_v41_partition_linear(
        input.contiguous(),
        weights_[index].contiguous(),
        scales_[index].contiguous(),
        bmm_so_path_,
        max_partial_bytes_);
  }

  std::array<torch::Tensor, 3> weights_;
  std::array<torch::Tensor, 3> scales_;
  double limit_;
  std::string bmm_so_path_;
  int64_t max_partial_bytes_;
};

class DeepseekV41Gate final {
 public:
  DeepseekV41Gate(torch::Tensor weight,
                  torch::Tensor bias,
                  std::optional<torch::Tensor> vision_bias,
                  int64_t image_token_id,
                  int64_t topk,
                  bool normalize,
                  double scale,
                  bool cache_fp32_weight = false,
                  bool use_bf16_fp32_projection = false,
                  bool use_simt_projection = false,
                  bool prefill_bf16_fp32_projection = false)
      : weight_(std::move(weight)),
        bias_(std::move(bias)),
        vision_bias_(vision_bias.value_or(torch::Tensor{})),
        image_token_id_(image_token_id),
        topk_(topk),
        normalize_(normalize),
        scale_(scale),
        use_bf16_fp32_projection_(use_bf16_fp32_projection),
        use_simt_projection_(use_simt_projection),
        prefill_bf16_fp32_projection_(prefill_bf16_fp32_projection) {
    CHECK(weight_.defined() && bias_.defined());
    CHECK(weight_.device().type() == torch::kPrivateUse1);
    CHECK(weight_.scalar_type() == torch::kBFloat16 ||
          weight_.scalar_type() == torch::kFloat32);
    CHECK_EQ(bias_.device(), weight_.device());
    CHECK_EQ(bias_.scalar_type(), torch::kFloat32);
    CHECK_EQ(weight_.dim(), 2);
    CHECK_GT(weight_.size(1), 0);
    CHECK_EQ(bias_.dim(), 1);
    CHECK_EQ(bias_.size(0), weight_.size(0));
    CHECK_GT(topk_, 0);
    CHECK_LE(topk_, weight_.size(0));
    CHECK_LE(weight_.size(0), 1024);
    CHECK(std::isfinite(scale_));
    CHECK(!(use_bf16_fp32_projection && use_simt_projection_))
        << "Select at most one optional V4.1 Gate projection backend";
    // Wave 5B-1: always retain BF16 gate weight for fast fused decode GEMV!
    if (weight_.scalar_type() == torch::kBFloat16) {
      weight_bf16_ = weight_.contiguous();
    }
    if (cache_fp32_weight) {
      torch::DeviceGuard guard(weight_.device());
      // The weight is immutable after model construction. Materialize exactly
      // the same BF16-to-FP32 conversion once, without changing routing math.
      weight_ = weight_.to(torch::kFloat32);
    }
    if (vision_bias_.defined()) {
      CHECK_EQ(vision_bias_.device(), bias_.device());
      CHECK_EQ(vision_bias_.scalar_type(), torch::kFloat32);
      CHECK_EQ(vision_bias_.sizes(), bias_.sizes());
    }
  }

  std::tuple<torch::Tensor, torch::Tensor> forward(
      const torch::Tensor& input,
      const std::optional<torch::Tensor>& input_ids) const {
    CHECK(input.defined());
    CHECK_EQ(input.device(), weight_.device());
    CHECK(input.scalar_type() == torch::kBFloat16 ||
          input.scalar_type() == torch::kFloat32);
    CHECK_EQ(input.dim(), 2);
    CHECK_EQ(input.size(1), weight_.size(1));
    torch::DeviceGuard guard(input.device());
    // Wave 9G: Fast torch::linear (13.8us) + 384-thread BF16 TopK-6 (10.6us) = 24.4us across M=1..128!
    static const int64_t w9g_lin_gate_max =
        util::get_int_env("XLLM_DSV41_W9G_LINEAR_GATE_MAX_ROWS", 0);
    static const int64_t w9g_lin_gate_min =
        util::get_int_env("XLLM_DSV41_W9G_LINEAR_GATE_MIN_ROWS", 1);
    if (w9g_lin_gate_max > 0 && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) >= w9g_lin_gate_min && input.size(0) <= w9g_lin_gate_max &&
        weight_bf16_.size(0) == 384 && topk_ == 6) {
      const torch::Tensor logits_bf16 = torch::linear(input, weight_bf16_);
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W9G_LINEAR_GATE_TOPK6_ACTIVE rows=" << input.size(0);
      return kernel::musa::deepseek_v41_gate_topk_vbias(
          logits_bf16, bias_, vision_bias_, ids_t, image_token_id_,
          topk_, normalize_, scale_);
    }
    // Wave 6K-2: 2-kernel fused 120-CTA TileN=32 SplitK=10 WMMA Gate + TopK-6 + Vbias (18.5us!)
    static const int64_t w7e_w6k_gate_max_m =
        util::get_int_env("XLLM_DSV41_W6K_FUSED_WMMA_GATE_MAX_ROWS", 0);
    static const int64_t w7a_max_m_gt = w7e_w6k_gate_max_m > 0
        ? w7e_w6k_gate_max_m
        : (util::get_bool_env("XLLM_DSV41_W7A_UNLOCK_M96", false) ? 128 : 24);
    static const bool w6k_fused_wmma_gate =
        util::get_bool_env("XLLM_DSV41_W6K_FUSED_WMMA_GATE_TOPK6", true);
    if (w6k_fused_wmma_gate && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= w7a_max_m_gt &&
        input.size(1) == 5120 && weight_bf16_.size(0) == 384 &&
        topk_ == 6 &&
        (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) == 0 &&
        (reinterpret_cast<uintptr_t>(weight_bf16_.data_ptr()) % 16) == 0) {
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W6K_FUSED_WMMA_GATE_TOPK6_ACTIVE rows=" << input.size(0);
      return kernel::musa::v13_w6k_wmma_gate_topk6_vbias_bf16(
          input, weight_bf16_, bias_, vision_bias_, ids_t, image_token_id_,
          normalize_, scale_);
    }
    if (w6k_fused_wmma_gate && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= w7a_max_m_gt &&
        input.size(1) == 5120 && weight_bf16_.size(0) == 128 &&
        topk_ == 3 &&
        (reinterpret_cast<uintptr_t>(input.data_ptr()) % 16) == 0 &&
        (reinterpret_cast<uintptr_t>(weight_bf16_.data_ptr()) % 16) == 0) {
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W6L_FUSED_WMMA_GATE_TOPK3_ACTIVE rows=" << input.size(0);
      return kernel::musa::v13_w6l_wmma_gate_topk3_vbias_bf16(
          input, weight_bf16_, bias_, vision_bias_, ids_t, image_token_id_,
          normalize_, scale_);
    }
    // Wave 5U-2: 9.66us MP31 Hardware BF16 WMMA SplitK=8 Gate (ZERO muBLAS, exact FP32!)
    static const bool w5u_wmma_gate =
        util::get_bool_env("XLLM_DSV41_W5U_WMMA_GATE", false);
    static const int64_t w5u_wmma_gate_max =
        util::get_int_env("XLLM_DSV41_W5U_WMMA_GATE_MAX_ROWS", 16);
    if (w5u_wmma_gate && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= w5u_wmma_gate_max &&
        (input.size(1) % 32) == 0 && (weight_bf16_.size(0) % 16) == 0 &&
        weight_bf16_.size(0) <= 512) {
      const torch::Tensor logits =
          kernel::musa::v13_w5u_wmma_gate_bf16_f32(input, weight_bf16_);
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W5U_WMMA_GATE_ACTIVE rows=" << input.size(0)
                           << " experts=" << weight_bf16_.size(0);
      return kernel::musa::deepseek_v41_gate_topk_vbias(
          logits, bias_, vision_bias_, ids_t, image_token_id_,
          topk_, normalize_, scale_);
    }
    // Wave 5W-3: 1-Kernel Fused Gate GEMV + TopK-6 + Vbias (eliminates 40 kernel launches!)
    static const bool w5w_fused_gate =
        util::get_bool_env("XLLM_DSV41_W5W_FUSED_GATE_TOPK", false);
    if (w5w_fused_gate && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= 6 &&
        (input.size(1) % 32) == 0 && weight_bf16_.size(0) == 384 &&
        topk_ == 6) {
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W5W_FUSED_GATE_TOPK_ACTIVE rows=" << input.size(0);
      return kernel::musa::deepseek_v41_w5w_fused_gate_gemv_topk6(
          input, weight_bf16_, bias_, vision_bias_, ids_t, image_token_id_,
          normalize_, scale_);
    }
    // Wave 5P-1 / W6F-3: Dedicated exact-FP32 384-CTA gate GEMV lifted to M<=24!
    static const bool w5p_gate =
        util::get_bool_env("XLLM_DSV41_W5T_FAST_GATE_GEMV", false) ||
        util::get_bool_env("XLLM_DSV41_W5P_FAST_GEMV", false);
    static const int64_t w6f_gate_max_rows =
        util::get_int_env("XLLM_DSV41_W6F_FAST_GATE_MAX_ROWS", 6);
    if (w5p_gate && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= w6f_gate_max_rows &&
        (input.size(1) % 8) == 0 && weight_bf16_.size(0) <= 512) {
      const torch::Tensor logits =
          kernel::musa::v13_w5p_bf16_gemv_f32_out(input, weight_bf16_);
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W5P_FAST_GATE_ACTIVE rows=" << input.size(0)
                           << " experts=" << weight_bf16_.size(0);
      return kernel::musa::deepseek_v41_gate_topk_vbias(
          logits, bias_, vision_bias_, ids_t, image_token_id_,
          topk_, normalize_, scale_);
    }
    // W5K_GATE_PRIORITY: Allow opt-in 128-CTA SMEM gate GEMV (M<=24) to take priority over MATE gate!
    static const bool fused_decode_gate =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_GATE", false);
    if (fused_decode_gate && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && input.size(0) <= 24 &&
        (input.size(1) % 8) == 0 && weight_bf16_.size(0) <= 512) {
      const torch::Tensor logits =
          kernel::musa::v13_dsv41_gate_gemv_bf16_fp32(input, weight_bf16_);
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W5K_SMEM_GATE_ACTIVE rows=" << input.size(0)
                           << " experts=" << weight_bf16_.size(0);
      return kernel::musa::deepseek_v41_gate_topk_vbias(
          logits, bias_, vision_bias_, ids_t, image_token_id_,
          topk_, normalize_, scale_);
    }
    // Wave 5C-OPT4: Pair FAST MATE TensorCore BF16->FP32 gate with fused v13_dsv41_gate_topk_vbias
    static const bool fused_mate_gate_vbias =
        util::get_bool_env("XLLM_DSV41_DECODE_FUSED_GATE_VBIAS", true);
    if (fused_mate_gate_vbias && weight_bf16_.defined() &&
        input.scalar_type() == torch::kBFloat16 &&
        input.size(0) > 0 && !use_simt_projection_ &&
        ((use_bf16_fp32_projection_ && input.size(0) <= 128) ||
         (prefill_bf16_fp32_projection_ && input.size(0) > 128 &&
          input.size(0) <= 8192))) {
      torch::Tensor logits;
      {
        kernel::musa::TvmffiStreamGuard stream_guard(input.device());
        logits = kernel::musa::deepseek_v4_gate_bf16_fp32(
            input, weight_bf16_, /*output=*/std::nullopt);
      }
      CHECK(logits.defined());
      const torch::Tensor ids_t =
          (vision_bias_.defined() && input_ids.has_value() && input_ids->defined())
              ? input_ids.value()
              : torch::Tensor{};
      LOG_FIRST_N(INFO, 2) << "V41_W5D_MATE_GATE_VBIAS_ACTIVE rows=" << input.size(0)
                           << " experts=" << weight_bf16_.size(0);
      return kernel::musa::deepseek_v41_gate_topk_vbias(
          logits, bias_, vision_bias_, ids_t, image_token_id_,
          topk_, normalize_, scale_);
    }
    torch::Tensor bias = bias_;
    if (vision_bias_.defined() && input_ids.has_value() &&
        input_ids->defined()) {
      CHECK_EQ(input_ids->device(), input.device());
      CHECK_EQ(input_ids->numel(), input.size(0));
      CHECK(input_ids->scalar_type() == torch::kInt32 ||
            input_ids->scalar_type() == torch::kInt64);
      bias = torch::where(
          input_ids->reshape({-1, 1}).eq(image_token_id_), vision_bias_, bias_);
    }
    torch::Tensor logits;
    // W8A_FF_128
    if (use_simt_projection_ && weight_bf16_.defined() && input.size(0) <= 128) {
      // The existing V4 SIMT kernel keeps checkpoint BF16 weights and FP32
      // accumulation/output. It uses the current stream, including capture.
      logits = kernel::musa::deepseek_v4_gate_gemv(
          input, weight_bf16_, /*output=*/std::nullopt);
    } else if (weight_bf16_.defined() &&
               input.scalar_type() == torch::kBFloat16 &&
               ((use_bf16_fp32_projection_ && input.size(0) <= 128) ||
                (prefill_bf16_fp32_projection_ && input.size(0) > 128 &&
                 input.size(0) <= 8192))) {
      // Reuse the V4 MATE BF16-input / FP32-output projection. The guard
      // orders eager pool-stream producers/consumers and preserves capture.
      {
        kernel::musa::TvmffiStreamGuard stream_guard(input.device());
        logits = kernel::musa::deepseek_v4_gate_bf16_fp32(
            input, weight_bf16_, /*output=*/std::nullopt);
      }
      CHECK(logits.defined())
          << "Required V4.1 BF16->FP32 MATE Gate projection failed";
      CHECK_EQ(logits.scalar_type(), torch::kFloat32);
    } else {
      logits =
          torch::linear(input.to(torch::kFloat32), weight_.to(torch::kFloat32));
    }
    return kernel::musa::deepseek_v41_gate_topk(
        logits.contiguous(), bias.contiguous(), topk_, normalize_, scale_);
  }

 private:
  torch::Tensor weight_;
  torch::Tensor weight_bf16_;
  torch::Tensor bias_;
  torch::Tensor vision_bias_;
  int64_t image_token_id_;
  int64_t topk_;
  bool normalize_;
  double scale_;
  bool use_bf16_fp32_projection_;
  bool use_simt_projection_;
  bool prefill_bf16_fp32_projection_;
};
}  // namespace xllm::layer
