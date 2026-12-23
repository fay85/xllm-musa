/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch/utils.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_w4a8.h"
#include "core/kernels/musa/musa_aot_config.h"
#include "core/kernels/musa/musa_device_utils.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {

torch::Tensor deepseek_v41_w4a8_masked_gemm(const torch::Tensor& input,
                                            const torch::Tensor& input_scale,
                                            const torch::Tensor& weight,
                                            const torch::Tensor& weight_scale,
                                            const torch::Tensor& counts,
                                            const std::string& library_path,
                                            bool per_token_scale,
                                            bool allow_small_tile,
                                            int64_t small_tile_mode) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(input.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.scalar_type(), torch::kInt8);
  CHECK_EQ(weight_scale.scalar_type(), torch::kBFloat16);
  CHECK_EQ(counts.scalar_type(), torch::kInt32);
  CHECK_EQ(input_scale.dim(), 3);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight_scale.dim(), 3);
  CHECK_EQ(counts.dim(), 1);
  CHECK_GT(input.size(2), 0);
  CHECK_EQ(input.size(2) % 128, 0);
  CHECK_EQ(input.size(1) % 16, 0);
  CHECK_EQ(input_scale.size(0), input.size(0));
  CHECK_EQ(input_scale.size(1), input.size(1));
  CHECK_EQ(input_scale.size(2), per_token_scale ? 1 : input.size(2) / 128);
  CHECK_EQ(weight.size(0), input.size(0));
  CHECK_EQ(weight.size(2) * 2, input.size(2));
  CHECK_EQ(weight_scale.size(0), weight.size(0));
  CHECK_EQ(weight_scale.size(1), weight.size(1));
  CHECK_EQ(weight_scale.size(2), input.size(2) / 128);
  CHECK_EQ(counts.size(0), input.size(0));
  for (const torch::Tensor& tensor :
       {input, input_scale, weight, weight_scale, counts}) {
    CHECK_EQ(tensor.device(), input.device());
    CHECK(tensor.is_contiguous());
  }
  torch::DeviceGuard guard(input.device());
  // Both full-model shapes have an even number of K128 scale blocks. Reject
  // an unsupported shape before launch instead of silently changing strides.
  CHECK_EQ(weight_scale.size(2) % 2, 0);
  const bool is_gate_up =
      (input.size(2) == 5120 &&
       (weight.size(1) == 4608 ||
        (weight.size(1) >= 1024 && (weight.size(1) % 256) == 0)));
  const bool is_down = (weight.size(1) == 5120 &&
                        (input.size(2) == 2304 ||
                         (input.size(2) >= 512 && (input.size(2) % 256) == 0)));
  const bool is_draft_e16 = (input.size(0) == 16);
  int64_t variant_id = 0;
  if (small_tile_mode == 2) {
    variant_id = 1;
  } else if (small_tile_mode == 1) {
    variant_id = 0;
  } else if (is_draft_e16) {
    variant_id = is_gate_up ? 2 : 0;
  } else if (is_gate_up) {
    variant_id = (input.size(1) == 32 || input.size(1) >= 96) ? 3 : 2;
  }
  static const int64_t w7g_small_tile_max_cap = []() {
    const char* e = std::getenv("XLLM_DSV41_W7G_W4A8_SMALL_TILE_MAX_CAP");
    return (e && e[0]) ? std::stoll(e) : int64_t{0};
  }();
  const bool cap_ok = (small_tile_mode > 0)
                          ? (input.size(1) >= 32 && input.size(1) <= 768 &&
                             (input.size(1) % 32) == 0)
                          : ((input.size(1) == 128 || input.size(1) == 96 ||
                              input.size(1) == 64 || input.size(1) == 32 ||
                              input.size(1) == 16) &&
                             (w7g_small_tile_max_cap <= 0 ||
                              input.size(1) <= w7g_small_tile_max_cap));
  const bool use_small_tile =
      allow_small_tile &&
      is_musa_operator_built(aot::kDsv41W4a8MaskedGemmUri) && per_token_scale &&
      ((input.size(0) >= 48 && input.size(0) <= 96) || input.size(0) == 192 ||
       is_draft_e16) &&
      cap_ok && (is_gate_up || is_down);
  if (!use_small_tile && library_path.empty()) {
    torch::Tensor output =
        torch::zeros({input.size(0), input.size(1), weight.size(1)},
                     input.options().dtype(torch::kBFloat16));
    // Pure-MUSA fallback when no external MATE W4A8 .so is provided:
    // decode signed INT4 nibbles (low=even, high=odd, two's complement) + K128
    // BF16 weight scales and FP8-E4M3 activations + FP32 group128/per-token
    // scales.
    const torch::Tensor host_counts = counts.to(torch::kCPU).contiguous();
    const int32_t* cnt_ptr = host_counts.data_ptr<int32_t>();
    const int64_t num_experts = input.size(0);
    const int64_t k_dim = input.size(2);
    for (int64_t e = 0; e < num_experts; ++e) {
      const int64_t m = cnt_ptr[e];
      if (m <= 0) {
        continue;
      }
      CHECK_LE(m, input.size(1));
      const torch::Tensor x_q =
          input.select(0, e).narrow(0, 0, m).to(torch::kFloat32);
      const torch::Tensor x_s =
          input_scale.select(0, e).narrow(0, 0, m).repeat_interleave(
              per_token_scale ? k_dim : 128, /*dim=*/1);
      const torch::Tensor x_bf16 = (x_q * x_s).to(torch::kBFloat16);
      const torch::Tensor raw = weight.select(0, e).view(torch::kUInt8);
      const torch::Tensor low = torch::bitwise_and(raw, 15).to(torch::kInt32);
      const torch::Tensor high =
          torch::bitwise_right_shift(raw, 4).to(torch::kInt32);
      const torch::Tensor codes =
          torch::stack({low, high}, /*dim=*/-1).flatten(-2);
      const torch::Tensor signed_w =
          torch::where(codes.ge(8), codes - 16, codes).to(torch::kBFloat16);
      const torch::Tensor w_s =
          weight_scale.select(0, e).repeat_interleave(128, /*dim=*/1);
      const torch::Tensor w_bf16 = signed_w * w_s;
      output.select(0, e).narrow(0, 0, m).copy_(torch::mm(x_bf16, w_bf16.t()));
    }
    return output;
  }
  torch::Tensor output =
      torch::empty({input.size(0), input.size(1), weight.size(1)},
                   input.options().dtype(torch::kBFloat16));
  const int64_t sm_cnt =
      static_cast<int64_t>(get_musa_mp_count(input.device()));
  CHECK(use_small_tile || (input.size(1) % 128) == 0)
      << "Non-small-tile W4A8 kernel requires capacity % 128 == 0, got "
      << input.size(1);
  if (use_small_tile) {
    TvmffiStreamGuard stream_guard(input.device());
    get_function(aot::kDsv41W4a8MaskedGemmUri, "dsv41_w4a8_masked_gemm")(
        to_ffi_tensor(input),
        to_ffi_tensor(input_scale),
        to_ffi_tensor(weight),
        to_ffi_tensor(weight_scale),
        to_ffi_tensor(output),
        to_ffi_tensor(counts),
        input.size(1),
        sm_cnt,
        variant_id);
  } else {
    const ffi::Function run = get_function_from_file(
        library_path,
        per_token_scale
            ? "mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apertoken"
            : "mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apergroup");
    TvmffiStreamGuard stream_guard(input.device());
    run(to_ffi_tensor(input),
        to_ffi_tensor(input_scale),
        to_ffi_tensor(weight),
        to_ffi_tensor(weight_scale),
        to_ffi_tensor(output),
        to_ffi_tensor(counts),
        input.size(1),
        sm_cnt);
  }
  return output;
}

namespace {
class ConstScaleKey final {
 public:
  ConstScaleKey(int32_t device_index, uint32_t scale_bits)
      : device_index_(device_index), scale_bits_(scale_bits) {}

  bool operator==(const ConstScaleKey& o) const {
    return device_index_ == o.device_index_ && scale_bits_ == o.scale_bits_;
  }

  int32_t device_index() const { return device_index_; }
  uint32_t scale_bits() const { return scale_bits_; }

 private:
  int32_t device_index_;
  uint32_t scale_bits_;
};

struct ConstScaleKeyHash {
  size_t operator()(const ConstScaleKey& key) const {
    const uint64_t combined =
        (static_cast<uint64_t>(static_cast<uint32_t>(key.device_index()))
         << 32) |
        key.scale_bits();
    return std::hash<uint64_t>{}(combined);
  }
};

std::mutex& const_scale_mutex() {
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static std::mutex* const mu = new std::mutex();
  return *mu;
}

std::unordered_map<ConstScaleKey, torch::Tensor, ConstScaleKeyHash>&
const_scale_cache() {
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static auto* const cache =
      new std::unordered_map<ConstScaleKey, torch::Tensor, ConstScaleKeyHash>();
  return *cache;
}

torch::Tensor get_const_scale_3d(const torch::Device& device,
                                 double scale_val,
                                 int64_t groups,
                                 int64_t cap) {
  const torch::DeviceGuard guard(device);
  const float fval = static_cast<float>(scale_val);
  uint32_t bits = 0;
  std::memcpy(&bits, &fval, sizeof(bits));
  const int64_t need = groups * cap;
  const ConstScaleKey key{static_cast<int32_t>(device.index()), bits};
  // Intentionally immortal: MUSA driver teardown may precede atexit().
  static auto* const retired_scales = new std::vector<torch::Tensor>();
  {
    std::lock_guard<std::mutex> lock(const_scale_mutex());
    auto& cache = const_scale_cache();
    auto it = cache.find(key);
    if (it != cache.end() && it->second.defined() &&
        it->second.numel() >= need) {
      return it->second.narrow(0, 0, need).view({groups, cap, 1});
    }
  }
  const torch::TensorOptions opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  if (is_stream_capturing()) {
    return torch::full({need}, fval, opts).view({groups, cap, 1});
  }
  const int64_t alloc = std::max<int64_t>(65536, need);
  torch::Tensor fresh = torch::full({alloc}, fval, opts);
  sync_current_stream(device);
  std::lock_guard<std::mutex> lock(const_scale_mutex());
  auto& cache = const_scale_cache();
  auto it = cache.find(key);
  if (it != cache.end() && it->second.defined()) {
    if (it->second.numel() >= need) {
      return it->second.narrow(0, 0, need).view({groups, cap, 1});
    }
    // Keep replaced tensor alive so captured MUSA graphs never UAF.
    retired_scales->emplace_back(std::move(it->second));
    it->second = fresh;
  } else {
    cache[key] = fresh;
  }
  return fresh.narrow(0, 0, need).view({groups, cap, 1});
}
}  // namespace

void deepseek_v41_w4a8_prewarm_const_scale(const torch::Device& device,
                                           double scale_val) {
  if (scale_val <= 0.0 || !std::isfinite(scale_val)) {
    return;
  }
  const torch::DeviceGuard guard(device);
  if (is_stream_capturing()) {
    return;
  }
  (void)get_const_scale_3d(device, scale_val, 64, 512);
  deepseek_v41_w4a8_prewarm_ragged_const_scale(device, scale_val);
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
deepseek_v41_w4a8_masked_gemm_swiglu_fp8(const torch::Tensor& input,
                                         const torch::Tensor& input_scale,
                                         const torch::Tensor& weight,
                                         const torch::Tensor& weight_scale,
                                         const torch::Tensor& counts,
                                         double limit,
                                         double down_input_scale,
                                         int64_t small_tile_mode) {
  if (down_input_scale <= 0.0 || !input.defined() ||
      input.device().type() != torch::kPrivateUse1 || input.dim() != 3 ||
      input.scalar_type() != torch::kFloat8_e4m3fn ||
      weight.scalar_type() != torch::kInt8 ||
      weight_scale.scalar_type() != torch::kBFloat16 ||
      counts.scalar_type() != torch::kInt32) {
    return std::nullopt;
  }
  const int64_t groups = input.size(0);
  const int64_t cap = input.size(1);
  const int64_t k_dim = input.size(2);
  const int64_t n_dim = weight.size(1);
  if ((k_dim % 128) != 0 || (n_dim % 256) != 0 || (cap % 16) != 0) {
    return std::nullopt;
  }
  if (input_scale.dim() != 3 || input_scale.size(2) != 1 ||
      (weight_scale.size(2) % 2) != 0) {
    return std::nullopt;
  }
  const bool group_ok = (groups == 16) || (groups >= 48 && groups <= 96);
  const bool cap_ok =
      (small_tile_mode > 0)
          ? (cap >= 32 && cap <= 768)
          : (cap == 16 || cap == 32 || cap == 64 || cap == 96 || cap == 128);
  if (!group_ok || !cap_ok) {
    return std::nullopt;
  }

  if (!is_musa_operator_built(aot::kDsv41W4a8MaskedGuSwigluUri)) {
    return std::nullopt;
  }
  int64_t variant_id = 0;
  if (small_tile_mode == 2) {
    variant_id = 2;
  } else if (small_tile_mode == 1) {
    variant_id = 1;
  } else if (groups != 16 && cap > 32) {
    variant_id = 1;
  }

  torch::DeviceGuard guard(input.device());
  const int64_t sm_cnt =
      static_cast<int64_t>(get_musa_mp_count(input.device()));
  torch::Tensor output = torch::empty(
      {groups, cap, n_dim / 2}, input.options().dtype(torch::kFloat8_e4m3fn));
  const ffi::Function run = get_function(aot::kDsv41W4a8MaskedGuSwigluUri,
                                         "dsv41_w4a8_masked_gu_swiglu");
  TvmffiStreamGuard stream_guard(input.device());
  run(to_ffi_tensor(input),
      to_ffi_tensor(input_scale),
      to_ffi_tensor(weight),
      to_ffi_tensor(weight_scale),
      to_ffi_tensor(output),
      to_ffi_tensor(counts),
      cap,
      sm_cnt,
      limit,
      1.0 / down_input_scale,
      variant_id);
  torch::Tensor out_scale =
      get_const_scale_3d(input.device(), down_input_scale, groups, cap);
  return std::make_pair(std::move(output), std::move(out_scale));
}

torch::Tensor deepseek_v41_ragged_s4fp8_gemm_swiglu_fp8(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const torch::Tensor& labels,
    double limit,
    double down_input_scale,
    int64_t alignment,
    const torch::Tensor& live_m,
    const torch::Tensor& out_buf) {
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(labels.dim(), 1);
  CHECK_EQ(input.size(0), labels.numel());
  CHECK(alignment == 16 || alignment == 32);
  CHECK_EQ(input.size(0) % alignment, 0);
  CHECK_EQ(input.size(1), weight.size(2) * 2);
  CHECK_GT(down_input_scale, 0.0);
  constexpr int64_t kMkGu16SmallMaxBound = 1536;
  const bool use_dyn = live_m.defined();
  const bool use_gu16_small =
      use_dyn && alignment == 16 && input.size(0) <= kMkGu16SmallMaxBound;
  const int64_t variant_id = alignment == 32 ? 2 : (use_gu16_small ? 0 : 1);
  torch::DeviceGuard guard(input.device());
  const int64_t base_sm =
      static_cast<int64_t>(get_musa_mp_count(input.device()));
  static const int64_t w10b_gu16_sm_mult = std::max<int64_t>(
      1, util::get_int_env("XLLM_DSV41_W10B_RAGGED_GU_16_SM_MULT", 3));
  constexpr int64_t kW10bRagged16MaxPadded = 1360;
  static const int64_t w10b_gu32_sm_mult = std::max<int64_t>(
      1, util::get_int_env("XLLM_DSV41_W10B_RAGGED_GU_32_SM_MULT", 2));
  const int64_t sm_cnt =
      (use_gu16_small ||
       (use_dyn && alignment == 16 && input.size(0) <= kW10bRagged16MaxPadded))
          ? (base_sm * w10b_gu16_sm_mult)
          : ((use_dyn && alignment == 32) ? (base_sm * w10b_gu32_sm_mult)
                                          : base_sm);
  torch::Tensor out;
  if (out_buf.defined()) {
    CHECK_EQ(out_buf.device(), input.device());
    CHECK_EQ(out_buf.scalar_type(), torch::kFloat8_e4m3fn);
    CHECK_EQ(out_buf.dim(), 2);
    CHECK_EQ(out_buf.size(0), input.size(0));
    CHECK_EQ(out_buf.size(1), weight.size(1) / 2);
    CHECK(out_buf.is_contiguous());
    out = out_buf;
  } else {
    out = torch::empty({input.size(0), weight.size(1) / 2},
                       input.options().dtype(torch::kFloat8_e4m3fn));
  }
  TvmffiStreamGuard stream(input.device());
  get_function(aot::kDsv41W4a8RaggedGuSwigluUri, "dsv41_w4a8_ragged_gu_swiglu")(
      to_ffi_tensor(input),
      to_ffi_tensor(input_scale),
      to_ffi_tensor(weight),
      to_ffi_tensor(weight_scale),
      to_ffi_tensor(out),
      to_ffi_tensor(labels),
      to_ffi_optional_tensor(use_dyn ? std::optional<torch::Tensor>(live_m)
                                     : std::nullopt),
      sm_cnt,
      limit,
      1.0 / down_input_scale,
      variant_id);
  return out;
}

torch::Tensor deepseek_v41_ragged_s4fp8_gemm(const torch::Tensor& input,
                                             const torch::Tensor& input_scale,
                                             const torch::Tensor& weight,
                                             const torch::Tensor& weight_scale,
                                             const torch::Tensor& labels,
                                             const std::string& directory,
                                             int64_t alignment,
                                             const torch::Tensor& live_m,
                                             const torch::Tensor& out_buf) {
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(labels.dim(), 1);
  CHECK_EQ(input.size(0), labels.numel());
  CHECK(alignment == 16 || alignment == 32 || alignment == 128 ||
        alignment == 256);
  if (alignment == 16 || alignment == 32) {
    CHECK_EQ(input.size(0) % alignment, 0);
    CHECK_EQ(input.size(1), weight.size(2) * 2);
    const bool use_dyn = live_m.defined();
    const int64_t variant_id = alignment == 16 ? 0 : 1;
    torch::DeviceGuard guard(input.device());
    const int64_t base_sm =
        static_cast<int64_t>(get_musa_mp_count(input.device()));
    static const int64_t w10b_dn16_sm_mult = std::max<int64_t>(
        1, util::get_int_env("XLLM_DSV41_W10B_RAGGED_DN_16_SM_MULT", 2));
    constexpr int64_t kW10bRagged16MaxPadded = 1360;
    static const int64_t w10b_dn32_sm_mult = std::max<int64_t>(
        1, util::get_int_env("XLLM_DSV41_W10B_RAGGED_DN_32_SM_MULT", 1));
    const int64_t sm_cnt =
        (use_dyn && alignment == 16 && input.size(0) <= kW10bRagged16MaxPadded)
            ? (base_sm * w10b_dn16_sm_mult)
            : ((use_dyn && alignment == 32) ? (base_sm * w10b_dn32_sm_mult)
                                            : base_sm);
    torch::Tensor out;
    if (out_buf.defined()) {
      CHECK_EQ(out_buf.device(), input.device());
      CHECK_EQ(out_buf.scalar_type(), torch::kBFloat16);
      CHECK_EQ(out_buf.dim(), 2);
      CHECK_EQ(out_buf.size(0), input.size(0));
      CHECK_EQ(out_buf.size(1), weight.size(1));
      CHECK(out_buf.is_contiguous());
      out = out_buf;
    } else {
      out = torch::empty({input.size(0), weight.size(1)},
                         input.options().dtype(torch::kBFloat16));
    }
    TvmffiStreamGuard stream(input.device());
    get_function(aot::kDsv41W4a8RaggedDnUri, "dsv41_w4a8_ragged_dn")(
        to_ffi_tensor(input),
        to_ffi_tensor(input_scale),
        to_ffi_tensor(weight),
        to_ffi_tensor(weight_scale),
        to_ffi_tensor(out),
        to_ffi_tensor(labels),
        to_ffi_optional_tensor(use_dyn ? std::optional<torch::Tensor>(live_m)
                                       : std::nullopt),
        sm_cnt,
        variant_id);
    return out;
  }
  CHECK_EQ(input.size(0) % alignment, 0);
  CHECK_EQ(input.size(1), weight.size(2) * 2);
  CHECK_EQ(input_scale.size(0), input.size(0));
  CHECK_EQ(input_scale.dim(), 2);
  CHECK_EQ(input_scale.size(1), 1);
  CHECK_EQ(weight_scale.dim(), 3);
  CHECK_EQ(weight_scale.size(0), weight.size(0));
  CHECK_EQ(weight_scale.size(1), weight.size(1));
  CHECK_EQ(weight_scale.size(2) * 128, input.size(1));
  CHECK_EQ(input.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight.scalar_type(), torch::kInt8);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight_scale.scalar_type(), torch::kBFloat16);
  CHECK_EQ(labels.scalar_type(), torch::kInt32);
  for (const auto& t : {input, input_scale, weight, weight_scale, labels}) {
    CHECK_EQ(t.device(), input.device());
    CHECK(t.is_contiguous());
  }
  class Provider final {
   public:
    explicit Provider(const std::string& path, int64_t m)
        : root_(path), alignment_(m) {
      std::ifstream stream(root_ + "/provider-progress.json");
      CHECK(stream.good()) << "Missing " << root_ << "/provider-progress.json";
      const auto record = nlohmann::json::parse(stream);
      for (int32_t i = 0; i < 2; ++i) {
        symbol_[i] = record
                         .at("m" + std::to_string(alignment_) + "-hint" +
                             std::to_string(i))
                         .at("launch")
                         .get<std::string>();
      }
    }

    const std::string& root() const { return root_; }
    const std::string& symbol(int32_t hint) const { return symbol_[hint]; }

   private:
    std::string root_;
    int64_t alignment_;
    std::array<std::string, 2> symbol_;
  };
  const auto& provider = [&]() -> const Provider& {
    if (alignment == 256) {
      static const Provider wide(directory, 256);
      return wide;
    }
    static const Provider ordinary(directory, 128);
    return ordinary;
  }();
  CHECK_EQ(provider.root(), directory);
  const int32_t hint = (input.size(0) <= 192 * weight.size(0)) ? 1 : 0;
  const std::string base = directory + "/provider/m" +
                           std::to_string(alignment) + "-hint" +
                           std::to_string(hint);
  const auto run =
      get_function_from_file(base + "/launcher.so", provider.symbol(hint));
  auto out = torch::empty({input.size(0), weight.size(1)},
                          input.options().dtype(torch::kBFloat16));
  TvmffiStreamGuard stream(input.device());
  run(ffi::String(base + "/kernel.mubin"),
      to_ffi_tensor(input),
      to_ffi_tensor(weight),
      to_ffi_tensor(out),
      to_ffi_tensor(input_scale),
      to_ffi_tensor(weight_scale),
      nullptr,
      to_ffi_tensor(labels),
      nullptr,
      nullptr,
      nullptr);
  return out;
}

}  // namespace xllm::kernel::musa
