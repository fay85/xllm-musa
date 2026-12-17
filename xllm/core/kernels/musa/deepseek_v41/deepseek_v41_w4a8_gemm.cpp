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
#include <map>
#include <mutex>
#include <string>
#include <nlohmann/json.hpp>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_w4a8.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"

namespace xllm::kernel::musa {

namespace {
int64_t w9w_cached_sm_count(int dev_idx) {
  static int64_t cache[16] = {};
  if (dev_idx >= 0 && dev_idx < 16 && cache[dev_idx] > 0) {
    return cache[dev_idx];
  }
  musaDeviceProp props;
  CHECK(musaGetDeviceProperties(&props, dev_idx) == musaSuccess);
  if (dev_idx >= 0 && dev_idx < 16) {
    cache[dev_idx] = static_cast<int64_t>(props.multiProcessorCount);
  }
  return static_cast<int64_t>(props.multiProcessorCount);
}
}  // namespace

torch::Tensor deepseek_v41_w4a8_masked_gemm(const torch::Tensor& input,
                                            const torch::Tensor& input_scale,
                                            const torch::Tensor& weight,
                                            const torch::Tensor& weight_scale,
                                            const torch::Tensor& counts,
                                            const std::string& library_path,
                                            bool per_token_scale,
                                            bool allow_small_tile,
                                            int small_tile_mode) {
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
  // W7A_CAP96_CHECK: allow cap=64/96 for m=16 small-tile W4A8 provider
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
  const int64_t w9w_sm_cnt = w9w_cached_sm_count(input.get_device());
  (void)w9w_sm_cnt;
  // W6H-1: Codex bit-exact m=16 W4A8 masked GEMM tile provider (cuts C4 heavy rank -1.0ms/step).
  // Evaluate small-tile eligibility BEFORE falling back to pure-MUSA CPU counts sync so
  // Wave 9P4 small-tile providers still work even if XLLM_DSV41_MATE_W4A8_SO is unset.
  static const std::string small_tile_library = []() {
    const char* path = std::getenv("XLLM_WAVE5_W4_SMALL_TILE_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  static const std::string small_tile_gate_up_library = []() {
    const char* path = std::getenv("XLLM_WAVE5_W4_SMALL_TILE_GATE_UP_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  static const bool w6s_draft_small_tile = []() {
    const char* e = std::getenv("XLLM_DSV41_W6S_DRAFT_W4A8_SMALL_TILE");
    return (e != nullptr && e[0] == '1');
  }();
  static const std::string small_tile_gate_up_cap32_library = []() {
    const char* path = std::getenv("XLLM_WAVE8_W4_GATE_UP_CAP32_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  static const std::string small_tile_gate_up_cap96_library = []() {
    const char* path = std::getenv("XLLM_WAVE8_W4_GATE_UP_CAP96_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  static const std::string draft_small_tile_library = []() {
    const char* path = std::getenv("XLLM_WAVE5_W4_DRAFT_SMALL_TILE_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  static const std::string draft_small_tile_gate_up_library = []() {
    const char* path = std::getenv("XLLM_WAVE8_W4_DRAFT_GATE_UP_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  static const std::string pf_compact_16_library = []() {
    const char* path = std::getenv("XLLM_WAVE8_W4_PF_COMPACT_16_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  static const std::string pf_compact_32_library = []() {
    const char* path = std::getenv("XLLM_WAVE8_W4_PF_COMPACT_32_SO");
    return path == nullptr ? std::string{} : std::string(path);
  }();
  const bool is_gate_up =
      (input.size(2) == 5120 &&
       (weight.size(1) == 4608 ||
        (weight.size(1) >= 1024 && (weight.size(1) % 256) == 0)));
  const bool is_down =
      (weight.size(1) == 5120 &&
       (input.size(2) == 2304 ||
        (input.size(2) >= 512 && (input.size(2) % 256) == 0)));
  const bool is_draft_e16 = (w6s_draft_small_tile && input.size(0) == 16);
  const std::string& chosen_small = [&]() -> const std::string& {
    if (small_tile_mode == 2 && !pf_compact_32_library.empty()) {
      return pf_compact_32_library;
    }
    if (small_tile_mode == 1 && !pf_compact_16_library.empty()) {
      return pf_compact_16_library;
    }
    if (is_draft_e16) {
      if (is_gate_up && !draft_small_tile_gate_up_library.empty()) {
        return draft_small_tile_gate_up_library;
      }
      if (!draft_small_tile_library.empty()) {
        return draft_small_tile_library;
      }
    }
    if (is_gate_up) {
      if (input.size(1) == 32 && !small_tile_gate_up_cap32_library.empty()) {
        return small_tile_gate_up_cap32_library;
      }
      if (input.size(1) >= 96 && !small_tile_gate_up_cap96_library.empty()) {
        return small_tile_gate_up_cap96_library;
      }
      if (!small_tile_gate_up_library.empty()) {
        return small_tile_gate_up_library;
      }
    }
    return small_tile_library;
  }();
  static const int64_t w7g_small_tile_max_cap = []() {
    const char* e = std::getenv("XLLM_DSV41_W7G_W4A8_SMALL_TILE_MAX_CAP");
    return (e && e[0]) ? std::stoll(e) : int64_t{0};
  }();
  const bool cap_ok = (small_tile_mode > 0)
      ? (input.size(1) >= 32 && input.size(1) <= 768 && (input.size(1) % 32) == 0)
      : ((input.size(1) == 128 || input.size(1) == 96 ||
          input.size(1) == 64 || input.size(1) == 32 || input.size(1) == 16) &&
         (w7g_small_tile_max_cap <= 0 || input.size(1) <= w7g_small_tile_max_cap));
  // W8J: allow 48..96 groups (P2C decode) + cap=32..256 (%32==0) for compact lookup prefill!
  const bool use_small_tile = allow_small_tile && !chosen_small.empty() &&
                              per_token_scale &&
                              ((input.size(0) >= 48 && input.size(0) <= 96) ||
                               input.size(0) == 192 || is_draft_e16) &&
                              cap_ok &&
                              (is_gate_up || is_down);
  if (!use_small_tile && library_path.empty()) {
    torch::Tensor output =
        torch::zeros({input.size(0), input.size(1), weight.size(1)},
                     input.options().dtype(torch::kBFloat16));
    // Pure-MUSA fallback when no external MATE W4A8 .so is provided:
    // decode signed INT4 nibbles (low=even, high=odd, two's complement) + K128
    // BF16 weight scales and FP8-E4M3 activations + FP32 group128/per-token scales.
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
          input_scale.select(0, e)
              .narrow(0, 0, m)
              .repeat_interleave(per_token_scale ? k_dim : 128, /*dim=*/1);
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
  musaDeviceProp properties;
  CHECK(musaGetDeviceProperties(&properties, input.get_device()) ==
        musaSuccess);
  CHECK(use_small_tile || (input.size(1) % 128) == 0)
      << "Non-small-tile W4A8 kernel requires capacity % 128 == 0, got "
      << input.size(1);
  if (use_small_tile) {
    LOG_FIRST_N(INFO, 4) << "V41_W6H_W4_SMALL_TILE_ACTIVE K=" << input.size(2)
                         << " N=" << weight.size(1)
                         << " capacity=" << input.size(1)
                         << " groups=" << input.size(0)
                         << " provider=" << chosen_small;
  }
  const ffi::Function run = get_function_from_file(
      use_small_tile ? chosen_small : library_path,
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
      w9w_sm_cnt);
  return output;
}

namespace {
struct W9pConstScaleKey {
  int device_index;
  uint32_t scale_bits;
  bool operator<(const W9pConstScaleKey& o) const {
    if (device_index != o.device_index) return device_index < o.device_index;
    return scale_bits < o.scale_bits;
  }
};

std::mutex& w9p_const_scale_mutex() {
  static std::mutex mu;
  return mu;
}

std::map<W9pConstScaleKey, torch::Tensor>& w9p_const_scale_cache() {
  static std::map<W9pConstScaleKey, torch::Tensor> cache;
  return cache;
}

torch::Tensor w9p_get_const_scale_3d(const torch::Device& device,
                                     double scale_val,
                                     int64_t groups,
                                     int64_t cap) {
  const float fval = static_cast<float>(scale_val);
  uint32_t bits = 0;
  std::memcpy(&bits, &fval, sizeof(bits));
  const int64_t need = groups * cap;
  const W9pConstScaleKey key{static_cast<int>(device.index()), bits};
  std::lock_guard<std::mutex> lock(w9p_const_scale_mutex());
  auto& buf = w9p_const_scale_cache()[key];
  if (!buf.defined() || buf.numel() < need) {
    torch::DeviceGuard guard(device);
    const int64_t alloc = std::max<int64_t>(65536, need);
    buf = torch::full(
        {alloc},
        fval,
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
  }
  return buf.narrow(0, 0, need).view({groups, cap, 1});
}
}  // namespace

void deepseek_v41_w4a8_prewarm_const_scale(const torch::Device& device,
                                           double scale_val) {
  if (scale_val <= 0.0) return;
  (void)w9p_get_const_scale_3d(device, scale_val, 64, 512);
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
deepseek_v41_w4a8_masked_gemm_swiglu_fp8(const torch::Tensor& input,
                                         const torch::Tensor& input_scale,
                                         const torch::Tensor& weight,
                                         const torch::Tensor& weight_scale,
                                         const torch::Tensor& counts,
                                         double limit,
                                         double down_input_scale,
                                         int small_tile_mode) {
  if (down_input_scale <= 0.0 || !input.defined() ||
      input.device().type() != torch::kPrivateUse1) {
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
  const bool group_ok =
      (groups == 16) || (groups >= 48 && groups <= 96);
  const bool cap_ok = (small_tile_mode > 0)
                          ? (cap >= 32 && cap <= 768)
                          : (cap == 16 || cap == 32 || cap == 64 || cap == 96 || cap == 128);
  if (!group_ok || !cap_ok) {
    return std::nullopt;
  }

  static const std::string so_default = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_cap16 = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_CAP16_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_cap32 = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_CAP32_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_cap64 = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_CAP64_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_cap96 = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_CAP96_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_draft = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_DRAFT_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_pf16 = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_PF16_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_pf32 = []() {
    const char* p = std::getenv("XLLM_WAVE9P_GU_SWIGLU_PF32_SO");
    return p ? std::string(p) : std::string{};
  }();

  const std::string& chosen = [&]() -> const std::string& {
    if (small_tile_mode == 2 && !so_pf32.empty()) return so_pf32;
    if (small_tile_mode == 1 && !so_pf16.empty()) return so_pf16;
    if (groups == 16) {
      if (!so_draft.empty()) return so_draft;
      if (!so_cap32.empty()) return so_cap32;
    }
    if (cap == 16 && !so_cap16.empty()) return so_cap16;
    if (cap == 32 && !so_cap32.empty()) return so_cap32;
    if (cap == 64 && !so_cap64.empty()) return so_cap64;
    if (cap >= 96 && !so_cap96.empty()) return so_cap96;
    return so_default;
  }();
  if (chosen.empty()) {
    return std::nullopt;
  }

  torch::DeviceGuard guard(input.device());
  static const int64_t w9w_cap16_sm_mult = []() {
    const char* e = std::getenv("XLLM_DSV41_W9W_GU_CAP16_SM_MULT");
    return (e && e[0]) ? std::max<int64_t>(1, std::stoll(e)) : int64_t{1};
  }();
  int64_t sm_cnt = w9w_cached_sm_count(input.get_device());
  if (cap == 16 && groups >= 48 && w9w_cap16_sm_mult > 1) {
    sm_cnt *= w9w_cap16_sm_mult;
  }
  torch::Tensor output = torch::empty(
      {groups, cap, n_dim / 2},
      input.options().dtype(torch::kFloat8_e4m3fn));
  LOG_FIRST_N(INFO, 6) << "V41_W9P_FUSED_GU_SWIGLU_ACTIVE G=" << groups
                       << " cap=" << cap << " K=" << k_dim << " N=" << n_dim
                       << " mode=" << small_tile_mode << " sm=" << sm_cnt
                       << " so=" << chosen;
  const ffi::Function run = get_function_from_file(
      chosen, "mp31_masked_moe_gemm_w4a8_swiglu_fp8");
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
      1.0 / down_input_scale);
  torch::Tensor out_scale =
      w9p_get_const_scale_3d(input.device(), down_input_scale, groups, cap);
  return std::make_pair(std::move(output), std::move(out_scale));
}

torch::Tensor deepseek_v41_ragged_s4fp8_gemm(const torch::Tensor& input,
                                             const torch::Tensor& input_scale,
                                             const torch::Tensor& weight,
                                             const torch::Tensor& weight_scale,
                                             const torch::Tensor& labels,
                                             const std::string& directory) {
  return deepseek_v41_ragged_s4fp8_gemm(
      input, input_scale, weight, weight_scale, labels, directory, 128);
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
  static const std::string so_gu16 = []() {
    const char* p = std::getenv("XLLM_WAVE9S_RAGGED_GU_16_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_gu32 = []() {
    const char* p = std::getenv("XLLM_WAVE9S_RAGGED_GU_32_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_gu16_dyn = []() {
    const char* p = std::getenv("XLLM_WAVE9W_RAGGED_GU_16_DYNM_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_gu16_small_dyn = []() {
    const char* p = std::getenv("XLLM_WAVE9W_RAGGED_GU_16_SMALL_DYNM_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const std::string so_gu32_dyn = []() {
    const char* p = std::getenv("XLLM_WAVE9W_RAGGED_GU_32_DYNM_SO");
    return p ? std::string(p) : std::string{};
  }();
  static const int64_t mk_gu16_small_max_bound = []() {
    const char* p = std::getenv("XLLM_DSV41_MK_GU16_SMALL_MAX_BOUND");
    return (p && p[0]) ? std::stoll(p) : int64_t{7680};
  }();
  const bool use_dyn = live_m.defined();
  const bool use_gu16_small =
      use_dyn && alignment == 16 && input.size(0) <= mk_gu16_small_max_bound &&
      !so_gu16_small_dyn.empty();
  const std::string& chosen = use_dyn
      ? ((alignment == 16)
             ? (use_gu16_small ? so_gu16_small_dyn : so_gu16_dyn)
             : so_gu32_dyn)
      : ((alignment == 16) ? so_gu16 : so_gu32);
  CHECK(!chosen.empty()) << "Missing ragged GU SO for alignment=" << alignment << " dyn=" << use_dyn;
  torch::DeviceGuard guard(input.device());
  const int64_t base_sm = w9w_cached_sm_count(input.get_device());
  static const int64_t w10b_gu16_sm_mult = []() {
    const char* p = std::getenv("XLLM_DSV41_W10B_RAGGED_GU_16_SM_MULT");
    return (p && p[0]) ? std::max<int64_t>(1, std::stoll(p)) : int64_t{1};
  }();
  static const int64_t w10b_ragged16_max_padded = []() {
    const char* p = std::getenv("XLLM_DSV41_W10B_RAGGED_16_MAX_PADDED");
    return (p && p[0]) ? std::max<int64_t>(1360, std::stoll(p)) : int64_t{2048};
  }();
  static const int64_t w10b_gu32_sm_mult = []() {
    const char* p = std::getenv("XLLM_DSV41_W10B_RAGGED_GU_32_SM_MULT");
    return (p && p[0]) ? std::max<int64_t>(1, std::stoll(p)) : int64_t{2};
  }();
  const int64_t sm_cnt =
      (use_gu16_small || (use_dyn && alignment == 16 && input.size(0) <= w10b_ragged16_max_padded))
          ? (base_sm * w10b_gu16_sm_mult)
          : ((use_dyn && alignment == 32) ? (base_sm * w10b_gu32_sm_mult) : base_sm);
  if (sm_cnt > base_sm && alignment == 16 && input.size(0) > 1360) {
    LOG_FIRST_N(INFO, 2) << "V41_W5P_W10B_GU16_SM_MULT_EXTENDED padded="
                         << input.size(0) << " sm_cnt=" << sm_cnt;
  }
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
  if (use_dyn) {
    const ffi::Function run =
        get_function_from_file(chosen, "mp31_ragged_moe_gemm_w4a8_swiglu_fp8_dynm");
    run(to_ffi_tensor(input),
        to_ffi_tensor(input_scale),
        to_ffi_tensor(weight),
        to_ffi_tensor(weight_scale),
        to_ffi_tensor(out),
        to_ffi_tensor(labels),
        to_ffi_tensor(live_m),
        sm_cnt,
        limit,
        1.0 / down_input_scale);
  } else {
    const ffi::Function run =
        get_function_from_file(chosen, "mp31_ragged_moe_gemm_w4a8_swiglu_fp8");
    run(to_ffi_tensor(input),
        to_ffi_tensor(input_scale),
        to_ffi_tensor(weight),
        to_ffi_tensor(weight_scale),
        to_ffi_tensor(out),
        to_ffi_tensor(labels),
        sm_cnt,
        limit,
        1.0 / down_input_scale);
  }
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
  CHECK(alignment == 16 || alignment == 32 || alignment == 128 || alignment == 256);
  if (alignment == 16 || alignment == 32) {
    CHECK_EQ(input.size(0) % alignment, 0);
    CHECK_EQ(input.size(1), weight.size(2) * 2);
    static const std::string so_dn16 = []() {
      const char* p = std::getenv("XLLM_WAVE9S_RAGGED_DN_16_SO");
      return p ? std::string(p) : std::string{};
    }();
    static const std::string so_dn32 = []() {
      const char* p = std::getenv("XLLM_WAVE9S_RAGGED_DN_32_SO");
      return p ? std::string(p) : std::string{};
    }();
    static const std::string so_dn16_dyn = []() {
      const char* p = std::getenv("XLLM_WAVE9W_RAGGED_DN_16_DYNM_SO");
      return p ? std::string(p) : std::string{};
    }();
    static const std::string so_dn16_small_dyn = []() {
      const char* p = std::getenv("XLLM_WAVE9W_RAGGED_DN_16_SMALL_DYNM_SO");
      return p ? std::string(p) : std::string{};
    }();
    static const std::string so_dn32_dyn = []() {
      const char* p = std::getenv("XLLM_WAVE9W_RAGGED_DN_32_DYNM_SO");
      return p ? std::string(p) : std::string{};
    }();
    const bool use_dyn = live_m.defined();
    const std::string& chosen = use_dyn
        ? ((alignment == 16)
               ? ((input.size(0) <= 864 && !so_dn16_small_dyn.empty())
                      ? so_dn16_small_dyn
                      : so_dn16_dyn)
               : so_dn32_dyn)
        : ((alignment == 16) ? so_dn16 : so_dn32);
    CHECK(!chosen.empty()) << "Missing ragged DN SO for alignment=" << alignment << " dyn=" << use_dyn;
    torch::DeviceGuard guard(input.device());
    const int64_t base_sm = w9w_cached_sm_count(input.get_device());
    static const int64_t w10b_dn16_sm_mult = []() {
      const char* p = std::getenv("XLLM_DSV41_W10B_RAGGED_DN_16_SM_MULT");
      return (p && p[0]) ? std::max<int64_t>(1, std::stoll(p)) : int64_t{1};
    }();
    static const int64_t w10b_ragged16_max_padded = []() {
      const char* p = std::getenv("XLLM_DSV41_W10B_RAGGED_16_MAX_PADDED");
      return (p && p[0]) ? std::max<int64_t>(1360, std::stoll(p)) : int64_t{2048};
    }();
    static const int64_t w10b_dn32_sm_mult = []() {
      const char* p = std::getenv("XLLM_DSV41_W10B_RAGGED_DN_32_SM_MULT");
      return (p && p[0]) ? std::max<int64_t>(1, std::stoll(p)) : int64_t{1};
    }();
    const int64_t sm_cnt =
        (use_dyn && alignment == 16 && input.size(0) <= w10b_ragged16_max_padded)
            ? (base_sm * w10b_dn16_sm_mult)
            : ((use_dyn && alignment == 32) ? (base_sm * w10b_dn32_sm_mult) : base_sm);
    if (sm_cnt > base_sm && alignment == 16 && input.size(0) > 1360) {
      LOG_FIRST_N(INFO, 2) << "V41_W5P_W10B_DN16_SM_MULT_EXTENDED padded="
                           << input.size(0) << " sm_cnt=" << sm_cnt;
    }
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
    if (use_dyn) {
      const ffi::Function run =
          get_function_from_file(chosen, "mp31_ragged_moe_gemm_w4a8_bf16_dynm");
      run(to_ffi_tensor(input),
          to_ffi_tensor(input_scale),
          to_ffi_tensor(weight),
          to_ffi_tensor(weight_scale),
          to_ffi_tensor(out),
          to_ffi_tensor(labels),
          to_ffi_tensor(live_m),
          sm_cnt);
    } else {
      const ffi::Function run =
          get_function_from_file(chosen, "mp31_ragged_moe_gemm_w4a8_bf16");
      run(to_ffi_tensor(input),
          to_ffi_tensor(input_scale),
          to_ffi_tensor(weight),
          to_ffi_tensor(weight_scale),
          to_ffi_tensor(out),
          to_ffi_tensor(labels),
          sm_cnt);
    }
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
  struct Provider {
    std::string root;
    int64_t alignment;
    std::array<std::string, 2> symbol;
    explicit Provider(const std::string& path, int64_t m)
        : root(path), alignment(m) {
      std::ifstream stream(root + "/provider-progress.json");
      CHECK(stream.good()) << "Missing " << root << "/provider-progress.json";
      const auto record = nlohmann::json::parse(stream);
      for (int i = 0; i < 2; ++i)
        symbol[i] = record
                        .at("m" + std::to_string(alignment) + "-hint" +
                            std::to_string(i))
                        .at("launch")
                        .get<std::string>();
    }
  };
  const auto& provider = [&]() -> const Provider& {
    if (alignment == 256) {
      static const Provider wide(directory, 256);
      return wide;
    }
    static const Provider ordinary(directory, 128);
    return ordinary;
  }();
  CHECK_EQ(provider.root, directory);
  const int hint = (input.size(0) <= 192 * weight.size(0)) ? 1 : 0;
  const auto base = directory + "/provider/m" + std::to_string(alignment) +
                    "-hint" + std::to_string(hint);
  const auto run =
      get_function_from_file(base + "/launcher.so", provider.symbol[hint]);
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
