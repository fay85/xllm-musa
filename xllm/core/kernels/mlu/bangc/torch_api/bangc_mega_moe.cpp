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

#include "kernels/mlu/bangc/include/bangc_mega_moe.h"

#include <ATen/ATen.h>
#include <ATen/DeviceGuard.h>
#include <cnrt.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"

#define XLLM66_HOST_ONLY
#include "kernels/mlu/bangc/src/mega_moe/common.h"
#undef XLLM66_HOST_ONLY

namespace xllm::kernel::mlu::bangc {
namespace {

inline int64_t align64(int64_t bytes) { return (bytes + 63) & ~int64_t{63}; }

template <typename T>
inline const T* opt_ptr(const std::optional<torch::Tensor>& t) {
  if (!t.has_value() || !t->defined() || t->numel() == 0) {
    return nullptr;
  }
  return reinterpret_cast<const T*>(t->data_ptr());
}

inline const void* opt_void_ptr(const std::optional<torch::Tensor>& t) {
  if (!t.has_value() || !t->defined() || t->numel() == 0) {
    return nullptr;
  }
  return t->data_ptr();
}

torch::Tensor alloc_gate_scratch(int64_t t_local,
                                 int64_t d,
                                 int64_t e,
                                 int64_t wire_cols,
                                 const torch::TensorOptions& fp32) {
  const bool d_ok_q4 = ((d & 255) == 0) && ((d >> 2) <= 640);
  const bool small_batch = t_local < xllm66::kGateSplitPrefillMinRows;
  const bool p1_prefill_e = ((e & 127) == 0) && (e >= 128) && (e <= 512);
  const bool use_p1_prefill = (!small_batch || (e == 128) || (e == 384)) &&
                              (t_local <= xllm66::kGateSplitPrefillMaxRows) &&
                              p1_prefill_e && d_ok_q4 && (wire_cols * 2 >= e);
  const bool use_p1_decode_e512 =
      small_batch && (e == 512) && d_ok_q4 && (wire_cols * 2 >= e);
  const bool use_p1_decode_e256 = small_batch && !use_p1_decode_e512 &&
                                  (e == 256) && ((d & 511) == 0) &&
                                  ((d >> 3) <= 640) && (wire_cols >= 2 * e);
  if (use_p1_prefill || use_p1_decode_e512 || use_p1_decode_e256) {
    const int64_t cols = use_p1_prefill ? (e + 1) / 2 : wire_cols;
    return torch::empty({t_local, cols}, fp32);
  }
  return torch::Tensor();
}

int64_t mega_gate_wire_cols(int64_t hidden_size, int64_t topk, bool quantized) {
  const int64_t payload_bytes =
      quantized ? (hidden_size + 4) : (hidden_size * 2);
  const int64_t hidden_words = (payload_bytes + 3) >> 2;
  return hidden_words + 2 * topk;
}

}  // namespace

bool supports_mega_moe_expanded(torch::Device device,
                                int64_t hidden_size,
                                int64_t intermediate_size,
                                int64_t num_experts_per_rank,
                                MegaMoeDtype dtype,
                                int64_t w4_group_size) {
  if (!detail::supports_mtp592_union8(device)) {
    return false;
  }
  // W13/W2 prefill and decode tile builders operate on 128-column tiles
  // (D >> 7 and rem_I == 128).
  if (hidden_size <= 0 || hidden_size > xllm66::kMaxD ||
      (hidden_size % 128) != 0) {
    return false;
  }
  if (intermediate_size <= 0 || intermediate_size > xllm66::kMaxI ||
      (intermediate_size % 128) != 0) {
    return false;
  }
  if (num_experts_per_rank <= 0 || num_experts_per_rank > xllm66::kMaxELoc) {
    return false;
  }
  if (dtype != MegaMoeDtype::BF16 && dtype != MegaMoeDtype::W8A8 &&
      dtype != MegaMoeDtype::W4A8) {
    return false;
  }
  if (dtype == MegaMoeDtype::W8A8 || dtype == MegaMoeDtype::W4A8) {
    // W8A8/W4A8 prefill tile builders support base_I in {0, 512} with
    // rem_I in {0, 128, 256} (i.e. I in {128, 256, 512, 640, 768}).
    if ((intermediate_size % 128) != 0 || (intermediate_size & 511) == 384) {
      return false;
    }
  }
  if (dtype == MegaMoeDtype::W8A8 && w4_group_size > 0) {
    return false;
  }
  if (dtype == MegaMoeDtype::W4A8) {
    if (w4_group_size != 128 && w4_group_size != 256) {
      return false;
    }
    if ((hidden_size % w4_group_size) != 0 ||
        (intermediate_size % w4_group_size) != 0) {
      return false;
    }
    // W4A8 NRAM header reserves 25,600 B for per-IPU W13 group scales.
    if (2 * intermediate_size * (hidden_size / w4_group_size) > 25600) {
      return false;
    }
  }
  return true;
}

bool supports_mega_gate(torch::Device device,
                        int64_t hidden_size,
                        int64_t num_experts,
                        int64_t topk) {
  if (!detail::supports_mtp592_union8(device)) {
    return false;
  }
  if (hidden_size <= 0 || hidden_size > xllm66::kMaxD ||
      (hidden_size % 64) != 0) {
    return false;
  }
  if (num_experts <= 0 || num_experts > xllm66::kMaxE ||
      (num_experts % 64) != 0) {
    return false;
  }
  if (topk <= 0 || topk > xllm66::kMaxK || topk > num_experts) {
    return false;
  }
  return true;
}

bool supports_mega_moe(torch::Device device,
                       int64_t hidden_size,
                       int64_t intermediate_size,
                       int64_t num_total_experts,
                       int64_t num_experts_per_rank,
                       int64_t topk,
                       int64_t ep_size,
                       MegaMoeDtype dtype,
                       int64_t w4_group_size) {
  if (!supports_mega_moe_expanded(device,
                                  hidden_size,
                                  intermediate_size,
                                  num_experts_per_rank,
                                  dtype,
                                  w4_group_size)) {
    return false;
  }
  if (!supports_mega_gate(device, hidden_size, num_total_experts, topk)) {
    return false;
  }
  if (ep_size <= 0 || ep_size > 8 ||
      num_experts_per_rank * ep_size != num_total_experts) {
    return false;
  }
  return true;
}

namespace {

torch::Tensor mega_gate_impl(const torch::Tensor& x_local,
                             const torch::Tensor& gate_w,
                             const std::optional<torch::Tensor>& score_bias,
                             const std::optional<torch::Tensor>& input_smooth,
                             int64_t t_pad,
                             int64_t topk,
                             MegaGateScoring scoring,
                             bool norm_topk_prob,
                             float route_scale,
                             bool quantized,
                             MegaGateRoutes* routes) {
  CHECK(detail::check_tensor(x_local, torch::kBFloat16))
      << "mega_gate_forward: x_local must be contiguous BF16 MLU tensor";
  const auto device = x_local.device();
  CHECK(detail::supports_mtp592_union8(device))
      << "mega_gate_forward requires mtp_592 (>=8 clusters)";
  CHECK(detail::check_tensor(gate_w, torch::kBFloat16, device))
      << "mega_gate_forward: gate_w must be contiguous BF16 MLU tensor";
  CHECK_EQ(x_local.dim(), 2);
  CHECK_EQ(gate_w.dim(), 2);

  const int64_t t_local = x_local.size(0);
  const int64_t d = x_local.size(1);
  const int64_t e = gate_w.size(0);
  CHECK_EQ(gate_w.size(1), d);
  CHECK_GE(t_pad, t_local);
  CHECK(supports_mega_gate(device, d, e, topk));

  const torch::DeviceGuard guard(device);
  const int64_t wire_cols = mega_gate_wire_cols(d, topk, quantized);
  const auto fp32 = x_local.options().dtype(torch::kFloat32);
  torch::Tensor packed_out;
  float* direct_rw = nullptr;
  int32_t* direct_eid = nullptr;
  if (routes) {
    routes->reduce_weight = torch::empty({t_local, topk}, fp32);
    routes->expert_id =
        torch::empty({t_local, topk}, x_local.options().dtype(torch::kInt32));
    direct_rw = routes->reduce_weight.data_ptr<float>();
    direct_eid = routes->expert_id.data_ptr<int32_t>();
  } else {
    packed_out = torch::empty({t_pad, wire_cols}, fp32);
  }
  if (t_pad == 0) {
    return packed_out;
  }

  torch::Tensor bias_f32;
  const float* bias_ptr = nullptr;
  if (score_bias.has_value() && score_bias->defined() &&
      score_bias->numel() > 0) {
    CHECK(scoring == MegaGateScoring::SIGMOID)
        << "mega_gate_forward: score_bias is only supported with SIGMOID";
    CHECK_EQ(score_bias->device(), device)
        << "mega_gate_forward: score_bias must be on the same MLU device";
    CHECK_EQ(score_bias->numel(), e);
    bias_f32 = (score_bias->scalar_type() == torch::kFloat32 &&
                score_bias->is_contiguous())
                   ? *score_bias
                   : score_bias->to(torch::kFloat32).contiguous();
    bias_ptr = bias_f32.data_ptr<float>();
  }

  const float* smooth_ptr = nullptr;
  if (quantized && input_smooth.has_value() && input_smooth->defined() &&
      input_smooth->numel() > 0) {
    CHECK(detail::check_tensor(*input_smooth, torch::kFloat32, device));
    CHECK_EQ(input_smooth->numel(), d);
    smooth_ptr = input_smooth->data_ptr<float>();
  }

  const cnrtQueue_t stream = torch_mlu::getCurMLUStream();

  // Allocate split-K logits workspace sized to k_splits = 32 / (E / 64) for
  // T_local <= 32, or k_groups = max(k_splits / 4, 1) for 32 < T_local <= 96
  // (cluster-SRAM 4-way split-K reduction). Both mega_gate_forward and
  // mega_gate_direct go through this exact dispatch for bit-exact parity.
  constexpr int64_t kMaxFastDecodeT = 96;
  bool launched = false;
  if (t_local > 0 && t_local <= kMaxFastDecodeT && (e & 63) == 0) {
    const int64_t n_eblocks = e >> 6;
    if (n_eblocks > 0 && (32 % n_eblocks) == 0) {
      const int64_t k_splits = 32 / n_eblocks;
      const int64_t ws_splits =
          (t_local <= 32) ? k_splits : std::max<int64_t>(k_splits >> 2, 1);
      torch::Tensor ws_logits = torch::empty({ws_splits * t_local * e}, fp32);
      launched = xllm66::try_launch_mega_gate_decode_fast(
          reinterpret_cast<const bfloat16_t*>(x_local.data_ptr()),
          reinterpret_cast<const bfloat16_t*>(gate_w.data_ptr()),
          bias_ptr,
          smooth_ptr,
          packed_out.defined() ? packed_out.data_ptr<float>() : nullptr,
          direct_rw,
          direct_eid,
          ws_logits.data_ptr<float>(),
          static_cast<int32_t>(t_local),
          static_cast<int32_t>(t_pad),
          static_cast<int32_t>(d),
          static_cast<int32_t>(e),
          static_cast<int32_t>(topk),
          static_cast<int32_t>(scoring),
          norm_topk_prob ? 1 : 0,
          route_scale,
          quantized ? 1 : 0,
          stream);
    }
  }
  if (!launched) {
    torch::Tensor scratch =
        routes ? alloc_gate_scratch(t_local, d, e, wire_cols, fp32)
               : torch::Tensor();
    xllm66::launch_mega_gate(
        t_local > 0 ? reinterpret_cast<const bfloat16_t*>(x_local.data_ptr())
                    : nullptr,
        reinterpret_cast<const bfloat16_t*>(gate_w.data_ptr()),
        bias_ptr,
        smooth_ptr,
        routes ? (scratch.defined() ? scratch.data_ptr<float>() : nullptr)
               : packed_out.data_ptr<float>(),
        direct_rw,
        direct_eid,
        static_cast<int32_t>(t_local),
        static_cast<int32_t>(t_pad),
        static_cast<int32_t>(d),
        static_cast<int32_t>(e),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(scoring),
        norm_topk_prob ? 1 : 0,
        route_scale,
        quantized ? 1 : 0,
        stream);
  }
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  return packed_out;
}

}  // namespace

torch::Tensor mega_gate_forward(
    const torch::Tensor& x_local,
    const torch::Tensor& gate_w,
    const std::optional<torch::Tensor>& score_bias,
    const std::optional<torch::Tensor>& input_smooth,
    int64_t t_pad,
    int64_t topk,
    MegaGateScoring scoring,
    bool norm_topk_prob,
    float route_scale,
    bool quantized) {
  return mega_gate_impl(x_local,
                        gate_w,
                        score_bias,
                        input_smooth,
                        t_pad,
                        topk,
                        scoring,
                        norm_topk_prob,
                        route_scale,
                        quantized,
                        /*routes=*/nullptr);
}

MegaGateRoutes mega_gate_direct(const torch::Tensor& x_local,
                                const torch::Tensor& gate_w,
                                const std::optional<torch::Tensor>& score_bias,
                                int64_t topk,
                                MegaGateScoring scoring,
                                bool norm_topk_prob,
                                float route_scale,
                                bool quantized) {
  MegaGateRoutes routes;
  mega_gate_impl(x_local,
                 gate_w,
                 score_bias,
                 std::nullopt,
                 x_local.size(0),
                 topk,
                 scoring,
                 norm_topk_prob,
                 route_scale,
                 quantized,
                 &routes);
  return routes;
}

MegaGateDispatchOutput mega_gate_dispatch(
    const torch::Tensor& x_local,
    const torch::Tensor& gate_w,
    const std::optional<torch::Tensor>& score_bias,
    const std::optional<torch::Tensor>& input_smooth,
    torch::Tensor& dispatch_out,
    int64_t topk,
    MegaGateScoring scoring,
    bool norm_topk_prob,
    float route_scale,
    bool quantized) {
  CHECK(detail::check_tensor(x_local, torch::kBFloat16));
  const auto device = x_local.device();
  CHECK(detail::check_tensor(gate_w, torch::kBFloat16, device));
  CHECK_EQ(x_local.dim(), 2);
  CHECK_EQ(gate_w.dim(), 2);

  const int64_t t_local = x_local.size(0);
  const int64_t d = x_local.size(1);
  const int64_t e = gate_w.size(0);
  CHECK_EQ(gate_w.size(1), d);
  CHECK(supports_mega_gate(device, d, e, topk));
  CHECK_LE(t_local, 256);

  const int64_t disp_bytes = quantized ? (d + 4) : (d * 2);
  CHECK(dispatch_out.defined() && dispatch_out.device() == device &&
        dispatch_out.is_contiguous());
  const int64_t req_bytes = t_local * topk * disp_bytes;
  CHECK_GE(dispatch_out.numel() * dispatch_out.element_size(), req_bytes);
  const auto check_no_overlap = [&](const torch::Tensor& in, const char* name) {
    if (req_bytes <= 0 || !in.defined() || in.numel() == 0) {
      return;
    }
    int64_t span = 0;
    for (int64_t dim = 0; dim < in.dim(); ++dim) {
      if (in.size(dim) > 1) {
        span += (in.size(dim) - 1) * std::abs(in.stride(dim));
      }
    }
    const auto in_beg = reinterpret_cast<uintptr_t>(in.data_ptr());
    const auto in_end =
        in_beg + static_cast<uintptr_t>((span + 1) * in.element_size());
    const auto out_beg = reinterpret_cast<uintptr_t>(dispatch_out.data_ptr());
    const auto out_end = out_beg + static_cast<uintptr_t>(req_bytes);
    CHECK(out_end <= in_beg || in_end <= out_beg)
        << "mega_gate_dispatch: dispatch_out must not overlap " << name;
  };
  check_no_overlap(x_local, "x_local");
  check_no_overlap(gate_w, "gate_w");
  if (score_bias.has_value()) {
    check_no_overlap(*score_bias, "score_bias");
  }

  const torch::DeviceGuard guard(device);
  const auto fp32 = x_local.options().dtype(torch::kFloat32);
  const auto i32 = x_local.options().dtype(torch::kInt32);

  MegaGateDispatchOutput out;
  out.reduce_weight = torch::empty({t_local, topk}, fp32);
  out.combine_idx = torch::empty({t_local * topk}, i32);
  if (t_local == 0) {
    out.token_count = torch::zeros({e}, i32);
    return out;
  }
  out.token_count = torch::empty({e}, i32);

  torch::Tensor bias_f32;
  const float* bias_ptr = nullptr;
  if (score_bias.has_value() && score_bias->defined() &&
      score_bias->numel() > 0) {
    CHECK(scoring == MegaGateScoring::SIGMOID)
        << "mega_gate_dispatch: score_bias is only supported with SIGMOID";
    CHECK_EQ(score_bias->device(), device);
    CHECK_EQ(score_bias->numel(), e);
    bias_f32 = (score_bias->scalar_type() == torch::kFloat32 &&
                score_bias->is_contiguous())
                   ? *score_bias
                   : score_bias->to(torch::kFloat32).contiguous();
    bias_ptr = bias_f32.data_ptr<float>();
  }

  const float* smooth_ptr = nullptr;
  int32_t smooth_per_expert = 0;
  if (quantized && input_smooth.has_value() && input_smooth->defined() &&
      input_smooth->numel() > 0) {
    CHECK(detail::check_tensor(*input_smooth, torch::kFloat32, device));
    check_no_overlap(*input_smooth, "input_smooth");
    if (input_smooth->dim() == 1 && input_smooth->size(0) == d) {
      smooth_ptr = input_smooth->data_ptr<float>();
      smooth_per_expert = 0;
    } else {
      CHECK_EQ(input_smooth->dim(), 2);
      CHECK_EQ(input_smooth->size(0), e);
      CHECK_EQ(input_smooth->size(1), d);
      smooth_ptr = input_smooth->data_ptr<float>();
      smooth_per_expert = 1;
    }
  }

  auto eid_scratch = torch::empty({t_local * topk}, i32);
  const cnrtQueue_t stream = torch_mlu::getCurMLUStream();

  bool launched = false;
  if (t_local <= 32) {
    const int64_t n_eblocks = e >> 6;
    const int64_t k_splits =
        (n_eblocks > 0 && (32 % n_eblocks) == 0) ? (32 / n_eblocks) : 8;
    auto ws_logits =
        torch::empty({std::max<int64_t>(k_splits, 8) * t_local * e}, fp32);
    launched = xllm66::try_launch_gate_dispatch_fast(
        reinterpret_cast<const bfloat16_t*>(x_local.data_ptr()),
        reinterpret_cast<const bfloat16_t*>(gate_w.data_ptr()),
        bias_ptr,
        smooth_ptr,
        reinterpret_cast<int8_t*>(dispatch_out.data_ptr()),
        out.reduce_weight.data_ptr<float>(),
        out.combine_idx.data_ptr<int32_t>(),
        out.token_count.data_ptr<int32_t>(),
        ws_logits.data_ptr<float>(),
        eid_scratch.data_ptr<int32_t>(),
        static_cast<int32_t>(t_local),
        static_cast<int32_t>(d),
        static_cast<int32_t>(e),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(scoring),
        norm_topk_prob ? 1 : 0,
        route_scale,
        quantized ? 1 : 0,
        smooth_per_expert,
        stream);
  }
  if (!launched) {
    const int64_t wire_cols = mega_gate_wire_cols(d, topk, /*quantized=*/false);
    torch::Tensor scratch = alloc_gate_scratch(t_local, d, e, wire_cols, fp32);
    xllm66::launch_mega_gate_dispatch(
        reinterpret_cast<const bfloat16_t*>(x_local.data_ptr()),
        reinterpret_cast<const bfloat16_t*>(gate_w.data_ptr()),
        bias_ptr,
        smooth_ptr,
        scratch.defined() ? scratch.data_ptr<float>() : nullptr,
        eid_scratch.data_ptr<int32_t>(),
        reinterpret_cast<int8_t*>(dispatch_out.data_ptr()),
        out.reduce_weight.data_ptr<float>(),
        out.combine_idx.data_ptr<int32_t>(),
        out.token_count.data_ptr<int32_t>(),
        static_cast<int32_t>(t_local),
        static_cast<int32_t>(d),
        static_cast<int32_t>(e),
        static_cast<int32_t>(topk),
        static_cast<int32_t>(scoring),
        norm_topk_prob ? 1 : 0,
        route_scale,
        quantized ? 1 : 0,
        smooth_per_expert,
        stream);
  }
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  return out;
}

torch::Tensor shared_expert_forward(
    const torch::Tensor& x_local,
    const torch::Tensor& sh_w13,
    const std::optional<torch::Tensor>& sh_w13_scale,
    const torch::Tensor& sh_w2,
    const std::optional<torch::Tensor>& sh_w2_scale,
    const std::optional<torch::Tensor>& sh_input_smooth,
    const std::optional<torch::Tensor>& sh_act_smooth,
    const std::optional<torch::Tensor>& sh_gate_w,
    bool quantized,
    bool concurrent_allreduce) {
  CHECK(detail::check_tensor(x_local, torch::kBFloat16));
  const auto device = x_local.device();
  CHECK(detail::supports_mtp592_union8(device));
  CHECK_EQ(x_local.dim(), 2);
  const torch::DeviceGuard guard(device);

  const int64_t t_local = x_local.size(0);
  const int64_t d = x_local.size(1);
  CHECK_GT(d, 0);
  CHECK_LE(d, xllm66::kMaxD);
  CHECK_EQ(d % 64, 0);
  auto out = torch::empty({t_local, d}, x_local.options());
  if (t_local == 0) {
    return out;
  }

  const auto w_dtype = quantized ? torch::kInt8 : torch::kBFloat16;
  CHECK(detail::check_tensor(sh_w13, w_dtype, device));
  CHECK(detail::check_tensor(sh_w2, w_dtype, device));
  CHECK_EQ(sh_w13.dim(), 2);
  CHECK_EQ(sh_w2.dim(), 2);
  CHECK_EQ(sh_w13.size(1), d);
  CHECK_EQ(sh_w2.size(0), d);
  const int64_t i_sh = sh_w2.size(1);
  CHECK_GT(i_sh, 0);
  CHECK_LE(i_sh, xllm66::kMaxI);
  CHECK_EQ(i_sh % 64, 0);
  CHECK_EQ(sh_w13.size(0), 2 * i_sh);

  const bool has_sh_gate =
      sh_gate_w.has_value() && sh_gate_w->defined() && sh_gate_w->numel() > 0;
  if (has_sh_gate) {
    CHECK(detail::check_tensor(*sh_gate_w, torch::kBFloat16, device));
    CHECK_EQ(sh_gate_w->numel(), d);
  }
  if (quantized) {
    CHECK(sh_w13_scale.has_value() &&
          detail::check_tensor(*sh_w13_scale, torch::kFloat32, device));
    CHECK_EQ(sh_w13_scale->numel(), 2 * i_sh);
    CHECK(sh_w2_scale.has_value() &&
          detail::check_tensor(*sh_w2_scale, torch::kFloat32, device));
    CHECK_EQ(sh_w2_scale->numel(), d);
    CHECK(sh_input_smooth.has_value() &&
          detail::check_tensor(*sh_input_smooth, torch::kFloat32, device));
    CHECK_EQ(sh_input_smooth->numel(), d);
    CHECK(sh_act_smooth.has_value() &&
          detail::check_tensor(*sh_act_smooth, torch::kFloat32, device));
    CHECK_EQ(sh_act_smooth->numel(), i_sh);
  }

  const cnrtQueue_t stream = torch_mlu::getCurMLUStream();
  xllm66::launch_shared_expert(
      reinterpret_cast<const bfloat16_t*>(x_local.data_ptr()),
      sh_w13.data_ptr(),
      opt_ptr<float>(sh_w13_scale),
      sh_w2.data_ptr(),
      opt_ptr<float>(sh_w2_scale),
      opt_ptr<float>(sh_input_smooth),
      opt_ptr<float>(sh_act_smooth),
      has_sh_gate ? reinterpret_cast<const bfloat16_t*>(sh_gate_w->data_ptr())
                  : nullptr,
      reinterpret_cast<bfloat16_t*>(out.data_ptr()),
      static_cast<int32_t>(t_local),
      static_cast<int32_t>(d),
      static_cast<int32_t>(i_sh),
      quantized ? 1 : 0,
      has_sh_gate ? 1 : 0,
      stream,
      /*max_clusters=*/concurrent_allreduce ? 4 : 8);
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  return out;
}

MegaWireUnpacked mega_wire_unpack(
    const torch::Tensor& gathered_packed,
    const std::optional<torch::Tensor>& packed_local,
    const std::vector<int32_t>& row_tokens,
    int64_t ep_size,
    int64_t ep_rank,
    int64_t t_pad,
    int64_t hidden_size,
    int64_t topk,
    bool quantized) {
  CHECK(detail::check_tensor(gathered_packed, torch::kFloat32));
  const auto device = gathered_packed.device();
  CHECK(detail::supports_mtp592_union8(device));
  const torch::DeviceGuard guard(device);
  CHECK_GE(ep_size, 1);
  CHECK_LE(ep_size, 8);
  CHECK_GE(ep_rank, 0);
  CHECK_LT(ep_rank, ep_size);
  CHECK_GT(hidden_size, 0);
  CHECK_LE(hidden_size, xllm66::kMaxD);
  CHECK_GT(topk, 0);
  CHECK_LE(topk, xllm66::kMaxK);
  CHECK_GE(t_pad, 0);
  CHECK_EQ(static_cast<int64_t>(row_tokens.size()), ep_size);

  const int64_t wire_cols = mega_gate_wire_cols(hidden_size, topk, quantized);
  CHECK_EQ(gathered_packed.dim(), 2);
  CHECK_EQ(gathered_packed.size(1), wire_cols);
  CHECK_GE(gathered_packed.size(0), ep_size * t_pad);

  const float* packed_loc_ptr = nullptr;
  if (packed_local.has_value() && packed_local->defined() &&
      packed_local->numel() > 0) {
    CHECK(detail::check_tensor(*packed_local, torch::kFloat32, device));
    CHECK_EQ(packed_local->dim(), 2);
    CHECK_EQ(packed_local->size(1), wire_cols);
    CHECK_GE(packed_local->size(0), t_pad);
    packed_loc_ptr = packed_local->data_ptr<float>();
  }

  xllm66::RowTokens8 rt{};
  int64_t t_global = 0;
  for (int64_t r = 0; r < ep_size; ++r) {
    CHECK_GE(row_tokens[r], 0);
    CHECK_LE(row_tokens[r], t_pad);
    rt.n[r] = row_tokens[r];
    t_global += row_tokens[r];
  }

  auto opts = gathered_packed.options();
  MegaWireUnpacked out;
  out.x = torch::empty({t_global, hidden_size},
                       opts.dtype(quantized ? torch::kInt8 : torch::kBFloat16));
  if (quantized) {
    out.scale = torch::empty({t_global}, opts.dtype(torch::kFloat32));
  }
  out.reduce_weight =
      torch::empty({t_global, topk}, opts.dtype(torch::kFloat32));
  out.expert_id = torch::empty({t_global, topk}, opts.dtype(torch::kInt32));

  if (t_global == 0) {
    return out;
  }

  const cnrtQueue_t stream = torch_mlu::getCurMLUStream();
  xllm66::launch_mega_wire_unpack(
      gathered_packed.data_ptr<float>(),
      packed_loc_ptr,
      rt,
      static_cast<int32_t>(ep_size),
      static_cast<int32_t>(ep_rank),
      static_cast<int32_t>(t_pad),
      static_cast<int32_t>(t_global),
      static_cast<int32_t>(hidden_size),
      static_cast<int32_t>(topk),
      quantized ? 1 : 0,
      out.x.data_ptr(),
      quantized ? out.scale->data_ptr<float>() : nullptr,
      out.reduce_weight.data_ptr<float>(),
      out.expert_id.data_ptr<int32_t>(),
      stream);
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  return out;
}

torch::Tensor mega_moe_forward(const MegaMoeForwardParams& p) {
  CHECK(detail::check_tensor(p.x_local, torch::kBFloat16));
  const auto device = p.x_local.device();

  const torch::DeviceGuard guard(device);
  CHECK_EQ(p.x_local.dim(), 2);

  const int32_t dtype_code = static_cast<int32_t>(p.dtype);
  const bool quantized = (p.dtype != MegaMoeDtype::BF16);
  const auto w_dtype = quantized ? torch::kInt8 : torch::kBFloat16;
  CHECK(detail::check_tensor(p.w13, w_dtype, device));
  CHECK(detail::check_tensor(p.w2, w_dtype, device));
  CHECK_EQ(p.w13.dim(), 3);
  CHECK_EQ(p.w2.dim(), 3);

  const int64_t t_local = p.x_local.size(0);
  const int64_t d = p.x_local.size(1);
  const int64_t e_loc = p.w13.size(0);
  const int64_t i_dim = p.w13.size(1) / 2;

  CHECK(supports_mega_moe(device,
                          d,
                          i_dim,
                          p.num_total_experts,
                          e_loc,
                          p.topk,
                          p.ep_size,
                          p.dtype,
                          p.w4_group_size))
      << "Unsupported MegaMoE shape/config";
  CHECK_GE(p.ep_rank, 0);
  CHECK_LT(p.ep_rank, p.ep_size);
  const int64_t w13_k = (p.dtype == MegaMoeDtype::W4A8) ? (d / 2) : d;
  const int64_t w2_k = (p.dtype == MegaMoeDtype::W4A8) ? (i_dim / 2) : i_dim;
  CHECK_EQ(p.w13.size(1), 2 * i_dim);
  CHECK_EQ(p.w13.size(2), w13_k);
  CHECK_EQ(p.w2.size(0), e_loc);
  CHECK_EQ(p.w2.size(1), d);
  CHECK_EQ(p.w2.size(2), w2_k);
  if (quantized) {
    CHECK(p.w13_scale.has_value() &&
          detail::check_tensor(*p.w13_scale, torch::kFloat32, device));
    CHECK(p.w2_scale.has_value() &&
          detail::check_tensor(*p.w2_scale, torch::kFloat32, device));
    if (p.dtype == MegaMoeDtype::W4A8) {
      CHECK_EQ(p.w13_scale->dim(), 3);
      CHECK_EQ(p.w13_scale->size(0), d / p.w4_group_size);
      CHECK_EQ(p.w13_scale->size(1), e_loc);
      CHECK_EQ(p.w13_scale->size(2), 2 * i_dim);
      CHECK_EQ(p.w2_scale->dim(), 3);
      CHECK_EQ(p.w2_scale->size(0), i_dim / p.w4_group_size);
      CHECK_EQ(p.w2_scale->size(1), e_loc);
      CHECK_EQ(p.w2_scale->size(2), d);
    } else {
      CHECK_EQ(p.w13_scale->dim(), 2);
      CHECK_EQ(p.w13_scale->size(0), e_loc);
      CHECK_EQ(p.w13_scale->size(1), 2 * i_dim);
      CHECK_EQ(p.w2_scale->dim(), 2);
      CHECK_EQ(p.w2_scale->size(0), e_loc);
      CHECK_EQ(p.w2_scale->size(1), d);
    }
    if (p.input_smooth.has_value() && p.input_smooth->defined() &&
        p.input_smooth->numel() > 0) {
      CHECK(detail::check_tensor(*p.input_smooth, torch::kFloat32, device));
      CHECK_EQ(p.input_smooth->numel(), d);
    }
    if (p.act_smooth.has_value() && p.act_smooth->defined() &&
        p.act_smooth->numel() > 0) {
      CHECK(detail::check_tensor(*p.act_smooth, torch::kFloat32, device));
      CHECK_EQ(p.act_smooth->numel(), e_loc * i_dim);
    }
  }

  xllm66::RowTokens8 rt{};
  int64_t t_global = 0;
  int64_t gathered_rows = 0;
  int64_t t_pad = p.t_pad;
  const float* gathered_ptr = nullptr;
  const float* packed_loc_ptr = nullptr;
  const bfloat16_t* direct_x_ptr = nullptr;
  const float* direct_rw_ptr = nullptr;
  const int32_t* direct_eid_ptr = nullptr;

  if (p.direct_unpacked) {
    CHECK(p.direct_x.has_value() &&
          detail::check_tensor(*p.direct_x, torch::kBFloat16, device));
    CHECK(p.direct_rw.has_value() &&
          detail::check_tensor(*p.direct_rw, torch::kFloat32, device));
    CHECK(p.direct_eid.has_value() &&
          detail::check_tensor(*p.direct_eid, torch::kInt32, device));
    CHECK_EQ(p.direct_x->dim(), 2);
    CHECK_EQ(p.direct_x->size(1), d);
    t_global = p.direct_x->size(0);
    CHECK_EQ(p.direct_rw->dim(), 2);
    CHECK_EQ(p.direct_rw->size(0), t_global);
    CHECK_EQ(p.direct_rw->size(1), p.topk);
    CHECK_EQ(p.direct_eid->dim(), 2);
    CHECK_EQ(p.direct_eid->size(0), t_global);
    CHECK_EQ(p.direct_eid->size(1), p.topk);
    gathered_rows = t_global;
    t_pad = t_global;
    rt.n[0] = static_cast<int32_t>(t_global);
    direct_x_ptr =
        t_global > 0
            ? reinterpret_cast<const bfloat16_t*>(p.direct_x->data_ptr())
            : nullptr;
    direct_rw_ptr = t_global > 0 ? p.direct_rw->data_ptr<float>() : nullptr;
    direct_eid_ptr = t_global > 0 ? p.direct_eid->data_ptr<int32_t>() : nullptr;
  } else {
    CHECK(p.gathered_packed.has_value() &&
          detail::check_tensor(*p.gathered_packed, torch::kFloat32, device));
    CHECK_EQ(static_cast<int64_t>(p.row_tokens.size()), p.ep_size);
    const int64_t wire_cols = mega_gate_wire_cols(d, p.topk, quantized);
    CHECK_EQ(p.gathered_packed->dim(), 2);
    CHECK_EQ(p.gathered_packed->size(1), wire_cols);
    gathered_rows = p.gathered_packed->size(0);
    CHECK_EQ(gathered_rows, p.ep_size * t_pad);
    for (int64_t r = 0; r < p.ep_size; ++r) {
      CHECK_GE(p.row_tokens[static_cast<size_t>(r)], 0);
      CHECK_LE(p.row_tokens[static_cast<size_t>(r)], t_pad);
      rt.n[r] = p.row_tokens[static_cast<size_t>(r)];
      t_global += rt.n[r];
    }
    CHECK_EQ(t_local, rt.n[p.ep_rank]);
    gathered_ptr =
        gathered_rows > 0 ? p.gathered_packed->data_ptr<float>() : nullptr;
    if (p.packed_local.has_value() && p.packed_local->defined()) {
      CHECK(detail::check_tensor(*p.packed_local, torch::kFloat32, device));
      CHECK_EQ(p.packed_local->size(0), t_pad);
      CHECK_EQ(p.packed_local->size(1), wire_cols);
      packed_loc_ptr = t_pad > 0 ? p.packed_local->data_ptr<float>() : nullptr;
    } else if (gathered_ptr != nullptr && t_pad > 0) {
      packed_loc_ptr = gathered_ptr + (p.ep_rank * t_pad) * wire_cols;
    }
  }

  auto moe_out = torch::empty({gathered_rows, d}, p.x_local.options());
  if (gathered_rows == 0) {
    return moe_out;
  }

  const bool has_ext_sh = p.external_sh_out.has_value() &&
                          p.external_sh_out->defined() &&
                          p.external_sh_out->numel() > 0;
  const bool has_int_sh = !has_ext_sh && p.sh_w13.has_value() &&
                          p.sh_w13->defined() && p.sh_w2.has_value() &&
                          p.sh_w2->defined();
  // When neither external nor internal shared weights are supplied, set
  // use_external_sh_out=1 with external_sh_out=nullptr so Stage 2 runs
  // routed experts only (skips p15_shared and shared add in combine).
  const int32_t use_external_sh_out = has_int_sh ? 0 : 1;
  const bfloat16_t* ext_sh_ptr =
      has_ext_sh
          ? reinterpret_cast<const bfloat16_t*>(p.external_sh_out->data_ptr())
          : nullptr;

  int64_t i_sh = 0;
  bool has_shared_gate = false;
  if (has_ext_sh) {
    CHECK(detail::check_tensor(*p.external_sh_out, torch::kBFloat16, device));
    CHECK_EQ(p.external_sh_out->dim(), 2);
    CHECK_EQ(p.external_sh_out->size(0), t_local);
    CHECK_EQ(p.external_sh_out->size(1), d);
  }
  if (has_int_sh) {
    CHECK(detail::check_tensor(*p.sh_w13, w_dtype, device));
    CHECK(detail::check_tensor(*p.sh_w2, w_dtype, device));
    CHECK_EQ(p.sh_w13->dim(), 2);
    CHECK_EQ(p.sh_w2->dim(), 2);
    CHECK_EQ(p.sh_w13->size(1), d);
    CHECK_EQ(p.sh_w2->size(0), d);
    i_sh = p.sh_w2->size(1);
    CHECK_EQ(p.sh_w13->size(0), 2 * i_sh);
    CHECK_GT(i_sh, 0);
    CHECK_LE(i_sh, xllm66::kMaxI);
    CHECK_EQ(i_sh % 64, 0);
    if (quantized) {
      CHECK(p.sh_w13_scale.has_value() &&
            detail::check_tensor(*p.sh_w13_scale, torch::kFloat32, device));
      CHECK_EQ(p.sh_w13_scale->numel(), 2 * i_sh);
      CHECK(p.sh_w2_scale.has_value() &&
            detail::check_tensor(*p.sh_w2_scale, torch::kFloat32, device));
      CHECK_EQ(p.sh_w2_scale->numel(), d);
      CHECK(p.sh_input_smooth.has_value() &&
            detail::check_tensor(*p.sh_input_smooth, torch::kFloat32, device));
      CHECK_EQ(p.sh_input_smooth->numel(), d);
      CHECK(p.sh_act_smooth.has_value() &&
            detail::check_tensor(*p.sh_act_smooth, torch::kFloat32, device));
      CHECK_EQ(p.sh_act_smooth->numel(), i_sh);
    }
    has_shared_gate = p.sh_gate_w.has_value() && p.sh_gate_w->defined() &&
                      p.sh_gate_w->numel() > 0;
    if (has_shared_gate) {
      CHECK(detail::check_tensor(*p.sh_gate_w, torch::kBFloat16, device));
      CHECK_EQ(p.sh_gate_w->numel(), d);
    }
  }

  // Single flat 64B-aligned workspace tensor (MLU Graph capture & stream safe).
  // Note: macro_decode shared-expert one_round_2pair stores
  // 4*align_up((T_local+3)/4, 32) floats of gate scalars into ws.tok_rw, so
  // sz_tok_rw must cover that even for tiny T_global.
  const int64_t cap_t = std::max<int64_t>(t_global, 1);
  const int64_t cap_tk = cap_t * p.topk;
  const int64_t gval_slot_f =
      (((std::max<int64_t>(t_local, 1) + 3) / 4) + 31) & ~int64_t{31};
  const int64_t min_tok_rw_elems = std::max<int64_t>(cap_tk, 4 * gval_slot_f);
  const int64_t sz_e_cnt = align64(xllm66::kMaxELoc * sizeof(int32_t));
  const int64_t sz_e_off = align64((xllm66::kMaxELoc + 4) * sizeof(int32_t));
  const int64_t sz_tok_id =
      align64(std::max<int64_t>(cap_tk, 128) * sizeof(int32_t));
  const int64_t sz_tok_rw = align64(min_tok_rw_elems * sizeof(float));
  const int64_t sz_tok_nhit =
      align64(std::max<int64_t>(cap_t, 64) * sizeof(int32_t));
  const int64_t sz_tok_yrow =
      align64(std::max<int64_t>(cap_tk, 128) * sizeof(int32_t));
  const int64_t sz_tok_local_rw =
      align64(std::max<int64_t>(cap_tk, 128) * sizeof(float));
  const int64_t sz_compact_to_out =
      align64(std::max<int64_t>(cap_t, 64) * sizeof(int32_t));
  // Zero-copy wire-gather fastpath for large Prefill batches.
  const int64_t zc_min_t =
      (dtype_code == 0) ? ((d >= 2560) ? 1024 : 1536) : 512;
  const bool use_wire_zc = !p.direct_unpacked && t_global >= zc_min_t;
  // Direct BF16 prefill keeps token order, and zero-copy DP prefill reads
  // wire_bg directly; neither path touches ws.compact_x.
  const bool reuse_direct_x =
      p.direct_unpacked && !quantized && t_global > xllm66::kDirectSmallRows;
  const int64_t sz_compact_x =
      (use_wire_zc || (reuse_direct_x && t_local > xllm66::kDirectSmallRows))
          ? 0
          : align64(cap_t * d *
                    (quantized ? sizeof(int8_t) : sizeof(uint16_t)));
  const int64_t sz_compact_scale =
      quantized ? align64(std::max<int64_t>(cap_t, 64) * sizeof(float)) : 64;
  const int64_t csr_e_stride = (e_loc + 31) & ~int64_t{31};
  const int64_t csr_ntok_ipu = (cap_t + 31) >> 5;
  const int64_t csr_ntok_cl = (cap_t + 7) >> 3;
  const int64_t csr_tid_ipu = ((csr_ntok_ipu * p.topk) + 31) & ~int64_t{31};
  const int64_t csr_tid_cl = ((csr_ntok_cl * p.topk) + 31) & ~int64_t{31};
  const int64_t sz_csr_scratch =
      align64(std::max<int64_t>(8 * (2 * csr_e_stride + csr_tid_cl),
                                32 * (2 * csr_e_stride + csr_tid_ipu)) *
              sizeof(int32_t));
  const int64_t sz_y_loc = std::max<int64_t>(
      align64(std::max<int64_t>(cap_tk, 4 * cap_t) * d * sizeof(uint16_t)),
      sz_csr_scratch);
  const int64_t sh_row_elems = std::max<int64_t>(d, 2 * i_sh);
  const int64_t sz_sh_out =
      (has_int_sh && t_local > 0)
          ? align64(t_local * sh_row_elems * sizeof(uint16_t))
          : 64;

  const int64_t total_ws = sz_e_cnt + sz_e_off + sz_tok_id + sz_tok_rw +
                           sz_tok_nhit + sz_tok_yrow + sz_tok_local_rw +
                           sz_compact_to_out + sz_compact_x + sz_compact_scale +
                           sz_y_loc + sz_sh_out;
  auto ws_buf =
      torch::empty({total_ws}, p.x_local.options().dtype(torch::kUInt8));
  uint8_t* base = ws_buf.data_ptr<uint8_t>();
  int64_t off = 0;
  auto take = [&](int64_t bytes) -> void* {
    void* ptr = base + off;
    off += bytes;
    return ptr;
  };

  xllm66::MoeWsPtrs ws{};
  ws.e_cnt = static_cast<int32_t*>(take(sz_e_cnt));
  ws.e_off = static_cast<int32_t*>(take(sz_e_off));
  ws.tok_id = static_cast<int32_t*>(take(sz_tok_id));
  ws.tok_rw = static_cast<float*>(take(sz_tok_rw));
  ws.tok_nhit = static_cast<int32_t*>(take(sz_tok_nhit));
  ws.tok_yrow = static_cast<int32_t*>(take(sz_tok_yrow));
  ws.tok_local_rw = static_cast<float*>(take(sz_tok_local_rw));
  ws.compact_to_out = static_cast<int32_t*>(take(sz_compact_to_out));
  ws.compact_x = sz_compact_x ? take(sz_compact_x) : nullptr;
  ws.compact_scale = static_cast<float*>(take(sz_compact_scale));
  ws.y_loc = static_cast<bfloat16_t*>(take(sz_y_loc));
  auto* sh_out_buf = static_cast<bfloat16_t*>(take(sz_sh_out));

  if (use_wire_zc) {
    const int64_t wire_cols = mega_gate_wire_cols(d, p.topk, quantized);
    ws.wire_bg = gathered_ptr;
    ws.wire_loc = packed_loc_ptr;
    ws.wire_stride_bytes = static_cast<int32_t>(wire_cols * sizeof(float));
    ws.wire_ep_row0 = static_cast<int32_t>(p.ep_rank * t_pad);
  } else {
    ws.wire_bg = nullptr;
    ws.wire_loc = nullptr;
    ws.wire_stride_bytes = 0;
    ws.wire_ep_row0 = 0;
  }

  const cnrtQueue_t stream = torch_mlu::getCurMLUStream();

  const bfloat16_t* x_loc_ptr =
      t_local > 0 ? reinterpret_cast<const bfloat16_t*>(p.x_local.data_ptr())
                  : nullptr;
  const float* in_smooth_ptr = opt_ptr<float>(p.input_smooth);

  // Fast path: Single Union8 MacroDecode kernel (T_global <= 256, T_local <=
  // 64, gathered_rows <= 256).
  if (xllm66::try_launch_macro_decode(
          x_loc_ptr,
          in_smooth_ptr,
          gathered_ptr,
          packed_loc_ptr,
          direct_x_ptr,
          direct_rw_ptr,
          direct_eid_ptr,
          ext_sh_ptr,
          p.w13.data_ptr(),
          opt_ptr<float>(p.w13_scale),
          opt_ptr<float>(p.act_smooth),
          p.w2.data_ptr(),
          opt_ptr<float>(p.w2_scale),
          opt_void_ptr(p.sh_w13),
          opt_ptr<float>(p.sh_w13_scale),
          opt_void_ptr(p.sh_w2),
          opt_ptr<float>(p.sh_w2_scale),
          opt_ptr<float>(p.sh_input_smooth),
          opt_ptr<float>(p.sh_act_smooth),
          opt_ptr<bfloat16_t>(p.sh_gate_w),
          reinterpret_cast<bfloat16_t*>(moe_out.data_ptr()),
          sh_out_buf,
          rt,
          dtype_code,
          has_shared_gate ? 1 : 0,
          static_cast<int32_t>(p.ep_size),
          static_cast<int32_t>(p.ep_rank),
          static_cast<int32_t>(t_local),
          static_cast<int32_t>(t_pad),
          static_cast<int32_t>(t_global),
          static_cast<int32_t>(gathered_rows),
          static_cast<int32_t>(d),
          static_cast<int32_t>(i_dim),
          static_cast<int32_t>(i_sh),
          static_cast<int32_t>(p.num_total_experts),
          static_cast<int32_t>(p.topk),
          static_cast<int32_t>(p.w4_group_size),
          p.direct_unpacked ? 1 : 0,
          use_external_sh_out,
          ws,
          stream)) {
    CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
    return moe_out;
  }

  // Prefill / Large-T fused pipeline: Unpack+CSR -> Routed -> Shared ->
  // Combine.
  if (t_global > 0) {
    xllm66::launch_moe_unpack_and_csr(gathered_ptr,
                                      packed_loc_ptr,
                                      direct_x_ptr,
                                      direct_rw_ptr,
                                      direct_eid_ptr,
                                      in_smooth_ptr,
                                      rt,
                                      static_cast<int32_t>(p.ep_size),
                                      static_cast<int32_t>(p.ep_rank),
                                      static_cast<int32_t>(t_local),
                                      static_cast<int32_t>(t_pad),
                                      static_cast<int32_t>(t_global),
                                      static_cast<int32_t>(d),
                                      static_cast<int32_t>(p.num_total_experts),
                                      static_cast<int32_t>(p.topk),
                                      quantized ? 1 : 0,
                                      p.direct_unpacked ? 1 : 0,
                                      ws,
                                      stream);

    if (p.dtype == MegaMoeDtype::BF16) {
      xllm66::launch_mega_moe_bf16_routed(
          reuse_direct_x ? direct_x_ptr
                         : static_cast<const bfloat16_t*>(ws.compact_x),
          reinterpret_cast<const bfloat16_t*>(p.w13.data_ptr()),
          reinterpret_cast<const bfloat16_t*>(p.w2.data_ptr()),
          static_cast<int32_t>(e_loc),
          static_cast<int32_t>(d),
          static_cast<int32_t>(i_dim),
          static_cast<int32_t>(t_global),
          ws,
          stream);
    } else if (p.dtype == MegaMoeDtype::W8A8) {
      xllm66::launch_mega_moe_w8a8_routed(p.w13.data_ptr<int8_t>(),
                                          p.w13_scale->data_ptr<float>(),
                                          opt_ptr<float>(p.act_smooth),
                                          p.w2.data_ptr<int8_t>(),
                                          p.w2_scale->data_ptr<float>(),
                                          static_cast<int32_t>(e_loc),
                                          static_cast<int32_t>(d),
                                          static_cast<int32_t>(i_dim),
                                          static_cast<int32_t>(t_global),
                                          ws,
                                          stream);
    } else {
      xllm66::launch_mega_moe_w4a8_routed(p.w13.data_ptr<int8_t>(),
                                          p.w13_scale->data_ptr<float>(),
                                          opt_ptr<float>(p.act_smooth),
                                          p.w2.data_ptr<int8_t>(),
                                          p.w2_scale->data_ptr<float>(),
                                          static_cast<int32_t>(e_loc),
                                          static_cast<int32_t>(d),
                                          static_cast<int32_t>(i_dim),
                                          static_cast<int32_t>(p.w4_group_size),
                                          static_cast<int32_t>(t_global),
                                          ws,
                                          stream);
    }
  }

  const bfloat16_t* sh_ptr = nullptr;
  if (t_local > 0) {
    if (has_ext_sh) {
      sh_ptr = ext_sh_ptr;
    } else if (has_int_sh) {
      xllm66::launch_shared_expert(x_loc_ptr,
                                   p.sh_w13->data_ptr(),
                                   opt_ptr<float>(p.sh_w13_scale),
                                   p.sh_w2->data_ptr(),
                                   opt_ptr<float>(p.sh_w2_scale),
                                   opt_ptr<float>(p.sh_input_smooth),
                                   opt_ptr<float>(p.sh_act_smooth),
                                   opt_ptr<bfloat16_t>(p.sh_gate_w),
                                   sh_out_buf,
                                   static_cast<int32_t>(t_local),
                                   static_cast<int32_t>(d),
                                   static_cast<int32_t>(i_sh),
                                   quantized ? 1 : 0,
                                   has_shared_gate ? 1 : 0,
                                   stream);
      sh_ptr = sh_out_buf;
    }
  }

  xllm66::launch_moe_combine_repad(
      reinterpret_cast<bfloat16_t*>(moe_out.data_ptr()),
      sh_ptr,
      rt,
      static_cast<int32_t>(p.ep_size),
      static_cast<int32_t>(p.ep_rank),
      static_cast<int32_t>(t_local),
      static_cast<int32_t>(t_pad),
      static_cast<int32_t>(t_global),
      static_cast<int32_t>(gathered_rows),
      static_cast<int32_t>(d),
      static_cast<int32_t>(p.topk),
      p.direct_unpacked ? 1 : 0,
      ws,
      stream);
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  return moe_out;
}

torch::Tensor mega_moe_expanded_forward(const MegaMoeExpandedParams& p) {
  const bool quantized = (p.dtype != MegaMoeDtype::BF16);
  const auto a_dtype = quantized ? torch::kInt8 : torch::kBFloat16;
  const auto w_dtype = quantized ? torch::kInt8 : torch::kBFloat16;

  CHECK(detail::check_tensor(p.x, a_dtype));
  const auto device = p.x.device();
  const torch::DeviceGuard guard(device);
  CHECK_EQ(p.x.dim(), 2);

  CHECK(detail::check_tensor(p.token_count, torch::kInt32, device));
  CHECK_EQ(p.token_count.dim(), 1);
  CHECK(detail::check_tensor(p.w13, w_dtype, device));
  CHECK(detail::check_tensor(p.w2, w_dtype, device));
  CHECK_EQ(p.w13.dim(), 3);
  CHECK_EQ(p.w2.dim(), 3);

  const int64_t m_cap = p.x.size(0);
  CHECK_GE(m_cap, 0);
  CHECK_LE(m_cap, static_cast<int64_t>(std::numeric_limits<int32_t>::max()));
  const int64_t d = p.x.size(1);
  const int64_t e_loc = p.w13.size(0);
  const int64_t i_dim = p.w13.size(1) / 2;

  CHECK_EQ(p.token_count.size(0), e_loc);
  CHECK(supports_mega_moe_expanded(
      device, d, i_dim, e_loc, p.dtype, p.w4_group_size))
      << "Unsupported MegaMoE expanded shape/config";

  const int64_t w13_k = (p.dtype == MegaMoeDtype::W4A8) ? (d / 2) : d;
  const int64_t w2_k = (p.dtype == MegaMoeDtype::W4A8) ? (i_dim / 2) : i_dim;
  CHECK_EQ(p.w13.size(1), 2 * i_dim);
  CHECK_EQ(p.w13.size(2), w13_k);
  CHECK_EQ(p.w2.size(0), e_loc);
  CHECK_EQ(p.w2.size(1), d);
  CHECK_EQ(p.w2.size(2), w2_k);

  if (quantized) {
    CHECK(p.x_scale.has_value() &&
          detail::check_tensor(*p.x_scale, torch::kFloat32, device));
    CHECK_EQ(p.x_scale->numel(), m_cap);
    CHECK(p.w13_scale.has_value() &&
          detail::check_tensor(*p.w13_scale, torch::kFloat32, device));
    CHECK(p.w2_scale.has_value() &&
          detail::check_tensor(*p.w2_scale, torch::kFloat32, device));
    if (p.dtype == MegaMoeDtype::W4A8) {
      CHECK_EQ(p.w13_scale->dim(), 3);
      CHECK_EQ(p.w13_scale->size(0), d / p.w4_group_size);
      CHECK_EQ(p.w13_scale->size(1), e_loc);
      CHECK_EQ(p.w13_scale->size(2), 2 * i_dim);
      CHECK_EQ(p.w2_scale->dim(), 3);
      CHECK_EQ(p.w2_scale->size(0), i_dim / p.w4_group_size);
      CHECK_EQ(p.w2_scale->size(1), e_loc);
      CHECK_EQ(p.w2_scale->size(2), d);
    } else {
      CHECK_EQ(p.w13_scale->dim(), 2);
      CHECK_EQ(p.w13_scale->size(0), e_loc);
      CHECK_EQ(p.w13_scale->size(1), 2 * i_dim);
      CHECK_EQ(p.w2_scale->dim(), 2);
      CHECK_EQ(p.w2_scale->size(0), e_loc);
      CHECK_EQ(p.w2_scale->size(1), d);
    }
    if (p.act_smooth.has_value() && p.act_smooth->defined() &&
        p.act_smooth->numel() > 0) {
      CHECK(detail::check_tensor(*p.act_smooth, torch::kFloat32, device));
      CHECK_EQ(p.act_smooth->numel(), e_loc * i_dim);
    }
  }

  auto out = torch::empty({m_cap, d}, p.x.options().dtype(torch::kBFloat16));
  if (m_cap == 0) {
    return out;
  }

  xllm66::MoeWsPtrs ws{};
  ws.e_cnt = p.token_count.data_ptr<int32_t>();
  ws.e_off = nullptr;   // computed on-device by MPU prefix sum
  ws.tok_id = nullptr;  // contiguous pre-expanded input rows
  ws.compact_x = p.x.data_ptr();
  ws.compact_scale = quantized ? p.x_scale->data_ptr<float>() : nullptr;
  ws.y_loc = reinterpret_cast<bfloat16_t*>(out.data_ptr());
  ws.wire_stride_bytes = 0;
  ws.compact_cap = static_cast<int32_t>(m_cap);

  const cnrtQueue_t stream = torch_mlu::getCurMLUStream();
  if (p.dtype == MegaMoeDtype::BF16) {
    xllm66::launch_mega_moe_bf16_routed(
        reinterpret_cast<const bfloat16_t*>(p.x.data_ptr()),
        reinterpret_cast<const bfloat16_t*>(p.w13.data_ptr()),
        reinterpret_cast<const bfloat16_t*>(p.w2.data_ptr()),
        static_cast<int32_t>(e_loc),
        static_cast<int32_t>(d),
        static_cast<int32_t>(i_dim),
        static_cast<int32_t>(m_cap),
        ws,
        stream);
  } else if (p.dtype == MegaMoeDtype::W8A8) {
    xllm66::launch_mega_moe_w8a8_routed(
        reinterpret_cast<const int8_t*>(p.w13.data_ptr()),
        opt_ptr<float>(p.w13_scale),
        opt_ptr<float>(p.act_smooth),
        reinterpret_cast<const int8_t*>(p.w2.data_ptr()),
        opt_ptr<float>(p.w2_scale),
        static_cast<int32_t>(e_loc),
        static_cast<int32_t>(d),
        static_cast<int32_t>(i_dim),
        static_cast<int32_t>(m_cap),
        ws,
        stream);
  } else if (p.dtype == MegaMoeDtype::W4A8) {
    const int64_t t_hint = (p.max_tokens_hint > 0 && p.max_tokens_hint < m_cap)
                               ? p.max_tokens_hint
                               : m_cap;
    xllm66::launch_mega_moe_w4a8_routed(
        reinterpret_cast<const int8_t*>(p.w13.data_ptr()),
        opt_ptr<float>(p.w13_scale),
        opt_ptr<float>(p.act_smooth),
        reinterpret_cast<const int8_t*>(p.w2.data_ptr()),
        opt_ptr<float>(p.w2_scale),
        static_cast<int32_t>(e_loc),
        static_cast<int32_t>(d),
        static_cast<int32_t>(i_dim),
        static_cast<int32_t>(p.w4_group_size),
        static_cast<int32_t>(t_hint),
        ws,
        stream);
  } else {
    LOG(FATAL) << "Unsupported MegaMoeDtype";
  }
  CHECK_EQ(cnrtGetLastError(), cnrtSuccess);
  return out;
}

}  // namespace xllm::kernel::mlu::bangc
