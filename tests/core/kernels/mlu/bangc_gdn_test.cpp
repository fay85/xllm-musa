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

#include "kernels/mlu/bangc/include/bangc_gdn.h"

#include <framework/core/MLUStream.h>
#include <framework/core/device.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "kernels/mlu/bangc/include/w8a8_linear.h"

namespace xllm::kernel::mlu::bangc {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr double kDefaultEps = 1.0e-6;

struct RawWeights {
  torch::Tensor in_norm_w;
  torch::Tensor w_qkv;
  torch::Tensor w_z;
  torch::Tensor w_b;
  torch::Tensor w_a;
  torch::Tensor w_o;
  torch::Tensor conv_w;  // [C, 4]
  torch::Tensor a_log;
  torch::Tensor dt_bias;
  torch::Tensor norm_w;
};

RawWeights make_weights(int64_t hidden_size,
                        int64_t hk,
                        int64_t hv,
                        const torch::Device& device,
                        int64_t seed) {
  torch::manual_seed(seed);
  const int64_t conv_ch = (2 * hk + hv) * kHeadDim;
  const int64_t val_size = hv * kHeadDim;
  const auto rand_bf16 = [&](torch::IntArrayRef shape, double scale) {
    return (torch::randn(shape, torch::kFloat32) * scale)
        .to(torch::kBFloat16)
        .to(device)
        .contiguous();
  };
  RawWeights w;
  w.in_norm_w = rand_bf16({hidden_size}, 0.1);
  const double in_scale = 1.0 / std::sqrt(static_cast<double>(hidden_size));
  const double out_scale = 1.0 / std::sqrt(static_cast<double>(val_size));
  w.w_qkv = rand_bf16({conv_ch, hidden_size}, in_scale);
  w.w_z = rand_bf16({val_size, hidden_size}, in_scale);
  w.w_b = rand_bf16({hv, hidden_size}, in_scale);
  w.w_a = rand_bf16({hv, hidden_size}, in_scale);
  w.w_o = rand_bf16({hidden_size, val_size}, out_scale);
  w.conv_w = rand_bf16({conv_ch, 4}, 0.25);
  w.a_log = rand_bf16({hv}, 0.5);
  w.dt_bias = rand_bf16({hv}, 0.5);
  w.norm_w = (torch::ones({kHeadDim}, torch::kFloat32) +
              torch::randn({kHeadDim}, torch::kFloat32) * 0.1)
                 .to(torch::kBFloat16)
                 .to(device)
                 .contiguous();
  return w;
}

GdnCommWeights pack_from_raw(const RawWeights& w,
                             int64_t hk,
                             int64_t hv,
                             GdnGateType gate_type) {
  return pack_gdn_comm_weights(w.w_qkv,
                               w.w_z,
                               w.w_b,
                               w.w_a,
                               w.w_o,
                               w.conv_w,
                               w.a_log,
                               w.dt_bias,
                               w.norm_w,
                               hk,
                               hv,
                               gate_type);
}

// Pure CPU FP32 reference for Stages 0 -> 6 (or 1 -> 6 when !use_input_norm).
// Matches exact padding semantics: slot <= 0 leaves conv_cache & ssm_cache
// untouched and produces 0.0 in out while preserving residual_out.
std::tuple<torch::Tensor, std::optional<torch::Tensor>> run_gdn_comm_ref_cpu(
    const torch::Tensor& x_in,
    const std::optional<torch::Tensor>& residual_in,
    bool use_input_norm,
    double eps,
    const RawWeights& w,
    int64_t hk,
    int64_t hv,
    GdnGateType gate_type,
    torch::Tensor& conv_cache_cpu,
    torch::Tensor& ssm_cache_cpu,
    const torch::Tensor& conv_indices_cpu,
    const torch::Tensor& slots_cpu,
    const torch::Tensor& starts_cpu,
    const torch::Tensor& accepted_cpu,
    const torch::Tensor& initial_cpu,
    GdnPhase phase) {
  const int64_t num_tokens = x_in.size(0);
  const int64_t hidden_size = x_in.size(1);
  const int64_t conv_ch = (2 * hk + hv) * kHeadDim;
  const int64_t val_size = hv * kHeadDim;
  const int64_t group_size = hv / hk;
  const int64_t batch_size = conv_indices_cpu.numel();
  const bool is_verify = (phase == GdnPhase::VERIFY);

  torch::Tensor x_f32 = x_in.to(torch::kCPU).to(torch::kFloat32);
  torch::Tensor act_f32;
  std::optional<torch::Tensor> res_out_opt = std::nullopt;
  if (use_input_norm) {
    torch::Tensor res_f32;
    if (residual_in.has_value() && residual_in->defined()) {
      res_f32 = x_f32 + residual_in->to(torch::kCPU).to(torch::kFloat32);
    } else {
      res_f32 = x_f32.clone();
    }
    res_f32 = res_f32.to(torch::kBFloat16).to(torch::kFloat32);
    res_out_opt = res_f32.to(torch::kBFloat16);
    torch::Tensor gamma = w.in_norm_w.to(torch::kCPU).to(torch::kFloat32);
    torch::Tensor inv_rms =
        torch::rsqrt(res_f32.square().mean(/*dim=*/-1, /*keepdim=*/true) + eps);
    act_f32 = (res_f32 * inv_rms * (1.0f + gamma))
                  .to(torch::kBFloat16)
                  .to(torch::kFloat32);
  } else {
    act_f32 = x_f32;
  }

  torch::Tensor qkv_all =
      torch::linear(act_f32, w.w_qkv.to(torch::kCPU).to(torch::kFloat32));
  torch::Tensor z_all =
      torch::linear(act_f32, w.w_z.to(torch::kCPU).to(torch::kFloat32))
          .view({num_tokens, hv, kHeadDim});
  torch::Tensor b_all =
      torch::linear(act_f32, w.w_b.to(torch::kCPU).to(torch::kFloat32));
  torch::Tensor a_all =
      torch::linear(act_f32, w.w_a.to(torch::kCPU).to(torch::kFloat32));

  torch::Tensor conv_w_f32 =
      w.conv_w.to(torch::kCPU).to(torch::kFloat32).view({conv_ch, 1, 4});
  torch::Tensor a_log_f32 = w.a_log.to(torch::kCPU).to(torch::kFloat32);
  torch::Tensor dt_bias_f32 = w.dt_bias.to(torch::kCPU).to(torch::kFloat32);
  torch::Tensor norm_w_f32 = w.norm_w.to(torch::kCPU).to(torch::kFloat32);

  torch::Tensor starts_i64 = starts_cpu.to(torch::kCPU).to(torch::kInt64);
  torch::Tensor cidx_i64 = conv_indices_cpu.to(torch::kCPU).to(torch::kInt64);
  torch::Tensor slots_2d =
      (slots_cpu.dim() == 1 ? slots_cpu.unsqueeze(/*dim=*/1) : slots_cpu)
          .to(torch::kCPU)
          .to(torch::kInt64);
  torch::Tensor acc_i64 = accepted_cpu.to(torch::kCPU).to(torch::kInt64);
  torch::Tensor init_b = initial_cpu.to(torch::kCPU).to(torch::kBool);

  torch::Tensor y_all =
      torch::zeros({num_tokens, hv, kHeadDim}, torch::kFloat32);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

  for (int64_t r = 0; r < batch_size; ++r) {
    const int64_t bos = starts_i64[r].item<int64_t>();
    const int64_t eos = starts_i64[r + 1].item<int64_t>();
    const int64_t qlen = eos - bos;
    if (qlen <= 0) {
      continue;
    }
    const int64_t cidx = cidx_i64[r].item<int64_t>();
    const int64_t acc = acc_i64[r].item<int64_t>() - 1;
    const int64_t slot0 = slots_2d[r][0].item<int64_t>();
    const int64_t lslot =
        (acc <= 0 || slot0 <= 0) ? slot0 : slots_2d[r][acc].item<int64_t>();
    if (cidx <= 0 || slot0 <= 0 || lslot <= 0) {
      continue;
    }
    const bool has_init = init_b[r].item<bool>();

    torch::Tensor conv_row = conv_cache_cpu[cidx].to(torch::kFloat32);
    torch::Tensor history =
        has_init ? conv_row.narrow(/*dim=*/0, /*start=*/acc, /*length=*/3)
                 : torch::zeros({3, conv_ch}, torch::kFloat32);
    torch::Tensor qkv_req = qkv_all.narrow(/*dim=*/0, bos, qlen);
    torch::Tensor window = torch::cat({history, qkv_req}, /*dim=*/0);

    // Update conv_cache in-place
    torch::Tensor new_conv =
        is_verify ? window.narrow(/*dim=*/0, /*start=*/1, /*length=*/2 + qlen)
                  : window.narrow(/*dim=*/0, /*start=*/qlen, /*length=*/3);
    conv_cache_cpu[cidx]
        .narrow(/*dim=*/0, /*start=*/0, /*length=*/new_conv.size(0))
        .copy_(new_conv.to(torch::kBFloat16));

    // Causal Conv1D + SiLU
    torch::Tensor conv_in = window.transpose(0, 1).unsqueeze(0);  // [1, C, 3+q]
    torch::Tensor conv_out =
        torch::nn::functional::silu(torch::conv1d(conv_in,
                                                  conv_w_f32,
                                                  /*bias=*/std::nullopt,
                                                  torch::IntArrayRef{1},
                                                  torch::IntArrayRef{0},
                                                  torch::IntArrayRef{1},
                                                  /*groups=*/conv_ch))
            .squeeze(0)
            .transpose(0, 1);  // [q, C]

    torch::Tensor q_seq = conv_out.narrow(1, 0, hk * kHeadDim)
                              .reshape({qlen, hk, kHeadDim})
                              .repeat_interleave(group_size, /*dim=*/1);
    torch::Tensor k_seq = conv_out.narrow(1, hk * kHeadDim, hk * kHeadDim)
                              .reshape({qlen, hk, kHeadDim})
                              .repeat_interleave(group_size, /*dim=*/1);
    torch::Tensor v_seq = conv_out.narrow(1, 2 * hk * kHeadDim, hv * kHeadDim)
                              .reshape({qlen, hv, kHeadDim});

    q_seq = q_seq *
            torch::rsqrt(q_seq.square().sum(/*dim=*/-1, /*keepdim=*/true) +
                         kDefaultEps) *
            q_scale;
    k_seq =
        k_seq * torch::rsqrt(k_seq.square().sum(/*dim=*/-1, /*keepdim=*/true) +
                             kDefaultEps);

    torch::Tensor b_req = b_all.narrow(0, bos, qlen).sigmoid();
    torch::Tensor a_req = a_all.narrow(0, bos, qlen);
    torch::Tensor g_req = -a_log_f32.exp().unsqueeze(0) *
                          torch::softplus(a_req + dt_bias_f32.unsqueeze(0));

    torch::Tensor state =
        has_init ? ssm_cache_cpu[lslot].clone()
                 : torch::zeros({hv, kHeadDim, kHeadDim}, torch::kFloat32);

    for (int64_t t = 0; t < qlen; ++t) {
      torch::Tensor decay = g_req[t].exp().view({hv, 1, 1});
      state = state * decay;
      torch::Tensor k_t = k_seq[t].unsqueeze(1);           // [hv, 1, K]
      torch::Tensor pred = (state * k_t).sum(/*dim=*/-1);  // [hv, V]
      torch::Tensor delta = (v_seq[t] - pred) * b_req[t].unsqueeze(-1);
      state = state + delta.unsqueeze(-1) * k_t;
      torch::Tensor q_t = q_seq[t].unsqueeze(1);            // [hv, 1, K]
      torch::Tensor out_t = (state * q_t).sum(/*dim=*/-1);  // [hv, V]

      // Per-head RMSNorm + output gate
      torch::Tensor rms_inv = torch::rsqrt(
          out_t.square().mean(/*dim=*/-1, /*keepdim=*/true) + kDefaultEps);
      torch::Tensor z_t = z_all[bos + t];
      torch::Tensor gate = (gate_type == GdnGateType::SILU)
                               ? torch::nn::functional::silu(z_t)
                               : z_t.sigmoid();
      y_all[bos + t] = (out_t * rms_inv * norm_w_f32.unsqueeze(0) * gate);

      if (is_verify) {
        const int64_t wslot_t = slots_2d[r][t].item<int64_t>();
        if (wslot_t > 0) {
          ssm_cache_cpu[wslot_t].copy_(state);
        }
      }
    }
    if (!is_verify) {
      ssm_cache_cpu[slot0].copy_(state);
    }
  }

  torch::Tensor out_f32 =
      torch::linear(y_all.view({num_tokens, val_size}),
                    w.w_o.to(torch::kCPU).to(torch::kFloat32));
  return {out_f32.to(torch::kBFloat16), res_out_opt};
}

double relative_l2_error(const torch::Tensor& actual,
                         const torch::Tensor& expected) {
  torch::Tensor a = actual.to(torch::kCPU).to(torch::kFloat32);
  torch::Tensor e = expected.to(torch::kCPU).to(torch::kFloat32);
  const double denom = torch::norm(e, 2.0).item<double>();
  const double diff = torch::norm(a - e, 2.0).item<double>();
  return denom > 1.0e-6 ? (diff / denom) : diff;
}

class BangcGdnTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (torch_mlu::device_count() == 0) {
      GTEST_SKIP() << "MLU device is required";
    }
    device_ = torch::Device(torch::kPrivateUse1, 0);
    if (!gdn_is_supported(device_)) {
      GTEST_SKIP() << "BangC GDN requires mtp_592 Union8 support";
    }
  }

  void Sync() { torch_mlu::getCurrentMLUStream(0).synchronize(); }

  void VerifyCase(int64_t hidden_size,
                  int64_t hk,
                  int64_t hv,
                  GdnGateType gate_type,
                  GdnPhase phase,
                  const std::vector<int32_t>& seq_lens,
                  const std::vector<int64_t>& conv_ids,
                  const std::vector<std::vector<int64_t>>& ssm_slots,
                  const std::vector<int32_t>& accepted_vec,
                  const std::vector<uint8_t>& init_vec,
                  bool use_input_norm,
                  bool has_residual,
                  int32_t fixed_query,
                  int64_t seed,
                  bool pass_starts_cpu = false) {
    const int64_t batch_size = static_cast<int64_t>(seq_lens.size());
    const int64_t conv_ch = (2 * hk + hv) * kHeadDim;
    int64_t total_tokens = 0;
    std::vector<int32_t> starts_vec;
    starts_vec.reserve(seq_lens.size() + 1);
    starts_vec.emplace_back(0);
    for (int32_t len : seq_lens) {
      total_tokens += len;
      starts_vec.emplace_back(static_cast<int32_t>(total_tokens));
    }

    const int64_t slot_cols = static_cast<int64_t>(ssm_slots[0].size());
    const int64_t conv_state_len =
        (phase == GdnPhase::VERIFY) ? (slot_cols - 1 + 3) : 3;
    const int64_t num_conv_slots = batch_size + 4;
    const int64_t num_ssm_slots = num_conv_slots * slot_cols + 4;

    RawWeights raw = make_weights(hidden_size, hk, hv, device_, seed);
    GdnCommWeights packed = pack_from_raw(raw, hk, hv, gate_type);

    torch::manual_seed(seed + 77);
    const torch::TensorOptions bf16_mlu =
        torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
    const torch::TensorOptions f32_mlu =
        torch::TensorOptions().dtype(torch::kFloat32).device(device_);

    torch::Tensor x =
        (torch::randn({total_tokens, hidden_size}, torch::kFloat32) * 0.25f)
            .to(torch::kBFloat16)
            .to(device_)
            .contiguous();
    std::optional<torch::Tensor> residual = std::nullopt;
    if (use_input_norm && has_residual) {
      residual =
          (torch::randn({total_tokens, hidden_size}, torch::kFloat32) * 0.25f)
              .to(torch::kBFloat16)
              .to(device_)
              .contiguous();
    }
    std::optional<torch::Tensor> in_norm_w = std::nullopt;
    if (use_input_norm) {
      in_norm_w = raw.in_norm_w;
    }

    torch::Tensor conv_init =
        (torch::randn({num_conv_slots, conv_state_len, conv_ch},
                      torch::kFloat32) *
         0.2f)
            .to(torch::kBFloat16);
    torch::Tensor ssm_init =
        (torch::randn({num_ssm_slots, hv, kHeadDim, kHeadDim},
                      torch::kFloat32) *
         0.05f);

    torch::Tensor conv_mlu = conv_init.to(device_).contiguous();
    torch::Tensor ssm_mlu = ssm_init.to(device_).contiguous();
    torch::Tensor conv_ref = conv_init.clone();
    torch::Tensor ssm_ref = ssm_init.clone();

    torch::Tensor starts_cpu =
        torch::tensor(starts_vec, torch::TensorOptions().dtype(torch::kInt32));
    torch::Tensor conv_ids_cpu =
        torch::tensor(conv_ids, torch::TensorOptions().dtype(torch::kInt64));
    std::vector<int64_t> flat_slots;
    flat_slots.reserve(static_cast<size_t>(batch_size * slot_cols));
    for (const auto& row : ssm_slots) {
      for (int64_t s : row) {
        flat_slots.emplace_back(s);
      }
    }
    torch::Tensor slots_cpu =
        torch::tensor(flat_slots, torch::TensorOptions().dtype(torch::kInt64))
            .view({batch_size, slot_cols});
    torch::Tensor accepted_cpu = torch::tensor(
        accepted_vec, torch::TensorOptions().dtype(torch::kInt32));
    std::vector<bool> init_bool_vec;
    init_bool_vec.reserve(init_vec.size());
    for (uint8_t v : init_vec) {
      init_bool_vec.emplace_back(v != 0);
    }
    torch::Tensor initial_cpu =
        torch::zeros({batch_size}, torch::TensorOptions().dtype(torch::kBool));
    for (int64_t i = 0; i < batch_size; ++i) {
      initial_cpu[i] = static_cast<bool>(init_bool_vec[static_cast<size_t>(i)]);
    }

    auto [out_mlu, res_mlu] = gdn_comm_forward(
        x,
        residual,
        in_norm_w,
        kDefaultEps,
        packed,
        conv_mlu,
        ssm_mlu,
        conv_ids_cpu.to(device_),
        slots_cpu.to(device_),
        starts_cpu.to(device_),
        accepted_cpu.to(device_),
        initial_cpu.to(device_),
        phase,
        fixed_query,
        pass_starts_cpu ? std::optional<torch::Tensor>(starts_cpu)
                        : std::nullopt);
    Sync();

    auto [out_ref, res_ref] = run_gdn_comm_ref_cpu(x,
                                                   residual,
                                                   use_input_norm,
                                                   kDefaultEps,
                                                   raw,
                                                   hk,
                                                   hv,
                                                   gate_type,
                                                   conv_ref,
                                                   ssm_ref,
                                                   conv_ids_cpu,
                                                   slots_cpu,
                                                   starts_cpu,
                                                   accepted_cpu,
                                                   initial_cpu,
                                                   phase);

    EXPECT_EQ(out_mlu.sizes(), out_ref.sizes());
    EXPECT_TRUE(torch::isfinite(out_mlu.to(torch::kCPU).to(torch::kFloat32))
                    .all()
                    .item<bool>());
    EXPECT_LE(relative_l2_error(out_mlu, out_ref), 0.02)
        << "Output mismatch for D=" << hidden_size << " Hk=" << hk
        << " Hv=" << hv << " phase=" << static_cast<int32_t>(phase);

    if (use_input_norm) {
      ASSERT_TRUE(res_mlu.has_value());
      ASSERT_TRUE(res_ref.has_value());
      EXPECT_LE(relative_l2_error(*res_mlu, *res_ref), 0.01);
    } else {
      EXPECT_FALSE(res_mlu.has_value());
    }

    EXPECT_LE(relative_l2_error(conv_mlu, conv_ref), 0.02);
    EXPECT_LE(relative_l2_error(ssm_mlu, ssm_ref), 0.02);
  }

  torch::Device device_ = torch::kCPU;
};

TEST_F(BangcGdnTest, DecodeFused0To6And1To6MultiRatioAndGates) {
  // 2:1 production D=2048: B=1 (Mega-GDN h1), B=8 (Mega-GDN gh), B=40 (Fused
  // Dec+OProj / Decode592), both kSilu & kSigmoid, with & without residual,
  // and 1 -> 6 without input_norm.
  for (int32_t batch : {1, 8, 40}) {
    std::vector<int32_t> lens(static_cast<size_t>(batch), 1);
    std::vector<int64_t> cids;
    std::vector<std::vector<int64_t>> slots;
    std::vector<int32_t> acc(static_cast<size_t>(batch), 1);
    std::vector<uint8_t> init(static_cast<size_t>(batch), 1);
    cids.reserve(static_cast<size_t>(batch));
    slots.reserve(static_cast<size_t>(batch));
    for (int32_t i = 0; i < batch; ++i) {
      cids.emplace_back(i + 1);
      slots.emplace_back(std::vector<int64_t>{i + 1});
    }
    VerifyCase(/*hidden_size=*/2048,
               /*hk=*/16,
               /*hv=*/32,
               GdnGateType::SILU,
               GdnPhase::DECODE,
               lens,
               cids,
               slots,
               acc,
               init,
               /*use_input_norm=*/true,
               /*has_residual=*/(batch != 1),
               /*fixed_query=*/1,
               /*seed=*/100 + batch);
  }

  // 1 -> 6 path (no input_norm) + kSigmoid gate
  VerifyCase(/*hidden_size=*/2048,
             /*hk=*/16,
             /*hv=*/32,
             GdnGateType::SIGMOID,
             GdnPhase::DECODE,
             /*seq_lens=*/{1, 1, 1, 1},
             /*conv_ids=*/{1, 2, 3, 4},
             /*ssm_slots=*/{{1}, {2}, {3}, {4}},
             /*accepted=*/{1, 1, 1, 1},
             /*initial=*/{1, 0, 1, 1},
             /*use_input_norm=*/false,
             /*has_residual=*/false,
             /*fixed_query=*/1,
             /*seed=*/201);

  // 3:1 (D=2560, Hk=16, Hv=48), 1:1 (D=2048, Hk=16, Hv=16), 4:1 (D=2048, Hk=8,
  // Hv=32), and small D=512 (Hk=4, Hv=8)
  const std::vector<std::tuple<int64_t, int64_t, int64_t, GdnGateType>>
      configs = {
          {2560, 16, 48, GdnGateType::SIGMOID},
          {2048, 16, 16, GdnGateType::SILU},
          {2048, 8, 32, GdnGateType::SIGMOID},
          {512, 4, 8, GdnGateType::SILU},
          {5120, 2, 4, GdnGateType::SILU},
      };
  int64_t seed = 300;
  for (const auto& [hidden_size, hk, hv, gate] : configs) {
    VerifyCase(hidden_size,
               hk,
               hv,
               gate,
               GdnPhase::DECODE,
               /*seq_lens=*/{1, 1, 1, 1},
               /*conv_ids=*/{1, 2, 3, 4},
               /*ssm_slots=*/{{1}, {2}, {3}, {4}},
               /*accepted=*/{1, 1, 1, 1},
               /*initial=*/{1, 1, 0, 1},
               /*use_input_norm=*/true,
               /*has_residual=*/true,
               /*fixed_query=*/1,
               seed++);
  }
  // TP=8 D=5120 Hk=2 Hv=4 single-token Decode hits Mega raw-weight w_ba_rm
  // path.
  VerifyCase(/*hidden_size=*/5120,
             /*hk=*/2,
             /*hv=*/4,
             GdnGateType::SILU,
             GdnPhase::DECODE,
             /*seq_lens=*/{1},
             /*conv_ids=*/{1},
             /*ssm_slots=*/{{1}},
             /*accepted=*/{1},
             /*initial=*/{1},
             /*use_input_norm=*/true,
             /*has_residual=*/true,
             /*fixed_query=*/1,
             seed++);
}

TEST_F(BangcGdnTest, SpecVerifyWidthsAndPartialAccepted) {
  for (int32_t width : {1, 2, 3, 4}) {
    const int32_t batch = (width == 4) ? 16 : 4;  // width=4,B=16 -> T=64 (T128)
    std::vector<int32_t> lens(static_cast<size_t>(batch), width);
    std::vector<int64_t> cids;
    std::vector<std::vector<int64_t>> slots;
    std::vector<int32_t> acc;
    std::vector<uint8_t> init(static_cast<size_t>(batch), 1);
    cids.reserve(static_cast<size_t>(batch));
    slots.reserve(static_cast<size_t>(batch));
    acc.reserve(static_cast<size_t>(batch));
    for (int32_t r = 0; r < batch; ++r) {
      cids.emplace_back(r + 1);
      std::vector<int64_t> row;
      row.reserve(static_cast<size_t>(width));
      for (int32_t c = 0; c < width; ++c) {
        row.emplace_back(static_cast<int64_t>(r + 1) * width + c);
      }
      slots.emplace_back(std::move(row));
      acc.emplace_back((r % width) + 1);
    }
    VerifyCase(/*hidden_size=*/2048,
               /*hk=*/16,
               /*hv=*/32,
               (width % 2 == 0) ? GdnGateType::SILU : GdnGateType::SIGMOID,
               GdnPhase::VERIFY,
               lens,
               cids,
               slots,
               acc,
               init,
               /*use_input_norm=*/true,
               /*has_residual=*/true,
               /*fixed_query=*/width,
               /*seed=*/400 + width);
  }

  // Non-uniform varlen verify (T=6 < B*width=9) must route via starts without
  // uniform-width OOB reads.
  VerifyCase(/*hidden_size=*/2048,
             /*hk=*/16,
             /*hv=*/32,
             GdnGateType::SILU,
             GdnPhase::VERIFY,
             /*seq_lens=*/{2, 1, 3},
             /*conv_ids=*/{1, 2, 3},
             /*ssm_slots=*/{{3, 4, 5}, {6, 7, 8}, {9, 10, 11}},
             /*accepted=*/{2, 1, 2},
             /*initial=*/{1, 1, 0},
             /*use_input_norm=*/true,
             /*has_residual=*/true,
             /*fixed_query=*/3,
             /*seed=*/450);

  // 1 -> 6 verify path on small D=512 (Hk=4, Hv=8)
  VerifyCase(/*hidden_size=*/512,
             /*hk=*/4,
             /*hv=*/8,
             GdnGateType::SILU,
             GdnPhase::VERIFY,
             /*seq_lens=*/{3, 3},
             /*conv_ids=*/{1, 2},
             /*ssm_slots=*/{{3, 4, 5}, {6, 7, 8}},
             /*accepted=*/{1, 3},
             /*initial=*/{1, 1},
             /*use_input_norm=*/false,
             /*has_residual=*/false,
             /*fixed_query=*/3,
             /*seed=*/499);
}

TEST_F(BangcGdnTest, PrefillSingleMultiAndChunked) {
  // Single-seq prefill with has_initial=false and has_initial=true (chunked)
  for (uint8_t has_init : {uint8_t{0}, uint8_t{1}}) {
    VerifyCase(/*hidden_size=*/2048,
               /*hk=*/16,
               /*hv=*/32,
               GdnGateType::SILU,
               GdnPhase::PREFILL,
               /*seq_lens=*/{128},
               /*conv_ids=*/{1},
               /*ssm_slots=*/{{1}},
               /*accepted=*/{1},
               /*initial=*/{has_init},
               /*use_input_norm=*/true,
               /*has_residual=*/true,
               /*fixed_query=*/0,
               /*seed=*/500 + has_init);
  }

  // Multi-seq variable-length prefill (T=196 -> T256 LN+InProj + MR161 + T128)
  VerifyCase(/*hidden_size=*/2048,
             /*hk=*/16,
             /*hv=*/32,
             GdnGateType::SIGMOID,
             GdnPhase::PREFILL,
             /*seq_lens=*/{65, 1, 130},
             /*conv_ids=*/{1, 2, 3},
             /*ssm_slots=*/{{1}, {2}, {3}},
             /*accepted=*/{1, 1, 1},
             /*initial=*/{0, 1, 0},
             /*use_input_norm=*/true,
             /*has_residual=*/false,
             /*fixed_query=*/0,
             /*seed=*/510);

  // 3:1 D=2560 (Hk=16, Hv=48) prefill & 1 -> 6 path
  VerifyCase(/*hidden_size=*/2560,
             /*hk=*/16,
             /*hv=*/48,
             GdnGateType::SILU,
             GdnPhase::PREFILL,
             /*seq_lens=*/{96, 64},
             /*conv_ids=*/{1, 2},
             /*ssm_slots=*/{{1}, {2}},
             /*accepted=*/{1, 1},
             /*initial=*/{0, 1},
             /*use_input_norm=*/false,
             /*has_residual=*/false,
             /*fixed_query=*/0,
             /*seed=*/520);
}

TEST_F(BangcGdnTest, MixedDecodeAndPrefill) {
  // Leading decode + trailing prefill (split decode + MR161)
  VerifyCase(/*hidden_size=*/2048,
             /*hk=*/16,
             /*hv=*/32,
             GdnGateType::SILU,
             GdnPhase::MIXED,
             /*seq_lens=*/{1, 1, 64, 32},
             /*conv_ids=*/{1, 2, 3, 4},
             /*ssm_slots=*/{{1}, {2}, {3}, {4}},
             /*accepted=*/{1, 1, 1, 1},
             /*initial=*/{1, 1, 0, 1},
             /*use_input_norm=*/true,
             /*has_residual=*/true,
             /*fixed_query=*/0,
             /*seed=*/600,
             /*pass_starts_cpu=*/true);

  // Interleaved mixed layout (triggers zero-sync on-device mix cluster engine)
  VerifyCase(/*hidden_size=*/2048,
             /*hk=*/16,
             /*hv=*/32,
             GdnGateType::SIGMOID,
             GdnPhase::MIXED,
             /*seq_lens=*/{64, 1, 32},
             /*conv_ids=*/{1, 2, 3},
             /*ssm_slots=*/{{1}, {2}, {3}},
             /*accepted=*/{1, 1, 1},
             /*initial=*/{0, 1, 1},
             /*use_input_norm=*/true,
             /*has_residual=*/true,
             /*fixed_query=*/0,
             /*seed=*/610,
             /*pass_starts_cpu=*/true);
}

TEST_F(BangcGdnTest, PaddingSlotsAndEmptyRequestsPreserveState) {
  const int64_t hidden_size = 2048;
  const int64_t hk = 16;
  const int64_t hv = 32;
  const int64_t conv_ch = (2 * hk + hv) * kHeadDim;
  RawWeights raw = make_weights(hidden_size, hk, hv, device_, /*seed=*/700);
  GdnCommWeights packed = pack_from_raw(raw, hk, hv, GdnGateType::SILU);

  const torch::TensorOptions bf16_mlu =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  const torch::TensorOptions f32_mlu =
      torch::TensorOptions().dtype(torch::kFloat32).device(device_);
  const torch::TensorOptions i32_mlu =
      torch::TensorOptions().dtype(torch::kInt32).device(device_);
  const torch::TensorOptions b_mlu =
      torch::TensorOptions().dtype(torch::kBool).device(device_);

  // 1. Decode with padding slots {1, 0, -1, 2} (tests Mega-GDN 0 -> 6)
  {
    torch::Tensor conv_cache = torch::zeros({6, 3, conv_ch}, bf16_mlu);
    torch::Tensor ssm_cache =
        torch::zeros({6, hv, kHeadDim, kHeadDim}, f32_mlu);
    conv_cache.select(0, 0).fill_(3.0f);
    ssm_cache.select(0, 0).fill_(7.0f);
    torch::Tensor conv0_before = conv_cache.select(0, 0).clone();
    torch::Tensor ssm0_before = ssm_cache.select(0, 0).clone();

    torch::Tensor x = (torch::randn({4, hidden_size}, torch::kFloat32) * 0.25f)
                          .to(torch::kBFloat16)
                          .to(device_);
    torch::Tensor res =
        (torch::randn({4, hidden_size}, torch::kFloat32) * 0.25f)
            .to(torch::kBFloat16)
            .to(device_);
    torch::Tensor ids = torch::tensor({1, 0, -1, 2}, i32_mlu);

    auto [out, res_out] = gdn_comm_forward(x,
                                           res,
                                           raw.in_norm_w,
                                           kDefaultEps,
                                           packed,
                                           conv_cache,
                                           ssm_cache,
                                           ids,
                                           ids,
                                           std::nullopt,
                                           std::nullopt,
                                           std::nullopt,
                                           GdnPhase::DECODE,
                                           /*fixed_query=*/1);
    Sync();

    EXPECT_TRUE(
        torch::equal(conv_cache.select(0, 0).cpu(), conv0_before.cpu()));
    EXPECT_TRUE(torch::equal(ssm_cache.select(0, 0).cpu(), ssm0_before.cpu()));
    EXPECT_EQ(out.select(0, 1).to(torch::kFloat32).abs().max().item<float>(),
              0.0f);
    EXPECT_EQ(out.select(0, 2).to(torch::kFloat32).abs().max().item<float>(),
              0.0f);
    ASSERT_TRUE(res_out.has_value());
    EXPECT_LE(relative_l2_error(*res_out, (x + res)), 0.01);
  }

  // 2. Verify width=3 with padding slots {1, 0, 2, 0}
  {
    constexpr int32_t kWidth = 3;
    torch::Tensor conv_cache =
        torch::zeros({6, kWidth - 1 + 3, conv_ch}, bf16_mlu);
    torch::Tensor ssm_cache =
        torch::zeros({6 * kWidth, hv, kHeadDim, kHeadDim}, f32_mlu);
    conv_cache.select(0, 0).fill_(3.0f);
    ssm_cache.narrow(0, 0, kWidth).fill_(7.0f);
    torch::Tensor conv0_before = conv_cache.select(0, 0).clone();
    torch::Tensor ssm0_before = ssm_cache.narrow(0, 0, kWidth).clone();

    torch::Tensor x =
        (torch::randn({4 * kWidth, hidden_size}, torch::kFloat32) * 0.25f)
            .to(torch::kBFloat16)
            .to(device_);
    torch::Tensor res =
        (torch::randn({4 * kWidth, hidden_size}, torch::kFloat32) * 0.25f)
            .to(torch::kBFloat16)
            .to(device_);
    torch::Tensor cids = torch::tensor({1, 0, 2, 0}, i32_mlu);
    torch::Tensor slots =
        torch::tensor({{3, 4, 5}, {0, 0, 0}, {6, 7, 8}, {0, 0, 0}}, i32_mlu);
    torch::Tensor starts = torch::tensor({0, 3, 6, 9, 12}, i32_mlu);
    torch::Tensor acc = torch::tensor({1, 1, 3, 1}, i32_mlu);

    auto [out, res_out] = gdn_comm_forward(x,
                                           res,
                                           raw.in_norm_w,
                                           kDefaultEps,
                                           packed,
                                           conv_cache,
                                           ssm_cache,
                                           cids,
                                           slots,
                                           starts,
                                           acc,
                                           std::nullopt,
                                           GdnPhase::VERIFY,
                                           /*fixed_query=*/kWidth);
    Sync();

    EXPECT_TRUE(
        torch::equal(conv_cache.select(0, 0).cpu(), conv0_before.cpu()));
    EXPECT_TRUE(
        torch::equal(ssm_cache.narrow(0, 0, kWidth).cpu(), ssm0_before.cpu()));
    EXPECT_EQ(out.narrow(0, kWidth, kWidth)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
    EXPECT_EQ(out.narrow(0, 3 * kWidth, kWidth)
                  .to(torch::kFloat32)
                  .abs()
                  .max()
                  .item<float>(),
              0.0f);
  }

  // 3. Prefill with empty request + padding slot + T=0 reset
  {
    torch::Tensor conv_cache = torch::zeros({4, 3, conv_ch}, bf16_mlu);
    torch::Tensor ssm_cache =
        torch::zeros({4, hv, kHeadDim, kHeadDim}, f32_mlu);
    conv_cache.select(0, 0).fill_(3.0f);
    ssm_cache.select(0, 0).fill_(7.0f);

    torch::Tensor x = (torch::randn({16, hidden_size}, torch::kFloat32) * 0.25f)
                          .to(torch::kBFloat16)
                          .to(device_);
    torch::Tensor ids = torch::tensor({0, 2}, i32_mlu);
    torch::Tensor starts = torch::tensor({0, 0, 16}, i32_mlu);
    torch::Tensor init = torch::zeros({2}, b_mlu);

    auto [out, res_out] = gdn_comm_forward(x,
                                           std::nullopt,
                                           std::nullopt,
                                           kDefaultEps,
                                           packed,
                                           conv_cache,
                                           ssm_cache,
                                           ids,
                                           ids,
                                           starts,
                                           std::nullopt,
                                           init,
                                           GdnPhase::PREFILL,
                                           /*fixed_query=*/0);
    Sync();
    EXPECT_FALSE(res_out.has_value());
    EXPECT_TRUE(torch::isfinite(out.to(torch::kCPU).to(torch::kFloat32))
                    .all()
                    .item<bool>());
    EXPECT_TRUE(conv_cache.select(0, 0).eq(3.0f).all().item<bool>());
    EXPECT_TRUE(ssm_cache.select(0, 0).eq(7.0f).all().item<bool>());
    EXPECT_GT(ssm_cache.select(0, 2).abs().sum().item<float>(), 0.0f);

    // T=0 prefill with has_initial=false resets active slot 2 cleanly.
    torch::Tensor empty_x = torch::empty({0, hidden_size}, bf16_mlu);
    torch::Tensor empty_starts = torch::tensor({0, 0}, i32_mlu);
    torch::Tensor reset_ids = torch::tensor({2}, i32_mlu);
    torch::Tensor reset_init = torch::zeros({1}, b_mlu);
    auto [empty_out, empty_res] = gdn_comm_forward(empty_x,
                                                   std::nullopt,
                                                   std::nullopt,
                                                   kDefaultEps,
                                                   packed,
                                                   conv_cache,
                                                   ssm_cache,
                                                   reset_ids,
                                                   reset_ids,
                                                   empty_starts,
                                                   std::nullopt,
                                                   reset_init,
                                                   GdnPhase::PREFILL,
                                                   /*fixed_query=*/0);
    Sync();
    EXPECT_EQ(empty_out.size(0), 0);
    EXPECT_EQ(ssm_cache.select(0, 2).abs().max().item<float>(), 0.0f);
  }
}

TEST_F(BangcGdnTest, MluGraphCaptureAndDynamicPaddingReplay) {
  const int64_t hidden_size = 2048;
  const int64_t hk = 16;
  const int64_t hv = 32;
  const int64_t conv_ch = (2 * hk + hv) * kHeadDim;
  RawWeights raw = make_weights(hidden_size, hk, hv, device_, /*seed=*/800);
  GdnCommWeights packed = pack_from_raw(raw, hk, hv, GdnGateType::SILU);

  const torch::TensorOptions bf16_mlu =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  const torch::TensorOptions f32_mlu =
      torch::TensorOptions().dtype(torch::kFloat32).device(device_);
  const torch::TensorOptions i64_mlu =
      torch::TensorOptions().dtype(torch::kInt64).device(device_);
  const torch::TensorOptions i32_mlu =
      torch::TensorOptions().dtype(torch::kInt32).device(device_);
  const torch::TensorOptions b_mlu =
      torch::TensorOptions().dtype(torch::kBool).device(device_);

  constexpr int32_t kWidth = 2;
  constexpr int32_t kBatch = 2;
  torch::Tensor conv_cache =
      torch::zeros({4, kWidth - 1 + 3, conv_ch}, bf16_mlu);
  torch::Tensor ssm_cache =
      torch::zeros({4 * kWidth, hv, kHeadDim, kHeadDim}, f32_mlu);
  torch::Tensor x =
      (torch::randn({kBatch * kWidth, hidden_size}, torch::kFloat32) * 0.25f)
          .to(torch::kBFloat16)
          .to(device_);
  torch::Tensor res =
      (torch::randn({kBatch * kWidth, hidden_size}, torch::kFloat32) * 0.25f)
          .to(torch::kBFloat16)
          .to(device_);
  torch::Tensor cids = torch::tensor({1, 2}, i64_mlu);
  torch::Tensor slots = torch::tensor({{2, 3}, {4, 5}}, i64_mlu);
  torch::Tensor starts = torch::tensor({0, 2, 4}, i32_mlu);
  torch::Tensor acc = torch::tensor({1, 2}, i32_mlu);
  torch::Tensor init = torch::ones({kBatch}, b_mlu);

  // Eager warmup + reference capture
  conv_cache.zero_();
  ssm_cache.zero_();
  auto [eager_out, eager_res] = gdn_comm_forward(x,
                                                 res,
                                                 raw.in_norm_w,
                                                 kDefaultEps,
                                                 packed,
                                                 conv_cache,
                                                 ssm_cache,
                                                 cids,
                                                 slots,
                                                 starts,
                                                 acc,
                                                 init,
                                                 GdnPhase::VERIFY,
                                                 /*fixed_query=*/kWidth);
  // Exercise native int32 graph indices against the int64 eager reference.
  cids = cids.to(torch::kInt32);
  slots = slots.to(torch::kInt32);
  Sync();
  torch::Tensor eager_out_cpu = eager_out.cpu().clone();
  torch::Tensor eager_res_cpu = eager_res->cpu().clone();

  torch_mlu::MLUStream capture_stream = torch_mlu::getStreamFromPool();
  torch_mlu::MLUGraph graph;
  torch::Tensor graph_out;
  std::optional<torch::Tensor> graph_res;
  {
    torch_mlu::mlu::MLUStreamGuard stream_guard(capture_stream);
    conv_cache.zero_();
    ssm_cache.zero_();
    graph.capture_begin();
    std::tie(graph_out, graph_res) = gdn_comm_forward(x,
                                                      res,
                                                      raw.in_norm_w,
                                                      kDefaultEps,
                                                      packed,
                                                      conv_cache,
                                                      ssm_cache,
                                                      cids,
                                                      slots,
                                                      starts,
                                                      acc,
                                                      init,
                                                      GdnPhase::VERIFY,
                                                      /*fixed_query=*/kWidth);
    graph.capture_end();
  }
  capture_stream.synchronize();

  // Replay 1: identical slots -> bit-exact match with eager
  {
    torch_mlu::mlu::MLUStreamGuard stream_guard(capture_stream);
    conv_cache.zero_();
    ssm_cache.zero_();
    graph.replay();
  }
  capture_stream.synchronize();
  EXPECT_TRUE(torch::equal(graph_out.cpu(), eager_out_cpu));
  ASSERT_TRUE(graph_res.has_value());
  EXPECT_TRUE(torch::equal(graph_res->cpu(), eager_res_cpu));

  // Replay 2: dynamically flip req 1 to padding slot 0
  {
    torch_mlu::mlu::MLUStreamGuard stream_guard(capture_stream);
    conv_cache.zero_();
    ssm_cache.zero_();
    conv_cache.select(0, 0).fill_(3.0f);
    ssm_cache.narrow(0, 0, kWidth).fill_(7.0f);
    cids.copy_(torch::tensor({1, 0}, i32_mlu));
    slots.copy_(torch::tensor({{2, 3}, {0, 0}}, i32_mlu));
    graph.replay();
  }
  capture_stream.synchronize();

  EXPECT_TRUE(conv_cache.select(0, 0).eq(3.0f).all().item<bool>());
  EXPECT_TRUE(ssm_cache.narrow(0, 0, kWidth).eq(7.0f).all().item<bool>());
  EXPECT_GT(ssm_cache.select(0, 2).abs().sum().item<float>(), 0.0f);
  EXPECT_EQ(ssm_cache.narrow(0, 4, kWidth).abs().max().item<float>(), 0.0f);
  EXPECT_EQ(graph_out.narrow(0, kWidth, kWidth)
                .to(torch::kFloat32)
                .abs()
                .max()
                .item<float>(),
            0.0f);
}

TEST_F(BangcGdnTest, W8a8InprojAndRecurrenceQuantWithSlotConflict) {
  constexpr int64_t kHidden = 2048, kHk = 8, kHv = 16, kBatch = 32;
  constexpr int64_t kConvCh = (2 * kHk + kHv) * kHeadDim,
                    kValSize = kHv * kHeadDim;
  const auto f32_mlu =
      torch::TensorOptions().dtype(torch::kFloat32).device(device_);
  const auto bf16_mlu =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device_);
  const auto i64_mlu =
      torch::TensorOptions().dtype(torch::kInt64).device(device_);
  torch::manual_seed(20261222);

  // 1. Fused W8A8 in_proj_qkvz + in_proj_ba for T=1 and T=20 (exercises mp==0).
  const torch::Tensor w_qkvz =
      torch::randint(-64, 64, {kConvCh + kValSize, kHidden}, torch::kInt32)
          .to(torch::kInt8)
          .to(device_)
          .contiguous();
  const torch::Tensor w_scale =
      (torch::rand({kConvCh + kValSize}, torch::kFloat32) * 0.005f + 0.002f)
          .to(device_);
  const torch::Tensor in_smooth =
      (torch::rand({kHidden}, torch::kFloat32) + 0.5f).to(device_);
  const torch::Tensor w_ba =
      (torch::randn({2 * kHv, kHidden}, torch::kFloat32) * 0.02f).to(bf16_mlu);
  for (const int64_t rows : {1, 20}) {
    SCOPED_TRACE(::testing::Message() << "inproj_rows=" << rows);
    const torch::Tensor x =
        (torch::randn({rows, kHidden}, torch::kFloat32) * 0.5f).to(bf16_mlu);
    ASSERT_TRUE(supports_gdn_w8a8_inproj(x, w_qkvz, w_scale, in_smooth, w_ba));
    auto [got_qkvz, got_ba] =
        gdn_w8a8_inproj_forward(x, w_qkvz, w_scale, in_smooth, w_ba);
    Sync();
    const torch::Tensor x_sm =
        x.cpu().to(torch::kFloat32) * in_smooth.cpu().unsqueeze(0);
    const torch::Tensor x_sc =
        std::get<0>(x_sm.abs().max(/*dim=*/1, /*keepdim=*/true)) / 127.0f;
    const torch::Tensor ref_qkvz =
        torch::matmul(torch::round(x_sm / x_sc).clamp(-127.0f, 127.0f),
                      w_qkvz.cpu().to(torch::kFloat32).t()) *
        x_sc * w_scale.cpu().unsqueeze(0);
    const torch::Tensor ref_ba = torch::matmul(
        x.cpu().to(torch::kFloat32), w_ba.cpu().to(torch::kFloat32).t());
    EXPECT_LT(relative_l2_error(got_qkvz, ref_qkvz), 0.02);
    EXPECT_LT(relative_l2_error(got_ba, ref_ba), 0.02);
  }

  // 2. Fused GDN decode recurrence + INT8 quant with cyclic slot conflict.
  RawWeights raw = make_weights(kHidden, kHk, kHv, device_, /*seed=*/20261223);
  GdnCommWeights packed = pack_gdn_recurrence_weights(raw.conv_w,
                                                      raw.a_log,
                                                      raw.dt_bias,
                                                      raw.norm_w,
                                                      kHidden,
                                                      kHk,
                                                      kHv,
                                                      GdnGateType::SILU);
  const torch::Tensor qkv =
      (torch::randn({kBatch, kConvCh}, torch::kFloat32) * 0.25f).to(bf16_mlu);
  const torch::Tensor z =
      (torch::randn({kBatch, kValSize}, torch::kFloat32) * 0.25f).to(bf16_mlu);
  const torch::Tensor b =
      (torch::randn({kBatch, kHv}, torch::kFloat32) * 0.25f).to(bf16_mlu);
  const torch::Tensor a =
      (torch::randn({kBatch, kHv}, torch::kFloat32) * 0.25f).to(bf16_mlu);
  const torch::Tensor out_smooth =
      (torch::rand({kValSize}, torch::kFloat32) + 0.5f).to(f32_mlu);
  std::vector<int64_t> rv(kBatch), wv(kBatch);
  for (int64_t i = 0; i < kBatch; ++i) {
    rv[i] = i + 1;
    wv[i] = (i + 1) % kBatch + 1;
  }
  const torch::Tensor reads = torch::tensor(rv, i64_mlu),
                      writes = torch::tensor(wv, i64_mlu);
  torch::Tensor conv_ref =
      (torch::randn({34, 3, kConvCh}, torch::kFloat32) * 0.2f).to(bf16_mlu);
  torch::Tensor ssm_ref =
      (torch::randn({34, kHv, kHeadDim, kHeadDim}, torch::kFloat32) * 0.1f)
          .to(f32_mlu);
  torch::Tensor conv_q = conv_ref.clone(), ssm_q = ssm_ref.clone();
  GdnDecodePlan ref_plan, quant_plan;
  const torch::Tensor ref_reads =
      ref_plan.prepare(reads, writes, conv_ref, ssm_ref);
  const torch::Tensor y_ref = gdn_recurrence_forward(qkv,
                                                     z,
                                                     b,
                                                     a,
                                                     packed,
                                                     conv_ref,
                                                     ssm_ref,
                                                     writes,
                                                     writes,
                                                     std::nullopt,
                                                     std::nullopt,
                                                     std::nullopt,
                                                     GdnPhase::DECODE,
                                                     /*fixed_query=*/1,
                                                     std::nullopt,
                                                     ref_reads);
  ASSERT_TRUE(supports_gdn_recurrence_quant(
      packed, kBatch, GdnPhase::DECODE, /*fixed_query=*/1, out_smooth));
  auto [eff_reads, conflict_flag] = quant_plan.prepare_inline(reads, writes);
  auto [y_q, y_scale] = gdn_recurrence_quant_forward(qkv,
                                                     z,
                                                     b,
                                                     a,
                                                     packed,
                                                     conv_q,
                                                     ssm_q,
                                                     writes,
                                                     writes,
                                                     std::nullopt,
                                                     std::nullopt,
                                                     out_smooth,
                                                     eff_reads,
                                                     conflict_flag);
  Sync();
  EXPECT_EQ(conflict_flag.cpu().item<int32_t>(), 1);
  EXPECT_LT(relative_l2_error(conv_q, conv_ref), 1e-4);
  EXPECT_LT(relative_l2_error(ssm_q, ssm_ref), 1e-4);
  const torch::Tensor ref_sm =
      y_ref.cpu().to(torch::kFloat32) * out_smooth.cpu().unsqueeze(0);
  const torch::Tensor ref_scale =
      std::get<0>(ref_sm.abs().max(/*dim=*/1)) / 127.0f;
  const torch::Tensor ref_q =
      torch::round(ref_sm / ref_scale.unsqueeze(1)).clamp(-127.0f, 127.0f);
  EXPECT_TRUE(
      torch::allclose(y_scale.cpu(), ref_scale, /*rtol=*/1e-2, /*atol=*/1e-4));
  EXPECT_LT(relative_l2_error(
                y_q.cpu().to(torch::kFloat32) * y_scale.cpu().unsqueeze(1),
                ref_q * ref_scale.unsqueeze(1)),
            0.01);

  // 3. Fused W8A8 output linear (single-token and multi-token).
  const torch::Tensor lin_w =
      torch::randint(-120, 121, {256, kHidden}, torch::kInt8).to(device_);
  const torch::Tensor lin_ws =
      (torch::rand({256}, torch::kFloat32) * 0.02f + 0.005f).to(f32_mlu);
  const torch::Tensor lin_sm =
      (torch::rand({kHidden}, torch::kFloat32) + 0.5f).to(f32_mlu);
  for (const int64_t rows : {1, 16}) {
    SCOPED_TRACE(rows);
    const torch::Tensor lx =
        (torch::randn({rows, kHidden}, torch::kFloat32) * 0.5f).to(bf16_mlu);
    ASSERT_TRUE(supports_w8a8_fused_linear(lx, lin_w, lin_ws, lin_sm));
    const torch::Tensor got =
        w8a8_fused_linear_forward(lx, lin_w, lin_ws, lin_sm);
    Sync();
    const torch::Tensor lx_sm =
        lx.cpu().to(torch::kFloat32) * lin_sm.cpu().unsqueeze(0);
    const torch::Tensor lx_sc =
        std::get<0>(lx_sm.abs().max(/*dim=*/1, /*keepdim=*/true)) / 127.0f;
    const torch::Tensor ref =
        torch::matmul(torch::round(lx_sm / lx_sc).clamp(-127.0f, 127.0f),
                      lin_w.cpu().to(torch::kFloat32).t()) *
        lx_sc * lin_ws.cpu().unsqueeze(0);
    EXPECT_LT(relative_l2_error(got, ref), 0.02);
  }
}

}  // namespace
}  // namespace xllm::kernel::mlu::bangc
