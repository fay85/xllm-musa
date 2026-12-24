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

#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "kernels/mlu/bangc/include/qwen_moe_decode.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"

namespace xllm::kernel::mlu::bangc {
namespace {

torch::Device mlu_device() { return torch::Device(torch::kPrivateUse1, 0); }

double relative_rmse(const torch::Tensor& got, const torch::Tensor& ref) {
  auto g = got.to(torch::kFloat32).cpu();
  auto r = ref.to(torch::kFloat32).cpu();
  const double diff_rms = std::sqrt((g - r).pow(2).mean().item<double>());
  const double ref_rms = std::sqrt(r.pow(2).mean().item<double>());
  return ref_rms > 1e-12 ? diff_rms / ref_rms : diff_rms;
}

// Reference router matching xLLM BF16 GEMM + FP32 Sigmoid/Softmax TopK.
std::pair<torch::Tensor, torch::Tensor> ref_gate(
    const torch::Tensor& x,
    const torch::Tensor& gate_w,
    const std::optional<torch::Tensor>& score_bias,
    int64_t topk,
    MegaGateScoring scoring,
    bool norm_topk_prob,
    float route_scale) {
  auto logits = torch::matmul(x, gate_w.t()).to(torch::kFloat32);
  torch::Tensor scores = (scoring == MegaGateScoring::SIGMOID)
                             ? torch::sigmoid(logits)
                             : torch::softmax(logits, /*dim=*/-1);
  torch::Tensor sel_scores =
      score_bias.has_value()
          ? (scores + score_bias->to(torch::kFloat32).unsqueeze(0))
          : scores;
  auto [top_sel, idx] = torch::topk(sel_scores, topk, /*dim=*/-1);
  (void)top_sel;
  auto rw = scores.gather(/*dim=*/-1, idx);
  if (norm_topk_prob) {
    rw = rw / (rw.sum(/*dim=*/-1, /*keepdim=*/true) + 1e-20f);
  }
  rw = rw * route_scale;
  return {rw.contiguous(), idx.to(torch::kInt32).contiguous()};
}

// Pack signed int4 [-8, 7] values into int8 (low nibble = even col, high =
// odd).
torch::Tensor pack_int4_pair(const torch::Tensor& q4) {
  auto q = q4.to(torch::kInt32);
  auto lo = q.slice(/*dim=*/-1, 0, q.size(-1), 2) & 0xF;
  auto hi =
      torch::bitwise_left_shift(q.slice(/*dim=*/-1, 1, q.size(-1), 2) & 0xF, 4);
  return (lo | hi).to(torch::kUInt8).view(torch::kInt8).contiguous();
}

torch::Tensor dequant_w4(const torch::Tensor& w_packed,
                         const torch::Tensor& scale_g_e_n,
                         int64_t group_size) {
  // w_packed: [E, N, K/2] int8; scale_g_e_n: [G, E, N] fp32
  auto u = w_packed.view(torch::kUInt8).to(torch::kInt32);
  auto lo = u & 0xF;
  lo = torch::where(lo >= 8, lo - 16, lo);
  auto hi = torch::bitwise_right_shift(u, 4) & 0xF;
  hi = torch::where(hi >= 8, hi - 16, hi);
  auto full =
      torch::stack({lo, hi}, /*dim=*/-1)
          .reshape({w_packed.size(0), w_packed.size(1), w_packed.size(2) * 2})
          .to(torch::kFloat32);
  auto sc = scale_g_e_n.permute({1, 2, 0}).contiguous().repeat_interleave(
      group_size, /*dim=*/-1);
  return full * sc;
}

torch::Tensor ref_shared(const torch::Tensor& x,
                         const torch::Tensor& w13_f32,
                         const torch::Tensor& w2_f32,
                         const std::optional<torch::Tensor>& sh_gate_w) {
  auto xf = x.to(torch::kFloat32);
  auto gu = torch::matmul(xf, w13_f32.t());
  const int64_t i_sh = w2_f32.size(1);
  auto g = gu.narrow(1, 0, i_sh);
  auto u = gu.narrow(1, i_sh, i_sh);
  auto act = torch::silu(g) * u;
  auto out = torch::matmul(act, w2_f32.t());
  if (sh_gate_w.has_value()) {
    auto gate =
        torch::sigmoid(torch::matmul(xf, sh_gate_w->to(torch::kFloat32).t()));
    out = out * gate;
  }
  return out.to(torch::kBFloat16);
}

torch::Tensor ref_routed_direct(const torch::Tensor& x_bf16,
                                const torch::Tensor& rw,
                                const torch::Tensor& eid,
                                const torch::Tensor& w13_f32,
                                const torch::Tensor& w2_f32,
                                int64_t ep_rank,
                                int64_t e_loc) {
  auto xf = x_bf16.to(torch::kFloat32);
  const int64_t t = xf.size(0);
  const int64_t d = xf.size(1);
  const int64_t k = rw.size(1);
  const int64_t i_dim = w2_f32.size(2);
  auto out = torch::zeros({t, d}, xf.options());
  auto eid_cpu = eid.cpu();
  auto rw_cpu = rw.cpu();
  const int64_t start_e = ep_rank * e_loc;
  std::vector<std::vector<int64_t>> e_toks(e_loc);
  std::vector<std::vector<float>> e_ws(e_loc);
  auto eid_acc = eid_cpu.accessor<int32_t, 2>();
  auto rw_acc = rw_cpu.accessor<float, 2>();
  for (int64_t ti = 0; ti < t; ++ti) {
    for (int64_t ki = 0; ki < k; ++ki) {
      const int64_t e = eid_acc[ti][ki];
      if (e < start_e || e >= start_e + e_loc) {
        continue;
      }
      const int64_t le = e - start_e;
      e_toks[le].push_back(ti);
      e_ws[le].push_back(rw_acc[ti][ki]);
    }
  }
  for (int64_t le = 0; le < e_loc; ++le) {
    if (e_toks[le].empty()) {
      continue;
    }
    auto idx =
        torch::tensor(e_toks[le], torch::TensorOptions().dtype(torch::kInt64))
            .to(xf.device());
    auto ws =
        torch::tensor(e_ws[le], torch::TensorOptions().dtype(torch::kFloat32))
            .to(xf.device())
            .unsqueeze(1);
    auto xe = xf.index_select(0, idx);
    auto gu = torch::matmul(xe, w13_f32[le].t());
    auto act = torch::silu(gu.narrow(1, 0, i_dim)) * gu.narrow(1, i_dim, i_dim);
    auto y = torch::matmul(act, w2_f32[le].t()) * ws;
    out.index_add_(0, idx, y);
  }
  return out.to(torch::kBFloat16);
}

struct CaseSpec {
  const char* name;
  int64_t d;
  int64_t i_dim;
  int64_t i_sh;
  int64_t e;
  int64_t k;
  int64_t ep_size;
  int64_t ep_rank;
  MegaMoeDtype dtype;
  int64_t w4_g;
  MegaGateScoring scoring;
  bool has_bias;
  bool has_sh_gate;
  float route_scale;
  std::vector<int32_t> row_tokens;
  int64_t t_pad;
  bool direct_unpacked;
  bool fuse_shared;
};

void run_case(const CaseSpec& cs) {
  auto dev = mlu_device();
  if (!detail::supports_mtp592_union8(dev)) {
    GTEST_SKIP() << "Requires MLU590 (mtp_592) with >= 8 clusters";
  }
  torch::manual_seed(42);
  const int64_t e_loc = cs.e / cs.ep_size;
  const bool quant = (cs.dtype != MegaMoeDtype::BF16);
  const int64_t t_local = cs.row_tokens[static_cast<size_t>(cs.ep_rank)];
  auto bf_opts = torch::TensorOptions().device(dev).dtype(torch::kBFloat16);
  auto f32_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat32);

  auto gate_w =
      (torch::randn({cs.e, cs.d}, f32_opts) * 0.05f).to(torch::kBFloat16);
  std::optional<torch::Tensor> score_bias;
  if (cs.has_bias) {
    score_bias = torch::randn({cs.e}, f32_opts) * 0.02f;
  }
  std::optional<torch::Tensor> input_smooth;
  if (quant) {
    input_smooth = torch::ones({cs.d}, f32_opts);
  }

  // Build weights + FP32 reference weights
  torch::Tensor w13, w2, w13_f32, w2_f32;
  std::optional<torch::Tensor> w13_scale, w2_scale, act_smooth;
  if (cs.dtype == MegaMoeDtype::BF16) {
    w13 = (torch::randn({e_loc, 2 * cs.i_dim, cs.d}, f32_opts) * 0.03f)
              .to(torch::kBFloat16);
    w2 = (torch::randn({e_loc, cs.d, cs.i_dim}, f32_opts) * 0.03f)
             .to(torch::kBFloat16);
    w13_f32 = w13.to(torch::kFloat32);
    w2_f32 = w2.to(torch::kFloat32);
  } else if (cs.dtype == MegaMoeDtype::W8A8) {
    w13 =
        torch::randint(-64,
                       64,
                       {e_loc, 2 * cs.i_dim, cs.d},
                       torch::TensorOptions().device(dev).dtype(torch::kInt32))
            .to(torch::kInt8);
    w2 = torch::randint(-64,
                        64,
                        {e_loc, cs.d, cs.i_dim},
                        torch::TensorOptions().device(dev).dtype(torch::kInt32))
             .to(torch::kInt8);
    w13_scale = torch::full({e_loc, 2 * cs.i_dim}, 0.0015f, f32_opts);
    w2_scale = torch::full({e_loc, cs.d}, 0.0015f, f32_opts);
    act_smooth = torch::ones({e_loc, cs.i_dim}, f32_opts);
    w13_f32 = w13.to(torch::kFloat32) * w13_scale->unsqueeze(-1);
    w2_f32 = w2.to(torch::kFloat32) * w2_scale->unsqueeze(-1);
  } else {
    auto q13 =
        torch::randint(-7,
                       8,
                       {e_loc, 2 * cs.i_dim, cs.d},
                       torch::TensorOptions().device(dev).dtype(torch::kInt32));
    auto q2 =
        torch::randint(-7,
                       8,
                       {e_loc, cs.d, cs.i_dim},
                       torch::TensorOptions().device(dev).dtype(torch::kInt32));
    w13 = pack_int4_pair(q13);
    w2 = pack_int4_pair(q2);
    // Distinct deterministic per-group / per-expert / per-channel scales to
    // catch any group-index addressing bug in W4A8 kernels.
    auto g13 = torch::arange(cs.d / cs.w4_g, f32_opts).view({-1, 1, 1});
    auto e_idx = torch::arange(e_loc, f32_opts).view({1, -1, 1});
    auto c13 = torch::arange(2 * cs.i_dim, f32_opts).view({1, 1, -1});
    w13_scale = (0.004f + 0.002f * torch::remainder(g13 * 3 + e_idx + c13, 5))
                    .contiguous();
    auto g2 = torch::arange(cs.i_dim / cs.w4_g, f32_opts).view({-1, 1, 1});
    auto c2 = torch::arange(cs.d, f32_opts).view({1, 1, -1});
    w2_scale = (0.004f + 0.002f * torch::remainder(g2 * 3 + e_idx + c2, 5))
                   .contiguous();
    act_smooth = torch::ones({e_loc, cs.i_dim}, f32_opts);
    w13_f32 = dequant_w4(w13, *w13_scale, cs.w4_g);
    w2_f32 = dequant_w4(w2, *w2_scale, cs.w4_g);
  }

  // Build shared weights (BF16 or W8A8)
  torch::Tensor sh_w13, sh_w2, sh_w13_f32, sh_w2_f32;
  std::optional<torch::Tensor> sh_w13_s, sh_w2_s, sh_in_sm, sh_act_sm,
      sh_gate_w;
  if (cs.fuse_shared) {
    if (!quant) {
      sh_w13 = (torch::randn({2 * cs.i_sh, cs.d}, f32_opts) * 0.03f)
                   .to(torch::kBFloat16);
      sh_w2 = (torch::randn({cs.d, cs.i_sh}, f32_opts) * 0.03f)
                  .to(torch::kBFloat16);
      sh_w13_f32 = sh_w13.to(torch::kFloat32);
      sh_w2_f32 = sh_w2.to(torch::kFloat32);
    } else {
      sh_w13 = torch::randint(
                   -64,
                   64,
                   {2 * cs.i_sh, cs.d},
                   torch::TensorOptions().device(dev).dtype(torch::kInt32))
                   .to(torch::kInt8);
      sh_w2 = torch::randint(
                  -64,
                  64,
                  {cs.d, cs.i_sh},
                  torch::TensorOptions().device(dev).dtype(torch::kInt32))
                  .to(torch::kInt8);
      sh_w13_s = torch::full({2 * cs.i_sh}, 0.0015f, f32_opts);
      sh_w2_s = torch::full({cs.d}, 0.0015f, f32_opts);
      sh_in_sm = torch::ones({cs.d}, f32_opts);
      sh_act_sm = torch::ones({cs.i_sh}, f32_opts);
      sh_w13_f32 = sh_w13.to(torch::kFloat32) * sh_w13_s->unsqueeze(-1);
      sh_w2_f32 = sh_w2.to(torch::kFloat32) * sh_w2_s->unsqueeze(-1);
    }
    if (cs.has_sh_gate) {
      sh_gate_w =
          (torch::randn({1, cs.d}, f32_opts) * 0.05f).to(torch::kBFloat16);
    }
  }

  // Generate per-rank inputs and run Stage 1 MegaGate for each rank
  std::vector<torch::Tensor> rank_x;
  std::vector<torch::Tensor> rank_packed;
  std::vector<torch::Tensor> rank_ref_out;
  for (int64_t r = 0; r < cs.ep_size; ++r) {
    const int64_t tr = cs.row_tokens[static_cast<size_t>(r)];
    auto xr = (torch::randn({tr, cs.d}, f32_opts) * 0.5f).to(torch::kBFloat16);
    rank_x.push_back(xr);
    auto pr = mega_gate_forward(xr,
                                gate_w,
                                score_bias,
                                input_smooth,
                                cs.t_pad,
                                cs.k,
                                cs.scoring,
                                true,
                                cs.route_scale,
                                quant);
    // Verify pad tail is exact zeros
    if (cs.t_pad > tr) {
      EXPECT_EQ(pr.slice(0, tr, cs.t_pad).abs().max().item<float>(), 0.0f)
          << cs.name << " pad tail non-zero on rank " << r;
    }
    rank_packed.push_back(pr);
  }

  // Verify Stage 1 routing accuracy on local rank
  if (t_local > 0) {
    auto [ref_rw, ref_eid] = ref_gate(rank_x[cs.ep_rank],
                                      gate_w,
                                      score_bias,
                                      cs.k,
                                      cs.scoring,
                                      true,
                                      cs.route_scale);
    const int64_t hw = (quant ? (cs.d + 4) : (cs.d * 2) + 3) >> 2;
    const int64_t payload_bytes = quant ? (cs.d + 4) : (cs.d * 2);
    const int64_t hidden_words = (payload_bytes + 3) >> 2;
    (void)hw;
    auto got_rw = rank_packed[cs.ep_rank]
                      .narrow(0, 0, t_local)
                      .narrow(1, hidden_words, cs.k);
    auto got_eid = rank_packed[cs.ep_rank]
                       .narrow(0, 0, t_local)
                       .narrow(1, hidden_words + cs.k, cs.k)
                       .contiguous()
                       .view(torch::kInt32);
    auto routes = mega_gate_direct(rank_x[cs.ep_rank],
                                   gate_w,
                                   score_bias,
                                   cs.k,
                                   cs.scoring,
                                   /*norm_topk_prob=*/true,
                                   cs.route_scale,
                                   quant);
    EXPECT_TRUE(routes.reduce_weight.is_contiguous());
    EXPECT_TRUE(routes.expert_id.is_contiguous());
    EXPECT_TRUE(torch::equal(routes.reduce_weight.cpu(), got_rw.cpu()))
        << cs.name;
    EXPECT_TRUE(torch::equal(routes.expert_id.cpu(), got_eid.cpu())) << cs.name;
    EXPECT_LT(relative_rmse(got_rw, ref_rw), 2e-3) << cs.name;
    EXPECT_TRUE(torch::equal(got_eid.cpu(), ref_eid.cpu())) << cs.name;
  }

  // Stage 2 MegaMoE
  MegaMoeForwardParams p;
  p.x_local = rank_x[cs.ep_rank];
  p.input_smooth = input_smooth;
  p.w13 = w13;
  p.w13_scale = w13_scale;
  p.act_smooth = act_smooth;
  p.w2 = w2;
  p.w2_scale = w2_scale;
  if (cs.fuse_shared) {
    p.sh_w13 = sh_w13;
    p.sh_w13_scale = sh_w13_s;
    p.sh_w2 = sh_w2;
    p.sh_w2_scale = sh_w2_s;
    p.sh_input_smooth = sh_in_sm;
    p.sh_act_smooth = sh_act_sm;
    p.sh_gate_w = sh_gate_w;
  }
  p.row_tokens = cs.row_tokens;
  p.dtype = cs.dtype;
  p.ep_size = cs.ep_size;
  p.ep_rank = cs.ep_rank;
  p.t_pad = cs.t_pad;
  p.num_total_experts = cs.e;
  p.topk = cs.k;
  p.w4_group_size = cs.w4_g;
  p.direct_unpacked = cs.direct_unpacked;

  torch::Tensor ref_out;
  if (cs.direct_unpacked) {
    auto [ref_rw, ref_eid] = ref_gate(
        rank_x[0], gate_w, score_bias, cs.k, cs.scoring, true, cs.route_scale);
    p.direct_x = rank_x[0];
    p.direct_rw = ref_rw;
    p.direct_eid = ref_eid;
    ref_out = ref_routed_direct(
        rank_x[0], ref_rw, ref_eid, w13_f32, w2_f32, cs.ep_rank, e_loc);
    if (cs.fuse_shared && t_local > 0) {
      ref_out = (ref_out.to(torch::kFloat32) +
                 ref_shared(rank_x[0], sh_w13_f32, sh_w2_f32, sh_gate_w)
                     .to(torch::kFloat32))
                    .to(torch::kBFloat16);
    }
  } else {
    auto gathered = torch::cat(rank_packed, /*dim=*/0).contiguous();
    p.gathered_packed = gathered;
    p.packed_local = rank_packed[cs.ep_rank];
    ref_out = torch::zeros({cs.ep_size * cs.t_pad, cs.d}, bf_opts);
    for (int64_t r = 0; r < cs.ep_size; ++r) {
      const int64_t tr = cs.row_tokens[static_cast<size_t>(r)];
      if (tr == 0) {
        continue;
      }
      auto [rw_r, eid_r] = ref_gate(rank_x[r],
                                    gate_w,
                                    score_bias,
                                    cs.k,
                                    cs.scoring,
                                    true,
                                    cs.route_scale);
      auto ro = ref_routed_direct(
          rank_x[r], rw_r, eid_r, w13_f32, w2_f32, cs.ep_rank, e_loc);
      if (cs.fuse_shared && r == cs.ep_rank) {
        ro = (ro.to(torch::kFloat32) +
              ref_shared(rank_x[r], sh_w13_f32, sh_w2_f32, sh_gate_w)
                  .to(torch::kFloat32))
                 .to(torch::kBFloat16);
      }
      ref_out.narrow(0, r * cs.t_pad, tr).copy_(ro);
    }
  }

  auto got_out = mega_moe_forward(p);
  ASSERT_EQ(cnrtQueueSync(torch_mlu::getCurMLUStream()), cnrtSuccess);

  ASSERT_EQ(got_out.sizes(), ref_out.sizes()) << cs.name;
  EXPECT_TRUE(torch::isfinite(got_out).all().item<bool>()) << cs.name;
  const double tol = quant ? 0.035 : 0.015;
  EXPECT_LT(relative_rmse(got_out, ref_out), tol) << cs.name;

  // Verify pad slots are exact zeros in packed mode
  if (!cs.direct_unpacked) {
    for (int64_t r = 0; r < cs.ep_size; ++r) {
      const int64_t tr = cs.row_tokens[static_cast<size_t>(r)];
      if (cs.t_pad > tr) {
        EXPECT_EQ(got_out.narrow(0, r * cs.t_pad + tr, cs.t_pad - tr)
                      .abs()
                      .max()
                      .item<float>(),
                  0.0f)
            << cs.name << " moe_out pad slot non-zero on rank " << r;
      }
    }
  }
}

TEST(BangcMegaMoeTest, Joyai48BAllDtypesDecodeAndPrefill) {
  run_case({"joyai_bf16_dec",
            2048,
            768,
            768,
            256,
            8,
            8,
            0,
            MegaMoeDtype::BF16,
            0,
            MegaGateScoring::SIGMOID,
            true,
            false,
            2.5f,
            {4, 4, 4, 4, 4, 4, 4, 4},
            4,
            false,
            true});
  run_case({"joyai_w8a8_dec_uneven",
            2048,
            768,
            768,
            256,
            8,
            4,
            2,
            MegaMoeDtype::W8A8,
            0,
            MegaGateScoring::SIGMOID,
            true,
            false,
            2.5f,
            {5, 3, 7, 2},
            8,
            false,
            true});
  run_case({"joyai_w4a8_g128_dec",
            2048,
            768,
            768,
            256,
            8,
            8,
            1,
            MegaMoeDtype::W4A8,
            128,
            MegaGateScoring::SIGMOID,
            true,
            false,
            2.5f,
            {3, 4, 2, 4, 1, 3, 4, 2},
            4,
            false,
            true});
  run_case({"joyai_bf16_prefill",
            2048,
            768,
            768,
            256,
            8,
            8,
            0,
            MegaMoeDtype::BF16,
            0,
            MegaGateScoring::SIGMOID,
            true,
            false,
            2.5f,
            {64, 64, 64, 64, 64, 64, 64, 64},
            64,
            false,
            false});
}

TEST(BangcMegaMoeTest, Qwen35AndQwen4AllDtypesDecodePrefillAndEdge) {
  run_case({"qwen35_bf16_zero_local",
            2048,
            512,
            512,
            256,
            8,
            8,
            3,
            MegaMoeDtype::BF16,
            0,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {4, 4, 4, 0, 4, 4, 4, 4},
            4,
            false,
            true});
  run_case({"qwen35_w8a8_dec",
            2048,
            512,
            512,
            256,
            8,
            8,
            0,
            MegaMoeDtype::W8A8,
            0,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {4, 4, 4, 4, 4, 4, 4, 4},
            4,
            false,
            true});
  run_case({"qwen35_w4a8_g256_uneven",
            2048,
            512,
            512,
            256,
            8,
            8,
            0,
            MegaMoeDtype::W4A8,
            256,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {3, 4, 2, 3, 1, 4, 2, 3},
            4,
            false,
            true});
  run_case({"qwen35_w4a8_g256_prefill",
            2048,
            512,
            512,
            256,
            8,
            8,
            0,
            MegaMoeDtype::W4A8,
            256,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {64, 64, 64, 64, 64, 64, 64, 64},
            64,
            false,
            true});
  run_case({"qwen35_w4a8_ep4_t1_shgate",
            2048,
            512,
            512,
            256,
            8,
            4,
            0,
            MegaMoeDtype::W4A8,
            256,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {1, 1, 1, 1},
            1,
            false,
            true});
  run_case({"qwen35_w4a8_ep4_t2_shgate",
            2048,
            512,
            512,
            256,
            8,
            4,
            1,
            MegaMoeDtype::W4A8,
            256,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {2, 2, 2, 2},
            2,
            false,
            true});
  run_case({"qwen35_bf16_direct_prefill",
            2048,
            512,
            512,
            256,
            8,
            2,
            0,
            MegaMoeDtype::BF16,
            0,
            MegaGateScoring::SOFTMAX,
            false,
            false,
            1.0f,
            {129, 0},
            129,
            true,
            false});
  run_case({"qwen35_w4a8_direct_unpacked",
            2048,
            512,
            512,
            256,
            8,
            4,
            1,
            MegaMoeDtype::W4A8,
            256,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {8, 8, 8, 8},
            8,
            true,
            false});
}

TEST(BangcMegaMoeTest, Qwen38FlashNextAllDtypes) {
  run_case({"qwen38_bf16_dec",
            2560,
            640,
            640,
            512,
            10,
            8,
            0,
            MegaMoeDtype::BF16,
            0,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {4, 4, 4, 4, 4, 4, 4, 4},
            4,
            false,
            true});
  run_case({"qwen38_w8a8_dec",
            2560,
            640,
            640,
            512,
            10,
            8,
            2,
            MegaMoeDtype::W8A8,
            0,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {4, 3, 4, 2, 4, 3, 4, 1},
            4,
            false,
            true});
  run_case({"qwen38_w4a8_g128_dec",
            2560,
            640,
            640,
            512,
            10,
            8,
            0,
            MegaMoeDtype::W4A8,
            128,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {3, 4, 2, 4, 3, 2, 4, 3},
            4,
            false,
            true});
}

TEST(BangcMegaMoeTest, MluGraphCaptureAndReplay) {
  auto dev = mlu_device();
  if (!detail::supports_mtp592_union8(dev)) {
    GTEST_SKIP() << "Requires MLU590 (mtp_592) with >= 8 clusters";
  }
  torch::manual_seed(123);
  constexpr int64_t D = 2048, I = 512, E = 256, K = 8, EP = 8, G = 256;
  constexpr int64_t E_loc = E / EP, T = 4;
  auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
  auto bf = torch::TensorOptions().device(dev).dtype(torch::kBFloat16);

  auto x_static = (torch::randn({T, D}, f32) * 0.5f).to(torch::kBFloat16);
  auto gate_w = (torch::randn({E, D}, f32) * 0.05f).to(torch::kBFloat16);
  auto in_sm = torch::ones({D}, f32);
  auto w13 = pack_int4_pair(
      torch::randint(-7,
                     8,
                     {E_loc, 2 * I, D},
                     torch::TensorOptions().device(dev).dtype(torch::kInt32)));
  auto w2 = pack_int4_pair(
      torch::randint(-7,
                     8,
                     {E_loc, D, I},
                     torch::TensorOptions().device(dev).dtype(torch::kInt32)));
  auto w13_s = torch::full({D / G, E_loc, 2 * I}, 0.008f, f32);
  auto w2_s = torch::full({I / G, E_loc, D}, 0.008f, f32);
  auto act_sm = torch::ones({E_loc, I}, f32);
  auto sh_w13 =
      torch::randint(-64,
                     64,
                     {2 * I, D},
                     torch::TensorOptions().device(dev).dtype(torch::kInt32))
          .to(torch::kInt8);
  auto sh_w2 =
      torch::randint(-64,
                     64,
                     {D, I},
                     torch::TensorOptions().device(dev).dtype(torch::kInt32))
          .to(torch::kInt8);
  auto sh_w13_s = torch::full({2 * I}, 0.0015f, f32);
  auto sh_w2_s = torch::full({D}, 0.0015f, f32);
  auto sh_in_sm = torch::ones({D}, f32);
  auto sh_act_sm = torch::ones({I}, f32);
  auto sh_gate_w = (torch::randn({1, D}, f32) * 0.05f).to(torch::kBFloat16);

  torch::Tensor gathered_static;
  auto run_once = [&]() {
    auto packed = mega_gate_forward(x_static,
                                    gate_w,
                                    std::nullopt,
                                    in_sm,
                                    T,
                                    K,
                                    MegaGateScoring::SOFTMAX,
                                    true,
                                    1.0f,
                                    true);
    if (!gathered_static.defined()) {
      gathered_static = torch::zeros({EP * T, packed.size(1)}, f32);
    }
    gathered_static.narrow(0, 0, T).copy_(packed);
    MegaMoeForwardParams p;
    p.x_local = x_static;
    p.input_smooth = in_sm;
    p.gathered_packed = gathered_static;
    p.packed_local = packed;
    p.w13 = w13;
    p.w13_scale = w13_s;
    p.act_smooth = act_sm;
    p.w2 = w2;
    p.w2_scale = w2_s;
    p.sh_w13 = sh_w13;
    p.sh_w13_scale = sh_w13_s;
    p.sh_w2 = sh_w2;
    p.sh_w2_scale = sh_w2_s;
    p.sh_input_smooth = sh_in_sm;
    p.sh_act_smooth = sh_act_sm;
    p.sh_gate_w = sh_gate_w;
    p.row_tokens = {T, T, T, T, T, T, T, T};
    p.dtype = MegaMoeDtype::W4A8;
    p.ep_size = EP;
    p.ep_rank = 0;
    p.t_pad = T;
    p.num_total_experts = E;
    p.topk = K;
    p.w4_group_size = G;
    return mega_moe_forward(p);
  };

  // Warmup on non-default stream before capture
  auto cap_stream = torch_mlu::getStreamFromPool();
  torch::Tensor out_static;
  {
    torch_mlu::mlu::MLUStreamGuard g(cap_stream);
    for (int i = 0; i < 2; ++i) {
      out_static = run_once();
    }
    cap_stream.synchronize();
  }

  torch_mlu::MLUGraph graph;
  {
    torch_mlu::mlu::MLUStreamGuard g(cap_stream);
    graph.capture_begin();
    out_static = run_once();
    graph.capture_end();
    cap_stream.synchronize();
  }

  // Mutate inputs and verify graph replay matches eager bit-for-bit!
  auto x_new = (torch::randn({T, D}, f32) * 0.6f).to(torch::kBFloat16);
  x_static.copy_(x_new);
  {
    torch_mlu::mlu::MLUStreamGuard g(cap_stream);
    graph.replay();
    cap_stream.synchronize();
  }
  auto graph_out = out_static.clone();
  auto eager_out = run_once();
  ASSERT_EQ(cnrtQueueSync(torch_mlu::getCurMLUStream()), cnrtSuccess);
  EXPECT_TRUE(torch::equal(graph_out.cpu(), eager_out.cpu()));
}

TEST(BangcMegaMoeTest, MegaWireUnpackUniformAndUneven) {
  auto dev = mlu_device();
  if (!detail::supports_mtp592_union8(dev)) {
    GTEST_SKIP() << "Requires MLU590 (mtp_592) with >= 8 clusters";
  }
  torch::manual_seed(123);
  auto f32_opts = torch::TensorOptions().device(dev).dtype(torch::kFloat32);

  for (bool quant : {false, true}) {
    const int64_t d = 2048;
    const int64_t e = 256;
    const int64_t k = 8;
    const int64_t ep_size = 4;
    const int64_t ep_rank = 1;
    const std::vector<int32_t> row_tokens = {17, 23, 0, 19};
    const int64_t t_pad = 24;
    const int64_t t_global = 59;

    auto gate_w = (torch::randn({e, d}, f32_opts) * 0.05f).to(torch::kBFloat16);
    std::optional<torch::Tensor> smooth;
    if (quant) {
      smooth = torch::ones({d}, f32_opts);
    }

    std::vector<torch::Tensor> rank_packed;
    std::vector<torch::Tensor> ref_rw_list;
    std::vector<torch::Tensor> ref_eid_list;
    std::vector<torch::Tensor> ref_x_list;
    for (int64_t r = 0; r < ep_size; ++r) {
      auto xr =
          (torch::randn({row_tokens[static_cast<size_t>(r)], d}, f32_opts) *
           0.5f)
              .to(torch::kBFloat16);
      auto pr = mega_gate_forward(xr,
                                  gate_w,
                                  std::nullopt,
                                  smooth,
                                  t_pad,
                                  k,
                                  MegaGateScoring::SOFTMAX,
                                  true,
                                  1.0f,
                                  quant);
      rank_packed.push_back(pr);
      if (row_tokens[static_cast<size_t>(r)] > 0) {
        auto [rw_r, eid_r] = ref_gate(
            xr, gate_w, std::nullopt, k, MegaGateScoring::SOFTMAX, true, 1.0f);
        ref_rw_list.push_back(rw_r);
        ref_eid_list.push_back(eid_r);
        ref_x_list.push_back(xr);
      }
    }

    auto gathered = torch::cat(rank_packed, /*dim=*/0).contiguous();
    auto unpacked = mega_wire_unpack(gathered,
                                     rank_packed[ep_rank],
                                     row_tokens,
                                     ep_size,
                                     ep_rank,
                                     t_pad,
                                     d,
                                     k,
                                     quant);
    ASSERT_EQ(cnrtQueueSync(torch_mlu::getCurMLUStream()), cnrtSuccess);

    EXPECT_EQ(unpacked.x.size(0), t_global);
    EXPECT_EQ(unpacked.x.size(1), d);
    auto ref_rw = torch::cat(ref_rw_list, /*dim=*/0);
    auto ref_eid = torch::cat(ref_eid_list, /*dim=*/0);
    EXPECT_LT((unpacked.reduce_weight - ref_rw).abs().max().item<float>(),
              1e-2f);
    EXPECT_GT((unpacked.expert_id == ref_eid)
                  .to(torch::kFloat32)
                  .mean()
                  .item<float>(),
              0.99f);
    if (!quant) {
      auto ref_x = torch::cat(ref_x_list, /*dim=*/0);
      EXPECT_EQ((unpacked.x.to(torch::kFloat32) - ref_x.to(torch::kFloat32))
                    .abs()
                    .max()
                    .item<float>(),
                0.0f);
    } else {
      ASSERT_TRUE(unpacked.scale.has_value());
      EXPECT_EQ(unpacked.scale->size(0), t_global);
      auto ref_x = torch::cat(ref_x_list, /*dim=*/0).to(torch::kFloat32);
      auto deq = unpacked.x.to(torch::kFloat32) * unpacked.scale->unsqueeze(1);
      EXPECT_LT(relative_rmse(deq, ref_x), 0.02);
    }
  }
}

TEST(BangcMegaMoeTest, LargePrefillCsrFastLut8192) {
  run_case({"qwen36_w4a8_prefill_8192",
            2048,
            512,
            512,
            256,
            8,
            4,
            0,
            MegaMoeDtype::W4A8,
            256,
            MegaGateScoring::SOFTMAX,
            false,
            true,
            1.0f,
            {2048, 2048, 2048, 2048},
            2048,
            false,
            false});
}

TEST(BangcMegaMoeTest, JoyaiRealBiasDirectUnpackedAndE128Gate) {
  auto dev = mlu_device();
  if (!detail::supports_mtp592_union8(dev)) {
    GTEST_SKIP() << "Requires MLU590 (mtp_592) with >= 8 clusters";
  }
  torch::manual_seed(77);
  auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);

  // Verify E=128 split-K decode workspace sizing (k_splits=16 > 8).
  {
    const int64_t d = 2048, e = 128, k = 8, t = 16;
    auto x = (torch::randn({t, d}, f32) * 0.5f).to(torch::kBFloat16);
    auto gw = (torch::randn({e, d}, f32) * 0.05f).to(torch::kBFloat16);
    auto packed = mega_gate_forward(x,
                                    gw,
                                    std::nullopt,
                                    std::nullopt,
                                    t,
                                    k,
                                    MegaGateScoring::SOFTMAX,
                                    true,
                                    1.0f,
                                    false);
    ASSERT_EQ(cnrtQueueSync(torch_mlu::getCurMLUStream()), cnrtSuccess);
    auto [ref_rw, ref_eid] =
        ref_gate(x, gw, std::nullopt, k, MegaGateScoring::SOFTMAX, true, 1.0f);
    const int64_t hw = (d * 2 + 3) >> 2;
    auto got_rw = packed.narrow(1, hw, k).contiguous();
    EXPECT_LT((got_rw - ref_rw).abs().max().item<float>(), 1e-2f);
  }

  // Verify real JoyAI large-offset BF16 score_bias (~25.0) + direct_unpacked
  // multi-rank.
  {
    const int64_t d = 2048, e = 256, k = 8;
    auto gw = (torch::randn({e, d}, f32) * 0.05f).to(torch::kBFloat16);
    auto bias_f32 = (25.0f + torch::randn({e}, f32) * 0.04f)
                        .to(torch::kBFloat16)
                        .to(torch::kFloat32)
                        .contiguous();
    for (int64_t t : {1, 15, 64}) {
      auto x = (torch::randn({t, d}, f32) * 0.5f).to(torch::kBFloat16);
      auto packed = mega_gate_forward(x,
                                      gw,
                                      bias_f32,
                                      std::nullopt,
                                      t,
                                      k,
                                      MegaGateScoring::SIGMOID,
                                      true,
                                      2.5f,
                                      false);
      auto [ref_rw, ref_eid] =
          ref_gate(x, gw, bias_f32, k, MegaGateScoring::SIGMOID, true, 2.5f);
      const int64_t hw = (d * 2 + 3) >> 2;
      auto got_rw = packed.narrow(1, hw, k).contiguous();
      EXPECT_LT((got_rw - ref_rw).abs().max().item<float>(), 1e-2f);
    }
    // Astra #1: reject untiled I=384 for W8A8/W4A8.
    EXPECT_FALSE(supports_mega_moe(
        dev, 2048, 384, 256, 64, 8, 4, MegaMoeDtype::W8A8, 0));
    EXPECT_FALSE(supports_mega_moe(
        dev, 2048, 384, 256, 64, 8, 4, MegaMoeDtype::W4A8, 128));
    EXPECT_TRUE(supports_mega_moe(
        dev, 2048, 512, 256, 64, 8, 4, MegaMoeDtype::W4A8, 256));

    // Astra #2: vectorized T=96 large bias (25.0) + very negative logit (-16)
    // must NOT cancel sigmoid weights to zero.
    {
      const int64_t t_vec = 96;
      const auto bf16 = f32.dtype(torch::kBFloat16);
      auto x_one = torch::zeros({t_vec, d}, bf16);
      x_one.select(1, 0).fill_(1.0f);
      auto gw_neg = torch::zeros({e, d}, bf16);
      gw_neg.narrow(0, 0, k).select(1, 0).fill_(-16.0f);
      auto b_hi = torch::zeros({e}, f32);
      b_hi.narrow(0, 0, k).fill_(25.0f);
      auto packed = mega_gate_forward(x_one,
                                      gw_neg,
                                      b_hi,
                                      std::nullopt,
                                      t_vec,
                                      k,
                                      MegaGateScoring::SIGMOID,
                                      true,
                                      2.5f,
                                      false);
      const int64_t hw = (d * 2 + 3) >> 2;
      auto got_rw = packed.narrow(1, hw, k).contiguous();
      // Expected: 8 equal non-zero weights summing to route_scale=2.5 -> 0.3125
      EXPECT_LT((got_rw - 0.3125f).abs().max().item<float>(), 1e-3f);
    }

    for (int64_t r : {0, 3}) {
      run_case({"joyai_direct_unpacked_ep4",
                2048,
                768,
                768,
                256,
                8,
                4,
                r,
                MegaMoeDtype::BF16,
                0,
                MegaGateScoring::SIGMOID,
                true,
                false,
                2.5f,
                {32, 0, 0, 0},
                32,
                true,
                false});
    }
  }
}

TEST(BangcMegaMoeTest, SingleRankHighELocAndZeroCopyWorkspace) {
  const auto dev = mlu_device();
  if (!detail::supports_mtp592_union8(dev)) {
    GTEST_SKIP() << "MegaMoE requires MLU590 (mtp_592) Union8 hardware";
  }
  torch::manual_seed(20261215);
  EXPECT_TRUE(
      supports_mega_moe(dev, 2048, 512, 256, 256, 8, 1, MegaMoeDtype::BF16, 0));
  EXPECT_TRUE(supports_mega_moe(
      dev, 2048, 512, 256, 256, 8, 1, MegaMoeDtype::W4A8, 256));
  EXPECT_TRUE(supports_mega_moe(
      dev, 2560, 640, 512, 512, 10, 1, MegaMoeDtype::BF16, 0));
  EXPECT_FALSE(
      supports_mega_moe(dev, 64, 128, 512, 512, 4, 1, MegaMoeDtype::BF16, 0));
  EXPECT_FALSE(
      supports_mega_moe(dev, 128, 64, 512, 512, 4, 1, MegaMoeDtype::BF16, 0));

  auto run = [&](const char* name,
                 int64_t d,
                 int64_t i,
                 int64_t e,
                 int64_t k,
                 int64_t ep,
                 int64_t rank,
                 MegaMoeDtype dt,
                 int64_t g,
                 std::vector<int32_t> rt,
                 bool direct,
                 bool sh) {
    int64_t tpad = *std::max_element(rt.begin(), rt.end());
    run_case({name,
              d,
              i,
              std::min(i, d / 2),
              e,
              k,
              ep,
              rank,
              dt,
              g,
              MegaGateScoring::SOFTMAX,
              false,
              true,
              1.0f,
              std::move(rt),
              tpad,
              direct,
              sh});
  };

  // Single-rank EP=1 E_loc=256/512, CSR scratch/LUT/streaming, BF16 edges, ZC
  // DP.
  for (auto [dt, g] : std::vector<std::pair<MegaMoeDtype, int64_t>>{
           {MegaMoeDtype::BF16, 0},
           {MegaMoeDtype::W8A8, 0},
           {MegaMoeDtype::W4A8, 256}}) {
    for (int32_t t : {8, 128})
      run("ep1_e256", 2048, 512, 256, 8, 1, 0, dt, g, {t}, true, true);
  }
  for (int32_t t : {8, 128})
    run("ep1_e512_bf16",
        2560,
        640,
        512,
        10,
        1,
        0,
        MegaMoeDtype::BF16,
        0,
        {t},
        true,
        true);
  run("ep1_e512_d128_csr",
      128,
      128,
      512,
      4,
      1,
      0,
      MegaMoeDtype::BF16,
      0,
      {65},
      true,
      true);
  run("ep1_e512_nonfast_lut",
      256,
      128,
      512,
      10,
      1,
      0,
      MegaMoeDtype::BF16,
      0,
      {5120},
      true,
      true);
  run("dp_e512_large_lut",
      256,
      128,
      512,
      10,
      1,
      0,
      MegaMoeDtype::BF16,
      0,
      {5120},
      false,
      false);
  run("dp_e512_streaming",
      128,
      128,
      512,
      2,
      1,
      0,
      MegaMoeDtype::BF16,
      0,
      {33024},
      false,
      false);
  run("ep1_d128_i512_bf16",
      128,
      512,
      64,
      4,
      1,
      0,
      MegaMoeDtype::BF16,
      0,
      {128},
      true,
      true);
  run("ep1_d2560_i256_bf16",
      2560,
      256,
      64,
      4,
      1,
      0,
      MegaMoeDtype::BF16,
      0,
      {128},
      true,
      true);
  run("dp_zc_w8a8_512",
      2048,
      512,
      256,
      8,
      4,
      1,
      MegaMoeDtype::W8A8,
      0,
      {128, 128, 128, 128},
      false,
      false);
  run("dp_zc_w4a8_512",
      2048,
      512,
      256,
      8,
      4,
      2,
      MegaMoeDtype::W4A8,
      256,
      {128, 128, 128, 128},
      false,
      false);
  run("dp_zc_bf16_1536",
      2048,
      512,
      256,
      8,
      4,
      0,
      MegaMoeDtype::BF16,
      0,
      {384, 384, 384, 384},
      false,
      false);

  // Skewed W4A8 decode at E_loc=512, T=384, K=4 producing 513 Queue-2 units
  // (>512).
  const auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
  {
    const int64_t t = 384, d = 2048, i = 512, e = 512, k = 4, g = 256;
    const auto i32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
    auto x = (torch::randn({t, d}, f32) * 0.5f).to(torch::kBFloat16);
    auto w13 = pack_int4_pair(torch::randint(-7, 8, {e, 2 * i, d}, i32));
    auto w2 = pack_int4_pair(torch::randint(-7, 8, {e, d, i}, i32));
    auto w13_s = torch::full({d / g, e, 2 * i}, 0.006f, f32);
    auto w2_s = torch::full({i / g, e, d}, 0.006f, f32);
    auto act_sm = torch::ones({e, i}, f32);
    auto eid_cpu = torch::empty({t, k}, torch::kInt32);
    auto ea = eid_cpu.accessor<int32_t, 2>();
    for (int64_t r = 0; r < t; ++r) {
      ea[r][0] = 0;
      ea[r][1] = 1 + static_cast<int32_t>(r % 8);
      ea[r][2] = (r < 264) ? (1 + static_cast<int32_t>((r % 8 + 1) % 8))
                           : static_cast<int32_t>(10 + (r - 264));
      ea[r][3] = (r < 382) ? static_cast<int32_t>(130 + r) : 9;
    }
    auto rw = torch::full({t, k}, 0.25f, f32);
    rw[381][3] = 4.0f;  // Amplify expert 511 (513th Queue-2 unit) so omission
                        // fails loudly.
    auto eid = eid_cpu.to(dev);
    MegaMoeForwardParams fp;
    fp.x_local = x;
    fp.direct_x = x;
    fp.direct_rw = rw;
    fp.direct_eid = eid;
    fp.direct_unpacked = true;
    fp.w13 = w13;
    fp.w13_scale = w13_s;
    fp.act_smooth = act_sm;
    fp.w2 = w2;
    fp.w2_scale = w2_s;
    fp.num_total_experts = e;
    fp.topk = k;
    fp.ep_size = 1;
    fp.ep_rank = 0;
    fp.t_pad = t;
    fp.row_tokens = {static_cast<int32_t>(t)};
    fp.dtype = MegaMoeDtype::W4A8;
    fp.w4_group_size = g;
    auto got = mega_moe_forward(fp);
    auto ref = ref_routed_direct(
        x, rw, eid, dequant_w4(w13, w13_s, g), dequant_w4(w2, w2_s, g), 0, e);
    EXPECT_LT(relative_rmse(got, ref), 0.035);
    EXPECT_LT(relative_rmse(got[381], ref[381]), 0.05);
  }

  // Direct gate edge cases: t=0 empty, t=33 scalar tail, E=128 t=512 null
  // scratch.
  auto gw256 = (torch::randn({256, 2048}, f32) * 0.05f).to(torch::kBFloat16);
  auto r0 = mega_gate_direct(torch::empty({0, 2048}, gw256.options()),
                             gw256,
                             std::nullopt,
                             8,
                             MegaGateScoring::SOFTMAX,
                             true,
                             1.0f,
                             false);
  EXPECT_EQ(r0.reduce_weight.size(0), 0);
  EXPECT_EQ(r0.expert_id.size(0), 0);
  auto x33 = (torch::randn({33, 2048}, f32) * 0.5f).to(torch::kBFloat16);
  auto r33 = mega_gate_direct(
      x33, gw256, std::nullopt, 8, MegaGateScoring::SOFTMAX, true, 1.0f, false);
  auto [ref_rw33, ref_eid33] = ref_gate(
      x33, gw256, std::nullopt, 8, MegaGateScoring::SOFTMAX, true, 1.0f);
  EXPECT_LT((r33.reduce_weight - ref_rw33).abs().max().item<float>(), 1e-2f);
  EXPECT_TRUE(torch::equal(r33.expert_id, ref_eid33));
  auto gw128 = (torch::randn({128, 2048}, f32) * 0.05f).to(torch::kBFloat16);
  auto x512 = (torch::randn({512, 2048}, f32) * 0.5f).to(torch::kBFloat16);
  auto r512 = mega_gate_direct(x512,
                               gw128,
                               std::nullopt,
                               8,
                               MegaGateScoring::SOFTMAX,
                               true,
                               1.0f,
                               false);
  auto [ref_rw512, ref_eid512] = ref_gate(
      x512, gw128, std::nullopt, 8, MegaGateScoring::SOFTMAX, true, 1.0f);
  EXPECT_LT((r512.reduce_weight - ref_rw512).abs().max().item<float>(), 1e-2f);
  EXPECT_TRUE(torch::equal(r512.expert_id, ref_eid512));
}

torch::Tensor ref_expanded(const MegaMoeExpandedParams& p,
                           const torch::Tensor& xr,
                           const std::vector<int32_t>& eff,
                           int64_t hits) {
  const int64_t i_dim = p.w13.size(1) / 2;
  auto out = torch::zeros({hits, xr.size(1)}, xr.options());
  auto deq = [&](const torch::Tensor& w,
                 const std::optional<torch::Tensor>& s,
                 int64_t e) {
    if (p.dtype == MegaMoeDtype::BF16) {
      return w[e].to(torch::kFloat32);
    }
    if (p.dtype == MegaMoeDtype::W8A8) {
      return w[e].to(torch::kFloat32) * (*s)[e].unsqueeze(1);
    }
    return dequant_w4(
        w.narrow(0, e, 1), s->narrow(1, e, 1), p.w4_group_size)[0];
  };
  for (int64_t e = 0, r0 = 0; e < static_cast<int64_t>(eff.size()); ++e) {
    const int64_t c = eff[e];
    if (c <= 0) {
      continue;
    }
    auto gu =
        torch::matmul(xr.narrow(0, r0, c), deq(p.w13, p.w13_scale, e).t());
    auto act = torch::silu(gu.narrow(1, 0, i_dim)) * gu.narrow(1, i_dim, i_dim);
    if (p.act_smooth.has_value()) {
      act = act * (*p.act_smooth)[e].unsqueeze(0);
    }
    out.narrow(0, r0, c).copy_(
        torch::matmul(act, deq(p.w2, p.w2_scale, e).t()));
    r0 += c;
  }
  return out.to(torch::kBFloat16);
}

TEST(BangcMegaMoeTest, MegaMoeExpandedA2A) {
  const auto dev = mlu_device();
  if (!detail::supports_mtp592_union8(dev)) {
    GTEST_SKIP() << "Requires mtp_592 Union8";
  }
  torch::manual_seed(20261216);
  const auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
  const auto i32 = torch::TensorOptions().device(dev).dtype(torch::kInt32);
  auto run = [&](MegaMoeDtype dt,
                 int64_t d,
                 int64_t i,
                 int64_t g,
                 const std::vector<int32_t>& cnt,
                 const std::vector<int32_t>& eff,
                 int64_t m_cap,
                 int64_t hint,
                 double tol,
                 bool graph) {
    const int64_t e_loc = static_cast<int64_t>(cnt.size());
    int64_t hits = 0;
    for (int32_t c : eff) {
      hits += c;
    }
    MegaMoeExpandedParams p{{},
                            std::nullopt,
                            torch::tensor(cnt, torch::kInt32).to(dev),
                            {},
                            std::nullopt,
                            std::nullopt,
                            {},
                            std::nullopt,
                            dt,
                            g,
                            hint};
    torch::Tensor xr;
    if (dt == MegaMoeDtype::BF16) {
      p.x = (torch::randn({m_cap, d}, f32) * 0.5f).to(torch::kBFloat16);
      p.w13 =
          (torch::randn({e_loc, 2 * i, d}, f32) * 0.04f).to(torch::kBFloat16);
      p.w2 = (torch::randn({e_loc, d, i}, f32) * 0.04f).to(torch::kBFloat16);
      xr = p.x.to(torch::kFloat32);
    } else {
      p.x = torch::randint(-120, 121, {m_cap, d}, i32).to(torch::kInt8);
      p.x_scale = torch::rand({m_cap}, f32) * 0.01f + 0.002f;
      p.act_smooth = torch::rand({e_loc, i}, f32) * 0.5f + 0.75f;
      xr = p.x.to(torch::kFloat32) * p.x_scale->unsqueeze(1);
      if (dt == MegaMoeDtype::W8A8) {
        p.w13 =
            torch::randint(-100, 101, {e_loc, 2 * i, d}, i32).to(torch::kInt8);
        p.w2 = torch::randint(-100, 101, {e_loc, d, i}, i32).to(torch::kInt8);
        p.w13_scale = torch::rand({e_loc, 2 * i}, f32) * 0.002f + 0.0005f;
        p.w2_scale = torch::rand({e_loc, d}, f32) * 0.002f + 0.0005f;
      } else {
        p.w13 = pack_int4_pair(torch::randint(-7, 8, {e_loc, 2 * i, d}, i32));
        p.w2 = pack_int4_pair(torch::randint(-7, 8, {e_loc, d, i}, i32));
        p.w13_scale = torch::rand({d / g, e_loc, 2 * i}, f32) * 0.01f + 0.003f;
        p.w2_scale = torch::rand({i / g, e_loc, d}, f32) * 0.01f + 0.003f;
      }
    }
    auto got = mega_moe_expanded_forward(p);
    ASSERT_EQ(got.sizes(), torch::IntArrayRef({m_cap, d}));
    if (hits > 0) {
      EXPECT_LT(
          relative_rmse(got.narrow(0, 0, hits), ref_expanded(p, xr, eff, hits)),
          tol);
    }
    if (graph && m_cap > 0) {
      auto cs = torch_mlu::getStreamFromPool(false, dev.index());
      torch_mlu::MLUGraph gcap;
      torch::Tensor og;
      {
        torch_mlu::mlu::MLUStreamGuard sg(cs);
        gcap.capture_begin();
        og = mega_moe_expanded_forward(p);
        gcap.capture_end();
      }
      gcap.replay();
      cnrtQueueSync(cs);
      EXPECT_TRUE(torch::equal(og.narrow(0, 0, hits).cpu(),
                               got.narrow(0, 0, hits).cpu()));
    }
  };
  const std::vector<int32_t> bf16(16, 12), w8(16, 40), w8_dec(24, 64);
  const std::vector<int32_t> w4_24(20, 24), w4_3t(8, 64), w4_221(8, 221);
  std::vector<int32_t> c17(32, 0);
  std::fill_n(c17.begin(), 17, 1);
  // BF16 dual-IO macro-batch + graph; malformed negative/overflow clamp
  run(MegaMoeDtype::BF16, 2048, 512, 0, bf16, bf16, 256, 192, 0.015, true);
  run(MegaMoeDtype::BF16,
      2048,
      512,
      0,
      {-2, 3, 3, 999},
      {0, 3, 1, 0},
      4,
      4,
      0.015,
      false);
  // W8A8 D=2176/I=640 m=40; unlocked 32-IPU m=64 + graph; empty M_cap=0
  run(MegaMoeDtype::W8A8, 2176, 640, 0, w8, w8, 1024, 512, 0.025, false);
  run(MegaMoeDtype::W8A8,
      2048,
      512,
      0,
      w8_dec,
      w8_dec,
      1536,
      1536,
      0.025,
      true);
  run(MegaMoeDtype::W8A8,
      2048,
      512,
      0,
      {0, 0, 0, 0},
      {0, 0, 0, 0},
      0,
      0,
      0.025,
      false);
  // W4A8 unlocked m=24 decode+graph; clean_q1 tail; 3-tile W2; m=221 preload
  run(MegaMoeDtype::W4A8, 2048, 512, 256, w4_24, w4_24, 512, 480, 0.035, true);
  run(MegaMoeDtype::W4A8, 2560, 256, 128, c17, c17, 64, 17, 0.035, false);
  run(MegaMoeDtype::W4A8, 2304, 512, 128, w4_3t, w4_3t, 512, 512, 0.035, false);
  run(MegaMoeDtype::W4A8,
      2048,
      768,
      128,
      w4_221,
      w4_221,
      1768,
      221,
      0.035,
      false);
}

TEST(BangcMegaMoeTest, MegaGateDispatchA2A) {
  const auto dev = mlu_device();
  if (!supports_mega_gate(dev, 2048, 256, 8)) {
    GTEST_SKIP() << "MegaGate requires mtp_592";
  }
  const auto f32 = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
  const auto i8 = torch::TensorOptions().device(dev).dtype(torch::kInt8);
  auto check = [&](int64_t t,
                   int64_t d,
                   int64_t e,
                   int64_t k,
                   MegaGateScoring sc,
                   bool hb,
                   bool norm,
                   bool q,
                   bool graph,
                   float scale,
                   int32_t sm_mode) {
    torch::manual_seed(20261217 + t * 13 + e);
    auto x = (torch::randn({t, d}, f32) * 0.5f).to(torch::kBFloat16);
    auto gw = (torch::randn({e, d}, f32) * 0.05f).to(torch::kBFloat16);
    std::optional<torch::Tensor> bias, sm;
    if (hb) {
      bias = torch::randn({e}, f32) * 0.2f;
    }
    if (q && sm_mode > 0) {
      sm = (sm_mode == 1 ? torch::rand({d}, f32) : torch::rand({e, d}, f32)) *
               0.8f +
           0.5f;
    }
    const int64_t db = q ? (d + 4) : (d * 2);
    auto disp = torch::empty({t * k * db}, i8);
    auto got = mega_gate_dispatch(x, gw, bias, sm, disp, k, sc, norm, scale, q);
    auto [ref_rw, ref_eid] = ref_gate(x, gw, bias, k, sc, norm, scale);
    EXPECT_LT(relative_rmse(got.reduce_weight, ref_rw), 0.02);
    auto eid = ref_eid.cpu().contiguous();
    const int32_t* ep = eid.data_ptr<int32_t>();
    const int64_t s_tot = t * k;
    std::vector<int32_t> cnt(e, 0), cur(e, 0), comb(s_tot, 0);
    for (int64_t s = 0; s < s_tot; ++s) {
      cnt[ep[s]]++;
    }
    for (int64_t j = 0, r = 0; j < e; ++j) {
      cur[j] = r;
      r += cnt[j];
    }
    for (int64_t s = 0; s < s_tot; ++s) {
      comb[s] = cur[ep[s]]++;
    }
    EXPECT_TRUE(
        torch::equal(got.token_count.cpu(), torch::tensor(cnt, torch::kInt32)));
    EXPECT_TRUE(torch::equal(got.combine_idx.cpu(),
                             torch::tensor(comb, torch::kInt32)));
    auto d2 = disp.view({s_tot, db}).cpu().contiguous();
    auto xf = x.to(torch::kFloat32).cpu().contiguous();
    auto xb = x.cpu().contiguous();
    auto smc = sm ? sm->cpu().contiguous() : torch::Tensor();
    for (int64_t s = 0; s < s_tot; ++s) {
      const int32_t pos = comb[s];
      if (!q) {
        ASSERT_TRUE(torch::equal(d2[pos].view(torch::kBFloat16), xb[s / k]));
      } else {
        auto deq = d2[pos].narrow(0, 0, d).to(torch::kFloat32) *
                   d2[pos].narrow(0, d, 4).view(torch::kFloat32).item<float>();
        auto ref_x = sm_mode == 0 ? xf[s / k]
                                  : (sm_mode == 1 ? (xf[s / k] * smc)
                                                  : (xf[s / k] * smc[ep[s]]));
        ASSERT_LT(relative_rmse(deq, ref_x), 0.025);
      }
    }
    if (graph) {
      auto dg = torch::empty_like(disp);
      torch_mlu::MLUGraph gcap;
      MegaGateDispatchOutput go;
      auto cs = torch_mlu::getStreamFromPool(false, dev.index());
      {
        torch_mlu::mlu::MLUStreamGuard sg(cs);
        gcap.capture_begin();
        go = mega_gate_dispatch(x, gw, bias, sm, dg, k, sc, norm, scale, q);
        gcap.capture_end();
      }
      gcap.replay();
      cnrtQueueSync(cs);
      EXPECT_TRUE(torch::equal(go.combine_idx.cpu(), got.combine_idx.cpu()));
      EXPECT_TRUE(torch::equal(dg.cpu(), disp.cpu()));
    }
  };
  check(17,
        2048,
        256,
        8,
        MegaGateScoring::SOFTMAX,
        false,
        true,
        true,
        true,
        1.0f,
        1);
  check(8,
        2048,
        256,
        8,
        MegaGateScoring::SIGMOID,
        true,
        true,
        true,
        false,
        2.5f,
        2);
  check(48,
        2560,
        256,
        8,
        MegaGateScoring::SOFTMAX,
        false,
        false,
        true,
        false,
        1.5f,
        1);
  check(64,
        2048,
        64,
        8,
        MegaGateScoring::SOFTMAX,
        false,
        true,
        false,
        false,
        1.0f,
        0);
  auto gw128 = torch::full({128, 2048}, -0.05f, f32).to(torch::kBFloat16);
  gw128[0].fill_(-72.0f / 2048.0f);
  gw128[1].fill_(-73.0f / 2048.0f);
  for (int64_t t : {2, 65}) {
    auto xt = torch::ones({t, 2048}, f32).to(torch::kBFloat16);
    auto rt = mega_gate_direct(xt,
                               gw128,
                               std::nullopt,
                               2,
                               MegaGateScoring::SIGMOID,
                               true,
                               1.0f,
                               false);
    auto [ref_rw, _] = ref_gate(
        xt, gw128, std::nullopt, 2, MegaGateScoring::SIGMOID, true, 1.0f);
    EXPECT_LT(relative_rmse(rt.reduce_weight, ref_rw), 1e-2);
  }
  auto d1 = torch::empty({512}, i8);
  auto g1 = mega_gate_dispatch(
      torch::zeros({1, 128}, f32).to(torch::kBFloat16),
      torch::zeros({64, 128}, f32).to(torch::kBFloat16),
      torch::full({64}, -std::numeric_limits<float>::max(), f32),
      std::nullopt,
      d1,
      2,
      MegaGateScoring::SIGMOID,
      true,
      1.0f,
      false);
  EXPECT_TRUE(
      torch::equal(g1.combine_idx.cpu(), torch::tensor({0, 1}, torch::kInt32)));
  EXPECT_EQ(g1.token_count.sum().item<int64_t>(), 2);
  EXPECT_EQ(g1.token_count.max().item<int64_t>(), 1);
}

TEST(BangcMegaMoeTest, QwenMoeQuantExpandNonZeroEpRank) {
  const torch::Device dev = mlu_device();
  if (!detail::supports_mtp592_union8(dev)) {
    GTEST_SKIP() << "Requires MLU590 (mtp_592) with >= 8 clusters";
  }
  torch::manual_seed(20261222);
  constexpr int32_t kExperts = 256, kLocal = 128, kStart = 128, kTopK = 8,
                    kHidden = 2048;
  const auto opts = torch::TensorOptions().device(dev);
  const torch::Tensor smooth =
      (torch::rand({kHidden}, opts.dtype(torch::kFloat32)) + 0.5f).contiguous();
  for (const int32_t rows : {64, 96}) {
    SCOPED_TRACE(::testing::Message() << "rows=" << rows);
    ASSERT_TRUE(supports_qwen_moe_quant_expand(
        rows, kExperts, kLocal, kTopK, kHidden, /*ep_size=*/2, dev.index()));
    const int32_t total = rows * kTopK, padded = ((total + 63) / 64) * 64;
    std::vector<int32_t> id_host(total), ref_counts(kExperts, 0),
        ref_prefix(kExperts + 1, 0);
    for (int32_t t = 0; t < rows; ++t) {
      for (int32_t k = 0; k < kTopK; ++k) {
        const int32_t eid = (k < 6) ? (kStart + ((t * 7 + k * 13) % kLocal))
                                    : ((t * 5 + k * 11) % kStart);
        id_host[t * kTopK + k] = eid;
        ++ref_counts[eid];
      }
    }
    for (int32_t e = 0; e < kExperts; ++e) {
      ref_prefix[e + 1] = ref_prefix[e] + ref_counts[e];
    }
    std::vector<int32_t> cursor = ref_prefix, ref_combine(total);
    for (int32_t r = 0; r < total; ++r) {
      ref_combine[r] = cursor[id_host[r]]++;
    }
    const torch::Tensor ids =
        torch::tensor(id_host, torch::kInt32).reshape({rows, kTopK}).to(dev);
    const torch::Tensor x =
        (torch::randn({rows, kHidden}, torch::kFloat32) * 0.5f)
            .to(opts.dtype(torch::kBFloat16));
    torch::Tensor combine =
        torch::empty({rows, kTopK}, opts.dtype(torch::kInt32));
    torch::Tensor counts = torch::empty({kExperts}, opts.dtype(torch::kInt32));
    torch::Tensor prefix =
        torch::empty({kExperts + 1}, opts.dtype(torch::kInt32));
    torch::Tensor exp_q =
        torch::empty({total, kHidden}, opts.dtype(torch::kInt8));
    torch::Tensor exp_sc =
        torch::empty({padded + 128}, opts.dtype(torch::kFloat32));
    ASSERT_TRUE(try_qwen_moe_quant_expand(torch_mlu::getCurMLUStream(),
                                          ids.data_ptr<int32_t>(),
                                          x.data_ptr(),
                                          smooth.data_ptr<float>(),
                                          combine.data_ptr<int32_t>(),
                                          counts.data_ptr<int32_t>(),
                                          prefix.data_ptr<int32_t>(),
                                          exp_q.data_ptr(),
                                          exp_sc.data_ptr<float>(),
                                          rows,
                                          kExperts,
                                          kLocal,
                                          kStart));
    ASSERT_EQ(cnrtQueueSync(torch_mlu::getCurMLUStream()), cnrtSuccess);
    EXPECT_TRUE(
        torch::equal(counts.cpu(), torch::tensor(ref_counts, torch::kInt32)));
    EXPECT_TRUE(
        torch::equal(prefix.cpu(), torch::tensor(ref_prefix, torch::kInt32)));
    EXPECT_TRUE(torch::equal(combine.cpu().flatten(),
                             torch::tensor(ref_combine, torch::kInt32)));
    const torch::Tensor x_sm =
        x.cpu().to(torch::kFloat32) * smooth.cpu().unsqueeze(0);
    const torch::Tensor ref_sc =
        std::get<0>(x_sm.abs().max(/*dim=*/1)) / 127.0f;
    const torch::Tensor ref_xq = torch::round(x_sm / ref_sc.unsqueeze(1))
                                     .clamp(-127.0f, 127.0f)
                                     .to(torch::kInt8);
    const torch::Tensor got_q = exp_q.cpu(), got_sc = exp_sc.cpu();
    const int32_t base = ref_prefix[kStart];
    if (rows == 96) {
      ASSERT_GT(ref_prefix[kStart + kLocal] - base, 512);
    }
    for (int32_t r = 0; r < total; ++r) {
      if (id_host[r] < kStart || id_host[r] >= kStart + kLocal) {
        continue;
      }
      const int32_t li = ref_combine[r] - base, t = r / kTopK;
      EXPECT_NEAR(got_sc[li].item<float>(), ref_sc[t].item<float>(), 1e-4f);
      EXPECT_LE((got_q[li].to(torch::kInt32) - ref_xq[t].to(torch::kInt32))
                    .abs()
                    .max()
                    .item<int32_t>(),
                1);
    }
  }
}

}  // namespace
}  // namespace xllm::kernel::mlu::bangc
