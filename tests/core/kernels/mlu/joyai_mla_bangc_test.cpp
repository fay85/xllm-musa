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

#include <framework/core/MLUStream.h>
#include <framework/core/device.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <vector>

#include "kernels/mlu/bangc/include/joyai_mla.h"

namespace xllm::kernel::mlu::bangc {
namespace {

constexpr int64_t kHidden = 2048;
constexpr int64_t kQkvADim = 2112;
constexpr int64_t kQLora = 1536;
constexpr int64_t kKvLora = 512;
constexpr int64_t kQkNope = 128;
constexpr int64_t kQkRope = 64;
constexpr int64_t kQkHead = 192;
constexpr int64_t kVHead = 128;
constexpr int64_t kLatent = 576;
constexpr int64_t kMaxDecodeU8 = 64;

torch::Device get_mlu_device() { return torch::Device(torch::kPrivateUse1, 0); }

torch::Tensor rmsnorm_ref(const torch::Tensor& x,
                          const torch::Tensor& weight,
                          float eps) {
  torch::Tensor xf = x.to(torch::kFloat32);
  torch::Tensor wf = weight.to(torch::kFloat32);
  torch::Tensor rms =
      torch::rsqrt(xf.pow(2).mean(/*dim=*/-1, /*keepdim=*/true) + eps);
  return (xf * rms * wf).to(torch::kBFloat16);
}

torch::Tensor interleaved_rope_ref(const torch::Tensor& x,
                                   const torch::Tensor& cos_cache,
                                   const torch::Tensor& sin_cache,
                                   const torch::Tensor& positions) {
  torch::Tensor clamped_pos = positions.clamp_min(0).to(torch::kLong);
  torch::Tensor cos_p =
      cos_cache.index_select(/*dim=*/0, clamped_pos).to(torch::kFloat32);
  torch::Tensor sin_p =
      sin_cache.index_select(/*dim=*/0, clamped_pos).to(torch::kFloat32);
  while (cos_p.dim() < x.dim()) {
    cos_p = cos_p.unsqueeze(1);
    sin_p = sin_p.unsqueeze(1);
  }
  torch::Tensor xf = x.to(torch::kFloat32);
  auto shape = xf.sizes().vec();
  auto pair_shape = shape;
  pair_shape.back() = shape.back() / 2;
  pair_shape.push_back(2);
  torch::Tensor pairs = xf.view(pair_shape);
  torch::Tensor rot =
      torch::stack({-pairs.select(-1, 1), pairs.select(-1, 0)}, /*dim=*/-1)
          .reshape(shape);
  return (xf * cos_p + rot * sin_p).to(torch::kBFloat16);
}

TEST(JoyaiMlaBangcTest, DecodePreAndPostAttnU8HandlesT25AndNegativePadding) {
  if (torch_mlu::device_count() <= 0) {
    GTEST_SKIP() << "No MLU device available";
  }
  const torch::Device device = get_mlu_device();
  if (!supports_joyai_mla(device)) {
    GTEST_SKIP() << "MLU device does not support JoyAI MLA Union8";
  }

  torch::manual_seed(2026);
  const auto bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  const auto f32_opts =
      torch::TensorOptions().dtype(torch::kFloat32).device(device);
  const auto i32_opts =
      torch::TensorOptions().dtype(torch::kInt32).device(device);
  constexpr float kEps = 1e-6f;
  constexpr int64_t kMaxPos = 128;
  constexpr int64_t kCacheSlots = 64;

  const torch::Tensor in_norm_w =
      (torch::randn({kHidden}, bf16_opts) * 0.25f + 1.0f).contiguous();
  const torch::Tensor post_norm_w =
      (torch::randn({kHidden}, bf16_opts) * 0.25f + 1.0f).contiguous();
  const torch::Tensor w_qkv =
      (torch::randn({kQkvADim, kHidden}, bf16_opts) * 0.02f).contiguous();
  const torch::Tensor q_a_w =
      (torch::randn({kQLora}, bf16_opts) * 0.25f + 1.0f).contiguous();
  const torch::Tensor kv_a_w =
      (torch::randn({kKvLora}, bf16_opts) * 0.25f + 1.0f).contiguous();
  const torch::Tensor angles =
      torch::arange(kMaxPos, torch::kFloat32).unsqueeze(1) *
      (torch::arange(kQkRope / 2, torch::kFloat32) + 1.0f)
          .repeat_interleave(2) *
      0.01f;
  const torch::Tensor cos_cache =
      angles.cos().to(torch::kBFloat16).to(device).contiguous();
  const torch::Tensor sin_cache =
      angles.sin().to(torch::kBFloat16).to(device).contiguous();

  torch::Tensor w_qkv_p = torch::empty_like(w_qkv);
  joyai_mla_prepack_wram_kchunk(
      w_qkv, w_qkv_p, /*total_n=*/2112, /*k_dim=*/2048);

  for (const int64_t heads :
       {int64_t{32}, int64_t{16}, int64_t{8}, int64_t{4}}) {
    const torch::Tensor w_qb =
        (torch::randn({heads * kQkHead, kQLora}, bf16_opts) * 0.02f)
            .contiguous();
    const torch::Tensor w_kc =
        (torch::randn({heads, kQkNope, kKvLora}, bf16_opts) * 0.02f)
            .contiguous();
    const torch::Tensor w_vc =
        (torch::randn({heads, kKvLora, kVHead}, bf16_opts) * 0.02f)
            .contiguous();
    const torch::Tensor w_o =
        (torch::randn({kHidden, heads * kVHead}, bf16_opts) * 0.02f)
            .contiguous();

    torch::Tensor w_kc_t = w_kc.transpose(1, 2).contiguous();
    torch::Tensor w_vc_t = w_vc.transpose(1, 2).contiguous();
    torch::Tensor w_qb_p = torch::empty_like(w_qb);
    torch::Tensor w_kc_p = torch::empty_like(w_kc_t);
    torch::Tensor w_vc_p = torch::empty_like(w_vc_t);
    torch::Tensor w_o_p = torch::empty_like(w_o);

    joyai_mla_prepack_wram_tiles(w_qb,
                                 w_qb_p,
                                 static_cast<int32_t>(heads * 3),
                                 /*n_dim=*/64,
                                 /*k_dim=*/1536);
    if (heads == 32) {
      joyai_mla_prepack_wram_tiles(
          w_kc_t, w_kc_p, /*num_tiles=*/32, /*n_dim=*/512, /*k_dim=*/128);
      joyai_mla_prepack_wram_tiles(
          w_vc_t, w_vc_p, /*num_tiles=*/32, /*n_dim=*/128, /*k_dim=*/512);
      joyai_mla_prepack_wram_kchunk(
          w_o, w_o_p, /*total_n=*/2048, /*k_dim=*/4096);
    } else if (heads == 16) {
      joyai_mla_prepack_wram_tiles(
          w_kc_t, w_kc_p, /*num_tiles=*/32, /*n_dim=*/256, /*k_dim=*/128);
      joyai_mla_prepack_wram_tiles(
          w_vc_t, w_vc_p, /*num_tiles=*/32, /*n_dim=*/64, /*k_dim=*/512);
      joyai_mla_prepack_wram_kchunk(
          w_o, w_o_p, /*total_n=*/2048, /*k_dim=*/2048);
    } else if (heads == 8) {
      joyai_mla_prepack_wram_tiles(
          w_kc_t, w_kc_p, /*num_tiles=*/32, /*n_dim=*/128, /*k_dim=*/128);
      joyai_mla_prepack_wram_tiles(
          w_vc_t, w_vc_p, /*num_tiles=*/16, /*n_dim=*/64, /*k_dim=*/512);
      joyai_mla_prepack_wram_tiles(
          w_o, w_o_p, /*num_tiles=*/32, /*n_dim=*/64, /*k_dim=*/1024);
    } else {
      joyai_mla_prepack_wram_tiles(
          w_kc_t, w_kc_p, /*num_tiles=*/32, /*n_dim=*/64, /*k_dim=*/128);
      joyai_mla_prepack_wram_tiles(
          w_vc_t, w_vc_p, /*num_tiles=*/8, /*n_dim=*/64, /*k_dim=*/512);
      joyai_mla_prepack_wram_tiles(
          w_o, w_o_p, /*num_tiles=*/32, /*n_dim=*/64, /*k_dim=*/512);
    }

    for (const int64_t tokens : {int64_t{1}, int64_t{25}, int64_t{37}}) {
      const torch::Tensor x =
          (torch::randn({tokens, kHidden}, bf16_opts) * 0.5f).contiguous();
      std::vector<int32_t> pos_vec(tokens);
      std::vector<int32_t> slot_vec(tokens);
      for (int64_t t = 0; t < tokens; ++t) {
        pos_vec[t] = (t == tokens - 1 && tokens > 1)
                         ? -1
                         : static_cast<int32_t>((t * 3 + 5) % kMaxPos);
        slot_vec[t] =
            (t == tokens - 1 && tokens > 1) ? -1 : static_cast<int32_t>(t + 2);
      }
      const torch::Tensor positions =
          torch::tensor(pos_vec, torch::kInt32).to(i32_opts).contiguous();
      const torch::Tensor slot_mapping =
          torch::tensor(slot_vec, torch::kInt32).to(i32_opts).contiguous();

      torch::Tensor k_cache =
          torch::full({kCacheSlots, kLatent}, 3.5f, bf16_opts);
      torch::Tensor qkv_a_scratch = torch::empty({tokens, kHidden}, bf16_opts);
      torch::Tensor kpe_part_scratch =
          torch::empty({2, kMaxDecodeU8, kQkRope}, f32_opts);
      torch::Tensor q_norm_scratch = torch::empty({tokens, kQLora}, bf16_opts);
      torch::Tensor q_input_out =
          torch::empty({tokens, heads, kLatent}, bf16_opts);

      if (heads == 32) {
        joyai_mla_decode_pre_attn_u8(x,
                                     in_norm_w,
                                     w_qkv_p,
                                     q_a_w,
                                     kv_a_w,
                                     w_qb_p,
                                     w_kc_p,
                                     cos_cache,
                                     sin_cache,
                                     positions,
                                     slot_mapping,
                                     qkv_a_scratch,
                                     kpe_part_scratch,
                                     q_norm_scratch,
                                     k_cache,
                                     q_input_out,
                                     /*write_k_cache=*/true,
                                     kEps);
      } else {
        joyai_mla_decode_pre_attn_u8_tp(x,
                                        in_norm_w,
                                        w_qkv_p,
                                        q_a_w,
                                        kv_a_w,
                                        w_qb_p,
                                        w_kc_p,
                                        cos_cache,
                                        sin_cache,
                                        positions,
                                        slot_mapping,
                                        qkv_a_scratch,
                                        kpe_part_scratch,
                                        q_norm_scratch,
                                        k_cache,
                                        q_input_out,
                                        heads,
                                        /*write_k_cache=*/true,
                                        kEps);
      }

      const torch::Tensor attn_latent =
          (torch::randn({tokens, heads, kKvLora}, bf16_opts) * 0.2f)
              .contiguous();
      torch::Tensor attn_bmm_scratch =
          torch::empty({tokens, heads, kVHead}, bf16_opts);
      torch::Tensor residual_out = torch::empty({tokens, kHidden}, bf16_opts);
      torch::Tensor ffn_in_out = torch::empty({tokens, kHidden}, bf16_opts);
      torch::Tensor o_partial_out = torch::empty({tokens, kHidden}, bf16_opts);

      if (heads == 32) {
        torch::Tensor part_ss_scratch =
            torch::empty({32, kMaxDecodeU8}, f32_opts);
        joyai_mla_decode_post_attn_u8(attn_latent,
                                      w_vc_p,
                                      w_o_p,
                                      x,
                                      post_norm_w,
                                      attn_bmm_scratch,
                                      part_ss_scratch,
                                      residual_out,
                                      ffn_in_out,
                                      kEps);
      } else {
        joyai_mla_decode_post_attn_u8_tp(
            attn_latent, w_vc_p, w_o_p, attn_bmm_scratch, o_partial_out, heads);
      }
      torch_mlu::getCurrentMLUStream(device.index()).synchronize();

      // Reference computation on CPU FP32.
      const torch::Tensor x_cpu = x.to(torch::kCPU);
      const torch::Tensor x_norm_ref =
          rmsnorm_ref(x_cpu, in_norm_w.to(torch::kCPU), kEps);
      const torch::Tensor qkv_ref =
          torch::matmul(x_norm_ref.to(torch::kFloat32),
                        w_qkv.to(torch::kCPU).to(torch::kFloat32).t())
              .to(torch::kBFloat16);
      const torch::Tensor q_norm_ref = rmsnorm_ref(
          qkv_ref.slice(-1, 0, kQLora), q_a_w.to(torch::kCPU), kEps);
      const torch::Tensor c_kv_ref =
          rmsnorm_ref(qkv_ref.slice(-1, kQLora, kQLora + kKvLora),
                      kv_a_w.to(torch::kCPU),
                      kEps);
      const torch::Tensor k_pe_ref =
          interleaved_rope_ref(qkv_ref.slice(-1, kQLora + kKvLora, kQkvADim),
                               cos_cache.to(torch::kCPU),
                               sin_cache.to(torch::kCPU),
                               positions.to(torch::kCPU));
      const torch::Tensor q_b_ref =
          torch::matmul(q_norm_ref.to(torch::kFloat32),
                        w_qb.to(torch::kCPU).to(torch::kFloat32).t())
              .to(torch::kBFloat16)
              .view({tokens, heads, kQkHead});
      const torch::Tensor q_nope_ref =
          torch::bmm(
              q_b_ref.slice(-1, 0, kQkNope).transpose(0, 1).to(torch::kFloat32),
              w_kc.to(torch::kCPU).to(torch::kFloat32))
              .transpose(0, 1)
              .to(torch::kBFloat16);
      const torch::Tensor q_pe_ref =
          interleaved_rope_ref(q_b_ref.slice(-1, kQkNope, kQkHead),
                               cos_cache.to(torch::kCPU),
                               sin_cache.to(torch::kCPU),
                               positions.to(torch::kCPU));
      const torch::Tensor q_in_ref = torch::cat({q_nope_ref, q_pe_ref}, -1);

      EXPECT_TRUE(
          torch::allclose(q_input_out.to(torch::kCPU).to(torch::kFloat32),
                          q_in_ref.to(torch::kFloat32),
                          /*rtol=*/3e-2,
                          /*atol=*/3e-2))
          << "q_input mismatch for heads=" << heads << ", tokens=" << tokens;

      const torch::Tensor k_cache_cpu = k_cache.to(torch::kCPU);
      const torch::Tensor latent_ref = torch::cat({c_kv_ref, k_pe_ref}, -1);
      for (int64_t t = 0; t < tokens; ++t) {
        if (slot_vec[t] >= 0) {
          EXPECT_TRUE(
              torch::allclose(k_cache_cpu[slot_vec[t]].to(torch::kFloat32),
                              latent_ref[t].to(torch::kFloat32),
                              /*rtol=*/3e-2,
                              /*atol=*/3e-2))
              << "k_cache mismatch at t=" << t << ", heads=" << heads;
        }
      }
      // Untouched slot 0 must preserve sentinel value (negative slot skipped).
      EXPECT_TRUE(torch::equal(k_cache_cpu[0],
                               torch::full({kLatent}, 3.5f, torch::kBFloat16)));

      const torch::Tensor bmm_ref =
          torch::bmm(
              attn_latent.to(torch::kCPU).transpose(0, 1).to(torch::kFloat32),
              w_vc.to(torch::kCPU).to(torch::kFloat32))
              .transpose(0, 1)
              .to(torch::kBFloat16)
              .reshape({tokens, heads * kVHead});
      const torch::Tensor o_ref =
          torch::matmul(bmm_ref.to(torch::kFloat32),
                        w_o.to(torch::kCPU).to(torch::kFloat32).t())
              .to(torch::kBFloat16);
      if (heads == 32) {
        const torch::Tensor res_ref = (x_cpu + o_ref).to(torch::kBFloat16);
        const torch::Tensor ffn_ref =
            rmsnorm_ref(res_ref, post_norm_w.to(torch::kCPU), kEps);
        EXPECT_TRUE(
            torch::allclose(residual_out.to(torch::kCPU).to(torch::kFloat32),
                            res_ref.to(torch::kFloat32),
                            /*rtol=*/3e-2,
                            /*atol=*/3e-2));
        EXPECT_TRUE(
            torch::allclose(ffn_in_out.to(torch::kCPU).to(torch::kFloat32),
                            ffn_ref.to(torch::kFloat32),
                            /*rtol=*/3e-2,
                            /*atol=*/3e-2));
      } else {
        EXPECT_TRUE(
            torch::allclose(o_partial_out.to(torch::kCPU).to(torch::kFloat32),
                            o_ref.to(torch::kFloat32),
                            /*rtol=*/3e-2,
                            /*atol=*/3e-2));
      }
    }
  }
}

TEST(JoyaiMlaBangcTest, GatherLatentSplitAndInplaceQRopePrefill) {
  if (torch_mlu::device_count() <= 0) {
    GTEST_SKIP() << "No MLU device available";
  }
  const torch::Device device = get_mlu_device();
  if (!supports_joyai_mla(device)) {
    GTEST_SKIP() << "MLU device does not support JoyAI MLA";
  }

  torch::manual_seed(2027);
  const auto bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  const auto i32_opts =
      torch::TensorOptions().dtype(torch::kInt32).device(device);

  // Multi-sequence short KV gather exercises the B > 1 cluster sizing fix.
  constexpr int32_t kBlockSize = 16;
  constexpr int32_t kBatch = 16;
  constexpr int32_t kMaxBlocks = 2;
  std::vector<int32_t> kv_lens(kBatch);
  std::vector<int32_t> kv_cu(kBatch + 1, 0);
  std::vector<int32_t> bt_flat(kBatch * kMaxBlocks, 0);
  for (int32_t b = 0; b < kBatch; ++b) {
    kv_lens[b] = (b % 3 == 0) ? 2 : 19;
    kv_cu[b + 1] = kv_cu[b] + kv_lens[b];
    bt_flat[b * kMaxBlocks] = 2 * b + 1;
    bt_flat[b * kMaxBlocks + 1] = 2 * b;
  }
  const int32_t total_kv = kv_cu.back();
  const torch::Tensor k_cache =
      torch::randn({kBatch * kMaxBlocks, kBlockSize, kLatent}, bf16_opts)
          .contiguous();
  const torch::Tensor block_table = torch::tensor(bt_flat, torch::kInt32)
                                        .view({kBatch, kMaxBlocks})
                                        .to(i32_opts)
                                        .contiguous();
  const torch::Tensor kv_seq_lens =
      torch::tensor(kv_lens, torch::kInt32).to(i32_opts).contiguous();
  const torch::Tensor kv_cu_seq_lens =
      torch::tensor(kv_cu, torch::kInt32).to(i32_opts).contiguous();
  torch::Tensor c_kv_out = torch::empty({total_kv, kKvLora}, bf16_opts);
  torch::Tensor k_pe_out = torch::empty({total_kv, kQkRope}, bf16_opts);

  joyai_mla_gather_latent_split(k_cache,
                                block_table,
                                kv_seq_lens,
                                kv_cu_seq_lens,
                                c_kv_out,
                                k_pe_out,
                                kBlockSize);

  // In-place Q-RoPE prefill exercises __restrict__ and hn_impl sync fixes.
  constexpr int64_t kTokens = 29;
  const torch::Tensor angles =
      torch::arange(64, torch::kFloat32).unsqueeze(1) *
      (torch::arange(kQkRope / 2, torch::kFloat32) + 1.0f)
          .repeat_interleave(2) *
      0.02f;
  const torch::Tensor cos_cache =
      angles.cos().to(torch::kBFloat16).to(device).contiguous();
  const torch::Tensor sin_cache =
      angles.sin().to(torch::kBFloat16).to(device).contiguous();
  const torch::Tensor positions =
      torch::arange(kTokens, torch::kInt32).to(i32_opts).contiguous();

  // Also test block_size = 128 with kv_len = 129 (1-token tail block).
  constexpr int32_t kLargeBlock = 128;
  const torch::Tensor k_cache_128 =
      torch::randn({2, kLargeBlock, kLatent}, bf16_opts).contiguous();
  const torch::Tensor bt_128 =
      torch::tensor({{1, 0}}, torch::kInt32).to(i32_opts).contiguous();
  const torch::Tensor kv_lens_128 =
      torch::tensor({129}, torch::kInt32).to(i32_opts).contiguous();
  const torch::Tensor kv_cu_128 =
      torch::tensor({0, 129}, torch::kInt32).to(i32_opts).contiguous();
  torch::Tensor c_kv_128 = torch::empty({129, kKvLora}, bf16_opts);
  torch::Tensor k_pe_128 = torch::empty({129, kQkRope}, bf16_opts);
  joyai_mla_gather_latent_split(k_cache_128,
                                bt_128,
                                kv_lens_128,
                                kv_cu_128,
                                c_kv_128,
                                k_pe_128,
                                kLargeBlock);

  for (const int64_t heads :
       {int64_t{32}, int64_t{16}, int64_t{8}, int64_t{4}}) {
    torch::Tensor q =
        torch::randn({kTokens, heads, kQkHead}, bf16_opts).contiguous();
    const torch::Tensor q_orig_cpu = q.to(torch::kCPU).clone();
    joyai_mla_q_rope_inplace_prefill(q, cos_cache, sin_cache, positions);
    torch_mlu::getCurrentMLUStream(device.index()).synchronize();

    const torch::Tensor q_cpu = q.to(torch::kCPU);
    EXPECT_TRUE(torch::equal(q_cpu.slice(-1, 0, kQkNope),
                             q_orig_cpu.slice(-1, 0, kQkNope)))
        << "q_nope modified for heads=" << heads;
    const torch::Tensor q_pe_ref =
        interleaved_rope_ref(q_orig_cpu.slice(-1, kQkNope, kQkHead),
                             cos_cache.to(torch::kCPU),
                             sin_cache.to(torch::kCPU),
                             positions.to(torch::kCPU));
    EXPECT_TRUE(
        torch::allclose(q_cpu.slice(-1, kQkNope, kQkHead).to(torch::kFloat32),
                        q_pe_ref.to(torch::kFloat32),
                        /*rtol=*/2e-2,
                        /*atol=*/2e-2))
        << "q_pe mismatch for heads=" << heads;
  }

  const torch::Tensor k_cache_cpu = k_cache.to(torch::kCPU);
  const torch::Tensor c_kv_cpu = c_kv_out.to(torch::kCPU);
  const torch::Tensor k_pe_cpu = k_pe_out.to(torch::kCPU);
  for (int32_t b = 0; b < kBatch; ++b) {
    for (int32_t i = 0; i < kv_lens[b]; ++i) {
      const int32_t phys_blk = bt_flat[b * kMaxBlocks + (i / kBlockSize)];
      const int32_t off = i % kBlockSize;
      const torch::Tensor expected = k_cache_cpu[phys_blk][off];
      EXPECT_TRUE(
          torch::equal(c_kv_cpu[kv_cu[b] + i], expected.slice(0, 0, kKvLora)));
      EXPECT_TRUE(torch::equal(k_pe_cpu[kv_cu[b] + i],
                               expected.slice(0, kKvLora, kLatent)));
    }
  }
  const torch::Tensor k_cache_128_cpu = k_cache_128.to(torch::kCPU);
  EXPECT_TRUE(torch::equal(c_kv_128.to(torch::kCPU)[128],
                           k_cache_128_cpu[0][0].slice(0, 0, kKvLora)));
  EXPECT_TRUE(torch::equal(k_pe_128.to(torch::kCPU)[128],
                           k_cache_128_cpu[0][0].slice(0, kKvLora, kLatent)));
}

TEST(JoyaiMlaBangcTest, QkvNormRopeCacheSingleRowAndRouter) {
  if (torch_mlu::device_count() <= 0) {
    GTEST_SKIP() << "No MLU device available";
  }
  const torch::Device device = get_mlu_device();
  if (!supports_joyai_mla(device)) {
    GTEST_SKIP() << "MLU device does not support JoyAI MLA";
  }

  torch::manual_seed(2028);
  const auto bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  const auto i32_opts =
      torch::TensorOptions().dtype(torch::kInt32).device(device);

  const torch::Tensor qkv_a =
      torch::randn({1, kQkvADim}, bf16_opts).contiguous();
  const torch::Tensor q_a_w =
      (torch::randn({kQLora}, bf16_opts) * 0.25f + 1.0f).contiguous();
  const torch::Tensor kv_a_w =
      (torch::randn({kKvLora}, bf16_opts) * 0.25f + 1.0f).contiguous();
  const torch::Tensor angles =
      torch::arange(8, torch::kFloat32).unsqueeze(1) * 0.05f;
  const torch::Tensor cos_cache = angles.cos()
                                      .expand({8, kQkRope})
                                      .to(torch::kBFloat16)
                                      .to(device)
                                      .contiguous();
  const torch::Tensor sin_cache = angles.sin()
                                      .expand({8, kQkRope})
                                      .to(torch::kBFloat16)
                                      .to(device)
                                      .contiguous();
  const torch::Tensor positions = torch::tensor({3}, i32_opts);
  const torch::Tensor slot_mapping = torch::tensor({2}, i32_opts);
  torch::Tensor q_norm_out = torch::empty({1, kQLora}, bf16_opts);
  torch::Tensor k_cache = torch::zeros({8, kLatent}, bf16_opts);
  torch::Tensor c_kv_out = torch::empty({1, kKvLora}, bf16_opts);
  torch::Tensor k_pe_out = torch::empty({1, kQkRope}, bf16_opts);

  joyai_mla_qkv_norm_rope_cache(qkv_a,
                                q_a_w,
                                kv_a_w,
                                cos_cache,
                                sin_cache,
                                positions,
                                slot_mapping,
                                q_norm_out,
                                k_cache,
                                c_kv_out,
                                k_pe_out,
                                /*write_k_cache=*/true,
                                /*eps=*/1e-6f);

  const torch::Tensor router_w =
      (torch::randn({kJoyaiMoeNumExperts, kHidden}, torch::kFloat32) * 0.02f)
          .to(torch::kBFloat16)
          .to(device)
          .contiguous();
  // Use well-separated expert biases so BF16 logit rounding cannot flip top-k
  // ordering while still exercising non-trivial routing weights.
  const torch::Tensor router_bias =
      (torch::linspace(-1.5f, 1.5f, kJoyaiMoeNumExperts, torch::kFloat32)
           .index_select(0, torch::randperm(kJoyaiMoeNumExperts)))
          .to(device)
          .contiguous();
  torch_mlu::getCurrentMLUStream(device.index()).synchronize();
  EXPECT_TRUE(
      torch::equal(k_cache[2].to(torch::kCPU),
                   torch::cat({c_kv_out, k_pe_out}, -1).to(torch::kCPU)[0]));

  for (const int64_t rows : {int64_t{1}, int64_t{17}}) {
    const torch::Tensor hidden =
        (torch::randn({rows, kHidden}, torch::kFloat32) * 0.25f)
            .to(torch::kBFloat16)
            .to(device)
            .contiguous();
    auto [weights, ids] = joyai_mla_bf16_moe_router(
        hidden, router_w, router_bias, /*route_scale=*/2.5);
    torch_mlu::getCurrentMLUStream(device.index()).synchronize();

    EXPECT_EQ(weights.sizes(), torch::IntArrayRef({rows, kJoyaiMoeTopk}));
    EXPECT_EQ(ids.sizes(), torch::IntArrayRef({rows, kJoyaiMoeTopk}));
    const torch::Tensor logits_ref =
        torch::matmul(hidden.to(torch::kCPU).to(torch::kFloat32),
                      router_w.to(torch::kCPU).to(torch::kFloat32).t())
            .to(torch::kBFloat16)
            .to(torch::kFloat32);
    const torch::Tensor probs_ref = torch::sigmoid(logits_ref);
    const torch::Tensor scores_ref = probs_ref + router_bias.to(torch::kCPU);
    const torch::Tensor topk_ids_ref = std::get<1>(
        scores_ref.topk(kJoyaiMoeTopk, /*dim=*/-1, /*largest=*/true));
    const torch::Tensor topk_probs_ref =
        probs_ref.gather(/*dim=*/-1, topk_ids_ref);
    const torch::Tensor topk_weights_ref =
        (topk_probs_ref / topk_probs_ref.sum(/*dim=*/-1, /*keepdim=*/true)) *
        2.5f;
    EXPECT_TRUE(
        torch::equal(ids.to(torch::kCPU), topk_ids_ref.to(torch::kInt32)))
        << "router ids mismatch for rows=" << rows;
    EXPECT_TRUE(torch::allclose(weights.to(torch::kCPU),
                                topk_weights_ref,
                                /*rtol=*/2e-2,
                                /*atol=*/2e-2))
        << "router mismatch for rows=" << rows;
  }
}

}  // namespace
}  // namespace xllm::kernel::mlu::bangc
