/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <gtest/gtest.h>
#if defined(XLLM_TORCH_MUSA)
#include <Python.h>
#endif
#include <c10/musa/MUSAFunctions.h>
#include <torch/torch.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#if defined(XLLM_TORCH_MUSA)
namespace at {
struct MUSAHooksInterface;
namespace detail {
const MUSAHooksInterface& getMUSAHooks();
}  // namespace detail
}  // namespace at
#endif

namespace xllm::kernel {

#if defined(XLLM_TORCH_MUSA)
namespace musa {
#else
namespace cuda {
#endif

#if defined(XLLM_TORCH_MUSA)
bool replace_token(torch::Tensor& dst,
                   const torch::Tensor& src,
                   void* explicit_stream = nullptr);
torch::Tensor deepseek_v4_sp_pad_local(const torch::Tensor& input,
                                       int64_t padded_rows);
std::tuple<torch::Tensor, torch::Tensor>
deepseek_v4_fp8_moe_swiglu_quantize(
    const torch::Tensor& gate_up,
    const torch::Tensor& ragged_tokens_info,
    double swiglu_limit);
bool deepseek_v4_compress_c4_weighted_sum(const torch::Tensor& pooled_kv,
                                          const torch::Tensor& weights,
                                          torch::Tensor& output);
#endif

void deepseek_v4_scatter_cache(torch::Tensor cache,
                               torch::Tensor slot_ids,
                               torch::Tensor values);

void deepseek_v4_pack_fp8_cache(torch::Tensor cache,
                                torch::Tensor slot_ids,
                                torch::Tensor values);

void deepseek_v4_indexer_cache_quant_scatter(torch::Tensor cache,
                                             torch::Tensor scale_cache,
                                             torch::Tensor slot_ids,
                                             torch::Tensor values);

torch::Tensor deepseek_v4_indexer_cache_gather(
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_indexer_topk(
    const torch::Tensor& query,
    const torch::Tensor& weights,
    const torch::Tensor& cache,
    const torch::Tensor& scale_cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t topk,
    int64_t query_absolute_start,
    int64_t compress_ratio,
    const std::optional<torch::Tensor>& output = std::nullopt,
    const torch::Tensor& mate_compressed_block_table = torch::Tensor(),
    const torch::Tensor& mate_swa_block_table = torch::Tensor(),
    int64_t mate_kv_len = 0,
    int64_t mate_window_size = 0,
    int64_t mate_block_size = 0,
    const std::optional<torch::Tensor>& mate_physical_indices =
        std::nullopt,
    const std::optional<torch::Tensor>& mate_extra_physical_indices =
        std::nullopt);

torch::Tensor deepseek_v4_logical_to_physical_topk(
    const torch::Tensor& logical_indices,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t block_size,
    const std::optional<torch::Tensor>& output = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor> deepseek_v4_prepare_mate_dsa_indices(
    const torch::Tensor& logical_indices,
    const torch::Tensor& compressed_block_table,
    const torch::Tensor& swa_block_table,
    int64_t sequence_index,
    int64_t kv_len,
    int64_t window_size,
    int64_t block_size,
    const std::optional<torch::Tensor>& physical_indices = std::nullopt,
    const std::optional<torch::Tensor>& extra_physical_indices = std::nullopt);

torch::Tensor deepseek_v4_compress_pool(
    const torch::Tensor& kv,
    const torch::Tensor& score,
    const torch::Tensor& ape,
    int64_t compress_ratio,
    int64_t head_dim,
    int64_t compressor_coeff,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_compress_decode(
    torch::Tensor kv_state,
    torch::Tensor score_state,
    const torch::Tensor& kv_step,
    const torch::Tensor& score_step,
    const torch::Tensor& ape,
    int64_t compress_ratio,
    int64_t head_dim,
    int64_t compressor_coeff,
    int64_t absolute_position,
    bool compute_boundary_output = true,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_mate_sparse_attention_decode(
    const torch::Tensor& q,
    const torch::Tensor& packed_cache,
    const torch::Tensor& physical_indices,
    int64_t topk_length,
    const torch::Tensor& extra_packed_cache,
    const torch::Tensor& extra_physical_indices,
    int64_t extra_topk_length,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_mate_sparse_attention_decode_batched(
    const torch::Tensor& q,
    const torch::Tensor& packed_cache,
    const torch::Tensor& physical_indices,
    const torch::Tensor& topk_lengths,
    const torch::Tensor& extra_packed_cache,
    const torch::Tensor& extra_physical_indices,
    const torch::Tensor& extra_topk_lengths,
    const torch::Tensor& attn_sink,
    double softmax_scale,
    const std::optional<torch::Tensor>& output = std::nullopt);

void deepseek_v4_c128_prefill_metadata(torch::Tensor indices,
                                       torch::Tensor topk_length,
                                       int64_t token_pack,
                                       int64_t compressed_len,
                                       int64_t compiled_compressed_kv_len);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_decode(const torch::Tensor& x,
                          const torch::Tensor& hc_fn,
                          const torch::Tensor& hc_scale,
                          const torch::Tensor& hc_base,
                          int64_t hc_mult,
                          int64_t hc_sinkhorn_iters,
                          double norm_eps,
                          double hc_eps,
                          const std::optional<torch::Tensor>& norm_weight =
                              std::nullopt,
                          const std::optional<torch::Tensor>& prefill_hc_fn =
                              std::nullopt,
                          const std::optional<torch::Tensor>& output =
                              std::nullopt,
                          const std::optional<torch::Tensor>& post =
                              std::nullopt,
                          const std::optional<torch::Tensor>& comb =
                              std::nullopt);

torch::Tensor deepseek_v4_gather_cache(
    const torch::Tensor& cache,
    const torch::Tensor& block_table,
    int64_t sequence_index,
    int64_t kv_len,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_gate_gemv(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_wo_a_m1(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& head_scales = torch::Tensor(),
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor fp8_blockwise_linear(const torch::Tensor& input,
                                   const torch::Tensor& weight,
                                   const torch::Tensor& weight_scale,
                                   torch::ScalarType output_dtype);

torch::Tensor fp4_dequantize(
    const torch::Tensor& packed,
    const torch::Tensor& scale,
    bool signed_int4,
    torch::ScalarType output_dtype,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor moe_fp4_grouped_gemm(
    const torch::Tensor& input,
    const torch::Tensor& topk_weights,
    const torch::Tensor& global_expert_ids,
    const torch::Tensor& local_expert_ids,
    const torch::Tensor& w13_packed,
    const torch::Tensor& w13_scale,
    const torch::Tensor& w13_scale_fp8,
    const torch::Tensor& w2_packed,
    const torch::Tensor& w2_scale,
    const torch::Tensor& w2_scale_fp8,
    double swiglu_limit,
    int64_t num_total_experts,
    int64_t local_expert_offset,
    int64_t local_num_experts,
    int64_t flashinfer_tile_tokens_dim,
    int64_t flashinfer_routing_method_type,
    int64_t flashinfer_tune_max_num_tokens,
    bool flashinfer_weights_preformatted,
    const std::optional<torch::Tensor>& activation_workspace = std::nullopt,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor moe_combine_result(const torch::Tensor& gemm2,
                                 const torch::Tensor& reduce_weight,
                                 int64_t N,
                                 int32_t topk);

torch::Tensor deepseek_v4_shared_expert_gate(
    const torch::Tensor& hidden_states,
    const torch::Tensor& gate_weight,
    const torch::Tensor& shared_output,
    torch::Tensor routed_output);

torch::Tensor deepseek_v4_hc_post(
    const torch::Tensor& x,
    const torch::Tensor& residual,
    const torch::Tensor& post,
    const torch::Tensor& comb,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_hc_rsqrt(const torch::Tensor& x, double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_metadata(const torch::Tensor& mixes,
                            const torch::Tensor& hc_scale,
                            const torch::Tensor& hc_base,
                            int64_t hc_mult,
                            int64_t sinkhorn_iters,
                            double eps);

#if defined(XLLM_TORCH_MUSA)
}  // namespace musa
namespace backend = musa;
#else
}  // namespace cuda
namespace backend = cuda;
#endif

namespace test {
namespace {

#if defined(XLLM_TORCH_MUSA)
bool initialize_musa_python_backend() {
  if (!Py_IsInitialized()) {
    Py_Initialize();
  }
  const PyGILState_STATE gil = PyGILState_Ensure();
  const int rc = PyRun_SimpleString(
      "import torch\n"
      "import torch_musa\n"
      "torch.manual_seed(20260717)\n");
  PyGILState_Release(gil);
  return rc == 0;
}
#endif

class DeepseekV4CacheOpsTest : public ::testing::Test {
 protected:
  void SetUp() override {
#if defined(XLLM_TORCH_MUSA)
    static const bool musa_python_initialized =
        initialize_musa_python_backend();
    ASSERT_TRUE(musa_python_initialized)
        << "failed to initialize torch_musa for standalone gtest";
    if (!c10::is_privateuse1_backend_registered()) {
      c10::register_privateuse1_backend("musa");
    }
    // The standalone binary does not pass through xllm.cpp's backend
    // constructor.  Force the torch_musa hook object to be materialized before
    // querying device_count, matching the working paged-attention gtest.
    (void)at::detail::getMUSAHooks();
#endif
    if (c10::musa::device_count() <= 0) {
      GTEST_SKIP() << "MUSA not available, skipping test.";
    }
#if defined(XLLM_TORCH_MUSA)
    device_ = torch::Device(c10::DeviceType::PrivateUse1, 0);
#else
    device_ = torch::Device(torch::kCUDA, 0);
#endif
  }

  torch::Device device_ = torch::Device(torch::kCPU);
};

TEST_F(DeepseekV4CacheOpsTest, ScatterCacheRoundTripsThroughGatherCache) {
  const int64_t num_blocks = 4;
  const int64_t block_size = 4;
  const int64_t head_dim = 8;
  const int64_t num_tokens = 5;

  auto fp32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto i64_opts = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto cache =
      torch::zeros({num_blocks, block_size, 1, head_dim}, fp32_opts)
          .contiguous();
  auto values =
      (torch::arange(num_tokens * head_dim, fp32_opts).reshape(
           {num_tokens, 1, head_dim}) *
       0.125)
          .contiguous();
  auto slots = torch::tensor({0, 5, -1, 11, 13}, i32_opts);

  backend::deepseek_v4_scatter_cache(cache, slots, values);
  c10::musa::device_synchronize();

  auto flat_expected =
      torch::zeros({num_blocks * block_size, head_dim}, fp32_opts);
  auto valid_slots = torch::tensor({0, 5, 11, 13}, i64_opts);
  auto valid_rows = torch::tensor({0, 1, 3, 4}, i64_opts);
  flat_expected.index_copy_(
      /*dim=*/0,
      valid_slots,
      values.reshape({num_tokens, head_dim}).index_select(0, valid_rows));

  EXPECT_TRUE(
      torch::allclose(cache.view({-1, head_dim}).cpu(), flat_expected.cpu()))
      << "scatter-cache destination differs from expected flat cache.";

  auto block_table = torch::tensor({{0, 1, 2, 3}}, i32_opts);
  auto gathered = backend::deepseek_v4_gather_cache(
      cache, block_table, /*sequence_index=*/0, num_blocks * block_size);
  c10::musa::device_synchronize();

  EXPECT_TRUE(torch::allclose(gathered.cpu(), flat_expected.cpu()))
      << "gather-cache readback differs after scatter-cache write.";
}

#if defined(XLLM_TORCH_MUSA)
TEST_F(DeepseekV4CacheOpsTest, WarpSwigluQuantMatchesEstablishedKernel) {
  constexpr int64_t kRows = 36096;
  constexpr int64_t kHidden = 4096;
  auto bf16_options =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto i32_options =
      torch::TensorOptions().device(device_).dtype(torch::kInt32);
  torch::manual_seed(20260803);
  auto gate_up =
      (torch::randn({kRows, 2 * kHidden}, bf16_options) * 0.5).contiguous();
  std::vector<int32_t> ragged_host(kRows, -1);
  std::vector<int64_t> active_host;
  active_host.reserve(kRows / 2);
  for (int64_t row = 0; row < kRows; ++row) {
    // Model expert padding with active rows interleaved among inactive rows;
    // the aggregate active density is close to 15000 / 36096.
    if ((row % 7) < 3) {
      ragged_host[row] = static_cast<int32_t>(row % 256);
      active_host.push_back(row);
    }
  }
  auto ragged =
      torch::from_blob(ragged_host.data(), {kRows}, torch::kInt32)
          .to(device_)
          .contiguous();
  auto active_rows =
      torch::from_blob(active_host.data(),
                       {static_cast<int64_t>(active_host.size())},
                       torch::kInt64)
          .clone()
          .contiguous();

  unsetenv("XLLM_DSV4_MUSA_FP8_MOE_WARP_SWIGLU_QUANT");
  auto established =
      backend::deepseek_v4_fp8_moe_swiglu_quantize(gate_up, ragged, 7.0);
  auto established_output = std::get<0>(established).clone();
  auto established_scale = std::get<1>(established).clone();

  setenv("XLLM_DSV4_MUSA_FP8_MOE_WARP_SWIGLU_QUANT", "1", 1);
  auto warp =
      backend::deepseek_v4_fp8_moe_swiglu_quantize(gate_up, ragged, 7.0);
  c10::musa::device_synchronize();
  unsetenv("XLLM_DSV4_MUSA_FP8_MOE_WARP_SWIGLU_QUANT");

  // TorchMUSA does not implement index_select for this FP8 tensor shape. Move
  // the result to CPU before selecting valid padded rows; the compared kernel
  // outputs and scales remain unchanged.
  auto established_float = established_output.cpu()
                               .to(torch::kFloat32)
                               .index_select(/*dim=*/0, active_rows);
  auto warp_float = std::get<0>(warp)
                        .cpu()
                        .to(torch::kFloat32)
                        .index_select(/*dim=*/0, active_rows);
  auto established_active_scale =
      established_scale.cpu().index_select(/*dim=*/0, active_rows);
  auto warp_active_scale =
      std::get<1>(warp).cpu().index_select(/*dim=*/0, active_rows);
  const float output_max_abs =
      (established_float - warp_float).abs().max().cpu().item<float>();
  const float scale_max_abs =
      (established_active_scale - warp_active_scale)
          .abs()
          .max()
          .cpu()
          .item<float>();
  EXPECT_TRUE(torch::equal(established_active_scale, warp_active_scale))
      << "warp SwiGLU scales differ, max_abs=" << scale_max_abs;
  EXPECT_TRUE(torch::equal(established_float, warp_float))
      << "warp SwiGLU FP8 values differ, max_abs=" << output_max_abs;
}
#endif

TEST_F(DeepseekV4CacheOpsTest, C128PrefillMetadataMatchesHostReference) {
  constexpr int64_t kTopk = 512;
  constexpr int64_t kCompressRatio = 128;
  auto i32_options =
      torch::TensorOptions().device(device_).dtype(torch::kInt32);
  setenv("XLLM_DSV4_MUSA_C128_DEVICE_METADATA", "1", 1);

  struct TestCase {
    int64_t seq_len;
    int64_t heads;
    int64_t compiled_compressed_len;
  };
  for (const auto& test_case :
       std::array<TestCase, 4>{{{127, 8, 512},
                                {128, 16, 512},
                                {513, 8, 512},
                                {3815, 16, 512}}}) {
    const int64_t token_pack = 64 / test_case.heads;
    const int64_t padded_seq_len =
        ((test_case.seq_len + token_pack - 1) / token_pack) * token_pack;
    const int64_t packed_seq = padded_seq_len / token_pack;
    const int64_t compressed_len = test_case.seq_len / kCompressRatio;
    auto indices = torch::empty({packed_seq, 1, kTopk}, i32_options);
    auto topk_length = torch::empty({packed_seq}, i32_options);

    backend::deepseek_v4_c128_prefill_metadata(indices,
                                                topk_length,
                                                token_pack,
                                                compressed_len,
                                                test_case.compiled_compressed_len);
    c10::musa::device_synchronize();

    auto expected_indices = torch::full(
        {packed_seq, 1, kTopk},
        -1,
        torch::TensorOptions().dtype(torch::kInt32));
    auto expected_lengths =
        torch::empty({packed_seq}, torch::TensorOptions().dtype(torch::kInt32));
    auto* expected_indices_ptr = expected_indices.data_ptr<int32_t>();
    auto* expected_lengths_ptr = expected_lengths.data_ptr<int32_t>();
    for (int64_t pack = 0; pack < packed_seq; ++pack) {
      const int64_t start = pack * token_pack;
      const int64_t end = start + token_pack - 1;
      const int64_t num_compressed =
          std::min((end + 1) / kCompressRatio, compressed_len);
      const int64_t swa_start = std::max(start - 127, int64_t{0});
      const int64_t num_swa = end - swa_start + 1;
      const int64_t total = num_compressed + num_swa;
      expected_lengths_ptr[pack] = static_cast<int32_t>(total);
      int32_t* row = expected_indices_ptr + pack * kTopk;
      for (int64_t index = 0; index < num_compressed; ++index) {
        row[index] = static_cast<int32_t>(index);
      }
      for (int64_t index = 0; index < num_swa; ++index) {
        row[num_compressed + index] = static_cast<int32_t>(
            test_case.compiled_compressed_len + swa_start + index);
      }
    }

    EXPECT_TRUE(torch::equal(indices.cpu(), expected_indices))
        << "indices mismatch for seq_len=" << test_case.seq_len
        << " heads=" << test_case.heads;
    EXPECT_TRUE(torch::equal(topk_length.cpu(), expected_lengths))
        << "topk_length mismatch for seq_len=" << test_case.seq_len
        << " heads=" << test_case.heads;
  }
  unsetenv("XLLM_DSV4_MUSA_C128_DEVICE_METADATA");
}

TEST_F(DeepseekV4CacheOpsTest, HcPreDecodeMatchesTorchReference) {
  constexpr int64_t kTokens = 7;
  constexpr int64_t kHcMult = 4;
  constexpr int64_t kHidden = 4096;
  constexpr int64_t kSinkhornIters = 20;
  constexpr double kNormEps = 1e-6;
  constexpr double kHcEps = 1e-6;
  auto bf16_options =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto f32_options =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260717);
  auto x = (torch::randn({kTokens, kHcMult, kHidden}, bf16_options) * 0.1)
               .contiguous();
  const int64_t mix_hc = (2 + kHcMult) * kHcMult;
  auto hc_fn = (torch::randn({mix_hc, kHcMult * kHidden}, f32_options) * 0.01)
                   .contiguous();
  auto hc_scale = torch::tensor({0.8, 1.1, 0.7}, f32_options);
  auto hc_base = (torch::randn({mix_hc}, f32_options) * 0.01).contiguous();

  auto actual = backend::deepseek_v4_hc_pre_decode(x,
                                                    hc_fn,
                                                    hc_scale,
                                                    hc_base,
                                                    kHcMult,
                                                    kSinkhornIters,
                                                    kNormEps,
                                                    kHcEps);
  c10::musa::device_synchronize();

  auto x_flat = x.reshape({-1, kHcMult * kHidden}).to(torch::kFloat32);
  auto rsqrt = torch::rsqrt(
      x_flat.pow(2).mean(/*dim=*/-1, /*keepdim=*/true) + kNormEps);
  auto mixes = torch::matmul(x_flat, hc_fn.transpose(0, 1)) * rsqrt;
  auto pre = torch::sigmoid(mixes.slice(1, 0, kHcMult) * hc_scale[0] +
                            hc_base.slice(0, 0, kHcMult)) +
             kHcEps;
  auto post =
      2 * torch::sigmoid(mixes.slice(1, kHcMult, 2 * kHcMult) * hc_scale[1] +
                         hc_base.slice(0, kHcMult, 2 * kHcMult));
  auto comb_logits = mixes.slice(1, 2 * kHcMult)
                         .reshape({-1, kHcMult, kHcMult});
  auto comb = torch::softmax(
                  comb_logits * hc_scale[2] + hc_base.slice(0, 2 * kHcMult)
                                             .reshape({1, kHcMult, kHcMult}),
                  -1) +
              kHcEps;
  comb = comb / (comb.sum(-2, true) + kHcEps);
  for (int64_t iter = 1; iter < kSinkhornIters; ++iter) {
    comb = comb / (comb.sum(-1, true) + kHcEps);
    comb = comb / (comb.sum(-2, true) + kHcEps);
  }
  auto expected_output = torch::zeros({kTokens, kHidden}, f32_options);
  for (int64_t row = 0; row < kHcMult; ++row) {
    expected_output += x.select(1, row).to(torch::kFloat32) *
                       pre.select(1, row).unsqueeze(-1);
  }
  auto actual_output = std::get<0>(actual).to(torch::kFloat32);
  auto actual_post = std::get<1>(actual).to(torch::kFloat32);
  auto actual_comb = std::get<2>(actual).to(torch::kFloat32);
  EXPECT_TRUE(torch::allclose(actual_output,
                              expected_output.to(torch::kBFloat16)
                                  .to(torch::kFloat32),
                              /*rtol=*/2.1 / 128,
                              /*atol=*/2e-3));
  const float post_max_abs =
      (actual_post - post).abs().max().cpu().item<float>();
  const float comb_max_abs =
      (actual_comb - comb).abs().max().cpu().item<float>();
  EXPECT_TRUE(torch::allclose(actual_post, post, 5e-4, 5e-4))
      << "post_max_abs=" << post_max_abs;
  EXPECT_TRUE(torch::allclose(actual_comb, comb, 5e-4, 5e-4))
      << "comb_max_abs=" << comb_max_abs;

  auto norm_weight =
      (torch::randn({kHidden}, bf16_options) * 0.1).contiguous();
  auto actual_norm = backend::deepseek_v4_hc_pre_decode(x,
                                                         hc_fn,
                                                         hc_scale,
                                                         hc_base,
                                                         kHcMult,
                                                         kSinkhornIters,
                                                         kNormEps,
                                                         kHcEps,
                                                         norm_weight);
  c10::musa::device_synchronize();
  auto raw_bf16 = expected_output.to(torch::kBFloat16);
  auto raw_f32 = raw_bf16.to(torch::kFloat32);
  auto norm_inv = torch::rsqrt(
      raw_f32.pow(2).mean(/*dim=*/-1, /*keepdim=*/true) + kNormEps);
  auto expected_norm =
      (raw_f32.mul(norm_inv).to(torch::kBFloat16) * norm_weight)
          .to(torch::kFloat32);
  auto actual_norm_output = std::get<0>(actual_norm).to(torch::kFloat32);
  EXPECT_TRUE(torch::allclose(actual_norm_output,
                              expected_norm,
                              /*rtol=*/2.1 / 128,
                              /*atol=*/2e-3))
      << "fused HC+RMSNorm output differs from the Torch reference.";
}

TEST_F(DeepseekV4CacheOpsTest, HcPreMateDecodeMatchesXllmReference) {
  constexpr int64_t kTokens = 1;
  constexpr int64_t kHcMult = 4;
  constexpr int64_t kHidden = 4096;
  constexpr int64_t kSinkhornIters = 20;
  constexpr double kNormEps = 1e-6;
  constexpr double kHcEps = 1e-6;
  auto bf16_options =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto f32_options =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260721);
  auto x = (torch::randn({kTokens, kHcMult, kHidden}, f32_options) * 0.1)
               .to(torch::kBFloat16)
               .contiguous();
  const int64_t mix_hc = (2 + kHcMult) * kHcMult;
  auto hc_fn = (torch::randn({mix_hc, kHcMult * kHidden}, f32_options) * 0.01)
                   .contiguous();
  auto hc_scale = torch::tensor({0.8, 1.1, 0.7}, f32_options);
  auto hc_base = (torch::randn({mix_hc}, f32_options) * 0.01).contiguous();
  auto norm_weight =
      (torch::randn({kHidden}, f32_options) * 0.1)
          .to(torch::kBFloat16)
          .contiguous();

  unsetenv("XLLM_DSV4_MUSA_MATE_HC_PRE");
  auto reference = backend::deepseek_v4_hc_pre_decode(x,
                                                       hc_fn,
                                                       hc_scale,
                                                       hc_base,
                                                       kHcMult,
                                                       kSinkhornIters,
                                                       kNormEps,
                                                       kHcEps,
                                                       norm_weight);
  c10::musa::device_synchronize();

  setenv("XLLM_DSV4_MUSA_MATE_HC_PRE", "1", 1);
  auto actual = backend::deepseek_v4_hc_pre_decode(x,
                                                    hc_fn,
                                                    hc_scale,
                                                    hc_base,
                                                    kHcMult,
                                                    kSinkhornIters,
                                                    kNormEps,
                                                    kHcEps,
                                                    norm_weight);
  c10::musa::device_synchronize();
  unsetenv("XLLM_DSV4_MUSA_MATE_HC_PRE");

  EXPECT_TRUE(torch::allclose(std::get<0>(actual).to(torch::kFloat32),
                              std::get<0>(reference).to(torch::kFloat32),
                              /*rtol=*/2.1 / 128,
                              /*atol=*/2e-3));
  EXPECT_TRUE(torch::allclose(std::get<1>(actual),
                              std::get<1>(reference),
                              /*rtol=*/5e-3,
                              /*atol=*/5e-3));
  EXPECT_TRUE(torch::allclose(std::get<2>(actual),
                              std::get<2>(reference),
                              /*rtol=*/5e-3,
                              /*atol=*/5e-3));
}

TEST_F(DeepseekV4CacheOpsTest, HcPostMatchesTorchReference) {
  constexpr int64_t kTokens = 7;
  constexpr int64_t kMult = 4;
  constexpr int64_t kHidden = 4096;
  auto fp32_options =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260720);
  auto x = (torch::randn({kTokens, kHidden}, fp32_options) * 0.1)
               .to(torch::kBFloat16)
               .contiguous();
  auto residual = (torch::randn({kTokens, kMult, kHidden}, fp32_options) * 0.1)
                      .to(torch::kBFloat16)
                      .contiguous();
  auto post =
      torch::sigmoid(torch::randn({kTokens, kMult}, fp32_options)).contiguous();
  auto comb =
      torch::softmax(torch::randn({kTokens, kMult, kMult}, fp32_options), -1)
          .contiguous();

  setenv("XLLM_DSV4_MUSA_HC_POST_2D", "1", 1);
  auto output = backend::deepseek_v4_hc_post(x, residual, post, comb);
  c10::musa::device_synchronize();
  unsetenv("XLLM_DSV4_MUSA_HC_POST_2D");
  auto reference = (torch::matmul(comb, residual.to(torch::kFloat32)) +
                    post.unsqueeze(-1) * x.to(torch::kFloat32).unsqueeze(1))
                       .to(torch::kBFloat16);
  const float max_abs =
      (output.to(torch::kFloat32).cpu() - reference.to(torch::kFloat32).cpu())
          .abs()
          .max()
          .item<float>();
  EXPECT_TRUE(torch::allclose(output.to(torch::kFloat32).cpu(),
                              reference.to(torch::kFloat32).cpu(),
                              /*rtol=*/2.1 / 128,
                              /*atol=*/2e-3))
      << "fused HC post differs from the BF16 reference; max_abs=" << max_abs;
}

TEST_F(DeepseekV4CacheOpsTest, HcRsqrtMatchesTorchReference) {
  constexpr int64_t kTokens = 137;
  constexpr int64_t kWidth = 16384;
  constexpr double kEps = 1e-6;
  auto fp32_options =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260720);
  auto input = (torch::randn({kTokens, kWidth}, fp32_options) * 0.1)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto actual = backend::deepseek_v4_hc_rsqrt(input, kEps);
  auto expected = torch::rsqrt(
      input.to(torch::kFloat32).pow(2).mean(-1, true) + kEps);
  c10::musa::device_synchronize();
  const float max_abs =
      (actual.cpu() - expected.cpu()).abs().max().item<float>();
  EXPECT_TRUE(torch::allclose(actual.cpu(), expected.cpu(), 2e-5, 2e-5))
      << "fused HC rsqrt differs from Torch; max_abs=" << max_abs;
}

TEST_F(DeepseekV4CacheOpsTest, HcPreMetadataMatchesTorchReference) {
  constexpr int64_t kTokens = 137;
  constexpr int64_t kMult = 4;
  constexpr int64_t kIters = 20;
  constexpr double kEps = 1e-6;
  constexpr int64_t kMix = (2 + kMult) * kMult;
  auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260720);
  auto mixes = (torch::randn({kTokens, kMix}, options) * 0.1).contiguous();
  auto scale = torch::tensor({0.8, 1.1, 0.7}, options).contiguous();
  auto base = (torch::randn({kMix}, options) * 0.01).contiguous();

  auto [pre, post, comb] = backend::deepseek_v4_hc_pre_metadata(
      mixes, scale, base, kMult, kIters, kEps);
  auto expected_pre = torch::sigmoid(
                          mixes.slice(1, 0, kMult) * scale[0] +
                          base.slice(0, 0, kMult)) +
                      kEps;
  auto expected_post =
      2 * torch::sigmoid(mixes.slice(1, kMult, 2 * kMult) * scale[1] +
                         base.slice(0, kMult, 2 * kMult));
  auto expected_comb =
      torch::softmax(mixes.slice(1, 2 * kMult).reshape({-1, kMult, kMult}) *
                             scale[2] +
                         base.slice(0, 2 * kMult).reshape({1, kMult, kMult}),
                     -1) +
      kEps;
  expected_comb =
      expected_comb / (expected_comb.sum(-2, true) + kEps);
  for (int64_t iter = 1; iter < kIters; ++iter) {
    expected_comb =
        expected_comb / (expected_comb.sum(-1, true) + kEps);
    expected_comb =
        expected_comb / (expected_comb.sum(-2, true) + kEps);
  }
  c10::musa::device_synchronize();
  EXPECT_TRUE(torch::allclose(pre.cpu(), expected_pre.cpu(), 5e-5, 5e-5));
  EXPECT_TRUE(torch::allclose(post.cpu(), expected_post.cpu(), 5e-5, 5e-5));
  EXPECT_TRUE(torch::allclose(comb.cpu(), expected_comb.cpu(), 5e-5, 5e-5));
}

TEST_F(DeepseekV4CacheOpsTest, ScatterCacheSupportsInt64SlotsAndBFloat16Rows) {
  const int64_t num_blocks = 3;
  const int64_t block_size = 3;
  const int64_t head_dim = 9;
  const int64_t num_tokens = 4;

  auto bf16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto i64_opts = torch::TensorOptions().device(device_).dtype(torch::kInt64);

  auto cache =
      torch::zeros({num_blocks, block_size, head_dim}, bf16_opts).contiguous();
  auto values =
      (torch::arange(num_tokens * head_dim,
                     torch::TensorOptions().device(device_).dtype(torch::kFloat32))
           .reshape({num_tokens, head_dim}) *
       0.03125)
          .to(torch::kBFloat16)
          .contiguous();
  auto slots = torch::tensor({8, 2, -1, 6}, i64_opts);

  backend::deepseek_v4_scatter_cache(cache, slots, values);
  c10::musa::device_synchronize();

  auto flat_expected =
      torch::zeros({num_blocks * block_size, head_dim}, bf16_opts);
  auto valid_slots = torch::tensor({8, 2, 6}, i64_opts);
  auto valid_rows = torch::tensor({0, 1, 3}, i64_opts);
  flat_expected.index_copy_(
      /*dim=*/0, valid_slots, values.index_select(0, valid_rows));

  EXPECT_TRUE(torch::allclose(
      cache.view({-1, head_dim}).to(torch::kFloat32).cpu(),
      flat_expected.to(torch::kFloat32).cpu()))
      << "bf16 scatter-cache destination differs from expected flat cache.";
}

TEST_F(DeepseekV4CacheOpsTest,
       IndexerInt8CacheRoundTripsAcrossFragmentedPages) {
  constexpr int64_t kNumBlocks = 4;
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kIndexDim = 128;
  constexpr int64_t kRows = 10;
  auto i8_opts = torch::TensorOptions().device(device_).dtype(torch::kInt8);
  auto f16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat16);
  auto bf16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  auto cache =
      torch::zeros({kNumBlocks, kBlockSize, 1, kIndexDim}, i8_opts);
  auto scale_cache = torch::zeros({kNumBlocks, kBlockSize, 1}, f16_opts);
  auto values =
      (torch::sin(torch::arange(kRows * kIndexDim,
                                torch::TensorOptions()
                                    .device(device_)
                                    .dtype(torch::kFloat32)) *
                  0.0137) *
           3.25 +
       0.125)
          .reshape({kRows, kIndexDim})
          .to(torch::kBFloat16)
          .contiguous();
  // Logical pages 0, 1, 2 live in physical pages 2, 0, 3.
  auto slots = torch::tensor(
      {8, 9, 10, 11, 0, 1, 2, 3, 12, 13}, i32_opts);
  auto block_table = torch::tensor({{2, 0, 3}}, i32_opts);

  backend::deepseek_v4_indexer_cache_quant_scatter(
      cache, scale_cache, slots, values);
  auto gathered = backend::deepseek_v4_indexer_cache_gather(cache,
                                                            scale_cache,
                                                            block_table,
                                                            0,
                                                            kRows,
                                                            torch::kBFloat16);
  c10::musa::device_synchronize();

  auto error = (gathered.to(torch::kFloat32) - values.to(torch::kFloat32))
                   .abs()
                   .max()
                   .cpu()
                   .item<float>();
  auto max_scale = scale_cache.to(torch::kFloat32).max().cpu().item<float>();
  EXPECT_LE(error, max_scale * 0.55f + 0.02f)
      << "INT8 index cache roundtrip exceeded half-step quantization error.";
  EXPECT_GT(cache.to(torch::kFloat32).abs().sum().cpu().item<float>(), 0.0f);
}

TEST_F(DeepseekV4CacheOpsTest,
       IndexerPagedScoreTopkMatchesTorchAcrossFragmentedPages) {
  constexpr int64_t kNumBlocks = 7;
  constexpr int64_t kBlockSize = 8;
  constexpr int64_t kIndexDim = 128;
  constexpr int64_t kHeads = 8;
  constexpr int64_t kRows = 35;
  constexpr int64_t kValidRows = 29;
  constexpr int64_t kTopk = 40;
  constexpr int64_t kCompressRatio = 4;
  auto i8_opts = torch::TensorOptions().device(device_).dtype(torch::kInt8);
  auto f16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat16);
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  auto cache =
      torch::zeros({kNumBlocks, kBlockSize, 1, kIndexDim}, i8_opts);
  auto scale_cache = torch::zeros({kNumBlocks, kBlockSize, 1}, f16_opts);
  torch::manual_seed(20260714);
  auto values =
      (torch::randn({kRows, kIndexDim}, f32_opts) * 0.75)
          .to(torch::kBFloat16)
          .contiguous();
  auto query =
      (torch::randn({1, kHeads, kIndexDim}, f32_opts) * 0.25)
          .to(torch::kBFloat16)
          .contiguous();
  auto weights = torch::linspace(0.25, 1.75, kHeads, f32_opts)
                     .view({1, kHeads})
                     .contiguous();
  // Logical pages 0..4 map to fragmented physical pages 5, 1, 6, 0, 3.
  auto block_table =
      torch::tensor({{5, 1, 6, 0, 3}}, i32_opts).contiguous();
  std::vector<int32_t> host_slots;
  host_slots.reserve(kRows);
  const std::array<int32_t, 5> physical_pages = {5, 1, 6, 0, 3};
  for (int64_t row = 0; row < kRows; ++row) {
    host_slots.push_back(physical_pages[static_cast<size_t>(row / kBlockSize)] *
                             kBlockSize +
                         static_cast<int32_t>(row % kBlockSize));
  }
  auto slots = torch::tensor(host_slots, i32_opts);
  backend::deepseek_v4_indexer_cache_quant_scatter(
      cache, scale_cache, slots, values);
  auto gathered = backend::deepseek_v4_indexer_cache_gather(cache,
                                                            scale_cache,
                                                            block_table,
                                                            0,
                                                            kRows,
                                                            torch::kBFloat16);

  auto scores = torch::matmul(query.to(torch::kFloat32),
                              gathered.to(torch::kFloat32).transpose(0, 1));
  scores = torch::relu(scores);
  scores = (scores * weights.unsqueeze(-1)).sum(/*dim=*/1);
  auto expected = std::get<1>(
                      scores.slice(/*dim=*/1, 0, kValidRows)
                          .topk(kValidRows,
                                /*dim=*/-1,
                                /*largest=*/true,
                                /*sorted=*/true))
                      .to(torch::kInt32);
  expected = torch::cat(
      {expected,
       torch::full({1, kTopk - kValidRows}, -1, expected.options())},
      /*dim=*/1);

  setenv("XLLM_DSV4_MUSA_INDEXER_SINGLE_KERNEL_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "0", 1);
  auto legacy = backend::deepseek_v4_indexer_topk(
      query,
      weights,
      cache,
      scale_cache,
      block_table,
      /*sequence_index=*/0,
      kRows,
      kTopk,
      /*query_absolute_start=*/kValidRows * kCompressRatio - 1,
      kCompressRatio);
  setenv("XLLM_DSV4_MUSA_INDEXER_SINGLE_KERNEL_TOPK", "1", 1);
  auto actual = backend::deepseek_v4_indexer_topk(
      query,
      weights,
      cache,
      scale_cache,
      block_table,
      /*sequence_index=*/0,
      kRows,
      kTopk,
      /*query_absolute_start=*/kValidRows * kCompressRatio - 1,
      kCompressRatio);
  setenv("XLLM_DSV4_MUSA_INDEXER_SINGLE_KERNEL_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "1", 1);
  auto radix = backend::deepseek_v4_indexer_topk(
      query,
      weights,
      cache,
      scale_cache,
      block_table,
      /*sequence_index=*/0,
      kRows,
      kTopk,
      /*query_absolute_start=*/kValidRows * kCompressRatio - 1,
      kCompressRatio);
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "1", 1);
  auto warp = backend::deepseek_v4_indexer_topk(
      query,
      weights,
      cache,
      scale_cache,
      block_table,
      /*sequence_index=*/0,
      kRows,
      kTopk,
      /*query_absolute_start=*/kValidRows * kCompressRatio - 1,
      kCompressRatio);
  c10::musa::device_synchronize();

  EXPECT_TRUE(torch::equal(actual.cpu(), expected.cpu()))
      << "fused paged indexer TopK differs from Torch INT8-paged baseline.";
  EXPECT_TRUE(torch::equal(actual.cpu(), legacy.cpu()))
      << "single-kernel indexer TopK differs from the AIR TopK fallback.";
  EXPECT_TRUE(torch::equal(warp.cpu(), legacy.cpu()))
      << "warp-parallel score path differs from the serial-head baseline.";
  auto radix_valid =
      std::get<0>(radix.slice(/*dim=*/1, 0, kValidRows).sort()).cpu();
  auto all_valid =
      torch::arange(kValidRows, torch::TensorOptions().dtype(torch::kInt32))
          .view({1, kValidRows});
  EXPECT_TRUE(torch::equal(radix_valid, all_valid))
      << "radix all-valid fast path must preserve the complete causal set.";
  EXPECT_TRUE(torch::equal(
      actual.slice(/*dim=*/1, kValidRows, kTopk).cpu(),
      torch::full({1, kTopk - kValidRows}, -1, torch::kInt32)))
      << "TopK entries beyond valid compressed history must be padded with -1.";
  EXPECT_TRUE(torch::equal(
      radix.slice(/*dim=*/1, kValidRows, kTopk).cpu(),
      torch::full({1, kTopk - kValidRows}, -1, torch::kInt32)))
      << "Radix TopK entries beyond valid history must be padded with -1.";
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "0", 1);
}

TEST_F(DeepseekV4CacheOpsTest,
       IndexerWarpRadixTopkMatchesTorchAcrossFragmentedPages) {
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kRows = 777;
  constexpr int64_t kNumPhysicalBlocks = 12;
  constexpr int64_t kIndexDim = 128;
  // The current workspace_fp8 Mate cache provides the validated TP8 MODEL1
  // artifact; keep this standalone test aligned with the runtime ABI rather
  // than depending on the retired H16 donor module.
  constexpr int64_t kHeads = 8;
  constexpr int64_t kTopk = 512;
  constexpr int64_t kCompressRatio = 4;
  const std::array<int32_t, 7> physical_pages = {7, 1, 9, 0, 6, 3, 10};
  auto i8_opts = torch::TensorOptions().device(device_).dtype(torch::kInt8);
  auto f16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat16);
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  torch::manual_seed(20260716);
  auto cache = torch::zeros(
      {kNumPhysicalBlocks, kBlockSize, 1, kIndexDim}, i8_opts);
  auto scale_cache = torch::zeros(
      {kNumPhysicalBlocks, kBlockSize, 1}, f16_opts);
  auto values = (torch::randn({kRows, kIndexDim}, f32_opts) * 0.75)
                    .to(torch::kBFloat16)
                    .contiguous();
  auto query = (torch::randn({1, kHeads, kIndexDim}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weights = torch::linspace(0.25, 1.75, kHeads, f32_opts)
                     .view({1, kHeads})
                     .contiguous();
  std::vector<int32_t> host_slots;
  host_slots.reserve(kRows);
  for (int64_t row = 0; row < kRows; ++row) {
    host_slots.push_back(
        physical_pages[static_cast<size_t>(row / kBlockSize)] * kBlockSize +
        static_cast<int32_t>(row % kBlockSize));
  }
  auto slots = torch::tensor(host_slots, i32_opts);
  auto block_table = torch::tensor(
      std::vector<int32_t>(physical_pages.begin(), physical_pages.end()),
      i32_opts)
                         .view({1, -1})
                         .contiguous();
  backend::deepseek_v4_indexer_cache_quant_scatter(
      cache, scale_cache, slots, values);
  auto gathered = backend::deepseek_v4_indexer_cache_gather(cache,
                                                            scale_cache,
                                                            block_table,
                                                            0,
                                                            kRows,
                                                            torch::kBFloat16);
  auto scores = torch::matmul(query.to(torch::kFloat32),
                              gathered.to(torch::kFloat32).transpose(0, 1));
  scores = torch::relu(scores);
  scores = (scores * weights.unsqueeze(-1)).sum(/*dim=*/1);
  auto expected =
      std::get<1>(scores.topk(kTopk,
                              /*dim=*/-1,
                              /*largest=*/true,
                              /*sorted=*/true))
          .to(torch::kInt32);

  setenv("XLLM_DSV4_MUSA_INDEXER_SINGLE_KERNEL_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "0", 1);
  auto air = backend::deepseek_v4_indexer_topk(
      query,
      weights,
      cache,
      scale_cache,
      block_table,
      /*sequence_index=*/0,
      kRows,
      kTopk,
      /*query_absolute_start=*/kRows * kCompressRatio - 1,
      kCompressRatio);
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "1", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "1", 1);
  auto warp_radix = backend::deepseek_v4_indexer_topk(
      query,
      weights,
      cache,
      scale_cache,
      block_table,
      /*sequence_index=*/0,
      kRows,
      kTopk,
      /*query_absolute_start=*/kRows * kCompressRatio - 1,
      kCompressRatio);
  setenv("XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX", "1", 1);
  auto fused_warp_radix = backend::deepseek_v4_indexer_topk(
      query,
      weights,
      cache,
      scale_cache,
      block_table,
      /*sequence_index=*/0,
      kRows,
      kTopk,
      /*query_absolute_start=*/kRows * kCompressRatio - 1,
      kCompressRatio);
  c10::musa::device_synchronize();

  auto expected_set = std::get<0>(expected.sort()).cpu();
  auto air_set = std::get<0>(air.sort()).cpu();
  auto warp_radix_set = std::get<0>(warp_radix.sort()).cpu();
  auto fused_warp_radix_set =
      std::get<0>(fused_warp_radix.sort()).cpu();
  EXPECT_TRUE(torch::equal(air_set, expected_set))
      << "AIR TopK differs from the Torch INT8-paged reference.";
  EXPECT_TRUE(torch::equal(warp_radix_set, expected_set))
      << "warp-score radix TopK differs from the Torch INT8-paged reference.";
  EXPECT_TRUE(torch::equal(fused_warp_radix_set, expected_set))
      << "single-kernel score/dequant/radix TopK differs from the Torch "
         "INT8-paged reference.";
  EXPECT_TRUE(
      torch::all(warp_radix_set.slice(/*dim=*/1, /*start=*/1, /*end=*/kTopk) >
                 warp_radix_set.slice(
                     /*dim=*/1, /*start=*/0, /*end=*/kTopk - 1))
          .item<bool>())
      << "warp-score radix TopK must return 512 unique logical indices.";
  EXPECT_GE(warp_radix.min().cpu().item<int32_t>(), 0);
  EXPECT_LT(warp_radix.max().cpu().item<int32_t>(), kRows);

  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX", "0", 1);
}

TEST_F(DeepseekV4CacheOpsTest,
       IndexerTopkMatePhysicalOutputsMatchPrepareFallback) {
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kRows = 777;
  constexpr int64_t kNumPhysicalBlocks = 12;
  constexpr int64_t kIndexDim = 128;
  constexpr int64_t kHeads = 16;
  constexpr int64_t kTopk = 512;
  constexpr int64_t kCompressRatio = 4;
  constexpr int64_t kFullKvLen = 2500;
  constexpr int64_t kWindowSize = 128;
  const std::array<int32_t, 7> index_pages = {7, 1, 9, 0, 6, 3, 10};
  const std::array<int32_t, 7> compressed_pages = {4, 10, 1, 8, 3, 6, 0};
  auto i8_opts = torch::TensorOptions().device(device_).dtype(torch::kInt8);
  auto f16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat16);
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  torch::manual_seed(20260727);
  auto cache = torch::zeros(
      {kNumPhysicalBlocks, kBlockSize, 1, kIndexDim}, i8_opts);
  auto scale_cache = torch::zeros(
      {kNumPhysicalBlocks, kBlockSize, 1}, f16_opts);
  auto values = (torch::randn({kRows, kIndexDim}, f32_opts) * 0.75)
                    .to(torch::kBFloat16)
                    .contiguous();
  auto query = (torch::randn({1, kHeads, kIndexDim}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weights = torch::linspace(0.25, 1.75, kHeads, f32_opts)
                     .view({1, kHeads})
                     .contiguous();
  std::vector<int32_t> host_slots;
  host_slots.reserve(kRows);
  for (int64_t row = 0; row < kRows; ++row) {
    host_slots.emplace_back(
        index_pages[static_cast<size_t>(row / kBlockSize)] * kBlockSize +
        static_cast<int32_t>(row % kBlockSize));
  }
  auto slots = torch::tensor(host_slots, i32_opts);
  auto index_block_table =
      torch::tensor(std::vector<int32_t>(index_pages.begin(),
                                         index_pages.end()),
                    i32_opts)
          .view({1, -1})
          .contiguous();
  auto compressed_block_table =
      torch::tensor(std::vector<int32_t>(compressed_pages.begin(),
                                         compressed_pages.end()),
                    i32_opts)
          .view({1, -1})
          .contiguous();
  auto swa_block_table =
      torch::arange(/*start=*/31, /*end=*/11, /*step=*/-1, i32_opts)
          .view({1, -1})
          .contiguous();
  backend::deepseek_v4_indexer_cache_quant_scatter(
      cache, scale_cache, slots, values);

  setenv("XLLM_DSV4_MUSA_INDEXER_SINGLE_KERNEL_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "1", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "1", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX", "1", 1);
  const auto run_and_compare = [&](int64_t index_len,
                                   int64_t query_absolute_start) {
    auto logical = torch::empty({1, kTopk}, i32_opts);
    auto fused_main = torch::empty({1, kTopk}, i32_opts);
    auto fused_extra = torch::empty({1, 128}, i32_opts);
    backend::deepseek_v4_indexer_topk(query,
                                      weights,
                                      cache,
                                      scale_cache,
                                      index_block_table,
                                      /*sequence_index=*/0,
                                      index_len,
                                      kTopk,
                                      query_absolute_start,
                                      kCompressRatio,
                                      logical,
                                      compressed_block_table,
                                      swa_block_table,
                                      kFullKvLen,
                                      kWindowSize,
                                      kBlockSize,
                                      fused_main,
                                      fused_extra);
    auto [expected_main, expected_extra] =
        backend::deepseek_v4_prepare_mate_dsa_indices(
            logical,
            compressed_block_table,
            swa_block_table,
            /*sequence_index=*/0,
            kFullKvLen,
            kWindowSize,
            kBlockSize);
    c10::musa::device_synchronize();
    EXPECT_TRUE(torch::equal(fused_main.cpu(), expected_main.cpu()));
    EXPECT_TRUE(torch::equal(fused_extra.cpu(), expected_extra.cpu()));
  };

  // More than 512 valid keys exercises fused score/radix/map. Selecting the
  // complete causal set exercises the explicit prepare fallback.
  run_and_compare(kRows, kRows * kCompressRatio - 1);
  run_and_compare(/*index_len=*/384,
                  /*query_absolute_start=*/384 * kCompressRatio - 1);

  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX", "0", 1);
}

#if defined(XLLM_TORCH_MUSA)
TEST_F(DeepseekV4CacheOpsTest,
       ScheduleOverlapTokenReplacementStaysOnDevice) {
  auto dst = torch::tensor(
      {-1, 42, -3, -2},
      torch::TensorOptions().device(device_).dtype(torch::kInt32));
  auto src = torch::tensor(
      {11, 22, 33},
      torch::TensorOptions().device(device_).dtype(torch::kInt64));

  EXPECT_TRUE(::xllm::kernel::musa::replace_token(dst, src));
  c10::musa::device_synchronize();

  const auto expected = torch::tensor({11, 42, 33, 22}, torch::kInt32);
  EXPECT_TRUE(torch::equal(dst.cpu(), expected));

  auto unsupported_dst = dst.to(torch::kInt64);
  EXPECT_FALSE(
      ::xllm::kernel::musa::replace_token(unsupported_dst, src));
}

TEST_F(DeepseekV4CacheOpsTest, SequenceParallelPadStaysOnDevice) {
  auto options =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto input = torch::arange(12, options).view({3, 4}).contiguous();
  auto padded =
      ::xllm::kernel::musa::deepseek_v4_sp_pad_local(input, /*rows=*/5);
  auto empty = torch::empty({0, 4}, options);
  auto padded_empty =
      ::xllm::kernel::musa::deepseek_v4_sp_pad_local(empty, /*rows=*/2);
  c10::musa::device_synchronize();

  EXPECT_EQ(padded.sizes(), torch::IntArrayRef({5, 4}));
  EXPECT_TRUE(torch::equal(padded.slice(0, 0, 3).cpu(), input.cpu()));
  EXPECT_EQ(padded.slice(0, 3).abs().sum().item<float>(), 0.0f);
  EXPECT_EQ(padded_empty.sizes(), torch::IntArrayRef({2, 4}));
  EXPECT_EQ(padded_empty.abs().sum().item<float>(), 0.0f);
}
#endif

TEST_F(DeepseekV4CacheOpsTest, IndexerPagedScoreTopkPerformanceAB) {
  const char* enabled = std::getenv("XLLM_DSV4_RUN_INDEXER_BENCHMARK");
  if (enabled == nullptr || std::string(enabled) != "1") {
    GTEST_SKIP() << "Set XLLM_DSV4_RUN_INDEXER_BENCHMARK=1 to run.";
  }

  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kRows = 1024;
  constexpr int64_t kIndexDim = 128;
  constexpr int64_t kHeads = 16;
  constexpr int64_t kTopk = 512;
  constexpr int64_t kCompressRatio = 4;
  constexpr int64_t kWarmup = 3;
  constexpr int64_t kIterations = 20;
  constexpr int64_t kNumBlocks = kRows / kBlockSize;
  auto i8_opts = torch::TensorOptions().device(device_).dtype(torch::kInt8);
  auto f16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat16);
  auto bf16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  torch::manual_seed(20260715);
  auto cache =
      torch::empty({kNumBlocks, kBlockSize, 1, kIndexDim}, i8_opts);
  auto scale_cache =
      torch::empty({kNumBlocks, kBlockSize, 1}, f16_opts);
  auto values = (torch::randn({kRows, kIndexDim}, f32_opts) * 0.75)
                    .to(torch::kBFloat16)
                    .contiguous();
  auto query = (torch::randn({1, kHeads, kIndexDim}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weights = torch::linspace(0.25, 1.75, kHeads, f32_opts)
                     .view({1, kHeads})
                     .contiguous();
  auto slots = torch::arange(kRows, i32_opts);
  auto block_table = torch::arange(kNumBlocks, i32_opts)
                         .view({1, kNumBlocks})
                         .contiguous();
  auto legacy_output = torch::empty({1, kTopk}, i32_opts);
  auto single_output = torch::empty({1, kTopk}, i32_opts);
  auto radix_output = torch::empty({1, kTopk}, i32_opts);
  auto warp_air_output = torch::empty({1, kTopk}, i32_opts);
  auto warp_radix_output = torch::empty({1, kTopk}, i32_opts);
  auto fused_radix_output = torch::empty({1, kTopk}, i32_opts);
  backend::deepseek_v4_indexer_cache_quant_scatter(
      cache, scale_cache, slots, values);

  auto run = [&](bool single_kernel,
                 bool radix_kernel,
                 bool warp_score,
                 bool fused_score_radix,
                 const torch::Tensor& output) {
    setenv("XLLM_DSV4_MUSA_INDEXER_SINGLE_KERNEL_TOPK",
           single_kernel ? "1" : "0",
           1);
    setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK",
           radix_kernel ? "1" : "0",
           1);
    setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE",
           warp_score ? "1" : "0",
           1);
    setenv("XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX",
           fused_score_radix ? "1" : "0",
           1);
    return backend::deepseek_v4_indexer_topk(
        query,
        weights,
        cache,
        scale_cache,
        block_table,
        /*sequence_index=*/0,
        kRows,
        kTopk,
        /*query_absolute_start=*/kRows * kCompressRatio - 1,
        kCompressRatio,
        output);
  };
  for (int64_t i = 0; i < kWarmup; ++i) {
    run(false, false, false, false, legacy_output);
    run(true, false, false, false, single_output);
    run(false, true, false, false, radix_output);
    run(false, false, true, false, warp_air_output);
    run(false, true, true, false, warp_radix_output);
    run(false, true, true, true, fused_radix_output);
  }
  c10::musa::device_synchronize();
  ASSERT_TRUE(torch::equal(legacy_output.cpu(), single_output.cpu()));
  ASSERT_TRUE(torch::equal(
      std::get<0>(legacy_output.sort()).cpu(),
      std::get<0>(radix_output.sort()).cpu()));
  ASSERT_TRUE(torch::equal(legacy_output.cpu(), warp_air_output.cpu()));
  ASSERT_TRUE(torch::equal(
      std::get<0>(legacy_output.sort()).cpu(),
      std::get<0>(warp_radix_output.sort()).cpu()));
  ASSERT_TRUE(torch::equal(
      std::get<0>(legacy_output.sort()).cpu(),
      std::get<0>(fused_radix_output.sort()).cpu()));
  auto measure = [&](bool single_kernel,
                     bool radix_kernel,
                     bool warp_score,
                     const torch::Tensor& output) {
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      run(single_kernel,
          radix_kernel,
          warp_score,
          false,
          output);
    }
    c10::musa::device_synchronize();
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    return elapsed / static_cast<double>(kIterations);
  };
  const double legacy_ms =
      measure(false, false, false, legacy_output);
  const double single_ms =
      measure(true, false, false, single_output);
  const double radix_ms = measure(false, true, false, radix_output);
  const double warp_air_ms =
      measure(false, false, true, warp_air_output);
  const double warp_radix_ms =
      measure(false, true, true, warp_radix_output);
  const double fused_radix_ms = [&]() {
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      run(false, true, true, true, fused_radix_output);
    }
    c10::musa::device_synchronize();
    const auto elapsed = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();
    return elapsed / static_cast<double>(kIterations);
  }();
  ASSERT_TRUE(torch::equal(legacy_output.cpu(), single_output.cpu()));
  ASSERT_TRUE(torch::equal(
      std::get<0>(legacy_output.sort()).cpu(),
      std::get<0>(radix_output.sort()).cpu()));
  ASSERT_TRUE(torch::equal(legacy_output.cpu(), warp_air_output.cpu()));
  ASSERT_TRUE(torch::equal(
      std::get<0>(legacy_output.sort()).cpu(),
      std::get<0>(warp_radix_output.sort()).cpu()));
  ASSERT_TRUE(torch::equal(
      std::get<0>(legacy_output.sort()).cpu(),
      std::get<0>(fused_radix_output.sort()).cpu()));
  std::cout << "DSV4_INDEXER_TOPK_BENCH kv_len=" << kRows
            << " topk=" << kTopk << " legacy_ms=" << legacy_ms
            << " single_ms=" << single_ms
            << " radix_ms=" << radix_ms
            << " warp_air_ms=" << warp_air_ms
            << " warp_radix_ms=" << warp_radix_ms
            << " fused_radix_ms=" << fused_radix_ms
            << " single_speedup=" << legacy_ms / single_ms
            << " radix_speedup=" << legacy_ms / radix_ms
            << " warp_air_speedup=" << legacy_ms / warp_air_ms
            << " warp_radix_speedup=" << legacy_ms / warp_radix_ms
            << " fused_radix_speedup=" << legacy_ms / fused_radix_ms
            << std::endl;
  setenv("XLLM_DSV4_MUSA_INDEXER_RADIX_TOPK", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_WARP_SCORE", "0", 1);
  setenv("XLLM_DSV4_MUSA_INDEXER_FUSED_SCORE_RADIX", "0", 1);
}

TEST_F(DeepseekV4CacheOpsTest, PackFp8CacheMatchesMateModel1Layout) {
  constexpr int64_t kNumBlocks = 3;
  constexpr int64_t kBlockSize = 64;
  constexpr int64_t kPayloadBytes = 576;
  constexpr int64_t kScaleBytes = 8;
  constexpr int64_t kBytesPerToken = kPayloadBytes + kScaleBytes;
  constexpr int64_t kHeadDim = 512;
  constexpr int64_t kNopeDim = 448;
  constexpr int64_t kRopeDim = 64;
  constexpr int64_t kQuantGroup = 64;

  const int64_t logical_page_bytes = kBlockSize * kBytesPerToken;
  const int64_t page_stride_bytes =
      ((logical_page_bytes + kPayloadBytes - 1) / kPayloadBytes) *
      kPayloadBytes;
  auto u8_opts = torch::TensorOptions().device(device_).dtype(torch::kUInt8);
  auto bf16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  auto storage =
      torch::zeros({kNumBlocks, page_stride_bytes}, u8_opts).contiguous();
  auto cache = storage.slice(/*dim=*/1, /*start=*/0, logical_page_bytes)
                   .view({kNumBlocks, kBlockSize, 1, kBytesPerToken});
  ASSERT_EQ(cache.stride(0), page_stride_bytes);

  auto values = torch::linspace(
                    -3.0,
                    3.0,
                    4 * kHeadDim,
                    torch::TensorOptions()
                        .device(device_)
                        .dtype(torch::kFloat32))
                    .reshape({4, kHeadDim})
                    .to(torch::kBFloat16)
                    .contiguous();
  auto slots = torch::tensor({1, 67, -1, 130}, i32_opts);
  backend::deepseek_v4_pack_fp8_cache(cache, slots, values);
  c10::musa::device_synchronize();

  auto storage_cpu = storage.cpu();
  auto values_cpu = values.to(torch::kFloat32).cpu();
  auto reconstructed = torch::zeros({4, kHeadDim}, torch::kFloat32);
  const std::array<int64_t, 4> host_slots = {1, 67, -1, 130};
  for (int64_t row = 0; row < 4; ++row) {
    const int64_t slot = host_slots[static_cast<size_t>(row)];
    if (slot < 0) {
      continue;
    }
    const int64_t page = slot / kBlockSize;
    const int64_t offset = slot % kBlockSize;
    auto page_bytes = storage_cpu.index({page});
    auto payload = page_bytes.slice(/*dim=*/0,
                                    offset * kPayloadBytes,
                                    (offset + 1) * kPayloadBytes);
    auto fp8_nope = payload.slice(/*dim=*/0, 0, kNopeDim)
                         .view(torch::kFloat8_e4m3fn)
                         .to(torch::kFloat32);
    const uint8_t* scale_data =
        page_bytes.data_ptr<uint8_t>() + kBlockSize * kPayloadBytes +
        offset * kScaleBytes;
    for (int64_t group = 0; group < 7; ++group) {
      const float scale =
          std::ldexp(1.0f, static_cast<int>(scale_data[group]) - 127);
      reconstructed.index({row})
          .slice(/*dim=*/0,
                 group * kQuantGroup,
                 (group + 1) * kQuantGroup)
          .copy_(fp8_nope.slice(/*dim=*/0,
                                group * kQuantGroup,
                                (group + 1) * kQuantGroup) *
                 scale);
    }
    EXPECT_EQ(scale_data[7], 0);
    auto rope = payload.slice(/*dim=*/0, kNopeDim, kPayloadBytes)
                    .view(torch::kBFloat16)
                    .to(torch::kFloat32);
    ASSERT_EQ(rope.numel(), kRopeDim);
    reconstructed.index({row})
        .slice(/*dim=*/0, kNopeDim, kHeadDim)
        .copy_(rope);
  }

  for (const int64_t row : {0, 1, 3}) {
    EXPECT_TRUE(torch::allclose(reconstructed.index({row}),
                                values_cpu.index({row}),
                                /*rtol=*/0.07,
                                /*atol=*/0.03))
        << "MODEL1 pack/dequant mismatch at update row " << row;
    EXPECT_TRUE(torch::equal(
        reconstructed.index({row}).slice(/*dim=*/0, kNopeDim, kHeadDim),
        values_cpu.index({row}).slice(/*dim=*/0, kNopeDim, kHeadDim)))
        << "MODEL1 BF16 RoPE tail must be copied bit-exactly.";
  }
}

TEST_F(DeepseekV4CacheOpsTest,
       LogicalTopkMapsThroughFragmentedPhysicalPages) {
  constexpr int64_t kBlockSize = 4;
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto block_table =
      torch::tensor({{0, 1, 2, 3}, {7, 2, 9, 4}}, i32_opts).contiguous();
  auto logical =
      torch::tensor({{0, 3, 4, 7, 8, 15, -1, 16}}, i32_opts).contiguous();

  auto physical = backend::deepseek_v4_logical_to_physical_topk(
      logical,
      block_table,
      /*sequence_index=*/1,
      kBlockSize);
  c10::musa::device_synchronize();

  auto expected =
      torch::tensor({{28, 31, 8, 11, 36, 19, -1, -1}},
                    torch::TensorOptions().dtype(torch::kInt32));
  EXPECT_TRUE(torch::equal(physical.cpu(), expected));
}

TEST_F(DeepseekV4CacheOpsTest, CompressPoolMatchesTorchC4AndC128) {
  auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260715);
  for (const auto& shape :
       std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>>{
           {4, 128, 2, 131}, {128, 512, 1, 255}}) {
    const auto [ratio, head_dim, coeff, seq_len] = shape;
    const int64_t width = coeff * head_dim;
    const int64_t cutoff = seq_len - seq_len % ratio;
    const int64_t blocks = cutoff / ratio;
    auto kv = torch::randn({seq_len, width}, options).contiguous();
    auto score = (torch::randn({seq_len, width}, options) * 0.25).contiguous();
    auto ape = (torch::randn({ratio, width}, options) * 0.1).contiguous();

    auto actual = backend::deepseek_v4_compress_pool(
        kv, score, ape, ratio, head_dim, coeff);
    c10::musa::device_synchronize();

    auto kv_view = kv.slice(/*dim=*/0, 0, cutoff)
                       .view({blocks, ratio, width});
    auto score_view = score.slice(/*dim=*/0, 0, cutoff)
                          .view({blocks, ratio, width}) +
                      ape.unsqueeze(0);
    torch::Tensor pooled_kv;
    torch::Tensor pooled_score;
    if (coeff == 2) {
      pooled_kv = torch::zeros({blocks, ratio * coeff, head_dim}, options);
      pooled_score = torch::full({blocks, ratio * coeff, head_dim},
                                 -std::numeric_limits<float>::infinity(),
                                 options);
      pooled_kv.slice(/*dim=*/1, ratio)
          .copy_(kv_view.slice(/*dim=*/2, head_dim));
      pooled_score.slice(/*dim=*/1, ratio)
          .copy_(score_view.slice(/*dim=*/2, head_dim));
      if (blocks > 1) {
        pooled_kv.slice(/*dim=*/0, 1)
            .slice(/*dim=*/1, 0, ratio)
            .copy_(kv_view.slice(/*dim=*/0, 0, blocks - 1)
                       .slice(/*dim=*/2, 0, head_dim));
        pooled_score.slice(/*dim=*/0, 1)
            .slice(/*dim=*/1, 0, ratio)
            .copy_(score_view.slice(/*dim=*/0, 0, blocks - 1)
                       .slice(/*dim=*/2, 0, head_dim));
      }
    } else {
      pooled_kv = kv_view;
      pooled_score = score_view;
    }
    auto expected =
        (pooled_kv * torch::softmax(pooled_score, /*dim=*/1)).sum(/*dim=*/1);
    auto actual_cpu = actual.to(torch::kFloat32).cpu();
    auto expected_cpu = expected.cpu();
    auto diff =
        (actual_cpu - expected_cpu).abs().max().item<float>();
    EXPECT_TRUE(torch::allclose(actual_cpu,
                                expected_cpu,
                                /*rtol=*/2e-5,
                                /*atol=*/2e-5))
        << "compress pool mismatch ratio=" << ratio << " coeff=" << coeff
        << " max_abs=" << diff;
  }
}

TEST_F(DeepseekV4CacheOpsTest,
       CompressDecodeMatchesTorchStateAndBoundaryOutput) {
  auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260726);
  for (const auto& config :
       std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>>{
           {4, 2, 128, 12}, {128, 1, 128, 128}}) {
    const auto [ratio, coeff, head_dim, steps] = config;
    const int64_t width = coeff * head_dim;
    const int64_t state_rows = ratio * coeff;
    auto kv_state = torch::zeros({state_rows, width}, options).contiguous();
    auto score_state =
        torch::full({state_rows, width},
                    -std::numeric_limits<float>::infinity(),
                    options)
            .contiguous();
    auto expected_kv_state = kv_state.clone();
    auto expected_score_state = score_state.clone();
    auto update_only_kv_state = kv_state.clone();
    auto update_only_score_state = score_state.clone();
    auto kv_steps = torch::randn({steps, width}, options).contiguous();
    auto score_steps =
        (torch::randn({steps, width}, options) * 0.25).contiguous();
    auto ape = (torch::randn({ratio, width}, options) * 0.1).contiguous();

    for (int64_t position = 0; position < steps; ++position) {
      auto kv_step = kv_steps.slice(/*dim=*/0, position, position + 1);
      auto score_step = score_steps.slice(/*dim=*/0, position, position + 1);
      const int64_t ratio_position = position % ratio;
      const bool boundary = (position + 1) % ratio == 0;
      auto score_with_ape =
          score_step + ape.index({ratio_position}).unsqueeze(0);
      if (ratio == 4) {
        expected_kv_state.index_put_(
            {ratio + ratio_position}, kv_step.squeeze(0));
        expected_score_state.index_put_(
            {ratio + ratio_position}, score_with_ape.squeeze(0));
      } else {
        expected_kv_state.index_put_({ratio_position}, kv_step.squeeze(0));
        expected_score_state.index_put_(
            {ratio_position}, score_with_ape.squeeze(0));
      }

      torch::Tensor expected;
      if (boundary) {
        torch::Tensor pooled_kv;
        torch::Tensor pooled_score;
        if (ratio == 4) {
          pooled_kv = torch::cat(
              {expected_kv_state.slice(0, 0, ratio).slice(1, 0, head_dim),
               expected_kv_state.slice(0, ratio).slice(1, head_dim)},
              0);
          pooled_score = torch::cat(
              {expected_score_state.slice(0, 0, ratio)
                   .slice(1, 0, head_dim),
               expected_score_state.slice(0, ratio).slice(1, head_dim)},
              0);
        } else {
          pooled_kv = expected_kv_state;
          pooled_score = expected_score_state;
        }
        expected =
            (pooled_kv * torch::softmax(pooled_score, 0)).sum(0).unsqueeze(0);
        if (ratio == 4) {
          expected_kv_state.slice(0, 0, ratio)
              .copy_(expected_kv_state.slice(0, ratio));
          expected_score_state.slice(0, 0, ratio)
              .copy_(expected_score_state.slice(0, ratio));
        }
      }

      auto actual = backend::deepseek_v4_compress_decode(kv_state,
                                                          score_state,
                                                          kv_step,
                                                          score_step,
                                                          ape,
                                                          ratio,
                                                          head_dim,
                                                          coeff,
                                                          position);
      auto update_only = backend::deepseek_v4_compress_decode(
          update_only_kv_state,
          update_only_score_state,
          kv_step,
          score_step,
          ape,
          ratio,
          head_dim,
          coeff,
          position,
          /*compute_boundary_output=*/false);
      EXPECT_FALSE(update_only.defined());
      if (boundary && ratio == 4) {
        update_only_kv_state.slice(0, 0, ratio)
            .copy_(update_only_kv_state.slice(0, ratio));
        update_only_score_state.slice(0, 0, ratio)
            .copy_(update_only_score_state.slice(0, ratio));
      }
      if (boundary) {
        ASSERT_TRUE(actual.defined());
        const float output_diff =
            (actual - expected).abs().max().cpu().item<float>();
        EXPECT_TRUE(torch::allclose(actual.cpu(),
                                    expected.cpu(),
                                    /*rtol=*/3e-5,
                                    /*atol=*/3e-5))
            << "decode output mismatch ratio=" << ratio
            << " position=" << position << " max_abs=" << output_diff;
      } else {
        EXPECT_FALSE(actual.defined());
      }
    }
    c10::musa::device_synchronize();
    const float kv_diff =
        (kv_state - expected_kv_state).abs().max().cpu().item<float>();
    const float score_diff =
        (score_state - expected_score_state).abs().max().cpu().item<float>();
    EXPECT_TRUE(torch::allclose(kv_state.cpu(),
                                expected_kv_state.cpu(),
                                /*rtol=*/0.0,
                                /*atol=*/0.0))
        << "decode KV state mismatch ratio=" << ratio
        << " max_abs=" << kv_diff;
    EXPECT_TRUE(torch::allclose(score_state.cpu(),
                                expected_score_state.cpu(),
                                /*rtol=*/0.0,
                                /*atol=*/0.0))
        << "decode score state mismatch ratio=" << ratio
        << " max_abs=" << score_diff;
    EXPECT_TRUE(torch::equal(update_only_kv_state.cpu(),
                             expected_kv_state.cpu()))
        << "update-only decode KV state mismatch ratio=" << ratio;
    EXPECT_TRUE(torch::equal(update_only_score_state.cpu(),
                             expected_score_state.cpu()))
        << "update-only decode score state mismatch ratio=" << ratio;
  }
}

#if defined(XLLM_TORCH_MUSA)
TEST_F(DeepseekV4CacheOpsTest, CompressC4WeightedSumMatchesTorch) {
  auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260728);
  for (const int64_t head_dim : {128, 512}) {
    auto pooled_kv = torch::randn({8, head_dim}, options).contiguous();
    auto pooled_score =
        (torch::randn({8, head_dim}, options) * 0.25).contiguous();
    auto weights = torch::softmax(pooled_score, /*dim=*/0).contiguous();
    auto expected =
        (pooled_kv * weights).sum(/*dim=*/0).unsqueeze(0).contiguous();
    auto actual = torch::empty({1, head_dim}, options).contiguous();
    ASSERT_TRUE(backend::deepseek_v4_compress_c4_weighted_sum(
        pooled_kv, weights, actual));
    c10::musa::device_synchronize();
    const float max_abs =
        (actual - expected).abs().max().cpu().item<float>();
    EXPECT_TRUE(torch::allclose(actual.cpu(),
                                expected.cpu(),
                                /*rtol=*/1e-6,
                                /*atol=*/1e-7))
        << "weighted sum mismatch head_dim=" << head_dim
        << " max_abs=" << max_abs;

    constexpr int64_t kWarmup = 100;
    constexpr int64_t kIters = 2000;
    for (int64_t i = 0; i < kWarmup; ++i) {
      ASSERT_TRUE(backend::deepseek_v4_compress_c4_weighted_sum(
          pooled_kv, weights, actual));
    }
    c10::musa::device_synchronize();
    auto started = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIters; ++i) {
      ASSERT_TRUE(backend::deepseek_v4_compress_c4_weighted_sum(
          pooled_kv, weights, actual));
    }
    c10::musa::device_synchronize();
    const double fused_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - started)
            .count() /
        kIters;

    torch::Tensor generic;
    for (int64_t i = 0; i < kWarmup; ++i) {
      generic = (pooled_kv * weights).sum(/*dim=*/0).unsqueeze(0);
    }
    c10::musa::device_synchronize();
    started = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIters; ++i) {
      generic = (pooled_kv * weights).sum(/*dim=*/0).unsqueeze(0);
    }
    c10::musa::device_synchronize();
    const double generic_us =
        std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - started)
            .count() /
        kIters;
    std::cout << "C4 weighted sum head_dim=" << head_dim
              << " max_abs=" << max_abs << " fused_us=" << fused_us
              << " generic_us=" << generic_us
              << " speedup=" << generic_us / fused_us << std::endl;
  }
}
#endif

TEST_F(DeepseekV4CacheOpsTest, CompressPoolMatchesTorchLongBFloat16) {
  constexpr int64_t kSeqLen = 3815;
  constexpr int64_t kHeadDim = 512;
  auto bf16_options =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto fp32_options =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260716);

  for (const auto& config :
       std::vector<std::pair<int64_t, int64_t>>{{4, 2}, {128, 1}}) {
    const int64_t ratio = config.first;
    const int64_t coeff = config.second;
    const int64_t width = coeff * kHeadDim;
    const int64_t cutoff = kSeqLen - kSeqLen % ratio;
    const int64_t blocks = cutoff / ratio;
    auto kv = torch::randn({kSeqLen, width}, bf16_options).contiguous();
    auto score =
        (torch::randn({kSeqLen, width}, fp32_options) * 0.25).contiguous();
    auto ape =
        (torch::randn({ratio, width}, fp32_options) * 0.1).contiguous();

    auto actual = backend::deepseek_v4_compress_pool(
        kv, score, ape, ratio, kHeadDim, coeff);
    c10::musa::device_synchronize();

    auto kv_view = kv.slice(/*dim=*/0, 0, cutoff)
                       .view({blocks, ratio, width});
    auto score_view = score.slice(/*dim=*/0, 0, cutoff)
                          .view({blocks, ratio, width}) +
                      ape.unsqueeze(0);
    torch::Tensor pooled_kv;
    torch::Tensor pooled_score;
    if (coeff == 2) {
      pooled_kv = torch::zeros(
          {blocks, ratio * coeff, kHeadDim}, bf16_options);
      pooled_score = torch::full({blocks, ratio * coeff, kHeadDim},
                                 -std::numeric_limits<float>::infinity(),
                                 fp32_options);
      pooled_kv.slice(/*dim=*/1, ratio)
          .copy_(kv_view.slice(/*dim=*/2, kHeadDim));
      pooled_score.slice(/*dim=*/1, ratio)
          .copy_(score_view.slice(/*dim=*/2, kHeadDim));
      if (blocks > 1) {
        pooled_kv.slice(/*dim=*/0, 1)
            .slice(/*dim=*/1, 0, ratio)
            .copy_(kv_view.slice(/*dim=*/0, 0, blocks - 1)
                       .slice(/*dim=*/2, 0, kHeadDim));
        pooled_score.slice(/*dim=*/0, 1)
            .slice(/*dim=*/1, 0, ratio)
            .copy_(score_view.slice(/*dim=*/0, 0, blocks - 1)
                       .slice(/*dim=*/2, 0, kHeadDim));
      }
    } else {
      pooled_kv = kv_view;
      pooled_score = score_view;
    }
    auto expected =
        (pooled_kv.to(torch::kFloat32) *
         torch::softmax(pooled_score, /*dim=*/1))
            .sum(/*dim=*/1);
    auto actual_fp32 = actual.to(torch::kFloat32).cpu();
    auto expected_cpu = expected.cpu();
    const float max_abs =
        (actual_fp32 - expected_cpu).abs().max().item<float>();
    EXPECT_TRUE(torch::allclose(actual_fp32,
                                expected_cpu,
                                /*rtol=*/0.02,
                                /*atol=*/0.02))
        << "long BF16 compress pool mismatch ratio=" << ratio
        << " coeff=" << coeff << " max_abs=" << max_abs;
  }
}

TEST_F(DeepseekV4CacheOpsTest, CompressPoolPerformanceAB) {
  const char* run_benchmark =
      std::getenv("XLLM_DSV4_RUN_COMPRESS_POOL_BENCHMARK");
  if (run_benchmark == nullptr || std::string(run_benchmark) != "1") {
    GTEST_SKIP() << "Set XLLM_DSV4_RUN_COMPRESS_POOL_BENCHMARK=1 to run.";
  }
  auto options = torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  constexpr int64_t kSeqLen = 3815;
  constexpr int64_t kHeadDim = 512;
  constexpr int64_t kWarmup = 3;
  constexpr int64_t kIterations = 20;

  for (const auto& config :
       std::vector<std::pair<int64_t, int64_t>>{{4, 2}, {128, 1}}) {
    const int64_t ratio = config.first;
    const int64_t coeff = config.second;
    const int64_t width = coeff * kHeadDim;
    const int64_t cutoff = kSeqLen - kSeqLen % ratio;
    const int64_t blocks = cutoff / ratio;
    auto kv = torch::randn({kSeqLen, width}, options).contiguous();
    auto score = (torch::randn({kSeqLen, width}, options) * 0.25).contiguous();
    auto ape = (torch::randn({ratio, width}, options) * 0.1).contiguous();

    auto torch_reference = [&]() {
      auto kv_view = kv.slice(/*dim=*/0, 0, cutoff)
                         .view({blocks, ratio, width});
      auto score_view = score.slice(/*dim=*/0, 0, cutoff)
                            .view({blocks, ratio, width}) +
                        ape.unsqueeze(0);
      torch::Tensor pooled_kv;
      torch::Tensor pooled_score;
      if (coeff == 2) {
        pooled_kv =
            torch::zeros({blocks, ratio * coeff, kHeadDim}, options);
        pooled_score = torch::full(
            {blocks, ratio * coeff, kHeadDim},
            -std::numeric_limits<float>::infinity(),
            options);
        pooled_kv.slice(/*dim=*/1, ratio)
            .copy_(kv_view.slice(/*dim=*/2, kHeadDim));
        pooled_score.slice(/*dim=*/1, ratio)
            .copy_(score_view.slice(/*dim=*/2, kHeadDim));
        if (blocks > 1) {
          pooled_kv.slice(/*dim=*/0, 1)
              .slice(/*dim=*/1, 0, ratio)
              .copy_(kv_view.slice(/*dim=*/0, 0, blocks - 1)
                         .slice(/*dim=*/2, 0, kHeadDim));
          pooled_score.slice(/*dim=*/0, 1)
              .slice(/*dim=*/1, 0, ratio)
              .copy_(score_view.slice(/*dim=*/0, 0, blocks - 1)
                         .slice(/*dim=*/2, 0, kHeadDim));
        }
      } else {
        pooled_kv = kv_view;
        pooled_score = score_view;
      }
      return (pooled_kv * torch::softmax(pooled_score, /*dim=*/1))
          .sum(/*dim=*/1);
    };
    auto fused = [&]() {
      return backend::deepseek_v4_compress_pool(
          kv, score, ape, ratio, kHeadDim, coeff);
    };

    for (int64_t i = 0; i < kWarmup; ++i) {
      (void)torch_reference();
      (void)fused();
    }
    c10::musa::device_synchronize();
    const auto torch_start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      (void)torch_reference();
    }
    c10::musa::device_synchronize();
    const auto torch_end = std::chrono::steady_clock::now();
    const auto fused_start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      (void)fused();
    }
    c10::musa::device_synchronize();
    const auto fused_end = std::chrono::steady_clock::now();
    const double torch_ms =
        std::chrono::duration<double, std::milli>(torch_end - torch_start)
            .count() /
        kIterations;
    const double fused_ms =
        std::chrono::duration<double, std::milli>(fused_end - fused_start)
            .count() /
        kIterations;
    std::cout << "DSV4_COMPRESS_POOL_AB ratio=" << ratio
              << " seq=" << kSeqLen << " torch_ms=" << torch_ms
              << " fused_ms=" << fused_ms
              << " speedup=" << torch_ms / fused_ms << std::endl;
    EXPECT_LT(fused_ms, torch_ms);
  }
}

TEST_F(DeepseekV4CacheOpsTest,
       PrepareMateDsaIndicesFusesCompressedAndSwaMapping) {
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kExtraTopk = 128;
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto compressed_table =
      torch::tensor({{0, 1, 2, 3}, {7, 2, 9, 4}}, i32_opts).contiguous();
  auto swa_table =
      torch::tensor({{0, 1, 2, 3}, {5, 8, 1, 6}}, i32_opts).contiguous();
  auto logical =
      torch::tensor({{0, 3, 4, 7, 8, 15, -1, 16}}, i32_opts).contiguous();
  auto main_output = torch::empty_like(logical);
  auto extra_output = torch::empty({1, kExtraTopk}, i32_opts);

  auto [physical, extra_physical] =
      backend::deepseek_v4_prepare_mate_dsa_indices(
          logical,
          compressed_table,
          swa_table,
          /*sequence_index=*/1,
          /*kv_len=*/14,
          /*window_size=*/6,
          kBlockSize,
          main_output,
          extra_output);
  c10::musa::device_synchronize();

  auto expected_main =
      torch::tensor({{28, 31, 8, 11, 36, 19, -1, -1}}, torch::kInt32);
  auto expected_extra = torch::full({1, kExtraTopk}, -1, torch::kInt32);
  expected_extra.slice(/*dim=*/1, 0, 6)
      .copy_(torch::tensor({4, 5, 6, 7, 24, 25}, torch::kInt32));
  EXPECT_EQ(physical.data_ptr(), main_output.data_ptr());
  EXPECT_EQ(extra_physical.data_ptr(), extra_output.data_ptr());
  EXPECT_TRUE(torch::equal(physical.cpu(), expected_main));
  EXPECT_TRUE(torch::equal(extra_physical.cpu(), expected_extra));
}

TEST_F(DeepseekV4CacheOpsTest,
       PrepareMateDsaIndicesUsesPerQueryCausalSwaTail) {
  constexpr int64_t kBlockSize = 4;
  constexpr int64_t kExtraTopk = 128;
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto compressed_table =
      torch::tensor({{0, 1, 2, 3}, {7, 2, 9, 4}}, i32_opts).contiguous();
  auto swa_table =
      torch::tensor({{0, 1, 2, 3}, {5, 8, 1, 6}}, i32_opts).contiguous();
  auto logical =
      torch::tensor({{0, 3, 4, 7}, {8, 15, -1, 16}}, i32_opts).contiguous();

  auto [physical, extra_physical] =
      backend::deepseek_v4_prepare_mate_dsa_indices(
          logical,
          compressed_table,
          swa_table,
          /*sequence_index=*/1,
          /*kv_len=*/14,
          /*window_size=*/6,
          kBlockSize);
  c10::musa::device_synchronize();

  auto expected_main =
      torch::tensor({{28, 31, 8, 11}, {36, 19, -1, -1}}, torch::kInt32);
  auto expected_extra = torch::full({2, kExtraTopk}, -1, torch::kInt32);
  expected_extra[0].slice(/*dim=*/0, 0, 6)
      .copy_(torch::tensor({35, 4, 5, 6, 7, 24}, torch::kInt32));
  expected_extra[1].slice(/*dim=*/0, 0, 6)
      .copy_(torch::tensor({4, 5, 6, 7, 24, 25}, torch::kInt32));
  EXPECT_TRUE(torch::equal(physical.cpu(), expected_main));
  EXPECT_TRUE(torch::equal(extra_physical.cpu(), expected_extra));
}

TEST_F(DeepseekV4CacheOpsTest, PrepareMateDsaIndicesPerformanceAB) {
  const char* enabled =
      std::getenv("XLLM_DSV4_RUN_DSA_MAPPING_BENCHMARK");
  if (enabled == nullptr || std::string(enabled) != "1") {
    GTEST_SKIP()
        << "Set XLLM_DSV4_RUN_DSA_MAPPING_BENCHMARK=1 to run.";
  }

  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kKvLen = 4096;
  constexpr int64_t kCompressedLen = kKvLen / 4;
  constexpr int64_t kMainTopk = 512;
  constexpr int64_t kExtraTopk = 128;
  constexpr int64_t kWarmup = 10;
  constexpr int64_t kIterations = 500;
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto compressed_table =
      torch::arange((kCompressedLen + kBlockSize - 1) / kBlockSize, i32_opts)
          .flip({0})
          .view({1, -1})
          .contiguous();
  auto swa_table =
      torch::arange((kKvLen + kBlockSize - 1) / kBlockSize, i32_opts)
          .roll(/*shifts=*/7, /*dims=*/0)
          .view({1, -1})
          .contiguous();
  auto logical = torch::arange(kMainTopk, i32_opts).view({1, -1});
  auto extra_logical =
      torch::arange(kKvLen - kExtraTopk, kKvLen, i32_opts).view({1, -1});
  auto fused_main = torch::empty_like(logical);
  auto fused_extra = torch::empty_like(extra_logical);
  auto separate_main = torch::empty_like(logical);
  auto separate_extra = torch::empty_like(extra_logical);

  auto run_fused = [&]() {
    return backend::deepseek_v4_prepare_mate_dsa_indices(
        logical,
        compressed_table,
        swa_table,
        /*sequence_index=*/0,
        kKvLen,
        kExtraTopk,
        kBlockSize,
        fused_main,
        fused_extra);
  };
  auto run_separate = [&]() {
    (void)backend::deepseek_v4_logical_to_physical_topk(
        logical,
        compressed_table,
        /*sequence_index=*/0,
        kBlockSize,
        separate_main);
    (void)backend::deepseek_v4_logical_to_physical_topk(
        extra_logical,
        swa_table,
        /*sequence_index=*/0,
        kBlockSize,
        separate_extra);
  };
  for (int64_t i = 0; i < kWarmup; ++i) {
    (void)run_fused();
    run_separate();
  }
  c10::musa::device_synchronize();
  EXPECT_TRUE(torch::equal(fused_main.cpu(), separate_main.cpu()));
  EXPECT_TRUE(torch::equal(fused_extra.cpu(), separate_extra.cpu()));

  auto measure = [&](auto&& fn) {
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      fn();
    }
    c10::musa::device_synchronize();
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start)
               .count() /
           static_cast<double>(kIterations);
  };
  const double fused_us = measure([&]() { (void)run_fused(); });
  const double separate_us = measure(run_separate);
  std::cout << "DSV4_DSA_MAPPING_AB main_topk=" << kMainTopk
            << " extra_topk=" << kExtraTopk << " fused_us=" << fused_us
            << " separate_us=" << separate_us
            << " speedup=" << separate_us / fused_us << std::endl;
  EXPECT_LT(fused_us, separate_us);
}

TEST_F(DeepseekV4CacheOpsTest,
       MateModel1SparseDecodeMatchesReferenceWithFragmentedPages) {
  constexpr int64_t kBlockSize = 128;
  constexpr int64_t kPayloadBytes = 576;
  constexpr int64_t kBytesPerToken = 584;
  constexpr int64_t kHeadDim = 512;
  // The workspace_fp8 Mate cache currently ships the MODEL1 decode artifact
  // for H8 (the H16 artifact is absent). Keep this bridge test aligned with
  // the available AOT shape so it verifies execution rather than fallback.
  constexpr int64_t kHeads = 8;
  constexpr int64_t kMainBlocks = 10;
  constexpr int64_t kExtraBlocks = 6;
  const int64_t page_stride =
      ((kBlockSize * kBytesPerToken + kPayloadBytes - 1) / kPayloadBytes) *
      kPayloadBytes;
  const int64_t logical_page_bytes = kBlockSize * kBytesPerToken;

  auto u8_opts = torch::TensorOptions().device(device_).dtype(torch::kUInt8);
  auto bf16_opts =
      torch::TensorOptions().device(device_).dtype(torch::kBFloat16);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);
  auto make_cache = [&](int64_t blocks) {
    auto storage = torch::zeros({blocks, page_stride}, u8_opts).contiguous();
    auto cache = storage.slice(/*dim=*/1, 0, logical_page_bytes)
                     .view({blocks, kBlockSize, 1, kBytesPerToken});
    EXPECT_EQ(cache.stride(0), page_stride);
    return std::make_pair(storage, cache);
  };
  auto dequantize = [&](const torch::Tensor& storage) {
    auto storage_cpu = storage.cpu();
    auto result = torch::empty(
        {storage.size(0) * kBlockSize, kHeadDim},
        torch::TensorOptions().dtype(torch::kFloat32));
    for (int64_t page = 0; page < storage.size(0); ++page) {
      auto page_bytes = storage_cpu.index({page});
      for (int64_t offset = 0; offset < kBlockSize; ++offset) {
        auto payload = page_bytes.slice(/*dim=*/0,
                                        offset * kPayloadBytes,
                                        (offset + 1) * kPayloadBytes);
        auto output = result.index({page * kBlockSize + offset});
        auto fp8_nope = payload.slice(/*dim=*/0, 0, 448)
                             .view(torch::kFloat8_e4m3fn)
                             .to(torch::kFloat32);
        const uint8_t* scales =
            page_bytes.data_ptr<uint8_t>() + kBlockSize * kPayloadBytes +
            offset * 8;
        for (int64_t group = 0; group < 7; ++group) {
          const float scale =
              std::ldexp(1.0f, static_cast<int>(scales[group]) - 127);
          output.slice(/*dim=*/0, group * 64, (group + 1) * 64)
              .copy_(fp8_nope.slice(
                         /*dim=*/0, group * 64, (group + 1) * 64) *
                     scale);
        }
        output.slice(/*dim=*/0, 448, kHeadDim)
            .copy_(payload.slice(/*dim=*/0, 448, kPayloadBytes)
                       .view(torch::kBFloat16)
                       .to(torch::kFloat32));
      }
    }
    return result;
  };

  auto [main_storage, main_cache] = make_cache(kMainBlocks);
  auto [extra_storage, extra_cache] = make_cache(kExtraBlocks);
  torch::manual_seed(20260714);
  auto main_values =
      (torch::randn({kMainBlocks * kBlockSize, kHeadDim}, bf16_opts) * 0.1)
          .contiguous();
  auto extra_values =
      (torch::randn({kExtraBlocks * kBlockSize, kHeadDim}, bf16_opts) * 0.1)
          .contiguous();
  backend::deepseek_v4_pack_fp8_cache(
      main_cache,
      torch::arange(kMainBlocks * kBlockSize, i32_opts),
      main_values);
  backend::deepseek_v4_pack_fp8_cache(
      extra_cache,
      torch::arange(kExtraBlocks * kBlockSize, i32_opts),
      extra_values);

  auto main_table = torch::tensor(
      {{0, 1, 2, 3, 4, 5, 6, 7}, {5, 2, 7, 1, 9, 0, 4, 8}}, i32_opts);
  auto extra_table = torch::tensor(
      {{0, 1, 2, 3}, {3, 0, 5, 1}}, i32_opts);
  auto q = (torch::randn({1, kHeads, kHeadDim}, bf16_opts) * 0.1)
               .contiguous();
  auto sink = torch::linspace(-1.0, 1.0, kHeads, bf16_opts)
                  .to(torch::kFloat32)
                  .contiguous();
  const double scale = 1.0 / std::sqrt(static_cast<double>(kHeadDim));
  auto main_dequant = dequantize(main_storage);
  auto extra_dequant = dequantize(extra_storage);

  setenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA", "1", 1);
  setenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8", "1", 1);
  for (const auto& lengths :
       std::vector<std::pair<int64_t, int64_t>>{{64, 32}, {257, 65}, {512, 128}}) {
    const int64_t main_len = lengths.first;
    const int64_t extra_len = lengths.second;
    auto main_logical = torch::arange(main_len, i32_opts).view({1, -1});
    auto extra_logical = torch::arange(extra_len, i32_opts).view({1, -1});
    auto main_physical = backend::deepseek_v4_logical_to_physical_topk(
        main_logical, main_table, /*sequence_index=*/1, kBlockSize);
    auto extra_physical = backend::deepseek_v4_logical_to_physical_topk(
        extra_logical, extra_table, /*sequence_index=*/1, kBlockSize);
    auto actual = backend::deepseek_v4_mate_sparse_attention_decode(
        q,
        main_cache,
        main_physical,
        main_len,
        extra_cache,
        extra_physical,
        extra_len,
        sink,
        scale);
    c10::musa::device_synchronize();
    ASSERT_TRUE(actual.defined())
        << "Mate MODEL1 xLLM bridge returned fallback for main_len="
        << main_len << " extra_len=" << extra_len;

    auto selected = torch::cat(
        {main_dequant.index_select(
             0, main_physical.cpu().reshape({-1}).to(torch::kLong)),
         extra_dequant.index_select(
             0, extra_physical.cpu().reshape({-1}).to(torch::kLong))},
        /*dim=*/0)
                        .to(device_);
    auto logits = torch::matmul(
                      q.to(torch::kFloat32),
                      selected.transpose(0, 1).to(torch::kFloat32)) *
                  scale;
    auto lse = torch::logsumexp(logits, /*dim=*/-1);
    auto expected = torch::matmul(torch::softmax(logits, /*dim=*/-1),
                                  selected.to(torch::kFloat32));
    expected.mul_(torch::sigmoid(lse - sink.view({1, kHeads})).unsqueeze(-1));
    expected = expected.to(torch::kBFloat16);

    auto actual_cpu = actual.to(torch::kFloat32).cpu();
    auto expected_cpu = expected.to(torch::kFloat32).cpu();
    EXPECT_TRUE(torch::allclose(actual_cpu,
                                expected_cpu,
                                /*rtol=*/2.01 / 128,
                                /*atol=*/2e-3))
        << "Mate MODEL1 xLLM bridge mismatch for main_len=" << main_len
        << " extra_len=" << extra_len << " max_abs="
        << (actual_cpu - expected_cpu).abs().max().item<float>();
  }

  auto q_batch = torch::cat({q, q * 0.75}, /*dim=*/0).contiguous();
  std::vector<torch::Tensor> main_physical_rows;
  std::vector<torch::Tensor> extra_physical_rows;
  auto main_logical = torch::arange(512, i32_opts).view({1, -1});
  auto extra_logical = torch::arange(128, i32_opts).view({1, -1});
  for (int64_t sequence = 0; sequence < 2; ++sequence) {
    main_physical_rows.push_back(
        backend::deepseek_v4_logical_to_physical_topk(
            main_logical, main_table, sequence, kBlockSize));
    extra_physical_rows.push_back(
        backend::deepseek_v4_logical_to_physical_topk(
            extra_logical, extra_table, sequence, kBlockSize));
  }
  auto main_physical_batch =
      torch::cat(main_physical_rows, /*dim=*/0).contiguous();
  auto extra_physical_batch =
      torch::cat(extra_physical_rows, /*dim=*/0).contiguous();
  auto actual_batch = backend::deepseek_v4_mate_sparse_attention_decode(
      q_batch,
      main_cache,
      main_physical_batch,
      /*topk_length=*/512,
      extra_cache,
      extra_physical_batch,
      /*extra_topk_length=*/128,
      sink,
      scale);
  c10::musa::device_synchronize();
  ASSERT_TRUE(actual_batch.defined())
      << "Mate MODEL1 xLLM bridge returned fallback for batch=2.";

  std::vector<torch::Tensor> expected_rows;
  for (int64_t batch = 0; batch < 2; ++batch) {
    auto selected = torch::cat(
        {main_dequant.index_select(
             0,
             main_physical_batch.index({batch}).cpu().to(torch::kLong)),
         extra_dequant.index_select(
             0,
             extra_physical_batch.index({batch}).cpu().to(torch::kLong))},
        /*dim=*/0)
                        .to(device_);
    auto q_row = q_batch.slice(/*dim=*/0, batch, batch + 1);
    auto logits = torch::matmul(
                      q_row.to(torch::kFloat32),
                      selected.transpose(0, 1).to(torch::kFloat32)) *
                  scale;
    auto lse = torch::logsumexp(logits, /*dim=*/-1);
    auto expected = torch::matmul(torch::softmax(logits, /*dim=*/-1),
                                  selected.to(torch::kFloat32));
    expected.mul_(
        torch::sigmoid(lse - sink.view({1, kHeads})).unsqueeze(-1));
    expected_rows.push_back(expected.to(torch::kBFloat16));
  }
  auto expected_batch = torch::cat(expected_rows, /*dim=*/0);
  auto actual_batch_cpu = actual_batch.to(torch::kFloat32).cpu();
  auto expected_batch_cpu = expected_batch.to(torch::kFloat32).cpu();
  EXPECT_TRUE(torch::allclose(actual_batch_cpu,
                              expected_batch_cpu,
                              /*rtol=*/2.01 / 128,
                              /*atol=*/2e-3))
      << "Mate MODEL1 xLLM batch=2 bridge mismatch max_abs="
      << (actual_batch_cpu - expected_batch_cpu).abs().max().item<float>();

  // Compact speculative verification has different visible KV lengths for
  // adjacent rows. Exercise the new device-length ABI with the same physical
  // index storage but row lengths {257, 512}/{65, 128}.
  auto dynamic_topk_lengths = torch::tensor({257, 512}, i32_opts);
  auto dynamic_extra_lengths = torch::tensor({65, 128}, i32_opts);
  auto actual_dynamic_batch =
      backend::deepseek_v4_mate_sparse_attention_decode_batched(
          q_batch,
          main_cache,
          main_physical_batch,
          dynamic_topk_lengths,
          extra_cache,
          extra_physical_batch,
          dynamic_extra_lengths,
          sink,
          scale);
  c10::musa::device_synchronize();
  ASSERT_TRUE(actual_dynamic_batch.defined())
      << "Mate MODEL1 dynamic-length batch bridge returned fallback.";
  std::vector<torch::Tensor> expected_dynamic_rows;
  for (int64_t batch = 0; batch < 2; ++batch) {
    const int64_t main_len = batch == 0 ? 257 : 512;
    const int64_t extra_len = batch == 0 ? 65 : 128;
    auto selected = torch::cat(
        {main_dequant.index_select(
             0,
             main_physical_batch.index({batch})
                 .slice(/*dim=*/0, 0, main_len)
                 .cpu()
                 .to(torch::kLong)),
         extra_dequant.index_select(
             0,
             extra_physical_batch.index({batch})
                 .slice(/*dim=*/0, 0, extra_len)
                 .cpu()
                 .to(torch::kLong))},
        /*dim=*/0)
                        .to(device_);
    auto q_row = q_batch.slice(/*dim=*/0, batch, batch + 1);
    auto logits = torch::matmul(
                      q_row.to(torch::kFloat32),
                      selected.transpose(0, 1).to(torch::kFloat32)) *
                  scale;
    auto lse = torch::logsumexp(logits, /*dim=*/-1);
    auto expected = torch::matmul(torch::softmax(logits, /*dim=*/-1),
                                  selected.to(torch::kFloat32));
    expected.mul_(
        torch::sigmoid(lse - sink.view({1, kHeads})).unsqueeze(-1));
    expected_dynamic_rows.push_back(expected.to(torch::kBFloat16));
  }
  auto expected_dynamic_batch = torch::cat(expected_dynamic_rows, /*dim=*/0);
  auto actual_dynamic_batch_cpu = actual_dynamic_batch.to(torch::kFloat32).cpu();
  auto expected_dynamic_batch_cpu =
      expected_dynamic_batch.to(torch::kFloat32).cpu();
  EXPECT_TRUE(torch::allclose(actual_dynamic_batch_cpu,
                              expected_dynamic_batch_cpu,
                              /*rtol=*/2.01 / 128,
                              /*atol=*/2e-3))
      << "Mate MODEL1 dynamic-length batch mismatch max_abs="
      << (actual_dynamic_batch_cpu - expected_dynamic_batch_cpu)
             .abs()
             .max()
             .item<float>();
  unsetenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA");
  unsetenv("XLLM_DSV4_MUSA_MATE_FUSED_DSA_H8");
}

TEST_F(DeepseekV4CacheOpsTest, GateGemvMatchesFp32MatmulAndTopk) {
  constexpr int64_t kTokens = 3;
  constexpr int64_t kHidden = 256;
  constexpr int64_t kExperts = 64;
  constexpr int64_t kTopk = 6;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);

  torch::manual_seed(20260717);
  auto input = (torch::randn({kTokens, kHidden}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weight = (torch::randn({kExperts, kHidden}, f32_opts) * 0.04)
                    .to(torch::kBFloat16)
                    .contiguous();
  auto expected = torch::matmul(
      input.to(torch::kFloat32), weight.to(torch::kFloat32).transpose(0, 1));
  auto actual = backend::deepseek_v4_gate_gemv(input, weight);
  c10::musa::device_synchronize();

  auto expected_cpu = expected.cpu();
  auto actual_cpu = actual.cpu();
  EXPECT_TRUE(torch::allclose(
      expected_cpu, actual_cpu, /*rtol=*/2e-4, /*atol=*/2e-4))
      << "Gate GEMV logits differ from FP32 matmul: max_abs="
      << (expected_cpu - actual_cpu).abs().max().item<float>();

  auto bias = torch::linspace(-0.01, 0.01, kExperts, f32_opts);
  auto expected_scores =
      torch::sqrt(torch::softplus(expected) + 0.0f) + bias;
  auto actual_scores = torch::sqrt(torch::softplus(actual) + 0.0f) + bias;
  auto expected_ids = std::get<1>(expected_scores.topk(kTopk, -1));
  auto actual_ids = std::get<1>(actual_scores.topk(kTopk, -1));
  EXPECT_TRUE(torch::equal(expected_ids.cpu(), actual_ids.cpu()))
      << "Gate GEMV changed selected TopK expert ids.";
}

TEST_F(DeepseekV4CacheOpsTest, WoAM1MatchesTorchMm) {
  constexpr int64_t kInput = 4096;
  constexpr int64_t kOutput = 1024;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260726);
  auto input = (torch::randn({1, 1, kInput}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weight = (torch::randn({1, kOutput, kInput}, f32_opts) * 0.04)
                    .to(torch::kBFloat16)
                    .contiguous();
  auto expected = torch::mm(input.view({1, kInput}),
                            weight.view({kOutput, kInput}).transpose(0, 1))
                      .view({1, 1, kOutput});
  auto actual = backend::deepseek_v4_wo_a_m1(input, weight);
  c10::musa::device_synchronize();
  ASSERT_TRUE(actual.defined());
  auto diff = (actual.to(torch::kFloat32) - expected.to(torch::kFloat32))
                  .abs()
                  .cpu();
  EXPECT_LE(diff.mean().item<float>(), 5e-3f);
  EXPECT_LE(diff.max().item<float>(), 2.0f);

  auto unsupported = backend::deepseek_v4_wo_a_m1(
      input.expand({2, 1, kInput}), weight);
  EXPECT_FALSE(unsupported.defined());
}

TEST_F(DeepseekV4CacheOpsTest, WoAM1PerformanceAB) {
  const char* enabled = std::getenv("XLLM_DSV4_RUN_WO_A_BENCHMARK");
  if (enabled == nullptr || std::string(enabled) != "1") {
    GTEST_SKIP() << "Set XLLM_DSV4_RUN_WO_A_BENCHMARK=1 to run.";
  }
  constexpr int64_t kInput = 4096;
  constexpr int64_t kOutput = 1024;
  constexpr int64_t kWarmup = 20;
  constexpr int64_t kIterations = 200;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260726);
  auto input = (torch::randn({1, 1, kInput}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weight = (torch::randn({1, kOutput, kInput}, f32_opts) * 0.04)
                    .to(torch::kBFloat16)
                    .contiguous();
  auto run_torch = [&]() {
    return torch::mm(input.view({1, kInput}),
                     weight.view({kOutput, kInput}).transpose(0, 1));
  };
  auto run_fused = [&]() {
    return backend::deepseek_v4_wo_a_m1(input, weight);
  };
  torch::Tensor sink;
  for (int64_t i = 0; i < kWarmup; ++i) {
    sink = run_torch();
    sink = run_fused();
  }
  c10::musa::device_synchronize();
  auto measure = [&](auto&& run) {
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      sink = run();
    }
    c10::musa::device_synchronize();
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start)
               .count() /
           static_cast<double>(kIterations);
  };
  const double torch_us = measure(run_torch);
  const double fused_us = measure(run_fused);
  std::cout << "wo_a M=1 K=4096 N=1024 torch_mm_us=" << torch_us
            << " fused_us=" << fused_us
            << " speedup=" << torch_us / fused_us << std::endl;
  EXPECT_LT(fused_us, torch_us);
}

TEST_F(DeepseekV4CacheOpsTest, Fp8BlockwiseLinearMateMatchesDequantReference) {
  const char* ops_root = std::getenv("FLASHINFER_OPS_PATH");
  if (ops_root == nullptr || ops_root[0] == '\0') {
    GTEST_SKIP() << "FLASHINFER_OPS_PATH is required for Mate FP8 test.";
  }
  const std::string gemm_so = std::string(ops_root) + "/gemm_ops/gemm_ops.so";
  if (!std::ifstream(gemm_so).good()) {
    GTEST_SKIP() << "Mate gemm_ops.so is missing: " << gemm_so;
  }

  constexpr int64_t kTokens = 2;
  constexpr int64_t kHidden = 256;
  constexpr int64_t kOutput = 256;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260717);
  auto input = (torch::randn({kTokens, kHidden}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weight = (torch::randn({kOutput, kHidden}, f32_opts) * 0.25)
                    .to(torch::kFloat8_e4m3fn)
                    .contiguous();
  auto weight_scale = torch::full(
      {kOutput / 128, kHidden / 128}, 0.25f, f32_opts);
  auto dequant_weight =
      weight.to(torch::kFloat32).mul(weight_scale.repeat_interleave(128, 0)
                                         .repeat_interleave(128, 1));
  auto expected = torch::matmul(input.to(torch::kFloat32),
                                dequant_weight.transpose(0, 1))
                      .to(torch::kBFloat16);

  auto actual_first = backend::fp8_blockwise_linear(
      input, weight, weight_scale, torch::kBFloat16);
  auto actual_second = backend::fp8_blockwise_linear(
      input, weight, weight_scale, torch::kBFloat16);
  c10::musa::device_synchronize();
  ASSERT_TRUE(actual_first.defined());
  ASSERT_TRUE(actual_second.defined());
  EXPECT_TRUE(torch::allclose(actual_first.cpu(), expected.cpu(),
                              /*rtol=*/0.08, /*atol=*/0.08))
      << "Mate FP8 output differs from dequantized BF16 reference: max_abs="
      << (actual_first.cpu() - expected.cpu()).abs().max().item<float>();
  EXPECT_TRUE(torch::equal(actual_first.cpu(), actual_second.cpu()))
      << "FP8 quant workspace reuse changed the output.";
}

TEST_F(DeepseekV4CacheOpsTest, Fp8BlockwiseLinearPerformanceAB) {
  const char* enabled = std::getenv("XLLM_DSV4_RUN_FP8_LINEAR_BENCHMARK");
  if (enabled == nullptr || std::string(enabled) != "1") {
    GTEST_SKIP() << "Set XLLM_DSV4_RUN_FP8_LINEAR_BENCHMARK=1 to run.";
  }
  const char* ops_root = std::getenv("FLASHINFER_OPS_PATH");
  if (ops_root == nullptr || ops_root[0] == '\0') {
    GTEST_SKIP() << "FLASHINFER_OPS_PATH is required for Mate FP8 test.";
  }
  const std::string gemm_so = std::string(ops_root) + "/gemm_ops/gemm_ops.so";
  if (!std::ifstream(gemm_so).good()) {
    GTEST_SKIP() << "Mate gemm_ops.so is missing: " << gemm_so;
  }

  constexpr int64_t kWarmup = 3;
  constexpr int64_t kIterations = 20;
  const std::vector<std::pair<int64_t, int64_t>> shapes = {
      {1024, 4096},
      {8192, 1024},
      {512, 4096},
      {4096, 2048},
      {4096, 4096},
  };
  const std::vector<int64_t> token_counts = {1, 8, 313};
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  torch::manual_seed(20260717);
  for (const auto& [n, k] : shapes) {
    for (const int64_t m : token_counts) {
      auto input = (torch::randn({m, k}, f32_opts) * 0.25)
                       .to(torch::kBFloat16)
                       .contiguous();
    auto weight = (torch::randn({n, k}, f32_opts) * 0.25)
                      .to(torch::kFloat8_e4m3fn)
                      .contiguous();
    auto weight_scale =
        torch::full({(n + 127) / 128, (k + 127) / 128}, 0.25f, f32_opts);
    auto expanded_scale = weight_scale.repeat_interleave(128, 0)
                              .repeat_interleave(128, 1)
                              .slice(0, 0, n)
                              .slice(1, 0, k);
    auto weight_bf16 =
        weight.to(torch::kFloat32).mul(expanded_scale).to(torch::kBFloat16);
    auto run_bf16 = [&]() {
      return torch::matmul(input, weight_bf16.transpose(0, 1));
    };
    auto run_mate = [&]() {
      return backend::fp8_blockwise_linear(
          input, weight, weight_scale, torch::kBFloat16);
    };
    torch::Tensor sink;
    for (int64_t i = 0; i < kWarmup; ++i) {
      sink = run_bf16();
      sink = run_mate();
    }
    c10::musa::device_synchronize();
    auto measure = [&](auto&& run) {
      const auto start = std::chrono::steady_clock::now();
      for (int64_t i = 0; i < kIterations; ++i) {
        sink = run();
      }
      c10::musa::device_synchronize();
      return std::chrono::duration<double, std::micro>(
                 std::chrono::steady_clock::now() - start)
                 .count() /
             static_cast<double>(kIterations);
    };
    const double bf16_us = measure(run_bf16);
    const double mate_us = measure(run_mate);
    auto expected = run_bf16().to(torch::kFloat32).cpu();
    auto actual = run_mate().to(torch::kFloat32).cpu();
    EXPECT_TRUE(torch::allclose(expected, actual, /*rtol=*/0.10, /*atol=*/0.10))
        << "Mate FP8 output mismatch for N=" << n << " K=" << k
        << " max_abs="
        << (expected - actual).abs().max().cpu().item<float>();
      std::cout << "FP8 Linear M=" << m << " N=" << n << " K=" << k
                << " bf16_us=" << bf16_us << " mate_us=" << mate_us
                << " speedup=" << bf16_us / mate_us << std::endl;
    }
  }
}

TEST_F(DeepseekV4CacheOpsTest, GateGemvPerformanceAB) {
  const char* enabled = std::getenv("XLLM_DSV4_RUN_GATE_GEMV_BENCHMARK");
  if (enabled == nullptr || std::string(enabled) != "1") {
    GTEST_SKIP() << "Set XLLM_DSV4_RUN_GATE_GEMV_BENCHMARK=1 to run.";
  }

  constexpr int64_t kTokens = 1;
  constexpr int64_t kHidden = 4096;
  constexpr int64_t kExperts = 256;
  constexpr int64_t kWarmup = 5;
  constexpr int64_t kIterations = 100;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);

  torch::manual_seed(20260717);
  auto input = (torch::randn({kTokens, kHidden}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto weight = (torch::randn({kExperts, kHidden}, f32_opts) * 0.02)
                    .to(torch::kBFloat16)
                    .contiguous();
  auto weight_fp32 = weight.to(torch::kFloat32).contiguous();

  auto run_torch = [&]() {
    return torch::matmul(input.to(torch::kFloat32),
                         weight_fp32.transpose(0, 1));
  };
  auto run_fused = [&](int32_t threads) {
    const std::string value = std::to_string(threads);
    setenv("XLLM_DSV4_MUSA_GATE_GEMV_THREADS", value.c_str(), 1);
    return backend::deepseek_v4_gate_gemv(input, weight);
  };
  torch::Tensor sink;
  for (int64_t i = 0; i < kWarmup; ++i) {
    sink = run_torch();
    sink = run_fused(64);
    sink = run_fused(128);
    sink = run_fused(256);
  }
  c10::musa::device_synchronize();
  auto measure = [&](auto&& run) {
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      sink = run();
    }
    c10::musa::device_synchronize();
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start)
               .count() /
           static_cast<double>(kIterations);
  };
  const double torch_us = measure(run_torch);
  const double fused64_us = measure([&]() { return run_fused(64); });
  const double fused128_us = measure([&]() { return run_fused(128); });
  const double fused256_us = measure([&]() { return run_fused(256); });
  const double fused_best_us =
      std::min(fused64_us, std::min(fused128_us, fused256_us));
  std::cout << "Gate GEMV T=1 H=4096 E=256 torch_cast_matmul_us="
            << torch_us << " fused64_us=" << fused64_us
            << " fused128_us=" << fused128_us
            << " fused256_us=" << fused256_us
            << " best_speedup=" << torch_us / fused_best_us << std::endl;
  EXPECT_LT(fused_best_us, torch_us);
  unsetenv("XLLM_DSV4_MUSA_GATE_GEMV_THREADS");
}

TEST_F(DeepseekV4CacheOpsTest, Fp4DecodePairDequantMatchesScalarTiled) {
  constexpr int64_t kTokens = 1;
  constexpr int64_t kHidden = 256;
  constexpr int64_t kIntermediate = 128;
  constexpr int64_t kExperts = 4;
  constexpr int64_t kTopk = 4;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i8_opts = torch::TensorOptions().device(device_).dtype(torch::kInt8);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  torch::manual_seed(20260717);
  auto input = (torch::randn({kTokens, kHidden}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto topk_weights = torch::tensor({{0.45f, 0.35f, 0.20f, 0.0f}}, f32_opts);
  auto local_ids = torch::tensor({{0, 2, 3, -1}}, i32_opts);
  auto w13_packed = torch::randint(
      -128, 128, {kExperts, 2 * kIntermediate, kHidden / 2}, i8_opts);
  auto w2_packed = torch::randint(
      -128, 128, {kExperts, kHidden, kIntermediate / 2}, i8_opts);
  auto w13_scale =
      (torch::rand({kExperts, 2 * kIntermediate, kHidden / 32}, f32_opts) *
           0.015f +
       0.001f)
          .contiguous();
  auto w2_scale =
      (torch::rand({kExperts, kHidden, kIntermediate / 32}, f32_opts) *
           0.015f +
       0.001f)
          .contiguous();
  auto undefined = torch::Tensor();

  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND", "internal", 1);
  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_SERIAL", "0", 1);
  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS", "128", 1);
  auto run = [&](bool paired,
                 bool scale_group,
                 bool warp_rows,
                 bool t1_route_loop) {
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT", paired ? "1" : "0", 1);
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP",
           scale_group ? "1" : "0",
           1);
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS", warp_rows ? "1" : "0", 1);
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP",
           t1_route_loop ? "1" : "0",
           1);
    return backend::moe_fp4_grouped_gemm(input,
                                         topk_weights,
                                         undefined,
                                         local_ids,
                                         w13_packed,
                                         w13_scale,
                                         undefined,
                                         w2_packed,
                                         w2_scale,
                                         undefined,
                                         /*swiglu_limit=*/-1.0,
                                         /*num_total_experts=*/256,
                                         /*local_expert_offset=*/0,
                                         kExperts,
                                         /*tile_tokens=*/0,
                                         /*routing_method=*/0,
                                         /*tune_max_tokens=*/0,
                                         /*weights_preformatted=*/false);
  };
  auto scalar = run(false, false, false, false);
  auto paired_tiled = run(true, false, false, false);
  auto scale_group = run(true, true, false, false);
  auto paired_warp = run(true, false, true, false);
  auto t1_route_loop = run(true, false, false, true);
  auto t1_route_loop_scale_group = run(true, true, false, true);
  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV", "1", 1);
  auto sglang_gemv = run(false, false, false, false);
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV");
  auto global_ids = torch::tensor({{10, 12, 13, 3}}, i32_opts);
  auto localized = backend::moe_fp4_grouped_gemm(
      input,
      topk_weights,
      global_ids,
      undefined,
      w13_packed,
      w13_scale,
      undefined,
      w2_packed,
      w2_scale,
      undefined,
      /*swiglu_limit=*/-1.0,
      /*num_total_experts=*/256,
      /*local_expert_offset=*/10,
      kExperts,
      /*tile_tokens=*/0,
      /*routing_method=*/0,
      /*tune_max_tokens=*/0,
      /*weights_preformatted=*/false);
  c10::musa::device_synchronize();

  auto scalar_cpu = scalar.to(torch::kFloat32).cpu();
  auto paired_tiled_cpu = paired_tiled.to(torch::kFloat32).cpu();
  auto scale_group_cpu = scale_group.to(torch::kFloat32).cpu();
  auto paired_warp_cpu = paired_warp.to(torch::kFloat32).cpu();
  EXPECT_TRUE(torch::allclose(
      scalar_cpu, paired_tiled_cpu, /*rtol=*/1.0 / 128, /*atol=*/2e-4))
      << "paired tiled FP4 decode differs from scalar tiled path: max_abs="
      << (scalar_cpu - paired_tiled_cpu).abs().max().item<float>();
  EXPECT_TRUE(torch::allclose(
      scalar_cpu, scale_group_cpu, /*rtol=*/1.0 / 128, /*atol=*/2e-4))
      << "scale-group FP4 decode differs from scalar tiled path: max_abs="
      << (scalar_cpu - scale_group_cpu).abs().max().item<float>();
  EXPECT_TRUE(torch::allclose(
      scalar_cpu, paired_warp_cpu, /*rtol=*/1.0 / 128, /*atol=*/2e-4))
      << "paired warp-row FP4 decode differs from scalar tiled path: max_abs="
      << (scalar_cpu - paired_warp_cpu).abs().max().item<float>();
  EXPECT_TRUE(torch::allclose(
      scalar_cpu,
      t1_route_loop.to(torch::kFloat32).cpu(),
      /*rtol=*/1.0 / 128,
      /*atol=*/2e-4))
      << "T=1 route-loop FP4 decode differs from scalar tiled path: max_abs="
      << (scalar_cpu - t1_route_loop.to(torch::kFloat32).cpu())
             .abs()
             .max()
             .item<float>();
  EXPECT_TRUE(torch::allclose(
      scalar_cpu,
      t1_route_loop_scale_group.to(torch::kFloat32).cpu(),
      /*rtol=*/1.0 / 128,
      /*atol=*/2e-4))
      << "T=1 route-loop scale-group FP4 decode differs from scalar tiled "
         "path: max_abs="
      << (scalar_cpu -
          t1_route_loop_scale_group.to(torch::kFloat32).cpu())
             .abs()
             .max()
             .item<float>();
  EXPECT_TRUE(torch::allclose(
      scalar_cpu,
      sglang_gemv.to(torch::kFloat32).cpu(),
      /*rtol=*/1.0 / 128,
      /*atol=*/2e-4))
      << "SGLang-style FP4 GEMV differs from scalar tiled path: max_abs="
      << (scalar_cpu - sglang_gemv.to(torch::kFloat32).cpu())
                 .abs()
                 .max()
                 .item<float>();
  EXPECT_TRUE(torch::allclose(
      scalar_cpu,
      localized.to(torch::kFloat32).cpu(),
      /*rtol=*/1.0 / 128,
      /*atol=*/2e-4))
      << "fused global-to-local expert ids differ from explicit local ids: "
      << "max_abs="
      << (scalar_cpu - localized.to(torch::kFloat32).cpu())
             .abs()
             .max()
             .item<float>();
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT");
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP");
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS");
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP");
}

TEST_F(DeepseekV4CacheOpsTest, Fp4DequantizeDecodesSignedInt4AndNvFp4) {
  const std::vector<int8_t> packed_values = {
      16, 50, 84, 118, -104, -70, -36, -2,
      16, 50, 84, 118, -104, -70, -36, -2};
  const std::vector<float> signed_int4_values = {
      0.0f, 1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
      -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f,
      0.0f, 1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
      -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f};
  const std::vector<float> nvfp4_values = {
      0.0f, 0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
      0.0f, 0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

  const torch::Tensor packed =
      torch::tensor(packed_values, torch::TensorOptions().dtype(torch::kInt8))
          .reshape({1, 16})
          .to(device_);
  const torch::Tensor scale = torch::ones(
      {1, 1}, torch::TensorOptions().device(device_).dtype(torch::kFloat32));
  const torch::Tensor expected_signed_int4 =
      torch::tensor(signed_int4_values,
                    torch::TensorOptions().dtype(torch::kFloat32))
          .reshape({1, 32});
  const torch::Tensor expected_nvfp4 =
      torch::tensor(nvfp4_values,
                    torch::TensorOptions().dtype(torch::kFloat32))
          .reshape({1, 32});

  const torch::Tensor signed_int4_output = backend::fp4_dequantize(
      packed, scale, /*signed_int4=*/true, torch::kFloat32);
  const torch::Tensor nvfp4_output = backend::fp4_dequantize(
      packed, scale, /*signed_int4=*/false, torch::kFloat32);

  EXPECT_TRUE(torch::equal(signed_int4_output.cpu(), expected_signed_int4));
  EXPECT_TRUE(torch::equal(nvfp4_output.cpu(), expected_nvfp4));
}

TEST_F(DeepseekV4CacheOpsTest, MoeCombineMatchesTorchReference) {
  constexpr int64_t kTokens = 3;
  constexpr int64_t kTopk = 6;
  constexpr int64_t kHidden = 257;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);

  torch::manual_seed(20260723);
  auto gemm2_fp32 =
      torch::randn({kTokens * kTopk, kHidden}, f32_opts).contiguous();
  auto weights = torch::softmax(
                     torch::randn({kTokens, kTopk}, f32_opts), /*dim=*/-1)
                     .contiguous();
  auto reference =
      (gemm2_fp32.view({kTokens, kTopk, kHidden}) * weights.unsqueeze(-1))
          .sum(/*dim=*/1);

  for (const auto dtype : {torch::kFloat32, torch::kBFloat16}) {
    auto gemm2 = gemm2_fp32.to(dtype).contiguous();
    auto output =
        backend::moe_combine_result(gemm2, weights, kTokens, kTopk);
    c10::musa::device_synchronize();
    auto expected = reference.to(dtype).to(torch::kFloat32).cpu();
    auto actual = output.to(torch::kFloat32).cpu();
    const double atol = dtype == torch::kFloat32 ? 1e-5 : 2e-2;
    EXPECT_TRUE(torch::allclose(actual, expected, /*rtol=*/1e-3, atol))
        << "MoE combine mismatch for dtype=" << dtype
        << " max_abs=" << (actual - expected).abs().max().item<float>();
  }
}

TEST_F(DeepseekV4CacheOpsTest, SharedExpertGateMatchesTorchReference) {
  constexpr int64_t kHidden = 4096;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);

  for (const int64_t tokens : {int64_t{1}, int64_t{7}}) {
    torch::manual_seed(20260723 + tokens);
    auto hidden = (torch::randn({tokens, kHidden}, f32_opts) * 0.25)
                      .to(torch::kBFloat16)
                      .contiguous();
    auto gate_weight = (torch::randn({1, kHidden}, f32_opts) * 0.02)
                           .to(torch::kBFloat16)
                           .contiguous();
    auto shared = (torch::randn({tokens, kHidden}, f32_opts) * 0.25)
                      .to(torch::kBFloat16)
                      .contiguous();
    auto routed = (torch::randn({tokens, kHidden}, f32_opts) * 0.25)
                      .to(torch::kBFloat16)
                      .contiguous();
    auto reference =
        routed + shared * torch::sigmoid(torch::matmul(
                              hidden, gate_weight.transpose(0, 1)));
    auto actual = backend::deepseek_v4_shared_expert_gate(
        hidden, gate_weight, shared, routed.clone());
    c10::musa::device_synchronize();

    auto expected_f32 = reference.to(torch::kFloat32).cpu();
    auto actual_f32 = actual.to(torch::kFloat32).cpu();
    EXPECT_TRUE(torch::allclose(
        actual_f32, expected_f32, /*rtol=*/3e-2, /*atol=*/3e-2))
        << "Shared expert gate mismatch for tokens=" << tokens
        << " max_abs="
        << (actual_f32 - expected_f32).abs().max().item<float>();
  }
}

TEST_F(DeepseekV4CacheOpsTest, Fp4DecodePairDequantPerformanceAB) {
  const char* enabled = std::getenv("XLLM_DSV4_RUN_FP4_DECODE_BENCHMARK");
  if (enabled == nullptr || std::string(enabled) != "1") {
    GTEST_SKIP() << "Set XLLM_DSV4_RUN_FP4_DECODE_BENCHMARK=1 to run.";
  }

  constexpr int64_t kTokens = 1;
  constexpr int64_t kHidden = 4096;
  constexpr int64_t kIntermediate = 2048;
  constexpr int64_t kExperts = 4;
  constexpr int64_t kTopk = 6;
  constexpr int64_t kWarmup = 3;
  constexpr int64_t kIterations = 20;
  auto f32_opts =
      torch::TensorOptions().device(device_).dtype(torch::kFloat32);
  auto i8_opts = torch::TensorOptions().device(device_).dtype(torch::kInt8);
  auto i32_opts = torch::TensorOptions().device(device_).dtype(torch::kInt32);

  torch::manual_seed(20260717);
  auto input = (torch::randn({kTokens, kHidden}, f32_opts) * 0.25)
                   .to(torch::kBFloat16)
                   .contiguous();
  auto topk_weights =
      torch::tensor({{0.55f, 0.45f, 0.0f, 0.0f, 0.0f, 0.0f}}, f32_opts);
  auto local_ids = torch::tensor({{0, 3, -1, -1, -1, -1}}, i32_opts);
  auto w13_packed = torch::randint(
      -128, 128, {kExperts, 2 * kIntermediate, kHidden / 2}, i8_opts);
  auto w2_packed = torch::randint(
      -128, 128, {kExperts, kHidden, kIntermediate / 2}, i8_opts);
  auto w13_scale =
      torch::full({kExperts, 2 * kIntermediate, kHidden / 32}, 0.008f,
                  f32_opts);
  auto w2_scale =
      torch::full({kExperts, kHidden, kIntermediate / 32}, 0.008f, f32_opts);
  auto undefined = torch::Tensor();
  auto output = torch::empty_like(input);

  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND", "internal", 1);
  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_SERIAL", "0", 1);
  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS", "128", 1);
  auto run = [&](bool paired, bool scale_group, bool t1_route_loop) {
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT", paired ? "1" : "0", 1);
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP",
           scale_group ? "1" : "0",
           1);
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS", "0", 1);
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP",
           t1_route_loop ? "1" : "0",
           1);
    return backend::moe_fp4_grouped_gemm(input,
                                         topk_weights,
                                         undefined,
                                         local_ids,
                                         w13_packed,
                                         w13_scale,
                                         undefined,
                                         w2_packed,
                                         w2_scale,
                                         undefined,
                                         /*swiglu_limit=*/-1.0,
                                         /*num_total_experts=*/256,
                                         /*local_expert_offset=*/0,
                                         kExperts,
                                         /*tile_tokens=*/0,
                                         /*routing_method=*/0,
                                         /*tune_max_tokens=*/0,
                                         /*weights_preformatted=*/false,
                                         std::nullopt,
                                         output);
  };
  for (int64_t i = 0; i < kWarmup; ++i) {
    run(false, false, false);
    run(true, false, false);
    run(true, true, false);
    run(true, false, true);
  }
  c10::musa::device_synchronize();
  auto measure = [&](bool paired, bool scale_group, bool t1_route_loop) {
    const auto start = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < kIterations; ++i) {
      run(paired, scale_group, t1_route_loop);
    }
    c10::musa::device_synchronize();
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start)
               .count() /
           static_cast<double>(kIterations);
  };
  auto measure_route_loop = [&](int64_t threads, bool scale_group) {
    const std::string threads_string = std::to_string(threads);
    setenv("XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS",
           threads_string.c_str(),
           1);
    for (int64_t i = 0; i < kWarmup; ++i) {
      run(true, scale_group, true);
    }
    c10::musa::device_synchronize();
    return measure(true, scale_group, true);
  };
  const double scalar_ms = measure(false, false, false);
  const double paired_tiled_ms = measure(true, false, false);
  const double scale_group_ms = measure(true, true, false);
  const double t1_route_loop_ms = measure(true, false, true);
  const double t1_route_loop_scale_group_ms =
      measure_route_loop(/*threads=*/128, /*scale_group=*/true);
  const double t1_route_loop_256_ms =
      measure_route_loop(/*threads=*/256, /*scale_group=*/false);
  const double t1_route_loop_scale_group_256_ms =
      measure_route_loop(/*threads=*/256, /*scale_group=*/true);
  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_DECODE_THREADS", "128", 1);
  setenv("XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV", "1", 1);
  const double sglang_gemv_ms = measure(false, false, false);
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_SGLANG_GEMV");
  local_ids.fill_(-1);
  for (int64_t i = 0; i < kWarmup; ++i) {
    run(true, false, false);
    run(true, false, true);
  }
  c10::musa::device_synchronize();
  const double empty_rank_tiled_ms = measure(true, false, false);
  const double empty_rank_route_loop_ms = measure(true, false, true);
  std::cout << "FP4 decode T=1 H=4096 I=2048 local_routes=2 scalar_ms="
            << scalar_ms << " paired_tiled_ms=" << paired_tiled_ms
            << " scale_group_ms=" << scale_group_ms
            << " t1_route_loop_ms=" << t1_route_loop_ms
            << " t1_route_loop_scale_group_ms="
            << t1_route_loop_scale_group_ms
            << " t1_route_loop_256_ms=" << t1_route_loop_256_ms
            << " t1_route_loop_scale_group_256_ms="
            << t1_route_loop_scale_group_256_ms
            << " sglang_gemv_ms=" << sglang_gemv_ms
            << " scalar_to_group_speedup=" << scalar_ms / scale_group_ms
            << " tiled_to_group_speedup=" << paired_tiled_ms / scale_group_ms
            << " tiled_to_route_loop_speedup="
            << paired_tiled_ms / t1_route_loop_ms
            << " scalar_to_sglang_speedup=" << scalar_ms / sglang_gemv_ms
            << std::endl;
  std::cout << "FP4 decode T=1 H=4096 I=2048 local_routes=0 tiled_ms="
            << empty_rank_tiled_ms
            << " route_loop_ms=" << empty_rank_route_loop_ms
            << " speedup=" << empty_rank_tiled_ms / empty_rank_route_loop_ms
            << std::endl;
  EXPECT_LT(paired_tiled_ms, scalar_ms);
  EXPECT_LT(scale_group_ms, paired_tiled_ms);
  EXPECT_LT(t1_route_loop_ms, paired_tiled_ms);
  EXPECT_GT(t1_route_loop_scale_group_ms, 0.0);
  EXPECT_GT(t1_route_loop_256_ms, 0.0);
  EXPECT_GT(t1_route_loop_scale_group_256_ms, 0.0);
  EXPECT_LT(empty_rank_route_loop_ms, empty_rank_tiled_ms);
  EXPECT_LT(sglang_gemv_ms, scalar_ms);
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_PAIR_DEQUANT");
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_SCALE_GROUP");
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_WARP_ROWS");
  unsetenv("XLLM_DSV4_MUSA_GROUPED_FP4_T1_ROUTE_LOOP");
}

}  // namespace
}  // namespace test
}  // namespace xllm::kernel
