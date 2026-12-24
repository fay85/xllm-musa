/* Copyright 2025-2026 The xLLM Authors.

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

#include "layers/mlu/dense_mlp.h"

#include <framework/core/MLUStream.h>
#include <framework/core/device.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>

#include "framework/lora/lora_context.h"
#include "framework/model/model_args.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/parallel_state/parallel_state.h"
#include "framework/quant_args.h"
#include "framework/state_dict/state_dict.h"
#include "kernels/mlu/bangc/include/clamp_swiglu.h"
#include "kernels/mlu/mlu_ops_api.h"
#include "layers/common/activation.h"
#include "layers/common/linear.h"
#include "layers/mlu/tests_utils.h"
#include "platform/device.h"
#include "platform/platform.h"

namespace xllm {
namespace layer {

class DenseMLPTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (Platform::device_count() == 0) {
      GTEST_SKIP() << "Accelerator device is required";
    }
    quant_args_ = test::create_default_quant_args();
    options_ = torch::TensorOptions()
                   .dtype(torch::kBFloat16)
                   .device(Platform::type_torch(), 0)
                   .requires_grad(false);
    parallel_args_ = test::create_default_parallel_args(mock_process_group_);
  }

  std::unordered_map<std::string, torch::Tensor> create_default_test_weights(
      int64_t hidden_size,
      int64_t intermediate_size) {
    auto gate_up_weight =
        torch::full({intermediate_size * 2, hidden_size}, 5.0f, options_);
    auto down_weight =
        torch::full({hidden_size, intermediate_size}, 3.0f, options_);
    auto gate_up_qweight = gate_up_weight.to(torch::kInt8);
    auto down_qweight = down_weight.to(torch::kInt8);
    auto gate_up_scale = torch::full({intermediate_size},
                                     0.1f,
                                     torch::TensorOptions()
                                         .dtype(torch::kFloat32)
                                         .device(options_.device()));
    auto up_scale = torch::full({intermediate_size},
                                0.1f,
                                torch::TensorOptions()
                                    .dtype(torch::kFloat32)
                                    .device(options_.device()));
    auto down_scale = torch::full({hidden_size},
                                  0.1f,
                                  torch::TensorOptions()
                                      .dtype(torch::kFloat32)
                                      .device(options_.device()));
    auto gate_up_smooth = torch::full({hidden_size},
                                      0.05f,
                                      torch::TensorOptions()
                                          .dtype(torch::kFloat32)
                                          .device(options_.device()));
    auto up_smooth = torch::full({hidden_size},
                                 0.05f,
                                 torch::TensorOptions()
                                     .dtype(torch::kFloat32)
                                     .device(options_.device()));
    auto down_smooth = torch::full({intermediate_size},
                                   0.05f,
                                   torch::TensorOptions()
                                       .dtype(torch::kFloat32)
                                       .device(options_.device()));
    std::unordered_map<std::string, torch::Tensor> weight_dict;
    weight_dict["gate_proj.qweight"] =
        gate_up_qweight.slice(0, 0, intermediate_size);
    weight_dict["gate_proj.per_channel_scale"] = gate_up_scale;
    weight_dict["gate_proj.smooth"] = gate_up_smooth;
    weight_dict["up_proj.qweight"] =
        gate_up_qweight.slice(0, intermediate_size, intermediate_size * 2);
    weight_dict["up_proj.per_channel_scale"] = up_scale;
    weight_dict["up_proj.smooth"] = up_smooth;
    weight_dict["down_proj.qweight"] = down_qweight;
    weight_dict["down_proj.per_channel_scale"] = down_scale;
    weight_dict["down_proj.smooth"] = down_smooth;

    return weight_dict;
  }
  MluDenseMLP create_mlp(int64_t hidden_size, int64_t intermediate_size) {
    return MluDenseMLP(MluDenseMLPImpl(hidden_size,
                                       intermediate_size,
                                       /*is_gated=*/true,
                                       /*has_bias=*/false,
                                       /*hidden_act=*/"silu",
                                       /*enable_result_reduction=*/true,
                                       quant_args_,
                                       parallel_args_.tp_group_,
                                       options_));
  }

#if defined(USE_MLU)
  void verify_shared_expert(const QuantArgs& quant, bool down_smooth) {
    constexpr int64_t kHidden = 128;
    constexpr int64_t kIntermediate = 2304;
    constexpr double kLimit = 2.25;
    const bool smoothquant = quant.quant_method() == kQuantMethodSmoothquant;
    const bool quantized = !quant.quant_method().empty();
    MluDenseMLP mlp(kHidden,
                    kIntermediate,
                    /*is_gated=*/true,
                    /*has_bias=*/false,
                    "silu",
                    /*enable_result_reduction=*/false,
                    quant,
                    parallel_args_.tp_group_,
                    options_,
                    "",
                    kLimit,
                    /*apply_fc1_sequence_parallel=*/false,
                    /*shared_expert=*/true);
    std::unordered_map<std::string, torch::Tensor> weights;
    for (const std::string name : {"gate_proj.", "up_proj.", "down_proj."}) {
      const bool down = name == "down_proj.";
      const int64_t in = down ? kIntermediate : kHidden;
      const int64_t out = down ? kHidden : kIntermediate;
      weights[name + (smoothquant ? "qweight" : "weight")] =
          torch::full({out, in},
                      name == "up_proj." ? -1 : 1,
                      quantized ? options_.dtype(torch::kInt8) : options_);
      if (quantized) {
        auto scale = torch::ones({out}, options_.dtype(torch::kFloat32));
        weights[name + (smoothquant ? "per_channel_scale" : "weight_scale")] =
            smoothquant ? scale : scale.reshape({out, 1});
      }
      if (down ? down_smooth : smoothquant || quant.preserve_smooth()) {
        weights[name + "smooth"] = torch::full(
            {in}, down ? 0.5 : 1.0, options_.dtype(torch::kFloat32));
      }
    }
    mlp->load_state_dict(StateDict(std::move(weights)));
    mlp->verify_loaded_weights("shared_expert.");
    const auto values = torch::tensor({-0.0625f, 0.0625f, 0.0f});
    const auto input =
        values.reshape({3, 1}).expand({3, kHidden}).to(options_).contiguous();
    const auto gate = values * kHidden;
    const auto expected =
        (torch::silu(gate.clamp_max(kLimit)) * (-gate).clamp(-kLimit, kLimit) *
         kIntermediate * (down_smooth ? 0.5 : 1.0))
            .reshape({3, 1})
            .expand({3, kHidden});
    const auto actual = mlp->forward(input).cpu().to(torch::kFloat32);
    EXPECT_TRUE(
        torch::allclose(actual, expected, /*rtol=*/0.01, /*atol=*/0.01));
  }
#endif

  QuantArgs quant_args_;
  ParallelArgs parallel_args_{0, 1, nullptr};
  torch::TensorOptions options_;
  std::unique_ptr<xllm::ProcessGroup> mock_process_group_;
};

#if defined(USE_MLU)
TEST_F(DenseMLPTest, OrdinaryClampedActivationPreservesBfloat16Rounding) {
  torch::InferenceMode inference;
  torch::manual_seed(42);
  auto input = (12 * torch::randn({128, 4608})).to(options_);
  const auto parts = input.to(torch::kFloat32).chunk(2, -1);
  const auto expected =
      (torch::silu(parts[0].clamp_max(10)) * parts[1].clamp(-10, 10))
          .to(torch::kBFloat16);
  Activation activation("silu", /*is_gated=*/true, /*swiglu_limit=*/10.0);
  torch::Tensor actual;
  activation->forward(input, actual);
  EXPECT_TRUE(torch::equal(actual, expected));
}

TEST_F(DenseMLPTest, SharedExpertBfloat16ClampsBothProjections) {
  verify_shared_expert(QuantArgs(), /*down_smooth=*/false);
}

TEST_F(DenseMLPTest, SharedExpertCompressedDynamicW8A8ClampsBothProjections) {
  QuantArgs quant;
  quant.quant_method() = "compressed-tensors";
  quant.bits() = 8;
  quant.is_sym() = true;
  quant.is_compressed_tensors_w8a8_dynamic() = true;
  verify_shared_expert(quant, /*down_smooth=*/false);
}

TEST_F(DenseMLPTest, CompressedSharedExpertWithPreservedSmooth) {
  QuantArgs quant;
  quant.quant_method() = "compressed-tensors";
  quant.bits() = 8;
  quant.is_sym() = true;
  quant.is_compressed_tensors_w8a8_dynamic() = true;
  quant.preserve_smooth() = true;
  verify_shared_expert(quant, /*down_smooth=*/true);
}

TEST_F(DenseMLPTest, SharedExpertSmoothQuantHonorsModelLimit) {
  verify_shared_expert(quant_args_, /*down_smooth=*/true);
}

TEST_F(DenseMLPTest, SmoothQuantSharedExpertWithoutDownSmooth) {
  verify_shared_expert(quant_args_, /*down_smooth=*/false);
}

TEST_F(DenseMLPTest, CompressedW8A8SharedExpertWeightsRequiresSmooth) {
  constexpr int64_t kHidden = 128;
  constexpr int64_t kIntermediate = 256;
  for (const bool with_smooth : {false, true}) {
    SCOPED_TRACE(with_smooth ? "with_smooth" : "without_smooth");
    QuantArgs quant;
    quant.quant_method() = "compressed-tensors";
    quant.bits() = 8;
    quant.is_sym() = true;
    quant.is_compressed_tensors_w8a8_dynamic() = true;
    quant.preserve_smooth() = with_smooth;
    MluDenseMLP mlp(kHidden,
                    kIntermediate,
                    /*is_gated=*/true,
                    /*has_bias=*/false,
                    "silu",
                    /*enable_result_reduction=*/false,
                    quant,
                    parallel_args_.tp_group_,
                    options_,
                    "",
                    /*swiglu_limit=*/0.0,
                    /*apply_fc1_sequence_parallel=*/false,
                    /*shared_expert=*/true);
    std::unordered_map<std::string, torch::Tensor> weights;
    for (const std::pair<const char*, float>& spec :
         {std::pair{"gate_proj.", 0.25f},
          std::pair{"up_proj.", 0.5f},
          std::pair{"down_proj.", 0.75f}}) {
      const std::string name(spec.first);
      const bool down = name == "down_proj.";
      const int64_t in = down ? kIntermediate : kHidden;
      const int64_t out = down ? kHidden : kIntermediate;
      weights[name + "weight"] =
          torch::ones({out, in}, options_.dtype(torch::kInt8));
      weights[name + "weight_scale"] =
          torch::full({out, 1}, spec.second, options_.dtype(torch::kFloat32));
      if (with_smooth) {
        weights[name + "smooth"] =
            torch::ones({in}, options_.dtype(torch::kFloat32));
      }
    }
    mlp->load_state_dict(StateDict(std::move(weights)));
    const auto packed = mlp->shared_expert_weights(/*quantized=*/true);
    EXPECT_EQ(packed.has_value(), with_smooth);
    if (with_smooth) {
      ASSERT_TRUE(packed.has_value());
      EXPECT_TRUE(packed->input_smooth.has_value());
      EXPECT_TRUE(packed->act_smooth.has_value());
      ASSERT_TRUE(packed->gate_up_scale.has_value());
      ASSERT_TRUE(packed->down_scale.has_value());
      EXPECT_EQ(packed->gate_up_scale->sizes(),
                torch::IntArrayRef({2 * kIntermediate}));
      EXPECT_EQ(packed->down_scale->sizes(), torch::IntArrayRef({kHidden}));
      EXPECT_NEAR(packed->gate_up_scale->cpu()[0].item<float>(), 0.25f, 1e-6f);
      EXPECT_NEAR(packed->gate_up_scale->cpu()[kIntermediate].item<float>(),
                  0.5f,
                  1e-6f);
      EXPECT_NEAR(packed->down_scale->cpu()[0].item<float>(), 0.75f, 1e-6f);
      // Active LoRA adapters must bypass fused shared_expert_weights.
      const std::vector<uint64_t> adapter_ids = {1};
      const std::vector<int32_t> seq_lens = {1};
      LoRAContextFrame frame;
      frame.adapter_ids = &adapter_ids;
      frame.q_seq_lens_vec = &seq_lens;
      LoRAScope scope(std::move(frame));
      EXPECT_FALSE(mlp->shared_expert_weights(/*quantized=*/true).has_value());
    }
  }
}
#endif

TEST_F(DenseMLPTest, Bfloat16LoadStateDictTest) {
  constexpr int64_t kHidden = 128;
  constexpr int64_t kIntermediate = 256;
  MluDenseMLP mlp(kHidden,
                  kIntermediate,
                  true,
                  false,
                  "silu",
                  true,
                  QuantArgs(),
                  parallel_args_.tp_group_,
                  options_);
  const auto gate = torch::full({kIntermediate, kHidden}, 0.01f, options_);
  const auto up = torch::full({kIntermediate, kHidden}, 0.02f, options_);
  const auto down = torch::full({kHidden, kIntermediate}, 0.03f, options_);
  mlp->load_state_dict(StateDict({{"gate_proj.weight", gate},
                                  {"up_proj.weight", up},
                                  {"down_proj.weight", down}}));
  auto input = torch::ones({2, kHidden}, options_);
  const auto actual = mlp->forward(input);
  const auto x = input.cpu().to(torch::kFloat32);
  const auto g = torch::matmul(x, gate.cpu().to(torch::kFloat32).t())
                     .to(torch::kBFloat16)
                     .to(torch::kFloat32);
  const auto u = torch::matmul(x, up.cpu().to(torch::kFloat32).t())
                     .to(torch::kBFloat16)
                     .to(torch::kFloat32);
  const auto activated = (torch::silu(g) * u).to(torch::kBFloat16);
  const auto expected = torch::matmul(activated.to(torch::kFloat32),
                                      down.cpu().to(torch::kFloat32).t())
                            .to(torch::kBFloat16);
  test::verify_tensor_close(actual.cpu(), expected, 1e-2, 1e-3);
}

#if defined(USE_CUDA)
TEST_F(DenseMLPTest, Fp8IgnoredDownProjLoadsAsUnquantized) {
  QuantArgs fp8_quant_args;
  fp8_quant_args.quant_method() = kQuantMethodFp8;
  fp8_quant_args.bits() = 8;
  fp8_quant_args.activation_dynamic() = false;
  fp8_quant_args.ignored_modules() = {"model.layers.1.mlp.down_proj"};

  const int64_t hidden_size = 16;
  const int64_t intermediate_size = 32;
  auto mlp = MluDenseMLP(MluDenseMLPImpl(hidden_size,
                                         intermediate_size,
                                         /*is_gated=*/true,
                                         /*has_bias=*/false,
                                         /*hidden_act=*/"silu",
                                         /*enable_result_reduction=*/true,
                                         fp8_quant_args,
                                         parallel_args_.tp_group_,
                                         options_,
                                         "model.layers.1.mlp"));

  std::unordered_map<std::string, torch::Tensor> weight_dict;
  auto fp8_weight_options = options_.dtype(torch::kFloat8_e4m3fn);
  auto scale_options = options_.dtype(torch::kFloat32);

  weight_dict["gate_proj.weight"] =
      torch::zeros({intermediate_size, hidden_size}, fp8_weight_options);
  weight_dict["gate_proj.weight_scale"] = torch::ones({1}, scale_options);
  weight_dict["gate_proj.input_scale"] = torch::ones({1}, scale_options);

  weight_dict["up_proj.weight"] =
      torch::zeros({intermediate_size, hidden_size}, fp8_weight_options);
  weight_dict["up_proj.weight_scale"] = torch::ones({1}, scale_options);
  weight_dict["up_proj.input_scale"] = torch::ones({1}, scale_options);

  weight_dict["down_proj.weight"] =
      torch::zeros({hidden_size, intermediate_size}, options_);

  StateDict state_dict(weight_dict);
  mlp->load_state_dict(state_dict);

  const auto params = mlp->named_parameters(/*recurse=*/true);
  EXPECT_TRUE(params.contains("gate_up_proj.weight_scale"));
  EXPECT_TRUE(params.contains("gate_up_proj.input_scale"));
  EXPECT_TRUE(params.contains("down_proj.weight"));
  EXPECT_FALSE(params.contains("down_proj.weight_scale"));
  EXPECT_FALSE(params.contains("down_proj.input_scale"));
}
#endif

TEST_F(DenseMLPTest, ClampSwiGluProductionPaths) {
  torch::InferenceMode inference;
  const torch::DeviceGuard guard(options_.device());
  constexpr int64_t kWidth = 257;
  auto input = torch::linspace(-20.0, 20.0, 3 * 2 * kWidth)
                   .reshape({3, 2 * kWidth})
                   .to(options_);
  input[0].narrow(0, 0, 6).copy_(
      torch::tensor({-10.0625, -10.0, -9.9375, 9.9375, 10.0, 10.0625})
          .to(options_));
  input[0].narrow(0, kWidth, 6).copy_(input[0].narrow(0, 0, 6));
  ASSERT_TRUE(kernel::mlu::bangc::clamp_swiglu_supported(input, 10.0));
  Activation activation("silu", /*is_gated=*/true, /*swiglu_limit=*/10.0);
  torch::Tensor actual;
  activation->forward(input, actual);
  EXPECT_TRUE(
      torch::equal(actual, kernel::mlu::bangc::clamp_swiglu(input, 10.0)));
  torch_mlu::synchronize();
  const auto reference = [](const torch::Tensor& values,
                            torch::ScalarType compute_dtype) {
    const auto halves = values.to(compute_dtype).chunk(2, -1);
    return torch::silu(halves[0].clamp_max(10.0)) *
           halves[1].clamp(-10.0, 10.0);
  };

  {
    SCOPED_TRACE("noncontiguous input uses the FP32 fallback");
    auto strided = torch::linspace(-20.0, 20.0, 48)
                       .reshape({2, 3, 8})
                       .to(options_)
                       .transpose(0, 1);
    auto cpu = strided.cpu();
    const auto expected = reference(cpu, torch::kFloat32).to(torch::kBFloat16);
    ASSERT_FALSE(kernel::mlu::bangc::clamp_swiglu_supported(strided, 10.0));
    Activation fallback("swiglu", /*is_gated=*/true, /*swiglu_limit=*/10.0);
    fallback->forward(strided, actual);
    EXPECT_EQ(actual.device(), strided.device());
    EXPECT_TRUE(torch::equal(actual.cpu(), expected));
    EXPECT_TRUE(torch::equal(strided.cpu(), cpu));
    fallback->forward(cpu, actual);
    EXPECT_TRUE(torch::equal(actual, expected));
  }

  const auto stream = torch_mlu::getStreamFromPool(false, 0);
  torch_mlu::mlu::MLUStreamGuard stream_guard(stream);
  torch_mlu::MLUGraph graph;
  graph.capture_begin();
  activation->forward(input, actual);
  auto consumed = actual + 1.0;
  graph.capture_end();
  for (int32_t step = 0; step < 3; ++step) {
    SCOPED_TRACE(step);
    if (step != 0) {
      input.mul_(0.75);
    }
    const auto before = input.clone();
    graph.replay();
    stream.synchronize();
    const auto input_cpu = input.cpu();
    const auto baseline =
        reference(input_cpu, torch::kFloat32).to(torch::kBFloat16);
    const auto oracle = reference(input_cpu, torch::kFloat64);
    const double baseline_error =
        (baseline.to(torch::kFloat64) - oracle).abs().max().item<double>();
    const double actual_error =
        (actual.cpu().to(torch::kFloat64) - oracle).abs().max().item<double>();
    EXPECT_LE(actual_error, std::max(baseline_error, 1e-4) * 10.0);
    EXPECT_TRUE(torch::equal(consumed.cpu(), (actual + 1.0).cpu()));
    EXPECT_EQ(actual.sizes(), torch::IntArrayRef({3, kWidth}));
    EXPECT_EQ(actual.scalar_type(), torch::kBFloat16);
    EXPECT_NE(actual.data_ptr(), input.data_ptr());
    EXPECT_TRUE(torch::equal(before.cpu(), input_cpu));
  }
}

TEST_F(DenseMLPTest, ClampSwiGluRejectsMoeBiasAndExpertParams) {
  const torch::DeviceGuard guard(options_.device());
  auto input = torch::linspace(-4.0, 4.0, 32).reshape({2, 16}).to(options_);
  auto bias = torch::ones({2, 16}, options_);
  auto cusum = torch::tensor(
      {0, 1, 2},
      torch::TensorOptions().dtype(torch::kInt32).device(options_.device()));
  torch::Tensor output;

  EXPECT_DEATH(kernel::mlu::active(input,
                                   output,
                                   bias,
                                   cusum,
                                   "silu",
                                   /*is_gated=*/true,
                                   /*start_expert_id=*/0,
                                   /*expert_size=*/2,
                                   /*swiglu_limit=*/10.0),
               "does not support MoE bias or expert selection");
  EXPECT_DEATH(kernel::mlu::active(input,
                                   output,
                                   bias,
                                   std::nullopt,
                                   "silu",
                                   /*is_gated=*/true,
                                   /*start_expert_id=*/0,
                                   /*expert_size=*/0,
                                   /*swiglu_limit=*/10.0),
               "does not support MoE bias or expert selection");
  EXPECT_DEATH(kernel::mlu::active(input,
                                   output,
                                   std::nullopt,
                                   cusum,
                                   "swiglu",
                                   /*is_gated=*/true,
                                   /*start_expert_id=*/0,
                                   /*expert_size=*/0,
                                   /*swiglu_limit=*/10.0),
               "does not support MoE bias or expert selection");
  EXPECT_DEATH(kernel::mlu::active(input,
                                   output,
                                   std::nullopt,
                                   std::nullopt,
                                   "silu",
                                   /*is_gated=*/true,
                                   /*start_expert_id=*/1,
                                   /*expert_size=*/0,
                                   /*swiglu_limit=*/10.0),
               "does not support MoE bias or expert selection");

  // Clamped SwiGLU without MoE bias or expert params continues to work.
  kernel::mlu::active(input,
                      output,
                      std::nullopt,
                      std::nullopt,
                      "silu",
                      /*is_gated=*/true,
                      /*start_expert_id=*/0,
                      /*expert_size=*/0,
                      /*swiglu_limit=*/10.0);
  torch_mlu::synchronize();
  EXPECT_TRUE(
      torch::equal(output, kernel::mlu::bangc::clamp_swiglu(input, 10.0)));
}

TEST_F(DenseMLPTest, SmoothquantPrecisionVerificationTest) {
  constexpr int64_t kHidden = 128;
  constexpr int64_t kIntermediate = 256;
  auto mlp = create_mlp(kHidden, kIntermediate);
  mlp->load_state_dict(
      StateDict(create_default_test_weights(kHidden, kIntermediate)));
  auto input = torch::full({2, kHidden}, 0.5f, options_);
  const auto actual = mlp->forward(input);
  const auto gate = torch::tensor(kHidden * 0.5f * 0.05f * 5.0f * 0.1f)
                        .to(torch::kBFloat16)
                        .to(torch::kFloat32);
  const float activated =
      (torch::silu(gate) * gate).to(torch::kBFloat16).item<float>();
  const float value = kIntermediate * activated * 0.05f * 3.0f * 0.1f;
  const auto expected = torch::full({2, kHidden}, value, torch::kBFloat16);
  test::verify_tensor_close(actual.cpu(), expected, 1e-2, 1e-3);
}

}  // namespace layer
}  // namespace xllm
