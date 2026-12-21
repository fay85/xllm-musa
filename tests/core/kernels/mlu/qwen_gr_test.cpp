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

#include "kernels/mlu/bangc/include/qwen_gr.h"

#include <framework/core/MLUStream.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "kernels/mlu/bangc/include/qwen_flash_next.h"
#include "platform/platform.h"

namespace xllm::kernel::mlu::bangc {
namespace {

enum class Layout { CONTIGUOUS, SLICE, TRANSPOSE, BROADCAST, OFFSET };
enum class Operation { NORM, MIX, WRITE };

struct Inputs {
  torch::Tensor x;
  torch::Tensor scale;
  torch::Tensor logits;
  torch::Tensor sublayer;
  torch::Tensor inject;
};

struct Case {
  int64_t rows;
  int64_t streams;
  int64_t hidden;
  Layout layout;
  bool shared = false;
  double eps = 1e-6;
};

torch::Tensor layout_on_device(const torch::Tensor& cpu, Layout layout) {
  const torch::Device device(Platform::type_torch(), 0);
  if (layout == Layout::SLICE || layout == Layout::OFFSET) {
    auto shape = cpu.sizes().vec();
    shape.back() =
        layout == Layout::SLICE ? shape.back() * 2 : shape.back() + 1;
    auto backing = torch::zeros(shape, cpu.options());
    auto view = layout == Layout::SLICE ? backing.slice(-1, 0, shape.back(), 2)
                                        : backing.slice(-1, 1, shape.back());
    view.copy_(cpu);
    auto transferred = backing.to(device);
    return layout == Layout::SLICE ? transferred.slice(-1, 0, shape.back(), 2)
                                   : transferred.slice(-1, 1, shape.back());
  }
  if (cpu.dim() == 2 && layout == Layout::TRANSPOSE) {
    return cpu.t().contiguous().to(device).t();
  }
  if (cpu.dim() == 2 && layout == Layout::BROADCAST && cpu.size(0) > 0) {
    return cpu.narrow(0, 0, 1).to(device).expand(cpu.sizes());
  }
  return cpu.to(device);
}

Inputs make_inputs(const Case& shape) {
  const auto options = torch::TensorOptions().dtype(torch::kBFloat16);
  const int64_t width = shape.streams * shape.hidden;
  return {
      layout_on_device(torch::randn({shape.rows, width}, options) * 0.5,
                       shape.layout),
      layout_on_device(
          1. + torch::randn({shape.shared ? shape.hidden : width}, options)
                       .to(torch::kFloat32) *
                   0.1,
          shape.layout),
      layout_on_device(torch::randn({shape.rows, width}, options),
                       shape.layout),
      layout_on_device(torch::randn({shape.rows, shape.hidden}, options) * 0.5,
                       shape.layout),
      layout_on_device(
          torch::randn({shape.rows, shape.streams}, options).sigmoid() * 2,
          shape.layout)};
}

Inputs clone_cpu(const Inputs& input) {
  return {input.x.cpu().clone(),
          input.scale.cpu().clone(),
          input.logits.cpu().clone(),
          input.sublayer.cpu().clone(),
          input.inject.cpu().clone()};
}

torch::Tensor reference(const Inputs& input,
                        const Case& shape,
                        Operation operation,
                        bool fp64) {
  const int64_t n = shape.rows;
  const int64_t s = shape.streams;
  const int64_t d = shape.hidden;
  const auto dtype = fp64 ? torch::kFloat64 : torch::kBFloat16;
  if (operation == Operation::NORM) {
    auto x =
        input.x.to(fp64 ? torch::kFloat64 : torch::kFloat32).reshape({n, s, d});
    auto normed = x * torch::rsqrt(x.square().mean(-1, true) + shape.eps);
    auto scale = input.scale.to(fp64 ? torch::kFloat64 : torch::kFloat32);
    auto affine =
        shape.shared ? scale.reshape({1, 1, d}) : scale.reshape({1, s, d});
    return (normed * affine).reshape({n, s * d}).to(dtype);
  }
  if (operation == Operation::MIX) {
    // Torch materializes both BF16 sigmoid and BF16 product before mean.
    auto gate = input.logits.to(dtype).sigmoid();
    auto product = gate * input.x.to(dtype);
    return product.reshape({n, s, d}).mean(1);
  }
  auto product = input.sublayer.to(dtype).unsqueeze(1) *
                 input.inject.to(dtype).unsqueeze(-1);
  return (input.x.to(dtype).reshape({n, s, d}) + product).reshape({n, s * d});
}

torch::Tensor candidate(const Inputs& input,
                        const Case& shape,
                        Operation operation) {
  if (operation == Operation::NORM) {
    return gr_group_norm(input.x, input.scale, shape.streams, shape.eps);
  }
  if (operation == Operation::MIX) {
    return gr_mix(input.x, input.logits, shape.streams);
  }
  return gr_residual_write(
      input.x, input.sublayer, input.inject, shape.streams);
}

struct Metrics {
  double diff1;
  double diff2;
  int64_t above;
  int64_t below;
};

Metrics metrics(const torch::Tensor& golden, const torch::Tensor& value) {
  auto actual = value.cpu().to(torch::kFloat64);
  auto delta = actual - golden;
  auto denominator = torch::where(golden == 0, 1e-9, golden).abs();
  return {
      (delta.abs().sum() / denominator.sum()).item<double>(),
      (delta.square().sum() / denominator.square().sum()).sqrt().item<double>(),
      (actual > golden).sum().item<int64_t>(),
      (actual < golden).sum().item<int64_t>()};
}

void expect_dynamic(const torch::Tensor& golden,
                    const torch::Tensor& baseline,
                    const torch::Tensor& actual) {
  ASSERT_EQ(actual.scalar_type(), torch::kBFloat16);
  ASSERT_TRUE(actual.sizes() == baseline.sizes());
  ASSERT_TRUE(torch::isfinite(actual).all().item<bool>());
  if (actual.numel() == 0) {
    return;
  }
  // Wiki DiffCalculator BF16 floor, fixed alpha and directional-bias rule.
  const Metrics base = metrics(golden, baseline);
  const Metrics result = metrics(golden, actual);
  const double alpha = actual.numel() > 100 ? 10.0 : 100000.0;
  EXPECT_LE(result.diff1, std::max(base.diff1, 1e-4) * alpha);
  EXPECT_LE(result.diff2, std::max(base.diff2, 1e-4) * alpha);
  const bool base_one_sided = (base.above > 0 && base.below == 0) ||
                              (base.below > 0 && base.above == 0);
  EXPECT_TRUE(result.above + result.below < 100 ||
              (result.above > 0 && result.below > 0) || base_one_sided);
}

void expect_inputs_equal(const Inputs& before, const Inputs& after) {
  const auto bit_equal = [](const torch::Tensor& left,
                            const torch::Tensor& right) {
    const auto integer =
        left.scalar_type() == torch::kFloat32 ? torch::kInt32 : torch::kInt16;
    return torch::equal(left.contiguous().view(integer),
                        right.cpu().contiguous().view(integer));
  };
  EXPECT_TRUE(bit_equal(before.x, after.x));
  EXPECT_TRUE(bit_equal(before.scale, after.scale));
  EXPECT_TRUE(bit_equal(before.logits, after.logits));
  EXPECT_TRUE(bit_equal(before.sublayer, after.sublayer));
  EXPECT_TRUE(bit_equal(before.inject, after.inject));
}

TEST(QwenGrTest, NumericalContractPreservesLayoutsAndEmptyDimensions) {
  torch::NoGradGuard no_grad;
  const std::vector<Case> cases = {{0, 4, 33, Layout::CONTIGUOUS},
                                   {1, 4, 2560, Layout::CONTIGUOUS},
                                   {3, 4, 2560, Layout::CONTIGUOUS, true},
                                   {3, 3, 33, Layout::SLICE},
                                   {3, 3, 1, Layout::SLICE},
                                   {3, 1, 33, Layout::SLICE},
                                   {1, 1, 1, Layout::CONTIGUOUS, true},
                                   {3, 3, 127, Layout::TRANSPOSE},
                                   {3, 4, 65, Layout::BROADCAST},
                                   {3, 4, 129, Layout::OFFSET},
                                   {3, 8, 257, Layout::SLICE},
                                   {2, 3, 9216, Layout::SLICE, true},
                                   {3, 8, 9216, Layout::CONTIGUOUS},
                                   {3, 17, 33, Layout::SLICE},
                                   {2, 257, 1, Layout::CONTIGUOUS}};
  for (const int64_t seed : {1234, 2026, 42}) {
    torch::manual_seed(seed);
    for (const Case& shape : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "seed=" << seed << " N=" << shape.rows
                   << " S=" << shape.streams << " D=" << shape.hidden
                   << " layout=" << static_cast<int32_t>(shape.layout));
      Inputs input = make_inputs(shape);
      const Inputs before = clone_cpu(input);
      if (shape.layout == Layout::SLICE) {
        ASSERT_EQ(input.x.stride(1), 2);
        ASSERT_EQ(input.scale.stride(0), 2);
      }
      if (shape.layout == Layout::OFFSET) {
        ASSERT_GT(input.x.storage_offset(), 0);
      }
      for (const Operation operation :
           {Operation::NORM, Operation::MIX, Operation::WRITE}) {
        const auto golden = reference(before, shape, operation, true);
        const auto baseline = reference(input, shape, operation, false);
        expect_dynamic(golden, baseline, candidate(input, shape, operation));
      }
      expect_inputs_equal(before, input);
    }
  }
}

TEST(QwenGrTest, DownInjectMatchesSeparateProjectionsAcrossRowTiles) {
  torch::NoGradGuard no_grad;
  torch::manual_seed(42);
  const auto options = torch::TensorOptions().dtype(torch::kBFloat16);
  const torch::Device device(Platform::type_torch(), 0);
  const auto down = (torch::randn({320, 10240}, options) * 0.02).to(device);
  const auto inject = (torch::randn({4, 10240}, options) * 0.02).to(device);
  const auto packed = pack_gr_down_inject(down, inject);
  ASSERT_TRUE(packed.defined());
  // Empty, single-row, small verification batch, and a partial second tile.
  for (const int64_t rows : {0, 1, 4, 2049}) {
    SCOPED_TRACE(rows);
    const auto x = torch::randn({rows, 10240}, options).to(device);
    const auto [low, a] = gr_down_inject(x, packed);
    const auto expected_low = torch::silu(torch::linear(x, down) / 4);
    const auto expected_a = 2 * torch::sigmoid(torch::linear(x, inject) / 4);
    ASSERT_EQ(low.sizes(), expected_low.sizes());
    ASSERT_EQ(a.sizes(), expected_a.sizes());
    EXPECT_TRUE(
        torch::allclose(low, expected_low, /*rtol=*/0.02, /*atol=*/0.002));
    EXPECT_TRUE(torch::allclose(a, expected_a, /*rtol=*/0.02, /*atol=*/0.002));
  }
}

TEST(QwenGrTest, UpMixPreservesSigmoidAtNegativeTableBoundary) {
  torch::NoGradGuard no_grad;
  const torch::Device device(Platform::type_torch(), 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  const auto up = torch::zeros({10240, 320}, options);
  up.select(1, 0).fill_(-7.75);
  for (const int64_t rows : {1, 65}) {
    SCOPED_TRACE(rows);
    const auto low = torch::zeros({rows, 320}, options);
    low.select(1, 0).fill_(1);
    const auto normed = torch::full({rows, 10240}, 32, options);
    const auto mixed = try_gr_up_mix(low, up, normed, /*streams=*/4);
    const auto expected =
        torch::full({rows, 2560}, -7.75, options).sigmoid() * 32;
    ASSERT_TRUE(mixed.defined());
    EXPECT_TRUE(
        torch::allclose(mixed, expected, /*rtol=*/0.02, /*atol=*/0.002));
  }
}

TEST(QwenGrTest, MixProcessesRowsBeyondOneDimensionalGridLimit) {
  torch::NoGradGuard no_grad;
  const Case shape{65536, 1, 1, Layout::CONTIGUOUS};
  for (const int64_t seed : {1234, 2026, 42}) {
    torch::manual_seed(seed);
    SCOPED_TRACE(::testing::Message() << "seed=" << seed);
    Inputs input = make_inputs(shape);
    const Inputs before = clone_cpu(input);
    const auto golden = reference(before, shape, Operation::MIX, true);
    const auto baseline = reference(input, shape, Operation::MIX, false);
    expect_dynamic(golden, baseline, candidate(input, shape, Operation::MIX));
    expect_inputs_equal(before, input);
  }
}

TEST(QwenGrTest, SmallRuntimeEpsilonRemainsNonzero) {
  torch::NoGradGuard no_grad;
  const Case shape{3, 3, 33, Layout::SLICE, true, 1e-12};
  Inputs input = make_inputs(shape);
  input.x.fill_(1e-8);
  input.scale.fill_(1.);
  const Inputs before = clone_cpu(input);
  const auto actual = candidate(input, shape, Operation::NORM);
  expect_dynamic(reference(before, shape, Operation::NORM, true),
                 reference(input, shape, Operation::NORM, false),
                 actual);
  EXPECT_LT(actual.abs().max().item<float>(), 0.02);
  expect_inputs_equal(before, input);
}

TEST(QwenGrTest, MixMaterializesGateAndProductBeforeStreamMean) {
  torch::NoGradGuard no_grad;
  for (const Case shape : {Case{1, 4, 2560, Layout::CONTIGUOUS},
                           Case{1, 3, 33, Layout::CONTIGUOUS}}) {
    Inputs input = make_inputs(shape);
    input.x.zero_();
    input.logits.zero_();
    input.x.slice(1, 0, shape.hidden).fill_(1.0078125);
    input.x.slice(1, shape.hidden, 2 * shape.hidden).fill_(-1.46875);
    input.logits.slice(1, 0, shape.hidden).fill_(1.);
    const Inputs before = clone_cpu(input);
    const auto golden = reference(before, shape, Operation::MIX, true);
    EXPECT_TRUE((golden > 0).all().item<bool>());
    const auto baseline = reference(input, shape, Operation::MIX, false);
    EXPECT_EQ(baseline.count_nonzero().item<int64_t>(), 0);
    const auto actual = candidate(input, shape, Operation::MIX);
    expect_dynamic(golden, baseline, actual);
    EXPECT_EQ(actual.count_nonzero().item<int64_t>(), 0);
    expect_inputs_equal(before, input);
  }
}

TEST(QwenGrTest, MixPreservesNonzeroNegativeSigmoidTails) {
  torch::NoGradGuard no_grad;
  // Constant streams isolate the sigmoid from cancellation in the mean.
  // S=257 also exercises the bounded-storage scalar-stream fallback.
  for (const Case& shape :
       {Case{3, 4, 128, Layout::CONTIGUOUS}, Case{3, 257, 1, Layout::SLICE}}) {
    Inputs input = make_inputs(shape);
    input.x.fill_(1.);
    for (const double logit : {-100.,
                               -90.,
                               -88.75,
                               -88.5,
                               -80.,
                               -32.,
                               -8.,
                               -7.75,
                               -7.625,
                               0.,
                               8.,
                               90.}) {
      SCOPED_TRACE(::testing::Message()
                   << "S=" << shape.streams << " logit=" << logit);
      input.logits.fill_(logit);
      const auto expected = reference(input, shape, Operation::MIX, false);
      const auto actual = candidate(input, shape, Operation::MIX);
      expect_dynamic(reference(clone_cpu(input), shape, Operation::MIX, true),
                     expected,
                     actual);
      const auto rounded_gate =
          input.logits.sigmoid().slice(1, 0, shape.hidden);
      if (logit == -80.) {
        ASSERT_GT(rounded_gate[0][0].item<float>(), 0.);
      }
      // Every stream has the same materialized BF16 product: its mean must
      // equal that value. TorchMLU's S257/D1 reduction can flush subnormal
      // products to zero, so bitwise equality to its mean would impose an
      // extra restriction beyond the established FP64 dynamic criterion.
      // The pointwise gate still follows TorchMLU, including its overflow
      // behavior at very negative logits; no sigmoid tolerance is relaxed.
      EXPECT_TRUE(torch::equal(rounded_gate.cpu(), actual.cpu()));
    }
  }
}

TEST(QwenGrTest, WriteRoundsProductBeforeResidualAdditionAndZeroGate) {
  torch::NoGradGuard no_grad;
  const Case shape{3, 4, 128, Layout::SLICE};
  Inputs input = make_inputs(shape);
  input.x.fill_(-1.015625);
  input.sublayer.fill_(1.0078125);
  input.inject.fill_(1.0078125);
  const Inputs before = clone_cpu(input);
  auto actual = candidate(input, shape, Operation::WRITE);
  expect_dynamic(reference(before, shape, Operation::WRITE, true),
                 reference(input, shape, Operation::WRITE, false),
                 actual);
  EXPECT_EQ(actual.count_nonzero().item<int64_t>(), 0);
  expect_inputs_equal(before, input);
  input.inject.zero_();
  actual = candidate(input, shape, Operation::WRITE);
  EXPECT_TRUE(torch::equal(actual, input.x));
  input.sublayer.zero_();
  input.inject.fill_(2.);
  actual = candidate(input, shape, Operation::WRITE);
  EXPECT_TRUE(torch::equal(actual, input.x));
}

TEST(QwenGrTest, NondefaultStreamGraphReadsMutableInputsAndScale) {
  torch::NoGradGuard no_grad;
  const Case shape{3, 3, 33, Layout::OFFSET};
  Inputs input = make_inputs(shape);
  torch_mlu::synchronize();
  torch_mlu::mlu::MLUStreamGuard stream_guard(torch_mlu::getStreamFromPool(
      /*isHighPriority=*/false, /*device_index=*/0));
  auto norm = candidate(input, shape, Operation::NORM);
  auto mixed = candidate(input, shape, Operation::MIX);
  auto written = candidate(input, shape, Operation::WRITE);
  torch_mlu::synchronize();
  torch_mlu::MLUGraph graph;
  graph.capture_begin();
  norm = candidate(input, shape, Operation::NORM);
  mixed = candidate(input, shape, Operation::MIX);
  written = candidate(input, shape, Operation::WRITE);
  graph.capture_end();
  auto unrelated = torch::ones({17, 257}, input.x.options());
  const Inputs original = clone_cpu(input);
  for (int64_t stage = 0; stage < 3; ++stage) {
    input.x.copy_(original.x.to(input.x.device()));
    input.logits.copy_(original.logits.to(input.x.device()));
    input.sublayer.copy_(original.sublayer.to(input.x.device()));
    input.inject.copy_(original.inject.to(input.x.device()));
    input.scale.copy_(original.scale.to(input.x.device()));
    if (stage == 0) {
      input.x.mul_(0.5);
      input.logits.fill_(1.);
      input.scale.mul_(-2.);
    }
    if (stage == 1) {
      input.x.zero_();
      input.scale.zero_();
      input.sublayer.zero_();
    }
    const Inputs before = clone_cpu(input);
    graph.replay();
    torch_mlu::synchronize();
    expect_dynamic(reference(before, shape, Operation::NORM, true),
                   reference(input, shape, Operation::NORM, false),
                   norm);
    expect_dynamic(reference(before, shape, Operation::MIX, true),
                   reference(input, shape, Operation::MIX, false),
                   mixed);
    expect_dynamic(reference(before, shape, Operation::WRITE, true),
                   reference(input, shape, Operation::WRITE, false),
                   written);
    expect_inputs_equal(before, input);
  }
  EXPECT_TRUE(torch::equal(unrelated, torch::ones_like(unrelated)));
}

// Full output sizes exercise the real Prefill launch grid. Input storage is
// broadcast deliberately; this is a scheduling identity, not a random-input
// precision or production TMO performance substitute.
TEST(QwenGrTest, RealPrefillGridWritesEveryRowAndFeature) {
  torch::NoGradGuard no_grad;
  constexpr int64_t kRows = 16384;
  constexpr int64_t kStreams = 4;
  constexpr int64_t kHidden = 2560;
  constexpr int64_t kWidth = kStreams * kHidden;
  const torch::Device device(Platform::type_torch(), 0);
  const auto options =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  auto x_scalar = torch::ones({1, 1}, options);
  auto scale_scalar = torch::ones({1}, options.dtype(torch::kFloat32));
  auto logit_scalar = torch::zeros({1, 1}, options);
  auto sublayer_scalar = torch::ones({1, 1}, options);
  auto inject_scalar = torch::ones({1, 1}, options);
  auto x = x_scalar.expand({kRows, kWidth});
  auto scale = scale_scalar.expand({kWidth});
  auto logits = logit_scalar.expand({kRows, kWidth});
  auto sublayer = sublayer_scalar.expand({kRows, kHidden});
  auto inject = inject_scalar.expand({kRows, kStreams});
  ASSERT_EQ(x.size(0), kRows);
  ASSERT_EQ(x.size(1), kWidth);
  ASSERT_EQ(x.numel(), int64_t{167772160});
  ASSERT_EQ(x.stride(0), 0);
  ASSERT_EQ(x.stride(1), 0);
  ASSERT_EQ(scale.stride(0), 0);
  const auto expect_constant =
      [kRows](const torch::Tensor& value, int64_t features, double expected) {
        ASSERT_EQ(value.scalar_type(), torch::kBFloat16);
        ASSERT_EQ(value.dim(), 2);
        ASSERT_EQ(value.size(0), kRows);
        ASSERT_EQ(value.size(1), features);
        ASSERT_EQ(value.numel(), kRows * features);
        ASSERT_TRUE(torch::isfinite(value).all().item<bool>());
        EXPECT_TRUE((value == expected).all().item<bool>());
        EXPECT_TRUE((value[kRows - 1] == expected).all().item<bool>());
      };
  // 1/sqrt(1+1e-6) rounds to exactly 1 in BF16. sigmoid(0)=0.5.
  expect_constant(gr_group_norm(x, scale, kStreams, 1e-6), kWidth, 1.);
  expect_constant(gr_mix(x, logits, kStreams), kHidden, 0.5);
  expect_constant(gr_residual_write(x, sublayer, inject, kStreams), kWidth, 2.);
  EXPECT_EQ(x_scalar.item<float>(), 1.);
  EXPECT_EQ(scale_scalar.item<float>(), 1.);
  EXPECT_EQ(logit_scalar.item<float>(), 0.);
  EXPECT_EQ(sublayer_scalar.item<float>(), 1.);
  EXPECT_EQ(inject_scalar.item<float>(), 1.);

  x_scalar.fill_(-1.);
  scale_scalar.fill_(2.);
  sublayer_scalar.fill_(2.);
  inject_scalar.fill_(0.5);
  // Second independent identities: normalized -1 times scale2 -> -2;
  // mean(-1*sigmoid(0))=-0.5; -1+BF16(2*0.5)=0.
  expect_constant(gr_group_norm(x, scale, kStreams, 1e-6), kWidth, -2.);
  expect_constant(gr_mix(x, logits, kStreams), kHidden, -0.5);
  expect_constant(gr_residual_write(x, sublayer, inject, kStreams), kWidth, 0.);
  EXPECT_EQ(x_scalar.item<float>(), -1.);
  EXPECT_EQ(scale_scalar.item<float>(), 2.);
  EXPECT_EQ(logit_scalar.item<float>(), 0.);
  EXPECT_EQ(sublayer_scalar.item<float>(), 2.);
  EXPECT_EQ(inject_scalar.item<float>(), 0.5);
}

// Supplemental wide address tests initialize/read only logical rows. Compact
// Torch supplies the same math, not a claim that Torch supports the wide
// layout.
void check_wide(Operation operation, int64_t hidden = 33) {
  torch::NoGradGuard no_grad;
  const Case shape{2, 3, hidden, Layout::CONTIGUOUS};
  Inputs input = make_inputs(shape);
  constexpr int64_t kRowStride = (int64_t{1} << 31) + 4096;
  constexpr int64_t kOffset = (int64_t{1} << 31) + 17;
  const Inputs compact = clone_cpu(input);
  auto widen = [kOffset, kRowStride](const torch::Tensor& value) {
    const int64_t width = value.size(1);
    auto backing =
        torch::empty({kOffset + kRowStride + width}, value.options());
    auto view = backing.as_strided({2, width}, {kRowStride, 1}, kOffset);
    for (int64_t row = 0; row < 2; ++row) {
      backing.narrow(0, kOffset + row * kRowStride, width).copy_(value[row]);
    }
    EXPECT_GT(view.storage_offset(), int64_t{1} << 31);
    EXPECT_GT(view.stride(0), int64_t{1} << 31);
    return view;
  };
  input.x = widen(input.x);
  if (operation == Operation::MIX) {
    input.logits = widen(input.logits);
  }
  if (operation == Operation::WRITE) {
    input.sublayer = widen(input.sublayer);
    input.inject = widen(input.inject);
  }
  const auto baseline = reference(compact, shape, operation, false);
  expect_dynamic(reference(compact, shape, operation, true),
                 baseline,
                 candidate(input, shape, operation));
  // Per-row views make byte-address evidence independent of a wide Torch copy.
  for (int64_t row = 0; row < 2; ++row) {
    EXPECT_TRUE(torch::equal(input.x[row].cpu(), compact.x[row]));
    EXPECT_TRUE(torch::equal(input.logits[row].cpu(), compact.logits[row]));
    EXPECT_TRUE(torch::equal(input.sublayer[row].cpu(), compact.sublayer[row]));
    EXPECT_TRUE(torch::equal(input.inject[row].cpu(), compact.inject[row]));
  }
  input.scale.zero_();
  for (int64_t row = 0; row < 2; ++row) {
    input.inject[row].zero_();
    input.x[row].zero_();
  }
  auto zero = candidate(input, shape, operation);
  EXPECT_EQ(zero.count_nonzero().item<int64_t>(), 0);
  for (int64_t row = 0; row < 2; ++row) {
    input.x[row].copy_(compact.x[row].to(input.x.device()));
  }
  input.scale.copy_(compact.scale.to(input.x.device()));
  for (int64_t row = 0; row < 2; ++row) {
    input.inject[row].copy_(compact.inject[row].to(input.x.device()));
  }
  expect_dynamic(reference(compact, shape, operation, true),
                 baseline,
                 candidate(input, shape, operation));
}

TEST(QwenGrTest, WideGroupNormAddressesUseInt64) {
  check_wide(Operation::NORM);
}
TEST(QwenGrTest, WideMixAddressesUseInt64) { check_wide(Operation::MIX); }
TEST(QwenGrTest, WideResidualWriteAddressesUseInt64) {
  check_wide(Operation::WRITE);
}

TEST(QwenGrTest, WideAlignedRowsPreserveAllThreeOperations) {
  for (const Operation operation :
       {Operation::NORM, Operation::MIX, Operation::WRITE}) {
    check_wide(operation, 32);
  }
}

}  // namespace
}  // namespace xllm::kernel::mlu::bangc
