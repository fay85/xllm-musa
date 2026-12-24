/* Copyright 2026 The xLLM Authors.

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

#include "kernels/mlu/bangc/include/ple.h"

#include <ATen/DeviceGuard.h>
#include <ATen/MemoryOverlap.h>
#include <cnrt.h>
#include <glog/logging.h>

#include <cstdint>
#include <initializer_list>
#include <limits>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/ple/ple_launchers.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"

namespace xllm::kernel::mlu::bangc {
namespace {
constexpr int64_t kQueries = 4;

int32_t checked_hidden(int64_t hidden, const char* name) {
  CHECK(hidden == 2048 || hidden == 2560)
      << name << " hidden_size must be 2048 or 2560, got " << hidden;
  return static_cast<int32_t>(hidden);
}

int32_t checked_width(int64_t width, const char* name) {
  CHECK(width == 8192 || width == 10240)
      << name << " width must be 8192 or 10240, got " << width;
  return static_cast<int32_t>(width);
}

struct TensorArgument {
  const torch::Tensor* tensor;
  const char* name;
};

int32_t checked_rows(const torch::Tensor& tensor,
                     int64_t columns,
                     const char* name) {
  CHECK(detail::check_tensor(tensor, torch::kBFloat16))
      << name << " must be contiguous BF16 on MLU";
  CHECK_EQ(tensor.dim(), 2) << name << " must be a matrix";
  const int64_t rows = tensor.size(0);
  // The packed projection has a 128-row SRAM tile; every Q4 batch through
  // 32 fits. Larger batches use the generic TMO/BangC path.
  CHECK(rows > 0 && rows <= 128 && rows % kQueries == 0)
      << "Packed PLE requires Q4 and batch between 1 and 32";
  CHECK(tensor.sizes() == torch::IntArrayRef({rows, columns}))
      << name << " has an unexpected shape";
  return static_cast<int32_t>(rows);
}

void check_disjoint(std::initializer_list<TensorArgument> mutated,
                    std::initializer_list<TensorArgument> inputs) {
  for (auto left = mutated.begin(); left != mutated.end(); ++left) {
    for (auto right = left + 1; right != mutated.end(); ++right) {
      CHECK(torch::get_overlap_status(*left->tensor, *right->tensor) ==
            torch::MemOverlapStatus::No)
          << left->name << " must not overlap " << right->name;
    }
    for (const TensorArgument& input : inputs) {
      CHECK(torch::get_overlap_status(*left->tensor, *input.tensor) ==
            torch::MemOverlapStatus::No)
          << left->name << " must not overlap " << input.name;
    }
  }
}

int32_t check_projection_weights(const torch::Tensor& weight,
                                 const torch::Tensor& packed_weight) {
  CHECK(detail::check_tensor(weight, torch::kBFloat16))
      << "weight must have the expected dtype/device and be contiguous";
  CHECK_EQ(weight.dim(), 2) << "weight must be a matrix";
  const int32_t hidden = checked_hidden(weight.size(1), "weight");
  const int64_t n = 5 * static_cast<int64_t>(hidden);
  CHECK(weight.sizes() == torch::IntArrayRef({n, hidden}))
      << "weight has an unexpected shape";
  const torch::Device device = weight.device();
  CHECK(detail::check_tensor(packed_weight, torch::kBFloat16, device))
      << "packed_weight must have the expected dtype/device and be contiguous";
  CHECK(packed_weight.sizes() == torch::IntArrayRef({n, hidden}))
      << "packed_weight has an unexpected shape";
  check_disjoint({{&packed_weight, "packed_weight"}}, {{&weight, "weight"}});
  return hidden;
}

int32_t check_head_weights(const torch::Tensor& key_scale,
                           const torch::Tensor& query_scale,
                           const torch::Tensor& conv_scale,
                           const torch::Tensor& affine_pair) {
  CHECK(detail::check_tensor(key_scale, torch::kFloat32))
      << "key_scale must have the expected dtype/device and be contiguous";
  CHECK_EQ(key_scale.dim(), 1) << "key_scale must be 1D";
  const int32_t width = checked_width(key_scale.size(0), "key_scale");
  const int64_t hidden = width / 4;
  const torch::Device device = key_scale.device();
  CHECK(detail::check_tensor(query_scale, torch::kFloat32, device))
      << "query_scale must have the expected dtype/device and be contiguous";
  CHECK(query_scale.sizes() == torch::IntArrayRef({width}))
      << "query_scale has an unexpected shape";
  CHECK(detail::check_tensor(conv_scale, torch::kFloat32, device))
      << "conv_scale must have the expected dtype/device and be contiguous";
  CHECK(conv_scale.sizes() == torch::IntArrayRef({width}))
      << "conv_scale has an unexpected shape";
  CHECK(detail::check_tensor(affine_pair, torch::kBFloat16, device))
      << "affine_pair must have the expected dtype/device and be contiguous";
  CHECK(affine_pair.sizes() == torch::IntArrayRef({4, 2, hidden}))
      << "affine_pair has an unexpected shape";
  check_disjoint({{&affine_pair, "affine_pair"}},
                 {{&key_scale, "key_scale"},
                  {&query_scale, "query_scale"},
                  {&conv_scale, "conv_scale"}});
  return width;
}

std::pair<int32_t, int32_t> check_projection(const torch::Tensor& embedding,
                                             const torch::Tensor& packed_weight,
                                             const torch::Tensor& kv) {
  CHECK(embedding.defined() && embedding.dim() == 2)
      << "embedding must be a matrix";
  const int32_t hidden = checked_hidden(embedding.size(1), "embedding");
  const int64_t n = 5 * static_cast<int64_t>(hidden);
  const int32_t rows = checked_rows(embedding, hidden, "embedding");
  const torch::Device device = embedding.device();
  CHECK(detail::check_tensor(packed_weight, torch::kBFloat16, device))
      << "packed_weight must have the expected dtype/device and be contiguous";
  CHECK(packed_weight.sizes() == torch::IntArrayRef({n, hidden}))
      << "packed_weight has an unexpected shape";
  CHECK(detail::check_tensor(kv, torch::kBFloat16, device))
      << "kv must have the expected dtype/device and be contiguous";
  CHECK(kv.sizes() == torch::IntArrayRef({rows, n}))
      << "kv has an unexpected shape";
  check_disjoint(
      {{&kv, "kv"}},
      {{&embedding, "embedding"}, {&packed_weight, "packed_weight"}});
  return {rows, hidden};
}

std::pair<int32_t, int32_t> check_head(const torch::Tensor& kv,
                                       const torch::Tensor& hidden,
                                       const torch::Tensor& affine_pair,
                                       const torch::Tensor& values,
                                       const torch::Tensor& normalized) {
  CHECK(detail::check_tensor(affine_pair, torch::kBFloat16))
      << "affine_pair must have the expected dtype/device and be contiguous";
  CHECK_EQ(affine_pair.dim(), 3) << "affine_pair must be 3D";
  const int32_t h = checked_hidden(affine_pair.size(2), "affine_pair");
  const int64_t d = 4 * static_cast<int64_t>(h);
  const int64_t n = 5 * static_cast<int64_t>(h);
  const int32_t rows = checked_rows(kv, n, "kv");
  const torch::Device device = kv.device();
  CHECK(detail::check_tensor(hidden, torch::kBFloat16, device))
      << "hidden must have the expected dtype/device and be contiguous";
  CHECK(hidden.sizes() == torch::IntArrayRef({rows, d}))
      << "hidden has an unexpected shape";
  CHECK(detail::check_tensor(affine_pair, torch::kBFloat16, device))
      << "affine_pair must have the expected dtype/device and be contiguous";
  CHECK(affine_pair.sizes() == torch::IntArrayRef({4, 2, h}))
      << "affine_pair has an unexpected shape";
  CHECK(detail::check_tensor(values, torch::kBFloat16, device))
      << "values must have the expected dtype/device and be contiguous";
  CHECK(values.sizes() == torch::IntArrayRef({rows, d}))
      << "values has an unexpected shape";
  CHECK(detail::check_tensor(normalized, torch::kBFloat16, device))
      << "normalized must have the expected dtype/device and be contiguous";
  CHECK(normalized.sizes() == torch::IntArrayRef({rows, d}))
      << "normalized has an unexpected shape";
  check_disjoint(
      {{&values, "values"}, {&normalized, "normalized"}},
      {{&kv, "kv"}, {&hidden, "hidden"}, {&affine_pair, "affine_pair"}});
  return {rows, h};
}

std::pair<int32_t, int32_t> check_tail(const torch::Tensor& values,
                                       const torch::Tensor& normalized,
                                       const torch::Tensor& history,
                                       const torch::Tensor& taps,
                                       const torch::Tensor& hidden,
                                       const torch::Tensor& output) {
  CHECK(values.defined() && values.dim() == 2) << "values must be a matrix";
  const int32_t d = checked_width(values.size(1), "values");
  const int32_t rows = checked_rows(values, d, "values");
  const torch::Device device = values.device();
  CHECK(detail::check_tensor(normalized, torch::kBFloat16, device))
      << "normalized must have the expected dtype/device and be contiguous";
  CHECK(normalized.sizes() == torch::IntArrayRef({rows, d}))
      << "normalized has an unexpected shape";
  CHECK(detail::check_tensor(history, torch::kBFloat16, device))
      << "history must have the expected dtype/device and be contiguous";
  CHECK(history.sizes() == torch::IntArrayRef({rows / kQueries, 13, d}))
      << "history has an unexpected shape";
  CHECK(detail::check_tensor(taps, torch::kFloat32, device))
      << "taps must have the expected dtype/device and be contiguous";
  CHECK(taps.sizes() == torch::IntArrayRef({4, d}))
      << "taps has an unexpected shape";
  CHECK(detail::check_tensor(hidden, torch::kBFloat16, device))
      << "hidden must have the expected dtype/device and be contiguous";
  CHECK(hidden.sizes() == torch::IntArrayRef({rows, d}))
      << "hidden has an unexpected shape";
  CHECK(detail::check_tensor(output, torch::kBFloat16, device))
      << "output must have the expected dtype/device and be contiguous";
  CHECK(output.sizes() == torch::IntArrayRef({rows, d}))
      << "output has an unexpected shape";
  check_disjoint({{&history, "history"}, {&output, "output"}},
                 {{&values, "values"},
                  {&normalized, "normalized"},
                  {&taps, "taps"},
                  {&hidden, "hidden"}});
  return {rows, d};
}
}  // namespace

void ple_pack_projection_out(const torch::Tensor& weight,
                             torch::Tensor& packed_weight) {
  const int32_t hidden = check_projection_weights(weight, packed_weight);
  const torch::DeviceGuard guard(weight.device());
  CHECK(launch_pack_projection_bf16(torch_mlu::getCurMLUStream(),
                                    weight.data_ptr(),
                                    packed_weight.data_ptr(),
                                    hidden));
}

void ple_prepare_head_out(const torch::Tensor& key_scale,
                          const torch::Tensor& query_scale,
                          const torch::Tensor& conv_scale,
                          torch::Tensor& affine_pair) {
  const int32_t width =
      check_head_weights(key_scale, query_scale, conv_scale, affine_pair);
  const torch::DeviceGuard guard(key_scale.device());
  launch_prepare_head_scale_packed_hc(torch_mlu::getCurMLUStream(),
                                      key_scale.data_ptr(),
                                      query_scale.data_ptr(),
                                      conv_scale.data_ptr(),
                                      affine_pair.data_ptr(),
                                      width);
}

void ple_prepare_weights_out(const torch::Tensor& weight,
                             const torch::Tensor& key_scale,
                             const torch::Tensor& query_scale,
                             const torch::Tensor& conv_scale,
                             torch::Tensor& packed_weight,
                             torch::Tensor& affine_pair) {
  const int32_t hidden = check_projection_weights(weight, packed_weight);
  const int32_t width =
      check_head_weights(key_scale, query_scale, conv_scale, affine_pair);
  CHECK_EQ(width, 4 * hidden) << "PLE weight hidden sizes must match";
  CHECK(weight.device() == key_scale.device())
      << "All PLE weights must share one MLU device";
  check_disjoint(
      {{&packed_weight, "packed_weight"}, {&affine_pair, "affine_pair"}},
      {{&weight, "weight"},
       {&key_scale, "key_scale"},
       {&query_scale, "query_scale"},
       {&conv_scale, "conv_scale"}});
  const torch::DeviceGuard guard(weight.device());
  const cnrtQueue_t queue = torch_mlu::getCurMLUStream();
  CHECK(launch_pack_projection_bf16(
      queue, weight.data_ptr(), packed_weight.data_ptr(), hidden));
  launch_prepare_head_scale_packed_hc(queue,
                                      key_scale.data_ptr(),
                                      query_scale.data_ptr(),
                                      conv_scale.data_ptr(),
                                      affine_pair.data_ptr(),
                                      width);
}

void ple_head_out(const torch::Tensor& kv,
                  const torch::Tensor& hidden,
                  const torch::Tensor& affine_pair,
                  torch::Tensor& values,
                  torch::Tensor& normalized) {
  const auto [rows, h] =
      check_head(kv, hidden, affine_pair, values, normalized);
  const torch::DeviceGuard guard(kv.device());
  CHECK(launch_head_prepared_packed_hc(torch_mlu::getCurMLUStream(),
                                       kv.data_ptr(),
                                       hidden.data_ptr(),
                                       affine_pair.data_ptr(),
                                       values.data_ptr(),
                                       normalized.data_ptr(),
                                       rows,
                                       h));
}

void ple_forward_out(const torch::Tensor& embedding,
                     const torch::Tensor& hidden,
                     const torch::Tensor& packed_weight,
                     const torch::Tensor& affine_pair,
                     const torch::Tensor& taps,
                     torch::Tensor& history,
                     torch::Tensor& kv,
                     torch::Tensor& values,
                     torch::Tensor& normalized,
                     torch::Tensor& output) {
  const auto [rows, h] = check_projection(embedding, packed_weight, kv);
  const auto [head_rows, head_h] =
      check_head(kv, hidden, affine_pair, values, normalized);
  const auto [tail_rows, tail_width] =
      check_tail(values, normalized, history, taps, hidden, output);
  CHECK_EQ(rows, head_rows);
  CHECK_EQ(rows, tail_rows);
  CHECK_EQ(h, head_h);
  CHECK_EQ(4 * h, tail_width);
  check_disjoint({{&history, "history"},
                  {&kv, "kv"},
                  {&values, "values"},
                  {&normalized, "normalized"},
                  {&output, "output"}},
                 {{&embedding, "embedding"},
                  {&hidden, "hidden"},
                  {&packed_weight, "packed_weight"},
                  {&affine_pair, "affine_pair"},
                  {&taps, "taps"}});
  const torch::DeviceGuard guard(embedding.device());
  const cnrtQueue_t queue = torch_mlu::getCurMLUStream();
  CHECK(launch_projection_packed_bf16(queue,
                                      embedding.data_ptr(),
                                      packed_weight.data_ptr(),
                                      kv.data_ptr(),
                                      rows,
                                      h));
  CHECK(launch_head_prepared_packed_hc(queue,
                                       kv.data_ptr(),
                                       hidden.data_ptr(),
                                       affine_pair.data_ptr(),
                                       values.data_ptr(),
                                       normalized.data_ptr(),
                                       rows,
                                       h));
  CHECK(launch_tail(queue,
                    values.data_ptr(),
                    normalized.data_ptr(),
                    history.data_ptr(),
                    taps.data_ptr(),
                    hidden.data_ptr(),
                    output.data_ptr(),
                    rows / static_cast<int32_t>(kQueries),
                    tail_width));
}

namespace {
constexpr int64_t kHidden = 2560;
constexpr int64_t kWidth = 4 * kHidden;
constexpr int64_t kHistory = 9;

void check_general_tensor(const torch::Tensor& tensor,
                          torch::IntArrayRef shape,
                          torch::ScalarType dtype,
                          const torch::Device& device) {
  CHECK(tensor.defined());
  CHECK(tensor.device() == device);
  CHECK(tensor.device().is_privateuseone());
  CHECK(tensor.layout() == torch::kStrided);
  CHECK(tensor.scalar_type() == dtype);
  CHECK(tensor.sizes().equals(shape))
      << "Expected " << shape << ", received " << tensor.sizes();
  CHECK(tensor.is_contiguous());
  CHECK(!tensor.is_conj() && !tensor.is_neg());
}

void check_general_disjoint(
    std::initializer_list<const torch::Tensor*> outputs,
    std::initializer_list<const torch::Tensor*> inputs) {
  for (auto left = outputs.begin(); left != outputs.end(); ++left) {
    for (auto right = left + 1; right != outputs.end(); ++right) {
      CHECK(torch::get_overlap_status(**left, **right) ==
            torch::MemOverlapStatus::No);
    }
    for (const torch::Tensor* input : inputs) {
      CHECK(torch::get_overlap_status(**left, *input) ==
            torch::MemOverlapStatus::No);
    }
  }
}
}  // namespace

void ple_head_general_out(const torch::Tensor& key,
                          const torch::Tensor& value,
                          const torch::Tensor& hidden,
                          const torch::Tensor& key_scale,
                          const torch::Tensor& query_scale,
                          const torch::Tensor& conv_scale,
                          torch::Tensor& values,
                          torch::Tensor& normalized) {
  CHECK(key.defined());
  CHECK_EQ(key.dim(), 2);
  CHECK(value.defined());
  CHECK_EQ(value.dim(), 2);
  const int64_t rows = key.size(0);
  CHECK_GT(rows, 0);
  const int32_t hidden_size = checked_hidden(value.size(1), "value");
  const int64_t width = 4 * static_cast<int64_t>(hidden_size);
  const torch::Device device = key.device();
  check_general_tensor(key, {rows, width}, torch::kBFloat16, device);
  check_general_tensor(value, {rows, hidden_size}, torch::kBFloat16, device);
  check_general_tensor(hidden, {rows, width}, torch::kBFloat16, device);
  check_general_tensor(key_scale, {width}, torch::kFloat32, device);
  check_general_tensor(query_scale, {width}, torch::kFloat32, device);
  check_general_tensor(conv_scale, {width}, torch::kFloat32, device);
  check_general_tensor(values, {rows, width}, torch::kFloat32, device);
  check_general_tensor(normalized, {rows, width}, torch::kFloat32, device);
  check_general_disjoint(
      {&values, &normalized},
      {&key, &value, &hidden, &key_scale, &query_scale, &conv_scale});
  const torch::DeviceGuard guard(device);
  CHECK(launch_head_separate(torch_mlu::getCurMLUStream(),
                             key.data_ptr(),
                             value.data_ptr(),
                             hidden.data_ptr(),
                             key_scale.data_ptr(),
                             query_scale.data_ptr(),
                             conv_scale.data_ptr(),
                             values.data_ptr(),
                             normalized.data_ptr(),
                             rows,
                             hidden_size));
}

void ple_tail_general_out(const torch::Tensor& values,
                          const torch::Tensor& normalized,
                          torch::Tensor& history,
                          const torch::Tensor& taps,
                          const torch::Tensor& hidden,
                          torch::Tensor& output) {
  CHECK(history.defined());
  CHECK_EQ(history.dim(), 3);
  const int64_t batch = history.size(0);
  const int64_t queries = history.size(1) - kHistory;
  const int32_t width = checked_width(history.size(2), "history");
  CHECK_GT(batch, 0);
  CHECK_GT(queries, 0);
  CHECK_LE(batch, std::numeric_limits<int32_t>::max());
  CHECK_LE(queries, std::numeric_limits<int32_t>::max());
  const int64_t rows = batch * queries;
  const torch::Device device = history.device();
  check_general_tensor(
      history, {batch, kHistory + queries, width}, torch::kBFloat16, device);
  check_general_tensor(values, {rows, width}, torch::kFloat32, device);
  check_general_tensor(normalized, {rows, width}, torch::kFloat32, device);
  check_general_tensor(taps, {4, width}, torch::kFloat32, device);
  check_general_tensor(hidden, {rows, width}, torch::kBFloat16, device);
  check_general_tensor(output, {rows, width}, torch::kBFloat16, device);
  check_general_disjoint({&history, &output},
                         {&values, &normalized, &taps, &hidden});
  const torch::DeviceGuard guard(device);
  CHECK(launch_tail_general(torch_mlu::getCurMLUStream(),
                            values.data_ptr(),
                            normalized.data_ptr(),
                            history.data_ptr(),
                            taps.data_ptr(),
                            hidden.data_ptr(),
                            output.data_ptr(),
                            static_cast<int32_t>(batch),
                            static_cast<int32_t>(queries),
                            width));
}

namespace {
constexpr int64_t kDecodeWidth = 8192;
constexpr int64_t kMaxDecodeBatch = 128;

bool supports_ple_union8(torch::Device device) {
  if (!device.is_privateuseone()) {
    return false;
  }
  const int32_t ordinal = device.index();
  if (ordinal < 0) {
    return false;
  }
  int32_t clusters = 0;
  int32_t cores = 0;
  return cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, ordinal) ==
             cnrtSuccess &&
         cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, ordinal) ==
             cnrtSuccess &&
         clusters >= 8 && cores == 4;
}

bool supports_history_batch(const torch::Tensor& history,
                            const torch::Tensor& conv,
                            const torch::Tensor& tokens,
                            const torch::Tensor& lengths,
                            int64_t batch) {
  if (batch < 2 || batch > kMaxDecodeBatch ||
      !detail::check_tensor(history, torch::kBFloat16) || history.dim() != 3 ||
      history.size(0) != batch || history.size(1) != kHistory + 1) {
    return false;
  }
  const int64_t width = history.size(2);
  const torch::Device device = history.device();
  if ((width != kDecodeWidth && width != kWidth) ||
      !detail::check_tensor(tokens, torch::kLong, device) ||
      tokens.dim() != 3) {
    return false;
  }
  const int64_t capacity = tokens.size(0);
  return capacity > 0 && capacity <= 16384 &&
         tokens.sizes() == torch::IntArrayRef({capacity, 1, 2}) &&
         detail::check_tensor(conv, torch::kBFloat16, device) &&
         conv.sizes() == torch::IntArrayRef({capacity, 1, kHistory, width}) &&
         detail::check_tensor(lengths, torch::kLong, device) &&
         lengths.sizes() == torch::IntArrayRef({capacity, 1}) &&
         supports_ple_union8(device);
}
}  // namespace

torch::Tensor try_ple_prepare_decode(const torch::Tensor& conv,
                                     const torch::Tensor& tokens,
                                     const torch::Tensor& lengths,
                                     torch::Tensor& history,
                                     const std::vector<int32_t>& sources) {
  const int64_t batch = sources.size();
  if (!supports_history_batch(history, conv, tokens, lengths, batch)) {
    return {};
  }
  check_general_disjoint({&history}, {&conv, &tokens, &lengths});
  const torch::DeviceGuard guard(history.device());
  torch::Tensor meta = torch::empty({batch * 3}, tokens.options());
  if (!launch_ple_prepare_q1(torch_mlu::getCurMLUStream(),
                             conv.data_ptr(),
                             tokens.data_ptr<int64_t>(),
                             lengths.data_ptr<int64_t>(),
                             history.data_ptr(),
                             meta.data_ptr<int64_t>(),
                             sources.data(),
                             static_cast<int32_t>(batch),
                             static_cast<int32_t>(history.size(2)),
                             static_cast<int32_t>(tokens.size(0)))) {
    return {};
  }
  return meta;
}

bool try_ple_commit_decode(const torch::Tensor& history,
                           const torch::Tensor& current,
                           torch::Tensor& conv,
                           torch::Tensor& tokens,
                           torch::Tensor& lengths,
                           const std::vector<int32_t>& slots,
                           const std::vector<int32_t>& sources,
                           const std::vector<int32_t>& totals) {
  const int64_t batch = slots.size();
  if (sources.size() != slots.size() || totals.size() != slots.size() ||
      !supports_history_batch(history, conv, tokens, lengths, batch) ||
      !detail::check_tensor(current, torch::kLong, history.device()) ||
      current.sizes() != torch::IntArrayRef({batch})) {
    return false;
  }
  check_general_disjoint({&conv, &tokens, &lengths}, {&history, &current});
  const torch::DeviceGuard guard(history.device());
  return launch_ple_commit_q1(torch_mlu::getCurMLUStream(),
                              history.data_ptr(),
                              current.data_ptr<int64_t>(),
                              conv.data_ptr(),
                              tokens.data_ptr<int64_t>(),
                              lengths.data_ptr<int64_t>(),
                              slots.data(),
                              sources.data(),
                              totals.data(),
                              static_cast<int32_t>(batch),
                              static_cast<int32_t>(history.size(2)),
                              static_cast<int32_t>(tokens.size(0)));
}

bool try_ple_update_decode(const torch::Tensor& values,
                           const torch::Tensor& normalized,
                           torch::Tensor& history,
                           const torch::Tensor& weights,
                           const torch::Tensor& hidden,
                           torch::Tensor& output) {
  if (!detail::check_tensor(hidden, torch::kBFloat16) || hidden.dim() != 2) {
    return false;
  }
  const int64_t width = hidden.size(1);
  if (width != kDecodeWidth && width != kWidth) {
    return false;
  }
  const int64_t batch = hidden.size(0);
  const torch::Device device = hidden.device();
  if (batch < 1 || batch > kMaxDecodeBatch ||
      !detail::check_tensor(history, torch::kBFloat16, device) ||
      history.sizes() != torch::IntArrayRef({batch, kHistory + 1, width}) ||
      !detail::check_tensor(weights, torch::kFloat32, device) ||
      weights.sizes() != torch::IntArrayRef({4, width}) ||
      !supports_ple_union8(device)) {
    return false;
  }
  for (const torch::Tensor* tensor :
       {&values, &normalized, static_cast<const torch::Tensor*>(&output)}) {
    if (!detail::check_tensor(*tensor, torch::kBFloat16, device) ||
        tensor->sizes() != hidden.sizes()) {
      return false;
    }
  }
  check_general_disjoint({&history, &output},
                         {&values, &normalized, &weights, &hidden});
  const torch::DeviceGuard guard(device);
  return launch_ple_update_q1(torch_mlu::getCurMLUStream(),
                              values.data_ptr(),
                              normalized.data_ptr(),
                              history.data_ptr(),
                              weights.data_ptr<float>(),
                              hidden.data_ptr(),
                              output.data_ptr(),
                              static_cast<uint32_t>(batch),
                              static_cast<int32_t>(width));
}

}  // namespace xllm::kernel::mlu::bangc
