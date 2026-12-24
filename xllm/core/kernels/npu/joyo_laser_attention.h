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

#pragma once

#if defined(USE_NPU)
#include <glog/logging.h>
#include <torch/torch.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/torch_npu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

#include "core/framework/config/dit_config.h"
#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "core/kernels/npu/utils.h"

namespace xllm::joyo_v2 {

inline constexpr double kLaserInputScale = 256.0;
inline constexpr int64_t kLaserMinSequenceLength = 8192;

inline int64_t laser_min_sequence_length() {
  const int64_t rows = DiTConfig::get_instance().dit_laser_min_seq_len();
  return rows > 0 ? rows : kLaserMinSequenceLength;
}

// The generated entry receives contiguous views. In particular, a BSND output
// slice starts at its own data pointer, not at the start of its backing
// storage.
struct LaserDenseTensor {
  const torch::Tensor& view;
};

inline aclTensor* convert_type(const LaserDenseTensor& target) {
  using namespace kernel::npu::aclnn::detail;
  static const auto create =
      get_op_api_func<AclCreateTensorFn>("aclCreateTensor");
  CHECK(create != nullptr);
  const auto& view = target.view;
  TORCH_CHECK(view.is_contiguous(),
              "LaserAttention expects a contiguous BSND view");
  const auto dtype = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(
      view.scalar_type())];
  CHECK_NE(dtype, ACL_DT_UNDEFINED);
  return create(view.sizes().data(),
                view.dim(),
                dtype,
                view.strides().data(),
                /*offset=*/0,
                ACL_FORMAT_ND,
                view.sizes().data(),
                view.dim(),
                view.data_ptr());
}

// The BSND kernel scales QK, pads the sequence and packs V internally.
// Only ring attention needs softmax statistics for the subsequent merge.
inline std::optional<torch::Tensor> laser_bsnd(const torch::Tensor& query,
                                               const torch::Tensor& key,
                                               const torch::Tensor& value,
                                               const torch::Tensor& output,
                                               bool return_lse = false) {
  auto q = query.unsqueeze(0);
  auto k = key.unsqueeze(0);
  auto v = value.unsqueeze(0);
  LaserDenseTensor query_view{q};
  LaserDenseTensor key_view{k};
  LaserDenseTensor value_view{v};
  LaserDenseTensor output_view{output};
  const std::optional<torch::Tensor> no_mask;
  const double scale = 1.0 / std::sqrt(128.0);
  const int64_t heads = query.size(1);
  std::optional<torch::Tensor> lse;
  if (return_lse) {
    const int64_t padded = (query.size(0) + 255) / 256 * 256;
    lse =
        torch::empty({1, heads, padded}, query.options().dtype(torch::kFloat));
  }
  char layout[] = "BSND";
  const double keep_probability = 1.0;
  const int64_t pre_tokens = 2147483647;
  const int64_t next_tokens = 1;
  const bool high_precision = true;
  EXEC_NPU_CMD(aclnnLaserAttention,
               query_view,
               key_view,
               value_view,
               no_mask,
               no_mask,
               no_mask,
               scale,
               heads,
               layout,
               keep_probability,
               pre_tokens,
               next_tokens,
               high_precision,
               lse,
               output_view);
  if (!lse) {
    return std::nullopt;
  }
  // A strided view lets the ring caller place just the valid statistics.
  return lse->squeeze(0).narrow(1, 0, query.size(0)).transpose(0, 1);
}

inline std::optional<torch::Tensor> laser_attention_bsnd_out(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const torch::Tensor& output,
    bool return_lse) {
  TORCH_CHECK(query.dim() == 3 && key.dim() == 3 &&
              key.sizes() == value.sizes());
  TORCH_CHECK(query.size(0) > 0 && key.size(0) > 0 && query.size(1) > 0 &&
              key.size(1) > 0 && query.size(1) % key.size(1) == 0 &&
              query.size(2) == 128 && key.size(2) == 128 &&
              kernel::npu::is_ascend_a3());
  TORCH_CHECK(query.device() == key.device() &&
              query.device() == value.device() &&
              query.scalar_type() == torch::kBFloat16 &&
              key.scalar_type() == query.scalar_type() &&
              value.scalar_type() == query.scalar_type());
  TORCH_CHECK(output.dim() == 4 && output.size(0) == 1 &&
              output.sizes().slice(1) == query.sizes() &&
              output.device() == query.device() &&
              output.scalar_type() == query.scalar_type());
  return laser_bsnd(query, key, value, output, return_lse);
}

// FP16 retains the original BNSD contract and FP32 result.
inline std::tuple<torch::Tensor, torch::Tensor> laser_fp16_bnsd(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    int64_t q_rows,
    int64_t kv_rows,
    bool return_lse) {
  constexpr double input_scale = kLaserInputScale;
  CHECK_EQ(query.dim(), 4);
  CHECK_EQ(key.dim(), 4);
  CHECK_EQ(query.size(0), 1);
  CHECK_EQ(key.size(0), query.size(0));
  CHECK_EQ(query.size(3), 128);
  CHECK_EQ(key.size(3), query.size(3));
  CHECK_GT(query.size(1), 0);
  CHECK_GT(key.size(1), 0);
  CHECK_EQ(query.size(1) % key.size(1), 0);
  CHECK(key.sizes() == value.sizes());
  CHECK_GT(q_rows, 0);
  CHECK_GT(kv_rows, 0);
  CHECK_LE(q_rows, query.size(2));
  CHECK_LE(kv_rows, key.size(2));
  CHECK(query.scalar_type() == torch::kHalf);
  CHECK(key.scalar_type() == query.scalar_type());
  CHECK(value.scalar_type() == query.scalar_type());
  CHECK(query.device() == key.device() && query.device() == value.device());
  auto pad_rows = [](const torch::Tensor& input, int64_t rows) {
    const int64_t padded_rows = ((rows + 255) / 256) * 256;
    auto real = input.narrow(/*dim=*/2, /*start=*/0, /*length=*/rows);
    if (padded_rows == rows) {
      return real.contiguous();
    }
    auto tail = torch::zeros(
        {real.size(0), real.size(1), padded_rows - rows, real.size(3)},
        real.options());
    return torch::cat({real, tail}, /*dim=*/2).contiguous();
  };
  auto q = pad_rows(query / input_scale, q_rows);
  auto k = pad_rows(key / input_scale, kv_rows);
  auto v = pad_rows(value / input_scale, kv_rows);
  const int64_t padded_kv_rows = v.size(2);
  const int64_t pre_tokens =
      padded_kv_rows == kv_rows ? 2147483647 : padded_kv_rows - kv_rows;
  const int64_t next_tokens = 1;
  auto output = torch::empty(q.sizes(), q.options().dtype(torch::kFloat));
  std::optional<torch::Tensor> softmax;
  if (return_lse) {
    softmax = torch::empty({q.size(0), q.size(1), q.size(2)},
                           q.options().dtype(torch::kFloat));
  }
  const std::optional<torch::Tensor> no_mask;
  const double scale = input_scale * input_scale / std::sqrt(128.0);
  const int64_t heads = q.size(1);
  char layout[] = "BNSD";
  const double keep_probability = 1.0;
  const bool high_precision = true;
  EXEC_NPU_CMD(aclnnLaserAttention,
               q,
               k,
               v,
               no_mask,
               no_mask,
               no_mask,
               scale,
               heads,
               layout,
               keep_probability,
               pre_tokens,
               next_tokens,
               high_precision,
               softmax,
               output);
  auto cropped = output.narrow(2, 0, q_rows) * input_scale;
  torch::Tensor lse;
  if (softmax) {
    lse = softmax->narrow(2, 0, q_rows);
  }
  return {cropped, lse};
}

// Packed self-attention can run FA once for all samples. SP all-gather
// provides local queries and full KV, so dispatch those rectangles separately.
inline torch::Tensor laser_attention_tnd(const torch::Tensor& query,
                                         const torch::Tensor& key,
                                         const torch::Tensor& value,
                                         at::IntArrayRef query_ends,
                                         at::OptionalIntArrayRef kv_ends) {
  const bool rectangular = kv_ends.has_value();
  const auto keys = kv_ends.value_or(query_ends);
  TORCH_CHECK(query.dim() == 3 && key.dim() == 3 &&
              key.sizes() == value.sizes());
  TORCH_CHECK(!rectangular || (query.is_contiguous() && key.is_contiguous() &&
                               value.is_contiguous()));
  TORCH_CHECK(query.device() == key.device() && key.device() == value.device());
  TORCH_CHECK(query.scalar_type() == key.scalar_type() &&
              key.scalar_type() == value.scalar_type());
  TORCH_CHECK(query.scalar_type() == torch::kBFloat16 ||
              (rectangular && query.scalar_type() == torch::kHalf));
  TORCH_CHECK(query.size(2) > 0 && query.size(2) == key.size(2) &&
              key.size(1) > 0 && query.size(1) > 0 &&
              query.size(1) % key.size(1) == 0);
  TORCH_CHECK(query_ends.size() >= 2 && query_ends.size() == keys.size() &&
              query_ends.front() == 0 && keys.front() == 0 &&
              query_ends.back() == query.size(0) &&
              keys.back() == key.size(0) &&
              std::is_sorted(query_ends.begin(), query_ends.end()) &&
              std::is_sorted(keys.begin(), keys.end()));
  const bool laser_device = query.size(2) == 128 && kernel::npu::is_ascend_a3();
  auto can_use_laser = [&](int64_t q, int64_t kv) {
    return laser_device && q > 0 && kv >= laser_min_sequence_length();
  };
  // The FP16 variant is served by Laser only, because the fused-attention
  // fallback below is BF16. Every attended segment must pass the Laser
  // limits, so reject the call before any segment is launched.
  const bool fp16 = query.scalar_type() == torch::kHalf;
  if (fp16) {
    for (size_t i = 1; i < keys.size(); ++i) {
      const int64_t q_rows = query_ends[i] - query_ends[i - 1];
      const int64_t kv_rows = keys[i] - keys[i - 1];
      TORCH_CHECK(q_rows == 0 || kv_rows == 0 || can_use_laser(q_rows, kv_rows),
                  "FP16 LaserAttention needs head dimension 128 on "
                  "Ascend910_93 with at least ",
                  laser_min_sequence_length(),
                  " key rows per attended segment; use BF16 for the "
                  "fused-attention fallback");
    }
  }
  const double scale = 1.0 / std::sqrt(static_cast<double>(query.size(2)));
  auto flash = [&](const torch::Tensor& q,
                   const torch::Tensor& k,
                   const torch::Tensor& v,
                   c10::string_view layout,
                   at::OptionalIntArrayRef ends = std::nullopt) {
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16,
                "FA fallback requires BF16");
    return std::get<0>(at_npu::native::custom_ops::npu_fusion_attention(
        q,
        k,
        v,
        q.size(1),
        layout,
        {},
        {},
        {},
        scale,
        1.0,
        /*pre_tockens=*/2147483647,
        /*next_tockens=*/2147483647,
        /*inner_precise=*/0,
        /*prefix=*/std::nullopt,
        ends,
        ends));
  };
  if (!rectangular) {
    bool any_laser = false;
    for (size_t i = 1; i < keys.size(); ++i) {
      const auto rows = keys[i] - keys[i - 1];
      any_laser |= can_use_laser(rows, rows);
    }
    if (!any_laser) {
      return flash(query, key, value, "TND", keys.slice(1));
    }
  }
  TORCH_CHECK(query.size(0) > 0,
              "LaserAttention requires at least one query row");
  TORCH_CHECK(!rectangular || query.size(2) == 128,
              "Rectangular LaserAttention expects head dimension 128");
  // Write packed BF16 segments into their final positions, including CFG.
  auto output = torch::empty(
      query.sizes(),
      query.options().dtype(fp16 ? torch::kFloat : query.scalar_type()));
  for (size_t i = 1; i < keys.size(); ++i) {
    const int64_t q_rows = query_ends[i] - query_ends[i - 1];
    const int64_t kv_rows = keys[i] - keys[i - 1];
    if (q_rows == 0) continue;
    auto dst = output.narrow(0, query_ends[i - 1], q_rows);
    if (kv_rows == 0) {
      dst.zero_();
      continue;
    }
    auto q = query.narrow(0, query_ends[i - 1], q_rows);
    auto k = key.narrow(0, keys[i - 1], kv_rows);
    auto v = value.narrow(0, keys[i - 1], kv_rows);
    if (!fp16 && can_use_laser(q_rows, kv_rows)) {
      laser_bsnd(
          q.contiguous(), k.contiguous(), v.contiguous(), dst.unsqueeze(0));
      continue;
    }
    if (!rectangular) {
      dst.copy_(flash(q, k, v, "TND", at::IntArrayRef(&q_rows, 1)));
      continue;
    }
    q = q.transpose(0, 1).unsqueeze(0).contiguous();
    k = k.transpose(0, 1).unsqueeze(0).contiguous();
    v = v.transpose(0, 1).unsqueeze(0).contiguous();
    auto part = fp16 ? std::get<0>(laser_fp16_bnsd(
                           q, k, v, q_rows, kv_rows, /*return_lse=*/false))
                     : flash(q, k, v, "BNSD");
    dst.copy_(part.squeeze(0).transpose(0, 1));
  }
  return output;
}

inline torch::Tensor laser_attention_tnd_split(const torch::Tensor& query,
                                               const torch::Tensor& key,
                                               const torch::Tensor& value,
                                               at::IntArrayRef query_ends,
                                               at::IntArrayRef kv_ends) {
  return laser_attention_tnd(query, key, value, query_ends, kv_ends);
}

inline std::tuple<torch::Tensor, torch::Tensor> laser_attention_tnd_rect_lse(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value) {
  CHECK_EQ(query.dim(), 3);
  CHECK_EQ(key.dim(), 3);
  CHECK(key.sizes() == value.sizes());
  CHECK(query.is_contiguous() && key.is_contiguous() && value.is_contiguous());
  CHECK(query.size(0) > 0 && key.size(0) >= laser_min_sequence_length() &&
        query.size(2) == 128 && kernel::npu::is_ascend_a3());
  if (query.scalar_type() == torch::kBFloat16) {
    auto output = torch::empty_like(query).unsqueeze(0);
    auto lse = laser_attention_bsnd_out(
        query, key, value, output, /*return_lse=*/true);
    return {output.squeeze(0), lse.value().contiguous()};
  }
  auto q_bnsd = query.transpose(0, 1).unsqueeze(0).contiguous();
  auto k_bnsd = key.transpose(0, 1).unsqueeze(0).contiguous();
  auto v_bnsd = value.transpose(0, 1).unsqueeze(0).contiguous();
  auto [out_bnsd, lse_bns] = laser_fp16_bnsd(
      q_bnsd, k_bnsd, v_bnsd, query.size(0), key.size(0), /*return_lse=*/true);
  auto lse = lse_bns.squeeze(0).transpose(0, 1).contiguous();
  return {out_bnsd.squeeze(0).transpose(0, 1).contiguous(), lse};
}

}  // namespace xllm::joyo_v2
#endif
