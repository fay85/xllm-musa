/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "kernels/mlu/bangc/include/dp_moe_wire.h"

#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "kernels/mlu/bangc/src/dp_moe_wire/launch.h"

namespace xllm::kernel::mlu::bangc {
namespace {

DpWireDType to_wire_dtype(torch::ScalarType st) {
  if (st == torch::kBFloat16) {
    return DpWireDType::BFLOAT16;
  }
  CHECK_EQ(st, torch::kFloat16)
      << "dp_moe_wire supports only BF16/FP16 hidden states";
  return DpWireDType::FLOAT16;
}

DpRankPlan build_rank_plan(const std::vector<int32_t>& row_tokens,
                           int64_t padded_dp_rows,
                           int64_t* total_rows_out) {
  CHECK_GT(row_tokens.size(), 0u);
  CHECK_LE(static_cast<int64_t>(row_tokens.size()), kDpWireMaxRanks)
      << "dp_moe_wire supports at most " << kDpWireMaxRanks << " DP ranks";
  CHECK_GT(padded_dp_rows, 0);
  CHECK_LE(padded_dp_rows, std::numeric_limits<int32_t>::max());

  DpRankPlan plan{};
  plan.num_ranks = static_cast<int32_t>(row_tokens.size());
  plan.padded_dp_rows = static_cast<int32_t>(padded_dp_rows);
  int64_t acc = 0;
  for (int32_t i = 0; i < plan.num_ranks; ++i) {
    CHECK_GE(row_tokens[i], 0);
    CHECK_LE(static_cast<int64_t>(row_tokens[i]), padded_dp_rows);
    plan.row_tokens[i] = row_tokens[i];
    plan.prefix_compact[i] = static_cast<int32_t>(acc);
    acc += row_tokens[i];
  }
  CHECK_LE(acc, std::numeric_limits<int32_t>::max());
  plan.prefix_compact[plan.num_ranks] = static_cast<int32_t>(acc);
  *total_rows_out = acc;
  return plan;
}

}  // namespace

bool dp_moe_wire_supported(const torch::Tensor& hidden_rows,
                           int64_t hidden_size,
                           int64_t topk,
                           int64_t num_dp_ranks) {
  return hidden_rows.defined() && hidden_rows.device().is_privateuseone() &&
         (hidden_rows.scalar_type() == torch::kBFloat16 ||
          hidden_rows.scalar_type() == torch::kFloat16) &&
         hidden_size > 0 && hidden_size % 4 == 0 &&
         hidden_size <= std::numeric_limits<int32_t>::max() / 4 && topk > 0 &&
         topk <= std::numeric_limits<int32_t>::max() / 8 && num_dp_ranks > 0 &&
         num_dp_ranks <= kDpWireMaxRanks;
}

torch::Tensor pack_dp_moe_wire(const torch::Tensor& shard_hidden,
                               const torch::Tensor& reduce_weight,
                               const torch::Tensor& expert_id,
                               const std::optional<torch::Tensor>& input_smooth,
                               int64_t shard_rows,
                               int64_t hidden_size,
                               int64_t topk,
                               bool quantized,
                               const torch::TensorOptions& wire_options) {
  CHECK_GT(shard_rows, 0);
  CHECK_LE(shard_rows, std::numeric_limits<int32_t>::max());
  CHECK_GT(hidden_size, 0);
  CHECK_EQ(hidden_size % 4, 0);
  CHECK_GT(topk, 0);
  const auto hidden_dtype = wire_options.dtype().toScalarType();
  const DpWireDType wire_dtype = to_wire_dtype(hidden_dtype);
  const int64_t elem_bytes =
      hidden_dtype == torch::kBFloat16 ? sizeof(uint16_t) : sizeof(uint16_t);
  const int64_t payload_bytes =
      quantized ? hidden_size + static_cast<int64_t>(sizeof(float))
                : hidden_size * elem_bytes;
  const int64_t hidden_words = (payload_bytes + 3) / 4;
  const int64_t row_words = hidden_words + 2 * topk;
  const int64_t row_bytes = row_words * 4;
  CHECK_LE(row_bytes, std::numeric_limits<int32_t>::max());

  const torch::DeviceGuard guard(wire_options.device());
  torch::Tensor packed = torch::empty({shard_rows, row_words},
                                      wire_options.dtype(torch::kFloat32));

  const int64_t valid_rows =
      shard_hidden.defined() ? shard_hidden.size(0) : int64_t{0};
  CHECK_GE(valid_rows, 0);
  CHECK_LE(valid_rows, shard_rows);

  torch::Tensor hidden_contig;
  torch::Tensor rw_contig;
  torch::Tensor eid_contig;
  torch::Tensor smooth_contig;
  bool eid_is_int64 = false;

  if (valid_rows > 0) {
    CHECK_EQ(shard_hidden.dim(), 2);
    CHECK_EQ(shard_hidden.size(1), hidden_size);
    CHECK_EQ(shard_hidden.scalar_type(), hidden_dtype);
    hidden_contig = shard_hidden.contiguous();

    CHECK(reduce_weight.defined() && reduce_weight.dim() == 2);
    CHECK_EQ(reduce_weight.size(0), valid_rows);
    CHECK_EQ(reduce_weight.size(1), topk);
    CHECK_EQ(reduce_weight.scalar_type(), torch::kFloat32);
    rw_contig = reduce_weight.contiguous();

    CHECK(expert_id.defined() && expert_id.dim() == 2);
    CHECK_EQ(expert_id.size(0), valid_rows);
    CHECK_EQ(expert_id.size(1), topk);
    const auto eid_st = expert_id.scalar_type();
    CHECK(eid_st == torch::kInt32 || eid_st == torch::kInt64)
        << "expert_id must be int32 or int64";
    eid_is_int64 = (eid_st == torch::kInt64);
    eid_contig = expert_id.contiguous();

    if (quantized && input_smooth.has_value() && input_smooth->defined()) {
      CHECK_EQ(input_smooth->dim(), 1);
      CHECK_EQ(input_smooth->size(0), hidden_size);
      CHECK_EQ(input_smooth->scalar_type(), torch::kFloat32);
      smooth_contig = input_smooth->contiguous();
    }
  }

  PackDpWireParams params{};
  params.shard_hidden =
      valid_rows > 0 ? hidden_contig.const_data_ptr() : nullptr;
  params.input_smooth =
      smooth_contig.defined() ? smooth_contig.const_data_ptr<float>() : nullptr;
  params.reduce_weight =
      valid_rows > 0 ? rw_contig.const_data_ptr<float>() : nullptr;
  params.expert_id = valid_rows > 0 ? eid_contig.const_data_ptr() : nullptr;
  params.packed_out = packed.mutable_data_ptr();
  params.shard_rows = static_cast<int32_t>(shard_rows);
  params.valid_rows = static_cast<int32_t>(valid_rows);
  params.hidden_size = static_cast<int32_t>(hidden_size);
  params.topk = static_cast<int32_t>(topk);
  params.hidden_words = static_cast<int32_t>(hidden_words);
  params.row_bytes = static_cast<int32_t>(row_bytes);
  params.quantized = quantized ? 1 : 0;
  params.expert_id_is_int64 = eid_is_int64 ? 1 : 0;

  const cnrtRet_t status =
      launch_pack_dp_moe_wire(wire_dtype, params, torch_mlu::getCurMLUStream());
  CHECK_EQ(status, cnrtSuccess);
  return packed;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
unpack_dp_moe_wire(const torch::Tensor& gathered,
                   const std::vector<int32_t>& row_tokens,
                   int64_t padded_dp_rows,
                   int64_t hidden_size,
                   int64_t topk,
                   bool quantized,
                   torch::ScalarType hidden_dtype) {
  CHECK(gathered.defined() && gathered.dim() == 2);
  CHECK_EQ(gathered.scalar_type(), torch::kFloat32);
  CHECK_GT(hidden_size, 0);
  CHECK_EQ(hidden_size % 4, 0);
  CHECK_GT(topk, 0);
  (void)to_wire_dtype(hidden_dtype);

  int64_t total_rows = 0;
  DpRankPlan plan = build_rank_plan(row_tokens, padded_dp_rows, &total_rows);
  const int64_t expected_gathered_rows =
      static_cast<int64_t>(plan.num_ranks) * padded_dp_rows;
  CHECK_EQ(gathered.size(0), expected_gathered_rows);

  const int64_t hidden_bytes = quantized ? hidden_size : hidden_size * 2;
  const int64_t payload_bytes =
      quantized ? hidden_size + static_cast<int64_t>(sizeof(float))
                : hidden_bytes;
  const int64_t hidden_words = (payload_bytes + 3) / 4;
  const int64_t row_words = hidden_words + 2 * topk;
  CHECK_EQ(gathered.size(1), row_words);

  const torch::DeviceGuard guard(gathered.device());
  auto gathered_contig = gathered.contiguous();
  torch::Tensor hidden_out = torch::empty(
      {total_rows, hidden_size},
      gathered.options().dtype(quantized ? torch::kInt8 : hidden_dtype));
  torch::Tensor scales_out;
  if (quantized) {
    scales_out =
        torch::empty({total_rows}, gathered.options().dtype(torch::kFloat32));
  }
  torch::Tensor weights_out = torch::empty(
      {total_rows, topk}, gathered.options().dtype(torch::kFloat32));
  torch::Tensor expert_ids_out =
      torch::empty({total_rows, topk}, gathered.options().dtype(torch::kInt32));

  if (total_rows == 0) {
    return {hidden_out, scales_out, weights_out, expert_ids_out};
  }

  UnpackDpWireParams params{};
  params.gathered = gathered_contig.const_data_ptr();
  params.hidden_out = hidden_out.mutable_data_ptr();
  params.scales_out =
      quantized ? scales_out.mutable_data_ptr<float>() : nullptr;
  params.weights_out = weights_out.mutable_data_ptr<float>();
  params.expert_ids_out = expert_ids_out.mutable_data_ptr<int32_t>();
  params.plan = plan;
  params.total_rows = static_cast<int32_t>(total_rows);
  params.hidden_bytes = static_cast<int32_t>(hidden_bytes);
  params.hidden_words = static_cast<int32_t>(hidden_words);
  params.topk = static_cast<int32_t>(topk);
  params.row_bytes = static_cast<int32_t>(row_words * 4);
  params.quantized = quantized ? 1 : 0;

  const cnrtRet_t status =
      launch_unpack_dp_moe_wire(params, torch_mlu::getCurMLUStream());
  CHECK_EQ(status, cnrtSuccess);
  return {hidden_out, scales_out, weights_out, expert_ids_out};
}

torch::Tensor scatter_pad_and_add_shared(
    const torch::Tensor& routed_out,
    const std::optional<torch::Tensor>& shared_out,
    const std::vector<int32_t>& row_tokens,
    int64_t padded_dp_rows,
    int64_t shared_row_offset) {
  CHECK(routed_out.defined() && routed_out.dim() == 2);
  const DpWireDType wire_dtype = to_wire_dtype(routed_out.scalar_type());
  const int64_t hidden_size = routed_out.size(1);
  CHECK_GT(hidden_size, 0);
  CHECK_LE(hidden_size, std::numeric_limits<int32_t>::max());

  int64_t total_rows = 0;
  DpRankPlan plan = build_rank_plan(row_tokens, padded_dp_rows, &total_rows);
  CHECK_EQ(routed_out.size(0), total_rows);

  const int64_t gathered_rows =
      static_cast<int64_t>(plan.num_ranks) * padded_dp_rows;
  const torch::DeviceGuard guard(routed_out.device());
  auto routed_contig = routed_out.contiguous();
  torch::Tensor padded_out =
      torch::empty({gathered_rows, hidden_size}, routed_out.options());

  torch::Tensor shared_contig;
  int64_t valid_rows = 0;
  if (shared_out.has_value() && shared_out->defined() &&
      shared_out->size(0) > 0) {
    CHECK_EQ(shared_out->dim(), 2);
    CHECK_EQ(shared_out->size(1), hidden_size);
    CHECK_EQ(shared_out->scalar_type(), routed_out.scalar_type());
    valid_rows = shared_out->size(0);
    CHECK_GE(shared_row_offset, 0);
    CHECK_LE(shared_row_offset + valid_rows, gathered_rows);
    const int64_t sh_dp_rank = shared_row_offset / padded_dp_rows;
    const int64_t sh_in_rank = shared_row_offset % padded_dp_rows;
    CHECK_LT(sh_dp_rank, plan.num_ranks);
    CHECK_LE(sh_in_rank + valid_rows, plan.row_tokens[sh_dp_rank])
        << "shared_out range must fall within a single DP rank's valid rows";
    shared_contig = shared_out->contiguous();
  }

  ScatterPadAddParams params{};
  params.routed_out = routed_contig.const_data_ptr();
  params.shared_out = valid_rows > 0 ? shared_contig.const_data_ptr() : nullptr;
  params.padded_out = padded_out.mutable_data_ptr();
  params.plan = plan;
  params.gathered_rows = gathered_rows;
  params.shared_row_offset = shared_row_offset;
  params.valid_rows = valid_rows;
  params.hidden_size = static_cast<int32_t>(hidden_size);

  const cnrtRet_t status = launch_scatter_pad_and_add_shared(
      wire_dtype, params, torch_mlu::getCurMLUStream());
  CHECK_EQ(status, cnrtSuccess);
  return padded_out;
}

}  // namespace xllm::kernel::mlu::bangc
