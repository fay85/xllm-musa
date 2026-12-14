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

#include <framework/core/MLUStream.h>
#include <framework/core/stream_guard.h>
#include <framework/graphs/MLUGraph.h>
#include <gtest/gtest.h>
#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "kernels/mlu/mlu_ops_api.h"
#include "util/tensor_helper.h"

namespace xllm::kernel::mlu::bangc {
namespace {

torch::Device mlu_device() {
  return torch::Device(torch::kPrivateUse1, /*index=*/0);
}

torch::TensorOptions mlu_opts(torch::ScalarType dtype) {
  return torch::TensorOptions().device(mlu_device()).dtype(dtype);
}

// Reference implementation matching the original SparseMoEBlock ATen pack
// chain.
torch::Tensor ref_pack_dp_moe_wire(
    const torch::Tensor& shard_hidden,
    const torch::Tensor& reduce_weight,
    const torch::Tensor& expert_id,
    const std::optional<torch::Tensor>& input_smooth,
    int64_t shard_rows,
    int64_t hidden_size,
    int64_t topk,
    bool quantized,
    const torch::TensorOptions& wire_options) {
  const auto hidden_dtype = wire_options.dtype().toScalarType();
  const int64_t elem_bytes =
      hidden_dtype == torch::kBFloat16 ? sizeof(uint16_t) : sizeof(uint16_t);
  const int64_t payload_bytes =
      quantized ? hidden_size + static_cast<int64_t>(sizeof(float))
                : hidden_size * elem_bytes;
  const int64_t hidden_words = (payload_bytes + 3) / 4;
  torch::Tensor packed = torch::zeros({shard_rows, hidden_words + 2 * topk},
                                      wire_options.dtype(torch::kFloat32));
  const int64_t valid_rows =
      shard_hidden.defined() ? shard_hidden.size(0) : int64_t{0};
  if (valid_rows > 0) {
    torch::Tensor valid_packed = packed.narrow(0, 0, valid_rows);
    if (quantized) {
      auto [q, scales] = kernel::mlu::scaled_quantize(
          shard_hidden,
          input_smooth.has_value() ? *input_smooth : torch::Tensor());
      auto dst_i8 = view_as_dtype(valid_packed, torch::kInt8);
      dst_i8.narrow(1, 0, hidden_size).copy_(q);
      dst_i8.narrow(1, hidden_size, sizeof(float))
          .copy_(view_as_dtype(scales.reshape({valid_rows, 1}), torch::kInt8));
    } else {
      view_as_dtype(valid_packed, torch::kInt8)
          .narrow(1, 0, payload_bytes)
          .copy_(view_as_dtype(shard_hidden.contiguous(), torch::kInt8));
    }
    valid_packed.narrow(1, hidden_words, topk).copy_(reduce_weight);
    valid_packed.narrow(1, hidden_words + topk, topk)
        .copy_(view_as_dtype(expert_id.to(torch::kInt32).contiguous(),
                             torch::kFloat32));
  }
  return packed;
}

// Reference matching the original SparseMoEBlock ATen unpack chain.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
ref_unpack_dp_moe_wire(const torch::Tensor& gathered,
                       const std::vector<int32_t>& row_tokens,
                       int64_t padded_dp_rows,
                       int64_t hidden_size,
                       int64_t topk,
                       bool quantized,
                       torch::ScalarType hidden_dtype) {
  const int64_t payload_bytes =
      quantized ? hidden_size + static_cast<int64_t>(sizeof(float))
                : hidden_size * 2;
  const int64_t hidden_words = (payload_bytes + 3) / 4;
  int64_t total_rows = 0;
  for (int32_t r : row_tokens) {
    total_rows += r;
  }

  torch::Tensor compact = gathered;
  if (total_rows < gathered.size(0)) {
    std::vector<torch::Tensor> prefixes;
    prefixes.reserve(row_tokens.size());
    int64_t offset = 0;
    for (int32_t rows : row_tokens) {
      prefixes.emplace_back(gathered.narrow(0, offset, rows));
      offset += padded_dp_rows;
    }
    compact = torch::cat(prefixes, 0);
  }
  auto payload = view_as_dtype(compact, torch::kInt8)
                     .narrow(1, 0, payload_bytes)
                     .contiguous();
  torch::Tensor hidden_out;
  torch::Tensor scales_out;
  if (quantized) {
    hidden_out = payload.narrow(1, 0, hidden_size).contiguous();
    scales_out = view_as_dtype(payload.slice(1, hidden_size)
                                   .clone(torch::MemoryFormat::Contiguous),
                               torch::kFloat32)
                     .flatten();
  } else {
    hidden_out = view_as_dtype(payload, hidden_dtype);
  }
  torch::Tensor weights_out =
      compact.narrow(1, hidden_words, topk).contiguous();
  torch::Tensor ids_out = view_as_dtype(
      compact.narrow(1, hidden_words + topk, topk).contiguous(), torch::kInt32);
  return {hidden_out, scales_out, weights_out, ids_out};
}

// Reference matching the original SparseMoEBlock ATen scatter-pad + add_ chain.
torch::Tensor ref_scatter_pad_and_add_shared(
    const torch::Tensor& routed_out,
    const std::optional<torch::Tensor>& shared_out,
    const std::vector<int32_t>& row_tokens,
    int64_t padded_dp_rows,
    int64_t shared_row_offset) {
  const int64_t gathered_rows =
      static_cast<int64_t>(row_tokens.size()) * padded_dp_rows;
  const int64_t hidden_size = routed_out.size(1);
  torch::Tensor padded_out =
      torch::zeros({gathered_rows, hidden_size}, routed_out.options());
  int64_t compact_offset = 0;
  int64_t padded_offset = 0;
  for (int32_t rows : row_tokens) {
    if (rows > 0) {
      padded_out.narrow(0, padded_offset, rows)
          .copy_(routed_out.narrow(0, compact_offset, rows));
    }
    compact_offset += rows;
    padded_offset += padded_dp_rows;
  }
  if (shared_out.has_value() && shared_out->defined() &&
      shared_out->size(0) > 0) {
    auto slice = padded_out.narrow(0, shared_row_offset, shared_out->size(0));
    slice.copy_((slice.to(torch::kFloat32) + shared_out->to(torch::kFloat32))
                    .to(routed_out.scalar_type()));
  }
  return padded_out;
}

void verify_pack_case(int64_t valid_rows,
                      int64_t shard_rows,
                      int64_t hidden_size,
                      int64_t topk,
                      bool quantized,
                      bool use_smooth,
                      torch::ScalarType dtype,
                      torch::ScalarType eid_dtype,
                      bool inject_edge_rows = false) {
  SCOPED_TRACE(::testing::Message()
               << "valid_rows=" << valid_rows << " shard_rows=" << shard_rows
               << " H=" << hidden_size << " topk=" << topk << " q=" << quantized
               << " smooth=" << use_smooth << " dtype=" << dtype
               << " eid_dtype=" << eid_dtype);
  torch::manual_seed(42 + valid_rows + hidden_size + topk);

  torch::Tensor shard_hidden;
  torch::Tensor rw;
  torch::Tensor eid;
  std::optional<torch::Tensor> smooth;

  if (valid_rows > 0) {
    shard_hidden =
        (torch::randn({valid_rows, hidden_size}, mlu_opts(torch::kFloat32)) *
         2.5f)
            .to(dtype);
    if (inject_edge_rows && valid_rows >= 3) {
      shard_hidden.select(0, 0).zero_();
      shard_hidden.select(0, 1).fill_(1e-35f);
      shard_hidden.select(0, 2).fill_(-123.5f);
    }
    rw = torch::rand({valid_rows, topk}, mlu_opts(torch::kFloat32));
    eid = torch::randint(0, 256, {valid_rows, topk}, mlu_opts(eid_dtype));
  }
  if (quantized && use_smooth) {
    smooth =
        torch::rand({hidden_size}, mlu_opts(torch::kFloat32)) * 1.5f + 0.2f;
  }

  torch::Tensor actual = pack_dp_moe_wire(shard_hidden,
                                          rw,
                                          eid,
                                          smooth,
                                          shard_rows,
                                          hidden_size,
                                          topk,
                                          quantized,
                                          mlu_opts(dtype));
  torch::Tensor expected = ref_pack_dp_moe_wire(shard_hidden,
                                                rw,
                                                eid,
                                                smooth,
                                                shard_rows,
                                                hidden_size,
                                                topk,
                                                quantized,
                                                mlu_opts(dtype));
  torch_mlu::synchronize();

  ASSERT_EQ(actual.sizes(), expected.sizes());
  ASSERT_EQ(actual.scalar_type(), torch::kFloat32);

  const int64_t payload_bytes =
      quantized ? hidden_size + static_cast<int64_t>(sizeof(float))
                : hidden_size * 2;
  const int64_t hidden_words = (payload_bytes + 3) / 4;

  // Tail padding rows must be bit-exact zeros.
  if (valid_rows < shard_rows) {
    auto tail_act = actual.narrow(0, valid_rows, shard_rows - valid_rows).cpu();
    auto tail_exp =
        expected.narrow(0, valid_rows, shard_rows - valid_rows).cpu();
    EXPECT_TRUE(torch::equal(tail_act, tail_exp));
  }
  if (valid_rows == 0) {
    return;
  }

  auto act_v = actual.narrow(0, 0, valid_rows).cpu();
  auto exp_v = expected.narrow(0, 0, valid_rows).cpu();

  // Route weights and expert IDs must be bit-exact.
  EXPECT_TRUE(torch::equal(act_v.narrow(1, hidden_words, topk),
                           exp_v.narrow(1, hidden_words, topk)));
  EXPECT_TRUE(torch::equal(
      view_as_dtype(act_v.narrow(1, hidden_words + topk, topk).contiguous(),
                    torch::kInt32),
      view_as_dtype(exp_v.narrow(1, hidden_words + topk, topk).contiguous(),
                    torch::kInt32)));

  auto act_bytes = view_as_dtype(act_v, torch::kInt8);
  auto exp_bytes = view_as_dtype(exp_v, torch::kInt8);

  // Any alignment padding bytes between payload and reduce_weight must be zero.
  if (hidden_words * 4 > payload_bytes) {
    EXPECT_TRUE(torch::equal(
        act_bytes.narrow(1, payload_bytes, hidden_words * 4 - payload_bytes),
        exp_bytes.narrow(1, payload_bytes, hidden_words * 4 - payload_bytes)));
  }

  if (!quantized) {
    EXPECT_TRUE(torch::equal(act_bytes.narrow(1, 0, payload_bytes),
                             exp_bytes.narrow(1, 0, payload_bytes)));
  } else {
    // Match kernel::mlu::scaled_quantize bit-exactly for both int8 payload and
    // FP32 scale (max_val * (1.0f / 127.0f)).
    EXPECT_TRUE(torch::equal(act_bytes.narrow(1, 0, hidden_size),
                             exp_bytes.narrow(1, 0, hidden_size)));
    auto act_s = view_as_dtype(act_bytes.narrow(1, hidden_size, sizeof(float))
                                   .clone(torch::MemoryFormat::Contiguous),
                               torch::kFloat32)
                     .flatten();
    auto exp_s = view_as_dtype(exp_bytes.narrow(1, hidden_size, sizeof(float))
                                   .clone(torch::MemoryFormat::Contiguous),
                               torch::kFloat32)
                     .flatten();
    EXPECT_TRUE(torch::equal(act_s, exp_s));
  }
}

TEST(DpMoeWireTest, PackQuantizedFastPath) {
  torch::DeviceGuard guard(mlu_device());
  for (auto dtype : {torch::kBFloat16, torch::kFloat16}) {
    // DeepSeek-V4.1 shape: partial shard, full shard, empty shard, edge rows.
    verify_pack_case(12, 12, 5120, 6, true, true, dtype, torch::kInt32, true);
    verify_pack_case(9, 24, 5120, 6, true, true, dtype, torch::kInt64, true);
    verify_pack_case(0, 16, 5120, 6, true, true, dtype, torch::kInt32, false);
    // Without smooth.
    verify_pack_case(7, 10, 5120, 6, true, false, dtype, torch::kInt32, true);
    // Non-64-aligned H and H % 4 == 2 (tests tail lane zeroing + 2B align pad).
    verify_pack_case(5, 8, 260, 6, true, true, dtype, torch::kInt64, true);
    verify_pack_case(5, 8, 260, 6, true, false, dtype, torch::kInt32, false);
    verify_pack_case(3, 5, 316, 8, true, true, dtype, torch::kInt32, false);
    // Larger row count exercising > 32 rows across all 32 IPU cores.
    verify_pack_case(97, 128, 5120, 6, true, true, dtype, torch::kInt32, true);
  }
}

TEST(DpMoeWireTest, PackUnquantizedFastPath) {
  torch::DeviceGuard guard(mlu_device());
  for (auto dtype : {torch::kBFloat16, torch::kFloat16}) {
    verify_pack_case(12, 12, 5120, 6, false, false, dtype, torch::kInt32);
    verify_pack_case(7, 16, 5120, 6, false, false, dtype, torch::kInt64);
    verify_pack_case(0, 16, 5120, 6, false, false, dtype, torch::kInt32);
    verify_pack_case(5, 9, 260, 6, false, false, dtype, torch::kInt64);
    verify_pack_case(41, 64, 5120, 6, false, false, dtype, torch::kInt32);
  }
}

TEST(DpMoeWireTest, PackGeneralFallbackLargeHAndTopk) {
  torch::DeviceGuard guard(mlu_device());
  // H > 16384 (both aligned and non-64-aligned H % 4 == 2).
  verify_pack_case(
      4, 6, 16452, 6, true, true, torch::kBFloat16, torch::kInt64, true);
  verify_pack_case(
      3, 5, 20480, 6, true, false, torch::kFloat16, torch::kInt32, false);
  verify_pack_case(
      3, 5, 20480, 6, false, false, torch::kBFloat16, torch::kInt64, false);
  // topk > 128 fallback.
  verify_pack_case(
      4, 6, 260, 140, true, true, torch::kBFloat16, torch::kInt64, false);
  verify_pack_case(
      4, 6, 260, 140, false, false, torch::kFloat16, torch::kInt32, false);
}

void verify_unpack_case(const std::vector<int32_t>& row_tokens,
                        int64_t padded_dp_rows,
                        int64_t hidden_size,
                        int64_t topk,
                        bool quantized,
                        torch::ScalarType dtype) {
  SCOPED_TRACE(::testing::Message()
               << "ranks=" << row_tokens.size()
               << " padded_dp_rows=" << padded_dp_rows << " H=" << hidden_size
               << " topk=" << topk << " q=" << quantized << " dtype=" << dtype);
  torch::manual_seed(101 + padded_dp_rows + hidden_size + topk);
  const int64_t payload_bytes =
      quantized ? hidden_size + static_cast<int64_t>(sizeof(float))
                : hidden_size * 2;
  const int64_t hidden_words = (payload_bytes + 3) / 4;
  const int64_t row_words = hidden_words + 2 * topk;
  const int64_t gathered_rows =
      static_cast<int64_t>(row_tokens.size()) * padded_dp_rows;

  // Fill raw int32 bit patterns so every byte/word is checked bit-exact.
  auto raw_i32 = torch::randint(
      -100000, 100000, {gathered_rows, row_words}, mlu_opts(torch::kInt32));
  auto gathered = view_as_dtype(raw_i32, torch::kFloat32);

  auto [act_h, act_s, act_w, act_id] = unpack_dp_moe_wire(gathered,
                                                          row_tokens,
                                                          padded_dp_rows,
                                                          hidden_size,
                                                          topk,
                                                          quantized,
                                                          dtype);
  auto [exp_h, exp_s, exp_w, exp_id] = ref_unpack_dp_moe_wire(gathered,
                                                              row_tokens,
                                                              padded_dp_rows,
                                                              hidden_size,
                                                              topk,
                                                              quantized,
                                                              dtype);
  torch_mlu::synchronize();

  EXPECT_TRUE(torch::equal(view_as_dtype(act_h.cpu(), torch::kInt8),
                           view_as_dtype(exp_h.cpu(), torch::kInt8)));
  if (quantized) {
    EXPECT_TRUE(torch::equal(view_as_dtype(act_s.cpu(), torch::kInt32),
                             view_as_dtype(exp_s.cpu(), torch::kInt32)));
  } else {
    EXPECT_FALSE(act_s.defined());
  }
  EXPECT_TRUE(torch::equal(view_as_dtype(act_w.cpu(), torch::kInt32),
                           view_as_dtype(exp_w.cpu(), torch::kInt32)));
  EXPECT_TRUE(torch::equal(act_id.cpu(), exp_id.cpu()));
}

TEST(DpMoeWireTest, UnpackFastPathAndFallback) {
  torch::DeviceGuard guard(mlu_device());
  // Equal DP ranks (Decode).
  verify_unpack_case(
      {12, 12, 12, 12, 12, 12, 12, 12}, 12, 5120, 6, true, torch::kBFloat16);
  verify_unpack_case(
      {12, 12, 12, 12, 12, 12, 12, 12}, 12, 5120, 6, false, torch::kFloat16);
  // Unequal DP ranks with empty ranks + non-4-byte-aligned H.
  verify_unpack_case(
      {35, 0, 17, 0, 1, 0, 128, 0}, 128, 260, 6, true, torch::kBFloat16);
  verify_unpack_case(
      {35, 0, 17, 0, 1, 0, 128, 0}, 128, 260, 6, false, torch::kFloat16);
  // Prefill straggler pattern (1 busy rank + 7 empty ranks).
  verify_unpack_case(
      {1024, 0, 0, 0, 0, 0, 0, 0}, 1024, 5120, 6, true, torch::kBFloat16);
  // Fallback: row_bytes > 131072 and topk > 128.
  verify_unpack_case({3, 0, 2, 1}, 4, 70000, 6, false, torch::kBFloat16);
  verify_unpack_case({3, 0, 2, 1}, 4, 260, 140, true, torch::kFloat16);
}

void verify_scatter_case(const std::vector<int32_t>& row_tokens,
                         int64_t padded_dp_rows,
                         int64_t hidden_size,
                         int64_t shared_row_offset,
                         int64_t shared_rows,
                         torch::ScalarType dtype) {
  SCOPED_TRACE(::testing::Message()
               << "padded_dp_rows=" << padded_dp_rows << " H=" << hidden_size
               << " sh_off=" << shared_row_offset << " sh_rows=" << shared_rows
               << " dtype=" << dtype);
  torch::manual_seed(303 + padded_dp_rows + hidden_size + shared_rows);
  int64_t total_rows = 0;
  for (int32_t r : row_tokens) {
    total_rows += r;
  }

  auto routed_out =
      (torch::randn({total_rows, hidden_size}, mlu_opts(torch::kFloat32)) *
       3.0f)
          .to(dtype);
  std::optional<torch::Tensor> shared_out;
  if (shared_rows > 0) {
    shared_out =
        (torch::randn({shared_rows, hidden_size}, mlu_opts(torch::kFloat32)) *
         2.0f)
            .to(dtype);
  }

  auto actual = scatter_pad_and_add_shared(
      routed_out, shared_out, row_tokens, padded_dp_rows, shared_row_offset);
  auto expected = ref_scatter_pad_and_add_shared(
      routed_out, shared_out, row_tokens, padded_dp_rows, shared_row_offset);
  torch_mlu::synchronize();

  ASSERT_EQ(actual.sizes(), expected.sizes());
  ASSERT_EQ(actual.scalar_type(), dtype);

  auto act_f = actual.cpu().to(torch::kFloat32);
  auto exp_f = expected.cpu().to(torch::kFloat32);
  const float tol = (dtype == torch::kBFloat16) ? 1e-2f : 1e-3f;
  EXPECT_TRUE(torch::allclose(act_f, exp_f, /*rtol=*/tol, /*atol=*/1e-5f));

  // Verify padding rows and copy-only rows are bit-exact.
  auto act_u16 = view_as_dtype(actual.cpu(), torch::kInt16);
  auto exp_u16 = view_as_dtype(expected.cpu(), torch::kInt16);
  const int64_t sh_lo = shared_rows > 0 ? shared_row_offset : -1;
  const int64_t sh_hi = shared_rows > 0 ? shared_row_offset + shared_rows : -1;
  const int64_t gathered_rows =
      static_cast<int64_t>(row_tokens.size()) * padded_dp_rows;
  if (sh_lo > 0) {
    EXPECT_TRUE(
        torch::equal(act_u16.narrow(0, 0, sh_lo), exp_u16.narrow(0, 0, sh_lo)));
  }
  if (sh_hi > 0 && sh_hi < gathered_rows) {
    EXPECT_TRUE(torch::equal(act_u16.narrow(0, sh_hi, gathered_rows - sh_hi),
                             exp_u16.narrow(0, sh_hi, gathered_rows - sh_hi)));
  }
  if (shared_rows == 0) {
    EXPECT_TRUE(torch::equal(act_u16, exp_u16));
  }
}

TEST(DpMoeWireTest, ScatterPadAndAddShared) {
  torch::DeviceGuard guard(mlu_device());
  for (auto dtype : {torch::kBFloat16, torch::kFloat16}) {
    // No shared_out (pure scatter + zero padding).
    verify_scatter_case({35, 0, 17, 0, 1, 0, 128, 0}, 128, 5120, 0, 0, dtype);
    // Shared_out on rank 0 (tp=1).
    verify_scatter_case({35, 0, 17, 0, 1, 0, 128, 0}, 128, 5120, 0, 35, dtype);
    // Shared_out in the middle of rank 2 (tp=2 shard).
    verify_scatter_case(
        {35, 0, 17, 0, 1, 0, 128, 0}, 128, 5120, 2 * 128 + 8, 9, dtype);
    // Shared_out spanning multiple cores on rank 6.
    verify_scatter_case(
        {35, 0, 17, 0, 1, 0, 128, 0}, 128, 5120, 6 * 128, 128, dtype);
    // Non-64-aligned H.
    verify_scatter_case({13, 0, 7, 5}, 16, 260, 2 * 16 + 2, 5, dtype);
    // Large Prefill pattern (1 busy rank + 7 empty ranks).
    verify_scatter_case(
        {4096, 0, 0, 0, 0, 0, 0, 0}, 4096, 5120, 0, 4096, dtype);
  }
}

TEST(DpMoeWireTest, MluGraphCaptureAndReplay) {
  torch::DeviceGuard guard(mlu_device());
  const std::vector<int32_t> row_tokens = {18, 0, 9, 24};
  const int64_t padded_dp_rows = 24;
  const int64_t valid_rows = 18;
  const int64_t hidden_size = 5120;
  const int64_t topk = 6;

  auto shard_hidden =
      torch::randn({valid_rows, hidden_size}, mlu_opts(torch::kFloat32))
          .to(torch::kBFloat16);
  auto rw = torch::rand({valid_rows, topk}, mlu_opts(torch::kFloat32));
  auto eid =
      torch::randint(0, 128, {valid_rows, topk}, mlu_opts(torch::kInt32));
  auto smooth = torch::rand({hidden_size}, mlu_opts(torch::kFloat32)) + 0.5f;

  // Build fixed peer rows for the simulated AllGather buffer.
  auto packed0 = pack_dp_moe_wire(shard_hidden,
                                  rw,
                                  eid,
                                  smooth,
                                  padded_dp_rows,
                                  hidden_size,
                                  topk,
                                  true,
                                  mlu_opts(torch::kBFloat16));
  auto gathered =
      torch::zeros({static_cast<int64_t>(row_tokens.size()) * padded_dp_rows,
                    packed0.size(1)},
                   mlu_opts(torch::kFloat32));
  auto routed_out =
      torch::randn({18 + 9 + 24, hidden_size}, mlu_opts(torch::kFloat32))
          .to(torch::kBFloat16);
  auto shared_out =
      torch::randn({valid_rows, hidden_size}, mlu_opts(torch::kFloat32))
          .to(torch::kBFloat16);

  torch::Tensor out_hidden, out_scales, out_w, out_id, out_padded;
  auto run = [&]() {
    auto p = pack_dp_moe_wire(shard_hidden,
                              rw,
                              eid,
                              smooth,
                              padded_dp_rows,
                              hidden_size,
                              topk,
                              true,
                              mlu_opts(torch::kBFloat16));
    gathered.narrow(0, 0, padded_dp_rows).copy_(p);
    std::tie(out_hidden, out_scales, out_w, out_id) =
        unpack_dp_moe_wire(gathered,
                           row_tokens,
                           padded_dp_rows,
                           hidden_size,
                           topk,
                           true,
                           torch::kBFloat16);
    out_padded = scatter_pad_and_add_shared(
        routed_out, shared_out, row_tokens, padded_dp_rows, 0);
  };

  run();
  torch_mlu::synchronize();

  torch_mlu::MLUGraph graph;
  {
    torch_mlu::mlu::MLUStreamGuard stream_guard(
        torch_mlu::getStreamFromPool(/*isHighPriority=*/false, /*device=*/0));
    run();
    graph.capture_begin();
    run();
    graph.capture_end();
  }
  torch_mlu::synchronize();

  // Mutate inputs in-place and replay.
  shard_hidden.copy_(
      (torch::randn({valid_rows, hidden_size}, mlu_opts(torch::kFloat32)) *
       2.0f)
          .to(torch::kBFloat16));
  rw.copy_(torch::rand({valid_rows, topk}, mlu_opts(torch::kFloat32)));
  eid.copy_(
      torch::randint(0, 128, {valid_rows, topk}, mlu_opts(torch::kInt32)));
  routed_out.copy_(
      torch::randn({18 + 9 + 24, hidden_size}, mlu_opts(torch::kFloat32))
          .to(torch::kBFloat16));
  shared_out.copy_(
      torch::randn({valid_rows, hidden_size}, mlu_opts(torch::kFloat32))
          .to(torch::kBFloat16));

  graph.replay();
  torch_mlu::synchronize();

  // Compare against eager reference.
  auto exp_p = ref_pack_dp_moe_wire(shard_hidden,
                                    rw,
                                    eid,
                                    smooth,
                                    padded_dp_rows,
                                    hidden_size,
                                    topk,
                                    true,
                                    mlu_opts(torch::kBFloat16));
  auto exp_g = gathered.clone();
  exp_g.narrow(0, 0, padded_dp_rows).copy_(exp_p);
  auto [exp_h, exp_s, exp_w, exp_id] = ref_unpack_dp_moe_wire(exp_g,
                                                              row_tokens,
                                                              padded_dp_rows,
                                                              hidden_size,
                                                              topk,
                                                              true,
                                                              torch::kBFloat16);
  auto exp_padded = ref_scatter_pad_and_add_shared(
      routed_out, shared_out, row_tokens, padded_dp_rows, 0);
  torch_mlu::synchronize();

  EXPECT_LE((out_hidden.cpu().to(torch::kInt32) - exp_h.cpu().to(torch::kInt32))
                .abs()
                .max()
                .item<int32_t>(),
            1);
  EXPECT_TRUE(torch::allclose(
      out_scales.cpu(), exp_s.cpu(), /*rtol=*/1e-5, /*atol=*/1e-6));
  EXPECT_TRUE(torch::equal(out_w.cpu(), exp_w.cpu()));
  EXPECT_TRUE(torch::equal(out_id.cpu(), exp_id.cpu()));
  EXPECT_TRUE(torch::allclose(out_padded.cpu().to(torch::kFloat32),
                              exp_padded.cpu().to(torch::kFloat32),
                              /*rtol=*/1e-2,
                              /*atol=*/1e-5));
}

}  // namespace
}  // namespace xllm::kernel::mlu::bangc
