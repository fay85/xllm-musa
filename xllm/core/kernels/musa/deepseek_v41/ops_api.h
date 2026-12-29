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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>

#include "core/kernels/musa/deepseek_v41/attention_quant.h"
#include "core/kernels/musa/deepseek_v41/dsa_rope.h"
#include "core/kernels/musa/deepseek_v41/engram_gate.h"
#include "core/kernels/musa/deepseek_v41/engram_gather.h"
#include "core/kernels/musa/deepseek_v41/fp4_mate.h"
#include "core/kernels/musa/deepseek_v41/indexer_score.h"
#include "core/kernels/musa/deepseek_v41/indexer_topk.h"
#include "core/kernels/musa/deepseek_v41/paged_index.h"
#include "core/kernels/musa/deepseek_v41/pair_pool.h"
#include "core/kernels/musa/deepseek_v41/sparse_attention.h"
#include "core/kernels/musa/deepseek_v41/swa_decode_read.h"
#include "core/kernels/musa/deepseek_v41/w4a8.h"

namespace xllm::kernel::musa {

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_block32_qdq(
    const torch::Tensor& input);

torch::Tensor deepseek_v41_transpose_block32_qdq(const torch::Tensor& input);

std::tuple<torch::Tensor, torch::Tensor> deepseek_v41_gate_topk(
    const torch::Tensor& logits,
    const torch::Tensor& bias,
    int64_t topk,
    bool normalize,
    double scale,
    const torch::Tensor& vision_bias = {},
    const torch::Tensor& input_ids = {},
    int64_t image_token_id = -1);

torch::Tensor deepseek_v4_tree_2b_greedy_verify_tokens(
    const torch::Tensor& draft_tokens,
    const torch::Tensor& target_tokens,
    const torch::Tensor& positions,
    const torch::Tensor& output,
    const torch::Tensor& branch_b_win_out,
    const torch::Tensor& embeddings_inout = {},
    const torch::Tensor& target_rows_out = {});

void deepseek_v41_scatter_small_cache_native(const torch::Tensor& cache,
                                             const torch::Tensor& slots,
                                             const torch::Tensor& values);

void deepseek_v41_scatter_prefill_cache_native(const torch::Tensor& cache,
                                               const torch::Tensor& slots,
                                               const torch::Tensor& values);

void deepseek_v41_scatter_wide_prefill_cache_native(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t start_position,
    const torch::Tensor& values);

void deepseek_v4_scatter_cache(torch::Tensor cache,
                               torch::Tensor slot_ids,
                               torch::Tensor values);

torch::Tensor deepseek_v4_hc_pre_combine(
    const torch::Tensor& x_hc,
    const torch::Tensor& pre,
    const std::optional<torch::Tensor>& output = std::nullopt);

torch::Tensor deepseek_v4_hc_post(
    const torch::Tensor& x,
    const torch::Tensor& residual,
    const torch::Tensor& post,
    const torch::Tensor& comb,
    const std::optional<torch::Tensor>& output = std::nullopt);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
deepseek_v4_hc_pre_metadata(const torch::Tensor& mixes,
                            const torch::Tensor& hc_scale,
                            const torch::Tensor& hc_base,
                            int64_t hc_mult,
                            int64_t sinkhorn_iters,
                            double eps);

torch::Tensor deepseek_v4_shared_swiglu(const torch::Tensor& input,
                                        double swiglu_limit,
                                        const torch::Tensor& output);

torch::Tensor deepseek_v4_shared_swiglu_pair(const torch::Tensor& gate,
                                             const torch::Tensor& up,
                                             double swiglu_limit,
                                             const torch::Tensor& output);

torch::Tensor deepseek_v4_gate_bf16_fp32(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& output = std::nullopt,
    const std::string& uri = "gemm_ops");

}  // namespace xllm::kernel::musa
