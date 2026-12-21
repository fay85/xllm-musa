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

#include <torch/types.h>

#include <cstdint>
#include <vector>

namespace xllm::kernel::mlu::bangc {

// Prepared Q4 pipeline contract: Q=4, 1 <= B <= 32, rows=B*4. All tensors are
// contiguous on one MLU device. Mutable buffers must not overlap one another
// or read-only inputs. Calls enqueue on the caller's current device stream;
// they neither allocate tensors nor synchronize. Prepared weights are opaque,
// caller-owned, immutable layouts; source weight updates require preparation
// again and recapture of graphs that retain the previous prepared buffers.

// Lossless BF16 [12800,2560] projection layout preparation.
void ple_pack_projection_out(const torch::Tensor& weight,
                             torch::Tensor& packed_weight);

// FP32 scales[10240] -> BF16 affine_pair[4,2,2560]. Its two HC-local rows
// contain the rounded key*query product and rounded convolution scale.
void ple_prepare_head_out(const torch::Tensor& key_scale,
                          const torch::Tensor& query_scale,
                          const torch::Tensor& conv_scale,
                          torch::Tensor& affine_pair);

// Two explicit initialization kernels; taps remain FP32 and are not packed.
void ple_prepare_weights_out(const torch::Tensor& weight,
                             const torch::Tensor& key_scale,
                             const torch::Tensor& query_scale,
                             const torch::Tensor& conv_scale,
                             torch::Tensor& packed_weight,
                             torch::Tensor& affine_pair);

// BF16 embedding[rows,2560] -> BF16 kv[rows,12800].
void ple_projection_out(const torch::Tensor& embedding,
                        const torch::Tensor& packed_weight,
                        torch::Tensor& kv);

// BF16 kv/hidden -> BF16 values/normalized[rows,10240], using the explicitly
// prepared affine_pair. The B1 cooperative and larger-B paths share this ABI.
void ple_head_out(const torch::Tensor& kv,
                  const torch::Tensor& hidden,
                  const torch::Tensor& affine_pair,
                  torch::Tensor& values,
                  torch::Tensor& normalized);

// FP32 taps[4,10240], BF16 history[B,13,10240]. Only history rows9..12
// change, to the same-round normalized values; old9 rows remain unchanged.
// Accepted-prefix selection remains the caller's subsequent state operation.
void ple_tail_out(const torch::Tensor& values,
                  const torch::Tensor& normalized,
                  torch::Tensor& history,
                  const torch::Tensor& taps,
                  const torch::Tensor& hidden,
                  torch::Tensor& output);

// Three compute launches, with every argument checked before the first launch.
// kv/values/normalized are caller-supplied scratch and output is [rows,10240].
void ple_forward_out(const torch::Tensor& embedding,
                     const torch::Tensor& hidden,
                     const torch::Tensor& packed_weight,
                     const torch::Tensor& affine_pair,
                     const torch::Tensor& taps,
                     torch::Tensor& history,
                     torch::Tensor& kv,
                     torch::Tensor& values,
                     torch::Tensor& normalized,
                     torch::Tensor& output);

// General head and tail API.

// H2560, HC4, epsilon=1e-6. Inputs and caller-owned scratch are
// contiguous on one MLU device; mutated buffers never alias inputs or each
// other. Both functions enqueue on the caller's current stream, without
// allocation or synchronization. Projection continues using the existing TMO
// operator; the previously prepared Q4 three-kernel pipeline remains separate.

// BF16 key[rows,10240], value[rows,2560], hidden[rows,10240]; FP32
// key/query/conv scales[10240]. Both outputs are FP32[rows,10240]. The
// values stores the model's BF16-rounded gate/value result in FP32 scratch;
// normalized already includes conv_scale. No row bucket is required.
void ple_head_general_out(const torch::Tensor& key,
                          const torch::Tensor& value,
                          const torch::Tensor& hidden,
                          const torch::Tensor& key_scale,
                          const torch::Tensor& query_scale,
                          const torch::Tensor& conv_scale,
                          torch::Tensor& values,
                          torch::Tensor& normalized);

// FP32 values/normalized[B*Q,10240] produced by ple_head_general_out (including
// its BF16-rounded values), FP32 taps[4,10240] converted from the
// model's BF16 checkpoint weights, BF16 hidden/output
// [B*Q,10240], BF16 history[B,9+Q,10240]. Appends every candidate normalized
// token to history, preserving the committed first nine rows. Accepted-prefix
// commit is a later model-state operation. Q and B are positive runtime values,
// with no batch-128 or Q4 limit. Ragged callers can pass one request at a time.
// Computes both the inner value residual and the outer hidden residual.
void ple_tail_general_out(const torch::Tensor& values,
                          const torch::Tensor& normalized,
                          torch::Tensor& history,
                          const torch::Tensor& taps,
                          const torch::Tensor& hidden,
                          torch::Tensor& output);

// Single-token decode. Unsupported shapes or slot mappings leave the outputs
// untouched. Prepare gathers nine history rows per request and returns packed
// [token pairs, lengths] on device, or an undefined tensor for fallback.
torch::Tensor try_ple_prepare_decode(const torch::Tensor& conv,
                                     const torch::Tensor& tokens,
                                     const torch::Tensor& lengths,
                                     torch::Tensor& history,
                                     const std::vector<int32_t>& sources);

// Commit slides the history window and appends the current token. Cross-row
// slot conflicts require the caller's sequential path.
bool try_ple_commit_decode(const torch::Tensor& history,
                           const torch::Tensor& current,
                           torch::Tensor& conv,
                           torch::Tensor& tokens,
                           torch::Tensor& lengths,
                           const std::vector<int32_t>& slots,
                           const std::vector<int32_t>& sources,
                           const std::vector<int32_t>& totals);

// Append one normalized row and fuse the four-tap convolution and residuals
// for width 8192. The first nine rows of history are preserved.
bool try_ple_update_decode(const torch::Tensor& values,
                           const torch::Tensor& normalized,
                           torch::Tensor& history,
                           const torch::Tensor& weights,
                           const torch::Tensor& hidden,
                           torch::Tensor& output);

}  // namespace xllm::kernel::mlu::bangc
