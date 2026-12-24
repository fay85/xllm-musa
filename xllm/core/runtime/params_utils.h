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

#pragma once

#include <torch/torch.h>

#include <map>
#include <optional>
#include <string>

#include "common/store_probe_types.h"
#include "core/framework/encoder_result.h"
#include "framework/kv_cache_transfer/prefetch_result.h"
#include "framework/kv_cache_transfer/storage_probe.h"
#include "framework/model/model_input_params.h"
#include "framework/parallel_state/parallel_args.h"
#include "framework/request/sequence.h"
#include "runtime/forward_params.h"
#include "worker.pb.h"

namespace xllm {

class Stream;

// Query tensors append one candidate dimension to the generated token layout.
inline bool valid_query_output_shape(const torch::Tensor& tokens,
                                     const torch::Tensor& ids,
                                     const torch::Tensor& values) {
  if (!ids.defined() && !values.defined()) {
    return true;
  }
  if (!tokens.defined() || tokens.dim() < 1 || tokens.dim() > 2 ||
      !ids.defined() || !values.defined() || ids.dim() != tokens.dim() + 1 ||
      ids.sizes() != values.sizes() || ids.scalar_type() != torch::kLong ||
      values.scalar_type() != torch::kFloat32 || !ids.is_contiguous() ||
      !values.is_contiguous()) {
    return false;
  }
  for (int64_t dim = 0; dim < tokens.dim(); ++dim) {
    if (ids.size(dim) != tokens.size(dim)) {
      return false;
    }
  }
  return true;
}

// Invalid query rows remain absent so Sequence reports a query-output error.
inline torch::Tensor query_output_row(const torch::Tensor& tensor,
                                      int64_t index) {
  if (!tensor.defined() || tensor.dim() < 2 || index < 0 ||
      index >= tensor.size(0)) {
    return {};
  }
  return tensor[index];
}

torch::Tensor choose_lm_head_selected_token_idxes(
    const torch::Tensor& selected_token_idxes,
    const ModelInputParams& input_params,
    const ParallelArgs& parallel_args,
    int64_t hidden_num_rows,
    const torch::Device& device);

bool is_dsv41_compact_prefill_tail(const ModelInputParams& input_params,
                                   int64_t replay_window,
                                   int64_t output_rows,
                                   int64_t* full_rows_out = nullptr);

torch::Tensor remap_dsv41_prefill_tail_selected_idxes(
    const torch::Tensor& selected_token_idxes,
    const ModelInputParams& input_params,
    int64_t replay_window,
    int64_t output_rows);

bool forward_input_to_packed_proto(
    const ForwardInput& input,
    proto::PackedForwardInput* packed_forward_input);

void packed_proto_to_forward_input(
    const proto::PackedForwardInput& packed_forward_input,
    ForwardInput& forward_input,
    const torch::Device& device,
    Stream* stream);

void proto_to_forward_output(const proto::ForwardOutput& pb_output,
                             RawForwardOutput& raw_forward_output);

void forward_output_to_proto(
    const torch::Tensor& next_tokens,
    const torch::Tensor& logprobs,
    const torch::Tensor& top_tokens,
    const torch::Tensor& top_logprobs,
    const torch::Tensor& embeddings,
    const std::vector<std::vector<torch::Tensor>>& mm_embeddings,
    const std::vector<SpeculativeTokenStats>& speculative_token_stats,
    const torch::Tensor& expert_load_data,
    int64_t prepared_token,
    const torch::Tensor& src_seq_idxes,
    const torch::Tensor& out_tokens,
    const torch::Tensor& out_logprobs,
    const DiTForwardOutput& dit_output,
    const std::vector<JsonObjectOutputError>& json_object_errors,
    const std::vector<std::string>& failed_request_ids,
    const std::vector<std::string>& unsafe_request_ids,
    proto::ForwardOutput* pb_forward_output,
    const std::vector<MMDict>& mm_dict_vec = {},
    const std::vector<std::optional<EncoderResult>>& encoder_results = {},
    const torch::Tensor& queried_token_ids = {},
    const torch::Tensor& queried_token_logprobs = {});

Token build_token(int64_t index,
                  torch::Tensor token_ids,
                  torch::Tensor logprobs,
                  torch::Tensor top_tokens,
                  torch::Tensor top_logprobs,
                  torch::Tensor queried_token_ids = {},
                  torch::Tensor queried_token_logprobs = {});

uint64_t proto_to_block_transfer_info(
    const proto::BlockTransferInfos& pb_block_transfer_info,
    std::vector<BlockTransferInfo>& block_transfer_info);

bool block_transfer_info_to_proto(
    const std::vector<BlockTransferInfo>& block_transfer_info,
    proto::BlockTransferInfos* pb_block_transfer_info);

bool block_transfer_info_to_proto(
    const uint64_t batch_id,
    const std::vector<BlockTransferInfo>& block_transfer_info,
    proto::BlockTransferInfos* pb_block_transfer_info);

bool storage_prefetch_request_to_proto(const StoragePrefetchRequest& request,
                                       proto::PrefetchRequest* proto_request);

bool proto_to_storage_prefetch_request(
    const proto::PrefetchRequest& proto_request,
    StoragePrefetchRequest* request);

void prefetch_worker_stats_to_proto(const PrefetchWorkerStats& stats,
                                    proto::PrefetchStats* proto_stats);

PrefetchWorkerStats proto_to_prefetch_worker_stats(
    const proto::PrefetchStats& proto_stats);

bool storage_probe_request_to_proto(const StorageProbeRequest& probe,
                                    proto::ProbeStorageRequest* proto_request);

bool proto_to_storage_probe_request(
    const proto::ProbeStorageRequest& proto_request,
    StorageProbeRequest* probe);

void storage_probe_result_to_proto(const StorageProbeResult& result,
                                   proto::ProbeStorageResponse* proto_response);

bool proto_to_storage_probe_result(
    const proto::ProbeStorageResponse& proto_response,
    const std::map<BlockType, size_t>& expected_sizes,
    StorageProbeResult* result,
    std::string* error_message = nullptr);

// Worker RPC StoreProbe codec. Grouped reports take precedence over the legacy
// flat field; ambiguous responses decode to empty metadata.
void store_probe_keys_to_worker_response(
    const StoreProbeKeyGroups& keys,
    proto::AllocateKVCacheResponse* response);

StoreProbeKeyGroups store_probe_keys_from_worker_response(
    const proto::AllocateKVCacheResponse& response);

bool proto_to_dit_forward_output(const proto::DiTForwardOutput& pb_dit_outputs,
                                 DiTForwardOutput& dit_outputs);

bool torch_tensor_to_proto_tensor(const torch::Tensor& torch_tensor,
                                  proto::Tensor* proto_tensor);
}  // namespace xllm
