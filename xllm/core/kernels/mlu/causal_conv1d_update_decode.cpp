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
#include "kernels/mlu/bangc/include/causal_conv1d_update_decode.h"

#include <ATen/MemoryOverlap.h>
#include <framework/core/MLUStream.h>
#include <framework/core/device.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#include "kernels/mlu/bangc/src/causal_conv1d_update_decode/launch.h"
#include "kernels/mlu/bangc/src/qwen_gdn/causal_conv1d.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"
#include "kernels/mlu/mlu_ops_api.h"

namespace xllm::kernel::mlu {
namespace {
bangc::DecodeDtype decode_dtype(torch::ScalarType dtype) {
  switch (dtype) {
    case torch::kFloat16:
      return bangc::DecodeDtype::FP16;
    case torch::kBFloat16:
      return bangc::DecodeDtype::BF16;
    case torch::kFloat32:
      return bangc::DecodeDtype::FP32;
    case torch::kInt8:
      return bangc::DecodeDtype::I8;
    case torch::kUInt8:
      return bangc::DecodeDtype::U8;
    case torch::kInt16:
      return bangc::DecodeDtype::I16;
    case torch::kInt32:
      return bangc::DecodeDtype::I32;
    case torch::kInt64:
      return bangc::DecodeDtype::I64;
    case torch::kUInt16:
      return bangc::DecodeDtype::U16;
    case torch::kUInt32:
      return bangc::DecodeDtype::U32;
    case torch::kUInt64:
      return bangc::DecodeDtype::U64;
    case torch::kBool:
      return bangc::DecodeDtype::Bool;
    default:
      LOG(FATAL) << "unsupported causal-conv decode dtype";
  }
  return bangc::DecodeDtype::FP32;
}

void check_tensor(const torch::Tensor& tensor, torch::Device device) {
  CHECK(bangc::detail::check_tensor(tensor, std::nullopt, device, false));
}

bool has_broadcast_stride(const torch::Tensor& tensor) {
  const auto strides = tensor.strides();
  return std::find(strides.begin(), strides.end(), 0) != strides.end();
}

torch::Tensor dense_if_broadcast(const torch::Tensor& tensor) {
  if (has_broadcast_stride(tensor)) {
    return tensor.clone(torch::MemoryFormat::Contiguous);
  }
  return tensor;
}

torch::Tensor prepare_metadata(const std::optional<torch::Tensor>& optional,
                               torch::Device device) {
  if (!optional.has_value()) {
    return {};
  }
  const torch::Tensor& tensor = *optional;
  check_tensor(tensor, device);
  return dense_if_broadcast(tensor).contiguous().to(torch::kInt32);
}

torch::Tensor active_metadata(torch::Tensor tensor, int64_t batch) {
  if (!tensor.defined()) {
    return {};
  }
  CHECK_GE(tensor.numel(), batch);
  return tensor.flatten().narrow(0, 0, batch);
}

bool may_overlap(const torch::Tensor& a, const torch::Tensor& b) {
  const auto& a_storage = a.storage();
  const auto& b_storage = b.storage();
  const uintptr_t a_start = reinterpret_cast<uintptr_t>(a_storage.data());
  const uintptr_t b_start = reinterpret_cast<uintptr_t>(b_storage.data());
  const bool storage_overlap = a_start <= b_start
                                   ? b_start - a_start < a_storage.nbytes()
                                   : a_start - b_start < b_storage.nbytes();
  if (!storage_overlap) {
    return false;
  }
  const auto status = torch::get_overlap_status(a, b);
  return status != torch::MemOverlapStatus::No;
}
bool is_state_channel_row(const torch::Tensor& x, const torch::Tensor& state) {
  const int64_t channels = state.size(1);
  const int64_t slot_stride = state.stride(0);
  if (!x.is_alias_of(state) || x.scalar_type() != state.scalar_type() ||
      x.stride(1) != 1 || state.stride(1) != 1 || state.stride(2) != channels ||
      slot_stride % channels != 0 || slot_stride / channels != state.size(2) ||
      x.storage_offset() < state.storage_offset()) {
    return false;
  }
  const int64_t offset = x.storage_offset() - state.storage_offset();
  return offset / slot_stride < state.size(0) && offset % channels == 0;
}
}  // namespace

torch::Tensor causal_conv1d_update_decode(
    const torch::Tensor& x,
    torch::Tensor& conv_state,
    const torch::Tensor& weight,
    const std::optional<torch::Tensor>& bias_opt,
    const std::optional<torch::Tensor>& conv_state_indices_opt,
    bool activation,
    int32_t pad_slot_id,
    const std::optional<torch::Tensor>& query_start_loc_opt,
    int32_t max_query_len,
    const std::optional<torch::Tensor>& num_accepted_tokens_opt,
    const std::optional<torch::Tensor>& block_idx_last_scheduled_token_opt,
    const std::optional<torch::Tensor>& initial_state_idx_opt,
    const std::optional<torch::Tensor>& read_indices) {
  CHECK(x.defined());
  const torch::Device device = x.device();
  const torch::DeviceGuard guard(device);
  check_tensor(x, device);
  check_tensor(conv_state, device);
  check_tensor(weight, device);
  const bangc::DecodeDtype state_dtype = decode_dtype(conv_state.scalar_type());
  const bangc::DecodeDtype weight_dtype = decode_dtype(weight.scalar_type());
  CHECK_EQ(conv_state.dim(), 3);
  CHECK_EQ(weight.dim(), 2);
  CHECK_GE(weight.size(1), 2);
  torch::assert_no_internal_overlap(conv_state);

  const bool packed = query_start_loc_opt.has_value();
  const bool unsqueeze = !packed && x.dim() == 2;
  torch::Tensor x_input = x.to(conv_state.dtype());
  if (unsqueeze) {
    x_input = x_input.unsqueeze(-1);
  }
  CHECK_EQ(x_input.dim(), packed ? 2 : 3);
  const bool apc = block_idx_last_scheduled_token_opt.has_value();
  torch::Tensor query = prepare_metadata(query_start_loc_opt, device);
  torch::Tensor accepted = prepare_metadata(num_accepted_tokens_opt, device);
  CHECK(!apc || initial_state_idx_opt.has_value());
  torch::Tensor initial =
      apc ? prepare_metadata(initial_state_idx_opt, device) : torch::Tensor();
  torch::Tensor last =
      apc ? prepare_metadata(block_idx_last_scheduled_token_opt, device)
          : torch::Tensor();
  if (packed) {
    CHECK_GE(query.dim(), 1);
    CHECK_GT(query.size(0), 1);
    query = active_metadata(query, query.size(0));
    CHECK_GT(max_query_len, 0);
  }
  const int64_t batch = packed ? query.numel() - 1 : x_input.size(0);
  const int64_t dim = x_input.size(1);
  const int64_t seqlen = packed ? max_query_len : x_input.size(2);
  const int64_t width = weight.size(1);
  CHECK_GT(seqlen, 0);
  CHECK_LE(width - 2, std::numeric_limits<int64_t>::max() - seqlen);
  const int64_t state_len =
      accepted.defined() ? (width - 2) + seqlen : width - 1;
  CHECK_GT(batch, 0);
  CHECK_LE(batch, std::numeric_limits<int32_t>::max());
  CHECK_GT(dim, 0);
  CHECK_EQ(weight.size(0), dim);
  CHECK_EQ(conv_state.size(1), dim);
  CHECK_GE(conv_state.size(2), packed ? width - 1 : state_len);
  CHECK_GT(conv_state.size(0), 0);
  const int64_t tiles = dim / 256 + (dim % 256 != 0);
  CHECK_LE(batch, std::numeric_limits<int64_t>::max() / tiles);
  if (read_indices) {
    CHECK(!apc && !initial_state_idx_opt);
    check_tensor(*read_indices, device);
    CHECK(read_indices->scalar_type() == torch::kInt32);
    CHECK(read_indices->is_contiguous() && read_indices->dim() == 1);
    CHECK_EQ(read_indices->numel(), batch);
  }
  if (packed && !apc && !bias_opt && x_input.size(0) == 0 && batch < 64) {
    // Valid packed offsets are all zero with an empty token tensor.
    return torch::empty_like(x);
  }
  if (packed && accepted.defined() && accepted.numel() < batch) {
    const auto padding =
        torch::ones({batch - accepted.numel()}, accepted.options());
    accepted = torch::cat({accepted.flatten(), padding});
  }
  accepted = active_metadata(accepted, batch);
  torch::Tensor indices;
  if (conv_state_indices_opt.has_value()) {
    indices = prepare_metadata(conv_state_indices_opt, device);
    CHECK_GE(indices.dim(), 1);
    CHECK_GE(indices.size(0), batch);
    indices = indices.narrow(0, 0, batch);
    if (indices.dim() > 1) {
      indices = indices.flatten(1);
      CHECK_GT(indices.size(1), 0);
    }
  } else {
    CHECK_LE(batch, conv_state.size(0));
    if (packed || apc || read_indices) {
      indices = torch::arange(batch, x_input.options().dtype(torch::kInt32));
    }
  }
  if (apc) {
    initial = active_metadata(initial, batch);
    last = active_metadata(last, batch);
  }
  torch::Tensor bias;
  if (bias_opt.has_value()) {
    check_tensor(*bias_opt, device);
    CHECK_GE(bias_opt->numel(), dim);
    bias = bias_opt->contiguous().flatten().narrow(0, 0, dim);
    bias = bias.to(torch::kFloat32);
  }

  // The update kernel rereads X after earlier state writes, so preserve aliased
  // input.
  const bool x_overlaps_state = may_overlap(x_input, conv_state);
  const bool direct_state_row = x_overlaps_state && !packed && !apc &&
                                !read_indices && batch == 1 && seqlen == 1 &&
                                is_state_channel_row(x_input, conv_state);
  if (x_overlaps_state && !direct_state_row) {
    x_input = x_input.clone();
  }
  torch::Tensor weight_input = weight;
  if (may_overlap(weight_input, conv_state)) {
    weight_input = weight_input.clone();
  }
  if (bias.defined() && may_overlap(bias, conv_state)) {
    bias = bias.clone();
  }
  for (torch::Tensor* metadata :
       {&indices, &query, &accepted, &initial, &last}) {
    if (metadata->defined() && may_overlap(*metadata, conv_state)) {
      *metadata = metadata->clone();
    }
  }
  torch::Tensor output;
  // Qwen uses separate read and write slots with channel-contiguous state.
  // Keep the single-launch update for this layout and the standard fast path
  // for ordinary decode.
  if (read_indices && indices.dim() == 1 && width == 4 && dim <= 2048 &&
      dim % 64 == 0 && activation && !bias_opt && x_input.stride(1) == 1 &&
      conv_state.stride(1) == 1 && conv_state.stride(2) >= dim &&
      weight_input.is_contiguous() && seqlen <= 4 &&
      ((packed && accepted.defined() && x_input.stride(0) >= dim &&
        (dim <= 1280 || batch <= 16)) ||
       (!packed && !accepted.defined() && seqlen == 1)) &&
      state_len <= conv_state.size(2) &&
      x_input.size(0) <= std::numeric_limits<int32_t>::max() &&
      conv_state.size(0) <= std::numeric_limits<int32_t>::max() &&
      x.scalar_type() == torch::kBFloat16 &&
      conv_state.scalar_type() == torch::kBFloat16 &&
      weight_input.scalar_type() == torch::kBFloat16) {
    const torch_mlu::DeviceProp* prop =
        torch_mlu::getDeviceProperties(torch_mlu::current_device());
    if (prop && prop->cluster_count >= 8 && prop->core_num_per_cluster == 4) {
      namespace conv = gdn_conv_decode;
      output = torch::empty_like(x_input);
      conv::ConvDecodeParams params{};
      params.x = x_input.const_data_ptr();
      params.conv_state = conv_state.mutable_data_ptr();
      params.weight = weight_input.const_data_ptr();
      params.conv_state_indices = indices.const_data_ptr<int32_t>();
      params.read_indices = read_indices->const_data_ptr<int32_t>();
      params.query_start_loc =
          packed ? query.const_data_ptr<int32_t>() : nullptr;
      params.num_accepted_tokens =
          accepted.defined() ? accepted.const_data_ptr<int32_t>() : nullptr;
      params.out = output.mutable_data_ptr();
      params.batch = static_cast<int32_t>(batch);
      params.dim = static_cast<int32_t>(dim);
      params.seqlen = static_cast<int32_t>(seqlen);
      params.width = 4;
      params.state_len = static_cast<int32_t>(state_len);
      params.total_tokens = static_cast<int32_t>(x_input.size(0));
      params.num_cache_lines = static_cast<int32_t>(conv_state.size(0));
      params.pad_slot_id = pad_slot_id;
      params.ch_splits = 1;
      params.stride_x_seq = packed ? 0 : x_input.stride(0);
      params.stride_x_dim = x_input.stride(1);
      params.stride_x_token = x_input.stride(packed ? 0 : 2);
      params.stride_w_dim = weight_input.stride(0);
      params.stride_w_width = weight_input.stride(1);
      params.stride_istate_seq = conv_state.stride(0);
      params.stride_istate_dim = conv_state.stride(1);
      params.stride_istate_tok = conv_state.stride(2);
      params.stride_state_indices = indices.stride(0);
      params.stride_state_indices_col = 1;
      params.stride_o_seq = packed ? 0 : output.stride(0);
      params.stride_o_dim = output.stride(1);
      params.stride_o_token = output.stride(packed ? 0 : 2);
      params.flags = conv::kFlagActivation |
                     (packed ? conv::kFlagVarlen | conv::kFlagSpec : 0u) |
                     (pad_slot_id >= 0 ? conv::kFlagHasPad : 0u);
      conv::launch_causal_conv1d_update_decode(params,
                                               conv::DataType::kBFloat16,
                                               conv::DataType::kBFloat16,
                                               prop->cluster_count,
                                               prop->core_num_per_cluster,
                                               torch_mlu::getCurMLUStream());
      return unsqueeze ? output.squeeze(-1) : output;
    }
  }
  if (read_indices) {
    // The full kernel supports separate source and destination columns.
    const torch::Tensor dst =
        indices.dim() == 1 ? indices : indices.select(1, 0);
    const torch::Tensor src =
        pad_slot_id >= 0
            ? read_indices->masked_fill(dst == pad_slot_id, pad_slot_id)
            : *read_indices;
    indices = torch::stack({src, dst}, 1);
    initial = torch::zeros({batch}, indices.options());
    last = torch::ones({batch}, indices.options());
  }
  // Small ordinary 3D tiles use the full kernel's contiguous time writeback.
  if (!read_indices &&
      bangc_causal_conv1d_update_decode(x_input,
                                        conv_state,
                                        weight_input,
                                        indices,
                                        query,
                                        accepted,
                                        bias_opt,
                                        activation,
                                        static_cast<int32_t>(seqlen),
                                        pad_slot_id,
                                        block_idx_last_scheduled_token_opt,
                                        initial_state_idx_opt,
                                        output)) {
    return (unsqueeze ? output.squeeze(-1) : output).to(x.dtype());
  }
  // The regular update kernel may read X again after writing state.
  // The single-token fast kernel captures each owned channel before that
  // channel is written and does not reread it.
  if (direct_state_row) {
    x_input = x_input.clone();
  }
  if (!indices.defined()) {
    indices = torch::arange(batch, x_input.options().dtype(torch::kInt32));
  }
  // Some kernels skip padding slots or rows outside the packed queries.
  const auto output_options = x_input.options().dtype(conv_state.dtype());
  output = (packed || read_indices || pad_slot_id >= 0)
               ? torch::zeros_like(x_input, output_options)
               : torch::empty_like(x_input, output_options);
  if (packed && !apc && x_input.size(0) == 0) {
    return output.to(x.dtype());
  }
  bangc::FullDecodeParams params{};
  params.x = x_input.const_data_ptr();
  params.weight = weight_input.const_data_ptr();
  params.bias = bias.defined()
                    ? static_cast<const float*>(bias.const_data_ptr())
                    : nullptr;
  params.state = conv_state.mutable_data_ptr();
  params.output = output.mutable_data_ptr();
  params.indices = indices.const_data_ptr<int32_t>();
  params.query = query.defined() ? query.const_data_ptr<int32_t>() : nullptr;
  params.accepted =
      accepted.defined() ? accepted.const_data_ptr<int32_t>() : nullptr;
  params.initial =
      initial.defined() ? initial.const_data_ptr<int32_t>() : nullptr;
  params.last = last.defined() ? last.const_data_ptr<int32_t>() : nullptr;
  params.accepted_count = accepted.defined() ? accepted.numel() : 0;
  params.batch = batch;
  params.dim = dim;
  params.width = width;
  params.seqlen = seqlen;
  params.state_len = state_len;
  params.state_capacity = conv_state.size(2);
  params.slots = conv_state.size(0);
  params.indices_columns = indices.dim() == 2 ? indices.size(1) : 1;
  params.total_tokens = packed ? x_input.size(0) : seqlen;
  params.pad_slot = pad_slot_id;
  params.x_seq_stride = packed ? 0 : x_input.stride(0);
  params.x_dim_stride = x_input.stride(1);
  params.x_tok_stride = x_input.stride(packed ? 0 : 2);
  params.w_dim_stride = weight_input.stride(0);
  params.w_width_stride = weight_input.stride(1);
  params.state_seq_stride = conv_state.stride(0);
  params.state_dim_stride = conv_state.stride(1);
  params.state_tok_stride = conv_state.stride(2);
  params.indices_stride = indices.stride(0);
  params.out_seq_stride = packed ? 0 : output.stride(0);
  params.out_dim_stride = output.stride(1);
  params.out_tok_stride = output.stride(packed ? 0 : 2);
  params.activation = activation;
  CHECK_EQ(bangc::launch_full_causal_conv1d_update_decode(
               torch_mlu::getCurMLUStream(), params, state_dtype, weight_dtype),
           cnrtSuccess);
  return (unsqueeze ? output.squeeze(-1) : output).to(x.dtype());
}
}  // namespace xllm::kernel::mlu
