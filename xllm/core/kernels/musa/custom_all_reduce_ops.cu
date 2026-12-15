/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <torch/types.h>

#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include "core/kernels/musa/custom_all_reduce.cuh"

namespace {

int64_t meta_size() { return static_cast<int64_t>(sizeof(vllm::Signal)); }

std::tuple<int64_t, at::Tensor> allocate_shared_buffer_and_handle(
    int64_t size) {
  int32_t device_index = 0;
  CUDACHECK(cudaGetDevice(&device_index));
  const c10::cuda::CUDAGuard guard(device_index);
  void* buffer = nullptr;
  CUDACHECK(cudaMalloc(&buffer, static_cast<size_t>(size)));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  CUDACHECK(cudaMemsetAsync(buffer, 0, static_cast<size_t>(size), stream));
  CUDACHECK(cudaStreamSynchronize(stream));
  at::Tensor handle =
      at::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))},
                at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  CUDACHECK(cudaIpcGetMemHandle(
      reinterpret_cast<cudaIpcMemHandle_t*>(handle.data_ptr()), buffer));
  return {reinterpret_cast<int64_t>(buffer), handle};
}

int64_t open_mem_handle(torch::Tensor& mem_handle) {
  void* ipc_ptr = nullptr;
  CUDACHECK(cudaIpcOpenMemHandle(
      &ipc_ptr,
      *reinterpret_cast<const cudaIpcMemHandle_t*>(mem_handle.data_ptr()),
      cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ipc_ptr);
}

void free_shared_buffer(int64_t ptr) {
  CUDACHECK(cudaFree(reinterpret_cast<void*>(ptr)));
}

int64_t init_custom_ar(const std::vector<int64_t>& fake_ipc_ptrs,
                       torch::Tensor& rank_data,
                       int64_t rank,
                       bool fully_connected) {
  int32_t world_size = static_cast<int32_t>(fake_ipc_ptrs.size());
  TORCH_CHECK(world_size <= vllm::kMaxCustomCollectiveRanks);
  TORCH_CHECK(world_size % 2 == 0);
  TORCH_CHECK(rank >= 0 && rank < world_size);
  vllm::Signal* ipc_ptrs[vllm::kMaxCustomCollectiveRanks];
  for (int32_t i = 0; i < world_size; ++i) {
    ipc_ptrs[i] = reinterpret_cast<vllm::Signal*>(fake_ipc_ptrs[i]);
  }
  auto* collective = new vllm::CustomAllreduce(
      ipc_ptrs,
      rank_data.data_ptr(),
      static_cast<size_t>(rank_data.numel() * rank_data.element_size()),
      static_cast<int>(rank),
      world_size,
      fully_connected);
  return reinterpret_cast<int64_t>(collective);
}

void set_algorithm(int64_t handle, int64_t algorithm) {
  reinterpret_cast<vllm::CustomAllreduce*>(handle)->set_algorithm(
      static_cast<int>(algorithm));
}

void register_buffer(int64_t handle,
                     const std::vector<int64_t>& fake_ipc_ptrs) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  TORCH_CHECK(static_cast<int32_t>(fake_ipc_ptrs.size()) ==
              collective->world_size_);
  void* ipc_ptrs[vllm::kMaxCustomCollectiveRanks];
  for (int32_t i = 0; i < static_cast<int32_t>(fake_ipc_ptrs.size()); ++i) {
    ipc_ptrs[i] = reinterpret_cast<void*>(fake_ipc_ptrs[i]);
  }
  collective->register_buffer(ipc_ptrs);
}

void all_reduce(int64_t handle,
                torch::Tensor& input,
                torch::Tensor& output,
                int64_t registered_buffer,
                int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(input.scalar_type() == output.scalar_type());
  TORCH_CHECK(input.numel() == output.numel());
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  const int64_t input_bytes = input.numel() * input.element_size();
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDACHECK(cudaStreamIsCapturing(stream, &capture_status));
  const bool graph_capture = capture_status == cudaStreamCaptureStatusActive;
  const char* static_buf_env =
      std::getenv("XLLM_MUSA_CUSTOM_AR_STATIC_GRAPH_BUF");
  const bool use_static_graph_buf =
      static_buf_env == nullptr || std::strcmp(static_buf_env, "0") != 0;
  const bool stage_to_registered =
      buffer != nullptr &&
      (!graph_capture ||
       (use_static_graph_buf && input_bytes <= registered_buffer_size));
  const int32_t numel = static_cast<int32_t>(output.numel());
  // Wave 5C-OPT1: Zero-copy 4-slot 1-barrier CustomAR for <= 1MB payloads!
  static const bool fused_1barrier = []() {
    const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_FUSED_1BARRIER");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  static const int64_t fused_max_bytes = []() {
    const char* e = std::getenv("XLLM_MUSA_CUSTOM_AR_FUSED_MAX_BYTES");
    return (e != nullptr && e[0] != '\0') ? std::stoll(e) : int64_t{524288};
  }();
  if (fused_1barrier && stage_to_registered &&
      registered_buffer_size >= 8 * 1024 * 1024 &&
      input_bytes > 0 && input_bytes <= std::min(fused_max_bytes, registered_buffer_size / 8) &&
      (collective->world_size_ == 2 || collective->world_size_ == 4 ||
       collective->world_size_ == 8) &&
      collective->fully_connected_) {
    switch (output.scalar_type()) {
      case at::kFloat:
        collective->allreduce_fused_1barrier<float>(
            stream, input.data_ptr<float>(), output.data_ptr<float>(),
            buffer, static_cast<size_t>(registered_buffer_size), numel);
        return;
      case at::kHalf:
        collective->allreduce_fused_1barrier<half>(
            stream, reinterpret_cast<const half*>(input.data_ptr()),
            reinterpret_cast<half*>(output.data_ptr()),
            buffer, static_cast<size_t>(registered_buffer_size), numel);
        return;
      case at::kBFloat16:
        collective->allreduce_fused_1barrier<nv_bfloat16>(
            stream, reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
            reinterpret_cast<nv_bfloat16*>(output.data_ptr()),
            buffer, static_cast<size_t>(registered_buffer_size), numel);
        return;
      default:
        break;
    }
  }
  if (stage_to_registered) {
    TORCH_CHECK(input_bytes <= registered_buffer_size);
    CUDACHECK(cudaMemcpyAsync(buffer,
                              input.data_ptr(),
                              static_cast<size_t>(input_bytes),
                              cudaMemcpyDeviceToDevice,
                              stream));
  } else if (buffer == nullptr) {
    buffer = input.data_ptr();
  }
  void* collective_input = stage_to_registered ? buffer : input.data_ptr();
  switch (output.scalar_type()) {
    case at::kFloat:
      collective->allreduce<float>(stream,
                                   reinterpret_cast<float*>(collective_input),
                                   output.data_ptr<float>(),
                                   numel);
      break;
    case at::kHalf:
      collective->allreduce<half>(stream,
                                  reinterpret_cast<half*>(collective_input),
                                  reinterpret_cast<half*>(output.data_ptr()),
                                  numel);
      break;
    case at::kBFloat16:
      collective->allreduce<nv_bfloat16>(
          stream,
          reinterpret_cast<nv_bfloat16*>(collective_input),
          reinterpret_cast<nv_bfloat16*>(output.data_ptr()),
          numel);
      break;
    default:
      TORCH_CHECK(false, "custom all-reduce dtype is not supported");
  }
}

void all_gather(int64_t handle,
                torch::Tensor& input,
                torch::Tensor& output,
                int64_t registered_buffer,
                int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int64_t input_bytes = input.numel() * input.element_size();
  const int64_t output_bytes = output.numel() * output.element_size();
  TORCH_CHECK(input_bytes > 0 && input_bytes % 16 == 0);
  TORCH_CHECK(output_bytes == input_bytes * collective->world_size_);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDACHECK(cudaStreamIsCapturing(stream, &capture_status));
  const bool graph_capture = capture_status == cudaStreamCaptureStatusActive;
  const char* static_buf_env =
      std::getenv("XLLM_MUSA_CUSTOM_AR_STATIC_GRAPH_BUF");
  const bool use_static_graph_buf =
      static_buf_env == nullptr || std::strcmp(static_buf_env, "0") != 0;
  const bool stage_to_registered =
      buffer != nullptr &&
      (!graph_capture ||
       (use_static_graph_buf && input_bytes <= registered_buffer_size));
  // Wave 5F-2: Zero-copy 4-slot rotating 1-barrier AllGather (<= 1MB)!
  static const bool fused_ag_1barrier = []() {
    const char* e = std::getenv("XLLM_MUSA_CUSTOM_AG_FUSED_1BARRIER");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  // W6S5_AG_1BARRIER_LIMIT: allows 2MB 1-barrier AG when registered_buffer_size=16MB
  if (fused_ag_1barrier && stage_to_registered &&
      registered_buffer_size >= 8 * 1024 * 1024 &&
      input_bytes > 0 && input_bytes <= (registered_buffer_size / 8) &&
      (collective->world_size_ == 2 || collective->world_size_ == 4 ||
       collective->world_size_ == 8) &&
      collective->fully_connected_) {
    collective->allgather_fused_1barrier(
        stream, input.data_ptr(), output.data_ptr(), buffer,
        static_cast<size_t>(registered_buffer_size), static_cast<size_t>(input_bytes));
    return;
  }
  if (stage_to_registered) {
    TORCH_CHECK(input_bytes <= registered_buffer_size);
    CUDACHECK(cudaMemcpyAsync(buffer,
                              input.data_ptr(),
                              static_cast<size_t>(input_bytes),
                              cudaMemcpyDeviceToDevice,
                              stream));
  } else if (buffer == nullptr) {
    buffer = input.data_ptr();
  }
  void* collective_input = stage_to_registered ? buffer : input.data_ptr();
  collective->allgather(
      stream, collective_input, output.data_ptr(), input_bytes);
}

bool all_gather_topk_u16(int64_t handle,
                         torch::Tensor& input,
                         torch::Tensor& output,
                         int64_t registered_buffer,
                         int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const auto stream = c10::musa::getCurrentMUSAStream();
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  if (buffer == nullptr || input.scalar_type() != torch::kInt32 ||
      output.scalar_type() != torch::kInt32 || !input.is_contiguous() ||
      !output.is_contiguous()) {
    return false;
  }
  return collective->allgather_topk_u16_fused_1barrier(
      stream, input.data_ptr(), output.data_ptr(), buffer,
      static_cast<size_t>(registered_buffer_size),
      static_cast<size_t>(input.numel()));
}

void reduce_scatter(int64_t handle,
                    torch::Tensor& input,
                    torch::Tensor& output,
                    int64_t registered_buffer,
                    int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int64_t input_bytes = input.numel() * input.element_size();
  const int64_t output_bytes = output.numel() * output.element_size();
  TORCH_CHECK(output_bytes > 0 && output_bytes % 16 == 0);
  TORCH_CHECK(input_bytes == output_bytes * collective->world_size_);
  TORCH_CHECK(input.scalar_type() == output.scalar_type());
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  CUDACHECK(cudaStreamIsCapturing(stream, &capture_status));
  const bool graph_capture = capture_status == cudaStreamCaptureStatusActive;
  const char* static_buf_env =
      std::getenv("XLLM_MUSA_CUSTOM_AR_STATIC_GRAPH_BUF");
  const bool use_static_graph_buf =
      static_buf_env == nullptr || std::strcmp(static_buf_env, "0") != 0;
  const bool stage_to_registered =
      buffer != nullptr &&
      (!graph_capture ||
       (use_static_graph_buf && input_bytes <= registered_buffer_size));
  const int slice_numel = static_cast<int>(output.numel());
  // Wave 5F-2: Zero-copy 4-slot rotating 1-barrier ReduceScatter (<= 1MB, covers DP8 C=8 & C=16)!
  static const bool fused_rs_1barrier = []() {
    const char* e = std::getenv("XLLM_MUSA_CUSTOM_RS_FUSED_1BARRIER");
    return e == nullptr || std::strcmp(e, "0") != 0;
  }();
  // Wave 9H: w9h_chunked_push_rs_kernel handles up to registered_buffer_size with ZERO MCCL!
  static const bool w9f_push_coll_rs = []() {
    const char* e = std::getenv("XLLM_DSV41_W9F_PUSH_COLL");
    return e != nullptr && std::strcmp(e, "0") != 0;
  }();
  const int64_t rs_1b_max =
      w9f_push_coll_rs ? registered_buffer_size : (registered_buffer_size / 8);
  if (fused_rs_1barrier && stage_to_registered &&
      registered_buffer_size >= 8 * 1024 * 1024 &&
      input_bytes > 0 && input_bytes <= rs_1b_max &&
      (collective->world_size_ == 2 || collective->world_size_ == 4 ||
       collective->world_size_ == 8) &&
      collective->fully_connected_) {
    switch (input.scalar_type()) {
      case at::kFloat:
        collective->reduce_scatter_fused_1barrier<float>(
            stream, input.data_ptr<float>(), output.data_ptr<float>(),
            buffer, static_cast<size_t>(registered_buffer_size), slice_numel);
        return;
      case at::kHalf:
        collective->reduce_scatter_fused_1barrier<half>(
            stream, reinterpret_cast<const half*>(input.data_ptr()),
            reinterpret_cast<half*>(output.data_ptr()),
            buffer, static_cast<size_t>(registered_buffer_size), slice_numel);
        return;
      case at::kBFloat16:
        collective->reduce_scatter_fused_1barrier<nv_bfloat16>(
            stream, reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
            reinterpret_cast<nv_bfloat16*>(output.data_ptr()),
            buffer, static_cast<size_t>(registered_buffer_size), slice_numel);
        return;
      default:
        break;
    }
  }
  if (stage_to_registered) {
    TORCH_CHECK(input_bytes <= registered_buffer_size);
    CUDACHECK(cudaMemcpyAsync(buffer,
                              input.data_ptr(),
                              static_cast<size_t>(input_bytes),
                              cudaMemcpyDeviceToDevice,
                              stream));
  } else if (buffer == nullptr) {
    buffer = input.data_ptr();
  }
  void* collective_input = stage_to_registered ? buffer : input.data_ptr();
  switch (input.scalar_type()) {
    case at::kFloat:
      collective->reduce_scatter<float>(
          stream,
          reinterpret_cast<float*>(collective_input),
          reinterpret_cast<float*>(output.data_ptr()),
          slice_numel);
      break;
    case at::kHalf:
      collective->reduce_scatter<half>(
          stream,
          reinterpret_cast<half*>(collective_input),
          reinterpret_cast<half*>(output.data_ptr()),
          slice_numel);
      break;
    case at::kBFloat16:
      collective->reduce_scatter<nv_bfloat16>(
          stream,
          reinterpret_cast<nv_bfloat16*>(collective_input),
          reinterpret_cast<nv_bfloat16*>(output.data_ptr()),
          slice_numel);
      break;
    default:
      TORCH_CHECK(false, "custom reduce-scatter dtype is not supported");
  }
}


void all_reduce_mhc_post_norm(int64_t handle,
                              torch::Tensor& input,
                              torch::Tensor& opt_addend,
                              torch::Tensor& residual,
                              torch::Tensor& h_post,
                              torch::Tensor& h_comb,
                              torch::Tensor& h_pre,
                              torch::Tensor& norm_w,
                              double eps,
                              torch::Tensor& res1_out,
                              torch::Tensor& norm_out,
                              int64_t registered_buffer,
                              int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int M = static_cast<int>(input.size(0));
  const int hidden = static_cast<int>(input.size(1));
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && hidden % 8 == 0);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  TORCH_CHECK(buffer != nullptr && registered_buffer_size >= 8 * 1024 * 1024);
  const nv_bfloat16* add_ptr = opt_addend.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(opt_addend.data_ptr())
      : nullptr;
  const float* hpre_ptr = h_pre.numel() > 0 ? h_pre.data_ptr<float>() : nullptr;
  const nv_bfloat16* nw_ptr = norm_w.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(norm_w.data_ptr())
      : nullptr;
  nv_bfloat16* nout_ptr = norm_out.numel() > 0
      ? reinterpret_cast<nv_bfloat16*>(norm_out.data_ptr())
      : nullptr;
  collective->allreduce_mhc_post_norm_1barrier(
      stream,
      reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
      add_ptr,
      reinterpret_cast<const nv_bfloat16*>(residual.data_ptr()),
      h_post.data_ptr<float>(),
      h_comb.data_ptr<float>(),
      hpre_ptr,
      nw_ptr,
      reinterpret_cast<nv_bfloat16*>(res1_out.data_ptr()),
      nout_ptr,
      M,
      hidden,
      static_cast<float>(eps),
      buffer,
      static_cast<size_t>(registered_buffer_size));
}

void reduce_scatter_add_mhc_post_norm(int64_t handle,
                                      torch::Tensor& input,
                                      torch::Tensor& opt_local_addend,
                                      torch::Tensor& residual,
                                      torch::Tensor& h_post,
                                      torch::Tensor& h_comb,
                                      torch::Tensor& h_pre,
                                      torch::Tensor& norm_w,
                                      double eps,
                                      torch::Tensor& res1_out,
                                      torch::Tensor& norm_out,
                                      int64_t registered_buffer,
                                      int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int local_M = static_cast<int>(residual.size(0));
  const int hidden = static_cast<int>(residual.size(2));
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 && hidden % 8 == 0);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  TORCH_CHECK(buffer != nullptr && registered_buffer_size >= 8 * 1024 * 1024);
  const nv_bfloat16* add_ptr = opt_local_addend.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(opt_local_addend.data_ptr())
      : nullptr;
  const float* hpre_ptr = h_pre.numel() > 0 ? h_pre.data_ptr<float>() : nullptr;
  const nv_bfloat16* nw_ptr = norm_w.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(norm_w.data_ptr())
      : nullptr;
  nv_bfloat16* nout_ptr = norm_out.numel() > 0
      ? reinterpret_cast<nv_bfloat16*>(norm_out.data_ptr())
      : nullptr;
  collective->reduce_scatter_add_mhc_post_norm_1barrier(
      stream,
      reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
      add_ptr,
      reinterpret_cast<const nv_bfloat16*>(residual.data_ptr()),
      h_post.data_ptr<float>(),
      h_comb.data_ptr<float>(),
      hpre_ptr,
      nw_ptr,
      reinterpret_cast<nv_bfloat16*>(res1_out.data_ptr()),
      nout_ptr,
      local_M,
      hidden,
      static_cast<float>(eps),
      buffer,
      static_cast<size_t>(registered_buffer_size));
}

void pair_all_reduce_add(int64_t handle,
                         torch::Tensor& input,
                         torch::Tensor& residual,
                         torch::Tensor& opt_bias,
                         torch::Tensor& out,
                         int64_t registered_buffer,
                         int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  TORCH_CHECK(buffer != nullptr && registered_buffer_size >= 8 * 1024 * 1024);
  const nv_bfloat16* bias_ptr =
      opt_bias.numel() > 0 ? reinterpret_cast<const nv_bfloat16*>(opt_bias.data_ptr())
                           : nullptr;
  collective->pair_allreduce_add_bf16(
      stream,
      reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
      reinterpret_cast<const nv_bfloat16*>(residual.data_ptr()),
      bias_ptr,
      reinterpret_cast<nv_bfloat16*>(out.data_ptr()),
      static_cast<int>(input.size(0)),
      static_cast<int>(input.size(1)),
      buffer,
      static_cast<size_t>(registered_buffer_size));
}

void all_gather_argmax(int64_t handle,
                       torch::Tensor& packed_in,
                       torch::Tensor& prev_out,
                       torch::Tensor& tokens_out,
                       int64_t step_col,
                       int64_t registered_buffer,
                       int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(packed_in.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int B = static_cast<int>(packed_in.size(0));
  const int n_spec = static_cast<int>(tokens_out.size(1));
  TORCH_CHECK(B > 0 && B <= 1024 && packed_in.size(1) == 4);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  TORCH_CHECK(buffer != nullptr && registered_buffer_size >= 8 * 1024 * 1024);
  int64_t* prev_ptr = prev_out.numel() > 0 ? prev_out.data_ptr<int64_t>() : nullptr;
  collective->allgather_argmax_1barrier(
      stream,
      packed_in.data_ptr(),
      prev_ptr,
      tokens_out.data_ptr<int64_t>(),
      B,
      n_spec,
      static_cast<int>(step_col),
      buffer,
      static_cast<size_t>(registered_buffer_size));
}


void persistent_dspark_markov_ksteps(
    int64_t handle,
    torch::Tensor& local_logits,
    torch::Tensor& prev_ids,
    torch::Tensor& markov_embed,
    torch::Tensor& markov_head_shard,
    torch::Tensor& tokens_out,
    int64_t vocab_offset,
    int64_t start_step,
    int64_t num_steps,
    int64_t start_dst_col,
    int64_t col_mode,
    bool fp32_logits,
    int64_t registered_buffer,
    int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(local_logits.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  TORCH_CHECK(local_logits.dim() == 3);
  const int B = static_cast<int>(local_logits.size(0));
  const int64_t v_local = local_logits.size(2);
  TORCH_CHECK(B > 0 && B <= 16);
  TORCH_CHECK(markov_embed.scalar_type() == torch::kBFloat16 && markov_embed.is_contiguous());
  TORCH_CHECK(markov_head_shard.scalar_type() == torch::kBFloat16 && markov_head_shard.is_contiguous());
  TORCH_CHECK(markov_head_shard.size(0) == v_local && markov_head_shard.size(1) == 256);
  TORCH_CHECK(local_logits.stride(2) == 1);
  const bool logit_is_bf16 = (local_logits.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(logit_is_bf16 || local_logits.scalar_type() == torch::kFloat32);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  TORCH_CHECK(buffer != nullptr && registered_buffer_size >= 8 * 1024 * 1024);
  collective->persistent_dspark_markov_ksteps_1barrier(
      stream,
      local_logits.data_ptr(),
      logit_is_bf16,
      prev_ids.data_ptr<int64_t>(),
      markov_embed.data_ptr(),
      markov_head_shard.data_ptr(),
      tokens_out.data_ptr<int64_t>(),
      B,
      v_local,
      vocab_offset,
      local_logits.stride(0),
      local_logits.stride(1),
      static_cast<int>(start_step),
      static_cast<int>(num_steps),
      static_cast<int>(tokens_out.size(1)),
      static_cast<int>(start_dst_col),
      static_cast<int>(col_mode),
      fp32_logits,
      buffer,
      static_cast<size_t>(registered_buffer_size));
}

void w4a8_combine_ar_mhc(int64_t handle,
                         torch::Tensor& expert_output,
                         torch::Tensor& expert_ids,
                         torch::Tensor& route_rows,
                         torch::Tensor& route_weights,
                         int64_t first_expert,
                         torch::Tensor& opt_addend,
                         torch::Tensor& residual,
                         torch::Tensor& h_post,
                         torch::Tensor& h_comb,
                         torch::Tensor& h_pre,
                         torch::Tensor& norm_w,
                         double eps,
                         torch::Tensor& res1_out,
                         torch::Tensor& norm_out,
                         int64_t registered_buffer,
                         int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(expert_output.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int M = static_cast<int>(expert_ids.size(0));
  const int topk = static_cast<int>(expert_ids.size(1));
  const int capacity = static_cast<int>(expert_output.size(1));
  const int hidden = static_cast<int>(expert_output.size(2));
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  const nv_bfloat16* add_ptr = opt_addend.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(opt_addend.data_ptr()) : nullptr;
  const float* hpre_ptr = h_pre.numel() > 0 ? h_pre.data_ptr<float>() : nullptr;
  const nv_bfloat16* nw_ptr = norm_w.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(norm_w.data_ptr()) : nullptr;
  nv_bfloat16* nout_ptr = norm_out.numel() > 0
      ? reinterpret_cast<nv_bfloat16*>(norm_out.data_ptr()) : nullptr;
  collective->w4a8_combine_ar_mhc_1barrier(
      stream,
      reinterpret_cast<const nv_bfloat16*>(expert_output.data_ptr()),
      expert_ids.data_ptr<int64_t>(),
      route_rows.data_ptr<int32_t>(),
      route_weights.data_ptr<float>(),
      add_ptr,
      reinterpret_cast<const nv_bfloat16*>(residual.data_ptr()),
      h_post.data_ptr<float>(),
      h_comb.data_ptr<float>(),
      hpre_ptr,
      nw_ptr,
      reinterpret_cast<nv_bfloat16*>(res1_out.data_ptr()),
      nout_ptr,
      M, hidden, topk, static_cast<int>(first_expert), capacity,
      static_cast<float>(eps), buffer, static_cast<size_t>(registered_buffer_size));
}

void w4a8_combine_rs_mhc(int64_t handle,
                         torch::Tensor& expert_output,
                         torch::Tensor& expert_ids,
                         torch::Tensor& route_rows,
                         torch::Tensor& route_weights,
                         int64_t first_expert,
                         torch::Tensor& opt_local_addend,
                         torch::Tensor& residual,
                         torch::Tensor& h_post,
                         torch::Tensor& h_comb,
                         torch::Tensor& h_pre,
                         torch::Tensor& norm_w,
                         double eps,
                         torch::Tensor& res1_out,
                         torch::Tensor& norm_out,
                         int64_t registered_buffer,
                         int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(expert_output.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int local_M = static_cast<int>(residual.size(0));
  const int topk = static_cast<int>(expert_ids.size(1));
  const int capacity = static_cast<int>(expert_output.size(1));
  const int hidden = static_cast<int>(expert_output.size(2));
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  const nv_bfloat16* add_ptr = opt_local_addend.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(opt_local_addend.data_ptr()) : nullptr;
  const float* hpre_ptr = h_pre.numel() > 0 ? h_pre.data_ptr<float>() : nullptr;
  const nv_bfloat16* nw_ptr = norm_w.numel() > 0
      ? reinterpret_cast<const nv_bfloat16*>(norm_w.data_ptr()) : nullptr;
  nv_bfloat16* nout_ptr = norm_out.numel() > 0
      ? reinterpret_cast<nv_bfloat16*>(norm_out.data_ptr()) : nullptr;
  collective->w4a8_combine_rs_mhc_1barrier(
      stream,
      reinterpret_cast<const nv_bfloat16*>(expert_output.data_ptr()),
      expert_ids.data_ptr<int64_t>(),
      route_rows.data_ptr<int32_t>(),
      route_weights.data_ptr<float>(),
      add_ptr,
      reinterpret_cast<const nv_bfloat16*>(residual.data_ptr()),
      h_post.data_ptr<float>(),
      h_comb.data_ptr<float>(),
      hpre_ptr,
      nw_ptr,
      reinterpret_cast<nv_bfloat16*>(res1_out.data_ptr()),
      nout_ptr,
      local_M, hidden, topk, static_cast<int>(first_expert), capacity,
      static_cast<float>(eps), buffer, static_cast<size_t>(registered_buffer_size));
}

void dispose(int64_t handle) {
  delete reinterpret_cast<vllm::CustomAllreduce*>(handle);
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>>
get_graph_buffer_ipc_meta(int64_t handle) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  auto [ipc_handles, offsets] = collective->get_graph_buffer_ipc_meta();
  std::vector<int64_t> handle_bytes(ipc_handles.begin(), ipc_handles.end());
  return {std::move(handle_bytes), std::move(offsets)};
}

void register_graph_buffers(int64_t handle,
                            const std::vector<std::vector<int64_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets) {
  auto* collective = reinterpret_cast<vllm::CustomAllreduce*>(handle);
  std::vector<std::string> handle_bytes;
  handle_bytes.reserve(handles.size());
  for (const std::vector<int64_t>& one_rank : handles) {
    std::string bytes(one_rank.size(), '\0');
    for (size_t i = 0; i < one_rank.size(); ++i) {
      bytes[i] = static_cast<char>(one_rank[i]);
    }
    handle_bytes.push_back(std::move(bytes));
  }
  collective->register_graph_buffers(handle_bytes, offsets);
}

}  // namespace

namespace xllm {
void register_musa_custom_all_reduce_kernel() {}
}  // namespace xllm

TORCH_LIBRARY(_C_custom_ar, m) {
  m.def(
      "init_custom_ar(int[] ipc_tensors, Tensor rank_data, "
      "int rank, bool fully_connected) -> int");
  m.def(
      "all_reduce(int fa, Tensor inp, Tensor! out, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  m.def(
      "all_gather(int fa, Tensor inp, Tensor! out, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  m.def(
      "reduce_scatter(int fa, Tensor inp, Tensor! out, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  m.def(
      "all_reduce_mhc_post_norm(int fa, Tensor inp, Tensor opt_addend, "
      "Tensor residual, Tensor h_post, Tensor h_comb, Tensor h_pre, "
      "Tensor norm_w, float eps, Tensor! res1_out, Tensor! norm_out, "
      "int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def(
      "reduce_scatter_add_mhc_post_norm(int fa, Tensor inp, Tensor opt_local_addend, "
      "Tensor residual, Tensor h_post, Tensor h_comb, Tensor h_pre, "
      "Tensor norm_w, float eps, Tensor! res1_out, Tensor! norm_out, "
      "int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def(
      "persistent_dspark_markov_ksteps(int fa, Tensor local_logits, Tensor! prev_ids, "
      "Tensor markov_embed, Tensor markov_head_shard, Tensor! tokens_out, "
      "int vocab_offset, int start_step, int num_steps, int start_dst_col, "
      "int col_mode, bool fp32_logits, int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def(
      "all_gather_argmax(int fa, Tensor packed_in, Tensor! prev_out, "
      "Tensor! tokens_out, int step_col, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  m.def(
      "w4a8_combine_ar_mhc(int fa, Tensor expert_output, Tensor expert_ids, "
      "Tensor route_rows, Tensor route_weights, int first_expert, Tensor opt_addend, "
      "Tensor residual, Tensor h_post, Tensor h_comb, Tensor h_pre, Tensor norm_w, "
      "float eps, Tensor! res1_out, Tensor! norm_out, int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def(
      "w4a8_combine_rs_mhc(int fa, Tensor expert_output, Tensor expert_ids, "
      "Tensor route_rows, Tensor route_weights, int first_expert, Tensor opt_local_addend, "
      "Tensor residual, Tensor h_post, Tensor h_comb, Tensor h_pre, Tensor norm_w, "
      "float eps, Tensor! res1_out, Tensor! norm_out, int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def("pair_all_reduce_add(int fa, Tensor input, Tensor residual, Tensor opt_bias, Tensor! out, int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def("all_gather_topk_u16(int fa, Tensor inp, Tensor! out, int reg_buffer, int reg_buffer_sz_bytes) -> bool");
  m.def("dispose(int fa) -> ()");
  m.def("meta_size() -> int");
  m.def("register_buffer(int fa, int[] ipc_tensors) -> ()");
  m.def("get_graph_buffer_ipc_meta(int fa) -> (int[], int[])");
  m.def(
      "register_graph_buffers(int fa, int[][] handles, int[][] offsets) -> ()");
  m.def("allocate_shared_buffer_and_handle(int size) -> (int, Tensor)");
  m.def("open_mem_handle(Tensor mem_handle) -> int");
  m.def("free_shared_buffer(int ptr) -> ()");
  m.def("set_algorithm(int fa, int algorithm) -> ()");
}

TORCH_LIBRARY_IMPL(_C_custom_ar, PrivateUse1, m) {
  m.impl("init_custom_ar", init_custom_ar);
  m.impl("all_reduce", all_reduce);
  m.impl("all_gather", all_gather);
  m.impl("all_gather_topk_u16", all_gather_topk_u16);
  m.impl("reduce_scatter", reduce_scatter);
  m.impl("all_reduce_mhc_post_norm", all_reduce_mhc_post_norm);
  m.impl("reduce_scatter_add_mhc_post_norm", reduce_scatter_add_mhc_post_norm);
  m.impl("all_gather_argmax", all_gather_argmax);
  m.impl("persistent_dspark_markov_ksteps", persistent_dspark_markov_ksteps);
  m.impl("pair_all_reduce_add", pair_all_reduce_add);
  m.impl("w4a8_combine_ar_mhc", w4a8_combine_ar_mhc);
  m.impl("w4a8_combine_rs_mhc", w4a8_combine_rs_mhc);
}

TORCH_LIBRARY_IMPL(_C_custom_ar, CPU, m) {
  m.impl("open_mem_handle", open_mem_handle);
}

TORCH_LIBRARY_IMPL(_C_custom_ar, CompositeExplicitAutograd, m) {
  m.impl("dispose", dispose);
  m.impl("meta_size", meta_size);
  m.impl("register_buffer", register_buffer);
  m.impl("get_graph_buffer_ipc_meta", get_graph_buffer_ipc_meta);
  m.impl("register_graph_buffers", register_graph_buffers);
  m.impl("allocate_shared_buffer_and_handle",
         allocate_shared_buffer_and_handle);
  m.impl("free_shared_buffer", free_shared_buffer);
  m.impl("set_algorithm", set_algorithm);
}
