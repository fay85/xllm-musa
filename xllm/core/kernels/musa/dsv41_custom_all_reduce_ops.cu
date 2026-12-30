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

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/cuda/CUDAGuard.h>
#include <glog/logging.h>
#include <torch/library.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include "core/kernels/musa/dsv41_custom_all_reduce.cuh"

namespace {

using xllm::kernel::musa::dsv41::CustomAllreduce;
using xllm::kernel::musa::dsv41::kMaxCustomCollectiveRanks;
using xllm::kernel::musa::dsv41::Signal;

constexpr int64_t kMinFusedBufferBytes = 8 * 1024 * 1024;
constexpr int64_t kDefaultFusedArMaxBytes = 524288;

bool should_stage_to_registered(cudaStream_t stream,
                                void* buffer,
                                int64_t input_bytes,
                                int64_t registered_buffer_size) {
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  DSV41_CUDACHECK(cudaStreamIsCapturing(stream, &capture_status));
  const bool graph_capture = capture_status == cudaStreamCaptureStatusActive;
  static const bool kUseStaticGraphBuf = []() {
    const char* env_val = std::getenv("XLLM_MUSA_CUSTOM_AR_STATIC_GRAPH_BUF");
    return env_val == nullptr || std::strcmp(env_val, "0") != 0;
  }();
  return buffer != nullptr &&
         (!graph_capture ||
          (kUseStaticGraphBuf && input_bytes <= registered_buffer_size));
}

void* stage_collective_input(cudaStream_t stream,
                             void* input_ptr,
                             void* buffer,
                             int64_t input_bytes,
                             int64_t registered_buffer_size,
                             bool stage_to_registered) {
  if (stage_to_registered) {
    CHECK_LE(input_bytes, registered_buffer_size);
    DSV41_CUDACHECK(cudaMemcpyAsync(buffer,
                                    input_ptr,
                                    static_cast<size_t>(input_bytes),
                                    cudaMemcpyDeviceToDevice,
                                    stream));
    return buffer;
  }
  return input_ptr;
}

int64_t meta_size() { return static_cast<int64_t>(sizeof(Signal)); }

std::tuple<int64_t, torch::Tensor> allocate_shared_buffer_and_handle(
    int64_t size) {
  int device_index = 0;
  DSV41_CUDACHECK(cudaGetDevice(&device_index));
  const c10::cuda::CUDAGuard guard(device_index);
  void* buffer = nullptr;
  DSV41_CUDACHECK(cudaMalloc(&buffer, static_cast<size_t>(size)));
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  DSV41_CUDACHECK(
      cudaMemsetAsync(buffer, 0, static_cast<size_t>(size), stream));
  DSV41_CUDACHECK(cudaStreamSynchronize(stream));
  torch::Tensor handle = torch::empty(
      {static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))},
      torch::TensorOptions().dtype(torch::kByte).device(torch::kCPU));
  DSV41_CUDACHECK(cudaIpcGetMemHandle(
      reinterpret_cast<cudaIpcMemHandle_t*>(handle.data_ptr()), buffer));
  return {reinterpret_cast<int64_t>(buffer), handle};
}

int64_t open_mem_handle(torch::Tensor& mem_handle) {
  CHECK(mem_handle.defined()) << "IPC handle tensor must be defined";
  CHECK(mem_handle.is_cpu()) << "IPC handle tensor must reside on CPU";
  CHECK(mem_handle.is_contiguous()) << "IPC handle tensor must be contiguous";
  CHECK_EQ(static_cast<size_t>(mem_handle.nbytes()), sizeof(cudaIpcMemHandle_t))
      << "IPC handle tensor byte size mismatch";
  void* ipc_ptr = nullptr;
  DSV41_CUDACHECK(cudaIpcOpenMemHandle(
      &ipc_ptr,
      *reinterpret_cast<const cudaIpcMemHandle_t*>(mem_handle.data_ptr()),
      cudaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<int64_t>(ipc_ptr);
}

void close_mem_handle(int64_t ptr) {
  if (ptr == 0) {
    return;
  }
  const cudaError_t err = cudaIpcCloseMemHandle(reinterpret_cast<void*>(ptr));
  if (err != cudaSuccess) {
    LOG(WARNING) << "close_mem_handle failed: " << cudaGetErrorString(err);
  }
}

void free_shared_buffer(int64_t ptr) {
  if (ptr == 0) {
    return;
  }
  const cudaError_t err = cudaFree(reinterpret_cast<void*>(ptr));
  if (err != cudaSuccess) {
    LOG(WARNING) << "free_shared_buffer failed: " << cudaGetErrorString(err);
  }
}

int64_t init_custom_ar(const std::vector<int64_t>& fake_ipc_ptrs,
                       torch::Tensor& rank_data,
                       int64_t rank,
                       bool fully_connected) {
  const int32_t world_size = static_cast<int32_t>(fake_ipc_ptrs.size());
  CHECK_LE(world_size, kMaxCustomCollectiveRanks);
  CHECK_EQ(world_size % 2, 0);
  CHECK(rank >= 0 && rank < world_size);
  Signal* ipc_ptrs[kMaxCustomCollectiveRanks];
  for (int32_t idx = 0; idx < world_size; ++idx) {
    ipc_ptrs[idx] = reinterpret_cast<Signal*>(fake_ipc_ptrs[idx]);
  }
  auto* collective = new CustomAllreduce(
      ipc_ptrs,
      rank_data.data_ptr(),
      static_cast<size_t>(rank_data.numel() * rank_data.element_size()),
      static_cast<int32_t>(rank),
      world_size,
      fully_connected);
  return reinterpret_cast<int64_t>(collective);
}

void set_algorithm(int64_t handle, int64_t algorithm) {
  reinterpret_cast<CustomAllreduce*>(handle)->set_algorithm(
      static_cast<int32_t>(algorithm));
}

void set_mp_count(int64_t handle, int64_t mp_count) {
  reinterpret_cast<CustomAllreduce*>(handle)->set_mp_count(
      static_cast<int32_t>(mp_count));
}

void register_buffer(int64_t handle,
                     const std::vector<int64_t>& fake_ipc_ptrs) {
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  CHECK_EQ(static_cast<int32_t>(fake_ipc_ptrs.size()), collective->world_size_);
  void* ipc_ptrs[kMaxCustomCollectiveRanks];
  for (int32_t idx = 0; idx < static_cast<int32_t>(fake_ipc_ptrs.size());
       ++idx) {
    ipc_ptrs[idx] = reinterpret_cast<void*>(fake_ipc_ptrs[idx]);
  }
  collective->register_buffer(ipc_ptrs);
}

void all_reduce(int64_t handle,
                torch::Tensor& input,
                torch::Tensor& output,
                int64_t registered_buffer,
                int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  CHECK_EQ(input.scalar_type(), output.scalar_type());
  CHECK_EQ(input.numel(), output.numel());
  CHECK_EQ(input.device(), output.device());
  CHECK_LE(output.numel(),
           static_cast<int64_t>(std::numeric_limits<int32_t>::max()))
      << "custom all-reduce supports at most INT32_MAX elements per call, got "
      << output.numel();
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  const int64_t input_bytes = input.numel() * input.element_size();
  const bool stage_to_registered = should_stage_to_registered(
      stream, buffer, input_bytes, registered_buffer_size);
  const int32_t numel = static_cast<int32_t>(output.numel());
  static const bool kUsePushAr = []() {
    const char* env_val = std::getenv("XLLM_DSV41_PUSH_AR");
    return env_val == nullptr || std::strcmp(env_val, "0") != 0;
  }();
  static const int64_t kPushArMaxBytes = []() {
    const char* env_val = std::getenv("XLLM_DSV41_PUSH_AR_MAX_BYTES");
    return (env_val != nullptr && env_val[0] != '\0')
               ? std::stoll(env_val)
               : static_cast<int64_t>(8 * 1024 * 1024);
  }();
  if (kUsePushAr && stage_to_registered &&
      registered_buffer_size >= kMinFusedBufferBytes && input_bytes > 0 &&
      input_bytes <= std::min(kPushArMaxBytes, registered_buffer_size / 8) &&
      collective->world_size_ == 8 && collective->fully_connected_) {
    if (output.scalar_type() == torch::kBFloat16) {
      collective->allreduce_push_ar8<nv_bfloat16>(
          stream,
          reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
          reinterpret_cast<nv_bfloat16*>(output.data_ptr()),
          buffer,
          static_cast<size_t>(registered_buffer_size),
          numel);
      return;
    }
    if (output.scalar_type() == torch::kFloat) {
      collective->allreduce_push_ar8<float>(
          stream,
          input.data_ptr<float>(),
          output.data_ptr<float>(),
          buffer,
          static_cast<size_t>(registered_buffer_size),
          numel);
      return;
    }
  }
  static const bool kFused1Barrier = []() {
    const char* env_val = std::getenv("XLLM_MUSA_CUSTOM_AR_FUSED_1BARRIER");
    return env_val == nullptr || std::strcmp(env_val, "0") != 0;
  }();
  static const int64_t kFusedMaxBytes = []() {
    const char* env_val = std::getenv("XLLM_MUSA_CUSTOM_AR_FUSED_MAX_BYTES");
    return (env_val != nullptr && env_val[0] != '\0') ? std::stoll(env_val)
                                                      : kDefaultFusedArMaxBytes;
  }();
  if (kFused1Barrier && stage_to_registered &&
      registered_buffer_size >= kMinFusedBufferBytes && input_bytes > 0 &&
      input_bytes <= std::min(kFusedMaxBytes, registered_buffer_size / 8) &&
      (collective->world_size_ == 2 || collective->world_size_ == 4 ||
       collective->world_size_ == 8) &&
      collective->fully_connected_) {
    switch (output.scalar_type()) {
      case torch::kFloat:
        collective->allreduce_fused_1barrier<float>(
            stream,
            input.data_ptr<float>(),
            output.data_ptr<float>(),
            buffer,
            static_cast<size_t>(registered_buffer_size),
            numel);
        return;
      case torch::kHalf:
        collective->allreduce_fused_1barrier<half>(
            stream,
            reinterpret_cast<const half*>(input.data_ptr()),
            reinterpret_cast<half*>(output.data_ptr()),
            buffer,
            static_cast<size_t>(registered_buffer_size),
            numel);
        return;
      case torch::kBFloat16:
        collective->allreduce_fused_1barrier<nv_bfloat16>(
            stream,
            reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
            reinterpret_cast<nv_bfloat16*>(output.data_ptr()),
            buffer,
            static_cast<size_t>(registered_buffer_size),
            numel);
        return;
      default:
        break;
    }
  }
  void* collective_input = stage_collective_input(stream,
                                                  input.data_ptr(),
                                                  buffer,
                                                  input_bytes,
                                                  registered_buffer_size,
                                                  stage_to_registered);
  switch (output.scalar_type()) {
    case torch::kFloat:
      collective->allreduce<float>(stream,
                                   reinterpret_cast<float*>(collective_input),
                                   output.data_ptr<float>(),
                                   numel);
      break;
    case torch::kHalf:
      collective->allreduce<half>(stream,
                                  reinterpret_cast<half*>(collective_input),
                                  reinterpret_cast<half*>(output.data_ptr()),
                                  numel);
      break;
    case torch::kBFloat16:
      collective->allreduce<nv_bfloat16>(
          stream,
          reinterpret_cast<nv_bfloat16*>(collective_input),
          reinterpret_cast<nv_bfloat16*>(output.data_ptr()),
          numel);
      break;
    default:
      LOG(FATAL) << "custom all-reduce dtype is not supported: "
                 << output.scalar_type();
  }
}

void all_gather(int64_t handle,
                torch::Tensor& input,
                torch::Tensor& output,
                int64_t registered_buffer,
                int64_t registered_buffer_size) {
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int64_t input_bytes = input.numel() * input.element_size();
  const int64_t output_bytes = output.numel() * output.element_size();
  CHECK(input_bytes > 0 && input_bytes % 16 == 0);
  CHECK_EQ(output_bytes, input_bytes * collective->world_size_);
  CHECK_EQ(input.device(), output.device());
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  const bool stage_to_registered = should_stage_to_registered(
      stream, buffer, input_bytes, registered_buffer_size);
  static const bool kFusedAg1Barrier = []() {
    const char* env_val = std::getenv("XLLM_MUSA_CUSTOM_AG_FUSED_1BARRIER");
    return env_val == nullptr || std::strcmp(env_val, "0") != 0;
  }();
  if (kFusedAg1Barrier && stage_to_registered &&
      registered_buffer_size >= kMinFusedBufferBytes && input_bytes > 0 &&
      input_bytes <= (registered_buffer_size / 8) &&
      (collective->world_size_ == 2 || collective->world_size_ == 4 ||
       collective->world_size_ == 8) &&
      collective->fully_connected_) {
    collective->allgather_fused_1barrier(
        stream,
        input.data_ptr(),
        output.data_ptr(),
        buffer,
        static_cast<size_t>(registered_buffer_size),
        static_cast<size_t>(input_bytes));
    return;
  }
  void* collective_input = stage_collective_input(stream,
                                                  input.data_ptr(),
                                                  buffer,
                                                  input_bytes,
                                                  registered_buffer_size,
                                                  stage_to_registered);
  collective->allgather(
      stream, collective_input, output.data_ptr(), input_bytes);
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
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(input.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t rows = static_cast<int32_t>(input.size(0));
  const int32_t hidden = static_cast<int32_t>(input.size(1));
  CHECK(input.scalar_type() == torch::kBFloat16 && hidden % 8 == 0);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  CHECK(buffer != nullptr && registered_buffer_size >= kMinFusedBufferBytes);
  const nv_bfloat16* add_ptr =
      opt_addend.numel() > 0
          ? reinterpret_cast<const nv_bfloat16*>(opt_addend.data_ptr())
          : nullptr;
  const float* hpre_ptr = h_pre.numel() > 0 ? h_pre.data_ptr<float>() : nullptr;
  const nv_bfloat16* nw_ptr =
      norm_w.numel() > 0
          ? reinterpret_cast<const nv_bfloat16*>(norm_w.data_ptr())
          : nullptr;
  nv_bfloat16* nout_ptr =
      norm_out.numel() > 0 ? reinterpret_cast<nv_bfloat16*>(norm_out.data_ptr())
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
      rows,
      hidden,
      static_cast<float>(eps),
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
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(packed_in.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t batch_size = static_cast<int32_t>(packed_in.size(0));
  const int32_t n_spec = static_cast<int32_t>(tokens_out.size(1));
  CHECK(batch_size > 0 && batch_size <= 1024 && packed_in.size(1) == 4);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  CHECK(buffer != nullptr && registered_buffer_size >= kMinFusedBufferBytes);
  int64_t* prev_ptr =
      prev_out.numel() > 0 ? prev_out.data_ptr<int64_t>() : nullptr;
  collective->allgather_argmax_1barrier(
      stream,
      packed_in.data_ptr(),
      prev_ptr,
      tokens_out.data_ptr<int64_t>(),
      batch_size,
      n_spec,
      static_cast<int32_t>(step_col),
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
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  const c10::cuda::CUDAGuard guard(expert_output.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const int32_t rows = static_cast<int32_t>(expert_ids.size(0));
  const int32_t topk = static_cast<int32_t>(expert_ids.size(1));
  const int32_t capacity = static_cast<int32_t>(expert_output.size(1));
  const int32_t hidden = static_cast<int32_t>(expert_output.size(2));
  CHECK(expert_output.scalar_type() == torch::kBFloat16 && hidden % 8 == 0);
  void* buffer = reinterpret_cast<void*>(registered_buffer);
  CHECK(buffer != nullptr && registered_buffer_size >= kMinFusedBufferBytes);
  const nv_bfloat16* add_ptr =
      opt_addend.numel() > 0
          ? reinterpret_cast<const nv_bfloat16*>(opt_addend.data_ptr())
          : nullptr;
  const float* hpre_ptr = h_pre.numel() > 0 ? h_pre.data_ptr<float>() : nullptr;
  const nv_bfloat16* nw_ptr =
      norm_w.numel() > 0
          ? reinterpret_cast<const nv_bfloat16*>(norm_w.data_ptr())
          : nullptr;
  nv_bfloat16* nout_ptr =
      norm_out.numel() > 0 ? reinterpret_cast<nv_bfloat16*>(norm_out.data_ptr())
                           : nullptr;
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
      rows,
      hidden,
      topk,
      static_cast<int32_t>(first_expert),
      capacity,
      static_cast<float>(eps),
      buffer,
      static_cast<size_t>(registered_buffer_size));
}

void dispose(int64_t handle) {
  delete reinterpret_cast<CustomAllreduce*>(handle);
}

std::tuple<std::vector<int64_t>, std::vector<int64_t>>
get_graph_buffer_ipc_meta(int64_t handle) {
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  auto [ipc_handles, offsets] = collective->get_graph_buffer_ipc_meta();
  std::vector<int64_t> handle_bytes(ipc_handles.begin(), ipc_handles.end());
  return {std::move(handle_bytes), std::move(offsets)};
}

void register_graph_buffers(int64_t handle,
                            const std::vector<std::vector<int64_t>>& handles,
                            const std::vector<std::vector<int64_t>>& offsets) {
  auto* collective = reinterpret_cast<CustomAllreduce*>(handle);
  std::vector<std::string> handle_bytes;
  handle_bytes.reserve(handles.size());
  for (const std::vector<int64_t>& one_rank : handles) {
    std::string bytes(one_rank.size(), '\0');
    for (size_t idx = 0; idx < one_rank.size(); ++idx) {
      bytes[idx] = static_cast<char>(one_rank[idx]);
    }
    handle_bytes.emplace_back(std::move(bytes));
  }
  collective->register_graph_buffers(handle_bytes, offsets);
}

}  // namespace

namespace xllm {
void register_dsv41_custom_all_reduce_kernel() {}
}  // namespace xllm

TORCH_LIBRARY(_C_dsv41_custom_ar, m) {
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
      "all_reduce_mhc_post_norm(int fa, Tensor inp, Tensor opt_addend, "
      "Tensor residual, Tensor h_post, Tensor h_comb, Tensor h_pre, "
      "Tensor norm_w, float eps, Tensor! res1_out, Tensor! norm_out, "
      "int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def(
      "all_gather_argmax(int fa, Tensor packed_in, Tensor! prev_out, "
      "Tensor! tokens_out, int step_col, int reg_buffer, "
      "int reg_buffer_sz_bytes) -> ()");
  m.def(
      "w4a8_combine_ar_mhc(int fa, Tensor expert_output, Tensor expert_ids, "
      "Tensor route_rows, Tensor route_weights, int first_expert, Tensor "
      "opt_addend, Tensor residual, Tensor h_post, Tensor h_comb, Tensor "
      "h_pre, Tensor norm_w, float eps, Tensor! res1_out, Tensor! norm_out, "
      "int reg_buffer, int reg_buffer_sz_bytes) -> ()");
  m.def("dispose(int fa) -> ()");
  m.def("meta_size() -> int");
  m.def("register_buffer(int fa, int[] ipc_tensors) -> ()");
  m.def("get_graph_buffer_ipc_meta(int fa) -> (int[], int[])");
  m.def(
      "register_graph_buffers(int fa, int[][] handles, int[][] offsets) -> ()");
  m.def("allocate_shared_buffer_and_handle(int size) -> (int, Tensor)");
  m.def("open_mem_handle(Tensor mem_handle) -> int");
  m.def("close_mem_handle(int ptr) -> ()");
  m.def("free_shared_buffer(int ptr) -> ()");
  m.def("set_algorithm(int fa, int algorithm) -> ()");
  m.def("set_mp_count(int fa, int mp_count) -> ()");
}

TORCH_LIBRARY_IMPL(_C_dsv41_custom_ar, PrivateUse1, m) {
  m.impl("init_custom_ar", init_custom_ar);
  m.impl("all_reduce", all_reduce);
  m.impl("all_gather", all_gather);
  m.impl("all_reduce_mhc_post_norm", all_reduce_mhc_post_norm);
  m.impl("all_gather_argmax", all_gather_argmax);
  m.impl("w4a8_combine_ar_mhc", w4a8_combine_ar_mhc);
}

TORCH_LIBRARY_IMPL(_C_dsv41_custom_ar, CPU, m) {
  m.impl("open_mem_handle", open_mem_handle);
}

TORCH_LIBRARY_IMPL(_C_dsv41_custom_ar, CompositeExplicitAutograd, m) {
  m.impl("dispose", dispose);
  m.impl("meta_size", meta_size);
  m.impl("register_buffer", register_buffer);
  m.impl("get_graph_buffer_ipc_meta", get_graph_buffer_ipc_meta);
  m.impl("register_graph_buffers", register_graph_buffers);
  m.impl("allocate_shared_buffer_and_handle",
         allocate_shared_buffer_and_handle);
  m.impl("close_mem_handle", close_mem_handle);
  m.impl("free_shared_buffer", free_shared_buffer);
  m.impl("set_algorithm", set_algorithm);
  m.impl("set_mp_count", set_mp_count);
}
