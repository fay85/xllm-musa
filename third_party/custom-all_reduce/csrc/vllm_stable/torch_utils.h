#pragma once

#include <torch_musa/csrc/aten/musa/MUSAContextLight.h>
#include <torch_musa/csrc/core/MUSAStream.h>
#include <torch/all.h>

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <deque>
#include <mutex>
#include <string>
#include <vector>

// Equivalent of TORCH_CHECK_NOT_IMPLEMENTED for torch versions that lack it.
#ifndef TORCH_CHECK_NOT_IMPLEMENTED
#define TORCH_CHECK_NOT_IMPLEMENTED(cond, ...) \
  TORCH_CHECK(cond, "NotImplementedError: ", __VA_ARGS__)
#endif

#ifndef STD_CUDA_CHECK
#ifdef USE_ROCM
#define STD_CUDA_CHECK(EXPR)                                             \
  do {                                                                  \
    auto __err = (EXPR);                                                \
    TORCH_CHECK(__err == hipSuccess, #EXPR " failed: ",                \
                hipGetErrorString(__err));                              \
  } while (0)
#else
#define STD_CUDA_CHECK(EXPR)                                             \
  do {                                                                  \
    auto __err = (EXPR);                                                \
    TORCH_CHECK(__err == cudaSuccess, #EXPR " failed: ",               \
                cudaGetErrorString(__err));                             \
  } while (0)
#endif
#endif

#ifndef STD_CUDA_KERNEL_LAUNCH_CHECK
#ifdef USE_ROCM
#define STD_CUDA_KERNEL_LAUNCH_CHECK() STD_CUDA_CHECK(hipGetLastError())
#else
#define STD_CUDA_KERNEL_LAUNCH_CHECK() STD_CUDA_CHECK(cudaGetLastError())
#endif
#endif

// Device properties cache using raw CUDA/HIP APIs.
// Using inline ensures a single instance across all translation units.
inline std::deque<std::once_flag> device_flags;
inline std::vector<cudaDeviceProp> device_properties;
inline std::once_flag vectors_init_flag;

inline void do_init_device_vectors() {
  int device_count;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess) {
    TORCH_CHECK(false, "cudaGetDeviceCount failed: " +
                               std::string(cudaGetErrorString(err)));
  }
  device_flags.resize(device_count);
  device_properties.resize(device_count);
}

inline void initDeviceVectors() {
  std::call_once(vectors_init_flag, do_init_device_vectors);
}

inline void initDeviceProperty(int device_index) {
  cudaDeviceProp device_prop{};
  cudaError_t err = cudaGetDeviceProperties(&device_prop, device_index);
  if (err != cudaSuccess) {
    TORCH_CHECK(false, "cudaGetDeviceProperties failed: " +
                               std::string(cudaGetErrorString(err)));
  }
  device_properties[device_index] = device_prop;
}

// Get device properties using raw CUDA/HIP APIs.
// Caches results per device so cudaGetDeviceProperties is called at most once
// per device.
inline cudaDeviceProp* get_device_prop() {
  initDeviceVectors();
  int device_index;
  cudaError_t err = cudaGetDevice(&device_index);
  if (err != cudaSuccess) {
    TORCH_CHECK(
        false, "cudaGetDevice failed: " + std::string(cudaGetErrorString(err)));
  }
  TORCH_CHECK(device_index >= 0 && static_cast<size_t>(device_index) <
                                           device_properties.size(),
                  "CUDA device index " + std::to_string(device_index) +
                      " out of range [0, " +
                      std::to_string(device_properties.size()) + ")");

  std::call_once(device_flags[device_index], initDeviceProperty, device_index);
  return &device_properties[device_index];
}

// Utility to get the current CUDA stream for a given device using torch APIs.
// Returns a cudaStream_t for use in kernel launches.
inline cudaStream_t get_current_cuda_stream(int32_t device_index = -1) {
  return c10::musa::getCurrentMUSAStream(device_index).stream();
}

class MusaRawDeviceGuard {
 public:
  explicit MusaRawDeviceGuard(int device_index) {
    STD_CUDA_CHECK(cudaGetDevice(&original_device_));
    if (device_index != original_device_) {
      STD_CUDA_CHECK(cudaSetDevice(device_index));
      restore_ = true;
    }
  }

  ~MusaRawDeviceGuard() {
    if (restore_) {
      cudaSetDevice(original_device_);
    }
  }

  MusaRawDeviceGuard(const MusaRawDeviceGuard&) = delete;
  MusaRawDeviceGuard& operator=(const MusaRawDeviceGuard&) = delete;

 private:
  int original_device_ = 0;
  bool restore_ = false;
};

// Utility to get the current cuBLAS handle using torch APIs.
inline cublasHandle_t get_current_cuda_blas_handle() {
  return at::musa::getCurrentCUDABlasHandle();
}

namespace vllm_torch_utils {

inline torch::Tensor new_empty(const torch::Tensor& tensor,
                               c10::IntArrayRef sizes,
                               at::ScalarType dtype) {
  return torch::empty(
      sizes, torch::TensorOptions().dtype(dtype).device(tensor.device()));
}

inline torch::Tensor new_empty(const torch::Tensor& tensor,
                               c10::IntArrayRef sizes) {
  return new_empty(tensor, sizes, tensor.scalar_type());
}

inline torch::Tensor new_zeros(const torch::Tensor& tensor,
                               c10::IntArrayRef sizes,
                               at::ScalarType dtype) {
  return torch::zeros(
      sizes, torch::TensorOptions().dtype(dtype).device(tensor.device()));
}

inline torch::Tensor new_zeros(const torch::Tensor& tensor,
                               c10::IntArrayRef sizes) {
  return new_zeros(tensor, sizes, tensor.scalar_type());
}

template <typename Dims>
inline torch::Tensor& sum_out(torch::Tensor& output, const torch::Tensor& input,
                              const Dims& dims) {
  output.copy_(input.sum(dims));
  return output;
}

}  // namespace vllm_torch_utils
