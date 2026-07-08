#include <musa_runtime.h>
#include <mutlass/numeric_types.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/extra/stl.h>
#include <tvm/ffi/function.h>

#include <cstdint>

#include "dlpack/dlpack.h"

namespace ffi = tvm::ffi;

namespace {

constexpr int32_t kBlockSize = 256;
constexpr DLDataType kUInt8 = DLDataType{kDLUInt, 8, 1};
constexpr DLDataType kInt32 = DLDataType{kDLInt, 32, 1};
constexpr DLDataType kFloat16 = DLDataType{kDLFloat, 16, 1};
constexpr DLDataType kBFloat16 = DLDataType{kDLBfloat, 16, 1};
constexpr DLDataType kFloat32 = DLDataType{kDLFloat, 32, 1};

inline bool dtype_equal(DLDataType lhs, DLDataType rhs) {
  return lhs.code == rhs.code && lhs.bits == rhs.bits && lhs.lanes == rhs.lanes;
}

inline void check_musa(ffi::TensorView tensor, const char* name) {
  TVM_FFI_ICHECK_EQ(tensor.device().device_type, kDLExtDev)
      << name << " must be a MUSA tensor";
}

inline void check_same_device(ffi::TensorView lhs,
                              ffi::TensorView rhs,
                              const char* lhs_name,
                              const char* rhs_name) {
  TVM_FFI_ICHECK_EQ(lhs.device().device_type, rhs.device().device_type)
      << lhs_name << " and " << rhs_name << " device type mismatch";
  TVM_FFI_ICHECK_EQ(lhs.device().device_id, rhs.device().device_id)
      << lhs_name << " and " << rhs_name << " device id mismatch";
}

inline void check_contiguous(ffi::TensorView tensor, const char* name) {
  TVM_FFI_ICHECK(tensor.IsContiguous()) << name << " must be contiguous";
}

inline void check_dtype(ffi::TensorView tensor,
                        DLDataType expected,
                        const char* name) {
  TVM_FFI_ICHECK(dtype_equal(tensor.dtype(), expected))
      << name << " has unexpected dtype";
}

inline musaStream_t get_stream(DLDevice device) {
  return static_cast<musaStream_t>(
      TVMFFIEnvGetStream(device.device_type, device.device_id));
}

inline ffi::Tensor alloc_tensor(ffi::Shape shape,
                                DLDataType dtype,
                                DLDevice device) {
  return ffi::Tensor::FromEnvAlloc(TVMFFIEnvTensorAlloc, shape, dtype, device);
}

inline void check_launch(const char* kernel_name) {
  const auto err = musaGetLastError();
  TVM_FFI_ICHECK_EQ(err, musaSuccess)
      << kernel_name << " launch failed: " << musaGetErrorString(err);
}

__device__ __forceinline__ float e8m0_to_float(uint8_t value) {
  return __uint_as_float(static_cast<uint32_t>(value) << 23);
}

__device__ __forceinline__ float fp4_value(uint8_t code) {
  const uint8_t mag = code & 0x7;
  float value = 0.0f;
  if (mag <= 4) {
    value = 0.5f * static_cast<float>(mag);
  } else if (mag == 5) {
    value = 3.0f;
  } else if (mag == 6) {
    value = 4.0f;
  } else {
    value = 6.0f;
  }
  return (code & 0x8) ? -value : value;
}

__device__ __forceinline__ float load_fp4_weight(
    const uint8_t* __restrict__ packed,
    const uint8_t* __restrict__ scale,
    int64_t row,
    int64_t logical_col,
    int64_t packed_cols,
    int64_t scale_cols) {
  const int64_t packed_col = logical_col >> 1;
  const uint8_t byte = packed[row * packed_cols + packed_col];
  const uint8_t code = (logical_col & 1) ? (byte >> 4) : (byte & 0x0f);
  const uint8_t scale_byte = scale[row * scale_cols + logical_col / 32];
  return fp4_value(code) * e8m0_to_float(scale_byte);
}

template <typename scalar_t>
__global__ void fp4_swiglu_stage_kernel(
    const scalar_t* __restrict__ input,
    const int32_t* __restrict__ local_expert_ids,
    const uint8_t* __restrict__ w13_packed,
    const uint8_t* __restrict__ w13_scale,
    float* __restrict__ activated,
    int64_t topk,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t w13_packed_cols,
    int64_t w13_scale_cols,
    float swiglu_limit) {
  const int64_t assignment = blockIdx.x;
  const int64_t intermediate_idx = blockIdx.y;
  const int64_t token = assignment / topk;
  const int32_t expert = local_expert_ids[assignment];

  __shared__ float gate_partials[kBlockSize];
  __shared__ float up_partials[kBlockSize];

  float gate = 0.0f;
  float up = 0.0f;
  if (expert >= 0) {
    const scalar_t* input_row = input + token * hidden_size;
    const int64_t expert_w13_offset =
        static_cast<int64_t>(expert) * 2 * local_intermediate_size *
        w13_packed_cols;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * 2 * local_intermediate_size *
        w13_scale_cols;
    const uint8_t* expert_w13 = w13_packed + expert_w13_offset;
    const uint8_t* expert_scale = w13_scale + expert_scale_offset;
    const int64_t gate_row = intermediate_idx;
    const int64_t up_row = local_intermediate_size + intermediate_idx;

    for (int64_t h = threadIdx.x; h < hidden_size; h += blockDim.x) {
      const float x = static_cast<float>(input_row[h]);
      gate += x * load_fp4_weight(
                      expert_w13, expert_scale, gate_row, h, w13_packed_cols,
                      w13_scale_cols);
      up += x * load_fp4_weight(expert_w13,
                                expert_scale,
                                up_row,
                                h,
                                w13_packed_cols,
                                w13_scale_cols);
    }
  }

  gate_partials[threadIdx.x] = gate;
  up_partials[threadIdx.x] = up;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      gate_partials[threadIdx.x] += gate_partials[threadIdx.x + stride];
      up_partials[threadIdx.x] += up_partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    float value = 0.0f;
    if (expert >= 0) {
      gate = gate_partials[0];
      up = up_partials[0];
      if (swiglu_limit > 0.0f) {
        gate = fminf(gate, swiglu_limit);
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit);
      }
      value = (gate / (1.0f + expf(-gate))) * up;
    }
    activated[assignment * local_intermediate_size + intermediate_idx] = value;
  }
}

template <typename scalar_t>
__global__ void fp4_output_stage_kernel(
    const float* __restrict__ activated,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ local_expert_ids,
    const uint8_t* __restrict__ w2_packed,
    const uint8_t* __restrict__ w2_scale,
    scalar_t* __restrict__ output,
    int64_t topk,
    int64_t hidden_size,
    int64_t local_intermediate_size,
    int64_t w2_packed_cols,
    int64_t w2_scale_cols) {
  const int64_t token = blockIdx.x;
  const int64_t hidden_idx = blockIdx.y;

  __shared__ float partials[kBlockSize];
  float acc = 0.0f;

  for (int64_t k = 0; k < topk; ++k) {
    const int64_t assignment = token * topk + k;
    const int32_t expert = local_expert_ids[assignment];
    if (expert < 0) {
      continue;
    }

    const int64_t expert_w2_offset =
        static_cast<int64_t>(expert) * hidden_size * w2_packed_cols;
    const int64_t expert_scale_offset =
        static_cast<int64_t>(expert) * hidden_size * w2_scale_cols;
    const uint8_t* expert_w2 = w2_packed + expert_w2_offset;
    const uint8_t* expert_scale = w2_scale + expert_scale_offset;
    const float* activated_row =
        activated + assignment * local_intermediate_size;
    const float route_weight = topk_weights[assignment];

    for (int64_t i = threadIdx.x; i < local_intermediate_size;
         i += blockDim.x) {
      acc += route_weight * activated_row[i] *
             load_fp4_weight(expert_w2,
                             expert_scale,
                             hidden_idx,
                             i,
                             w2_packed_cols,
                             w2_scale_cols);
    }
  }

  partials[threadIdx.x] = acc;
  __syncthreads();

  for (int32_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      partials[threadIdx.x] += partials[threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    output[token * hidden_size + hidden_idx] =
        static_cast<scalar_t>(partials[0]);
  }
}

template <typename scalar_t>
void launch_fp4_grouped_moe(ffi::TensorView out,
                            ffi::TensorView input,
                            ffi::TensorView topk_weights,
                            ffi::TensorView local_expert_ids,
                            ffi::TensorView w13_packed,
                            ffi::TensorView w13_scale,
                            ffi::TensorView w2_packed,
                            ffi::TensorView w2_scale,
                            float swiglu_limit) {
  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;

  if (num_tokens == 0 || topk == 0 || hidden_size == 0 ||
      local_intermediate_size == 0) {
    return;
  }

  auto activated = alloc_tensor(
      ffi::Shape{num_tokens * topk, local_intermediate_size},
      kFloat32,
      input.device());
  ffi::MUSADeviceGuard guard(input.device().device_id);
  musaStream_t stream = get_stream(input.device());

  const dim3 swiglu_grid(num_tokens * topk, local_intermediate_size);
  fp4_swiglu_stage_kernel<scalar_t><<<swiglu_grid, kBlockSize, 0, stream>>>(
      static_cast<const scalar_t*>(input.data_ptr()),
      static_cast<const int32_t*>(local_expert_ids.data_ptr()),
      static_cast<const uint8_t*>(w13_packed.data_ptr()),
      static_cast<const uint8_t*>(w13_scale.data_ptr()),
      static_cast<float*>(activated.data_ptr()),
      topk,
      hidden_size,
      local_intermediate_size,
      w13_packed.size(2),
      w13_scale.size(2),
      swiglu_limit);
  check_launch("fp4_swiglu_stage_kernel");

  const dim3 output_grid(num_tokens, hidden_size);
  fp4_output_stage_kernel<scalar_t><<<output_grid, kBlockSize, 0, stream>>>(
      static_cast<const float*>(activated.data_ptr()),
      static_cast<const float*>(topk_weights.data_ptr()),
      static_cast<const int32_t*>(local_expert_ids.data_ptr()),
      static_cast<const uint8_t*>(w2_packed.data_ptr()),
      static_cast<const uint8_t*>(w2_scale.data_ptr()),
      static_cast<scalar_t*>(out.data_ptr()),
      topk,
      hidden_size,
      local_intermediate_size,
      w2_packed.size(2),
      w2_scale.size(2));
  check_launch("fp4_output_stage_kernel");
}

}  // namespace

void fp4_grouped_moe(ffi::TensorView out,
                     ffi::TensorView input,
                     ffi::TensorView topk_weights,
                     ffi::TensorView global_expert_ids,
                     ffi::TensorView local_expert_ids,
                     ffi::TensorView w13_packed,
                     ffi::TensorView w13_scale,
                     ffi::TensorView w2_packed,
                     ffi::TensorView w2_scale,
                     ffi::TensorView assignment_indices,
                     ffi::TensorView expert_counts,
                     ffi::TensorView expert_offsets,
                     ffi::TensorView blockscale_offsets,
                     ffi::TensorView problem_sizes1,
                     ffi::TensorView problem_sizes2,
                     double swiglu_limit,
                     int64_t num_total_experts,
                     int64_t local_expert_offset,
                     int64_t local_num_experts) {
  (void)global_expert_ids;
  (void)assignment_indices;
  (void)expert_counts;
  (void)expert_offsets;
  (void)blockscale_offsets;
  (void)problem_sizes1;
  (void)problem_sizes2;
  (void)num_total_experts;
  (void)local_expert_offset;
  (void)local_num_experts;

  check_musa(out, "out");
  check_musa(input, "input");
  check_musa(topk_weights, "topk_weights");
  check_musa(local_expert_ids, "local_expert_ids");
  check_musa(w13_packed, "w13_packed");
  check_musa(w13_scale, "w13_scale");
  check_musa(w2_packed, "w2_packed");
  check_musa(w2_scale, "w2_scale");

  check_same_device(input, out, "input", "out");
  check_same_device(input, topk_weights, "input", "topk_weights");
  check_same_device(input, local_expert_ids, "input", "local_expert_ids");
  check_same_device(input, w13_packed, "input", "w13_packed");
  check_same_device(input, w13_scale, "input", "w13_scale");
  check_same_device(input, w2_packed, "input", "w2_packed");
  check_same_device(input, w2_scale, "input", "w2_scale");

  check_contiguous(out, "out");
  check_contiguous(input, "input");
  check_contiguous(topk_weights, "topk_weights");
  check_contiguous(local_expert_ids, "local_expert_ids");
  check_contiguous(w13_packed, "w13_packed");
  check_contiguous(w13_scale, "w13_scale");
  check_contiguous(w2_packed, "w2_packed");
  check_contiguous(w2_scale, "w2_scale");

  TVM_FFI_ICHECK_EQ(input.ndim(), 2) << "input must be [T, H]";
  TVM_FFI_ICHECK_EQ(topk_weights.ndim(), 2)
      << "topk_weights must be [T, topk]";
  TVM_FFI_ICHECK_EQ(local_expert_ids.ndim(), 2)
      << "local_expert_ids must be [T, topk]";
  TVM_FFI_ICHECK_EQ(w13_packed.ndim(), 3)
      << "w13_packed must be [E, 2I, H/2]";
  TVM_FFI_ICHECK_EQ(w13_scale.ndim(), 3)
      << "w13_scale must be [E, 2I, H/32]";
  TVM_FFI_ICHECK_EQ(w2_packed.ndim(), 3)
      << "w2_packed must be [E, H, I/2]";
  TVM_FFI_ICHECK_EQ(w2_scale.ndim(), 3)
      << "w2_scale must be [E, H, I/32]";
  TVM_FFI_ICHECK_EQ(out.ndim(), 2) << "out must be [T, H]";

  check_dtype(topk_weights, kFloat32, "topk_weights");
  check_dtype(local_expert_ids, kInt32, "local_expert_ids");
  check_dtype(w13_packed, kUInt8, "w13_packed");
  check_dtype(w13_scale, kUInt8, "w13_scale");
  check_dtype(w2_packed, kUInt8, "w2_packed");
  check_dtype(w2_scale, kUInt8, "w2_scale");
  TVM_FFI_ICHECK(dtype_equal(input.dtype(), out.dtype()))
      << "input and out dtype must match";

  const int64_t num_tokens = input.size(0);
  const int64_t hidden_size = input.size(1);
  const int64_t topk = topk_weights.size(1);
  const int64_t num_experts = w13_packed.size(0);
  const int64_t local_intermediate_size = w13_packed.size(1) / 2;

  TVM_FFI_ICHECK_EQ(out.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(out.size(1), hidden_size);
  TVM_FFI_ICHECK_EQ(topk_weights.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(local_expert_ids.size(0), num_tokens);
  TVM_FFI_ICHECK_EQ(local_expert_ids.size(1), topk);
  TVM_FFI_ICHECK_EQ(w13_packed.size(1) % 2, 0);
  TVM_FFI_ICHECK_EQ(w13_packed.size(2) * 2, hidden_size);
  TVM_FFI_ICHECK_EQ(w13_scale.size(0), num_experts);
  TVM_FFI_ICHECK_EQ(w13_scale.size(1), w13_packed.size(1));
  TVM_FFI_ICHECK_EQ(w13_scale.size(2) * 32, hidden_size);
  TVM_FFI_ICHECK_EQ(w2_packed.size(0), num_experts);
  TVM_FFI_ICHECK_EQ(w2_packed.size(1), hidden_size);
  TVM_FFI_ICHECK_EQ(w2_packed.size(2) * 2, local_intermediate_size);
  TVM_FFI_ICHECK_EQ(w2_scale.size(0), num_experts);
  TVM_FFI_ICHECK_EQ(w2_scale.size(1), hidden_size);
  TVM_FFI_ICHECK_EQ(w2_scale.size(2) * 32, local_intermediate_size);

  const float swiglu_limit_f = static_cast<float>(swiglu_limit);
  if (dtype_equal(input.dtype(), kBFloat16)) {
    launch_fp4_grouped_moe<mutlass::bfloat16_t>(out,
                                                input,
                                                topk_weights,
                                                local_expert_ids,
                                                w13_packed,
                                                w13_scale,
                                                w2_packed,
                                                w2_scale,
                                                swiglu_limit_f);
  } else if (dtype_equal(input.dtype(), kFloat16)) {
    launch_fp4_grouped_moe<mutlass::half_t>(out,
                                            input,
                                            topk_weights,
                                            local_expert_ids,
                                            w13_packed,
                                            w13_scale,
                                            w2_packed,
                                            w2_scale,
                                            swiglu_limit_f);
  } else {
    TVM_FFI_ICHECK(false) << "fp4_grouped_moe only supports bf16/fp16 input";
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp4_grouped_moe, fp4_grouped_moe);
