#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <musa_runtime.h>
#include <tl_templates/musa/common.h>

using namespace tvm;

extern "C" __global__ void mhc_pre_big_fuse_kernel_kernel(
    float* comb_mix,
    const float* gemm_out_mul,
    const float* gemm_out_sqrsum,
    bfloat16_t* layer_input,
    const float* mhc_base,
    const float* mhc_scale,
    float* post_mix,
    const bfloat16_t* residual,
    int num_tokens);

namespace {

void check_contiguous(const ffi::TensorView& tensor) {
  TVM_FFI_ICHECK(tensor.IsContiguous());
}

void mhc_pre_big_fuse_kernel(
    ffi::TensorView gemm_out_mul,
    ffi::TensorView gemm_out_sqrsum,
    ffi::TensorView mhc_scale,
    ffi::TensorView mhc_base,
    ffi::TensorView residual,
    ffi::TensorView post_mix,
    ffi::TensorView comb_mix,
    ffi::TensorView layer_input) {
  check_contiguous(gemm_out_mul);
  check_contiguous(gemm_out_sqrsum);
  check_contiguous(mhc_scale);
  check_contiguous(mhc_base);
  check_contiguous(residual);
  check_contiguous(post_mix);
  check_contiguous(comb_mix);
  check_contiguous(layer_input);

  TVM_FFI_ICHECK(gemm_out_mul.dim() == 3);
  TVM_FFI_ICHECK(gemm_out_mul.size(0) == 32);
  TVM_FFI_ICHECK(gemm_out_mul.size(2) == 24);
  const int64_t num_tokens = gemm_out_mul.size(1);
  TVM_FFI_ICHECK(num_tokens > 0);
  TVM_FFI_ICHECK(gemm_out_sqrsum.dim() == 2 &&
                 gemm_out_sqrsum.size(0) == 32 &&
                 gemm_out_sqrsum.size(1) == num_tokens);
  TVM_FFI_ICHECK(residual.dim() == 3 &&
                 residual.size(0) == num_tokens && residual.size(1) == 4 &&
                 residual.size(2) == 4096);
  TVM_FFI_ICHECK(post_mix.dim() == 2 && post_mix.size(0) == num_tokens &&
                 post_mix.size(1) == 4);
  TVM_FFI_ICHECK(comb_mix.numel() == num_tokens * 16);
  TVM_FFI_ICHECK(layer_input.dim() == 2 &&
                 layer_input.size(0) == num_tokens &&
                 layer_input.size(1) == 4096);

  musaStream_t stream = static_cast<musaStream_t>(TVMFFIEnvGetStream(
      residual.device().device_type, residual.device().device_id));
  constexpr size_t kDynamicSharedBytes = 28 * sizeof(float);
  mhc_pre_big_fuse_kernel_kernel<<<static_cast<unsigned int>(num_tokens),
                                   128,
                                   kDynamicSharedBytes,
                                   stream>>>(
      static_cast<float*>(comb_mix.data_ptr()),
      static_cast<const float*>(gemm_out_mul.data_ptr()),
      static_cast<const float*>(gemm_out_sqrsum.data_ptr()),
      static_cast<bfloat16_t*>(layer_input.data_ptr()),
      static_cast<const float*>(mhc_base.data_ptr()),
      static_cast<const float*>(mhc_scale.data_ptr()),
      static_cast<float*>(post_mix.data_ptr()),
      static_cast<const bfloat16_t*>(residual.data_ptr()),
      static_cast<int>(num_tokens));
}

}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(mhc_pre_big_fuse_kernel,
                              mhc_pre_big_fuse_kernel);
