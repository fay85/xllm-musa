
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <cstdint>

#include <mutlass/bfloat16.h>
#include <mutlass/device_kernel.h>
#include <mutlass/float8.h>
#include <mutlass/kernel_hardware_info.h>

#include <mute/tensor.hpp>

#include "mate/gemm/deep_gemm/mp31_masked_moe_gemm_mixed_dtype.hpp"

#include "op_utils.hpp"

void mp31_ragged_moe_gemm_w4a8_swiglu_fp8_dynm(
    ffi::TensorView a,
    ffi::TensorView scale_a,
    ffi::TensorView b,
    ffi::TensorView scale_b,
    ffi::TensorView d,
    ffi::TensorView labels,
    ffi::TensorView live_m,
    int num_mps,
    double limit,
    double inv_scale) {
  using namespace mute;

  using ElementA = mutlass::float_e4m3_t;
  using ElementB = mute::int4_t;
  using ElementScaleA = float;
  using ElementScaleB = mutlass::bfloat16_t;
  using ElementD = mutlass::float_e4m3_t;
  constexpr uint32_t kStages = 5;
  using TileShape = mute::Shape<mute::Int<16>, mute::Int<128>, mute::Int<256>>;
  using Kernel = mate::gemm::masked_moe_gemm_mixed_dtype::Mp31MixedDtypeMaskedMoeGEMMS4FP8<
      ElementA, ElementB, ElementScaleA, ElementScaleB, ElementD, TileShape, kStages,
      -1, false>;

  const int64_t m      = a.size(0);
  const int64_t k      = a.size(1);
  const int64_t groups = b.size(0);
  const int64_t n      = b.size(1);

  auto stride_a       = make_stride(a.stride(0), _1{}, m * a.stride(0));
  auto stride_b       = make_stride(b.stride(1) * 2, _1{}, b.stride(0) * 2);
  auto stride_scale_a = make_stride(scale_a.stride(0), _1{}, m * scale_a.stride(0));
  auto stride_scale_b = make_stride(scale_b.stride(1), _1{}, scale_b.stride(0));
  auto stride_d       = make_stride(d.stride(0), _1{}, m * d.stride(0));

  if (groups == 0 || m == 0 || n == 0 || k == 0) {
    return;
  }

  check_mp31(a.device(), "mp31_masked_moe_gemm_mixed_dtype_bf16_32x256x256_s3_Apertoken");
  ffi::MUSADeviceGuard device_guard(a.device().device_id);
  const int mp_count       = mutlass::KernelHardwareInfo::query_device_multiprocessor_count();
  const int launch_num_mps = num_mps > 0 ? std::min(num_mps, mp_count) : mp_count;
  musaStream_t stream = get_stream(a.device());

  typename Kernel::Arguments args{
      .ptr_a        = reinterpret_cast<ElementA const*>(a.data_ptr()),
      .ptr_scale_a  = reinterpret_cast<ElementScaleA const*>(scale_a.data_ptr()),
      .ptr_b        = reinterpret_cast<ElementB const*>(b.data_ptr()),
      .ptr_scale_b  = reinterpret_cast<ElementScaleB const*>(scale_b.data_ptr()),
      .ptr_masked_m = reinterpret_cast<int32_t const*>(labels.data_ptr()),
      .ptr_live_m   = reinterpret_cast<int32_t const*>(live_m.data_ptr()),
      .ptr_d        = reinterpret_cast<ElementD*>(d.data_ptr()),
      .stride_a       = stride_a,
      .stride_b       = stride_b,
      .stride_scale_a = stride_scale_a,
      .stride_scale_b = stride_scale_b,
      .stride_d       = stride_d,
      .m            = static_cast<int>(m),
      .n            = static_cast<int>(n),
      .k            = static_cast<int>(k),
      .num_groups   = static_cast<int>(groups),
      .expected_m   = static_cast<int>(m),
      .num_mps      = launch_num_mps,
      .limit        = static_cast<float>(limit),
      .inv_scale    = static_cast<float>(inv_scale),
  };

  auto params = Kernel::to_underlying_arguments(args);
  dim3 grid   = Kernel::get_grid_shape(params);
  mutlass::device_kernel<Kernel><<<grid, Kernel::MaxThreadsPerBlock, Kernel::SharedStorageSize, stream>>>(params);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}



TVM_FFI_DLL_EXPORT_TYPED_FUNC(mp31_ragged_moe_gemm_w4a8_swiglu_fp8_dynm, mp31_ragged_moe_gemm_w4a8_swiglu_fp8_dynm);