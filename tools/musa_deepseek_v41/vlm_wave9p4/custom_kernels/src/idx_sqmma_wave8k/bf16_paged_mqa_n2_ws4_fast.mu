#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include <musa_runtime.h>
#include <mutlass/device_kernel.h>
#include <cstdint>
#include "mp31_bf16_paged_mqa_logits.hpp"

namespace ffi = tvm::ffi;
using namespace mute;

void main_fn(ffi::TensorView q,
             ffi::TensorView index_cache,
             ffi::TensorView block_table,
             ffi::TensorView head_weights,
             ffi::TensorView positions,
             ffi::TensorView cand_mask,
             ffi::TensorView out_logits,
             int64_t committed,
             int64_t ratio,
             int64_t has_cand,
             int64_t pos_is_i64,
             int64_t bt_is_i64,
             int64_t groups_per_req,
             int64_t num_mps) {
  constexpr uint32_t kNextN = 2;
  constexpr uint32_t kNumHeads = 32;
  constexpr uint32_t kHeadDim = 128;
  constexpr uint32_t kBlockKV = 64;
  constexpr uint32_t kNumWS = 4;
  constexpr uint32_t kStagesQ = 2;
  constexpr uint32_t kStagesK = 2;
  constexpr bool kExact = false;

  const int32_t total_q = static_cast<int32_t>(q.size(0));
  const int32_t batch_size = total_q / static_cast<int32_t>(kNextN);
  const int32_t num_pages = static_cast<int32_t>(index_cache.size(0));
  const int32_t page_size = static_cast<int32_t>(index_cache.size(1));
  const int32_t num_kv_blocks = num_pages * (page_size / static_cast<int32_t>(kBlockKV));
  const int32_t max_pages = static_cast<int32_t>(block_table.size(1));

  using Element = mutlass::bfloat16_t;
  auto stride_q = make_stride(int64_t(kHeadDim), _1{});
  auto stride_k = make_stride(int64_t(kHeadDim), _1{}, int64_t(kBlockKV) * int64_t(kHeadDim));
  auto stride_bt = make_stride(int64_t(block_table.stride(0)), _1{});
  auto stride_logits = make_stride(int64_t(out_logits.stride(0)), _1{});

  using Kernel = wave8k::Mp31Bf16PagedMqaLogits<
      kNextN, kNumHeads, kHeadDim, kBlockKV, kNumWS, kStagesQ, kStagesK, kExact,
      decltype(stride_q), decltype(stride_k), decltype(stride_bt), decltype(stride_logits)>;

  typename Kernel::Arguments args = {
      .ptr_q = static_cast<Element const*>(q.data_ptr()),
      .stride_q = stride_q,
      .ptr_k = static_cast<Element const*>(index_cache.data_ptr()),
      .stride_k = stride_k,
      .ptr_hw_bf16 = static_cast<uint16_t const*>(head_weights.data_ptr()),
      .ptr_pos_i64 = pos_is_i64 ? static_cast<int64_t const*>(positions.data_ptr()) : nullptr,
      .ptr_pos_i32 = pos_is_i64 ? nullptr : static_cast<int32_t const*>(positions.data_ptr()),
      .ptr_cand = has_cand ? static_cast<uint8_t const*>(cand_mask.data_ptr()) : nullptr,
      .ptr_bt_i32 = bt_is_i64 ? nullptr : static_cast<int32_t const*>(block_table.data_ptr()),
      .ptr_bt_i64 = bt_is_i64 ? static_cast<int64_t const*>(block_table.data_ptr()) : nullptr,
      .stride_block_table = stride_bt,
      .ptr_logits = static_cast<float*>(out_logits.data_ptr()),
      .stride_logits = stride_logits,
      .batch_size = batch_size,
      .groups_per_req = static_cast<int32_t>(groups_per_req),
      .num_kv_blocks_total = num_kv_blocks,
      .committed = static_cast<int32_t>(committed),
      .max_pages = max_pages,
      .ratio = static_cast<int32_t>(ratio),
      .page_size = page_size,
  };

  musaStream_t stream = static_cast<musaStream_t>(TVMFFIEnvGetStream(q.device().device_type, q.device().device_id));
  auto params = Kernel::to_underlying_arguments(args);
  mutlass::device_kernel<Kernel>
      <<<static_cast<uint32_t>(num_mps), Kernel::MaxThreadsPerBlock, Kernel::SharedStorageSize, stream>>>(params);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(main, main_fn);
