/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/
#include <glog/logging.h>
#include <torch/utils.h>

#include <cstdint>
#include <cstring>
#include <utility>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_prefix_restore.h"
#include "core/kernels/musa/musa_kernel_utils.h"
namespace xllm::kernel::musa {
namespace {
template <typename TableType>
__global__ void snapshot_prefix_kernel(const uint8_t* target,
                                       const TableType* table,
                                       int64_t* slots,
                                       uint8_t* saved,
                                       int64_t* prefixes,
                                       int64_t begin,
                                       int64_t first,
                                       int64_t ratio,
                                       bool ring,
                                       bool recurrent,
                                       int64_t block_size,
                                       int64_t swa_block_size,
                                       int64_t table_columns,
                                       int64_t target_rows,
                                       int64_t row_bytes) {
  const int64_t row = blockIdx.x;
  const int64_t logical = first + row * (recurrent ? 2 : 1);
  int64_t column = logical / (recurrent ? swa_block_size : block_size);
  if (ring || recurrent) {
    column %= table_columns;
  }
  const int64_t block = static_cast<int64_t>(table[column]);
  const int64_t slot = block * block_size + logical % block_size;
  const int64_t prefix =
      recurrent ? logical - begin + 1 : (logical + 1) * ratio - begin;
  if (threadIdx.x == 0) {
    slots[row] = slot;
    prefixes[row] = prefix;
  }
  const int64_t read_slot =
      slot < 0 ? 0 : (slot >= target_rows ? target_rows - 1 : slot);
  for (int64_t offset = threadIdx.x; offset < row_bytes; offset += blockDim.x) {
    saved[row * row_bytes + offset] = target[read_slot * row_bytes + offset];
  }
}

__global__ void restore_suffix_kernel(uint8_t* target,
                                      const int64_t* slots,
                                      const uint8_t* saved,
                                      const int64_t* prefix_lengths,
                                      int64_t accepted,
                                      int64_t target_rows,
                                      int64_t row_bytes) {
  const int64_t row = blockIdx.x;
  const int64_t slot = slots[row];
  if (prefix_lengths[row] <= accepted || slot < 0 || slot >= target_rows) {
    return;
  }
  for (int64_t offset = threadIdx.x; offset < row_bytes; offset += blockDim.x) {
    target[slot * row_bytes + offset] = saved[row * row_bytes + offset];
  }
}
}  // namespace

std::vector<torch::Tensor> deepseek_v41_snapshot_prefix(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t begin,
    int64_t tokens,
    int64_t ratio,
    bool ring,
    bool recurrent,
    int64_t swa_block_size) {
  CHECK(cache.defined() && table.defined());
  CHECK(cache.device().type() == torch::kPrivateUse1);
  CHECK_EQ(cache.device(), table.device());
  CHECK(cache.is_contiguous() && table.is_contiguous());
  CHECK_EQ(cache.dim(), 3);
  CHECK_EQ(table.dim(), 2);
  CHECK_EQ(table.size(0), 1);
  CHECK_GT(table.size(1), 0);
  CHECK(table.scalar_type() == torch::kInt32 ||
        table.scalar_type() == torch::kInt64);
  CHECK_GT(cache.size(0), 0);
  CHECK_GT(cache.size(1), 0);
  CHECK_GT(cache.size(2), 0);
  CHECK_GE(begin, 0);
  CHECK_GT(tokens, 0);
  CHECK_LE(tokens, 16);  // W8X2_Q16_PR1
  CHECK(ratio == 1 || ratio == 2);
  if (recurrent) {
    CHECK_EQ(cache.size(1), 32);
    CHECK_GT(swa_block_size, 0);
    CHECK_EQ(swa_block_size % 32, 0);
  } else {
    CHECK_GE(cache.size(1), tokens);
  }
  const int64_t first = recurrent ? begin + begin % 2 : begin / ratio;
  const int64_t count = recurrent ? (begin + tokens - first + 1) / 2
                                  : (begin + tokens) / ratio - first;
  if (!ring && !recurrent) {
    CHECK_LE(first + count, table.size(1) * cache.size(1));
  }
  torch::DeviceGuard guard(cache.device());
  auto slots = torch::empty({count}, table.options().dtype(torch::kInt64));
  auto prefixes = torch::empty_like(slots);
  auto values = torch::empty({count, cache.size(2)}, cache.options());
  if (count > 0) {
    const auto launch = [&](auto* page_ids) {
      snapshot_prefix_kernel<<<static_cast<uint32_t>(count),
                               256,
                               0,
                               current_musa_stream(cache.device())>>>(
          static_cast<const uint8_t*>(cache.data_ptr()),
          page_ids,
          slots.data_ptr<int64_t>(),
          static_cast<uint8_t*>(values.data_ptr()),
          prefixes.data_ptr<int64_t>(),
          begin,
          first,
          ratio,
          ring,
          recurrent,
          cache.size(1),
          swa_block_size,
          table.size(1),
          cache.size(0) * cache.size(1),
          cache.size(2) * cache.element_size());
    };
    if (table.scalar_type() == torch::kInt32) {
      launch(table.data_ptr<int32_t>());
    } else {
      launch(table.data_ptr<int64_t>());
    }
    CHECK_EQ(musaGetLastError(), musaSuccess);
  }
  return {std::move(slots), std::move(values), std::move(prefixes)};
}

void deepseek_v41_restore_suffix(const torch::Tensor& target,
                                 const torch::Tensor& slots,
                                 const torch::Tensor& saved,
                                 const torch::Tensor& prefix_lengths,
                                 int64_t accepted) {
  CHECK(target.defined() && slots.defined() && saved.defined() &&
        prefix_lengths.defined());
  CHECK(target.device().type() == torch::kPrivateUse1);
  CHECK_EQ(target.dim(), 2);
  CHECK_EQ(saved.dim(), 2);
  CHECK_EQ(slots.dim(), 1);
  CHECK_EQ(prefix_lengths.sizes(), slots.sizes());
  CHECK_EQ(saved.size(0), slots.numel());
  CHECK_EQ(saved.size(1), target.size(1));
  CHECK_EQ(saved.scalar_type(), target.scalar_type());
  CHECK_EQ(slots.scalar_type(), torch::kInt64);
  CHECK_EQ(prefix_lengths.scalar_type(), torch::kInt64);
  CHECK_GE(accepted, 0);
  CHECK_LE(slots.numel(), 16);  // W8X2_Q16_PR2
  for (const torch::Tensor& tensor : {target, slots, saved, prefix_lengths}) {
    CHECK_EQ(tensor.device(), target.device());
    CHECK(tensor.is_contiguous());
  }
  if (slots.numel() == 0) {
    return;
  }
  torch::DeviceGuard guard(target.device());
  restore_suffix_kernel<<<static_cast<uint32_t>(slots.numel()),
                          256,
                          0,
                          current_musa_stream(target.device())>>>(
      static_cast<uint8_t*>(target.data_ptr()),
      slots.data_ptr<int64_t>(),
      static_cast<const uint8_t*>(saved.data_ptr()),
      prefix_lengths.data_ptr<int64_t>(),
      accepted,
      target.size(0),
      target.size(1) * target.element_size());
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

namespace {

template <typename TableType>
__global__ void snapshot_batch_fused_kernel(
    const DeepseekV41BatchCacheDesc* __restrict__ descs,
    const TableType* __restrict__ swa_table,
    int64_t swa_cols,
    const TableType* __restrict__ c1_table,
    int64_t c1_cols,
    const TableType* __restrict__ c2_table,
    int64_t c2_cols,
    const int64_t* __restrict__ begins,
    int64_t* __restrict__ slots_out,      // [R, T, 6]
    int64_t* __restrict__ prefixes_out,   // [R, T, 6]
    uint8_t* __restrict__ saved_out,      // [R, bytes_per_req]
    int64_t num_tensors,
    int64_t bytes_per_req,
    int64_t per_req_q,
    int64_t swa_block_size) {
  const int64_t rt = static_cast<int64_t>(blockIdx.x);
  const int64_t r = rt / num_tensors;
  const int64_t t = rt - r * num_tensors;
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const DeepseekV41BatchCacheDesc d = descs[t];
  const int64_t begin = begins[r];

  int64_t first = 0, count = 0;
  if (d.recurrent) {
    first = begin + (begin & 1);
    count = (begin + per_req_q - first + 1) / 2;
  } else {
    first = begin / d.ratio;
    count = (begin + per_req_q) / d.ratio - first;
  }
  const int64_t meta_idx = (r * num_tensors + t) * per_req_q + row;
  if (row >= count) {
    if (threadIdx.x == 0) {
      slots_out[meta_idx] = -1;
      prefixes_out[meta_idx] = 0;
    }
    return;
  }

  const TableType* tbl = (d.table_kind == 0) ? (swa_table + r * swa_cols)
                        : (d.table_kind == 1 ? (c1_table + r * c1_cols)
                                             : (c2_table + r * c2_cols));
  const int64_t tcols = (d.table_kind == 0) ? swa_cols
                      : (d.table_kind == 1 ? c1_cols : c2_cols);
  const int64_t logical = first + row * (d.recurrent ? 2 : 1);
  int64_t col = logical / (d.recurrent ? swa_block_size : d.block_size);
  if (d.ring || d.recurrent) {
    col %= tcols;
  }
  const int64_t block = static_cast<int64_t>(tbl[col]);
  const int64_t slot = block * d.block_size + (logical % d.block_size);
  const int64_t prefix =
      d.recurrent ? (logical - begin + 1) : ((logical + 1) * d.ratio - begin);
  if (threadIdx.x == 0) {
    slots_out[meta_idx] = slot;
    prefixes_out[meta_idx] = prefix;
  }
  const int64_t read_slot =
      slot < 0 ? 0 : (slot >= d.target_rows ? d.target_rows - 1 : slot);
  const uint8_t* src = d.cache_ptr + read_slot * d.row_bytes;
  uint8_t* dst = saved_out + r * bytes_per_req + d.buf_offset + row * d.row_bytes;
  if ((d.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int64_t vecs = d.row_bytes >> 4;
    for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
  } else {
    for (int64_t b = threadIdx.x; b < d.row_bytes; b += blockDim.x) {
      dst[b] = src[b];
    }
  }
}

__global__ void restore_batch_fused_kernel(
    const DeepseekV41BatchCacheDesc* __restrict__ descs,
    const int64_t* __restrict__ slots_in,     // [R, T, 6]
    const int64_t* __restrict__ prefixes_in,  // [R, T, 6]
    const uint8_t* __restrict__ saved_in,     // [R, bytes_per_req]
    const int64_t* __restrict__ req_indices,  // [K]
    const int64_t* __restrict__ accepted_in,  // [K]
    int64_t num_tensors,
    int64_t bytes_per_req,
    int64_t per_req_q) {
  const int64_t kt = static_cast<int64_t>(blockIdx.x);
  const int64_t k = kt / num_tensors;
  const int64_t t = kt - k * num_tensors;
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int64_t r = req_indices[k];
  const int64_t accepted = accepted_in[k];
  const int64_t meta_idx = (r * num_tensors + t) * per_req_q + row;
  const int64_t slot = slots_in[meta_idx];
  const int64_t prefix = prefixes_in[meta_idx];
  const DeepseekV41BatchCacheDesc d = descs[t];
  if (prefix <= accepted || slot < 0 || slot >= d.target_rows) {
    return;
  }
  const uint8_t* src = saved_in + r * bytes_per_req + d.buf_offset + row * d.row_bytes;
  uint8_t* dst = d.cache_ptr + slot * d.row_bytes;
  if ((d.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int64_t vecs = d.row_bytes >> 4;
    for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
  } else {
    for (int64_t b = threadIdx.x; b < d.row_bytes; b += blockDim.x) {
      dst[b] = src[b];
    }
  }
}

struct W5wSmallI64 {
  int64_t v[16];
};

template <typename TableType>
__global__ void snapshot_batch_fused_byval_kernel(
    const DeepseekV41BatchCacheDesc* __restrict__ descs,
    const TableType* __restrict__ swa_table,
    int64_t swa_cols,
    const TableType* __restrict__ c1_table,
    int64_t c1_cols,
    const TableType* __restrict__ c2_table,
    int64_t c2_cols,
    W5wSmallI64 begins_val,
    int64_t* __restrict__ slots_out,
    int64_t* __restrict__ prefixes_out,
    uint8_t* __restrict__ saved_out,
    int64_t num_tensors,
    int64_t bytes_per_req,
    int64_t per_req_q,
    int64_t swa_block_size) {
  const int64_t rt = static_cast<int64_t>(blockIdx.x);
  const int64_t r = rt / num_tensors;
  const int64_t t = rt - r * num_tensors;
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const DeepseekV41BatchCacheDesc d = descs[t];
  const int64_t begin = begins_val.v[r];

  int64_t first = 0, count = 0;
  if (d.recurrent) {
    first = begin + (begin & 1);
    count = (begin + per_req_q - first + 1) / 2;
  } else {
    first = begin / d.ratio;
    count = (begin + per_req_q) / d.ratio - first;
  }
  const int64_t meta_idx = (r * num_tensors + t) * per_req_q + row;
  if (row >= count) {
    if (threadIdx.x == 0) {
      slots_out[meta_idx] = -1;
      prefixes_out[meta_idx] = 0;
    }
    return;
  }

  const TableType* tbl = (d.table_kind == 0) ? (swa_table + r * swa_cols)
                        : (d.table_kind == 1 ? (c1_table + r * c1_cols)
                                             : (c2_table + r * c2_cols));
  const int64_t tcols = (d.table_kind == 0) ? swa_cols
                      : (d.table_kind == 1 ? c1_cols : c2_cols);
  const int64_t logical = first + row * (d.recurrent ? 2 : 1);
  int64_t col = logical / (d.recurrent ? swa_block_size : d.block_size);
  if (d.ring || d.recurrent) {
    col %= tcols;
  }
  const int64_t block = static_cast<int64_t>(tbl[col]);
  const int64_t slot = block * d.block_size + (logical % d.block_size);
  const int64_t prefix =
      d.recurrent ? (logical - begin + 1) : ((logical + 1) * d.ratio - begin);
  if (threadIdx.x == 0) {
    slots_out[meta_idx] = slot;
    prefixes_out[meta_idx] = prefix;
  }
  const int64_t read_slot =
      slot < 0 ? 0 : (slot >= d.target_rows ? d.target_rows - 1 : slot);
  const uint8_t* src = d.cache_ptr + read_slot * d.row_bytes;
  uint8_t* dst = saved_out + r * bytes_per_req + d.buf_offset + row * d.row_bytes;
  if ((d.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int64_t vecs = d.row_bytes >> 4;
    for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
  } else {
    for (int64_t b = threadIdx.x; b < d.row_bytes; b += blockDim.x) {
      dst[b] = src[b];
    }
  }
}

__global__ void restore_batch_fused_byval_kernel(
    const DeepseekV41BatchCacheDesc* __restrict__ descs,
    const int64_t* __restrict__ slots_in,
    const int64_t* __restrict__ prefixes_in,
    const uint8_t* __restrict__ saved_in,
    W5wSmallI64 req_indices_val,
    W5wSmallI64 accepted_val,
    int64_t num_tensors,
    int64_t bytes_per_req,
    int64_t per_req_q) {
  const int64_t kt = static_cast<int64_t>(blockIdx.x);
  const int64_t k = kt / num_tensors;
  const int64_t t = kt - k * num_tensors;
  const int64_t row = static_cast<int64_t>(blockIdx.y);
  const int64_t r = req_indices_val.v[k];
  const int64_t accepted = accepted_val.v[k];
  const int64_t meta_idx = (r * num_tensors + t) * per_req_q + row;
  const int64_t slot = slots_in[meta_idx];
  const int64_t prefix = prefixes_in[meta_idx];
  const DeepseekV41BatchCacheDesc d = descs[t];
  if (prefix <= accepted || slot < 0 || slot >= d.target_rows) {
    return;
  }
  const uint8_t* src = saved_in + r * bytes_per_req + d.buf_offset + row * d.row_bytes;
  uint8_t* dst = d.cache_ptr + slot * d.row_bytes;
  if ((d.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int64_t vecs = d.row_bytes >> 4;
    for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
  } else {
    for (int64_t b = threadIdx.x; b < d.row_bytes; b += blockDim.x) {
      dst[b] = src[b];
    }
  }
}

struct W5wDescCacheEntry {
  std::vector<uint8_t> raw;
  torch::Tensor gpu;
};

torch::Tensor w5w_get_cached_descs_gpu(
    const std::vector<DeepseekV41BatchCacheDesc>& descs,
    const torch::Device& dev) {
  static W5wDescCacheEntry cache[16];
  const int di = (dev.index() >= 0 && dev.index() < 16) ? dev.index() : 0;
  auto& e = cache[di];
  const size_t nbytes = descs.size() * sizeof(DeepseekV41BatchCacheDesc);
  if (e.gpu.defined() && e.raw.size() == nbytes &&
      std::memcmp(e.raw.data(), descs.data(), nbytes) == 0) {
    return e.gpu;
  }
  e.raw.resize(nbytes);
  std::memcpy(e.raw.data(), descs.data(), nbytes);
  torch::Tensor tmp = torch::empty({static_cast<int64_t>(nbytes)},
                                   torch::TensorOptions().dtype(torch::kUInt8));
  std::memcpy(tmp.data_ptr(), descs.data(), nbytes);
  e.gpu = tmp.to(dev, /*non_blocking=*/false);
  return e.gpu;
}

}  // namespace

DeepseekV41BatchSnapshotResult deepseek_v41_snapshot_batch_fused(
    const std::vector<DeepseekV41BatchCacheDesc>& descs,
    int64_t bytes_per_req,
    const torch::Tensor& swa_table,
    const torch::Tensor& c1_table,
    const torch::Tensor& c2_table,
    const std::vector<int64_t>& begins,
    int64_t per_req_q,
    int64_t swa_block_size) {
  DeepseekV41BatchSnapshotResult res;
  const int64_t T = static_cast<int64_t>(descs.size());
  const int64_t R = static_cast<int64_t>(begins.size());
  if (T == 0 || R == 0) return res;
  const auto dev = swa_table.device();
  torch::DeviceGuard guard(dev);

  // W5W_SNAPSHOT_ZERO_HTOD: Cached static descs_gpu + pass begins by value (0 HtoD syncs!)
  res.descs_gpu = w5w_get_cached_descs_gpu(descs, dev);
  res.slots_gpu = torch::empty({R, T, per_req_q}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  res.prefixes_gpu = torch::empty({R, T, per_req_q}, torch::TensorOptions().dtype(torch::kInt64).device(dev));
  res.saved_gpu = torch::empty({R, bytes_per_req}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  res.num_tensors = T;
  res.num_reqs = R;
  res.bytes_per_req = bytes_per_req;
  res.per_req_q = per_req_q;

  const torch::Tensor swa_c = swa_table.contiguous();
  const torch::Tensor c1_c = c1_table.defined() ? c1_table.contiguous() : c1_table;
  const torch::Tensor c2_c = c2_table.defined() ? c2_table.contiguous() : c2_table;
  const dim3 grid(static_cast<uint32_t>(R * T), static_cast<uint32_t>(per_req_q));
  const auto stream = current_musa_stream(dev);
  if (R <= 16) {
    W5wSmallI64 bval{};
    for (int64_t i = 0; i < R; ++i) bval.v[i] = begins[static_cast<size_t>(i)];
    if (swa_c.scalar_type() == torch::kInt32) {
      snapshot_batch_fused_byval_kernel<int32_t><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const DeepseekV41BatchCacheDesc*>(res.descs_gpu.data_ptr()),
          swa_c.data_ptr<int32_t>(), swa_c.size(1),
          c1_c.defined() ? c1_c.data_ptr<int32_t>() : nullptr, c1_c.defined() ? c1_c.size(1) : 0,
          c2_c.defined() ? c2_c.data_ptr<int32_t>() : nullptr, c2_c.defined() ? c2_c.size(1) : 0,
          bval,
          res.slots_gpu.data_ptr<int64_t>(),
          res.prefixes_gpu.data_ptr<int64_t>(),
          res.saved_gpu.data_ptr<uint8_t>(),
          T, bytes_per_req, per_req_q, swa_block_size);
    } else {
      snapshot_batch_fused_byval_kernel<int64_t><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const DeepseekV41BatchCacheDesc*>(res.descs_gpu.data_ptr()),
          swa_c.data_ptr<int64_t>(), swa_c.size(1),
          c1_c.defined() ? c1_c.data_ptr<int64_t>() : nullptr, c1_c.defined() ? c1_c.size(1) : 0,
          c2_c.defined() ? c2_c.data_ptr<int64_t>() : nullptr, c2_c.defined() ? c2_c.size(1) : 0,
          bval,
          res.slots_gpu.data_ptr<int64_t>(),
          res.prefixes_gpu.data_ptr<int64_t>(),
          res.saved_gpu.data_ptr<uint8_t>(),
          T, bytes_per_req, per_req_q, swa_block_size);
    }
  } else {
    torch::Tensor begins_cpu = torch::empty({R}, torch::TensorOptions().dtype(torch::kInt64));
    std::memcpy(begins_cpu.data_ptr(), begins.data(), static_cast<size_t>(R * sizeof(int64_t)));
    torch::Tensor begins_gpu = begins_cpu.to(dev, /*non_blocking=*/false);
    if (swa_c.scalar_type() == torch::kInt32) {
      snapshot_batch_fused_kernel<int32_t><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const DeepseekV41BatchCacheDesc*>(res.descs_gpu.data_ptr()),
          swa_c.data_ptr<int32_t>(), swa_c.size(1),
          c1_c.defined() ? c1_c.data_ptr<int32_t>() : nullptr, c1_c.defined() ? c1_c.size(1) : 0,
          c2_c.defined() ? c2_c.data_ptr<int32_t>() : nullptr, c2_c.defined() ? c2_c.size(1) : 0,
          begins_gpu.data_ptr<int64_t>(),
          res.slots_gpu.data_ptr<int64_t>(),
          res.prefixes_gpu.data_ptr<int64_t>(),
          res.saved_gpu.data_ptr<uint8_t>(),
          T, bytes_per_req, per_req_q, swa_block_size);
    } else {
      snapshot_batch_fused_kernel<int64_t><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const DeepseekV41BatchCacheDesc*>(res.descs_gpu.data_ptr()),
          swa_c.data_ptr<int64_t>(), swa_c.size(1),
          c1_c.defined() ? c1_c.data_ptr<int64_t>() : nullptr, c1_c.defined() ? c1_c.size(1) : 0,
          c2_c.defined() ? c2_c.data_ptr<int64_t>() : nullptr, c2_c.defined() ? c2_c.size(1) : 0,
          begins_gpu.data_ptr<int64_t>(),
          res.slots_gpu.data_ptr<int64_t>(),
          res.prefixes_gpu.data_ptr<int64_t>(),
          res.saved_gpu.data_ptr<uint8_t>(),
          T, bytes_per_req, per_req_q, swa_block_size);
    }
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
  return res;
}

void deepseek_v41_restore_batch_fused(
    const DeepseekV41BatchSnapshotResult& snap,
    const std::vector<int64_t>& req_indices,
    const std::vector<int64_t>& accepted_lens) {
  const int64_t K = static_cast<int64_t>(req_indices.size());
  if (K == 0 || snap.num_tensors == 0) return;
  const auto dev = snap.saved_gpu.device();
  torch::DeviceGuard guard(dev);
  // W5W_RESTORE_ZERO_HTOD: pass req_indices & accepted_lens by value for K<=16 (0 HtoD syncs!)
  const dim3 grid(static_cast<uint32_t>(K * snap.num_tensors),
                  static_cast<uint32_t>(snap.per_req_q));
  if (K <= 16) {
    W5wSmallI64 rval{}, aval{};
    for (int64_t i = 0; i < K; ++i) {
      rval.v[i] = req_indices[static_cast<size_t>(i)];
      aval.v[i] = accepted_lens[static_cast<size_t>(i)];
    }
    restore_batch_fused_byval_kernel<<<grid, 128, 0, current_musa_stream(dev)>>>(
        reinterpret_cast<const DeepseekV41BatchCacheDesc*>(snap.descs_gpu.data_ptr()),
        snap.slots_gpu.data_ptr<int64_t>(),
        snap.prefixes_gpu.data_ptr<int64_t>(),
        snap.saved_gpu.data_ptr<uint8_t>(),
        rval,
        aval,
        snap.num_tensors,
        snap.bytes_per_req,
        snap.per_req_q);
  } else {
    torch::Tensor r_cpu = torch::empty({K}, torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor a_cpu = torch::empty({K}, torch::TensorOptions().dtype(torch::kInt64));
    std::memcpy(r_cpu.data_ptr(), req_indices.data(), static_cast<size_t>(K * sizeof(int64_t)));
    std::memcpy(a_cpu.data_ptr(), accepted_lens.data(), static_cast<size_t>(K * sizeof(int64_t)));
    torch::Tensor r_gpu = r_cpu.to(dev, /*non_blocking=*/false);
    torch::Tensor a_gpu = a_cpu.to(dev, /*non_blocking=*/false);
    restore_batch_fused_kernel<<<grid, 128, 0, current_musa_stream(dev)>>>(
        reinterpret_cast<const DeepseekV41BatchCacheDesc*>(snap.descs_gpu.data_ptr()),
        snap.slots_gpu.data_ptr<int64_t>(),
        snap.prefixes_gpu.data_ptr<int64_t>(),
        snap.saved_gpu.data_ptr<uint8_t>(),
        r_gpu.data_ptr<int64_t>(),
        a_gpu.data_ptr<int64_t>(),
        snap.num_tensors,
        snap.bytes_per_req,
        snap.per_req_q);
  }
  CHECK_EQ(musaGetLastError(), musaSuccess);
}


// W8O_COMMIT_TREE_BRANCH_B_IMPL
namespace {
__global__ void commit_tree_branch_b_fused_byval_kernel(
    const DeepseekV41BatchCacheDesc* __restrict__ descs,
    const int64_t* __restrict__ slots_in,
    W5wSmallI64 req_indices_val,
    W5wSmallI64 branch_b_lens_val,
    W5wSmallI64 begins_val,
    int64_t num_tensors,
    int64_t per_req_q) {
  const int64_t kt = static_cast<int64_t>(blockIdx.x);
  const int64_t k = kt / num_tensors;
  const int64_t t = kt - k * num_tensors;
  const int64_t copy_idx = static_cast<int64_t>(blockIdx.y);  // 0 or 1
  const int64_t r = req_indices_val.v[k];
  const int64_t L = branch_b_lens_val.v[k];  // 2 or 3
  const int64_t p = begins_val.v[k];
  // W9R_COMMIT_BRANCH_TREE3B:
  // L in {2, 3}: Depth-0 Branch B win (q=10 -> b_slot=6, last_g=3);
  // L in {13, 14}: Depth-1 Branch C/B win (q=10 -> b_slot=8, last_g=4, eff_L = L - 10 in {3, 4})
  if (L < 2 || (per_req_q != 6 && per_req_q != 8 && per_req_q != 10 && per_req_q != 12 && per_req_q != 16)) return;
  // W10E_COMMIT_L23 + Wave 3.5 Wide Tree (L >= 256 encodes (win_grp << 8) | low!)
  const int64_t L_low = (L >= 256) ? (L & 0xFF) : L;
  const bool is_d1 = (L_low >= 10);
  const int64_t last_g = (L >= 256) ? (L >> 8) : ((per_req_q >> 1) - 1);
  const int64_t b_slot = (L >= 256) ? (last_g * 2) : (per_req_q - 2);
  const int64_t eff_L = (L_low >= 20) ? (L_low - 20) : (is_d1 ? (L_low - 10) : L_low);

  const DeepseekV41BatchCacheDesc d = descs[t];
  int64_t src_row = -1;
  int64_t dst_row = -1;
  if (!is_d1) {
    if (!d.recurrent && d.ratio == 1) {
      if (copy_idx == 0) {
        src_row = b_slot;
        dst_row = 1;
      } else if (copy_idx == 1 && eff_L >= 3) {
        src_row = b_slot + 1;
        dst_row = 2;
      }
    } else if (!d.recurrent && d.ratio == 2) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          src_row = last_g;
          dst_row = 0;
        } else if (eff_L >= 3) {
          src_row = last_g;
          dst_row = 1;
        }
      }
    } else if (d.recurrent) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          if (eff_L >= 3) {
            src_row = last_g;
            dst_row = 1;
          }
        } else {
          src_row = last_g;
          dst_row = 0;
        }
      }
    }
  } else {
    // Depth-1 Branch B / Tree-2L Leaf-1 win: row 0 (anchor) and row 1 (a0) already in place!
    if (!d.recurrent && d.ratio == 1) {
      if (copy_idx == 0 && eff_L >= 3) {
        src_row = (L == 23) ? (b_slot + 1) : b_slot;
        dst_row = 2;
      } else if (copy_idx == 1 && eff_L >= 4) {
        src_row = b_slot + 1;
        dst_row = 3;
      }
    } else if (!d.recurrent && d.ratio == 2) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          if (eff_L >= 4) {
            src_row = last_g;
            dst_row = 1;
          }
        } else if (eff_L >= 3) {
          src_row = last_g;
          dst_row = 1;
        }
      }
    } else if (d.recurrent) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          if (eff_L >= 3) {
            src_row = last_g;
            dst_row = 1;
          }
        } else if (eff_L >= 4) {
          src_row = last_g;
          dst_row = 1;
        }
      }
    }
  }
  if (src_row < 0 || dst_row < 0) return;

  const int64_t base_meta = (r * num_tensors + t) * per_req_q;
  const int64_t s_slot = slots_in[base_meta + src_row];
  const int64_t d_slot = slots_in[base_meta + dst_row];
  if (s_slot < 0 || d_slot < 0 || s_slot >= d.target_rows ||
      d_slot >= d.target_rows || s_slot == d_slot) {
    return;
  }
  const uint8_t* src = d.cache_ptr + s_slot * d.row_bytes;
  uint8_t* dst = d.cache_ptr + d_slot * d.row_bytes;
  if ((d.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int64_t vecs = d.row_bytes >> 4;
    for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
  } else {
    for (int64_t b = threadIdx.x; b < d.row_bytes; b += blockDim.x) {
      dst[b] = src[b];
    }
  }
}

__global__ void commit_tree_branch_b_fused_devlens_kernel(
    const DeepseekV41BatchCacheDesc* __restrict__ descs,
    const int64_t* __restrict__ slots_in,
    W5wSmallI64 req_indices_val,
    W5wSmallI64 batch_pos_val,
    const int64_t* __restrict__ branch_b_lens_dev,
    W5wSmallI64 begins_val,
    int64_t num_tensors,
    int64_t per_req_q) {
  const int64_t kt = static_cast<int64_t>(blockIdx.x);
  const int64_t k = kt / num_tensors;
  const int64_t t = kt - k * num_tensors;
  const int64_t copy_idx = static_cast<int64_t>(blockIdx.y);  // 0 or 1
  const int64_t r = req_indices_val.v[k];
  const int64_t L = branch_b_lens_dev[batch_pos_val.v[k]];
  const int64_t p = begins_val.v[k];
  if (L < 2 || (per_req_q != 6 && per_req_q != 8 && per_req_q != 10)) return;
  const bool is_d1 = (L >= 10);
  const int64_t b_slot = per_req_q - 2;
  const int64_t last_g = (per_req_q >> 1) - 1;
  const int64_t eff_L = (L >= 20) ? (L - 20) : (is_d1 ? (L - 10) : L);

  const DeepseekV41BatchCacheDesc d = descs[t];
  int64_t src_row = -1;
  int64_t dst_row = -1;
  if (!is_d1) {
    if (!d.recurrent && d.ratio == 1) {
      if (copy_idx == 0) {
        src_row = b_slot;
        dst_row = 1;
      } else if (copy_idx == 1 && eff_L >= 3) {
        src_row = b_slot + 1;
        dst_row = 2;
      }
    } else if (!d.recurrent && d.ratio == 2) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          src_row = last_g;
          dst_row = 0;
        } else if (eff_L >= 3) {
          src_row = last_g;
          dst_row = 1;
        }
      }
    } else if (d.recurrent) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          if (eff_L >= 3) {
            src_row = last_g;
            dst_row = 1;
          }
        } else {
          src_row = last_g;
          dst_row = 0;
        }
      }
    }
  } else {
    if (!d.recurrent && d.ratio == 1) {
      if (copy_idx == 0 && eff_L >= 3) {
        src_row = (L == 23) ? (b_slot + 1) : b_slot;
        dst_row = 2;
      } else if (copy_idx == 1 && eff_L >= 4) {
        src_row = b_slot + 1;
        dst_row = 3;
      }
    } else if (!d.recurrent && d.ratio == 2) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          if (eff_L >= 4) {
            src_row = last_g;
            dst_row = 1;
          }
        } else if (eff_L >= 3) {
          src_row = last_g;
          dst_row = 1;
        }
      }
    } else if (d.recurrent) {
      if (copy_idx == 0) {
        if ((p & 1) == 0) {
          if (eff_L >= 3) {
            src_row = last_g;
            dst_row = 1;
          }
        } else if (eff_L >= 4) {
          src_row = last_g;
          dst_row = 1;
        }
      }
    }
  }
  if (src_row < 0 || dst_row < 0) return;

  const int64_t base_meta = (r * num_tensors + t) * per_req_q;
  const int64_t s_slot = slots_in[base_meta + src_row];
  const int64_t d_slot = slots_in[base_meta + dst_row];
  if (s_slot < 0 || d_slot < 0 || s_slot >= d.target_rows ||
      d_slot >= d.target_rows || s_slot == d_slot) {
    return;
  }
  const uint8_t* src = d.cache_ptr + s_slot * d.row_bytes;
  uint8_t* dst = d.cache_ptr + d_slot * d.row_bytes;
  if ((d.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 &&
      (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
    const int64_t vecs = d.row_bytes >> 4;
    for (int64_t v = threadIdx.x; v < vecs; v += blockDim.x) {
      reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
  } else {
    for (int64_t b = threadIdx.x; b < d.row_bytes; b += blockDim.x) {
      dst[b] = src[b];
    }
  }
}
}  // namespace

void deepseek_v41_commit_tree_branch_b_fused(
    const DeepseekV41BatchSnapshotResult& snap,
    const std::vector<int64_t>& req_indices,
    const std::vector<int64_t>& branch_b_lens,
    const std::vector<int64_t>& begins) {
  const int64_t K = static_cast<int64_t>(req_indices.size());
  if (K == 0 || snap.num_tensors == 0 || (snap.per_req_q != 6 && snap.per_req_q != 8 && snap.per_req_q != 10 && snap.per_req_q != 12 && snap.per_req_q != 16)) return;  // W9R_COMMIT_HOST_Q6_Q8_Q10
  CHECK_EQ(K, static_cast<int64_t>(branch_b_lens.size()));
  CHECK_EQ(K, static_cast<int64_t>(begins.size()));
  CHECK_LE(K, 32);
  torch::DeviceGuard guard(snap.descs_gpu.device());
  W5wSmallI64 req_val{}, len_val{}, beg_val{};
  for (int64_t i = 0; i < K; ++i) {
    req_val.v[i] = req_indices[static_cast<size_t>(i)];
    len_val.v[i] = branch_b_lens[static_cast<size_t>(i)];
    beg_val.v[i] = begins[static_cast<size_t>(i)];
  }
  const auto stream = current_musa_stream(snap.descs_gpu.device());
  const dim3 grid(static_cast<uint32_t>(K * snap.num_tensors), 2u, 1u);
  commit_tree_branch_b_fused_byval_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const DeepseekV41BatchCacheDesc*>(snap.descs_gpu.data_ptr<uint8_t>()),
      snap.slots_gpu.data_ptr<int64_t>(),
      req_val,
      len_val,
      beg_val,
      snap.num_tensors,
      snap.per_req_q);
  check_musa_kernel_launch("V4.1 W8O commit tree branch B fused");
}

void deepseek_v41_commit_tree_branch_b_fused_devlens(
    const DeepseekV41BatchSnapshotResult& snap,
    const std::vector<int64_t>& req_indices,
    const std::vector<int64_t>& batch_positions,
    const torch::Tensor& branch_b_lens_dev,
    const std::vector<int64_t>& begins) {
  const int64_t K = static_cast<int64_t>(req_indices.size());
  if (K == 0 || snap.num_tensors == 0 ||
      (snap.per_req_q != 6 && snap.per_req_q != 8 && snap.per_req_q != 10) ||
      !branch_b_lens_dev.defined() || branch_b_lens_dev.is_cpu()) {
    return;
  }
  CHECK_EQ(K, static_cast<int64_t>(batch_positions.size()));
  CHECK_EQ(K, static_cast<int64_t>(begins.size()));
  CHECK_LE(K, 32);
  CHECK_EQ(branch_b_lens_dev.scalar_type(), torch::kInt64);
  torch::Tensor lens_c = branch_b_lens_dev.is_contiguous()
                             ? branch_b_lens_dev
                             : branch_b_lens_dev.contiguous();
  torch::DeviceGuard guard(snap.descs_gpu.device());
  W5wSmallI64 req_val{}, pos_val{}, beg_val{};
  for (int64_t i = 0; i < K; ++i) {
    req_val.v[i] = req_indices[static_cast<size_t>(i)];
    pos_val.v[i] = batch_positions[static_cast<size_t>(i)];
    beg_val.v[i] = begins[static_cast<size_t>(i)];
  }
  const auto stream = current_musa_stream(snap.descs_gpu.device());
  const dim3 grid(static_cast<uint32_t>(K * snap.num_tensors), 2u, 1u);
  commit_tree_branch_b_fused_devlens_kernel<<<grid, 128, 0, stream>>>(
      reinterpret_cast<const DeepseekV41BatchCacheDesc*>(
          snap.descs_gpu.data_ptr<uint8_t>()),
      snap.slots_gpu.data_ptr<int64_t>(),
      req_val,
      pos_val,
      lens_c.data_ptr<int64_t>(),
      beg_val,
      snap.num_tensors,
      snap.per_req_q);
  check_musa_kernel_launch("V4.1 D5 commit tree branch B fused devlens");
}

}  // namespace xllm::kernel::musa
