/* Copyright 2026 The xLLM Authors.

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

#include <ATen/ATen.h>
#include <c10/util/Exception.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAGuard.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "core/kernels/musa/musa_device_error.cuh"
#include "core/kernels/musa/musa_ops_api.h"
#include "core/platform/musa/musa_pinned_staging.h"

namespace xllm::kernel::musa {
namespace {
constexpr int32_t kThreads = 256;

bool tensors_overlap(const torch::Tensor& a, const torch::Tensor& b) {
  const int64_t a_elems = a.numel();
  const int64_t b_elems = b.numel();
  if (a_elems <= 0 || b_elems <= 0) {
    return false;
  }
  const auto a_start = reinterpret_cast<uintptr_t>(a.data_ptr());
  const auto b_start = reinterpret_cast<uintptr_t>(b.data_ptr());
  const auto a_bytes = static_cast<uintptr_t>(a_elems) *
                       static_cast<uintptr_t>(a.element_size());
  const auto b_bytes = static_cast<uintptr_t>(b_elems) *
                       static_cast<uintptr_t>(b.element_size());
  const uintptr_t a_end = a_start + a_bytes;
  const uintptr_t b_end = b_start + b_bytes;
  return a_start < b_end && b_start < a_end;
}

int64_t get_musa_max_grid_x(c10::DeviceIndex dev_idx) {
  int max_grid_x = 0;
  TORCH_CHECK(
      musaDeviceGetAttribute(&max_grid_x, musaDevAttrMaxGridDimX, dev_idx) ==
              musaSuccess &&
          max_grid_x > 0,
      "failed to query musaDevAttrMaxGridDimX");
  return static_cast<int64_t>(max_grid_x);
}
}  // namespace

namespace {

__device__ __forceinline__ int64_t read_int_elem(const void* ptr,
                                                 bool is_i64,
                                                 int64_t index) {
  if (is_i64) {
    return static_cast<const int64_t*>(ptr)[index];
  }
  return static_cast<int64_t>(static_cast<const int32_t*>(ptr)[index]);
}

__device__ __forceinline__ void write_int_elem(void* ptr,
                                               bool is_i64,
                                               int64_t index,
                                               int64_t value) {
  if (is_i64) {
    static_cast<int64_t*>(ptr)[index] = value;
  } else {
    static_cast<int32_t*>(ptr)[index] = static_cast<int32_t>(value);
  }
}

__global__ void __launch_bounds__(kThreads)
    musa_update_decode_graph_metadata_kernel(
        const void* __restrict__ src_ids,
        void* __restrict__ dst_ids,
        bool src_ids_i64,
        bool dst_ids_i64,
        int32_t active_tokens,
        int32_t cap_tokens,
        const void* __restrict__ src_pos,
        void* __restrict__ dst_pos,
        bool src_pos_i64,
        bool dst_pos_i64,
        int32_t pos_rows,
        const int32_t* __restrict__ src_bt,
        int32_t* __restrict__ dst_bt,
        int32_t active_reqs,
        int32_t cap_reqs,
        int32_t src_bt_cols,
        int32_t dst_bt_cols,
        bool clear_bt_tail,
        const int32_t* __restrict__ src_slots,
        int32_t* __restrict__ dst_slots,
        const int32_t* __restrict__ src_kv,
        int32_t* __restrict__ dst_kv,
        int32_t query_width,
        const void* __restrict__ src_sel,
        int64_t* __restrict__ dst_sel,
        bool src_sel_i64,
        int32_t active_sel,
        int32_t cap_sel,
        const int32_t* __restrict__ src_gdn_read,
        const int32_t* __restrict__ src_gdn_write,
        const int32_t* __restrict__ src_gdn_accepted,
        int32_t gdn_reqs,
        int32_t gdn_cap,
        int32_t gdn_width,
        int32_t* __restrict__ dst_gdn_read,
        int32_t* __restrict__ dst_gdn_write,
        bool* __restrict__ dst_gdn_has_init,
        int32_t* __restrict__ dst_gdn_ckpt_read,
        int64_t* __restrict__ dst_gdn_conv_i64,
        int64_t* __restrict__ dst_gdn_conv_acc_i64,
        int32_t* __restrict__ dst_gdn_conv_i32,
        int32_t* __restrict__ dst_gdn_ckpt_write) {
  const int32_t tid = threadIdx.x;
  if (blockIdx.x == 0) {
    for (int32_t i = tid; i < cap_tokens; i += kThreads) {
      const int64_t tok =
          i < active_tokens ? read_int_elem(src_ids, src_ids_i64, i) : 0;
      write_int_elem(dst_ids, dst_ids_i64, i, tok);
      dst_slots[i] = i < active_tokens ? src_slots[i] : -1;
    }
    const int32_t total_pos = pos_rows * cap_tokens;
    for (int32_t idx = tid; idx < total_pos; idx += kThreads) {
      const int32_t r = idx / cap_tokens;
      const int32_t c = idx - r * cap_tokens;
      const int64_t v =
          c < active_tokens
              ? read_int_elem(src_pos,
                              src_pos_i64,
                              static_cast<int64_t>(r) * active_tokens + c)
              : 0;
      write_int_elem(dst_pos, dst_pos_i64, idx, v);
    }
    for (int32_t i = tid; i < cap_reqs; i += kThreads) {
      dst_kv[i] = i < active_reqs ? src_kv[i] : query_width;
    }
    if (dst_sel != nullptr) {
      for (int32_t i = tid; i < cap_sel; i += kThreads) {
        dst_sel[i] =
            i < active_sel ? read_int_elem(src_sel, src_sel_i64, i) : -1;
      }
    }
    if (gdn_width > 0 && dst_gdn_write != nullptr) {
      for (int32_t req = tid; req < gdn_cap; req += kThreads) {
        const bool valid = req < gdn_reqs;
        const int32_t read = valid ? src_gdn_read[req] : 0;
        const int32_t write = valid ? src_gdn_write[req] : 0;
        const int32_t raw_acc = valid ? src_gdn_accepted[req] : 1;
        const int32_t acc =
            raw_acc < 1 ? 1 : (raw_acc > gdn_width ? gdn_width : raw_acc);
        const int64_t ckpt_64 =
            read > 0 ? static_cast<int64_t>(read) * gdn_width + (acc - 1) : 0;
        const int32_t ckpt = static_cast<int32_t>(ckpt_64);
        const int32_t conv_slot = write > 0 ? write : -1;
        if (dst_gdn_read != nullptr) {
          dst_gdn_read[req] = read;
        }
        dst_gdn_write[req] = write;
        dst_gdn_has_init[req] = read > 0;
        dst_gdn_ckpt_read[req] = write > 0 ? ckpt : -1;
        dst_gdn_conv_i64[req] = conv_slot;
        dst_gdn_conv_acc_i64[req] = acc;
        if (dst_gdn_conv_i32 != nullptr) {
          dst_gdn_conv_i32[req] = conv_slot;
        }
        if (dst_gdn_ckpt_write != nullptr) {
          const int64_t base = static_cast<int64_t>(req) * gdn_width;
          for (int32_t j = 0; j < gdn_width; ++j) {
            dst_gdn_ckpt_write[base + j] =
                write > 0 ? static_cast<int32_t>(
                                static_cast<int64_t>(write) * gdn_width + j)
                          : -1;
          }
        }
      }
    }
    return;
  }
  // Parallelize block_table row copies across CTAs (one CTA per row).
  const int32_t bt_rows = clear_bt_tail ? cap_reqs : active_reqs;
  const int32_t r = static_cast<int32_t>(blockIdx.x) - 1;
  if (r >= bt_rows) {
    return;
  }
  int32_t* dst_row = dst_bt + static_cast<int64_t>(r) * dst_bt_cols;
  if (r < active_reqs) {
    const int32_t* src_row = src_bt + static_cast<int64_t>(r) * src_bt_cols;
    const uintptr_t src_addr = reinterpret_cast<uintptr_t>(src_row);
    const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_row);
    if (((src_addr | dst_addr) & 15u) == 0u) {
      const int32_t vec_cols = src_bt_cols >> 2;
      const int4* src_vec = reinterpret_cast<const int4*>(src_row);
      int4* dst_vec = reinterpret_cast<int4*>(dst_row);
      for (int32_t c = tid; c < vec_cols; c += kThreads) {
        dst_vec[c] = src_vec[c];
      }
      const int32_t tail_start = vec_cols << 2;
      for (int32_t c = tail_start + tid; c < src_bt_cols; c += kThreads) {
        dst_row[c] = src_row[c];
      }
    } else {
      for (int32_t c = tid; c < src_bt_cols; c += kThreads) {
        dst_row[c] = src_row[c];
      }
    }
  } else {
    for (int32_t c = tid; c < dst_bt_cols; c += kThreads) {
      dst_row[c] = 0;
    }
  }
}

}  // namespace

void musa_update_decode_graph_metadata(
    const torch::Tensor& src_input_ids,
    const torch::Tensor& src_positions,
    const torch::Tensor& src_block_table,
    const torch::Tensor& src_slot_mapping,
    const torch::Tensor& src_kv_seq_lens,
    torch::Tensor& dst_input_ids,
    torch::Tensor& dst_positions,
    torch::Tensor& dst_block_table,
    torch::Tensor& dst_slot_mapping,
    torch::Tensor& dst_kv_seq_lens,
    int64_t query_width,
    bool clear_block_table_tail,
    const std::optional<torch::Tensor>& src_selected_rows,
    const std::optional<torch::Tensor>& dst_selected_rows,
    const std::optional<torch::Tensor>& src_gdn_read,
    const std::optional<torch::Tensor>& src_gdn_write,
    const std::optional<torch::Tensor>& src_gdn_accepted,
    int64_t gdn_width,
    const std::optional<torch::Tensor>& dst_gdn_read,
    const std::optional<torch::Tensor>& dst_gdn_write,
    const std::optional<torch::Tensor>& dst_gdn_has_init,
    const std::optional<torch::Tensor>& dst_gdn_ckpt_read,
    const std::optional<torch::Tensor>& dst_gdn_conv_i64,
    const std::optional<torch::Tensor>& dst_gdn_conv_acc_i64,
    const std::optional<torch::Tensor>& dst_gdn_conv_i32,
    const std::optional<torch::Tensor>& dst_gdn_ckpt_write) {
  TORCH_CHECK(dst_kv_seq_lens.is_privateuseone(),
              "musa_update_decode_graph_metadata: dst_kv_seq_lens must be a "
              "MUSA tensor");
  const auto dev = dst_kv_seq_lens.device();
  auto check_dev_contig = [&](const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_privateuseone(),
                "musa_update_decode_graph_metadata: ",
                name,
                " must be a MUSA tensor");
    TORCH_CHECK(t.device() == dev,
                "musa_update_decode_graph_metadata: ",
                name,
                " device mismatch");
    TORCH_CHECK(t.is_contiguous(),
                "musa_update_decode_graph_metadata: ",
                name,
                " must be contiguous");
  };
  auto is_int32_or_int64 = [](const torch::Tensor& t) {
    return t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64;
  };
  auto is_defined_opt = [](const std::optional<torch::Tensor>& opt) {
    return opt.has_value() && opt->defined();
  };

  check_dev_contig(src_input_ids, "src_input_ids");
  check_dev_contig(dst_input_ids, "dst_input_ids");
  check_dev_contig(src_positions, "src_positions");
  check_dev_contig(dst_positions, "dst_positions");
  check_dev_contig(src_block_table, "src_block_table");
  check_dev_contig(dst_block_table, "dst_block_table");
  check_dev_contig(src_slot_mapping, "src_slot_mapping");
  check_dev_contig(dst_slot_mapping, "dst_slot_mapping");
  check_dev_contig(src_kv_seq_lens, "src_kv_seq_lens");
  check_dev_contig(dst_kv_seq_lens, "dst_kv_seq_lens");

  TORCH_CHECK(src_input_ids.dim() == 1 && dst_input_ids.dim() == 1,
              "musa_update_decode_graph_metadata: input_ids must be 1D");
  TORCH_CHECK(
      is_int32_or_int64(src_input_ids) && is_int32_or_int64(dst_input_ids),
      "musa_update_decode_graph_metadata: input_ids must be int32/64");
  TORCH_CHECK(!(src_input_ids.scalar_type() == torch::kInt64 &&
                dst_input_ids.scalar_type() == torch::kInt32),
              "musa_update_decode_graph_metadata: refusing int64->int32 "
              "narrowing for input_ids");
  TORCH_CHECK(src_positions.dim() == dst_positions.dim() &&
                  (src_positions.dim() == 1 || src_positions.dim() == 2),
              "musa_update_decode_graph_metadata: positions must be 1D or 2D "
              "with matching rank");
  TORCH_CHECK(
      is_int32_or_int64(src_positions) && is_int32_or_int64(dst_positions),
      "musa_update_decode_graph_metadata: positions must be int32/64");
  TORCH_CHECK(!(src_positions.scalar_type() == torch::kInt64 &&
                dst_positions.scalar_type() == torch::kInt32),
              "musa_update_decode_graph_metadata: refusing int64->int32 "
              "narrowing for positions");
  TORCH_CHECK(
      src_block_table.dim() == 2 && dst_block_table.dim() == 2 &&
          src_block_table.scalar_type() == torch::kInt32 &&
          dst_block_table.scalar_type() == torch::kInt32,
      "musa_update_decode_graph_metadata: block_table must be 2D int32");
  TORCH_CHECK(
      src_slot_mapping.dim() == 1 && dst_slot_mapping.dim() == 1 &&
          src_slot_mapping.scalar_type() == torch::kInt32 &&
          dst_slot_mapping.scalar_type() == torch::kInt32,
      "musa_update_decode_graph_metadata: slot_mapping must be 1D int32");
  TORCH_CHECK(
      src_kv_seq_lens.dim() == 1 && dst_kv_seq_lens.dim() == 1 &&
          src_kv_seq_lens.scalar_type() == torch::kInt32 &&
          dst_kv_seq_lens.scalar_type() == torch::kInt32,
      "musa_update_decode_graph_metadata: kv_seq_lens must be 1D int32");

  const int64_t pos_rows_64 =
      src_positions.dim() == 2 ? src_positions.size(0) : 1;
  if (src_positions.dim() == 2) {
    TORCH_CHECK(src_positions.size(0) == dst_positions.size(0),
                "musa_update_decode_graph_metadata: 2D positions row mismatch");
  }
  const int64_t active_tokens_64 = src_input_ids.size(0);
  const int64_t cap_tokens_64 = dst_input_ids.size(0);
  TORCH_CHECK(active_tokens_64 >= 0 && active_tokens_64 <= cap_tokens_64 &&
                  cap_tokens_64 <= std::numeric_limits<int32_t>::max(),
              "musa_update_decode_graph_metadata: invalid token capacities");
  TORCH_CHECK(
      pos_rows_64 > 0 && pos_rows_64 <= std::numeric_limits<int32_t>::max() &&
          (cap_tokens_64 == 0 ||
           pos_rows_64 <= std::numeric_limits<int32_t>::max() / cap_tokens_64),
      "musa_update_decode_graph_metadata: pos_rows * cap_tokens "
      "overflow");
  TORCH_CHECK(
      query_width >= 0 && query_width <= std::numeric_limits<int32_t>::max(),
      "musa_update_decode_graph_metadata: query_width out of range");
  const int32_t pos_rows = static_cast<int32_t>(pos_rows_64);
  const int32_t active_tokens = static_cast<int32_t>(active_tokens_64);
  const int32_t cap_tokens = static_cast<int32_t>(cap_tokens_64);
  TORCH_CHECK(src_positions.size(-1) == active_tokens &&
                  dst_positions.size(-1) == cap_tokens,
              "musa_update_decode_graph_metadata: positions width mismatch");
  TORCH_CHECK(src_slot_mapping.size(0) == active_tokens &&
                  dst_slot_mapping.size(0) == cap_tokens,
              "musa_update_decode_graph_metadata: slot_mapping size mismatch");

  const int64_t active_reqs_64 = src_block_table.size(0);
  const int64_t cap_reqs_64 = dst_kv_seq_lens.size(0);
  TORCH_CHECK(active_reqs_64 >= 0 && active_reqs_64 <= cap_reqs_64 &&
                  cap_reqs_64 <= std::numeric_limits<int32_t>::max(),
              "musa_update_decode_graph_metadata: active_reqs > cap_reqs");
  const int32_t active_reqs = static_cast<int32_t>(active_reqs_64);
  const int32_t cap_reqs = static_cast<int32_t>(cap_reqs_64);
  const int32_t bt_rows = clear_block_table_tail ? cap_reqs : active_reqs;
  TORCH_CHECK(dst_block_table.size(0) >= bt_rows,
              "musa_update_decode_graph_metadata: dst_block_table rows (",
              dst_block_table.size(0),
              ") < required bt_rows (",
              bt_rows,
              ")");
  const int64_t src_bt_cols_64 = src_block_table.size(1);
  const int64_t dst_bt_cols_64 = dst_block_table.size(1);
  TORCH_CHECK(src_bt_cols_64 >= 0 && src_bt_cols_64 <= dst_bt_cols_64 &&
                  dst_bt_cols_64 <= std::numeric_limits<int32_t>::max(),
              "musa_update_decode_graph_metadata: src_bt_cols > dst_bt_cols");
  const int32_t src_bt_cols = static_cast<int32_t>(src_bt_cols_64);
  const int32_t dst_bt_cols = static_cast<int32_t>(dst_bt_cols_64);
  TORCH_CHECK(src_kv_seq_lens.size(0) == active_reqs,
              "musa_update_decode_graph_metadata: src_kv_seq_lens size "
              "mismatch");
  TORCH_CHECK(
      query_width >= 0 && query_width <= std::numeric_limits<int32_t>::max(),
      "musa_update_decode_graph_metadata: invalid query_width");

  const void* src_sel_ptr = nullptr;
  int64_t* dst_sel_ptr = nullptr;
  bool src_sel_i64 = false;
  int32_t active_sel = 0;
  int32_t cap_sel = 0;
  const bool has_src_sel = is_defined_opt(src_selected_rows);
  const bool has_dst_sel = is_defined_opt(dst_selected_rows);
  TORCH_CHECK(has_src_sel == has_dst_sel,
              "musa_update_decode_graph_metadata: src/dst selected_rows must "
              "both be provided or omitted");
  if (has_src_sel) {
    check_dev_contig(*src_selected_rows, "src_selected_rows");
    check_dev_contig(*dst_selected_rows, "dst_selected_rows");
    TORCH_CHECK(
        src_selected_rows->dim() == 1 && is_int32_or_int64(*src_selected_rows),
        "musa_update_decode_graph_metadata: src_selected_rows must be "
        "1D int32/64");
    TORCH_CHECK(dst_selected_rows->dim() == 1 &&
                    dst_selected_rows->scalar_type() == torch::kInt64,
                "musa_update_decode_graph_metadata: dst_selected_rows must be "
                "1D int64");
    const int64_t active_sel_64 = src_selected_rows->size(0);
    const int64_t cap_sel_64 = dst_selected_rows->size(0);
    TORCH_CHECK(active_sel_64 >= 0 && active_sel_64 <= cap_sel_64 &&
                    cap_sel_64 <= std::numeric_limits<int32_t>::max(),
                "musa_update_decode_graph_metadata: selected_rows overflow");
    active_sel = static_cast<int32_t>(active_sel_64);
    cap_sel = static_cast<int32_t>(cap_sel_64);
    src_sel_i64 = src_selected_rows->scalar_type() == torch::kInt64;
    src_sel_ptr = src_selected_rows->data_ptr();
    dst_sel_ptr = dst_selected_rows->data_ptr<int64_t>();
  }

  const int32_t* gdn_r_src = nullptr;
  const int32_t* gdn_w_src = nullptr;
  const int32_t* gdn_a_src = nullptr;
  int32_t gdn_reqs = 0;
  int32_t gdn_cap = 0;
  int32_t* gdn_r_dst = nullptr;
  int32_t* gdn_w_dst = nullptr;
  bool* gdn_init_dst = nullptr;
  int32_t* gdn_ckpt_r_dst = nullptr;
  int64_t* gdn_conv_i64_dst = nullptr;
  int64_t* gdn_conv_acc_dst = nullptr;
  int32_t* gdn_conv_i32_dst = nullptr;
  int32_t* gdn_ckpt_w_dst = nullptr;
  const bool any_gdn =
      gdn_width > 0 || is_defined_opt(src_gdn_read) ||
      is_defined_opt(src_gdn_write) || is_defined_opt(src_gdn_accepted) ||
      is_defined_opt(dst_gdn_read) || is_defined_opt(dst_gdn_write) ||
      is_defined_opt(dst_gdn_has_init) || is_defined_opt(dst_gdn_ckpt_read) ||
      is_defined_opt(dst_gdn_conv_i64) ||
      is_defined_opt(dst_gdn_conv_acc_i64) ||
      is_defined_opt(dst_gdn_conv_i32) || is_defined_opt(dst_gdn_ckpt_write);
  if (any_gdn) {
    TORCH_CHECK(
        gdn_width > 0 && gdn_width <= std::numeric_limits<int32_t>::max(),
        "musa_update_decode_graph_metadata: gdn_width must be positive");
    TORCH_CHECK(is_defined_opt(src_gdn_read) && is_defined_opt(src_gdn_write) &&
                    is_defined_opt(src_gdn_accepted) &&
                    is_defined_opt(dst_gdn_write) &&
                    is_defined_opt(dst_gdn_has_init) &&
                    is_defined_opt(dst_gdn_ckpt_read) &&
                    is_defined_opt(dst_gdn_conv_i64) &&
                    is_defined_opt(dst_gdn_conv_acc_i64),
                "musa_update_decode_graph_metadata: incomplete GDN tensor set");
    auto check_gdn_1d =
        [&](const torch::Tensor& t, torch::ScalarType dt, const char* name) {
          check_dev_contig(t, name);
          TORCH_CHECK(t.dim() == 1 && t.scalar_type() == dt,
                      "musa_update_decode_graph_metadata: ",
                      name,
                      " must be 1D with expected dtype");
        };
    check_gdn_1d(*src_gdn_read, torch::kInt32, "src_gdn_read");
    check_gdn_1d(*src_gdn_write, torch::kInt32, "src_gdn_write");
    check_gdn_1d(*src_gdn_accepted, torch::kInt32, "src_gdn_accepted");
    check_gdn_1d(*dst_gdn_write, torch::kInt32, "dst_gdn_write");
    check_gdn_1d(*dst_gdn_has_init, torch::kBool, "dst_gdn_has_init");
    check_gdn_1d(*dst_gdn_ckpt_read, torch::kInt32, "dst_gdn_ckpt_read");
    check_gdn_1d(*dst_gdn_conv_i64, torch::kInt64, "dst_gdn_conv_i64");
    check_gdn_1d(*dst_gdn_conv_acc_i64, torch::kInt64, "dst_gdn_conv_acc_i64");
    const int64_t gdn_reqs_64 = src_gdn_read->size(0);
    const int64_t gdn_cap_64 = dst_gdn_write->size(0);
    TORCH_CHECK(gdn_reqs_64 >= 0 && gdn_reqs_64 <= gdn_cap_64 &&
                    gdn_cap_64 <= std::numeric_limits<int32_t>::max(),
                "musa_update_decode_graph_metadata: gdn_reqs > gdn_cap");
    TORCH_CHECK(src_gdn_write->size(0) == gdn_reqs_64 &&
                    src_gdn_accepted->size(0) == gdn_reqs_64,
                "musa_update_decode_graph_metadata: GDN source size mismatch");
    TORCH_CHECK(dst_gdn_has_init->size(0) >= gdn_cap_64 &&
                    dst_gdn_ckpt_read->size(0) >= gdn_cap_64 &&
                    dst_gdn_conv_i64->size(0) >= gdn_cap_64 &&
                    dst_gdn_conv_acc_i64->size(0) >= gdn_cap_64,
                "musa_update_decode_graph_metadata: GDN destination capacity "
                "smaller than gdn_cap");
    gdn_reqs = static_cast<int32_t>(gdn_reqs_64);
    gdn_cap = static_cast<int32_t>(gdn_cap_64);
    gdn_r_src = src_gdn_read->data_ptr<int32_t>();
    gdn_w_src = src_gdn_write->data_ptr<int32_t>();
    gdn_a_src = src_gdn_accepted->data_ptr<int32_t>();
    gdn_w_dst = dst_gdn_write->data_ptr<int32_t>();
    gdn_init_dst = dst_gdn_has_init->data_ptr<bool>();
    gdn_ckpt_r_dst = dst_gdn_ckpt_read->data_ptr<int32_t>();
    gdn_conv_i64_dst = dst_gdn_conv_i64->data_ptr<int64_t>();
    gdn_conv_acc_dst = dst_gdn_conv_acc_i64->data_ptr<int64_t>();
    TORCH_CHECK(
        gdn_cap_64 == 0 ||
            gdn_width <= std::numeric_limits<int64_t>::max() / gdn_cap_64,
        "musa_update_decode_graph_metadata: gdn_cap * gdn_width "
        "overflow");
    if (is_defined_opt(dst_gdn_read)) {
      check_gdn_1d(*dst_gdn_read, torch::kInt32, "dst_gdn_read");
      TORCH_CHECK(dst_gdn_read->size(0) >= gdn_cap_64,
                  "musa_update_decode_graph_metadata: dst_gdn_read too small");
      if (dst_gdn_read->data_ptr() == dst_gdn_write->data_ptr()) {
        TORCH_CHECK(src_gdn_read->data_ptr() == src_gdn_write->data_ptr(),
                    "musa_update_decode_graph_metadata: shared dst_gdn_read/"
                    "write requires matching src_gdn_read/write");
        gdn_r_dst = nullptr;
      } else {
        TORCH_CHECK(!tensors_overlap(*dst_gdn_read, *dst_gdn_write),
                    "musa_update_decode_graph_metadata: dst_gdn_read overlaps "
                    "dst_gdn_write");
        gdn_r_dst = dst_gdn_read->data_ptr<int32_t>();
      }
    }
    if (is_defined_opt(dst_gdn_conv_i32)) {
      check_gdn_1d(*dst_gdn_conv_i32, torch::kInt32, "dst_gdn_conv_i32");
      TORCH_CHECK(dst_gdn_conv_i32->size(0) >= gdn_cap_64,
                  "musa_update_decode_graph_metadata: dst_gdn_conv_i32 too "
                  "small");
      gdn_conv_i32_dst = dst_gdn_conv_i32->data_ptr<int32_t>();
    }
    if (is_defined_opt(dst_gdn_ckpt_write)) {
      check_dev_contig(*dst_gdn_ckpt_write, "dst_gdn_ckpt_write");
      TORCH_CHECK(dst_gdn_ckpt_write->scalar_type() == torch::kInt32,
                  "musa_update_decode_graph_metadata: dst_gdn_ckpt_write must "
                  "be int32");
      const bool valid_2d = dst_gdn_ckpt_write->dim() == 2 &&
                            dst_gdn_ckpt_write->size(0) >= gdn_cap_64 &&
                            dst_gdn_ckpt_write->size(1) == gdn_width;
      const bool valid_1d =
          dst_gdn_ckpt_write->dim() == 1 &&
          dst_gdn_ckpt_write->numel() >= gdn_cap_64 * gdn_width;
      TORCH_CHECK(valid_2d || valid_1d,
                  "musa_update_decode_graph_metadata: dst_gdn_ckpt_write "
                  "capacity smaller than gdn_cap * gdn_width");
      gdn_ckpt_w_dst = dst_gdn_ckpt_write->data_ptr<int32_t>();
    }
  }

  // Enforce __restrict__ non-aliasing across all source/destination buffers.
  std::vector<std::pair<const char*, const torch::Tensor*>> srcs = {
      {"src_input_ids", &src_input_ids},
      {"src_positions", &src_positions},
      {"src_block_table", &src_block_table},
      {"src_slot_mapping", &src_slot_mapping},
      {"src_kv_seq_lens", &src_kv_seq_lens},
  };
  std::vector<std::pair<const char*, const torch::Tensor*>> dsts = {
      {"dst_input_ids", &dst_input_ids},
      {"dst_positions", &dst_positions},
      {"dst_block_table", &dst_block_table},
      {"dst_slot_mapping", &dst_slot_mapping},
      {"dst_kv_seq_lens", &dst_kv_seq_lens},
  };
  if (has_src_sel) {
    srcs.emplace_back("src_selected_rows", &(*src_selected_rows));
    dsts.emplace_back("dst_selected_rows", &(*dst_selected_rows));
  }
  if (any_gdn) {
    srcs.emplace_back("src_gdn_read", &(*src_gdn_read));
    srcs.emplace_back("src_gdn_write", &(*src_gdn_write));
    srcs.emplace_back("src_gdn_accepted", &(*src_gdn_accepted));
    if (gdn_r_dst != nullptr) {
      dsts.emplace_back("dst_gdn_read", &(*dst_gdn_read));
    }
    dsts.emplace_back("dst_gdn_write", &(*dst_gdn_write));
    dsts.emplace_back("dst_gdn_has_init", &(*dst_gdn_has_init));
    dsts.emplace_back("dst_gdn_ckpt_read", &(*dst_gdn_ckpt_read));
    dsts.emplace_back("dst_gdn_conv_i64", &(*dst_gdn_conv_i64));
    dsts.emplace_back("dst_gdn_conv_acc_i64", &(*dst_gdn_conv_acc_i64));
    if (gdn_conv_i32_dst != nullptr) {
      dsts.emplace_back("dst_gdn_conv_i32", &(*dst_gdn_conv_i32));
    }
    if (gdn_ckpt_w_dst != nullptr) {
      dsts.emplace_back("dst_gdn_ckpt_write", &(*dst_gdn_ckpt_write));
    }
  }
  for (size_t i = 0; i < dsts.size(); ++i) {
    for (size_t j = i + 1; j < dsts.size(); ++j) {
      TORCH_CHECK(!tensors_overlap(*dsts[i].second, *dsts[j].second),
                  "musa_update_decode_graph_metadata: overlapping destination "
                  "buffers ",
                  dsts[i].first,
                  " and ",
                  dsts[j].first);
    }
    for (size_t s = 0; s < srcs.size(); ++s) {
      TORCH_CHECK(!tensors_overlap(*srcs[s].second, *dsts[i].second),
                  "musa_update_decode_graph_metadata: overlapping src/dst "
                  "buffers ",
                  srcs[s].first,
                  " and ",
                  dsts[i].first);
    }
  }

  TORCH_CHECK(bt_rows >= 0 && bt_rows < std::numeric_limits<int32_t>::max(),
              "musa_update_decode_graph_metadata: bt_rows overflow");
  const int64_t grid_blocks_64 = 1LL + static_cast<int64_t>(bt_rows);
  const c10::musa::OptionalMUSAGuard device_guard(device_of(dst_kv_seq_lens));
  TORCH_CHECK(grid_blocks_64 <= get_musa_max_grid_x(dev.index()),
              "musa_update_decode_graph_metadata: grid exceeds maxGridDimX");
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  const int32_t grid_blocks = static_cast<int32_t>(grid_blocks_64);
  musa_update_decode_graph_metadata_kernel<<<grid_blocks,
                                             kThreads,
                                             0,
                                             stream>>>(
      src_input_ids.data_ptr(),
      dst_input_ids.data_ptr(),
      src_input_ids.scalar_type() == torch::kInt64,
      dst_input_ids.scalar_type() == torch::kInt64,
      active_tokens,
      cap_tokens,
      src_positions.data_ptr(),
      dst_positions.data_ptr(),
      src_positions.scalar_type() == torch::kInt64,
      dst_positions.scalar_type() == torch::kInt64,
      pos_rows,
      src_block_table.data_ptr<int32_t>(),
      dst_block_table.data_ptr<int32_t>(),
      active_reqs,
      cap_reqs,
      src_bt_cols,
      dst_bt_cols,
      clear_block_table_tail,
      src_slot_mapping.data_ptr<int32_t>(),
      dst_slot_mapping.data_ptr<int32_t>(),
      src_kv_seq_lens.data_ptr<int32_t>(),
      dst_kv_seq_lens.data_ptr<int32_t>(),
      static_cast<int32_t>(query_width),
      src_sel_ptr,
      dst_sel_ptr,
      src_sel_i64,
      active_sel,
      cap_sel,
      gdn_r_src,
      gdn_w_src,
      gdn_a_src,
      gdn_reqs,
      gdn_cap,
      static_cast<int32_t>(gdn_width),
      gdn_r_dst,
      gdn_w_dst,
      gdn_init_dst,
      gdn_ckpt_r_dst,
      gdn_conv_i64_dst,
      gdn_conv_acc_dst,
      gdn_conv_i32_dst,
      gdn_ckpt_w_dst);
  TORCH_CHECK(musaGetLastError() == musaSuccess,
              "musa_update_decode_graph_metadata launch failed");
}

namespace {

template <int kThreads>
__device__ __forceinline__ void copy_row_bytes(const uint8_t* src,
                                               uint8_t* dst,
                                               int64_t row_bytes,
                                               int32_t tid) {
  const uintptr_t align = reinterpret_cast<uintptr_t>(src) |
                          reinterpret_cast<uintptr_t>(dst) |
                          static_cast<uintptr_t>(row_bytes);
  if ((align & 15u) == 0u) {
    const int64_t vecs = row_bytes >> 4;
    const int4* src4 = reinterpret_cast<const int4*>(src);
    int4* dst4 = reinterpret_cast<int4*>(dst);
    for (int64_t i = tid; i < vecs; i += kThreads) {
      dst4[i] = src4[i];
    }
    return;
  }
  if ((align & 3u) == 0u) {
    const int64_t words = row_bytes >> 2;
    const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
    for (int64_t i = tid; i < words; i += kThreads) {
      dst32[i] = src32[i];
    }
    return;
  }
  for (int64_t i = tid; i < row_bytes; i += kThreads) {
    dst[i] = src[i];
  }
}

template <int kThreads>
__global__ void musa_gather_rows_by_ptr_kernel(
    const int64_t* __restrict__ row_ptrs,
    uint8_t* __restrict__ out_bytes,
    int64_t row_bytes) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uintptr_t src_addr = static_cast<uintptr_t>(row_ptrs[r]);
  if (src_addr == 0u) {
    musa_report_device_error();
    return;
  }
  copy_row_bytes<kThreads>(reinterpret_cast<const uint8_t*>(src_addr),
                           out_bytes + r * row_bytes,
                           row_bytes,
                           tid);
}

template <int kThreads>
__global__ void musa_copy_row_pairs_by_ptr_kernel(
    const int64_t* __restrict__ src_ptrs,
    const int64_t* __restrict__ dst_ptrs,
    int64_t row_bytes) {
  const int64_t r = static_cast<int64_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const uintptr_t src_addr = static_cast<uintptr_t>(src_ptrs[r]);
  const uintptr_t dst_addr = static_cast<uintptr_t>(dst_ptrs[r]);
  if (src_addr == 0u || dst_addr == 0u) {
    musa_report_device_error();
    return;
  }
  copy_row_bytes<kThreads>(reinterpret_cast<const uint8_t*>(src_addr),
                           reinterpret_cast<uint8_t*>(dst_addr),
                           row_bytes,
                           tid);
}

}  // namespace

void musa_gather_rows_by_ptr(const torch::Tensor& row_ptrs,
                             torch::Tensor& out,
                             int64_t row_bytes) {
  TORCH_CHECK(row_ptrs.is_privateuseone() && row_ptrs.is_contiguous() &&
                  row_ptrs.dim() == 1 &&
                  row_ptrs.scalar_type() == torch::kInt64,
              "musa_gather_rows_by_ptr: row_ptrs must be contiguous 1D MUSA "
              "int64");
  TORCH_CHECK(out.is_privateuseone() && out.is_contiguous() && out.dim() == 2,
              "musa_gather_rows_by_ptr: out must be contiguous 2D MUSA");
  TORCH_CHECK(row_ptrs.device() == out.device(),
              "musa_gather_rows_by_ptr: device mismatch");
  const int64_t num_rows = row_ptrs.size(0);
  TORCH_CHECK(out.size(0) == num_rows,
              "musa_gather_rows_by_ptr: row count mismatch");
  TORCH_CHECK(row_bytes > 0, "musa_gather_rows_by_ptr: row_bytes must be > 0");
  const int64_t elem_size = static_cast<int64_t>(out.element_size());
  TORCH_CHECK(elem_size > 0 && row_bytes % elem_size == 0 &&
                  out.size(1) == row_bytes / elem_size,
              "musa_gather_rows_by_ptr: row_bytes does not match out width");
  if (num_rows == 0) {
    return;
  }
  TORCH_CHECK(num_rows > 0 && num_rows <= std::numeric_limits<int32_t>::max(),
              "musa_gather_rows_by_ptr: num_rows out of range");
  const c10::musa::OptionalMUSAGuard device_guard(device_of(out));
  TORCH_CHECK(num_rows <= get_musa_max_grid_x(out.device().index()),
              "musa_gather_rows_by_ptr: num_rows exceeds maxGridDimX");
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  musa_gather_rows_by_ptr_kernel<256>
      <<<static_cast<uint32_t>(num_rows), 256, 0, stream>>>(
          row_ptrs.data_ptr<int64_t>(),
          static_cast<uint8_t*>(out.data_ptr()),
          row_bytes);
  TORCH_CHECK(musaGetLastError() == musaSuccess,
              "musa_gather_rows_by_ptr launch failed");
}

torch::Tensor try_concat_row_slices(const std::vector<torch::Tensor>& slices) {
  if (slices.empty()) {
    return {};
  }
  const auto& first = slices.front();
  if (!first.defined() || first.device().type() != torch::kPrivateUse1 ||
      first.dim() != 2 || first.size(1) <= 0) {
    return {};
  }
  const int64_t hidden = first.size(1);
  const int64_t elem_size = static_cast<int64_t>(first.element_size());
  if (elem_size <= 0 ||
      hidden > std::numeric_limits<int64_t>::max() / elem_size) {
    return {};
  }
  const int64_t row_bytes = hidden * elem_size;
  const auto device = first.device();
  const auto dtype = first.scalar_type();
  int64_t total_rows = 0;
  for (const auto& slice : slices) {
    if (!slice.defined() || slice.device() != device ||
        slice.scalar_type() != dtype || slice.dim() != 2 ||
        slice.size(1) != hidden || slice.stride(1) != 1 ||
        (slice.stride(0) != 0 && !slice.is_contiguous())) {
      return {};
    }
    const int64_t rows = slice.size(0);
    if (rows < 0 || total_rows > std::numeric_limits<int64_t>::max() - rows) {
      return {};
    }
    total_rows += rows;
  }
  if (total_rows <= 0 || total_rows > std::numeric_limits<int32_t>::max()) {
    return {};
  }
  const c10::Device guarded_dev(
      c10::DeviceType::PrivateUse1,
      musa_pinned_staging::resolve_musa_device_index(device));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  if (total_rows > get_musa_max_grid_x(guarded_dev.index())) {
    return {};
  }
  std::vector<int64_t> row_ptrs;
  row_ptrs.reserve(static_cast<size_t>(total_rows));
  for (const auto& slice : slices) {
    const int64_t rows = slice.size(0);
    if (rows <= 0) {
      continue;
    }
    const auto* base = static_cast<const char*>(slice.data_ptr());
    const int64_t row_stride_bytes = slice.stride(0) * elem_size;
    if (row_stride_bytes == 0) {
      row_ptrs.insert(row_ptrs.end(), rows, reinterpret_cast<int64_t>(base));
    } else {
      for (int64_t r = 0; r < rows; ++r) {
        row_ptrs.push_back(
            reinterpret_cast<int64_t>(base + r * row_stride_bytes));
      }
    }
  }
  torch::Tensor row_ptrs_dev;
  const auto ptr_opts = torch::dtype(torch::kInt64).device(guarded_dev);
  if (!musa_pinned_staging::try_stage_int64_vector(
          row_ptrs, ptr_opts, row_ptrs_dev)) {
    return {};
  }
  torch::Tensor out =
      torch::empty({total_rows, hidden}, first.options().device(guarded_dev));
  musa_gather_rows_by_ptr(row_ptrs_dev, out, row_bytes);
  const c10::Stream gather_stream =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)
          ->getStream(guarded_dev);
  for (const auto& slice : slices) {
    if (slice.size(0) > 0) {
      slice.record_stream(gather_stream);
    }
  }
  return out;
}

bool try_clone_target_embeddings(const torch::Tensor& accepted_embeddings,
                                 const std::vector<int32_t>& accepted_lens,
                                 bool retain_replay_span,
                                 std::vector<torch::Tensor>& per_slot_out) {
  const int64_t num_ids = static_cast<int64_t>(accepted_lens.size());
  if (num_ids <= 1 || !accepted_embeddings.defined() ||
      accepted_embeddings.dim() != 3 ||
      !accepted_embeddings.is_privateuseone() ||
      accepted_embeddings.size(0) != num_ids ||
      accepted_embeddings.size(1) <= 0 || accepted_embeddings.size(2) <= 0 ||
      accepted_embeddings.stride(2) != 1) {
    return false;
  }
  const int64_t token_width = accepted_embeddings.size(1);
  const int64_t hidden = accepted_embeddings.size(2);
  const int64_t elem_size =
      static_cast<int64_t>(accepted_embeddings.element_size());
  if (elem_size <= 0 ||
      hidden > std::numeric_limits<int64_t>::max() / elem_size) {
    return false;
  }
  const int64_t row_bytes = hidden * elem_size;
  int64_t total_rows = 0;
  for (const int32_t accepted_len : accepted_lens) {
    if (accepted_len <= 0 || accepted_len > token_width) {
      return false;
    }
    const int64_t rows = retain_replay_span ? accepted_len : 1;
    if (total_rows > std::numeric_limits<int64_t>::max() - rows) {
      return false;
    }
    total_rows += rows;
  }
  if (total_rows <= 0 || total_rows > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  const c10::Device guarded_dev(c10::DeviceType::PrivateUse1,
                                musa_pinned_staging::resolve_musa_device_index(
                                    accepted_embeddings.device()));
  c10::OptionalDeviceGuard device_guard(guarded_dev);
  if (total_rows > get_musa_max_grid_x(guarded_dev.index())) {
    return false;
  }
  const auto out_opts = accepted_embeddings.options().device(guarded_dev);
  const auto* src_base =
      static_cast<const char*>(accepted_embeddings.data_ptr());
  const int64_t src_s0 = accepted_embeddings.stride(0) * elem_size;
  const int64_t src_s1 = accepted_embeddings.stride(1) * elem_size;

  std::vector<torch::Tensor> slots;
  slots.reserve(static_cast<size_t>(num_ids));
  std::vector<int64_t> ptrs(static_cast<size_t>(2 * total_rows), 0);
  int64_t cursor = 0;
  for (int64_t i = 0; i < num_ids; ++i) {
    const int32_t accepted_len = accepted_lens[static_cast<size_t>(i)];
    if (retain_replay_span) {
      torch::Tensor dst = torch::empty({accepted_len, hidden}, out_opts);
      const auto* dst_base = static_cast<const char*>(dst.data_ptr());
      for (int32_t j = 0; j < accepted_len; ++j) {
        ptrs[static_cast<size_t>(cursor)] =
            reinterpret_cast<int64_t>(src_base + i * src_s0 + j * src_s1);
        ptrs[static_cast<size_t>(total_rows + cursor)] =
            reinterpret_cast<int64_t>(dst_base + j * row_bytes);
        ++cursor;
      }
      slots.emplace_back(std::move(dst));
    } else {
      const int32_t last_idx = accepted_len - 1;
      torch::Tensor dst = torch::empty({hidden}, out_opts);
      ptrs[static_cast<size_t>(cursor)] =
          reinterpret_cast<int64_t>(src_base + i * src_s0 + last_idx * src_s1);
      ptrs[static_cast<size_t>(total_rows + cursor)] =
          reinterpret_cast<int64_t>(dst.data_ptr());
      ++cursor;
      slots.emplace_back(std::move(dst));
    }
  }
  const auto ptr_opts = torch::dtype(torch::kInt64).device(guarded_dev);
  torch::Tensor ptrs_dev;
  if (!musa_pinned_staging::try_stage_int64_vector(ptrs, ptr_opts, ptrs_dev)) {
    ptrs_dev = make_pinned_cpu_tensor(ptrs).to(ptr_opts, /*non_blocking=*/true);
  }
  const int64_t* ptrs_ptr = ptrs_dev.data_ptr<int64_t>();
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  musa_copy_row_pairs_by_ptr_kernel<256>
      <<<static_cast<uint32_t>(total_rows), 256, 0, stream>>>(
          ptrs_ptr, ptrs_ptr + total_rows, row_bytes);
  TORCH_CHECK(musaGetLastError() == musaSuccess,
              "musa_copy_row_pairs_by_ptr launch failed");
  const c10::Stream gather_stream =
      c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1)
          ->getStream(guarded_dev);
  accepted_embeddings.record_stream(gather_stream);
  for (const auto& dst : slots) {
    dst.record_stream(gather_stream);
  }
  per_slot_out = std::move(slots);
  return true;
}

}  // namespace xllm::kernel::musa
