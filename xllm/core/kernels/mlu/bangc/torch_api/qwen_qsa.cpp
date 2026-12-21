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
#include "kernels/mlu/bangc/include/qwen_qsa.h"

#include <cnrt.h>
#include <glog/logging.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/qwen_qsa/qsa_host.h"
#include "kernels/mlu/bangc/src/qwen_qsa/qsa_proj.h"

namespace xllm::kernel::mlu::bangc {
namespace {

size_t align256(size_t bytes) {
  return (bytes + 255u) & ~static_cast<size_t>(255u);
}

void check_m34_tensor(const torch::Tensor& tensor,
                      const torch::Device& device,
                      torch::ScalarType dtype,
                      const char* name) {
  CHECK(tensor.defined()) << name << " must be defined";
  CHECK(tensor.device() == device) << name << " must be on the target MLU";
  CHECK_EQ(tensor.scalar_type(), dtype) << name << " has unexpected dtype";
  CHECK(tensor.is_contiguous()) << name << " must be contiguous";
}

}  // namespace

bool supports_qwen_qsa_m34(int32_t ordinal) {
  if (ordinal < 0) {
    return false;
  }
  int32_t clusters = 0;
  int32_t cores = 0;
  return cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, ordinal) ==
             cnrtSuccess &&
         cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, ordinal) ==
             cnrtSuccess &&
         clusters >= 8 && cores == 4;
}

torch::Tensor qwen_qsa_m34_forward(const QsaM34Inputs& in) {
  const bool precomputed_s1 =
      in.precomputed_z.defined() && in.precomputed_proj.defined();
  const bool skip_s6 = in.attn_output.defined();
  const torch::Tensor& ref_tensor = precomputed_s1 ? in.precomputed_z : in.x;
  CHECK(ref_tensor.defined() && ref_tensor.dim() == 2);
  CHECK_EQ(ref_tensor.scalar_type(), torch::kBFloat16);
  CHECK(ref_tensor.device().is_privateuseone());
  const torch::Device device = ref_tensor.device();
  const torch::DeviceGuard device_guard(device);
  CHECK(supports_qwen_qsa_m34(device.index()))
      << "qwen_qsa_m34 requires an MLU with >= 8 clusters and 4 cores/cluster";

  const int32_t rows = static_cast<int32_t>(ref_tensor.size(0));
  const int32_t hidden_size =
      in.x.defined() ? static_cast<int32_t>(in.x.size(1)) : in.hidden_size;
  CHECK_GT(hidden_size, 0);
  const int32_t valid = in.valid;
  CHECK_GE(valid, 0);
  CHECK_LE(valid, rows);

  const int32_t num_q_heads = in.num_q_heads;
  CHECK_GT(num_q_heads, 0);
  const int32_t o_cols = num_q_heads * 256;

  torch::Tensor out =
      skip_s6 ? in.attn_output
              : (in.output.defined()
                     ? in.output
                     : torch::empty({rows, hidden_size}, ref_tensor.options()));
  check_m34_tensor(out, device, torch::kBFloat16, "out");
  CHECK_EQ(out.dim(), 2);
  CHECK_EQ(out.size(0), rows);
  CHECK_EQ(out.size(1), skip_s6 ? o_cols : hidden_size);
  if (valid == 0) {
    if (rows > 0) {
      out.zero_();
    }
    return out;
  }

  if (precomputed_s1) {
    check_m34_tensor(
        in.precomputed_z, device, torch::kBFloat16, "precomputed_z");
    CHECK_EQ(in.precomputed_z.dim(), 2);
    CHECK_EQ(in.precomputed_z.size(0), rows);
    check_m34_tensor(
        in.precomputed_proj, device, torch::kBFloat16, "precomputed_proj");
    CHECK_EQ(in.precomputed_proj.dim(), 2);
    CHECK_EQ(in.precomputed_proj.size(0), rows);
    CHECK_EQ(in.precomputed_proj.size(1), 640);
  } else {
    check_m34_tensor(in.x, device, torch::kBFloat16, "x");
    check_m34_tensor(in.wqkv, device, torch::kBFloat16, "wqkv");
    CHECK_EQ(in.wqkv.dim(), 2);
    CHECK_EQ(in.wqkv.size(1), hidden_size);
    check_m34_tensor(in.wi, device, torch::kBFloat16, "wi");
    CHECK_EQ(in.wi.dim(), 2);
    CHECK_EQ(in.wi.size(0), 640);
    CHECK_EQ(in.wi.size(1), hidden_size);
  }
  if (!skip_s6) {
    check_m34_tensor(in.wo, device, torch::kBFloat16, "wo");
    CHECK_EQ(in.wo.dim(), 2);
    CHECK_EQ(in.wo.size(0), hidden_size);
    CHECK_EQ(in.wo.size(1), o_cols);
  }
  check_m34_tensor(in.wq, device, torch::kBFloat16, "wq");
  CHECK_EQ(in.wq.numel(), 256);
  check_m34_tensor(in.wk, device, torch::kBFloat16, "wk");
  CHECK_EQ(in.wk.numel(), 256);
  check_m34_tensor(in.wiq, device, torch::kBFloat16, "wiq");
  CHECK_EQ(in.wiq.numel(), 128);
  check_m34_tensor(in.wik, device, torch::kBFloat16, "wik");
  CHECK_EQ(in.wik.numel(), 128);
  check_m34_tensor(in.position, device, torch::kInt32, "position");
  CHECK_GE(in.position.numel(), valid);
  check_m34_tensor(in.rope_pos, device, torch::kInt32, "rope_pos");
  CHECK_EQ(in.rope_pos.dim(), 2);
  CHECK_GE(in.rope_pos.size(0), valid);
  CHECK_EQ(in.rope_pos.size(1), 3);
  check_m34_tensor(in.frequencies, device, torch::kFloat32, "frequencies");
  CHECK_EQ(in.frequencies.numel(), 32);
  check_m34_tensor(in.request, device, torch::kInt64, "request");
  CHECK_GE(in.request.numel(), valid);
  check_m34_tensor(in.table, device, torch::kInt64, "table");
  check_m34_tensor(in.ctable, device, torch::kInt64, "ctable");
  CHECK_EQ(in.table.dim(), 2);
  CHECK_EQ(in.ctable.dim(), 2);
  CHECK(in.ctable.sizes() == in.table.sizes());
  check_m34_tensor(in.main_slot, device, torch::kInt64, "main_slot");
  CHECK_GE(in.main_slot.numel(), valid);
  check_m34_tensor(in.cache, device, torch::kBFloat16, "cache");
  CHECK_EQ(in.cache.dim(), 4);
  CHECK_GT(in.cache.size(0), 0);
  CHECK_EQ(in.cache.size(3), 256);
  check_m34_tensor(in.value_cache, device, torch::kBFloat16, "value_cache");
  CHECK(in.value_cache.sizes() == in.cache.sizes());
  check_m34_tensor(in.comp, device, torch::kBFloat16, "comp");
  CHECK_EQ(in.comp.dim(), 4);
  CHECK_EQ(in.comp.size(0), in.cache.size(0));
  CHECK_EQ(in.comp.size(1), 1);
  CHECK_EQ(in.comp.size(2), in.cache.size(2));
  CHECK_EQ(in.comp.size(3), 256);
  const int32_t num_kv_heads = static_cast<int32_t>(in.cache.size(1));
  CHECK_GT(num_kv_heads, 0);
  CHECK_EQ(num_q_heads % num_kv_heads, 0);
  const int32_t page_size = static_cast<int32_t>(in.cache.size(2));
  const int64_t cache_slots =
      in.cache.size(0) * static_cast<int64_t>(page_size);
  const int32_t comp_pg = page_size / 4;
  CHECK_EQ(page_size % 4, 0);
  CHECK_GE(page_size, 16);
  CHECK_EQ(in.table.dim(), 2);
  const int32_t max_pages = static_cast<int32_t>(in.table.size(1));
  const int32_t is_reuse = in.is_reuse ? 1 : 0;
  const int32_t single_h0 = in.single_h0 ? 1 : 0;
  CHECK(!in.is_reuse || (in.ids.defined() && in.tail.defined()))
      << "is_reuse requires caller-supplied ids and tail tensors";
  if (in.ids.defined()) {
    check_m34_tensor(in.ids, device, torch::kInt32, "ids");
    CHECK_EQ(in.ids.dim(), 2);
    CHECK_GE(in.ids.size(0), rows);
    CHECK_EQ(in.ids.size(1), 512);
  }
  if (in.tail.defined()) {
    check_m34_tensor(in.tail, device, torch::kInt32, "tail");
    CHECK_EQ(in.tail.dim(), 2);
    CHECK_GE(in.tail.size(0), rows);
    CHECK_EQ(in.tail.size(1), 3);
  }

  CHECK_EQ(qsa_init(), 0) << "qsa_init failed";

  const size_t z_cols = static_cast<size_t>(num_q_heads) * 512u +
                        static_cast<size_t>(num_kv_heads) * 512u;
  if (precomputed_s1) {
    CHECK_EQ(static_cast<size_t>(in.precomputed_z.size(1)), z_cols);
  } else {
    CHECK_EQ(static_cast<size_t>(in.wqkv.size(0)), z_cols);
  }
  const size_t ws_bytes = std::max<size_t>(
      qsa_workspace_bytes(
          valid, hidden_size, num_q_heads, num_kv_heads, is_reuse),
      static_cast<size_t>(256u * 1024u));
  const size_t z_bytes =
      precomputed_s1 ? 0u : align256(static_cast<size_t>(valid) * z_cols * 2u);
  const size_t q_bytes = align256(static_cast<size_t>(valid) *
                                  static_cast<size_t>(num_q_heads) * 256u * 2u);
  const size_t proj_bytes =
      precomputed_s1 ? 0u : align256(static_cast<size_t>(valid) * 640u * 2u);
  const size_t iq_bytes = align256(static_cast<size_t>(valid) * 512u * 2u);
  const size_t attn_bytes =
      skip_s6 ? 0u
              : align256(static_cast<size_t>(valid) *
                         static_cast<size_t>(num_q_heads) * 256u * 2u);
  const size_t ws_aligned = align256(ws_bytes);
  const bool dense_direct = qsa_use_dense_direct(
      valid, num_q_heads, num_kv_heads, page_size, max_pages, in.max_visible);
  const bool need_ids = !in.ids.defined();
  const bool need_tail = !in.tail.defined();
  const bool skip_ids_tail = dense_direct && need_ids && need_tail;
  const size_t ids_bytes =
      (need_ids && !skip_ids_tail)
          ? align256(static_cast<size_t>(rows) * 512u * sizeof(int32_t))
          : 0u;
  const size_t tail_bytes =
      (need_tail && !skip_ids_tail)
          ? align256(static_cast<size_t>(rows) * 3u * sizeof(int32_t))
          : 0u;
  const size_t total_scratch = z_bytes + q_bytes + proj_bytes + iq_bytes +
                               attn_bytes + ws_aligned + ids_bytes + tail_bytes;

  torch::Tensor scratch =
      torch::empty({static_cast<int64_t>(total_scratch)},
                   torch::TensorOptions().dtype(torch::kUInt8).device(device));
  auto* base = static_cast<uint8_t*>(scratch.data_ptr());
  void* z_ptr = precomputed_s1 ? in.precomputed_z.data_ptr() : base;
  void* q_ptr = base + z_bytes;
  void* proj_ptr = precomputed_s1 ? in.precomputed_proj.data_ptr()
                                  : (base + z_bytes + q_bytes);
  void* iq_ptr = base + z_bytes + q_bytes + proj_bytes;
  void* attn_ptr = skip_s6 ? out.data_ptr()
                           : (base + z_bytes + q_bytes + proj_bytes + iq_bytes);
  void* ws_ptr = base + z_bytes + q_bytes + proj_bytes + iq_bytes + attn_bytes;
  auto* ids_ptr = skip_ids_tail
                      ? nullptr
                      : (need_ids ? reinterpret_cast<int32_t*>(
                                        base + z_bytes + q_bytes + proj_bytes +
                                        iq_bytes + attn_bytes + ws_aligned)
                                  : in.ids.data_ptr<int32_t>());
  auto* tail_ptr =
      skip_ids_tail
          ? nullptr
          : (need_tail ? reinterpret_cast<int32_t*>(
                             base + z_bytes + q_bytes + proj_bytes + iq_bytes +
                             attn_bytes + ws_aligned + ids_bytes)
                       : in.tail.data_ptr<int32_t>());

  const int32_t dev_idx = static_cast<int32_t>(ref_tensor.device().index());
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();

  const int32_t rc = qsa_forward(reinterpret_cast<void*>(stream),
                                 precomputed_s1 ? nullptr : in.x.data_ptr(),
                                 precomputed_s1 ? nullptr : in.wqkv.data_ptr(),
                                 skip_s6 ? nullptr : in.wo.data_ptr(),
                                 precomputed_s1 ? nullptr : in.wi.data_ptr(),
                                 in.wq.data_ptr(),
                                 in.wk.data_ptr(),
                                 in.wiq.data_ptr(),
                                 in.wik.data_ptr(),
                                 in.position.data_ptr<int32_t>(),
                                 in.rope_pos.data_ptr<int32_t>(),
                                 in.frequencies.data_ptr<float>(),
                                 in.request.data_ptr<int64_t>(),
                                 in.table.data_ptr<int64_t>(),
                                 in.ctable.data_ptr<int64_t>(),
                                 in.main_slot.data_ptr<int64_t>(),
                                 in.cache.data_ptr(),
                                 in.value_cache.data_ptr(),
                                 in.comp.data_ptr(),
                                 ids_ptr,
                                 tail_ptr,
                                 skip_s6 ? nullptr : out.data_ptr(),
                                 z_ptr,
                                 q_ptr,
                                 proj_ptr,
                                 iq_ptr,
                                 attn_ptr,
                                 ws_ptr,
                                 ws_bytes,
                                 rows,
                                 valid,
                                 hidden_size,
                                 num_q_heads,
                                 num_kv_heads,
                                 page_size,
                                 cache_slots,
                                 comp_pg,
                                 max_pages,
                                 in.max_visible,
                                 is_reuse,
                                 single_h0,
                                 in.num_runs,
                                 in.eps);
  CHECK_EQ(rc, 0) << "qsa_forward failed with rc=" << rc << " (rows=" << rows
                  << ", valid=" << valid << ", hidden=" << hidden_size
                  << ", nq=" << num_q_heads << ", nkv=" << num_kv_heads
                  << ", page_size=" << page_size << ", max_pages=" << max_pages
                  << ", max_visible=" << in.max_visible << ")";
  return out;
}

bool try_qwen_qsa_m34_dual_proj_out(const torch::Tensor& x,
                                    const torch::Tensor& wqkv,
                                    const torch::Tensor& wi,
                                    torch::Tensor& z_out,
                                    torch::Tensor& proj_out) {
  if (!x.defined() || !wqkv.defined() || !wi.defined() || !z_out.defined() ||
      !proj_out.defined()) {
    return false;
  }
  if (!x.device().is_privateuseone() || wqkv.device() != x.device() ||
      wi.device() != x.device() || z_out.device() != x.device() ||
      proj_out.device() != x.device() ||
      !supports_qwen_qsa_m34(x.get_device())) {
    return false;
  }
  if (x.dim() != 2 || wqkv.dim() != 2 || wi.dim() != 2 || z_out.dim() != 2 ||
      proj_out.dim() != 2) {
    return false;
  }
  if (x.scalar_type() != torch::kBFloat16 ||
      wqkv.scalar_type() != torch::kBFloat16 ||
      wi.scalar_type() != torch::kBFloat16 ||
      z_out.scalar_type() != torch::kBFloat16 ||
      proj_out.scalar_type() != torch::kBFloat16) {
    return false;
  }
  if (!x.is_contiguous() || !wqkv.is_contiguous() || !wi.is_contiguous() ||
      !z_out.is_contiguous() || !proj_out.is_contiguous()) {
    return false;
  }
  const int32_t rows = static_cast<int32_t>(x.size(0));
  const int32_t hidden_size = static_cast<int32_t>(x.size(1));
  const int32_t z_cols = static_cast<int32_t>(wqkv.size(0));
  const int32_t s1b_n = static_cast<int32_t>(wi.size(0));
  if (rows <= 0 || rows > 128 || hidden_size <= 0 || hidden_size > 2048 ||
      (hidden_size % 64) != 0 || (z_cols % 64) != 0 || (s1b_n % 64) != 0 ||
      (z_cols + s1b_n) < 2048 ||
      static_cast<int64_t>(z_cols + s1b_n) * hidden_size > 25165824) {
    return false;
  }
  if (wqkv.size(1) != hidden_size || wi.size(1) != hidden_size ||
      z_out.size(0) != rows || z_out.size(1) != z_cols ||
      proj_out.size(0) != rows || proj_out.size(1) != s1b_n) {
    return false;
  }
  const torch::DeviceGuard device_guard(x.device());
  const int32_t dev_idx = static_cast<int32_t>(x.device().index());
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();
  const int32_t rc = qsa::proj_bf16_smallm_dual_k2048(stream,
                                                      rows,
                                                      z_cols,
                                                      s1b_n,
                                                      hidden_size,
                                                      x.data_ptr(),
                                                      wqkv.data_ptr(),
                                                      wi.data_ptr(),
                                                      z_out.data_ptr(),
                                                      proj_out.data_ptr());
  CHECK_EQ(rc, 0) << "proj_bf16_smallm_dual_k2048 failed with rc=" << rc;
  return true;
}

}  // namespace xllm::kernel::mlu::bangc
