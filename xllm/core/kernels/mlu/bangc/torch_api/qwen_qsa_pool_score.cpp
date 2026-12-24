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
#include "kernels/mlu/bangc/include/qwen_qsa_pool_score.h"

#include <glog/logging.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <utility>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/qwen_qsa_pool_score/launchers.h"
#include "kernels/mlu/bangc/torch_api/common/tensor_view.h"

namespace xllm::kernel::mlu::bangc {
namespace {
struct DeviceTopology {
  int32_t clusters = 0;
  int32_t cores_per_cluster = 0;
  int32_t sram_bytes = 0;
  int32_t nram_bytes = 0;
  int32_t wram_bytes = 0;
};

inline DeviceTopology get_device_topology(int32_t ordinal) {
  static thread_local int32_t cached_device = -1;
  static thread_local DeviceTopology cached;
  if (cached_device == ordinal) {
    return cached;
  }
  DeviceTopology topo{};
  CHECK((cnrtDeviceGetAttribute(
            &topo.clusters, cnrtAttrClusterCount, ordinal)) == (cnrtSuccess));
  CHECK((cnrtDeviceGetAttribute(
            &topo.cores_per_cluster, cnrtAttrMcorePerCluster, ordinal)) ==
        (cnrtSuccess));
  if (cnrtDeviceGetAttribute(
          &topo.sram_bytes, cnrtAttrSramSizePerMcore, ordinal) != cnrtSuccess) {
    topo.sram_bytes = 0;
  }
  if (cnrtDeviceGetAttribute(
          &topo.nram_bytes, cnrtAttrNramSizePerMcore, ordinal) != cnrtSuccess) {
    topo.nram_bytes = 0;
  }
  if (cnrtDeviceGetAttribute(
          &topo.wram_bytes, cnrtAttrWramSizePerMcore, ordinal) != cnrtSuccess) {
    topo.wram_bytes = 0;
  }
  cached = topo;
  cached_device = ordinal;
  return topo;
}

bool is_contiguous_int32(const torch::Tensor& tensor,
                         const torch::Device& device) {
  return tensor.defined() && tensor.device() == device &&
         tensor.scalar_type() == torch::kInt32 && tensor.is_contiguous();
}

bool has_tensor_overlap(const torch::Tensor& a, const torch::Tensor& b) {
  if (a.numel() == 0 || b.numel() == 0 ||
      a.storage().data() != b.storage().data()) {
    return false;
  }
  const auto byte_range = [](const torch::Tensor& t) {
    const uintptr_t start = reinterpret_cast<uintptr_t>(t.data_ptr());
    int64_t span_elems = 1;
    for (int64_t d = 0; d < t.dim(); ++d) {
      span_elems += (t.size(d) - 1) * t.stride(d);
    }
    const uintptr_t end =
        start + static_cast<uintptr_t>(span_elems * t.element_size());
    return std::pair<uintptr_t, uintptr_t>{start, end};
  };
  const auto [a_begin, a_end] = byte_range(a);
  const auto [b_begin, b_end] = byte_range(b);
  return a_begin < b_end && b_begin < a_end;
}

QsaRequestMetadata allocate_qsa_metadata(const torch::Tensor& kv,
                                         const torch::Tensor& valid,
                                         int64_t capacity,
                                         int64_t requests,
                                         int64_t pool,
                                         bool with_bounds) {
  CHECK(kv.device().is_privateuseone() && is_contiguous_int32(kv, kv.device()));
  CHECK_EQ(kv.dim(), 1);
  CHECK_GT(kv.numel(), 0);
  CHECK(is_contiguous_int32(valid, kv.device()) && valid.numel() == 1);
  CHECK_GE(capacity, 0);
  CHECK_LE(capacity, INT32_MAX);
  CHECK_GE(requests, 0);
  CHECK_LE(requests, INT32_MAX / 2);
  CHECK_GT(pool, 0);
  CHECK_LE(pool, INT32_MAX);
  QsaRequestMetadata result;
  result.visible = torch::empty({capacity}, kv.options());
  if (with_bounds) {
    result.score_offsets = torch::empty({requests + 1}, kv.options());
    result.commit_bounds = torch::empty({requests, 2}, kv.options());
  }
  return result;
}

}  // namespace

bool can_use_qwen_qsa_decode_indexer(const torch::Tensor& index_q,
                                     const torch::Tensor& index_cache,
                                     const torch::Tensor& table,
                                     const torch::Tensor& kv_cu_lens,
                                     const torch::Tensor& valid,
                                     const torch::Tensor& norm_weight,
                                     int64_t groups) {
  if (groups <= kDecodeIndexerTopK || groups >= kDecodeIndexerMaxGroups ||
      !index_q.defined() || index_q.dim() != 3 ||
      !index_q.device().is_privateuseone() ||
      index_q.scalar_type() != torch::kBFloat16 || index_q.size(1) != 4 ||
      index_q.size(2) != 128 || !index_q.is_contiguous()) {
    return false;
  }
  const int64_t batch = index_q.size(0);
  const auto device = index_q.device();
  if (batch <= 0 || batch > kDecodeIndexerMaxBatch ||
      !is_contiguous_int32(kv_cu_lens, device) || kv_cu_lens.dim() != 1 ||
      kv_cu_lens.numel() != batch + 1 || !is_contiguous_int32(valid, device) ||
      valid.numel() != 1 || !norm_weight.defined() ||
      norm_weight.device() != device ||
      norm_weight.scalar_type() != torch::kFloat32 ||
      !norm_weight.is_contiguous() || norm_weight.numel() != 128) {
    return false;
  }
  // A column slice keeps the graph bucket's original row stride.
  if (!table.defined() || table.device() != device ||
      table.scalar_type() != torch::kInt32 || table.dim() != 2 ||
      table.size(0) != batch || table.size(1) < (groups + 3) / 4 ||
      table.stride(1) != 1 || table.stride(0) < table.size(1)) {
    return false;
  }
  if (!index_cache.defined() || index_cache.device() != device ||
      index_cache.scalar_type() != torch::kBFloat16 || index_cache.dim() != 4 ||
      index_cache.size(0) <= 0 || index_cache.size(1) != 1 ||
      index_cache.size(2) != 16 || index_cache.size(3) != 256 ||
      !index_cache.is_contiguous() ||
      index_cache.numel() > UINT32_MAX / sizeof(uint16_t)) {
    return false;
  }
  const DeviceTopology topology = get_device_topology(device.index());
  return topology.clusters == 8 && topology.cores_per_cluster == 4 &&
         topology.nram_bytes >= 512 * 1024 && topology.wram_bytes >= 512 * 1024;
}

bool try_qwen_qsa_decode_indexer_out(const torch::Tensor& index_q,
                                     torch::Tensor index_cache,
                                     const torch::Tensor& table,
                                     const torch::Tensor& kv_cu_lens,
                                     const torch::Tensor& valid,
                                     const torch::Tensor& norm_weight,
                                     int64_t groups,
                                     torch::Tensor visible,
                                     torch::Tensor ids,
                                     double eps) {
  if (!can_use_qwen_qsa_decode_indexer(index_q,
                                       index_cache,
                                       table,
                                       kv_cu_lens,
                                       valid,
                                       norm_weight,
                                       groups)) {
    return false;
  }
  const int64_t batch = index_q.size(0);
  const auto device = index_q.device();
  if (!is_contiguous_int32(visible, device) ||
      visible.sizes() != torch::IntArrayRef({batch}) ||
      !is_contiguous_int32(ids, device) ||
      ids.sizes() != torch::IntArrayRef({batch, kDecodeIndexerTopK}) ||
      !std::isfinite(static_cast<float>(eps)) ||
      static_cast<float>(eps) <= 0.0f) {
    return false;
  }
  const torch::Tensor* outputs[] = {&index_cache, &visible, &ids};
  const torch::Tensor* inputs[] = {
      &index_q, &table, &kv_cu_lens, &valid, &norm_weight};
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = i + 1; j < 3; ++j) {
      if (has_tensor_overlap(*outputs[i], *outputs[j])) {
        return false;
      }
    }
    for (const torch::Tensor* input : inputs) {
      if (has_tensor_overlap(*outputs[i], *input)) {
        return false;
      }
    }
  }
  const torch::DeviceGuard guard(device);
  // Shared by the page shards of one Union8 task, sized to actual history.
  auto scratch =
      torch::empty({batch, groups}, index_q.options().dtype(torch::kFloat32));
  DecodeIndexerParams p{};
  p.query = qsa_tensor_view(index_q);
  p.cache = qsa_tensor_view(index_cache);
  p.table = qsa_tensor_view(table);
  p.visible = qsa_tensor_view(visible);
  p.norm_weight = norm_weight.data_ptr<float>();
  p.scores = scratch.data_ptr<float>();
  p.batch = batch;
  p.max_queries = 1;
  p.groups = groups;
  p.heads = 4;
  p.dim = 128;
  p.rotary_dim = 64;
  p.pool_size = 4;
  p.pool_shift = 2;
  p.page_size = 16;
  p.query_tile = 16;
  p.eps = static_cast<float>(eps);
  p.commit_summaries = true;
  p.historical_summaries = true;
  p.cache_offsets_fit_uint32 = true;
  p.kv_cu_lens = kv_cu_lens.data_ptr<int32_t>();
  p.valid = valid.data_ptr<int32_t>();
  p.ids = ids.data_ptr<int32_t>();
  launch_qwen_qsa_decode_indexer(torch_mlu::getCurMLUStream(), p);
  return true;
}

torch::Tensor qwen_qsa_pool_score(const torch::Tensor& query,
                                  torch::Tensor cache,
                                  const torch::Tensor& table,
                                  const torch::Tensor& offsets,
                                  const torch::Tensor& visible,
                                  const torch::Tensor& norm_weight,
                                  const torch::Tensor& commit_bounds,
                                  int64_t max_queries,
                                  int64_t groups,
                                  int64_t pool_size,
                                  int64_t rotary_dim,
                                  double eps,
                                  bool historical_summaries) {
  CHECK((query.dim()) == (3));
  CHECK((cache.dim()) == (4));
  CHECK((cache.size(1)) == (1));
  CHECK((table.dim()) == (2));
  CHECK((offsets.numel()) == (table.size(0) + 1));
  CHECK((visible.numel()) == (query.size(0)));
  CHECK((norm_weight.numel()) == (query.size(2)));
  CHECK(norm_weight.is_contiguous());
  CHECK(norm_weight.scalar_type() == torch::kFloat32);
  CHECK(query.scalar_type() == torch::kBFloat16);
  CHECK(cache.scalar_type() == torch::kBFloat16);
  CHECK((query.size(1)) >= (1));
  CHECK((query.size(1)) <= (64));
  CHECK((query.size(2)) >= (1));
  CHECK((query.size(2)) <= (256));
  CHECK((rotary_dim) > (0));
  CHECK((rotary_dim) <= (query.size(2)));
  CHECK((rotary_dim % 2) == (0));
  CHECK((cache.size(3)) == (query.size(2) + 2 * rotary_dim));
  CHECK((commit_bounds.dim()) == (2));
  CHECK((commit_bounds.size(0)) == (table.size(0)));
  CHECK((commit_bounds.size(1)) == (2));
  CHECK((pool_size) > (0));
  CHECK((groups) > (0));
  CHECK((max_queries) > (0));
  CHECK((groups * pool_size) <= (table.size(1) * cache.size(2)));
  for (const auto& tensor :
       {query, cache, table, offsets, visible, norm_weight, commit_bounds}) {
    CHECK(tensor.device() == query.device());
    CHECK(tensor.device().type() == torch::kPrivateUse1);
  }
  for (const auto& tensor : {table, offsets, visible, commit_bounds}) {
    CHECK(tensor.scalar_type() == torch::kInt32 ||
          tensor.scalar_type() == torch::kInt64);
  }
  const torch::DeviceGuard guard(query.device());
  auto scores = torch::empty({query.size(0), groups},
                             query.options().dtype(torch::kFloat32));
  PoolScoreParams p{};
  p.query = qsa_tensor_view(query);
  p.cache = qsa_tensor_view(cache);
  p.table = qsa_tensor_view(table);
  p.offsets = qsa_tensor_view(offsets);
  p.visible = qsa_tensor_view(visible);
  p.commit_bounds = qsa_tensor_view(commit_bounds);
  p.norm_weight = norm_weight.data_ptr<float>();
  p.scores = scores.data_ptr<float>();
  p.batch = table.size(0);
  p.max_queries = max_queries;
  p.groups = groups;
  p.heads = static_cast<int32_t>(query.size(1));
  p.dim = static_cast<int32_t>(query.size(2));
  p.rotary_dim = static_cast<int32_t>(rotary_dim);
  p.pool_size = static_cast<int32_t>(pool_size);
  p.pool_shift = -1;
  if ((p.pool_size & (p.pool_size - 1)) == 0) {
    p.pool_shift = 0;
    for (int32_t divisor = p.pool_size; divisor > 1; divisor >>= 1) {
      ++p.pool_shift;
    }
  }
  p.page_size = static_cast<int32_t>(cache.size(2));
  p.query_tile = static_cast<int32_t>(std::min<int64_t>(16, 64 / p.heads));
  p.eps = static_cast<float>(eps);
  p.commit_summaries = pool_size > 1 && cache.size(2) % pool_size == 0 &&
                       cache.size(3) == 2 * query.size(2);
  CHECK(!historical_summaries || p.commit_summaries);
  p.historical_summaries = historical_summaries;
  if (cache.size(0) > 0 && cache.stride(0) >= 0 && cache.stride(2) >= 0) {
    // Include the complete summary row. Use wide Host arithmetic so the
    // dispatch proof itself cannot overflow for a view with large holes.
    const unsigned __int128 end_elements =
        static_cast<unsigned __int128>(cache.size(0) - 1) * cache.stride(0) +
        static_cast<unsigned __int128>(cache.size(2) - 1) * cache.stride(2) +
        2 * static_cast<unsigned __int128>(query.size(2));
    p.cache_offsets_fit_uint32 = end_elements <= UINT32_MAX / sizeof(uint16_t);
  }
  int32_t ordinal = 0;
  CHECK_EQ(cnrtGetDevice(&ordinal), cnrtSuccess);
  const DeviceTopology topology = get_device_topology(ordinal);
  launch_pool_score(torch_mlu::getCurMLUStream(),
                    p,
                    topology.clusters * topology.cores_per_cluster,
                    topology.cores_per_cluster,
                    topology.sram_bytes,
                    topology.nram_bytes,
                    topology.wram_bytes);
  return scores;
}

QsaRequestMetadata qsa_uniform_metadata(const torch::Tensor& kv,
                                        const torch::Tensor& valid,
                                        int64_t span,
                                        int64_t score_span,
                                        int64_t pool,
                                        bool with_bounds) {
  CHECK(kv.defined() && kv.device().is_privateuseone() && kv.dim() == 1 &&
        kv.numel() > 0);
  CHECK_GT(span, 0);
  CHECK_LE(span, INT32_MAX);
  CHECK_GT(score_span, 0);
  CHECK_LE(score_span, INT32_MAX);
  CHECK_EQ(score_span % span, 0);
  const int64_t slots = kv.numel() - 1;
  CHECK_LE(slots, INT32_MAX / span);
  const int64_t capacity = slots * span;
  CHECK_EQ(capacity % score_span, 0);
  const int64_t requests = capacity / score_span;
  const torch::DeviceGuard guard(kv.device());
  QsaRequestMetadata out =
      allocate_qsa_metadata(kv, valid, capacity, requests, pool, with_bounds);
  launch_qsa_uniform_metadata(
      torch_mlu::getCurMLUStream(),
      kv.data_ptr<int32_t>(),
      valid.data_ptr<int32_t>(),
      slots,
      capacity,
      requests,
      span,
      score_span,
      static_cast<int32_t>(pool),
      out.visible.data_ptr<int32_t>(),
      with_bounds ? out.score_offsets.data_ptr<int32_t>() : nullptr,
      with_bounds ? out.commit_bounds.data_ptr<int32_t>() : nullptr);
  return out;
}

QsaRequestMetadata qsa_ragged_metadata(const torch::Tensor& kv,
                                       const torch::Tensor& valid,
                                       const torch::Tensor& q_offsets,
                                       const torch::Tensor& group_offsets,
                                       int64_t capacity,
                                       int64_t pool,
                                       bool with_bounds) {
  CHECK(kv.defined() && kv.device().is_privateuseone() && kv.dim() == 1 &&
        kv.numel() > 0);
  CHECK(q_offsets.defined() && q_offsets.sizes() == kv.sizes() &&
        is_contiguous_int32(q_offsets, kv.device()));
  CHECK(group_offsets.defined() && group_offsets.dim() == 1 &&
        group_offsets.numel() > 0 &&
        is_contiguous_int32(group_offsets, kv.device()));
  const int64_t slots = kv.numel() - 1;
  CHECK_LE(slots, INT32_MAX);
  CHECK(capacity == 0 || slots > 0)
      << "positive capacity requires at least one slot";
  const int64_t requests = group_offsets.numel() - 1;
  const torch::DeviceGuard guard(kv.device());
  QsaRequestMetadata out =
      allocate_qsa_metadata(kv, valid, capacity, requests, pool, with_bounds);
  launch_qsa_ragged_metadata(
      torch_mlu::getCurMLUStream(),
      kv.data_ptr<int32_t>(),
      valid.data_ptr<int32_t>(),
      slots,
      capacity,
      requests,
      q_offsets.data_ptr<int32_t>(),
      group_offsets.data_ptr<int32_t>(),
      static_cast<int32_t>(pool),
      out.visible.data_ptr<int32_t>(),
      with_bounds ? out.score_offsets.data_ptr<int32_t>() : nullptr,
      with_bounds ? out.commit_bounds.data_ptr<int32_t>() : nullptr);
  return out;
}

}  // namespace xllm::kernel::mlu::bangc
