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
#include "kernels/mlu/bangc/include/qwen_qsa_pool_attention.h"

#include <framework/core/MLUStream.h>
#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "kernels/mlu/bangc/src/qwen_qsa_pool_attention/launchers.h"
#include "kernels/mlu/bangc/src/qwen_qsa_pool_attention/qsa_fast_1tile.h"
#include "kernels/mlu/bangc/torch_api/common/tensor_view.h"

namespace xllm::kernel::mlu::bangc {
namespace {
constexpr int64_t kMaximumHeadGroup = 16;
constexpr int64_t kMaximumDim = 256;
constexpr int32_t kMaximumClusterCores = 4;
constexpr int64_t kMinimumPartRuns = 16;
constexpr int64_t kJobFixedRuns = 128;
// Short requests fit one shared-kernel query matrix (16 rows). Keep their
// numerical path independent of capture capacity and padded batch size.
constexpr int64_t kShortRequestRows = 16;
constexpr int64_t kSharedMinHistory = 1024;
constexpr int64_t kSharedMaxHistory = 7168;
// Measured long-cohort crossover: about 4.45x dense expansion wins; 7.35x
// loses despite fewer KV reads. Keep a margin below that losing regime.
constexpr double kSharedMaxDenseExpansion = 5.0;
// Largest unit of the 32-bit run offsets the fast kernel widens for caches
// past 4 GiB: 2^16 bytes, addressing 256 TiB.
constexpr int32_t kMaximumOffsetShift = 16;

// Estimate a cohort's union under uniform selections using only Host shape
// metadata. This is a dispatch heuristic, not measured IO or the TOP budget.
// Causal prefill spans history_bound - span + 1 through history_bound.
double shared_dense_expansion(int64_t history_bound,
                              int64_t span,
                              int64_t selected_tokens,
                              int32_t cohort_rows) {
  const double mean_history = std::max(1.0, history_bound - 0.5 * (span - 1));
  const double coverage =
      std::min(1.0, std::max<int64_t>(selected_tokens, 1) / mean_history);
  if (coverage == 1.0) {
    return 1.0;
  }
  // U / selected = (1 - (1 - coverage)^cohort_rows) / coverage.
  // log1p/expm1 retain precision when the selected fraction is small.
  return -std::expm1(cohort_rows * std::log1p(-coverage)) / coverage;
}

bool power_of_two(int64_t value) {
  return value > 0 && (value & (value - 1)) == 0;
}

int32_t log2_exact(int64_t value) {
  int32_t shift = 0;
  while ((int64_t{1} << shift) < value) {
    ++shift;
  }
  return shift;
}

bool fits_u32(const torch::Tensor& tensor) {
  return tensor_span_bytes(tensor) <=
         static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

int32_t trailing_zeros(int64_t value) {
  int32_t shift = 0;
  while ((value & 1) == 0) {
    value >>= 1;
    ++shift;
  }
  return shift;
}

// log2 of the largest power-of-two byte unit dividing every fast-kernel run
// offset: page, head and pool-run strides. A zero stride or a single extent
// adds no constraint.
int32_t run_unit_shift(const torch::Tensor& cache, int64_t pool_size) {
  int32_t shift = kMaximumOffsetShift;
  const int64_t bytes = cache.element_size();
  const int64_t steps[] = {cache.size(0) > 1 ? cache.stride(0) : 0,
                           cache.size(1) > 1 ? cache.stride(1) : 0,
                           cache.stride(2) * pool_size};
  for (const int64_t step : steps) {
    if (step != 0) {
      shift = std::min(shift, trailing_zeros(step * bytes));
    }
  }
  return shift;
}

bool fits_units(int64_t bytes, int32_t shift) {
  return bytes <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())
                      << shift;
}

QsaView view_of(const torch::Tensor& tensor) {
  QsaView view{tensor.data_ptr(), {0, 0, 0, 0}};
  for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
    view.stride[axis] = tensor.stride(axis);
  }
  return view;
}

void check_metadata(const torch::Tensor& tensor,
                    const torch::Tensor& query,
                    const char* name) {
  CHECK(tensor.scalar_type() == torch::kInt32)
      << name << " must be an int32 tensor (qsa-int32-v1)";
  CHECK(tensor.device() == query.device())
      << name << " must be on the query device";
  for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
    CHECK(tensor.stride(axis) > 0) << name << " strides must be positive";
  }
}

// Minimizes ceil(owners * parts / cores) * (kJobFixedRuns + candidates /
// parts) over powers of two. Every extra round of jobs repeats a fixed
// per-job cost (metadata, table prefix, first-tile latency; about 6.5 us,
// i.e. 128 runs, on MLU), so 31 owners keep one 512-run round instead of
// 31 rounds of 32 parts. Non-power-of-two counts measured slower than the
// next lower power of two. Each part keeps a useful run count; ties keep
// fewer merge states.
int32_t choose_parts(int64_t owners, int64_t candidates, int64_t cores) {
  if (owners >= cores) {
    return 1;
  }
  const int64_t limit = std::max<int64_t>(
      1, std::min<int64_t>(cores, candidates / kMinimumPartRuns));
  auto cost = [&](int64_t parts) {
    return 1.0 * ((owners * parts + cores - 1) / cores) *
           (kJobFixedRuns + 1.0 * candidates / parts);
  };
  int64_t best = 1;
  double best_cost = cost(1);
  for (int64_t parts = 2; parts <= limit; parts *= 2) {
    const double parts_cost = cost(parts);
    if (parts_cost < best_cost - 1e-9) {
      best = parts;
      best_cost = parts_cost;
    }
  }
  return static_cast<int32_t>(best);
}
struct DeviceTopo {
  int32_t cluster_cores = 0;
  int32_t clusters = 0;
  cnrtFunctionType_t union_type = cnrtFuncTypeBlock;
  bool valid = false;
};

bool query_device_topo(DeviceTopo* out) {
  int32_t ordinal = 0;
  if (cnrtGetDevice(&ordinal) != cnrtSuccess) {
    return false;
  }
  static thread_local DeviceTopo topo_cache[64];
  if (ordinal >= 0 && ordinal < 64 && topo_cache[ordinal].valid) {
    *out = topo_cache[ordinal];
    return true;
  }
  int32_t cluster_cores = 0;
  int32_t clusters = 0;
  if (cnrtDeviceGetAttribute(
          &cluster_cores, cnrtAttrMcorePerCluster, ordinal) != cnrtSuccess ||
      cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, ordinal) !=
          cnrtSuccess ||
      cluster_cores <= 0 || clusters <= 0 ||
      int64_t{cluster_cores} * clusters > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  cnrtFunctionType_t union_type = cnrtFuncTypeBlock;
  switch (clusters) {
    case 1:
      union_type = cnrtFuncTypeUnion1;
      break;
    case 2:
      union_type = cnrtFuncTypeUnion2;
      break;
    case 4:
      union_type = cnrtFuncTypeUnion4;
      break;
    case 8:
      union_type = cnrtFuncTypeUnion8;
      break;
  }
  DeviceTopo topo{cluster_cores, clusters, union_type, true};
  if (ordinal >= 0 && ordinal < 64) {
    topo_cache[ordinal] = topo;
  }
  *out = topo;
  return true;
}

}  // namespace

torch::Tensor qwen_qsa_pool_attention(const torch::Tensor& query,
                                      const torch::Tensor& key,
                                      const torch::Tensor& value,
                                      const std::optional<torch::Tensor>& ids,
                                      const torch::Tensor& visible,
                                      const torch::Tensor& table,
                                      int64_t span,
                                      int64_t block_size,
                                      int64_t token_budget,
                                      int64_t pool_size,
                                      const torch::Tensor& gate) {
  CHECK(span > 0 && pool_size > 0 && block_size > 0 &&
        block_size % pool_size == 0)
      << "positive span and pool_size dividing block_size required";
  CHECK(token_budget >= 0 && pool_size <= 4097 &&
        token_budget <= 4097 - pool_size)
      << "expanded width must not exceed 4096";
  CHECK(power_of_two(block_size) && power_of_two(pool_size))
      << "block_size and pool_size must be powers of two";
  CHECK(query.dim() == 3 && key.dim() == 4 && value.dim() == 4 &&
        visible.dim() == 1 && table.dim() == 2)
      << "invalid tensor rank";
  CHECK(query.device().is_privateuseone()) << "MLU inputs required";
  CHECK(query.scalar_type() == torch::kBFloat16 &&
        key.scalar_type() == torch::kBFloat16 &&
        value.scalar_type() == torch::kBFloat16)
      << "query, key and value must be bfloat16";
  CHECK(key.device() == query.device() && value.device() == query.device())
      << "query, key and value must share one MLU";
  check_metadata(visible, query, "visible");
  check_metadata(table, query, "block table");
  const int64_t rows = visible.numel();
  CHECK(query.size(0) == rows && rows == table.size(0) * span)
      << "inconsistent request rows";
  const int64_t candidates = token_budget / pool_size;
  if (ids.has_value()) {
    check_metadata(*ids, query, "pool ids");
    CHECK(ids->dim() == 2 && ids->size(0) == rows && ids->size(1) <= candidates)
        << "invalid ids shape";
  }
  const int64_t heads = query.size(1);
  const int64_t dim = query.size(2);
  CHECK(key.sizes() == value.sizes() && key.size(0) > 0 && key.size(1) > 0 &&
        heads > 0 && heads % key.size(1) == 0 &&
        heads / key.size(1) <= kMaximumHeadGroup && dim > 0 &&
        dim <= kMaximumDim && key.size(3) == dim)
      << "unsupported attention geometry";
  CHECK(key.size(2) == block_size) << "cache page size must equal block_size";
  for (const auto& tensor : {query, key, value}) {
    for (int64_t axis = 0; axis < tensor.dim(); ++axis) {
      CHECK(tensor.stride(axis) >= 0)
          << "attention strides must be nonnegative";
    }
  }
  CHECK(table.size(1) <= std::numeric_limits<int32_t>::max())
      << "block table width exceeds int32";
  CHECK_LE(span, std::numeric_limits<int32_t>::max());
  CHECK_LE(heads, std::numeric_limits<int32_t>::max());
  const torch::DeviceGuard guard(query.device());
  auto output = torch::empty(query.sizes(), query.options());
  if (output.numel() == 0) {
    return output;
  }

  DeviceTopo topo{};
  CHECK(query_device_topo(&topo));
  const int32_t cluster_cores = topo.cluster_cores;
  const int32_t clusters = topo.clusters;
  const cnrtFunctionType_t union_type = topo.union_type;
  const int32_t cores = cluster_cores * clusters;
  const bool has_gate = gate.defined();
  if (has_gate) {
    CHECK(gate.sizes() == query.sizes() && gate.device() == query.device() &&
          gate.scalar_type() == torch::kBFloat16);
    for (int64_t axis = 0; axis < gate.dim(); ++axis) {
      CHECK_GE(gate.stride(axis), 0);
    }
  }
  QsaFusedArgs args{};
  if (has_gate) {
    args.gate = view_of(gate);
  }
  args.launch_cores = cores;
  args.cluster_cores = cluster_cores;
  args.union_type = union_type;
  args.query = view_of(query);
  args.key = view_of(key);
  args.value = view_of(value);
  args.ids = ids.has_value() ? view_of(*ids) : view_of(visible);
  args.visible = view_of(visible);
  args.table = view_of(table);
  args.rows = rows;
  args.table_columns = table.size(1);
  args.heads = static_cast<int32_t>(heads);
  args.kv_heads = static_cast<int32_t>(key.size(1));
  args.dim = static_cast<int32_t>(dim);
  args.span = static_cast<int32_t>(span);
  args.page_shift = log2_exact(block_size);
  args.pool_shift = log2_exact(pool_size);
  args.candidates = static_cast<int32_t>(candidates);
  args.id_columns = ids.has_value() ? static_cast<int32_t>(ids->size(1)) : 0;
  args.scale_log2 = static_cast<float>(1.4426950408889634 /
                                       std::sqrt(static_cast<double>(dim)));

  cnrtQueue_t queue = torch_mlu::getCurMLUStream();
  // Fast-kernel K/V offsets are 32-bit counts of 2^offset_shift bytes. Byte
  // offsets are kept whenever they fit; wider caches use the smallest unit
  // that reaches them and still divides every run offset.
  const int64_t key_bytes = tensor_span_bytes(key);
  const int64_t value_bytes = tensor_span_bytes(value);
  const int32_t unit_limit = std::min(run_unit_shift(key, pool_size),
                                      run_unit_shift(value, pool_size));
  int32_t offset_shift = 0;
  while (offset_shift < unit_limit &&
         !(fits_units(key_bytes, offset_shift) &&
           fits_units(value_bytes, offset_shift))) {
    ++offset_shift;
  }
  args.offset_shift = offset_shift;
  const bool fast =
      pool_size <= kFastPoolAlignment && dim % 64 == 0 && key.stride(3) == 1 &&
      value.stride(3) == 1 && key.stride(2) == dim && value.stride(2) == dim &&
      fits_units(key_bytes, offset_shift) &&
      fits_units(value_bytes, offset_shift) && fits_u32(table) &&
      query.stride(1) <= std::numeric_limits<int32_t>::max() / 2 &&
      (!ids.has_value() ||
       ids->stride(1) <= std::numeric_limits<int32_t>::max() / 4);
  if (!fast) {
    launch_generic(queue, args, output.data_ptr());
    return output;
  }
  const int64_t owners = rows * key.size(1);
  // Graph padding must not change a request's softmax reduction tree.
  // Cluster-local parts also avoid the global merge's fixed cost.
  int32_t cluster_parts = 1;
  if (cluster_cores <= kMaximumClusterCores) {
    while (cluster_parts * 2 <= cluster_cores &&
           cluster_cores % (cluster_parts * 2) == 0) {
      cluster_parts *= 2;
    }
  }
  // Keep logical softmax parts independent of page-table capacity. Graph
  // capture reserves a larger table than eager execution for the same request;
  // changing parts also changes the BF16 probability rounding and reduction.
  // Physical scheduling may still serialize these fixed logical parts.
  args.parts = std::min(cluster_parts,
                        choose_parts(span * key.size(1), candidates, cores));
  // One gather fetches the K and V runs of a tile when both tensors are
  // addressable from the lower data pointer with 32-bit byte offsets.
  {
    const uintptr_t key_begin = reinterpret_cast<uintptr_t>(key.data_ptr());
    const uintptr_t value_begin = reinterpret_cast<uintptr_t>(value.data_ptr());
    const uintptr_t begin = std::min(key_begin, value_begin);
    const uintptr_t end =
        std::max(key_begin + key_bytes, value_begin + value_bytes);
    args.kv_joint = offset_shift == 0 &&
                    end - begin <= static_cast<uintptr_t>(
                                       std::numeric_limits<uint32_t>::max());
  }
  const int64_t group = heads / key.size(1);
  const int64_t tiny_jobs = rows / span *
                            ((span + kTinyQueryRows - 1) / kTinyQueryRows) *
                            key.size(1);
  const bool tiny_dense =
      has_gate && span > kShortRequestRows && table.size(1) == 1 &&
      block_size <= kTinyTokenCapacity && token_budget >= block_size &&
      span >= kTinyQueryRows &&
      group <= kTinyQueryHeadCapacity / kTinyQueryRows && tiny_jobs >= cores &&
      (dim == 64 || dim == 128 || dim == 256) && query.stride(2) == 1 &&
      query.stride(1) == dim && gate.stride(2) == 1 && gate.stride(1) == dim &&
      query.stride(0) <= INT32_MAX / 2 && gate.stride(0) <= INT32_MAX / 2 &&
      visible.stride(0) <= INT32_MAX / 4 &&
      (!ids.has_value() || (ids->stride(1) == 1 && ids->size(1) <= 512));
  if (tiny_dense) {
    launch_tiny_dense(queue, args, output.data_ptr());
    return output;
  }

  // Table width bounds the history. The narrow union kernel's fixed cost (ids
  // counting, union build, 32-part merge) loses to the per-row kernel on
  // short histories, and its column-dense softmax loses on long ones where
  // the rows' selections barely overlap; measured crossovers at about 1K and
  // 7K tokens.
  const int64_t history_bound = table.size(1) * block_size;
  // High-reuse cohorts amortize KV reads and metadata preparation even
  // with shorter histories. The expansion estimate still excludes sparse
  // long histories where redundant dense work erases that saving. A smaller
  // key pass keeps the wider accumulator inside the same NRAM budget.
  // The request span still indexes the page table.
  const int32_t long_cohort_rows =
      group <= kSharedLongColumnCapacity / kSharedLongQueryRows
          ? kSharedLongQueryRows
          : (group <= 8 ? 8 : 0);
  const bool long_cohort =
      long_cohort_rows > 0 && history_bound > kSharedMinHistory &&
      span >= long_cohort_rows && span % long_cohort_rows == 0 &&
      shared_dense_expansion(history_bound,
                             span,
                             ids.has_value() ? token_budget : history_bound,
                             long_cohort_rows) <= kSharedMaxDenseExpansion;
  const int32_t cohort_rows = long_cohort                  ? long_cohort_rows
                              : span >= 4 && span % 4 == 0 ? 4
                                                           : 0;
  const bool cohort_shared =
      cohort_rows > 0 && group <= 8 &&
      cohort_rows * group <=
          (long_cohort && long_cohort_rows == kSharedLongQueryRows
               ? kSharedLongColumnCapacity
               : 64);
  const bool original_shared = span >= 8 && span <= 16 && group <= 4;
  const int64_t shared_rows = cohort_shared ? cohort_rows : span;
  const int64_t shared_owners = rows / shared_rows * key.size(1);
  // At least one cohort per queried cluster keeps a small cohort from
  // paying multi-cluster union preparation and a global state merge.
  // Underfilled batches retain the existing per-row cluster-split path.
  const bool shared =
      span > kShortRequestRows && shared_owners >= clusters &&
      union_type != cnrtFuncTypeBlock &&
      cluster_cores <= kMaximumClusterCores &&
      ((history_bound > kSharedMinHistory &&
        history_bound <= kSharedMaxHistory) ||
       long_cohort) &&
      args.kv_joint && (cohort_shared || original_shared) && pool_size >= 4 &&
      pool_size <= 16 && key.strides() == value.strides() &&
      query.stride(2) == 1 &&
      (!ids.has_value() || (ids->stride(1) == 1 && ids->size(1) <= 512));
  if (shared) {
    args.cohort_rows = cohort_shared ? cohort_rows : static_cast<int32_t>(span);
    const int64_t cohort_owners = rows / args.cohort_rows * key.size(1);
    args.parts = choose_parts(cohort_owners, candidates, cores);
    const int64_t features = (dim + 63) / 64 * 64;
    auto scratch =
        torch::empty({owners * args.parts * kMaximumHeadGroup * (features + 2)},
                     query.options().dtype(torch::kFloat32));
    launch_shared(queue, args, output.data_ptr(), scratch.data_ptr<float>());
    return output;
  }
  const bool same_kv = key.stride(0) == value.stride(0) &&
                       key.stride(1) == value.stride(1) &&
                       key.stride(2) == value.stride(2);
  // Dispatch predicate depends ONLY on static geometry/strides/span/candidates,
  // never on batch (owners) or table_columns, preserving Graph-padding
  // invariance.
  const bool use_fast_1tile =
      args.dim == 256 && group <= 8 && args.pool_shift == 2 &&
      args.page_shift == 4 && args.offset_shift == 0 && same_kv &&
      query.stride(2) == 1 && table.stride(1) == 1 && visible.stride(0) == 1 &&
      (!ids.has_value() || ids->stride(1) == 1) &&
      (!has_gate || (gate.stride(2) == 1 && gate.stride(1) <= INT32_MAX / 2)) &&
      cluster_cores == 4 && clusters == 8 && args.candidates >= 128 &&
      args.candidates <= 512;
  if (use_fast_1tile) {
    // All candidates <= 512 use the 1-tile-per-part (parts=16) engine:
    // owners 1..2 -> Union4/Union8 global (1 tile/core),
    // owners 3..8 -> Union1 SRAM 4 cores/row, 9..16 -> 2 cores/row, >16 -> 1
    // core/row.
    args.parts = 16;
    const int64_t scratch_floats = fast_1tile_scratch_floats(args);
    torch::Tensor scratch;
    if (scratch_floats > 0) {
      scratch = torch::empty({scratch_floats},
                             query.options().dtype(torch::kFloat32));
    }
    launch_fast_1tile(queue,
                      args,
                      output.data_ptr(),
                      scratch.defined() ? scratch.data_ptr<float>() : nullptr);
    return output;
  }
  torch::Tensor scratch;
  if (args.parts > 1 && args.parts != 2 && args.parts != 4) {
    const int64_t features = (dim + 63) / 64 * 64;
    scratch =
        torch::empty({owners * args.parts * kMaximumHeadGroup * (features + 2)},
                     query.options().dtype(torch::kFloat32));
  }
  launch_fast(queue,
              args,
              output.data_ptr(),
              scratch.defined() ? scratch.data_ptr<float>() : nullptr);
  return output;
}

namespace {

bool try_build_fast_1tile_quant_args(const torch::Tensor& query,
                                     const torch::Tensor& key,
                                     const torch::Tensor& value,
                                     const std::optional<torch::Tensor>& ids,
                                     const torch::Tensor& visible,
                                     const torch::Tensor& table,
                                     int64_t span,
                                     int64_t block_size,
                                     int64_t token_budget,
                                     int64_t pool_size,
                                     const torch::Tensor& gate,
                                     const torch::Tensor& smooth,
                                     QsaFusedArgs& args) {
  if (span <= 0 || span > 16 || pool_size != 4 || block_size != 16 ||
      token_budget < 512 || token_budget > 2048 || !query.defined() ||
      !key.defined() || !value.defined() || !visible.defined() ||
      !table.defined() || query.dim() != 3 || key.dim() != 4 ||
      value.dim() != 4 || visible.dim() != 1 || table.dim() != 2 ||
      !query.device().is_privateuseone() ||
      query.scalar_type() != torch::kBFloat16 ||
      key.scalar_type() != torch::kBFloat16 ||
      value.scalar_type() != torch::kBFloat16 ||
      visible.scalar_type() != torch::kInt32 ||
      table.scalar_type() != torch::kInt32 || key.device() != query.device() ||
      value.device() != query.device() || visible.device() != query.device() ||
      table.device() != query.device()) {
    return false;
  }
  const int64_t rows = visible.numel();
  const int64_t heads = query.size(1);
  const int64_t dim = query.size(2);
  const int64_t kv_heads = key.size(1);
  if (rows <= 0 || query.size(0) != rows || rows % span != 0 ||
      table.size(0) != rows / span || key.size(0) <= 0 || dim != 256 ||
      (kv_heads != 1 && kv_heads != 2) || key.sizes() != value.sizes() ||
      key.size(2) != block_size || key.size(3) != dim || heads <= 0 ||
      heads % kv_heads != 0 || heads / kv_heads > 8 ||
      table.size(1) > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  const int64_t candidates = token_budget / pool_size;
  if (candidates < 128 || candidates > 512) {
    return false;
  }
  if (ids.has_value()) {
    if (!ids->defined() || ids->dim() != 2 ||
        ids->scalar_type() != torch::kInt32 ||
        ids->device() != query.device() || ids->size(0) != rows ||
        ids->size(1) > candidates || ids->stride(0) <= 0 ||
        ids->stride(1) != 1) {
      return false;
    }
  }
  const bool has_gate = gate.defined();
  if (has_gate) {
    if (gate.sizes() != query.sizes() || gate.device() != query.device() ||
        gate.scalar_type() != torch::kBFloat16 || gate.stride(0) < 0 ||
        gate.stride(1) < 0 ||
        gate.stride(1) > std::numeric_limits<int32_t>::max() / 2 ||
        gate.stride(2) != 1) {
      return false;
    }
  }
  if (smooth.defined()) {
    if (smooth.device() != query.device() ||
        smooth.scalar_type() != torch::kFloat32 || !smooth.is_contiguous() ||
        smooth.numel() != heads * dim) {
      return false;
    }
  }
  if (query.stride(0) < 0 || query.stride(1) < 0 ||
      query.stride(1) > std::numeric_limits<int32_t>::max() / 2 ||
      query.stride(2) != 1 || visible.stride(0) != 1 || table.stride(0) <= 0 ||
      table.stride(1) != 1 || key.stride(0) < 0 || key.stride(1) < 0 ||
      key.stride(3) != 1 || value.stride(3) != 1 || key.stride(2) != dim ||
      value.stride(2) != dim || key.stride(0) != value.stride(0) ||
      key.stride(1) != value.stride(1) || key.stride(2) != value.stride(2) ||
      !fits_u32(table)) {
    return false;
  }
  const int64_t key_bytes = tensor_span_bytes(key);
  const int64_t value_bytes = tensor_span_bytes(value);
  if (!fits_units(key_bytes, /*shift=*/0) ||
      !fits_units(value_bytes, /*shift=*/0)) {
    return false;
  }

  const torch::DeviceGuard guard(query.device());
  DeviceTopo topo{};
  if (!query_device_topo(&topo) || topo.cluster_cores != 4 ||
      topo.clusters != 8) {
    return false;
  }
  const int32_t cluster_cores = topo.cluster_cores;
  const int32_t clusters = topo.clusters;

  args = QsaFusedArgs{};
  if (has_gate) {
    args.gate = view_of(gate);
  }
  args.launch_cores = cluster_cores * clusters;
  args.cluster_cores = cluster_cores;
  args.union_type = cnrtFuncTypeUnion8;
  args.query = view_of(query);
  args.key = view_of(key);
  args.value = view_of(value);
  args.ids = ids.has_value() ? view_of(*ids) : view_of(visible);
  args.visible = view_of(visible);
  args.table = view_of(table);
  args.rows = rows;
  args.table_columns = table.size(1);
  args.heads = static_cast<int32_t>(heads);
  args.kv_heads = static_cast<int32_t>(kv_heads);
  args.dim = static_cast<int32_t>(dim);
  args.span = static_cast<int32_t>(span);
  args.page_shift = log2_exact(block_size);
  args.pool_shift = log2_exact(pool_size);
  args.candidates = static_cast<int32_t>(candidates);
  args.id_columns = ids.has_value() ? static_cast<int32_t>(ids->size(1)) : 0;
  args.parts = 16;
  args.offset_shift = 0;
  args.scale_log2 = static_cast<float>(1.4426950408889634 /
                                       std::sqrt(static_cast<double>(dim)));
  return supports_fast_1tile_quant(args);
}

}  // namespace

bool supports_qwen_qsa_pool_attention_quant(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const std::optional<torch::Tensor>& ids,
    const torch::Tensor& visible,
    const torch::Tensor& table,
    int64_t span,
    int64_t block_size,
    int64_t token_budget,
    int64_t pool_size,
    const torch::Tensor& gate,
    const torch::Tensor& smooth) {
  QsaFusedArgs args{};
  return try_build_fast_1tile_quant_args(query,
                                         key,
                                         value,
                                         ids,
                                         visible,
                                         table,
                                         span,
                                         block_size,
                                         token_budget,
                                         pool_size,
                                         gate,
                                         smooth,
                                         args);
}

std::tuple<torch::Tensor, torch::Tensor> qwen_qsa_pool_attention_quant(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& value,
    const std::optional<torch::Tensor>& ids,
    const torch::Tensor& visible,
    const torch::Tensor& table,
    int64_t span,
    int64_t block_size,
    int64_t token_budget,
    int64_t pool_size,
    const torch::Tensor& gate,
    const torch::Tensor& smooth) {
  QsaFusedArgs args{};
  CHECK(try_build_fast_1tile_quant_args(query,
                                        key,
                                        value,
                                        ids,
                                        visible,
                                        table,
                                        span,
                                        block_size,
                                        token_budget,
                                        pool_size,
                                        gate,
                                        smooth,
                                        args))
      << "qwen_qsa_pool_attention_quant called with unsupported geometry";
  const torch::DeviceGuard guard(query.device());
  const torch::Device device = query.device();
  torch::Tensor y_q =
      torch::empty({args.rows, static_cast<int64_t>(args.heads) * args.dim},
                   torch::TensorOptions().dtype(torch::kInt8).device(device));
  torch::Tensor y_scale = torch::empty(
      {args.rows},
      torch::TensorOptions().dtype(torch::kFloat32).device(device));
  cnrtQueue_t queue = torch_mlu::getCurMLUStream();
  launch_fast_1tile_quant(
      queue,
      args,
      y_q.data_ptr(),
      y_scale.data_ptr<float>(),
      smooth.defined() ? smooth.const_data_ptr<float>() : nullptr);
  return {y_q, y_scale};
}
}  // namespace xllm::kernel::mlu::bangc
