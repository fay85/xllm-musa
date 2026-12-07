/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once
#include <torch/torch.h>

#include <cstdint>
#include <vector>

namespace xllm::kernel::musa {

// Round 25: one-launch replacements for the paged-index small-op storms.
// The block_size=128 slot arithmetic (page = position / block,
// slot = position % block, flat row = page * block + slot) previously ran
// as ATen floor_divide / remainder / mul / add / index_select chains
// (token_cache.h slots(), paged_attention.h physical_slots()). Each entry
// point below computes the composed address per token in-kernel; the index
// math is pure int64 arithmetic and row payloads are copied bitwise, so the
// outputs are bit-exact with the ATen chains they replace.
//
// Invalid metadata never corrupts the cache: reads clamp the flat row into
// the cache (identity for valid pages), writes skip invalid rows entirely.
// Grid geometry is (rows, column blocks): every launch keeps at least the
// CTA count of the index op it replaces, so fusion cannot starve the GPU.

// Fused DeepseekV41TokenCache::commit. Row i lands in
// cache[table[rows[i]/block * block + rows[i] % block]] with values[i]
// copied bitwise; rows[i] is first divided by rows_ratio with
// torch::floor_divide semantics (the publish sites pass raw compressor
// starts and config ratio). The caller guarantees unique destinations.
void deepseek_v41_paged_scatter_commit(const torch::Tensor& cache,
                                       const torch::Tensor& table,
                                       const torch::Tensor& values,
                                       const torch::Tensor& rows,
                                       int64_t rows_ratio);

// Fused DeepseekV41TokenCache::gather / gather_visible. Output row r is
// cache[max(table[r / block], 0) * block + r % block] when r < limit and
// zero otherwise. The limit is the device-visible scalar when visible is
// defined (overriding committed), else the host committed bound. Replaces
// arange + slots + index_select + where.
torch::Tensor deepseek_v41_paged_gather(const torch::Tensor& cache,
                                        const torch::Tensor& table,
                                        int64_t committed,
                                        const torch::Tensor& visible,
                                        int64_t capacity);

// Fused non-static SWA ring read. Output row w is
// cache[max(table[((previous - window + w) / block) % columns], 0) * block +
// (previous - window + w) % block] when previous - window + w >= 0 and zero
// otherwise. Replaces ring_positions + physical_slots + index_select +
// where in one launch.
torch::Tensor deepseek_v41_paged_ring_read(const torch::Tensor& cache,
                                           const torch::Tensor& table,
                                           int64_t previous,
                                           int64_t window);

// Round 71/72: the eager verify chain previously built rows with two aten
// concats (cat({ring, current_kv}) then cat({rows, compressed})). This
// variant fills the combined [window | queries | compressed] buffer in one
// launch: the ring segment reproduces paged_ring_rows' page arithmetic
// verbatim and the tail segments are byte copies, so the output bytes and
// layout are identical to the concatenations. Round 72 vectorizes the copy
// engine (flat unit grid, 16-byte int4 units when aligned) so the tail
// moves at concat-class bandwidth instead of the R71 scalar rate.
torch::Tensor deepseek_v41_paged_ring_read_full(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t previous,
    int64_t window,
    const torch::Tensor& current,
    const std::optional<torch::Tensor>& compressed);

// Round 74 (XLLM_DSV41_VERIFY_DSA_BATCHED): pooled-output variant — the
// caller owns the destination [total, channels] slice; identical bytes.
void deepseek_v41_paged_ring_read_full_into(
    const torch::Tensor& cache,
    const torch::Tensor& table,
    int64_t previous,
    int64_t window,
    const torch::Tensor& current,
    const std::optional<torch::Tensor>& compressed,
    const torch::Tensor& output);

// Round 75 (XLLM_DSV41_RING_TAIL_BATCHED): multi-segment pooled variant —
// one launch fills every entry's [window | queries | compressed] slice of
// the caller-owned pooled rows tensor (the batched verify chain's ring
// reads, 8 requests per layer in one grid). Per-segment page arithmetic
// and copies are identical to read_full_into, so the pooled buffer is
// bitwise what the per-entry loop produces. Returns false (no launch)
// for shapes outside the fixed 32-segment descriptor array or with
// non-contiguous / mixed-dtype / mixed-width tables; the caller then
// falls back to the per-entry loop.
bool deepseek_v41_paged_ring_read_full_into_batched(
    const torch::Tensor& cache,
    const std::vector<torch::Tensor>& tables,
    const std::vector<int64_t>& previous,
    int64_t window,
    const std::vector<torch::Tensor>& current,
    const std::vector<torch::Tensor>& compressed,
    const torch::Tensor& output,
    const std::vector<int64_t>& row_bases);

// Round 30: fused torch::arange(count, int64) + scalar add. The compressor
// publish path previously launched the ATen arange fill plus a scalar-add
// kernel per 512-row tile (152 aranges per request in the tail-source
// write). Pure int64 arithmetic: out[i] = start + i, bit-identical by
// construction.
torch::Tensor deepseek_v41_starts_arange(int64_t count,
                                         int64_t start,
                                         const torch::TensorOptions& options);

}  // namespace xllm::kernel::musa
