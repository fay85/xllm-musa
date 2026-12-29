# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""MUSA kernel bindings used by the DSV4/DSV4.1 python_v2 model path.

Two carriers feed this module:

* native kernels registered on ``torch.ops.xllm_ops`` for everything that has a
  C++ implementation in the kernel library;
* Triton sources under ``ops/triton/deepseek_v41`` compiled at runtime for the
  operators that used to ship as offline MUBIN assets.

The W4A8 expert projections use the configured MUSA provider assets.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from xllm.python_v2.platforms.musa.ops.mate.deepseek_v41 import (
    w4a8_masked_gemm,
)
from xllm.python_v2.platforms.musa.ops.normalization import (
    rms_norm_quant_fp8_static,
)
from xllm.python_v2.platforms.musa.ops.triton.deepseek_v41 import (
    indexer_score,
)

__all__ = [
    "deepseek_v41_mhc_dot_sinkhorn_native",
    "deepseek_v41_paged_engram_hash_native",
    "deepseek_v41_bf16_add_fp32_inplace",
    "deepseek_v41_block32_qdq",
    "deepseek_v41_engram_gate",
    "deepseek_v41_engram_projection",
    "deepseek_v41_engram_cpu_lut_gather_2layers",
    "deepseek_v41_engram_cpu_lut_gather_2layers_start",
    "deepseek_v41_engram_cpu_lut_gather_layer_finish",
    "deepseek_v41_engram_cpu_lut_gather_cancel",
    "deepseek_v41_w6r_engram_tree_q6_refresh",
    "deepseek_v41_w6r_q6_replay_prepare",
    "deepseek_v41_engram_decode_prepare_async_start",
    "deepseek_v41_engram_decode_prepare_async_finish",
    "deepseek_v41_engram_decode_prepare_async_abort",
    "deepseek_v41_engram_wait_ready",
    "deepseek_v41_gate_topk",
    "deepseek_v41_gate_topk3_wmma",
    "deepseek_v41_gate_topk6_wmma",
    "deepseek_v41_index_projection",
    "deepseek_v41_indexer_candidates_native",
    "deepseek_v41_indexer_score",
    "deepseek_v41_verify_score",
    "deepseek_v41_indexer_select",
    "deepseek_v41_indexer_select_bf16",
    "deepseek_v41_draft_init_mhc_hidden_pre",
    "deepseek_v41_mate_sparse_attention",
    "deepseek_v41_mate_sparse_attention_prepared",
    "deepseek_v41_mhc_bf16_rms_meta",
    "deepseek_v41_mhc_prenorm_meta",
    "deepseek_v41_mhc_post_fast",
    "deepseek_v41_mhc_pre_norm",
    "deepseek_v41_mhc_post_norm",
    "deepseek_v41_mhc_prenorm_native",
    "deepseek_v41_pack_gather_fp8",
    "deepseek_v41_paged_gather",
    "deepseek_v41_paged_ring_read",
    "deepseek_v41_paged_scatter_commit",
    "deepseek_v41_pair_pool",
    "deepseek_v41_pair_pool_unified_q6_norm",
    "deepseek_v41_qkv_norm_rope",
    "deepseek_v41_query_tail_inplace",
    "deepseek_v41_rope_fp4_quant",
    "deepseek_v41_rope_table",
    "deepseek_v41_rope_table_qdq",
    "deepseek_v41_rope_table_qdq_inplace",
    "deepseek_v41_output_rope_qdq_transpose_bf16",
    "deepseek_v41_rope_tail64_inplace",
    "deepseek_v41_transpose_block32_qdq",
    "deepseek_v41_scatter_prefill_cache_native",
    "deepseek_v41_scatter_small_cache_native",
    "deepseek_v41_scatter_wide_prefill_cache_native",
    "deepseek_v41_shared_wmma",
    "deepseek_v41_swa_decode_read",
    "deepseek_v41_swa_draft_read",
    "deepseek_v41_swa_draft_read_batched",
    "deepseek_v41_swa_packed_late_commit",
    "deepseek_v41_swa_packed_late_read",
    "deepseek_v41_swa_prefill_sparse_picks",
    "deepseek_v41_swa_verify_read",
    "deepseek_v41_swa_verify_read_batched",
    "deepseek_v41_swa_verify_read_tree",
    "deepseek_v41_swa_verify_read_tree_paged",
    "deepseek_v41_swa_verify_refresh_tree",
    "deepseek_v41_w4a8_combine",
    "deepseek_v41_w4a8_dispatch",
    "deepseek_v41_w4a8_masked_gemm",
    "deepseek_v41_w4a8_prewarm_const_scale",
    "deepseek_v41_w4a8_masked_gemm_swiglu_fp8",
    "deepseek_v41_sqmma_indexer_score_paged",
    "deepseek_v41_w6m_indexer_score_paged_cand_bf16",
    "deepseek_v41_w8o_tree_2b_fix_idx_scores",
    "deepseek_v41_local_argmax_pack_bf16",
    "deepseek_v41_dspark_markov_local_pack_argmax",
    "deepseek_v41_dspark_reduce_tp_argmax_packed",
    "deepseek_v41_w8o_dspark_markov_local_pack_top2",
    "deepseek_v41_w8o_dspark_reduce_tp_top2_packed",
    "deepseek_v41_w8t_dspark_reduce_tp_top2_depth1",
    "deepseek_v41_w8t_dspark_markov_local_pack_argmax_sel",
    "deepseek_v41_w6j_batched_paged_scatter_2caches",
    "deepseek_v41_w6j_unified_graph_commit",
    "deepseek_v41_w6s_draft_kv_norm_rope_qdq_scatter_3L",
    "deepseek_v41_prefill_ragged_experts",
    "deepseek_v41_prefill_ragged_metadata_begin",
    "deepseek_v41_prefill_ragged_metadata_finish",
    "deepseek_v41_prefill_ragged_experts_prepared",
    "deepseek_v4_gate_bf16_fp32",
    "deepseek_v4_hc_post",
    "deepseek_v4_hc_pre_combine",
    "deepseek_v4_hc_pre_metadata",
    "deepseek_v4_scatter_cache",
    "deepseek_v4_shared_swiglu",
    "deepseek_v4_shared_swiglu_pair",
    "deepseek_v41_w4a8_swiglu_quant",
    "deepseek_v41_w4a8_prewarm_zero_ids",
    "deepseek_v41_w4a8_forward_raw_ragged_decode",
    "deepseek_v41_fp4_per_token_quant_fp8",
    "deepseek_v41_fp4_pack_gather_fp8",
    "deepseek_v41_fp4_pack_gather_fp8_gate_u8",
    "deepseek_v41_fp4_unpack_gate_from_packed_u8",
    "deepseek_v41_fp4_dispatch",
    "deepseek_v41_fp4_swiglu_quant_masked",
    "deepseek_v41_fp4_v2_masked_gu_swiglu",
    "deepseek_v41_fp4_v2_masked_dn",
    "deepseek_v41_fp4_v2_warmup",
    "deepseek_v41_fp4_v2_available",
    "deepseek_v41_fp4_masked_gemm",
    "deepseek_v41_fp4_ragged_gemm",
    "deepseek_v41_fp4_forward_raw_decode",
    "deepseek_v41_fp4_forward_prefill_auto",
    "deepseek_v41_local_penalty_topk_bf16",
    "deepseek_v41_merge_topk_topp_sample",
    "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16",
    "deepseek_v41_mk_swiglu_rowwise_fp8_pad16",
    "deepseek_v41_mk_out_rope_transpose_bf16_pad16",
    "deepseek_v41_mk_grouped_transpose_rowwise_fp8_pad16",
    "deepseek_v41_mk_u8_to_bf16_norm_lut",
    "deepseek_v41_vit_add_bias_rmsnorm_inplace",
    "deepseek_v41_mk_vit_add_rmsnorm_inplace",
    "deepseek_v41_w9q_sqmma_qb_rope_m16",
    "deepseek_v41_w9s_sqmma_idx_qb_bf16",
    "deepseek_v41_w9t_sqmma_qkva_norm_rope_bf16",
    "deepseek_v41_w9t_sqmma_woa_bf16",
    "deepseek_v41_w9t_sqmma_ob_bf16",
    "deepseek_v41_prefill_pack_fp8_gate_u8",
    "deepseek_v41_prefill_unpack_fp8_gate_u8",
    "deepseek_v41_w5u_wmma_bf16_gemm",
    "deepseek_v41_w6t_wctx_stage_inputs",
    "deepseek_v41_dspark_assemble_tree_step",
    "deepseek_v41_tree_2b_greedy_verify",
    "deepseek_v41_sparse_rejection_verify",
    "deepseek_v41_sparse_tree_2b_rejection_verify",
    "deepseek_v41_local_topk_temp_bf16_out",
    "deepseek_v41_penalty_table_init_slots",
    "deepseek_v41_local_penalty_topk_table_bf16_out",
    "deepseek_v41_penalty_table_update_accepted",
    "deepseek_v41_sample_verify_pack_params",
    "deepseek_v41_merge_topk_topp_sample_philox_out",
    "deepseek_v41_sparse_tree_2b_rejection_verify_philox_out",
    "deepseek_v41_apply_tree_2b_emb_copy",
    "rms_norm_quant_fp8_static",
]


def deepseek_v41_bf16_add_fp32_inplace(dst: torch.Tensor, addend: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_bf16_add_fp32_inplace(dst, addend)


def deepseek_v41_block32_qdq(input: torch.Tensor) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_block32_qdq(input)


def deepseek_v41_engram_projection(embedding: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_engram_projection(embedding, weight, scale)


def deepseek_v41_engram_gate(
    input: torch.Tensor, kv: torch.Tensor, qw: torch.Tensor, kw: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_engram_gate(input, kv, qw, kw, mask)


def deepseek_v41_engram_cpu_lut_gather_2layers(
    hashes: torch.Tensor,
    weight0: torch.Tensor,
    scales0: torch.Tensor,
    row_start0: int,
    weight1: torch.Tensor,
    scales1: torch.Tensor,
    row_start1: int,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_engram_cpu_lut_gather_2layers(
        hashes, weight0, scales0, row_start0, weight1, scales1, row_start1, out0, out1
    )


def deepseek_v41_engram_cpu_lut_gather_2layers_start(
    hashes: torch.Tensor,
    weight0: torch.Tensor,
    scales0: torch.Tensor,
    row_start0: int,
    weight1: torch.Tensor,
    scales1: torch.Tensor,
    row_start1: int,
) -> int:
    return int(
        torch.ops.xllm_ops.deepseek_v41_engram_cpu_lut_gather_2layers_start(
            hashes, weight0, scales0, row_start0, weight1, scales1, row_start1
        )
    )


def deepseek_v41_engram_cpu_lut_gather_layer_finish(handle: int, layer_idx: int, out: torch.Tensor) -> None:
    torch.ops.xllm_ops.deepseek_v41_engram_cpu_lut_gather_layer_finish(handle, layer_idx, out)


def deepseek_v41_engram_cpu_lut_gather_cancel(handle: int) -> None:
    torch.ops.xllm_ops.deepseek_v41_engram_cpu_lut_gather_cancel(handle)


def deepseek_v41_w6r_engram_tree_q6_refresh(
    ids: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    lookback: torch.Tensor | None,
    lookback_positions: torch.Tensor | None,
    pad_id: int,
    head_start: int,
    page_size: int,
    weight0: torch.Tensor,
    scales0: torch.Tensor,
    row_start0: int,
    weight1: torch.Tensor,
    scales1: torch.Tensor,
    row_start1: int,
    hashes: torch.Tensor,
    active: torch.Tensor,
    mapped: torch.Tensor,
    slots: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w6r_engram_tree_q6_refresh(
        ids,
        positions,
        table,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        lookback,
        lookback_positions,
        pad_id,
        head_start,
        page_size,
        weight0,
        scales0,
        row_start0,
        weight1,
        scales1,
        row_start1,
        hashes,
        active,
        mapped,
        slots,
        out0,
        out1,
    )


def deepseek_v41_w6r_q6_replay_prepare(
    ids: torch.Tensor,
    dst_tokens: torch.Tensor,
    positions: torch.Tensor,
    dst_positions: torch.Tensor,
    src_swa_table: torch.Tensor,
    dst_swa_table: torch.Tensor,
    prev_swa_cols: int,
    src_c1_table: torch.Tensor | None,
    dst_c1_table: torch.Tensor | None,
    prev_c1_cols: int,
    src_c2_table: torch.Tensor | None,
    dst_c2_table: torch.Tensor | None,
    prev_c2_cols: int,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    lookback: torch.Tensor | None,
    lookback_positions: torch.Tensor | None,
    pad_id: int,
    head_start: int,
    page_size: int,
    weight0: torch.Tensor,
    scales0: torch.Tensor,
    row_start0: int,
    weight1: torch.Tensor,
    scales1: torch.Tensor,
    row_start1: int,
    hashes: torch.Tensor,
    active: torch.Tensor,
    mapped: torch.Tensor,
    slots: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    fuse_branch_a_history: bool = False,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w6r_q6_replay_prepare(
        ids,
        dst_tokens,
        positions,
        dst_positions,
        src_swa_table,
        dst_swa_table,
        prev_swa_cols,
        src_c1_table,
        dst_c1_table,
        prev_c1_cols,
        src_c2_table,
        dst_c2_table,
        prev_c2_cols,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        lookback,
        lookback_positions,
        pad_id,
        head_start,
        page_size,
        weight0,
        scales0,
        row_start0,
        weight1,
        scales1,
        row_start1,
        hashes,
        active,
        mapped,
        slots,
        out0,
        out1,
        fuse_branch_a_history,
    )


def deepseek_v41_engram_decode_prepare_async_start(
    ids: torch.Tensor,
    dst_tokens: torch.Tensor,
    positions: torch.Tensor,
    dst_positions: torch.Tensor,
    src_swa_table: torch.Tensor,
    dst_swa_table: torch.Tensor,
    prev_swa_cols: int,
    src_comp0_table: torch.Tensor | None,
    dst_comp0_table: torch.Tensor | None,
    prev_comp0_cols: int,
    src_comp1_table: torch.Tensor | None,
    dst_comp1_table: torch.Tensor | None,
    prev_comp1_cols: int,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    lookback: torch.Tensor | None,
    lookback_positions: torch.Tensor | None,
    pad_id: int,
    head_start: int,
    page_size: int,
    hashes: torch.Tensor,
    active: torch.Tensor,
    mapped: torch.Tensor,
    slots: torch.Tensor,
    expected_seq: torch.Tensor,
    fuse_branch_a_history: bool = False,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_engram_decode_prepare_async_start(
        ids,
        dst_tokens,
        positions,
        dst_positions,
        src_swa_table,
        dst_swa_table,
        prev_swa_cols,
        src_comp0_table,
        dst_comp0_table,
        prev_comp0_cols,
        src_comp1_table,
        dst_comp1_table,
        prev_comp1_cols,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        lookback,
        lookback_positions,
        pad_id,
        head_start,
        page_size,
        hashes,
        active,
        mapped,
        slots,
        expected_seq,
        fuse_branch_a_history,
    )


def deepseek_v41_engram_decode_prepare_async_finish(
    weight0: torch.Tensor,
    scales0: torch.Tensor,
    row_start0: int,
    weight1: torch.Tensor,
    scales1: torch.Tensor,
    row_start1: int,
    out0: torch.Tensor,
    out1: torch.Tensor,
    ready_flags: torch.Tensor,
    enable_decode_parallel: bool = False,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_engram_decode_prepare_async_finish(
        weight0,
        scales0,
        row_start0,
        weight1,
        scales1,
        row_start1,
        out0,
        out1,
        ready_flags,
        enable_decode_parallel,
    )


def deepseek_v41_engram_decode_prepare_async_abort(expected_seq: torch.Tensor) -> None:
    torch.ops.xllm_ops.deepseek_v41_engram_decode_prepare_async_abort(expected_seq)


def deepseek_v41_engram_wait_ready(
    ready_flags: torch.Tensor,
    expected_seq: torch.Tensor,
    layer_idx: int,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_engram_wait_ready(ready_flags, expected_seq, layer_idx)


def deepseek_v41_gate_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    topk: int,
    normalize: bool,
    scale: float,
    vision_bias: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_gate_topk(
        logits, bias, topk, normalize, scale, vision_bias, input_ids, image_token_id
    )


def deepseek_v41_gate_topk3_wmma(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    vision_bias: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
    normalize: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_gate_topk3_wmma(
        hidden, weight, bias, vision_bias, input_ids, image_token_id, normalize, scale
    )


def deepseek_v41_gate_topk6_wmma(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    vision_bias: torch.Tensor,
    input_ids: torch.Tensor,
    image_token_id: int,
    normalize: bool,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_gate_topk6_wmma(
        hidden, weight, bias, vision_bias, input_ids, image_token_id, normalize, scale
    )


def deepseek_v41_indexer_candidates_native(
    scores: torch.Tensor,
    visible: torch.Tensor,
    topk_blocks: int,
    block_size: int,
    pos_ratio: int = 0,
) -> torch.Tensor:
    if pos_ratio > 0:
        return torch.ops.xllm_ops.deepseek_v41_indexer_candidates_native(
            scores, visible, topk_blocks, block_size, pos_ratio
        )
    return torch.ops.xllm_ops.deepseek_v41_indexer_candidates_native(scores, visible, topk_blocks, block_size)


def deepseek_v41_index_projection(hidden: torch.Tensor, weight: torch.Tensor, use_gemv: bool) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_index_projection(hidden, weight, use_gemv)


def deepseek_v41_indexer_score(
    query: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    committed: int,
    ratio: int = 1,
    visible_prepared: torch.Tensor | None = None,
) -> torch.Tensor:
    """Use the packaged FP8 scorer for wide prefill tiles with prepared visibility."""
    aot_directory = os.getenv("XLLM_DSV41_INDEXER_AOT_DIR")
    if (
        query.size(0) > 64
        and visible_prepared is not None
        and hasattr(torch.ops.xllm_ops, "deepseek_v41_indexer_score")
        and (query.device.type == "musa" or bool(aot_directory))
    ):
        return torch.ops.xllm_ops.deepseek_v41_indexer_score(
            query, keys, weights, positions, committed, ratio, aot_directory or "", visible_prepared
        )
    return indexer_score(query, keys, weights, positions, committed, ratio, visible_prepared)


def deepseek_v41_verify_score(
    query: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    committed: int,
    ratio: int,
    visible: torch.Tensor,
) -> torch.Tensor:
    """Match the fast decode scorer's single BF16 rounding after reduction."""
    if 0 < query.size(0) <= 6:
        return indexer_score(query, keys, weights, positions, committed, ratio, visible, fp32_accum=True)
    return deepseek_v41_indexer_score(query, keys, weights, positions, committed, ratio, visible)


def deepseek_v41_indexer_select(
    scores: torch.Tensor,
    visible: torch.Tensor,
    topk: int,
    candidates: torch.Tensor | None = None,
    pos_ratio: int = 0,
) -> torch.Tensor:
    """Radix top-k over indexer scores using the in-tree native kernel."""
    if pos_ratio > 0:
        return torch.ops.xllm_ops.deepseek_v41_indexer_select_native(scores, visible, topk, candidates, pos_ratio)
    return torch.ops.xllm_ops.deepseek_v41_indexer_select_native(scores, visible, topk, candidates)


def deepseek_v41_indexer_select_bf16(
    scores: torch.Tensor,
    visible: torch.Tensor,
    topk: int,
    candidates: torch.Tensor | None = None,
    pos_ratio: int = 0,
) -> torch.Tensor:
    """Radix top-k for BF16-rounded FP32 scores, skipping lower-16-bit refinement."""
    if scores.device.type == "musa" and hasattr(torch.ops.xllm_ops, "deepseek_v41_indexer_select_bf16_native"):
        if pos_ratio > 0:
            return torch.ops.xllm_ops.deepseek_v41_indexer_select_bf16_native(
                scores, visible, topk, candidates, pos_ratio
            )
        return torch.ops.xllm_ops.deepseek_v41_indexer_select_bf16_native(scores, visible, topk, candidates)
    if pos_ratio > 0:
        return deepseek_v41_indexer_select(scores, visible, topk, candidates, pos_ratio)
    return deepseek_v41_indexer_select(scores, visible, topk, candidates)


def deepseek_v41_draft_init_mhc_hidden_pre(hidden_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_draft_init_mhc_hidden_pre(hidden_2d)


def deepseek_v41_mate_sparse_attention(
    query: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sink: torch.Tensor, scale: float, library_path: str
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_mate_sparse_attention(query, kv, indices, sink, scale, library_path)


def deepseek_v41_mate_sparse_attention_prepared(
    query: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, sink: torch.Tensor, scale: float, library_path: str
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_mate_sparse_attention_prepared(query, kv, indices, sink, scale, library_path)


def deepseek_v41_paged_engram_hash_native(
    ids: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    block_size: int,
    start: int,
    lookback: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """In-tree Engram page hash; replaces the exported MUBIN artifact."""
    return torch.ops.xllm_ops.deepseek_v41_paged_engram_hash_native(
        ids,
        positions,
        table,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        pad_id,
        block_size,
        start,
        lookback,
    )


def deepseek_v41_mhc_dot_sinkhorn_native(
    residual_flat: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """In-tree decode mHC dot + Sinkhorn; replaces the exported MUBIN artifact."""
    return torch.ops.xllm_ops.deepseek_v41_mhc_dot_sinkhorn_native(
        residual_flat, fn, scale, base, norm_eps, sinkhorn_iters, sinkhorn_eps
    )


def deepseek_v41_mhc_pre_norm(
    residual: torch.Tensor, pre: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_mhc_pre_norm(residual, pre, weight, eps)


def deepseek_v41_mhc_post_norm(
    value: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    pre: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_mhc_post_norm(value, residual, post, comb, pre, weight, eps)


def deepseek_v41_mhc_post_fast(
    value: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_mhc_post_fast(value, residual, post, comb)


def deepseek_v41_mhc_prenorm_meta(
    residual_flat: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    directory: str,
    norm_eps: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_mhc_prenorm_meta(
        residual_flat, weight, scale, base, directory, norm_eps, sinkhorn_iters, sinkhorn_eps
    )


def deepseek_v41_mhc_bf16_rms_meta(
    residual_flat: torch.Tensor,
    raw_mixes: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm_eps: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_mhc_bf16_rms_meta(
        residual_flat, raw_mixes, scale, base, norm_eps, sinkhorn_iters, sinkhorn_eps
    )


def deepseek_v41_mhc_prenorm_native(
    residual_flat: torch.Tensor,
    fn_bf16_pad32: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    sinkhorn_iters: int,
    sinkhorn_eps: float,
    splits: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """In-tree WMMA mHC prenorm meta; replaces the exported MATE library."""
    return torch.ops.xllm_ops.deepseek_v41_mhc_prenorm_native(
        residual_flat, fn_bf16_pad32, hc_scale, hc_base, norm_eps, sinkhorn_iters, sinkhorn_eps, splits
    )


def deepseek_v41_pack_gather_fp8(input: torch.Tensor, input_scale: float) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_pack_gather_fp8(input, input_scale)


def deepseek_v41_paged_gather(
    cache: torch.Tensor, table: torch.Tensor, committed: int, visible: torch.Tensor, capacity: int
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_paged_gather(cache, table, committed, visible, capacity)


def deepseek_v41_paged_ring_read(cache: torch.Tensor, table: torch.Tensor, previous: int, window: int) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_paged_ring_read(cache, table, previous, window)


def deepseek_v41_paged_scatter_commit(
    cache: torch.Tensor, table: torch.Tensor, values: torch.Tensor, rows: torch.Tensor, rows_ratio: int
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_paged_scatter_commit(cache, table, values, rows, rows_ratio)


def deepseek_v41_pair_pool(
    values: torch.Tensor,
    scores: torch.Tensor,
    table: torch.Tensor,
    value_state: torch.Tensor,
    score_state: torch.Tensor,
    start: int,
    block_size: int,
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_pair_pool(values, scores, table, value_state, score_state, start, block_size)


def deepseek_v41_pair_pool_unified_q6_norm(
    projected: torch.Tensor,
    positions: torch.Tensor,
    tables: torch.Tensor,
    value_state: torch.Tensor,
    score_state: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_pair_pool_unified_q6_norm(
        projected, positions, tables, value_state, score_state, norm_weight, norm_eps, page_size
    )


def deepseek_v41_qkv_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_qkv_norm_rope(qkv, q_weight, kv_weight, positions, table, eps)


def deepseek_v41_query_tail_inplace(query: torch.Tensor, positions: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_query_tail_inplace(query, positions, table)


def deepseek_v41_rope_fp4_quant(
    input: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, group_size: int, e4m3_scale: bool
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_rope_fp4_quant(input, positions, table, group_size, e4m3_scale)


def deepseek_v41_rope_table(
    input: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, inverse: bool
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_rope_table(input, positions, table, inverse)


def deepseek_v41_rope_table_qdq(
    input: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, inverse: bool
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_rope_table_qdq(input, positions, table, inverse)


def deepseek_v41_rope_table_qdq_inplace(
    input: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, inverse: bool
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_rope_table_qdq_inplace(input, positions, table, inverse)


def deepseek_v41_output_rope_qdq_transpose_bf16(
    input: torch.Tensor, positions: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_output_rope_qdq_transpose_bf16(input, positions, table)


def deepseek_v41_transpose_block32_qdq(input: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_transpose_block32_qdq(input)


def deepseek_v41_rope_tail64_inplace(
    data: torch.Tensor, positions: torch.Tensor, table: torch.Tensor, inverse: bool
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_rope_tail64_inplace(data, positions, table, inverse)


def deepseek_v41_scatter_prefill_cache_native(
    cache: torch.Tensor, slots: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_scatter_prefill_cache_native(cache, slots, values)


def deepseek_v41_scatter_small_cache_native(
    cache: torch.Tensor, slots: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_scatter_small_cache_native(cache, slots, values)


def deepseek_v41_scatter_wide_prefill_cache_native(
    cache: torch.Tensor, table: torch.Tensor, start_position: int, values: torch.Tensor
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_scatter_wide_prefill_cache_native(cache, table, start_position, values)


def deepseek_v41_shared_wmma(
    hidden: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, limit: float
) -> torch.Tensor:
    mid = torch.ops.xllm_ops.deepseek_v41_shared_w13_wmma(hidden, w13, limit)
    return torch.ops.xllm_ops.deepseek_v41_shared_w2_wmma(mid, w2)


def deepseek_v41_swa_decode_read(
    cache: torch.Tensor,
    current_kv: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    compressed: torch.Tensor | None,
    extra: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_swa_decode_read(
        cache, current_kv, table, positions, window, compressed, extra
    )


def deepseek_v41_swa_draft_read(
    cache: torch.Tensor, current_kv: torch.Tensor, table: torch.Tensor, previous_context: torch.Tensor, window: int
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_swa_draft_read(cache, current_kv, table, previous_context, window)


def deepseek_v41_swa_draft_read_batched(
    cache: torch.Tensor, current_kv: torch.Tensor, table: torch.Tensor, previous_context: torch.Tensor, window: int
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_swa_draft_read_batched(cache, current_kv, table, previous_context, window)


def deepseek_v41_swa_packed_late_read(
    cache: torch.Tensor,
    current_kv: torch.Tensor,
    swa_table: torch.Tensor,
    t_starts: Sequence[int],
    t_lens: Sequence[int],
    kv_lens: Sequence[int],
    w_floors: Sequence[int],
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_swa_packed_late_read(
        cache, current_kv, swa_table, list(t_starts), list(t_lens), list(kv_lens), list(w_floors), window
    )


def deepseek_v41_swa_packed_late_commit(
    cache: torch.Tensor,
    current_kv: torch.Tensor,
    swa_table: torch.Tensor,
    t_starts: Sequence[int],
    t_lens: Sequence[int],
    kv_lens: Sequence[int],
) -> None:
    torch.ops.xllm_ops.deepseek_v41_swa_packed_late_commit(
        cache, current_kv, swa_table, list(t_starts), list(t_lens), list(kv_lens)
    )


def deepseek_v41_swa_prefill_sparse_picks(
    positions: torch.Tensor,
    extra: torch.Tensor | None,
    previous: int,
    floor: int,
    window: int,
    compressed_start: int,
    compressed_rows: int,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_swa_prefill_sparse_picks(
        positions, extra, previous, floor, window, compressed_start, compressed_rows
    )


def deepseek_v41_swa_verify_read(
    cache: torch.Tensor,
    current_kv: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    compressed: torch.Tensor | None,
    extra: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_swa_verify_read(
        cache, current_kv, table, positions, window, compressed, extra
    )


def deepseek_v41_swa_verify_read_batched(
    cache: torch.Tensor,
    current_kv: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    compressed_views: list[torch.Tensor],
    extra_batched: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_swa_verify_read_batched(
        cache, current_kv, table, positions, window, compressed_views, extra_batched
    )


def deepseek_v41_swa_verify_read_tree(
    cache: torch.Tensor,
    current_kv: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    compressed_views: list[torch.Tensor],
    extra_batched: torch.Tensor | None,
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_swa_verify_read_tree(
        cache, current_kv, table, positions, window, compressed_views, extra_batched
    )


def deepseek_v41_swa_verify_refresh_tree(
    cache: torch.Tensor,
    current_kv: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    packed_rows: torch.Tensor,
    fuse_branch_a_scatter: bool = False,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_swa_verify_refresh_tree(
        cache, current_kv, table, positions, window, packed_rows, fuse_branch_a_scatter
    )


def deepseek_v41_swa_verify_read_tree_paged(
    swa_cache: torch.Tensor,
    current_kv: torch.Tensor,
    swa_table: torch.Tensor,
    positions: torch.Tensor,
    window: int,
    comp_cache: torch.Tensor | None = None,
    comp_table: torch.Tensor | None = None,
    tail_keys: torch.Tensor | None = None,
    side_slots: torch.Tensor | None = None,
    extra_picks: torch.Tensor | None = None,
    ratio: int = 0,
    committed: int = 0,
    fuse_branch_a_scatter: bool = False,
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_swa_verify_read_tree_paged(
        swa_cache,
        current_kv,
        swa_table,
        positions,
        window,
        comp_cache,
        comp_table,
        tail_keys,
        side_slots,
        extra_picks,
        ratio,
        committed,
        fuse_branch_a_scatter,
    )


def deepseek_v41_w4a8_dispatch(
    hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    first_expert: int,
    local_experts: int,
    input_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_w4a8_dispatch(hidden, expert_ids, first_expert, local_experts, input_scale)


_OP_ARITY_CACHE: dict[str, int | None] = {}


def _op_schema_arity(op_name: str) -> int | None:
    if op_name in _OP_ARITY_CACHE:
        return _OP_ARITY_CACHE[op_name]
    get_schemas = getattr(torch._C, "_jit_get_schemas_for_operator", None)
    arity: int | None = None
    if get_schemas is not None:
        try:
            schemas = get_schemas(f"xllm_ops::{op_name}")
        except RuntimeError:
            schemas = ()
        if schemas:
            arity = len(schemas[0].arguments)
    _OP_ARITY_CACHE[op_name] = arity
    return arity


def deepseek_v41_prefill_ragged_experts(
    hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    first_expert: int,
    input_scale: float,
    activation_scale: float,
    limit: float,
    provider_directory: str,
    output_bf16: bool,
    output_row_align: int = 1,
) -> torch.Tensor:
    arity = _op_schema_arity("deepseek_v41_prefill_ragged_experts")
    if arity == 13:
        if output_row_align != 1:
            raise RuntimeError(
                "output_row_align > 1 requires !1394 kernel ABI (14-arg deepseek_v41_prefill_ragged_experts)"
            )
        return torch.ops.xllm_ops.deepseek_v41_prefill_ragged_experts(
            hidden,
            expert_ids,
            route_weights,
            gate_up,
            gate_up_scale,
            down,
            down_scale,
            first_expert,
            input_scale,
            activation_scale,
            limit,
            provider_directory,
            output_bf16,
        )
    return torch.ops.xllm_ops.deepseek_v41_prefill_ragged_experts(
        hidden,
        expert_ids,
        route_weights,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        first_expert,
        input_scale,
        activation_scale,
        limit,
        provider_directory,
        output_bf16,
        output_row_align,
    )


def deepseek_v41_prefill_ragged_metadata_begin(
    expert_ids: torch.Tensor,
    first_expert: int,
    local_experts: int,
    width: int,
    inner: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    return torch.ops.xllm_ops.deepseek_v41_prefill_ragged_metadata_begin(
        expert_ids, first_expert, local_experts, width, inner
    )


def deepseek_v41_prefill_ragged_metadata_finish(handle: int) -> int:
    return int(torch.ops.xllm_ops.deepseek_v41_prefill_ragged_metadata_finish(handle))


def deepseek_v41_prefill_ragged_experts_prepared(
    hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    gate_up: torch.Tensor,
    gate_up_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    first_expert: int,
    input_scale: float,
    activation_scale: float,
    limit: float,
    provider_directory: str,
    output_bf16: bool,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    links: torch.Tensor,
    precomputed_total: int,
    output_row_align: int = 1,
) -> torch.Tensor:
    arity = _op_schema_arity("deepseek_v41_prefill_ragged_experts_prepared")
    if arity == 17:
        if output_row_align != 1:
            raise RuntimeError(
                "output_row_align > 1 requires !1394 kernel ABI (18-arg deepseek_v41_prefill_ragged_experts_prepared)"
            )
        return torch.ops.xllm_ops.deepseek_v41_prefill_ragged_experts_prepared(
            hidden,
            expert_ids,
            route_weights,
            gate_up,
            gate_up_scale,
            down,
            down_scale,
            first_expert,
            input_scale,
            activation_scale,
            limit,
            provider_directory,
            output_bf16,
            counts,
            offsets,
            links,
            precomputed_total,
        )
    return torch.ops.xllm_ops.deepseek_v41_prefill_ragged_experts_prepared(
        hidden,
        expert_ids,
        route_weights,
        gate_up,
        gate_up_scale,
        down,
        down_scale,
        first_expert,
        input_scale,
        activation_scale,
        limit,
        provider_directory,
        output_bf16,
        counts,
        offsets,
        links,
        precomputed_total,
        output_row_align,
    )


def deepseek_v41_w4a8_combine(
    expert_output: torch.Tensor,
    expert_ids: torch.Tensor,
    route_rows: torch.Tensor,
    route_weights: torch.Tensor,
    first_expert: int,
    output_bf16: bool,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_w4a8_combine(
        expert_output, expert_ids, route_rows, route_weights, first_expert, output_bf16
    )


def deepseek_v41_w4a8_masked_gemm(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    return w4a8_masked_gemm(input, input_scale, weight, weight_scale, counts)


def deepseek_v4_gate_bf16_fp32(
    input: torch.Tensor, weight: torch.Tensor, output: torch.Tensor | None, uri: str
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v4_gate_bf16_fp32(input, weight, output, uri)


def deepseek_v4_hc_post(
    hidden: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor, output: torch.Tensor | None
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v4_hc_post(hidden, residual, post, comb, output)


def deepseek_v4_hc_pre_combine(x_hc: torch.Tensor, pre: torch.Tensor, output: torch.Tensor | None) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v4_hc_pre_combine(x_hc, pre, output)


def deepseek_v4_hc_pre_metadata(
    mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, hc_mult: int, sinkhorn_iters: int, eps: float
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v4_hc_pre_metadata(mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, eps)


def deepseek_v4_scatter_cache(cache: torch.Tensor, slot_ids: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v4_scatter_cache(cache, slot_ids, values)


def deepseek_v4_shared_swiglu(input: torch.Tensor, swiglu_limit: float, output: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v4_shared_swiglu(input, swiglu_limit, output)


def deepseek_v4_shared_swiglu_pair(
    gate: torch.Tensor, up: torch.Tensor, swiglu_limit: float, output: torch.Tensor
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v4_shared_swiglu_pair(gate, up, swiglu_limit, output)


def deepseek_v41_w4a8_swiglu_quant(
    gate_up: torch.Tensor, counts: torch.Tensor, limit: float, static_scale: float, valid_prefix: bool
) -> tuple[torch.Tensor, ...]:
    return torch.ops.xllm_ops.deepseek_v41_w4a8_swiglu_quant(gate_up, counts, limit, static_scale, valid_prefix)


def deepseek_v41_w4a8_prewarm_const_scale(device_anchor: torch.Tensor, scale_val: float) -> None:
    torch.ops.xllm_ops.deepseek_v41_w4a8_prewarm_const_scale(device_anchor, scale_val)


def deepseek_v41_w4a8_prewarm_zero_ids(device_anchor: torch.Tensor) -> None:
    torch.ops.xllm_ops.deepseek_v41_w4a8_prewarm_zero_ids(device_anchor)


def deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(
    x_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(x_bf16)


def deepseek_v41_mk_swiglu_rowwise_fp8_pad16(
    gate_up_bf16: torch.Tensor,
    valid_rows: int,
    limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_mk_swiglu_rowwise_fp8_pad16(gate_up_bf16, valid_rows, limit)


def deepseek_v41_mk_out_rope_transpose_bf16_pad16(
    attention: torch.Tensor,
    positions: torch.Tensor,
    table: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_mk_out_rope_transpose_bf16_pad16(attention, positions, table)


def deepseek_v41_mk_grouped_transpose_rowwise_fp8_pad16(
    low_grouped: torch.Tensor,
    valid_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_mk_grouped_transpose_rowwise_fp8_pad16(low_grouped, valid_rows)


def deepseek_v41_mk_u8_to_bf16_norm_lut(u8_gpu: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_mk_u8_to_bf16_norm_lut(u8_gpu)


def deepseek_v41_w4a8_forward_raw_ragged_decode(
    input: torch.Tensor,
    expert_ids: torch.Tensor,
    gate_up: torch.Tensor,
    gate_scale: torch.Tensor,
    down: torch.Tensor,
    down_scale: torch.Tensor,
    first_expert: int,
    input_scale: float,
    activation_scale: float,
    limit: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    down_raw, route_rows, mapped_ids, first_e = torch.ops.xllm_ops.deepseek_v41_w4a8_forward_raw_ragged_decode(
        input,
        expert_ids,
        gate_up,
        gate_scale,
        down,
        down_scale,
        first_expert,
        input_scale,
        activation_scale,
        limit,
    )
    return down_raw, route_rows, mapped_ids, int(first_e)


def deepseek_v41_fp4_per_token_quant_fp8(input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_fp4_per_token_quant_fp8(input)


def deepseek_v41_fp4_pack_gather_fp8(input: torch.Tensor) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_fp4_pack_gather_fp8(input)


def deepseek_v41_fp4_pack_gather_fp8_gate_u8(
    input: torch.Tensor,
    route_weights: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_fp4_pack_gather_fp8_gate_u8(input, route_weights, expert_ids)


def deepseek_v41_fp4_unpack_gate_from_packed_u8(
    packed_all: torch.Tensor,
    hidden: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_fp4_unpack_gate_from_packed_u8(packed_all, hidden, topk)


def deepseek_v41_fp4_dispatch(
    input: torch.Tensor,
    expert_ids: torch.Tensor,
    first_expert: int,
    local_experts: int,
    cap_align: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_fp4_dispatch(input, expert_ids, first_expert, local_experts, cap_align)


def deepseek_v41_fp4_swiglu_quant_masked(
    gate_up: torch.Tensor,
    counts: torch.Tensor,
    limit: float,
    blk8_interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_fp4_swiglu_quant_masked(gate_up, counts, limit, blk8_interleaved)


def deepseek_v41_fp4_v2_masked_gu_swiglu(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_res: torch.Tensor,
    weight_epi: torch.Tensor,
    counts: torch.Tensor,
    limit: float,
    down_input_scale: float,
    gu_so_path: str = "",
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_fp4_v2_masked_gu_swiglu(
        input, input_scale, weight, weight_res, weight_epi, counts, limit, down_input_scale, gu_so_path
    )


def deepseek_v41_fp4_v2_masked_dn(
    input: torch.Tensor,
    down_input_scale: float,
    weight: torch.Tensor,
    weight_res: torch.Tensor,
    weight_epi: torch.Tensor,
    counts: torch.Tensor,
    dn_so_path: str = "",
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_fp4_v2_masked_dn(
        input, down_input_scale, weight, weight_res, weight_epi, counts, dn_so_path
    )


def deepseek_v41_fp4_v2_warmup(
    device_anchor: torch.Tensor,
    down_input_scale: float,
    gu_so_path: str = "",
    dn_so_path: str = "",
) -> None:
    torch.ops.xllm_ops.deepseek_v41_fp4_v2_warmup(device_anchor, down_input_scale, gu_so_path, dn_so_path)


def deepseek_v41_fp4_v2_available(gu_so_path: str = "", dn_so_path: str = "") -> bool:
    if not (hasattr(torch.ops, "xllm_ops") and hasattr(torch.ops.xllm_ops, "deepseek_v41_fp4_v2_available")):
        return False
    return bool(torch.ops.xllm_ops.deepseek_v41_fp4_v2_available(gu_so_path, dn_so_path))


def deepseek_v41_fp4_masked_gemm(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_res: torch.Tensor,
    weight_res_p16: torch.Tensor | None,
    weight_epi: torch.Tensor,
    counts: torch.Tensor,
    mate_dir: str,
    m32_so_path: str = "",
    expected_tokens_per_expert: int = 0,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_fp4_masked_gemm(
        input,
        input_scale,
        weight,
        weight_res,
        weight_res_p16,
        weight_epi,
        counts,
        mate_dir,
        m32_so_path,
        expected_tokens_per_expert,
    )


def deepseek_v41_fp4_ragged_gemm(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_res: torch.Tensor,
    weight_epi: torch.Tensor,
    labels: torch.Tensor,
    mate_dir: str,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_fp4_ragged_gemm(
        input, input_scale, weight, weight_res, weight_epi, labels, mate_dir
    )


def deepseek_v41_fp4_forward_raw_decode(
    input: torch.Tensor,
    expert_ids: torch.Tensor,
    gate_up: torch.Tensor,
    gate_res: torch.Tensor,
    gate_epi: torch.Tensor,
    down: torch.Tensor,
    down_res: torch.Tensor,
    down_epi: torch.Tensor,
    first_expert: int,
    limit: float,
    down_input_scale: float,
    gu_so_path: str = "",
    dn_so_path: str = "",
    mate_dir: str = "",
    m32_so_path: str = "",
    blk8_interleaved: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    down_raw, route_rows, mapped_ids, first_e = torch.ops.xllm_ops.deepseek_v41_fp4_forward_raw_decode(
        input,
        expert_ids,
        gate_up,
        gate_res,
        gate_epi,
        down,
        down_res,
        down_epi,
        first_expert,
        limit,
        down_input_scale,
        gu_so_path,
        dn_so_path,
        mate_dir,
        m32_so_path,
        blk8_interleaved,
    )
    return down_raw, route_rows, mapped_ids, int(first_e)


def deepseek_v41_fp4_forward_prefill_auto(
    input: torch.Tensor,
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
    gate_up: torch.Tensor,
    gate_res: torch.Tensor,
    gate_epi: torch.Tensor,
    down: torch.Tensor,
    down_res: torch.Tensor,
    down_epi: torch.Tensor,
    first_expert: int,
    limit: float,
    down_input_scale: float,
    mate_dir: str,
    gu_so_path: str = "",
    dn_so_path: str = "",
    m32_so_path: str = "",
    output_bf16: bool = True,
    blk8_interleaved: bool = True,
    compact_max_rows: int = 8192,
    output_row_align: int = 1,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_fp4_forward_prefill_auto(
        input,
        expert_ids,
        route_weights,
        gate_up,
        gate_res,
        gate_epi,
        down,
        down_res,
        down_epi,
        first_expert,
        limit,
        down_input_scale,
        mate_dir,
        gu_so_path,
        dn_so_path,
        m32_so_path,
        output_bf16,
        blk8_interleaved,
        compact_max_rows,
        output_row_align,
    )


def deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    counts: torch.Tensor,
    limit: float,
    down_input_scale: float,
    small_tile_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    output, out_scale = torch.ops.xllm_ops.deepseek_v41_w4a8_masked_gemm_swiglu_fp8(
        input, input_scale, weight, weight_scale, counts, limit, down_input_scale, small_tile_mode
    )
    if output.numel() == 0:
        return None
    return output, out_scale


def deepseek_v41_sqmma_indexer_score_paged(
    query: torch.Tensor,
    index_cache: torch.Tensor,
    block_table: torch.Tensor,
    head_weights: torch.Tensor,
    positions: torch.Tensor,
    committed: int,
    ratio: int,
    cand_mask: torch.Tensor | None,
    num_reqs: int,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_sqmma_indexer_score_paged(
        query, index_cache, block_table, head_weights, positions, committed, ratio, cand_mask, num_reqs
    )


def deepseek_v41_w6m_indexer_score_paged_cand_bf16(
    query: torch.Tensor,
    index_cache: torch.Tensor,
    index_table: torch.Tensor,
    head_weights: torch.Tensor,
    position: torch.Tensor,
    committed: int,
    ratio: int,
    cand_mask: torch.Tensor | None,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_w6m_indexer_score_paged_cand_bf16(
        query, index_cache, index_table, head_weights, position, committed, ratio, cand_mask
    )


def deepseek_v41_w8o_tree_2b_fix_idx_scores(
    local_q: torch.Tensor,
    index_cache: torch.Tensor,
    req_index_tables: torch.Tensor,
    local_w: torch.Tensor,
    positions_all: torch.Tensor,
    local_scores: torch.Tensor,
    tok0: int,
    local_toks: int,
    per_req_q: int,
    ratio: int,
    committed: int,
    table_req_base: int,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w8o_tree_2b_fix_idx_scores(
        local_q,
        index_cache,
        req_index_tables,
        local_w,
        positions_all,
        local_scores,
        tok0,
        local_toks,
        per_req_q,
        ratio,
        committed,
        table_req_base,
    )


def deepseek_v41_local_argmax_pack_bf16(local_logits: torch.Tensor, vocab_offset: int) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_local_argmax_pack_bf16(local_logits, vocab_offset)


def deepseek_v41_local_penalty_topk_bf16(
    local_logits: torch.Tensor,
    vocab_offset: int,
    k_out: int,
    unique_token_ids: torch.Tensor | None = None,
    unique_token_counts: torch.Tensor | None = None,
    unique_token_ids_lens: torch.Tensor | None = None,
    frequency_penalties: torch.Tensor | None = None,
    presence_penalties: torch.Tensor | None = None,
    repetition_penalties: torch.Tensor | None = None,
    temperatures: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_local_penalty_topk_bf16(
        local_logits,
        vocab_offset,
        k_out,
        unique_token_ids,
        unique_token_counts,
        unique_token_ids_lens,
        frequency_penalties,
        presence_penalties,
        repetition_penalties,
        temperatures,
    )


def deepseek_v41_merge_topk_topp_sample(
    gathered: torch.Tensor,
    top_k: torch.Tensor | None = None,
    top_p: torch.Tensor | None = None,
    do_sample: torch.Tensor | None = None,
    uniform_rand: torch.Tensor | None = None,
    rng_seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_merge_topk_topp_sample(
        gathered,
        top_k,
        top_p,
        do_sample,
        uniform_rand,
        rng_seed,
    )


def deepseek_v41_dspark_markov_local_pack_argmax(
    local_base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_embed: torch.Tensor,
    markov_head_shard: torch.Tensor,
    vocab_offset: int,
    fp32_logits: bool,
    packed_out: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_dspark_markov_local_pack_argmax(
        local_base_logits, prev_ids, markov_embed, markov_head_shard, vocab_offset, fp32_logits, packed_out
    )


def deepseek_v41_dspark_reduce_tp_argmax_packed(
    gathered_packed: torch.Tensor, prev_out: torch.Tensor, tokens_out: torch.Tensor, step_col: int
) -> None:
    torch.ops.xllm_ops.deepseek_v41_dspark_reduce_tp_argmax_packed(gathered_packed, prev_out, tokens_out, step_col)


def deepseek_v41_w8o_dspark_markov_local_pack_top2(
    local_base_logits: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_embed: torch.Tensor,
    markov_head_shard: torch.Tensor,
    vocab_offset: int,
    fp32_logits: bool,
    packed_out: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w8o_dspark_markov_local_pack_top2(
        local_base_logits, prev_ids, markov_embed, markov_head_shard, vocab_offset, fp32_logits, packed_out
    )


def deepseek_v41_w8o_dspark_reduce_tp_top2_packed(
    gathered_packed: torch.Tensor,
    prev_main_out: torch.Tensor,
    prev_alt_out: torch.Tensor,
    tokens_out: torch.Tensor,
    low_conf_margin: float,
    margin0_out: torch.Tensor | None = None,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w8o_dspark_reduce_tp_top2_packed(
        gathered_packed, prev_main_out, prev_alt_out, tokens_out, low_conf_margin, margin0_out
    )


def deepseek_v41_w8t_dspark_reduce_tp_top2_depth1(
    gathered_packed: torch.Tensor,
    margin0_in: torch.Tensor,
    prev_main_out: torch.Tensor,
    prev_alt_inout: torch.Tensor,
    best_depth_out: torch.Tensor,
    tokens_out: torch.Tensor,
    low_conf_margin: float,
    d1_margin_bias: float,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w8t_dspark_reduce_tp_top2_depth1(
        gathered_packed,
        margin0_in,
        prev_main_out,
        prev_alt_inout,
        best_depth_out,
        tokens_out,
        low_conf_margin,
        d1_margin_bias,
    )


def deepseek_v41_w8t_dspark_markov_local_pack_argmax_sel(
    local_logits_3d: torch.Tensor,
    best_depth_in: torch.Tensor,
    prev_ids: torch.Tensor,
    markov_embed: torch.Tensor,
    markov_head_shard: torch.Tensor,
    vocab_offset: int,
    fp32_logits: bool,
    packed_out: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w8t_dspark_markov_local_pack_argmax_sel(
        local_logits_3d,
        best_depth_in,
        prev_ids,
        markov_embed,
        markov_head_shard,
        vocab_offset,
        fp32_logits,
        packed_out,
    )


def deepseek_v41_w6j_batched_paged_scatter_2caches(
    cache_a: torch.Tensor,
    table_a: torch.Tensor,
    vals_a: torch.Tensor,
    cache_b: torch.Tensor,
    table_b: torch.Tensor,
    vals_b: torch.Tensor,
    rows: torch.Tensor,
    rows_ratio: int,
    num_reqs: int,
    rows_per_req: int,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w6j_batched_paged_scatter_2caches(
        cache_a, table_a, vals_a, cache_b, table_b, vals_b, rows, rows_ratio, num_reqs, rows_per_req
    )


def deepseek_v41_w6j_unified_graph_commit(
    accepted: torch.Tensor,
    winners: torch.Tensor,
    starts: tuple[int, ...] | list[int],
    swa_layer_meta: torch.Tensor | None,
    swa_head_dim: int,
    engram_history: torch.Tensor | None,
    engram_slots: torch.Tensor | None,
    engram_mapped: torch.Tensor | None,
    c1_layer_meta: torch.Tensor | None,
    c1_table: torch.Tensor | None,
    c1_stride: int,
    c2_layer_meta: torch.Tensor | None,
    c2_table: torch.Tensor | None,
    c2_stride: int,
    park_layer_meta: torch.Tensor | None,
    park_stride: int,
    swa_branch_a_fused: bool = False,
    compressed_branch_a_fused: bool = False,
    engram_branch_a_fused: bool = False,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w6j_unified_graph_commit(
        accepted,
        winners,
        list(starts),
        swa_layer_meta,
        swa_head_dim,
        engram_history,
        engram_slots,
        engram_mapped,
        c1_layer_meta,
        c1_table,
        c1_stride,
        c2_layer_meta,
        c2_table,
        c2_stride,
        park_layer_meta,
        park_stride,
        swa_branch_a_fused,
        compressed_branch_a_fused,
        engram_branch_a_fused,
    )


def deepseek_v41_w6s_draft_kv_norm_rope_qdq_scatter_3L(
    kv_all: torch.Tensor,
    norm_weights_3l: torch.Tensor,
    positions: torch.Tensor,
    rope_table: torch.Tensor,
    slots: torch.Tensor,
    cache0: torch.Tensor,
    cache1: torch.Tensor,
    cache2: torch.Tensor,
    epsilon: float,
    do_qdq: bool,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w6s_draft_kv_norm_rope_qdq_scatter_3L(
        kv_all, norm_weights_3l, positions, rope_table, slots, cache0, cache1, cache2, epsilon, do_qdq
    )


def deepseek_v41_w6t_wctx_stage_inputs(
    src_cap: torch.Tensor,
    src_pos: torch.Tensor,
    src_slots: torch.Tensor,
    dst_cap: torch.Tensor,
    dst_pos: torch.Tensor,
    dst_slots: torch.Tensor,
    col_offset: int,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_w6t_wctx_stage_inputs(
        src_cap, src_pos, src_slots, dst_cap, dst_pos, dst_slots, col_offset
    )


def deepseek_v41_w5u_wmma_bf16_gemm(
    activations: torch.Tensor,
    weight: torch.Tensor,
    split_k: int = 0,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_w5u_wmma_bf16_gemm(activations, weight, split_k)


def deepseek_v41_vit_add_bias_rmsnorm_inplace(
    x: torch.Tensor,
    bias_bf16: torch.Tensor,
    weight_fp32: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_vit_add_bias_rmsnorm_inplace(x, bias_bf16, weight_fp32, eps)


def deepseek_v41_mk_vit_add_rmsnorm_inplace(
    x: torch.Tensor,
    add_bf16: torch.Tensor,
    weight_fp32: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_mk_vit_add_rmsnorm_inplace(x, add_bf16, weight_fp32, eps)


def deepseek_v41_w9q_sqmma_qb_rope_m16(
    qr_bf16: torch.Tensor,
    w_qb_bf16: torch.Tensor,
    positions: torch.Tensor,
    rope_table: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_w9q_sqmma_qb_rope_m16(qr_bf16, w_qb_bf16, positions, rope_table)


def deepseek_v41_w9s_sqmma_idx_qb_bf16(
    qr_bf16: torch.Tensor,
    w_qb_bf16: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_w9s_sqmma_idx_qb_bf16(qr_bf16, w_qb_bf16)


def deepseek_v41_w9t_sqmma_qkva_norm_rope_bf16(
    x_bf16: torch.Tensor,
    w_qkva_bf16: torch.Tensor,
    w_q_norm: torch.Tensor,
    w_kv_norm: torch.Tensor,
    positions: torch.Tensor,
    rope_table: torch.Tensor,
    q_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_w9t_sqmma_qkva_norm_rope_bf16(
        x_bf16, w_qkva_bf16, w_q_norm, w_kv_norm, positions, rope_table, q_dim, eps
    )


def deepseek_v41_w9t_sqmma_woa_bf16(
    val_bf16: torch.Tensor,
    w_woa_bf16: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_w9t_sqmma_woa_bf16(val_bf16, w_woa_bf16)


def deepseek_v41_w9t_sqmma_ob_bf16(
    low_bf16: torch.Tensor,
    w_ob_bf16: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_w9t_sqmma_ob_bf16(low_bf16, w_ob_bf16)


def deepseek_v41_prefill_pack_fp8_gate_u8(
    fp8_u8: torch.Tensor,
    route_weights: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_prefill_pack_fp8_gate_u8(fp8_u8, route_weights, expert_ids)


def deepseek_v41_prefill_unpack_fp8_gate_u8(
    packed_all: torch.Tensor,
    hidden: int,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.xllm_ops.deepseek_v41_prefill_unpack_fp8_gate_u8(packed_all, hidden, topk)


def _assemble_tree_step_cpu(
    dspark_tree: torch.Tensor,
    suffix_tokens: torch.Tensor | None,
    suffix_mode: torch.Tensor | None,
    out_draft_tokens: torch.Tensor,
    positions_inout: torch.Tensor,
    num_spec_tokens: int,
    always_tree: bool,
) -> None:
    """CPU reference matching w8r_assemble_tree_step_kernel for unit tests."""
    if dspark_tree.ndim != 2 or int(dspark_tree.size(0)) < 1:
        raise ValueError(f"Expected 2-D non-empty dspark_tree, got shape {tuple(dspark_tree.shape)}")
    if num_spec_tokens not in (5, 7, 9):
        raise ValueError(f"Unsupported num_spec_tokens={num_spec_tokens}; expected one of (5, 7, 9)")
    batch_size = int(dspark_tree.size(0))
    dsp_cols = int(dspark_tree.size(1))
    min_dspark_cols = 10 if num_spec_tokens == 9 else 7
    if dsp_cols < min_dspark_cols:
        raise ValueError(
            f"dspark_tree requires at least {min_dspark_cols} columns for num_spec_tokens={num_spec_tokens}, "
            f"got {dsp_cols}"
        )
    if tuple(out_draft_tokens.shape) != (batch_size, num_spec_tokens):
        raise ValueError(
            f"out_draft_tokens must have shape ({batch_size}, {num_spec_tokens}), got {tuple(out_draft_tokens.shape)}"
        )
    query_width = num_spec_tokens + 1
    expected_pos = batch_size * query_width
    if positions_inout.ndim == 1:
        if positions_inout.numel() != expected_pos:
            raise ValueError(f"positions_inout must have length {expected_pos}, got {positions_inout.numel()}")
    elif positions_inout.ndim == 2:
        if int(positions_inout.size(1)) != expected_pos:
            raise ValueError(
                f"2-D positions_inout must have shape [axes, {expected_pos}], got {tuple(positions_inout.shape)}"
            )
    else:
        raise ValueError(f"Expected 1-D or 2-D positions_inout, got shape {tuple(positions_inout.shape)}")
    if suffix_tokens is not None and suffix_tokens.numel() > 0:
        if suffix_tokens.ndim != 2 or int(suffix_tokens.size(0)) != batch_size or int(suffix_tokens.size(1)) < 1:
            raise ValueError(
                f"suffix_tokens must have shape ({batch_size}, >= 1), got {tuple(suffix_tokens.shape)}"
            )
    if suffix_mode is not None and suffix_mode.numel() > 0:
        if suffix_mode.ndim != 1 or int(suffix_mode.size(0)) != batch_size:
            raise ValueError(f"suffix_mode must have shape ({batch_size},), got {tuple(suffix_mode.shape)}")
    suf_cols = int(suffix_tokens.size(1)) if (suffix_tokens is not None and suffix_tokens.numel() > 0) else 0
    b_draft = num_spec_tokens - 2
    b_slot = query_width - 2
    is_3b = num_spec_tokens == 9 and query_width == 10 and dsp_cols >= 10
    pos_2d = positions_inout.ndim == 2
    pos_axes = int(positions_inout.size(0)) if pos_2d else 1
    pos_flat = positions_inout.view(pos_axes, batch_size, query_width)
    for r in range(batch_size):
        ds = dspark_tree[r]
        od = out_draft_tokens[r]
        mode = int(suffix_mode[r].item()) if suffix_mode is not None else 0
        flags = int(ds[7].item()) if (not is_3b and dsp_cols >= 8) else 1
        low_conf = (flags & 1) != 0
        dsp_depth = 1 if (flags & 2) != 0 else 0
        tree_depth = -1
        if mode == 2 and suffix_tokens is not None:
            sf = suffix_tokens[r]
            for t in range(num_spec_tokens):
                v = int(sf[t].item()) if t < suf_cols else -1
                od[t] = v if v >= 0 else int(ds[t if t < 5 else 0].item())
            tree_depth = -1
        elif is_3b:
            if mode == 1 and suffix_tokens is not None:
                sf = suffix_tokens[r]
                for t in range(5):
                    v = int(sf[t].item()) if t < suf_cols else -1
                    od[t] = v if v >= 0 else int(ds[t].item())
                if int(od[0].item()) != int(ds[0].item()):
                    od[5], od[6], od[7], od[8] = ds[0], ds[1], ds[7], ds[8]
                elif int(od[1].item()) != int(ds[1].item()):
                    od[5], od[6], od[7], od[8] = ds[5], ds[6], ds[1], ds[2]
                else:
                    od[5], od[6], od[7], od[8] = ds[5], ds[6], ds[7], ds[8]
            else:
                od[:9].copy_(ds[:9])
            tree_depth = 2
        elif mode == 1 and suffix_tokens is not None:
            sf = suffix_tokens[r]
            for t in range(b_draft):
                v = int(sf[t].item()) if t < suf_cols else -1
                od[t] = v if v >= 0 else int(ds[t].item())
            if int(od[0].item()) != int(ds[0].item()):
                od[b_draft], od[b_draft + 1] = ds[0], ds[1]
                tree_depth = 0
            elif int(od[1].item()) != int(ds[1].item()):
                od[b_draft], od[b_draft + 1] = ds[1], ds[2]
                tree_depth = 1
            else:
                od[b_draft], od[b_draft + 1] = ds[5], ds[6]
                tree_depth = dsp_depth
        elif num_spec_tokens == 7:
            od[:7].copy_(ds[:7])
            tree_depth = dsp_depth
        elif always_tree or low_conf:
            od[0], od[1], od[2] = ds[0], ds[1], ds[2]
            od[3], od[4] = ds[5], ds[6]
            tree_depth = dsp_depth
        else:
            od[:5].copy_(ds[:5])
            tree_depth = -1
        if tree_depth == 2:
            for ax in range(pos_axes):
                base = int(pos_flat[ax, r, 0].item())
                pos_flat[ax, r, 6] = base + 1
                pos_flat[ax, r, 7] = base + 2
                pos_flat[ax, r, 8] = base + 2
                pos_flat[ax, r, 9] = base + 3
        elif tree_depth >= 0:
            for ax in range(pos_axes):
                base = int(pos_flat[ax, r, 0].item())
                pos_flat[ax, r, b_slot] = base + 1 + tree_depth
                pos_flat[ax, r, b_slot + 1] = base + 2 + tree_depth


def deepseek_v41_dspark_assemble_tree_step(
    dspark_tree: torch.Tensor,
    suffix_tokens: torch.Tensor | None,
    suffix_mode: torch.Tensor | None,
    out_draft_tokens: torch.Tensor,
    positions_inout: torch.Tensor,
    num_spec_tokens: int,
    always_tree: bool = False,
) -> None:
    if dspark_tree.device.type == "cpu":
        _assemble_tree_step_cpu(
            dspark_tree,
            suffix_tokens,
            suffix_mode,
            out_draft_tokens,
            positions_inout,
            num_spec_tokens,
            always_tree,
        )
        return
    torch.ops.xllm_ops.deepseek_v41_dspark_assemble_tree_step(
        dspark_tree,
        suffix_tokens,
        suffix_mode,
        out_draft_tokens,
        positions_inout,
        num_spec_tokens,
        always_tree,
    )


def _normalize_verify_positions(positions: torch.Tensor, batch_size: int, query_width: int) -> torch.Tensor:
    expected = batch_size * query_width
    if positions.ndim == 1:
        if positions.numel() != expected:
            raise ValueError(f"Expected verify positions length {expected}, got {positions.numel()}")
        return positions.reshape(batch_size, query_width)
    if positions.ndim == 2:
        if positions.size(1) != expected:
            raise ValueError(
                f"Expected 2-D MRoPE verify positions with shape [axes, {expected}], got {tuple(positions.shape)}"
            )
        return positions[0].reshape(batch_size, query_width)
    raise ValueError(f"Expected 1-D or 2-D verify positions, got shape {tuple(positions.shape)}")


def _tree_2b_greedy_verify_cpu(
    draft_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    positions: torch.Tensor,
    out_tokens: torch.Tensor,
    out_branch_wins: torch.Tensor,
    embeddings_inout: torch.Tensor | None,
    out_target_rows: torch.Tensor | None,
    *,
    allow_tree3b: bool = True,
) -> None:
    """CPU reference matching dsv4_tree_2b_greedy_verify_kernel for unit tests."""
    batch_size, num_spec = int(draft_tokens.size(0)), int(draft_tokens.size(1))
    query_width = int(target_tokens.size(1))
    b_slot = query_width - 2
    b_draft = num_spec - 2
    pos_flat = _normalize_verify_positions(positions, batch_size, query_width)
    for row in range(batch_size):
        d = draft_tokens[row]
        t = target_tokens[row]
        o = out_tokens[row]
        p0 = int(pos_flat[row, 0].item())
        pb = int(pos_flat[row, b_slot].item())
        is_tree3b = allow_tree3b and query_width == 10 and pb == p0 + 2
        if is_tree3b:
            branch_depth = 2
        elif query_width in (6, 8, 10):
            branch_depth = 0 if pb == p0 + 1 else (1 if pb == p0 + 2 else -1)
        else:
            branch_depth = -1
        bwin = 0
        o.fill_(-1)
        if branch_depth == 2:
            t0 = int(t[0].item())
            if t0 != int(d[0].item()):
                if t0 == int(d[5].item()):
                    o[0] = t0
                    o[1] = t[6]
                    if int(t[6].item()) == int(d[6].item()):
                        o[2] = t[7]
                        bwin = 3
                    else:
                        bwin = 2
                else:
                    o[0] = t0
            elif int(t[1].item()) == int(d[1].item()):
                first_rej = 5
                for i in range(2, 5):
                    if int(d[i].item()) != int(t[i].item()):
                        first_rej = i
                        break
                o[: first_rej + 1].copy_(t[: first_rej + 1])
            elif int(t[1].item()) == int(d[7].item()):
                o[0] = t0
                o[1] = t[1]
                o[2] = t[8]
                if int(t[8].item()) == int(d[8].item()):
                    o[3] = t[9]
                    bwin = 14
                else:
                    bwin = 13
            else:
                o[0] = t0
                o[1] = t[1]
        elif branch_depth < 0:
            first_rej = num_spec
            for i in range(num_spec):
                if int(d[i].item()) != int(t[i].item()):
                    first_rej = i
                    break
            end = min(query_width, first_rej + 1)
            o[:end].copy_(t[:end])
        elif branch_depth == 0:
            t0 = int(t[0].item())
            if t0 == int(d[0].item()):
                first_rej = b_draft
                for i in range(1, b_draft):
                    if int(d[i].item()) != int(t[i].item()):
                        first_rej = i
                        break
                o[: first_rej + 1].copy_(t[: first_rej + 1])
            elif t0 == int(d[b_draft].item()):
                o[0] = t0
                o[1] = t[b_slot]
                if int(t[b_slot].item()) == int(d[b_draft + 1].item()):
                    o[2] = t[b_slot + 1]
                    bwin = 3
                else:
                    bwin = 2
            else:
                o[0] = t0
        else:
            t0 = int(t[0].item())
            if t0 != int(d[0].item()):
                o[0] = t0
            elif int(t[1].item()) == int(d[1].item()):
                first_rej = b_draft
                for i in range(2, b_draft):
                    if int(d[i].item()) != int(t[i].item()):
                        first_rej = i
                        break
                o[: first_rej + 1].copy_(t[: first_rej + 1])
            elif int(t[1].item()) == int(d[b_draft].item()):
                o[0] = t0
                o[1] = t[1]
                o[2] = t[b_slot]
                if int(t[b_slot].item()) == int(d[b_draft + 1].item()):
                    o[3] = t[b_slot + 1]
                    bwin = 14
                else:
                    bwin = 13
            else:
                o[0] = t0
                o[1] = t[1]
        out_branch_wins[row] = bwin
        first_branch = bwin < 10
        src_branch = 6 if (is_tree3b and first_branch) else b_slot
        dst_branch = 1 if first_branch else 2
        branch_rows = (2 if bwin in (3, 14) else 1) if bwin >= 2 else 0
        if out_target_rows is not None:
            for tid in range(query_width):
                offset = tid - dst_branch
                source = src_branch + offset if 0 <= offset < branch_rows else tid
                out_target_rows[row, tid] = row * query_width + source
        if branch_rows > 0 and embeddings_inout is not None and embeddings_inout.numel() > 0:
            emb_3d = embeddings_inout.view(batch_size, query_width, -1)
            for offset in range(branch_rows):
                emb_3d[row, dst_branch + offset].copy_(emb_3d[row, src_branch + offset])


def deepseek_v41_tree_2b_greedy_verify(
    draft_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    positions: torch.Tensor,
    out_tokens: torch.Tensor,
    out_branch_wins: torch.Tensor,
    embeddings_inout: torch.Tensor | None = None,
    out_target_rows: torch.Tensor | None = None,
) -> None:
    if draft_tokens.device.type == "cpu":
        _tree_2b_greedy_verify_cpu(
            draft_tokens,
            target_tokens,
            positions,
            out_tokens,
            out_branch_wins,
            embeddings_inout,
            out_target_rows,
        )
        return
    torch.ops.xllm_ops.deepseek_v41_tree_2b_greedy_verify(
        draft_tokens,
        target_tokens,
        positions,
        out_tokens,
        out_branch_wins,
        embeddings_inout,
        out_target_rows,
    )


def deepseek_v41_sparse_rejection_verify(
    draft_tokens: torch.Tensor,
    sparse_ids: torch.Tensor,
    sparse_probs: torch.Tensor,
    bonus_tokens: torch.Tensor,
    do_sample: torch.Tensor,
    u_acc: torch.Tensor,
    u_rec: torch.Tensor,
    draft_sparse_ids: torch.Tensor | None = None,
    draft_sparse_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.xllm_ops.deepseek_v41_sparse_rejection_verify(
        draft_tokens,
        sparse_ids,
        sparse_probs,
        bonus_tokens,
        do_sample,
        u_acc,
        u_rec,
        draft_sparse_ids,
        draft_sparse_probs,
    )


def _sparse_tree_2b_rejection_verify_cpu(
    draft_tokens: torch.Tensor,
    sparse_ids: torch.Tensor,
    sparse_probs: torch.Tensor,
    positions: torch.Tensor,
    do_sample: torch.Tensor | None,
    out_branch_wins: torch.Tensor,
    embeddings_inout: torch.Tensor | None,
    tree_2l_override: int,
) -> torch.Tensor:
    """CPU reference for deterministic greedy/top-0 sparse Tree-2B verify in tests."""
    batch_size = int(draft_tokens.size(0))
    query_width = int(sparse_ids.size(1))
    out = torch.full((batch_size, query_width), -1, dtype=torch.int64)
    pos_flat = _normalize_verify_positions(positions, batch_size, query_width)
    for r in range(batch_size):
        sample_row = True if do_sample is None else bool(do_sample[r].item())
        if sample_row:
            raise NotImplementedError("CPU sparse tree rejection verify fallback supports do_sample=False only")
        p0 = int(pos_flat[r, 0].item())
        pb = int(pos_flat[r, query_width - 2].item())
        if query_width in (12, 16) and pb == p0 + 2:
            raise NotImplementedError(
                "CPU sparse tree rejection verify fallback does not implement wide-rejection tree shapes"
            )
        target_tokens = torch.zeros((1, query_width), dtype=torch.int64)
        for s in range(query_width):
            valid = sparse_ids[r, s][sparse_ids[r, s] >= 0]
            target_tokens[0, s] = int(valid[0].item()) if valid.numel() > 0 else 0
        if tree_2l_override > 0:
            raise NotImplementedError("CPU sparse tree rejection verify fallback does not implement tree_2l")
        row_out = out[r : r + 1]
        row_bwin = out_branch_wins[r : r + 1]
        row_emb = embeddings_inout.view(batch_size, query_width, -1)[r : r + 1] if embeddings_inout is not None and embeddings_inout.numel() > 0 else None
        _tree_2b_greedy_verify_cpu(
            draft_tokens[r : r + 1],
            target_tokens,
            pos_flat[r : r + 1],
            row_out,
            row_bwin,
            row_emb,
            None,
            allow_tree3b=False,
        )
    return out


def deepseek_v41_sparse_tree_2b_rejection_verify(
    draft_tokens: torch.Tensor,
    sparse_ids: torch.Tensor,
    sparse_probs: torch.Tensor,
    positions: torch.Tensor,
    do_sample: torch.Tensor | None,
    u_acc: torch.Tensor | None,
    u_rec: torch.Tensor | None,
    out_branch_wins: torch.Tensor,
    embeddings_inout: torch.Tensor,
    tree_2l_override: int = -1,
    rng_seed: int = 0,
) -> torch.Tensor:
    if draft_tokens.device.type == "cpu":
        return _sparse_tree_2b_rejection_verify_cpu(
            draft_tokens,
            sparse_ids,
            sparse_probs,
            positions,
            do_sample,
            out_branch_wins,
            embeddings_inout,
            tree_2l_override,
        )
    return torch.ops.xllm_ops.deepseek_v41_sparse_tree_2b_rejection_verify(
        draft_tokens,
        sparse_ids,
        sparse_probs,
        positions,
        do_sample,
        u_acc,
        u_rec,
        out_branch_wins,
        embeddings_inout,
        tree_2l_override,
        rng_seed,
    )


def deepseek_v41_local_topk_temp_bf16_out(
    local_logits: torch.Tensor,
    vocab_offset: int,
    k_out: int,
    temperatures: torch.Tensor | None,
    packed_out: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_local_topk_temp_bf16_out(
        local_logits,
        vocab_offset,
        k_out,
        temperatures,
        packed_out,
    )


def deepseek_v41_penalty_table_init_slots(
    penalty_table: torch.Tensor,
    slot_ids: torch.Tensor,
    init_mask: torch.Tensor,
    unique_token_ids: torch.Tensor | None,
    unique_token_counts: torch.Tensor | None,
    unique_token_ids_lens: torch.Tensor | None,
    batch_size: int,
    vocab_offset: int,
) -> None:
    if penalty_table.device.type == "cpu":
        max_slots, v_local = int(penalty_table.size(0)), int(penalty_table.size(1))
        for b in range(batch_size):
            if int(init_mask[b].item()) == 0:
                continue
            slot = int(slot_ids[b].item())
            if not 0 <= slot < max_slots:
                continue
            penalty_table[slot].zero_()
            if unique_token_ids is None or unique_token_ids.numel() == 0:
                continue
            max_unique = int(unique_token_ids.size(1))
            u_len = max_unique
            if unique_token_ids_lens is not None:
                u_len = max(0, min(u_len, int(unique_token_ids_lens[b].item())))
            for j in range(u_len):
                tok = int(unique_token_ids[b, j].item())
                if vocab_offset <= tok < vocab_offset + v_local:
                    cnt = int(unique_token_counts[b, j].item()) if unique_token_counts is not None else 0
                    enc = 1 if cnt <= 0 else (65535 if cnt >= 65534 else 1 + cnt)
                    # Stored as int16 bit-pattern matching uint16 kernel view.
                    penalty_table[slot, tok - vocab_offset] = enc if enc < 32768 else enc - 65536
        return
    torch.ops.xllm_ops.deepseek_v41_penalty_table_init_slots(
        penalty_table,
        slot_ids,
        init_mask,
        unique_token_ids,
        unique_token_counts,
        unique_token_ids_lens,
        batch_size,
        vocab_offset,
    )


def deepseek_v41_local_penalty_topk_table_bf16_out(
    local_logits: torch.Tensor,
    vocab_offset: int,
    k_out: int,
    penalty_table: torch.Tensor,
    slot_ids: torch.Tensor,
    freq_penalties: torch.Tensor | None,
    pres_penalties: torch.Tensor | None,
    rep_penalties: torch.Tensor | None,
    temperatures: torch.Tensor | None,
    batch_size: int,
    query_width: int,
    packed_out: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_local_penalty_topk_table_bf16_out(
        local_logits,
        vocab_offset,
        k_out,
        penalty_table,
        slot_ids,
        freq_penalties,
        pres_penalties,
        rep_penalties,
        temperatures,
        batch_size,
        query_width,
        packed_out,
    )


def deepseek_v41_penalty_table_update_accepted(
    penalty_table: torch.Tensor,
    slot_ids: torch.Tensor,
    next_tokens_2d: torch.Tensor,
    batch_size: int,
    query_width: int,
    vocab_offset: int,
) -> None:
    if penalty_table.device.type == "cpu":
        max_slots, v_local = int(penalty_table.size(0)), int(penalty_table.size(1))
        for b in range(batch_size):
            slot = int(slot_ids[b].item())
            if not 0 <= slot < max_slots:
                continue
            for q in range(query_width):
                tok = int(next_tokens_2d[b, q].item())
                if tok < 0 or not (vocab_offset <= tok < vocab_offset + v_local):
                    continue
                col = tok - vocab_offset
                cur = int(penalty_table[slot, col].item()) & 0xFFFF
                nxt = 2 if cur == 0 else (cur + 1 if cur < 65535 else 65535)
                penalty_table[slot, col] = nxt if nxt < 32768 else nxt - 65536
        return
    torch.ops.xllm_ops.deepseek_v41_penalty_table_update_accepted(
        penalty_table,
        slot_ids,
        next_tokens_2d,
        batch_size,
        query_width,
        vocab_offset,
    )


def deepseek_v41_sample_verify_pack_params(
    top_k_b: torch.Tensor | None,
    top_p_b: torch.Tensor | None,
    temps_b: torch.Tensor | None,
    do_sample_b: torch.Tensor | None,
    freq_b: torch.Tensor | None,
    pres_b: torch.Tensor | None,
    rep_b: torch.Tensor | None,
    slot_b: torch.Tensor | None,
    batch_size: int,
    query_width: int,
    k_pad: int,
    pen_max_slots: int,
    seed_lo: int,
    seed_hi: int,
    step_lo: int,
    step_hi: int,
    is_tree_2l: int,
    out_top_k: torch.Tensor,
    out_top_p: torch.Tensor,
    out_temps: torch.Tensor,
    out_rng_meta: torch.Tensor,
    out_ds_m: torch.Tensor,
    out_ds_b: torch.Tensor,
    out_freq_b: torch.Tensor,
    out_pres_b: torch.Tensor,
    out_rep_b: torch.Tensor,
    out_slot_b: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_sample_verify_pack_params(
        top_k_b,
        top_p_b,
        temps_b,
        do_sample_b,
        freq_b,
        pres_b,
        rep_b,
        slot_b,
        batch_size,
        query_width,
        k_pad,
        pen_max_slots,
        seed_lo,
        seed_hi,
        step_lo,
        step_hi,
        is_tree_2l,
        out_top_k,
        out_top_p,
        out_temps,
        out_rng_meta,
        out_ds_m,
        out_ds_b,
        out_freq_b,
        out_pres_b,
        out_rep_b,
        out_slot_b,
    )


def deepseek_v41_merge_topk_topp_sample_philox_out(
    gathered: torch.Tensor,
    top_k: torch.Tensor,
    top_p: torch.Tensor,
    do_sample: torch.Tensor,
    rng_meta: torch.Tensor,
    out_next_tokens: torch.Tensor,
    out_sparse_ids: torch.Tensor,
    out_sparse_probs: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_merge_topk_topp_sample_philox_out(
        gathered,
        top_k,
        top_p,
        do_sample,
        rng_meta,
        out_next_tokens,
        out_sparse_ids,
        out_sparse_probs,
    )


def deepseek_v41_sparse_tree_2b_rejection_verify_philox_out(
    draft_tokens: torch.Tensor,
    sparse_ids: torch.Tensor,
    sparse_probs: torch.Tensor,
    positions: torch.Tensor,
    do_sample: torch.Tensor,
    rng_meta: torch.Tensor,
    out_next_tokens: torch.Tensor,
    out_branch_wins: torch.Tensor,
) -> None:
    torch.ops.xllm_ops.deepseek_v41_sparse_tree_2b_rejection_verify_philox_out(
        draft_tokens,
        sparse_ids,
        sparse_probs,
        positions,
        do_sample,
        rng_meta,
        out_next_tokens,
        out_branch_wins,
    )


def deepseek_v41_apply_tree_2b_emb_copy(
    embeddings_inout: torch.Tensor,
    branch_wins: torch.Tensor,
    query_width: int,
) -> None:
    if embeddings_inout.device.type == "cpu":
        batch_size = int(branch_wins.size(0))
        src_b = query_width - 2
        emb_3d = embeddings_inout.view(batch_size, query_width, -1)

        def _copy_emb_row(row_idx: int, src_slot: int, dst_slot: int) -> None:
            if not (0 <= src_slot < query_width and 0 <= dst_slot < query_width):
                raise ValueError(
                    f"Embedding copy slot out of range for query_width={query_width}: "
                    f"src_slot={src_slot}, dst_slot={dst_slot}"
                )
            emb_3d[row_idx, dst_slot].copy_(emb_3d[row_idx, src_slot])

        for r in range(batch_size):
            bwin = int(branch_wins[r].item())
            if bwin < 2:
                continue
            if bwin >= 256:
                w_src = (bwin >> 8) * 2
                w_low = bwin & 0xFF
                if w_low < 2:
                    continue
                if w_low < 10:
                    _copy_emb_row(r, w_src, 1)
                    if w_low >= 3:
                        _copy_emb_row(r, w_src + 1, 2)
                else:
                    _copy_emb_row(r, w_src, 2)
                    if w_low >= 14:
                        _copy_emb_row(r, w_src + 1, 3)
            elif bwin == 23:
                _copy_emb_row(r, src_b + 1, 2)
            elif bwin < 10:
                _copy_emb_row(r, src_b, 1)
                if bwin >= 3:
                    _copy_emb_row(r, src_b + 1, 2)
            else:
                _copy_emb_row(r, src_b, 2)
                if bwin >= 14:
                    _copy_emb_row(r, src_b + 1, 3)
        return
    torch.ops.xllm_ops.deepseek_v41_apply_tree_2b_emb_copy(
        embeddings_inout,
        branch_wins,
        query_width,
    )
