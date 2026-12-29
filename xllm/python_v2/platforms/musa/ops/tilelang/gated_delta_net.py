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

"""MUSA GDN launchers with [batch, heads, value, key] recurrent state."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch

from xllm.python_v2.platforms.musa.ops.mate.gdn_prefill import synced_gdn_prefill_builder

if TYPE_CHECKING:
    from xllm.python_v2.platforms.musa.ops.attention.gdn import GdnConfig


def _gdn_head_geometry(cfg: GdnConfig) -> tuple[int, int, int, int]:
    return (
        cfg.linear_num_key_heads // cfg.tp_size,
        cfg.linear_num_value_heads // cfg.tp_size,
        cfg.linear_key_head_dim,
        cfg.linear_value_head_dim,
    )


def precompile_gdn(cfg: GdnConfig, *, width: int) -> None:
    from mate.gdn_kernels.tilelang.gdn_kkt_solve import tilelang_kkt_solve
    from mate.gdn_kernels.tilelang.gdn_l2norm import tilelang_gdn_l2norm

    from . import fused_gated_norm, gdn_packing, gdn_state

    key_heads, value_heads, key_dim, value_dim = _gdn_head_geometry(cfg)
    key_width, value_width = key_heads * key_dim, value_heads * value_dim
    state_size = value_width * key_dim
    fp8 = cfg.weight_quant_method == "fp8"
    if key_dim == 128:
        tilelang_kkt_solve(
            value_heads,
            key_heads,
            key_dim,
            64,
            qkva_dtype=torch.bfloat16,
            b_dtype=torch.float32,
            seqlen_dtype=torch.int32,
            accum_dtype="float32",
            is_varlen=True,
        )
        tilelang_gdn_l2norm(qkva_dtype=torch.bfloat16, rows_per_block=16, lanes_per_row=4)
    gdn_packing._pack_prefill_kernel(key_width, value_width, value_heads)
    if key_dim == value_dim == 128:
        gdn_packing._prefill_gate_kernel(value_heads)
        gdn_packing._pack_normalized_prefill_kernel(key_width, value_width, value_heads)
    if value_dim == 128:
        norm = fused_gated_norm.fused_gated_norm_fp8_kernel if fp8 else fused_gated_norm.fused_gated_norm_kernel
        norm(value_heads)
    gdn_state._gather_state_kernel(state_size, "float32")
    gdn_state._finalize_state_kernel(state_size, value_width, "float32")
    gdn_state._copy_state_rows_kernel(state_size, "float32")
    _prefill_kernel(value_heads, key_heads, key_dim, value_dim, torch.bfloat16, torch.float32, torch.float32)

    history = cfg.linear_conv_kernel_dim - 1 + width - 1
    gdn_state._copy_state_rows_kernel(history * (2 * key_width + value_width), "bfloat16")
    if width <= 1:
        return
    if value_dim != 128:
        gdn_state._publish_verify_checkpoints_kernel(state_size, width)
    elif not fp8:
        gdn_state._publish_verify_checkpoints_and_norm_kernel(state_size, value_heads, width)
    else:
        gdn_state._publish_verify_checkpoints_and_norm_fp8_kernel(state_size, value_heads, width)


def precompile_gdn_recurrence(
    cfg: GdnConfig, width: int, max_requests: int, device: torch.device | None = None
) -> None:
    from mate.gdn_kernels.tilelang import gdn_mtp

    from . import gdn_state, gdn_verify_norm_fp8

    geometry = _gdn_head_geometry(cfg)
    key_heads, heads, key_dim, value_dim = geometry
    verify = width > 1
    variants = set()
    fused_verify = False
    for batch in range(1, max_requests + 1):
        if cfg.weight_quant_method == "fp8" and gdn_verify_norm_fp8.can_fuse_gdn_verify_norm_fp8(
            tp_size=cfg.tp_size, requests=batch, width=width, head_geometry=geometry
        ):
            fused_verify = True
            continue
        tile, _, rows = gdn_mtp._get_mtp_config(batch, width, heads, value_dim, verify, torch.float32)
        disable_promotion = gdn_mtp._should_disable_index_type_promotion(
            batch, width, heads, torch.float32, verify, verify
        )
        variants.add((tile, rows, disable_promotion))
    with torch.musa.device(device) if device is not None else nullcontext():
        if fused_verify:
            gdn_verify_norm_fp8._verify_norm_fp8_kernel()
            gdn_state._publish_verify_checkpoints_kernel(heads * key_dim * value_dim, width)
        if verify and width == 4 and (key_heads, heads) == (8, 24) and key_dim == value_dim == 128:
            from . import gdn_mtp_ckpt_fused

            gdn_mtp_ckpt_fused.gdn_mtp_ckpt_tilev_kernel(width, key_heads, heads, 32)
            gdn_mtp_ckpt_fused.gdn_mtp_ckpt_tilev_kernel(width, key_heads, heads, 64)
            if cfg.weight_quant_method == "fp8":
                gdn_mtp_ckpt_fused.gdn_mtp_ckpt_norm_fp8_kernel(width, key_heads, heads)
            else:
                gdn_mtp_ckpt_fused.gdn_mtp_ckpt_norm_bf16_kernel(width, key_heads, heads)
        for tile, rows, disable_promotion in sorted(variants):
            gdn_mtp._get_mtp_fp32_vk_smem_kernel(
                cache_intermediate_states=verify,
                seq_len=width,
                qk_head=key_heads,
                head=heads,
                dim_k=key_dim,
                dim_v=value_dim,
                input_dtype="bfloat16",
                output_dtype="bfloat16",
                dt_bias_dtype="float32",
                state_dtype="float32",
                use_qk_l2norm=True,
                disable_state_update=verify,
                use_identity_state_indices=False,
                tile_v=tile,
                ilp_rows=rows,
                disable_index_type_promotion=disable_promotion,
            )


def fused_gdn_prefill_post_conv(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_key_heads: int,
    key_head_dim: int,
    value_head_dim: int,
    normalize_qk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_packing import prepare_gdn_prefill_inputs

    return prepare_gdn_prefill_inputs(
        mixed_qkv, a, b, dt_bias, a_log, num_key_heads, key_head_dim, value_head_dim, normalize_qk
    )


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    qk_normalized: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from mate.gdn_kernels.tilelang.gdn_kkt_solve import kkt_solve
    from mate.gdn_kernels.tilelang.gdn_l2norm import gdn_l2norm_

    q4, k4, v4 = (part.contiguous().unsqueeze(0) for part in (q, k, v))
    g4, beta4 = g.contiguous().unsqueeze(0), beta.float().contiguous().unsqueeze(0)
    cu = cu_seqlens.to(torch.int32).contiguous()
    if not qk_normalized:
        gdn_l2norm_(q4)
        gdn_l2norm_(k4)
    a = kkt_solve(k=k4, b=beta4, cu_seqlens=cu)
    output, final_state = torch.empty_like(v4), torch.empty_like(initial_state)
    inputs = (q4, k4, v4, a, g4, beta4, initial_state, cu, output, final_state)
    kernel = _prefill_kernel(v.shape[1], q.shape[1], q.shape[-1], v.shape[-1], q.dtype, g.dtype, initial_state.dtype)
    kernel(*inputs, cu, cu)
    return output.squeeze(0), final_state


def _prefill_kernel(
    value_heads: int,
    key_heads: int,
    key_dim: int,
    value_dim: int,
    dtype: torch.dtype,
    gate_dtype: torch.dtype,
    state_dtype: torch.dtype,
) -> Any:
    tilelang_fused_chunk_gdn_prefill = synced_gdn_prefill_builder()

    use_state_indices, use_initial_state_mask = False, False
    # cu placeholders have the post2 ABI's seqlen shape/dtype only in this mode.
    return tilelang_fused_chunk_gdn_prefill(
        H=value_heads,
        Hg=key_heads,
        DK=key_dim,
        DV=value_dim,
        chunk_size=64,
        scale=key_dim**-0.5,
        accum_dtype="float32",
        qkva_dtype=dtype,
        g_dtype=gate_dtype,
        b_dtype=torch.float32,
        h0_dtype=state_dtype,
        ht_dtype=state_dtype,
        o_dtype=dtype,
        seqlen_dtype=torch.int32,
        use_initial_state=True,
        use_state_indices=use_state_indices,
        use_initial_state_mask=use_initial_state_mask,
        store_final_state=True,
        is_varlen=True,
        is_log_space=True,
        contiguous_states=True,
    )


def fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    from mate.gdn_kernels.tilelang.gdn_mtp import run_gated_delta_rule_mtp_vk_fp32

    rows, num_value_heads = a.shape
    value_head_dim, key_head_dim = initial_state.shape[-2:]
    key_dim = (mixed_qkv.shape[-1] - num_value_heads * value_head_dim) // 2
    num_key_heads = key_dim // key_head_dim
    q, k, v = mixed_qkv.split((key_dim, key_dim, num_value_heads * value_head_dim), dim=-1)
    out = torch.empty((rows, 1, num_value_heads, value_head_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
    # Keep single-token decode and verification in the same MATE kernel
    # family: their Q normalization/scale association otherwise differs.
    run_gated_delta_rule_mtp_vk_fp32(
        q.reshape(rows, 1, num_key_heads, key_head_dim),
        k.reshape(rows, 1, num_key_heads, key_head_dim),
        v.reshape(rows, 1, num_value_heads, value_head_dim),
        initial_state,
        a_log,
        a.reshape(rows, 1, num_value_heads),
        dt_bias,
        b.reshape(rows, 1, num_value_heads),
        state_indices=state_indices.to(torch.int32).contiguous(),
        output=out,
        intermediate_states_buffer=None,
        scale=scale,
        disable_state_update=False,
        use_qk_l2norm=True,
    )
    return out.squeeze(1)


def _prepare_gdn_verify_inputs(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    requests, width, value_heads = a.shape
    value_dim, key_dim = state.shape[-2:]
    key_features = (mixed_qkv.shape[-1] - value_heads * value_dim) // 2
    key_heads = key_features // key_dim
    q, k, v = mixed_qkv.split((key_features, key_features, value_heads * value_dim), dim=-1)
    intermediate = torch.empty((requests, width, *state.shape[1:]), dtype=state.dtype, device=state.device)
    return (
        q.reshape(requests, width, key_heads, key_dim),
        k.reshape(requests, width, key_heads, key_dim),
        v.reshape(requests, width, value_heads, value_dim),
        intermediate,
    )


def gated_delta_rule_spec_verify(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    checkpoint_read_indices: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return raw output and unpublished checkpoints after all recurrence reads."""
    from mate.gdn_kernels.tilelang.gdn_mtp import run_gated_delta_rule_mtp_vk_fp32

    requests, width, value_heads = a.shape
    value_dim = state.shape[-2]
    q, k, v, intermediate = _prepare_gdn_verify_inputs(mixed_qkv, a, state)
    output = torch.empty((requests, width, value_heads, value_dim), dtype=mixed_qkv.dtype, device=state.device)
    run_gated_delta_rule_mtp_vk_fp32(
        q,
        k,
        v,
        state,
        a_log,
        a,
        dt_bias,
        b,
        state_indices=checkpoint_read_indices,
        output=output,
        intermediate_states_buffer=intermediate,
        scale=scale,
        disable_state_update=True,
        use_qk_l2norm=True,
    )
    return output.reshape(requests * width, value_heads, value_dim), intermediate


def gated_delta_rule_spec_verify_norm_fp8(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    checkpoint_read_indices: torch.Tensor,
    scale: float,
    z: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_verify_norm_fp8 import fused_gdn_verify_norm_fp8

    q, k, v, intermediate = _prepare_gdn_verify_inputs(mixed_qkv, a, state)
    quantized, scales = fused_gdn_verify_norm_fp8(
        q, k, v, state, checkpoint_read_indices, a_log, a, dt_bias, b, scale, intermediate, z, norm_weight, norm_eps
    )
    return quantized, scales, intermediate
