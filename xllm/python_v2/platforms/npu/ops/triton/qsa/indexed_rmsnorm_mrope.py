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
#
# SPDX-License-Identifier: Apache-2.0
#
# Original source notice for split_qkv_rmsnorm_mrope.py
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Ported to xLLM from vllm-project/vllm-ascend, revision cd01a021e:
#   vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py
#   vllm_ascend/ops/triton/qwen4_exp/qsa_rmsnorm_mrope.py
# xLLM uses local Triton/CANN imports and launches these kernels directly.

"""Standalone vLLM-Ascend Qwen4 QKV and index-query kernels for xLLM."""

import torch
import triton
import triton.language as tl

from xllm.python_v2.platforms.npu.ops.triton.utils import extract_slice, get_vectorcore_num, insert_slice


def _validate_rope_positions(
    positions: torch.Tensor,
    cache: torch.Tensor,
    tensor: torch.Tensor,
    rope_dim: int,
) -> None:
    """Check the direct-gather ABI using metadata only (safe during capture)."""
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("QKV RoPE positions must have one or three axes")
    if positions.shape[-1] != tensor.shape[0] or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QKV RoPE positions must be integer positions for every token")
    if cache.ndim != 2 or cache.shape[0] == 0 or cache.shape[1] != rope_dim or cache.stride(1) != 1:
        raise ValueError("QKV rotary cache must have nonempty, contiguous rotary rows")
    if tensor.dtype != torch.bfloat16 or cache.dtype != tensor.dtype:
        raise ValueError("QKV direct rotary gathering requires a BF16 cache and input")
    if positions.device != tensor.device or cache.device != tensor.device:
        raise ValueError("QKV RoPE positions, rotary cache and input must share a device")


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "front_core_num",
        "num_tokens_each_front_core",
        "num_tokens_each_tail_core",
        "position_stride_axis",
        "position_stride_token",
        "cache_stride",
        "cache_rows",
    ]
)
def _qsa_split_qkv_rmsnorm_mrope_indexed_kernel(
    in_qkv_ptr: torch.Tensor,
    q_weight_ptr: torch.Tensor,
    q_bias_ptr: torch.Tensor,
    k_weight_ptr: torch.Tensor,
    k_bias_ptr: torch.Tensor,
    cos_sin_ptr: torch.Tensor,
    out_q_ptr: torch.Tensor,
    out_k_ptr: torch.Tensor,
    out_v_ptr: torch.Tensor,
    out_gate_ptr: torch.Tensor,
    num_tokens,
    front_core_num,
    num_tokens_each_front_core,
    num_tokens_each_tail_core,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    Q_SIZE: tl.constexpr,
    KV_SIZE: tl.constexpr,
    EPS: tl.constexpr,
    mrope_section_t,
    mrope_section_h,
    mrope_section_w,
    HAS_BIAS: tl.constexpr,
    IS_INTERLEAVED: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    IS_PARTIAL_ROPE: tl.constexpr,
    GATE_SIZE: tl.constexpr,
    INPUT_ROW_SIZE: tl.constexpr,
    OUT_K_STRIDE_TOKEN: tl.constexpr,
    OUT_V_STRIDE_TOKEN: tl.constexpr,
    WEIGHT_OFFSET: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_stride,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
):
    block_idx = tl.program_id(0)

    loop_num = num_tokens_each_front_core
    if block_idx >= front_core_num:
        loop_num = num_tokens_each_tail_core

    block_offset = num_tokens_each_front_core * block_idx
    if block_idx >= front_core_num:
        block_offset = (
            num_tokens_each_front_core * front_core_num + (block_idx - front_core_num) * num_tokens_each_tail_core
        )

    q_rmsnorm_weight = tl.load(q_weight_ptr + tl.arange(0, HEAD_SIZE))
    k_rmsnorm_weight = tl.load(k_weight_ptr + tl.arange(0, HEAD_SIZE))

    if WEIGHT_OFFSET != 0.0 or GATHER_CACHE:
        # Match (1 + weight) in the parameter dtype, including BF16 rounding.
        q_rmsnorm_weight = (q_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            q_rmsnorm_weight.dtype
        )
        k_rmsnorm_weight = (k_rmsnorm_weight.to(tl.float32) + (WEIGHT_OFFSET if WEIGHT_OFFSET != 0.0 else 1.0)).to(
            k_rmsnorm_weight.dtype
        )

    if HAS_BIAS:
        q_bias = tl.load(q_bias_ptr + tl.arange(0, HEAD_SIZE))
        k_bias = tl.load(k_bias_ptr + tl.arange(0, HEAD_SIZE))

    for index in range(loop_num):
        ## load ##
        # q
        token_id = block_offset + index
        in_q_offset = in_qkv_ptr + token_id * INPUT_ROW_SIZE
        if GATE_SIZE > 0:
            in_q_gate_tensor = (
                tl.load(in_q_offset + tl.arange(0, Q_SIZE + GATE_SIZE))
                .to(tl.float32)
                .reshape(NUM_Q_HEADS, HEAD_SIZE * 2)
            )
            in_q_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            )
            in_gate_tensor = extract_slice(
                in_q_gate_tensor,
                offsets=(0, HEAD_SIZE),
                sizes=(NUM_Q_HEADS, HEAD_SIZE),
                strides=(1, 1),
            ).reshape(Q_SIZE)
        else:
            in_q_tensor = tl.load(in_q_offset + tl.arange(0, Q_SIZE)).to(tl.float32).reshape(NUM_Q_HEADS, HEAD_SIZE)

        # k
        in_k_offset = in_q_offset + Q_SIZE + GATE_SIZE
        in_k_tensor = tl.load(in_k_offset + tl.arange(0, KV_SIZE)).to(tl.float32).reshape(NUM_KV_HEADS, HEAD_SIZE)
        # v
        in_v_offset = in_k_offset + KV_SIZE
        in_v_tensor = tl.load(in_v_offset + tl.arange(0, KV_SIZE))

        # cos, sin
        cos_offsets = tl.arange(0, HALF_ROPE_DIM)
        if IS_INTERLEAVED:
            h_mask = ((cos_offsets % 3) == 1) & (cos_offsets <= 3 * mrope_section_h)
            w_mask = ((cos_offsets % 3) == 2) & (cos_offsets <= 3 * mrope_section_w)
            t_mask = ~(h_mask | w_mask)
        else:
            t_mask = cos_offsets < mrope_section_t
            h_mask = (mrope_section_t - 1 < cos_offsets) & (cos_offsets < mrope_section_t + mrope_section_h)
            w_mask = (mrope_section_t + mrope_section_h - 1 < cos_offsets) & (
                cos_offsets < mrope_section_t + mrope_section_h + mrope_section_w
            )

        if GATHER_CACHE:
            position_row = positions_ptr + token_id * position_stride_token
            t_pos = tl.minimum(tl.maximum(tl.load(position_row), 0), cache_rows - 1)
            h_pos = tl.minimum(tl.maximum(tl.load(position_row + position_stride_axis), 0), cache_rows - 1)
            w_pos = tl.minimum(tl.maximum(tl.load(position_row + 2 * position_stride_axis), 0), cache_rows - 1)
            t_cos_offset = cos_sin_ptr + t_pos.to(tl.int64) * cache_stride
            h_cos_offset = cos_sin_ptr + h_pos.to(tl.int64) * cache_stride
            w_cos_offset = cos_sin_ptr + w_pos.to(tl.int64) * cache_stride
        else:
            t_cos_offset = cos_sin_ptr + (block_offset + index) * ROPE_DIM
            h_cos_offset = t_cos_offset + num_tokens * ROPE_DIM
            w_cos_offset = h_cos_offset + num_tokens * ROPE_DIM
        t_sin_offset = t_cos_offset + HALF_ROPE_DIM
        h_sin_offset = h_cos_offset + HALF_ROPE_DIM
        w_sin_offset = w_cos_offset + HALF_ROPE_DIM

        t_cos_tensor = tl.load(t_cos_offset + cos_offsets, mask=t_mask, other=0)
        h_cos_tensor = tl.load(h_cos_offset + cos_offsets, mask=h_mask, other=0)
        w_cos_tensor = tl.load(w_cos_offset + cos_offsets, mask=w_mask, other=0)
        t_sin_tensor = tl.load(t_sin_offset + cos_offsets, mask=t_mask, other=0)
        h_sin_tensor = tl.load(h_sin_offset + cos_offsets, mask=h_mask, other=0)
        w_sin_tensor = tl.load(w_sin_offset + cos_offsets, mask=w_mask, other=0)

        cos_tensor = (t_cos_tensor + h_cos_tensor + w_cos_tensor).to(tl.float32).reshape(1, HALF_ROPE_DIM)
        cos_tensor = tl.broadcast_to(cos_tensor, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

        sin_tensor = (t_sin_tensor + h_sin_tensor + w_sin_tensor).to(tl.float32).reshape(1, HALF_ROPE_DIM)
        sin_tensor = tl.broadcast_to(sin_tensor, (2, HALF_ROPE_DIM)).reshape(1, ROPE_DIM)

        ## compute ##
        # q-rmsnorm
        squares = in_q_tensor * in_q_tensor
        variances = tl.sum(squares, axis=1) / HEAD_SIZE
        reciprocal_std = (1 / tl.sqrt(variances + EPS)).reshape(NUM_Q_HEADS, 1)
        q_normalized = in_q_tensor * reciprocal_std
        q_normalized = q_normalized * q_rmsnorm_weight
        if HAS_BIAS:
            q_normalized = q_normalized + q_bias

        # k-rmsnorm
        squares = in_k_tensor * in_k_tensor
        variances = tl.sum(squares, axis=1) / HEAD_SIZE
        reciprocal_std = (1 / tl.sqrt(variances + EPS)).reshape(NUM_KV_HEADS, 1)
        k_normalized = in_k_tensor * reciprocal_std
        k_normalized = k_normalized * k_rmsnorm_weight
        if HAS_BIAS:
            k_normalized = k_normalized + k_bias

        # q-mrope
        x1 = extract_slice(
            q_normalized,
            offsets=(0, 0),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        x2 = extract_slice(
            q_normalized,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = tl.zeros((NUM_Q_HEADS, ROPE_DIM), dtype=tl.float32)
        cat_x = insert_slice(
            cat_x,
            -x2,
            offsets=(0, 0),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_x = insert_slice(
            cat_x,
            x1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_Q_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                q_normalized,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            orig_qk = q_normalized
        roped_q = cat_x * sin_tensor + orig_qk * cos_tensor

        # k-mrope
        y1 = extract_slice(
            k_normalized,
            offsets=(0, 0),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        y2 = extract_slice(
            k_normalized,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_y = tl.zeros((NUM_KV_HEADS, ROPE_DIM), dtype=tl.float32)
        cat_y = insert_slice(
            cat_y,
            -y2,
            offsets=(0, 0),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        cat_y = insert_slice(
            cat_y,
            y1,
            offsets=(0, HALF_ROPE_DIM),
            sizes=(NUM_KV_HEADS, HALF_ROPE_DIM),
            strides=(1, 1),
        )
        if IS_PARTIAL_ROPE:
            orig_qk = extract_slice(
                k_normalized,
                offsets=(0, 0),
                sizes=(NUM_KV_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            orig_qk = k_normalized
        roped_k = cat_y * sin_tensor + orig_qk * cos_tensor

        if IS_PARTIAL_ROPE:
            q_normalized = insert_slice(
                q_normalized,
                roped_q,
                offsets=(0, 0),
                sizes=(NUM_Q_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
            k_normalized = insert_slice(
                k_normalized,
                roped_k,
                offsets=(0, 0),
                sizes=(NUM_KV_HEADS, ROPE_DIM),
                strides=(1, 1),
            )
        else:
            q_normalized = roped_q
            k_normalized = roped_k

        ## store ##
        # out_q
        out_q_offset = out_q_ptr + token_id * Q_SIZE
        out_q_indices = tl.arange(0, Q_SIZE)
        tl.store(out_q_offset + out_q_indices, q_normalized.reshape(Q_SIZE))

        # out_k
        out_k_offset = out_k_ptr + token_id * OUT_K_STRIDE_TOKEN
        out_k_indices = tl.arange(0, KV_SIZE)
        tl.store(out_k_offset + out_k_indices, k_normalized.reshape(KV_SIZE))

        # out_v
        out_v_offset = out_v_ptr + token_id * OUT_V_STRIDE_TOKEN
        tl.store(out_v_offset + tl.arange(0, KV_SIZE), in_v_tensor)

        # out_gate
        if GATE_SIZE > 0:
            out_gate_offset = out_gate_ptr + token_id * GATE_SIZE
            tl.store(out_gate_offset + tl.arange(0, GATE_SIZE), in_gate_tensor)


def split_qkv_rmsnorm_mrope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_size: int,
    eps: float,
    mrope_section: list[int],
    is_interleaved: bool,
    rope_dim: int | None = None,
    q_bias: torch.Tensor | None = None,
    k_bias: torch.Tensor | None = None,
    has_gate: bool = False,
    positions: torch.Tensor | None = None,
    weight_offset: float = 0.0,
    gate_output: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split, normalize and rotate QKV, optionally gathering positions inline.

    With ``positions=None``, preserve the original ABI: cos_sin contains
    gathered rows and Q/K weights already include the unit offset. With
    positions, cos_sin is the full rotary table and Q/K weights are the raw
    zero-centered parameters; unit offsets are added in their dtype in-kernel.
    """
    core_num = get_vectorcore_num()

    q_size = num_q_heads * head_size
    kv_size = num_kv_heads * head_size
    num_tokens = qkv.shape[0]

    gate_size = q_size if has_gate else 0

    if rope_dim is None:
        rope_dim = head_size
    if positions is not None:
        _validate_rope_positions(positions, cos_sin, qkv, rope_dim)
        if (
            qkv.ndim != 2
            or qkv.shape[1] != q_size + gate_size + 2 * kv_size
            or qkv.stride(1) != 1
            or qkv.stride(0) < qkv.shape[1]
        ):
            raise ValueError("QSA QKV projection requires contiguous, non-overlapping rows")
        if any(
            w.shape != (head_size,)
            or not w.is_contiguous()
            or w.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or w.device != qkv.device
            for w in (q_weight, k_weight)
        ):
            raise ValueError("QSA Q/K weights must match the head width, dtype and device")
    IS_PARTIAL_ROPE = rope_dim != head_size

    front_core_num = core_num
    if num_tokens % core_num != 0:
        front_core_num = num_tokens % core_num

    num_tokens_each_front_core = (num_tokens + core_num - 1) // core_num

    tail_core_num = 0
    if num_tokens > core_num:
        tail_core_num = core_num - front_core_num

    num_tokens_each_tail_core = num_tokens // core_num

    q_output = torch.empty(num_tokens, q_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(num_tokens, kv_size, device=qkv.device, dtype=qkv.dtype)
    if gate_output is None:
        gate_output = torch.empty(num_tokens, gate_size, device=qkv.device, dtype=qkv.dtype)
    elif (
        gate_output.shape != (num_tokens, gate_size)
        or not gate_output.is_contiguous()
        or gate_output.dtype != qkv.dtype
        or gate_output.device != qkv.device
    ):
        raise ValueError("gate_output must match the packed gate shape, dtype and device")

    if not num_tokens:
        return q_output, k_output, v_output, gate_output

    total_core = front_core_num + tail_core_num
    block_dim = core_num
    if total_core < core_num:
        block_dim = total_core

    has_bias = q_bias is not None

    gather_cache = positions is not None
    _qsa_split_qkv_rmsnorm_mrope_indexed_kernel[(block_dim,)](
        qkv,
        q_weight,
        q_bias,
        k_weight,
        k_bias,
        cos_sin,
        q_output,
        k_output,
        v_output,
        gate_output,
        num_tokens,
        front_core_num,
        num_tokens_each_front_core,
        num_tokens_each_tail_core,
        num_q_heads,
        num_kv_heads,
        head_size,
        q_size,
        kv_size,
        eps,
        mrope_section[0],
        mrope_section[1],
        mrope_section[2],
        has_bias,
        is_interleaved,
        rope_dim,
        rope_dim // 2,
        IS_PARTIAL_ROPE,
        gate_size,
        INPUT_ROW_SIZE=qkv.stride(0),
        OUT_K_STRIDE_TOKEN=k_output.stride(0),
        OUT_V_STRIDE_TOKEN=v_output.stride(0),
        WEIGHT_OFFSET=weight_offset,
        positions_ptr=positions,
        position_stride_axis=(positions.stride(0) if positions.ndim == 2 else 0) if gather_cache else None,
        position_stride_token=positions.stride(-1) if gather_cache else None,
        cache_stride=cos_sin.stride(0) if gather_cache else None,
        cache_rows=cos_sin.shape[0] if gather_cache else None,
        GATHER_CACHE=gather_cache,
    )

    return q_output, k_output, v_output, gate_output


@triton.jit
def _rotary_row(cache, position_ptr, token_id, token_stride, max_position, indexed: tl.constexpr):
    if indexed:
        position = tl.load(position_ptr)
        row = tl.maximum(0, tl.minimum(position, max_position))
        return cache + row.to(tl.int64) * token_stride
    return cache + token_id * token_stride


@triton.jit
def _qsa_rmsnorm_mrope_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    positions_ptr,
    output_ptr,
    input_stride_token,
    input_stride_head,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    positions_stride_axis,
    positions_stride_token,
    max_position,
    output_stride_token,
    output_stride_head,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    eps: tl.constexpr,
    mrope_section_h: tl.constexpr,
    mrope_section_w: tl.constexpr,
    rope_dim: tl.constexpr,
    has_mrope: tl.constexpr,
    indexed: tl.constexpr,
    block_dim: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_id = tl.program_id(1)
    offsets = tl.arange(0, block_dim)
    mask = offsets < head_dim
    input_row = input_ptr + token_id * input_stride_token + head_id * input_stride_head
    values = tl.load(input_row + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + 1.0
    variance = tl.sum(values * values, axis=0) / head_dim
    reciprocal_std = tl.rsqrt(variance + eps)
    normalized = (values * reciprocal_std * weight).to(tl.bfloat16)

    half_rope_dim: tl.constexpr = rope_dim // 2
    rotary_offsets = tl.arange(0, half_rope_dim)
    position_ptr = positions_ptr + token_id.to(tl.int64) * positions_stride_token
    cache_row = _rotary_row(cos_sin_ptr, position_ptr, token_id, cos_sin_stride_token, max_position, indexed)
    if has_mrope:
        h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < mrope_section_h * 3)
        w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < mrope_section_w * 3)
        cache_row_h = _rotary_row(
            cos_sin_ptr + cos_sin_stride_axis,
            position_ptr + positions_stride_axis,
            token_id,
            cos_sin_stride_token,
            max_position,
            indexed,
        )
        cache_row_w = _rotary_row(
            cos_sin_ptr + cos_sin_stride_axis + cos_sin_stride_axis,
            position_ptr + positions_stride_axis + positions_stride_axis,
            token_id,
            cos_sin_stride_token,
            max_position,
            indexed,
        )
        cos_t = tl.load(cache_row + rotary_offsets).to(tl.float32)
        cos_h = tl.load(cache_row_h + rotary_offsets).to(tl.float32)
        cos_w = tl.load(cache_row_w + rotary_offsets).to(tl.float32)
        sin_t = tl.load(cache_row + rotary_offsets + half_rope_dim).to(tl.float32)
        sin_h = tl.load(cache_row_h + rotary_offsets + half_rope_dim).to(tl.float32)
        sin_w = tl.load(cache_row_w + rotary_offsets + half_rope_dim).to(tl.float32)
        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
    else:
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + half_rope_dim).to(tl.float32)
    first = tl.load(input_row + rotary_offsets).to(tl.float32)
    first_weight = tl.load(weight_ptr + rotary_offsets).to(tl.float32) + 1.0
    first = (first * reciprocal_std * first_weight).to(tl.bfloat16)
    second_offsets = rotary_offsets + half_rope_dim
    second = tl.load(input_row + second_offsets).to(tl.float32)
    second_weight = tl.load(weight_ptr + second_offsets).to(tl.float32) + 1.0
    second = (second * reciprocal_std * second_weight).to(tl.bfloat16)
    first_cos = (first * cos).to(tl.bfloat16)
    second_sin = (second * sin).to(tl.bfloat16)
    second_cos = (second * cos).to(tl.bfloat16)
    first_sin = (first * sin).to(tl.bfloat16)
    rotated_first = (first_cos - second_sin).to(tl.bfloat16)
    rotated_second = (second_cos + first_sin).to(tl.bfloat16)

    output_row = output_ptr + token_id * output_stride_token + head_id * output_stride_head
    tl.store(output_row + offsets, normalized, mask=mask)
    tl.store(output_row + rotary_offsets, rotated_first)
    tl.store(output_row + rotary_offsets + half_rope_dim, rotated_second)


def triton_qsa_rmsnorm_mrope(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    if tensor.ndim != 3:
        raise ValueError("QSA norm+RoPE input must be [tokens, heads, head_dim]")
    if tensor.dtype != torch.bfloat16 or weight.dtype != tensor.dtype:
        raise ValueError("QSA norm+RoPE requires BF16 input and weight")
    if tensor.stride(-1) != 1 or weight.ndim != 1 or weight.shape[0] != tensor.shape[-1]:
        raise ValueError("QSA norm+RoPE requires contiguous head rows and matching weight")
    if cos_sin.ndim not in (2, 3) or cos_sin.shape[-1] != rope_dim:
        raise ValueError("QSA norm+RoPE received an invalid rotary cache view")
    if rope_dim <= 0 or rope_dim > tensor.shape[-1] or rope_dim % 2:
        raise ValueError("QSA norm+RoPE requires an even rotary width")
    if positions is None:
        if cos_sin.shape[-2] != tensor.shape[0]:
            raise ValueError("QSA norm+RoPE token and rotary rows must match")
        rotary_indices = cos_sin
        positions_stride_axis = positions_stride_token = max_position = 0
        rotary_axes = cos_sin
    else:
        if cos_sin.ndim != 2 or not cos_sin.shape[0] or cos_sin.stride(-1) != 1:
            raise ValueError("Indexed QSA norm+RoPE requires a nonempty cache with contiguous rows")
        if positions.ndim not in (1, 2) or positions.shape[-1] != tensor.shape[0]:
            raise ValueError("Indexed QSA norm+RoPE position and token counts must match")
        if positions.dtype not in (torch.int32, torch.int64) or positions.device != tensor.device:
            raise ValueError("Indexed QSA norm+RoPE requires integer positions on the input device")
        rotary_indices = positions
        positions_stride_axis = positions.stride(0) if positions.ndim == 2 else 0
        positions_stride_token = positions.stride(-1)
        max_position = cos_sin.shape[0] - 1
        rotary_axes = positions

    axis_rank = 3 if positions is None else 2
    has_mrope = rotary_axes.ndim == axis_rank
    if has_mrope:
        if rotary_axes.shape[0] != 3 or len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three position axes and sections")
    cos_sin_stride_axis = cos_sin.stride(0) if positions is None and has_mrope else 0

    output = torch.empty_like(tensor)
    num_tokens, num_heads, head_dim = tensor.shape
    if not num_tokens:
        return output
    _qsa_rmsnorm_mrope_kernel[(num_tokens, num_heads)](
        tensor,
        weight,
        cos_sin,
        rotary_indices,
        output,
        tensor.stride(0),
        tensor.stride(1),
        cos_sin_stride_axis,
        cos_sin.stride(-2),
        positions_stride_axis,
        positions_stride_token,
        max_position,
        output.stride(0),
        output.stride(1),
        num_heads=num_heads,
        head_dim=head_dim,
        eps=eps,
        mrope_section_h=mrope_section[1] if has_mrope else 0,
        mrope_section_w=mrope_section[2] if has_mrope else 0,
        rope_dim=rope_dim,
        has_mrope=has_mrope,
        indexed=positions is not None,
        block_dim=triton.next_power_of_2(head_dim),
        num_warps=1,
        num_stages=1,
    )
    return output
