# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Gemma Q/K RMSNorm + partial RoPE on packed [Q, gate, K, V] rows.

One warp owns a D=256 head; only its first 64 dimensions rotate. Gate and V are untouched.
Normalization and rotary products stay in FP32 until the final BF16 store,
matching the fused Qwen3.5 attention path.
"""

import tilelang
import tilelang.language as T
import torch

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import _PASS_CONFIG


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _fused_qk_norm_rope_kernel(
    num_q_heads: int,
    num_kv_heads: int,
    gated: bool,
    mrope_section: tuple[int, ...],
    mrope_interleaved: bool,
    cache_position_dtype: str | None = None,
) -> object:
    tokens = T.dynamic("tokens")
    packed_cols = (num_q_heads * (2 if gated else 1) + 2 * num_kv_heads) * 256
    k_offset = num_q_heads * (2 if gated else 1) * 256
    heads = num_q_heads + num_kv_heads

    slots = T.dynamic("slots", "int64")

    @T.macro
    def _apply(
        qkv: T.Buffer,
        q_weight: T.Buffer,
        k_weight: T.Buffer,
        cos_sin: T.Buffer,
        positions: T.Buffer,
        eps: T.float32,
        slot_mapping=None,
        key_cache=None,
        value_cache=None,
    ) -> None:
        with T.Kernel(T.ceildiv(tokens * heads, 8), threads=256) as (block,):
            thread = T.get_thread_binding()
            row = block * 8 + thread // 32
            lane = thread % 32
            if row < tokens * heads:
                token = row // heads
                head = row % heads
                is_q = head < num_q_heads
                base = head * 256 if is_q else k_offset + (head - num_q_heads) * 256
                values = T.alloc_local((8,), "float32")
                sum_sq = T.alloc_local((1,), "float32")
                sum_sq[0] = 0.0
                for index in T.unroll(8):
                    values[index] = T.cast(qkv[token, base + lane + index * 32], "float32")
                for index in range(8):
                    sum_sq[0] += values[index] * values[index]
                for shift in T.unroll(5):
                    sum_sq[0] += T.shfl_xor(sum_sq[0], 16 >> shift)
                rstd = T.rsqrt(sum_sq[0] / 256 + eps)
                for index in T.unroll(8):
                    column = lane + index * 32
                    weight = q_weight[column] if is_q else k_weight[column]
                    values[index] = values[index] * rstd * (1.0 + T.cast(weight, "float32"))
                for index in T.unroll(2, 8):
                    column = lane + index * 32
                    qkv[token, base + column] = T.cast(values[index], "bfloat16")
                axis = T.alloc_local((1,), "int32")
                axis[0] = 0
                if len(mrope_section) > 0:
                    if mrope_interleaved:
                        if lane % 3 == 1 and lane < 3 * mrope_section[1]:
                            axis[0] = 1
                        elif lane % 3 == 2 and lane < 3 * mrope_section[2]:
                            axis[0] = 2
                    else:
                        if lane >= mrope_section[0] + mrope_section[1]:
                            axis[0] = 2
                        elif lane >= mrope_section[0]:
                            axis[0] = 1
                pos = positions[axis[0], token]
                cosine = T.cast(cos_sin[pos, lane], "float32")
                sine = T.cast(cos_sin[pos, 32 + lane], "float32")
                qkv[token, base + lane] = T.cast(values[0] * cosine - values[1] * sine, "bfloat16")
                qkv[token, base + 32 + lane] = T.cast(values[1] * cosine + values[0] * sine, "bfloat16")
                if slot_mapping is not None:
                    if not is_q:
                        slot = T.cast(slot_mapping[token], "int64")
                        if slot >= 0 and slot < slots:
                            kv_head = head - num_q_heads
                            for index in T.unroll(8):
                                column = lane + index * 32
                                key_cache[slot, kv_head, column] = qkv[token, base + column]
                            for index in T.vectorized(8):
                                column = lane * 8 + index
                                value_cache[slot, kv_head, column] = qkv[token, base + num_kv_heads * 256 + column]

    @T.prim_func
    def _kernel(
        qkv: T.Tensor((tokens, packed_cols), "bfloat16"),
        q_weight: T.Tensor((256,), "bfloat16"),
        k_weight: T.Tensor((256,), "bfloat16"),
        cos_sin: T.Tensor((T.dynamic("max_pos"), 64), "bfloat16"),
        positions: T.Tensor((3 if mrope_section else 1, tokens), "int32"),
        eps: T.float32,
    ) -> None:
        _apply(qkv, q_weight, k_weight, cos_sin, positions, eps)

    if cache_position_dtype is None:
        return _kernel

    @T.prim_func
    def _with_cache(
        qkv: T.Tensor((tokens, packed_cols), "bfloat16"),
        q_weight: T.Tensor((256,), "bfloat16"),
        k_weight: T.Tensor((256,), "bfloat16"),
        cos_sin: T.Tensor((T.dynamic("max_pos"), 64), "bfloat16"),
        positions: T.Tensor((3 if mrope_section else 1, tokens), cache_position_dtype),
        eps: T.float32,
        slot_mapping: T.Tensor((tokens,), "int32"),
        key_cache: T.Tensor((slots, num_kv_heads, 256), "bfloat16"),
        value_cache: T.Tensor((slots, num_kv_heads, 256), "bfloat16"),
    ) -> None:
        _apply(qkv, q_weight, k_weight, cos_sin, positions, eps, slot_mapping, key_cache, value_cache)

    return _with_cache


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    gated: bool,
    eps: float,
    mrope_section: tuple[int, ...] = (),
    mrope_interleaved: bool = False,
    *,
    paged_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> bool:
    """Normalize and rotate Q/K in place in a D256/R64 packed projection.

    Gated rows store [Q0, Q1, ..., gate0, gate1, ..., K heads, V heads];
    ungated rows store [Q heads, K heads, V heads]. The layout is preserved,
    and gate/V values are untouched. Return whether the kernel also stored K/V.
    """
    if positions.ndim == 1:
        positions = positions.unsqueeze(0)
        mrope_section = ()
    elif positions.ndim != 2 or positions.shape[0] != 3 or len(mrope_section) != 3 or sum(mrope_section) != 32:
        raise ValueError("MUSA Qwen3.5 mRoPE requires three axes and sections summing to 32")
    if paged_cache is not None:
        slots, keys, values = paged_cache
        if (
            keys.dtype == values.dtype == qkv.dtype
            and keys.device == values.device == slots.device == qkv.device
            and keys.shape == values.shape
            and keys.shape[-2:] == (num_kv_heads, 256)
            and keys.is_contiguous()
            and values.is_contiguous()
            and slots.dtype == torch.int32
            and slots.shape == (qkv.shape[0],)
            and slots.is_contiguous()
            and positions.dtype in (torch.int32, torch.int64)
        ):
            position_dtype = "int64" if positions.dtype == torch.int64 else "int32"
            kernel = _fused_qk_norm_rope_kernel(
                num_q_heads, num_kv_heads, gated, mrope_section, mrope_interleaved, position_dtype
            )
            kernel(
                qkv,
                q_weight,
                k_weight,
                cos_sin_cache,
                positions.contiguous(),
                eps,
                slots,
                keys.view(-1, num_kv_heads, 256),
                values.view(-1, num_kv_heads, 256),
            )
            return True
    _fused_qk_norm_rope_kernel(num_q_heads, num_kv_heads, gated, mrope_section, mrope_interleaved)(
        qkv, q_weight, k_weight, cos_sin_cache, positions.to(torch.int32).contiguous(), eps
    )
    return False
