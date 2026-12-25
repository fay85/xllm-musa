# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""In-place Qwen4 verify for requests that own their checkpoint slots."""

import tilelang
import tilelang.language as T
import torch

_WARPS = 8


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
        tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
        tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
        tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    },
    compile_flags=["-O3"],
)
def _verify_kernel(width: int, key_heads: int, heads: int) -> object:
    batch, slots = T.dynamic("batch"), T.dynamic("slots")
    gate_a_stride, gate_b_stride = T.dynamic("gate_a_stride"), T.dynamic("gate_b_stride")
    channels = (key_heads * 2 + heads) * 128

    @T.prim_func
    def verify_in_place(
        qkv: T.Tensor((batch, width, channels), "bfloat16"),
        gate_a: T.StridedTensor((batch * width, heads), (gate_a_stride, 1), "bfloat16"),
        gate_b: T.StridedTensor((batch * width, heads), (gate_b_stride, 1), "bfloat16"),
        log_decay: T.Tensor((heads,), "float32"),
        bias: T.Tensor((heads,), "float32"),
        state: T.Tensor((slots, heads, 128, 128), "float32"),
        indices: T.Tensor((batch,), "int32"),
        write_indices: T.Tensor((batch,), "int32"),
        output: T.Tensor((batch * width, heads, 128), "bfloat16"),
        scale: T.float32,
    ) -> None:
        with T.Kernel(128 // _WARPS, heads, batch, threads=_WARPS * 32) as (block, head, request):
            thread = T.get_thread_binding()
            warp, lane = thread // 32, thread % 32
            row = block * _WARPS + warp
            column = lane * 4
            slot = indices[request]
            owner = write_indices[request]
            key_head = head // (heads // key_heads)
            query = T.alloc_shared((width, 128), "float32")
            key = T.alloc_shared((width, 128), "float32")
            decay = T.alloc_shared((width,), "float32")
            beta = T.alloc_shared((width,), "float32")
            values = T.alloc_local((4,), "float32")
            if slot >= width and slot // width == owner and owner < slots // width:
                for offset in T.vectorized(4):
                    values[offset] = state[slot, head, row, column + offset]
                if warp < width:
                    query_norm = T.alloc_local((1,), "float32")
                    key_norm = T.alloc_local((1,), "float32")
                    query_norm[0] = 0.0
                    key_norm[0] = 0.0
                    for offset in T.unroll(4):
                        feature = key_head * 128 + column + offset
                        query_value = T.cast(qkv[request, warp, feature], "float32")
                        key_value = T.cast(qkv[request, warp, key_heads * 128 + feature], "float32")
                        query_norm[0] += query_value * query_value
                        key_norm[0] += key_value * key_value
                    for shift in T.unroll(5):
                        query_norm[0] += T.shfl_xor(query_norm[0], 16 >> shift)
                        key_norm[0] += T.shfl_xor(key_norm[0], 16 >> shift)
                    query_scale = T.rsqrt(query_norm[0] + 1e-6) * scale
                    key_scale = T.rsqrt(key_norm[0] + 1e-6)
                    for offset in T.unroll(4):
                        feature = key_head * 128 + column + offset
                        query[warp, column + offset] = T.cast(qkv[request, warp, feature], "float32") * query_scale
                        key[warp, column + offset] = (
                            T.cast(qkv[request, warp, key_heads * 128 + feature], "float32") * key_scale
                        )
                    if lane == 0:
                        token = request * width + warp
                        activation = T.cast(gate_a[token, head], "float32") + bias[head]
                        softplus = T.if_then_else(activation > 20.0, activation, T.log1p(T.exp(activation)))
                        decay[warp] = T.exp(-T.exp(log_decay[head]) * softplus)
                        beta[warp] = 1.0 / (1.0 + T.exp(-T.cast(gate_b[token, head], "float32")))
                T.sync_threads()
                for step in T.unroll(width):
                    predicted = T.alloc_local((1,), "float32")
                    projected = T.alloc_local((1,), "float32")
                    predicted[0] = 0.0
                    projected[0] = 0.0
                    for reverse in T.unroll(4):
                        offset = 3 - reverse
                        values[offset] *= decay[step]
                        predicted[0] = T.ieee_fmaf(values[offset], key[step, column + offset], predicted[0])
                    for shift in T.unroll(5):
                        predicted[0] += T.shfl_xor(predicted[0], 16 >> shift)
                    value = T.cast(qkv[request, step, (2 * key_heads + head) * 128 + row], "float32")
                    delta = (value - predicted[0]) * beta[step]
                    for reverse in T.unroll(4):
                        offset = 3 - reverse
                        values[offset] = T.ieee_fmaf(key[step, column + offset], delta, values[offset])
                        projected[0] = T.ieee_fmaf(values[offset], query[step, column + offset], projected[0])
                    for offset in T.vectorized(4):
                        state[owner * width + step, head, row, column + offset] = values[offset]
                    for shift in T.unroll(5):
                        projected[0] += T.shfl_xor(projected[0], 16 >> shift)
                    if lane == 0:
                        output[request * width + step, head, row] = T.cast(projected[0], "bfloat16")
            else:
                if lane == 0:
                    for step in T.unroll(width):
                        output[request * width + step, head, row] = T.cast(0, "bfloat16")

    return verify_in_place


def try_verify_in_place(
    mixed_qkv: torch.Tensor,
    gate_a: torch.Tensor,
    gate_b: torch.Tensor,
    log_decay: torch.Tensor,
    bias: torch.Tensor,
    state: torch.Tensor,
    checkpoint_indices: torch.Tensor,
    write_indices: torch.Tensor,
    key_heads: int,
    scale: float,
) -> torch.Tensor | None:
    """Read the accepted checkpoint and replace only this request's own slot."""
    if mixed_qkv.ndim != 3 or state.ndim != 4:
        return None
    batch, width, channels = mixed_qkv.shape
    slots, heads, value_dim, key_dim = state.shape
    if (
        not 1 <= width <= _WARPS
        or batch == 0
        or slots == 0
        or slots % width
        or not 0 < key_heads <= heads
        or heads % key_heads
        or (value_dim, key_dim) != (128, 128)
        or channels != (key_heads * 2 + heads) * 128
        or mixed_qkv.device.type != "musa"
        or mixed_qkv.dtype != torch.bfloat16
        or not mixed_qkv.is_contiguous()
        or state.dtype != torch.float32
        or not state.is_contiguous()
        or state.data_ptr() % 16
    ):
        return None
    for tensor, dtype, size in (
        (log_decay, torch.float32, heads),
        (bias, torch.float32, heads),
        (checkpoint_indices, torch.int32, batch),
        (write_indices, torch.int32, batch),
    ):
        if tensor.dtype != dtype or tensor.shape != (size,) or not tensor.is_contiguous():
            return None
    for gate in (gate_a, gate_b):
        if gate.dtype != torch.bfloat16 or gate.shape != (batch * width, heads) or gate.stride(1) != 1:
            return None
    if any(
        tensor.device != mixed_qkv.device
        for tensor in (gate_a, gate_b, log_decay, bias, state, checkpoint_indices, write_indices)
    ):
        return None
    output = mixed_qkv.new_empty((batch * width, heads, 128))
    _verify_kernel(width, key_heads, heads)(
        mixed_qkv,
        gate_a,
        gate_b,
        log_decay,
        bias,
        state,
        checkpoint_indices,
        write_indices,
        output,
        scale,
    )
    return output
