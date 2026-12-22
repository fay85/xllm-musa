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

import tilelang
import tilelang.language as T
import torch

from xllm.python_v2.platforms.musa.ops.tilelang.fused_gated_norm import (
    _PASS_CONFIG,
    _gated_norm_quant_row,
    _gated_norm_row,
)
from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import _FUSION_PASS_CONFIG, _sigmoid_gated_norm_row

_STATE_TILE = 4096


@T.macro
def _publish_verify_checkpoint(
    intermediate: T.Buffer,
    state: T.Buffer,
    indices: T.Buffer,
    request: T.int32,
    step: T.int32,
    block: T.int32,
    state_size: T.int32,
) -> None:
    slot = indices[request]
    if slot > 0:
        for offset in T.Parallel(_STATE_TILE):
            column = block * _STATE_TILE + offset
            if column < state_size:
                state[slot, step, column] = intermediate[request, step, column]


def _verify_checkpoint_views(intermediate: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    requests, width = intermediate.shape[:2]
    state_size = state[0].numel()
    return intermediate.view(requests, width, state_size), state.view(state.shape[0] // width, width, state_size)


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _copy_state_rows_kernel(state_size: int, dtype: str) -> object:
    rows, slots = T.dynamic("rows"), T.dynamic("slots")

    @T.prim_func
    def _kernel(
        source: T.Tensor((rows, state_size), dtype),
        state: T.Tensor((slots, state_size), dtype),
        indices: T.Tensor((rows,), "int32"),
        valid: T.Tensor((rows,), "bool"),
    ) -> None:
        with T.Kernel(T.ceildiv(state_size, 512), rows, threads=256) as (block, row):
            if indices[row] > 0:
                for offset in T.Parallel(512):
                    column = block * 512 + offset
                    if column < state_size:
                        state[indices[row], column] = T.if_then_else(valid[row], source[row, column], T.cast(0, dtype))

    return _kernel


def copy_gdn_state_rows(state: torch.Tensor, read: torch.Tensor, write: torch.Tensor, valid: torch.Tensor) -> None:
    if (
        state.device.type == "musa"
        and state.is_contiguous()
        and state.size(0) > 0
        and ((state.numel() // state.size(0)) * state.element_size()) % 16 == 0
        and hasattr(torch.ops.xllm_ops, "gdn_copy_state_rows")
    ):
        torch.ops.xllm_ops.gdn_copy_state_rows(state, read, write, valid)
        return
    # Gather all sources before writing; compaction can exchange two live slots.
    source = state.index_select(0, read.clamp_min(0).to(torch.long)).contiguous()
    size = source.numel() // read.numel()
    _copy_state_rows_kernel(size, str(state.dtype).removeprefix("torch."))(
        source.view(read.numel(), size), state.view(state.shape[0], size), write, valid
    )


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _scatter_conv_prefix_kernel(history: int, total_history: int, conv_dim: int, dtype: str) -> object:
    rows, slots = T.dynamic("rows"), T.dynamic("slots")
    prefix_size = history * conv_dim

    @T.prim_func
    def _kernel(
        prefix: T.Tensor((rows, prefix_size), dtype),
        state: T.Tensor((slots, total_history, conv_dim), dtype),
        indices: T.Tensor((rows,), "int32"),
    ) -> None:
        with T.Kernel(T.ceildiv(prefix_size, 512), rows, threads=256) as (block, row):
            slot = indices[row]
            if slot > 0:
                for offset in T.Parallel(512):
                    column = block * 512 + offset
                    if column < prefix_size:
                        step = column // conv_dim
                        channel = column % conv_dim
                        state[slot, step, channel] = prefix[row, column]

    return _kernel


def scatter_gdn_conv_prefix(conv_state: torch.Tensor, write: torch.Tensor, conv_prefix: torch.Tensor) -> None:
    """Scatter received [batch, history, conv_dim] conv prefix into conv_state[:, :history, :]."""
    rows = write.numel()
    history, conv_dim = conv_prefix.shape[-2:]
    prefix_rows = conv_prefix.reshape(rows, history * conv_dim).contiguous()
    if conv_state.device.type != "musa":
        mask = write > 0
        if mask.any():
            conv_state[write[mask].to(torch.long), :history, :] = prefix_rows.view(rows, history, conv_dim)[mask]
        return
    _scatter_conv_prefix_kernel(history, conv_state.shape[1], conv_dim, str(conv_state.dtype).removeprefix("torch."))(
        prefix_rows, conv_state, write
    )


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _gather_state_kernel(state_size: int, dtype: str) -> object:
    sequences = T.dynamic("sequences")
    slots = T.dynamic("slots")

    @T.prim_func
    def _kernel(
        state: T.Tensor((slots, state_size), dtype),
        indices: T.Tensor((sequences,), "int32"),
        has_initial: T.Tensor((sequences,), "bool"),
        initial: T.Tensor((sequences, state_size), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(state_size, 512), sequences, threads=256) as (block, sequence):
            for offset in T.Parallel(512):
                column = block * 512 + offset
                if column < state_size:
                    if indices[sequence] > 0 and has_initial[sequence]:
                        initial[sequence, column] = T.cast(state[indices[sequence], column], "float32")
                    else:
                        initial[sequence, column] = 0.0

    return _kernel


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _finalize_state_kernel(state_size: int, output_width: int, dtype: str) -> object:
    sequences = T.dynamic("sequences")
    slots = T.dynamic("slots")
    tokens = T.dynamic("tokens")
    state_blocks = T.ceildiv(state_size, 512)
    output_columns = T.ceildiv(output_width, 512)
    output_blocks = T.ceildiv(tokens, 32) * output_columns

    @T.prim_func
    def _kernel(
        final: T.Tensor((sequences, state_size), "float32"),
        state: T.Tensor((slots, state_size), dtype),
        indices: T.Tensor((sequences,), "int32"),
        cu_seqlens: T.Tensor((sequences + 1,), "int32"),
        output: T.Tensor((tokens, output_width), "bfloat16"),
    ) -> None:
        with T.Kernel(state_blocks + output_blocks, sequences, threads=256) as (block, sequence):
            if block < state_blocks:
                if indices[sequence] > 0:
                    for offset in T.Parallel(512):
                        column = block * 512 + offset
                        if column < state_size:
                            state[indices[sequence], column] = T.cast(final[sequence, column], dtype)
            else:
                output_block = block - state_blocks
                tile = output_block // output_columns
                # Valid sequences need no output work. Tile padding by sequence
                # instead of launching a CTA and binary search for every token.
                if indices[sequence] == 0:
                    for offset in T.Parallel(32 * 512):
                        token = cu_seqlens[sequence] + tile * 32 + offset // 512
                        column = (output_block % output_columns) * 512 + offset % 512
                        if token < cu_seqlens[sequence + 1] and column < output_width:
                            output[token, column] = 0.0

    return _kernel


def prepare_gdn_prefill_state(state: torch.Tensor, indices: torch.Tensor, has_initial: torch.Tensor) -> torch.Tensor:
    initial = torch.empty((indices.numel(), *state.shape[1:]), device=state.device, dtype=torch.float32)
    state_size = initial[0].numel()
    _gather_state_kernel(state_size, str(state.dtype).removeprefix("torch."))(
        state.view(state.shape[0], state_size),
        indices,
        has_initial,
        initial.view(indices.numel(), state_size),
    )
    return initial


def finalize_gdn_prefill_state(
    output: torch.Tensor,
    final: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    state_size = final[0].numel()
    output_width = output.shape[1] * output.shape[2]
    _finalize_state_kernel(state_size, output_width, str(state.dtype).removeprefix("torch."))(
        final.view(indices.numel(), state_size),
        state.view(state.shape[0], state_size),
        indices,
        cu_seqlens,
        output.view(output.shape[0], output_width),
    )
    return output


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _publish_verify_checkpoints_kernel(state_size: int, width: int) -> object:
    requests, slots = T.dynamic("requests"), T.dynamic("slots")

    @T.prim_func
    def _kernel(
        intermediate: T.Tensor((requests, width, state_size), "float32"),
        state: T.Tensor((slots, width, state_size), "float32"),
        write_indices: T.Tensor((requests,), "int32"),
    ) -> None:
        with T.Kernel(T.ceildiv(state_size, _STATE_TILE), width, requests, threads=256) as (block, step, request):
            _publish_verify_checkpoint(intermediate, state, write_indices, request, step, block, state_size)

    return _kernel


def publish_gdn_verify_checkpoints(
    intermediate: torch.Tensor, state: torch.Tensor, write_indices: torch.Tensor
) -> None:
    """Publish after all accepted-state reads, including when slots exchange owners."""
    intermediate, state = _verify_checkpoint_views(intermediate, state)
    _, width, state_size = intermediate.shape
    _publish_verify_checkpoints_kernel(state_size, width)(intermediate, state, write_indices)


def _verify_checkpoints_and_norm(state_size: int, heads: int, width: int, sigmoid_gate: bool = False) -> object:
    sequences = T.dynamic("sequences")
    slots = T.dynamic("slots")
    z_stride = T.dynamic("z_stride")
    state_blocks = T.ceildiv(state_size, _STATE_TILE)

    @T.prim_func
    def _kernel(
        intermediate: T.Tensor((sequences, width, state_size), "float32"),
        state: T.Tensor((slots, width, state_size), "float32"),
        indices: T.Tensor((sequences,), "int32"),
        output: T.Tensor((sequences * width, heads, 128), "bfloat16"),
        z: T.StridedTensor((sequences * width, heads, 128), (z_stride, 128, 1), "bfloat16"),
        weight: T.Tensor((128,), "bfloat16"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(state_blocks + T.ceildiv(heads, 8), width, sequences, threads=256) as (block, step, sequence):
            if block < state_blocks:
                _publish_verify_checkpoint(intermediate, state, indices, sequence, step, block, state_size)
            else:
                thread = T.get_thread_binding()
                head = (block - state_blocks) * 8 + thread // 32
                if head < heads:
                    row = sequence * width + step
                    if sigmoid_gate:
                        _sigmoid_gated_norm_row(output, z, weight, output, row, head, thread % 32, eps)
                    else:
                        _gated_norm_row(output, z, weight, output, row, head, thread % 32, eps)

    return _kernel


_publish_verify_checkpoints_and_norm_kernel = tilelang.jit(pass_configs=_PASS_CONFIG)(_verify_checkpoints_and_norm)
_publish_verify_checkpoints_and_sigmoid_norm_kernel = tilelang.jit(pass_configs=_FUSION_PASS_CONFIG)(
    _verify_checkpoints_and_norm
)


def publish_gdn_verify_checkpoints_and_norm(
    intermediate: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    sigmoid_gate: bool = False,
) -> torch.Tensor:
    """Publish after all recurrence reads and normalize the BF16 output in place."""
    intermediate, state = _verify_checkpoint_views(intermediate, state)
    _, width, state_size = intermediate.shape
    compile_kernel = (
        _publish_verify_checkpoints_and_sigmoid_norm_kernel
        if sigmoid_gate
        else _publish_verify_checkpoints_and_norm_kernel
    )
    compile_kernel(state_size, output.shape[1], width, sigmoid_gate)(
        intermediate,
        state,
        indices,
        output,
        z,
        weight,
        eps,
    )
    return output


@tilelang.jit(pass_configs=_PASS_CONFIG)
def _publish_verify_checkpoints_and_norm_fp8_kernel(state_size: int, heads: int, width: int) -> object:
    sequences = T.dynamic("sequences")
    slots = T.dynamic("slots")
    z_stride = T.dynamic("z_stride")
    state_blocks = T.ceildiv(state_size, _STATE_TILE)

    @T.prim_func
    def _kernel(
        intermediate: T.Tensor((sequences, width, state_size), "float32"),
        state: T.Tensor((slots, width, state_size), "float32"),
        indices: T.Tensor((sequences,), "int32"),
        output: T.Tensor((sequences * width, heads, 128), "bfloat16"),
        z: T.StridedTensor((sequences * width, heads, 128), (z_stride, 128, 1), "bfloat16"),
        weight: T.Tensor((128,), "bfloat16"),
        quantized: T.Tensor((sequences * width, heads, 128), "float8_e4m3fn"),
        scales: T.Tensor((sequences * width, heads), "float32"),
        eps: T.float32,
    ) -> None:
        with T.Kernel(state_blocks + T.ceildiv(heads, 8), width, sequences, threads=256) as (block, step, sequence):
            if block < state_blocks:
                _publish_verify_checkpoint(intermediate, state, indices, sequence, step, block, state_size)
            else:
                thread = T.get_thread_binding()
                head = (block - state_blocks) * 8 + thread // 32
                if head < heads:
                    _gated_norm_quant_row(
                        output, z, weight, quantized, scales, sequence * width + step, head, thread % 32, eps
                    )

    return _kernel


def publish_gdn_verify_checkpoints_and_norm_fp8(
    intermediate: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    output: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Publish identical FP32 checkpoints and produce rounded-norm FP8 groups."""
    intermediate, state = _verify_checkpoint_views(intermediate, state)
    _, width, state_size = intermediate.shape
    rows, heads = output.shape[:2]
    quantized = torch.empty(output.shape, dtype=torch.float8_e4m3fn, device=output.device)
    scales = torch.empty((rows, heads), dtype=torch.float32, device=output.device)
    _publish_verify_checkpoints_and_norm_fp8_kernel(state_size, heads, width)(
        intermediate,
        state,
        indices,
        output,
        z,
        weight,
        quantized,
        scales,
        eps,
    )
    return quantized.view(rows, heads * 128), scales
