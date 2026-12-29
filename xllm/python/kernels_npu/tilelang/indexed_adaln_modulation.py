#!/usr/bin/env python3

# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

import sys
from pathlib import Path

import tilelang
import tilelang.language as T

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.logger import logger
from xllm.python.kernels_npu.tilelang.utils import (
    detect_vec_core_num,
    mte2_notify_v,
    mte2_wait_v,
    mte3_wait_v,
    v_notify_mte2,
    v_notify_mte3,
    v_wait_mte2,
)

DEFAULT_DTYPE = "bf16"
SUPPORTED_HIDDEN_SIZES = (3072, 4096, 5120, 5376)
OP_MODE_SCALE_SHIFT = 0
OP_MODE_GATE_MUL = 1
OP_MODE_GATED_ADD = 2
SUPPORTED_OP_MODES = (
    OP_MODE_SCALE_SHIFT,
    OP_MODE_GATE_MUL,
    OP_MODE_GATED_ADD,
)
ADALN_MODULATION_TERMS = 6
VEC_NUM = 2
MAX_COMPILE_SEQ_LEN = 262_144
MAX_COMPILE_MOD_ROWS = 4096
REF_CHECK_SEQ_LENS = (1, 17, 257)

KERNEL_PASS_CONFIGS = {
    "tl.ascend_auto_sync": False,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": False,
    "tl.ascend_auto_cv_combine": False,
}


def _build_scale_shift_kernel(hidden_size: int, vec_core_num: int):
    block_num = vec_core_num // VEC_NUM
    task_num = vec_core_num
    max_flat_elems = MAX_COMPILE_SEQ_LEN * hidden_size
    max_table_elems = MAX_COMPILE_MOD_ROWS * ADALN_MODULATION_TERMS * hidden_size

    @T.prim_func
    def indexed_adaln_modulation_kernel(
        x_in: T.Tensor((max_flat_elems,), "bfloat16"),
        residual_in: T.Tensor((max_flat_elems,), "bfloat16"),
        table: T.Tensor((max_table_elems,), "bfloat16"),
        indices: T.Tensor((MAX_COMPILE_SEQ_LEN,), "int32"),
        y_out: T.Tensor((max_flat_elems,), "bfloat16"),
        seq_len: T.int32,
        has_indices: T.int32,
        term0: T.int32,
        term1: T.int32,
    ):
        with T.Kernel(block_num, is_npu=True) as (cid, vid):
            task_id = cid * VEC_NUM + vid
            rows_per_core = (((seq_len + task_num - 1) // task_num) + 7) // 8 * 8
            r0 = task_id * rows_per_core
            rows_left = T.if_then_else(seq_len > r0, seq_len - r0, 0)
            nrows = T.if_then_else(rows_left < rows_per_core, rows_left, rows_per_core)

            with T.Scope("V"):
                # Touch residual_in metadata only in dead branch to keep uniform 9-arg ABI.
                with T.If(seq_len < 0), T.Then():
                    y_out[0] = residual_in[0]

                with T.If(nrows > 0), T.Then():
                    with T.If(has_indices != 0), T.Then():
                        T.tile.datacachecleanandinvalid_experiment(
                            indices, "ENTIRE_DATA_CACHE", "CACHELINE_OUT"
                        )

                    xh0 = T.alloc_ub((hidden_size,), "bfloat16")
                    xh1 = T.alloc_ub((hidden_size,), "bfloat16")
                    yh0 = T.alloc_ub((hidden_size,), "bfloat16")
                    yh1 = T.alloc_ub((hidden_size,), "bfloat16")
                    mod_h = T.alloc_ub((hidden_size,), "bfloat16")
                    xf = T.alloc_ub((hidden_size,), "float32")
                    sh_f = T.alloc_ub((hidden_size,), "float32")
                    sc_f = T.alloc_ub((hidden_size,), "float32")
                    cached_m = T.alloc_ub((8,), "int32")
                    T.tile.fill(cached_m, -1)
                    T.pipe_barrier("all")

                    T.copy(x_in[r0 * hidden_size], xh0)
                    mte2_notify_v(0)

                    for i in T.serial(nrows):
                        slot = i % 2
                        with T.If(i + 1 < nrows), T.Then():
                            with T.If(slot == 0):
                                with T.Then():
                                    with T.If(i >= 1), T.Then():
                                        mte2_wait_v(1)
                                    T.copy(x_in[(r0 + i + 1) * hidden_size], xh1)
                                    mte2_notify_v(1)
                                with T.Else():
                                    mte2_wait_v(0)
                                    T.copy(x_in[(r0 + i + 1) * hidden_size], xh0)
                                    mte2_notify_v(0)

                        m = T.if_then_else(has_indices != 0, indices[r0 + i], 0)
                        prev_m = cached_m[0]
                        with T.If(m != prev_m), T.Then():
                            T.pipe_barrier("all")
                            cached_m[0] = m
                            base0 = (m * ADALN_MODULATION_TERMS + term0) * hidden_size
                            base1 = (m * ADALN_MODULATION_TERMS + term1) * hidden_size
                            T.pipe_barrier("all")
                            T.copy(table[base0], mod_h)
                            T.pipe_barrier("all")
                            T.tile.cast(sh_f, mod_h, "CAST_NONE", hidden_size)
                            T.pipe_barrier("all")
                            T.copy(table[base1], mod_h)
                            T.pipe_barrier("all")
                            T.tile.cast(sc_f, mod_h, "CAST_NONE", hidden_size)
                            T.tile.add(sc_f, sc_f, 1.0)
                            T.tile.cast(mod_h, sc_f, "CAST_RINT", hidden_size)
                            T.tile.cast(sc_f, mod_h, "CAST_NONE", hidden_size)
                            T.pipe_barrier("all")

                        with T.If(slot == 0):
                            with T.Then():
                                v_wait_mte2(0)
                                T.tile.cast(xf, xh0, "CAST_NONE", hidden_size)
                                with T.If(i + 2 < nrows), T.Then():
                                    v_notify_mte2(0)
                                T.tile.mul(xf, xf, sc_f)
                                T.tile.add(xf, xf, sh_f)
                                with T.If(i >= 2), T.Then():
                                    T.wait_flag("mte3", "v", 0)
                                T.tile.cast(yh0, xf, "CAST_RINT", hidden_size)
                                v_notify_mte3(0)
                                mte3_wait_v(0)
                                T.copy(yh0, y_out[(r0 + i) * hidden_size])
                                with T.If(i + 2 < nrows), T.Then():
                                    T.set_flag("mte3", "v", 0)
                            with T.Else():
                                v_wait_mte2(1)
                                T.tile.cast(xf, xh1, "CAST_NONE", hidden_size)
                                with T.If(i + 2 < nrows), T.Then():
                                    v_notify_mte2(1)
                                T.tile.mul(xf, xf, sc_f)
                                T.tile.add(xf, xf, sh_f)
                                with T.If(i >= 2), T.Then():
                                    T.wait_flag("mte3", "v", 1)
                                T.tile.cast(yh1, xf, "CAST_RINT", hidden_size)
                                v_notify_mte3(1)
                                mte3_wait_v(1)
                                T.copy(yh1, y_out[(r0 + i) * hidden_size])
                                with T.If(i + 2 < nrows), T.Then():
                                    T.set_flag("mte3", "v", 1)

    return indexed_adaln_modulation_kernel


def _build_gate_mul_kernel(hidden_size: int, vec_core_num: int):
    block_num = vec_core_num // VEC_NUM
    task_num = vec_core_num
    max_flat_elems = MAX_COMPILE_SEQ_LEN * hidden_size
    max_table_elems = MAX_COMPILE_MOD_ROWS * ADALN_MODULATION_TERMS * hidden_size

    @T.prim_func
    def indexed_adaln_modulation_kernel(
        x_in: T.Tensor((max_flat_elems,), "bfloat16"),
        residual_in: T.Tensor((max_flat_elems,), "bfloat16"),
        table: T.Tensor((max_table_elems,), "bfloat16"),
        indices: T.Tensor((MAX_COMPILE_SEQ_LEN,), "int32"),
        y_out: T.Tensor((max_flat_elems,), "bfloat16"),
        seq_len: T.int32,
        has_indices: T.int32,
        term0: T.int32,
        term1: T.int32,
    ):
        with T.Kernel(block_num, is_npu=True) as (cid, vid):
            task_id = cid * VEC_NUM + vid
            rows_per_core = (((seq_len + task_num - 1) // task_num) + 7) // 8 * 8
            r0 = task_id * rows_per_core
            rows_left = T.if_then_else(seq_len > r0, seq_len - r0, 0)
            nrows = T.if_then_else(rows_left < rows_per_core, rows_left, rows_per_core)

            with T.Scope("V"):
                with T.If(seq_len < 0), T.Then():
                    y_out[term1] = residual_in[0]

                with T.If(nrows > 0), T.Then():
                    with T.If(has_indices != 0), T.Then():
                        T.tile.datacachecleanandinvalid_experiment(
                            indices, "ENTIRE_DATA_CACHE", "CACHELINE_OUT"
                        )

                    xh0 = T.alloc_ub((hidden_size,), "bfloat16")
                    xh1 = T.alloc_ub((hidden_size,), "bfloat16")
                    yh0 = T.alloc_ub((hidden_size,), "bfloat16")
                    yh1 = T.alloc_ub((hidden_size,), "bfloat16")
                    mod_h = T.alloc_ub((hidden_size,), "bfloat16")
                    xf = T.alloc_ub((hidden_size,), "float32")
                    gf = T.alloc_ub((hidden_size,), "float32")
                    cached_m = T.alloc_ub((8,), "int32")
                    T.tile.fill(cached_m, -1)
                    T.pipe_barrier("all")

                    T.copy(x_in[r0 * hidden_size], xh0)
                    mte2_notify_v(0)

                    for i in T.serial(nrows):
                        slot = i % 2
                        with T.If(i + 1 < nrows), T.Then():
                            with T.If(slot == 0):
                                with T.Then():
                                    with T.If(i >= 1), T.Then():
                                        mte2_wait_v(1)
                                    T.copy(x_in[(r0 + i + 1) * hidden_size], xh1)
                                    mte2_notify_v(1)
                                with T.Else():
                                    mte2_wait_v(0)
                                    T.copy(x_in[(r0 + i + 1) * hidden_size], xh0)
                                    mte2_notify_v(0)

                        m = T.if_then_else(has_indices != 0, indices[r0 + i], 0)
                        prev_m = cached_m[0]
                        with T.If(m != prev_m), T.Then():
                            T.pipe_barrier("all")
                            cached_m[0] = m
                            base0 = (m * ADALN_MODULATION_TERMS + term0) * hidden_size
                            T.pipe_barrier("all")
                            T.copy(table[base0], mod_h)
                            T.pipe_barrier("all")
                            T.tile.cast(gf, mod_h, "CAST_NONE", hidden_size)
                            T.pipe_barrier("all")

                        with T.If(slot == 0):
                            with T.Then():
                                v_wait_mte2(0)
                                T.tile.cast(xf, xh0, "CAST_NONE", hidden_size)
                                with T.If(i + 2 < nrows), T.Then():
                                    v_notify_mte2(0)
                                T.tile.mul(xf, xf, gf)
                                with T.If(i >= 2), T.Then():
                                    T.wait_flag("mte3", "v", 0)
                                T.tile.cast(yh0, xf, "CAST_RINT", hidden_size)
                                v_notify_mte3(0)
                                mte3_wait_v(0)
                                T.copy(yh0, y_out[(r0 + i) * hidden_size])
                                with T.If(i + 2 < nrows), T.Then():
                                    T.set_flag("mte3", "v", 0)
                            with T.Else():
                                v_wait_mte2(1)
                                T.tile.cast(xf, xh1, "CAST_NONE", hidden_size)
                                with T.If(i + 2 < nrows), T.Then():
                                    v_notify_mte2(1)
                                T.tile.mul(xf, xf, gf)
                                with T.If(i >= 2), T.Then():
                                    T.wait_flag("mte3", "v", 1)
                                T.tile.cast(yh1, xf, "CAST_RINT", hidden_size)
                                v_notify_mte3(1)
                                mte3_wait_v(1)
                                T.copy(yh1, y_out[(r0 + i) * hidden_size])
                                with T.If(i + 2 < nrows), T.Then():
                                    T.set_flag("mte3", "v", 1)

    return indexed_adaln_modulation_kernel


def _build_gated_add_kernel(hidden_size: int, vec_core_num: int):
    block_num = vec_core_num // VEC_NUM
    task_num = vec_core_num
    max_flat_elems = MAX_COMPILE_SEQ_LEN * hidden_size
    max_table_elems = MAX_COMPILE_MOD_ROWS * ADALN_MODULATION_TERMS * hidden_size

    @T.prim_func
    def indexed_adaln_modulation_kernel(
        x_in: T.Tensor((max_flat_elems,), "bfloat16"),
        residual_in: T.Tensor((max_flat_elems,), "bfloat16"),
        table: T.Tensor((max_table_elems,), "bfloat16"),
        indices: T.Tensor((MAX_COMPILE_SEQ_LEN,), "int32"),
        y_out: T.Tensor((max_flat_elems,), "bfloat16"),
        seq_len: T.int32,
        has_indices: T.int32,
        term0: T.int32,
        term1: T.int32,
    ):
        with T.Kernel(block_num, is_npu=True) as (cid, vid):
            task_id = cid * VEC_NUM + vid
            rows_per_core = (((seq_len + task_num - 1) // task_num) + 7) // 8 * 8
            r0 = task_id * rows_per_core
            rows_left = T.if_then_else(seq_len > r0, seq_len - r0, 0)
            nrows = T.if_then_else(rows_left < rows_per_core, rows_left, rows_per_core)

            with T.Scope("V"):
                with T.If(seq_len < 0), T.Then():
                    y_out[term1] = x_in[0]

                with T.If(nrows > 0), T.Then():
                    with T.If(has_indices != 0), T.Then():
                        T.tile.datacachecleanandinvalid_experiment(
                            indices, "ENTIRE_DATA_CACHE", "CACHELINE_OUT"
                        )

                    xh0 = T.alloc_ub((hidden_size,), "bfloat16")
                    xh1 = T.alloc_ub((hidden_size,), "bfloat16")
                    rh0 = T.alloc_ub((hidden_size,), "bfloat16")
                    rh1 = T.alloc_ub((hidden_size,), "bfloat16")
                    yh0 = T.alloc_ub((hidden_size,), "bfloat16")
                    yh1 = T.alloc_ub((hidden_size,), "bfloat16")
                    mod_h = T.alloc_ub((hidden_size,), "bfloat16")
                    xf = T.alloc_ub((hidden_size,), "float32")
                    rf = T.alloc_ub((hidden_size,), "float32")
                    gf = T.alloc_ub((hidden_size,), "float32")
                    cached_m = T.alloc_ub((8,), "int32")
                    T.tile.fill(cached_m, -1)
                    T.pipe_barrier("all")

                    T.copy(x_in[r0 * hidden_size], xh0)
                    T.copy(residual_in[r0 * hidden_size], rh0)
                    mte2_notify_v(0)

                    for i in T.serial(nrows):
                        slot = i % 2
                        with T.If(i + 1 < nrows), T.Then():
                            with T.If(slot == 0):
                                with T.Then():
                                    with T.If(i >= 1), T.Then():
                                        mte2_wait_v(1)
                                    T.copy(x_in[(r0 + i + 1) * hidden_size], xh1)
                                    T.copy(
                                        residual_in[(r0 + i + 1) * hidden_size],
                                        rh1,
                                    )
                                    mte2_notify_v(1)
                                with T.Else():
                                    mte2_wait_v(0)
                                    T.copy(x_in[(r0 + i + 1) * hidden_size], xh0)
                                    T.copy(
                                        residual_in[(r0 + i + 1) * hidden_size],
                                        rh0,
                                    )
                                    mte2_notify_v(0)

                        m = T.if_then_else(has_indices != 0, indices[r0 + i], 0)
                        prev_m = cached_m[0]
                        with T.If(m != prev_m), T.Then():
                            T.pipe_barrier("all")
                            cached_m[0] = m
                            base0 = (m * ADALN_MODULATION_TERMS + term0) * hidden_size
                            T.pipe_barrier("all")
                            T.copy(table[base0], mod_h)
                            T.pipe_barrier("all")
                            T.tile.cast(gf, mod_h, "CAST_NONE", hidden_size)
                            T.pipe_barrier("all")

                        with T.If(slot == 0):
                            with T.Then():
                                v_wait_mte2(0)
                                T.tile.cast(xf, xh0, "CAST_NONE", hidden_size)
                                T.tile.cast(rf, rh0, "CAST_NONE", hidden_size)
                                with T.If(i + 2 < nrows), T.Then():
                                    v_notify_mte2(0)
                                T.tile.mul(xf, xf, gf)
                                T.tile.add(xf, rf, xf)
                                with T.If(i >= 2), T.Then():
                                    T.wait_flag("mte3", "v", 0)
                                T.tile.cast(yh0, xf, "CAST_RINT", hidden_size)
                                v_notify_mte3(0)
                                mte3_wait_v(0)
                                T.copy(yh0, y_out[(r0 + i) * hidden_size])
                                with T.If(i + 2 < nrows), T.Then():
                                    T.set_flag("mte3", "v", 0)
                            with T.Else():
                                v_wait_mte2(1)
                                T.tile.cast(xf, xh1, "CAST_NONE", hidden_size)
                                T.tile.cast(rf, rh1, "CAST_NONE", hidden_size)
                                with T.If(i + 2 < nrows), T.Then():
                                    v_notify_mte2(1)
                                T.tile.mul(xf, xf, gf)
                                T.tile.add(xf, rf, xf)
                                with T.If(i >= 2), T.Then():
                                    T.wait_flag("mte3", "v", 1)
                                T.tile.cast(yh1, xf, "CAST_RINT", hidden_size)
                                v_notify_mte3(1)
                                mte3_wait_v(1)
                                T.copy(yh1, y_out[(r0 + i) * hidden_size])
                                with T.If(i + 2 < nrows), T.Then():
                                    T.set_flag("mte3", "v", 1)

    return indexed_adaln_modulation_kernel


def build_indexed_adaln_modulation_kernel(
    *,
    hidden_size: int,
    op_mode: int,
    vec_core_num: int,
):
    if hidden_size not in SUPPORTED_HIDDEN_SIZES:
        raise ValueError(
            f"indexed_adaln_modulation only supports hidden_size in "
            f"{SUPPORTED_HIDDEN_SIZES}, got {hidden_size}"
        )
    if op_mode not in SUPPORTED_OP_MODES:
        raise ValueError(
            f"indexed_adaln_modulation only supports op_mode in "
            f"{SUPPORTED_OP_MODES}, got {op_mode}"
        )
    if vec_core_num <= 0 or vec_core_num % VEC_NUM != 0:
        raise ValueError(
            f"vec_core_num({vec_core_num}) must be positive and divisible by {VEC_NUM}"
        )
    if op_mode == OP_MODE_SCALE_SHIFT:
        return _build_scale_shift_kernel(hidden_size, vec_core_num)
    if op_mode == OP_MODE_GATE_MUL:
        return _build_gate_mul_kernel(hidden_size, vec_core_num)
    return _build_gated_add_kernel(hidden_size, vec_core_num)


@tilelang.jit(pass_configs=KERNEL_PASS_CONFIGS)
def indexed_adaln_modulation_kernel_jit(
    hidden_size: int,
    op_mode: int,
    vec_core_num: int,
):
    return build_indexed_adaln_modulation_kernel(
        hidden_size=hidden_size,
        op_mode=op_mode,
        vec_core_num=vec_core_num,
    )


def _torch_indexed_adaln_ref(
    *,
    x: "torch.Tensor",
    residual: "torch.Tensor",
    table: "torch.Tensor",
    indices: "torch.Tensor | None",
    op_mode: int,
    term0: int,
    term1: int,
) -> "torch.Tensor":
    import torch

    if indices is not None:
        idx_i64 = indices.to(torch.int64)
        mod0 = table[:, term0, :].index_select(0, idx_i64).unsqueeze(0)
        mod1 = table[:, term1, :].index_select(0, idx_i64).unsqueeze(0)
    else:
        mod0 = table[0:1, term0, :].unsqueeze(1)
        mod1 = table[0:1, term1, :].unsqueeze(1)

    if op_mode == OP_MODE_SCALE_SHIFT:
        scale = (1.0 + mod1).to(torch.float32)
        return (x.to(torch.float32) * scale + mod0.to(torch.float32)).to(
            torch.bfloat16
        )
    if op_mode == OP_MODE_GATE_MUL:
        return (x.to(torch.float32) * mod0.to(torch.float32)).to(torch.bfloat16)
    return (
        residual.to(torch.float32)
        + x.to(torch.float32) * mod0.to(torch.float32)
    ).to(torch.bfloat16)


def _run_ref_check(
    *,
    hidden_size: int,
    op_mode: int,
    vec_core_num: int | None = None,
) -> None:
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        logger.warning(
            "Skip indexed_adaln_modulation reference check: NPU is not available"
        )
        return

    resolved_cores = vec_core_num or detect_vec_core_num()
    kernel = indexed_adaln_modulation_kernel_jit(
        hidden_size=hidden_size,
        op_mode=op_mode,
        vec_core_num=resolved_cores,
    )
    device = torch.device("npu")
    torch.manual_seed(2026)

    for seq_len in REF_CHECK_SEQ_LENS:
        for use_indices in (False, True):
            x = torch.randn((1, seq_len, hidden_size), device=device, dtype=torch.bfloat16)
            residual = torch.randn(
                (1, seq_len, hidden_size), device=device, dtype=torch.bfloat16
            )
            table = torch.randn(
                (3, ADALN_MODULATION_TERMS, hidden_size),
                device=device,
                dtype=torch.bfloat16,
            )
            indices = (
                torch.randint(0, 3, (seq_len,), device=device, dtype=torch.int32)
                if use_indices
                else None
            )
            idx_arg = (
                indices
                if indices is not None
                else torch.zeros((1,), device=device, dtype=torch.int32)
            )
            term0 = (
                0
                if op_mode == OP_MODE_SCALE_SHIFT
                else (2 if op_mode == OP_MODE_GATE_MUL else 5)
            )
            term1 = 1 if op_mode == OP_MODE_SCALE_SHIFT else 0

            expected = _torch_indexed_adaln_ref(
                x=x,
                residual=residual,
                table=table,
                indices=indices,
                op_mode=op_mode,
                term0=term0,
                term1=term1,
            )
            if op_mode in (OP_MODE_SCALE_SHIFT, OP_MODE_GATE_MUL):
                actual = x.clone()
                kernel(
                    actual.view(-1),
                    actual.view(-1),
                    table.view(-1),
                    idx_arg,
                    actual.view(-1),
                    seq_len,
                    1 if use_indices else 0,
                    term0,
                    term1,
                )
            else:
                actual = torch.empty_like(x)
                kernel(
                    x.view(-1),
                    residual.view(-1),
                    table.view(-1),
                    idx_arg,
                    actual.view(-1),
                    seq_len,
                    1 if use_indices else 0,
                    term0,
                    term1,
                )
            torch.npu.synchronize()
            if not torch.equal(actual, expected):
                max_diff = (actual.float() - expected.float()).abs().max().item()
                raise AssertionError(
                    f"indexed_adaln_modulation mismatch for hidden_size={hidden_size}, "
                    f"op_mode={op_mode}, seq_len={seq_len}, use_indices={use_indices}: "
                    f"max_diff={max_diff}"
                )

    logger.info(
        f"indexed_adaln_modulation matches reference bitwise (hidden_size={hidden_size}, op_mode={op_mode})"
    )
