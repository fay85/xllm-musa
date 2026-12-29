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
    mte2_wait_mte3,
    mte2_wait_v,
    mte3_notify_mte2,
    mte3_notify_v,
    mte3_wait_v,
    v_notify_mte2,
    v_notify_mte3,
    v_wait_mte2,
    v_wait_mte3,
)

DEFAULT_DTYPE = "bf16"
SUPPORTED_HEAD_DIM = 128
SUPPORTED_ROPE_DIM = 96
# Shard head counts for MiniMax-H3 (56 total heads across SP/TP = 8, 4, 2, 1).
SUPPORTED_NUM_HEADS = (7, 14, 28, 56)
VEC_NUM = 2
MAX_COMPILE_SEQ_LEN = 131_072
MAX_COMPILE_QK_ELEMS = 1_073_741_824
REF_CHECK_SEQ_LENS = (1, 7, 65)

KERNEL_PASS_CONFIGS = {
    "tl.ascend_auto_sync": False,
    "tl.ascend_memory_planning": True,
    "tl.ascend_auto_cross_core_sync": False,
    "tl.ascend_auto_cv_combine": False,
}


def _select_tile_s(num_heads: int) -> int:
    return 1 if num_heads > 28 else 4


def build_fused_qk_rope_transpose_kernel(
    *,
    head_dim: int,
    rope_dim: int,
    num_heads: int,
    vec_core_num: int,
):
    if head_dim != SUPPORTED_HEAD_DIM or rope_dim != SUPPORTED_ROPE_DIM:
        raise ValueError(
            f"fused_qk_rope_transpose only supports head_dim={SUPPORTED_HEAD_DIM}, "
            f"rope_dim={SUPPORTED_ROPE_DIM}, got ({head_dim}, {rope_dim})"
        )
    if num_heads not in SUPPORTED_NUM_HEADS:
        raise ValueError(
            f"fused_qk_rope_transpose only supports num_heads in "
            f"{SUPPORTED_NUM_HEADS}, got {num_heads}"
        )
    if vec_core_num <= 0 or vec_core_num % VEC_NUM != 0:
        raise ValueError(
            f"vec_core_num({vec_core_num}) must be positive and divisible by {VEC_NUM}"
        )

    half_rope_dim = rope_dim // 2
    row_elems = num_heads * head_dim
    heads_rope_elems = num_heads * rope_dim
    tile_s = _select_tile_s(num_heads)
    tile_elems = tile_s * row_elems
    tile_cs_elems = tile_s * rope_dim
    tile_head_span = tile_s * head_dim
    block_num = vec_core_num // VEC_NUM
    task_num = vec_core_num
    max_cs_elems = MAX_COMPILE_SEQ_LEN * rope_dim

    @T.macro
    def process_qk_tile(
        in_tensor,
        out_tensor,
        xh_ub,
        xf_ub,
        yh_ub,
        cf_all_ub,
        sf_all_ub,
        cos_flat_ub,
        sin_flat_ub,
        rope_orig_ub,
        rope_swap_ub,
        s0,
        cur_bs,
        seq_len,
        in_s_stride,
        contiguous_rows,
    ):
        with T.If(contiguous_rows):
            with T.Then():
                with T.If(cur_bs == tile_s):
                    with T.Then():
                        T.copy(in_tensor[s0 * row_elems], xh_ub)
                    with T.Else():
                        for r in T.serial(cur_bs):
                            T.copy(
                                in_tensor[(s0 + r) * row_elems],
                                xh_ub[r * row_elems : (r + 1) * row_elems],
                            )
            with T.Else():
                for r in T.serial(cur_bs):
                    T.copy(
                        in_tensor[(s0 + r) * in_s_stride],
                        xh_ub[r * row_elems : (r + 1) * row_elems],
                    )

        mte2_notify_v(2)
        v_wait_mte2(2)
        T.tile.cast(xf_ub, xh_ub, "CAST_NONE", tile_elems)
        T.pipe_barrier("v")

        for r in T.serial(cur_bs):
            cs_off = r * rope_dim
            x_row_off = r * row_elems
            for h in T.serial(num_heads):
                h_rope_off = h * rope_dim
                x_head_off = x_row_off + h * head_dim
                T.copy(
                    cf_all_ub[cs_off],
                    cos_flat_ub[h_rope_off : h_rope_off + rope_dim],
                )
                T.copy(
                    sf_all_ub[cs_off],
                    sin_flat_ub[h_rope_off : h_rope_off + rope_dim],
                )
                T.copy(
                    xf_ub[x_head_off],
                    rope_orig_ub[h_rope_off : h_rope_off + rope_dim],
                )
                T.copy(
                    xf_ub[x_head_off + half_rope_dim],
                    rope_swap_ub[h_rope_off : h_rope_off + half_rope_dim],
                )
                T.copy(
                    xf_ub[x_head_off],
                    rope_swap_ub[
                        h_rope_off + half_rope_dim : h_rope_off + rope_dim
                    ],
                )
            T.pipe_barrier("v")
            T.tile.mul(rope_orig_ub, rope_orig_ub, cos_flat_ub)
            T.tile.mul(rope_swap_ub, rope_swap_ub, sin_flat_ub)
            T.pipe_barrier("v")
            T.tile.add(rope_orig_ub, rope_orig_ub, rope_swap_ub)
            T.pipe_barrier("v")
            for h in T.serial(num_heads):
                h_rope_off = h * rope_dim
                x_head_off = x_row_off + h * head_dim
                T.copy(
                    rope_orig_ub[h_rope_off],
                    xf_ub[x_head_off : x_head_off + rope_dim],
                )
            T.pipe_barrier("v")

        T.tile.cast(xh_ub, xf_ub, "CAST_RINT", tile_elems)
        T.pipe_barrier("v")

        for h in T.serial(num_heads):
            for r in T.serial(cur_bs):
                src_off = r * row_elems + h * head_dim
                dst_ub_off = h * tile_head_span + r * head_dim
                T.copy(
                    xh_ub[src_off],
                    yh_ub[dst_ub_off : dst_ub_off + head_dim],
                )

        v_notify_mte3(2)
        v_notify_mte2(2)
        mte2_wait_v(2)
        mte3_wait_v(2)

        with T.If(cur_bs == tile_s):
            with T.Then():
                for h in T.serial(num_heads):
                    dst_off = (h * seq_len + s0) * head_dim
                    T.copy(
                        yh_ub[h * tile_head_span : (h + 1) * tile_head_span],
                        out_tensor[dst_off],
                    )
            with T.Else():
                for h in T.serial(num_heads):
                    for r in T.serial(cur_bs):
                        dst_off = (h * seq_len + s0 + r) * head_dim
                        src_ub_off = h * tile_head_span + r * head_dim
                        T.copy(
                            yh_ub[src_ub_off : src_ub_off + head_dim],
                            out_tensor[dst_off],
                        )

        mte3_notify_v(3)
        mte3_notify_mte2(3)
        v_wait_mte3(3)
        mte2_wait_mte3(3)

    @T.prim_func
    def fused_qk_rope_transpose_kernel(
        q_in: T.Tensor((MAX_COMPILE_QK_ELEMS,), "bfloat16"),
        k_in: T.Tensor((MAX_COMPILE_QK_ELEMS,), "bfloat16"),
        cos_in: T.Tensor((max_cs_elems,), "bfloat16"),
        sin_in: T.Tensor((max_cs_elems,), "bfloat16"),
        q_out: T.Tensor((MAX_COMPILE_QK_ELEMS,), "bfloat16"),
        k_out: T.Tensor((MAX_COMPILE_QK_ELEMS,), "bfloat16"),
        seq_len: T.int32,
        in_s_stride: T.int32,
    ):
        with T.Kernel(block_num, is_npu=True) as (cid, vid):
            task_id = cid * VEC_NUM + vid
            s_per_core = (seq_len + task_num - 1) // task_num
            s_start = task_id * s_per_core
            s_left = T.if_then_else(seq_len > s_start, seq_len - s_start, 0)
            my_s = T.if_then_else(s_left < s_per_core, s_left, s_per_core)
            num_tiles = (my_s + tile_s - 1) // tile_s
            contiguous_rows = in_s_stride == row_elems

            with T.Scope("V"):
                xh_ub = T.alloc_ub((tile_elems,), "bfloat16")
                yh_ub = T.alloc_ub((tile_elems,), "bfloat16")
                xf_ub = T.alloc_ub((tile_elems,), "float32")
                csh_ub = T.alloc_ub((tile_cs_elems,), "bfloat16")
                cf_all_ub = T.alloc_ub((tile_cs_elems,), "float32")
                sf_all_ub = T.alloc_ub((tile_cs_elems,), "float32")
                neg_half_ub = T.alloc_ub((half_rope_dim,), "float32")
                cos_flat_ub = T.alloc_ub((heads_rope_elems,), "float32")
                sin_flat_ub = T.alloc_ub((heads_rope_elems,), "float32")
                rope_orig_ub = T.alloc_ub((heads_rope_elems,), "float32")
                rope_swap_ub = T.alloc_ub((heads_rope_elems,), "float32")

                for tb in T.serial(num_tiles):
                    sb = tb * tile_s
                    s0 = s_start + sb
                    rem = my_s - sb
                    cur_bs = T.if_then_else(rem < tile_s, rem, tile_s)

                    with T.If(cur_bs == tile_s):
                        with T.Then():
                            T.copy(cos_in[s0 * rope_dim], csh_ub)
                            mte2_notify_v(0)
                            v_wait_mte2(0)
                            T.tile.cast(
                                cf_all_ub, csh_ub, "CAST_NONE", tile_cs_elems
                            )
                            v_notify_mte2(0)
                            mte2_wait_v(0)
                            T.copy(sin_in[s0 * rope_dim], csh_ub)
                            mte2_notify_v(1)
                            v_wait_mte2(1)
                            T.tile.cast(
                                sf_all_ub, csh_ub, "CAST_NONE", tile_cs_elems
                            )
                            v_notify_mte2(1)
                            mte2_wait_v(1)
                        with T.Else():
                            for r in T.serial(cur_bs):
                                T.copy(
                                    cos_in[(s0 + r) * rope_dim],
                                    csh_ub[r * rope_dim : (r + 1) * rope_dim],
                                )
                            mte2_notify_v(0)
                            v_wait_mte2(0)
                            T.tile.cast(
                                cf_all_ub, csh_ub, "CAST_NONE", tile_cs_elems
                            )
                            v_notify_mte2(0)
                            mte2_wait_v(0)
                            for r in T.serial(cur_bs):
                                T.copy(
                                    sin_in[(s0 + r) * rope_dim],
                                    csh_ub[r * rope_dim : (r + 1) * rope_dim],
                                )
                            mte2_notify_v(1)
                            v_wait_mte2(1)
                            T.tile.cast(
                                sf_all_ub, csh_ub, "CAST_NONE", tile_cs_elems
                            )
                            v_notify_mte2(1)
                            mte2_wait_v(1)

                    T.pipe_barrier("v")
                    for r in T.serial(cur_bs):
                        cs_off = r * rope_dim
                        T.copy(
                            sf_all_ub[cs_off],
                            neg_half_ub[0:half_rope_dim],
                        )
                        T.pipe_barrier("v")
                        T.tile.mul(neg_half_ub, neg_half_ub, -1.0)
                        T.pipe_barrier("v")
                        T.copy(
                            neg_half_ub[0],
                            sf_all_ub[cs_off : cs_off + half_rope_dim],
                        )
                    T.pipe_barrier("v")

                    process_qk_tile(
                        q_in,
                        q_out,
                        xh_ub,
                        xf_ub,
                        yh_ub,
                        cf_all_ub,
                        sf_all_ub,
                        cos_flat_ub,
                        sin_flat_ub,
                        rope_orig_ub,
                        rope_swap_ub,
                        s0,
                        cur_bs,
                        seq_len,
                        in_s_stride,
                        contiguous_rows,
                    )
                    process_qk_tile(
                        k_in,
                        k_out,
                        xh_ub,
                        xf_ub,
                        yh_ub,
                        cf_all_ub,
                        sf_all_ub,
                        cos_flat_ub,
                        sin_flat_ub,
                        rope_orig_ub,
                        rope_swap_ub,
                        s0,
                        cur_bs,
                        seq_len,
                        in_s_stride,
                        contiguous_rows,
                    )

    return fused_qk_rope_transpose_kernel


@tilelang.jit(pass_configs=KERNEL_PASS_CONFIGS)
def fused_qk_rope_transpose_kernel_jit(
    head_dim: int,
    rope_dim: int,
    num_heads: int,
    vec_core_num: int,
):
    return build_fused_qk_rope_transpose_kernel(
        head_dim=head_dim,
        rope_dim=rope_dim,
        num_heads=num_heads,
        vec_core_num=vec_core_num,
    )


def _torch_half_rope_transpose_ref(
    x: "torch.Tensor",
    cos: "torch.Tensor",
    sin: "torch.Tensor",
) -> "torch.Tensor":
    import torch

    rope_dim = cos.shape[-1]
    half_rope = rope_dim // 2
    x_rot = x[..., :rope_dim].to(torch.float32)
    x_pass = x[..., rope_dim:]
    cos_f = cos.view(1, x.shape[1], 1, rope_dim).to(torch.float32)
    sin_f = sin.view(1, x.shape[1], 1, rope_dim).to(torch.float32)
    x1 = x_rot[..., :half_rope]
    x2 = x_rot[..., half_rope:]
    rotated = torch.cat((-x2, x1), dim=-1)
    out_rot = (x_rot * cos_f + rotated * sin_f).to(x.dtype)
    return torch.cat((out_rot, x_pass), dim=-1).permute(0, 2, 1, 3).contiguous()


def _run_ref_check(
    *,
    num_heads: int,
    head_dim: int = SUPPORTED_HEAD_DIM,
    rope_dim: int = SUPPORTED_ROPE_DIM,
    vec_core_num: int | None = None,
) -> None:
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available():
        logger.warning(
            "Skip fused_qk_rope_transpose reference check: NPU is not available"
        )
        return

    resolved_cores = vec_core_num or detect_vec_core_num()
    kernel = fused_qk_rope_transpose_kernel_jit(
        head_dim=head_dim,
        rope_dim=rope_dim,
        num_heads=num_heads,
        vec_core_num=resolved_cores,
    )
    device = torch.device("npu")
    torch.manual_seed(2026)

    for seq_len in REF_CHECK_SEQ_LENS:
        for extra_heads in (0, 2):
            total_h = num_heads + extra_heads
            q_storage = torch.randn(
                (1, seq_len, total_h, head_dim), device=device, dtype=torch.bfloat16
            )
            k_storage = torch.randn(
                (1, seq_len, total_h, head_dim), device=device, dtype=torch.bfloat16
            )
            q = q_storage[:, :, :num_heads, :]
            k = k_storage[:, :, :num_heads, :]
            cos = torch.randn(
                (1, seq_len, 1, rope_dim), device=device, dtype=torch.bfloat16
            )
            sin = torch.randn(
                (1, seq_len, 1, rope_dim), device=device, dtype=torch.bfloat16
            )
            q_out = torch.empty(
                (1, num_heads, seq_len, head_dim), device=device, dtype=torch.bfloat16
            )
            k_out = torch.empty(
                (1, num_heads, seq_len, head_dim), device=device, dtype=torch.bfloat16
            )
            kernel(
                q_storage.view(-1),
                k_storage.view(-1),
                cos.view(-1),
                sin.view(-1),
                q_out.view(-1),
                k_out.view(-1),
                seq_len,
                int(q.stride(1)),
            )
            torch.npu.synchronize()
            q_ref = _torch_half_rope_transpose_ref(q, cos, sin)
            k_ref = _torch_half_rope_transpose_ref(k, cos, sin)
            if not torch.equal(q_out, q_ref) or not torch.equal(k_out, k_ref):
                q_diff = (q_out.float() - q_ref.float()).abs().max().item()
                k_diff = (k_out.float() - k_ref.float()).abs().max().item()
                raise AssertionError(
                    f"fused_qk_rope_transpose mismatch for num_heads={num_heads}, "
                    f"seq_len={seq_len}, extra_heads={extra_heads}: "
                    f"q_diff={q_diff}, k_diff={k_diff}"
                )

    logger.info(
        f"fused_qk_rope_transpose matches reference bitwise (num_heads={num_heads})"
    )
