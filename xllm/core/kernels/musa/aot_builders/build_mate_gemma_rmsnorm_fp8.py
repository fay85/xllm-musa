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

"""Build and verify TileLang Gemma RMSNorm + block-128 FP8 quant AOT kernels.

Produces AOT TVM-FFI shared libraries:
  - mate_gemma_rmsnorm_fp8_h5120_r0_wn0.so
  - mate_gemma_rmsnorm_fp8_h5120_r0_wn1.so
  - mate_gemma_rmsnorm_fp8_h5120_r1_wn0.so
  - mate_gemma_rmsnorm_fp8_h5120_r1_wn1.so

ABI (7 arguments, matching fp8_act_quant.cu):
  0: x           [rows, hidden]         bfloat16
  1: residual    [rows, hidden]         bfloat16 (unused when has_residual=False)
  2: weight      [hidden]               bfloat16 (Gemma weight: +1.0 offset)
  3: out         [rows, hidden]         float8_e4m3fn
  4: block_scale [rows, hidden / 128]   float32
  5: normed_out  [rows, hidden]         bfloat16 (unused when write_normed=False)
  6: eps         float32 scalar
"""

import json
import os
import time

import tilelang
import tilelang.language as T

_FP8_BLOCK_SIZE = 128
_FP8_BLOCK_AMAX_FLOOR = 1e-10
_FP8_E4M3_MAX = 448.0
_DEFAULT_MUSA_TARGET = {
    "kind": "musa",
    "arch": "mp_31",
    "thread_warp_size": 32,
    "max_num_threads": 1024,
}

PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_ENABLE_LOWER_LDGSTG: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_ENABLE_MUSA_BURST: True,
    tilelang.PassConfigKey.TL_ENABLE_REDUCE_BURST: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_DISABLE_INDEX_TYPE_PROMOTION: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}

COMPILE_FLAGS = [
    "-O3",
    "-fno-signed-zeros",
    "-mllvm",
    "-mtgpu-if-convert=1",
    "-mllvm",
    "-misched=mtgpu-max-ilp",
    "-mllvm",
    "-mtgpu-tiny-offset-hint=1",
    "-mllvm",
    "-misched-recompute-slotindex=1",
]


def build_gemma_rmsnorm_fp8_prim_func(
    hidden_size: int = 5120,
    has_residual: bool = True,
    write_normed: bool = False,
):
    rows_per_block = 1
    values_per_thread = 8
    if hidden_size % _FP8_BLOCK_SIZE != 0 or hidden_size % (32 * values_per_thread) != 0:
        raise ValueError(f"Unsupported hidden_size={hidden_size}")
    threads_per_row = hidden_size // values_per_thread
    num_warps_per_row = threads_per_row // 32
    threads = rows_per_block * threads_per_row
    lanes_per_quant_block = _FP8_BLOCK_SIZE // values_per_thread
    quant_reduce_shuffles = lanes_per_quant_block.bit_length() - 1
    scale_blocks_per_tile = hidden_size // _FP8_BLOCK_SIZE

    rows = T.dynamic("rows")
    x_type = T.Tensor((rows, hidden_size), T.bfloat16)
    residual_type = T.Tensor((rows, hidden_size), T.bfloat16)
    weight_type = T.Tensor((hidden_size,), T.bfloat16)
    out_type = T.Tensor((rows, hidden_size), T.float8_e4m3)
    scale_type = T.Tensor((rows, scale_blocks_per_tile), T.float32)
    normed_type = T.Tensor((rows, hidden_size), T.bfloat16)

    @T.prim_func
    def gemma_rmsnorm_fp8_kernel(
        x: x_type,
        residual: residual_type,
        weight: weight_type,
        out: out_type,
        block_scale: scale_type,
        normed_out: normed_type,
        eps: T.float32,
    ):
        with T.Kernel(rows // rows_per_block, threads=threads) as (block_idx,):
            tid = T.get_thread_binding()
            lane = tid % threads_per_row
            row_in_block = tid // threads_per_row
            warp_lane = lane % 32
            warp_in_row = lane // 32
            row = block_idx * rows_per_block + row_in_block
            base = lane * values_per_thread

            sum_sq = T.alloc_local((1,), T.float32)
            local_amax = T.alloc_local((1,), T.float32)
            residual_local = T.alloc_local((values_per_thread,), T.float32)
            weight_local = T.alloc_local((values_per_thread,), T.bfloat16)
            normed_local = T.alloc_local((values_per_thread,), T.bfloat16)
            normed_f32_local = T.alloc_local((values_per_thread,), T.float32)
            out_local = T.alloc_local((values_per_thread,), T.float8_e4m3)
            warp_sum_sq_shared = T.alloc_shared((rows_per_block, num_warps_per_row), T.float32)

            sum_sq[0] = 0.0
            if has_residual:
                for v in T.vectorized(values_per_thread):
                    residual_local[v] = T.cast(x[row, base + v], T.float32) + T.cast(residual[row, base + v], T.float32)
            else:
                for v in T.vectorized(values_per_thread):
                    residual_local[v] = T.cast(x[row, base + v], T.float32)
            for v in T.unroll(values_per_thread):
                sum_sq[0] += residual_local[v] * residual_local[v]
            if has_residual:
                for v in T.vectorized(values_per_thread):
                    residual[row, base + v] = T.cast(residual_local[v], T.bfloat16)

            for offset in T.unroll(5):
                sum_sq[0] += T.shfl_xor(sum_sq[0], 16 >> offset)
            if warp_lane == 0:
                warp_sum_sq_shared[row_in_block, warp_in_row] = sum_sq[0]
            T.sync_threads()

            if warp_in_row == 0:
                if warp_lane < num_warps_per_row:
                    sum_sq[0] = warp_sum_sq_shared[row_in_block, warp_lane]
                else:
                    sum_sq[0] = 0.0
                for offset in T.unroll(5):
                    sum_sq[0] += T.shfl_xor(sum_sq[0], 16 >> offset)
                if warp_lane == 0:
                    warp_sum_sq_shared[row_in_block, 0] = T.rsqrt(sum_sq[0] / hidden_size + eps)
            T.sync_threads()

            inv_rms = warp_sum_sq_shared[row_in_block, 0]
            for v in T.vectorized(values_per_thread):
                weight_local[v] = weight[base + v]

            local_amax[0] = 0.0
            for v in T.vectorized(values_per_thread):
                normed_local[v] = T.cast(
                    residual_local[v] * inv_rms * (T.cast(weight_local[v], T.float32) + 1.0),
                    T.bfloat16,
                )
            for v in T.vectorized(values_per_thread):
                normed_f32_local[v] = T.cast(normed_local[v], T.float32)
            for v in T.unroll(values_per_thread):
                local_amax[0] = T.max(local_amax[0], T.abs(normed_f32_local[v]))
            if write_normed:
                for v in T.vectorized(values_per_thread):
                    normed_out[row, base + v] = normed_local[v]

            for offset in T.unroll(quant_reduce_shuffles):
                local_amax[0] = T.max(
                    local_amax[0],
                    T.shfl_xor(local_amax[0], lanes_per_quant_block // 2 >> offset),
                )
            amax = T.max(local_amax[0], _FP8_BLOCK_AMAX_FLOOR)
            inv_scale = T.alloc_local((1,), T.float32)
            inv_scale[0] = 0.0
            if lane % lanes_per_quant_block == 0:
                block_col = lane // lanes_per_quant_block
                block_scale[row, block_col] = amax * (1.0 / _FP8_E4M3_MAX)
                inv_scale[0] = _FP8_E4M3_MAX / amax
            inv_scale[0] = T.shfl_sync(
                inv_scale[0],
                (warp_lane // lanes_per_quant_block) * lanes_per_quant_block,
                32,
            )

            for v in T.vectorized(values_per_thread):
                out_local[v] = T.cast(
                    normed_f32_local[v] * inv_scale[0],
                    T.float8_e4m3,
                )
            for v in T.vectorized(values_per_thread):
                out[row, base + v] = out_local[v]

    r_flag = 1 if has_residual else 0
    wn_flag = 1 if write_normed else 0
    symbol = f"mate_gemma_rmsnorm_fp8_h{hidden_size}_r{r_flag}_wn{wn_flag}"
    return gemma_rmsnorm_fp8_kernel.with_attr("global_symbol", symbol)


def build_gemma_rmsnorm_fp8_kernel(
    hidden_size: int = 5120,
    has_residual: bool = True,
    write_normed: bool = False,
    target=None,
):
    if target is None:
        env_target = os.environ.get("TILELANG_DEFAULT_TARGET")
        target = json.loads(env_target) if env_target else dict(_DEFAULT_MUSA_TARGET)
    prim = build_gemma_rmsnorm_fp8_prim_func(
        hidden_size=hidden_size,
        has_residual=has_residual,
        write_normed=write_normed,
    )
    return tilelang.compile(
        prim,
        execution_backend="tvm_ffi",
        target=target,
        pass_configs=PASS_CONFIGS,
        compile_flags=COMPILE_FLAGS,
    )


def _verify_all(rows: int = 2048, hidden_size: int = 5120) -> None:
    import torch
    import torch_musa  # noqa: F401

    os.environ.setdefault("TILELANG_DEFAULT_TARGET", json.dumps(_DEFAULT_MUSA_TARGET))
    device = torch.device("musa:0")
    eps = 1e-6
    x_in = torch.randn(rows, hidden_size, device=device, dtype=torch.bfloat16)
    res_in = torch.randn(rows, hidden_size, device=device, dtype=torch.bfloat16)
    w = torch.randn(hidden_size, device=device, dtype=torch.bfloat16)

    for has_residual in (False, True):
        for write_normed in (False, True):
            kernel = build_gemma_rmsnorm_fp8_kernel(
                hidden_size=hidden_size,
                has_residual=has_residual,
                write_normed=write_normed,
            )
            res = res_in.clone()
            out_q = torch.empty(rows, hidden_size, device=device, dtype=torch.float8_e4m3fn)
            out_s = torch.empty(rows, hidden_size // _FP8_BLOCK_SIZE, device=device, dtype=torch.float32)
            normed = torch.empty_like(x_in)

            kernel(x_in, res, w, out_q, out_s, normed, eps)
            torch.musa.synchronize()

            # PyTorch FP32 reference matching bf16 residual & bf16 normed
            base = (x_in.float() + res_in.float()) if has_residual else x_in.float()
            rms = torch.rsqrt(base.pow(2).mean(dim=-1, keepdim=True) + eps)
            normed_ref = (base * rms * (w.float() + 1.0)).to(torch.bfloat16)
            normed_f32 = normed_ref.float().view(rows, -1, _FP8_BLOCK_SIZE)
            amax = normed_f32.abs().amax(dim=-1).clamp(min=_FP8_BLOCK_AMAX_FLOOR)
            scale_ref = amax / _FP8_E4M3_MAX
            q_ref = (normed_f32 / scale_ref.unsqueeze(-1)).to(torch.float8_e4m3fn).view(rows, hidden_size)
            deq_out = (out_q.float().view(rows, -1, _FP8_BLOCK_SIZE) * out_s.unsqueeze(-1)).view(rows, hidden_size)
            deq_ref = (q_ref.float().view(rows, -1, _FP8_BLOCK_SIZE) * scale_ref.unsqueeze(-1)).view(rows, hidden_size)

            scale_err = (out_s - scale_ref).abs().max().item()
            deq_err = (deq_out - deq_ref).abs().max().item()
            res_err = (
                (res - base.to(torch.bfloat16)).abs().max().item()
                if has_residual
                else (res - res_in).abs().max().item()
            )
            wn_err = (normed - normed_ref).abs().max().item() if write_normed else 0.0

            # Warmup + benchmark
            for _ in range(5):
                kernel(x_in, res, w, out_q, out_s, normed, eps)
            torch.musa.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                kernel(x_in, res, w, out_q, out_s, normed, eps)
            torch.musa.synchronize()
            us = (time.perf_counter() - t0) * 1e6 / 100
            r_flag = 1 if has_residual else 0
            wn_flag = 1 if write_normed else 0
            print(
                f"r{r_flag}_wn{wn_flag}: {us:6.2f} us | scale_err={scale_err:.2e} deq_err={deq_err:.2e} res_err={res_err:.2e} wn_err={wn_err:.2e}"
            )
            assert scale_err < 1e-2, f"scale_err={scale_err}"
            assert res_err < 5e-2, f"res_err={res_err}"
            assert wn_err < 5e-2, f"wn_err={wn_err}"


if __name__ == "__main__":
    _verify_all()
