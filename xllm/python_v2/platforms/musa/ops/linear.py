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

from __future__ import annotations

import torch
import torch.nn as nn

from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

_M1_GEMV_MIN_WEIGHT_ELEMS = 32 * 1024 * 1024


def bf16_linear_avoid_m1_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    weight_is_transposed: bool = False,
    output: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Avoid slow muDNN batch_gemv on M=1 large BF16 projections by padding to M=2."""
    if (
        x.device.type != "musa"
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or x.shape[0] != 1
        or weight.ndim != 2
        or weight.shape[0] * weight.shape[1] < _M1_GEMV_MIN_WEIGHT_ELEMS
    ):
        return None
    x2 = x.repeat(2, 1)
    if weight_is_transposed:
        y2 = torch.matmul(x2, weight)
    else:
        y2 = torch.nn.functional.linear(x2, weight)
    if output is not None:
        output.copy_(y2[:1])
        return output
    return y2[:1]


def try_skinny_bf16_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    if (
        x.device.type != "musa"
        or weight.device != x.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or x.ndim != 2
        or weight.ndim != 2
        or not (1 <= x.shape[0] <= 128)
        or not (1 <= weight.shape[0] <= 256)
        or x.shape[1] != weight.shape[1]
        or x.shape[1] % 8 != 0
        or x.shape[1] > 6144
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    torch.ops.xllm_ops.skinny_bf16_gemm(x, weight, out)
    return out


def prepare_column_parallel_weight(weight: torch.Tensor) -> torch.Tensor:
    """Copy BF16 [out, in] weights to column-major for torch_musa F.linear.

    This optimizes large output shards at small decode batches, not prefill.
    Row-parallel input shards retain their checkpoint layout.
    """
    return weight.t().contiguous().t()


class ColumnParallelLinear(nn.Module):
    """Linear sharded on the output dim (dim 0): each rank owns
    ``[out_per_partition, in]`` and computes its slice of the output. No
    communication unless ``gather_output`` (then an all-gather along the last
    dim reconstructs the full output — used by lm_head). An optional bias is
    sharded on the output dim like the weight and applied per partition (before
    any gather). Mirrors native ColumnParallelLinear / QKVParallelLinear (which
    set gather_output=False so the following RowParallel all-reduce combines the
    partial outputs).
    """

    def __init__(
        self,
        in_features: int,
        out_features_per_partition: int,
        tp_size: int,
        gather_output: bool = False,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        avoid_m1_gemv: bool = False,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.gather_output = gather_output
        self._avoid_m1_gemv = avoid_m1_gemv
        self.weight = nn.Parameter(
            torch.empty(
                out_features_per_partition,
                in_features,
                dtype=dtype,
                device=device,
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features_per_partition, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = None
        if self.bias is None:
            out = try_skinny_bf16_gemm(x, self.weight)
        if out is None and self.bias is None and self._avoid_m1_gemv:
            out = bf16_linear_avoid_m1_gemv(x, self.weight)
        if out is None:
            out = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.gather_output and self.tp_size > 1:
            out = distributed.tp_all_gather(out, dim=-1, world_size=self.tp_size)
        return out


class RowParallelLinear(nn.Module):
    """Linear sharded on the input dim (dim 1): each rank owns
    ``[out, in_per_partition]`` and consumes its slice of an already-partitioned
    input, producing a partial output that is SUM all-reduced across the TP
    group. An optional bias is replicated (full ``out``) and added once AFTER
    the all-reduce, so it is not summed ``tp_size`` times. Mirrors native
    RowParallelLinear (o_proj / down_proj with enable_result_reduction=true).
    """

    def __init__(
        self,
        in_features_per_partition: int,
        out_features: int,
        tp_size: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        reduce_results: bool = True,
        use_checkpoint_layout: bool = False,
        avoid_m1_gemv: bool = False,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self._weight_is_transposed = False
        self._use_checkpoint_layout = use_checkpoint_layout
        self._avoid_m1_gemv = avoid_m1_gemv
        self.reduce_results = reduce_results
        if bias and not reduce_results:
            # The bias is replicated and must be added exactly once, which is
            # only possible here when this layer owns the reduction.
            raise ValueError("a deferred reduction cannot be combined with a replicated bias")
        self.weight = nn.Parameter(
            torch.empty(
                out_features,
                in_features_per_partition,
                dtype=dtype,
                device=device,
            )
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)

    def process_weights_after_loading(self) -> None:
        if self._use_checkpoint_layout or self._weight_is_transposed:
            return
        prepared, is_transposed = prepare_row_parallel_weight(self.weight.data)
        self.weight.data = prepared
        self._weight_is_transposed = is_transposed

    def forward_local(self, x: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        """Compute the local projection before TP reduction and bias."""
        if self.bias is None and self._avoid_m1_gemv:
            fast = bf16_linear_avoid_m1_gemv(
                x, self.weight, weight_is_transposed=self._weight_is_transposed, output=output
            )
            if fast is not None:
                return fast
        if output is not None:
            return torch.mm(x, self.weight if self._weight_is_transposed else self.weight.t(), out=output)
        if self._weight_is_transposed:
            return torch.matmul(x, self.weight)
        return torch.nn.functional.linear(x, self.weight)

    def forward_reduce(self, out: torch.Tensor) -> torch.Tensor:
        """Finish a local projection with TP reduction and replicated bias."""
        if self.tp_size > 1 and self.reduce_results:
            distributed.tp_all_reduce(out)
        if self.bias is not None:
            out = out + self.bias
        return out

    def forward(self, x: torch.Tensor, output: torch.Tensor | None = None) -> torch.Tensor:
        return self.forward_reduce(self.forward_local(x, output))


def prepare_row_parallel_weight(weight: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """MUSA consumes checkpoint [out, in] weights without NZ conversion."""
    return weight, False
