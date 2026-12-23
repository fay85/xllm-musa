"""Fused attention tail: all-to-all + gate + matmul + norms (xllm-ops AlltoallGateMatmulRmsnormGateAdd).

The tail of a JoyO V2 block's attention in one Ascend910_93 operator:

```
y      = (alltoall(x1), each head's columns scaled by gate) @ x2^T
h      = residual + rmsnorm(y) * gate_table[ids]
ffn_in = rmsnorm(h) * (1 + scale[ids]) + shift[ids]
``

The operator lives in the xllm-ops ``mc2/alltoall_gate_matmul_rmsnorm_gate_add`` vendor package and
is supplied through ``ASCEND_CUSTOM_OPP_PATH``; the native binding is
``torch.ops.xllm_ops.attn_tail_alltoall_gate_matmul_rmsnorm``.
"""

from __future__ import annotations

import torch


def supports_attn_tail_alltoall_gate_matmul_rmsnorm(device: torch.device) -> bool:
    """Whether the fused attention tail is bound and built for this NPU.

    The operator package itself is supplied separately (``ASCEND_CUSTOM_OPP_PATH``); a missing
    package shows up as a runtime error on the first call, not here.
    """
    if device.type != "npu" or not hasattr(torch.ops.xllm_ops, "attn_tail_alltoall_gate_matmul_rmsnorm"):
        return False
    soc = torch.npu.get_device_name(device).upper()
    return "910_93" in soc


def attn_tail_alltoall_gate_matmul_rmsnorm(
    x1: torch.Tensor,
    x2: torch.Tensor,
    gate: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_table: torch.Tensor,
    next_weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    ids: torch.Tensor,
    hcom: str,
    heads_per_rank: int,
    head_dim: int,
    eps: float,
    y: torch.Tensor,
    h: torch.Tensor,
    ffn_in: torch.Tensor,
) -> None:
    """Run the fused attention tail; ``y``, ``h`` and ``ffn_in`` are written in place.

    Every tensor must be contiguous and bf16 on the NPU, except ``ids`` (int64). ``x1`` is
    [rows, heads_per_rank * head_dim] in head-shard layout and carries the tokens of every rank of
    the exchange; ``gate`` is [rows / world, world * heads_per_rank] with one coefficient per head
    of each of this rank's output tokens (``world * heads_per_rank`` is the full head count).
    ``hcom`` names the HCCL communicator of the sequence-parallel group whose ranks run this call
    together. The three outputs and ``residual`` are [rows / world, hidden]; ``x2`` is the to_out
    weight [hidden, world * heads_per_rank * head_dim].
    """
    torch.ops.xllm_ops.attn_tail_alltoall_gate_matmul_rmsnorm(
        x1,
        x2,
        gate,
        residual,
        norm_weight,
        gate_table,
        next_weight,
        scale,
        shift,
        ids,
        hcom,
        heads_per_rank,
        head_dim,
        eps,
        y,
        h,
        ffn_in,
    )
