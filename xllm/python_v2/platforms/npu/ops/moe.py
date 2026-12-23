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

"""BF16 expert dispatch, grouped projections and combine."""

from __future__ import annotations

from collections.abc import Callable

import torch

from .activation import silu_and_mul


def _group_gemm(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | None,
    per_token_scale: torch.Tensor | None,
    group_list: torch.Tensor,
    split_item: int,
    group_type: int,
    group_list_type: int,
    output_dtype: torch.dtype | None,
) -> torch.Tensor:
    outputs = torch.ops.npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        scale=None if scale is None else [scale],
        per_token_scale=None if per_token_scale is None else [per_token_scale],
        group_list=group_list,
        split_item=split_item,
        group_type=group_type,
        group_list_type=group_list_type,
        output_dtype=output_dtype,
    )
    return outputs[0]


def grouped_moe_bf16_staged(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    num_total_experts: int,
    start_expert_id: int,
    num_experts_per_rank: int,
    before_gmm2: Callable[[], None] | None = None,
    before_combine: Callable[[], None] | None = None,
    before_gmm1: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Run BF16 experts, exposing the shared branch's launch milestones."""
    active_expert_range = [
        start_expert_id,
        start_expert_id + num_experts_per_rank,
    ]
    import torch_npu

    expanded_hidden, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
        hidden_states,
        topk_ids,
        scale=None,
        active_num=hidden_states.shape[0] * topk_ids.shape[1],
        expert_num=num_total_experts,
        expert_tokens_num_type=1,
        expert_tokens_num_flag=True,
        active_expert_range=active_expert_range,
        quant_mode=-1,
    )
    group_list = group_list[:num_experts_per_rank]
    if before_gmm1 is not None:
        before_gmm1()
    gate_up = _group_gemm(
        x=expanded_hidden,
        weight=w13,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=hidden_states.dtype,
    )

    activated = silu_and_mul(gate_up)
    if before_gmm2 is not None:
        before_gmm2()
    expert_output = _group_gemm(
        x=activated,
        weight=w2,
        scale=None,
        per_token_scale=None,
        group_list=group_list,
        split_item=2,
        group_type=0,
        group_list_type=1,
        output_dtype=hidden_states.dtype,
    )
    if before_combine is not None:
        before_combine()
    has_remote_experts = num_experts_per_rank != num_total_experts
    if has_remote_experts:
        # Mode 3 consumes the gather map unchanged and skips -1 routes. The
        # view is metadata only: row offsets still address the flat FFN buffer.
        return torch_npu.npu_moe_finalize_routing(
            expert_output.view(topk_ids.shape[1], hidden_states.shape[0], hidden_states.shape[1]),
            None,
            None,
            None,
            topk_weights,
            expanded_row_idx,
            None,
            drop_pad_mode=3,
        )
    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=expert_output,
        sorted_indices=expanded_row_idx,
        probs=topk_weights,
    )


def moe_fused_topk(
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    scoring_func: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the routed experts of every token.

    Args:
        gating_output: Router logits of shape ``[num_tokens, num_experts]``.
        topk: Experts selected per token.
        renormalize: Whether to rescale the selected weights to sum to one.
        scoring_func: Router scoring function, ``"softmax"`` or ``"sigmoid"``.

    Returns:
        Routing weights and expert indices, both ``[num_tokens, topk]``.
    """
    if scoring_func != "softmax":
        raise NotImplementedError("NPU moe_fused_topk currently supports softmax routing only")
    import torch_npu

    weights, expert_ids, _ = torch_npu.npu_moe_gating_top_k_softmax_v2(
        gating_output,
        k=topk,
        finished=None,
        renorm=1 if renormalize else 0,
        output_softmax=False,
    )
    return weights, expert_ids
