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

"""Qwen4 routed and shared experts with FlashComm and DP token dispatch."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from typing import cast

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.npu.execution_metadatas.moe import MoeMetadata
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4 import Qwen4Inputs
from xllm.python_v2.platforms.npu.execution_metadatas.sequence_parallel import SpMetadata
from xllm.python_v2.platforms.npu.ops.activation import silu_and_mul
from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed
from xllm.python_v2.platforms.npu.ops.linear import ColumnParallelLinear, RowParallelLinear, prepare_weights_nz
from xllm.python_v2.platforms.npu.ops.moe import grouped_moe_bf16_staged, moe_fused_topk
from xllm.python_v2.platforms.npu.ops.sequence_parallel import (
    ep_apply_local,
    ep_gather_tokens,
    ep_reduce_scatter,
    sp_all_gather,
    sp_reduce_scatter,
)

from .config import Qwen4Config
from .weights import ParallelLoadContext, ScopedWeightLoader


@cache
def shared_expert_stream(device: torch.device) -> torch.npu.Stream:
    return torch.npu.Stream(device=device)


class SharedExpert(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        tp_size: int,
        dtype: torch.dtype,
        device: torch.device,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        if intermediate_size % tp_size:
            raise ValueError("intermediate_size must be divisible by tp_size")
        local_intermediate_size = intermediate_size // tp_size
        self.gate_up_proj = ColumnParallelLinear(
            hidden_size,
            2 * local_intermediate_size,
            tp_size,
            dtype=dtype,
            device=device,
        )
        self.down_proj = RowParallelLinear(
            local_intermediate_size,
            hidden_size,
            tp_size,
            dtype=dtype,
            device=device,
            reduce_results=reduce_results,
        )

    def load_weights(
        self,
        state: ScopedWeightLoader,
        context: ParallelLoadContext,
    ) -> None:
        state.load_fused(
            self.gate_up_proj.weight,
            ["gate_proj.weight", "up_proj.weight"],
            "{gate,up}_proj.weight",
            context.tp_rank,
            context.tp_size,
        )
        state.load_tensor(
            self.down_proj.weight,
            "down_proj.weight",
            dim=1,
            rank=context.tp_rank,
            world_size=context.tp_size,
        )

    def process_weights_after_loading(self) -> None:
        self.down_proj.process_weights_after_loading()

    def forward_gate_up(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.gate_up_proj(hidden_states)

    def forward_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return silu_and_mul(gate_up)

    def forward_down(self, activated: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward_local(activated)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.forward_activation(self.forward_gate_up(hidden_states)))

    def prepare_weights_nz(self) -> None:
        """Pack both dense projections into the fractal-NZ layout.

        ``down_proj`` is already transposed to ``[K, N]`` by
        ``process_weights_after_loading`` before this runs.
        """
        self.gate_up_proj.weight.data = prepare_weights_nz(self.gate_up_proj.weight.data)
        self.down_proj.weight.data = prepare_weights_nz(self.down_proj.weight.data)


class _SharedExpertExecution:
    """Launch shared Cube/Vector phases alongside complementary routed work."""

    def __init__(self, block: Qwen4SparseMoEBlock, hidden: torch.Tensor) -> None:
        self._block = block
        self._hidden = hidden
        self._stream = cast(torch.npu.Stream, block._shared_stream)
        self._gate_up: torch.Tensor | None = None
        self._activated: torch.Tensor | None = None
        self._output: torch.Tensor | None = None
        self._gate: torch.Tensor | None = None

    def gate_up(self) -> None:
        current = torch.npu.current_stream(self._hidden.device)
        stream = self._stream
        stream.wait_stream(current)
        self._hidden.record_stream(stream)
        with torch.npu.stream(stream):
            packed = self._block._shared_gate_up_weight
            if packed is not None and self._hidden.size(0) == 1:
                projected = F.linear(self._hidden, packed)
                self._gate_up, self._gate = projected.split((projected.size(-1) - 1, 1), dim=-1)
            else:
                self._gate = self._block.shared_expert_gate(self._hidden)
                self._gate_up = self._block.shared_expert.forward_gate_up(self._hidden)

    def activate(self) -> None:
        current = torch.npu.current_stream(self._hidden.device)
        stream = self._stream
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            self._activated = self._block.shared_expert.forward_activation(cast(torch.Tensor, self._gate_up))
            self._gate = torch.sigmoid(cast(torch.Tensor, self._gate))

    def down(self) -> None:
        current = torch.npu.current_stream(self._hidden.device)
        stream = self._stream
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            self._output = self._block.shared_expert.forward_down(cast(torch.Tensor, self._activated))

    def wait(self) -> None:
        torch.npu.current_stream(self._hidden.device).wait_stream(self._stream)

    def finish(self, *, wait: bool = True) -> torch.Tensor:
        if wait:
            self.wait()
        current = torch.npu.current_stream(self._hidden.device)
        output = cast(torch.Tensor, self._output)
        gate = cast(torch.Tensor, self._gate)
        output.record_stream(current)
        gate.record_stream(current)
        # Keep collectives on the caller stream, ordered after routed reductions.
        # Preserve the original BF16 order: reduce Down first, then apply the
        # replicated gate. Moving the multiply across all-reduce changes rounding.
        projection = self._block.shared_expert.down_proj
        output = projection.forward_reduce(output)
        return output * gate


class RoutedExperts(nn.Module):
    def __init__(
        self,
        cfg: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
        reduce_results: bool,
        reuse_tp_for_ep: bool,
    ) -> None:
        super().__init__()
        local_experts = cfg.num_experts // cfg.ep_size
        local_intermediate = cfg.moe_intermediate_size // cfg.moe_tp_size
        self.top_k = cfg.num_experts_per_tok
        self.renormalize = cfg.norm_topk_prob
        self.num_experts = cfg.num_experts
        self.local_experts = local_experts
        self.start_expert = cfg.ep_rank * local_experts
        self.moe_tp_size = cfg.moe_tp_size
        self.ep_size = cfg.ep_size
        self.dp_size = cfg.dp_size
        self.dp_rank = cfg.dp_rank
        self.ep_rank = cfg.ep_rank
        self.tp_size = cfg.tp_size
        self.tp_rank = cfg.tp_rank
        self.reduce_results = reduce_results
        # Only a single DP replica with one TP shard per expert has the
        # same ordered membership on the attention and expert axes.
        self._reuse_tp_for_ep = (
            reuse_tp_for_ep
            and cfg.dp_size == cfg.moe_tp_size == 1
            and cfg.ep_size == cfg.tp_size > 1
            and cfg.ep_rank == cfg.tp_rank
        )
        self.gate = nn.Linear(
            cfg.hidden_size,
            cfg.num_experts,
            bias=False,
            dtype=dtype,
            device=device,
        )
        self.w13 = nn.Parameter(
            torch.empty(
                local_experts,
                cfg.hidden_size,
                2 * local_intermediate,
                dtype=dtype,
                device=device,
            )
        )
        self.w2 = nn.Parameter(
            torch.empty(
                local_experts,
                local_intermediate,
                cfg.hidden_size,
                dtype=dtype,
                device=device,
            )
        )

    def prepare_weights_nz(self) -> None:
        """Pack the router gate and routed expert weights into fractal-NZ.

        Routed experts are BF16 by construction (see ``__init__``), and the
        target-model load path gates on NPU device and BF16 dtype before
        calling; the packing itself is unconditional.
        """
        self.gate.weight.data = prepare_weights_nz(self.gate.weight.data)
        self.w13.data = prepare_weights_nz(self.w13.data)
        self.w2.data = prepare_weights_nz(self.w2.data)

    def _route(
        self,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return moe_fused_topk(
            router_logits,
            self.top_k,
            self.renormalize,
            "softmax",
        )

    def _forward_ep_level1(
        self, hidden_states: torch.Tensor, shared_execution: _SharedExpertExecution | None = None
    ) -> torch.Tensor:
        gathered_states = hidden_states
        offset = 0
        if self.dp_size > 1:
            counts = get_execution_context(Qwen4Inputs).dp_token_counts
            offset = sum(counts[: self.dp_rank])
            if min(counts) == max(counts):
                gathered_states = distributed.all_gather(hidden_states, dim=0, world_size=self.dp_size, group_name="dp")
            else:
                gathered_states = distributed.all_gather_variable(hidden_states, counts, self.dp_rank, "dp")
        router_logits = self.gate(gathered_states)
        if shared_execution is not None:
            shared_execution.gate_up()
        topk_weights, topk_ids = self._route(router_logits)
        output = grouped_moe_bf16_staged(
            gathered_states,
            topk_weights,
            topk_ids,
            self.w13,
            self.w2,
            self.num_experts,
            self.start_expert,
            self.local_experts,
            before_gmm2=shared_execution.activate if shared_execution else None,
            before_combine=shared_execution.down if shared_execution else None,
        )
        if self.reduce_results:
            if self.moe_tp_size > 1:
                distributed.all_reduce(output, "moe_tp")
            if self.ep_size > 1:
                distributed.all_reduce(output, "tp" if self._reuse_tp_for_ep else "moe_ep")
        return output.narrow(0, offset, hidden_states.shape[0]) if self.dp_size > 1 else output

    def _forward_ep_level1_for_sp(
        self,
        hidden_states: torch.Tensor,
        sp_metadata: SpMetadata,
        shared_execution: _SharedExpertExecution | None = None,
    ) -> torch.Tensor:
        gather = sp_all_gather if self._reuse_tp_for_ep else ep_gather_tokens
        if shared_execution is not None:
            shared_execution.gate_up()
        full_hidden = gather(hidden_states, sp_metadata)
        if shared_execution is not None:
            shared_execution.activate()
        router_logits = self.gate(full_hidden)
        if shared_execution is not None:
            # Let the shared down projection run during top-k and dispatch.
            # The first expert GMM waits for it so the two Cube kernels don't compete.
            shared_execution.down()
        topk_weights, topk_ids = self._route(router_logits)
        output = grouped_moe_bf16_staged(
            full_hidden,
            topk_weights,
            topk_ids,
            self.w13,
            self.w2,
            self.num_experts,
            self.start_expert,
            self.local_experts,
            before_gmm1=shared_execution.wait if shared_execution else None,
        )
        if self._reuse_tp_for_ep:
            return sp_reduce_scatter(output, sp_metadata)
        return ep_reduce_scatter(output, sp_metadata)

    def validate_sp(
        self,
        sp_metadata: SpMetadata,
        *,
        device: torch.device,
    ) -> None:
        """Validate SP metadata without reading device values on the host."""
        moe_metadata = get_execution_context(MoeMetadata)
        if moe_metadata is None:
            raise RuntimeError("Qwen4 SP execution metadata is unavailable")
        mask = moe_metadata.active_token_mask
        mask_dtype = torch.int8
        if mask.ndim != 1 or mask.dtype != mask_dtype or not mask.is_contiguous():
            raise ValueError(f"Qwen4 SP active_token_mask must be contiguous {mask_dtype}[C]")
        if mask.device != device:
            raise ValueError("Qwen4 SP active_token_mask and hidden states must share a device")
        if mask.shape[0] < sp_metadata.local_rows:
            raise ValueError("Qwen4 SP mask capacity must cover the local SP rows")
        if sp_metadata.ep_layout is None:
            raise RuntimeError("Qwen4 SP EP token layout is unavailable")

    def forward(
        self,
        hidden_states: torch.Tensor,
        sp_metadata: SpMetadata | None = None,
        shared_execution: _SharedExpertExecution | None = None,
    ) -> torch.Tensor:
        if sp_metadata is None:
            return self._forward_ep_level1(hidden_states, shared_execution)
        return self._forward_ep_level1_for_sp(hidden_states, sp_metadata, shared_execution)


class Qwen4SparseMoEBlock(nn.Module):
    def __init__(
        self,
        cfg: Qwen4Config,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        replicate_shared_expert = cfg.ep_size == cfg.world_size > 1
        self._sequence_parallel_enabled = cfg.sequence_parallel_enabled

        self._shared_stream: torch.npu.Stream | None = None
        self.register_buffer("_shared_gate_up_weight", None, persistent=False)
        self._replicate_shared_expert = self._sequence_parallel_enabled or replicate_shared_expert
        shared_tp_size = 1 if self._replicate_shared_expert else cfg.tp_size
        self._fused_reductions_enabled = (
            not self._replicate_shared_expert
            and cfg.dp_size == 1
            and cfg.ep_size == 1
            and cfg.tp_size == cfg.moe_tp_size
            and cfg.tp_size > 1
        )
        self.shared_expert = SharedExpert(
            cfg.hidden_size,
            cfg.shared_expert_intermediate_size,
            shared_tp_size,
            dtype,
            device,
            reduce_results=not self._fused_reductions_enabled,
        )
        self.experts = RoutedExperts(
            cfg,
            dtype,
            device,
            reduce_results=not self._fused_reductions_enabled,
            reuse_tp_for_ep=replicate_shared_expert,
        )
        self.shared_expert_gate = nn.Linear(
            cfg.hidden_size,
            1,
            bias=False,
            dtype=dtype,
            device=device,
        )

    def _pack_gate_up(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat((gate, up), dim=1).transpose(1, 2).contiguous()

    def _pack_down(self, down: torch.Tensor) -> torch.Tensor:
        return down.transpose(1, 2).contiguous()

    def load_weights(
        self,
        state: ScopedWeightLoader,
        context: ParallelLoadContext,
    ) -> None:
        state.load_tensor(self.experts.gate.weight, "gate.weight")
        state.load_tensor(
            self.shared_expert_gate.weight,
            "shared_expert_gate.weight",
        )

        gate_up = state.shard_value(
            state.get_tensor("experts.gate_up_proj"),
            "experts.gate_up_proj",
            0,
            context.ep_rank,
            context.ep_size,
        )
        gate, up = gate_up.chunk(2, dim=1)
        gate = state.shard_value(
            gate,
            "experts.gate_up_proj[gate]",
            1,
            context.moe_tp_rank,
            context.moe_tp_size,
        )
        up = state.shard_value(
            up,
            "experts.gate_up_proj[up]",
            1,
            context.moe_tp_rank,
            context.moe_tp_size,
        )
        state.copy(
            self.experts.w13,
            self._pack_gate_up(gate, up),
            "experts.gate_up_proj",
        )

        down = state.shard_value(
            state.get_tensor("experts.down_proj"),
            "experts.down_proj",
            0,
            context.ep_rank,
            context.ep_size,
        )
        down = state.shard_value(
            down,
            "experts.down_proj",
            2,
            context.moe_tp_rank,
            context.moe_tp_size,
        )
        state.copy(self.experts.w2, self._pack_down(down), "experts.down_proj")
        shared_context = replace(context, tp_size=1, tp_rank=0) if self._replicate_shared_expert else context
        self.shared_expert.load_weights(state.with_prefix("shared_expert."), shared_context)

    def process_weights_after_loading(self) -> None:
        self.shared_expert.process_weights_after_loading()

        # Shared computation is independent in both SP and non-SP layouts;
        # forward selects the layout and performs its matching reductions.
        if self.experts.w13.device.type in ("npu", "privateuseone"):
            self._shared_stream = shared_expert_stream(self.experts.w13.device)

    def prepare_weights_nz(self, *, pack_shared_gate: bool = False) -> None:
        """Pack the shared expert and routed expert weights into fractal-NZ."""
        # For a single eager row both slices stay contiguous. Larger batches
        # keep the two projections to avoid copying strided SwiGLU inputs.
        if pack_shared_gate and self._shared_stream is not None:
            gate_up = self.shared_expert.gate_up_proj.weight.detach()
            gate = self.shared_expert_gate.weight.detach()
            self._shared_gate_up_weight = prepare_weights_nz(torch.cat((gate_up, gate)))
        self.shared_expert.prepare_weights_nz()
        self.experts.prepare_weights_nz()

    def validate_sp(
        self,
        sp_metadata: SpMetadata,
        *,
        device: torch.device,
    ) -> None:
        """Validate SP metadata before the decoder starts stateful work."""
        self.experts.validate_sp(sp_metadata, device=device)

    def _forward_shared_expert(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.shared_expert(hidden) * torch.sigmoid(self.shared_expert_gate(hidden))

    def _forward_sp_overlap(self, hidden: torch.Tensor, metadata: SpMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        routed: torch.Tensor | None = None

        def _run_local(local: torch.Tensor) -> torch.Tensor:
            nonlocal routed
            execution = _SharedExpertExecution(self, local)
            routed = self.experts(hidden, sp_metadata=metadata, shared_execution=execution)
            return execution.finish(wait=False)

        shared = ep_apply_local(hidden, metadata, _run_local)
        if routed is None:
            # This rank has no compacted shared rows but still joins the routed collectives.
            routed = self.experts(hidden, sp_metadata=metadata)
        return routed, shared

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self._sequence_parallel_enabled:
            sp_metadata = cast(SpMetadata, get_execution_context(SpMetadata))
            if self._shared_stream is None:
                routed = self.experts(hidden, sp_metadata=sp_metadata)
                shared = ep_apply_local(hidden, sp_metadata, self._forward_shared_expert)
            elif self.experts._reuse_tp_for_ep:
                routed, shared = self._forward_sp_overlap(hidden, sp_metadata)
            else:
                current = torch.npu.current_stream(hidden.device)
                auxiliary = self._shared_stream
                auxiliary.wait_stream(current)
                hidden.record_stream(auxiliary)
                with torch.npu.stream(auxiliary):
                    shared = ep_apply_local(hidden, sp_metadata, self._forward_shared_expert)
                routed = self.experts(hidden, sp_metadata=sp_metadata)
                current.wait_stream(auxiliary)
                shared.record_stream(current)
        else:
            if self._shared_stream is not None:
                execution = _SharedExpertExecution(self, hidden)
                routed = self.experts(hidden, shared_execution=execution)
                shared = execution.finish()
            else:
                routed = self.experts(hidden)
                shared = self._forward_shared_expert(hidden)
        output = routed + shared
        if self._fused_reductions_enabled:
            distributed.tp_all_reduce(output)
        return output
