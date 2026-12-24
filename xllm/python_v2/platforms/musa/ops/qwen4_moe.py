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

from threading import local

import torch
from torch import nn
from torch.nn import functional as F

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadata

from .distributed.all_reduce_norm import MusaAllReduceNorm
from .distributed.communication import tp_all_reduce
from .linear import ColumnParallelLinear

_prefill_workspaces = local()


def _prefill_workspace(hidden: torch.Tensor, assignments: int, packed_width: int) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0 < assignments <= 32768 or torch.musa.is_current_stream_capturing():
        return hidden.new_empty((assignments, packed_width)), hidden.new_empty((assignments, hidden.size(1)))
    stream = torch.musa.current_stream(hidden.device)
    key = (hidden.device, hidden.dtype, stream.musa_stream, packed_width, hidden.size(1))
    buffers = getattr(_prefill_workspaces, "buffers", None)
    if buffers is None:
        buffers = _prefill_workspaces.buffers = {}
    workspace = buffers.get(key)
    if workspace is None or workspace[0].size(0) < assignments:
        capacity = max(assignments, 4096)
        workspace = (hidden.new_empty((capacity, packed_width)), hidden.new_empty((capacity, hidden.size(1))))
        buffers[key] = workspace
    return workspace[0][:assignments], workspace[1][:assignments]


class Qwen4MoE(nn.Module):
    def __init__(self, cfg, dtype, device):
        super().__init__()
        self.cfg = cfg
        self.tp_norm: MusaAllReduceNorm | None = None
        hidden = cfg.hidden_size
        local = cfg.moe_intermediate_size // cfg.tp_size
        shared = cfg.shared_expert_intermediate_size
        self.gate = ColumnParallelLinear(hidden, cfg.num_experts, 1, dtype=dtype, device=device)
        self.shared_expert_gate = ColumnParallelLinear(hidden, 1, 1, dtype=dtype, device=device)
        self.shared_expert = nn.Module()
        for name, rows, cols in (
            ("gate_proj", shared, hidden),
            ("up_proj", shared, hidden),
            ("down_proj", hidden, shared),
        ):
            setattr(self.shared_expert, name, ColumnParallelLinear(cols, rows, 1, dtype=dtype, device=device))
        self._prefill_merged_weight: torch.Tensor | None = None
        for name, rows, cols in (("gate_up", 2 * local, hidden), ("down", hidden, local)):
            storage = torch.float8_e4m3fn if cfg.fp8 else dtype
            self.register_buffer(name, torch.empty(cfg.num_experts, rows, cols, dtype=storage, device=device))
            if cfg.fp8:
                self.register_buffer(
                    name + "_scale",
                    torch.empty(cfg.num_experts, rows // 128, cols // 128, dtype=torch.float32, device=device),
                )

    def _build_prefill_merged_weight(self) -> None:
        w_g = self.shared_expert.gate_proj.weight
        if (
            self.cfg.tp_size != 1
            or w_g.device.type != "musa"
            or w_g.dtype != torch.bfloat16
            or self.cfg.shared_expert_intermediate_size % 8 != 0
            or self.cfg.num_experts % 8 != 0
        ):
            self._prefill_merged_weight = None
            return
        total = 2 * self.cfg.shared_expert_intermediate_size + self.cfg.num_experts + 1
        padded = ((total + 7) // 8) * 8
        merged = torch.zeros((padded, w_g.size(1)), dtype=w_g.dtype, device=w_g.device)
        s = self.cfg.shared_expert_intermediate_size
        e = self.cfg.num_experts
        merged[:s].copy_(w_g)
        merged[s : 2 * s].copy_(self.shared_expert.up_proj.weight)
        merged[2 * s : 2 * s + e].copy_(self.gate.weight)
        merged[2 * s + e : 2 * s + e + 1].copy_(self.shared_expert_gate.weight)
        self._prefill_merged_weight = merged

    def load_experts(self, get, shard):
        if not self.cfg.fp8:
            packed = get("gate_up_proj")
            for dest, source in zip(self.gate_up.chunk(2, 1), packed.chunk(2, 1), strict=True):
                dest.copy_(shard(source, 1))
            self.down.copy_(shard(get("down_proj"), 2))
            self._build_prefill_merged_weight()
            return
        for expert in range(self.cfg.num_experts):
            for suffix, packed, down in (
                ("weight", self.gate_up, self.down),
                ("weight_scale_inv", self.gate_up_scale, self.down_scale),
            ):
                gate, up = packed[expert].chunk(2)
                for name, dest, axis in (("gate", gate, 0), ("up", up, 0), ("down", down[expert], 1)):
                    key = f"{expert}.{name}_proj.{suffix}"
                    source = shard(get(key), axis)
                    if source.shape != dest.shape or source.dtype != dest.dtype:
                        raise ValueError(f"Invalid FP8 expert tensor {key}")
                    dest.copy_(source)
        self._build_prefill_merged_weight()

    def _routed_gemv(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        shared_out: torch.Tensor | None = None,
        shared_gate_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return torch.ops.xllm_ops.qwen4_moe_gemv(
            hidden.contiguous(),
            ids.int().contiguous(),
            weights.contiguous(),
            self.gate_up,
            self.gate_up_scale if self.cfg.fp8 else None,
            self.down,
            self.down_scale if self.cfg.fp8 else None,
            shared_out,
            shared_gate_logits,
        )

    def _routed_prefill_musa(self, hidden, ids, weights, shared_out=None, shared_gate_logits=None):
        gemv_max_tokens = 21 if self.cfg.fp8 else 24
        if (
            self.cfg.tp_size == 1
            and self.cfg.num_experts_per_tok == 8
            and 0 < len(hidden) <= gemv_max_tokens
            and hidden.size(1) % 128 == 0
            and self.down.size(2) % 128 == 0
        ):
            return self._routed_gemv(hidden, ids, weights, shared_out, shared_gate_logits)

        from mate.gemm import ragged_m_moe_gemm_8bit, ragged_m_moe_gemm_16bit

        from .tilelang.fp8 import fp8_moe, quantize_fp8, quantize_swiglu_fp8

        if (
            self.cfg.fp8
            and hidden.size(1) % 128 == 0
            and (hidden.size(1) // 128) * 32 <= 1024
            and hasattr(torch.ops.xllm_ops, "fused_moe_preprocess_fp8")
        ):
            quantized, scales, src_dst, counts = torch.ops.xllm_ops.fused_moe_preprocess_fp8(
                hidden.contiguous(), ids.int().contiguous(), self.cfg.num_experts, 128
            )
            packed, result = _prefill_workspace(hidden, quantized.size(0), self.gate_up.size(1))
            fp8_moe(
                (quantized, scales),
                (self.gate_up, self.gate_up_scale),
                (self.down, self.down_scale),
                counts,
                packed,
                result,
            )
            return torch.ops.xllm_ops.moe_combine_result_indexed(
                result, src_dst, weights, len(hidden), self.cfg.num_experts_per_tok, shared_out, shared_gate_logits
            )
        if not self.cfg.fp8 and self.cfg.num_experts_per_tok <= 16:
            rows, src_dst, counts = torch.ops.xllm_ops.fused_moe_preprocess_bf16_compact(
                hidden.contiguous(), ids.int().contiguous(), self.cfg.num_experts
            )
        else:
            src_dst, dst_src, counts = torch.ops.xllm_ops.moe_compute_index(ids.flatten(), self.cfg.num_experts)
            rows = torch.ops.xllm_ops.qwen4_moe_permute(hidden, dst_src, self.cfg.num_experts_per_tok)
        packed, result = _prefill_workspace(rows, len(rows), self.gate_up.size(1))
        if self.cfg.fp8:
            ragged_m_moe_gemm_8bit(
                quantize_fp8(rows), (self.gate_up, self.gate_up_scale), counts, packed, gemm_mode="per_expert"
            )
            ragged_m_moe_gemm_8bit(
                quantize_swiglu_fp8(packed), (self.down, self.down_scale), counts, result, gemm_mode="per_expert"
            )
        else:
            ragged_m_moe_gemm_16bit(rows, self.gate_up, counts, packed, gemm_mode="per_expert")
            activated = torch.ops.xllm_ops.silu_and_mul(packed)
            ragged_m_moe_gemm_16bit(activated, self.down, counts, result, gemm_mode="per_expert")
        return torch.ops.xllm_ops.moe_combine_result_indexed(
            result, src_dst, weights, len(hidden), self.cfg.num_experts_per_tok, shared_out, shared_gate_logits
        )

    def routed(self, hidden, ids):
        experts, order = ids.flatten().sort()
        rows = hidden.index_select(0, order // self.cfg.num_experts_per_tok)
        if hidden.device.type == "musa":
            from mate.gemm import ragged_m_moe_gemm_8bit, ragged_m_moe_gemm_16bit

            from .tilelang.fp8 import quantize_fp8, quantize_swiglu_fp8

            counts = torch.zeros(self.cfg.num_experts, device=hidden.device, dtype=torch.int32)
            counts.scatter_add_(0, experts.long(), torch.ones_like(experts, dtype=torch.int32))
            packed = rows.new_empty(len(rows), self.gate_up.size(1))
            result = torch.empty_like(rows)
            if self.cfg.fp8:
                ragged_m_moe_gemm_8bit(
                    quantize_fp8(rows), (self.gate_up, self.gate_up_scale), counts, packed, gemm_mode="per_expert"
                )
                ragged_m_moe_gemm_8bit(
                    quantize_swiglu_fp8(packed), (self.down, self.down_scale), counts, result, gemm_mode="per_expert"
                )
            else:
                ragged_m_moe_gemm_16bit(rows, self.gate_up, counts, packed, gemm_mode="per_expert")
                gate, up = packed.chunk(2, -1)
                ragged_m_moe_gemm_16bit(F.silu(gate) * up, self.down, counts, result, gemm_mode="per_expert")
        else:
            result = torch.empty_like(rows)
            for expert in experts.unique().tolist():
                mask = experts == expert

                def weight(name, expert=expert):
                    matrix = getattr(self, name)[expert]
                    if not self.cfg.fp8:
                        return matrix
                    scales = getattr(self, name + "_scale")[expert]
                    return (matrix.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)).to(rows.dtype)

                gate, up = F.linear(rows[mask], weight("gate_up")).chunk(2, -1)
                result[mask] = F.linear(F.silu(gate) * up, weight("down"))
        return result.index_select(0, order.argsort()).view(*ids.shape, -1)

    def _reduce_routed(self, routed: torch.Tensor) -> torch.Tensor:
        if self.tp_norm is not None:
            return self.tp_norm.reduce(routed)
        if self.cfg.tp_size > 1:
            tp_all_reduce(routed)
        return routed

    def forward(self, hidden):
        metadata = get_execution_context(PagedAttentionMetadata) if hidden.device.type == "musa" else None
        small_decode = (
            hidden.device.type == "musa"
            and self.cfg.num_experts_per_tok == 8
            and 1 <= len(hidden) <= 8
            and self.gate_up.size(2) % 128 == 0
            and self.down.size(2) % 128 == 0
            and not metadata.is_prefill
        )
        use_cpp_shared = (
            small_decode
            and hidden.dtype == torch.bfloat16
            and hidden.size(1) % 8 == 0
            and self.shared_expert.down_proj.weight.size(1) % 8 == 0
            and hasattr(torch.ops.xllm_ops, "qwen4_moe_router_and_shared_w13")
        )
        fused_shared = (
            not use_cpp_shared
            and small_decode
            and hidden.dtype == torch.bfloat16
            and hidden.size(1) % 256 == 0
            and self.shared_expert.down_proj.weight.size(1) % 256 == 0
        )
        shared = self.shared_expert
        shared_gate_logits = None
        activated = None
        use_merged_prefill = (
            not use_cpp_shared
            and not fused_shared
            and self._prefill_merged_weight is not None
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hasattr(torch.ops.xllm_ops, "qwen4_moe_split_prefill")
        )
        if use_cpp_shared:
            hidden_c = hidden.contiguous()
            router_logits, shared_gate_logits, activated = torch.ops.xllm_ops.qwen4_moe_router_and_shared_w13(
                hidden_c,
                self.gate.weight,
                self.shared_expert_gate.weight,
                shared.gate_proj.weight,
                shared.up_proj.weight,
            )
            if self.cfg.num_experts <= 256 and hasattr(torch.ops.xllm_ops, "qwen4_moe_decode_fused"):
                if self.cfg.tp_size == 1:
                    return torch.ops.xllm_ops.qwen4_moe_decode_fused(
                        hidden_c,
                        router_logits,
                        self.gate_up,
                        self.gate_up_scale if self.cfg.fp8 else None,
                        self.down,
                        self.down_scale if self.cfg.fp8 else None,
                        activated,
                        shared.down_proj.weight,
                        shared_gate_logits,
                    )
                routed = torch.ops.xllm_ops.qwen4_moe_decode_fused(
                    hidden_c,
                    router_logits,
                    self.gate_up,
                    self.gate_up_scale if self.cfg.fp8 else None,
                    self.down,
                    self.down_scale if self.cfg.fp8 else None,
                    None,
                    None,
                    None,
                )
                routed = self._reduce_routed(routed)
                return torch.ops.xllm_ops.qwen4_moe_shared_w2_gate_add(
                    activated, shared.down_proj.weight, shared_gate_logits, routed
                )
        elif fused_shared:
            from .tilelang.qwen4 import (
                moe_router_and_shared_gate,
                moe_shared_w2_gate_add,
                moe_shared_w13_swiglu,
            )

            hidden_c = hidden.contiguous()
            router_logits, shared_gate_logits = moe_router_and_shared_gate(
                hidden_c, self.gate.weight, self.shared_expert_gate.weight
            )
        elif use_merged_prefill:
            merged = F.linear(hidden, self._prefill_merged_weight)
            router_logits, shared_gate_logits, activated = torch.ops.xllm_ops.qwen4_moe_split_prefill(
                merged, self.cfg.num_experts, self.cfg.shared_expert_intermediate_size
            )
        else:
            router_logits = self.gate(hidden)
        if hidden.device.type == "musa" and hasattr(torch.ops.xllm_ops, "moe_fused_topk"):
            weights, ids = torch.ops.xllm_ops.moe_fused_topk(
                router_logits, self.cfg.num_experts_per_tok, True, "softmax"
            )
        else:
            weights, ids = router_logits.float().softmax(-1).topk(self.cfg.num_experts_per_tok)
            weights = weights / weights.sum(-1, keepdim=True)
        if small_decode:
            routed = self._routed_gemv(hidden, ids, weights)
        elif (
            hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hidden.size(1) % 8 == 0
            and self.cfg.num_experts <= 256
            and hasattr(torch.ops.xllm_ops, "moe_compute_index")
            and hasattr(torch.ops.xllm_ops, "moe_combine_result_indexed")
            and hasattr(torch.ops.xllm_ops, "qwen4_moe_permute")
        ):
            if use_merged_prefill and self.cfg.tp_size == 1:
                return self._routed_prefill_musa(hidden, ids, weights, shared.down_proj(activated), shared_gate_logits)
            routed = self._routed_prefill_musa(hidden, ids, weights)
        else:
            routed = (self.routed(hidden, ids).float() * weights.unsqueeze(-1)).sum(1).to(hidden.dtype)
        routed = self._reduce_routed(routed)
        if use_cpp_shared:
            return torch.ops.xllm_ops.qwen4_moe_shared_w2_gate_add(
                activated, shared.down_proj.weight, shared_gate_logits, routed
            )
        if fused_shared:
            activated = moe_shared_w13_swiglu(hidden_c, shared.gate_proj.weight, shared.up_proj.weight)
            return moe_shared_w2_gate_add(activated, shared.down_proj.weight, shared_gate_logits, routed)
        if use_merged_prefill:
            output = shared.down_proj(activated)
            if hidden.size(1) % 8 == 0 and hasattr(torch.ops.xllm_ops, "qwen4_shared_gate_add"):
                return torch.ops.xllm_ops.qwen4_shared_gate_add(output, shared_gate_logits, routed)
            return routed + shared_gate_logits.sigmoid() * output
        output = shared.down_proj(F.silu(shared.gate_proj(hidden)) * shared.up_proj(hidden))
        if (
            hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hidden.size(1) % 8 == 0
            and hasattr(torch.ops.xllm_ops, "qwen4_shared_gate_add")
        ):
            return torch.ops.xllm_ops.qwen4_shared_gate_add(output, self.shared_expert_gate(hidden), routed)
        if small_decode and metadata.is_graph and hidden.dtype == torch.bfloat16:
            from .tilelang.qwen4 import shared_gate_add

            return shared_gate_add(output, self.shared_expert_gate(hidden), routed)
        return routed + self.shared_expert_gate(hidden).sigmoid() * output
