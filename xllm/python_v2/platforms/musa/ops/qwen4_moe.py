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
from .linear import ColumnParallelLinear, RowParallelLinear
from .qwen4_projection import fused_decode_rows, stable_projection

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
        self.reduce_results = True
        hidden = cfg.hidden_size
        local = cfg.moe_intermediate_size // cfg.tp_size
        shared = cfg.shared_expert_intermediate_size // cfg.tp_size
        is_musa = torch.device(device).type == "musa"
        self._use_prefill_buckets = (
            is_musa
            and cfg.tp_size in (1, 2)
            and hidden == 2048
            and cfg.num_experts == 256
            and cfg.moe_intermediate_size == cfg.shared_expert_intermediate_size == 512
        )
        gemv_aligned = cfg.num_experts_per_tok == 8 and hidden % 128 == local % 128 == 0
        self._decode_gemv_rows = 64 if gemv_aligned and not cfg.fp8 and local == 128 else 0
        self._decode_sqmma = (
            is_musa
            and dtype == torch.bfloat16
            and not cfg.fp8
            and cfg.tp_size == 2
            and (hidden, local, cfg.num_experts, cfg.num_experts_per_tok) == (2048, 256, 256, 8)
        )
        self._prefill_gemv_rows = 0
        if gemv_aligned and cfg.tp_size == 1 and not self._use_prefill_buckets:
            self._prefill_gemv_rows = 21 if cfg.fp8 else 24
        self._fused_decode_rows = (
            fused_decode_rows(cfg)
            if is_musa and dtype == torch.bfloat16 and gemv_aligned and cfg.num_experts <= 256 and shared % 8 == 0
            else 0
        )
        self._compact_fp8 = (
            cfg.fp8
            and hidden % 128 == 0
            and (hidden // 128) * 32 <= 1024
            and hasattr(torch.ops.xllm_ops, "fused_moe_preprocess_fp8")
        )
        if self._compact_fp8 and is_musa:
            from .tilelang.fp8 import supports_moe_sqmma

            if supports_moe_sqmma(cfg.num_experts, hidden, local) and not hasattr(
                torch.ops.xllm_ops, "fused_moe_preprocess_fp8_sqmma"
            ):
                raise RuntimeError("Missing fused_moe_preprocess_fp8_sqmma; rebuild xllm_export for Qwen4 FP8")
        self.gate = ColumnParallelLinear(hidden, cfg.num_experts, 1, dtype=dtype, device=device)
        self.shared_expert_gate = ColumnParallelLinear(hidden, 1, 1, dtype=dtype, device=device)
        self.shared_expert = nn.Module()
        self.shared_expert.gate_proj = ColumnParallelLinear(hidden, shared, cfg.tp_size, dtype=dtype, device=device)
        self.shared_expert.up_proj = ColumnParallelLinear(hidden, shared, cfg.tp_size, dtype=dtype, device=device)
        self.shared_expert.down_proj = RowParallelLinear(
            shared, hidden, cfg.tp_size, dtype=dtype, device=device, reduce_results=False
        )
        self._prefill_merged_weight: torch.Tensor | None = None
        self._fuse_split_topk = (
            cfg.num_experts == 256
            and cfg.num_experts_per_tok == 8
            and hasattr(torch.ops.xllm_ops, "qwen4_moe_split_and_topk")
        )
        storage = torch.float8_e4m3fn if cfg.fp8 else dtype
        for name, rows, cols in (("gate_up", 2 * local, hidden), ("down", hidden, local)):
            self.register_buffer(name, torch.empty(cfg.num_experts, rows, cols, dtype=storage, device=device))
            if cfg.fp8:
                self.register_buffer(
                    name + "_scale",
                    torch.empty(cfg.num_experts, rows // 128, cols // 128, dtype=torch.float32, device=device),
                )

    def _build_prefill_merged_weight(self) -> None:
        gate = self.shared_expert.gate_proj.weight
        width = gate.size(0)
        experts = self.cfg.num_experts
        if gate.device.type != "musa" or gate.dtype != torch.bfloat16 or width % 8 or experts % 8:
            self._prefill_merged_weight = None
            return
        total = 2 * width + experts + 1
        padded = ((total + 7) // 8) * 8
        merged = gate.new_zeros((padded, gate.size(1)))
        merged[:width].copy_(gate)
        merged[width : 2 * width].copy_(self.shared_expert.up_proj.weight)
        merged[2 * width : total - 1].copy_(self.gate.weight)
        merged[total - 1 : total].copy_(self.shared_expert_gate.weight)
        self._prefill_merged_weight = merged

    def load_experts(self, get, shard):
        if not self.cfg.fp8:
            packed = get("gate_up_proj")
            if packed.ndim != 3 or packed.size(1) % 2:
                raise ValueError("Invalid BF16 expert tensor gate_up_proj")
            raw_down = get("down_proj")
            if raw_down.ndim != 3:
                raise ValueError("Invalid BF16 expert tensor down_proj")
            g_dst, u_dst = self.gate_up.chunk(2, 1)
            g_src, u_src = packed.chunk(2, 1)
            for key, dest, source, axis in (
                ("gate_up_proj", g_dst, g_src, 1),
                ("gate_up_proj", u_dst, u_src, 1),
                ("down_proj", self.down, raw_down, 2),
            ):
                sharded = shard(source, axis)
                if sharded.shape != dest.shape or sharded.dtype != dest.dtype:
                    raise ValueError(f"Invalid BF16 expert tensor {key}")
                dest.copy_(sharded)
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

    def _routed_musa(
        self,
        hidden: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        shared_out: torch.Tensor | None = None,
        shared_gate_logits: torch.Tensor | None = None,
        *,
        decode: bool,
    ) -> torch.Tensor:
        gemv_rows = self._decode_gemv_rows if decode else self._prefill_gemv_rows
        if 0 < len(hidden) <= gemv_rows:
            return self._routed_gemv(hidden, ids, weights, shared_out, shared_gate_logits)

        from .tilelang.fp8 import fp8_moe_ragged, fp8_moe_sqmma, quantize_fp8, use_moe_sqmma

        experts = self.cfg.num_experts
        if self._compact_fp8:
            if (decode or not self._use_prefill_buckets) and use_moe_sqmma(ids.numel(), *self.down.shape):
                preprocess = torch.ops.xllm_ops.fused_moe_preprocess_fp8_sqmma
                project = fp8_moe_sqmma
            else:
                preprocess = torch.ops.xllm_ops.fused_moe_preprocess_fp8
                project = fp8_moe_ragged
            quantized, scales, src_dst, routing = preprocess(hidden.contiguous(), ids.int().contiguous(), experts)
            inputs = (quantized, scales)
        elif not self.cfg.fp8 and self.cfg.num_experts_per_tok <= 16:
            rows, src_dst, routing = torch.ops.xllm_ops.fused_moe_preprocess_bf16_compact(
                hidden.contiguous(), ids.int().contiguous(), experts
            )
        else:
            src_dst, dst_src, routing = torch.ops.xllm_ops.moe_compute_index(ids.flatten(), experts)
            rows = torch.ops.xllm_ops.qwen4_moe_permute(hidden, dst_src, self.cfg.num_experts_per_tok)
            if self.cfg.fp8:
                project = fp8_moe_ragged
                inputs = quantize_fp8(rows)
        packed, result = _prefill_workspace(hidden, ids.numel(), self.gate_up.size(1))
        if self.cfg.fp8:
            project(
                inputs,
                (self.gate_up, self.gate_up_scale),
                (self.down, self.down_scale),
                routing,
                packed,
                result,
            )
        else:
            from mate.gemm import ragged_m_moe_gemm_16bit

            ends = None
            if decode and self._decode_sqmma and 0 < len(hidden) <= 64:
                from .tilelang.qwen4_moe import bf16_expert_gemm

                ends = routing.cumsum(0, dtype=torch.int32)

            if ends is not None and len(hidden) <= 16:
                bf16_expert_gemm(rows, self.gate_up, ends, packed)
            else:
                ragged_m_moe_gemm_16bit(rows, self.gate_up, routing, packed, gemm_mode="per_expert")
            activated = torch.ops.xllm_ops.silu_and_mul(packed)
            if ends is not None:
                bf16_expert_gemm(activated, self.down, ends, result)
            else:
                ragged_m_moe_gemm_16bit(activated, self.down, routing, result, gemm_mode="per_expert")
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

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Fuse gated shared and routed outputs before TP reduction, changing BF16 rounding order."""
        output = self._forward_local(hidden)
        if not self.reduce_results:
            return output
        if self.tp_norm is not None:
            return self.tp_norm.reduce(output)
        if self.cfg.tp_size > 1:
            tp_all_reduce(output)
        return output

    def _project_router_and_shared(
        self, hidden: torch.Tensor, *, decode: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        weight = self._prefill_merged_weight
        if weight is None or hidden.dtype != torch.bfloat16:
            weights, ids = self._topk(self.gate(hidden))
            return weights, ids, None, None

        # muDNN switches split-K strategies as M grows.
        rows = len(hidden)
        if not decode and self._use_prefill_buckets and 0 < rows <= 160 * self.cfg.tp_size:
            padded = F.pad(hidden, (0, 0, 0, 192 * self.cfg.tp_size - rows))
            merged = F.linear(padded, weight)[:rows]
        elif decode and (rows == 1 or rows > 64):
            merged = stable_projection(lambda part: F.linear(part, weight), hidden, 64)
        else:
            merged = F.linear(hidden, weight)
        shared_width = self.shared_expert.gate_proj.weight.size(0)
        if self._fuse_split_topk and rows <= 1024:
            return torch.ops.xllm_ops.qwen4_moe_split_and_topk(merged, shared_width)
        router_logits, logits, activated = torch.ops.xllm_ops.qwen4_moe_split_prefill(
            merged, self.cfg.num_experts, shared_width
        )
        weights, ids = self._topk(router_logits)
        return weights, ids, logits, activated

    def _topk(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.device.type == "musa" and hasattr(torch.ops.xllm_ops, "moe_fused_topk"):
            return torch.ops.xllm_ops.moe_fused_topk(logits, self.cfg.num_experts_per_tok, True, "softmax")
        weights, ids = logits.float().softmax(-1).topk(self.cfg.num_experts_per_tok)
        return weights / weights.sum(-1, keepdim=True), ids

    def _project_shared_down(self, activated: torch.Tensor, *, decode: bool) -> torch.Tensor:
        project = self.shared_expert.down_proj
        rows = len(activated)
        if not decode and self._use_prefill_buckets and self.cfg.tp_size == 1 and 0 < rows <= 96:
            bucket = 64 if rows <= 64 else 128
            return project(F.pad(activated, (0, 0, 0, bucket - rows)))[:rows]
        if decode and (rows == 1 or 50 <= rows <= 64):
            return stable_projection(project, activated, 32)
        return project(activated)

    def _forward_local(self, hidden: torch.Tensor) -> torch.Tensor:
        metadata = get_execution_context(PagedAttentionMetadata) if hidden.device.type == "musa" else None
        decode = metadata is not None and not metadata.is_prefill
        shared = self.shared_expert
        if decode and 0 < len(hidden) <= self._fused_decode_rows:
            hidden = hidden.contiguous()
            router, logits, activated = torch.ops.xllm_ops.qwen4_moe_router_and_shared_w13(
                hidden, self.gate.weight, self.shared_expert_gate.weight, shared.gate_proj.weight, shared.up_proj.weight
            )
            return torch.ops.xllm_ops.qwen4_moe_decode_fused(
                hidden,
                router,
                self.gate_up,
                self.gate_up_scale if self.cfg.fp8 else None,
                self.down,
                self.down_scale if self.cfg.fp8 else None,
                activated,
                shared.down_proj.weight,
                logits,
            )
        weights, ids, shared_gate_logits, activated = self._project_router_and_shared(hidden, decode=decode)
        if (
            hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hidden.size(1) % 8 == 0
            and self.cfg.num_experts <= 256
            and hasattr(torch.ops.xllm_ops, "moe_compute_index")
            and hasattr(torch.ops.xllm_ops, "moe_combine_result_indexed")
            and hasattr(torch.ops.xllm_ops, "qwen4_moe_permute")
        ):
            if activated is not None:
                output = self._project_shared_down(activated, decode=decode)
                return self._routed_musa(hidden, ids, weights, output, shared_gate_logits, decode=decode)
            routed = self._routed_musa(hidden, ids, weights, decode=decode)
        else:
            routed = (self.routed(hidden, ids).float() * weights.unsqueeze(-1)).sum(1).to(hidden.dtype)
            if activated is not None and shared_gate_logits is not None:
                return routed + shared_gate_logits.sigmoid() * shared.down_proj(activated)
        output = shared.down_proj(F.silu(shared.gate_proj(hidden)) * shared.up_proj(hidden))
        if (
            hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and hidden.size(1) % 8 == 0
            and hasattr(torch.ops.xllm_ops, "qwen4_shared_gate_add")
        ):
            return torch.ops.xllm_ops.qwen4_shared_gate_add(output, self.shared_expert_gate(hidden), routed)
        return routed + self.shared_expert_gate(hidden).sigmoid() * output
