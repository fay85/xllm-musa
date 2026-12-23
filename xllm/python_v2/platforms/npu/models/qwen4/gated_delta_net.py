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

"""Sigmoid-gated delta rule with persistent xLLM convolution and SSM slots."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from xllm.python_v2.platforms.npu.execution_metadatas.gdn_metadata import (
    MEGA_GDN_MTP_MAX_VERIFY_TOKENS,
    MEGA_GDN_MTP_MIN_VERIFY_TOKENS,
)
from xllm.python_v2.platforms.npu.execution_metadatas.qwen4_batch import Qwen4Batch
from xllm.python_v2.platforms.npu.models.qwen4.weights import ParallelLoadContext, ScopedWeightLoader
from xllm.python_v2.platforms.npu.ops.attention import gdn as kernels
from xllm.python_v2.platforms.npu.ops.attention.gdn import Qwen3_5GatedDeltaNet
from xllm.python_v2.platforms.npu.ops.cache import LayerCache

from .config import Qwen4Config

_MEGA_GDN_MAX_BATCH_SIZE = 32
_MEGA_GDN_UNIT_GATE_INV = 1.0 + math.exp(-1.0)


def _restore_sigmoid_gate(output: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    # Both MegaGdn kernels return RMSNorm(x) * SiLU(1).
    if output.is_cpu:
        return (output.float() * (_MEGA_GDN_UNIT_GATE_INV * z.float().sigmoid())).to(output.dtype)
    from xllm.python_v2.platforms.npu.ops.triton.gated_delta_net import apply_sigmoid_gate

    return apply_sigmoid_gate(output, z, _MEGA_GDN_UNIT_GATE_INV)


def _shard_qkv_rows(
    state: ScopedWeightLoader,
    tensor: torch.Tensor,
    local_name: str,
    cfg: Qwen4Config,
    context: ParallelLoadContext,
) -> torch.Tensor:
    """Split checkpoint Q/K/V rows for this NPU TP rank."""
    global_key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
    global_value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
    q, k, v = tensor.split(
        (global_key_dim, global_key_dim, global_value_dim),
        dim=0,
    )
    return torch.cat(
        [
            state.shard_value(
                part,
                f"{local_name}[{tag}]",
                0,
                context.tp_rank,
                context.tp_size,
            )
            for part, tag in ((q, "q"), (k, "k"), (v, "v"))
        ]
    )


class Qwen4GatedDeltaNet(Qwen3_5GatedDeltaNet):
    _verify_weight: torch.Tensor | None = None

    def load_weights(
        self,
        state: ScopedWeightLoader,
        context: ParallelLoadContext,
    ) -> None:
        qkv_weight, z_weight, b_weight, a_weight = self._input_projection_weight_views()
        state.copy(
            qkv_weight,
            _shard_qkv_rows(
                state,
                state.get_tensor("in_proj_qkv.weight"),
                "in_proj_qkv.weight",
                self.cfg,
                context,
            ),
            "in_proj_qkv.weight",
        )
        for target, name in (
            (z_weight, "in_proj_z"),
            (b_weight, "in_proj_b"),
            (a_weight, "in_proj_a"),
        ):
            state.load_tensor(
                target,
                f"{name}.weight",
                dim=0,
                rank=context.tp_rank,
                world_size=context.tp_size,
            )

        local_conv = _shard_qkv_rows(
            state,
            state.get_tensor("conv1d.weight").squeeze(1),
            "conv1d.weight",
            self.cfg,
            context,
        )
        state.copy(
            self.conv1d_weight,
            local_conv.transpose(0, 1).contiguous(),
            "conv1d.weight",
        )
        for name in ("A_log", "dt_bias"):
            state.load_tensor(
                getattr(self, name),
                name,
                dim=0,
                rank=context.tp_rank,
                world_size=context.tp_size,
            )
        state.load_tensor(self.norm_weight, "norm.weight")
        state.load_tensor(
            self.out_proj.weight,
            "out_proj.weight",
            dim=1,
            rank=context.tp_rank,
            world_size=context.tp_size,
        )
        self.out_proj.process_weights_after_loading()
        qkvz, ba = self.in_proj_qkvz.weight, self.in_proj_ba.weight
        if qkvz.device.type == "npu":
            # The two column shards share an input. Keep their original views for prefill.
            self._verify_weight = torch.cat((qkvz.detach(), ba.detach()))
            with torch.no_grad():
                qkvz.set_(self._verify_weight[: qkvz.size(0)])
                ba.set_(self._verify_weight[qkvz.size(0) :])

    def _project_packed(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._verify_weight is None:
            packed, z = self.in_proj_qkvz(hidden).split((self.conv_dim, self.value_dim), -1)
            b, a = self.in_proj_ba(hidden).split(self.num_v_heads, -1)
            return packed, z, b, a
        from xllm.python_v2.platforms.npu.ops.triton.gated_delta_net import unpack_verify

        return unpack_verify(F.linear(hidden, self._verify_weight), self.conv_dim, self.num_v_heads)

    @staticmethod
    def validate_mega_verify(width: int, checkpoint_stride: int) -> None:
        if not MEGA_GDN_MTP_MIN_VERIFY_TOKENS <= width <= MEGA_GDN_MTP_MAX_VERIFY_TOKENS:
            raise ValueError(f"Qwen4 MegaGdnMtpDecode does not support verify width {width}")
        if width != checkpoint_stride:
            raise ValueError("Qwen4 MegaGdnMtpDecode requires one checkpoint per verify token")

    def forward_mega_verify(self, hidden: torch.Tensor, cache: LayerCache, batch: Qwen4Batch) -> torch.Tensor:
        width = batch.verify_width
        packed, z, b, a = self._project_packed(hidden)
        packed = packed.reshape(-1, width, self.conv_dim)
        z = z.reshape(-1, width, self.num_v_heads, self.value_head_dim)
        b = b.reshape(-1, width, self.num_v_heads)
        a = a.reshape_as(b)

        verify = batch.gdn_verify
        if verify is not None and packed.size(0) <= _MEGA_GDN_MAX_BATCH_SIZE:
            # MegaGDN reads checkpoint accepted-1 before committing the new window.
            # A shared prefix is read-only. The write slot may differ from the source.
            output = kernels.mega_gdn_mtp_decode(
                packed.contiguous(),
                verify.unit_gate,
                b.contiguous(),
                a.contiguous(),
                self.conv1d_weight,
                cache.conv,
                self.A_log,
                self.dt_bias,
                cache.ssm,
                verify.read,
                verify.write,
                verify.accepted,
                self.norm_weight,
                fla_ssm_state_layout=True,
            )
            value = _restore_sigmoid_gate(output, z)
            return self.out_proj(value.reshape(hidden.shape[0], self.value_dim))

        first = batch.state_step(width, 0)
        # Conv checkpoints overlap by kernel_size - 2 rows. Capture the
        # accepted window before writing any destination, including forks.
        history_len = self.conv_kernel_size - 1
        history_rows = batch.accepted_offset[:, None] + torch.arange(history_len, device=hidden.device)
        history = torch.where(batch.initial[:, None, None], cache.conv[batch.read[:, None], history_rows], 0)
        state = torch.where(first.initial[:, None, None, None], cache.ssm.index_select(0, first.read), 0)
        offsets = torch.arange(width, device=hidden.device)
        outputs = []
        for start in range(0, packed.size(0), _MEGA_GDN_MAX_BATCH_SIZE):
            end = min(start + _MEGA_GDN_MAX_BATCH_SIZE, packed.size(0))
            rows = slice(start, end)
            size = end - start
            # MegaGDN uses a compact S+2 Conv history and indexes the SSM
            # checkpoint pool with the same logical slots. Seed checkpoint 0
            # with each request's already-selected state.
            conv_state = history.new_empty((size, width + 2, self.conv_dim))
            conv_state[:, : self.conv_kernel_size - 1].copy_(history[rows])
            ssm_state = state.new_empty((size * width, *state.shape[1:]))
            ssm_state[::width].copy_(state[rows])
            slots = torch.arange(size, device=hidden.device, dtype=torch.int32)
            output = kernels.mega_gdn_mtp_decode(
                packed[rows].contiguous(),
                torch.ones_like(z[rows], memory_format=torch.contiguous_format),
                b[rows].contiguous(),
                a[rows].contiguous(),
                self.conv1d_weight,
                conv_state,
                self.A_log,
                self.dt_bias,
                ssm_state,
                slots,
                slots,
                torch.ones_like(slots),
                self.norm_weight,
                # The xLLM cache and TileLang recurrence both use [key, value].
                fla_ssm_state_layout=True,
            )
            outputs.append(_restore_sigmoid_gate(output, z[rows]))

            write = (first.write[rows, None] + offsets).flatten()
            cache.conv.index_copy_(0, batch.write[rows], conv_state)
            cache.ssm.index_copy_(0, write, ssm_state)
        output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return self.out_proj(output.reshape(hidden.shape[0], self.value_dim))

    def forward(self, hidden: torch.Tensor, cache: LayerCache, batch: Qwen4Batch) -> torch.Tensor:
        if cache.conv is None or cache.ssm is None:
            raise ValueError("Qwen4 linear attention requires Conv and SSM caches")
        prefill = batch.gdn_prefill
        if prefill is not None:
            packed, a, b, z = self._project_prefill_inputs(hidden)
            output = kernels.mega_gdn_prefill(
                packed,
                b,
                a,
                prefill.unit_gate,
                self.conv1d_weight,
                cache.conv,
                self.A_log,
                self.dt_bias,
                prefill.conv_read,
                prefill.conv_write,
                prefill.ssm_read,
                prefill.ssm_write,
                cache.ssm,
                batch.cu_seqlens,
                self.norm_weight,
                prefill.num_matrices,
            )
            value = _restore_sigmoid_gate(output, z)
            return self.out_proj(value.flatten(1))

        if hidden.shape[0] != batch.write.numel():
            raise ValueError("Qwen4 GDN decode requires one token per request")
        packed, z, b, a = self._project_packed(hidden)
        conv = cache.conv[:, : self.conv_kernel_size - 1]
        stride = cache.ssm.size(0) // cache.conv.size(0)
        state = batch.state_step(stride, 0) if stride > 1 else batch
        histories = torch.where(batch.initial[:, None, None], conv.index_select(0, batch.read), 0)
        states = torch.where(batch.initial[:, None, None, None], cache.ssm.index_select(0, state.read), 0)
        history = torch.cat((histories, packed[:, None]), dim=1)
        filtered = F.silu((history.float() * self.conv1d_weight.float()).sum(1).to(hidden.dtype))
        conv.index_copy_(0, batch.write, history[:, 1:])
        # Snapshot reads before writing: prefix forks may use a different live slot.
        cache.ssm.index_copy_(0, state.write, states)
        output = _decode_state(
            filtered,
            a.contiguous(),
            b.contiguous(),
            self.A_log,
            self.dt_bias,
            cache.ssm,
            state.write.int(),
            self.key_head_dim**-0.5,
        ).reshape(-1, self.num_v_heads, self.value_head_dim)
        from xllm.python_v2.platforms.npu.ops.triton.rms_norm import rms_norm_sigmoid_gated

        value = rms_norm_sigmoid_gated(output, z.view_as(output), self.norm_weight, self.cfg.rms_norm_eps)
        return self.out_proj(value.flatten(1))


def _decode_state(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Advance the recurrent state by one token per sequence.

    Args:
        mixed_qkv: Packed projection of shape ``[batch_size, qkv_size]``.
        a: Gate projection of shape ``[batch_size, num_value_heads]``.
        b: Beta projection of shape ``[batch_size, num_value_heads]``.
        a_log: Per-head log decay of shape ``[num_value_heads]``.
        dt_bias: Per-head timestep bias of shape ``[num_value_heads]``.
        initial_state: Recurrent state pool, updated in place.
            Shape ``[num_slots, num_value_heads, value_dim, key_dim]``.
        state_indices: State slot of every sequence.
        scale: Query scale.

    Returns:
        Output of shape ``[batch_size, 1, num_value_heads, value_head_dim]``.
    """
    batch = mixed_qkv.shape[0]
    num_value_heads, value_dim, key_dim = initial_state.shape[-3:]
    qkv_dim = mixed_qkv.shape[1]
    query_key_dim = qkv_dim - num_value_heads * value_dim
    query_dim = query_key_dim // 2
    num_key_heads = query_dim // key_dim

    # Split mixed_qkv
    q_flat = mixed_qkv[:, :query_dim]
    k_flat = mixed_qkv[:, query_dim : 2 * query_dim]
    v_flat = mixed_qkv[:, 2 * query_dim :]

    q = q_flat.view(batch, num_key_heads, key_dim)
    k = k_flat.view(batch, num_key_heads, key_dim)
    v = v_flat.view(batch, num_value_heads, value_dim)

    # Kernel expects [batch, seq_len, heads, dim] — add seq dim for decode
    q = q.unsqueeze(1)  # [batch, 1, num_key_heads, key_dim]
    k = k.unsqueeze(1)  # [batch, 1, num_key_heads, key_dim]
    v = v.unsqueeze(1)  # [batch, 1, num_value_heads, value_dim]

    # Kernel does l2norm, gating, GQA expansion, and recurrence internally.
    # cu_seqlens for decode: each seq has 1 token.
    cu_seqlens = torch.arange(batch + 1, dtype=torch.int32, device=mixed_qkv.device)

    output = torch.ops.xllm_ops.fused_sigmoid_gating_delta_rule_decode(
        a_log,
        a.unsqueeze(1),
        dt_bias,
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        b.unsqueeze(1),
        initial_state,
        state_indices,
        cu_seqlens,
        scale,
    )
    return output.unsqueeze(1)
