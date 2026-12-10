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

from __future__ import annotations

from typing import Protocol

import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
    GdnMetadata,
    GdnSpecVerifyMetadata,
    GdnStateCache,
)
from xllm.python_v2.platforms.musa.ops.attention.causal_conv1d import (
    causal_conv1d_decode,
    causal_conv1d_prefill,
    causal_conv1d_spec_verify,
    causal_conv1d_spec_verify_with_proj,
    gdn_prefill_conv_norm,
)
from xllm.python_v2.platforms.musa.ops.fp8_linear import (
    MusaFP8RowParallelLinear,
    MusaMixedGDNProjection,
    reserve_fp8_weight_storage,
)
from xllm.python_v2.platforms.musa.ops.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from xllm.python_v2.platforms.musa.ops.distributed.pcp import MusaPcpContext
from xllm.python_v2.platforms.musa.runners.piecewise_graph import active_piecewise_session
from xllm.python_v2.platforms.musa.ops.normalization import rms_norm_gated, rms_norm_gated_fp8


class GdnConfig(Protocol):
    hidden_size: int
    tp_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    rms_norm_eps: float
    weight_quant_method: str


class Qwen3_5GatedDeltaNet(nn.Module):
    def __init__(self, cfg: GdnConfig, layer_id: int, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.num_k_heads = cfg.linear_num_key_heads // cfg.tp_size
        self.num_v_heads = cfg.linear_num_value_heads // cfg.tp_size
        self.key_head_dim, self.value_head_dim = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        self.key_dim, self.value_dim = self.num_k_heads * self.key_head_dim, self.num_v_heads * self.value_head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.conv_kernel_size = cfg.linear_conv_kernel_dim
        if dtype != torch.bfloat16 or self.conv_kernel_size != 4:
            raise NotImplementedError("MUSA Qwen3.5 GDN requires BF16 activations and convolution width 4")
        self._projection_sizes = (self.conv_dim, self.value_dim, self.num_v_heads, self.num_v_heads)
        self.in_proj = ColumnParallelLinear(
            cfg.hidden_size, sum(self._projection_sizes), cfg.tp_size, dtype=dtype, device=device
        )
        self.out_proj = RowParallelLinear(self.value_dim, cfg.hidden_size, cfg.tp_size, dtype=dtype, device=device)
        if cfg.weight_quant_method == "fp8":
            reserve_fp8_weight_storage(self.in_proj)
            reserve_fp8_weight_storage(self.out_proj)
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32, device=device))
        self.dt_bias = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32, device=device))
        self.norm_weight = nn.Parameter(torch.ones(self.value_head_dim, dtype=dtype, device=device))
        self.conv1d_weight = nn.Parameter(torch.empty(self.conv_dim, self.conv_kernel_size, dtype=dtype, device=device))

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        quantized_input: tuple[torch.Tensor, torch.Tensor] | None = None,
        projection_output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import (
            chunk_gated_delta_rule,
            fused_gdn_prefill_post_conv,
            fused_recurrent_gated_delta_rule_packed_decode,
        )
        from xllm.python_v2.platforms.musa.ops.tilelang.gdn_packing import prepare_gdn_prefill_gates
        from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import (
            copy_gdn_state_rows,
            finalize_gdn_prefill_state,
            prepare_gdn_prefill_state,
        )

        metadata = get_execution_context(GdnMetadata)
        if metadata is None:
            raise RuntimeError("Qwen3.5 GDN metadata is unavailable")
        cache = metadata.state_caches[self.layer_id]
        pcp = get_execution_context(MusaPcpContext)
        if pcp is not None and pcp.receives_prefix_state:
            pcp.expect_prefix_rows((1, *cache.conv_state.shape[1:]), cache.conv_state.dtype, cache.conv_state.device)
            pcp.expect_prefix_rows((1, *cache.ssm_state.shape[1:]), cache.ssm_state.dtype, cache.ssm_state.device)
        fuse_sv_ba = (
            isinstance(metadata, GdnSpecVerifyMetadata)
            and isinstance(self.in_proj, MusaMixedGDNProjection)
            and self.in_proj.ba.bias is None
            and self.conv_kernel_size == 4
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and self.in_proj.ba.weight.dtype == torch.bfloat16
            and 1 <= metadata.read_state_indices.numel() <= 16
            and 2 <= metadata.query_width <= 8
            and hidden.shape[1] % 8 == 0
            and hidden.shape[1] <= 8192
            and hidden.is_contiguous()
            and self.in_proj.ba.weight.is_contiguous()
        )
        if fuse_sv_ba:
            qkv_z = (
                self.in_proj.qkv_z.forward_quantized(*quantized_input)
                if quantized_input is not None
                else self.in_proj.qkv_z(hidden)
            )
            mixed_qkv, z = qkv_z.split((self.conv_dim, self.value_dim), dim=-1)
            z = z.view(-1, self.num_v_heads, self.value_head_dim)
            output = self._spec_verify_fused(mixed_qkv, hidden, self.in_proj.ba.weight, metadata, cache)
        else:
            if quantized_input is None:
                projected = self.in_proj(hidden)
            else:
                if not isinstance(self.in_proj, MusaMixedGDNProjection):
                    raise ValueError("Quantized GDN input requires mixed FP8/BF16 projections")
                projected = self.in_proj.forward_quantized(hidden, *quantized_input)
            if isinstance(self.in_proj, MusaMixedGDNProjection):
                mixed_qkv, z = projected[0].split((self.conv_dim, self.value_dim), dim=-1)
                b, a = projected[1].split(self.num_v_heads, dim=-1)
            else:
                mixed_qkv, z, b, a = projected.split(self._projection_sizes, dim=-1)
            z = z.view(-1, self.num_v_heads, self.value_head_dim)
            if isinstance(metadata, GdnSpecVerifyMetadata):
                output = self._spec_verify(mixed_qkv, a, b, metadata, cache)
            elif metadata.is_prefill and active_piecewise_session() is not None:
                session = active_piecewise_session()
                assert session is not None
                bucket_rows = mixed_qkv.shape[0]
                out_buf = torch.empty(
                    (bucket_rows, self.num_v_heads, self.value_head_dim),
                    dtype=mixed_qkv.dtype,
                    device=mixed_qkv.device,
                )
                live_tokens = session.capture_num_tokens
                layer_id = self.layer_id

                def _replay_gdn_prefill(contexts: dict, num_tokens: int) -> None:
                    live_meta = contexts[GdnMetadata]
                    live_cache = live_meta.state_caches[layer_id]
                    r, w = live_meta.read_state_indices, live_meta.write_state_indices
                    v_mask = live_meta.valid_state_mask
                    copy_gdn_state_rows(live_cache.conv_state, r, w, v_mask)
                    c_state = live_cache.conv_state[:, : self.conv_kernel_size - 1, :]
                    c_slots = live_meta.conv_slots
                    s_read, s_write = live_meta.ssm_read_indices, live_meta.ssm_write_indices
                    mq = mixed_qkv[:num_tokens]
                    la = a[:num_tokens]
                    lb = b[:num_tokens]
                    cu = live_meta.cu_seqlens
                    normalized = self.key_head_dim == self.value_head_dim == 128 and mq.shape[0] > 1
                    fused_conv = (
                        normalized
                        and self.conv_kernel_size == 4
                        and self.conv1d_weight.is_contiguous()
                        and mq.stride(1) == 1
                        and mq.stride(0) % 4 == 0
                        and mq.storage_offset() % 4 == 0
                    )
                    if fused_conv:
                        q_t, k_t, v_t = gdn_prefill_conv_norm(
                            mq, self.conv1d_weight, c_state, c_slots, v_mask, cu, self.num_k_heads
                        )
                        g_t, beta_t = prepare_gdn_prefill_gates(la, lb, self.dt_bias, self.A_log)
                    else:
                        mq = causal_conv1d_prefill(mq, self.conv1d_weight, c_state, c_slots, v_mask, cu)
                        q_t, k_t, v_t, g_t, beta_t = fused_gdn_prefill_post_conv(
                            mq,
                            la,
                            lb,
                            self.A_log,
                            self.dt_bias,
                            self.num_k_heads,
                            self.key_head_dim,
                            self.value_head_dim,
                            normalize_qk=normalized,
                        )
                    init_s = prepare_gdn_prefill_state(live_cache.ssm_state, s_read, v_mask)
                    out_t, final_s = chunk_gated_delta_rule(
                        q_t, k_t, v_t, g_t, beta_t, init_s, cu, qk_normalized=normalized
                    )
                    out_t = finalize_gdn_prefill_state(out_t, final_s, live_cache.ssm_state, s_write, cu)
                    out_buf[:num_tokens].copy_(out_t.view(num_tokens, self.num_v_heads, self.value_head_dim))

                output = session.run_eager(
                    _replay_gdn_prefill,
                    {GdnMetadata: metadata},
                    live_tokens,
                    out_buf,
                )
            else:
                read, write = metadata.read_state_indices, metadata.write_state_indices
                valid = metadata.valid_state_mask
                copy_gdn_state_rows(cache.conv_state, read, write, valid)
                conv = cache.conv_state[:, : self.conv_kernel_size - 1, :]
                slots = metadata.conv_slots
                ssm_read, ssm_write = metadata.ssm_read_indices, metadata.ssm_write_indices
                if metadata.is_prefill:
                    cu_seqlens = pcp.local_cu_seqlens if pcp is not None else metadata.cu_seqlens
                    prefill_valid = valid
                    if pcp is not None and pcp.receives_prefix_state:
                        pcp.receive_prefix_cache_row(cache.conv_state, write)
                        prefill_valid = torch.ones_like(valid)
                    normalized = self.key_head_dim == self.value_head_dim == 128 and mixed_qkv.shape[0] > 1
                    fused_conv = (
                        normalized
                        and self.conv_kernel_size == 4
                        and self.conv1d_weight.is_contiguous()
                        and mixed_qkv.stride(1) == 1
                        and mixed_qkv.stride(0) % 4 == 0
                        and mixed_qkv.storage_offset() % 4 == 0
                    )
                    if fused_conv:
                        q, k, v = gdn_prefill_conv_norm(
                            mixed_qkv, self.conv1d_weight, conv, slots, prefill_valid, cu_seqlens, self.num_k_heads
                        )
                        g, beta = prepare_gdn_prefill_gates(a, b, self.dt_bias, self.A_log)
                    else:
                        mixed_qkv = causal_conv1d_prefill(
                            mixed_qkv, self.conv1d_weight, conv, slots, prefill_valid, cu_seqlens
                        )
                        q, k, v, g, beta = fused_gdn_prefill_post_conv(
                            mixed_qkv,
                            a,
                            b,
                            self.A_log,
                            self.dt_bias,
                            self.num_k_heads,
                            self.key_head_dim,
                            self.value_head_dim,
                            normalize_qk=normalized,
                        )
                    if pcp is not None and not pcp.receives_prefix_state:
                        pcp.send_prefix_cache_row(cache.conv_state, write)
                    if pcp is not None and pcp.receives_prefix_state:
                        initial = pcp.take_prefix_rows()
                    else:
                        initial = prepare_gdn_prefill_state(cache.ssm_state, ssm_read, valid)
                    output, final = chunk_gated_delta_rule(
                        q, k, v, g, beta, initial, cu_seqlens, qk_normalized=normalized
                    )
                    output = finalize_gdn_prefill_state(output, final, cache.ssm_state, ssm_write, cu_seqlens)
                    if pcp is not None:
                        if not pcp.receives_prefix_state:
                            pcp.send_prefix_rows(final)
                        pcp.defer_final_state(cache.conv_state, write)
                        pcp.defer_final_state(cache.ssm_state, ssm_write)
                else:
                    copy_gdn_state_rows(cache.ssm_state, ssm_read, ssm_write, valid)
                    mixed_qkv = causal_conv1d_decode(mixed_qkv, self.conv1d_weight, conv, slots, metadata.cu_seqlens)
                    output = fused_recurrent_gated_delta_rule_packed_decode(
                        mixed_qkv if mixed_qkv.is_contiguous() else mixed_qkv.contiguous(),
                        a if a.is_contiguous() else a.contiguous(),
                        b if b.is_contiguous() else b.contiguous(),
                        self.A_log,
                        self.dt_bias,
                        cache.ssm_state,
                        metadata.ssm_slots,
                        self.key_head_dim**-0.5,
                    )
        output = output.view(-1, self.num_v_heads, self.value_head_dim)
        if isinstance(self.out_proj, MusaFP8RowParallelLinear) and self.value_head_dim == 128:
            quantized, scales = rms_norm_gated_fp8(output, z, self.norm_weight, self.cfg.rms_norm_eps)
            return self.out_proj.forward_quantized(quantized, scales, output=projection_output)
        output = rms_norm_gated(output, z, self.norm_weight, self.cfg.rms_norm_eps)
        return self.out_proj(output.reshape(-1, self.value_dim), output=projection_output)

    def _spec_verify_fused(
        self,
        mixed_qkv: torch.Tensor,
        ba_input: torch.Tensor,
        ba_weight: torch.Tensor,
        metadata: GdnSpecVerifyMetadata,
        cache: GdnStateCache,
    ) -> torch.Tensor:
        from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import gated_delta_rule_spec_verify
        from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import copy_gdn_state_rows

        requests, width = metadata.read_state_indices.numel(), metadata.query_width
        read, write = metadata.read_state_indices, metadata.write_state_indices
        copy_gdn_state_rows(cache.conv_state, read, write, metadata.valid_state_mask)
        mixed_qkv, ba = causal_conv1d_spec_verify_with_proj(
            mixed_qkv.reshape(requests, width, self.conv_dim),
            self.conv1d_weight,
            cache.conv_state,
            metadata.conv_slots,
            metadata.num_accepted_tokens,
            ba_input,
            ba_weight,
        )
        b, a = ba.split(self.num_v_heads, dim=-1)
        return gated_delta_rule_spec_verify(
            mixed_qkv,
            a.reshape(requests, width, self.num_v_heads),
            b.reshape(requests, width, self.num_v_heads),
            self.A_log,
            self.dt_bias,
            cache.ssm_state,
            read,
            write,
            metadata.num_accepted_tokens,
            self.key_head_dim**-0.5,
            accepted_indices=metadata.accepted_ssm_indices,
        )

    def _spec_verify(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        metadata: GdnSpecVerifyMetadata,
        cache: GdnStateCache,
    ) -> torch.Tensor:
        from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import gated_delta_rule_spec_verify
        from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import copy_gdn_state_rows

        requests, width = metadata.read_state_indices.numel(), metadata.query_width
        read, write = metadata.read_state_indices, metadata.write_state_indices
        copy_gdn_state_rows(cache.conv_state, read, write, metadata.valid_state_mask)
        mixed_qkv = causal_conv1d_spec_verify(
            mixed_qkv.reshape(requests, width, self.conv_dim),
            self.conv1d_weight,
            cache.conv_state,
            metadata.conv_slots,
            metadata.num_accepted_tokens,
        )
        return gated_delta_rule_spec_verify(
            mixed_qkv,
            a.reshape(requests, width, self.num_v_heads),
            b.reshape(requests, width, self.num_v_heads),
            self.A_log,
            self.dt_bias,
            cache.ssm_state,
            read,
            write,
            metadata.num_accepted_tokens,
            self.key_head_dim**-0.5,
            accepted_indices=metadata.accepted_ssm_indices,
        )
