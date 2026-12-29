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

from functools import lru_cache
from typing import Protocol


@lru_cache(maxsize=16)
def _native_gdn_prefill_supported(num_k_heads: int, num_v_heads: int) -> bool:
    return hasattr(torch.ops.xllm_ops, "musa_gdn_prefill_supported") and bool(
        torch.ops.xllm_ops.musa_gdn_prefill_supported(num_k_heads, num_v_heads)
    )


import torch
import torch.nn as nn

from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
    GdnMetadata,
    GdnSpecVerifyMetadata,
    GdnStateCache,
    same_state_indices,
)
from xllm.python_v2.platforms.musa.ops.attention.causal_conv1d import (
    causal_conv1d_decode,
    causal_conv1d_prefill,
    causal_conv1d_spec_verify,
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
from xllm.python_v2.platforms.musa.ops.normalization import fast_rms_norm_gated_fp8, rms_norm_gated, rms_norm_gated_fp8
from xllm.python_v2.platforms.musa.ops.qwen4_projection import Qwen4InputProjection, Qwen4OutputProjection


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
    input_projection = ColumnParallelLinear
    output_projection = RowParallelLinear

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
        self.in_proj = self.input_projection(
            cfg.hidden_size, sum(self._projection_sizes), cfg.tp_size, dtype=dtype, device=device, avoid_m1_gemv=True
        )
        self.out_proj = self.output_projection(self.value_dim, cfg.hidden_size, cfg.tp_size, dtype=dtype, device=device)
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
        from xllm.python_v2.platforms.musa.ops.distributed.pcp_exchange import PcpExchange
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
            scatter_gdn_conv_prefix,
        )

        metadata = get_execution_context(GdnMetadata)
        if metadata is None:
            raise RuntimeError("Qwen3.5 GDN metadata is unavailable")
        cache = metadata.state_caches[self.layer_id]
        pcp_ctx = get_execution_context(PcpExchange)
        use_pcp_prefill = (
            pcp_ctx is not None and metadata.is_prefill and not isinstance(metadata, GdnSpecVerifyMetadata)
        )
        fuse_verify_conv_proj = False
        if isinstance(self.in_proj, MusaMixedGDNProjection):
            verify_query_width = metadata.query_width if isinstance(metadata, GdnSpecVerifyMetadata) else 1
            if isinstance(metadata, GdnSpecVerifyMetadata):
                requests = metadata.read_state_indices.numel()
                ba = self.in_proj.ba
                fuse_verify_conv_proj = (
                    1 <= requests <= 16
                    and 2 <= verify_query_width <= 8
                    and self.conv_kernel_size == 4
                    and hidden.device.type == "musa"
                    and hidden.dtype == torch.bfloat16
                    and ba.weight.dtype == torch.bfloat16
                    and ba.weight.device == hidden.device
                    and ba.bias is None
                    and not ba.gather_output
                    and hidden.ndim == 2
                    and hidden.shape[0] == requests * verify_query_width
                    and hidden.shape[1] == ba.weight.shape[1]
                    and hidden.shape[1] % 8 == 0
                    and hidden.shape[1] <= 6144
                    and hidden.is_contiguous()
                    and ba.weight.is_contiguous()
                    and hidden.data_ptr() % 16 == 0
                    and ba.weight.data_ptr() % 16 == 0
                )
            if fuse_verify_conv_proj:
                qkv_z = (
                    self.in_proj.qkv_z(hidden)
                    if quantized_input is None
                    else self.in_proj.qkv_z.forward_quantized(*quantized_input)
                )
                mixed_qkv, z = qkv_z.split((self.conv_dim, self.value_dim), dim=-1)
                a = b = None
            elif use_pcp_prefill:
                qkv_z = (
                    self.in_proj.qkv_z(hidden)
                    if quantized_input is None
                    else self.in_proj.qkv_z.forward_quantized(*quantized_input)
                )
                mixed_qkv, z = qkv_z.split((self.conv_dim, self.value_dim), dim=-1)
                self._exchange_pcp_prefix(pcp_ctx, mixed_qkv, cache.ssm_state)
                b, a = self.in_proj.ba(hidden).split(self.num_v_heads, dim=-1)
            else:
                if quantized_input is None:
                    projected = self.in_proj(hidden, verify_query_width=verify_query_width)
                else:
                    projected = self.in_proj.forward_quantized(
                        hidden, *quantized_input, verify_query_width=verify_query_width
                    )
                mixed_qkv, z = projected[0].split((self.conv_dim, self.value_dim), dim=-1)
                b, a = projected[1].split(self.num_v_heads, dim=-1)
        else:
            if quantized_input is not None:
                raise ValueError("Quantized GDN input requires mixed FP8/BF16 projections")
            mixed_qkv, z, b, a = self.in_proj(hidden).split(self._projection_sizes, dim=-1)
            if use_pcp_prefill:
                self._exchange_pcp_prefix(pcp_ctx, mixed_qkv, cache.ssm_state)
        z = z.view(-1, self.num_v_heads, self.value_head_dim)
        if isinstance(metadata, GdnSpecVerifyMetadata):
            return self._spec_verify(
                mixed_qkv,
                a,
                b,
                z,
                metadata,
                cache,
                projection_output,
                proj_input=hidden if fuse_verify_conv_proj else None,
            )
        else:
            read, write = metadata.read_state_indices, metadata.write_state_indices
            conv = cache.conv_state[:, : self.conv_kernel_size - 1, :]
            indices = metadata.state_indices(cache.checkpoint_stride)
            slots, valid = indices.conv_slots, indices.valid
            ssm_read, ssm_write = indices.ssm_read, indices.ssm_write
            if metadata.is_prefill:
                native_prefill_supported = (
                    mixed_qkv.device.type == "musa"
                    and mixed_qkv.dtype == torch.bfloat16
                    and self.key_head_dim == 128
                    and self.value_head_dim == 128
                    and (self.num_k_heads, self.num_v_heads) in ((16, 48), (8, 24), (4, 12), (16, 32), (8, 16), (4, 8))
                    and _native_gdn_prefill_supported(self.num_k_heads, self.num_v_heads)
                )
                if use_pcp_prefill and pcp_ctx.receives_prefix_state:
                    conv_prefix = pcp_ctx.take_prefix_rows()
                    scatter_gdn_conv_prefix(cache.conv_state, write, conv_prefix)
                    valid = metadata.get_pcp_recv_valid()
                else:
                    if read.data_ptr() != write.data_ptr() and (
                        metadata.validity_host_values is None or any(metadata.validity_host_values)
                    ):
                        copy_gdn_state_rows(cache.conv_state, read, write, valid)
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
                        mixed_qkv, self.conv1d_weight, conv, slots, valid, metadata.cu_seqlens, self.num_k_heads
                    )
                    g, beta = prepare_gdn_prefill_gates(a, b, self.dt_bias, self.A_log)
                else:
                    mixed_qkv = causal_conv1d_prefill(
                        mixed_qkv, self.conv1d_weight, conv, slots, valid, metadata.cu_seqlens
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
                host_ids = metadata.write_state_ids_host_values
                use_native_prefill = (
                    native_prefill_supported
                    and q.dtype == torch.bfloat16
                    and k.dtype == torch.bfloat16
                    and v.dtype == torch.bfloat16
                    and g.dtype == torch.float32
                    and beta.dtype == torch.float32
                )
                direct_final_view = None
                if (
                    use_native_prefill
                    and host_ids is not None
                    and len(host_ids) == 1
                    and host_ids[0] > 0
                    and cache.ssm_state.is_contiguous()
                ):
                    slot_idx = host_ids[0] * cache.checkpoint_stride
                    direct_final_view = cache.ssm_state[slot_idx : slot_idx + 1]
                initial_mask = None
                if use_pcp_prefill and pcp_ctx.receives_prefix_state:
                    initial = pcp_ctx.take_prefix_rows().to(torch.float32)
                    initial_mask = valid
                elif (
                    direct_final_view is not None
                    and metadata.validity_host_values is not None
                    and len(metadata.validity_host_values) == 1
                ):
                    if not metadata.validity_host_values[0]:
                        initial = None
                    elif ssm_read.data_ptr() == ssm_write.data_ptr():
                        initial = direct_final_view
                    elif (
                        metadata.read_state_ids_host_values is not None
                        and len(metadata.read_state_ids_host_values) == 1
                        and metadata.read_state_ids_host_values[0] > 0
                    ):
                        read_slot_idx = metadata.read_state_ids_host_values[0] * cache.checkpoint_stride
                        initial = cache.ssm_state[read_slot_idx : read_slot_idx + 1]
                    else:
                        initial = prepare_gdn_prefill_state(cache.ssm_state, ssm_read, valid)
                else:
                    initial = prepare_gdn_prefill_state(cache.ssm_state, ssm_read, valid)
                if use_native_prefill:
                    if use_pcp_prefill:
                        local_lens = (
                            pcp_ctx.rank0_query_lengths if pcp_ctx.cp_rank == 0 else pcp_ctx.rank1_query_lengths
                        )
                        cu_seqlens_host = [0]
                        for width in local_lens:
                            cu_seqlens_host.append(cu_seqlens_host[-1] + width)
                    elif metadata.cu_seqlens_host is not None:
                        cu_seqlens_host = list(metadata.cu_seqlens_host)
                    else:
                        cu_seqlens_host = [int(x) for x in metadata.cu_seqlens.tolist()]
                    output, final = torch.ops.xllm_ops.musa_gdn_prefill(
                        q,
                        k,
                        v,
                        g,
                        beta,
                        initial,
                        initial_mask,
                        metadata.cu_seqlens,
                        cu_seqlens_host,
                        normalized,
                        direct_final_view,
                    )
                    if final.dtype != torch.float32:
                        final = final.to(torch.float32)
                else:
                    output, final = chunk_gated_delta_rule(
                        q, k, v, g, beta, initial, metadata.cu_seqlens, qk_normalized=normalized
                    )
                if use_pcp_prefill and not pcp_ctx.receives_prefix_state:
                    pcp_ctx.send_prefix_rows(final.to(cache.ssm_state.dtype))
                if direct_final_view is None:
                    output = finalize_gdn_prefill_state(output, final, cache.ssm_state, ssm_write, metadata.cu_seqlens)
                if use_pcp_prefill:
                    host_ids = metadata.write_state_ids_host_values
                    single_slot_id = (
                        host_ids[0] if host_ids is not None and len(host_ids) == 1 and host_ids[0] > 0 else -1
                    )
                    pcp_ctx.defer_final_state(cache.conv_state, write, single_slot_id=single_slot_id)
                    pcp_ctx.defer_final_state(
                        cache.ssm_state,
                        ssm_write,
                        single_slot_id=single_slot_id * cache.checkpoint_stride if single_slot_id >= 0 else -1,
                    )
            else:
                copy_gdn_state_rows(cache.conv_state, read, write, valid)
                copy_gdn_state_rows(cache.ssm_state, ssm_read, ssm_write, valid)
                if cache.checkpoint_stride == 1 and self._supports_direct_verify(mixed_qkv, cache):
                    mixed_qkv = causal_conv1d_spec_verify(
                        mixed_qkv.unsqueeze(1), self.conv1d_weight, conv, *indices.single_step_conv
                    )
                    output = self._verify_recurrence(
                        mixed_qkv, a, b, cache, indices.ssm_slots, indices.ssm_slots, shared=True
                    )
                else:
                    mixed_qkv = causal_conv1d_decode(mixed_qkv, self.conv1d_weight, conv, slots, metadata.cu_seqlens)
                    output = fused_recurrent_gated_delta_rule_packed_decode(
                        mixed_qkv.contiguous(),
                        a.contiguous(),
                        b.contiguous(),
                        self.A_log,
                        self.dt_bias,
                        cache.ssm_state,
                        indices.ssm_slots,
                        self.key_head_dim**-0.5,
                    )
        output = output.view(-1, self.num_v_heads, self.value_head_dim)
        if isinstance(self.out_proj, MusaFP8RowParallelLinear) and self.value_head_dim == 128:
            quantized, scales = fast_rms_norm_gated_fp8(output, z, self.norm_weight, self.cfg.rms_norm_eps)
            return self.out_proj.forward_quantized(quantized, scales, output=projection_output)
        output = self._output_norm(output, z)
        return self._project_output(output.reshape(-1, self.value_dim), projection_output)

    def _project_output(self, hidden: torch.Tensor, output: torch.Tensor | None) -> torch.Tensor:
        return self.out_proj(hidden, output=output)

    def _output_norm(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return rms_norm_gated(output, gate, self.norm_weight, self.cfg.rms_norm_eps)

    def _supports_fused_verify_norm(self) -> bool:
        return True

    def _uses_sigmoid_gate(self) -> bool:
        return False

    def _supports_direct_verify(self, mixed_qkv: torch.Tensor, cache: GdnStateCache) -> bool:
        return (
            self._uses_sigmoid_gate()
            and mixed_qkv.device.type == "musa"
            and mixed_qkv.dtype == torch.bfloat16
            and cache.ssm_state.dtype == torch.float32
            and self.key_head_dim == self.value_head_dim == 128
            and not isinstance(self.out_proj, MusaFP8RowParallelLinear)
        )

    def _verify_recurrence(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        cache: GdnStateCache,
        read: torch.Tensor,
        write: torch.Tensor,
        *,
        shared: bool,
    ) -> torch.Tensor | None:
        requests, width, _ = mixed_qkv.shape
        min_tilelang_heads = 128 if width in (1, 4) else 256
        if shared and (width > 4 or requests * self.num_v_heads >= min_tilelang_heads):
            from xllm.python_v2.platforms.musa.ops.tilelang.gdn_verify_direct import try_verify_in_place

            output = try_verify_in_place(
                mixed_qkv,
                a,
                b,
                self.A_log,
                self.dt_bias,
                cache.ssm_state,
                read,
                write,
                self.num_k_heads,
                self.key_head_dim**-0.5,
            )
            if output is not None:
                return output
        if width > 4 or (requests != 1 and not shared):
            return None
        return torch.ops.xllm_ops.qwen4_gdn_spec_verify(
            mixed_qkv,
            a,
            b,
            self.A_log,
            self.dt_bias,
            cache.ssm_state,
            read,
            write,
            None,
            self.num_k_heads,
            self.key_head_dim**-0.5,
        )

    def _exchange_pcp_prefix(self, pcp_ctx: object, mixed_qkv: torch.Tensor, ssm_state: torch.Tensor) -> None:
        if pcp_ctx.receives_prefix_state:
            pcp_ctx.expect_conv_prefix(self.conv_kernel_size - 1, self.conv_dim, mixed_qkv.dtype, mixed_qkv.device)
            pcp_ctx.expect_prefix_cache_row(ssm_state)
        else:
            conv_prefix = pcp_ctx.extract_conv_prefix(mixed_qkv, self.conv_kernel_size - 1, self.conv_dim)
            pcp_ctx.send_prefix_rows(conv_prefix)

    def _spec_verify(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor | None,
        b: torch.Tensor | None,
        z: torch.Tensor,
        metadata: GdnSpecVerifyMetadata,
        cache: GdnStateCache,
        projection_output: torch.Tensor | None,
        *,
        proj_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import (
            gated_delta_rule_spec_verify,
            gated_delta_rule_spec_verify_norm_fp8,
        )
        from xllm.python_v2.platforms.musa.ops.tilelang.gdn_state import (
            copy_gdn_state_rows,
            publish_gdn_verify_checkpoints,
            publish_gdn_verify_checkpoints_and_norm,
            publish_gdn_verify_checkpoints_and_norm_fp8,
        )
        from xllm.python_v2.platforms.musa.ops.tilelang.gdn_verify_norm_fp8 import can_fuse_gdn_verify_norm_fp8

        requests, width = metadata.read_state_indices.numel(), metadata.query_width
        read, write = metadata.read_state_indices, metadata.write_state_indices
        shared = same_state_indices(read, write)
        direct_conv_read = metadata.allow_inplace_verify and mixed_qkv.device.type == "musa" and not shared
        if not shared and not direct_conv_read:
            copy_gdn_state_rows(cache.conv_state, read, write, metadata.has_initial_state)
        conv_read_indices = read if direct_conv_read else None
        conv_has_init = metadata.has_initial_state if direct_conv_read else None
        if proj_input is not None:
            ba_weight = self.in_proj.ba.weight
            conv_out = torch.empty((requests, width, self.conv_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
            ba_out = torch.empty(
                (requests * width, ba_weight.shape[0]), dtype=proj_input.dtype, device=proj_input.device
            )
            indices_i32 = (
                metadata.conv_state_indices_i32
                if metadata.conv_state_indices_i32 is not None
                else metadata.conv_state_indices.to(torch.int32).contiguous()
            )
            torch.ops.xllm_ops.causal_conv1d_mtp_verify_with_projection(
                mixed_qkv.reshape(requests, width, self.conv_dim).transpose(1, 2),
                self.conv1d_weight,
                cache.conv_state.transpose(1, 2),
                indices_i32,
                metadata.conv_num_accepted_tokens,
                conv_out.transpose(1, 2),
                proj_input,
                ba_weight,
                ba_out,
                conv_read_indices,
                conv_has_init,
            )
            mixed_qkv = conv_out
            b, a = ba_out.split(self.num_v_heads, dim=-1)
        else:
            mixed_qkv = causal_conv1d_spec_verify(
                mixed_qkv.reshape(requests, width, self.conv_dim),
                self.conv1d_weight,
                cache.conv_state,
                metadata.conv_state_indices,
                metadata.conv_num_accepted_tokens,
                read_indices=conv_read_indices,
                has_initial_state=conv_has_init,
            )
        fused_norm = self._supports_fused_verify_norm()
        if (
            metadata.allow_inplace_verify
            and fused_norm
            and mixed_qkv.device.type == "musa"
            and mixed_qkv.dtype == torch.bfloat16
            and cache.ssm_state.dtype == torch.float32
            and cache.ssm_state.is_contiguous()
            and self.key_head_dim == 128
            and self.value_head_dim == 128
            and hasattr(torch.ops.xllm_ops, "musa_gdn_mtp_ckpt_available")
            and torch.ops.xllm_ops.musa_gdn_mtp_ckpt_available(self.num_k_heads, self.num_v_heads, width)
        ):
            from xllm.python_v2.platforms.musa.ops.tilelang import gdn_mtp_ckpt_fused

            is_fp8_out = isinstance(self.out_proj, MusaFP8RowParallelLinear) and self.value_head_dim == 128
            tuned_tv = (
                gdn_mtp_ckpt_fused.select_tile_v(requests, self.num_k_heads, self.num_v_heads) if width == 4 else None
            )
            a_3d = a.reshape(requests, width, self.num_v_heads)
            b_3d = b.reshape(requests, width, self.num_v_heads)
            scale = self.key_head_dim**-0.5
            if (
                tuned_tv == 128
                and z.stride(-1) == 1
                and z.stride(-2) == 128
                and self.norm_weight.is_contiguous()
                and self.norm_weight.dtype == torch.bfloat16
            ):
                flat = mixed_qkv.reshape(requests, width, -1)
                qk_cols = self.num_k_heads * self.key_head_dim
                q_v = flat.narrow(2, 0, qk_cols).view(requests, width, self.num_k_heads, self.key_head_dim)
                k_v = flat.narrow(2, qk_cols, qk_cols).view(requests, width, self.num_k_heads, self.key_head_dim)
                v_v = flat.narrow(2, 2 * qk_cols, self.value_dim).view(
                    requests, width, self.num_v_heads, self.value_head_dim
                )
                tokens = requests * width
                if is_fp8_out:
                    quantized = torch.empty(
                        (tokens, self.num_v_heads, self.value_head_dim),
                        dtype=torch.float8_e4m3fn,
                        device=mixed_qkv.device,
                    )
                    scales = torch.empty((tokens, self.num_v_heads), dtype=torch.float32, device=mixed_qkv.device)
                    gdn_mtp_ckpt_fused.gdn_mtp_ckpt_norm_fp8_kernel(width, self.num_k_heads, self.num_v_heads)(
                        q_v,
                        k_v,
                        v_v,
                        self.A_log,
                        a_3d,
                        self.dt_bias,
                        b_3d,
                        scale,
                        cache.ssm_state,
                        metadata.checkpoint_read_indices,
                        metadata.checkpoint_write_indices,
                        z,
                        self.norm_weight,
                        self.cfg.rms_norm_eps,
                        quantized,
                        scales,
                    )
                    return self.out_proj.forward_quantized(
                        quantized.view(tokens, self.value_dim), scales, output=projection_output
                    )
                normed = torch.empty(
                    (tokens, self.num_v_heads, self.value_head_dim),
                    dtype=mixed_qkv.dtype,
                    device=mixed_qkv.device,
                )
                gdn_mtp_ckpt_fused.gdn_mtp_ckpt_norm_bf16_kernel(width, self.num_k_heads, self.num_v_heads)(
                    q_v,
                    k_v,
                    v_v,
                    self.A_log,
                    a_3d,
                    self.dt_bias,
                    b_3d,
                    scale,
                    cache.ssm_state,
                    metadata.checkpoint_read_indices,
                    metadata.checkpoint_write_indices,
                    z,
                    self.norm_weight,
                    self.cfg.rms_norm_eps,
                    normed,
                )
                return self.out_proj(normed.reshape(-1, self.value_dim), output=projection_output)
            if tuned_tv in (32, 64):
                flat = mixed_qkv.reshape(requests, width, -1)
                qk_cols = self.num_k_heads * self.key_head_dim
                q_v = flat.narrow(2, 0, qk_cols).view(requests, width, self.num_k_heads, self.key_head_dim)
                k_v = flat.narrow(2, qk_cols, qk_cols).view(requests, width, self.num_k_heads, self.key_head_dim)
                v_v = flat.narrow(2, 2 * qk_cols, self.value_dim).view(
                    requests, width, self.num_v_heads, self.value_head_dim
                )
                output = torch.empty(
                    (requests, width, self.num_v_heads, self.value_head_dim),
                    dtype=mixed_qkv.dtype,
                    device=mixed_qkv.device,
                )
                gdn_mtp_ckpt_fused.gdn_mtp_ckpt_tilev_kernel(width, self.num_k_heads, self.num_v_heads, tuned_tv)(
                    q_v,
                    k_v,
                    v_v,
                    self.A_log,
                    a_3d,
                    self.dt_bias,
                    b_3d,
                    scale,
                    cache.ssm_state,
                    metadata.checkpoint_read_indices,
                    metadata.checkpoint_write_indices,
                    output,
                )
            else:
                output = torch.ops.xllm_ops.musa_gdn_mtp_verify_ckpt(
                    mixed_qkv,
                    a_3d,
                    b_3d,
                    self.A_log,
                    self.dt_bias,
                    cache.ssm_state,
                    metadata.checkpoint_read_indices,
                    metadata.checkpoint_write_indices,
                    scale,
                )
            output = output.reshape(-1, self.num_v_heads, self.value_head_dim)
            if is_fp8_out:
                quantized, scales = fast_rms_norm_gated_fp8(output, z, self.norm_weight, self.cfg.rms_norm_eps)
                return self.out_proj.forward_quantized(quantized, scales, output=projection_output)
            output = rms_norm_gated(output, z, self.norm_weight, self.cfg.rms_norm_eps)
            return self.out_proj(output.reshape(-1, self.value_dim), output=projection_output)
        if (
            fused_norm
            and isinstance(self.out_proj, MusaFP8RowParallelLinear)
            and can_fuse_gdn_verify_norm_fp8(
                tp_size=self.cfg.tp_size,
                requests=requests,
                width=width,
                head_geometry=(self.num_k_heads, self.num_v_heads, self.key_head_dim, self.value_head_dim),
            )
        ):
            quantized, scales, intermediate = gated_delta_rule_spec_verify_norm_fp8(
                mixed_qkv,
                a.reshape(requests, width, self.num_v_heads),
                b.reshape(requests, width, self.num_v_heads),
                self.A_log,
                self.dt_bias,
                cache.ssm_state,
                metadata.checkpoint_read_indices,
                self.key_head_dim**-0.5,
                z,
                self.norm_weight,
                self.cfg.rms_norm_eps,
            )
            publish_gdn_verify_checkpoints(intermediate, cache.ssm_state, write)
            return self.out_proj.forward_quantized(quantized, scales, output=projection_output)
        if self._supports_direct_verify(mixed_qkv, cache):
            output = self._verify_recurrence(
                mixed_qkv, a, b, cache, metadata.checkpoint_read_indices, write, shared=shared
            )
            if output is not None:
                output = self._output_norm(output, z)
                return self._project_output(output.reshape(-1, self.value_dim), projection_output)
        output, intermediate = gated_delta_rule_spec_verify(
            mixed_qkv,
            a.reshape(requests, width, self.num_v_heads),
            b.reshape(requests, width, self.num_v_heads),
            self.A_log,
            self.dt_bias,
            cache.ssm_state,
            metadata.checkpoint_read_indices,
            self.key_head_dim**-0.5,
        )
        if fused_norm and self.value_head_dim == 128:
            if isinstance(self.out_proj, MusaFP8RowParallelLinear):
                quantized, scales = publish_gdn_verify_checkpoints_and_norm_fp8(
                    intermediate, cache.ssm_state, write, output, z, self.norm_weight, self.cfg.rms_norm_eps
                )
                return self.out_proj.forward_quantized(quantized, scales, output=projection_output)
            output = publish_gdn_verify_checkpoints_and_norm(
                intermediate, cache.ssm_state, write, output, z, self.norm_weight, self.cfg.rms_norm_eps
            )
        elif self._uses_sigmoid_gate() and self.value_head_dim == 128 and output.device.type == "musa":
            output = publish_gdn_verify_checkpoints_and_norm(
                intermediate,
                cache.ssm_state,
                write,
                output,
                z,
                self.norm_weight,
                self.cfg.rms_norm_eps,
                sigmoid_gate=True,
            )
        else:
            publish_gdn_verify_checkpoints(intermediate, cache.ssm_state, write)
            output = self._output_norm(output, z)
        return self._project_output(output.reshape(-1, self.value_dim), projection_output)


class Qwen4GatedDeltaNet(Qwen3_5GatedDeltaNet):
    input_projection = Qwen4InputProjection
    output_projection = Qwen4OutputProjection

    def _supports_fused_verify_norm(self) -> bool:
        return self.cfg.linear_output_gate == "silu"

    def _uses_sigmoid_gate(self) -> bool:
        return self.cfg.linear_output_gate == "sigmoid"

    def _output_norm(self, output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if self.cfg.linear_output_gate == "silu":
            return super()._output_norm(output, gate)
        if output.device.type == "musa" and self.value_head_dim == 128:
            from xllm.python_v2.platforms.musa.ops.tilelang.qwen4 import sigmoid_gated_norm

            return sigmoid_gated_norm(output, gate, self.norm_weight, self.cfg.rms_norm_eps)
        values = output.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
        return (normalized * self.norm_weight.float() * gate.float().sigmoid()).to(output.dtype)
