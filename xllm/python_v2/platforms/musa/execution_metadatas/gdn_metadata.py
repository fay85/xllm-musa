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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config


@dataclass(frozen=True, slots=True)
class GdnStateCache:
    conv_state: torch.Tensor
    ssm_state: torch.Tensor
    checkpoint_stride: int


@dataclass(frozen=True, slots=True)
class GdnMetadata:
    state_caches: Mapping[int, GdnStateCache]
    read_state_indices: torch.Tensor
    write_state_indices: torch.Tensor
    has_initial_state: torch.Tensor
    cu_seqlens: torch.Tensor
    is_prefill: bool
    valid_state_mask: torch.Tensor
    conv_slots: torch.Tensor
    ssm_read_indices: torch.Tensor
    ssm_write_indices: torch.Tensor
    ssm_slots: torch.Tensor


@dataclass(frozen=True, slots=True)
class GdnSpecVerifyMetadata(GdnMetadata):
    num_accepted_tokens: torch.Tensor
    query_width: int
    accepted_ssm_indices: torch.Tensor


class GdnMetadataBuilder:
    metadata_type = GdnMetadata

    def __init__(
        self,
        layer_ids: Sequence[int],
        conv_dim: int,
        value_heads: int,
        key_dim: int,
        value_dim: int,
        *,
        conv_kernel_size: int = 4,
        query_width: int = 1,
    ) -> None:
        if conv_kernel_size not in (2, 3, 4):
            raise NotImplementedError("MUSA GDN supports convolution kernel sizes 2, 3 and 4")
        if query_width <= 0:
            raise ValueError("GDN query width must be positive")
        self._query_width = query_width
        self._layer_ids = tuple(layer_ids)
        self._conv_dim = conv_dim
        self._conv_kernel_size = conv_kernel_size
        self._ssm_shape = (value_heads, value_dim, key_dim)
        self._caches: dict[int, GdnStateCache] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> GdnMetadataBuilder | None:
        config = merge_text_config(config)
        kinds = derive_layer_types(config)
        layer_ids = tuple(i for i, kind in enumerate(kinds) if kind == "linear_attention")
        if not layer_ids:
            return None
        tp = int(config.get("tp_size", 1))
        key_heads = int(config.get("linear_num_key_heads", 16))
        value_heads = int(config.get("linear_num_value_heads", 32))
        if tp <= 0 or key_heads % tp or value_heads % tp:
            raise ValueError("GDN heads must be divisible by positive tp_size")
        key_dim = int(config.get("linear_key_head_dim", 128))
        value_dim = int(config.get("linear_value_head_dim", 128))
        conv_dim = 2 * (key_heads // tp) * key_dim + (value_heads // tp) * value_dim
        return cls(
            layer_ids,
            conv_dim,
            value_heads // tp,
            key_dim,
            value_dim,
            conv_kernel_size=int(config.get("linear_conv_kernel_dim", 4)),
            query_width=int(config.get("query_width", int(config.get("num_speculative_tokens", 0) or 0) + 1)),
        )

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        caches = normalize_layer_caches(caches)
        bound: dict[int, GdnStateCache] = {}
        for layer in self._layer_ids:
            if layer >= len(caches):
                raise ValueError(f"GDN cache is missing for layer {layer}")
            conv, ssm = caches[layer].conv, caches[layer].ssm
            if conv is None or ssm is None:
                raise ValueError(f"GDN state cache is missing for layer {layer}")
            if conv.ndim != 3 or conv.shape[0] <= 0 or conv.shape[-1] != self._conv_dim:
                raise ValueError("MUSA Conv cache requires [slots, history, channels]")
            if ssm.ndim != 4 or ssm.shape[0] <= 0 or ssm.shape[1:] != self._ssm_shape:
                raise ValueError("MUSA SSM cache requires [slots, value_heads, value_dim, key_dim]")
            stride, remainder = divmod(ssm.shape[0], conv.shape[0])
            expected_history = self._conv_kernel_size - 1 + stride - 1
            if remainder or stride <= 0 or conv.shape[1] != expected_history:
                raise ValueError("GDN state checkpoint stride disagrees with Conv history")
            if conv.dtype != torch.bfloat16 or ssm.dtype != torch.float32 or conv.device != ssm.device:
                raise ValueError("GDN requires BF16 Conv and FP32 SSM caches on the same device")
            if not conv.is_contiguous() or not ssm.is_contiguous():
                raise ValueError("MUSA GDN state pools must use contiguous storage")
            bound[layer] = GdnStateCache(conv, ssm, stride)
        self._caches = bound
        self._checkpoint_stride = next(iter(bound.values())).checkpoint_stride if bound else 1

    def build(self, input_batch: InputBatch, metadata: object | None) -> GdnMetadata:
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("GDN requires MUSA attention metadata")
        if not self._caches:
            raise RuntimeError("GDN state caches must be bound before execution")
        if any(cache.conv_state.device != input_batch.input_ids.device for cache in self._caches.values()):
            raise ValueError("GDN state cache device disagrees with the input")
        if metadata.is_spec_verify and not input_batch.is_dummy:
            return self._build_spec_verify(input_batch, metadata)
        prefill = (
            input_batch.is_dummy or metadata.is_prefill or metadata.is_chunked_prefill or any(input_batch.is_prefilling)
        )
        dummy_query = input_batch.is_dummy and input_batch.num_reqs == 0
        rows = (1 if dummy_query else input_batch.num_reqs) if prefill else input_batch.num_tokens
        common = metadata.linear_state_indices
        read = metadata.linear_state_read_indices if metadata.linear_state_read_indices is not None else common
        write = metadata.linear_state_write_indices if metadata.linear_state_write_indices is not None else common
        device = input_batch.input_ids.device
        if input_batch.is_dummy:
            read = write = torch.zeros(rows, dtype=torch.int32, device=device)
        if read is None or write is None or read.shape != (rows,) or write.shape != (rows,):
            scope = "request-scoped prefill" if prefill else "token-scoped decode"
            raise ValueError(
                f"GDN {scope} state indices require shape {(rows,)}, "
                f"got read={None if read is None else tuple(read.shape)}, "
                f"write={None if write is None else tuple(write.shape)}"
            )
        read, write = (value.to(device=device, dtype=torch.int32).contiguous() for value in (read, write))
        initial = metadata.has_initial_state if prefill and metadata.has_initial_state is not None else read > 0
        if not isinstance(initial, torch.Tensor):
            raise TypeError("GDN initial-state validity must be a tensor or None")
        if initial.shape != (rows,):
            raise ValueError("GDN initial-state validity must match state indices")
        cu = metadata.q_cu_seq_lens if prefill and not dummy_query else None
        if cu is None:
            if prefill:
                boundaries = (0, input_batch.num_tokens) if dummy_query else input_batch.query_start_loc
            else:
                boundaries = tuple(range(rows + 1))
            cu = torch.tensor(boundaries, dtype=torch.int32, device=device)
        if cu.shape != (rows + 1,):
            raise ValueError(f"GDN cumulative query boundaries require shape {(rows + 1,)}, got {tuple(cu.shape)}")
        init_bool = initial.to(device=device, dtype=torch.bool)
        valid_mask = init_bool & (read > 0)
        conv_slots = torch.where(write > 0, write, -1)
        stride = self._checkpoint_stride
        ssm_read = read if stride == 1 else read * stride
        ssm_write = write if stride == 1 else write * stride
        ssm_slots = conv_slots if stride == 1 else torch.where(write > 0, ssm_write, -1)
        return GdnMetadata(
            self._caches,
            read,
            write,
            init_bool,
            cu.contiguous(),
            prefill,
            valid_mask,
            conv_slots,
            ssm_read,
            ssm_write,
            ssm_slots,
        )

    def _build_spec_verify(self, batch: InputBatch, metadata: AttentionMetadataView) -> GdnSpecVerifyMetadata:
        width = self._query_width
        if width < 2 or any(cache.checkpoint_stride != width for cache in self._caches.values()):
            raise ValueError("GDN verify query width must match the bound checkpoint stride")
        dummy = batch.is_dummy and batch.num_reqs == 0
        rows = 1 if dummy else batch.num_reqs
        if rows <= 0 or (not dummy and batch.num_scheduled_tokens != (width,) * rows):
            raise ValueError("GDN verify requires one equal-width token block per request")
        device = batch.input_ids.device
        common = metadata.linear_state_indices
        read = metadata.linear_state_read_indices if metadata.linear_state_read_indices is not None else common
        write = metadata.linear_state_write_indices if metadata.linear_state_write_indices is not None else common
        accepted = metadata.num_accepted_tokens
        if dummy:
            read = write = torch.zeros(1, dtype=torch.int32, device=device)
            accepted = torch.ones(1, dtype=torch.int32, device=device)
        if read is None or write is None or accepted is None:
            raise ValueError("GDN verify requires state indices and accepted-token counts")
        if read.shape != (rows,) or write.shape != (rows,) or accepted.shape != (rows,):
            raise ValueError("GDN verify state indices and acceptance must be request-scoped")
        read, write, accepted = (
            value.to(device=device, dtype=torch.int32).contiguous() for value in (read, write, accepted)
        )
        valid_mask = read > 0
        conv_slots = torch.where(write > 0, write, -1)
        ssm_read = read * width
        ssm_write = write * width
        ssm_slots = torch.where(write > 0, ssm_write, -1)
        accepted_ssm = torch.where(
            write > 0,
            torch.where(read > 0, read * width + accepted - 1, 0),
            -1,
        ).to(torch.int32).contiguous()
        return GdnSpecVerifyMetadata(
            self._caches,
            read,
            write,
            valid_mask,
            torch.arange(rows + 1, device=device, dtype=torch.int32) * width,
            False,
            valid_mask,
            conv_slots,
            ssm_read,
            ssm_write,
            ssm_slots,
            accepted,
            width,
            accepted_ssm,
        )

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> GdnMetadata:
        current = self.build(input_batch, metadata)
        if current.is_prefill and not input_batch.is_dummy:
            raise NotImplementedError("MUSA graph GDN supports decode only")
        rows, device = input_batch.num_tokens_after_padding, input_batch.input_ids.device
        if metadata.is_spec_verify:
            if not isinstance(current, GdnSpecVerifyMetadata):
                current = self._build_spec_verify(input_batch, metadata)
            if rows % current.query_width:
                raise ValueError("GDN verify graph capacities must contain complete queries")
            requests = rows // current.query_width
            indices = torch.zeros(requests, dtype=torch.int32, device=device)
            return GdnSpecVerifyMetadata(
                self._caches,
                indices,
                indices.clone(),
                indices.bool(),
                torch.arange(requests + 1, dtype=torch.int32, device=device) * current.query_width,
                False,
                indices.bool(),
                torch.full((requests,), -1, dtype=torch.int32, device=device),
                indices.clone(),
                indices.clone(),
                torch.full((requests,), -1, dtype=torch.int32, device=device),
                torch.ones_like(indices),
                current.query_width,
                torch.full((requests,), -1, dtype=torch.int32, device=device),
            )
        return GdnMetadata(
            self._caches,
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.bool, device=device),
            torch.arange(rows + 1, dtype=torch.int32, device=device),
            False,
            torch.zeros(rows, dtype=torch.bool, device=device),
            torch.full((rows,), -1, dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.full((rows,), -1, dtype=torch.int32, device=device),
        )

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        if not isinstance(persistent_metadata, GdnMetadata):
            raise TypeError("GDN received invalid persistent metadata")
        current = (
            self._build_spec_verify(input_batch, metadata)
            if isinstance(persistent_metadata, GdnSpecVerifyMetadata) and getattr(metadata, "is_spec_verify", False)
            else self.build(input_batch, metadata)
        )
        if current.is_prefill and not input_batch.is_dummy:
            raise ValueError("Prefill cannot update decode graph metadata")
        capacity = persistent_metadata.read_state_indices.numel()
        width = persistent_metadata.query_width if isinstance(persistent_metadata, GdnSpecVerifyMetadata) else 1
        if isinstance(current, GdnSpecVerifyMetadata) != isinstance(persistent_metadata, GdnSpecVerifyMetadata):
            raise ValueError("GDN graph phase changed")
        if input_batch.num_tokens_after_padding != capacity * width:
            raise ValueError("GDN graph capacity changed")
        n = current.read_state_indices.numel()
        for destination, source in (
            (persistent_metadata.read_state_indices, current.read_state_indices),
            (persistent_metadata.write_state_indices, current.write_state_indices),
            (persistent_metadata.has_initial_state, current.has_initial_state),
            (persistent_metadata.valid_state_mask, current.valid_state_mask),
            (persistent_metadata.ssm_read_indices, current.ssm_read_indices),
            (persistent_metadata.ssm_write_indices, current.ssm_write_indices),
        ):
            if n < capacity:
                destination[n:].zero_()
            destination[:n].copy_(source)
        for destination, source in (
            (persistent_metadata.conv_slots, current.conv_slots),
            (persistent_metadata.ssm_slots, current.ssm_slots),
        ):
            if n < capacity:
                destination[n:].fill_(-1)
            destination[:n].copy_(source)
        if isinstance(persistent_metadata, GdnSpecVerifyMetadata):
            assert isinstance(current, GdnSpecVerifyMetadata)
            if n < capacity:
                persistent_metadata.num_accepted_tokens[n:].fill_(1)
                persistent_metadata.accepted_ssm_indices[n:].fill_(-1)
            persistent_metadata.num_accepted_tokens[:n].copy_(current.num_accepted_tokens)
            persistent_metadata.accepted_ssm_indices[:n].copy_(current.accepted_ssm_indices)
