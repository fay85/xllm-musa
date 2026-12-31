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
from dataclasses import dataclass, field, replace
from functools import cached_property

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView, VerifyStateView
from xllm.python_v2.platforms.musa.ops.cache import normalize_layer_caches
from xllm.python_v2.utils.utils import derive_layer_types, merge_text_config


@dataclass(frozen=True, slots=True)
class FusedGdnUpdate:
    src_read_state_indices: torch.Tensor
    src_write_state_indices: torch.Tensor
    src_num_accepted_tokens: torch.Tensor
    query_width: int
    dst_read_state_indices: torch.Tensor | None
    dst_write_state_indices: torch.Tensor
    dst_has_initial_state: torch.Tensor
    dst_checkpoint_read_indices: torch.Tensor
    dst_conv_state_indices: torch.Tensor
    dst_conv_num_accepted_tokens: torch.Tensor
    dst_conv_state_indices_i32: torch.Tensor | None
    dst_checkpoint_write_indices: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class GdnStateCache:
    conv_state: torch.Tensor
    ssm_state: torch.Tensor
    checkpoint_stride: int


@dataclass(frozen=True)
class GdnStateIndices:
    conv_slots: torch.Tensor
    ssm_read: torch.Tensor
    ssm_write: torch.Tensor
    ssm_slots: torch.Tensor
    valid: torch.Tensor

    @cached_property
    def single_step_conv(self) -> tuple[torch.Tensor, torch.Tensor]:
        slots = self.conv_slots.long()
        return slots, torch.ones_like(slots)


@dataclass(frozen=True, slots=True)
class GdnMetadata:
    state_caches: Mapping[int, GdnStateCache]
    read_state_indices: torch.Tensor
    write_state_indices: torch.Tensor
    has_initial_state: torch.Tensor
    cu_seqlens: torch.Tensor
    is_prefill: bool
    read_state_ids_host_values: tuple[int, ...] | None = field(default=None, kw_only=True)
    write_state_ids_host_values: tuple[int, ...] | None = field(default=None, kw_only=True)
    cu_seqlens_host: tuple[int, ...] | None = field(default=None, kw_only=True)
    validity_host_values: tuple[bool, ...] | None = field(default=None, kw_only=True)
    _state_indices: dict[int, GdnStateIndices] = field(default_factory=dict, init=False, compare=False, repr=False)
    pcp_recv_valid: torch.Tensor | None = field(default=None, kw_only=True)

    @property
    def verify_state(self) -> VerifyStateView | None:
        return self if isinstance(self, GdnSpecVerifyMetadata) else None

    def reset_step(self) -> None:
        """Recompute inside graph capture rather than retaining warmup results."""
        self._state_indices.clear()

    def state_indices(self, stride: int) -> GdnStateIndices:
        indices = self._state_indices.get(stride)
        if indices is None:
            read, write = self.read_state_indices, self.write_state_indices
            shared = same_state_indices(read, write)
            active = write > 0
            slots = torch.where(active, write, -1)
            ssm_read, ssm_write = read, write
            if stride != 1:
                ssm_read = read * stride
                ssm_write = ssm_read if shared else write * stride
            indices = GdnStateIndices(
                conv_slots=slots,
                ssm_read=ssm_read,
                ssm_write=ssm_write,
                ssm_slots=slots if stride == 1 else torch.where(active, ssm_write, -1),
                valid=self.has_initial_state & (active if shared else read > 0),
            )
            self._state_indices[stride] = indices
        return indices

    def get_pcp_recv_valid(self) -> torch.Tensor:
        if self.pcp_recv_valid is None:
            object.__setattr__(self, "pcp_recv_valid", self.write_state_indices > 0)
        return self.pcp_recv_valid


@dataclass(frozen=True, slots=True)
class GdnSpecVerifyMetadata(GdnMetadata):
    query_width: int
    checkpoint_read_indices: torch.Tensor  # int32 physical rows for MATE recurrence.
    checkpoint_write_indices: torch.Tensor  # int32 [requests, width] checkpoint slots.
    conv_state_indices: torch.Tensor  # int64 slot IDs for native Conv.
    conv_num_accepted_tokens: torch.Tensor  # int64 counts for native Conv.
    conv_state_indices_i32: torch.Tensor | None = None
    allow_inplace_verify: bool = False


def _state_indices(metadata: AttentionMetadataView) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    read, write = metadata.linear_state_read_indices, metadata.linear_state_write_indices
    return (
        read if read is not None else metadata.linear_state_indices,
        write if write is not None else metadata.linear_state_indices,
    )


def same_state_indices(read: torch.Tensor, write: torch.Tensor) -> bool:
    return read is write or (
        read.device == write.device
        and read.dtype == write.dtype
        and read.shape == write.shape
        and read.stride() == write.stride()
        and read.data_ptr() == write.data_ptr()
    )


def _host_slots_conflict_free(read_ids: Sequence[int], write_ids: Sequence[int]) -> bool:
    if len(read_ids) != len(write_ids):
        return False
    write_owner: dict[int, int] = {}
    for idx, slot in enumerate(write_ids):
        if slot > 0:
            if slot in write_owner:
                return False
            write_owner[slot] = idx
    for idx, (r_slot, w_slot) in enumerate(zip(read_ids, write_ids, strict=True)):
        if w_slot > 0 and r_slot > 0:
            owner = write_owner.get(r_slot)
            if owner is not None and owner != idx:
                return False
    return True


def verify_slots_are_conflict_free(metadata: AttentionMetadataView) -> bool:
    read, write = _state_indices(metadata)
    if read is None or write is None:
        return read is None and write is None
    read_host = metadata.linear_state_read_ids_host_values
    write_host = metadata.linear_state_write_ids_host_values
    if same_state_indices(read, write):
        if write.numel() <= 1:
            return True
        owners = write_host or read_host
        if owners is None or len(owners) != write.numel():
            owners = write.tolist()
        return _host_slots_conflict_free(owners, owners)
    if read_host is not None and write_host is not None:
        return _host_slots_conflict_free(read_host, write_host)
    return False


def _spec_verify_metadata(
    caches: Mapping[int, GdnStateCache],
    read: torch.Tensor,
    write: torch.Tensor,
    accepted: torch.Tensor,
    width: int,
    *,
    allow_inplace_verify: bool = False,
) -> GdnSpecVerifyMetadata:
    # Verify validity follows its checkpoint source; prefill uses the upstream warm/cold mask.
    has_initial = read > 0
    active = write > 0
    accepted = accepted.clamp(1, width)
    checkpoint_read = torch.where(active, torch.where(has_initial, read * width + accepted - 1, 0), -1)
    offsets = torch.arange(width, device=read.device, dtype=torch.int32).unsqueeze(0)
    checkpoint_write = torch.where(active.unsqueeze(1), write.unsqueeze(1) * width + offsets, -1)
    return GdnSpecVerifyMetadata(
        state_caches=caches,
        read_state_indices=read,
        write_state_indices=write,
        has_initial_state=has_initial,
        cu_seqlens=torch.arange(read.numel() + 1, device=read.device, dtype=torch.int32) * width,
        is_prefill=False,
        query_width=width,
        checkpoint_read_indices=checkpoint_read,
        checkpoint_write_indices=checkpoint_write,
        conv_state_indices=torch.where(active, write, -1).to(torch.int64),
        conv_num_accepted_tokens=accepted.to(torch.int64),
        conv_state_indices_i32=torch.where(active, write, -1).to(torch.int32),
        allow_inplace_verify=allow_inplace_verify,
    )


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
        self._cache_device: torch.device | None = None
        self._verify_offsets_cache: dict[tuple[torch.device, int], torch.Tensor] = {}
        self._int32_scalar_cache: dict[tuple[torch.device, int], torch.Tensor] = {}

    def _verify_offsets(self, device: torch.device, width: int) -> torch.Tensor:
        key = (device, width)
        offsets = self._verify_offsets_cache.get(key)
        if offsets is None:
            offsets = torch.arange(width, device=device, dtype=torch.int32).unsqueeze(0)
            self._verify_offsets_cache[key] = offsets
        return offsets

    def _int32_scalar(self, device: torch.device, value: int) -> torch.Tensor:
        key = (device, value)
        tensor = self._int32_scalar_cache.get(key)
        if tensor is None:
            tensor = torch.tensor(value, device=device, dtype=torch.int32)
            self._int32_scalar_cache[key] = tensor
        return tensor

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
        device: torch.device | None = None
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
            if device is not None and conv.device != device:
                raise ValueError("GDN state caches must reside on the same device across layers")
            device = conv.device
            if not conv.is_contiguous() or not ssm.is_contiguous():
                raise ValueError("MUSA GDN state pools must use contiguous storage")
            bound[layer] = GdnStateCache(conv, ssm, stride)
        self._caches = bound
        self._cache_device = device

    def build(self, input_batch: InputBatch, metadata: object | None) -> GdnMetadata:
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("GDN requires MUSA attention metadata")
        if not self._caches:
            raise RuntimeError("GDN state caches must be bound before execution")
        if self._cache_device != input_batch.input_ids.device:
            raise ValueError("GDN state cache device disagrees with the input")
        if metadata.is_spec_verify and not input_batch.is_dummy:
            return self._build_spec_verify(input_batch, metadata)
        prefill = (
            input_batch.is_dummy or metadata.is_prefill or metadata.is_chunked_prefill or any(input_batch.is_prefilling)
        )
        dummy_query = input_batch.is_dummy and input_batch.num_reqs == 0
        rows = (1 if dummy_query else input_batch.num_reqs) if prefill else input_batch.num_tokens
        read, write = _state_indices(metadata)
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
        read_ids_host = None if dummy_query else metadata.linear_state_read_ids_host_values
        write_ids_host = None if dummy_query else metadata.linear_state_write_ids_host_values
        cu_seqlens_host = (
            ((0, input_batch.num_tokens) if dummy_query else tuple(int(x) for x in input_batch.query_start_loc))
            if prefill
            else None
        )
        validity_host = None if dummy_query else metadata.linear_state_validity_host_values
        return GdnMetadata(
            self._caches,
            read,
            write,
            initial.to(device=device, dtype=torch.bool),
            cu.contiguous(),
            prefill,
            read_state_ids_host_values=read_ids_host,
            write_state_ids_host_values=write_ids_host,
            cu_seqlens_host=cu_seqlens_host,
            validity_host_values=validity_host,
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
        read, write = _state_indices(metadata)
        accepted = metadata.num_accepted_tokens
        if dummy:
            read = write = torch.zeros(1, dtype=torch.int32, device=device)
            accepted = torch.ones(1, dtype=torch.int32, device=device)
        if read is None or write is None or accepted is None:
            raise ValueError("GDN verify requires state indices and accepted-token counts")
        if read.shape != (rows,) or write.shape != (rows,) or accepted.shape != (rows,):
            raise ValueError("GDN verify state indices and acceptance must be request-scoped")
        shared = same_state_indices(read, write)
        read = read.to(device=device, dtype=torch.int32).contiguous()
        write = read if shared else write.to(device=device, dtype=torch.int32).contiguous()
        accepted = accepted.to(device=device, dtype=torch.int32).contiguous()
        return _spec_verify_metadata(
            self._caches,
            read,
            write,
            accepted,
            width,
            allow_inplace_verify=True if dummy else verify_slots_are_conflict_free(metadata),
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
            return _spec_verify_metadata(
                self._caches,
                indices,
                indices.clone(),
                torch.ones_like(indices),
                current.query_width,
            )
        return GdnMetadata(
            self._caches,
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.int32, device=device),
            torch.zeros(rows, dtype=torch.bool, device=device),
            torch.arange(rows + 1, dtype=torch.int32, device=device),
            False,
        )

    def prepare_fused_update(
        self,
        persistent_metadata: object,
        input_batch: InputBatch,
        metadata: object | None,
        device: torch.device,
    ) -> FusedGdnUpdate | None:
        if (
            not isinstance(persistent_metadata, GdnSpecVerifyMetadata)
            or not isinstance(metadata, AttentionMetadataView)
            or not metadata.is_spec_verify
            or not self._caches
        ):
            return None
        gdn_read, gdn_write = _state_indices(metadata)
        gdn_acc = metadata.num_accepted_tokens
        if gdn_read is None or gdn_write is None or gdn_acc is None:
            return None
        requests = input_batch.num_reqs
        capacity = persistent_metadata.read_state_indices.numel()
        if requests <= 0 or requests > capacity:
            return None
        if (
            gdn_read.device != device
            or gdn_write.device != device
            or gdn_acc.device != device
            or gdn_read.dtype != torch.int32
            or gdn_write.dtype != torch.int32
            or gdn_acc.dtype != torch.int32
            or not gdn_read.is_contiguous()
            or not gdn_write.is_contiguous()
            or not gdn_acc.is_contiguous()
            or gdn_read.shape != (requests,)
            or gdn_write.shape != (requests,)
            or gdn_acc.shape != (requests,)
        ):
            return None
        shared_rw = same_state_indices(persistent_metadata.read_state_indices, persistent_metadata.write_state_indices)
        if shared_rw and not same_state_indices(gdn_read, gdn_write):
            return None
        if (shared_rw or persistent_metadata.allow_inplace_verify) and not verify_slots_are_conflict_free(metadata):
            return None
        return FusedGdnUpdate(
            src_read_state_indices=gdn_read,
            src_write_state_indices=gdn_write,
            src_num_accepted_tokens=gdn_acc,
            query_width=persistent_metadata.query_width,
            dst_read_state_indices=None if shared_rw else persistent_metadata.read_state_indices,
            dst_write_state_indices=persistent_metadata.write_state_indices,
            dst_has_initial_state=persistent_metadata.has_initial_state,
            dst_checkpoint_read_indices=persistent_metadata.checkpoint_read_indices,
            dst_conv_state_indices=persistent_metadata.conv_state_indices,
            dst_conv_num_accepted_tokens=persistent_metadata.conv_num_accepted_tokens,
            dst_conv_state_indices_i32=persistent_metadata.conv_state_indices_i32,
            dst_checkpoint_write_indices=persistent_metadata.checkpoint_write_indices,
        )

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        if not isinstance(persistent_metadata, GdnMetadata):
            raise TypeError("GDN received invalid persistent metadata")
        if not isinstance(metadata, AttentionMetadataView):
            raise TypeError("GDN requires MUSA attention metadata")
        if not self._caches:
            raise RuntimeError("GDN state caches must be bound before execution")
        if isinstance(persistent_metadata, GdnSpecVerifyMetadata):
            if not metadata.is_spec_verify and not input_batch.is_dummy:
                raise ValueError("GDN graph phase changed")
            width = persistent_metadata.query_width
            capacity = persistent_metadata.read_state_indices.numel()
            if input_batch.num_tokens_after_padding != capacity * width:
                raise ValueError("GDN graph capacity changed")
            dummy = input_batch.is_dummy and input_batch.num_reqs == 0
            requests = 1 if dummy else input_batch.num_reqs
            if (
                requests <= 0
                or requests > capacity
                or (not dummy and input_batch.num_scheduled_tokens != (width,) * requests)
            ):
                raise ValueError("GDN verify requires one equal-width token block per request")
            device = input_batch.input_ids.device
            shared_rw = same_state_indices(
                persistent_metadata.read_state_indices, persistent_metadata.write_state_indices
            )
            if dummy:
                persistent_metadata.write_state_indices.zero_()
                if not shared_rw:
                    persistent_metadata.read_state_indices.zero_()
                persistent_metadata.has_initial_state.zero_()
                persistent_metadata.checkpoint_read_indices.fill_(-1)
                persistent_metadata.checkpoint_write_indices.fill_(-1)
                persistent_metadata.conv_state_indices.fill_(-1)
                if persistent_metadata.conv_state_indices_i32 is not None:
                    persistent_metadata.conv_state_indices_i32.fill_(-1)
                persistent_metadata.conv_num_accepted_tokens.fill_(1)
                return
            read, write = _state_indices(metadata)
            accepted = metadata.num_accepted_tokens
            if read is None or write is None or accepted is None:
                raise ValueError("GDN verify requires state indices and accepted-token counts")
            if read.shape != (requests,) or write.shape != (requests,) or accepted.shape != (requests,):
                raise ValueError("GDN verify state indices and acceptance must be request-scoped")
            if shared_rw and not same_state_indices(read, write):
                raise ValueError("In-place GDN verify graphs require shared read and write slots")
            if (shared_rw or persistent_metadata.allow_inplace_verify) and not verify_slots_are_conflict_free(metadata):
                raise ValueError("In-place GDN verify graphs require conflict-free read and write slots")
            update_verify = getattr(torch.ops.xllm_ops, "gdn_update_verify_metadata", None)
            if (
                device.type == "musa"
                and update_verify is not None
                and read.device == write.device == accepted.device == device
            ):
                update_verify(
                    read,
                    write,
                    accepted,
                    width,
                    persistent_metadata.read_state_indices,
                    persistent_metadata.write_state_indices,
                    persistent_metadata.has_initial_state,
                    persistent_metadata.checkpoint_read_indices,
                    persistent_metadata.conv_state_indices,
                    persistent_metadata.conv_num_accepted_tokens,
                    persistent_metadata.conv_state_indices_i32,
                    persistent_metadata.checkpoint_write_indices,
                )
                return
            r_dst = persistent_metadata.read_state_indices[:requests]
            w_dst = persistent_metadata.write_state_indices[:requests]
            init_dst = persistent_metadata.has_initial_state[:requests]
            w_dst.copy_(write)
            if not shared_rw:
                r_dst.copy_(read)
            torch.gt(r_dst, 0, out=init_dst)
            active = w_dst > 0
            accepted_i32 = (accepted if accepted.dtype == torch.int32 else accepted.to(dtype=torch.int32)).clamp(
                1, width
            )
            zero = self._int32_scalar(device, 0)
            minus_one = self._int32_scalar(device, -1)
            ckpt_read_src = torch.where(init_dst, r_dst * width + accepted_i32 - 1, zero)
            torch.where(active, ckpt_read_src, minus_one, out=persistent_metadata.checkpoint_read_indices[:requests])
            offsets = self._verify_offsets(device, width)
            torch.where(
                active.unsqueeze(1),
                w_dst.unsqueeze(1) * width + offsets,
                minus_one,
                out=persistent_metadata.checkpoint_write_indices[:requests],
            )
            conv_i32_dst = (
                persistent_metadata.conv_state_indices_i32[:requests]
                if persistent_metadata.conv_state_indices_i32 is not None
                else None
            )
            if conv_i32_dst is not None:
                torch.where(active, w_dst, minus_one, out=conv_i32_dst)
                persistent_metadata.conv_state_indices[:requests].copy_(conv_i32_dst)
            else:
                persistent_metadata.conv_state_indices[:requests].copy_(torch.where(active, w_dst, minus_one))
            persistent_metadata.conv_num_accepted_tokens[:requests].copy_(accepted_i32)
            if requests < capacity:
                persistent_metadata.write_state_indices[requests:].zero_()
                if not shared_rw:
                    persistent_metadata.read_state_indices[requests:].zero_()
                persistent_metadata.has_initial_state[requests:].zero_()
                persistent_metadata.checkpoint_read_indices[requests:].fill_(-1)
                persistent_metadata.checkpoint_write_indices[requests:].fill_(-1)
                persistent_metadata.conv_state_indices[requests:].fill_(-1)
                if persistent_metadata.conv_state_indices_i32 is not None:
                    persistent_metadata.conv_state_indices_i32[requests:].fill_(-1)
                persistent_metadata.conv_num_accepted_tokens[requests:].fill_(1)
            return

        current = self.build(input_batch, metadata)
        if current.is_prefill and not input_batch.is_dummy:
            raise ValueError("Prefill cannot update decode graph metadata")
        capacity = persistent_metadata.read_state_indices.numel()
        if isinstance(current, GdnSpecVerifyMetadata):
            raise ValueError("GDN graph phase changed")
        if input_batch.num_tokens_after_padding != capacity:
            raise ValueError("GDN graph capacity changed")
        source_n = current.read_state_indices.numel()
        for destination, source in (
            (persistent_metadata.read_state_indices, current.read_state_indices),
            (persistent_metadata.write_state_indices, current.write_state_indices),
            (persistent_metadata.has_initial_state, current.has_initial_state),
        ):
            if source_n < capacity:
                destination[source_n:].zero_()
            destination[:source_n].copy_(source)


class InplaceVerifyGdnMetadataBuilder(GdnMetadataBuilder):
    """Verify graphs allow in-place checkpoints when read/write slots are conflict-free."""

    @staticmethod
    def can_capture(metadata: AttentionMetadataView) -> bool:
        if not metadata.is_spec_verify:
            return True
        return verify_slots_are_conflict_free(metadata)

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> GdnMetadata:
        persistent = super().allocate_persistent(input_batch, metadata)
        if isinstance(persistent, GdnSpecVerifyMetadata):
            return replace(persistent, allow_inplace_verify=True)
        return persistent


class Qwen4GdnMetadataBuilder(GdnMetadataBuilder):
    """Verify graphs use one request-owned slot for both reads and writes."""

    @staticmethod
    def can_capture(metadata: AttentionMetadataView) -> bool:
        if not metadata.is_spec_verify:
            return True
        read, write = _state_indices(metadata)
        if read is None or write is None:
            return read is None and write is None
        return same_state_indices(read, write) and verify_slots_are_conflict_free(metadata)

    def _build_spec_verify(self, batch: InputBatch, metadata: AttentionMetadataView) -> GdnSpecVerifyMetadata:
        current = super()._build_spec_verify(batch, metadata)
        if current.allow_inplace_verify:
            return current
        # Eager verify can stage a swap, but GDN and PLE still need a unique writer per slot.
        write = current.write_state_indices
        if same_state_indices(current.read_state_indices, write):
            raise ValueError("Qwen4 GDN verify requires conflict-free checkpoint slots")
        owners = metadata.linear_state_write_ids_host_values
        if owners is None or len(owners) != write.numel():
            owners = write.tolist()
        if not _host_slots_conflict_free(owners, owners):
            raise ValueError("Qwen4 GDN verify requires conflict-free write slots")
        return current

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> GdnMetadata:
        persistent = super().allocate_persistent(input_batch, metadata)
        if isinstance(persistent, GdnSpecVerifyMetadata):
            return replace(persistent, read_state_indices=persistent.write_state_indices)
        return persistent
