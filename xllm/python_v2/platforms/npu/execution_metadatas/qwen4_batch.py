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

"""Request boundaries and state slots for Qwen4 eager execution."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.npu.execution_metadatas.gdn_metadata import (
    build_mega_prefill_indices,
    compute_mega_prefill_num_matrices,
)
from xllm.python_v2.platforms.npu.ops.attention.qsa import (
    GbsaRequestLayout,
    QsaLightningIndexer,
    has_qsa_lightning_indexer,
)
from xllm.python_v2.platforms.npu.ops.cache import LayerCache

if TYPE_CHECKING:
    from xllm.python_v2.platforms.npu.ops.attention.qsa import DecodeGbsaMetadata, ShortGbsa, UnionPrefillMetadata


def _state_indices(metadata: object) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    write_indices = getattr(metadata, "linear_state_write_indices", None)
    if write_indices is None:
        write_indices = getattr(metadata, "linear_state_indices", None)
    read_indices = getattr(metadata, "linear_state_read_indices", None)
    if read_indices is None:
        return write_indices, write_indices
    if write_indices is None:
        raise RuntimeError("linear-state read indices require write indices")
    if read_indices.shape != write_indices.shape:
        raise RuntimeError(
            "linear-state read/write indices must have the same shape: "
            f"read={tuple(read_indices.shape)}, write={tuple(write_indices.shape)}"
        )
    return read_indices, write_indices


def load_text_config(config: Mapping[str, object]) -> dict:
    text = config.get("text_config")
    if text is None:
        with (Path(config["model_path"]) / "config.json").open(encoding="utf-8") as source:
            checkpoint = json.load(source)
        text = checkpoint.get("text_config", checkpoint)
    if not isinstance(text, dict):
        raise ValueError("Qwen4 text configuration must be a JSON object")
    return text


def _host_vector(values: list[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device="cpu", pin_memory=device.type == "npu")


def _kv_lengths(batch: InputBatch, metadata: object, *, draft: bool) -> list[int]:
    # Tail-extend draft rows carry zero computed tokens in ExecutionBatchMetadata.
    # Their paged attention lengths still describe the actual prefix.
    if draft and not metadata.is_prefill and not metadata.is_chunked_prefill:
        lengths = list(metadata.kv_seq_lens_host_values or ())
        if len(lengths) != batch.num_reqs:
            raise ValueError("Qwen4 draft decode requires one paged KV length per row")
        return lengths
    if batch.num_computed_tokens:
        return [n + p for n, p in zip(batch.num_scheduled_tokens, batch.num_computed_tokens, strict=True)]
    lengths = list(metadata.kv_seq_lens_host_values or ())
    if len(lengths) == batch.num_tokens and len(lengths) != batch.num_reqs:
        return [lengths[end - 1] for end in batch.query_start_loc[1:]]
    return lengths


@dataclass(frozen=True)
class Qwen4GdnPrefill:
    conv_read: torch.Tensor
    conv_write: torch.Tensor
    ssm_read: torch.Tensor
    ssm_write: torch.Tensor
    num_matrices: int
    unit_gate: torch.Tensor


@dataclass(frozen=True)
class Qwen4GdnVerify:
    read: torch.Tensor
    write: torch.Tensor
    accepted: torch.Tensor
    unit_gate: torch.Tensor


@dataclass(frozen=True)
class Qwen4Batch:
    counts: list[int]
    lengths: list[tuple[int, int]] | None
    read: torch.Tensor
    write: torch.Tensor
    initial: torch.Tensor
    cu_seqlens: torch.Tensor
    accepted_offset: torch.Tensor | None = None
    verify_width: int = 0
    visible: torch.Tensor | None = None
    gdn_prefill: Qwen4GdnPrefill | None = None
    gdn_verify: Qwen4GdnVerify | None = None
    visible_offsets: torch.Tensor | None = None
    # Owned by one graph entry. Warmup registers only geometries used by GBSA.
    decode_gbsa: dict[tuple, DecodeGbsaMetadata] | None = None
    gbsa_request_layout: GbsaRequestLayout | None = None
    qsa_plan: ShortGbsa | UnionPrefillMetadata | None = None
    short_decode_limit: int = 0

    def refresh_qsa_schedules(self) -> None:
        # Run once inside the forward so ACL replay consumes this step's
        # device lengths without a separate metadata stream or host launch.
        layout = self.gbsa_request_layout
        if layout is not None and layout.indexer is not None:
            layout.indexer.refresh(layout.kv_lengths, layout.block_table)
        if self.decode_gbsa and self.visible is not None:
            for schedule in self.decode_gbsa.values():
                schedule.refresh(self.visible)

    @classmethod
    def attention_only(
        cls,
        device: torch.device,
        counts: list[int],
        lengths: list[tuple[int, int]] | None,
        visible: torch.Tensor | None = None,
        short_decode_limit: int = 0,
    ) -> Qwen4Batch:
        slots = torch.empty(0, dtype=torch.long, device=device)
        initial = torch.empty(0, dtype=torch.bool, device=device)
        cu_seqlens = torch.empty(0, dtype=torch.int32, device=device)
        return cls(
            counts, lengths, slots, slots, initial, cu_seqlens, visible=visible, short_decode_limit=short_decode_limit
        )

    def state_step(self, stride: int, step: int) -> Qwen4Batch:
        read = self.read * stride
        if self.accepted_offset is not None:
            read = read + self.accepted_offset
        if step > 0:
            read = self.write * stride + step - 1
        write = self.write * stride + step
        counts = [1] * len(self.counts) if self.verify_width else self.counts
        initial = self.initial if step == 0 else self.write > 0
        return Qwen4Batch(counts, self.lengths, read, write, initial, self.cu_seqlens)


def _validate_ple_states(states: Mapping[str, torch.Tensor], slots: int, gdn_stride: int) -> None:
    # PD prefill may keep one GDN row but all PLE checkpoints.
    lengths = states.get("ple_length")
    if lengths is None or lengths.ndim != 2 or lengths.size(0) != slots or not lengths.is_contiguous():
        raise ValueError("Qwen4 ple_length requires contiguous [slot, checkpoint] storage")
    if lengths.size(1) < 1 or (gdn_stride > 1 and lengths.size(1) != gdn_stride):
        raise ValueError("Qwen4 ple_length must cover every verify checkpoint")
    for role, ndim in (("ple_tokens", 3), ("ple_conv", 4)):
        state = states.get(role)
        if state is None or state.ndim != ndim or state.shape[:2] != lengths.shape or not state.is_contiguous():
            raise ValueError(f"Qwen4 {role} requires contiguous [slot, checkpoint, ...] storage")


class Qwen4MetadataBuilder:
    metadata_type = Qwen4Batch

    def __init__(self, draft: bool = False, budget: int = 2048, max_model_len: int = 0) -> None:
        self.draft = draft
        self.budget = budget
        self._max_model_len = max_model_len
        self._query_width = 0
        self._ple_layers: set[int] = set()
        self._packed_indexer = False
        self._gdn_geometry: tuple[int, int, int] | None = None

    def bind_kv_caches(self, layer_caches: Sequence[LayerCache]) -> None:
        if self.draft:
            return
        for layer_id, cache in enumerate(layer_caches):
            if cache.conv is None:
                continue
            stride = cache.conv.size(1) - 2
            if cache.ssm is None or stride < 1 or cache.ssm.size(0) != cache.conv.size(0) * stride:
                raise ValueError("Qwen4 Conv and SSM checkpoint strides disagree")
            if layer_id in self._ple_layers or "ple_length" in cache.request_states:
                _validate_ple_states(cache.request_states, cache.conv.size(0), stride)
            geometry = (stride, cache.ssm.size(1), cache.ssm.size(-1))
            if self._gdn_geometry is not None and geometry != self._gdn_geometry:
                raise ValueError("Qwen4 GDN layers must share checkpoint and head geometry")
            self._gdn_geometry = geometry

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> Qwen4MetadataBuilder:
        text = load_text_config(config)
        builder = cls(
            draft=bool(config.get("is_draft_engine")),
            budget=int(text["indexer_budget"]),
            max_model_len=int(config.get("max_position_embeddings", text.get("max_position_embeddings", 0))),
        )
        # The v2 runner fixes the query width at stage construction.
        builder._query_width = int(config.get("query_width", 0))
        builder._ple_layers = {layer - 1 for layer in text.get("ple_layer_ids", [])}
        builder._packed_indexer = (
            builder.budget == 2048
            and text.get("indexer_n_heads") == 4
            and text.get("indexer_head_dim") == 128
            and text.get("indexer_compress_ratio") == 4
        )
        return builder

    def _request_layout(
        self,
        visible: torch.Tensor,
        width: int,
        metadata: object,
        *,
        graph: bool = False,
    ) -> GbsaRequestLayout:
        layout = GbsaRequestLayout.from_visible(visible, width)
        page = metadata.block_size
        if graph:
            # Capture a request-level table once. Accepted MTP tokens can move
            # the live suffix onto a new page before the host prefix advances.
            if self._max_model_len <= 0:
                raise ValueError("Qwen4 graph replay requires max_position_embeddings")
            columns = (self._max_model_len + page - 1) // page
            table = visible.new_zeros((layout.kv_lengths.numel(), columns), dtype=torch.int32)
        else:
            table = metadata.block_table.to(device=visible.device, dtype=torch.int32, non_blocking=True).contiguous()
        indexer = (
            QsaLightningIndexer.prepare(visible.numel(), layout.cu_q, layout.kv_lengths, table)
            if self._packed_indexer and page == 128 and visible.device.type == "npu" and has_qsa_lightning_indexer()
            else None
        )
        return replace(layout, block_table=table, indexer=indexer)

    def build(self, input_batch: InputBatch, metadata: object) -> Qwen4Batch:
        device = input_batch.input_ids.device
        if input_batch.is_dummy:
            return Qwen4Batch.attention_only(device, [], [])
        counts = list(input_batch.num_scheduled_tokens)
        prefill_step = metadata.is_prefill or metadata.is_chunked_prefill
        table = getattr(metadata, "block_table", None)
        # Overlap can leave the host prefix behind the accepted device suffix.
        # Bound Union8 by the allocated pages for both target and draft. Only
        # the live device lengths determine which groups and bits are visible.
        capacity = table.size(1) * getattr(metadata, "block_size", 0) if table is not None else 0
        short_limit = capacity if 0 < capacity <= self.budget and max(counts, default=0) <= 8 else 0
        if self.draft and not prefill_step and table is not None:
            # Prelaunch only promises a fixed row layout on Host. The accepted
            # position and KV length for each row are already correct on device.
            visible = metadata.kv_seq_lens
            if visible.shape != (input_batch.num_tokens,) or visible.device != device:
                raise ValueError("Qwen4 draft requires one device KV length per row")
            return Qwen4Batch.attention_only(device, counts, None, visible.int(), short_limit)

        kv = _kv_lengths(input_batch, metadata, draft=self.draft)
        if len(kv) != len(counts) or sum(counts) != input_batch.num_tokens:
            raise ValueError("Qwen4 requires the current query and KV lengths for each request")
        if self.draft:
            return Qwen4Batch.attention_only(device, counts, list(zip(counts, kv, strict=True)))

        verify = bool(getattr(metadata, "is_spec_verify", False))
        accepted = metadata.num_accepted_tokens if verify else None
        visible = None
        if verify:
            if accepted is None or accepted.numel() != len(counts) or len(set(counts)) != 1:
                raise ValueError("Qwen4 verification requires one accepted count per fixed-width request")
            # Causal verification carries one live KV length and page table per
            # request. Only the query rows need individual visibility limits.
            live = metadata.kv_seq_lens
            width = counts[0]
            if live.numel() != len(counts) or live.device != device:
                raise ValueError("Qwen4 verification requires one device KV length per request")
            offsets = torch.arange(1 - width, 1, dtype=live.dtype, device=device)
            visible = (live.reshape(-1, 1) + offsets).flatten()
        elif not prefill_step and table is not None and input_batch.num_reqs == input_batch.num_tokens:
            visible = metadata.kv_seq_lens
        if visible is not None:
            if visible.shape != (input_batch.num_tokens,) or visible.device != device:
                raise ValueError("Qwen4 decode requires one device KV length per row")
            visible = visible.int()
        lengths = None if visible is not None else list(zip(counts, kv, strict=True))
        if visible is None:
            short_limit = 0

        read, write = _state_indices(metadata)
        if read is None or write is None or read.numel() != len(counts) or write.numel() != len(counts):
            raise ValueError("Qwen4 requires one recurrent-state slot per request")
        read = read.reshape(-1).to(device=device, dtype=torch.long)
        write = write.reshape(-1).to(device=device, dtype=torch.long)
        initial = torch.tensor([total > n for n, total in zip(counts, kv)], device=device)
        if metadata.is_prefill or metadata.is_chunked_prefill:
            validity = metadata.has_initial_state
            if validity is not None and validity.numel():
                if validity.numel() != len(counts):
                    raise ValueError("Qwen4 initial state validity must be request-scoped")
                initial = initial & validity.reshape(-1).to(device=device, dtype=torch.bool)
        initial = initial & (read > 0)
        cu_seqlens = torch.tensor(input_batch.query_start_loc, device=device, dtype=torch.int32)
        offset = accepted.reshape(-1).to(device=device, dtype=torch.long) - 1 if verify else None
        prefill = None
        if not verify and (metadata.is_prefill or metadata.is_chunked_prefill):
            if self._gdn_geometry is None:
                raise RuntimeError("Qwen4 prefill requires bound GDN caches")
            stride, heads, dim = self._gdn_geometry
            # All GDN layers share the same slot mapping and read-only gate.
            prefill = Qwen4GdnPrefill(
                *build_mega_prefill_indices(read, write, initial, stride),
                compute_mega_prefill_num_matrices(counts, heads),
                torch.ones((input_batch.num_tokens, heads, dim), dtype=torch.bfloat16, device=device),
            )
        return Qwen4Batch(
            counts,
            lengths,
            read.clamp_min(0),
            write,
            initial,
            cu_seqlens,
            offset,
            counts[0] if verify else 0,
            visible=visible,
            gdn_prefill=prefill,
            short_decode_limit=short_limit,
            gbsa_request_layout=(
                self._request_layout(visible, counts[0], metadata)
                if verify and visible is not None and not short_limit and counts[0] > 1
                else None
            ),
        )

    def allocate_persistent(self, input_batch: InputBatch, metadata: object) -> Qwen4Batch:
        rows = input_batch.num_tokens_after_padding
        device = input_batch.input_ids.device
        # Decode uses the same GBSA graph for short and long contexts.
        visible = torch.ones(rows, device=device, dtype=torch.int32)
        decode_gbsa = {} if device.type == "npu" else None
        if self.draft:
            return replace(
                Qwen4Batch.attention_only(device, [1] * rows, None, visible),
                decode_gbsa=decode_gbsa,
            )
        width = 1
        if metadata.is_spec_verify:
            width = self._query_width or (input_batch.num_speculative_tokens or 0) + 1
        if rows % width:
            raise ValueError("Qwen4 verification graph requires complete request groups")
        slots = torch.zeros(rows // width, device=device, dtype=torch.long)
        verify = None
        if width > 1 and self._gdn_geometry is not None and slots.device.type == "npu":
            stride, heads, dim = self._gdn_geometry
            if width != stride:
                raise ValueError("Qwen4 verify width must match the checkpoint stride")
            # Prefix forks can share a read checkpoint. The LINEAR allocator
            # reserves a private write slot for each live request. Both PLE
            # and MegaGDN consume this pair, refreshed on every replay.
            slots = slots.int()
            verify = Qwen4GdnVerify(
                slots,
                slots.clone(),
                torch.ones_like(slots),
                torch.ones((slots.numel(), width, heads, dim), dtype=torch.bfloat16, device=slots.device),
            )
        return Qwen4Batch(
            [width] * slots.numel(),
            None,
            slots,
            verify.write if verify is not None else slots.clone(),
            slots.bool(),
            torch.zeros_like(slots, dtype=torch.int32),
            torch.zeros_like(slots, dtype=torch.long) if width > 1 else None,
            width if width > 1 else 0,
            visible=visible,
            gdn_verify=verify,
            visible_offsets=torch.arange(1 - width, 1, device=slots.device) if width > 1 else None,
            decode_gbsa=decode_gbsa,
            gbsa_request_layout=(self._request_layout(visible, width, metadata, graph=True) if width > 1 else None),
        )

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object) -> None:
        if not isinstance(persistent_metadata, Qwen4Batch):
            raise TypeError("expected Qwen4 graph metadata")
        dst = persistent_metadata
        n = 0 if input_batch.is_dummy else len(input_batch.num_scheduled_tokens)
        if n < dst.read.numel():
            for tensor in (dst.read, dst.write, dst.initial, dst.accepted_offset):
                if tensor is not None:
                    tensor[n:].zero_()
            if dst.gdn_verify is not None:
                dst.gdn_verify.accepted[n:].fill_(1)
        if dst.visible is not None:
            # Device lengths include overlap corrections that may have arrived
            # after the host template. Verify offsets are fixed for the graph.
            live = getattr(metadata, "kv_seq_lens", None)
            rows = input_batch.num_tokens if n else 0
            if rows < dst.visible.numel():
                dst.visible[rows:].fill_(1)
            if rows and live is not None and live.device == dst.visible.device and live.numel() == rows:
                dst.visible[:rows].copy_(live.reshape(-1))
            elif (
                rows
                and live is not None
                and live.device == dst.visible.device
                and live.numel() == n
                and dst.visible_offsets is not None
            ):
                torch.add(live.reshape(n, 1), dst.visible_offsets, out=dst.visible[:rows].view(n, -1))
            elif rows:
                lengths = _kv_lengths(input_batch, metadata, draft=self.draft)
                visible = [
                    position
                    for count, end in zip(input_batch.num_scheduled_tokens, lengths, strict=True)
                    for position in range(end - count + 1, end + 1)
                ]
                dst.visible[:rows].copy_(
                    _host_vector(visible, dst.visible.dtype, dst.visible.device), non_blocking=True
                )
            layout = dst.gbsa_request_layout
            if layout is not None:
                width = layout.width
                layout.kv_lengths[:n].copy_(dst.visible[width - 1 : rows : width], non_blocking=True)
                if n < layout.kv_lengths.numel():
                    layout.kv_lengths[n:].fill_(width)
                if n:
                    source = metadata.block_table
                    layout.block_table[:n, : source.size(1)].copy_(source[:n], non_blocking=True)
                if n < layout.block_table.size(0):
                    layout.block_table[n:].zero_()
        if n and not self.draft:
            read, write = _state_indices(metadata)
            if read is None or write is None or read.numel() != n or write.numel() != n:
                raise ValueError("Qwen4 graph requires one recurrent-state slot per request")
            dst.read[:n].copy_(read.reshape(-1), non_blocking=True)
            dst.read[:n].clamp_min_(0)
            dst.write[:n].copy_(write.reshape(-1), non_blocking=True)
            if input_batch.num_computed_tokens:
                if len(input_batch.num_computed_tokens) != n:
                    raise ValueError("Qwen4 requires one computed length per request")
                initial = [count > 0 for count in input_batch.num_computed_tokens]
            else:
                lengths = _kv_lengths(input_batch, metadata, draft=False)
                initial = [end > count for count, end in zip(input_batch.num_scheduled_tokens, lengths, strict=True)]
            if all(initial):
                torch.gt(dst.read[:n], 0, out=dst.initial[:n])
            else:
                dst.initial[:n].copy_(_host_vector(initial, torch.bool, dst.read.device), non_blocking=True)
                dst.initial[:n].logical_and_(dst.read[:n])
            if dst.accepted_offset is not None:
                accepted = metadata.num_accepted_tokens
                if (
                    accepted is None
                    or accepted.numel() != n
                    or any(count != dst.verify_width for count in input_batch.num_scheduled_tokens)
                ):
                    raise ValueError("Qwen4 graph requires fixed-width verification and per-request acceptance")
                if dst.gdn_verify is not None:
                    counts = dst.gdn_verify.accepted[:n]
                    counts.copy_(accepted.reshape(-1), non_blocking=True)
                    torch.sub(counts, 1, out=dst.accepted_offset[:n])
                else:
                    dst.accepted_offset[:n].copy_(accepted.reshape(-1), non_blocking=True)
                    dst.accepted_offset[:n].sub_(1)
