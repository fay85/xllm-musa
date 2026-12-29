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

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Iterator, Protocol, cast

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.model_executor.execution_context import (
    ExecutionMetadataBuilder,
    can_execute_graph,
    validate_metadata,
)
from xllm.python_v2.model_executor.forward_context import ForwardContext, set_forward_context
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import DraftCandidates, DraftDecoderOutput, ModelOutput, StageOutput
from xllm.python_v2.model_executor.runner import RunnerConfig
from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
from xllm.python_v2.platforms.musa.decode_capacity import decode_request_limits
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
    GdnMetadata,
    GdnSpecVerifyMetadata,
    _state_indices,
    same_state_indices,
    verify_slots_are_conflict_free,
)
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import (
    MtpDraftMetadata,
    mtp_draft_selection,
)
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import (
    PagedAttentionMetadata,
    PagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import prepare_tp_norm_inputs


class CapturedGraph(Protocol):
    def replay(self) -> None: ...
    def reset(self) -> None: ...


Capture = Callable[[Callable[[], StageOutput]], tuple[CapturedGraph, StageOutput]]


def decode_graph_capture_sizes(config: dict[str, object], query_width: int) -> tuple[int, ...]:
    """Convert DP-local request buckets to this runner's token rows."""
    target_width = query_width
    draft_steps = int(config.get("num_draft_steps", 1))
    if bool(config.get("is_draft_engine", False)) and query_width == 1 and draft_steps > 1:
        target_width = draft_steps + 1
    request_capacity, max_requests = decode_request_limits(
        int(config["max_seqs_per_batch"]),
        int(config.get("dp_size", 1)),
        int(config.get("max_tokens_per_batch", 256)),
        target_width,
    )
    configured = config.get("graph_capture_sizes", ())
    if configured:
        if not isinstance(configured, Sequence) or any(type(size) is not int or size <= 0 for size in configured):
            raise ValueError("graph_capture_sizes must contain positive request counts")
        requests = sorted({size for size in configured if size <= max_requests})
        if not requests:
            raise ValueError("graph_capture_sizes exceeds MUSA decode capacity")
    else:
        ranges = (
            ((1, 16, 1), (18, 32, 2), (40, 64, 4), (72, 256, 8), (272, request_capacity, 16))
            if target_width > 1
            else ((1, 2, 1), (4, 12, 4), (16, 256, 8), (272, 496, 16), (512, request_capacity, 32))
        )
        requests = [
            size for first, last, step in ranges for size in range(first, min(last + 1, request_capacity), step)
        ]
        if request_capacity > 0:
            requests.append(request_capacity)
        requests = [size for size in requests if size <= max_requests]
    return tuple(size * query_width for size in requests)


@dataclass
class _GraphEntry:
    inputs: ModelInput
    contexts: dict[type[object], object]
    graph: CapturedGraph
    output: StageOutput
    last_num_tokens: int = -1
    variant: int | None = None


def _trim_tensor(value: torch.Tensor | None, rows: int) -> torch.Tensor | None:
    return None if value is None else value[:rows]


def _trim_candidates(
    candidates: DraftCandidates | None,
    requests: int,
) -> DraftCandidates | None:
    if candidates is None:
        return None
    return DraftCandidates(
        token_ids=candidates.token_ids[:requests],
        edge_logits=candidates.edge_logits[:requests],
    )


def _trim_graph_output(
    output: StageOutput,
    inputs: ModelInput,
    query_width: int,
) -> StageOutput:
    """Hide graph bucket rows before output leaves the MUSA backend."""
    batch = inputs.input_batch
    token_count = batch.num_tokens
    request_count = 0 if batch.is_dummy else batch.num_reqs
    proposal_rows = request_count * max(query_width - 1, 0)
    if isinstance(output, DraftDecoderOutput):
        return replace(
            output,
            hidden_states=output.hidden_states[:token_count],
            candidates=_trim_candidates(output.candidates, request_count),
            proposal_logits=_trim_tensor(output.proposal_logits, proposal_rows),
            token_logits=_trim_tensor(output.token_logits, token_count),
        )
    if isinstance(output, ModelOutput):
        proposal = output.draft_proposal
        if proposal is not None:
            proposal = replace(
                proposal,
                token_ids=proposal.token_ids[:request_count],
                draft_probs=_trim_tensor(proposal.draft_probs, request_count),
                verify_positions=_trim_tensor(proposal.verify_positions, request_count * (query_width + 1)),
            )
        return replace(
            output,
            draft_proposal=proposal,
            draft_confidence_probs=_trim_tensor(output.draft_confidence_probs, request_count),
            hidden_states=_trim_tensor(output.hidden_states, token_count),
            aux_hidden_states=_trim_tensor(output.aux_hidden_states, token_count),
            precomputed_greedy_tokens=_trim_tensor(output.precomputed_greedy_tokens, token_count),
            precomputed_local_logits=_trim_tensor(output.precomputed_local_logits, token_count),
        )
    if isinstance(output, tuple):
        return tuple(value[:token_count] for value in output)
    return output[:token_count]


_SHARED_STREAM_LOCK = Lock()
_SHARED_DEVICE_STREAMS: dict[int, object] = {}


def _shared_musa_graph_stream(device: torch.device) -> object:
    """Share a warmup stream for the per-device MusaAllReduceNorm IPC buffer.

    Each runner owns its capture pool. Normal replay stays on the caller's
    stream with the input and metadata updates.
    """
    index = device.index if device.index is not None else torch.musa.current_device()
    with _SHARED_STREAM_LOCK:
        stream = _SHARED_DEVICE_STREAMS.get(index)
        if stream is None:
            stream = torch.musa.Stream(device=device)
            _SHARED_DEVICE_STREAMS[index] = stream
        return stream


def _requires_dp_sync(model_config: Mapping[str, object]) -> bool:
    """Return True only when DP ranks share cross-DP collectives in forward."""
    if int(model_config.get("dp_size") or 1) <= 1:
        return False
    return (
        int(model_config.get("ep_size") or 1) > 1
        or int(model_config.get("n_routed_experts") or 0) > 0
        or bool(model_config.get("enable_eplb", False))
        or bool(model_config.get("has_mapping_data", False))
        or bool(model_config.get("mapping_data", False))
    )


class MusaGraphRunner:
    def __init__(
        self,
        model: nn.Module,
        builders: Sequence[ExecutionMetadataBuilder],
        config: RunnerConfig,
        capture: Capture | None = None,
    ) -> None:
        self.model, self.builders, self.config = model, tuple(builders), config
        self._capture_input = getattr(model, "graph_capture_input", None)
        self._capture = capture or self._capture_musa
        self._entries: dict[tuple[object, ...], _GraphEntry] = {}
        self._lock = Lock()
        self._stream: object | None = None
        self._pool: object | None = None
        self._capture_snapshots: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = ()
        self._dp_size = int(config.model_config.get("dp_size", 1))
        self._dp_rank = int(config.model_config.get("dp_rank", 0))
        if self._dp_size <= 0 or not 0 <= self._dp_rank < self._dp_size:
            raise ValueError("Invalid MUSA graph DP topology")
        # The worker may skip idle dense replicas entirely, so even a negative
        # graph decision must not wait for those ranks.
        self._independent_dp = self._dp_size > 1 and bool(config.model_config.get("independent_dp", False))
        self._sync_dp = _requires_dp_sync(config.model_config) and not self._independent_dp
        self._warmup_rows: set[int] = set()
        self.last_graph_rows: int | None = None

    @property
    def required_token_capacities(self) -> tuple[int, ...]:
        if self.config.model_config.get("graph_capture_sizes_inferred", False):
            return tuple(sorted(self._warmup_rows))
        return self.config.graph_capture_sizes

    @property
    def captured_token_capacities(self) -> tuple[int, ...]:
        return tuple(sorted({int(key[0]) for key in self._entries}))

    def _agree(self, value: bool) -> bool:
        return (
            value
            if not self._sync_dp
            else distributed.dp_all_true(value, device=self.config.device, world_size=self._dp_size)
        )

    def _dp_rows(self, inputs: ModelInput) -> int | None:
        rows = inputs.input_batch.num_tokens
        if not self._sync_dp:
            return rows
        context = inputs.dp_context
        if context is None or len(context.token_counts) != self._dp_size or len(context.is_decode) != self._dp_size:
            return None
        if context.token_counts[self._dp_rank] != rows and not inputs.input_batch.is_dummy:
            return None
        if any(count < 0 for count in context.token_counts):
            return None
        return rows if self._independent_dp else max(context.token_counts)

    def _execution_rows(self, inputs: ModelInput) -> int:
        rows = self._dp_rows(inputs)
        if rows is None:
            raise ValueError("MUSA graph requires complete DP metadata consistent with the local batch")
        return rows

    def _bucket(self, rows: int) -> int | None:
        sizes = self.config.graph_capture_sizes
        width = self.config.query_width
        capacity = self.config.max_seqs_per_batch * width
        if sizes:
            return next((size for size in sizes if rows <= size <= capacity and size % width == 0), None)
        if rows <= 0 or rows > capacity:
            return None
        requests = (rows + width - 1) // width
        return min(1 << (requests - 1).bit_length(), self.config.max_seqs_per_batch) * width

    def _eligible(self, inputs: ModelInput) -> bool:
        batch = inputs.input_batch
        width = self.config.query_width
        verify = bool(getattr(inputs.metadata, "is_spec_verify", False))
        proposal = bool(getattr(inputs.metadata, "use_dflash_proposal_attention", False))
        eligible = (
            verify == (width > 1 and not bool(self.config.model_config.get("is_draft_engine", False)))
            and inputs.positions.shape[-1] == batch.num_tokens
            and batch.num_tokens > 0
            and (batch.is_dummy or batch.num_tokens == batch.num_reqs * width)
            and batch.num_scheduled_tokens == (width,) * batch.num_reqs
            and (
                verify
                or proposal
                or (
                    not any(batch.is_prefilling)
                    and not getattr(inputs.metadata, "is_prefill", False)
                    and not getattr(inputs.metadata, "is_chunked_prefill", False)
                )
            )
            and inputs.layer_synchronizer is None
            and can_execute_graph(self.model, inputs)
        )
        rows = self._dp_rows(inputs)
        if rows is not None and inputs.dp_context is not None:
            decode = inputs.dp_context.is_decode
            eligible = eligible and (all(decode) if self._sync_dp else decode[self._dp_rank])
        capacity = self._bucket(rows) if rows is not None else None
        return eligible and capacity is not None and batch.num_tokens <= capacity

    def can_warmup(self, inputs: ModelInput) -> bool:
        return self._agree(self._eligible(inputs))

    def can_execute(self, inputs: ModelInput) -> bool:
        """Agree once on both batch eligibility and an existing replay entry."""
        ready = self._eligible(inputs)
        if ready:
            key, _ = self._entry_spec(inputs)
            ready = key in self._entries
        return self._agree(ready)

    def _entry_spec(self, inputs: ModelInput) -> tuple[tuple[object, ...], int]:
        rows = self._bucket(self._execution_rows(inputs))
        if rows is None:
            raise ValueError("MUSA graph input exceeds configured capture capacity")
        tensors = ((inputs.input_ids, 0), (inputs.positions, -1), (inputs.input_embedding, 0))
        key = (
            rows,
            *(
                None
                if value is None
                else (tuple(value.shape[:-1] if axis == -1 else value.shape[1:]), value.dtype, value.device)
                for value, axis in tensors
            ),
        )
        variant = getattr(self.model, "graph_variant", None)
        return (*key, variant(inputs) if variant is not None else None), rows

    @contextmanager
    def _lane(self) -> Iterator[None]:
        # Relaxing this capture/replay lock requires a native device read guard around replay.
        with self._lock:
            if self.config.device.type != "musa":
                yield
                return
            if self._stream is None:
                with torch.musa.device(self.config.device):
                    self._stream = _shared_musa_graph_stream(self.config.device)
                    self._pool = torch.musa.graph_pool_handle()
            caller = torch.musa.current_stream(self.config.device)
            with torch.musa.stream(self._stream):
                self._stream.wait_stream(caller)
                try:
                    yield
                finally:
                    caller.wait_stream(self._stream)

    def _try_fused_update(self, entry: _GraphEntry, inputs: ModelInput, *, cross_stream: bool) -> bool:
        fused_op = getattr(torch.ops.xllm_ops, "musa_update_decode_graph_metadata", None)
        if fused_op is None or self.config.device.type != "musa" or inputs.input_batch.is_dummy:
            return False
        metadata = inputs.metadata
        if not isinstance(metadata, AttentionMetadataView):
            return False
        pa_ctx = entry.contexts.get(PagedAttentionMetadata)
        pa_builder = next((b for b in self.builders if isinstance(b, PagedAttentionMetadataBuilder)), None)
        if not isinstance(pa_ctx, PagedAttentionMetadata) or pa_builder is None:
            return False
        # Only fuse when every builder is one of the 3 handled MUSA decode builders.
        allowed_types = (PagedAttentionMetadata, MtpDraftMetadata, GdnMetadata)
        if any(b.metadata_type not in allowed_types for b in self.builders):
            return False
        bt, slots, kv = metadata.block_table, metadata.slot_mapping, metadata.kv_seq_lens
        device = inputs.input_ids.device
        if (
            bt is None
            or kv is None
            or bt.device != device
            or slots.device != device
            or kv.device != device
            or bt.dtype != torch.int32
            or slots.dtype != torch.int32
            or kv.dtype != torch.int32
            or not bt.is_contiguous()
            or not slots.is_contiguous()
            or not kv.is_contiguous()
            or not inputs.input_ids.is_contiguous()
            or not inputs.positions.is_contiguous()
            or inputs.input_ids.dtype not in (torch.int32, torch.int64)
            or inputs.positions.dtype not in (torch.int32, torch.int64)
            or inputs.positions.ndim not in (1, 2)
            or inputs.positions.ndim != entry.inputs.positions.ndim
        ):
            return False
        width = pa_builder._query_width
        batch = inputs.input_batch
        widths = batch.num_scheduled_tokens
        if not widths or any(w != width for w in widths):
            return False
        if not metadata.is_spec_verify and (
            metadata.is_prefill or metadata.is_chunked_prefill or any(batch.is_prefilling)
        ):
            return False
        lengths = pa_builder._resolve_and_validate_host_lengths(batch, metadata, widths, False, bt)
        requests = bt.shape[0]
        capacity_reqs = pa_ctx.kv_seq_lens.numel()
        if requests > capacity_reqs or bt.shape[1] > pa_builder._max_blocks:
            return False
        if slots.shape != (batch.num_tokens,) or kv.shape != (requests,):
            return False
        if inputs.input_ids.shape[0] > entry.inputs.input_ids.shape[0]:
            return False
        if inputs.positions.shape[-1] > entry.inputs.positions.shape[-1]:
            return False

        # Optional MTP selection
        src_sel = dst_sel = None
        mtp_ctx = entry.contexts.get(MtpDraftMetadata)
        if isinstance(mtp_ctx, MtpDraftMetadata):
            if mtp_ctx.selected_rows is None:
                return False
            sel_pair = mtp_draft_selection(batch)
            if sel_pair is None:
                return False
            src_sel, steps = sel_pair
            if (
                steps != mtp_ctx.num_steps
                or src_sel.ndim != 1
                or src_sel.device != device
                or src_sel.dtype not in (torch.int32, torch.int64)
                or not src_sel.is_contiguous()
                or not 0 < src_sel.numel() <= mtp_ctx.selected_rows.numel()
            ):
                return False
            dst_sel = mtp_ctx.selected_rows

        # Optional GDN spec-verify
        src_gdn_read = src_gdn_write = src_gdn_acc = None
        gdn_width = 0
        dst_gdn_read = dst_gdn_write = dst_gdn_init = dst_gdn_ckpt_r = None
        dst_gdn_conv_i64 = dst_gdn_conv_acc = dst_gdn_conv_i32 = dst_gdn_ckpt_w = None
        gdn_ctx = entry.contexts.get(GdnMetadata)
        if gdn_ctx is not None:
            if not isinstance(gdn_ctx, GdnSpecVerifyMetadata) or not metadata.is_spec_verify:
                return False
            gdn_read, gdn_write = _state_indices(metadata)
            gdn_acc = metadata.num_accepted_tokens
            if gdn_read is None or gdn_write is None or gdn_acc is None:
                return False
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
                return False
            shared_rw = same_state_indices(gdn_ctx.read_state_indices, gdn_ctx.write_state_indices)
            if shared_rw and not same_state_indices(gdn_read, gdn_write):
                return False
            if (shared_rw or gdn_ctx.allow_inplace_verify) and not verify_slots_are_conflict_free(metadata):
                return False
            src_gdn_read, src_gdn_write, src_gdn_acc = gdn_read, gdn_write, gdn_acc
            gdn_width = gdn_ctx.query_width
            dst_gdn_read = None if shared_rw else gdn_ctx.read_state_indices
            dst_gdn_write = gdn_ctx.write_state_indices
            dst_gdn_init = gdn_ctx.has_initial_state
            dst_gdn_ckpt_r = gdn_ctx.checkpoint_read_indices
            dst_gdn_conv_i64 = gdn_ctx.conv_state_indices
            dst_gdn_conv_acc = gdn_ctx.conv_num_accepted_tokens
            dst_gdn_conv_i32 = gdn_ctx.conv_state_indices_i32
            dst_gdn_ckpt_w = gdn_ctx.checkpoint_write_indices

        if cross_stream and self._stream is not None:
            for tensor in (
                inputs.input_ids,
                inputs.positions,
                inputs.input_embedding,
                bt,
                slots,
                kv,
                src_sel,
                src_gdn_read,
                src_gdn_write,
                src_gdn_acc,
            ):
                if tensor is not None:
                    tensor.record_stream(self._stream)

        if inputs.input_embedding is not None:
            dst_emb = entry.inputs.input_embedding
            assert dst_emb is not None
            count = inputs.input_embedding.shape[0]
            if count > dst_emb.shape[0]:
                raise ValueError("MUSA graph input exceeds its captured shape")
            if count == dst_emb.shape[0]:
                dst_emb.copy_(inputs.input_embedding)
            else:
                dst_emb.narrow(0, 0, count).copy_(inputs.input_embedding)
                dst_emb.narrow(0, count, dst_emb.shape[0] - count).zero_()

        padding = entry.inputs.input_batch.is_padding
        num_tokens = batch.num_tokens
        if num_tokens != entry.last_num_tokens:
            if num_tokens == padding.numel():
                padding.zero_()
            else:
                padding.fill_(True)
                padding[:num_tokens].fill_(False)
            entry.last_num_tokens = num_tokens

        prev_requests = pa_ctx._last_update_requests
        shrink = requests < capacity_reqs and (prev_requests == -1 or requests < prev_requests)
        fused_op(
            inputs.input_ids,
            inputs.positions,
            bt,
            slots,
            kv,
            entry.inputs.input_ids,
            entry.inputs.positions,
            pa_ctx.block_table,
            pa_ctx.slot_mapping,
            pa_ctx.kv_seq_lens,
            width,
            shrink,
            src_sel,
            dst_sel,
            src_gdn_read,
            src_gdn_write,
            src_gdn_acc,
            gdn_width,
            dst_gdn_read,
            dst_gdn_write,
            dst_gdn_init,
            dst_gdn_ckpt_r,
            dst_gdn_conv_i64,
            dst_gdn_conv_acc,
            dst_gdn_conv_i32,
            dst_gdn_ckpt_w,
        )
        pa_ctx.kv_lengths = lengths if requests == capacity_reqs else None
        pa_ctx._last_update_requests = requests
        pa_builder._refresh_main_graph_scheduler(pa_ctx, lengths)
        if pa_ctx.draft_step_schedulers and not pa_ctx.in_graph_draft_schedulers:
            pa_builder._refresh_draft_step_schedulers(pa_ctx, batch)
        prepare = getattr(self.model, "prepare_graph_inputs", None)
        if prepare is not None:
            prepare(entry.inputs.input_ids, entry.contexts, entry.variant)
        return True

    def _update(self, entry: _GraphEntry, inputs: ModelInput, *, cross_stream: bool = True) -> None:
        if self._try_fused_update(entry, inputs, cross_stream=cross_stream):
            return
        # Entry keys fix tensor presence and non-token dimensions; DP counts
        # alone do not bound a materialized dummy's tensor length.
        for destination, source, axis in (
            (entry.inputs.input_ids, inputs.input_ids, 0),
            (entry.inputs.positions, inputs.positions, -1),
            (entry.inputs.input_embedding, inputs.input_embedding, 0),
        ):
            if source is None:
                continue
            assert destination is not None
            if source.shape[axis] > destination.shape[axis]:
                raise ValueError("MUSA graph input exceeds its captured shape")
            if cross_stream and self.config.device.type == "musa" and self._stream is not None:
                source.record_stream(self._stream)
            count = source.shape[axis]
            tail = destination.shape[axis] - count
            if tail == 0:
                destination.copy_(source)
            else:
                destination.narrow(axis, 0, count).copy_(source)
                destination.narrow(axis, count, tail).zero_()
        padding = entry.inputs.input_batch.is_padding
        num_tokens = inputs.input_batch.num_tokens
        if num_tokens != entry.last_num_tokens:
            if num_tokens == padding.numel():
                padding.zero_()
            else:
                padding.fill_(True)
                padding[:num_tokens].fill_(False)
            entry.last_num_tokens = num_tokens
        batch = replace(
            inputs.input_batch,
            input_ids=entry.inputs.input_ids,
            positions=entry.inputs.positions,
            num_tokens_after_padding=entry.inputs.input_ids.numel(),
            is_padding=padding,
        )
        for builder in self.builders:
            builder.update_persistent(entry.contexts[builder.metadata_type], batch, inputs.metadata)
        prepare = getattr(self.model, "prepare_graph_inputs", None)
        if prepare is not None:
            prepare(entry.inputs.input_ids, entry.contexts, entry.variant)

    def _snapshot_states(
        self, contexts: dict[type[object], object]
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if self._capture_input is not None:
            return []
        metadata = contexts.get(GdnMetadata)
        snapshots = []
        if isinstance(metadata, GdnMetadata):
            rows = metadata.write_state_indices.to(torch.long).clamp_min(0).unique()
            # Keep space for the forward pass and graph pool when saving all
            # speculative checkpoints would consume most of the free memory.
            snapshot_bytes = rows.numel() * sum(
                cache.conv_state[0].nbytes + cache.ssm_state[0].nbytes * cache.checkpoint_stride
                for cache in metadata.state_caches.values()
            )
            offload = rows.device.type == "musa" and snapshot_bytes > torch.musa.mem_get_info(rows.device)[0] // 2
            for cache in metadata.state_caches.values():
                checkpoints = (
                    rows[:, None] * cache.checkpoint_stride + torch.arange(cache.checkpoint_stride, device=rows.device)
                ).reshape(-1)
                for tensor, indices in ((cache.conv_state, rows), (cache.ssm_state, checkpoints)):
                    saved = tensor.index_select(0, indices)
                    snapshots.append((tensor, indices, saved.cpu() if offload else saved))
        return snapshots

    @staticmethod
    def _restore_states(snapshots: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> None:
        for tensor, indices, saved in snapshots:
            tensor.index_copy_(0, indices, saved.to(tensor.device))

    def _capture_entry(self, inputs: ModelInput, key: tuple[object, ...], rows: int) -> _GraphEntry:
        tokens = inputs.input_ids.new_zeros(rows)
        positions = inputs.positions.new_zeros(*inputs.positions.shape[:-1], rows)
        embedding = (
            None
            if inputs.input_embedding is None
            else inputs.input_embedding.new_zeros(rows, *inputs.input_embedding.shape[1:])
        )
        batch = replace(
            inputs.input_batch,
            input_ids=tokens,
            positions=positions,
            num_tokens_after_padding=rows,
            is_padding=torch.ones(rows, dtype=torch.bool, device=tokens.device),
        )
        static = replace(
            inputs,
            input_ids=tokens,
            positions=positions,
            input_embedding=embedding,
            input_batch=batch,
            layer_load_context=None,
        )
        contexts = {}
        for builder in self.builders:
            value = builder.allocate_persistent(batch, inputs.metadata)
            validate_metadata(builder, value)
            contexts[builder.metadata_type] = value
        entry = _GraphEntry(static, contexts, cast(CapturedGraph, None), cast(StageOutput, None))
        entry.variant = cast(int | None, key[-1])
        self._update(entry, inputs)
        snapshots = self._snapshot_states(contexts)
        context = ForwardContext(contexts)

        def forward() -> StageOutput:
            for value in contexts.values():
                reset = getattr(value, "reset_step", None)
                if reset is not None:
                    reset()
            with set_forward_context(context):
                return cast(StageOutput, self.model(tokens, positions, embedding))

        self._capture_snapshots = snapshots
        try:
            entry.graph, entry.output = self._capture(forward)
        finally:
            self._restore_states(snapshots)
            self._capture_snapshots = ()
        self._entries[key] = entry
        logger.info("Captured MUSA decode graph with %d token rows, variant=%s", rows, entry.variant)
        return entry

    def _capture_musa(self, forward: Callable[[], StageOutput]) -> tuple[CapturedGraph, StageOutput]:
        import xllm_runtime

        for _ in range(2):
            self._restore_states(self._capture_snapshots)
            forward()
        self._restore_states(self._capture_snapshots)
        with prepare_tp_norm_inputs() as registration:
            forward()
        self._restore_states(self._capture_snapshots)
        self._stream.synchronize()
        graph = torch.musa.MUSAGraph()
        index = self.config.device.index
        if index is None:
            index = torch.musa.current_device()
        with (
            xllm_runtime.DeviceCaptureGuard(index),
            registration.capture(),
            # Use relaxed capture error mode so MUSA 4.3.10 ProcessGroupMCCL'''s
            # background watchdog thread (polling WorkMCCL events via musaEventQuery)
            # does not abort with "operation not permitted when stream is capturing".
            torch.musa.graph(
                graph,
                stream=self._stream,
                pool=self._pool,
                capture_error_mode="relaxed",
            ),
        ):
            output = forward()
        graph._tp_norm_resources = registration.bind()
        return graph, output

    def _trim(self, output: StageOutput, inputs: ModelInput) -> StageOutput:
        return _trim_graph_output(output, inputs, self.config.query_width)

    def _wait_for_host_load(self, inputs: ModelInput) -> None:
        if inputs.layer_load_context is not None:
            inputs.layer_load_context.synchronize_all_layers()

    def warmup(self, inputs: ModelInput) -> StageOutput:
        key, rows = self._entry_spec(inputs)
        with self._lane():
            self._warmup_rows.add(rows)
            self._wait_for_host_load(inputs)
            if self._capture_input is not None:
                inputs = self._capture_input(inputs)
            variants = getattr(self.model, "graph_warmup_variants", None)
            if variants is not None:
                for variant in variants(inputs):
                    extra_key = (*key[:-1], variant)
                    if extra_key != key and extra_key not in self._entries:
                        self._capture_entry(inputs, extra_key, rows)
            entry = self._entries.get(key)
            if entry is None:
                entry = self._capture_entry(inputs, key, rows)
            else:
                self._update(entry, inputs)
            snapshots = self._snapshot_states(entry.contexts)
            entry.graph.replay()
            self._restore_states(snapshots)
            if self.config.device.type == "musa" and self._stream is not None:
                # Startup-only sync ensures each warmup bucket'''s capture,
                # replay, and state restore finish before the next bucket
                # begins capturing on the shared device stream.
                self._stream.synchronize()
            self.last_graph_rows = rows
            return self._trim(entry.output, inputs)

    def execute(self, inputs: ModelInput) -> StageOutput:
        key, rows = self._entry_spec(inputs)
        with self._lock:
            if key not in self._entries:
                raise RuntimeError("MUSA graph must be warmed up before replay")
            self._wait_for_host_load(inputs)
            entry = self._entries[key]
            self._update(entry, inputs, cross_stream=False)
            entry.graph.replay()
            self.last_graph_rows = rows
            return self._trim(entry.output, inputs)

    def reset_graphs(self) -> None:
        with self._lock:
            if self.config.device.type == "musa":
                torch.musa.synchronize(self.config.device)
            for entry in self._entries.values():
                entry.graph.reset()
            self._entries.clear()
            self._warmup_rows.clear()
            self._stream = self._pool = None
            self.last_graph_rows = None
