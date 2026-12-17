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

"""Explicitly lossy V4.1 prefill compaction starting at the last KV source.

The last KV source (layer 20) writes every row's main/index/SWA caches and only
computes queries, attention, and FFN for the 128-row sliding-window suffix.
Consumer layers 21..39 consume those compacted suffix rows and source-produced
indexer planes directly. Missing consumer SWA dependencies make prefix hidden
states approximate; only suffix outputs are valid, and decode is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from scripts.logger import logger
from xllm.python import distributed

def _upload_int64_vector_async(device: torch.device, values: list[int]) -> torch.Tensor:
    """Upload a 1D int64 index vector via pinned memory without a host sync."""
    if device.type == "cpu":
        return torch.tensor(values, dtype=torch.int64)
    host = torch.tensor(values, dtype=torch.int64, pin_memory=True)
    return host.to(device=device, non_blocking=True)
from xllm.python.layers.sequence_parallel import sp_all_gather, sp_shard
from xllm.python.layers.sequence_parallel_metadata import SpMetadata, build_flashcomm1_layout
from xllm.python.model_executor.forward_context import ForwardContext, forward_context, record_layer_event

if TYPE_CHECKING:
    from xllm.python.models.deepseek_v41 import CSA2LayerPlan, DeepseekV41Config, DeepseekV41Model

SWA_BOUNDED_SOURCE_LAYER = 20
SWA_BOUNDED_QUERY_ROWS = 128


@dataclass(frozen=True)
class SwaReplayBatch:
    context: ForwardContext
    rows: torch.Tensor
    positions: torch.Tensor
    input_ids: torch.Tensor
    sp_metadata: SpMetadata | None
    source_q_lens: tuple[int, ...]

    def select(self, tensor: torch.Tensor, source_sp: SpMetadata | None) -> torch.Tensor:
        if source_sp is not None:
            # Both layouts use the same TP group. Another DP replica can trim
            # rows and change the EP counts while this shard stays identical.
            if self.sp_metadata is not None and source_sp.execution_rows == self.rows.numel():
                return tensor
            tensor = sp_all_gather(tensor, source_sp)
        if tensor.size(0) != self.rows.numel():
            tensor = tensor.index_select(0, self.rows)
        if self.sp_metadata is not None:
            tensor = sp_shard(tensor, self.sp_metadata)
        return tensor


class _MetadataView:
    def __init__(self, original: Any, **overrides: Any) -> None:
        self._original = original
        self.__dict__.update(overrides)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


def validate_swa_bounded_replay(cfg: DeepseekV41Config, plan: CSA2LayerPlan) -> None:
    """Reject unsupported configurations before allocating model weights."""
    if not cfg.enable_swa_bounded_replay:
        return
    source = cfg.candidate_source_layer_id
    if (
        cfg.n_layers != 40
        or cfg.window_size != 128
        or source != SWA_BOUNDED_SOURCE_LAYER
        or not plan.mode(source).is_full
        or any(plan.mode(i).main_kv_source_layer != source for i in range(source + 1, cfg.n_layers))
        or any(i > source for i in cfg.engram_layer_ids)
    ):
        raise ValueError("SWA bounded replay requires the V4.1 Flash 40-layer/source-20/window-128 layout")
    logger.warning(
        "Lossy SWA bounded replay enabled: retain 128 query rows from layer 20; "
        "prefix hidden states are approximate; decode uses full computation"
    )


def should_run_swa_bounded_replay(enabled: bool, context: ForwardContext) -> bool:
    """Choose the same collective path on active and dummy DP replicas."""
    if not enabled or context.acl_graph is not None or context.execution_state is not None:
        return False
    metadata = context.metadata
    if max(metadata.dp_execution_token_counts, default=0) <= SWA_BOUNDED_QUERY_ROWS:
        return False
    # Empty DP replicas must enter too: shrinking only the active rank gives
    # inconsistent MoE gather sizes.
    return True


def _prepare_replay_batch(
    model: DeepseekV41Model,
    context: ForwardContext,
    positions: torch.Tensor,
    input_ids: torch.Tensor,
) -> SwaReplayBatch:
    metadata = context.metadata
    dsa = metadata.dsa_metadata
    host_q_lens = getattr(dsa, "query_lengths_host", ())
    q_lens = tuple(int(n) for n in (host_q_lens if host_q_lens else dsa.seq_lens_q.tolist()))
    original_rows = positions.size(0)
    retained_lens = [min(n, SWA_BOUNDED_QUERY_ROWS) for n in q_lens]
    drops = [n - keep for n, keep in zip(q_lens, retained_lens)]
    indices = []
    offset = 0
    for length, drop in zip(q_lens, drops):
        indices.extend(range(offset + drop, offset + length))
        offset += length
    # Preserve the framework's dummy row on an empty DP replica.
    if not indices:
        indices = [0]
    rows = _upload_int64_vector_async(positions.device, indices)
    compact_dsa = dsa
    if rows.numel() != original_rows:
        positions = positions.index_select(0, rows)
        input_ids = input_ids.index_select(0, rows)
        # Preserve slot-map identity across layers so they reuse the SWA ring write plan.
        row_aligned_slot_maps = {
            id(slots): slots
            for layer_slots in dsa.slot_mappings
            for slots in layer_slots
            if slots is not None and slots.size(0) == original_rows
        }
        compact_slot_maps = {slot_id: slots.index_select(0, rows) for slot_id, slots in row_aligned_slot_maps.items()}
        compact_fields: dict[str, Any] = dict(
            seq_lens_q=torch.clamp(dsa.seq_lens_q, max=SWA_BOUNDED_QUERY_ROWS),
            max_query_len=min(dsa.max_query_len, SWA_BOUNDED_QUERY_ROWS),
            input_positions=positions,
            # SWA maps have one slot per input row. Compressed source planes
            # can have fewer rows (e.g. ratio 2); consumers never rewrite them.
            slot_mappings=[[compact_slot_maps.get(id(slots), slots) for slots in layer] for layer in dsa.slot_mappings],
        )
        if hasattr(dsa, "query_lengths_host"):
            compact_fields["query_lengths_host"] = tuple(retained_lens)
        compact_dsa = replace(dsa, **compact_fields)
    counts = (rows.numel(),)
    if len(metadata.dp_execution_token_counts) > 1:
        # Exchange retained row counts on host via TCPStore to avoid a mid-step
        # NPU stream flush (~27ms) before layer 20 compaction.
        host_all_gather = getattr(distributed, "dp_all_gather_host_ints", None)
        gathered_counts = (
            host_all_gather((rows.numel(),), positions.device, len(metadata.dp_execution_token_counts))
            if host_all_gather is not None
            else None
        )
        if gathered_counts is not None:
            counts = tuple(int(row[0]) for row in gathered_counts)
        else:
            local_count = torch.tensor([rows.numel()], dtype=torch.int64, device=positions.device)
            counts = tuple(
                int(n)
                for n in distributed.dp_all_gather(
                    local_count, [1] * len(metadata.dp_execution_token_counts), model.cfg.dp_rank
                )
                .cpu()
                .tolist()
            )
    view = _MetadataView(
        metadata,
        dsa_metadata=compact_dsa,
        swa_bounded_replay_active=True,
        swa_bounded_replay_dropped_rows=tuple(drops),
        dp_execution_token_counts=counts,
        raw_dp_execution_token_counts=tuple(
            count if int(raw) else 0 for count, raw in zip(counts, metadata.raw_dp_execution_token_counts)
        ),
    )
    compact_context = replace(context, metadata=view, layer_shared_cache={})
    sp_metadata = build_flashcomm1_layout(model.cfg, compact_context, rows.numel())
    return SwaReplayBatch(compact_context, rows, positions, input_ids, sp_metadata, q_lens)


def run_swa_bounded_layers(
    model: DeepseekV41Model,
    context: ForwardContext,
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor,
    aux_hidden_buffer: torch.Tensor | None = None,
    sp_metadata: SpMetadata | None = None,
    engram_hashes: torch.Tensor | None = None,
    engram_mask: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the final KV source and consumer layers on the retained suffix."""
    batch = _prepare_replay_batch(model, context, positions, input_ids)
    source = getattr(model.cfg, "candidate_source_layer_id", SWA_BOUNDED_SOURCE_LAYER)
    hidden, pre_mix = model.layers[source](
        hidden,
        positions,
        model._layer_rope_cache(model.csa2_plan.mode(source)),
        input_ids,
        pre_mix,
        engram_hashes,
        engram_mask,
        sp_metadata=sp_metadata,
        swa_replay=batch,
    )
    record_layer_event(source)
    return _run_consumers(model, batch, hidden, pre_mix, positions.size(0), aux_hidden_buffer)


def _run_consumers(
    model: DeepseekV41Model,
    batch: SwaReplayBatch,
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    original_rows: int,
    aux_hidden_buffer: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    captured = None
    with forward_context(batch.context):
        source = getattr(model.cfg, "candidate_source_layer_id", SWA_BOUNDED_SOURCE_LAYER)
        for layer_id in range(source + 1, len(model.layers)):
            # Same capture point as the eager loop: a V4.1 target layer id names
            # the residual stream entering that layer, so capture before it runs.
            if aux_hidden_buffer is not None and model.aux_hidden_capture.should_capture(layer_id):
                if captured is None:
                    captured = hidden.new_zeros((original_rows, hidden.size(-1)))
                values = hidden.mean(dim=1)
                if batch.sp_metadata is not None:
                    values = sp_all_gather(values, batch.sp_metadata)
                captured.index_copy_(0, batch.rows, values)
                model.aux_hidden_capture.capture_layer(layer_id, captured, None, aux_hidden_buffer)
            hidden, pre_mix = model.layers[layer_id](
                hidden,
                batch.positions,
                model._layer_rope_cache(model.csa2_plan.mode(layer_id)),
                batch.input_ids,
                pre_mix,
                None,
                None,
                sp_metadata=batch.sp_metadata,
            )
            record_layer_event(layer_id)
        result = model.norm(model.layers[-1].hc.hc_pre(hidden, pre_mix))
        if batch.sp_metadata is not None:
            result = sp_all_gather(result, batch.sp_metadata)
    # Preserve the executor's output indexing. Prefix logits are unsupported
    # for this opt-in mode; the final generation row remains in its old slot.
    if batch.rows.numel() != original_rows:
        full_result = result.new_zeros((original_rows, result.size(-1)))
        full_result.index_copy_(0, batch.rows, result)
        result = full_result
    return model.aux_hidden_capture.finalize(result, aux_hidden_buffer)
