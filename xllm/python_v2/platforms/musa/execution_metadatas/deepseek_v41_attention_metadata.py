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

import torch

from scripts.logger import logger
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_tree import Dsv41TreeVerify
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import Dsv41VerifyCacheJournal
from xllm.python_v2.platforms.musa.ops.distributed import communication
from xllm.python_v2.utils.utils import merge_text_config

# Stable wire values, see core/framework/block/block.h (KV=0, SWA=1).
# Ratio-1 and ratio-2 compressed layers share the BlockType::KV table.
_SWA = 1
_COMPRESSED_BLOCK_TYPE = {1: 0, 2: 0}
_NATIVE_CACHE_SLOT_COUNT = 12
_LOGGED_SHARD_MARKERS: set[str] = set()


@dataclass(frozen=True, slots=True)
class Dsv41PrefillShard:
    """Equal TP row counts for dense projections, valid rows only for positions and caches."""

    count: int
    rank: int
    world: int

    @property
    def width(self) -> int:
        return (self.count + self.world - 1) // self.world

    @property
    def start(self) -> int:
        return self.rank * self.width

    @property
    def valid(self) -> int:
        return max(0, min(self.width, self.count - self.start))

    def pad(self, local: torch.Tensor) -> torch.Tensor:
        if local.size(0) == self.width:
            return local
        return torch.cat((local, local.new_zeros((self.width - local.size(0), *local.shape[1:]))))

    def select(self, value: torch.Tensor) -> torch.Tensor:
        return self.pad(value.narrow(0, self.start, self.valid))

    def gather(self, local: torch.Tensor) -> torch.Tensor:
        padded = self.pad(local)
        gathered = communication.try_ipc_allgather(padded, world_size=self.world)
        if gathered is not None:
            if "SHARD_IPC_AG" not in _LOGGED_SHARD_MARKERS:
                _LOGGED_SHARD_MARKERS.add("SHARD_IPC_AG")
                logger.info(f"V41_PY_SHARD_IPC_AG_ACTIVE count={self.count} bytes={padded.nbytes}")
            return gathered.reshape(self.world * padded.size(0), *padded.shape[1:])[: self.count]
        if padded.device.type != "musa" or self.world != 8:
            return communication.tp_all_gather(padded, dim=0, world_size=self.world)[: self.count]
        group = communication.tp_group(padded.device)
        if group.size() != self.world:
            raise ValueError("Tensor-parallel group size mismatch")
        # Keep rank order and drop only the last shard's padding.
        output = padded.new_empty((self.world * padded.size(0), *padded.shape[1:]))
        torch.distributed.all_gather_into_tensor(output, padded.contiguous(), group=group)
        return output[: self.count]

    def gather_tail(self, local: torch.Tensor, window: int) -> torch.Tensor:
        last_valid = self.count - self.width * (self.world - 1)
        if last_valid < window:
            return self.gather(local)[-window:]
        # The last rank owns the entire window. Limit communication to the
        # window even for long requests with a wide candidate mask.
        local_tail = local.narrow(0, self.valid - window, window)
        gathered = communication.try_ipc_allgather(local_tail, world_size=self.world)
        if gathered is not None:
            if "SHARD_TAIL_IPC_AG" not in _LOGGED_SHARD_MARKERS:
                _LOGGED_SHARD_MARKERS.add("SHARD_TAIL_IPC_AG")
                logger.info(f"V41_PY_SHARD_TAIL_IPC_AG_ACTIVE window={window} bytes={local_tail.nbytes}")
            return gathered[-1].clone()
        if local_tail.device.type == "musa" and self.world == 8:
            group = communication.tp_group(local_tail.device)
            if group.size() != self.world:
                raise ValueError("Tensor-parallel group size mismatch")
            output = local_tail.new_empty((self.world, *local_tail.shape))
            torch.distributed.all_gather_into_tensor(output, local_tail.contiguous(), group=group)
            return output[-1].clone()
        return communication.tp_all_gather(local_tail, dim=0, world_size=self.world)[-window:]

    def _broadcast_segments(
        self,
        local: torch.Tensor | None,
        *,
        local_global_start: int,
        slice_start: int,
        slice_end: int,
        tail_shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        total = slice_end - slice_start
        output = torch.empty((total, *tail_shape), dtype=dtype, device=device)
        owner_lo = slice_start // self.width
        owner_hi = (slice_end - 1) // self.width
        for owner in range(owner_lo, owner_hi + 1):
            seg_lo = max(slice_start, owner * self.width)
            seg_hi = min(slice_end, (owner + 1) * self.width)
            seg_n = seg_hi - seg_lo
            dst_off = seg_lo - slice_start
            if self.rank == owner:
                if local is None:
                    raise RuntimeError("Owning TP rank is missing sharded slice data")
                buf = local.narrow(0, seg_lo - local_global_start, seg_n).contiguous()
            else:
                buf = torch.empty((seg_n, *tail_shape), dtype=dtype, device=device)
            if dtype == torch.bool:
                communication.tp_broadcast(buf.view(torch.uint8), src_rank=owner)
            else:
                communication.tp_broadcast(buf, src_rank=owner)
            output.narrow(0, dst_off, seg_n).copy_(buf)
        return output

    def gather_slices(self, local: torch.Tensor, slices: Sequence[tuple[int, int]]) -> torch.Tensor:
        """Gather arbitrary global row ranges from rank-owned shards via targeted broadcasts."""
        if not slices:
            return local.new_empty((0, *local.shape[1:]))
        parts = [
            self._broadcast_segments(
                local,
                local_global_start=self.start,
                slice_start=start,
                slice_end=end,
                tail_shape=tuple(local.shape[1:]),
                dtype=local.dtype,
                device=local.device,
            )
            for start, end in slices
        ]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def _gather_request_slice(
        self,
        local_req: torch.Tensor | None,
        *,
        req_start: int,
        slice_start: int,
        slice_end: int,
        cols: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Gather one request's global slice when each rank holds only its overlap with that request."""
        orig_lo = max(self.start, req_start)
        return self._broadcast_segments(
            local_req,
            local_global_start=orig_lo,
            slice_start=slice_start,
            slice_end=slice_end,
            tail_shape=(cols,),
            dtype=dtype,
            device=device,
        )


@dataclass(frozen=True, slots=True)
class Dsv41LayerCache:
    swa: torch.Tensor
    key: torch.Tensor | None = None
    index: torch.Tensor | None = None
    compressor_kv: torch.Tensor | None = None
    compressor_score: torch.Tensor | None = None


@dataclass(slots=True)
class Dsv41RequestAttentionState:
    source_layer: int = -1
    keys: torch.Tensor | None = None
    indices: torch.Tensor | None = None
    topk: torch.Tensor | None = None
    candidates: torch.Tensor | None = None
    swa_floor: int = 0
    packed_rows: torch.Tensor | None = None
    packed_base_rows: int = 0
    packed_source_layer: int = -1
    packed_picks: torch.Tensor | None = None
    packed_topk: torch.Tensor | None = None
    packed_q_pos: torch.Tensor | None = None
    packed_picks_meta: tuple[int, int, int, int, int, int, int, int] | None = None


@dataclass(slots=True)
class DeepseekV41AttentionStep:
    """Scheduler-owned rolling pages and layer sharing for one eager forward."""

    caches: tuple[Dsv41LayerCache, ...]
    swa_table: torch.Tensor
    compressed_tables: Mapping[int, torch.Tensor]
    query_lengths: tuple[int, ...]
    context_lengths: tuple[int, ...]
    is_spec_verify: bool = False
    engram_lookback_token_ids: torch.Tensor | None = None
    engram_lookback_positions: torch.Tensor | None = None
    engram_history: tuple[int, ...] = ()
    verify: Dsv41VerifyCacheJournal | None = None
    tree: Dsv41TreeVerify | None = None
    shard: Dsv41PrefillShard | None = None
    cache_only_prefill: bool = False
    selected_token_idxes: torch.Tensor | None = None
    sampling: object | None = None
    is_graph_warmup: bool = False
    request_state: tuple[Dsv41RequestAttentionState, ...] = field(init=False)
    side_state: tuple[Dsv41RequestAttentionState, ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        if not self.query_lengths or len(self.query_lengths) != len(self.context_lengths):
            raise ValueError("DSV4.1 attention needs query and total context lengths for every request")
        if any(
            width <= 0 or total < width for width, total in zip(self.query_lengths, self.context_lengths, strict=True)
        ):
            raise ValueError("DSV4.1 total context must include each complete query")
        self.request_state = tuple(Dsv41RequestAttentionState() for _ in self.query_lengths)
        if self.tree is not None:
            self.side_state = tuple(Dsv41RequestAttentionState() for _ in self.query_lengths)

    def prefill_tail(
        self,
        window: int,
        *,
        index_topk: int = 0,
        candidate_source_layer_id: int = -1,
        candidate_topk_blocks: int = 0,
        candidate_block_size: int = 1,
    ) -> DeepseekV41AttentionStep:
        """Keep the complete compressed context but replay only each request's final SWA window."""
        if self.is_spec_verify or (self.shard is None and max(self.query_lengths) <= window):
            return self
        widths = tuple(min(length, window) for length in self.query_lengths)

        if self.shard is not None and len(self.query_lengths) > 1:
            shard = self.shard
            request_states = []
            req_start = 0
            for local, context, length, width in zip(
                self.request_state, self.context_lengths, self.query_lengths, widths, strict=True
            ):
                slice_start = req_start + length - width
                slice_end = req_start + length
                committed = local.keys.shape[0] if local.keys is not None else 0
                topk = None
                candidates = None
                if committed > 0 and index_topk > 0:
                    assert local.keys is not None
                    device = local.keys.device
                    topk = shard._gather_request_slice(
                        local.topk,
                        req_start=req_start,
                        slice_start=slice_start,
                        slice_end=slice_end,
                        cols=min(committed, index_topk),
                        dtype=torch.int32,
                        device=device,
                    )
                    blocks = (committed + candidate_block_size - 1) // candidate_block_size
                    if (
                        candidate_source_layer_id >= 0
                        and local.source_layer >= candidate_source_layer_id
                        and blocks > candidate_topk_blocks
                    ):
                        candidates = shard._gather_request_slice(
                            local.candidates,
                            req_start=req_start,
                            slice_start=slice_start,
                            slice_end=slice_end,
                            cols=committed,
                            dtype=torch.bool,
                            device=device,
                        )
                request_states.append(
                    replace(
                        local,
                        topk=topk,
                        candidates=candidates,
                        swa_floor=context - window if length > window else 0,
                        packed_rows=None,
                        packed_base_rows=0,
                        packed_source_layer=-1,
                        packed_picks=None,
                        packed_topk=None,
                        packed_q_pos=None,
                        packed_picks_meta=None,
                    )
                )
                req_start += length
            tail = replace(self, query_lengths=widths, shard=None)
            tail.request_state = tuple(request_states)
            return tail

        def selection(rows: torch.Tensor | None, width: int) -> torch.Tensor | None:
            if rows is None:
                return None
            if self.shard is None:
                return rows[-width:]
            if max(self.query_lengths) <= window:
                return self.shard.gather(rows)
            return self.shard.gather_tail(rows, window)

        tail = replace(self, query_lengths=widths, shard=None)
        tail.request_state = tuple(
            replace(
                local,
                topk=selection(local.topk, width),
                candidates=selection(local.candidates, width),
                swa_floor=context - window if length > window else 0,
                packed_rows=None,
                packed_base_rows=0,
                packed_source_layer=-1,
                packed_picks=None,
                packed_topk=None,
                packed_q_pos=None,
                packed_picks_meta=None,
            )
            for local, context, length, width in zip(
                self.request_state, self.context_lengths, self.query_lengths, widths, strict=True
            )
        )
        return tail

    def select_tail(self, rows: torch.Tensor, full_lengths: tuple[int, ...]) -> torch.Tensor:
        if len(full_lengths) == 1:
            return rows[-self.query_lengths[0] :]
        parts = rows.split(full_lengths)
        return torch.cat([part[-width:] for part, width in zip(parts, self.query_lengths, strict=True)])

    def pad_tail(self, rows: torch.Tensor, full_lengths: tuple[int, ...]) -> torch.Tensor:
        """Restore packed scheduler offsets for the selected target and draft context rows."""
        output = rows.new_zeros((sum(full_lengths), rows.shape[1]))
        for dst, src in zip(output.split(full_lengths), rows.split(self.query_lengths), strict=True):
            dst[-src.size(0) :].copy_(src)
        return output


def _cache_view(value: object, *, name: str, width: int, dtype: torch.dtype) -> torch.Tensor | None:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"DSV4.1 {name} must be a torch tensor")
    if not value.numel():
        return None
    if value.ndim == 4 and value.shape[2] == 1:
        value = value.squeeze(2)
    if value.ndim != 3 or value.shape[-1] != width or value.dtype != dtype or not value.is_contiguous():
        raise ValueError(f"DSV4.1 {name} must be contiguous [blocks, rows, {width}] {dtype} storage")
    return value


def _typed_table(metadata: object, block_type: int, requests: int, device: torch.device) -> torch.Tensor:
    if device.type != "cpu":
        device_block_table_for = getattr(metadata, "device_block_table_for", None)
        if callable(device_block_table_for):
            dev_table = device_block_table_for(block_type)
            if (
                isinstance(dev_table, torch.Tensor)
                and dev_table.device == device
                and dev_table.ndim == 2
                and dev_table.shape[0] == requests
                and dev_table.shape[1] > 0
                and dev_table.dtype in (torch.int32, torch.int64)
            ):
                if dev_table.dtype == torch.int32 and dev_table.is_contiguous():
                    return dev_table
                return dev_table.to(device=device, dtype=torch.int32, non_blocking=True).contiguous()
    block_table_for = getattr(metadata, "block_table_for", None)
    if not callable(block_table_for):
        raise TypeError("DSV4.1 requires the scheduler's typed block-table binding")
    table = block_table_for(block_type)
    if not isinstance(table, torch.Tensor) or table.ndim != 2 or table.shape[0] != requests:
        raise ValueError(f"DSV4.1 cache block type {block_type} needs one table row per request")
    if table.dtype not in (torch.int32, torch.int64) or not table.shape[1]:
        raise ValueError(f"DSV4.1 cache block type {block_type} needs a nonempty integer table")
    if table.device == device and table.dtype == torch.int32 and table.is_contiguous():
        return table
    return table.to(device=device, dtype=torch.int32, non_blocking=True).contiguous()


class DeepseekV41AttentionMetadataBuilder:
    metadata_type = DeepseekV41AttentionStep

    def __init__(
        self,
        layer_ratios: tuple[int, ...],
        sources: tuple[int, ...],
        head_dim: int,
        index_dim: int,
    ) -> None:
        self._layer_ratios = layer_ratios
        self._sources = frozenset(sources)
        self._head_dim = head_dim
        self._index_dim = index_dim
        if any(not 0 <= layer < len(layer_ratios) or layer_ratios[layer] not in (1, 2) for layer in sources):
            raise ValueError("DSV4.1 compressed cache sources must own a C1 or C2 layer")
        self._caches: tuple[Dsv41LayerCache, ...] = ()

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> DeepseekV41AttentionMetadataBuilder:
        config = merge_text_config(config)
        layer_count = int(config.get("n_layers", config.get("num_hidden_layers", 0)))
        ratios = tuple(int(ratio) for ratio in config.get("compress_ratios", ())) or (0,) * layer_count
        sources = tuple(int(layer) for layer in config.get("kv_source_layer_ids", ()))
        if layer_count <= 0 or len(ratios) < layer_count:
            raise ValueError("DSV4.1 cache metadata requires every target layer's compression ratio")
        return cls(
            ratios[:layer_count],
            sources,
            int(config["head_dim"]),
            int(config.get("index_head_dim", 128)),
        )

    def bind_kv_caches(self, caches: Sequence[object]) -> None:
        if len(caches) != len(self._layer_ratios):
            raise ValueError("DSV4.1 needs exactly one scheduler cache view per target layer")
        self._caches = tuple(self._bind_layer(layer, cache) for layer, cache in enumerate(caches))

    def _bind_layer(self, layer: int, cache: object) -> Dsv41LayerCache:
        if not isinstance(cache, tuple) or len(cache) != _NATIVE_CACHE_SLOT_COUNT:
            raise TypeError("DSV4.1 target requires the native 12-slot KV cache tuple")
        key, value, index, conv, ssm, swa, kv_state, score_state, index_kv_state, index_score_state, scale, tail = cache
        auxiliary = (value, conv, ssm, index_kv_state, index_score_state, scale, tail)
        if any(tensor is not None and (not isinstance(tensor, torch.Tensor) or tensor.numel()) for tensor in auxiliary):
            raise ValueError("Unexpected auxiliary cache in the eager DSV4.1 MUSA target layout")
        swa = _cache_view(swa, name="SWA", width=self._head_dim, dtype=torch.bfloat16)
        key = _cache_view(key, name="compressed key", width=self._head_dim, dtype=torch.bfloat16)
        index = _cache_view(index, name="compressed index", width=self._index_dim, dtype=torch.bfloat16)
        kv_state = _cache_view(kv_state, name="compressor KV state", width=self._head_dim, dtype=torch.float32)
        score_state = _cache_view(score_state, name="compressor score state", width=self._head_dim, dtype=torch.float32)
        if swa is None:
            raise ValueError(f"Missing SWA cache for DSV4.1 layer {layer}")
        if (key is not None, index is not None) != ((layer in self._sources,) * 2):
            raise ValueError(f"DSV4.1 layer {layer} has incorrect compressed cache ownership")
        has_pool_state = layer in self._sources and self._layer_ratios[layer] == 2
        if (kv_state is not None, score_state is not None) != (has_pool_state, has_pool_state):
            raise ValueError(f"DSV4.1 layer {layer} has incorrect ratio-2 compressor state")
        if (
            kv_state is not None
            and score_state is not None
            and (kv_state.shape[1] != 32 or score_state.shape != kv_state.shape)
        ):
            raise ValueError(f"DSV4.1 layer {layer} ratio-2 pooling requires matching 32-row state")
        return Dsv41LayerCache(swa, key, index, kv_state, score_state)

    def build(self, input_batch: InputBatch, metadata: object | None) -> DeepseekV41AttentionStep:
        if not self._caches:
            raise RuntimeError("Bind the DSV4.1 scheduler caches before target execution")
        if input_batch.is_dummy or not input_batch.num_reqs:
            raise NotImplementedError("DSV4.1 eager target does not execute padding-only DP requests")
        device = input_batch.input_ids.device
        if any(cache.swa.device != device for cache in self._caches):
            raise ValueError("DSV4.1 target inputs and cache must share a device")
        query_lengths = input_batch.num_scheduled_tokens
        context_lengths = tuple(
            computed + query for computed, query in zip(input_batch.num_computed_tokens, query_lengths, strict=True)
        )
        host_context = tuple(getattr(metadata, "kv_seq_lens_host_values", ()) or ())
        if host_context and host_context != context_lengths:
            raise ValueError("DSV4.1 packed request lengths disagree with the scheduler KV lengths")
        swa_table = _typed_table(metadata, _SWA, input_batch.num_reqs, device)
        compressed_tables = {
            ratio: _typed_table(metadata, _COMPRESSED_BLOCK_TYPE[ratio], input_batch.num_reqs, device)
            for ratio in {self._layer_ratios[layer] for layer in self._sources}
        }
        is_spec_verify = bool(getattr(metadata, "is_spec_verify", False))
        verify = None
        tree = None
        request_ids = getattr(metadata, "spec_verify_request_ids", ())
        if bool(getattr(metadata, "dsv41_tree_verify", False)):
            if not is_spec_verify:
                raise ValueError("DSV4.1 tree validation requires grouped verify metadata")
            tree = Dsv41TreeVerify(request_ids, input_batch.positions, input_batch.num_computed_tokens, query_lengths)
        elif is_spec_verify:
            # Linear verify always uses consecutive logical positions.
            positions = input_batch.positions
            if positions.ndim == 2:
                positions = positions[0]
            expected = [
                pos
                for query, total in zip(query_lengths, context_lengths, strict=True)
                for pos in range(total - query, total)
            ]
            if not torch.equal(positions, positions.new_tensor(expected)):
                raise NotImplementedError("DSV4.1 eager verify requires consecutive positions per request")
            verify = Dsv41VerifyCacheJournal(request_ids, query_lengths)
        return self.metadata_type(
            self._caches,
            swa_table,
            compressed_tables,
            query_lengths,
            context_lengths,
            is_spec_verify=is_spec_verify,
            engram_lookback_token_ids=getattr(metadata, "engram_lookback_token_ids", None),
            engram_lookback_positions=getattr(metadata, "engram_lookback_positions", None),
            engram_history=tuple(getattr(metadata, "engram_history", ()) or ()),
            verify=verify,
            tree=tree,
            cache_only_prefill=bool(getattr(metadata, "dsv41_cache_only_prefill", False)),
            selected_token_idxes=getattr(metadata, "selected_token_idxes", None),
            sampling=input_batch.sampling,
            is_graph_warmup=bool(getattr(metadata, "is_graph_warmup", False)),
        )
