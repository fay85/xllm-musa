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

"""JoyOV2 transformer (T2VA triple-stream Expert-Chosen MoE DiT).

Port of ``xllm/models/dit/transformers/transformer_joyo_v2.h``. The 200B
checkpoint cannot fit on a single device. Embeddings and dense FFNs retain
the C++ ``dit_tp`` shards. Attention uses ``dit_sp`` for Ulysses or USP.
SP refiner outputs are redistributed directly to sample-major mix shards.
The final mix output stays SP-sharded through the token-wise output heads;
only projected velocities are gathered. Routed experts use ``dit_ep``; expert
matrices and shared experts use ``dit_moe_tp`` within each CFG cohort. SP and
EP must have
identical ordered members for EP ReduceScatter to return SP shards. With
``--sp_mode=ulysses{U}ring{R}`` (for example ``ulysses16ring2``,
``ulysses16ring3``, or ``ulysses8ring2``), attention is Ulysses-U plus an
R-rank KV ring, and SP size must equal U*R. ``ulysses16ring1`` is Ulysses-16.
``ulysses16ring2``/``ulysses16ring3`` keep host-local Ulysses-16 on SP32/SP48.
``ulysses8ring2`` is Ulysses-8 plus a 2-rank KV ring on SP16. The in-process
text encoder runs only on host A (ranks 0-15); host B receives packed prompt
embeds over the R2 pair. MoE still ranks tokens on the full sequence so
Expert-Chosen selection matches SP16; only the selected hidden states stay
on the host that owns them and dispatch over that host's local EP. Experts
are replicated across hosts. With
rolling load, Audio Refiner stays on device while Text, Noise and Mix blocks
stream from pinned host storage into reusable slots.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python import kernels
from xllm.python.distributed import collectives
from xllm.python.models.dit.dit_component_base import DiTComponentBase, prefixed, require_loaded
from xllm.python.models.dit.transformers.common import RMSNorm
from xllm.python.models.dit.transformers.joyo_rolling_weights import JoyORollingWeights
from xllm.python.models.dit.transformers.joyo_sp_layout import JoyoSPLayout
from xllm.python.models.dit.transformers.joyo_sp_output_layout import JoyoSPOutputLayout
from xllm.python.models.dit.transformers.joyo_usp import (
    USP_R_GROUP,
    USP_U_GROUP,
    init_usp_process_groups,
    is_cross_host_usp,
    is_ulysses_mode,
    is_usp_mode,
    launch_ring_kv_gather,
    pack_ring_kv,
    parse_named_sp_mode,
    parse_usp_mode,
    ring_all_gather_kv,
    ring_kv_views,
    ring_side_stream,
    run_usp_ring_laser,
    usp_ring_p2p_enabled,
)
from xllm.python.npu_streams import gate_stream
from xllm.python.parallel import SequenceParallelMixin
from xllm.python.platform import current_platform

_LASER_MIN_SEQ_FLOOR = 2048
_DEFAULT_LASER_MIN_ROWS = 8192
_ATTENTION_BACKEND_LOGGED = False


def resolve_attention_backend(name: str | None = None) -> str:
    """Return ``laser_auto`` or ``fa_tnd``.

    Unset or empty keeps the production default ``laser_auto``. ``fa`` is an
    alias of ``fa_tnd``.
    """
    raw = "laser_auto" if name is None else name
    backend = raw.strip().lower()
    if backend in ("", "laser_auto"):
        return "laser_auto"
    if backend in ("fa", "fa_tnd"):
        return "fa_tnd"
    raise ValueError(f"Unsupported JoyOV2 attention backend {raw!r}; use laser_auto, fa, or fa_tnd")


def resolve_laser_min_rows(value: int | str | None = None) -> int:
    """Laser/FA cutoff in tokens (default 8192, floor 2048)."""
    raw = _DEFAULT_LASER_MIN_ROWS if value is None else value
    try:
        rows = int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"dit_laser_min_seq_len must be an integer, got {raw!r}") from exc
    if rows < _LASER_MIN_SEQ_FLOOR:
        raise ValueError(f"dit_laser_min_seq_len must be >= {_LASER_MIN_SEQ_FLOOR}, got {rows}")
    return rows


def _log_attention_backend_once(backend: str, min_rows: int) -> None:
    global _ATTENTION_BACKEND_LOGGED
    if _ATTENTION_BACKEND_LOGGED:
        return
    _ATTENTION_BACKEND_LOGGED = True
    logger.info("JoyOV2 attention backend=%s laser_min_rows=%s", backend, min_rows)


@lru_cache(maxsize=1)
def _ascend_a3() -> bool:
    """JoyO Laser-BSND only: true on Ascend A3.

    Does not alter ``Platform.get_ascend_soc_generation`` (chip-name policy for
    the rest of xLLM). When ``npu-smi`` only prints generic ``Ascend910``, use
    ``torch.npu.get_soc_version`` via the existing version helpers.
    """
    version = current_platform.get_ascend_soc_version()
    from_version = current_platform.get_ascend_soc_generation_from_version(version)
    if from_version is not None:
        return from_version == "a3"
    return current_platform.get_ascend_soc_generation() == "a3"


# Named process groups bridged by the C++ shell (see py_dit_model.cpp).
TP_GROUP = "dit_tp"
EP_GROUP = "dit_ep"
MOE_TP_GROUP = "dit_moe_tp"
SP_GROUP = "dit_sp"
_HAS_TRITON = find_spec("triton") is not None
_SHARED_EXPERT_STREAMS = threading.local()
_MOE_PREP_STREAMS = threading.local()
_EC_BF16_BLOCK = 16
# XLLM_JOYO_QKV_ALLTOALL=1 folds the Ulysses head all-to-all that follows the fused QKV frontend
# into the operator (xllm-ops QkvProjectionRmsnormRopeGateAlltoall).
_QKV_ALLTOALL_ENABLED = os.environ.get("XLLM_JOYO_QKV_ALLTOALL", "0") == "1"
_QKV_ALLTOALL_WORLD_SIZES = (2, 4, 8, 16)
# HCCL name, session number and number of calls so far of the sequence-parallel groups whose QKV
# all-to-all runs inside the operator, keyed by (group, device).
_QKV_ALLTOALL_DOMAINS: dict[tuple[str, str], tuple[str, int, int]] = {}


def _qkv_alltoall_domain(sp_group: str | None, device: torch.device | None) -> bool:
    """Bring the group's communicator up for the fused QKV all-to-all; whether it can serve it.

    The operator exchanges its data through the communicator's HCCL window, which the communicator
    offers only after its first collective, and labels its handshakes with a per-process number.
    One broadcast hands that number to every rank of the group and is that first collective.
    """
    if sp_group is None or device is None or device.type != "npu":
        return False
    hcom = collectives.named_group_hccl_name(sp_group, device)
    if hcom is None:
        return False
    session = torch.empty(1, dtype=torch.int64, device=device)
    if collectives.named_group_rank(sp_group, device) == 0:
        session.random_(1, 65536)
    collectives.broadcast_(session, 0, sp_group)
    _QKV_ALLTOALL_DOMAINS[(sp_group, str(device))] = (hcom, int(session.item()), 0)
    return True


def _qkv_alltoall_tag(sp_group: str | None, device: torch.device) -> tuple[str, int]:
    """Communicator name and handshake label of the group's next fused QKV all-to-all.

    The label is the session number in its low 16 bits with the number of earlier calls, wrapped
    to 15 bits, above them. Every rank issues the same sequence of calls, so the labels agree, and
    they differ from one call to the next, so a token that the previous call left in the recycled
    window is never taken for the current one.
    """
    key = (str(sp_group), str(device))
    hcom, session, calls = _QKV_ALLTOALL_DOMAINS[key]
    _QKV_ALLTOALL_DOMAINS[key] = (hcom, session, (calls + 1) & 0x7FFF)
    return hcom, session | (calls << 16)


# XLLM_JOYO_ATTN_TAIL_FUSION=1 folds the tail of a modulated block's attention into one operator
# (xllm-ops AlltoallGateMatmulRmsnormGateAdd): the Ulysses all-to-all of the attention output, the
# per-head gate, the to_out projection and the two norms that follow them in the block, which makes
# the block's h and ffn_in outputs of the same call.
_ATTN_TAIL_FUSION_ENABLED = os.environ.get("XLLM_JOYO_ATTN_TAIL_FUSION", "0") == "1"
_ATTN_TAIL_WORLD_SIZES = (2, 4, 8, 16)
# HCCL names of the sequence-parallel groups whose attention tails run inside the operator.
_ATTN_TAIL_HCOMS: dict[tuple[str, str], str | None] = {}
# The operator's three outputs (y, h, ffn_in), one shared slot each: layers run one after another
# on one stream and each tail's h and ffn_in are consumed (FFN, residual add) before the next
# layer's tail rewrites them. A slot per layer would pin about 50 x 3 x [s, hidden] bf16, more
# than 9 GB at SP16 shapes.
_ATTN_TAIL_BUFS: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
# One log line per process for the first fused tail and for the first call that had to do without.
_ATTN_TAIL_LOGGED = False
_ATTN_TAIL_UNSUPPORTED_LOGGED = False


def _attn_tail_unsupported() -> None:
    """Report once that a block asked for the fused tail and the call could not use it."""
    global _ATTN_TAIL_UNSUPPORTED_LOGGED
    if not _ATTN_TAIL_UNSUPPORTED_LOGGED:
        _ATTN_TAIL_UNSUPPORTED_LOGGED = True
        logger.warning("joyo_v2: the fused attention tail is enabled but this call cannot use it; using the existing path")


class AttnTailNorm(NamedTuple):
    """The norms that follow the attention in a modulated block, for the fused attention tail.

    ``residual`` is the block input [B, S, H]; the tables are [N, H] with the row of each token
    selected by ``ids`` [S]; ``eps`` is the epsilon of both norms.
    """

    residual: torch.Tensor
    norm_weight: torch.Tensor
    gate_table: torch.Tensor
    next_weight: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor
    ids: torch.Tensor
    eps: float


def _attn_tail_hcom(sp_group: str, device: torch.device) -> str | None:
    """HCCL name of the sequence-parallel group's communicator, resolved once per process."""
    key = (sp_group, str(device))
    if key not in _ATTN_TAIL_HCOMS:
        _ATTN_TAIL_HCOMS[key] = collectives.named_group_hccl_name(sp_group, device)
    return _ATTN_TAIL_HCOMS[key]


def _attn_tail_bufs(
    shape: tuple[int, int], dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The shared y, h and ffn_in buffers of the fused attention tail for one row count."""
    key = (shape, dtype, device)
    bufs = _ATTN_TAIL_BUFS.get(key)
    if bufs is None:
        # Keep only the latest live shape: a slot of another sequence length would stay pinned.
        _ATTN_TAIL_BUFS.clear()
        bufs = tuple(torch.empty(shape, dtype=dtype, device=device) for _ in range(3))
        _ATTN_TAIL_BUFS[key] = bufs
    return bufs


def _moe_side_stream(device: torch.device, pool: threading.local) -> torch.Stream:
    streams = getattr(pool, "by_device", None)
    if streams is None:
        streams = pool.by_device = {}
    if device not in streams:
        streams[device] = torch.npu.Stream(device=device)
    return streams[device]


def _shared_expert_stream(device: torch.device) -> torch.Stream:
    return _moe_side_stream(device, _SHARED_EXPERT_STREAMS)


def _transpose_expert_buckets(counts: torch.Tensor, rows: int) -> torch.Tensor:
    """Gather contiguous buckets in transposed order, retaining order within each bucket."""
    old_ends = counts.flatten().cumsum(0).view_as(counts)
    transposed = counts.T.contiguous().flatten()
    shift = old_ends.T.contiguous().flatten() - transposed.cumsum(0)
    return torch.arange(rows, device=counts.device) + torch.repeat_interleave(shift, transposed, output_size=rows)


# (cos, sin), each [1, S, head_dim // 2].
RopeInput = tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
ReshardMode = Literal["none", "ulysses", "usp"]


class RopeMeta(NamedTuple):
    """Per-stream rope metadata (seqlens [n], position_id [3, S])."""

    # Request-level lengths use int64 for token-to-sample indexing.
    seqlens: torch.Tensor
    position_id: torch.Tensor
    # Reuse builder lengths; None supports manually constructed metadata.
    lens: tuple[int, ...] | None = None


class PackedRopeMeta(NamedTuple):
    """Rope metadata for the packed T2VA forward (C++ JoyOV2PackedRopeMeta)."""

    text: RopeMeta
    pixel: RopeMeta | None
    audio: RopeMeta | None
    mix: RopeMeta


class ECFusedMeta(NamedTuple):
    segment_ids: torch.Tensor
    starts: torch.Tensor
    ends: torch.Tensor
    sqrt_count: torch.Tensor


@dataclass
class _MegaMoEECRequest:
    """Per-request routing state, invalidated when the native window closes."""

    lengths: tuple[int, ...]
    world_size: int
    rank: int
    top_p: float
    scale: float
    active: bool = True


def _validate_mega_moe_ec_topology(identities: list[list[int]], ep: int) -> None:
    pods, servers, devices, physical, hosts = zip(*identities)
    if min(pods + servers + devices) < 0:
        # Fail closed if a standalone host cannot be positively identified.
        same_host = hosts[0] and len(set(hosts)) == 1
        consistent = all(len(set(values) - {-1}) <= 1 for values in (pods, servers))
        if same_host and consistent and min(physical) >= 0 and len(set(physical)) == len(physical):
            return
        topology = dict(enumerate(zip(pods, servers, devices, physical)))
        raise RuntimeError(f"Invalid MegaMoE EC topology by rank (pod, server, device, physical): {topology}")
    if len(set(pods)) != 1:
        raise RuntimeError(f"MegaMoE EC requires one valid SuperPod, got {pods}")
    if len(set(zip(servers, devices))) != len(identities):
        raise RuntimeError(f"MegaMoE EC ranks share a physical NPU: {list(zip(servers, devices))}")
    if any(len(set(servers[i : i + ep])) != 1 for i in range(0, len(servers), ep)):
        raise RuntimeError(f"Each contiguous MegaMoE EC replica must be host-local, got servers {servers}")


class ECRoutingMeta(NamedTuple):
    """Request-level columns and sample offsets shared by the EC layers."""

    sample_offsets: torch.Tensor
    kept_columns: torch.Tensor
    fused: ECFusedMeta | None
    mega_moe_ec: _MegaMoEECRequest | None = None


@dataclass(frozen=True)
class AttentionMeta:
    """Per-stream metadata shared by RoPE and attention.

    ``lengths`` is the single source of truth for real per-sample lengths.
    ``sample_ids`` maps each real token to its sample, and ``sp_size`` is the
    effective sequence-parallel width. ``cu_seqlens`` includes SP padding as
    a trailing pseudo-sample for attention.
    """

    lengths: tuple[int, ...]
    position_id: torch.Tensor
    sp_size: int
    sample_ids: torch.Tensor
    cu_seqlens: torch.Tensor
    # Host boundaries of actual samples. SP padding is transport-only.
    cu_host: tuple[int, ...]
    freqs: torch.Tensor | None = None
    ec_routing: ECRoutingMeta | None = None

    @classmethod
    def from_rope_meta(
        cls,
        rope_meta: RopeMeta,
        sp_size: int = 1,
        freqs: torch.Tensor | None = None,
        *,
        ec_top_p: float | None = None,
        routing_pack: bool = False,
        single_segment_ec: bool = False,
    ) -> AttentionMeta:
        """Build attention metadata from the stream's rope metadata."""
        if sp_size < 1:
            raise ValueError(f"sp_size must be positive, got {sp_size}")
        lengths = rope_meta.lens
        if lengths is None:
            lengths = tuple(int(v) for v in rope_meta.seqlens.detach().to("cpu", torch.int64).tolist())
        if not lengths:
            raise ValueError("attention metadata requires at least one sequence")

        total_length = sum(lengths)
        if tuple(rope_meta.position_id.shape) != (3, total_length):
            raise ValueError(
                f"position_id shape {tuple(rope_meta.position_id.shape)} does not match 3 x {total_length} tokens"
            )
        sample_ids = torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int64, device=rope_meta.seqlens.device),
            rope_meta.seqlens.to(torch.int64),
            output_size=total_length,
        )
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        real_bounds = tuple(bounds)
        padding = (-total_length) % sp_size
        if padding:
            bounds.append(total_length + padding)
        cu_seqlens = torch.tensor(bounds, dtype=torch.int32, device=rope_meta.seqlens.device)
        return cls(
            lengths=lengths,
            position_id=rope_meta.position_id,
            sp_size=sp_size,
            sample_ids=sample_ids,
            cu_seqlens=cu_seqlens,
            cu_host=real_bounds,
            freqs=freqs,
            ec_routing=_build_ec_routing_meta(
                lengths,
                sample_ids,
                ec_top_p,
                with_fusion=(routing_pack and len(lengths) == 2) or (single_segment_ec and len(lengths) == 1),
            )
            if ec_top_p is not None and (len(lengths) > 1 or single_segment_ec)
            else None,
        )

    @property
    def valid_length(self) -> int:
        """Number of real tokens before SP padding."""
        return sum(self.lengths)


class PackedAttentionMeta(NamedTuple):
    """Attention metadata for each packed T2VA stream."""

    text: AttentionMeta
    pixel: AttentionMeta
    audio: AttentionMeta | None
    mix: AttentionMeta


# Short text/audio refiners are weight-bandwidth bound and, under USP,
# trigger 8192-row Ring KV padding plus host syncs. Running them locally
# (sp_size=1, replicated) removes all refiner collectives and lets
# JoyoSPLayout copy their rows into mix shards with zero communication.
_LOCAL_REFINER_MAX_TOKENS = 4096


def _local_refiner_meta(meta: AttentionMeta) -> AttentionMeta:
    """Return an unsharded (sp_size=1) view of ``meta`` for short refiners."""
    if meta.sp_size == 1:
        return meta
    return replace(
        meta,
        sp_size=1,
        cu_seqlens=meta.cu_seqlens[: len(meta.lengths) + 1],
    )


def _first_cfg_refiner_meta(meta: AttentionMeta) -> AttentionMeta | None:
    """Build the single-latent view used by CFG-invariant video/audio refiners."""
    lengths = meta.lengths
    if len(lengths) != 2 or lengths[0] != lengths[1]:
        return None
    length = lengths[0]
    bounds = [0, length]
    padding = (-length) % meta.sp_size
    if padding:
        bounds.append(length + padding)
    return AttentionMeta(
        lengths=(length,),
        position_id=meta.position_id[:, :length],
        sp_size=meta.sp_size,
        sample_ids=meta.sample_ids[:length],
        cu_seqlens=meta.cu_seqlens.new_tensor(bounds),
        cu_host=(0, length),
        freqs=meta.freqs[:length] if meta.freqs is not None else None,
    )


def tp_group_size(device: torch.device | str | None) -> int:
    if device is None:
        return 1
    return collectives.named_group_size(TP_GROUP, device)


def tp_group_rank(device: torch.device | str | None) -> int:
    if device is None:
        return 0
    return collectives.named_group_rank(TP_GROUP, device)


def _group_size_rank(group: torch.distributed.ProcessGroup | None) -> tuple[int, int]:
    """Size and rank of a process group. An unregistered group is size 1, rank 0."""
    if group is None:
        return 1, 0
    return group.size(), group.rank()


def _rectangular_kv(reshard_mode: ReshardMode) -> bool:
    """True when Q is a sequence shard and KV is the full packed sequence."""
    return reshard_mode == "usp"


def _shard_column(weight: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """[out, in] full weight -> this rank's contiguous output slice."""
    return weight.chunk(world, dim=0)[rank]


def _shard_row(weight: torch.Tensor, rank: int, world: int) -> torch.Tensor:
    """[out, in] full weight -> this rank's input-dim slice."""
    return weight.chunk(world, dim=1)[rank]


def _shard_sections(
    weight: torch.Tensor,
    sections: list[int],
    rank: int,
    world: int,
) -> torch.Tensor:
    """Shard each packed output section independently, then concatenate.

    Mirrors ``ColumnParallelLinear::load_state_dict(shard_tensor_count=N)``:
    a packed [gate|up] (or [Q|KV|gate]) weight is N logical tensors, each
    column-sharded on its own, NOT one flat split of the packed dim.
    """
    parts: list[torch.Tensor] = []
    start = 0
    for size in sections:
        parts.append(weight[start : start + size].chunk(world, dim=0)[rank])
        start += size
    return torch.cat(parts, dim=0)


def _load_norm_weight(norm: RMSNorm, state_dicts: list, name: str = "weight") -> None:
    """RMSNorm has no load_weights; fetch its single weight directly."""
    for state_dict in state_dicts:
        if state_dict.has(name):
            norm.weight.data.copy_(state_dict.get_tensor(name))
            return
    raise RuntimeError(f"weights are not loaded for {type(norm).__name__}: ['{name}']")


class ColumnParallelLinear(nn.Module):
    """Column-sharded Linear with optional output all-gather.

    Python counterpart of ``layer::ColumnParallelLinear`` for the shapes the
    JoyOV2 model uses (no bias except on the embedders / out projections).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gather_output: bool = True,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        if out_features % tp_size:
            raise ValueError(f"ColumnParallelLinear out_features {out_features} not divisible by tp_size {tp_size}")
        self.tp_size = tp_size
        self.gather_output = gather_output and tp_size > 1
        self.linear = nn.Linear(in_features, out_features // tp_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        if self.gather_output:
            y = collectives.all_gather(y, -1, self.tp_size, TP_GROUP)
        return y

    def load_full(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        names = ["weight"] + (["bias"] if self.linear.bias is not None else [])
        loaded = {name: False for name in names}
        for state_dict in state_dicts:
            for name in names:
                full = f"{prefix}.{name}"
                if not loaded[name] and state_dict.has(full):
                    tensor = state_dict.get_tensor(full)
                    if name == "weight":
                        self.linear.weight.data.copy_(_shard_column(tensor, rank, world))
                    else:
                        self.linear.bias.data.copy_(tensor.chunk(world, dim=0)[rank])
                    loaded[name] = True
        require_loaded(loaded, prefix)


class MergedColumnParallelLinear(nn.Module):
    """Packed column-parallel Linear whose output is several logical sections.

    The local weight is the per-rank concatenation of each section's slice
    (e.g. [Q|KV|gate] with sizes [q_dim, kv_dim, gate_dim]). No gather: the
    caller consumes the local shard directly (attention / shared experts).
    """

    def __init__(
        self,
        in_features: int,
        sections: list[int],
        bias: bool = False,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        for section in sections:
            if section % tp_size:
                raise ValueError(f"MergedColumnParallelLinear section {section} not divisible by tp_size {tp_size}")
        self.sections = list(sections)
        self.tp_size = tp_size
        self.linear = nn.Linear(in_features, sum(section // tp_size for section in sections), bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)

    def load_full(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        names = ["weight"] + (["bias"] if self.linear.bias is not None else [])
        loaded = {name: False for name in names}
        for state_dict in state_dicts:
            for name in names:
                full = f"{prefix}.{name}"
                if not loaded[name] and state_dict.has(full):
                    tensor = state_dict.get_tensor(full)
                    if name == "weight":
                        self.linear.weight.data.copy_(_shard_sections(tensor, self.sections, rank, world))
                    else:
                        self.linear.bias.data.copy_(
                            _shard_sections(tensor.unsqueeze(0), self.sections, rank, world).squeeze(0)
                        )
                    loaded[name] = True
        require_loaded(loaded, prefix)


class RowParallelLinear(nn.Module):
    """Row-sharded Linear over a parallelized input with result reduction."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        if in_features % tp_size:
            raise ValueError(f"RowParallelLinear in_features {in_features} not divisible by tp_size {tp_size}")
        self.tp_size = tp_size
        self.linear = nn.Linear(in_features // tp_size, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.linear(x)
        if self.tp_size > 1:
            collectives.all_reduce_(y, TP_GROUP)
        return y

    def load_full(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        names = ["weight"] + (["bias"] if self.linear.bias is not None else [])
        loaded = {name: False for name in names}
        for state_dict in state_dicts:
            for name in names:
                full = f"{prefix}.{name}"
                if not loaded[name] and state_dict.has(full):
                    tensor = state_dict.get_tensor(full)
                    if name == "weight":
                        self.linear.weight.data.copy_(_shard_row(tensor, rank, world))
                    else:
                        # Row-parallel bias is replicated (added after the
                        # reduction on every rank).
                        self.linear.bias.data.copy_(tensor)
                    loaded[name] = True
        require_loaded(loaded, prefix)


def apply_rotary_neox(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """NeoX RoPE; x: [B,S,H,D], cos/sin: [S,D/2]."""
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(2)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(2)
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


def _build_rope_tables(freqs: torch.Tensor, dtype: torch.dtype) -> RopeInput:
    """Split packed RoPE into contiguous [1, S, head_dim // 2] cos/sin tables."""
    cos, sin = freqs.chunk(2, dim=-1)
    return (
        cos.unsqueeze(0).to(dtype).contiguous(),
        sin.unsqueeze(0).to(dtype).contiguous(),
    )


def sdpa_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor | tuple[int, ...],
    enable_gqa: bool = False,
    query_offset: int = 0,
) -> torch.Tensor:
    """Per-sample SDPA over packed [sample0|sample1|...] (SGLang _sdpa_varlen).

    Full-sequence SDPA would let CFG pos/neg attend across samples and
    collapse generation into noise. q/k/v: [B=1, H, S, D]; K/V may keep
    fewer GQA heads when enable_gqa is set.
    """
    if q.size(0) != 1:
        raise ValueError(f"sdpa_varlen expects batch 1, got {q.size(0)}")
    # Tensor input supports direct callers; model execution uses host bounds.
    bounds = cu_seqlens if isinstance(cu_seqlens, tuple) else cu_seqlens.to("cpu", torch.int64).tolist()
    outs = []
    for i, (start, end) in enumerate(zip(bounds, bounds[1:])):
        if end <= start:
            raise ValueError(f"sdpa_varlen empty sample {i}: [{start}, {end})")
        query_start = max(start, query_offset) - query_offset
        query_end = min(end, query_offset + q.size(2)) - query_offset
        if query_start < query_end:
            outs.append(
                F.scaled_dot_product_attention(
                    q[:, :, query_start:query_end],
                    k[:, :, start:end],
                    v[:, :, start:end],
                    enable_gqa=enable_gqa,
                )
            )
    tail = min(q.size(2), max(0, query_offset + q.size(2) - bounds[-1]))
    if tail:
        outs.append(q.new_zeros((q.size(0), q.size(1), tail, q.size(3))))
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)


def build_packed_attention_meta(
    rope_meta: PackedRopeMeta,
    sp_size: int,
    compute_freqs: Callable[[torch.Tensor], torch.Tensor],
    *,
    ec_top_p: float | None = None,
    cfg_parallel: bool = False,
    single_segment_ec: bool = False,
    sp_mode: str = "ulysses",
    routing_pack: bool = False,
) -> PackedAttentionMeta:
    """Build metadata and RoPE tables once per request."""
    if rope_meta.pixel is None:
        raise ValueError("pixel rope metadata is required")

    device = rope_meta.mix.seqlens.device
    # cfg-parallel and no-CFG / DMD requests both have one mix segment.
    # Cross-host USP gathers gate scores on all SP ranks, so the fused
    # owner-window kernels see the same full sequence as EP == SP.
    topology = parse_usp_mode(sp_mode)
    host_local_ep = topology is not None and topology.cross_host and sp_size == topology.sp_size
    cache_single_segment_ec = (
        (cfg_parallel or single_segment_ec)
        and device.type == "npu"
        and ((sp_size in (8, 16) and collectives.named_group_size(EP_GROUP, device) == sp_size) or host_local_ep)
        and routing_pack
    )
    return PackedAttentionMeta(
        text=AttentionMeta.from_rope_meta(rope_meta.text, sp_size, freqs=compute_freqs(rope_meta.text.position_id)),
        pixel=AttentionMeta.from_rope_meta(rope_meta.pixel, sp_size, freqs=compute_freqs(rope_meta.pixel.position_id)),
        audio=(
            AttentionMeta.from_rope_meta(rope_meta.audio, sp_size, freqs=compute_freqs(rope_meta.audio.position_id))
            if rope_meta.audio is not None
            else None
        ),
        mix=AttentionMeta.from_rope_meta(
            rope_meta.mix,
            sp_size,
            freqs=compute_freqs(rope_meta.mix.position_id),
            ec_top_p=ec_top_p,
            routing_pack=routing_pack,
            single_segment_ec=cache_single_segment_ec,
        ),
    )


def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps.to(torch.float32).unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class JoyOV2Modulate(nn.Module):
    """Add the modulation table and split into factor [N, H] tensors."""

    def __init__(self, hidden_size: int, factor: int = 6) -> None:
        super().__init__()
        self.factor = factor
        self.hidden_size = hidden_size
        # The transformer casts this parameter to the model dtype.
        self.modulate_table = nn.Parameter(
            torch.zeros(1, factor * hidden_size),
            requires_grad=False,
        )

    def forward(self, timestep_emb: torch.Tensor) -> list[torch.Tensor]:
        fused = (self.modulate_table + timestep_emb).view(-1, self.factor, self.hidden_size)
        return list(fused.unbind(dim=1))

    def load_weights(self, state_dicts: list) -> None:
        loaded = False
        for state_dict in state_dicts:
            if state_dict.has("modulate_table"):
                self.modulate_table.data.copy_(state_dict.get_tensor("modulate_table"))
                loaded = True
        if not loaded:
            raise RuntimeError("weight is not loaded for modulate_table")


def _swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    if gate_up.device.type == "npu":
        return kernels.silu_and_mul(gate_up)
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


class JoyOV2DenseFFN(nn.Module):
    """SwiGLU FFN with TP-sharded w1 (packed [gate|up]) and w2."""

    def __init__(
        self,
        hidden_size: int,
        ffn_hidden_size: int,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        if ffn_hidden_size % tp_size:
            raise ValueError(f"ffn_hidden_size {ffn_hidden_size} not divisible by tp_size {tp_size}")
        local = ffn_hidden_size // tp_size
        self.w1 = nn.Linear(hidden_size, 2 * local, bias=False)
        self.w2 = nn.Linear(local, hidden_size, bias=False)
        self.tp_size = tp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.w1(x)  # [B,S,2F/tp]: gate half then up half
        y = self.w2(_swiglu(gate_up))
        if self.tp_size > 1:
            collectives.all_reduce_(y, TP_GROUP)
        return y

    def load_weights(self, state_dicts: list, rank: int, world: int) -> None:
        loaded = {"w1.weight": False, "w2.weight": False}
        for state_dict in state_dicts:
            if not loaded["w1.weight"] and state_dict.has("w1.weight"):
                # Checkpoint packs [gate|up]; TP shards each half independently.
                ffn = self.w2.in_features * world
                self.w1.weight.data.copy_(_shard_sections(state_dict.get_tensor("w1.weight"), [ffn, ffn], rank, world))
                loaded["w1.weight"] = True
            if not loaded["w2.weight"] and state_dict.has("w2.weight"):
                self.w2.weight.data.copy_(_shard_row(state_dict.get_tensor("w2.weight"), rank, world))
                loaded["w2.weight"] = True
        require_loaded(loaded, type(self).__name__)


class JoyOV2MoEFeedForward(nn.Module):
    """Expert-Chosen MoE + sigmoid-gated shared expert.

    Routed experts are split across ``dit_ep``. Each routed expert matrix and
    the shared expert are sharded across ``dit_moe_tp``.

    ``tp == 1`` and ``moe_tp == 1`` keep every expert matrix whole and follow the
    SP token path: gather on ``dit_sp``, then ReduceScatter on ``dit_ep`` when
    ``ep == sp``, or scatter on ``dit_sp`` when ``ep == 1``. Cross-host USP
    keeps expert matrices whole, ranks tokens on the full SP sequence, and
    dispatches only inside the host EP group. Experts are replicated across
    hosts. Any other topology requires ``ep == sp`` and ``moe_tp == tp`` so
    each MoE TP group stays on one SP token shard.
    """

    def __init__(
        self,
        hidden_size: int,
        moe_hidden_size: int,
        num_experts: int,
        top_p: float,
        share_expert_dim: int,
        routed_scaling_factor: float,
        ep_group: torch.distributed.ProcessGroup | None = None,
        moe_tp_group: torch.distributed.ProcessGroup | None = None,
        use_npu_ops: bool = False,
        expert_weight_nz: bool = False,
        routing_pack: bool = False,
        ep_group_name: str = EP_GROUP,
        host_local_ep: bool = False,
        overlap_dispatch: bool = False,
        mega_moe_ec_ep: int = 0,
    ) -> None:
        super().__init__()
        ep_size, ep_rank = _group_size_rank(ep_group)
        moe_tp_size, moe_tp_rank = _group_size_rank(moe_tp_group)
        if mega_moe_ec_ep:
            # Each contiguous EDP replica loads the same expert shards.
            ep_size, ep_rank = mega_moe_ec_ep, ep_rank % mega_moe_ec_ep
        if num_experts % ep_size:
            raise ValueError(f"num_experts {num_experts} not divisible by ep_size {ep_size}")
        if moe_hidden_size % moe_tp_size:
            raise ValueError(f"moe_hidden_size {moe_hidden_size} not divisible by moe_tp_size {moe_tp_size}")
        if share_expert_dim % moe_tp_size:
            raise ValueError(f"share_expert_dim {share_expert_dim} not divisible by moe_tp_size {moe_tp_size}")
        self.hidden_size = hidden_size
        self.moe_hidden_size = moe_hidden_size
        self.num_experts = num_experts
        self.num_local_experts = num_experts // ep_size
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.moe_tp_size = moe_tp_size
        self.moe_tp_rank = moe_tp_rank
        self.local_moe_hidden = moe_hidden_size // moe_tp_size
        self.top_p = top_p
        self.share_expert_dim = share_expert_dim
        self.routed_scaling_factor = routed_scaling_factor
        self.ep_group_name = ep_group_name
        self._host_local_ep = host_local_ep
        self._expert_weight_nz = expert_weight_nz
        self._overlap_dispatch = overlap_dispatch
        self.use_mega_moe_ec = bool(mega_moe_ec_ep)
        if self.use_mega_moe_ec:
            self._mega_moe_ec_rolling = False

        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        # Diffusers layout: experts.w1 [E, 2*H_moe, H] / experts.w2 [E, H, H_moe].
        self.experts_w1 = nn.Parameter(
            torch.empty(self.num_local_experts, self.local_moe_hidden * 2, hidden_size),
            requires_grad=False,
        )
        self.experts_w2 = nn.Parameter(
            torch.empty(self.num_local_experts, hidden_size, self.local_moe_hidden),
            requires_grad=False,
        )
        self._expert_w1 = None if self._expert_weight_nz else self.experts_w1.transpose(1, 2)
        self._expert_w2 = None if self._expert_weight_nz else self.experts_w2.transpose(1, 2)
        self._use_routing_pack = (host_local_ep or use_npu_ops) and num_experts == 48 and routing_pack
        self.shared_w1 = MergedColumnParallelLinear(
            hidden_size, [share_expert_dim, share_expert_dim], tp_size=moe_tp_size
        )
        self.shared_w2 = RowParallelLinear(share_expert_dim, hidden_size, tp_size=moe_tp_size)
        self.shared_gate = nn.Linear(hidden_size, 1, bias=False)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> JoyOV2MoEFeedForward:
        super()._apply(fn, recurse)
        # Rebuild prepared weight views after moving parameters.
        self.refresh_expert_weight_views()
        return self

    def refresh_expert_weight_views(self) -> None:
        if not self._expert_weight_nz:
            self._expert_w1 = self.experts_w1.transpose(1, 2)
            self._expert_w2 = self.experts_w2.transpose(1, 2)

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, S, D], S already SP-sharded when sp_size > 1
        lengths: tuple[int, ...],
        sample_ids: torch.Tensor,
        sp_size: int = 1,
        tp_size: int = 1,
        *,
        routing_meta: ECRoutingMeta | None = None,
    ) -> torch.Tensor:
        b, s, d = hidden_states.shape
        if self.use_mega_moe_ec:
            if routing_meta is None or routing_meta.mega_moe_ec is None:
                raise RuntimeError("MegaMoE EC requires an active SHMEM window. Call prepare_mega_moe_ec first.")
            request = routing_meta.mega_moe_ec
            if self.training or torch.is_grad_enabled():
                raise ValueError("MegaMoE EC requires inference")
            if not request.active:
                raise RuntimeError("MegaMoE EC request has closed")
            if not (
                sp_size == request.world_size
                and self.ep_rank == request.rank % self.ep_size
                and tp_size == self.moe_tp_size == 1
            ):
                raise ValueError("MegaMoE EC request does not match this SP shard")
            if (lengths, self.top_p, self.routed_scaling_factor) != (request.lengths, request.top_p, request.scale):
                raise ValueError("MegaMoE EC routing parameters changed after request planning")

            x = hidden_states.contiguous().flatten(0, 1)
            output = torch.ops.xllm_ops.mega_moe_ec(
                x,
                self.gate.weight,
                routing_meta.sample_offsets,
                routing_meta.kept_columns,
                self.experts_w1,
                self.experts_w2,
                self.shared_w1.linear.weight,
                self.shared_w2.linear.weight,
                self.shared_gate.weight,
            )
            return output.view_as(hidden_states)

        # tp=1 keeps expert matrices whole: ep==sp reduce-scatters the routed
        # partials back onto the SP shard, and ep==1 keeps the replicated
        # full-sequence result. JoyOV2Transformer3DModel validated this
        # topology against the groups at construction. Cross-host USP keeps
        # expert matrices whole and dispatches inside host-local EP. Honor-C++
        # EP16xmoe_tp2 first all-gathers the MoE TP pair so both shards share
        # one 1/16 window.
        sp_aligned = tp_size == 1 and self.moe_tp_size == 1
        moe_tp_pair_ep = (
            not self._host_local_ep
            and tp_size == 1
            and self.moe_tp_size > 1
            and self.ep_size > 1
            and self.ep_size * self.moe_tp_size == sp_size
        )
        if self._host_local_ep:
            r_size = collectives.named_group_size(USP_R_GROUP, hidden_states.device)
            if not (sp_aligned and self.ep_size > 1 and sp_size == self.ep_size * r_size):
                raise RuntimeError(
                    "JoyOV2 host-local MoE requires whole expert matrices and sp=R*ep; "
                    f"got ep={self.ep_size}, sp={sp_size}, moe_tp={self.moe_tp_size}, tp={tp_size}"
                )
        elif moe_tp_pair_ep:
            if b != 1:
                raise RuntimeError("JoyOV2 EP16xmoe_tp2 token merge requires batch=1")
        elif sp_aligned:
            if self.ep_size not in (1, sp_size):
                raise RuntimeError(
                    "JoyOV2 MoE with tp=1 requires dit_ep == 1 or dit_ep == dit_sp "
                    "so routed tokens return on this rank's SP shard; "
                    f"got ep={self.ep_size}, sp={sp_size}"
                )
        elif self.ep_size != sp_size or self.moe_tp_size != tp_size:
            raise RuntimeError(
                "JoyOV2 MoE requires dit_ep == dit_sp and dit_moe_tp == dit_tp "
                "so MoE TP ranks process the same SP token shard; "
                f"got ep={self.ep_size}, sp={sp_size}, "
                f"moe_tp={self.moe_tp_size}, tp={tp_size}"
            )

        x_local = hidden_states.reshape(-1, d)
        if moe_tp_pair_ep:
            x_local = collectives.all_gather(x_local, 0, self.moe_tp_size, MOE_TP_GROUP)
        owner_local = (x_local.device.type == "npu" or self._host_local_ep) and (
            (sp_aligned and ((self.ep_size == sp_size and sp_size > 1) or self._host_local_ep)) or moe_tp_pair_ep
        )
        if owner_local:
            if x_local.device.type == "npu":
                main = torch.npu.current_stream(x_local.device)
                side = _shared_expert_stream(x_local.device)
                side.wait_stream(main)
                x_local.record_stream(side)
                shared_ready = None
                # Routing overlaps the shared expert on `side`, but W1 must not be enqueued
                # while `side` still owns cube cores (see _dispatch_bucketed).
                try:
                    with torch.npu.stream(side):
                        shared = self._shared_expert_forward(x_local)
                        shared_ready = side.record_event()
                    routed, _ = self._route_from_token_owners(
                        x_local,
                        lengths,
                        sample_ids,
                        routing_meta,
                        sp_size=sp_size,
                        before_expert_matmul=lambda: main.wait_event(shared_ready),
                    )
                finally:
                    # Protect activations and any rolling weight owners on failure too.
                    main.wait_stream(side)
                shared.record_stream(main)
            else:
                shared = self._shared_expert_forward(x_local)
                routed, _ = self._route_from_token_owners(x_local, lengths, sample_ids, routing_meta, sp_size=sp_size)
            out = torch.add(shared, routed, alpha=self.routed_scaling_factor).view(b, -1, d)
            if moe_tp_pair_ep:
                return out.chunk(self.moe_tp_size, dim=1)[self.moe_tp_rank].contiguous()
            return out

        shared = self._shared_expert_forward(x_local)
        # Row gathers land in one buffer; collectives.gather would cat the
        # full-sequence hidden states a second time.
        x = collectives.all_gather(x_local, 0, sp_size, SP_GROUP) if sp_size > 1 else x_local
        num_valid = sum(lengths)
        if num_valid > x.size(0):
            raise ValueError(f"lengths sum {num_valid} exceeds gathered tokens {x.size(0)}")
        x_valid = x[:num_valid]
        gate_prob = torch.sigmoid(self.gate(x_valid).to(torch.float32))
        expert_token_ids, expert_token_weights = expert_chosen_routing(
            gate_prob,
            lengths,
            sample_ids,
            self.top_p,
            routing_meta=routing_meta,
        )

        start = self.ep_rank * self.num_local_experts
        end = start + self.num_local_experts
        local_ids = expert_token_ids[start:end]
        local_weights = expert_token_weights[start:end]
        if self.moe_tp_size > 1:
            # Expert outputs are reduced by capacity position, so every MoE TP
            # shard must use exactly the same token order and route weights.
            # Replicated SP reductions can differ slightly across TP lanes;
            # even tiny differences can reorder nearly tied gate scores.
            local_ids = local_ids.contiguous()
            local_weights = local_weights.contiguous()
            collectives.broadcast_(local_ids, 0, MOE_TP_GROUP)
            collectives.broadcast_(local_weights, 0, MOE_TP_GROUP)
        routed = torch.zeros_like(x)
        expert_out = self._local_expert_compute(x_valid[local_ids], local_weights)
        routed.index_add_(0, local_ids.reshape(-1), expert_out.reshape(-1, d))

        if self.ep_size > 1:
            routed = collectives.reduce_scatter(routed, self.ep_size, self.ep_group_name)
        elif sp_size > 1:
            routed = collectives.scatter(routed, 0, sp_size, SP_GROUP)

        return torch.add(shared, routed, alpha=self.routed_scaling_factor).view(b, s, d)

    def _route_from_token_owners(
        self,
        x: torch.Tensor,
        lengths: tuple[int, ...],
        sample_ids: torch.Tensor,
        routing_meta: ECRoutingMeta | None,
        *,
        sp_size: int = 1,
        overlap_dispatch: bool = False,
        before_expert_matmul: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Gather gate scores, then exchange only the selected hidden states and their slots.

        Expert-Chosen ranking always sees the full packed sequence. U16R2
        all-gathers gates on ``dit_sp`` so both hosts agree on the same token
        set; dispatch stays inside the host EP group and only moves hidden
        states whose tokens already live on that host.

        ``before_expert_matmul`` runs on the compute stream right before the expert W1
        matmul is enqueued, on both the bucketed and the plain transport path. The caller
        uses it to order W1 after cube work that it overlapped with routing (the shared
        expert on its side stream). It stays optional because the ``overlap_dispatch``
        caller runs the shared expert on the compute stream itself, where no ordering is
        needed.
        """
        group = collectives.named_group(self.ep_group_name, x.device)
        local_rows, hidden_size = x.shape
        gate_prob = torch.sigmoid(self.gate(x).float())
        if self._host_local_ep:
            r_size = collectives.named_group_size(USP_R_GROUP, x.device)
            if sp_size != self.ep_size * r_size:
                raise RuntimeError(f"JoyOV2 host-local MoE routing requires sp={self.ep_size * r_size}, got {sp_size}")
            gate_prob = collectives.all_gather(gate_prob, 0, sp_size, SP_GROUP)[: sum(lengths)]
            first = local_rows * collectives.named_group_rank(SP_GROUP, x.device)
        else:
            gate_prob = collectives.all_gather(gate_prob, 0, self.ep_size, self.ep_group_name)[: sum(lengths)]
            first = local_rows * self.ep_rank
        shared = None
        cached_single_segment = len(lengths) == 1 and routing_meta is not None and routing_meta.fused is not None
        use_routing_pack = False
        if (
            self._use_routing_pack
            and x.device.type == "npu"
            and (len(lengths) == 2 or cached_single_segment)
            and self.top_p > 0
        ):
            from xllm.python.kernels_npu.triton import expert_choice_routing

            use_routing_pack = expert_choice_routing.supports_device(x.device)
        if use_routing_pack:
            if routing_meta is None or routing_meta.fused is None:
                routing_meta = _build_ec_routing_meta(lengths, sample_ids, self.top_p, with_fusion=True)
            local_ids, route_weights, slots, send_hist, capacity = _fused_ec_routing(
                gate_prob.contiguous(),
                routing_meta,
                local_rows,
                first,
                self.ep_size,
            )
            if capacity == 0:
                return torch.zeros_like(x), self._shared_expert_forward(x) if overlap_dispatch else None
        else:
            ids, weights = expert_chosen_routing(
                gate_prob,
                lengths,
                sample_ids,
                self.top_p,
                routing_meta=routing_meta,
            )
            capacity = ids.size(1)
            if capacity == 0:
                return torch.zeros_like(x), self._shared_expert_forward(x) if overlap_dispatch else None
            ids = ids.flatten()
            positions = torch.nonzero((ids >= first) & (ids < first + local_rows)).flatten()
            local_ids = ids.index_select(0, positions) - first
            # nonzero preserves expert-major order, so destinations are contiguous.
            rows_per_peer = self.num_local_experts * capacity
            slots = positions.remainder(rows_per_peer)
            route_weights = weights.flatten().index_select(0, positions)
            destinations = positions // capacity
            send_hist = positions.new_zeros(self.ep_size * self.num_local_experts)
            send_hist.scatter_add_(0, destinations, torch.ones_like(destinations))
            send_hist = send_hist.view(self.ep_size, self.num_local_experts)
        # Host-local EP only receives the subset of each expert's globally
        # selected tokens that already live on this host, so the packed
        # [E, C] bucket path (which expects a full capacity) cannot run.
        if x.dtype == torch.bfloat16 and self.num_local_experts * capacity < 16777215 and not self._host_local_ep:
            return self._dispatch_bucketed(
                x,
                group,
                local_ids,
                slots,
                route_weights,
                send_hist,
                capacity,
                overlap_dispatch,
                before_expert_matmul=before_expert_matmul,
            )
        send_counts = send_hist.sum(dim=1)
        recv_counts = torch.empty_like(send_counts)
        torch.distributed.all_to_all_single(recv_counts, send_counts, group=group)
        send_splits, recv_splits = torch.stack((send_counts, recv_counts)).cpu().tolist()
        recv_rows = sum(recv_splits)
        recv_slots = slots.new_empty(recv_rows)
        recv_tokens = x.new_empty((recv_rows, hidden_size))
        selected = x.index_select(0, local_ids)
        dispatch = torch.distributed.all_to_all_single(
            recv_tokens,
            selected,
            recv_splits,
            send_splits,
            group=group,
            async_op=overlap_dispatch,
        )
        if overlap_dispatch:
            try:
                shared = self._shared_expert_forward(x)
            finally:
                dispatch.wait()
        torch.distributed.all_to_all_single(recv_slots, slots, recv_splits, send_splits, group=group)

        total_slots = self.num_local_experts * capacity
        if recv_rows != total_slots and not (self._host_local_ep and recv_rows < total_slots):
            raise RuntimeError(f"JoyOV2 expert transport received {recv_rows} rows for {total_slots} slots")
        if recv_rows == 0:
            send_output = x.new_empty((0, hidden_size))
        elif recv_rows < total_slots and self._host_local_ep:
            send_output = self._project_partial_slots(recv_tokens, recv_slots, capacity)
        else:
            expert_input = x.new_empty((total_slots, hidden_size))
            expert_input.index_copy_(0, recv_slots, recv_tokens)
            # W1 needs every cube core here too: _project_experts issues it directly, and the
            # shared expert may still be running on the side stream (see _dispatch_bucketed).
            if before_expert_matmul is not None:
                before_expert_matmul()
            expert_out = self._project_experts(expert_input.view(self.num_local_experts, capacity, hidden_size))
            send_output = expert_out.flatten(0, 1).index_select(0, recv_slots)
        recv_output = x.new_empty(selected.shape, dtype=send_output.dtype)
        torch.distributed.all_to_all_single(recv_output, send_output, send_splits, recv_splits, group=group)
        contribution = recv_output * route_weights.to(recv_output.dtype).unsqueeze(-1)
        routed = torch.zeros_like(x).index_add_(0, local_ids, contribution.to(x.dtype))
        return routed, shared

    def _dispatch_bucketed(
        self,
        x: torch.Tensor,
        group: torch.distributed.ProcessGroup,
        local_ids: torch.Tensor,
        slots: torch.Tensor,
        route_weights: torch.Tensor,
        send_hist: torch.Tensor,
        capacity: int,
        overlap_dispatch: bool,
        before_expert_matmul: Callable[[], None] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Overlap dispatch preparation and per-expert W2 with EP communication."""
        dist = torch.distributed
        main = torch.npu.current_stream(x.device)
        prep = _moe_side_stream(x.device, _MOE_PREP_STREAMS)
        experts, width = self.num_local_experts, x.size(1)
        pending: list[dist.Work] = []
        shared = None

        def wait_pending() -> None:
            while pending:
                pending[-1].wait()
                pending.pop()

        try:
            prep.wait_stream(main)
            for tensor in (x, local_ids):
                tensor.record_stream(prep)
            with torch.npu.stream(prep):
                selected = x.index_select(0, local_ids)
                selected_ready = prep.record_event()

            recv_hist = torch.empty_like(send_hist)
            dist.all_to_all_single(recv_hist, send_hist, group=group)
            # HCCL needs host splits for both dispatch and return. Read them together.
            send, recv = torch.stack((send_hist, recv_hist)).cpu().tolist()
            send_splits = [sum(bucket) for bucket in send]
            recv_splits = [sum(bucket) for bucket in recv]
            send_by_expert = [list(bucket) for bucket in zip(*send)]
            recv_by_expert = [list(bucket) for bucket in zip(*recv)]
            recv_rows = sum(recv_splits)
            if recv_rows != experts * capacity:
                raise RuntimeError(f"JoyOV2 expert transport received {recv_rows} rows for {experts * capacity} slots")
            if sum(send_splits) != local_ids.numel() or any(sum(bucket) != capacity for bucket in recv_by_expert):
                raise RuntimeError("JoyOV2 EP bucket metadata disagrees with expert capacity")
            recv_tokens = x.new_empty((recv_rows, width))
            recv_slots = slots.new_empty(recv_rows)
            recv_weights = route_weights.new_empty(recv_rows)

            main.wait_event(selected_ready)
            selected.record_stream(main)
            for recv, send in ((recv_tokens, selected), (recv_slots, slots), (recv_weights, route_weights)):
                pending.append(dist.all_to_all_single(recv, send, recv_splits, send_splits, group=group, async_op=True))
            if overlap_dispatch:
                shared = self._shared_expert_forward(x)
            wait_pending()

            # Capture the dispatch dependency before queuing the expert matmuls.
            prep.wait_stream(main)
            for tensor in (send_hist, recv_hist, recv_slots, recv_weights):
                tensor.record_stream(prep)
            expert_input = kernels.permute_expert_slots(recv_tokens, recv_slots, experts, capacity)
            del selected, recv_tokens
            if self._expert_weight_nz:
                matmul = kernels.batch_expert_matmul_nz
                w1, w2 = self.experts_w1, self.experts_w2
            else:
                matmul = kernels.grouped_expert_matmul
                w1, w2 = self._expert_w1, self._expert_w2
                expert_input = expert_input.to(self.experts_w1.dtype)
            # W1 needs every cube core. If it is enqueued while another stream still has
            # cube work queued, the scheduler starts only part of its blocks and runs the
            # rest after those finish, which doubles its wall time (28 ms -> 55 ms).
            if before_expert_matmul is not None:
                before_expert_matmul()
            activated = _swiglu(matmul(expert_input, w1)).contiguous()
            # Queue the first W2 while the preparation stream builds the return indices.
            out = matmul(activated[:1], w2[:1])[0]

            with torch.npu.stream(prep):
                inverse_order = _transpose_expert_buckets(send_hist.T, local_ids.numel())
                recv_order = _transpose_expert_buckets(recv_hist, recv_rows)
                bucket_slots = recv_slots.index_select(0, recv_order).remainder_(capacity).view(experts, capacity)
                bucket_weights = recv_weights.index_select(0, recv_order).view(experts, capacity)

            reply_buffer = x.new_empty((local_ids.numel(), width))
            reply_buffer.record_stream(prep)
            send_buffers: list[torch.Tensor] = []
            offset = 0
            for expert, (send_counts_e, recv_counts_e) in enumerate(zip(send_by_expert, recv_by_expert)):
                if expert > 0:
                    out = matmul(activated[expert : expert + 1], w2[expert : expert + 1])[0]
                prep.wait_stream(main)
                out.record_stream(prep)
                with torch.npu.stream(prep):
                    back = kernels.weight_expert_slots(out, bucket_weights[expert], bucket_slots[expert])
                    count = sum(send_counts_e)
                    reply = reply_buffer.narrow(0, offset, count)
                    pending.append(
                        dist.all_to_all_single(
                            reply,
                            back,
                            send_counts_e,
                            recv_counts_e,
                            group=group,
                            async_op=True,
                        )
                    )
                send_buffers.append(back)
                offset += count

            wait_pending()
            main.wait_stream(prep)
            inverse_order.record_stream(main)
            # Restore the regular combine's accumulation order for BF16.
            contribution = reply_buffer.index_select(0, inverse_order)
            return torch.zeros_like(x).index_add_(0, local_ids, contribution), shared
        finally:
            wait_pending()
            main.wait_stream(prep)

    def _project_partial_slots(self, tokens: torch.Tensor, slots: torch.Tensor, capacity: int) -> torch.Tensor:
        """Run each expert on only the rows it received; return outputs in ``tokens`` order.

        Host-local EP receives about half of every expert's global capacity.
        Packing to the per-expert maximum instead of ``capacity`` keeps the
        expert GEMMs from multiplying the other host's empty slots.
        """
        experts = self.num_local_experts
        occupied = torch.zeros(experts * capacity, dtype=torch.int32, device=slots.device)
        occupied.index_fill_(0, slots, 1)
        rank = occupied.view(experts, capacity).cumsum(1, dtype=torch.int32)
        width = int(rank[:, -1].max().item())
        expert = torch.div(slots, capacity, rounding_mode="floor")
        packed = expert * width + rank.view(-1).index_select(0, slots).to(torch.int64) - 1
        # Padding rows read token 0; their outputs are never selected back.
        source = torch.zeros(experts * width, dtype=torch.int64, device=slots.device)
        source.index_copy_(0, packed, torch.arange(slots.numel(), dtype=torch.int64, device=slots.device))
        expert_input = tokens.index_select(0, source).view(experts, width, tokens.size(1))
        expert_out = self._project_experts(expert_input)
        if self.moe_tp_size > 1:
            collectives.all_reduce_(expert_out, MOE_TP_GROUP)
        return expert_out.flatten(0, 1).index_select(0, packed)

    def _shared_expert_forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.shared_w1(x)  # [T,2I]: gate half then up half
        hidden = _swiglu(gate_up)
        # RowParallelLinear is tied to dit_tp. The shared expert is sharded
        # over dit_moe_tp, so invoke its local projection and reduce explicitly.
        # The gate must see the fully reduced out.
        out = self.shared_w2.linear(hidden)
        if self.moe_tp_size > 1:
            collectives.all_reduce_(out, MOE_TP_GROUP)
        return torch.sigmoid(self.shared_gate(out)) * out

    def _local_expert_compute(
        self,
        expert_input: torch.Tensor,  # [E_loc, C, D]
        expert_weights: torch.Tensor,  # [E_loc, C]
    ) -> torch.Tensor:
        in_dtype = expert_input.dtype
        out = self._project_experts(expert_input)
        out = out * expert_weights.unsqueeze(-1).to(out.dtype)
        if self.moe_tp_size > 1:
            collectives.all_reduce_(out, MOE_TP_GROUP)
        return out.to(in_dtype)

    def _project_experts(self, expert_input: torch.Tensor) -> torch.Tensor:
        if self._expert_weight_nz:
            bmm = kernels.batch_expert_matmul_nz
            projected = bmm(expert_input.to(torch.bfloat16).contiguous(), self.experts_w1)
            return bmm(_swiglu(projected).contiguous(), self.experts_w2)
        matmul = (
            getattr(kernels, "grouped_expert_matmul", torch.bmm) if expert_input.device.type == "npu" else torch.bmm
        )
        projected = matmul(expert_input.to(self.experts_w1.dtype), self._expert_w1)
        return matmul(_swiglu(projected), self._expert_w2)

    def _load_expert_weight(self, parameter: nn.Parameter, local_weight: torch.Tensor) -> None:
        if self._expert_weight_nz:
            if parameter.dtype != torch.bfloat16 or any(size % 16 for size in local_weight.shape[-2:]):
                raise ValueError("JoyOV2 expert NZ requires BF16 weights and K/N aligned to 16")
            packed = kernels.pack_expert_weight_nz(local_weight.to("cpu", torch.bfloat16))
            parameter.data = packed.to(parameter.device)
        else:
            parameter.data.copy_(local_weight)

    def _load_mega_moe_ec_weights(self, state_dicts: list) -> None:
        if self._mega_moe_ec_rolling:
            raise RuntimeError("Cannot replace MegaMoE EC weights bound to rolling slots")
        # MoE TP is one. Prepare the complete local layer before replacing any live weights.
        hidden, inter, shared = self.hidden_size, self.moe_hidden_size, self.share_expert_dim
        projections = {
            "gate.weight": (self.gate.weight, (self.num_experts, hidden)),
            "experts.w1": (self.experts_w1, (self.num_experts, 2 * inter, hidden)),
            "experts.w2": (self.experts_w2, (self.num_experts, hidden, inter)),
            "shared_expert.w1.weight": (self.shared_w1.linear.weight, (2 * shared, hidden)),
            "shared_expert.w2.weight": (self.shared_w2.linear.weight, (hidden, shared)),
            "shared_expert.gate.weight": (self.shared_gate.weight, (1, hidden)),
        }
        prepared = {}
        for name, (parameter, shape) in projections.items():
            source = next((sd for sd in state_dicts if sd.has(name)), None)
            if source is None:
                raise RuntimeError(f"Missing MegaMoE EC weight {name}")
            weight = source.get_tensor(name)
            if weight.shape != shape:
                raise ValueError(f"{name} expected {shape}, got {tuple(weight.shape)}")
            routed = parameter is self.experts_w1 or parameter is self.experts_w2
            if routed:
                weight = weight.narrow(0, self.ep_rank * self.num_local_experts, self.num_local_experts)
            elif parameter is self.shared_gate.weight:
                weight = F.pad(weight, (0, 0, 0, _EC_BF16_BLOCK - self.shared_gate.out_features))
            if self._expert_weight_nz:
                # Pack CPU checkpoint data before the only host-to-device transfer.
                target = nn.Parameter(parameter.new_empty(0), requires_grad=False)
                self._load_expert_weight(target, weight if routed else weight.unsqueeze(0))
                prepared[name] = target.data if routed else target.data.squeeze(0)
            else:
                prepared[name] = weight.to(parameter, copy=True, memory_format=torch.contiguous_format)
        for name, (parameter, _) in projections.items():
            parameter.data = prepared[name]
        self.refresh_expert_weight_views()

    def load_weights(
        self,
        state_dicts: list,
        rank: int,
        world: int,
    ) -> None:
        del rank, world
        if self.use_mega_moe_ec:
            self._load_mega_moe_ec_weights(state_dicts)
            return
        loaded = {
            "gate.weight": False,
            "experts.w1": False,
            "experts.w2": False,
            "shared_expert.gate.weight": False,
        }
        for state_dict in state_dicts:
            if not loaded["gate.weight"] and state_dict.has("gate.weight"):
                self.gate.weight.data.copy_(state_dict.get_tensor("gate.weight"))
                loaded["gate.weight"] = True
            if not loaded["experts.w1"] and state_dict.has("experts.w1"):
                w1 = state_dict.get_tensor("experts.w1")
                if w1.size(0) != self.num_experts:
                    raise RuntimeError(f"experts.w1 expert count {w1.size(0)} != {self.num_experts}")
                start = self.ep_rank * self.num_local_experts
                local = w1[start : start + self.num_local_experts]
                self._load_expert_weight(self.experts_w1, _shard_expert_w1(local, self.moe_tp_rank, self.moe_tp_size))
                loaded["experts.w1"] = True
            if not loaded["experts.w2"] and state_dict.has("experts.w2"):
                w2 = state_dict.get_tensor("experts.w2")
                if w2.size(0) != self.num_experts:
                    raise RuntimeError(f"experts.w2 expert count {w2.size(0)} != {self.num_experts}")
                start = self.ep_rank * self.num_local_experts
                local = w2[start : start + self.num_local_experts]
                self._load_expert_weight(self.experts_w2, _shard_expert_w2(local, self.moe_tp_rank, self.moe_tp_size))
                loaded["experts.w2"] = True
            if not loaded["shared_expert.gate.weight"] and state_dict.has("shared_expert.gate.weight"):
                self.shared_gate.weight.data.copy_(state_dict.get_tensor("shared_expert.gate.weight"))
                loaded["shared_expert.gate.weight"] = True
        require_loaded(loaded, type(self).__name__)
        self.shared_w1.load_full(prefixed(state_dicts, "shared_expert."), "w1", self.moe_tp_rank, self.moe_tp_size)
        self.shared_w2.load_full(prefixed(state_dicts, "shared_expert."), "w2", self.moe_tp_rank, self.moe_tp_size)


def _shard_expert_w1(w1: torch.Tensor, moe_tp_rank: int, moe_tp_size: int) -> torch.Tensor:
    """Slice packed [gate|up] on the MoE-hidden axis."""
    if moe_tp_size == 1:
        return w1
    half = w1.size(1) // 2
    local = half // moe_tp_size
    start = moe_tp_rank * local
    gate = w1[:, start : start + local]
    up = w1[:, half + start : half + start + local]
    return torch.cat([gate, up], dim=1)


def _shard_expert_w2(w2: torch.Tensor, moe_tp_rank: int, moe_tp_size: int) -> torch.Tensor:
    """Slice w2's contracting MoE-hidden dimension."""
    if moe_tp_size == 1:
        return w2
    local = w2.size(2) // moe_tp_size
    start = moe_tp_rank * local
    return w2[:, :, start : start + local]


def _build_ec_routing_meta(
    lengths: tuple[int, ...],
    sample_ids: torch.Tensor,
    top_p: float,
    dtype: torch.dtype = torch.float32,
    *,
    with_fusion: bool = False,
) -> ECRoutingMeta:
    kept_cols: list[int] = []
    starts: list[int] = []
    ends: list[int] = []
    start = 0
    for length in lengths:
        end = start + min(math.ceil(length * top_p), length)
        starts.append(start)
        ends.append(end)
        kept_cols.extend(range(start, end))
        start += length
    device = sample_ids.device
    fused = None
    if with_fusion and len(lengths) in (1, 2) and device.type == "npu":
        fused_starts = list(starts)
        fused_ends = list(ends)
        if len(lengths) == 1:
            # The fused kernel ABI has a second slot. A one-segment request
            # (DMD / no CFG / cfg-parallel) leaves that slot empty.
            fused_starts.append(start)
            fused_ends.append(start)
        fused = ECFusedMeta(
            sample_ids.to(torch.int32).contiguous(),
            torch.tensor(fused_starts, dtype=torch.int32, device=device),
            torch.tensor(fused_ends, dtype=torch.int32, device=device),
            torch.arange(49, dtype=torch.float32, device=device).pow(0.5),
        )
    # Offsets larger than the sigmoid score range [0, 1] keep samples
    # in separate bands when sorting all tokens by expert score.
    return ECRoutingMeta(
        sample_ids.unsqueeze(0).to(dtype) * 2.0,
        torch.tensor(kept_cols, dtype=torch.int64, device=device),
        fused,
    )


def _fused_ec_routing(gate, meta, local_rows, first, ep_size):
    """Route with the Python Triton interfaces and cached request metadata.

    The [48, T] sort key comes from one ``ec_sortkey`` kernel instead of
    transpose + broadcast-sub + contiguous, and ``ec_owner_map`` emits the flat
    slot ``(expert % local_experts) * capacity + slot`` directly instead of an
    [n, 2] (local expert, slot) matrix that the host then folds. Both are
    bit-exact against the pre-optimisation path, and the third return value is
    that flat int64 slot vector.
    """
    from xllm.python.kernels_npu.triton import expert_choice_routing as ops

    fused = meta.fused
    assert fused is not None
    capacity = meta.kept_columns.numel()
    sort_key = ops.ec_sortkey(gate, meta.sample_offsets)
    values, ids = torch.sort(sort_key, dim=1, descending=True, stable=True)
    mask, thresholds, tie = ops.ec_owner_mask_thresholds(
        values,
        ids,
        meta.kept_columns,
        fused.starts,
        fused.ends,
        first,
        local_rows,
        ep_size,
    )
    # The owner mask is expert-major. Count rows before compacting away the expert axis.
    send_hist = mask.view(gate.size(1), capacity).sum(dim=1, dtype=torch.int32).view(ep_size, -1).to(torch.int64)
    positions = torch.nonzero(mask).flatten()
    # flat_slots=True makes expert_slots the flat (expert * capacity + slot) vector already.
    mapped = ops.ec_owner_map(gate, ids, meta.kept_columns, positions, first, ep_size, flat_slots=True)
    weights = mapped.raw_weights
    if positions.numel():
        sums, counts = ops.ec_owner_statistics(
            gate,
            thresholds,
            tie,
            fused.segment_ids,
            first,
            local_rows,
            ep_size,
        )
        weights = ops.ec_normalize_weights(mapped.local_token_ids, weights, sums, counts, fused.sqrt_count)
    return mapped.local_token_ids, weights, mapped.expert_slots, send_hist, capacity


def expert_chosen_routing(
    gate_prob: torch.Tensor,  # [S, E] fp32
    lengths: tuple[int, ...],
    sample_ids: torch.Tensor,
    top_p: float,
    *,
    routing_meta: ECRoutingMeta | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expert-Chosen routing -> (expert_token_ids [E, C], weights [E, C])."""
    gate_t = gate_prob.transpose(0, 1)  # [E, S]
    num_tokens = gate_t.size(1)
    if sample_ids.numel() != num_tokens:
        raise ValueError(f"sample_ids length {sample_ids.numel()} != tokens {num_tokens}")

    if len(lengths) > 1:
        if routing_meta is None:
            routing_meta = _build_ec_routing_meta(lengths, sample_ids.to(gate_t.device), top_p, gate_t.dtype)
        # Offsets keep each sample's block contiguous in the sort order.
        sort_key = gate_t - routing_meta.sample_offsets
        _, expert_token_ids = torch.sort(sort_key, dim=1, descending=True, stable=True)
        expert_token_ids = expert_token_ids.index_select(1, routing_meta.kept_columns)
        expert_token_weights = gate_t.gather(1, expert_token_ids)
    else:
        tokens_per_expert = math.ceil(num_tokens * top_p)
        expert_token_weights, expert_token_ids = torch.topk(gate_t, tokens_per_expert, dim=1, largest=True, sorted=True)

    # Normalize weights per token over its selected experts...
    token_weight_sums = torch.zeros(num_tokens, dtype=expert_token_weights.dtype, device=expert_token_weights.device)
    token_weight_sums.scatter_add_(0, expert_token_ids.reshape(-1), expert_token_weights.reshape(-1))
    expert_token_weights = expert_token_weights / token_weight_sums[expert_token_ids].clamp_min(1e-9)
    # ...then scale by selected-expert count^0.5 (Joytron default).
    token_counts = torch.zeros_like(token_weight_sums)
    token_counts.scatter_add_(
        0,
        expert_token_ids.reshape(-1),
        torch.ones(
            expert_token_ids.numel(),
            dtype=expert_token_weights.dtype,
            device=expert_token_weights.device,
        ),
    )
    expert_token_weights = expert_token_weights * token_counts[expert_token_ids].pow(0.5)
    return expert_token_ids, expert_token_weights


class JoyOV2Attention(nn.Module):
    """Packed-QKV attention with a parallel per-head sigmoid gate branch.

    The checkpoint packs [Q | KV per-head interleaved K_iV_i | per-Q-head gate
    scalar] into ``to_qkv``. The gate tail is loaded into ``to_gate`` so that
    its projection and sigmoid can run on an auxiliary NPU stream; only the
    fused QKV frontend keeps it packed. Q/K are RMSNorm'd and RoPE'd (neox)
    on the local sequence shard, K/V stay compact under Ulysses or are
    all-gathered, the attention runs per sample, the output is resharded back
    and gated. ``to_out`` is row-parallel over the head shard.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        norm_eps: float,
        sp_group: str | None,
        tp_size: int = 1,
        sp_mode: str = "ulysses",
        a3_attention: bool = False,
        enable_qkv_frontend: bool = False,
        enable_split_qkv_rope: bool = False,
        enable_qkv_alltoall: bool = False,
        enable_attn_tail_fusion: bool = False,
        interleave_laser_a2a: bool = False,
        enable_laser_bsnd: bool = False,
        attention_backend: str = "laser_auto",
        laser_min_seq_len: int = 8192,
    ) -> None:
        super().__init__()
        if not is_ulysses_mode(sp_mode) and not is_usp_mode(sp_mode):
            raise ValueError(f"Unsupported JoyOV2 sequence mode: {sp_mode}")
        if num_heads % tp_size or num_kv_heads % tp_size:
            raise ValueError(f"heads ({num_heads}, {num_kv_heads}) not divisible by tp_size {tp_size}")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.local_heads = num_heads // tp_size
        self.local_kv_heads = num_kv_heads // tp_size
        self.local_q_size = self.local_heads * self.head_dim
        self.local_kv_size = self.local_kv_heads * self.head_dim * 2
        self.sp_group = sp_group
        self.tp_size = tp_size
        self.sp_mode = sp_mode
        topology = parse_usp_mode(sp_mode)
        usp = topology is not None
        self._usp = usp
        self._usp_u_size = topology.u_size if topology is not None else 1
        self._ulysses_group = USP_U_GROUP if usp else sp_group
        self._attention_backend = resolve_attention_backend(attention_backend)
        self._a3_attention = a3_attention
        # The fused frontend with its Ulysses head all-to-all inside the operator (opt-in).
        self._fuse_qkv_alltoall = enable_qkv_alltoall
        # The attention tail (all-to-all, gate, to_out and the block's two norms) in one operator
        # (opt-in). The operator takes power-of-two groups, packs a row of heads into 32-byte
        # blocks, and normalises [rows, N] with N a multiple of 64 no larger than 8192. tp_size
        # must be 1: the all-reduce of a row-parallel projection cannot follow the fused call.
        self._fuse_attn_tail = (
            enable_attn_tail_fusion
            and tp_size == 1
            and head_dim % 8 == 0
            and 256 % head_dim == 0
            and hidden_size % 64 == 0
            and hidden_size <= 8192
        )
        self._attn_tail_hcom: str | None = None
        self._interleave_laser_a2a = interleave_laser_a2a
        self._ring_kv_wait: Callable[[], torch.Tensor] | None = None
        self._ring_kv_comm = None
        self._ring_kv_p2p = False
        self._laser_min_rows = resolve_laser_min_rows(laser_min_seq_len)
        _log_attention_backend_once(self._attention_backend, self._laser_min_rows)
        self._laser_bsnd = enable_laser_bsnd
        self._fuse_qkv_frontend = enable_qkv_frontend and (
            hidden_size,
            self.local_heads,
            self.local_kv_heads,
            head_dim,
            norm_eps,
        ) == (6144, 48, 16, 128, 1e-6)

        # Topology-derived constants: TP shards both head counts by the same
        # factor, so the GQA ratio is invariant. Resolve them once here instead
        # of recomputing from tensor shapes on every forward.
        if num_heads % num_kv_heads:
            raise ValueError(f"Q heads {num_heads} must be divisible by KV heads {num_kv_heads}")
        self.q_per_kv = num_heads // num_kv_heads
        self.q_group_size = self.q_per_kv * head_dim
        self.packed_qkv_sections = (self.q_group_size, head_dim, head_dim)

        qkv_sections = [num_heads * head_dim, num_kv_heads * head_dim * 2]
        if self._fuse_qkv_frontend:
            qkv_sections.append(num_heads)
        self.to_qkv = MergedColumnParallelLinear(hidden_size, qkv_sections, tp_size=tp_size)
        self.to_gate = (
            None
            if self._fuse_qkv_frontend
            else ColumnParallelLinear(
                hidden_size,
                num_heads,
                bias=False,
                gather_output=False,
                tp_size=tp_size,
            )
        )
        self.to_out = RowParallelLinear(num_heads * head_dim, hidden_size, tp_size=tp_size)
        self.norm_q = RMSNorm(head_dim, norm_eps)
        self.norm_k = RMSNorm(head_dim, norm_eps)
        # The fused split consumes JoyOV2's interleaved [Q | K0V0 | K1V1 | ...]
        # packing directly, so checkpoint weights and the fallback path match.
        self._split_qkv_rope = self._split_qkv_rope_fused if enable_split_qkv_rope else self._split_qkv_rope_fallback
        # Reused per-layer buffer for the gate projection output; avoids one
        # fresh [b, s, heads, 1] allocation per layer per step.
        self._gate_out_buf: tuple[tuple[int, int, int, int], torch.Tensor] | None = None

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> JoyOV2Attention:
        self._gate_out_buf = None
        return super()._apply(fn, recurse)

    def _project_gate(self, x: torch.Tensor) -> torch.Tensor:
        """Project the per-head gate on the current stream."""
        b, s = x.size(0), x.size(1)
        return torch.sigmoid(self.to_gate(x)).view(b, s, self.local_heads, 1)

    def _gate_out_view(self, x: torch.Tensor, b: int, s: int) -> torch.Tensor:
        """Return a reusable [b, s, local_heads, 1] gate buffer for this layer.

        The buffer is written on the auxiliary stream and read on the main
        stream after the two streams are joined, so one slot per layer is enough.
        """
        shape = (b, s, self.local_heads, 1)
        cached = self._gate_out_buf
        if cached is None or cached[0] != shape or cached[1].dtype != x.dtype or cached[1].device != x.device:
            cached = (shape, torch.empty(shape, dtype=x.dtype, device=x.device))
            self._gate_out_buf = cached
        return cached[1]

    def _split_qkv_rope_fused(
        self,
        qkv: torch.Tensor,
        rope: RopeInput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split packed QKV, normalize Q/K, and apply NeoX RoPE in one kernel."""
        b, s = qkv.size(0), qkv.size(1)
        cos, sin = rope[:2]
        q_out, k_out, v_out = kernels.split_qkv_norm_rope(
            qkv,
            cos,
            sin,
            self.norm_q.weight,
            self.norm_k.weight,
            self.local_heads,
            self.local_kv_heads,
            self.norm_q.eps,
            kv_interleaved=True,
        )
        return (
            q_out.view(b, s, self.local_heads, self.head_dim),
            k_out.view(b, s, self.local_kv_heads, self.head_dim),
            v_out.view(b, s, self.local_kv_heads, self.head_dim),
        )

    def _split_qkv_rope_fallback(
        self,
        qkv: torch.Tensor,
        rope: RopeInput,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split packed QKV, normalize Q/K, and apply NeoX RoPE in eager mode."""
        b, s = qkv.size(0), qkv.size(1)
        cos, sin = rope[:2]
        q, kv = qkv.split([self.local_q_size, self.local_kv_size], dim=-1)
        q = q.view(b, s, self.local_heads, self.head_dim)
        kv_view = kv.view(b, s, self.local_kv_heads, self.head_dim * 2)
        k, v = kv_view.chunk(2, dim=-1)
        v = v.contiguous()
        q = self.norm_q(q.reshape(-1, self.head_dim)).view(b, s, self.local_heads, self.head_dim)
        k = self.norm_k(k.reshape(-1, self.head_dim)).view(b, s, self.local_kv_heads, self.head_dim)
        return apply_rotary_neox(q, cos[0], sin[0]), apply_rotary_neox(k, cos[0], sin[0]), v

    def _ulysses_exchange(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        group_name: str | None,
        ulysses_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """All-to-all from sequence shards onto head shards inside ``group_name``."""
        b, s = q.shape[:2]
        # GQA maps each KV head to q_per_kv consecutive query heads.
        # Pack each group as [Q_0 | ... | Q_(R-1) | K | V], R=q_per_kv,
        # without repeating K/V: [B, s, Hkv, (R+2)*D].
        if (
            _HAS_TRITON
            and q.device.type == "npu"
            and b == 1
            and self.head_dim == 128
            and q.dtype == torch.bfloat16
            and self.local_heads // ulysses_size <= 8
        ):
            from xllm.python.kernels_npu.triton.ulysses_qkv import pack_ulysses_qkv

            send = pack_ulysses_qkv(q, k, v, ulysses_size)
            recv = torch.empty_like(send)
            group = collectives.named_group(group_name, q.device)
            torch.distributed.all_to_all_single(recv, send, group=group)
            packed_qkv = recv.flatten(0, 1).unsqueeze(0)
        else:
            q_grouped = q.reshape(b, s, self.local_kv_heads, self.q_group_size)
            packed_qkv = torch.cat((q_grouped, k, v), dim=-1)
            packed_qkv = collectives.all_to_all_4D(packed_qkv, 2, 1, group_name)
        # Unpack features and restore Q's head axis in its original order.
        q_grouped, k, v = packed_qkv.split(self.packed_qkv_sections, dim=-1)
        # Only the sequence length and the per-rank KV head count depend on
        # SP; the GQA ratio is the constant resolved in __init__.
        q = q_grouped.reshape(b, packed_qkv.size(1), packed_qkv.size(2) * self.q_per_kv, self.head_dim)
        # Split views retain packed strides; restore the contiguous layout
        # returned by the original separate collectives for attention.
        return q.contiguous(), k.contiguous(), v.contiguous()

    def _ulysses_exchange_q(self, q: torch.Tensor, group_name: str | None) -> torch.Tensor:
        """All-to-all query heads onto the host sequence shard."""
        b, s = q.shape[:2]
        q_grouped = q.reshape(b, s, self.local_kv_heads, self.q_group_size)
        q_grouped = collectives.all_to_all_4D(q_grouped, 2, 1, group_name)
        return q_grouped.reshape(b, q_grouped.size(1), q_grouped.size(2) * self.q_per_kv, self.head_dim).contiguous()

    def _ulysses_exchange_kv(
        self, k: torch.Tensor, v: torch.Tensor, group_name: str | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All-to-all KV heads onto the host sequence shard."""
        packed = torch.cat((k, v), dim=-1)
        packed = collectives.all_to_all_4D(packed, 2, 1, group_name)
        k, v = packed.chunk(2, dim=-1)
        # The ring pack materializes both planes together.
        return k, v

    def _reshard_usp_overlap(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Overlap the ring KV exchange with query sharding or local attention."""
        k, v = self._ulysses_exchange_kv(k, v, self._ulysses_group)
        r_size = collectives.named_group_size(USP_R_GROUP, q.device)
        self._ring_kv_p2p = usp_ring_p2p_enabled(r_size)
        if self._ring_kv_p2p:
            # R>2 forwards KV hop by hop inside run_usp_ring_laser.
            q = self._ulysses_exchange_q(q, self._ulysses_group)
            self._ring_kv_wait = None
            self._ring_kv_comm = None
            return q, k, v, 0
        packed = pack_ring_kv(k, v)
        comm = ring_side_stream(q.device)
        current = torch.npu.current_stream(q.device)
        comm.wait_stream(current)
        packed.record_stream(comm)
        with torch.npu.stream(comm):
            wait_ring = launch_ring_kv_gather(packed)
        q = self._ulysses_exchange_q(q, self._ulysses_group)
        packed.record_stream(current)
        self._ring_kv_wait = wait_ring
        self._ring_kv_comm = comm
        k, v = ring_kv_views(packed)
        return q, k, v, 0

    def _reshard_usp_fused(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Start the ring K/V exchange for q, k, v the fused QKV operator already Ulysses-resharded.

        The same two ring modes as `_reshard_usp_overlap`, without its overlap: the operator
        exchanges Q, K and V together, so the K/V gather starts after it returns. The gathered
        block is unpacked by `ring_kv_views`, so it is packed with `pack_ring_kv`: all of K, then
        all of V.
        """
        r_size = collectives.named_group_size(USP_R_GROUP, q.device)
        self._ring_kv_p2p = usp_ring_p2p_enabled(r_size)
        self._ring_kv_wait = None
        self._ring_kv_comm = None
        if not self._ring_kv_p2p:
            packed = pack_ring_kv(k, v)
            comm = ring_side_stream(q.device)
            current = torch.npu.current_stream(q.device)
            comm.wait_stream(current)
            packed.record_stream(comm)
            with torch.npu.stream(comm):
                self._ring_kv_wait = launch_ring_kv_gather(packed)
            packed.record_stream(current)
            self._ring_kv_comm = comm
        return q, k, v, 0

    def _reshard_qkv(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sp_size: int,
        reshard_mode: ReshardMode,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Reshard Q/K/V for Ulysses or gather full K/V for AllGather SP."""
        if reshard_mode == "ulysses":
            b, s = q.shape[:2]
            # GQA maps each KV head to q_per_kv consecutive query heads.
            # Pack each group as [Q_0 | ... | Q_(R-1) | K | V], R=q_per_kv,
            # without repeating K/V: [B, s, Hkv, (R+2)*D].
            if (
                _HAS_TRITON
                and q.device.type == "npu"
                and b == 1
                and self.head_dim == 128
                and q.dtype == torch.bfloat16
                and self.local_heads // sp_size <= 8
            ):
                from xllm.python.kernels_npu.triton.ulysses_qkv import pack_ulysses_qkv

                send = pack_ulysses_qkv(q, k, v, sp_size)
                recv = torch.empty_like(send)
                group = collectives.named_group(self.sp_group, q.device)
                torch.distributed.all_to_all_single(recv, send, group=group)
                packed_qkv = recv.flatten(0, 1).unsqueeze(0)
            else:
                q_grouped = q.reshape(b, s, self.local_kv_heads, self.q_group_size)
                packed_qkv = torch.cat((q_grouped, k, v), dim=-1)
                packed_qkv = collectives.all_to_all_4D(packed_qkv, 2, 1, self.sp_group)
            # Unpack features and restore Q's head axis in its original order.
            q_grouped, k, v = packed_qkv.split(self.packed_qkv_sections, dim=-1)
            # Only the sequence length and the per-rank KV head count depend on
            # SP; the GQA ratio is the constant resolved in __init__.
            q = q_grouped.reshape(b, packed_qkv.size(1), packed_qkv.size(2) * self.q_per_kv, self.head_dim)
            # Split views retain packed strides; restore the contiguous layout
            # returned by the original separate collectives for attention.
            return q.contiguous(), k.contiguous(), v.contiguous(), 0
        if reshard_mode == "usp":
            if self._usp and q.device.type == "npu":
                return self._reshard_usp_overlap(q, k, v)
            q, k, v = self._ulysses_exchange(q, k, v, self._ulysses_group, self._usp_u_size)
            packed = torch.cat((k, v), dim=2)
            gathered = ring_all_gather_kv(packed)
            k, v = gathered.chunk(2, dim=2)
            query_offset = collectives.named_group_rank(USP_R_GROUP, q.device) * q.size(1)
            return q, k, v, query_offset
        return q, k, v, 0

    def _reshard_mode(self, sp_size: int) -> ReshardMode:
        """Return the attention layout for the current SP configuration."""
        if sp_size == 1:
            return "none"
        if is_ulysses_mode(self.sp_mode):
            return "ulysses"
        if is_usp_mode(self.sp_mode):
            return "usp"
        raise ValueError(f"Unsupported JoyOV2 sequence mode: {self.sp_mode}")

    def _laser_bsnd_ulysses_bounds(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        shard: int,
        sp_size: int,
    ) -> tuple[int, ...] | None:
        """Host token bounds for the Ulysses Laser-BSND path, or None if ineligible.

        CFG packed requests have two samples; positive-only Prague has one.
        Either is valid as long as every sample is large enough for Laser.
        """
        if not (
            self._laser_bsnd
            and self._attention_backend == "laser_auto"
            and sp_size > 1
            and q.device.type == "npu"
            and q.dtype == torch.bfloat16
            and q.shape == (1, shard * sp_size, self.local_heads // sp_size, 128)
            and k.shape == v.shape == (1, shard * sp_size, self.local_kv_heads // sp_size, 128)
        ):
            return None
        lengths = attn_meta.lengths
        if not lengths or not all(rows >= self._laser_min_rows for rows in lengths):
            return None
        bounds = attn_meta.cu_host
        if len(bounds) != len(lengths) + 1 or bounds[0] != 0 or bounds[-1] > q.size(1):
            return None
        if not _ascend_a3():
            return None
        return bounds

    def _run_laser_bsnd_ulysses(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bounds: tuple[int, ...],
        shard: int,
        world: int,
        reshard: bool = True,
    ) -> torch.Tensor:
        """Laser-BSND over the packed samples; the output resharded over ``sp_group``.

        ``reshard`` false returns the output in the head-shard layout for the fused attention
        tail, which reshardes it inside the operator. Only the plain variant can do that: the
        interleaved one transfers between its Laser steps.
        """
        if not self._interleave_laser_a2a:
            output = torch.empty_like(q)
            for start, end in zip(bounds[:-1], bounds[1:], strict=True):
                kernels.laser_attention_bsnd_out(
                    q[0, start:end], k[0, start:end], v[0, start:end], output[:, start:end]
                )
            output[:, bounds[-1] :].zero_()
            if not reshard:
                return output
            return collectives.all_to_all_4D(output, 1, 2, self.sp_group)

        group = collectives.named_group(self.sp_group, q.device)
        rank = group.rank()
        heads, width = q.shape[-2:]
        output = q.new_empty((1, shard, world * heads, width))
        received_rows = 0
        pending = None

        def _finish_return(transfer: tuple[torch.distributed.Work, torch.Tensor, int, torch.Tensor]) -> None:
            nonlocal received_rows
            work, recv, rows, _send = transfer
            work.wait()
            if rows:
                # Avoid a custom receive pack. Preserve the original peer/head order.
                output[:, received_rows : received_rows + rows].view(rows, world, heads, width).copy_(
                    recv.view(world, rows, heads, width).transpose(0, 1)
                )
                received_rows += rows

        for start, end in zip(bounds[:-1], bounds[1:], strict=True):
            counts = [max(0, min(end, (peer + 1) * shard) - max(start, peer * shard)) for peer in range(world)]
            # Keep transport splits positive. Valid rows are contiguous, with
            # one dummy row for every empty peer before or after their span.
            prefix = start // shard
            suffix = world - (end + shard - 1) // shard
            length = end - start
            send = q.new_empty((1, prefix + length + suffix, heads, width))
            send[:, :prefix].zero_()
            send[:, prefix + length :].zero_()
            kernels.laser_attention_bsnd_out(
                q[0, start:end], k[0, start:end], v[0, start:end], send[:, prefix : prefix + length]
            )
            send_splits = [max(1, count) for count in counts]
            rows = send_splits[rank]
            recv = q.new_empty((world * rows, heads, width))
            if pending is not None:
                _finish_return(pending)
            work = torch.distributed.all_to_all_single(
                recv, send.squeeze(0), [rows] * world, send_splits, group=group, async_op=True
            )
            # Keep the send buffer alive until HCCL finishes reading it.
            pending = (work, recv, counts[rank], send)
        if pending is not None:
            _finish_return(pending)
        output[:, received_rows:].zero_()
        return output

    def _run_usp_ring_laser(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
    ) -> torch.Tensor:
        """Consume the pending ring KV gather and run packed USP Laser/LSE merge."""
        wait_ring = self._ring_kv_wait
        comm = self._ring_kv_comm
        self._ring_kv_wait = None
        self._ring_kv_comm = None
        self._ring_kv_p2p = False
        return run_usp_ring_laser(
            q,
            k,
            v,
            attn_meta.lengths,
            wait_ring,
            comm,
            self._laser_min_rows,
            force_fa=self._attention_backend == "fa_tnd",
        )

    def _run_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        query_offset: int,
        reshard_mode: ReshardMode,
    ) -> torch.Tensor:
        """Dispatch packed attention according to the configured backend."""
        if self._attention_backend and q.device.type == "npu":
            use_laser = self._attention_backend == "laser_auto"
            return self._run_tnd_attention(q, k, v, attn_meta, query_offset, reshard_mode, use_laser)
        if q.device.type == "npu" and q.dtype in (torch.bfloat16, torch.float16):
            return self._run_fusion_attention(q, k, v, attn_meta, query_offset, reshard_mode)

        q_bhsd = q.transpose(1, 2)
        k_bhsd = k.transpose(1, 2)
        v_bhsd = v.transpose(1, 2)
        enable_gqa = q_bhsd.size(1) != k_bhsd.size(1)
        allow_varlen = len(attn_meta.lengths) > 1 or k.size(1) != attn_meta.cu_host[-1] or _rectangular_kv(reshard_mode)
        if allow_varlen:
            out = sdpa_varlen(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                attn_meta.cu_host,
                enable_gqa=enable_gqa,
                query_offset=query_offset,
            )
        else:
            out = F.scaled_dot_product_attention(
                q_bhsd,
                k_bhsd,
                v_bhsd,
                enable_gqa=enable_gqa,
            )
        return out.transpose(1, 2).contiguous()

    @staticmethod
    def _run_laser_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        query_offset: int,
        reshard_mode: ReshardMode,
    ) -> torch.Tensor:
        """The A3 kernel selects Laser or FA per sample using its unpadded key length."""
        bounds = attn_meta.cu_host[: len(attn_meta.lengths) + 1]
        q, k, v = (tensor.squeeze(0) for tensor in (q, k, v))
        if _rectangular_kv(reshard_mode):
            # Clip cumulative offsets to the query shard; KV offsets stay global.
            query_ends = [min(q.size(0), max(0, end - query_offset)) for end in bounds]
            kv_ends = bounds
        else:
            query_ends = [0, *(end for start, end in zip(bounds[:-1], bounds[1:], strict=True) if end > start)]
            kv_ends = None
        valid = query_ends[-1]
        valid_out = (
            kernels.laser_attention_tnd(
                q[:valid].contiguous(), k[: bounds[-1]].contiguous(), v[: bounds[-1]].contiguous(), query_ends, kv_ends
            )
            if valid
            else q[:0]
        )
        if valid_out.size(0) < q.size(0):
            pad = q.new_zeros((q.size(0) - valid_out.size(0), q.size(1), q.size(2)))
            valid_out = torch.cat((valid_out, pad), dim=0)
        return valid_out.unsqueeze(0)

    @staticmethod
    def _run_tnd_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        query_offset: int,
        reshard_mode: ReshardMode,
        use_laser: bool = False,
    ) -> torch.Tensor:
        """Keep GQA compact and exclude padded or unrelated sample rows."""
        if q.size(0) != 1:
            raise ValueError("JoyOV2 packed TND attention expects one packed batch")
        bounds = attn_meta.cu_host[: len(attn_meta.lengths) + 1]
        q, k, v = (tensor.squeeze(0) for tensor in (q, k, v))

        def run(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            query_ends: list[int],
            kv_ends: list[int],
        ) -> torch.Tensor:
            return kernels.vision_fusion_attention(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                actual_seq_qlen=query_ends,
                actual_seq_kvlen=kv_ends,
                num_heads=query.size(1),
                scale=query.size(-1) ** -0.5,
            )

        if _rectangular_kv(reshard_mode):
            query_limit = query_offset + q.size(0)
            outputs = []
            query_ends = [0]
            for start, end in zip(bounds[:-1], bounds[1:], strict=True):
                q_start = max(start, query_offset) - query_offset
                q_end = min(end, query_limit) - query_offset
                query_ends.append(query_ends[-1] + max(0, q_end - q_start))
                if not use_laser and q_end > q_start:
                    outputs.append(run(q[q_start:q_end], k[start:end], v[start:end], [q_end - q_start], [end - start]))
            if use_laser and query_ends[-1]:
                valid_out = kernels.laser_attention_tnd_split(
                    q[: query_ends[-1]].contiguous(),
                    k[: bounds[-1]].contiguous(),
                    v[: bounds[-1]].contiguous(),
                    query_ends,
                    bounds,
                )
            else:
                valid_out = torch.cat(outputs, dim=0) if outputs else q[:0]
        else:
            valid = bounds[-1]
            ends = [end for start, end in zip(bounds[:-1], bounds[1:], strict=True) if end > start]
            if use_laser and valid:
                valid_out = kernels.laser_attention_tnd(
                    q[:valid].contiguous(),
                    k[:valid].contiguous(),
                    v[:valid].contiguous(),
                    [0, *ends],
                )
            else:
                valid_out = run(q[:valid], k[:valid], v[:valid], ends, ends) if valid else q[:0]
        if valid_out.size(0) < q.size(0):
            pad = q.new_zeros((q.size(0) - valid_out.size(0), q.size(1), q.size(2)))
            valid_out = torch.cat((valid_out, pad), dim=0)
        return valid_out.unsqueeze(0)

    @staticmethod
    def _run_fusion_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_meta: AttentionMeta,
        query_offset: int,
        reshard_mode: ReshardMode,
    ) -> torch.Tensor:
        """Run BSND fusion with the same sample and query-shard boundaries."""
        bounds = attn_meta.cu_host
        lengths = attn_meta.lengths
        if (
            not _rectangular_kv(reshard_mode)
            and len(lengths) > 1
            and lengths[0] > 0
            and lengths.count(lengths[0]) == len(lengths)
            and q.size(1) == bounds[-1]
        ):
            batch_shape = (len(lengths), lengths[0])
            q, k, v = (tensor.squeeze(0).unflatten(0, batch_shape) for tensor in (q, k, v))
            return kernels.fusion_attention_bsnd(q, k, v).flatten(0, 1).unsqueeze(0)

        if len(bounds) > 2 or k.size(1) != bounds[-1] or _rectangular_kv(reshard_mode):
            query_limit = query_offset + q.size(1)
            outputs = []
            for start, end in zip(bounds[:-1], bounds[1:], strict=True):
                if end <= start:
                    raise ValueError(f"fusion attention empty sample: [{start}, {end})")
                query_start = max(start, query_offset) - query_offset
                query_end = min(end, query_limit) - query_offset
                if query_start < query_end:
                    outputs.append(
                        kernels.fusion_attention_bsnd(q[:, query_start:query_end], k[:, start:end], v[:, start:end])
                    )
            tail = min(q.size(1), max(0, query_limit - bounds[-1]))
            if tail:
                outputs.append(q.new_zeros((q.size(0), tail, q.size(2), q.size(3))))
            out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=1)
        else:
            out = kernels.fusion_attention_bsnd(q, k, v)
        return out

    def forward(
        self,
        x: torch.Tensor,  # [B, S, H]
        rope: RopeInput,
        attn_meta: AttentionMeta,
        tail_norm: AttnTailNorm | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run gated attention over one SP-local sequence shard.

        With ``tail_norm`` and a call the fused tail supports, the reshard, gate, ``to_out``
        projection and the block's two norms run in one operator, and the block's ``h`` and
        ``ffn_in`` come back in place of the projection.
        """
        sp_size = attn_meta.sp_size
        reshard_mode = self._reshard_mode(sp_size)
        b, s = x.size(0), x.size(1)
        use_gate_stream = False
        fuse_frontend = (
            self._fuse_qkv_frontend
            and x.device.type == "npu"
            and x.dtype == torch.bfloat16
            and b == 1
            and 0 < s <= 2**31 - 1
            and len(rope) == 3
        )
        # With the all-to-all fused too, q, k and v come back in the head-sharded layout of the
        # Ulysses reshard, exchanged over the Ulysses group: the whole SP group, or its U-group
        # under ulysses{U}ring{R}. `_reshard_qkv` is then skipped; a ring mode still starts its
        # K/V exchange afterwards.
        ulysses_size = self._usp_u_size if reshard_mode == "usp" else sp_size
        fused_alltoall = (
            fuse_frontend
            and self._fuse_qkv_alltoall
            and ulysses_size in _QKV_ALLTOALL_WORLD_SIZES
        )

        if fused_alltoall:
            hcom, tag = _qkv_alltoall_tag(self._ulysses_group, x.device)
            q, k, v, gate = kernels.qkv_projection_rmsnorm_rope_gate_alltoall(
                x.contiguous(),
                self.to_qkv.linear.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                rope[2],
                hcom,
                ulysses_size,
                tag,
                self.local_heads,
                self.local_kv_heads,
            )
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            gate_s = gate.unsqueeze(-1)
        elif fuse_frontend:
            q, k, v, gate = kernels.qkv_projection_rmsnorm_rope_gate(
                x.contiguous(),
                self.to_qkv.linear.weight,
                self.norm_q.weight,
                self.norm_k.weight,
                rope[2],
                self.local_heads,
                self.local_kv_heads,
            )
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            gate_s = gate.unsqueeze(-1)
        elif self.to_gate is None:
            qkv, gate = self.to_qkv(x).split((self.local_q_size + self.local_kv_size, self.local_heads), dim=-1)
            q, k, v = self._split_qkv_rope(qkv.contiguous(), rope)
            gate_s = torch.sigmoid(gate).unsqueeze(-1)
        else:
            qkv = self.to_qkv(x)
            use_gate_stream = x.device.type == "npu"
            if use_gate_stream:
                gs = gate_stream(x.device)
                cur = torch.npu.current_stream(x.device)
                gs.wait_stream(cur)
                with torch.npu.stream(gs):
                    gate_s = self._gate_out_view(x, b, s)
                    torch.sigmoid(self.to_gate(x), out=gate_s.view(b, s, self.local_heads))
            else:
                gate_s = self._project_gate(x)
            q, k, v = self._split_qkv_rope(qkv, rope)
        if fused_alltoall and reshard_mode == "usp":
            q, k, v, query_offset = self._reshard_usp_fused(q, k, v)
        elif fused_alltoall:
            query_offset = 0
        else:
            q, k, v, query_offset = self._reshard_qkv(q, k, v, sp_size, reshard_mode)

        # The fused tail reshardes the attention output itself, so a block that asked for it
        # gets the output before that step and the reshard runs after the tail only when the
        # fused tail could not serve the call.
        fused_tail = tail_norm is not None and self._fuse_attn_tail
        if self._usp and reshard_mode == "usp" and (self._ring_kv_wait is not None or self._ring_kv_p2p):
            out = self._run_usp_ring_laser(q, k, v, attn_meta)
            # The fused tail does the U-group all-to-all of the output itself.
            if fused_tail and self._attn_tail_ready(out, gate_s, s, reshard_mode, ulysses_size):
                if use_gate_stream:
                    cur.wait_stream(gs)
                return self._fused_attn_tail(out, gate_s, b, s, tail_norm)
            if tail_norm is not None:
                _attn_tail_unsupported()
            out = collectives.all_to_all_4D(out, 1, 2, USP_U_GROUP)
        else:
            bsnd_bounds = (
                self._laser_bsnd_ulysses_bounds(q, k, v, attn_meta, s, sp_size) if reshard_mode == "ulysses" else None
            )
            # Laser-BSND reshardes its output itself unless the fused tail is to take it; the
            # interleaved variant transfers between its Laser steps and cannot hold it back.
            bsnd_reshards = bsnd_bounds is not None and (not fused_tail or self._interleave_laser_a2a)
            if bsnd_bounds is not None:
                out = self._run_laser_bsnd_ulysses(q, k, v, bsnd_bounds, s, sp_size, reshard=bsnd_reshards)
            else:
                out = self._run_attention(q, k, v, attn_meta, query_offset, reshard_mode)

            if fused_tail and not bsnd_reshards and self._attn_tail_ready(out, gate_s, s, reshard_mode, sp_size):
                if use_gate_stream:
                    cur.wait_stream(gs)
                return self._fused_attn_tail(out, gate_s, b, s, tail_norm)
            if tail_norm is not None:
                _attn_tail_unsupported()

            if not bsnd_reshards:
                if reshard_mode == "ulysses":
                    out = collectives.all_to_all_4D(out, 1, 2, self.sp_group)
                elif reshard_mode == "usp":
                    out = collectives.all_to_all_4D(out, 1, 2, USP_U_GROUP)

        if use_gate_stream:
            cur.wait_stream(gs)
        out = out.reshape(b, out.size(1), self.local_heads, self.head_dim)
        out.mul_(gate_s)
        return self.to_out(out.reshape(b, s, self.local_q_size))

    def _attn_tail_ready(
        self, out: torch.Tensor, gate_s: torch.Tensor, s: int, reshard_mode: str, sp_size: int
    ) -> bool:
        """Whether the fused tail can serve this call; resolves the communicator it needs.

        Inference only: the operator is not differentiable and writes reused buffers. ``b`` must be
        1: the operator reads each sender's tokens as one contiguous row block of the flattened
        [b, S] row space, which is the chunking of ``all_to_all_4D`` only for one packed batch.
        """
        if not self._fuse_attn_tail or torch.is_grad_enabled() or out.size(0) != 1:
            return False
        if out.device.type != "npu" or out.dtype != torch.bfloat16:
            return False
        # ``sp_size`` is the number of ranks of the Ulysses group the output is exchanged over.
        if reshard_mode not in ("ulysses", "usp") or sp_size not in _ATTN_TAIL_WORLD_SIZES:
            return False
        # The head shard of the reshard is the TP-local heads split evenly over those ranks, and
        # the rows each rank receives are the s tokens of its gate rows.
        if self.local_heads != out.size(-2) * sp_size or out.size(-1) != self.head_dim:
            return False
        if out.size(1) != s * sp_size or gate_s.numel() != s * self.local_heads:
            return False
        self._attn_tail_hcom = _attn_tail_hcom(self._ulysses_group, out.device)
        return self._attn_tail_hcom is not None

    def _fused_attn_tail(
        self, out: torch.Tensor, gate_s: torch.Tensor, b: int, s: int, tail_norm: AttnTailNorm
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reshard, gate, project and normalise in one operator; the block's h and ffn_in."""
        global _ATTN_TAIL_LOGGED
        hidden = self.to_out.linear.out_features
        heads_per_rank = out.size(-2)
        # x1 is the attention output in head-shard layout [S_full, HL * D]: chunk r of the reshard
        # is source rank r's rows and its columns run r * HL * D + h * D + d, the layout the
        # operator reads. The gate is this rank's [s, local_heads].
        x1 = out.reshape(out.size(1), heads_per_rank * self.head_dim)
        gate = gate_s.reshape(s, self.local_heads)
        if not _ATTN_TAIL_LOGGED:
            _ATTN_TAIL_LOGGED = True
            logger.info(
                "joyo_v2: fused attention tail (AlltoallGateMatmulRmsnormGateAdd) on %s: x1 %s, gate %s, x2 %s",
                out.device,
                tuple(x1.shape),
                tuple(gate.shape),
                tuple(self.to_out.linear.weight.shape),
            )
        y, h, ffn_in = _attn_tail_bufs((s, hidden), out.dtype, out.device)
        kernels.attn_tail_alltoall_gate_matmul_rmsnorm(
            x1,
            self.to_out.linear.weight,
            gate,
            tail_norm.residual.contiguous().view(s, hidden),
            tail_norm.norm_weight,
            tail_norm.gate_table.contiguous(),
            tail_norm.next_weight,
            tail_norm.scale.contiguous(),
            tail_norm.shift.contiguous(),
            tail_norm.ids.to(torch.int64),
            self._attn_tail_hcom,
            heads_per_rank,
            self.head_dim,
            tail_norm.eps,
            y,
            h,
            ffn_in,
        )
        return h.view(b, s, hidden), ffn_in.view(b, s, hidden)

    def load_weights(self, state_dicts: list, rank: int, world: int) -> None:
        self.to_qkv.load_full(state_dicts, "to_qkv", rank, world)
        self._load_gate_weight(state_dicts, "to_qkv", rank, world)
        self.to_out.load_full(state_dicts, "to_out", rank, world)
        loaded = {"norm_q.weight": False, "norm_k.weight": False}
        params = {
            "norm_q.weight": self.norm_q.weight,
            "norm_k.weight": self.norm_k.weight,
        }
        for state_dict in state_dicts:
            for name in loaded:
                if not loaded[name] and state_dict.has(name):
                    params[name].data.copy_(state_dict.get_tensor(name))
                    loaded[name] = True
        require_loaded(loaded, type(self).__name__)

    def _load_gate_weight(self, state_dicts: list, prefix: str, rank: int, world: int) -> None:
        """Extract the packed checkpoint's trailing gate section for this rank."""
        packed_out = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim + self.num_heads
        loaded = False
        for state_dict in state_dicts:
            full = f"{prefix}.weight"
            if not loaded and state_dict.has(full):
                tensor = state_dict.get_tensor(full)
                if tensor.size(0) != packed_out:
                    raise RuntimeError(f"packed QKV+gate weight has {tensor.size(0)} rows, expected {packed_out}")
                if self.to_gate is not None:
                    gate = tensor[(self.num_heads + 2 * self.num_kv_heads) * self.head_dim :]
                    self.to_gate.linear.weight.data.copy_(_shard_column(gate, rank, world))
                loaded = True
        require_loaded({"weight": loaded}, f"{prefix}.gate")


class JoyOV2TransformerBlock(nn.Module):
    """Single JoyOV2 block: modulated attention + sandwich norms + FFN/MoE."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ffn_hidden_size: int,
        norm_eps: float,
        sandwich_norm: bool,
        modulation: bool,
        use_moe: bool,
        moe_hidden_size: int,
        num_experts: int,
        top_p: float,
        share_expert_dim: int,
        routed_scaling_factor: float,
        sp_group: str | None,
        tp_size: int = 1,
        sp_mode: str = "ulysses",
        ep_group: torch.distributed.ProcessGroup | None = None,
        moe_tp_group: torch.distributed.ProcessGroup | None = None,
        expert_weight_nz: bool = False,
        overlap_dispatch: bool = False,
        mega_moe_ec_ep: int = 0,
        a3_attention: bool = False,
        enable_qkv_frontend: bool = False,
        enable_split_qkv_rope: bool = False,
        enable_qkv_alltoall: bool = False,
        enable_attn_tail_fusion: bool = False,
        ada_rms_norm: Callable[..., torch.Tensor] | None = None,
        interleave_laser_a2a: bool = False,
        use_npu_ops: bool = False,
        routing_pack: bool = False,
        enable_laser_bsnd: bool = False,
        ep_group_name: str = EP_GROUP,
        host_local_ep: bool = False,
        attention_backend: str = "laser_auto",
        laser_min_seq_len: int = 8192,
    ) -> None:
        super().__init__()
        self.sandwich_norm = sandwich_norm
        self.modulation = modulation
        self.use_moe = use_moe
        self.tp_size = tp_size
        self._fuse_rms = hidden_size == 6144 and norm_eps == 1e-6
        self._fuse_attn_tail = enable_attn_tail_fusion
        self._ada_rms_norm = ada_rms_norm

        self.norm1 = RMSNorm(hidden_size, norm_eps)
        self.norm2 = RMSNorm(hidden_size, norm_eps)
        if sandwich_norm:
            self.norm1_post = RMSNorm(hidden_size, norm_eps)
            self.norm2_post = RMSNorm(hidden_size, norm_eps)
        if modulation:
            self.mod = JoyOV2Modulate(hidden_size, 6)
        self.attn = JoyOV2Attention(
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            norm_eps,
            sp_group,
            tp_size,
            sp_mode,
            a3_attention=a3_attention,
            enable_qkv_frontend=enable_qkv_frontend,
            enable_split_qkv_rope=enable_split_qkv_rope,
            enable_qkv_alltoall=enable_qkv_alltoall,
            enable_attn_tail_fusion=enable_attn_tail_fusion,
            interleave_laser_a2a=interleave_laser_a2a,
            enable_laser_bsnd=enable_laser_bsnd,
            attention_backend=attention_backend,
            laser_min_seq_len=laser_min_seq_len,
        )
        if use_moe:
            self.ff = JoyOV2MoEFeedForward(
                hidden_size,
                moe_hidden_size,
                num_experts,
                top_p,
                share_expert_dim,
                routed_scaling_factor,
                ep_group,
                moe_tp_group,
                use_npu_ops=use_npu_ops,
                expert_weight_nz=expert_weight_nz,
                routing_pack=routing_pack,
                ep_group_name=ep_group_name,
                host_local_ep=host_local_ep,
                overlap_dispatch=overlap_dispatch,
                mega_moe_ec_ep=mega_moe_ec_ep,
            )
        else:
            self.ff = JoyOV2DenseFFN(hidden_size, ffn_hidden_size, tp_size)

    def _rms_norm_modulate(
        self, x: torch.Tensor, norm: RMSNorm, scale: torch.Tensor, shift: torch.Tensor
    ) -> torch.Tensor:
        if self._ada_rms_norm is not None:
            return self._ada_rms_norm(x, scale, shift, norm.weight, norm.eps)

        x_float = x.float()
        normalized = x_float * torch.rsqrt(x_float.pow(2).mean(-1, keepdim=True) + norm.eps)
        normalized = (normalized * norm.weight.float()).to(x.dtype)
        return torch.addcmul(shift, normalized, 1 + scale)

    def forward(
        self,
        x: torch.Tensor,  # [B, S, H]
        timestep_emb: torch.Tensor | None,  # [N, 6H]
        rope: RopeInput,
        attn_meta: AttentionMeta,
        token_sample_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scale_msa = gate_msa = shift_msa = None
        scale_mlp = gate_mlp = shift_mlp = None
        modulated = False
        if self.modulation and timestep_emb is not None:
            mods = self.mod(timestep_emb)
            scale_msa, gate_msa, shift_msa, scale_mlp, gate_mlp, shift_mlp = mods
            modulated = True

        s = x.size(1)
        sample_ids = token_sample_ids if token_sample_ids is not None else attn_meta.sample_ids
        ops = None
        if _HAS_TRITON and self._fuse_rms and x.device.type == "npu" and x.dtype == torch.bfloat16:
            from xllm.python.kernels_npu.triton import fused_rmsnorm as ops
        use_fused_rms = ops is not None and ops.supports_device(x.device)

        def expand(t: torch.Tensor) -> torch.Tensor:
            if sample_ids.numel() != s:
                raise ValueError(f"sample_ids length {sample_ids.numel()} != seq {s}")
            return t.index_select(0, sample_ids).unsqueeze(0)

        if modulated and use_fused_rms:
            if sample_ids.numel() != s:
                raise ValueError(f"sample_ids length {sample_ids.numel()} != seq {s}")
            attn_in = ops.indexed_rmsnorm_modulate(
                x.contiguous(),
                self.norm1.weight,
                scale_msa,
                shift_msa,
                sample_ids.contiguous(),
            )
        elif modulated:
            attn_in = self._rms_norm_modulate(x, self.norm1, expand(scale_msa), expand(shift_msa))
        else:
            attn_in = self.norm1(x)
        # The fused attention tail does the work of the modulated
        # `indexed_rmsnorm_gate_add_rmsnorm_modulate` below, so it only replaces that path.
        tail_norm = None
        if modulated and use_fused_rms and self.sandwich_norm and self._fuse_attn_tail:
            tail_norm = AttnTailNorm(
                residual=x,
                norm_weight=self.norm1_post.weight,
                gate_table=gate_msa,
                next_weight=self.norm2.weight,
                scale=scale_mlp,
                shift=shift_mlp,
                ids=sample_ids,
                eps=self.norm1_post.eps,
            )
        attn_out = self.attn(attn_in, rope, attn_meta, tail_norm=tail_norm)
        if isinstance(attn_out, tuple):
            h, ffn_in = attn_out
        elif use_fused_rms and self.sandwich_norm:
            if modulated:
                h, ffn_in = ops.indexed_rmsnorm_gate_add_rmsnorm_modulate(
                    attn_out.contiguous(),
                    self.norm1_post.weight,
                    gate_msa,
                    x.contiguous(),
                    self.norm2.weight,
                    scale_mlp,
                    shift_mlp,
                    sample_ids.contiguous(),
                )
            else:
                h, ffn_in = ops.rmsnorm_add_rmsnorm(
                    attn_out.contiguous(),
                    self.norm1_post.weight,
                    x.contiguous(),
                    self.norm2.weight,
                )
        else:
            if self.sandwich_norm:
                attn_out = self.norm1_post(attn_out)
            if modulated:
                h = torch.addcmul(x, attn_out, expand(gate_msa))
                ffn_in = self._rms_norm_modulate(h, self.norm2, expand(scale_mlp), expand(shift_mlp))
            else:
                h = x + attn_out
                ffn_in = self.norm2(h)
        if self.use_moe:
            ffn_out = self.ff(
                ffn_in,
                attn_meta.lengths,
                attn_meta.sample_ids,
                sp_size=attn_meta.sp_size,
                tp_size=self.tp_size,
                routing_meta=attn_meta.ec_routing,
            )
        else:
            ffn_out = self.ff(ffn_in)
        if use_fused_rms and self.sandwich_norm:
            if modulated:
                return ops.indexed_rmsnorm_gate_add(
                    ffn_out.contiguous(),
                    self.norm2_post.weight,
                    gate_mlp,
                    h.contiguous(),
                    sample_ids.contiguous(),
                )
            return ops.rmsnorm_add(ffn_out.contiguous(), self.norm2_post.weight, h.contiguous())
        if self.sandwich_norm:
            ffn_out = self.norm2_post(ffn_out)
        if modulated:
            return torch.addcmul(h, ffn_out, expand(gate_mlp))
        return h + ffn_out

    def load_weights(
        self,
        state_dicts: list,
        rank: int,
        world: int,
    ) -> None:
        loaded = {"norm1.weight": False, "norm2.weight": False}
        if self.sandwich_norm:
            loaded["norm1_post.weight"] = False
            loaded["norm2_post.weight"] = False
        params = {
            "norm1.weight": self.norm1.weight,
            "norm2.weight": self.norm2.weight,
        }
        if self.sandwich_norm:
            params["norm1_post.weight"] = self.norm1_post.weight
            params["norm2_post.weight"] = self.norm2_post.weight
        for state_dict in state_dicts:
            for name in loaded:
                if not loaded[name] and state_dict.has(name):
                    params[name].data.copy_(state_dict.get_tensor(name))
                    loaded[name] = True
        require_loaded(loaded, type(self).__name__)
        if self.modulation:
            self.mod.load_weights(prefixed(state_dicts, "mod."))
        self.attn.load_weights(prefixed(state_dicts, "attn."), rank, world)
        self.ff.load_weights(prefixed(state_dicts, "ff."), rank, world)


class JoyOV2Transformer3DModel(DiTComponentBase, SequenceParallelMixin):
    """T2VA triple-stream DiT with three refiner streams and packed mix MoE layers.

    Set use_mega_moe_ec in the transformer config to enable the A3 MoE path.
    For replicated experts, host_local_ep_size is the EP width of each replica.
    """

    def __init__(
        self,
        config: dict,
        sp_group: str | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        sp_mode: str = "ulysses",
        attention_backend: str = "laser_auto",
        laser_min_seq_len: int = 8192,
    ) -> None:
        DiTComponentBase.__init__(self)
        SequenceParallelMixin.__init__(self, sp_group=sp_group)
        self._attention_backend = resolve_attention_backend(attention_backend)
        self._laser_min_seq_len = resolve_laser_min_rows(laser_min_seq_len)
        self._dtype = dtype if dtype is not None else torch.bfloat16
        self._device = device
        self._rolling_weights: JoyORollingWeights | None = None
        self._rolling_with_text: tuple[nn.Module, ...] = ()
        self._rolling_without_text: tuple[nn.Module, ...] = ()
        self._request_attn_meta: PackedAttentionMeta | None = None
        self._cached_text_input: torch.Tensor | None = None
        self._cached_text_emb: torch.Tensor | None = None
        self._sp_output_layout: JoyoSPOutputLayout | None = None
        self._refiner_mix_layout: JoyoSPLayout | None = None
        self._mix_rope_cache: tuple[torch.Tensor, torch.dtype, bool, RopeInput] | None = None
        self._cfg_pixel_meta: AttentionMeta | None = None
        self._cfg_audio_meta: AttentionMeta | None = None
        self._text_refiner_meta: AttentionMeta | None = None
        self._text_refiner_local = False
        self._audio_refiner_meta: AttentionMeta | None = None
        self._audio_refiner_local = False
        use_npu_ops = device is not None and device.type == "npu"
        self._native_qkv_enabled = use_npu_ops and kernels.supports_qkv_projection_rmsnorm_rope_gate(device)
        # Fused operators ship per SoC. Resolve them once here; the blocks
        # receive the selected path instead of re-deciding per forward.
        ada_rms_norm = kernels.ada_rms_norm if use_npu_ops and kernels.supports_ada_rms_norm(device) else None
        fused_split_qkv = (
            use_npu_ops
            and getattr(kernels, "split_qkv_norm_rope", None) is not None
            and kernels.supports_split_qkv_norm_rope(device)
        )
        if use_npu_ops and ada_rms_norm is None:
            logger.warning("ada_rms_norm is enabled but unavailable on %s; using the eager modulation", device)
        if use_npu_ops and not fused_split_qkv:
            logger.warning("split_qkv_norm_rope is enabled but unavailable on %s; using the eager QKV split", device)
        # USP modes (ulysses{U}ring{R}, R >= 2) share ring Laser; ulysses ignores it.

        self.hidden_size = int(config.get("hidden_size", 6144))
        self.num_heads = int(config.get("num_attention_heads", 48))
        self.num_kv_heads = int(config.get("num_kv_heads", 16))
        self.head_dim = int(config.get("head_dim", 128))
        self.num_layers = int(config.get("num_layers", 51))
        self.num_encoder_layers = int(config.get("num_encoder_layers", 2))
        self.num_experts = int(config.get("num_experts", 48))
        self.moe_hidden_size = int(config.get("moe_hidden_size", 4096))
        self.share_expert_dim = int(config.get("share_expert_dim", 8192))
        self.ffn_hidden_size = int(config.get("ffn_hidden_size", 16384))
        self.latent_channels = int(config.get("latent_channels", 128))
        self.text_dim = int(config.get("text_dim", 5120))
        self.rope_theta = float(config.get("rope_theta", 10000.0))
        # The checkpoint stores null for unset optionals (diffusers
        # convention); ModelArgs on the C++ side heals null the same way.
        self.mrope_section = [int(v) for v in (config.get("mrope_section") or [16, 24, 24])]
        # Lazy FP32 cache, excluded from state_dict.
        self._inv_freq: torch.Tensor | None = None
        self.norm_eps = float(config.get("norm_eps", 1e-6))
        self.sandwich_norm = bool(config.get("sandwich_norm", True))
        self.top_p = float(config.get("top_p", 0.125))
        self.routed_scaling_factor = float(config.get("routed_scaling_factor", 10.0))

        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_attention_heads*head_dim ({self.num_heads * self.head_dim}) != hidden_size ({self.hidden_size})"
            )

        tp_size = tp_group_size(device)
        self.tp_size = tp_size
        self.tp_rank = tp_group_rank(device)
        ep_group = collectives.named_group(EP_GROUP, device) if device is not None else None
        moe_tp_group = collectives.named_group(MOE_TP_GROUP, device) if device is not None else None
        sp_size = collectives.named_group_size(sp_group, device) if sp_group is not None and device is not None else 1
        ep_size, _ = _group_size_rank(ep_group)
        moe_tp_size, _ = _group_size_rank(moe_tp_group)
        ep_group_name = EP_GROUP
        host_local_ep = False
        topology = parse_usp_mode(sp_mode)
        if topology is not None:
            if device is None or sp_group is None:
                raise ValueError(f"{sp_mode} requires an initialized dit_sp group")
            if tp_size != 1:
                raise ValueError(f"{sp_mode} requires tp=1, got {tp_size}")
            if sp_size != topology.sp_size:
                raise ValueError(f"{sp_mode} requires dit_sp={topology.sp_size}, got {sp_size}")
            if self.num_heads % topology.u_size or self.num_kv_heads % topology.u_size:
                raise ValueError(f"{sp_mode} requires attention and KV heads divisible by {topology.u_size}")
            init_usp_process_groups(sp_group, device, topology.u_size, topology.r_size)
            if topology.cross_host:
                ep_group = collectives.named_group(USP_U_GROUP, device)
                # Expert matrices stay whole. The C++ dit_moe_tp group is unused.
                moe_tp_group = None
                ep_size, _ = _group_size_rank(ep_group)
                moe_tp_size = 1
                ep_group_name = USP_U_GROUP
                host_local_ep = True
                logger.info(
                    "JoyOV2 %s MoE host-local EP=%s, experts replicated across hosts",
                    sp_mode,
                    ep_size,
                )
            else:
                logger.info(
                    "JoyOV2 %s attention U=%s R=%s, MoE stays ep=%s moe_tp=%s",
                    sp_mode,
                    topology.u_size,
                    topology.r_size,
                    ep_size,
                    moe_tp_size,
                )
        elif tp_size == 1 and moe_tp_size == 1:
            if ep_size not in (1, sp_size):
                raise ValueError("JoyOV2 requires ep=sp or pure SP with ep=moe_tp=1")
        elif ep_size != sp_size or moe_tp_size != tp_size:
            raise ValueError("JoyOV2 requires ep=sp and moe_tp=tp")
        if not is_cross_host_usp(sp_mode):
            if ep_size > 1 and collectives.named_group_ranks(sp_group, device) != collectives.named_group_ranks(
                EP_GROUP, device
            ):
                raise ValueError("JoyOV2 SP/EP require identical ordered ranks")
            if moe_tp_size > 1 and collectives.named_group_ranks(TP_GROUP, device) != collectives.named_group_ranks(
                MOE_TP_GROUP, device
            ):
                raise ValueError("JoyOV2 tp and moe_tp require identical ordered ranks")
        self.sp_mode = sp_mode
        if not is_ulysses_mode(self.sp_mode) and not is_usp_mode(self.sp_mode):
            raise ValueError(f"Unsupported JoyOV2 sequence mode: {self.sp_mode}")
        # Both fused operators exchange the attention heads over the Ulysses group: the whole SP
        # group of `ulysses` and ulysses{U}ring1, or the U-group of ulysses{U}ring{R}, which the
        # lines above have just created. The ring exchange that follows in the ring modes is not
        # part of them. The operators take groups of 2, 4, 8 or 16 ranks, so a U of 1 has nothing
        # to fuse.
        fused_group = USP_U_GROUP if is_usp_mode(self.sp_mode) else sp_group
        fused_comm_mode = (
            sp_group is not None
            and collectives.named_group_size(fused_group, device) in _QKV_ALLTOALL_WORLD_SIZES
        )
        if (_QKV_ALLTOALL_ENABLED or _ATTN_TAIL_FUSION_ENABLED) and not fused_comm_mode:
            logger.warning(
                "joyo_v2: XLLM_JOYO_QKV_ALLTOALL and XLLM_JOYO_ATTN_TAIL_FUSION are ignored under %s: "
                "the Ulysses group must have 2, 4, 8 or 16 ranks",
                self.sp_mode,
            )
        # Opt-in: the Ulysses head all-to-all of the fused frontend runs inside the operator. The
        # group's communicator is brought up here, once per process.
        self._qkv_alltoall_enabled = (
            _QKV_ALLTOALL_ENABLED
            and fused_comm_mode
            and self._native_qkv_enabled
            and kernels.supports_qkv_projection_rmsnorm_rope_gate_alltoall(device)
            and _qkv_alltoall_domain(fused_group, device)
        )
        # Opt-in: the tail of the attention (all-to-all, gate, to_out and the block's two norms)
        # runs inside the operator, which then also returns the block's h and ffn_in.
        self._attn_tail_fusion_enabled = (
            _ATTN_TAIL_FUSION_ENABLED
            and fused_comm_mode
            and use_npu_ops
            and collectives.named_group_size(fused_group, device) in _ATTN_TAIL_WORLD_SIZES
            and kernels.supports_attn_tail_alltoall_gate_matmul_rmsnorm(device)
        )
        named = parse_named_sp_mode(self.sp_mode)
        if named is not None and named.r_size == 1:
            if tp_size != 1:
                raise ValueError(f"{self.sp_mode} requires tp=1, got {tp_size}")
            if sp_size != named.u_size:
                raise ValueError(f"{self.sp_mode} requires dit_sp={named.u_size}, got {sp_size}")
        if is_ulysses_mode(self.sp_mode):
            ulysses_heads = tp_size * sp_size
            if self.num_heads % ulysses_heads or self.num_kv_heads % ulysses_heads:
                raise ValueError("Ulysses requires attention and KV heads divisible by TP size times SP size")
        self.sp_size = sp_size

        self.use_mega_moe_ec = False
        a3_attention = expert_weight_nz = overlap_dispatch = self.routing_pack = False
        if use_npu_ops:
            import xllm_runtime

            a3_attention = self.head_dim == 128 and xllm_runtime.is_ascend_a3()
            expert_weight_nz = (
                self._dtype == torch.bfloat16
                and self.hidden_size % 16 == 0
                and (self.moe_hidden_size // moe_tp_size) % 16 == 0
                and xllm_runtime.supports_expert_bmm_nz()
            )
            mega_requested = config.get("use_mega_moe_ec", False) is True or os.getenv("JOYO_MEGA_MOE") == "1"
            if mega_requested:
                host_ep = int(config.get("host_local_ep_size", ep_size))
                if host_ep <= 0 or sp_size % host_ep or sp_size // host_ep not in (1, 2, 3):
                    raise ValueError("host_local_ep_size must divide SP into one, two or three replicas")
                self._configure_mega_moe_ec(ep_size, moe_tp_size, expert_weight_nz, host_ep)
                if not self.use_mega_moe_ec:
                    raise RuntimeError("JoyOV2 MegaMoE EC was requested but this topology or runtime cannot run it")
            if _HAS_TRITON and self.num_experts == 48 and self.top_p > 0:
                from xllm.python.kernels_npu.triton import expert_choice_routing

                self.routing_pack = expert_choice_routing.supports_device(device)

        def column(in_f: int, out_f: int, bias: bool = True) -> ColumnParallelLinear:
            return ColumnParallelLinear(in_f, out_f, bias=bias, gather_output=True, tp_size=tp_size)

        self.x_embedder = column(self.latent_channels, self.hidden_size)
        self.audio_embedder = column(self.latent_channels, self.hidden_size)
        self.context_embedder_norm = RMSNorm(self.text_dim, self.norm_eps)
        self.context_embedder_proj = column(self.text_dim, self.hidden_size)
        # Checkpoint: time_embedder.linear_1 / linear_2 (no bias)
        self.time_embedder_linear_1 = column(256, self.hidden_size, bias=False)
        self.time_embedder_linear_2 = column(self.hidden_size, self.hidden_size * 6, bias=False)
        self.proj_out_norm = RMSNorm(self.hidden_size, self.norm_eps)
        self.proj_out_linear = column(self.hidden_size, self.latent_channels)
        self.audio_proj_out_norm = RMSNorm(self.hidden_size, self.norm_eps)
        self.audio_proj_out_linear = column(self.hidden_size, self.latent_channels)

        def make_block(
            modulation: bool,
            use_moe: bool,
            enable_laser_bsnd: bool = False,
            interleave_laser_a2a: bool = False,
        ) -> JoyOV2TransformerBlock:
            return JoyOV2TransformerBlock(
                self.hidden_size,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.ffn_hidden_size,
                self.norm_eps,
                self.sandwich_norm,
                modulation,
                use_moe,
                self.moe_hidden_size,
                self.num_experts,
                self.top_p,
                self.share_expert_dim,
                self.routed_scaling_factor,
                sp_group,
                tp_size,
                sp_mode=self.sp_mode,
                ep_group=ep_group,
                moe_tp_group=moe_tp_group,
                expert_weight_nz=expert_weight_nz,
                overlap_dispatch=overlap_dispatch,
                mega_moe_ec_ep=self._mega_moe_ec_shape[0] if self.use_mega_moe_ec else 0,
                a3_attention=a3_attention,
                enable_qkv_frontend=self._native_qkv_enabled,
                enable_qkv_alltoall=self._qkv_alltoall_enabled,
                enable_attn_tail_fusion=self._attn_tail_fusion_enabled,
                enable_split_qkv_rope=fused_split_qkv,
                ada_rms_norm=ada_rms_norm,
                interleave_laser_a2a=interleave_laser_a2a,
                use_npu_ops=use_npu_ops,
                routing_pack=self.routing_pack,
                enable_laser_bsnd=enable_laser_bsnd,
                ep_group_name=ep_group_name,
                host_local_ep=host_local_ep,
                attention_backend=self._attention_backend,
                laser_min_seq_len=self._laser_min_seq_len,
            )

        self.noise_refiner = nn.ModuleList(
            make_block(modulation=True, use_moe=False) for _ in range(self.num_encoder_layers)
        )
        self.context_text_refiner = nn.ModuleList(
            make_block(modulation=False, use_moe=False) for _ in range(self.num_encoder_layers)
        )
        self.audio_refiner = nn.ModuleList(
            make_block(modulation=True, use_moe=False) for _ in range(self.num_encoder_layers)
        )
        # Layer 0 is dense; layers 1..N-1 are Expert-Chosen MoE.
        interleave_laser_a2a = os.getenv("XLLM_JOYO_LASER_INTERLEAVE_A2A") == "1"
        self.transformer_blocks = nn.ModuleList(
            make_block(
                modulation=True,
                use_moe=layer_index > 0,
                enable_laser_bsnd=True,
                interleave_laser_a2a=interleave_laser_a2a,
            )
            for layer_index in range(self.num_layers)
        )

        self.to(self._dtype)

    def _configure_mega_moe_ec(self, ep_size: int, moe_tp_size: int, expert_weight_nz: bool, host_ep: int) -> None:
        """Use the same weight layout as the JoyOV2 expert loader."""
        import xllm_runtime

        if not (
            xllm_runtime.is_ascend_a3()
            and ep_size == host_ep
            and self.tp_size == moe_tp_size == 1
            and self._dtype == torch.bfloat16
        ):
            return
        if not hasattr(xllm_runtime, "MegaMoEECWindow"):
            raise RuntimeError("Build xLLM with the MegaMoE EC operator package and SHMEM headers")
        shape = (host_ep, self.num_experts, self.hidden_size, self.moe_hidden_size, self.share_expert_dim)
        if not (
            all(0 < size < 1 << 32 for size in shape)
            and 0 < self.top_p <= 1
            and xllm_runtime.MegaMoEECWindow.supports(shape)
        ):
            return

        self.use_mega_moe_ec = True
        self._mega_moe_ec_shape = shape
        self._mega_moe_ec_nz = expert_weight_nz
        self._mega_moe_ec_lock = threading.Lock()
        self._mega_moe_ec_window = None
        self._mega_moe_ec_group = None

    def close_mega_moe_ec(self) -> None:
        """Call on all SP ranks before unloading the model or destroying the process group."""
        if not self.use_mega_moe_ec:
            return
        with self._mega_moe_ec_lock:
            if self._mega_moe_ec_window is not None:
                self._mega_moe_ec_window.close()
                self._mega_moe_ec_window = None
                self._mega_moe_ec_group = None

    def prepare_mega_moe_ec(self, meta: PackedAttentionMeta, resources: ExitStack) -> PackedAttentionMeta:
        """Lease the model's symmetric window for one denoising request."""
        if not self.use_mega_moe_ec:
            return meta
        import xllm_runtime

        mix = meta.mix
        lengths = mix.lengths
        tokens = sum(lengths)
        if self.training or torch.is_grad_enabled() or mix.sp_size != self.sp_size:
            return meta
        if not lengths or min(lengths) <= 0 or tokens >= 1 << 31:
            return meta
        # The SHMEM world is the full SP group. Cross-host USP keeps expert
        # shards on the host-local EP team, while scores still span every rank.
        group = collectives.named_group(self.sp_group or SP_GROUP, mix.sample_ids.device)
        if group is None:
            if self.sp_size == 1:
                return meta
            raise RuntimeError("MegaMoE EC requires an initialized sequence-parallel group")
        size, rank = _group_size_rank(group)
        if size != self.sp_size or not 0 <= rank < size:
            raise ValueError("MegaMoE EC group does not match the request")

        # Single-sample and distilled requests may have no cached routing metadata.
        routing = mix.ec_routing or _build_ec_routing_meta(lengths, mix.sample_ids, self.top_p)
        selected = routing.kept_columns.numel()
        if selected != sum(math.ceil(length * self.top_p) for length in lengths):
            raise ValueError("JoyOV2 expert-choice metadata differs from the sample capacities")
        shape, nz = self._mega_moe_ec_shape, self._mega_moe_ec_nz
        scale = self.routed_scaling_factor
        ep = shape[0]
        edp = size // ep

        if not self._mega_moe_ec_lock.acquire(blocking=False):
            raise RuntimeError("MegaMoE EC already has an active request")
        resources.callback(self._mega_moe_ec_lock.release)
        cached = self._mega_moe_ec_window
        device = mix.sample_ids.device
        api = xllm_runtime.MegaMoEECWindow

        def agree(layout: tuple[int, ...], rebuild: bool) -> bool:
            # MAX over (digest, -digest) checks both extrema and propagates any reset.
            key = (edp, shape, self.top_p, scale, nz, lengths, layout, cached is not None)
            digest = hashlib.sha256(repr(key).encode()).digest()
            reset = rebuild or self._mega_moe_ec_group is not group
            values = [int(reset), *digest, *(-v for v in digest)]
            control = torch.tensor(values, device=device, dtype=torch.int32)
            torch.distributed.all_reduce(control, op=torch.distributed.ReduceOp.MAX, group=group)
            reset_flag, *limits = control.tolist()
            if limits[: len(digest)] != [-v for v in limits[len(digest) :]]:
                raise RuntimeError("MegaMoE EC requires the same model and request layout on all ranks")
            return bool(reset_flag)

        def gather(values: list[int]) -> list[list[int]]:
            local = torch.tensor(values, device=device, dtype=torch.int64)
            peers = local.new_empty(size * local.numel())
            torch.distributed.all_gather_into_tensor(peers, local, group=group)
            return peers.view(size, -1).tolist()

        def exchange(uid: bytes) -> bytes:
            # Identical container hostnames do not establish locality. A shared kernel
            # boot ID also works on standalone hosts without SuperPod attributes.
            try:
                boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            except OSError:
                boot = ""
            host = int.from_bytes(hashlib.sha256(boot.encode()).digest()[:8], "little", signed=True) if boot else 0
            topology = [*api.topology(), host]
            packets = gather([*topology, *uid])
            _validate_mega_moe_ec_topology([row[: len(topology)] for row in packets], ep)
            return bytes(packets[0][len(topology) :])

        window = api.open(shape, tokens, selected, scale, nz, rank, edp, cached, agree, exchange)
        if window is None:
            raise RuntimeError("MegaMoE EC could not plan this request")
        if window is not cached:
            # Every rank must finish the mapping check before any rank frees its heap.
            for source, (peer,) in enumerate(gather([window.missing_peer])):
                if peer >= 0:
                    window.close()
                    raise RuntimeError(f"MegaMoE EC missing SHMEM MTE mapping from rank {source} to peer {peer}")
            self._mega_moe_ec_window = window
        self._mega_moe_ec_group = group
        request = _MegaMoEECRequest(lengths, size, rank, self.top_p, scale)

        def finish_request(exc_type: type[BaseException] | None, *_: object) -> None:
            request.active = False
            if exc_type is not None:
                # Rebuild collectively on the next request, never on one failed rank alone.
                self._mega_moe_ec_group = None
            window.finish()

        resources.push(finish_request)
        return meta._replace(mix=replace(mix, ec_routing=routing._replace(mega_moe_ec=request)))

    def prepare_rolling_load(self, device: torch.device, dtype: torch.dtype | None, num_slots: int) -> None:
        if device.type != "npu":
            raise ValueError("JoyOV2 rolling load requires an NPU")
        if dtype is not None and dtype != self._dtype:
            raise ValueError("JoyOV2 rolling load uses the dtype selected when loading the checkpoint")
        if self._rolling_weights is not None:
            if self._rolling_weights.device == device and self._rolling_weights.num_slots == num_slots:
                return
            raise RuntimeError("JoyOV2 rolling slots cannot change device or count after allocation")

        self._rolling_without_text = (*self.noise_refiner, *self.transformer_blocks)
        self._rolling_with_text = (*self.context_text_refiner, *self._rolling_without_text)

        def refresh_weight_views(block: nn.Module) -> None:
            if isinstance(block, JoyOV2TransformerBlock) and block.use_moe:
                if block.ff.use_mega_moe_ec:
                    block.ff._mega_moe_ec_rolling = True
                block.ff.refresh_expert_weight_views()

        self._rolling_weights = JoyORollingWeights(self._rolling_with_text, device, num_slots, refresh_weight_views)
        # Only the rolling stacks are bound to shared slots.
        self.audio_refiner.to(device=device)
        for module in self.children():
            if not isinstance(module, nn.ModuleList):
                module.to(device=device)

    def _apply(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        recurse: bool = True,
    ) -> JoyOV2Transformer3DModel:
        if self._rolling_weights is not None:
            raise RuntimeError("JoyOV2 rolling parameters must stay bound to their device slots")
        return super()._apply(fn, recurse)

    # ---- rope ---------------------------------------------------------------

    def _inv_freq_for(self, device: torch.device) -> torch.Tensor:
        """Cache inverse frequencies in FP32 to preserve large-angle precision."""
        inv = self._inv_freq
        if inv is None or inv.device != device:
            inv = 1.0 / (
                self.rope_theta
                ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
            )
            self._inv_freq = inv
        return inv

    def compute_freqs_cis(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Interleaved 3D MRoPE as [S, head_dim] packed [cos|sin]."""
        if position_ids.size(0) != 3:
            raise ValueError(f"MRoPE position_ids must be [3, S], got {position_ids.shape}")
        half = self.head_dim // 2
        inv_freq = self._inv_freq_for(position_ids.device)
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
        cos = freqs.cos()
        sin = freqs.sin()

        sec_h = self.mrope_section[1] if len(self.mrope_section) > 1 else 0
        sec_w = self.mrope_section[2] if len(self.mrope_section) > 2 else 0

        def pack(t: torch.Tensor) -> torch.Tensor:
            result = t[0].clone()
            for i in range(sec_h):
                idx = 1 + i * 3
                if idx < half:
                    result[..., idx] = t[1][..., idx]
            for i in range(sec_w):
                idx = 2 + i * 3
                if idx < half:
                    result[..., idx] = t[2][..., idx]
            return result

        return torch.cat([pack(cos), pack(sin)], dim=-1)

    @staticmethod
    def _pack_modalities(
        streams: list[torch.Tensor],
        lengths: list[list[int]],
    ) -> torch.Tensor:
        """Pack refiner outputs in sample-major order, reusing single CFG outputs."""
        samples = []
        for stream, lens in zip(streams, lengths):
            if stream.size(0) == lens[0] and len(lens) == 2 and lens[0] == lens[1]:
                # The pipeline mirrors the updated latent onto both CFG halves.
                # Text-independent refiners return one output for both samples.
                samples.append((stream, stream))
            else:
                samples.append(stream.split(lens, dim=0))
        return torch.cat([chunk for sample in zip(*samples) for chunk in sample], dim=0)

    # ---- forward -------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,  # [S, latent_channels] packed pixels
        text_embeddings: torch.Tensor,  # [T, text_dim] packed text
        timestep: torch.Tensor,  # [N]
        attn_meta: PackedAttentionMeta,
        audio_hidden_states: torch.Tensor | None = None,  # [A, latent_channels]
        audio_timestep: torch.Tensor | None = None,  # [N], DMD audio nodes
        *,
        preload_next_step: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rolling = self._rolling_weights
        if rolling is None:
            return self._forward_impl(
                hidden_states,
                text_embeddings,
                timestep,
                attn_meta,
                audio_hidden_states,
                audio_timestep,
            )
        with rolling.lock:
            text_cached = (
                self._request_attn_meta is attn_meta
                and self._cached_text_input is text_embeddings
                and self._cached_text_emb is not None
            )
            # Even on a cache miss, this step produces the text output for all
            # remaining steps. Start the next prefetch at Noise.
            rolling.begin_step(
                self._rolling_without_text if text_cached else self._rolling_with_text,
                next_blocks=self._rolling_without_text if preload_next_step else (),
            )
            return self._forward_impl(
                hidden_states,
                text_embeddings,
                timestep,
                attn_meta,
                audio_hidden_states,
                audio_timestep,
            )

    def _forward_impl(
        self,
        hidden_states: torch.Tensor,
        text_embeddings: torch.Tensor,
        timestep: torch.Tensor,
        attn_meta: PackedAttentionMeta,
        audio_hidden_states: torch.Tensor | None,
        audio_timestep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        dtype = hidden_states.dtype

        t_emb = timestep_embedding(timestep * 1000.0, 256).to(dtype)
        timestep_emb = self.time_embedder_linear_2(F.silu(self.time_embedder_linear_1(t_emb)))
        audio_timestep_emb = timestep_emb
        if audio_timestep is not None:
            audio_t_emb = timestep_embedding(audio_timestep * 1000.0, 256).to(dtype)
            audio_timestep_emb = self.time_embedder_linear_2(F.silu(self.time_embedder_linear_1(audio_t_emb)))

        text_lens = attn_meta.text.lengths
        pixel_lens = attn_meta.pixel.lengths
        audio_meta = attn_meta.audio
        has_audio = audio_meta is not None
        if has_audio != (audio_hidden_states is not None):
            raise ValueError("audio embeddings and audio metadata must be provided together")
        audio_lens = audio_meta.lengths if has_audio else None

        if self._request_attn_meta is not attn_meta or self._cached_text_input is not text_embeddings:
            self._request_attn_meta = attn_meta
            self._cached_text_input = text_embeddings
            self._cached_text_emb = None
            self._sp_output_layout = None
            self._refiner_mix_layout = None
            self._mix_rope_cache = None
            self._cfg_pixel_meta = _first_cfg_refiner_meta(attn_meta.pixel)
            self._cfg_audio_meta = _first_cfg_refiner_meta(attn_meta.audio) if attn_meta.audio is not None else None
            self._text_refiner_meta, self._text_refiner_local = self._refiner_meta(attn_meta.text, allow_local=True)
            raw_audio_meta = self._cfg_audio_meta if self._cfg_audio_meta is not None else attn_meta.audio
            if raw_audio_meta is not None:
                self._audio_refiner_meta, self._audio_refiner_local = self._refiner_meta(
                    raw_audio_meta, allow_local=True
                )
            else:
                self._audio_refiner_meta, self._audio_refiner_local = None, False

        # Text conditioning is invariant across denoise steps. Cache both the
        # projection and the complete refiner output once per request.
        text_emb = self._cached_text_emb
        if text_emb is None:
            text_emb = self._run_sp_stage(
                self.context_text_refiner,
                text_embeddings,
                None,
                self._text_refiner_meta,
                embedder=lambda value: self.context_embedder_proj(self.context_embedder_norm(value)),
                needs_sample_ids=False,
                gather_output=attn_meta.mix.sp_size == 1,
            )
            self._cached_text_emb = text_emb

        pixel_meta = self._cfg_pixel_meta
        pixel_source_meta = pixel_meta if pixel_meta is not None else attn_meta.pixel
        pixel_input = hidden_states[: pixel_lens[0]] if pixel_meta is not None else hidden_states
        pixel_emb = self._run_sp_stage(
            self.noise_refiner,
            pixel_input,
            timestep_emb,
            pixel_source_meta,
            embedder=self.x_embedder,
            gather_output=attn_meta.mix.sp_size == 1,
        )

        audio_emb = None
        if has_audio:
            audio_input = (
                audio_hidden_states[: audio_lens[0]] if self._cfg_audio_meta is not None else audio_hidden_states
            )
            audio_emb = self._run_sp_stage(
                self.audio_refiner,
                audio_input,
                audio_timestep_emb,
                self._audio_refiner_meta,
                embedder=self.audio_embedder,
                gather_output=attn_meta.mix.sp_size == 1,
            )
        lengths = [text_lens, pixel_lens]
        streams = [text_emb.squeeze(0), pixel_emb.squeeze(0)]
        if audio_emb is not None:
            lengths.append(audio_lens)
            streams.append(audio_emb.squeeze(0))
        if attn_meta.mix.sp_size > 1:
            if attn_meta.mix.sample_ids is None:
                raise ValueError("SP attention metadata is missing sample ids")
            source_lengths = [text_lens, pixel_source_meta.lengths]
            source_replicated = [self._text_refiner_local, pixel_source_meta.sp_size == 1]
            if has_audio:
                source_lengths.append(self._audio_refiner_meta.lengths)
                source_replicated.append(self._audio_refiner_local)
            x, freqs, sample_ids = self._pack_refiner_outputs(
                streams, source_lengths, lengths, attn_meta.mix, tuple(source_replicated)
            )
            del streams, text_emb, pixel_emb, audio_emb
            if self._sp_output_layout is None:
                self._sp_output_layout = JoyoSPOutputLayout.from_lengths(
                    lengths,
                    attn_meta.mix.sp_size,
                    collectives.named_group_rank(self.sp_group, hidden_states.device),
                )
            layout = self._sp_output_layout
            if layout.total != attn_meta.mix.valid_length:
                raise ValueError(f"stream length {layout.total} != real length {attn_meta.mix.valid_length}")
            x = self._run_stage_locally(
                self.transformer_blocks,
                x,
                freqs,
                timestep_emb,
                attn_meta.mix,
                sample_ids,
                embedder=None,
                cache_rope=True,
            )
            return self._project_sp_output(x, layout, lengths)
        x = self._pack_modalities(streams, lengths)
        del streams, text_emb, pixel_emb, audio_emb
        x = self._run_sp_stage(self.transformer_blocks, x, timestep_emb, attn_meta.mix)
        pixel_hidden, audio_hidden = self._unpack_modalities(x, lengths)
        pixel_vel = self.proj_out_linear(self.proj_out_norm(pixel_hidden))
        audio_vel = None
        if audio_hidden is not None:
            audio_vel = self.audio_proj_out_linear(self.audio_proj_out_norm(audio_hidden))
        return pixel_vel, audio_vel

    def _refiner_meta(self, meta: AttentionMeta, *, allow_local: bool) -> tuple[AttentionMeta, bool]:
        """Select local (sp_size=1) or SP-sharded execution for a refiner stream."""
        if allow_local and meta.sp_size > 1 and meta.valid_length <= _LOCAL_REFINER_MAX_TOKENS:
            return _local_refiner_meta(meta), True
        return meta, meta.sp_size == 1

    def _pack_refiner_outputs(
        self,
        streams: list[torch.Tensor],
        source_lengths: list[tuple[int, ...]],
        lengths: list[tuple[int, ...]],
        attn_meta: AttentionMeta,
        source_replicated: tuple[bool, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Redistribute refiner shards to the exact original mix-SP ownership."""
        if self._refiner_mix_layout is None:
            self._refiner_mix_layout = JoyoSPLayout(
                tuple(source_lengths),
                tuple(lengths),
                attn_meta.sp_size,
                collectives.named_group_rank(self.sp_group, streams[0].device),
                source_replicated=source_replicated,
            )
        plan = self._refiner_mix_layout
        if plan.total != attn_meta.valid_length:
            raise ValueError(f"layout length {plan.total} != mix length {attn_meta.valid_length}")
        x = plan.pack(streams, collectives.named_group(self.sp_group, streams[0].device))
        freqs, sample_ids = plan.local_metadata(attn_meta.freqs, attn_meta.sample_ids)
        self._padding_lengths.clear()
        padding = (-plan.total) % plan.world_size
        self._padding_lengths.update(x=padding, freqs=padding, sample_ids=padding)
        return x, freqs, sample_ids

    def _project_sp_output(
        self,
        hidden: torch.Tensor,
        layout: JoyoSPOutputLayout,
        lengths: list[tuple[int, ...]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project local video/audio rows before gathering latent-width velocities.

        Token-wise heads are algebraically independent of SP ownership, but
        BF16 GEMM tiling can differ from the gather-first output head.
        """
        velocity = hidden.new_zeros((layout.shard_rows, self.latent_channels))
        for modality, start, rows in layout.projection_segments:
            value = hidden[0, start : start + rows]
            if modality == 1:
                projected = self.proj_out_linear(self.proj_out_norm(value))
            else:
                projected = self.audio_proj_out_linear(self.audio_proj_out_norm(value))
            velocity[start : start + rows].copy_(projected)
        full = collectives.all_gather(velocity, 0, layout.world_size, self.sp_group)[: layout.total]
        return self._unpack_modalities(full.unsqueeze(0), lengths)

    @staticmethod
    def _unpack_modalities(
        x: torch.Tensor,
        lengths: list[list[int]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Unpack sample-major output into packed pixel and audio hidden states."""
        stream_count = len(lengths)
        packed_lengths = [length for sample in zip(*lengths) for length in sample]
        chunks = x.squeeze(0).split(packed_lengths, dim=0)
        pixel_hidden = torch.cat(chunks[1::stream_count], dim=0)
        audio_hidden = None
        if stream_count == 3:
            audio_hidden = torch.cat(chunks[2::stream_count], dim=0)
        return pixel_hidden, audio_hidden

    def _run_blocks(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        timestep_emb: torch.Tensor | None,
        rope: RopeInput,
        attn_meta: AttentionMeta,
        token_sample_ids: torch.Tensor | None,
        *,
        rolling: JoyORollingWeights | None = None,
    ) -> torch.Tensor:
        """Run one layer stack on a full or SP-local sequence shard."""
        for block in layers:
            if rolling is not None:
                rolling.wait_for(block)
            try:
                x = block(x, timestep_emb, rope, attn_meta, token_sample_ids=token_sample_ids)
            finally:
                if rolling is not None:
                    rolling.record_consumed(block)
            if rolling is not None:
                rolling.prefetch_next(block)
        return x

    def _run_stage_locally(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        freqs: torch.Tensor,
        timestep_emb: torch.Tensor | None,
        attn_meta: AttentionMeta,
        token_sample_ids: torch.Tensor | None,
        *,
        embedder: Callable[[torch.Tensor], torch.Tensor] | None,
        cache_rope: bool = False,
    ) -> torch.Tensor:
        """Embed and run one stage on a full or SP-local sequence shard."""
        embedded = embedder(x) if embedder is not None else x
        if embedded.dim() == 2:
            embedded = embedded.unsqueeze(0)
        if cache_rope:
            cached = self._mix_rope_cache
            key_matches = (
                cached is not None
                and cached[0] is freqs
                and cached[1] == embedded.dtype
                and cached[2] == self._native_qkv_enabled
            )
            if key_matches:
                rope = cached[3]
            else:
                rope = _build_rope_tables(freqs, embedded.dtype)
                if self._native_qkv_enabled:
                    rope = (*rope, freqs.contiguous())
                self._mix_rope_cache = (freqs, embedded.dtype, self._native_qkv_enabled, rope)
        else:
            rope = _build_rope_tables(freqs, embedded.dtype)
            if self._native_qkv_enabled:
                rope = (*rope, freqs.contiguous())
        rolling = self._rolling_weights
        if rolling is not None and layers is self.audio_refiner:
            rolling = None
        return self._run_blocks(
            layers,
            embedded,
            timestep_emb,
            rope,
            attn_meta,
            token_sample_ids=token_sample_ids,
            rolling=rolling,
        )

    def _run_sp_stage(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,  # [S, D] or [1, S, H]
        timestep_emb: torch.Tensor | None,
        attn_meta: AttentionMeta,
        *,
        embedder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        needs_sample_ids: bool = True,
        gather_output: bool = True,
    ) -> torch.Tensor:
        """Scatter once and run locally, optionally retaining the SP output shard."""
        sequence_dim = x.dim() - 2
        if x.size(sequence_dim) != attn_meta.valid_length:
            raise ValueError(f"stream length {x.size(sequence_dim)} != real length {attn_meta.valid_length}")

        freqs = attn_meta.freqs
        if attn_meta.sp_size == 1:
            return self._run_stage_locally(
                layers,
                x,
                freqs,
                timestep_emb,
                attn_meta,
                token_sample_ids=None,
                embedder=embedder,
            )

        inputs: dict[str, tuple[torch.Tensor, int]] = {
            "x": (x, sequence_dim),
            "freqs": (freqs, 0),
        }
        if needs_sample_ids:
            if attn_meta.sample_ids is None:
                raise ValueError("SP attention metadata is missing sample ids")
            if sequence_dim == 1:
                inputs["sample_ids"] = (attn_meta.sample_ids.unsqueeze(0), 1)
            else:
                inputs["sample_ids"] = (attn_meta.sample_ids, 0)

        def run(local: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, int]]:
            token_sample_ids = local["sample_ids"].reshape(-1) if needs_sample_ids else None
            output = self._run_stage_locally(
                layers,
                local["x"],
                local["freqs"],
                timestep_emb,
                attn_meta,
                token_sample_ids,
                embedder=embedder,
            )
            return {"x": (output, 1)}

        if not gather_output:
            self._padding_lengths.clear()
            local = {name: self._scatter(value, name, dim) for name, (value, dim) in inputs.items()}
            return run(local)["x"][0]
        outputs = self.sequence_parallel_forward(inputs, run)
        return outputs["x"][0]

    # ---- weights -------------------------------------------------------------

    def load_weights(self, state_dicts: list) -> None:
        if self._rolling_weights is not None:
            raise RuntimeError("Load JoyOV2 checkpoint weights before allocating rolling slots")
        rank = self.tp_rank
        world = self.tp_size
        self.x_embedder.load_full(state_dicts, "x_embedder", rank, world)
        self.audio_embedder.load_full(state_dicts, "audio_embedder", rank, world)
        self.context_embedder_proj.load_full(prefixed(state_dicts, "context_embedder."), "proj", rank, world)
        _load_norm_weight(
            self.context_embedder_norm,
            prefixed(state_dicts, "context_embedder."),
            "norm.weight",
        )
        self.time_embedder_linear_1.load_full(prefixed(state_dicts, "time_embedder."), "linear_1", rank, world)
        self.time_embedder_linear_2.load_full(prefixed(state_dicts, "time_embedder."), "linear_2", rank, world)
        self.proj_out_linear.load_full(prefixed(state_dicts, "proj_out."), "linear", rank, world)
        _load_norm_weight(self.proj_out_norm, prefixed(state_dicts, "proj_out."), "norm.weight")
        self.audio_proj_out_linear.load_full(prefixed(state_dicts, "audio_proj_out."), "linear", rank, world)
        _load_norm_weight(
            self.audio_proj_out_norm,
            prefixed(state_dicts, "audio_proj_out."),
            "norm.weight",
        )
        for i, block in enumerate(self.noise_refiner):
            block.load_weights(prefixed(state_dicts, f"noise_refiner.{i}."), rank, world)
        for i, block in enumerate(self.context_text_refiner):
            block.load_weights(prefixed(state_dicts, f"context_text_refiner.{i}."), rank, world)
        for i, block in enumerate(self.audio_refiner):
            block.load_weights(prefixed(state_dicts, f"audio_refiner.{i}."), rank, world)
        for i, block in enumerate(self.transformer_blocks):
            block.load_weights(prefixed(state_dicts, f"transformer_blocks.{i}."), rank, world)
