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

"""Sharded Qwen4 checkpoint views and tensor loading."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn


def _validate_gqa_kv_split(n_kv_heads: int, tp_size: int) -> None:
    """Assert GQA K/V heads tile evenly against ``tp_size`` (shared by the KV shard/head helpers)."""
    if n_kv_heads >= tp_size:
        if n_kv_heads % tp_size:
            raise ValueError(f"n_kv_heads {n_kv_heads} not divisible by tp_size {tp_size}")
    elif tp_size % n_kv_heads:
        raise ValueError(f"tp_size {tp_size} not divisible by n_kv_heads {n_kv_heads}")


def _kv_head_replica_shard(n_kv_heads: int, tp_rank: int, tp_size: int) -> tuple[int, int]:
    """Per-rank ``(kv_rank, kv_world)`` for GQA K/V projections under TP head replication."""
    _validate_gqa_kv_split(n_kv_heads, tp_size)
    if n_kv_heads >= tp_size:
        return tp_rank, tp_size
    return tp_rank // (tp_size // n_kv_heads), n_kv_heads


def gqa_qkv_shards(
    suffix: str,
    n_kv_heads: int,
    tp_rank: int,
    tp_size: int,
) -> list[tuple[str, int, int]]:
    """``(name, rank, world_size)`` fuse triple for a GQA q/k/v projection.

    ``q`` rides the attention TP split; ``k``/``v`` ride the replicated-kv split
    (:func:`_kv_head_replica_shard`) so the fused qkv tensor is packed per rank. Callers
    pass ``suffix`` (e.g. ``".weight"`` or ``".bias"``) and own the fused report name.
    """
    kv_rank, kv_world = _kv_head_replica_shard(n_kv_heads, tp_rank, tp_size)
    return [
        ("q_proj" + suffix, tp_rank, tp_size),
        ("k_proj" + suffix, kv_rank, kv_world),
        ("v_proj" + suffix, kv_rank, kv_world),
    ]


def gqa_head_split(n_heads: int, n_kv_heads: int, tp_size: int) -> tuple[int, int]:
    """Per-rank ``(num_heads, num_kv_heads)`` for GQA under tensor parallelism.

    ``n_kv_heads < tp_size`` -> K/V heads replicated (one KV head per rank).
    """
    if n_heads % tp_size:
        raise ValueError(f"n_heads {n_heads} not divisible by tp_size {tp_size}")
    _validate_gqa_kv_split(n_kv_heads, tp_size)
    num_heads = n_heads // tp_size
    return num_heads, n_kv_heads // tp_size if n_kv_heads >= tp_size else 1


def shard_tensor(
    t: torch.Tensor,
    dim: int,
    rank: int,
    world_size: int,
    *,
    name: str = "tensor",
    contiguous: bool = True,
) -> torch.Tensor:
    """Narrow ``t`` to this rank's shard along ``dim`` for a ``world_size``-way split.

    ``contiguous=False`` returns the narrow view; callers whose shard flows
    straight into a ``cat``/``transpose``/pack that re-materializes it should
    pass it to avoid an extra full copy of the checkpoint tensor.
    """
    if world_size <= 0:
        raise ValueError(f"cannot shard {name}: world_size must be positive, got {world_size}")
    if not 0 <= rank < world_size:
        raise ValueError(f"cannot shard {name}: rank {rank} out of range for world_size {world_size}")
    if world_size == 1:
        return t
    if t.size(dim) % world_size:
        raise ValueError(f"cannot shard {name} (dim {dim}, size {t.size(dim)}) across {world_size} ranks")
    chunk_size = t.size(dim) // world_size
    shard = t.narrow(dim, rank * chunk_size, chunk_size)
    return shard.contiguous() if contiguous else shard


class _ParallelTopologyConfig(Protocol):
    """Config contract for the topology :meth:`ParallelLoadContext.from_config` reads."""

    dp_rank: int
    dp_size: int
    moe_tp_rank: int
    moe_tp_size: int
    ep_rank: int
    ep_size: int


@dataclass(frozen=True, slots=True)
class ParallelLoadContext:
    """Rank-local parallel topology for model-owned weight loading."""

    tp_rank: int
    tp_size: int
    dp_rank: int = 0
    dp_size: int = 1
    moe_tp_rank: int = 0
    moe_tp_size: int = 1
    ep_rank: int = 0
    ep_size: int = 1

    @classmethod
    def from_config(
        cls,
        cfg: _ParallelTopologyConfig,
        tp_rank: int,
        tp_size: int,
    ) -> ParallelLoadContext:
        """Build from a model config: ``tp_rank``/``tp_size`` from the caller,
        DP/MoE-TP/EP from ``cfg``."""
        return cls(
            tp_rank=tp_rank,
            tp_size=tp_size,
            dp_rank=cfg.dp_rank,
            dp_size=cfg.dp_size,
            moe_tp_rank=cfg.moe_tp_rank,
            moe_tp_size=cfg.moe_tp_size,
            ep_rank=cfg.ep_rank,
            ep_size=cfg.ep_size,
        )


class StateDictLike(Protocol):
    def has(self, name: str) -> bool: ...

    def get_tensor(self, name: str) -> torch.Tensor: ...


class ScopedWeightLoader:
    """A lightweight view over one or more checkpoint shards."""

    def __init__(
        self,
        state_dicts: Sequence[StateDictLike],
        prefix: str = "",
        src_prefixes: Sequence[str] = ("",),
        name_aliases: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self._state_dicts = state_dicts
        self._prefix = prefix
        self._src_prefixes = tuple(src_prefixes)
        # Per requested name, resolution tries each alias under each src prefix
        # prepended; bare names match both prefixed and unprefixed checkpoints.
        self._name_aliases: Mapping[str, Sequence[str]] = name_aliases or {}

    @property
    def prefix(self) -> str:
        return self._prefix

    def with_prefix(self, prefix: str) -> ScopedWeightLoader:
        return ScopedWeightLoader(
            self._state_dicts,
            self._prefix + prefix,
            src_prefixes=self._src_prefixes,
            name_aliases=self._name_aliases,
        )

    def _resolve(self, local_name: str) -> tuple[StateDictLike, str] | None:
        """First present ``(state_dict, resolved_name)`` for the scoped name,
        trying each alias under each ``src_prefix`` prepended."""
        name = self._prefix + local_name
        for alias in self._name_aliases.get(name, (name,)):
            for prefix in self._src_prefixes:
                full = prefix + alias
                for state in self._state_dicts:
                    if state.has(full):
                        return state, full
        return None

    def has(self, local_name: str) -> bool:
        return self._resolve(local_name) is not None

    def get_tensor(self, local_name: str) -> torch.Tensor:
        resolved = self._resolve(local_name)
        if resolved is None:
            raise KeyError(f"checkpoint tensor not found: {self._prefix + local_name}")
        state, full = resolved
        return state.get_tensor(full)

    def _shard(
        self,
        local_name: str,
        dim: int,
        rank: int,
        world_size: int,
        *,
        contiguous: bool = True,
    ) -> torch.Tensor:
        return shard_tensor(
            self.get_tensor(local_name),
            dim,
            rank,
            world_size,
            name=self._prefix + local_name,
            contiguous=contiguous,
        )

    def _fuse(
        self,
        sources: Sequence[str | tuple[str, int, int]],
        rank: int | None,
        world_size: int | None,
    ) -> torch.Tensor:
        """Column-fuse (concat on dim 0) sharded projections into one packed tensor.

        Each source is either a name sharded by the shared ``(rank, world_size)``
        (gate_up), or a ``(name, rank, world_size)`` triple carrying its own split
        (GQA qkv: q on the attention split, k/v on the replicated-kv split).
        """
        shards = []
        for src in sources:
            name, r, w = (src, rank, world_size) if isinstance(src, str) else src
            if r is None or w is None:
                raise ValueError(f"fuse source {name!r} needs an explicit (rank, world_size)")
            shards.append(self._shard(name, 0, r, w, contiguous=False))
        return torch.cat(shards, dim=0)

    def load_fused(
        self,
        param: torch.Tensor,
        sources: Sequence[str | tuple[str, int, int]],
        name: str,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        """Column-fuse ``sources`` and copy the packed tensor into ``param``.

        The fuse counterpart to :meth:`load_tensor`: the loader owns both the concat and
        the source-name reporting, where ``name`` is the fused target's checkpoint-relative
        name (e.g. ``"qkv_proj.weight"``). Each source is either a name sharded by the shared
        ``(rank, world_size)`` (gate_up), or a ``(name, rank, world_size)`` triple carrying
        its own split (GQA qkv: q on the attention split, k/v on the replicated-kv split).
        """
        _copy_parameter(param, self._fuse(sources, rank, world_size), self._prefix + name)

    def load_tensor(
        self,
        param: torch.Tensor,
        local_name: str,
        *,
        dim: int | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        """Copy one checkpoint tensor into ``param``.

        Copies the whole tensor, or its ``(rank, world_size)`` shard on ``dim`` when
        ``dim`` is given. The loader owns source-name reporting (``prefix + local_name``),
        so the name is named once instead of reconstructed at every call site.
        """
        value = (
            self._shard(local_name, dim, rank, world_size, contiguous=False)
            if dim is not None
            else self.get_tensor(local_name)
        )
        _copy_parameter(param, value, self._prefix + local_name)

    def copy(self, param: torch.Tensor, value: torch.Tensor, local_name: str) -> None:
        """Copy an already-materialized ``value`` into ``param``, owning the source name.

        The computed-value counterpart to :meth:`load_tensor`: packed/transposed/sharded
        values a caller builds are named once here (``prefix + local_name``) instead of
        rebuilding ``prefix + name`` at each call site.
        """
        _copy_parameter(param, value, self._prefix + local_name)

    def shard_value(
        self,
        value: torch.Tensor,
        local_name: str,
        dim: int,
        rank: int,
        world_size: int,
    ) -> torch.Tensor:
        """Shard an already-materialized ``value`` on ``dim``, owning the source name.

        The shard counterpart to :meth:`copy`: a caller that built a value (a split or
        repacked chunk) shards it here so ``prefix + local_name`` is named once instead
        of hand-threading it into ``shard_tensor``. Returns the narrow view for cat/copy.
        """
        return shard_tensor(value, dim, rank, world_size, name=self._prefix + local_name, contiguous=False)


def _copy_parameter(
    param: torch.Tensor,
    value: torch.Tensor,
    source_name: str,
) -> None:
    if param.shape != value.shape:
        raise ValueError(
            f"checkpoint tensor {source_name} has shape {tuple(value.shape)}, expected {tuple(param.shape)}"
        )
    with torch.no_grad():
        param.copy_(value)


def load_gqa_fused_attention(
    module: nn.Module,
    state: ScopedWeightLoader,
    context: ParallelLoadContext,
    n_kv_heads: int,
    qk_norm: bool = True,
) -> None:
    """Load a fused-QKV GQA attention block's shared weights.

    Backend-specific finalization (e.g. row-parallel weight prep) differs by
    caller and stays with the caller after this returns. ``qk_norm=False``
    fits Qwen2-family towers, which carry no per-head q/k RMSNorm.
    """
    state.load_fused(
        module.qkv_proj.weight,
        gqa_qkv_shards(".weight", n_kv_heads, context.tp_rank, context.tp_size),
        "qkv_proj.weight",
    )
    state.load_tensor(module.o_proj.weight, "o_proj.weight", dim=1, rank=context.tp_rank, world_size=context.tp_size)
    if module.qkv_proj.bias is not None:
        state.load_fused(
            module.qkv_proj.bias,
            gqa_qkv_shards(".bias", n_kv_heads, context.tp_rank, context.tp_size),
            "qkv_proj.bias",
        )
    # o_proj bias is replicated (added after the all-reduce), so load unsharded.
    if module.o_proj.bias is not None:
        state.load_tensor(module.o_proj.bias, "o_proj.bias")
    if qk_norm:
        state.load_tensor(module.q_norm.weight, "q_norm.weight")
        state.load_tensor(module.k_norm.weight, "k_norm.weight")
