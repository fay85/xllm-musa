# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""Model geometry constraints, latency cost-model types, and parallel configuration resolution."""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch

from scripts.logger import logger
from xllm.python.models.base import vision_spatial_position_ids

EncoderParallelMode = Literal["replicated", "tp", "dp", "sp", "auto"]
AttentionScope = Literal["frame", "item"]
VisionAttnBackend = Literal["fusion", "packed_infer"]
EncoderCommGroup = Literal["tp", "cp"]

DEFAULT_IMBALANCE_THRESHOLD: float = 1.25
DEFAULT_SP_MIN_PATCHES: int = 256
_DEFAULT_SP_MIN_GAIN_RATIO: float = 0.05
_PROFILE_TIMED_ITERS: int = 3
_MIN_NPU_FUSED_HEAD_DIM: int = 64
_MAX_NPU_FUSED_HEAD_DIM: int = 128
_VALID_MODES: frozenset[str] = frozenset({"replicated", "tp", "dp", "sp", "auto"})


def _partition_items_by_cap(patch_counts: Sequence[int], max_packed_patches: int | None) -> list[list[int]]:
    """Greedily pack consecutive items up to ``max_packed_patches`` (oversized items form 1-item chunks)."""
    if not patch_counts:
        return []
    if max_packed_patches is None or max_packed_patches <= 0 or sum(patch_counts) <= max_packed_patches:
        return [list(range(len(patch_counts)))]
    chunks: list[list[int]] = []
    current: list[int] = []
    running = 0
    for idx, count in enumerate(patch_counts):
        if current and running + count > max_packed_patches:
            chunks.append(current)
            current, running = [idx], count
        else:
            current.append(idx)
            running += count
    if current:
        chunks.append(current)
    return chunks


def build_cu_seqlens_end(grids: Sequence[Sequence[int]], scope: AttentionScope = "frame") -> list[int]:
    """Build cumulative TND attention end offsets (without leading 0) on CPU."""
    ends: list[int] = []
    running = 0
    for row in grids:
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        step = t * h * w if scope == "item" else h * w
        for _ in range(1 if scope == "item" else t):
            running += step
            ends.append(running)
    return ends


def build_spatial_merge_pos_ids(
    grids: Sequence[Sequence[int]],
    spatial_merge_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Build ``(total_tokens, 2)`` 2-D rotary ``(h, w)`` position ids ordered by spatial merge blocks."""
    pos_ids: list[torch.Tensor] = []
    for row in grids:
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        ids = vision_spatial_position_ids(h, w, spatial_merge_size, device)
        pos_ids.append(ids.repeat(t, 1) if t > 1 else ids)
    return torch.cat(pos_ids, dim=0)


@dataclass(frozen=True, slots=True)
class LptSchedule:
    """Precomputed LPT item assignment across ranks and per-rank loads."""

    assignments: tuple[tuple[int, ...], ...]
    loads: tuple[int, ...]
    total_load: int
    max_load: int


@dataclass(frozen=True, slots=True)
class SequenceParallelLayout:
    """Merge-unit-aligned sequence-parallel partition and optional head-padding metadata."""

    rank: int
    world_size: int
    total_patches: int
    local_patches: int
    total_out_tokens: int
    local_out_tokens: int
    patch_start: int
    patch_end: int
    comm_group: EncoderCommGroup = "tp"
    num_heads: int = 0
    allow_head_padding: bool = False


@dataclass(frozen=True, slots=True)
class VisionParallelSpec:
    """Declarative geometry, divisibility, and execution invariants for a VLM vision encoder."""

    model_name: str
    num_heads: int
    out_hidden_size: int
    patch_shape: tuple[int, ...]
    default_mode: EncoderParallelMode = "auto"
    supported_modes: tuple[EncoderParallelMode, ...] = ("replicated", "tp", "dp", "sp", "auto")
    spatial_align: int | tuple[int, int] = 1
    sp_merge_unit: int = 1
    attention_scope: AttentionScope = "frame"
    allow_2d_grid: bool = False
    allow_flat_pixels: bool = False
    max_temporal_frames: int | None = None
    max_spatial_size: tuple[int, int] | None = None
    max_packed_patches: int | Callable[[], int | None] | None = None
    allow_head_padding: bool = False
    tp_divisible_dims: tuple[tuple[str, int], ...] = ()
    output_tokens_fn: Callable[[int, int, int], int] | None = None

    def item_patches(self, t: int, h: int, w: int) -> int:
        return t * h * w

    def item_attn_pairs(self, t: int, h: int, w: int) -> int:
        area = h * w
        return (t * area) ** 2 if self.attention_scope == "item" else t * area * area

    def item_output_tokens(self, t: int, h: int, w: int) -> int:
        return (
            self.output_tokens_fn(t, h, w) if self.output_tokens_fn is not None else (t * h * w) // self.sp_merge_unit
        )

    def effective_max_packed_patches(self) -> int | None:
        cap = self.max_packed_patches() if callable(self.max_packed_patches) else self.max_packed_patches
        return int(cap) if cap is not None and int(cap) > 0 else None


def _grid_item_metrics(
    grids: Sequence[Sequence[int]],
    spec: VisionParallelSpec | None,
    merge_unit: int = 4,
) -> tuple[list[int], list[int], list[int], int, int | None]:
    eff_unit = spec.sp_merge_unit if spec is not None else merge_unit
    cap = spec.effective_max_packed_patches() if spec is not None else None
    patches, pairs, outs = [], [], []
    for g in grids:
        t, h, w = int(g[0]), int(g[1]), int(g[2])
        p = t * h * w
        patches.append(p)
        pairs.append(spec.item_attn_pairs(t, h, w) if spec is not None else t * (h * w) ** 2)
        outs.append(spec.item_output_tokens(t, h, w) if spec is not None else p // eff_unit)
    return patches, pairs, outs, eff_unit, cap


@dataclass(frozen=True, slots=True)
class EncoderLatencyModel:
    """Profiled latency model (ms) over kPatches (1e-3), MAttnPairs (1e-6), and kOutRows (1e-3)."""

    dp_c0_ms: float
    dp_c1_ms: float
    dp_c2_ms: float
    ag_alpha_ms: float
    ag_beta_ms: float
    sp_c0_ms: float
    sp_c1_ms: float
    sp_c2_ms: float

    def predict_tower_ms(self, patches: int, attn_pairs: int) -> float:
        if patches <= 0:
            return 0.0
        return self.dp_c0_ms + self.dp_c1_ms * (patches * 1e-3) + self.dp_c2_ms * (attn_pairs * 1e-6)

    def item_weight_ns(self, patches: int, attn_pairs: int) -> int:
        weight_ns = int(round((self.dp_c1_ms * (patches * 1e-3) + self.dp_c2_ms * (attn_pairs * 1e-6)) * 1_000_000.0))
        return weight_ns if weight_ns > 0 else patches

    def predict_dp_ms(
        self,
        grids: Sequence[Sequence[int]],
        schedule: LptSchedule,
        *,
        merge_unit: int = 4,
        spec: VisionParallelSpec | None = None,
    ) -> float:
        patches, pairs, outs, _, cap = _grid_item_metrics(grids, spec, merge_unit)
        max_tower_ms, max_out_rows = 0.0, 0
        for indices in schedule.assignments:
            if not indices:
                continue
            r_patches = [patches[i] for i in indices]
            r_pairs = [pairs[i] for i in indices]
            rank_ms = sum(
                self.predict_tower_ms(sum(r_patches[p] for p in ch), sum(r_pairs[p] for p in ch))
                for ch in _partition_items_by_cap(r_patches, cap)
            )
            max_tower_ms = max(max_tower_ms, rank_ms)
            max_out_rows = max(max_out_rows, sum(outs[i] for i in indices))
        return max_tower_ms + self.ag_alpha_ms + self.ag_beta_ms * (max_out_rows * 1e-3)

    def predict_sp_ms(
        self,
        grids: Sequence[Sequence[int]],
        *,
        merge_unit: int = 4,
        world_size: int,
        spec: VisionParallelSpec | None = None,
    ) -> float:
        patches, pairs, _, eff_unit, cap = _grid_item_metrics(grids, spec, merge_unit)
        if sum(patches) <= 0:
            return 0.0
        total_ms = 0.0
        for chunk in _partition_items_by_cap(patches, cap):
            c_patches = sum(patches[i] for i in chunk)
            c_pairs = sum(pairs[i] for i in chunk)
            local_units = ((c_patches // eff_unit) + world_size - 1) // world_size
            padded_patches = local_units * world_size * eff_unit
            total_ms += self.sp_c0_ms + self.sp_c1_ms * (padded_patches * 1e-3) + self.sp_c2_ms * (c_pairs * 1e-6)
        return total_ms


@dataclass(frozen=True, slots=True)
class EncoderParallelConfig:
    """Validated runtime configuration for vision-encoder parallelism."""

    mode: EncoderParallelMode
    rank: int
    world_size: int
    imbalance_threshold: float = DEFAULT_IMBALANCE_THRESHOLD
    sp_min_patches: int = DEFAULT_SP_MIN_PATCHES
    profile_enabled: bool = True
    cost_model: EncoderLatencyModel | None = None
    comm_group: EncoderCommGroup = "tp"
    allow_head_padding: bool = False

    @property
    def uses_replicated_weights(self) -> bool:
        return self.mode in ("replicated", "dp", "sp", "auto")


def resolve_encoder_parallel_mode(
    config: Mapping[str, Any],
    *,
    default_mode: EncoderParallelMode,
    supported_modes: Collection[EncoderParallelMode],
    rank: int,
    world_size: int,
    num_heads: int,
    cp_rank: int = 0,
    cp_size: int = 1,
    allow_head_padding: bool = False,
) -> EncoderParallelConfig:
    """Resolve and validate encoder parallel mode, pure-CP cohort promotion, and profile policy."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(f"vision encoder parallel rank/world_size invalid: {rank}/{world_size}")
    if cp_size < 1 or not 0 <= cp_rank < cp_size:
        raise ValueError(f"vision encoder parallel cp_rank/cp_size invalid: {cp_rank}/{cp_size}")
    if num_heads <= 0:
        raise ValueError(f"vision encoder num_heads must be positive, got {num_heads}")

    raw_thresh = config.get("mm_encoder_imbalance_threshold")
    threshold = DEFAULT_IMBALANCE_THRESHOLD if raw_thresh is None else float(raw_thresh)
    if not math.isfinite(threshold) or threshold < 1.0:
        raise ValueError(f"mm_encoder_imbalance_threshold must be finite and >= 1.0, got {threshold}")

    raw_min = config.get("mm_encoder_sp_min_patches")
    sp_min_patches = DEFAULT_SP_MIN_PATCHES if raw_min is None else int(raw_min)
    if sp_min_patches < 0:
        raise ValueError(f"mm_encoder_sp_min_patches must be >= 0, got {sp_min_patches}")

    legacy_dp = bool(config.get("enable_mm_encoder_dp", False))
    raw_mode_obj = config.get("mm_encoder_parallel_mode")
    if raw_mode_obj is not None and not isinstance(raw_mode_obj, str):
        raise ValueError(f"mm_encoder_parallel_mode must be a string, got {type(raw_mode_obj).__name__}")
    raw_mode = raw_mode_obj.strip().lower() if isinstance(raw_mode_obj, str) else ""

    if raw_mode:
        if raw_mode not in _VALID_MODES:
            raise ValueError(f"Unsupported mm_encoder_parallel_mode {raw_mode!r}; expected {sorted(_VALID_MODES)}")
        if legacy_dp and raw_mode not in ("dp", "auto"):
            raise ValueError(f"enable_mm_encoder_dp=True conflicts with mm_encoder_parallel_mode={raw_mode!r}")
        mode = cast(EncoderParallelMode, raw_mode)
    else:
        mode = "dp" if legacy_dp else default_mode

    if mode not in supported_modes:
        raise ValueError(
            f"vision encoder parallel mode {mode!r} is not supported (supported: {sorted(supported_modes)})"
        )

    comm_group: EncoderCommGroup = "tp"
    eff_rank, eff_world_size = rank, world_size
    if world_size == 1 and cp_size > 1:
        if mode == "tp" and not raw_mode and "auto" in supported_modes:
            mode = "auto"
        if mode in ("dp", "sp", "auto"):
            comm_group, eff_rank, eff_world_size = "cp", cp_rank, cp_size

    head_pad = allow_head_padding or bool(config.get("mm_encoder_sp_pad_heads", False))
    if not head_pad and eff_world_size > 1 and num_heads % eff_world_size != 0:
        if mode == "sp":
            raise ValueError(
                f"vision encoder SP requires num_heads ({num_heads}) divisible by world_size ({eff_world_size})"
            )
        if mode == "auto":
            logger.warning(
                f"vision encoder num_heads ({num_heads}) is not divisible by world_size ({eff_world_size}); "
                "pinning auto encoder parallelism to dp"
            )
            mode = "dp"

    profile_enabled = (
        bool(config.get("enable_mm_encoder_profile", True))
        and not bool(config.get("disable_graph_warmup", False))
        and not bool(config.get("is_draft_engine", False))
        and str(config.get("instance_role") or "").strip().upper() != "DECODE"
    )
    return EncoderParallelConfig(
        mode=mode,
        rank=eff_rank,
        world_size=eff_world_size,
        imbalance_threshold=threshold,
        sp_min_patches=sp_min_patches,
        profile_enabled=profile_enabled,
        comm_group=comm_group,
        allow_head_padding=head_pad,
    )
