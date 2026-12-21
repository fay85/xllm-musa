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

"""Data-parallel item dispatch and unified VisionParallelRunner orchestration."""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Mapping, Sequence
from itertools import accumulate
from types import MethodType
from typing import Any, Literal, cast

import torch
import torch.nn as nn

from .scheduling import build_lpt_schedule, profile_encoder_cost_model, select_dynamic_parallel_mode
from .ulysses import VisionBatchContext, _dist_mod, build_sp_layout
from .vision_config import (
    EncoderCommGroup,
    EncoderParallelConfig,
    LptSchedule,
    VisionParallelSpec,
    _partition_items_by_cap,
    build_cu_seqlens_end,
    resolve_encoder_parallel_mode,
)


def all_gather_variable_rows(
    local_rows: torch.Tensor,
    rows_per_rank: Sequence[int],
    *,
    rank: int,
    world_size: int,
    comm_group: EncoderCommGroup = "tp",
) -> list[torch.Tensor]:
    """AllGather per-rank row blocks whose real lengths differ via ``distributed.all_gather_variable``."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("vision encoder DP rank and size are invalid")
    if len(rows_per_rank) != world_size:
        raise ValueError("vision encoder DP row counts must cover every rank")
    counts = [int(c) for c in rows_per_rank]
    if any(c < 0 for c in counts) or local_rows.shape[0] != counts[rank]:
        raise ValueError(
            f"vision encoder rows {local_rows.shape[0]} do not match scheduled {counts[rank]} for rank {rank}"
        )
    if world_size == 1:
        return [local_rows]
    return list(_dist_mod().all_gather_variable(local_rows, counts, rank, comm_group).split(counts, dim=0))


def data_parallel_encode(
    patches: torch.Tensor,
    patch_counts: Sequence[int],
    output_counts: Sequence[int],
    *,
    run_local: Callable[[torch.Tensor, list[int]], torch.Tensor],
    output_shape: tuple[int, ...],
    rank: int,
    world_size: int,
    schedule: LptSchedule | None = None,
    comm_group: EncoderCommGroup = "tp",
    target_dtype: torch.dtype | None = None,
    target_device: torch.device | None = None,
) -> list[torch.Tensor]:
    """Encode disjoint whole items and return per-item rows in input order."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("vision encoder DP rank and size are invalid")
    if len(patch_counts) != len(output_counts) or any(c < 0 for c in (*patch_counts, *output_counts)):
        raise ValueError("vision encoder DP requires matching nonnegative item counts")
    if patches.shape[0] != sum(patch_counts):
        raise ValueError("vision encoder DP pixels do not match the scheduled patch counts")
    if not patch_counts:
        return []

    offsets = [0, *accumulate(patch_counts)]
    if schedule is None:
        schedule = build_lpt_schedule(patch_counts, world_size)
    elif len(schedule.assignments) != world_size:
        raise ValueError("vision encoder DP schedule rank count does not match world_size")
    assignments = [list(indices) for indices in schedule.assignments]
    rows_per_rank = [sum(output_counts[i] for i in indices) for indices in assignments]
    local_indices = assignments[rank]
    if local_indices:
        slices = [patches[offsets[i] : offsets[i + 1]] for i in local_indices]
        local_features = run_local(slices[0] if len(slices) == 1 else torch.cat(slices), local_indices)
    else:
        local_features = torch.empty(
            (0, *output_shape),
            dtype=patches.dtype if target_dtype is None else target_dtype,
            device=patches.device if target_device is None else target_device,
        )
    if local_features.shape != (rows_per_rank[rank], *output_shape):
        raise ValueError("vision encoder DP output shape does not match the scheduled items")
    gathered = all_gather_variable_rows(
        local_features, rows_per_rank, rank=rank, world_size=world_size, comm_group=comm_group
    )
    outputs: dict[int, torch.Tensor] = {}
    for indices, features in zip(assignments, gathered, strict=True):
        for idx, chunk in zip(indices, features.split([output_counts[i] for i in indices], dim=0)):
            outputs[idx] = chunk
    return [outputs[i] for i in range(len(patch_counts))]


class VisionParallelRunner:
    """Non-nn.Module controller orchestrating validation, startup profiling, and parallel vision dispatch."""

    def __init__(
        self,
        spec: VisionParallelSpec,
        parallel_cfg: EncoderParallelConfig,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.spec = spec
        self.parallel_cfg = parallel_cfg
        self.dtype = dtype
        self.device = device
        self._forward_fn: Callable[[torch.Tensor, VisionBatchContext], torch.Tensor] | None = None
        self._forward_fn_weak: weakref.WeakMethod[Callable[[torch.Tensor, VisionBatchContext], torch.Tensor]] | None = (
            None
        )
        self._module_ref: weakref.ReferenceType[nn.Module] | None = None

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        spec: VisionParallelSpec,
        *,
        tp_rank: int,
        tp_size: int,
        dtype: torch.dtype,
        device: torch.device,
        cp_rank: int = 0,
        cp_size: int = 1,
    ) -> VisionParallelRunner:
        parallel_cfg = resolve_encoder_parallel_mode(
            config,
            default_mode=spec.default_mode,
            supported_modes=spec.supported_modes,
            rank=tp_rank,
            world_size=tp_size,
            num_heads=spec.num_heads,
            cp_rank=cp_rank,
            cp_size=cp_size,
            allow_head_padding=spec.allow_head_padding,
        )
        if parallel_cfg.mode == "tp" and tp_size > 1:
            for dim_name, dim_val in (("num_heads", spec.num_heads), *spec.tp_divisible_dims):
                if dim_val % tp_size != 0:
                    raise ValueError(
                        f"{spec.model_name} vision {dim_name} ({dim_val}) must be divisible by tp_size ({tp_size}) in tp mode"
                    )
        return cls(spec, parallel_cfg, dtype=dtype, device=device)

    @property
    def tower_tp_size(self) -> int:
        return self.parallel_cfg.world_size if self.parallel_cfg.mode == "tp" else 1

    @property
    def tower_tp_rank(self) -> int:
        return self.parallel_cfg.rank if self.parallel_cfg.mode == "tp" else 0

    def bind(
        self,
        forward_fn: Callable[[torch.Tensor, VisionBatchContext], torch.Tensor],
        *,
        module: nn.Module | None = None,
    ) -> VisionParallelRunner:
        """Bind a forward callback via weak references so runner-owning models do not form GC cycles."""
        if isinstance(forward_fn, MethodType):
            self._forward_fn_weak, self._forward_fn = weakref.WeakMethod(forward_fn), None
            if module is None and isinstance(forward_fn.__self__, nn.Module):
                module = forward_fn.__self__
        else:
            self._forward_fn_weak, self._forward_fn = None, forward_fn
        self._module_ref = weakref.ref(module) if isinstance(module, nn.Module) else None
        return self

    def _resolve_forward_fn(self) -> Callable[[torch.Tensor, VisionBatchContext], torch.Tensor]:
        if self._forward_fn_weak is not None:
            if (fn := self._forward_fn_weak()) is None:
                raise RuntimeError(f"{self.spec.model_name} VisionParallelRunner owner has been garbage-collected")
            return fn
        if self._forward_fn is not None:
            return self._forward_fn
        raise RuntimeError(f"{self.spec.model_name} VisionParallelRunner.bind() must be called before encode()")

    def _live_dtype_and_device(self) -> tuple[torch.dtype, torch.device]:
        mod = self._module_ref() if self._module_ref is not None else None
        if mod is not None:
            for tensor in (*mod.parameters(), *mod.buffers()):
                if tensor.is_floating_point():
                    return tensor.dtype, tensor.device
        return self.dtype, self.device

    def parse_grids(self, grid_thw: torch.Tensor | Sequence[Sequence[int]]) -> tuple[tuple[int, int, int], ...]:
        """Validate and convert grids to canonical host ``(t, h, w)`` tuples."""
        if isinstance(grid_thw, torch.Tensor):
            if self.spec.allow_2d_grid:
                if grid_thw.ndim == 1:
                    grid_thw = grid_thw.reshape(1, -1)
                if grid_thw.ndim != 2 or grid_thw.shape[1] < 2:
                    raise ValueError(f"{self.spec.model_name} image_grid_thw invalid shape {tuple(grid_thw.shape)}")
            elif grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
                raise ValueError(f"{self.spec.model_name} vision expects [items, 3] grids, got {tuple(grid_thw.shape)}")
            raw_rows = grid_thw.detach().cpu().tolist()
        else:
            raw_rows = list(grid_thw)

        align = self.spec.spatial_align
        align_h, align_w = (align, align) if isinstance(align, int) else align
        max_t = self.spec.max_temporal_frames
        parsed: list[tuple[int, int, int]] = []
        for row in raw_rows:
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or any(isinstance(v, bool) for v in row):
                raise ValueError(f"{self.spec.model_name} grid row must be an integer sequence, got {row!r}")
            if self.spec.allow_2d_grid:
                if len(row) < 2:
                    raise ValueError(f"{self.spec.model_name} grid row needs at least 2 entries, got {row}")
                t = 1 if (len(row) == 2 or max_t == 1) else int(row[-3])
                h, w = int(row[-2]), int(row[-1])
            elif len(row) == 3:
                t, h, w = int(row[0]), int(row[1]), int(row[2])
            else:
                raise ValueError(f"{self.spec.model_name} grid must contain [t, h, w], got {row}")
            if t <= 0 or h <= 0 or w <= 0:
                raise ValueError(f"{self.spec.model_name} grid dimensions must be positive, got {(t, h, w)}")
            if max_t is not None and t > max_t:
                raise ValueError(f"{self.spec.model_name} grid time {t} exceeds {max_t}")
            if (align_h > 1 and h % align_h != 0) or (align_w > 1 and w % align_w != 0):
                raise ValueError(f"{self.spec.model_name} grid {(t, h, w)} is not spatially divisible by {align}")
            parsed.append((t, h, w))
        return tuple(parsed)

    def _normalize_pixels(self, pixels: torch.Tensor, expected_patches: int) -> torch.Tensor:
        if self.spec.allow_flat_pixels and pixels.ndim == 2 and len(self.spec.patch_shape) == 3:
            flat_dim = math.prod(self.spec.patch_shape)
            if pixels.shape[1] != flat_dim:
                raise ValueError(f"{self.spec.model_name} flat pixels width {pixels.shape[1]} != {flat_dim}")
            pixels = pixels.reshape(-1, *self.spec.patch_shape)
        if pixels.shape[0] != expected_patches:
            raise ValueError(
                f"{self.spec.model_name} vision pixels ({pixels.shape[0]}) != grid sum ({expected_patches})"
            )
        if pixels.ndim != 1 + len(self.spec.patch_shape) or tuple(pixels.shape[1:]) != self.spec.patch_shape:
            raise ValueError(
                f"{self.spec.model_name} pixels must be [tokens, {self.spec.patch_shape}], got {tuple(pixels.shape)}"
            )
        return pixels

    def _make_context(self, grids: tuple[tuple[int, int, int], ...], *, sp_enabled: bool) -> VisionBatchContext:
        patch_counts = tuple(self.spec.item_patches(t, h, w) for t, h, w in grids)
        output_counts = tuple(self.spec.item_output_tokens(t, h, w) for t, h, w in grids)
        total_patches = sum(patch_counts)
        sp_layout = (
            build_sp_layout(
                total_patches,
                merge_unit=self.spec.sp_merge_unit,
                rank=self.parallel_cfg.rank,
                world_size=self.parallel_cfg.world_size,
                comm_group=self.parallel_cfg.comm_group,
                num_heads=self.spec.num_heads,
                allow_head_padding=self.parallel_cfg.allow_head_padding,
            )
            if sp_enabled
            else None
        )
        return VisionBatchContext(
            grids=grids,
            patch_counts=patch_counts,
            output_counts=output_counts,
            cu_seqlens_end=build_cu_seqlens_end(grids, self.spec.attention_scope),
            total_patches=total_patches,
            total_out_tokens=sum(output_counts),
            sp_layout=sp_layout,
        )

    def _run_chunked(
        self,
        pixels: torch.Tensor,
        grids: tuple[tuple[int, int, int], ...],
        *,
        sp_enabled: bool,
        live_dtype: torch.dtype | None = None,
        live_device: torch.device | None = None,
    ) -> torch.Tensor:
        forward_fn = self._resolve_forward_fn()
        if live_dtype is None or live_device is None:
            live_dtype, live_device = self._live_dtype_and_device()
        patch_counts = [self.spec.item_patches(t, h, w) for t, h, w in grids]
        offsets = [0, *accumulate(patch_counts)]
        outputs: list[torch.Tensor] = []
        for chunk in _partition_items_by_cap(patch_counts, self.spec.effective_max_packed_patches()):
            ctx = self._make_context(tuple(grids[i] for i in chunk), sp_enabled=sp_enabled)
            sub_pixels = (
                pixels[offsets[chunk[0]] : offsets[chunk[-1] + 1]]
                if chunk == list(range(chunk[0], chunk[-1] + 1))
                else torch.cat([pixels[offsets[i] : offsets[i + 1]] for i in chunk], dim=0)
            )
            local_pixels = ctx.shard(sub_pixels, dim=0).to(device=live_device, dtype=live_dtype, non_blocking=True)
            outputs.append(forward_fn(local_pixels, ctx))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    def _encode_parsed_grids(self, pixel_values: torch.Tensor, grids: tuple[tuple[int, int, int], ...]) -> torch.Tensor:
        live_dtype, live_device = self._live_dtype_and_device()
        patch_counts = [self.spec.item_patches(t, h, w) for t, h, w in grids]
        total_patches = sum(patch_counts)
        if total_patches == 0:
            if pixel_values.shape[0] != 0:
                raise ValueError(
                    f"{self.spec.model_name} vision pixels ({pixel_values.shape[0]}) do not match empty grid"
                )
            return torch.empty((0, self.spec.out_hidden_size), dtype=live_dtype, device=live_device)
        pixels = self._normalize_pixels(pixel_values, total_patches)
        cfg = self.parallel_cfg
        if cfg.world_size <= 1 or cfg.mode in ("replicated", "tp"):
            return self._run_chunked(pixels, grids, sp_enabled=False, live_dtype=live_dtype, live_device=live_device)

        if cfg.mode == "auto":
            active_mode, schedule = select_dynamic_parallel_mode(
                patch_counts,
                cfg.world_size,
                num_heads=self.spec.num_heads,
                imbalance_threshold=cfg.imbalance_threshold,
                sp_min_patches=cfg.sp_min_patches,
                grids=grids,
                merge_unit=self.spec.sp_merge_unit,
                cost_model=cfg.cost_model,
                spec=self.spec,
                allow_head_padding=cfg.allow_head_padding,
            )
        else:
            active_mode, schedule = cast(Literal["dp", "sp"], cfg.mode), None

        if active_mode == "sp":
            return self._run_chunked(pixels, grids, sp_enabled=True, live_dtype=live_dtype, live_device=live_device)

        output_counts = [self.spec.item_output_tokens(t, h, w) for t, h, w in grids]
        per_item = data_parallel_encode(
            pixels,
            patch_counts,
            output_counts,
            run_local=lambda lp, idx: self._run_chunked(
                lp, tuple(grids[i] for i in idx), sp_enabled=False, live_dtype=live_dtype, live_device=live_device
            ),
            output_shape=(self.spec.out_hidden_size,),
            rank=cfg.rank,
            world_size=cfg.world_size,
            schedule=schedule,
            comm_group=cfg.comm_group,
            target_dtype=live_dtype,
            target_device=live_device,
        )
        return torch.cat(per_item, dim=0)

    def encode(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor | Sequence[Sequence[int]]) -> torch.Tensor:
        return self._encode_parsed_grids(pixel_values, self.parse_grids(grid_thw))

    def encode_items(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor | Sequence[Sequence[int]]
    ) -> list[torch.Tensor]:
        grids = self.parse_grids(grid_thw)
        packed = self._encode_parsed_grids(pixel_values, grids)
        return (
            [] if not grids else list(packed.split([self.spec.item_output_tokens(t, h, w) for t, h, w in grids], dim=0))
        )

    def profile(
        self,
        *,
        probe_grids: Sequence[Sequence[Sequence[int]]] | None = None,
        clock_fn: Callable[[], float] | None = None,
        force: bool = False,
    ) -> EncoderParallelConfig:
        live_dtype, live_device = self._live_dtype_and_device()
        self.parallel_cfg = profile_encoder_cost_model(
            self.parallel_cfg,
            spec=self.spec,
            dtype=live_dtype,
            device=live_device,
            run_tower=lambda px, g, sp: self._run_chunked(
                px, g, sp_enabled=sp, live_dtype=live_dtype, live_device=live_device
            ),
            probe_grids=probe_grids,
            clock_fn=clock_fn,
            force=force,
        )
        return self.parallel_cfg
