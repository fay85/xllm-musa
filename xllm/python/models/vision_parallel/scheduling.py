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

"""LPT assignment, NNLS startup latency profiling, and dynamic SP/DP mode selection."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from itertools import accumulate
from typing import Any, Literal

import torch

from scripts.logger import logger

from .ulysses import _group_all_gather
from .vision_config import (
    _DEFAULT_SP_MIN_GAIN_RATIO,
    _PROFILE_TIMED_ITERS,
    DEFAULT_IMBALANCE_THRESHOLD,
    DEFAULT_SP_MIN_PATCHES,
    EncoderCommGroup,
    EncoderLatencyModel,
    EncoderParallelConfig,
    LptSchedule,
    VisionParallelSpec,
    _grid_item_metrics,
    _partition_items_by_cap,
)


def _fit_nnls(features: Sequence[Sequence[float]], targets: Sequence[float]) -> tuple[float, ...]:
    """Exact non-negative least squares for small (1..6 variable) linear models."""
    if not features or len(features) != len(targets):
        raise ValueError("NNLS requires matching non-empty feature and target rows")
    num_vars = len(features[0])
    if not 1 <= num_vars <= 6:
        raise ValueError(f"NNLS expects 1..6 variables, got {num_vars}")

    x = torch.tensor(features, dtype=torch.float64)
    raw_y = torch.tensor(targets, dtype=torch.float64)
    if not bool(torch.isfinite(x).all().item()) or not bool(torch.isfinite(raw_y).all().item()):
        raise ValueError("NNLS requires finite feature and target values")
    y = raw_y.clamp(min=0.0)
    best_coef = torch.zeros(num_vars, dtype=torch.float64)
    best_err = float((y * y).sum().item())

    for mask in range(1, 1 << num_vars):
        cols = [idx for idx in range(num_vars) if (mask >> idx) & 1]
        sub_x = x[:, cols]
        sol = torch.linalg.lstsq(sub_x, y).solution
        if not bool((sol >= -1e-12).all().item()):
            continue
        sol = sol.clamp(min=0.0)
        err = float(((sub_x @ sol - y) ** 2).sum().item())
        if err < best_err:
            best_err = err
            candidate = torch.zeros(num_vars, dtype=torch.float64)
            for k, col in enumerate(cols):
                candidate[col] = sol[k]
            best_coef = candidate
    return tuple(float(val) for val in best_coef.tolist())


def _compute_mape_pct(features: Sequence[Sequence[float]], coefs: Sequence[float], targets: Sequence[float]) -> float:
    rel = [abs(sum(f * c for f, c in zip(row, coefs)) - t) / t for row, t in zip(features, targets) if t > 1e-6]
    return (sum(rel) / len(rel) * 100.0) if rel else 0.0


def _device_backend(device: torch.device) -> Any | None:
    name = "npu" if device.type == "privateuseone" else device.type
    return None if name == "cpu" else getattr(torch, name, None)


def _sync_device(device: torch.device) -> None:
    backend = _device_backend(device)
    if backend is not None and hasattr(backend, "synchronize"):
        backend.synchronize(device)


def _sync_group_ranks(device: torch.device, world_size: int, comm_group: EncoderCommGroup) -> None:
    _sync_device(device)
    if world_size > 1:
        _ = _group_all_gather(
            torch.zeros((1, 1), dtype=torch.float32, device=device), world_size=world_size, comm_group=comm_group
        )
        _sync_device(device)


def _default_profile_probe_grids(
    spec: VisionParallelSpec,
    world_size: int = 4,
) -> list[tuple[tuple[int, int, int], ...]]:
    """Six probes decoupling linear patch count from quadratic attention while respecting model caps."""
    align_step = (
        spec.spatial_align
        if isinstance(spec.spatial_align, int)
        else math.lcm(max(spec.spatial_align[0], 1), max(spec.spatial_align[1], 1))
    )
    u = max(align_step, int(round(math.sqrt(spec.sp_merge_unit))), 1)
    max_mult = 48
    if spec.max_spatial_size is not None:
        max_mult = min(max_mult, spec.max_spatial_size[0] // u, spec.max_spatial_size[1] // u)
    patch_cap = spec.effective_max_packed_patches()
    if patch_cap is not None:
        max_mult = min(max_mult, max(int(math.isqrt(patch_cap)) // u, 6))
    scale = max(max_mult // 6, 1)
    s1, s2, s3, s4, s6 = scale * u, 2 * scale * u, 3 * scale * u, 4 * scale * u, max_mult * u

    target_items = max(9, 3 * world_size)
    repeat_items = (
        max(2, patch_cap // max(s2 * s2, 1))
        if (patch_cap is not None and target_items * s2 * s2 > patch_cap)
        else target_items
    )
    multi: list[tuple[int, int, int]] = [(1, s2, s2)] * repeat_items
    if (spec.max_temporal_frames is None or spec.max_temporal_frames >= 2) and not spec.allow_2d_grid:
        t_probe = 2 if spec.max_temporal_frames is not None else 4
        if patch_cap is None or t_probe * s2 * s2 <= patch_cap:
            multi = [(t_probe, s2, s2), *([(1, s2, s2)] * max(1, repeat_items - t_probe))]
    return [((1, s1, s1),), ((1, s2, s2),), ((1, s3, s4),), ((1, s4, s4),), tuple(multi), ((1, s6, s6),)]


def profile_encoder_cost_model(
    parallel_cfg: EncoderParallelConfig,
    *,
    spec: VisionParallelSpec,
    dtype: torch.dtype,
    device: torch.device,
    run_tower: Callable[[torch.Tensor, tuple[tuple[int, int, int], ...], bool], torch.Tensor],
    probe_grids: Sequence[Sequence[Sequence[int]]] | None = None,
    clock_fn: Callable[[], float] | None = None,
    force: bool = False,
) -> EncoderParallelConfig:
    """Profile DP and Ulysses SP vision latencies across ranks and broadcast canonical NNLS coefficients."""
    if parallel_cfg.mode != "auto" or parallel_cfg.world_size <= 1:
        return parallel_cfg
    if not force and (not parallel_cfg.profile_enabled or device.type == "cpu"):
        return parallel_cfg

    probes = (
        [tuple((int(t), int(h), int(w)) for t, h, w in p) for p in probe_grids]
        if probe_grids is not None
        else _default_profile_probe_grids(spec, parallel_cfg.world_size)
    )
    if len(probes) < 3:
        raise ValueError(f"vision encoder profiling requires at least 3 probe grids, got {len(probes)}")

    timer = time.perf_counter if clock_fn is None else clock_fn
    world_size, rank, comm_group = parallel_cfg.world_size, parallel_cfg.rank, parallel_cfg.comm_group
    merge_unit, patch_cap = spec.sp_merge_unit, spec.effective_max_packed_patches()
    probe_features: list[tuple[float, float, float, float, float]] = []
    tower_times, ag_times, sp_times = [], [], []

    with torch.inference_mode():
        warm_px = torch.zeros((sum(t * h * w for t, h, w in probes[0]), *spec.patch_shape), dtype=dtype, device=device)
        _ = _group_all_gather(run_tower(warm_px, probes[0], False), world_size=world_size, comm_group=comm_group)
        _ = run_tower(warm_px, probes[0], True)
        _sync_device(device)
        del warm_px

        for grids in probes:
            item_patches, item_pairs, item_outs, _, _ = _grid_item_metrics(grids, spec)
            patches, pairs, out_rows = sum(item_patches), sum(item_pairs), sum(item_outs)
            chunks = _partition_items_by_cap(item_patches, patch_cap)
            padded_patches = sum(
                (((sum(item_patches[i] for i in ch) // merge_unit) + world_size - 1) // world_size)
                * world_size
                * merge_unit
                for ch in chunks
            )
            probe_features.append(
                (float(len(chunks)), patches * 1e-3, pairs * 1e-6, out_rows * 1e-3, padded_patches * 1e-3)
            )

            pixels = torch.zeros((patches, *spec.patch_shape), dtype=dtype, device=device)
            _ = _group_all_gather(run_tower(pixels, grids, False), world_size=world_size, comm_group=comm_group)
            _ = run_tower(pixels, grids, True)

            for _ in range(_PROFILE_TIMED_ITERS):
                _sync_group_ranks(device, world_size, comm_group)
                t0 = timer()
                local_out = run_tower(pixels, grids, False)
                _sync_device(device)
                tower_times.append(max((timer() - t0) * 1000.0, 0.0))

                ag_input = local_out.contiguous()
                _sync_group_ranks(device, world_size, comm_group)
                t0 = timer()
                _ = _group_all_gather(ag_input, world_size=world_size, comm_group=comm_group)
                _sync_device(device)
                ag_times.append(max((timer() - t0) * 1000.0, 0.0))
                del local_out, ag_input

                _sync_group_ranks(device, world_size, comm_group)
                t0 = timer()
                _ = run_tower(pixels, grids, True)
                _sync_device(device)
                sp_times.append(max((timer() - t0) * 1000.0, 0.0))
            del pixels

        local_samples = torch.tensor([[*tower_times, *ag_times, *sp_times]], dtype=torch.float32, device=device)
        gathered_samples = _group_all_gather(local_samples, world_size=world_size, comm_group=comm_group)
        fit_mapes = (0.0, 0.0, 0.0)
        local_coeffs = torch.zeros((1, 9), dtype=torch.float32, device=device)
        if rank == 0:
            rank_max = gathered_samples.detach().cpu().to(torch.float64).max(dim=0).values
            if bool(torch.isfinite(rank_max).all().item()):
                med = rank_max.reshape(3, len(probes), _PROFILE_TIMED_ITERS).median(dim=-1).values
                max_tower, max_ag, max_sp = med[0].tolist(), med[1].tolist(), med[2].tolist()
                if max(max_tower, default=0.0) > 0.0 or max(max_sp, default=0.0) > 0.0:
                    dp_f = [(c, p, q) for c, p, q, _, _ in probe_features]
                    ag_f = [(1.0, g) for _, _, _, g, _ in probe_features]
                    sp_f = [(c, p_pad, q) for c, _, q, _, p_pad in probe_features]
                    dp_c = _fit_nnls(dp_f, max_tower)
                    ag_c = _fit_nnls(ag_f, max_ag)
                    min_c1, min_c2 = dp_c[1] / world_size, dp_c[2] / world_size
                    sp_excess = _fit_nnls(
                        sp_f,
                        [t - min_c1 * p_pad - min_c2 * q for (_, p_pad, q), t in zip(sp_f, max_sp)],
                    )
                    sp_c = (sp_excess[0], min_c1 + sp_excess[1], min_c2 + sp_excess[2])
                    fit_mapes = (
                        _compute_mape_pct(dp_f, dp_c, max_tower),
                        _compute_mape_pct(ag_f, ag_c, max_ag),
                        _compute_mape_pct(sp_f, sp_c, max_sp),
                    )
                    local_coeffs = torch.tensor([[1.0, *dp_c, *ag_c, *sp_c]], dtype=torch.float32, device=device)

        gathered_coeffs = _group_all_gather(local_coeffs, world_size=world_size, comm_group=comm_group)
        broadcast_row = [float(val) for val in gathered_coeffs[0].detach().cpu().tolist()]
        del local_samples, gathered_samples, local_coeffs, gathered_coeffs

    backend = _device_backend(device)
    if backend is not None and hasattr(backend, "empty_cache"):
        backend.empty_cache()

    if broadcast_row[0] < 0.5:
        if rank == 0:
            logger.warning(
                f"{spec.model_name} vision encoder SP/DP profile produced degenerate timings; "
                "falling back to LPT imbalance heuristic"
            )
        return parallel_cfg

    cm = EncoderLatencyModel(*broadcast_row[1:])
    if rank == 0:
        logger.info(
            f"{spec.model_name} vision encoder SP/DP profile calibrated ({comm_group}_size={world_size}, "
            f"iters={_PROFILE_TIMED_ITERS}, mape=dp:{fit_mapes[0]:.1f}%/ag:{fit_mapes[1]:.1f}%/sp:{fit_mapes[2]:.1f}%): "
            f"dp_tower=({cm.dp_c0_ms:.3f} + {cm.dp_c1_ms:.3f}*kP + {cm.dp_c2_ms:.4f}*MQ) ms, "
            f"all_gather=({cm.ag_alpha_ms:.3f} + {cm.ag_beta_ms:.3f}*kOut) ms, "
            f"sp=({cm.sp_c0_ms:.3f} + {cm.sp_c1_ms:.3f}*kP + {cm.sp_c2_ms:.4f}*MQ) ms"
        )
    return replace(parallel_cfg, cost_model=cm)


def lpt_item_assignment(sizes: Sequence[int], num_ranks: int) -> tuple[list[int], list[int], list[int]]:
    """Assign whole items to ranks: largest first, to the least-loaded rank."""
    if num_ranks <= 0:
        raise ValueError("vision encoder DP rank count must be positive")
    if any(size < 0 for size in sizes):
        raise ValueError("vision encoder DP item sizes must not be negative")
    assignments: list[list[int]] = [[] for _ in range(num_ranks)]
    loads = [0] * num_ranks
    for item_idx in sorted(range(len(sizes)), key=lambda i: sizes[i], reverse=True):
        target_rank = min(range(num_ranks), key=lambda r: loads[r])
        assignments[target_rank].append(item_idx)
        loads[target_rank] += sizes[item_idx]
    order = [idx for group in assignments for idx in group]
    return order, [len(group) for group in assignments], loads


def build_lpt_schedule(sizes: Sequence[int], num_ranks: int) -> LptSchedule:
    """Build a reusable LPT assignment schedule and load summary."""
    order, counts, loads = lpt_item_assignment(sizes, num_ranks)
    offsets = [0, *accumulate(counts)]
    assignments = tuple(tuple(order[s:e]) for s, e in zip(offsets[:-1], offsets[1:]))
    return LptSchedule(
        assignments=assignments, loads=tuple(loads), total_load=sum(loads), max_load=max(loads, default=0)
    )


def select_dynamic_parallel_mode(
    patch_counts: Sequence[int],
    world_size: int,
    *,
    num_heads: int,
    imbalance_threshold: float = DEFAULT_IMBALANCE_THRESHOLD,
    sp_min_patches: int = DEFAULT_SP_MIN_PATCHES,
    sp_min_gain_ratio: float = _DEFAULT_SP_MIN_GAIN_RATIO,
    grids: Sequence[Sequence[int]] | None = None,
    merge_unit: int = 4,
    cost_model: EncoderLatencyModel | None = None,
    spec: VisionParallelSpec | None = None,
    allow_head_padding: bool = False,
) -> tuple[Literal["dp", "sp"], LptSchedule]:
    """Deterministically select DP vs Ulysses SP using the calibrated cost model or LPT load ratio."""
    if num_heads <= 0:
        raise ValueError(f"vision encoder num_heads must be positive, got {num_heads}")
    if not math.isfinite(imbalance_threshold) or imbalance_threshold < 1.0:
        raise ValueError(f"imbalance_threshold must be finite and >= 1.0, got {imbalance_threshold}")
    if sp_min_patches < 0:
        raise ValueError(f"sp_min_patches must be >= 0, got {sp_min_patches}")
    if not math.isfinite(sp_min_gain_ratio) or not 0.0 <= sp_min_gain_ratio < 1.0:
        raise ValueError(f"sp_min_gain_ratio must be in [0.0, 1.0), got {sp_min_gain_ratio}")

    total_patches = sum(patch_counts)
    head_pad_ok = allow_head_padding or (spec.allow_head_padding if spec is not None else False)
    if world_size <= 1 or total_patches <= 0 or (not head_pad_ok and num_heads % world_size != 0):
        return "dp", build_lpt_schedule(patch_counts, world_size)

    if cost_model is not None and grids is not None:
        if len(grids) != len(patch_counts):
            raise ValueError("vision encoder grids count does not match patch_counts")
        g_patches, g_pairs, _, eff_unit, _ = _grid_item_metrics(grids, spec, merge_unit)
        if eff_unit <= 0:
            raise ValueError(f"vision encoder merge_unit must be positive, got {eff_unit}")
        schedule = build_lpt_schedule([cost_model.item_weight_ns(p, q) for p, q in zip(g_patches, g_pairs)], world_size)
        if total_patches < sp_min_patches:
            return "dp", schedule
        dp_ms = cost_model.predict_dp_ms(grids, schedule, merge_unit=eff_unit, spec=spec)
        sp_ms = cost_model.predict_sp_ms(grids, merge_unit=eff_unit, world_size=world_size, spec=spec)
        return ("sp" if sp_ms < dp_ms * (1.0 - sp_min_gain_ratio) else "dp"), schedule

    schedule = build_lpt_schedule(patch_counts, world_size)
    is_sp = (
        total_patches >= sp_min_patches and schedule.max_load * world_size > schedule.total_load * imbalance_threshold
    )
    return ("sp" if is_sp else "dp"), schedule
