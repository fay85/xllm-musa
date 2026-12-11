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

"""RACE (Refresh-Anchored Cache) step-level DiT cache.

Port of ``core/framework/dit_cache/race.cpp``. Joyo tracks one post-CFG
mixed-velocity trajectory (no cond/uncond split). With ``cfg_size=2`` the
pipeline gathers before Zero-Star on refresh steps; gate decisions also
allreduce over the CFG group so both ranks reuse together. Dual-modality
gating matches the C++ Joyo path: video and audio features, SeaCache
spectral filter, at most two consecutive reuses.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import torch
import torch.distributed as dist

from scripts.logger import logger
from xllm.python.distributed import collectives

from .base import register_cache_policy

_METRIC_EPS = 1e-16
_SIGMA_CLAMP_MIN = 1e-6
_MAX_CONSECUTIVE_MODALITY_REUSES = 2


def _to_fp32_snapshot(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.float32:
        return tensor.clone()
    return tensor.to(torch.float32)


def _sigma_list(sigmas: torch.Tensor | None) -> list[float]:
    if sigmas is None:
        return []
    cpu = sigmas.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    return [float(v) for v in cpu.tolist()]


def _apply_spectral_filter(features: torch.Tensor, sigma: float, power: float) -> torch.Tensor:
    """Separable mean-normalized spectral filter (SeaCache / C++ ``apply_spectral_filter``)."""
    value = features.contiguous().to(torch.float32)
    spatial_dim_count = value.dim() - 2
    dims = [value.dim() - 2 - index for index in range(spatial_dim_count)]
    spectrum = torch.fft.fftn(value, dim=dims)
    clamped = min(max(float(sigma), _SIGMA_CLAMP_MIN), 1.0 - _SIGMA_CLAMP_MIN)
    a = 1.0 - clamped
    b = clamped
    response = torch.ones((), dtype=value.dtype, device=value.device)
    for axis in dims:
        frequency = torch.fft.fftfreq(value.size(axis), device=value.device, dtype=value.dtype)
        prior = (frequency.abs().pow(power) + _METRIC_EPS).reciprocal()
        gain = (a * prior) / (a * a * prior + b * b + _METRIC_EPS)
        gain_shape = [1] * value.dim()
        gain_shape[axis] = value.size(axis)
        response = response * gain.reshape(gain_shape)
    response_mean = float(response.mean().item())
    if math.isfinite(response_mean) and response_mean > 0.0:
        response = response / response_mean
    channel_first = spectrum.movedim(-1, 1)
    filtered = (
        (channel_first * response.movedim(-1, 1)).movedim(1, -1)
        if channel_first.is_contiguous()
        else spectrum * response
    )
    return torch.fft.ifftn(filtered, dim=dims).real.to(features.dtype)


class _Trajectory:
    def __init__(self) -> None:
        self.sigmas: list[float] = []
        self.history: deque[tuple[torch.Tensor, torch.Tensor]] = deque()
        self.state_secant: torch.Tensor | None = None
        self.output_secant: torch.Tensor | None = None
        self.anchor_sigma = 0.0
        self.sum_h = 0.0
        self.sum_sigma_h = 0.0
        self.reuse_count = 0

    def clear_runtime(self) -> None:
        self.history.clear()
        self.state_secant = None
        self.output_secant = None
        self.anchor_sigma = 0.0
        self.sum_h = 0.0
        self.sum_sigma_h = 0.0
        self.reuse_count = 0


class RaceCache:
    """Step-level RACE hooks. Joyo tracks one packed-CFG trajectory."""

    def __init__(self, sp_group: str | None, options: dict[str, Any] | None) -> None:
        options = options or {}
        self.sp_group = sp_group
        # Optional CFG process-group name so cfg_size=2 hosts agree on reuse.
        self.cfg_group = options.get("cfg_group")
        self.threshold = float(options.get("threshold", 0.3))
        self.power = float(options.get("power", 3.0))
        if self.threshold < 0.0:
            raise ValueError("RACE threshold must be >= 0")
        if self.power <= 0.0:
            raise ValueError("RACE spectral power must be > 0")
        self.infer_steps = 0
        self.num_blocks = 0
        self.primary = _Trajectory()
        self.audio = _Trajectory()
        self.refresh_count = 0
        self.replicated_state = False
        self.dual_modality_gate = False
        self.previous_modality_metrics: list[torch.Tensor | None] = [None, None]
        self.accumulated_modality_changes = [0.0, 0.0]
        self.consecutive_reuses = 0
        self.previous_metric: torch.Tensor | None = None
        self.accumulated = 0.0
        self.pending_reuse = False
        self.gate_noise_levels: list[float] = []
        self.audio_gate_noise_levels: list[float] = []
        self.target_patch_count = 0
        self.target_spatial_grid: tuple[int, ...] = ()
        self._warned_legacy = False

    def set_context(
        self,
        infer_steps: int,
        num_blocks: int,
        *,
        sigmas: torch.Tensor | None = None,
        audio_sigmas: torch.Tensor | None = None,
        target_patch_count: int = 0,
        target_spatial_grid: tuple[int, ...] | list[int] | None = None,
        race_replicated_state: bool = False,
        race_gate_noise_levels: torch.Tensor | None = None,
        race_audio_gate_noise_levels: torch.Tensor | None = None,
        race_dual_modality_gate: bool = False,
        **_unused: Any,
    ) -> None:
        self.infer_steps = int(infer_steps)
        self.num_blocks = int(num_blocks)
        self.primary.sigmas = _sigma_list(sigmas)
        self.audio.sigmas = _sigma_list(audio_sigmas)
        self.gate_noise_levels = _sigma_list(race_gate_noise_levels)
        self.audio_gate_noise_levels = _sigma_list(race_audio_gate_noise_levels)
        if self.gate_noise_levels and len(self.gate_noise_levels) != len(self.primary.sigmas):
            raise ValueError("RACE gate noise grid must match the sampler sigma grid")
        if self.audio_gate_noise_levels and len(self.audio_gate_noise_levels) != len(self.audio.sigmas):
            raise ValueError("RACE audio gate noise grid must match the audio sigma grid")
        self.replicated_state = bool(race_replicated_state)
        self.dual_modality_gate = bool(race_dual_modality_gate)
        self.target_patch_count = int(target_patch_count)
        self.target_spatial_grid = tuple(int(v) for v in (target_spatial_grid or ()))
        self._reset_runtime()
        logger.info(
            "Joyo RACE cache active=1 threshold=%s power=%s dual_modality=%s",
            self.threshold,
            self.power,
            int(self.dual_modality_gate),
        )

    def _reset_runtime(self) -> None:
        self.primary.clear_runtime()
        self.audio.clear_runtime()
        self.refresh_count = 0
        self.previous_metric = None
        self.accumulated = 0.0
        self.previous_modality_metrics = [None, None]
        self.accumulated_modality_changes = [0.0, 0.0]
        self.consecutive_reuses = 0
        self.pending_reuse = False

    def on_before_step(
        self,
        step_index: int,
        tensors: dict[str, torch.Tensor],
        use_cfg: bool = False,
    ) -> bool:
        del use_cfg
        state = tensors.get("state")
        if state is None:
            if not self._warned_legacy:
                logger.warning(
                    "RACE is selected but this transformer uses the block-level cache contract, so it runs uncached."
                )
                self._warned_legacy = True
            return False
        if step_index < 1 or step_index > self.infer_steps:
            raise ValueError(f"RACE step {step_index} is outside {self.infer_steps} inference steps")
        if len(self.primary.sigmas) != self.infer_steps + 1:
            raise ValueError("RACE requires the sampler sigma grid via set_context")
        if state.size(0) != 1:
            raise ValueError("RACE supports one request per trajectory")
        if step_index == 1:
            self._reset_runtime()

        audio_state = tensors.get("audio_state")
        if (audio_state is not None) != bool(self.audio.sigmas):
            raise ValueError("audio_state and audio sigma grid must be provided together")
        if audio_state is not None:
            if audio_state.size(0) != 1:
                raise ValueError("RACE supports one request per trajectory")
            if len(self.audio.sigmas) != self.infer_steps + 1:
                raise ValueError("RACE audio sigma grid must have infer_steps+1 values")

        if self.dual_modality_gate:
            self.pending_reuse = not self._refresh_dual_modality(step_index, tensors, state.device)
            return self.pending_reuse

        gate_feature = tensors.get("gate_feature")
        if gate_feature is None:
            raise ValueError("RACE requires a gate feature")
        index = step_index - 1
        gate_noise = self.gate_noise_levels[index] if self.gate_noise_levels else self.primary.sigmas[index]
        endpoint = step_index == 1 or step_index == self.infer_steps
        if endpoint:
            metric = gate_feature.to(torch.float32)
            if 0 < self.target_patch_count < gate_feature.size(1):
                metric = metric[:, : self.target_patch_count]
        else:
            metric = self._filter_target_segment(gate_feature, gate_noise)
        refresh = endpoint or self.previous_metric is None
        if not refresh:
            distance = float((metric - self.previous_metric).abs().mean()) / (
                float(self.previous_metric.abs().mean()) + _METRIC_EPS
            )
            self.accumulated += distance
            refresh = self.accumulated >= self.threshold
        refresh = self._synchronize_refresh(refresh, state.device)
        if refresh:
            self.accumulated = 0.0
        self.previous_metric = metric.detach()
        self.pending_reuse = not refresh
        return self.pending_reuse

    def _refresh_dual_modality(
        self,
        step_index: int,
        tensors: dict[str, torch.Tensor],
        device: torch.device,
    ) -> bool:
        metrics: list[torch.Tensor | None] = [
            tensors.get("video_gate_feature"),
            tensors.get("audio_gate_feature"),
        ]
        if metrics[0] is None:
            raise ValueError("RACE dual-modality gating requires video_gate_feature")
        if (metrics[1] is not None) != bool(self.audio.sigmas):
            raise ValueError("audio_gate_feature and audio sigma grid must be provided together")
        modality_count = 2 if metrics[1] is not None else 1
        endpoint = step_index == 1 or step_index == self.infer_steps
        forced = endpoint or self.threshold <= 0.0 or self.consecutive_reuses >= _MAX_CONSECUTIVE_MODALITY_REUSES
        if not endpoint and self.threshold > 0.0:
            index = step_index - 1
            video_noise = self.gate_noise_levels[index] if self.gate_noise_levels else self.primary.sigmas[index]
            if metrics[0].size(1) != self.target_patch_count:
                raise ValueError("video_gate_feature sequence must equal target_patch_count")
            metrics[0] = self._filter_target_segment(metrics[0], video_noise)
            if metrics[1] is not None:
                audio_noise = (
                    self.audio_gate_noise_levels[index] if self.audio_gate_noise_levels else self.audio.sigmas[index]
                )
                metrics[1] = _apply_spectral_filter(metrics[1].to(torch.float32), audio_noise, self.power)
        refresh = forced
        if not forced:
            for i in range(modality_count):
                previous = self.previous_modality_metrics[i]
                current = metrics[i]
                if previous is None or current is None:
                    refresh = True
                    break
                prev_fp32 = previous.to(torch.float32)
                cur_fp32 = current.to(torch.float32)
                change = float((cur_fp32 - prev_fp32).abs().sum())
                magnitude = float(prev_fp32.abs().sum())
                if not math.isfinite(change) or not math.isfinite(magnitude):
                    refresh = True
                    continue
                self.accumulated_modality_changes[i] += change / (magnitude + _METRIC_EPS)
                refresh = refresh or self.accumulated_modality_changes[i] >= self.threshold
            refresh = self._synchronize_refresh(refresh, device)
        for i in range(modality_count):
            if metrics[i] is not None:
                self.previous_modality_metrics[i] = metrics[i].detach()
        if refresh:
            self.accumulated_modality_changes = [0.0, 0.0]
            self.consecutive_reuses = 0
        else:
            self.consecutive_reuses += 1
        logger.info(
            "Joyai RACE gate step=%s scored=%s video_acc=%s audio_acc=%s consecutive_reuses=%s refresh=%s",
            step_index,
            int(not forced),
            self.accumulated_modality_changes[0],
            self.accumulated_modality_changes[1],
            self.consecutive_reuses,
            int(refresh),
        )
        return refresh

    def on_after_step(self, step_index: int, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        state = tensors.get("state")
        if state is None:
            return tensors
        out: dict[str, torch.Tensor] = {
            "output": self._advance(self.primary, step_index, state, tensors.get("output")),
        }
        audio_state = tensors.get("audio_state")
        if audio_state is not None:
            out["audio_output"] = self._advance(self.audio, step_index, audio_state, tensors.get("audio_output"))
        if not self.pending_reuse:
            self.refresh_count += 1
            if step_index == self.infer_steps:
                logger.info(
                    "RACE trajectory finished: %s refreshes over %s steps",
                    self.refresh_count,
                    self.infer_steps,
                )
                self._reset_runtime()
        return out

    def _synchronize_refresh(self, refresh: bool, device: torch.device) -> bool:
        decision = torch.full((), 1 if refresh else 0, dtype=torch.int32, device=device)
        reduced = False
        for group_name in (self.sp_group, self.cfg_group):
            if not group_name:
                continue
            group = collectives.named_group(group_name, device)
            if group is None or group.size() <= 1:
                continue
            dist.all_reduce(decision, op=dist.ReduceOp.MAX, group=group)
            reduced = True
        if not reduced:
            return refresh
        return int(decision.item()) != 0

    def _advance(
        self,
        trajectory: _Trajectory,
        step_id: int,
        state: torch.Tensor,
        raw_output: torch.Tensor | None,
    ) -> torch.Tensor:
        if (raw_output is not None) == self.pending_reuse:
            raise ValueError("the transformer must provide its model output exactly on refresh steps")
        if raw_output is None and not trajectory.history:
            raise ValueError("RACE reuse requires a refresh history")
        if raw_output is not None and tuple(raw_output.shape) != tuple(state.shape):
            raise ValueError("state and velocity must have the same shape")
        sigma = trajectory.sigmas[step_id - 1]
        next_sigma = trajectory.sigmas[step_id]
        h = next_sigma - sigma
        if self.pending_reuse:
            output = self._predict(trajectory, state).to(state.dtype)
            trajectory.sum_h += h
            trajectory.sum_sigma_h += sigma * h
            trajectory.reuse_count += 1
            return output
        output = raw_output
        if trajectory.reuse_count > 0:
            if h == 0.0:
                raise ValueError("a correction needs a nonzero sampler step")
            span = sigma - trajectory.anchor_sigma
            if span == 0.0:
                raise ValueError("a reuse interval must span distinct sigmas")
            residual = raw_output.to(torch.float32) - self._predict(trajectory, state)
            weight = (trajectory.sum_sigma_h - trajectory.anchor_sigma * trajectory.sum_h) / span
            correction = residual * weight
            output = (raw_output.to(torch.float32) + correction / h).to(raw_output.dtype)
        trajectory.history.append((_to_fp32_snapshot(state), _to_fp32_snapshot(raw_output)))
        while len(trajectory.history) > 2:
            trajectory.history.popleft()
        trajectory.state_secant = None
        trajectory.output_secant = None
        trajectory.anchor_sigma = sigma
        trajectory.sum_h = h
        trajectory.sum_sigma_h = sigma * h
        trajectory.reuse_count = 0
        return output

    def _predict(self, trajectory: _Trajectory, state: torch.Tensor) -> torch.Tensor:
        if not trajectory.history:
            raise ValueError("RACE prediction requires a refresh history")
        anchor_state, anchor_output = trajectory.history[-1]
        if tuple(state.shape) != tuple(anchor_state.shape):
            raise ValueError("state shape changed within a trajectory")
        if len(trajectory.history) == 1:
            return anchor_output.clone()
        if trajectory.state_secant is None:
            front_state, front_output = trajectory.history[0]
            trajectory.state_secant = front_state - anchor_state
            trajectory.output_secant = front_output - anchor_output
        displacement = state.to(torch.float32) - anchor_state
        stats = torch.stack(
            [
                (trajectory.state_secant * displacement).sum(),
                (trajectory.state_secant * trajectory.state_secant).sum(),
            ]
        )
        if not self.replicated_state:
            group = collectives.named_group(self.sp_group, state.device)
            if group is not None and group.size() > 1:
                dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
        numerator = float(stats[0].item())
        denominator = float(stats[1].item())
        coefficient = numerator / denominator if denominator != 0.0 else 0.0
        return anchor_output + coefficient * trajectory.output_secant

    def _filter_target_segment(self, gate_feature: torch.Tensor, sigma: float) -> torch.Tensor:
        if self.target_patch_count <= 0:
            raise ValueError("RACE gating requires the target segment via set_context")
        if len(self.target_spatial_grid) != 3:
            raise ValueError("RACE gating requires the target (t, h, w) patch grid")
        if self.target_patch_count > gate_feature.size(1):
            raise ValueError("the target segment exceeds the gate feature sequence")
        batch_size = gate_feature.size(0)
        channels = gate_feature.size(2)
        segment = gate_feature[:, : self.target_patch_count].to(torch.float32)
        t, h, w = self.target_spatial_grid
        filtered = _apply_spectral_filter(segment.reshape(batch_size, t, h, w, channels), sigma, self.power)
        return filtered.reshape(batch_size, self.target_patch_count, channels)


register_cache_policy("RACE", "xllm.python.model_executor.dit_cache.race", "RaceCache")
