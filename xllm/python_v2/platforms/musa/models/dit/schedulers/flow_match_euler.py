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

"""FlowMatch Euler discrete scheduler for Qwen-Image-2.1 on MUSA."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.util import find_spec

import torch

_HAS_TRITON = find_spec("triton") is not None


def _strict_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Expected integer {name}, got {value!r}")
    return value


def _strict_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected float {name}, got {value!r}")
    return float(value)


def _strict_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected bool {name}, got {value!r}")
    return value


def combine_cfg_noise(positive: torch.Tensor, negative: torch.Tensor, scale: float) -> torch.Tensor:
    """Combine positive and negative CFG noise predictions in exact BF16 order."""
    if positive.shape != negative.shape or positive.dtype != negative.dtype or positive.device != negative.device:
        raise ValueError("CFG positive/negative noise tensors must have identical shape, dtype, and device")
    if isinstance(scale, bool) or not math.isfinite(scale) or scale <= 1.0:
        raise ValueError(f"CFG scale must be finite and > 1.0, got {scale!r}")
    # Preserve exact BF16 operation order without EditPlus norm renormalization.
    return negative + scale * (positive - negative)


@dataclass(frozen=True)
class FlowMatchEulerDiscreteSchedulerConfig:
    """Configuration for FlowMatchEulerDiscreteScheduler."""

    num_train_timesteps: int = 1000
    shift: float = 1.0
    use_dynamic_shifting: bool = True
    base_shift: float = 0.5
    max_shift: float = 1.15
    base_image_seq_len: int = 256
    max_image_seq_len: int = 4096
    shift_terminal: float | None = None
    time_shift_type: str = "exponential"
    invert_sigmas: bool = False

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> FlowMatchEulerDiscreteSchedulerConfig:
        raw_terminal = config.get("shift_terminal", -1.0)
        shift_terminal: float | None
        if raw_terminal is None:
            shift_terminal = None
        else:
            terminal_val = _strict_float(raw_terminal, "shift_terminal")
            shift_terminal = None if terminal_val == -1.0 else terminal_val
        return cls(
            num_train_timesteps=_strict_int(config.get("num_train_timesteps", 1000), "num_train_timesteps"),
            shift=_strict_float(config.get("shift", 1.0), "shift"),
            use_dynamic_shifting=_strict_bool(config.get("use_dynamic_shifting", True), "use_dynamic_shifting"),
            base_shift=_strict_float(config.get("base_shift", 0.5), "base_shift"),
            max_shift=_strict_float(config.get("max_shift", 1.15), "max_shift"),
            base_image_seq_len=_strict_int(config.get("base_image_seq_len", 256), "base_image_seq_len"),
            max_image_seq_len=_strict_int(config.get("max_image_seq_len", 4096), "max_image_seq_len"),
            shift_terminal=shift_terminal,
            time_shift_type=str(config.get("time_shift_type", "exponential")),
            invert_sigmas=_strict_bool(config.get("invert_sigmas", False), "invert_sigmas"),
        )

    def validate(self) -> None:
        """Validate static scheduler hyperparameters before loading weights or stepping."""
        if self.num_train_timesteps <= 0:
            raise ValueError("num_train_timesteps must be positive")
        if not (math.isfinite(self.shift) and self.shift > 0.0):
            raise ValueError(f"Scheduler shift must be positive and finite, got {self.shift}")
        if not (math.isfinite(self.base_shift) and math.isfinite(self.max_shift)):
            raise ValueError("Scheduler base_shift and max_shift must be finite")
        if self.use_dynamic_shifting and self.max_image_seq_len <= self.base_image_seq_len:
            raise ValueError("max_image_seq_len must exceed base_image_seq_len")
        if self.shift_terminal is not None and not (
            math.isfinite(self.shift_terminal) and 0.0 <= self.shift_terminal < 1.0
        ):
            raise ValueError("shift_terminal must be in [0, 1)")
        if self.time_shift_type not in ("exponential", "linear"):
            raise ValueError(f"Unsupported time_shift_type: {self.time_shift_type!r}")


class FlowMatchEulerDiscreteScheduler:
    """Request-local FlowMatch Euler scheduler matching the C++ reference."""

    def __init__(self, config: FlowMatchEulerDiscreteSchedulerConfig) -> None:
        config.validate()
        self.config = config
        timesteps = torch.arange(config.num_train_timesteps, 0, -1, dtype=torch.float32)
        sigmas = timesteps / float(config.num_train_timesteps)
        if not config.use_dynamic_shifting:
            sigmas = config.shift * sigmas / (1.0 + (config.shift - 1.0) * sigmas)
        self._sigma_max = float(sigmas[0].item())
        self._sigma_min = float(sigmas[-1].item())
        self._timesteps = sigmas * float(config.num_train_timesteps)
        self._sigmas = sigmas
        self._step_deltas = sigmas[1:] - sigmas[:-1]
        self._step_index: int | None = None
        self._begin_index: int | None = None

    @property
    def timesteps(self) -> torch.Tensor:
        return self._timesteps

    @property
    def sigmas(self) -> torch.Tensor:
        return self._sigmas

    def compute_mu(self, image_seq_len: int) -> float:
        cfg = self.config
        slope = (cfg.max_shift - cfg.base_shift) / float(cfg.max_image_seq_len - cfg.base_image_seq_len)
        return float(cfg.base_shift + slope * (image_seq_len - cfg.base_image_seq_len))

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    def _time_shift(self, mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
        t64 = t.to(torch.float64)
        r = torch.pow(1.0 / t64 - 1.0, float(sigma))
        if self.config.time_shift_type == "exponential":
            if mu >= 0.0:
                return 1.0 / (1.0 + r * math.exp(-mu))
            exp_mu = math.exp(mu)
            return exp_mu / (exp_mu + r)
        if mu <= 0.0:
            raise ValueError(f"Linear time shift requires positive mu, got {mu}")
        return mu / (mu + r)

    def _shift_and_stretch(self, t: torch.Tensor, *, mu: float | None, sigma: float = 1.0) -> torch.Tensor:
        """Compute time shift and optional terminal stretch in FP64 without cancellation or overflow."""
        cfg = self.config
        t64 = t.to(torch.float64)
        if not bool(torch.all((t64 > 0.0) & (t64 <= 1.0)).item()):
            raise ValueError("Scheduler sigmas must lie in (0, 1]")
        if cfg.use_dynamic_shifting:
            assert mu is not None
            if not math.isfinite(mu):
                raise ValueError(f"mu must be finite, got {mu}")

        if cfg.shift_terminal is None:
            if cfg.use_dynamic_shifting:
                assert mu is not None
                return self._time_shift(mu, sigma, t64)
            return cfg.shift * t64 / (1.0 + (cfg.shift - 1.0) * t64)

        # Express (1 - z_i) / (1 - z_{-1}) directly in terms of r = (1/t - 1)^sigma so scale
        # cancels cleanly and large mu never suffers FP32/FP64 1 - z cancellation or exp(mu) overflow.
        r = torch.pow(1.0 / t64 - 1.0, float(sigma)) if cfg.use_dynamic_shifting else (1.0 / t64 - 1.0)
        r_last = float(r[-1].item())
        if not math.isfinite(r_last) or r_last <= 0.0:
            raise ValueError("shift_terminal stretching encountered zero scale_factor")

        if cfg.use_dynamic_shifting and cfg.time_shift_type == "exponential" and mu is not None and mu < 0.0:
            exp_mu = math.exp(mu)
            ratio = torch.where(r == 0.0, torch.zeros_like(r), (r / r_last) * ((exp_mu + r_last) / (exp_mu + r)))
        else:
            if not cfg.use_dynamic_shifting:
                inv_scale = 1.0 / float(cfg.shift)
            elif cfg.time_shift_type == "exponential":
                assert mu is not None
                inv_scale = math.exp(-mu)
            else:
                assert mu is not None
                if mu <= 0.0:
                    raise ValueError(f"Linear time shift requires positive mu, got {mu}")
                inv_scale = 1.0 / mu
            ratio = (r / r_last) * ((1.0 + r_last * inv_scale) / (1.0 + r * inv_scale))
        return 1.0 - (1.0 - float(cfg.shift_terminal)) * ratio

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: torch.device,
        *,
        sigmas: Sequence[float] | None = None,
        mu: float | None = None,
    ) -> None:
        cfg = self.config
        if cfg.use_dynamic_shifting and mu is None:
            raise ValueError("mu must be provided when use_dynamic_shifting is true")
        if num_inference_steps <= 0:
            raise ValueError("num_inference_steps must be positive")
        if sigmas is not None:
            if len(sigmas) != num_inference_steps:
                raise ValueError("sigmas length must equal num_inference_steps")
            sigmas_tensor = torch.tensor(list(sigmas), dtype=torch.float64)
        else:
            start = self._sigma_max * float(cfg.num_train_timesteps)
            end = self._sigma_min * float(cfg.num_train_timesteps)
            step = (end - start) / float(num_inference_steps - 1) if num_inference_steps > 1 else 0.0
            ts = torch.arange(num_inference_steps, dtype=torch.float64) * step + start
            if num_inference_steps > 1:
                ts[-1] = end
            sigmas_tensor = ts / float(cfg.num_train_timesteps)

        sigmas_tensor = self._shift_and_stretch(sigmas_tensor, mu=mu).to(dtype=torch.float32)
        if cfg.invert_sigmas:
            sigmas_tensor = 1.0 - sigmas_tensor
            timesteps = sigmas_tensor * float(cfg.num_train_timesteps)
            sigmas_tensor = torch.cat((sigmas_tensor, torch.ones((1,), dtype=torch.float32)))
        else:
            timesteps = sigmas_tensor * float(cfg.num_train_timesteps)
            sigmas_tensor = torch.cat((sigmas_tensor, torch.zeros((1,), dtype=torch.float32)))

        if not bool(torch.isfinite(sigmas_tensor).all().item()) or not bool(torch.isfinite(timesteps).all().item()):
            raise ValueError("Scheduler produced non-finite FP32 sigmas or timesteps")
        if not bool(torch.all((sigmas_tensor >= 0.0) & (sigmas_tensor <= 1.0)).item()):
            raise ValueError("Scheduler produced out-of-range FP32 sigmas outside [0, 1]")
        step_deltas = sigmas_tensor[1:] - sigmas_tensor[:-1]
        invalid_direction = (step_deltas <= 0.0) if cfg.invert_sigmas else (step_deltas >= 0.0)
        if bool(invalid_direction.any().item()):
            raise ValueError(
                "Scheduler FP32 sigmas collapsed or became non-monotonic; "
                "configure shift_terminal in (0, 1) or reduce resolution/num_inference_steps"
            )

        self._timesteps = timesteps.to(device=device)
        self._sigmas = sigmas_tensor.to(device=device)
        self._step_deltas = step_deltas.to(device=device).contiguous()
        self._step_index = None
        self._begin_index = None

    def _resolve_step_index(self, timestep: torch.Tensor) -> int:
        if self._step_index is not None:
            return self._step_index
        if self._begin_index is not None:
            return self._begin_index
        ts = timestep.to(self._timesteps.device)
        indices = (self._timesteps == ts).nonzero(as_tuple=False)
        if indices.numel() == 0:
            raise ValueError(f"Timestep {timestep} not found in scheduler schedule")
        pos = 1 if indices.shape[0] > 1 else 0
        return int(indices[pos, 0].item())

    def _can_use_triton_euler(self, sample: torch.Tensor, *noises: torch.Tensor) -> bool:
        return (
            _HAS_TRITON
            and sample.device.type == "musa"
            and sample.dtype == torch.bfloat16
            and sample.ndim > 0
            and sample.is_contiguous()
            and sample.numel() >= 2
            and not torch.is_grad_enabled()
            and self._step_deltas.device == sample.device
            and self._step_deltas.dtype == torch.float32
            and all(
                t.shape == sample.shape
                and t.dtype == torch.bfloat16
                and t.device == sample.device
                and t.is_contiguous()
                for t in noises
            )
        )

    def _peek_step_delta(self, timestep: torch.Tensor) -> tuple[int, torch.Tensor]:
        step_idx = self._resolve_step_index(timestep)
        if step_idx < 0 or step_idx >= self._step_deltas.shape[0]:
            raise IndexError(f"Scheduler step index {step_idx} out of range for {self._step_deltas.shape[0]} steps")
        return step_idx, self._step_deltas[step_idx]

    def step_with_delta(
        self,
        timestep: torch.Tensor,
        update_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        """Apply ``update_fn(dt)`` with the current 0-D sigma delta and advance only on success."""
        step_idx, dt = self._peek_step_delta(timestep)
        prev_sample = update_fn(dt)
        self._step_index = step_idx + 1
        return prev_sample

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        def _update(dt: torch.Tensor) -> torch.Tensor:
            if self._can_use_triton_euler(sample, model_output):
                from xllm.python_v2.platforms.musa.ops.triton.flow_match_euler import fused_euler_step

                return fused_euler_step(sample, model_output, dt)
            return (sample.to(torch.float32) + dt * model_output).to(model_output.dtype)

        return self.step_with_delta(timestep, _update)

    def step_cfg(
        self,
        positive: torch.Tensor,
        negative: torch.Tensor,
        cfg_scale: float,
        timestep: torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        if positive.shape != negative.shape or positive.dtype != negative.dtype or positive.device != negative.device:
            raise ValueError("CFG positive/negative noise tensors must have identical shape, dtype, and device")
        if sample.shape != positive.shape or sample.device != positive.device:
            raise ValueError("CFG sample tensor must match noise shape and device")
        if isinstance(cfg_scale, bool) or not math.isfinite(cfg_scale) or cfg_scale <= 1.0:
            raise ValueError(f"CFG scale must be finite and > 1.0, got {cfg_scale!r}")

        def _update(dt: torch.Tensor) -> torch.Tensor:
            if self._can_use_triton_euler(sample, positive, negative):
                from xllm.python_v2.platforms.musa.ops.triton.flow_match_euler import fused_cfg_euler_step

                return fused_cfg_euler_step(sample, positive, negative, dt, cfg_scale)
            combined = combine_cfg_noise(positive, negative, cfg_scale)
            return (sample.to(torch.float32) + dt * combined).to(combined.dtype)

        return self.step_with_delta(timestep, _update)
