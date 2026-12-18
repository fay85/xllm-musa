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

"""Transparent linear wrapper: fp or W8A8, resolved at load time.

Mirrors libtorch #1426's resolved_weight_quant_method_ pattern in pure Python.
The model graph constructs ``QLinear`` everywhere; whether it actually quantizes
is decided at ``load_weights`` by probing the checkpoint for quant tensors
(``deq_scale`` / ``weight_scale``). Forward is identical either way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from xllm.python.models.glm5_next_weight import W8A8WeightLoader

if TYPE_CHECKING:
    from xllm.python.models.weight_utils import WeightLoader


class QLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        kind: str = "static",
        row_parallel: bool = False,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.kind = kind
        self.row_parallel = row_parallel
        self.use_w8a8: bool | None = None
        # fp weight (used iff use_w8a8 is False)
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype, device=device))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=dtype, device=device))
        else:
            self.register_parameter("bias", None)
        self._w8a8: nn.Module | None = None

    def resolve_quant(self, has_quant_tensors: bool, *, quant_format: str | None = None) -> None:
        if quant_format is not None and not has_quant_tensors:
            raise ValueError(
                f"resolve_quant(quant_format={quant_format!r}) requires "
                "has_quant_tensors=True: pinning a quant format on an fp "
                "projection is a caller bug"
            )
        self.use_w8a8 = bool(has_quant_tensors)
        if self.use_w8a8:
            if quant_format is not None:
                self.kind = quant_format
            # The fp weight is dead in W8A8 mode (forward reads only the
            # _w8a8 submodule); release its storage so quantized deployments
            # do not pay for both layouts.
            self.weight.data = torch.empty(0, dtype=self.weight.dtype, device=self.weight.device)
            self._build_w8a8()

    def _build_w8a8(self) -> None:
        from xllm.python.models.deepseek_v32 import (
            W8A8DynamicLinear,
            W8A8StaticLinear,
        )

        device = self.weight.device
        cls = W8A8DynamicLinear if self.kind == "dynamic" else W8A8StaticLinear
        if cls is W8A8StaticLinear:
            self._w8a8 = cls(self.in_features, self.out_features, device, row_parallel=self.row_parallel)
        else:
            self._w8a8 = cls(self.in_features, self.out_features, device)

    def load_w8a8(
        self, loader: WeightLoader | QLinearWeightLoader, name: str, shard_dim: int | None, quant_format: str
    ) -> None:
        suffixes: tuple[str, ...] = (
            ("weight", "weight_scale")
            if quant_format == "dynamic"
            else ("weight", "deq_scale", "quant_bias", "input_scale", "input_offset")
        )
        for suffix in suffixes:
            if not loader.has(f"{name}.{suffix}"):
                raise KeyError(f"checkpoint tensor not found: {name}.{suffix}")
        if quant_format == "dynamic" and loader.has(name + ".weight_offset"):
            suffixes += ("weight_offset",)
        self.resolve_quant(True, quant_format=quant_format)
        for suffix in suffixes:
            key = f"{name}.{suffix}"
            tensor = loader.load_tensor(key)
            if shard_dim is not None and (suffix == "weight" or (shard_dim == 0 and not suffix.startswith("input_"))):
                tensor = loader.shard(tensor, dim=shard_dim)
            getattr(self._w8a8, suffix).data.copy_(tensor)

    def process_weights_after_loading(self) -> None:
        if self.use_w8a8:
            self._w8a8.process_weights_after_loading()

    @property
    def weight_scale(self) -> torch.Tensor:
        """Expose per-output scales for dynamic W8A8 fused operations."""
        assert self.use_w8a8 and self.kind == "dynamic", "requires dynamic W8A8"
        return self._w8a8.weight_scale

    def forward_accumulated(self, x_int8: torch.Tensor) -> torch.Tensor:
        """Return INT32 accumulators for prequantized dynamic W8A8 input."""
        assert self.use_w8a8 and self.kind == "dynamic", "requires dynamic W8A8"
        return self._w8a8.forward_accumulated(x_int8)

    def forward_quantized(self, x_int8: torch.Tensor, pertoken: torch.Tensor) -> torch.Tensor:
        """Apply dynamic W8A8 to input carrying per-token quantization scales."""
        assert self.use_w8a8 and self.kind == "dynamic", "requires dynamic W8A8"
        return self._w8a8.forward_quantized(x_int8, pertoken)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_w8a8 is None:
            raise RuntimeError("QLinear.forward before resolve_quant")
        if self.use_w8a8:
            return self._w8a8(x)
        return torch.nn.functional.linear(x, self.weight, self.bias)


class QLinearWeightLoader(W8A8WeightLoader):
    def has(self, name: str) -> bool:
        return self.find(name) is not None

    def probe_quant(self, prefix: str, proj: str) -> bool:
        """True iff the checkpoint carries w8a8 tensors for ``prefix+proj``."""
        return (
            self.find(f"{prefix}{proj}.deq_scale") is not None or self.find(f"{prefix}{proj}.weight_scale") is not None
        )

    def load_fp(self, name: str, dim=None) -> None:
        t = self.load_tensor(name)
        if dim is not None:
            t = self.shard(t, dim=dim)
        self.copy_in(name, t)

    def load_w8a8_mlp_into_qlinear(self, mlp_pfx: str, *, world: int | None = None, rank: int | None = None) -> None:
        """Load dynamic W8A8 MLP tensors into the QLinear-wrapped ``_w8a8``.

        Cats gate+up on dim 0 and shards down on dim 1, but writes into
        ``gate_up_proj._w8a8`` / ``down_proj._w8a8`` instead of the QLinear fp
        slots. ``mlp_pfx`` is the dotted MLP path, e.g.
        ``model.layers.0.mlp.``.
        """
        g = mlp_pfx + "gate_proj."
        u = mlp_pfx + "up_proj."
        d = mlp_pfx + "down_proj."
        self.copy_in(
            mlp_pfx + "gate_up_proj._w8a8.weight",
            torch.cat(
                [
                    self.shard(self.load_tensor(g + "weight"), 0, world, rank),
                    self.shard(self.load_tensor(u + "weight"), 0, world, rank),
                ],
                dim=0,
            ).contiguous(),
        )
        self.copy_in(
            mlp_pfx + "gate_up_proj._w8a8.weight_scale",
            torch.cat(
                [
                    self.shard(self.load_tensor(g + "weight_scale"), 0, world, rank),
                    self.shard(self.load_tensor(u + "weight_scale"), 0, world, rank),
                ],
                dim=0,
            ).contiguous(),
        )
        self.copy_in(
            mlp_pfx + "gate_up_proj._w8a8.weight_offset",
            torch.cat(
                [
                    self.shard(self.load_tensor(g + "weight_offset"), 0, world, rank),
                    self.shard(self.load_tensor(u + "weight_offset"), 0, world, rank),
                ],
                dim=0,
            ).contiguous(),
        )
        self.copy_in(mlp_pfx + "down_proj._w8a8.weight", self.shard(self.load_tensor(d + "weight"), 1, world, rank))
        self.copy_in(mlp_pfx + "down_proj._w8a8.weight_scale", self.load_tensor(d + "weight_scale"))
        self.copy_in(mlp_pfx + "down_proj._w8a8.weight_offset", self.load_tensor(d + "weight_offset"))
