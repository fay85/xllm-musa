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

"""Platform-neutral factory registry for python_v2 DiT pipelines."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import torch

DiTPipelineFactory = Callable[[Mapping[str, object], torch.device], Callable[[object], object]]


@dataclass(frozen=True)
class DiTPipelineRegistration:
    """Factory registration for one or more DiT pipeline class names."""

    pipeline_names: tuple[str, ...]
    pipeline_factory: DiTPipelineFactory


_DIT_PIPELINES: dict[tuple[str, str], DiTPipelineFactory] = {}


def register_dit_pipeline(
    platform: str,
    registration_or_names: DiTPipelineRegistration | Sequence[str],
    factory: DiTPipelineFactory | None = None,
) -> None:
    if isinstance(registration_or_names, DiTPipelineRegistration):
        if factory is not None:
            raise ValueError("Pass either DiTPipelineRegistration or (pipeline_names, factory), not both")
        pipeline_names: Sequence[str] = registration_or_names.pipeline_names
        resolved_factory = registration_or_names.pipeline_factory
    else:
        if factory is None:
            raise ValueError("DiT pipeline registration requires a factory callable")
        pipeline_names = registration_or_names
        resolved_factory = factory

    if not pipeline_names or len(set(pipeline_names)) != len(pipeline_names):
        raise ValueError("DiT pipeline registration requires non-empty, unique pipeline names")
    for pipeline_name in pipeline_names:
        if not pipeline_name:
            raise ValueError("DiT pipeline registration contains an empty pipeline name")
        key = (platform, pipeline_name)
        if key in _DIT_PIPELINES:
            raise ValueError(f"DiT pipeline already registered: {platform}/{pipeline_name}")
        _DIT_PIPELINES[key] = resolved_factory


def get_dit_pipeline_factory(platform: str, pipeline_name: str) -> DiTPipelineFactory:
    try:
        return _DIT_PIPELINES[(platform, pipeline_name)]
    except KeyError:
        raise ValueError(f"Unsupported python_v2 DiT pipeline: {platform}/{pipeline_name}") from None


__all__ = [
    "DiTPipelineFactory",
    "DiTPipelineRegistration",
    "get_dit_pipeline_factory",
    "register_dit_pipeline",
]
