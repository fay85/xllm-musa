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

from collections.abc import Mapping
from typing import TYPE_CHECKING

from xllm.python_v2.registry import register_pipeline

from .registrations import MUSA_REGISTRATIONS

if TYPE_CHECKING:
    from xllm.python_v2.model_executor.runtime_input import PlatformExecutor

_INITIALIZED = False



def _prefer_musa_tilelang_target() -> None:
    try:
        from tilelang.backend import target as tl_target
    except Exception:
        return
    detectors = getattr(tl_target, "_TARGET_DETECTORS", None)
    if isinstance(detectors, dict) and "musa" in detectors:
        musa_spec = detectors.pop("musa")
        reordered = {"musa": musa_spec}
        reordered.update(detectors)
        detectors.clear()
        detectors.update(reordered)


def initialize_runtime() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    _prefer_musa_tilelang_target()
    for registration in MUSA_REGISTRATIONS:
        register_pipeline("musa", registration)
    _INITIALIZED = True


def create_executor(
    model: object,
    config: dict[str, object],
    max_seqs_per_batch: int,
    acl_graph_decode_batch_size_limit: int | None = None,
    *,
    distributed_groups: Mapping[str, object] | None = None,
) -> PlatformExecutor:
    from .executor import MusaExecutor

    return MusaExecutor(
        model,  # type: ignore[arg-type]
        config,
        max_seqs_per_batch,
        acl_graph_decode_batch_size_limit,
        distributed_groups=distributed_groups,
    )
