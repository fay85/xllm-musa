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

"""Model-agnostic MUSA python_v2 DiT pipeline executor."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.distributed as dist
import torch.nn as nn

from xllm.python_v2.model_executor.dit.registry import get_dit_pipeline_factory
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.registrations import register_musa_dit_pipelines


class MusaDiTExecutor:
    """Initialize MUSA device/process groups and dispatch execution to a registered DiT pipeline."""

    def __init__(
        self,
        config: Mapping[str, object],
        *,
        distributed_groups: Mapping[str, object] | None = None,
    ) -> None:
        register_musa_dit_pipelines()
        pipeline_name = str(config.get("pipeline", "")).strip()
        if not pipeline_name:
            raise ValueError("DiT executor config must provide a non-empty pipeline name")

        policy = str(config.get("dit_cache_policy", "None") or "None").strip()
        if policy.upper() not in ("", "NONE"):
            raise ValueError(f"MUSA python_v2 DiT does not support dit_cache_policy={policy!r}; use None")

        self.device = torch.device(str(config.get("device", "musa")))
        if self.device.type == "musa" and self.device.index is not None:
            torch.musa.set_device(self.device.index)

        if distributed_groups:
            for group_name, group in distributed_groups.items():
                if isinstance(group, dist.ProcessGroup):
                    distributed.register_group(group_name, group, device=self.device)

        factory = get_dit_pipeline_factory("musa", pipeline_name)
        self.pipeline = factory(config, self.device)
        if isinstance(self.pipeline, nn.Module):
            self.pipeline.eval()

    @torch.inference_mode()
    def execute(self, request: object) -> object:
        return self.pipeline(request)
