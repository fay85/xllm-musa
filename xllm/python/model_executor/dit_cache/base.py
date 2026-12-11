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

"""Python DiT cache policy registry.

The Python backend currently implements RACE. FBCache, TaylorSeer, and
ResidualCache stay on the C++ path.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_POLICIES: dict[str, tuple[str, str]] = {}


def register_cache_policy(name: str, module_name: str, class_name: str) -> None:
    _POLICIES[name] = (module_name, class_name)


def create_cache_hooks(policy: str | None, sp_group: str | None = None, options: dict[str, Any] | None = None) -> Any:
    """Build the hooks object for ``policy``."""
    if not policy or policy == "None":
        raise KeyError("create_cache_hooks requires a registered policy")
    if policy not in _POLICIES:
        raise KeyError(f"DiT cache policy '{policy}' not registered; available: {sorted(_POLICIES)}")
    module_name, class_name = _POLICIES[policy]
    policy_cls = getattr(import_module(module_name), class_name)
    return policy_cls(sp_group, options)
