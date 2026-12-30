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

import json
import os
import sys
from collections.abc import Mapping
from typing import TYPE_CHECKING

from scripts.logger import logger
from xllm.python_v2.registry import register_pipeline

from .registrations import MUSA_REGISTRATIONS, register_musa_dit_pipelines

if TYPE_CHECKING:
    from xllm.python_v2.model_executor.runtime_input import PlatformExecutor

_INITIALIZED = False
_TILELANG_LIST_OPTIONS = frozenset({"keys", "libs"})
_TILELANG_STRING_OPTIONS = frozenset({"tag", "device", "model", "mcpu", "arch"})


def _parse_tilelang_option_value(key: str, value: str) -> tuple[bool, object]:
    if key in ("kind", "host"):
        return False, None
    if key in _TILELANG_LIST_OPTIONS:
        items = [part.strip() for part in value.split(",")]
        if not items or any(not item for item in items):
            return False, None
        return True, items
    if key in _TILELANG_STRING_OPTIONS:
        return True, value
    lowered = value.lower()
    if lowered == "true":
        return True, True
    if lowered == "false":
        return True, False
    digits = value.removeprefix("-")
    if digits.isascii() and digits.isdigit():
        return True, int(value)
    return True, value


def _normalize_tilelang_default_target() -> None:
    """Convert legacy `musa -key=value ...` env strings to TileLang compact JSON dict syntax."""
    raw = os.environ.get("TILELANG_DEFAULT_TARGET", "").strip()
    if not raw.startswith("musa "):
        return
    if '"' in raw or "'" in raw:
        logger.warning("Skipping TILELANG_DEFAULT_TARGET rewrite for quoted option string %r", raw)
        return
    tokens = raw.split()
    target_config: dict[str, object] = {"kind": "musa"}
    idx = 1
    while idx < len(tokens):
        token = tokens[idx]
        if token.startswith("-") and "=" in token:
            key, value = token.lstrip("-").split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key or not value:
                logger.warning("Skipping TILELANG_DEFAULT_TARGET rewrite for malformed option %r", token)
                return
            ok, parsed = _parse_tilelang_option_value(key, value)
            if not ok:
                logger.warning("Skipping TILELANG_DEFAULT_TARGET rewrite for malformed option %r", token)
                return
            target_config[key] = parsed
            idx += 1
        elif token.startswith("-") and idx + 1 < len(tokens) and not tokens[idx + 1].startswith("-"):
            key = token.lstrip("-").strip()
            value = tokens[idx + 1].strip()
            if not key or not value:
                logger.warning("Skipping TILELANG_DEFAULT_TARGET rewrite for malformed option %r", token)
                return
            ok, parsed = _parse_tilelang_option_value(key, value)
            if not ok:
                logger.warning("Skipping TILELANG_DEFAULT_TARGET rewrite for malformed option %r", token)
                return
            target_config[key] = parsed
            idx += 2
        else:
            logger.warning(
                "Skipping TILELANG_DEFAULT_TARGET rewrite for unrecognized token %r in %r",
                token,
                raw,
            )
            return
    normalized = json.dumps(target_config, separators=(",", ":"))
    os.environ["TILELANG_DEFAULT_TARGET"] = normalized
    tilelang_env = sys.modules.get("tilelang.env")
    if tilelang_env is not None and hasattr(tilelang_env, "TILELANG_DEFAULT_TARGET"):
        tilelang_env.TILELANG_DEFAULT_TARGET = normalized


def initialize_runtime() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    _normalize_tilelang_default_target()
    from .ops.attention.fa3_kernels import initialize_attention_cache

    initialize_attention_cache()
    for registration in MUSA_REGISTRATIONS:
        register_pipeline("musa", registration)
    register_musa_dit_pipelines()
    _INITIALIZED = True


def extra_distributed_groups(_config: Mapping[str, object]) -> tuple[str, ...]:
    return ("moe_ep", "moe_tp", "pp", "dcp")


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


def create_dit_executor(
    config: Mapping[str, object],
    *,
    distributed_groups: Mapping[str, object] | None = None,
) -> object:
    from .dit_executor import MusaDiTExecutor

    return MusaDiTExecutor(config, distributed_groups=distributed_groups)
