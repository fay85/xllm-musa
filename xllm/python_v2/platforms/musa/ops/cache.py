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

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import torch

from xllm.python_v2.model_executor.runtime_input import RequestStates


def reshape_paged_cache(
    slot_mapping: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
) -> None:
    if keys.device.type == "musa":
        from xllm.python_v2.platforms.musa.ops.attention.fa3_kernels import reshape_paged_cache as store

        store(slot_mapping, keys, values, key_cache, value_cache)
        return
    if key_cache.dtype != value_cache.dtype:
        raise ValueError("key_cache and value_cache dtypes must match")
    if key_cache.dtype == torch.float8_e4m3fn:
        if keys.dtype != torch.float8_e4m3fn:
            keys = torch.where(
                torch.isnan(keys),
                keys.to(torch.float8_e4m3fn),
                keys.clamp(-448.0, 448.0).to(torch.float8_e4m3fn),
            )
        if values.dtype != torch.float8_e4m3fn:
            values = torch.where(
                torch.isnan(values),
                values.to(torch.float8_e4m3fn),
                values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn),
            )
    elif keys.dtype != key_cache.dtype or values.dtype != value_cache.dtype:
        raise ValueError("KV tensors and cache dtypes must match outside FP8 conversion")
    valid = slot_mapping >= 0
    slots = slot_mapping[valid].to(torch.long)
    if key_cache.dtype == torch.float8_e4m3fn:
        key_cache.view(torch.uint8).view(-1, *key_cache.shape[2:]).index_copy_(0, slots, keys.view(torch.uint8)[valid])
        value_cache.view(torch.uint8).view(-1, *value_cache.shape[2:]).index_copy_(
            0, slots, values.view(torch.uint8)[valid]
        )
    else:
        key_cache.view(-1, *key_cache.shape[2:]).index_copy_(0, slots, keys[valid])
        value_cache.view(-1, *value_cache.shape[2:]).index_copy_(0, slots, values[valid])


@dataclass(frozen=True, slots=True)
class LayerCache:
    """Named cache slots for one hybrid-attention decoder layer."""

    key: torch.Tensor | None = None
    value: torch.Tensor | None = None
    conv: torch.Tensor | None = None
    ssm: torch.Tensor | None = None

    @classmethod
    def supports_request_state_binding(cls) -> bool:
        return any(slot.name not in _NATIVE_CACHE_SLOTS for slot in fields(cls))


@dataclass(frozen=True, slots=True)
class Qwen4LayerCache(LayerCache):
    index: torch.Tensor | None = None
    ple_tokens: torch.Tensor | None = None
    ple_conv: torch.Tensor | None = None


# PyExecutorImpl::bind_kv_caches in core/runtime/py_executor_impl.cpp builds this tuple.
_NATIVE_CACHE_SLOTS = (
    "key",
    "value",
    "index",
    "conv",
    "ssm",
    "swa",
    "compress_kv_state",
    "compress_score_state",
    "compress_index_kv_state",
    "compress_index_score_state",
    "indexer_cache_scale",
    "kpool_tail",
)


def _optional_tensor(value: object) -> torch.Tensor | None:
    if value is None:
        return None
    if not isinstance(value, torch.Tensor):
        raise TypeError("MUSA cache slots must be tensors or None")
    return value if value.numel() else None


def _normalize_layer_cache(
    cache: object, cache_type: type[LayerCache], states: Mapping[str, torch.Tensor]
) -> LayerCache:
    if isinstance(cache, LayerCache):
        if states:
            raise ValueError("Named request states require native cache tensors")
        return cache
    if not isinstance(cache, tuple) or len(cache) not in (4, 5, len(_NATIVE_CACHE_SLOTS)):
        raise TypeError("MUSA layer caches require four named slots or the native C++ cache tuple")
    names = ("key", "value", "conv", "ssm") if len(cache) == 4 else _NATIVE_CACHE_SLOTS[: len(cache)]
    slots = {name: _optional_tensor(value) for name, value in zip(names, cache, strict=True)}
    supported = {slot.name for slot in fields(cache_type)}
    unsupported = [name for name, value in slots.items() if value is not None and name not in supported]
    if unsupported:
        raise NotImplementedError(
            "python_v2 MUSA base does not support MLA or compressed cache slots: " + ", ".join(unsupported)
        )
    return cache_type(**{name: slots[name] if name in slots else states.get(name) for name in supported})


def normalize_layer_caches(
    caches: Sequence[object],
    *,
    cache_type: type[LayerCache] = LayerCache,
    request_states: RequestStates | None = None,
) -> tuple[LayerCache, ...]:
    """Normalize named and 4/5/12-slot caches before binding any builder."""
    states = request_states or {}
    return tuple(_normalize_layer_cache(cache, cache_type, states.get(layer, {})) for layer, cache in enumerate(caches))
