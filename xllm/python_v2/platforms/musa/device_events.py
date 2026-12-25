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

"""Cached device event and stream compatibility helpers for MUSA python_v2."""

from __future__ import annotations

import functools
import inspect

import torch


@functools.cache
def _event_supports_device(event_cls: object) -> bool:
    return "device" in inspect.signature(event_cls).parameters


def create_device_event(device: torch.device, *, backend: object | None = None) -> object | None:
    """Create a device event, passing ``device=`` only when supported by the class."""
    resolved = backend if backend is not None else getattr(torch, device.type, None)
    if resolved is None:
        return None
    event_cls = getattr(resolved, "Event", None)
    if event_cls is None:
        return None
    has_device_arg = _event_supports_device(event_cls)
    dev_ctx = getattr(resolved, "device", None)
    if callable(dev_ctx):
        with dev_ctx(device):
            return event_cls(device=device) if has_device_arg else event_cls()
    return event_cls(device=device) if has_device_arg else event_cls()


def create_musa_event(device: torch.device) -> object:
    """Create a MUSA event on ``device``, raising if ``torch.musa.Event`` is unavailable."""
    event = create_device_event(device, backend=torch.musa)
    if event is None:
        raise RuntimeError("torch.musa.Event is unavailable")
    return event


def record_device_event(event: object, device: torch.device, *, backend: object | None = None) -> None:
    """Record ``event`` on the current stream of ``device`` when exposed by the backend."""
    resolved = backend if backend is not None else getattr(torch, device.type, None)
    current_stream = getattr(resolved, "current_stream", None) if resolved is not None else None
    if callable(current_stream):
        event.record(current_stream(device))
    else:
        event.record()


def sync_device_event(event: object | None) -> None:
    """Synchronize ``event`` if it exposes a callable ``synchronize`` method."""
    if event is None:
        return
    sync = getattr(event, "synchronize", None)
    if callable(sync):
        sync()
