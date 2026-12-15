# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/jd-opensource/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pinned host weights and reusable device slots for the JoyOV2 block stacks.

Pack already-CPU checkpoint tensors into the pinned host buffer without a
second ``.to(cpu).contiguous()`` copy, then ``MADV_DONTNEED`` only anonymous
pages. File-backed safetensors mappings stay in the page cache for the other
ranks.
"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock

import torch
from torch import nn

from scripts.logger import logger

# Linux madvise(2). Anonymous pages read back as zeros after DONTNEED.
_MADV_DONTNEED = 4
_libc: ctypes.CDLL | None = None
# File-backed VMAs at the first discard. Safetensors mmaps are already open
# by then. DONTNEED on those VMAs drops the page cache other ranks are reading.
_file_ranges: list[tuple[int, int]] | None = None


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _storage_nbytes(storage: torch.UntypedStorage) -> int:
    nbytes = getattr(storage, "nbytes", None)
    if callable(nbytes):
        return int(nbytes())
    if isinstance(nbytes, int):
        return nbytes
    return int(len(storage) * storage.element_size())


def _owns_unique_cpu_storage(tensor: torch.Tensor) -> bool:
    """True when ``tensor`` is the sole occupant of its CPU storage.

    Views share storage with another tensor that may not have been packed yet,
    so discarding their pages would zero unread weights.
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0:
        return False
    storage = tensor.untyped_storage()
    return storage.data_ptr() == tensor.data_ptr() and _storage_nbytes(storage) == _tensor_nbytes(tensor)


def cpu_source_for_pack(parameter: torch.Tensor) -> torch.Tensor:
    """CPU contiguous view of a checkpoint parameter without a second copy."""
    source = parameter.detach()
    if source.device.type != "cpu":
        source = source.cpu()
    if not source.is_contiguous():
        source = source.contiguous()
    return source


def _refresh_file_ranges() -> None:
    """Snapshot file-backed VMAs. Anonymous, heap, and stack ranges are omitted."""
    global _file_ranges
    ranges: list[tuple[int, int]] = []
    try:
        with open("/proc/self/maps", encoding="ascii", errors="replace") as lines:
            for line in lines:
                parts = line.split()
                if len(parts) < 6 or parts[-1].startswith("["):
                    continue
                start_s, end_s = parts[0].split("-", 1)
                ranges.append((int(start_s, 16), int(end_s, 16)))
    except OSError:
        _file_ranges = []
        return
    ranges.sort()
    _file_ranges = ranges


def _file_backed(ptr: int) -> bool:
    if _file_ranges is None:
        _refresh_file_ranges()
    ranges = _file_ranges or []
    lo, hi = 0, len(ranges)
    while lo < hi:
        mid = (lo + hi) // 2
        start, end = ranges[mid]
        if ptr < start:
            hi = mid
        elif ptr >= end:
            lo = mid + 1
        else:
            return True
    return False


def discard_glibc_pages(tensor: torch.Tensor) -> None:
    """Return physical pages of a private CPU tensor; keep TensorImpl metadata.

    File mappings are the safetensors checkpoint shared by every rank.
    Discarding them evicts the page cache and the rest of the load faults
    the file again.
    """
    if tensor.device.type != "cpu" or tensor.numel() == 0:
        return
    ptr = tensor.data_ptr()
    nbytes = _tensor_nbytes(tensor)
    if ptr == 0 or nbytes == 0 or _file_backed(ptr):
        return
    try:
        page = os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return
    if page <= 0:
        return
    start = (ptr + page - 1) & ~(page - 1)
    end = (ptr + nbytes) & ~(page - 1)
    if start >= end:
        return
    global _libc
    if _libc is None:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        _libc = libc
    if _libc.madvise(start, end - start, _MADV_DONTNEED) != 0:
        errno = ctypes.get_errno()
        logger.warning("MADV_DONTNEED failed for glibc weight bytes=%s errno=%s", nbytes, errno)


def release_packed_source(source: torch.Tensor, parameter: torch.Tensor) -> None:
    """Drop private glibc pages after they live in the pinned rolling buffer."""
    if _owns_unique_cpu_storage(source):
        discard_glibc_pages(source)
    if source.data_ptr() != parameter.data_ptr() and _owns_unique_cpu_storage(parameter):
        discard_glibc_pages(parameter)


@dataclass
class _Slot:
    buffers: dict[torch.dtype, torch.Tensor]
    block: nn.Module | None = None
    ready: torch.npu.Event | None = None
    consumed: torch.npu.Event | None = None


class JoyORollingWeights:
    """Prefetch the next block for a slot after its current readers finish."""

    @torch.no_grad()
    def __init__(
        self,
        blocks: tuple[nn.Module, ...],
        device: torch.device,
        num_slots: int,
        after_bind: Callable[[nn.Module], None],
    ) -> None:
        if num_slots < 2 or not blocks:
            raise ValueError("JoyOV2 rolling load requires at least two slots and one block")
        self.device = device
        self.num_slots = num_slots
        self.lock = Lock()
        self._load_stream = torch.npu.Stream(device=device)
        slot_count = min(num_slots, len(blocks))
        self._slot_by_block = {block: i % slot_count for i, block in enumerate(blocks)}
        self._host_weights: dict[nn.Module, dict[torch.dtype, torch.Tensor]] = {}
        self._next_block: dict[nn.Module, nn.Module] = {}
        layouts = {}
        slot_sizes: list[dict[torch.dtype, int]] = [{} for _ in range(slot_count)]
        for block in blocks:
            layout, sizes = self._layout(block)
            layouts[block] = (layout, sizes)
            capacity = slot_sizes[self._slot_by_block[block]]
            for dtype, count in sizes.items():
                capacity[dtype] = max(capacity.get(dtype, 0), count)
        self._slots = [
            _Slot({dtype: torch.empty(count, dtype=dtype, device=device) for dtype, count in capacity.items()})
            for capacity in slot_sizes
        ]
        self._load_stream.wait_stream(torch.npu.current_stream(device))
        # Weights are mapped by now. Snapshot file VMAs before any DONTNEED so
        # the safetensors pages stay in the cache for the other ranks.
        _refresh_file_ranges()
        for slot in self._slots:
            for buffer in slot.buffers.values():
                buffer.record_stream(self._load_stream)
        pin_weights = True
        for block in blocks:
            layout, sizes = layouts.pop(block)
            host = {}
            for dtype, count in sizes.items():
                try:
                    host[dtype] = torch.empty(count, dtype=dtype, device="cpu", pin_memory=pin_weights)
                except torch.OutOfMemoryError:
                    if not pin_weights:
                        raise
                    # Keep earlier pinned blocks asynchronous when the NPU runtime
                    # exhausts its host allocation budget partway through loading.
                    logger.warning("JoyOV2 rolling weights exhausted pinned host memory; using pageable CPU weights")
                    pin_weights = False
                    host[dtype] = torch.empty(count, dtype=dtype, device="cpu")
            slot = self._slots[self._slot_by_block[block]]
            for name, offset in layout:
                owner_name, _, param_name = name.rpartition(".")
                owner = block.get_submodule(owner_name)
                parameter = owner.get_parameter(param_name)
                count = parameter.numel()
                # Checkpoint transforms (including expert NZ packing) already
                # ran on the host. Pack that physical layout into pinned
                # storage; do not clone via to(cpu).contiguous().
                source = cpu_source_for_pack(parameter)
                host[parameter.dtype].narrow(0, offset, count).view(parameter.shape).copy_(source)
                release_packed_source(source, parameter)
                view = slot.buffers[parameter.dtype].narrow(0, offset, count).view(parameter.shape)
                owner.register_parameter(param_name, nn.Parameter(view, requires_grad=False))
            self._host_weights[block] = host
            after_bind(block)

    @staticmethod
    def _layout(block: nn.Module) -> tuple[list[tuple[str, int]], dict[torch.dtype, int]]:
        layout: list[tuple[str, int]] = []
        sizes: dict[torch.dtype, int] = {}
        for name, parameter in block.named_parameters():
            if parameter.device.type != "cpu":
                raise ValueError("JoyOV2 rolling load expects checkpoint weights on CPU")
            alignment = 64 // parameter.element_size()
            used = sizes.get(parameter.dtype, 0)
            offset = (used + alignment - 1) // alignment * alignment
            layout.append((name, offset))
            sizes[parameter.dtype] = offset + parameter.numel()
        return layout, sizes

    def begin_step(self, blocks: tuple[nn.Module, ...], *, next_blocks: tuple[nn.Module, ...] = ()) -> None:
        """Schedule each slot in execution order across the step boundary."""
        first: dict[int, nn.Module] = {}
        last: dict[int, nn.Module] = {}
        self._next_block.clear()
        for block in blocks:
            slot_id = self._slot_by_block[block]
            first.setdefault(slot_id, block)
            previous = last.get(slot_id)
            if previous is not None:
                self._next_block[previous] = block
            last[slot_id] = block
        # Link each slot once, to its first user in the next step. Skipping
        # cached blocks can change which block uses a slot first.
        for block in next_blocks:
            previous = last.pop(self._slot_by_block[block], None)
            if previous is not None and previous is not block:
                self._next_block[previous] = block
            if not last:
                break
        for block in first.values():
            self._prefetch(block)

    def wait_for(self, block: nn.Module) -> None:
        slot = self._slots[self._slot_by_block[block]]
        if slot.block is not block or slot.ready is None:
            raise RuntimeError("JoyOV2 rolling schedule does not match the active block order")
        compute = torch.npu.current_stream(self.device)
        compute.wait_event(slot.ready)
        for buffer in slot.buffers.values():
            buffer.record_stream(compute)

    def record_consumed(self, block: nn.Module) -> None:
        slot = self._slots[self._slot_by_block[block]]
        slot.consumed = torch.npu.current_stream(self.device).record_event()

    def prefetch_next(self, block: nn.Module) -> None:
        next_block = self._next_block.get(block)
        if next_block is not None:
            self._prefetch(next_block)

    def _prefetch(self, block: nn.Module) -> None:
        slot = self._slots[self._slot_by_block[block]]
        if slot.block is block:
            return
        with torch.npu.stream(self._load_stream):
            if slot.consumed is not None:
                self._load_stream.wait_event(slot.consumed)
            for dtype, host in self._host_weights[block].items():
                slot.buffers[dtype][: host.numel()].copy_(host, non_blocking=host.is_pinned())
            slot.ready = self._load_stream.record_event()
        slot.block = block
