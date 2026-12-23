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
#
# SPDX-License-Identifier: Apache-2.0

"""Read a tensor-parallel BF16 embedding shard directly from mapped host memory."""

from __future__ import annotations

import ctypes
import weakref

import torch
import triton
import triton.language as tl

_MAX_CHUNK_BYTES = 256 << 20


@triton.jit
def _ple_host_lookup_kernel(
    addresses, ids, output, rows, WIDTH: tl.constexpr, CHUNK_ROWS: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.load(ids + row).to(tl.int64)
    owned = (index >= 0) & (index < rows)
    local = tl.where(owned, index, 0)
    base = tl.load(addresses + local // CHUNK_ROWS).to(tl.pointer_type(tl.bfloat16))
    col = tl.arange(0, BLOCK)
    value = tl.load(base + (local % CHUNK_ROWS) * WIDTH + col, mask=owned & (col < WIDTH), other=0)
    tl.store(output + row * WIDTH + col, value, mask=col < WIDTH)


def _check(status: int, operation: str) -> None:
    if status:
        raise RuntimeError(f"PLE host table: {operation} returned ACL error {status}")


def _release(lib: ctypes.CDLL, device: torch.device, aligned: ctypes.c_void_p, base: ctypes.c_void_p) -> None:
    with torch.npu.device(device):
        torch.npu.synchronize(device)
        _check(lib.aclrtHostUnregister(aligned), "aclrtHostUnregister")
        _check(lib.aclrtFreeHost(base), "aclrtFreeHost")


def _allocate_chunk(lib: ctypes.CDLL, rows: int, width: int, device: torch.device) -> tuple[torch.Tensor, int]:
    alignment = 65536
    length = rows * width * 2
    mapped_size = triton.cdiv(length, alignment) * alignment
    base = ctypes.c_void_p()
    _check(lib.aclrtMallocHost(ctypes.byref(base), ctypes.c_size_t(mapped_size + alignment - 1)), "aclrtMallocHost")
    aligned = ctypes.c_void_p(triton.cdiv(base.value, alignment) * alignment)
    registered = False
    try:
        # ACL_HOST_REG_MAPPED makes the pinned pages addressable by this NPU.
        _check(
            lib.aclrtHostRegisterV2(aligned, ctypes.c_uint64(mapped_size), ctypes.c_uint32(2)), "aclrtHostRegisterV2"
        )
        registered = True
        alias = ctypes.c_void_p()
        _check(lib.aclrtHostGetDevicePointer(aligned, ctypes.byref(alias), 0), "aclrtHostGetDevicePointer")
        buffer = (ctypes.c_ubyte * length).from_address(aligned.value)
        tensor = torch.frombuffer(buffer, dtype=torch.bfloat16).view(rows, width)
    except BaseException:
        if registered:
            _check(lib.aclrtHostUnregister(aligned), "aclrtHostUnregister")
        _check(lib.aclrtFreeHost(base), "aclrtFreeHost")
        raise
    # Tensor storage owns the buffer, including when a loader retains a view.
    weakref.finalize(buffer, _release, lib, device, aligned, base).atexit = False
    return tensor, alias.value


class HostEmbeddingTable:
    def __init__(self, rows: int, width: int, device: torch.device) -> None:
        self.rows = rows
        self.width = width
        self.chunk_rows = max(1, _MAX_CHUNK_BYTES // (width * 2))
        self.chunks: list[torch.Tensor] = []
        addresses = []
        lib = ctypes.CDLL("libascendcl.so")
        with torch.npu.device(device):
            for start in range(0, rows, self.chunk_rows):
                chunk, address = _allocate_chunk(lib, min(self.chunk_rows, rows - start), width, device)
                self.chunks.append(chunk)
                addresses.append(address)
            self.addresses = torch.tensor(addresses, device=device, dtype=torch.int64)

    def copy_rows(self, start: int, source: torch.Tensor) -> None:
        while source.size(0):
            chunk, offset = divmod(start, self.chunk_rows)
            n = min(self.chunks[chunk].size(0) - offset, source.size(0))
            self.chunks[chunk][offset : offset + n].copy_(source[:n])
            start += n
            source = source[n:]

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        output = torch.empty((*ids.shape, self.width), dtype=torch.bfloat16, device=ids.device)
        if ids.numel():
            _ple_host_lookup_kernel[(ids.numel(),)](
                self.addresses,
                ids.contiguous(),
                output,
                self.rows,
                self.width,
                self.chunk_rows,
                triton.next_power_of_2(self.width),
            )
        return output
