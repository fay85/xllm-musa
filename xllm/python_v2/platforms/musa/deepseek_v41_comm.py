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

"""High-throughput MP31 MTLink P2P collectives for DeepSeek-V4.1 on MUSA python_v2.

Accelerates TP8 partitioned prefill AllGather (2-slot 1-barrier Stage +
DedicatedTeams pull, up to ~198 GB/s, bitwise exact) and ReduceScatter
(2-slot 1-barrier Stage + RegBurst1 pull, <=0.5 ULP BF16 exact, zero scratch
VRAM, automatic MCCL fallback above crossover). Never alters MUSA Graph capture
or non-TP8 / VLM / W4A8 fallback contracts.
"""

from __future__ import annotations

import atexit
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist

from scripts.logger import logger
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import (
    parse_bool_env,
    parse_positive_int_env,
)
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

DEFAULT_FAST_AG_MIN_BYTES = 128 * 1024  # 128 KiB
DEFAULT_FAST_AG_MAX_BYTES = 32 * 1024 * 1024  # 32 MiB/rank
DEFAULT_FAST_RS_MIN_BYTES = 512 * 1024  # 512 KiB/rank
DEFAULT_FAST_RS_MAX_BYTES = 12 * 1024 * 1024  # 12 MiB/rank (MCCL crossover ~13 MiB)
DEFAULT_FAST_RS_BLOCKS = 56  # 8 CTAs/peer x 7 peers: fastest solo and under shared_expert overlap
DEFAULT_FAST_CCL_BUF_BYTES = 48 * 1024 * 1024  # 48 MiB = 2 x 24 MiB ping-pong slots

_COMM_CACHE: dict[tuple[int, int], Dsv41FastComm] = {}
_INIT_FAILED: set[tuple[int, int]] = set()
_LOGGED_MARKERS: set[str] = set()
_ACTIVE_PATCH_DEPTH: int = 0
_ATEXIT_REGISTERED: bool = False


def fast_ag_enabled() -> bool:
    return parse_bool_env("XLLM_DSV41_FAST_AG", True)


def fast_rs_enabled() -> bool:
    return parse_bool_env("XLLM_DSV41_FAST_RS", True)


def fast_ag_min_bytes() -> int:
    return parse_positive_int_env("XLLM_DSV41_FAST_AG_MIN_BYTES", DEFAULT_FAST_AG_MIN_BYTES)


def fast_ag_max_bytes() -> int:
    return parse_positive_int_env("XLLM_DSV41_FAST_AG_MAX_BYTES", DEFAULT_FAST_AG_MAX_BYTES)


def fast_rs_min_bytes() -> int:
    return parse_positive_int_env("XLLM_DSV41_FAST_RS_MIN_BYTES", DEFAULT_FAST_RS_MIN_BYTES)


def fast_rs_max_bytes() -> int:
    return parse_positive_int_env("XLLM_DSV41_FAST_RS_MAX_BYTES", DEFAULT_FAST_RS_MAX_BYTES)


def fast_rs_blocks() -> int:
    raw = parse_positive_int_env("XLLM_DSV41_FAST_RS_BLOCKS", DEFAULT_FAST_RS_BLOCKS)
    return max(7, min(56, (raw // 7) * 7))


def fast_ccl_buffer_bytes() -> int:
    raw = parse_positive_int_env("XLLM_DSV41_FAST_CCL_BUF_BYTES", DEFAULT_FAST_CCL_BUF_BYTES)
    # Keep minimum 16 MiB (2 x 8 MiB ping-pong) and 256B-aligned.
    return max(16 * 1024 * 1024, raw & ~255)


_SO_LOAD_ATTEMPTED: bool = False


def _fast_ccl_ops() -> Any | None:
    global _SO_LOAD_ATTEMPTED
    ops_ns = getattr(torch.ops, "_C_dsv41_fast_ccl", None)
    if ops_ns is None or not hasattr(ops_ns, "all_gather_u8"):
        if not _SO_LOAD_ATTEMPTED:
            _SO_LOAD_ATTEMPTED = True
            so_path = os.getenv("XLLM_DSV41_FAST_CCL_SO", "").strip()
            if so_path and os.path.isfile(so_path):
                try:
                    torch.ops.load_library(so_path)
                except Exception as exc:
                    logger.warning(f"Failed to load XLLM_DSV41_FAST_CCL_SO={so_path}: {exc}")
        ops_ns = getattr(torch.ops, "_C_dsv41_fast_ccl", None)
    if ops_ns is None:
        return None
    if not hasattr(ops_ns, "all_gather_u8") or not hasattr(ops_ns, "reduce_scatter_bf16"):
        return None
    return ops_ns


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    a_start = int(a.data_ptr())
    a_end = a_start + int(a.nbytes)
    b_start = int(b.data_ptr())
    b_end = b_start + int(b.nbytes)
    return a_start < b_end and b_start < a_end


def has_fast_ccl_ops() -> bool:
    return _fast_ccl_ops() is not None


def _is_stream_capturing(device: torch.device) -> bool:
    if device.type != "musa":
        return False
    musa = getattr(torch, "musa", None)
    is_cap = getattr(musa, "is_current_stream_capturing", None)
    return bool(callable(is_cap) and is_cap())


def can_use_fast_ag(
    output: torch.Tensor,
    inp: torch.Tensor,
    *,
    world_size: int,
    min_bytes: int,
    max_bytes: int,
    async_op: bool = False,
) -> bool:
    if async_op or world_size != 8:
        return False
    if inp.device.type != "musa" or output.device != inp.device:
        return False
    if not inp.is_contiguous() or not output.is_contiguous():
        return False
    if _tensors_overlap(output, inp):
        return False
    shard_bytes = int(inp.nbytes)
    if shard_bytes <= 0 or (shard_bytes % 16) != 0:
        return False
    if shard_bytes < min_bytes or shard_bytes > max_bytes:
        return False
    if int(output.nbytes) != shard_bytes * 8:
        return False
    if (int(inp.data_ptr()) % 16) != 0 or (int(output.data_ptr()) % 16) != 0:
        return False
    if _is_stream_capturing(inp.device):
        return False
    return True


def can_use_fast_rs(
    output: torch.Tensor,
    inp: torch.Tensor,
    *,
    world_size: int,
    op: object,
    min_bytes: int,
    max_bytes: int,
    async_op: bool = False,
) -> bool:
    if async_op or world_size != 8 or op != dist.ReduceOp.SUM:
        return False
    if inp.device.type != "musa" or output.device != inp.device:
        return False
    if inp.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        return False
    if not inp.is_contiguous() or not output.is_contiguous():
        return False
    if _tensors_overlap(output, inp):
        return False
    shard_numel = int(output.numel())
    if shard_numel <= 0 or (shard_numel % 8) != 0:
        return False
    if int(inp.numel()) != shard_numel * 8:
        return False
    shard_bytes = shard_numel * 2
    if shard_bytes < min_bytes or shard_bytes > max_bytes:
        return False
    if (int(inp.data_ptr()) % 16) != 0 or (int(output.data_ptr()) % 16) != 0:
        return False
    if _is_stream_capturing(inp.device):
        return False
    return True


def _device_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    musa = getattr(torch, "musa", None)
    curr = getattr(musa, "current_device", None)
    return int(curr()) if callable(curr) else 0


def _local_mp_count(device: torch.device) -> int:
    musa = getattr(torch, "musa", None)
    get_props = getattr(musa, "get_device_properties", None)
    if callable(get_props):
        props = get_props(device)
        mp_count = int(getattr(props, "multi_processor_count", 0))
        if mp_count > 0:
            return mp_count
    return 56


class Dsv41FastComm:
    """Per-TP8-group MP31 IPC collective communicator (48 MiB ping-pong + 64 KiB signal)."""

    def __init__(
        self,
        device: torch.device,
        group: dist.ProcessGroup,
        *,
        buffer_bytes: int | None = None,
    ) -> None:
        ops_ns = _fast_ccl_ops()
        if ops_ns is None:
            raise RuntimeError("_C_dsv41_fast_ccl ops are unavailable")
        self._ops = ops_ns
        self.device = device
        self.group = group
        self.rank = int(dist.get_rank(group))
        self.world_size = int(dist.get_world_size(group))
        if self.world_size != 8:
            raise ValueError(f"Dsv41FastComm requires world_size=8, got {self.world_size}")
        self.reg_bytes = fast_ccl_buffer_bytes() if buffer_bytes is None else int(buffer_bytes)
        self._buf_ptrs: list[int] = []
        self._sig_ptrs: list[int] = []
        self._closed = False

        # Agree on minimum MP count across all 8 ranks so gridDim <= mp_count everywhere.
        mp_t = torch.tensor([_local_mp_count(device)], dtype=torch.int32, device=device)
        dist.all_reduce(mp_t, op=dist.ReduceOp.MIN, group=group)
        self.mp_count = max(7, int(mp_t.item()))

        sig_bytes = max(4096, int(self._ops.signal_size()))
        try:
            self._buf_ptrs = self._alloc_ipc_ring(self.reg_bytes)
            self._sig_ptrs = self._alloc_ipc_ring(sig_bytes)
        except Exception:
            self.close()
            raise

        global _ATEXIT_REGISTERED
        if not _ATEXIT_REGISTERED:
            atexit.register(_cleanup_all_comms)
            _ATEXIT_REGISTERED = True

    def _alloc_ipc_ring(self, nbytes: int) -> list[int]:
        local_ptr, local_handle = self._ops.allocate_shared_buffer_and_handle(int(nbytes))
        handle_dev = local_handle.to(device=self.device, dtype=torch.uint8).contiguous()
        gathered = [torch.empty_like(handle_dev) for _ in range(self.world_size)]
        dist.all_gather(gathered, handle_dev, group=self.group)
        ptrs = [0] * self.world_size
        ptrs[self.rank] = int(local_ptr)
        try:
            for r in range(self.world_size):
                if r == self.rank:
                    continue
                peer_h = gathered[r].to(device="cpu", dtype=torch.uint8).contiguous()
                ptrs[r] = int(self._ops.open_mem_handle(peer_h))
        except Exception:
            self._release_ipc_ring(ptrs)
            raise
        dist.barrier(group=self.group)
        return ptrs

    def _release_ipc_ring(self, ptrs: list[int]) -> None:
        for idx, ptr in enumerate(ptrs):
            if not ptr:
                continue
            try:
                if idx == self.rank:
                    self._ops.free_shared_buffer(int(ptr))
                else:
                    self._ops.close_mem_handle(int(ptr))
            except Exception:
                pass
        ptrs.clear()

    def all_gather(self, output: torch.Tensor, inp: torch.Tensor) -> None:
        self._ops.all_gather_u8(
            self._buf_ptrs,
            self._sig_ptrs,
            inp,
            output,
            self.rank,
            self.reg_bytes,
            self.mp_count,
        )

    def reduce_scatter(self, output: torch.Tensor, inp: torch.Tensor, *, max_blocks: int | None = None) -> None:
        rs_mp = self.mp_count if max_blocks is None else min(self.mp_count, max_blocks)
        self._ops.reduce_scatter_bf16(
            self._buf_ptrs,
            self._sig_ptrs,
            inp,
            output,
            self.rank,
            self.reg_bytes,
            rs_mp,
        )

    def all_reduce_bf16(self, output: torch.Tensor, inp: torch.Tensor) -> None:
        self._ops.all_reduce_push_bf16(
            self._buf_ptrs,
            self._sig_ptrs,
            inp,
            output,
            self.rank,
            self.reg_bytes,
            self.mp_count,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._release_ipc_ring(self._sig_ptrs)
        self._release_ipc_ring(self._buf_ptrs)


def _cleanup_all_comms() -> None:
    for comm in list(_COMM_CACHE.values()):
        comm.close()
    _COMM_CACHE.clear()


def _get_or_init_comm(device: torch.device, group: dist.ProcessGroup) -> Dsv41FastComm | None:
    key = (_device_index(device), id(group))
    comm = _COMM_CACHE.get(key)
    if comm is not None:
        return comm
    if key in _INIT_FAILED:
        return None
    try:
        comm = Dsv41FastComm(device, group)
    except Exception as exc:
        _INIT_FAILED.add(key)
        logger.warning(f"DSV4.1 Fast-CCL init failed on {device}; falling back to MCCL: {exc}")
        return None
    _COMM_CACHE[key] = comm
    if comm.rank == 0 and "FAST_CCL_INIT" not in _LOGGED_MARKERS:
        _LOGGED_MARKERS.add("FAST_CCL_INIT")
        logger.info(
            f"V41_PY_FAST_CCL_INIT_READY buf_mb={comm.reg_bytes // (1024 * 1024)} "
            f"mp_count={comm.mp_count} fast_ag={int(fast_ag_enabled())} fast_rs={int(fast_rs_enabled())}"
        )
    return comm


@contextmanager
def prefill_fast_collectives_context(
    device: torch.device,
    tp_size: int,
    *,
    enabled: bool = True,
) -> Iterator[None]:
    """Temporarily dispatch TP8 prefill AllGather and ReduceScatter to MP31 Fast-CCL.

    Any shape, dtype, alignment, stream-capture, or async_op that does not pass
    strict safety guards automatically delegates to the original MCCL / IPC path.
    Always restores original collective entry points on exit.
    """
    global _ACTIVE_PATCH_DEPTH
    if (
        not enabled
        or tp_size != 8
        or device.type != "musa"
        or _ACTIVE_PATCH_DEPTH > 0
        or _is_stream_capturing(device)
        or not has_fast_ccl_ops()
    ):
        yield
        return

    use_ag = fast_ag_enabled()
    use_rs = fast_rs_enabled()
    if not (use_ag or use_rs):
        yield
        return

    tp_grp = distributed.named_group("tp", device)
    if tp_grp is None or tp_grp.size() != 8:
        yield
        return

    ag_min = fast_ag_min_bytes()
    ag_max = fast_ag_max_bytes()
    rs_min = fast_rs_min_bytes()
    rs_max = fast_rs_max_bytes()
    rs_blocks = fast_rs_blocks()

    orig_ag = dist.all_gather_into_tensor
    orig_rs = dist.reduce_scatter_tensor
    orig_try_ipc_ag = distributed.try_ipc_allgather

    def _fast_all_gather_into_tensor(
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup | None = None,
        async_op: bool = False,
    ) -> Any:
        if (
            use_ag
            and group is tp_grp
            and can_use_fast_ag(
                output_tensor,
                input_tensor,
                world_size=8,
                min_bytes=ag_min,
                max_bytes=ag_max,
                async_op=async_op,
            )
        ):
            comm = _get_or_init_comm(device, tp_grp)
            if comm is not None:
                comm.all_gather(output_tensor, input_tensor)
                if comm.rank == 0 and "FAST_CCL_AG" not in _LOGGED_MARKERS:
                    _LOGGED_MARKERS.add("FAST_CCL_AG")
                    logger.info(
                        f"V41_PY_FAST_CCL_AG_ACTIVE per_rank_bytes={input_tensor.nbytes} "
                        f"shape={tuple(input_tensor.shape)}"
                    )
                return None
        return orig_ag(output_tensor, input_tensor, group=group, async_op=async_op)

    def _fast_reduce_scatter_tensor(
        output: torch.Tensor,
        input: torch.Tensor,
        op: Any = dist.ReduceOp.SUM,
        group: dist.ProcessGroup | None = None,
        async_op: bool = False,
    ) -> Any:
        if (
            use_rs
            and group is tp_grp
            and can_use_fast_rs(
                output,
                input,
                world_size=8,
                op=op,
                min_bytes=rs_min,
                max_bytes=rs_max,
                async_op=async_op,
            )
        ):
            comm = _get_or_init_comm(device, tp_grp)
            if comm is not None:
                comm.reduce_scatter(output, input, max_blocks=rs_blocks)
                if comm.rank == 0 and "FAST_CCL_RS" not in _LOGGED_MARKERS:
                    _LOGGED_MARKERS.add("FAST_CCL_RS")
                    logger.info(
                        f"V41_PY_FAST_CCL_RS_ACTIVE per_rank_bytes={output.nbytes} "
                        f"shape={tuple(output.shape)}"
                    )
                return None
        return orig_rs(output, input, op=op, group=group, async_op=async_op)

    def _fast_try_ipc_allgather(
        value: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        world_size: int = 8,
        max_bytes: int = distributed.IPC_ALLGATHER_MAX_BYTES,
    ) -> torch.Tensor | None:
        # Upgrade >=128 KiB prefill IPC AG (e.g. 2K/4K packed FP8+gate & keys) from
        # legacy __ldcv IPC AG to 198 GB/s DedicatedTeams StagePull1B.
        if (
            use_ag
            and world_size == 8
            and value.device == device
            and value.nbytes >= ag_min
            and value.nbytes <= ag_max
            and (value.nbytes % 16) == 0
            and not _is_stream_capturing(device)
        ):
            src = value if value.is_contiguous() else value.contiguous()
            if (int(src.data_ptr()) % 16) != 0:
                src = src.clone()
            out_shape = (8, *src.shape)
            if output is not None:
                if (
                    output.device != src.device
                    or not output.is_contiguous()
                    or (int(output.data_ptr()) % 16) != 0
                    or output.dtype != src.dtype
                    or tuple(output.shape) != out_shape
                    or _tensors_overlap(output, src)
                ):
                    return orig_try_ipc_ag(value, output=output, world_size=world_size, max_bytes=max_bytes)
                out_t = output
            else:
                out_t = torch.empty(out_shape, dtype=src.dtype, device=src.device)
            if can_use_fast_ag(out_t, src, world_size=8, min_bytes=ag_min, max_bytes=ag_max):
                comm = _get_or_init_comm(device, tp_grp)
                if comm is not None:
                    comm.all_gather(out_t, src)
                    if comm.rank == 0 and "FAST_CCL_AG" not in _LOGGED_MARKERS:
                        _LOGGED_MARKERS.add("FAST_CCL_AG")
                        logger.info(
                            f"V41_PY_FAST_CCL_AG_ACTIVE per_rank_bytes={src.nbytes} "
                            f"shape={tuple(src.shape)}"
                        )
                    return out_t
        return orig_try_ipc_ag(value, output=output, world_size=world_size, max_bytes=max_bytes)

    _ACTIVE_PATCH_DEPTH += 1
    dist.all_gather_into_tensor = _fast_all_gather_into_tensor
    dist.reduce_scatter_tensor = _fast_reduce_scatter_tensor
    distributed.try_ipc_allgather = _fast_try_ipc_allgather
    try:
        yield
    finally:
        dist.all_gather_into_tensor = orig_ag
        dist.reduce_scatter_tensor = orig_rs
        distributed.try_ipc_allgather = orig_try_ipc_ag
        _ACTIVE_PATCH_DEPTH -= 1


__all__ = [
    "DEFAULT_FAST_AG_MAX_BYTES",
    "DEFAULT_FAST_AG_MIN_BYTES",
    "DEFAULT_FAST_CCL_BUF_BYTES",
    "DEFAULT_FAST_RS_BLOCKS",
    "DEFAULT_FAST_RS_MAX_BYTES",
    "DEFAULT_FAST_RS_MIN_BYTES",
    "Dsv41FastComm",
    "can_use_fast_ag",
    "can_use_fast_rs",
    "fast_ag_enabled",
    "fast_ag_max_bytes",
    "fast_ag_min_bytes",
    "fast_ccl_buffer_bytes",
    "fast_rs_blocks",
    "fast_rs_enabled",
    "fast_rs_max_bytes",
    "fast_rs_min_bytes",
    "has_fast_ccl_ops",
    "prefill_fast_collectives_context",
]
