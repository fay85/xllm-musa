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

import sys
from typing import Callable

import torch
import torch.distributed as dist

_GROUPS: dict[tuple[str, str], dist.ProcessGroup] = {}
_TP_REDUCERS: dict[tuple[str, dist.ProcessGroup], Callable[[torch.Tensor], bool]] = {}


def register_tp_reducer(
    device: torch.device, group: dist.ProcessGroup, reducer: Callable[[torch.Tensor], bool]
) -> None:
    _TP_REDUCERS[(_device_key(device), group)] = reducer


def _device_key(device: torch.device | str) -> str:
    device = torch.device(device)
    if device.type == "musa" and device.index is None:
        device = torch.device("musa", torch.musa.current_device())
    return str(device)


def register_group(name: str, group: dist.ProcessGroup, *, device: torch.device | str) -> None:
    if name not in {"tp", "dp", "cp"}:
        raise ValueError(f"Unsupported MUSA group: {name}")
    key = (name, _device_key(device))
    if key in _GROUPS and _GROUPS[key] is not group:
        raise ValueError(f"MUSA process group {name} on {key[1]} is already registered")
    _GROUPS[key] = group


def tp_group(device: torch.device | str) -> dist.ProcessGroup:
    return _group("tp", device)


def cp_group(device: torch.device | str) -> dist.ProcessGroup:
    return _group("cp", device)


def has_cp_group(device: torch.device | str) -> bool:
    return ("cp", _device_key(device)) in _GROUPS


def cp_broadcast(
    tensor: torch.Tensor,
    src_rank: int,
    *,
    device: torch.device | str | None = None,
    async_op: bool = False,
) -> dist.Work | None:
    group = cp_group(tensor.device if device is None else device)
    global_src = dist.get_global_rank(group, src_rank)
    return dist.broadcast(tensor, src=global_src, group=group, async_op=async_op)


def cp_all_gather(local: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    group = cp_group(local.device if device is None else device)
    outputs = [torch.empty_like(local) for _ in range(group.size())]
    dist.all_gather(outputs, local.contiguous(), group=group)
    return torch.stack(outputs, dim=0)


def _group(name: str, device: torch.device | str) -> dist.ProcessGroup:
    key = (name, _device_key(device))
    if key not in _GROUPS:
        raise RuntimeError(f"MUSA {name} group on {key[1]} must be explicitly initialized")
    return _GROUPS[key]


def _all_reduce_norm_module():
    return sys.modules.get("xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm")


def _is_musa_device(device: torch.device) -> bool:
    return device.type == "musa"


def _ipc_tp_reducer(
    device: torch.device, group: dist.ProcessGroup
) -> tuple[object, Callable[[torch.Tensor], bool]] | tuple[None, None]:
    reducer = _TP_REDUCERS.get((_device_key(device), group))
    communicator = getattr(reducer, "__self__", None)
    if (
        reducer is not None
        and communicator is not None
        and hasattr(communicator, "hidden")
        and hasattr(communicator, "max_rows")
        and hasattr(communicator, "rank")
        and hasattr(communicator, "world_size")
    ):
        return communicator, reducer
    return None, None


def _is_graph_capturing(device: torch.device) -> bool:
    all_reduce_norm = _all_reduce_norm_module()
    if all_reduce_norm is not None and all_reduce_norm.is_graph_capture_active():
        return True
    return device.type == "musa" and bool(torch.musa.is_current_stream_capturing())


def _is_graph_warmup() -> bool:
    all_reduce_norm = _all_reduce_norm_module()
    if all_reduce_norm is None:
        return False
    return bool(all_reduce_norm.is_graph_registration_active() and not all_reduce_norm.is_graph_capture_active())


def _supports_ipc_tp_reduce(communicator: object, buf: torch.Tensor, *, world_size: int) -> bool:
    if (
        communicator.world_size != world_size
        or not 0 <= communicator.rank < world_size
        or buf.ndim != 2
        or buf.shape[1] != communicator.hidden
        or not 0 < buf.shape[0] <= communicator.max_rows
    ):
        return False
    can_reduce_in_graph = getattr(communicator, "can_reduce_in_graph", None)
    if callable(can_reduce_in_graph):
        return bool(can_reduce_in_graph(buf))
    can_fuse = getattr(communicator, "can_fuse", None)
    if callable(can_fuse):
        return bool(can_fuse(buf))
    return True


def _try_ipc_tp_reduce(
    buf: torch.Tensor,
    *,
    communicator: object,
    reducer: Callable[[torch.Tensor], bool],
    world_size: int,
    op_name: str,
) -> bool:
    capturing = _is_graph_capturing(buf.device)
    warmup = _is_graph_warmup()
    if not _supports_ipc_tp_reduce(communicator, buf, world_size=world_size):
        if capturing or warmup:
            raise RuntimeError(
                f"MUSA {op_name} requires IPC TP reduction support before graph capture: "
                f"shape={tuple(buf.shape)}, dtype={buf.dtype}, world_size={world_size}"
            )
        return False
    if reducer(buf):
        return True
    if capturing:
        raise RuntimeError(f"MUSA {op_name} IPC TP reducer rejected call during graph capture")
    return False


def all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
    group = _group("tp", value.device)
    if group.size() != world_size:
        raise ValueError("Tensor-parallel group size mismatch")
    if _is_musa_device(value.device) and value.dtype == torch.bfloat16 and value.ndim == 2 and dim in (-1, 1):
        communicator, reducer = _ipc_tp_reducer(value.device, group)
        if (
            communicator is not None
            and world_size == 2
            and communicator.world_size == world_size
            and callable(getattr(communicator, "ipc_all_gather_last_dim", None))
        ):
            gathered = communicator.ipc_all_gather_last_dim(value.contiguous())
            if gathered is not None:
                return gathered
        if communicator is not None and reducer is not None and value.shape[1] * world_size == communicator.hidden:
            capturing = _is_graph_capturing(value.device)
            warmup = _is_graph_warmup()
            if (
                not 0 < value.shape[0] <= communicator.max_rows
                or communicator.world_size != world_size
                or not 0 <= communicator.rank < world_size
            ):
                if capturing or warmup:
                    raise RuntimeError(
                        f"MUSA all_gather requires IPC TP reduction support before graph capture: "
                        f"shape={tuple(value.shape)}, dtype={value.dtype}, world_size={world_size}"
                    )
            elif not callable(getattr(communicator, "can_reduce_in_graph", None)) or capturing or warmup:
                full = value.new_zeros((value.shape[0], communicator.hidden))
                shard = value.shape[1]
                full[:, communicator.rank * shard : (communicator.rank + 1) * shard].copy_(value)
                if _try_ipc_tp_reduce(
                    full,
                    communicator=communicator,
                    reducer=reducer,
                    world_size=world_size,
                    op_name="all_gather",
                ):
                    return full
    outputs = [torch.empty_like(value) for _ in range(world_size)]
    dist.all_gather(outputs, value.contiguous(), group=group)
    return torch.cat(outputs, dim=dim)


def tp_all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
    return all_gather(value, dim=dim, world_size=world_size)


def _can_use_row_argmax(logits: torch.Tensor) -> bool:
    return (
        _is_musa_device(logits.device)
        and logits.dtype == torch.bfloat16
        and logits.ndim == 2
        and logits.is_contiguous()
        and logits.data_ptr() % 16 == 0
        and logits.shape[0] > 0
        and logits.shape[1] >= 16384
        and logits.shape[1] % 8 == 0
    )


def tp_argmax(logits: torch.Tensor, world_size: int) -> torch.Tensor:
    """Exchange local score bits and IDs instead of the full vocabulary."""
    if logits.ndim != 2 or logits.shape[1] == 0 or world_size < 1:
        raise ValueError("TP argmax requires a nonempty local vocabulary matrix")
    if world_size == 1:
        if _can_use_row_argmax(logits) and hasattr(torch.ops.xllm_ops, "row_argmax_with_values"):
            return torch.ops.xllm_ops.row_argmax_with_values(logits)[1]
        return logits.argmax(-1)
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("TP argmax requires floating-point logits")
    if logits.shape[1] > torch.iinfo(torch.int32).max:
        raise ValueError("TP argmax local token IDs must fit in INT32")
    if _is_musa_device(logits.device):
        group = _group("tp", logits.device)
        communicator, reducer = _ipc_tp_reducer(logits.device, group)
        if (
            communicator is not None
            and world_size == 2
            and logits.shape[0] <= 256
            and _can_use_row_argmax(logits)
            and callable(getattr(communicator, "ipc_argmax_reduce", None))
            and hasattr(torch.ops.xllm_ops, "row_argmax_with_values")
        ):
            local_values, local_indices = torch.ops.xllm_ops.row_argmax_with_values(logits)
            reduced = communicator.ipc_argmax_reduce(local_values, local_indices, logits.shape[1])
            if reduced is not None:
                return reduced
        if communicator is not None and reducer is not None:
            capturing = _is_graph_capturing(logits.device)
            warmup = _is_graph_warmup()
            ipc_compatible = (
                logits.dtype == torch.bfloat16
                and logits.shape[1] <= (1 << 24)
                and 0 < logits.shape[0] <= communicator.max_rows
                and 5 * world_size <= communicator.hidden
                and communicator.world_size == world_size
                and 0 <= communicator.rank < world_size
            )
            if not ipc_compatible:
                if capturing or warmup:
                    raise RuntimeError(
                        f"MUSA tp_argmax requires IPC TP reduction support before graph capture: "
                        f"shape={tuple(logits.shape)}, dtype={logits.dtype}, world_size={world_size}"
                    )
            elif not callable(getattr(communicator, "can_reduce_in_graph", None)) or capturing or warmup:
                rows = logits.shape[0]
                values, indices = logits.max(-1)
                buf = logits.new_zeros((rows, communicator.hidden))
                offset = communicator.rank * 5
                buf[:, offset] = values
                buf[:, offset + 1] = (indices & 63).to(torch.bfloat16)
                buf[:, offset + 2] = ((indices >> 6) & 63).to(torch.bfloat16)
                buf[:, offset + 3] = ((indices >> 12) & 63).to(torch.bfloat16)
                buf[:, offset + 4] = ((indices >> 18) & 63).to(torch.bfloat16)
                if _try_ipc_tp_reduce(
                    buf,
                    communicator=communicator,
                    reducer=reducer,
                    world_size=world_size,
                    op_name="tp_argmax",
                ):
                    packed = buf[:, : 5 * world_size].view(rows, world_size, 5)
                    all_values = packed[:, :, 0]
                    all_local_ids = (
                        packed[:, :, 1].to(torch.int64)
                        | (packed[:, :, 2].to(torch.int64) << 6)
                        | (packed[:, :, 3].to(torch.int64) << 12)
                        | (packed[:, :, 4].to(torch.int64) << 18)
                    )
                    rank_offsets = torch.arange(world_size, device=logits.device, dtype=torch.int64) * logits.shape[1]
                    all_global_ids = all_local_ids + rank_offsets
                    best_rank = all_values.argmax(dim=-1)
                    return all_global_ids.gather(1, best_rank[:, None]).squeeze(1)
    from xllm.python_v2.platforms.musa.ops.tilelang.distributed_argmax import (
        pack_candidates_kernel,
        select_candidate_kernel,
    )

    values, indices = logits.max(-1)
    packed = torch.empty((logits.shape[0], 2), device=logits.device, dtype=torch.int32)
    pack_candidates_kernel(str(logits.dtype).removeprefix("torch."), logits.shape[1])(values, indices, packed)
    candidates = tp_all_gather(packed, dim=0, world_size=world_size).view(world_size, logits.shape[0], 2)
    tokens = logits.new_empty(logits.shape[0], dtype=torch.int64)
    select_candidate_kernel(world_size, logits.shape[1])(candidates, tokens)
    return tokens


def tp_all_reduce(value: torch.Tensor) -> None:
    group = _group("tp", value.device)
    reducer = _TP_REDUCERS.get((_device_key(value.device), group))
    if reducer is not None and reducer(value):
        return
    runtime = sys.modules.get("xllm_runtime")
    if runtime is not None and runtime.tp_all_reduce(value) is not None:
        return
    dist.all_reduce(value, group=group)


def dp_all_true(value: bool, *, device: torch.device | str, world_size: int) -> bool:
    """Agree on a device boolean with one all-reduce and a scalar read.

    All DP ranks must call collectives in the same order. Missing peers use
    the initialized c10d group's timeout; the scalar read synchronizes the device.
    """
    group = _group("dp", device)
    if group.size() != world_size:
        raise ValueError("Data-parallel group size mismatch")
    decision = torch.tensor(int(value), dtype=torch.int32, device=device)
    dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=group)
    return bool(decision.item())
