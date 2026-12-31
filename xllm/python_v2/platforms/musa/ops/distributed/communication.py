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
from types import ModuleType
from typing import Callable

import torch
import torch.distributed as dist

_GROUPS: dict[tuple[str, str], dist.ProcessGroup] = {}
_TP_REDUCERS: dict[tuple[str, dist.ProcessGroup], Callable[[torch.Tensor], bool]] = {}
IPC_ALLGATHER_MAX_BYTES = 2 * 1024 * 1024
_SUPPORTED_GROUPS = frozenset(
    {
        "tp",
        "dp",
        "cp",
        "moe_ep",
        "moe_tp",
        "dcp",
        "pp",
        "dit_tp",
        "dit_sp",
        "dit_cfg",
        "dit_vae",
        "dit_text_encoder_tp",
        "dit_ep",
        "dit_moe_tp",
    }
)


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
    if name not in _SUPPORTED_GROUPS:
        raise ValueError(f"Unsupported MUSA group: {name}")
    key = (name, _device_key(device))
    if key in _GROUPS and _GROUPS[key] is not group:
        raise ValueError(f"MUSA process group {name} on {key[1]} is already registered")
    _GROUPS[key] = group


def named_group(name: str, device: torch.device | str) -> dist.ProcessGroup | None:
    return _GROUPS.get((name, _device_key(device)))


def named_group_rank(name: str, device: torch.device | str) -> int:
    group = named_group(name, device)
    return group.rank() if group is not None else 0


def named_group_size(name: str, device: torch.device | str) -> int:
    group = named_group(name, device)
    return group.size() if group is not None else 1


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
    if _is_musa_device(tensor.device) and _is_host_group(group):
        _broadcast_host(tensor, group, global_src)
        return None
    return dist.broadcast(tensor, src=global_src, group=group, async_op=async_op)


def cp_all_gather(local: torch.Tensor, *, device: torch.device | str | None = None) -> torch.Tensor:
    group = cp_group(local.device if device is None else device)
    return _gather_and_concat(local.contiguous().unsqueeze(0), 0, group)


def _group(name: str, device: torch.device | str) -> dist.ProcessGroup:
    key = (name, _device_key(device))
    if key not in _GROUPS:
        raise RuntimeError(f"MUSA {name} group on {key[1]} must be explicitly initialized")
    return _GROUPS[key]


def _all_reduce_norm_module() -> ModuleType | None:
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
    limit = getattr(communicator, "graph_reduce_rows", communicator.max_rows)
    chunks = buf.split(limit) if (capturing or warmup) and 0 < limit < buf.size(0) <= communicator.max_rows else (buf,)
    reduced = True
    for chunk in chunks:
        if not _supports_ipc_tp_reduce(communicator, chunk, world_size=world_size):
            if capturing or warmup:
                raise RuntimeError(
                    f"MUSA {op_name} requires IPC TP reduction support before graph capture: "
                    f"shape={tuple(buf.shape)}, dtype={buf.dtype}, world_size={world_size}"
                )
            return False
        if not reducer(chunk):
            if capturing:
                raise RuntimeError(f"MUSA {op_name} IPC TP reducer rejected call during graph capture")
            reduced = False
    return reduced


_ROW_ARGMAX_MAX_GRID_Y = 65535


def _can_use_row_argmax(logits: torch.Tensor) -> bool:
    if (
        logits.device.type != "musa"
        or logits.dtype != torch.bfloat16
        or not logits.is_contiguous()
        or logits.ndim < 1
        or logits.shape[-1] < 16384
        or logits.shape[-1] % 8 != 0
        or logits.numel() <= 0
        or logits.data_ptr() % 16 != 0
    ):
        return False
    rows = logits.numel() // logits.shape[-1]
    return 0 < rows <= _ROW_ARGMAX_MAX_GRID_Y


def _is_host_group(group: dist.ProcessGroup) -> bool:
    return dist.get_backend(group) == "gloo"


def all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
    group = _group("tp", value.device)
    if group.size() != world_size:
        raise ValueError("Tensor-parallel group size mismatch")
    if _is_musa_device(value.device) and value.ndim == 2 and dim in (-1, 1) and world_size == 2:
        communicator, _ = _ipc_tp_reducer(value.device, group)
        if communicator is not None and hasattr(communicator, "ipc_all_gather_last_dim"):
            gathered = communicator.ipc_all_gather_last_dim(value)
            if gathered is not None:
                return gathered
    if _is_musa_device(value.device) and value.dtype == torch.bfloat16 and value.ndim == 2 and dim in (-1, 1):
        communicator, reducer = _ipc_tp_reducer(value.device, group)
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
    return _gather_tensor(value, dim, group)


def _gather_tensor(value: torch.Tensor, dim: int, group: dist.ProcessGroup) -> torch.Tensor:
    world_size = group.size()
    rank_dim = dim if dim >= 0 else value.ndim + dim
    contiguous = value.contiguous()
    if _is_musa_device(contiguous.device) and _is_host_group(group):
        return _gather_and_concat(contiguous, dim, group)
    if rank_dim == 0 and contiguous.ndim > 0:
        out_shape = (world_size * contiguous.shape[0], *contiguous.shape[1:])
        output = torch.empty(out_shape, dtype=contiguous.dtype, device=contiguous.device)
        dist.all_gather_into_tensor(output, contiguous, group=group)
        return output
    if rank_dim == 1 and contiguous.ndim >= 2 and contiguous.shape[0] == 1:
        flat_in = contiguous.squeeze(0)
        flat_out = torch.empty(
            (world_size * flat_in.shape[0], *flat_in.shape[1:]),
            dtype=contiguous.dtype,
            device=contiguous.device,
        )
        dist.all_gather_into_tensor(flat_out, flat_in, group=group)
        return flat_out.unsqueeze(0)
    return _gather_and_concat(contiguous, dim, group)


def _gather_and_concat(value: torch.Tensor, dim: int, group: dist.ProcessGroup) -> torch.Tensor:
    local = value.cpu() if _is_musa_device(value.device) and _is_host_group(group) else value
    outputs = [torch.empty_like(local) for _ in range(group.size())]
    dist.all_gather(outputs, local, group=group)
    return torch.cat(outputs, dim=dim).to(value.device)


def tp_all_gather(value: torch.Tensor, *, dim: int, world_size: int) -> torch.Tensor:
    return all_gather(value, dim=dim, world_size=world_size)


def try_ipc_allgather(
    value: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    world_size: int = 8,
    max_bytes: int = IPC_ALLGATHER_MAX_BYTES,
) -> torch.Tensor | None:
    """Gather rank-local tensors via 1-barrier MTLink IPC within the rotating slot bound."""
    if (
        world_size not in (2, 4, 8)
        or value.device.type != "musa"
        or value.nbytes <= 0
        or value.nbytes > max_bytes
        or (value.nbytes % 16) != 0
    ):
        return None
    custom_ag = getattr(sys.modules.get("xllm_runtime"), "dsv41_allgather", None)
    if custom_ag is None:
        return None
    src = value.contiguous()
    if (src.data_ptr() % 16) != 0:
        src = src.clone()
    if output is not None:
        if (
            output.device != src.device
            or not output.is_contiguous()
            or (output.data_ptr() % 16) != 0
            or output.dtype != src.dtype
            or tuple(output.shape) != (world_size, *src.shape)
        ):
            return None
        return custom_ag(src, output)
    return custom_ag(src)


def tp_broadcast(value: torch.Tensor, *, src_rank: int) -> None:
    group = _group("tp", value.device)
    if not 0 <= src_rank < group.size():
        raise ValueError(f"Invalid TP broadcast source rank {src_rank} for world size {group.size()}")
    _broadcast(value, group, src_rank)


def _broadcast_host(value: torch.Tensor, group: dist.ProcessGroup, source: int) -> None:
    host = value.contiguous().cpu()
    dist.broadcast(host, src=source, group=group)
    value.copy_(host)


def _broadcast(value: torch.Tensor, group: dist.ProcessGroup, src_rank: int) -> None:
    source = dist.get_global_rank(group, src_rank) if dist.is_initialized() else src_rank
    if _is_musa_device(value.device) and _is_host_group(group):
        _broadcast_host(value, group, source)
        return
    buffer = value.contiguous()
    dist.broadcast(buffer, src=source, group=group)
    if buffer is not value:
        value.copy_(buffer)


def can_graph_tp_argmax(device: torch.device, rows: int, local_vocab: int, dtype: torch.dtype, world_size: int) -> bool:
    if world_size <= 1:
        return True
    if not _is_musa_device(device):
        return False
    try:
        group = _group("tp", device)
    except RuntimeError:
        return False
    communicator, reducer = _ipc_tp_reducer(device, group)
    if communicator is None or reducer is None:
        return False
    if world_size == 2 and hasattr(communicator, "ipc_argmax_reduce") and 0 < rows <= 256:
        return True
    return (
        dtype == torch.bfloat16
        and local_vocab <= (1 << 24)
        and 0 < rows <= communicator.max_rows
        and 5 * world_size <= communicator.hidden
        and communicator.world_size == world_size
        and 0 <= communicator.rank < world_size
    )


def tp_argmax(logits: torch.Tensor, world_size: int) -> torch.Tensor:
    """Exchange local score bits and IDs instead of the full vocabulary."""
    if logits.ndim != 2 or logits.shape[1] == 0 or world_size < 1:
        raise ValueError("TP argmax requires a nonempty local vocabulary matrix")
    if world_size == 1:
        if _can_use_row_argmax(logits) and hasattr(torch.ops.xllm_ops, "row_argmax"):
            return torch.ops.xllm_ops.row_argmax(logits)
        return logits.argmax(-1)
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("TP argmax requires floating-point logits")
    if logits.shape[1] > torch.iinfo(torch.int32).max:
        raise ValueError("TP argmax local token IDs must fit in INT32")
    if _is_musa_device(logits.device):
        group = _group("tp", logits.device)
        communicator, reducer = _ipc_tp_reducer(logits.device, group)
        if communicator is not None and reducer is not None:
            if world_size == 2 and hasattr(communicator, "ipc_argmax_reduce") and 0 < logits.shape[0] <= 256:
                if _can_use_row_argmax(logits) and hasattr(torch.ops.xllm_ops, "row_argmax_with_values"):
                    local_values, local_indices = torch.ops.xllm_ops.row_argmax_with_values(logits)
                else:
                    values, indices = logits.max(-1)
                    local_values = values.to(torch.float32)
                    local_indices = indices.to(torch.int64)
                    # MUSA small reductions may return sentinel indices (e.g. -1) on all -inf rows.
                    # Use branchless torch.where so this stays safe under MUSA Graph capture.
                    invalid = (local_indices < 0) | (local_indices >= logits.shape[1]) | (local_values == float("-inf"))
                    local_values = torch.where(
                        invalid, local_values.new_full((), float("-inf")), local_values
                    ).contiguous()
                    local_indices = torch.where(invalid, local_indices.new_zeros(()), local_indices).contiguous()
                reduced = communicator.ipc_argmax_reduce(local_values, local_indices, logits.shape[1])
                if reduced is not None:
                    return reduced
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


def _group_reduce(value: torch.Tensor, group: dist.ProcessGroup, op: dist.ReduceOp.RedOpType | None = None) -> None:
    buffer = value.contiguous().cpu() if _is_musa_device(value.device) and _is_host_group(group) else value
    if op is None:
        dist.all_reduce(buffer, group=group)
    else:
        dist.all_reduce(buffer, op=op, group=group)
    if buffer is not value:
        value.copy_(buffer)


def tp_all_reduce(value: torch.Tensor) -> None:
    group = _group("tp", value.device)
    reducer = _TP_REDUCERS.get((_device_key(value.device), group))
    if reducer is not None and reducer(value):
        return
    runtime = sys.modules.get("xllm_runtime")
    if runtime is not None and runtime.tp_all_reduce(value) is not None:
        return
    _group_reduce(value, group)


def dp_all_true(value: bool, *, device: torch.device | str, world_size: int) -> bool:
    """Agree on a device boolean with one all-reduce and a scalar read.

    All DP ranks must call collectives in the same order. Missing peers use
    the initialized c10d group's timeout; the scalar read synchronizes the device.
    """
    group = _group("dp", device)
    if group.size() != world_size:
        raise ValueError("Data-parallel group size mismatch")
    decision_device = "cpu" if _is_musa_device(torch.device(device)) and _is_host_group(group) else device
    decision = torch.tensor(int(value), dtype=torch.int32, device=decision_device)
    dist.all_reduce(decision, op=dist.ReduceOp.MIN, group=group)
    return bool(decision.item())


def moe_ep_all_reduce(value: torch.Tensor) -> None:
    """Sum expert contributions in place on the active model's EP group."""
    # The embedded runtime returns None when this thread has no active model.
    native_reduce = getattr(sys.modules.get("xllm_runtime"), "moe_ep_all_reduce", None)
    if native_reduce is not None and native_reduce(value) is not None:
        return
    _group_reduce(value, _group("moe_ep", value.device))


def group_all_reduce(
    value: torch.Tensor,
    *,
    group_name: str,
    op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM,
) -> torch.Tensor:
    if not value.is_contiguous():
        raise ValueError("group_all_reduce tensor must be contiguous")
    group = _group(group_name, value.device)
    if group.size() <= 1:
        return value
    _group_reduce(value, group, op)
    return value


def group_all_gather(
    value: torch.Tensor,
    *,
    dim: int,
    world_size: int | None = None,
    group_name: str,
) -> torch.Tensor:
    group = _group(group_name, value.device)
    if world_size is not None and world_size != group.size():
        raise ValueError(f"{group_name} process group size mismatch: expected {world_size}, got {group.size()}")
    world_size = group.size()
    if world_size <= 1:
        return value
    if group_name == "tp":
        return all_gather(value, dim=dim, world_size=world_size)
    return _gather_tensor(value, dim, group)


def group_all_to_all_single(
    output: torch.Tensor,
    input_tensor: torch.Tensor,
    *,
    group_name: str,
) -> torch.Tensor:
    if not output.is_contiguous():
        raise ValueError("group_all_to_all_single output tensor must be contiguous")
    group = _group(group_name, input_tensor.device)
    if group.size() <= 1:
        output.copy_(input_tensor)
        return output
    if _is_musa_device(input_tensor.device) and _is_host_group(group):
        host = torch.empty_like(output, device="cpu")
        dist.all_to_all_single(host, input_tensor.contiguous().cpu(), group=group)
        output.copy_(host)
        return output
    dist.all_to_all_single(output, input_tensor.contiguous(), group=group)
    return output


def tp_reduce_scatter(value: torch.Tensor, *, world_size: int) -> torch.Tensor:
    group = _group("tp", value.device)
    if value.ndim < 1 or world_size < 1 or group.size() != world_size or value.size(0) % world_size:
        raise ValueError("Invalid TP reduce-scatter layout")
    local_rows = value.size(0) // world_size
    if _is_host_group(group):
        reduced = value.to(device="cpu", copy=True, memory_format=torch.contiguous_format)
        _group_reduce(reduced, group)
        return reduced.narrow(0, group.rank() * local_rows, local_rows).to(value.device, copy=True)
    result = value.new_empty((local_rows, *value.shape[1:]))
    dist.reduce_scatter_tensor(result, value.contiguous(), group=group)
    return result


def group_all_gather_variable(value: torch.Tensor, counts: tuple[int, ...], group_name: str) -> torch.Tensor:
    group = _group(group_name, value.device)
    size = group.size()
    if len(counts) != size or any(count < 0 for count in counts) or len(value) != counts[group.rank()]:
        raise ValueError(f"Invalid {group_name} token counts for variable all-gather")
    rows = max(counts)
    if rows == 0:
        return value
    if len(value) < rows:
        padded = value.new_zeros((rows, *value.shape[1:]))
        padded[: len(value)].copy_(value)
        value = padded
    gathered = group_all_gather(value, dim=0, world_size=size, group_name=group_name)
    if all(count == rows for count in counts):
        return gathered
    return torch.cat([gathered[index * rows : index * rows + count] for index, count in enumerate(counts)])


def group_broadcast(value: torch.Tensor, *, src_rank: int, group_name: str) -> None:
    _broadcast(value, _group(group_name, value.device), src_rank)


def group_send(tensor: torch.Tensor, dst_local_rank: int, *, group_name: str) -> None:
    group = _group(group_name, tensor.device)
    global_dst = dist.get_global_rank(group, dst_local_rank)
    contiguous = tensor.contiguous()
    if _is_musa_device(tensor.device) and _is_host_group(group):
        contiguous = contiguous.cpu()
    dist.send(contiguous, dst=global_dst, group=group)


def group_recv(tensor: torch.Tensor, src_local_rank: int, *, group_name: str) -> torch.Tensor:
    if not tensor.is_contiguous():
        raise ValueError("group_recv destination tensor must be contiguous")
    group = _group(group_name, tensor.device)
    global_src = dist.get_global_rank(group, src_local_rank)
    if _is_musa_device(tensor.device) and _is_host_group(group):
        cpu_buf = torch.empty_like(tensor, device="cpu")
        dist.recv(cpu_buf, src=global_src, group=group)
        tensor.copy_(cpu_buf)
        return tensor
    dist.recv(tensor, src=global_src, group=group)
    return tensor
