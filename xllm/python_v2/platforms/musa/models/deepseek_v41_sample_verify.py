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
"""Python-side DSV4.1 speculative target verification, SVG, and penalty table."""

from __future__ import annotations

import secrets
import struct
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple, Protocol

import torch

from scripts.logger import logger
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.platforms.musa.device_events import (
    create_musa_event,
    record_device_event,
)
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionStep,
)
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed

_SAMPLING_MODE_GREEDY = 0
_MAX_SVG_ENTRIES = 64
_MAX_SVG_BATCH = 64
_SVG_BATCH_BUCKETS: tuple[int, ...] = (1, 4, 8, 16, 32, 48, 64)
_SVG_QUERY_WIDTH = 6
_MAX_SMALL_TOP_K = 256
_MAX_GATHERED_TOP_K = 2048
_PENALTY_TABLE_MAX_SLOTS = 256
_TP8_WORLD_SIZE = 8
_RING_SLOTS = 8
_DEFAULT_SEED = 0x9E3779B97F4A7C15
EAGER_SEED_MIX = 0x517CC1B727220A95


class _SampleVerifyTargetModel(Protocol):
    cfg: object
    device: torch.device

    def project_local_lm_head(self, hidden: torch.Tensor) -> torch.Tensor: ...
    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor: ...
    def project_greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor | None: ...
    def project_fast_topk_sample(
        self,
        hidden: torch.Tensor,
        max_top_k: int,
        unique_token_ids: torch.Tensor | None,
        unique_token_counts: torch.Tensor | None,
        unique_token_ids_lens: torch.Tensor | None,
        frequency_penalties: torch.Tensor | None,
        presence_penalties: torch.Tensor | None,
        repetition_penalties: torch.Tensor | None,
        temperatures: torch.Tensor | None,
        top_k: torch.Tensor | None,
        top_p: torch.Tensor | None,
        do_sample: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None: ...
    def finish_target_verify(self, request_ids: Sequence[str], accepted: torch.Tensor) -> None: ...
    def finish_dsv41_tree_verify(
        self, request_ids: Sequence[str], accepted: torch.Tensor, winners: torch.Tensor
    ) -> None: ...


def _opt_tensor(obj: object, name: str) -> torch.Tensor | None:
    value = getattr(obj, name, None)
    return value if isinstance(value, torch.Tensor) else None


def _align16(value: int) -> int:
    return (value + 15) & ~15


def _ok_device(tensor: torch.Tensor | None, device: torch.device) -> bool:
    return tensor is None or tensor.device.type == "cpu" or tensor.device == device


def _u64_to_i64(value: int) -> int:
    masked = value & 0xFFFFFFFFFFFFFFFF
    return masked - (1 << 64) if masked >= (1 << 63) else masked


def _to_device_nonblocking(tensor: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.device == device:
        return tensor
    return tensor.to(device=device, non_blocking=True)


def _to_device_contiguous(tensor: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if tensor is None:
        return None
    if tensor.device == device and tensor.is_contiguous():
        return tensor
    return tensor.to(device=device, non_blocking=True).contiguous()


def _repeat_rows(tensor: torch.Tensor | None, repeats: int, device: torch.device) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.to(device=device, non_blocking=True).repeat_interleave(repeats, dim=0).contiguous()


def _to_device_f32_batch(
    tensor: torch.Tensor | None, batch_size: int, device: torch.device
) -> torch.Tensor | None:
    if tensor is None or tensor.numel() < batch_size:
        return None
    return tensor.narrow(0, 0, batch_size).to(device=device, dtype=torch.float32, non_blocking=True).contiguous()


def _can_preslice_tp8_hidden(
    target_hidden: torch.Tensor,
    total_rows: int,
    tp_size: int,
) -> bool:
    return (
        tp_size == _TP8_WORLD_SIZE
        and target_hidden.ndim == 2
        and target_hidden.size(0) == total_rows
        and target_hidden.size(1) > 0
        and target_hidden.size(1) % _TP8_WORLD_SIZE == 0
    )


def _preslice_tp8_verify_embeddings(
    target_hidden: torch.Tensor,
    batch_size: int,
    query_width: int,
    tp_rank: int,
    tp_size: int,
    *,
    flat_rows: torch.Tensor | None = None,
    clone_fallback: bool = False,
    allow_preslice: bool = True,
) -> torch.Tensor:
    total_rows = batch_size * query_width
    if allow_preslice and _can_preslice_tp8_hidden(target_hidden, total_rows, tp_size):
        local_width = target_hidden.size(1) // _TP8_WORLD_SIZE
        col_offset = tp_rank * local_width
        sliced = target_hidden.narrow(1, col_offset, local_width)
        if flat_rows is not None:
            return sliced.index_select(0, flat_rows).reshape(batch_size, query_width, local_width)
        return sliced.contiguous().view(batch_size, query_width, local_width)
    if flat_rows is not None:
        return target_hidden.index_select(0, flat_rows).reshape(batch_size, query_width, target_hidden.size(-1))
    base = target_hidden.clone() if clone_fallback else target_hidden
    return base.view(batch_size, query_width, target_hidden.size(-1))


def _greedy_linear_verify(
    draft_ids: torch.Tensor,
    greedy_tokens_2d: torch.Tensor,
) -> torch.Tensor:
    num_spec = draft_ids.size(1)
    matches = greedy_tokens_2d[:, :num_spec].eq(draft_ids)
    prefix_ok = matches.to(torch.int64).cumprod(dim=1)
    accepted_draft = prefix_ok.sum(dim=1)
    col_idx = torch.arange(greedy_tokens_2d.size(1), dtype=torch.int64, device=greedy_tokens_2d.device).unsqueeze(0)
    keep_mask = col_idx <= accepted_draft.unsqueeze(1)
    return torch.where(keep_mask, greedy_tokens_2d, torch.full_like(greedy_tokens_2d, -1))


def _new_device_event(device: torch.device) -> object:
    return create_musa_event(device)


def _record_device_event(event: object, device: torch.device) -> None:
    record_device_event(event, device, backend=torch.musa)


class _SvgParamOffsets(NamedTuple):
    top_k: int
    top_p: int
    temps: int
    rng_meta: int
    ds_m: int
    ds_b: int
    freq_b: int
    pres_b: int
    rep_b: int
    slot_b: int


@dataclass
class _SvgEntry:
    param_blob: torch.Tensor
    param_offsets: _SvgParamOffsets
    param_bytes: int
    top_k: torch.Tensor
    top_p: torch.Tensor
    temps: torch.Tensor
    rng_meta: torch.Tensor
    ds_m: torch.Tensor
    ds_b: torch.Tensor
    freq_b: torch.Tensor
    pres_b: torch.Tensor
    rep_b: torch.Tensor
    slot_b: torch.Tensor
    draft_ids: torch.Tensor
    positions: torch.Tensor
    packed_local: torch.Tensor
    gathered_ws: torch.Tensor
    out_sample_tokens: torch.Tensor
    out_sparse_ids: torch.Tensor
    out_sparse_probs: torch.Tensor
    out_verify_tokens: torch.Tensor
    out_bwin: torch.Tensor
    graph: object | None = None


def _read_cpu_f32(tensor: torch.Tensor | None) -> list[float]:
    if tensor is None or tensor.numel() == 0:
        return []
    src = tensor if tensor.dtype == torch.float32 else tensor.to(dtype=torch.float32)
    return src.reshape(-1).tolist()


def _read_cpu_int(tensor: torch.Tensor | None) -> list[int]:
    if tensor is None or tensor.numel() == 0:
        return []
    return tensor.reshape(-1).tolist()


def _read_cpu_bool(tensor: torch.Tensor | None) -> list[bool]:
    if tensor is None or tensor.numel() == 0:
        return []
    return [bool(v) for v in tensor.reshape(-1).tolist()]


def _pack_params_into_buffer(
    buf: bytearray,
    offsets: _SvgParamOffsets,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    temps: torch.Tensor | None,
    do_sample: torch.Tensor | None,
    freq: torch.Tensor | None,
    pres: torch.Tensor | None,
    rep: torch.Tensor | None,
    slot_ids: torch.Tensor | None,
    batch_size: int,
    query_width: int,
    k_pad: int,
    pen_max_slots: int,
    seed: int,
    step: int,
    bucket_batch: int | None = None,
) -> None:
    eff_batch = batch_size if bucket_batch is None else bucket_batch
    tk_vals = _read_cpu_int(top_k)
    tp_vals = _read_cpu_f32(top_p)
    tm_vals = _read_cpu_f32(temps)
    ds_vals = _read_cpu_bool(do_sample)
    fr_vals = _read_cpu_f32(freq)
    pr_vals = _read_cpu_f32(pres)
    rp_vals = _read_cpu_f32(rep)
    sl_vals = _read_cpu_int(slot_ids)
    tk_len = len(tk_vals)
    tp_len = len(tp_vals)
    tm_len = len(tm_vals)
    ds_len = len(ds_vals)
    fr_len = len(fr_vals)
    pr_len = len(pr_vals)
    rp_len = len(rp_vals)
    sl_len = len(sl_vals)
    pad_b = eff_batch - batch_size
    ds_b_out: list[bool] = [False] * eff_batch
    fr_b_out: list[float] = [0.0] * eff_batch
    pr_b_out: list[float] = [0.0] * eff_batch
    rp_b_out: list[float] = [1.0] * eff_batch
    sl_b_out: list[int] = [-1] * eff_batch
    tk_m_out: list[int] = []
    tp_m_out: list[float] = []
    tm_m_out: list[float] = []
    ds_m_out: list[bool] = []
    for b in range(batch_size):
        dsv = ds_vals[b if b < ds_len else 0] if ds_len > 0 else True
        ds_b_out[b] = dsv
        fr_b_out[b] = fr_vals[b if b < fr_len else 0] if fr_len > 0 else 0.0
        pr_b_out[b] = pr_vals[b if b < pr_len else 0] if pr_len > 0 else 0.0
        rp_b_out[b] = rp_vals[b if b < rp_len else 0] if rp_len > 0 else 1.0
        sl = sl_vals[b] if sl_len >= batch_size else -1
        if 0 <= sl < pen_max_slots:
            sl_b_out[b] = sl
        row_tk = tk_vals[b if b < tk_len else 0] if tk_len > 0 else k_pad
        row_tp = tp_vals[b if b < tp_len else 0] if tp_len > 0 else 1.0
        row_tm = tm_vals[b if b < tm_len else 0] if tm_len > 0 else 1.0
        tk_m_out.extend((row_tk,) * query_width)
        tp_m_out.extend((row_tp,) * query_width)
        tm_m_out.extend((row_tm,) * query_width)
        ds_m_out.extend((dsv,) * query_width)
    if pad_b > 0:
        pad_m = pad_b * query_width
        tk_m_out.extend((1,) * pad_m)
        tp_m_out.extend((1.0,) * pad_m)
        tm_m_out.extend((1.0,) * pad_m)
        ds_m_out.extend((False,) * pad_m)
    num_rows = eff_batch * query_width
    struct.pack_into(f"<{eff_batch}?", buf, offsets.ds_b, *ds_b_out)
    struct.pack_into(f"<{eff_batch}f", buf, offsets.freq_b, *fr_b_out)
    struct.pack_into(f"<{eff_batch}f", buf, offsets.pres_b, *pr_b_out)
    struct.pack_into(f"<{eff_batch}f", buf, offsets.rep_b, *rp_b_out)
    struct.pack_into(f"<{eff_batch}i", buf, offsets.slot_b, *sl_b_out)
    struct.pack_into(f"<{num_rows}q", buf, offsets.top_k, *tk_m_out)
    struct.pack_into(f"<{num_rows}f", buf, offsets.top_p, *tp_m_out)
    struct.pack_into(f"<{num_rows}f", buf, offsets.temps, *tm_m_out)
    struct.pack_into(f"<{num_rows}?", buf, offsets.ds_m, *ds_m_out)
    struct.pack_into(
        "<IIIIIIII",
        buf,
        offsets.rng_meta,
        seed & 0xFFFFFFFF,
        (seed >> 32) & 0xFFFFFFFF,
        step & 0xFFFFFFFF,
        (step >> 32) & 0xFFFFFFFF,
        0,
        0,
        0,
        0,
    )


@dataclass(frozen=True)
class _SvgResult:
    next_tokens: torch.Tensor
    branch_b_wins: torch.Tensor
    slot_ids_dev: torch.Tensor


_SvgKey = tuple[int, int, int, int, int, int]


class _SampleVerifyGraphCache:
    """Static lightweight MUSA Graph cache for non-greedy speculative verify."""

    def __init__(self) -> None:
        self._entries: OrderedDict[_SvgKey, _SvgEntry] = OrderedDict()
        self._capture_stream: object | None = None
        self._pool: object | None = None
        self._seed_ready = False
        self._rng_seed = 0
        self._step_counter = 0
        self._param_pin_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._param_events: list[object | None] = [None] * _RING_SLOTS
        self._param_event_devices: list[torch.device | None] = [None] * _RING_SLOTS
        self._param_seq = 0
        self._param_scratch = bytearray(2048)
        self._padded_slot_buf: torch.Tensor | None = None

    def reset(self) -> None:
        if self._entries and hasattr(torch, "musa"):
            first_entry = next(iter(self._entries.values()))
            if first_entry.top_k.device.type == "musa":
                torch.musa.synchronize(first_entry.top_k.device)
        for ev in self._param_events:
            if ev is not None and hasattr(ev, "synchronize"):
                ev.synchronize()
        self._param_events = [None] * _RING_SLOTS
        self._param_event_devices = [None] * _RING_SLOTS
        self._padded_slot_buf = None
        for entry in self._entries.values():
            if entry.graph is not None and hasattr(entry.graph, "reset"):
                entry.graph.reset()
        self._entries.clear()
        self._capture_stream = None
        self._pool = None

    def ensure_seed(self, device: torch.device, tp_rank: int, tp_size: int) -> int:
        if self._seed_ready:
            return self._rng_seed
        seed = 0
        if tp_rank == 0:
            seed = secrets.randbits(64) or _DEFAULT_SEED
        if tp_size > 1 and device.type == "musa":
            buf = torch.empty((2,), dtype=torch.int64, device=device)
            if tp_rank == 0:
                host = torch.tensor([seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF], dtype=torch.int64)
                buf.copy_(host, non_blocking=False)
            distributed.tp_broadcast(buf, src_rank=0)
            host = buf.cpu()
            seed = ((int(host[1].item()) & 0xFFFFFFFF) << 32) | (int(host[0].item()) & 0xFFFFFFFF)
        elif seed == 0:
            seed = _DEFAULT_SEED
        self._rng_seed = seed
        self._seed_ready = True
        if tp_rank == 0:
            logger.info(f"DSV4.1 sample verify RNG seed synced: world={tp_size} seed_lo=0x{seed & 0xFFFFFFFF:x}")
        return seed

    def next_step(self) -> int:
        self._step_counter += 1
        return self._step_counter

    def _allocate_entry(
        self,
        local_logits: torch.Tensor,
        batch_size: int,
        query_width: int,
        k_pad: int,
        world_size: int,
        pos_i32: int,
    ) -> _SvgEntry:
        num_rows = batch_size * query_width
        num_spec = query_width - 1
        device = local_logits.device
        off = 0
        specs: list[tuple[int, tuple[int, ...], torch.dtype]] = []
        for size_bytes, shape, dtype in (
            (num_rows * 8, (num_rows,), torch.int64),
            (num_rows * 4, (num_rows,), torch.float32),
            (num_rows * 4, (num_rows,), torch.float32),
            (8 * 4, (8,), torch.int32),
            (num_rows, (num_rows,), torch.bool),
            (batch_size, (batch_size,), torch.bool),
            (batch_size * 4, (batch_size,), torch.float32),
            (batch_size * 4, (batch_size,), torch.float32),
            (batch_size * 4, (batch_size,), torch.float32),
            (batch_size * 4, (batch_size,), torch.int32),
        ):
            specs.append((off, shape, dtype))
            off = _align16(off + size_bytes)
        param_blob = torch.empty((off,), dtype=torch.uint8, device=device)
        views = [
            param_blob.narrow(0, start, shape[0] * torch.empty((), dtype=dtype).element_size())
            .view(dtype)
            .view(shape)
            for start, shape, dtype in specs
        ]
        pos_dtype = torch.int32 if pos_i32 else torch.int64
        return _SvgEntry(
            param_blob=param_blob,
            param_offsets=_SvgParamOffsets(*(start for start, _, _ in specs)),
            param_bytes=off,
            top_k=views[0],
            top_p=views[1],
            temps=views[2],
            rng_meta=views[3],
            ds_m=views[4],
            ds_b=views[5],
            freq_b=views[6],
            pres_b=views[7],
            rep_b=views[8],
            slot_b=views[9],
            draft_ids=torch.zeros((batch_size, num_spec), dtype=torch.int64, device=device),
            positions=torch.arange(query_width, dtype=pos_dtype, device=device).repeat(batch_size),
            packed_local=torch.empty((num_rows, k_pad * 2), dtype=torch.int32, device=device),
            gathered_ws=torch.empty((world_size, num_rows, k_pad * 2), dtype=torch.int32, device=device),
            out_sample_tokens=torch.empty((num_rows,), dtype=torch.int64, device=device),
            out_sparse_ids=torch.empty((num_rows, k_pad), dtype=torch.int32, device=device),
            out_sparse_probs=torch.empty((num_rows, k_pad), dtype=torch.float32, device=device),
            out_verify_tokens=torch.empty((batch_size, query_width), dtype=torch.int64, device=device),
            out_bwin=torch.empty((batch_size,), dtype=torch.int64, device=device),
        )

    def _run_body(
        self,
        entry: _SvgEntry,
        local_logits: torch.Tensor,
        penalty_table: torch.Tensor | None,
        batch_size: int,
        query_width: int,
        k_pad: int,
        tp_rank: int,
        tp_size: int,
    ) -> bool:
        num_rows = batch_size * query_width
        vocab_offset = tp_rank * local_logits.size(1) if tp_size > 1 else 0
        if penalty_table is not None:
            ops.deepseek_v41_local_penalty_topk_table_bf16_out(
                local_logits,
                vocab_offset,
                k_pad,
                penalty_table,
                entry.slot_b,
                entry.freq_b,
                entry.pres_b,
                entry.rep_b,
                entry.temps,
                batch_size,
                query_width,
                entry.packed_local,
            )
            packed_2d = entry.packed_local
        elif (
            4 <= num_rows <= 384
            and k_pad <= 64
            and local_logits.size(1) <= 16384
            and local_logits.size(1) > k_pad
            and hasattr(ops, "deepseek_v41_local_penalty_topk_bf16")
        ):
            # Dispatches to read-only local_penalty_topk_bf16_radix256_kernel (4-5x faster than legacy topk).
            packed_rad = ops.deepseek_v41_local_penalty_topk_bf16(
                local_logits,
                vocab_offset,
                k_pad,
                None,
                None,
                None,
                None,
                None,
                None,
                entry.temps,
            )
            packed_2d = packed_rad.view(num_rows, k_pad * 2)
        else:
            ops.deepseek_v41_local_topk_temp_bf16_out(
                local_logits, vocab_offset, k_pad, entry.temps, entry.packed_local
            )
            packed_2d = entry.packed_local
        if tp_size == 1:
            gathered_4d = packed_2d.view(1, num_rows, k_pad, 2)
        else:
            gathered_raw = distributed.try_ipc_allgather(
                packed_2d, output=entry.gathered_ws, world_size=tp_size
            )
            if gathered_raw is None:
                return False
            gathered_4d = gathered_raw.view(tp_size, num_rows, k_pad, 2)
        ops.deepseek_v41_merge_topk_topp_sample_philox_out(
            gathered_4d,
            entry.top_k,
            entry.top_p,
            entry.ds_m,
            entry.rng_meta,
            entry.out_sample_tokens,
            entry.out_sparse_ids,
            entry.out_sparse_probs,
        )
        ops.deepseek_v41_sparse_tree_2b_rejection_verify_philox_out(
            entry.draft_ids,
            entry.out_sparse_ids.view(batch_size, query_width, k_pad),
            entry.out_sparse_probs.view(batch_size, query_width, k_pad),
            entry.positions,
            entry.ds_b,
            entry.rng_meta,
            entry.out_verify_tokens,
            entry.out_bwin,
        )
        return True

    def run(
        self,
        local_logits: torch.Tensor,
        draft_ids: torch.Tensor,
        positions: torch.Tensor,
        sp: object,
        batch_size: int,
        query_width: int,
        max_top_k: int,
        tp_rank: int,
        tp_size: int,
        penalty_table: torch.Tensor | None,
    ) -> _SvgResult | None:
        device = local_logits.device
        if (
            device.type != "musa"
            or not hasattr(torch, "musa")
            or not hasattr(torch.musa, "MUSAGraph")
            or not (1 <= batch_size <= _MAX_SVG_BATCH)
            or query_width != _SVG_QUERY_WIDTH
            or not (1 <= max_top_k <= _MAX_SMALL_TOP_K)
            or local_logits.dtype != torch.bfloat16
            or not local_logits.is_contiguous()
            or draft_ids.ndim != 2
            or tuple(draft_ids.shape) != (batch_size, query_width - 1)
            or draft_ids.dtype != torch.int64
            or positions.numel() != batch_size * query_width
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            return None
        k_pad = min(_MAX_SMALL_TOP_K, (max_top_k + 1) & ~1)
        if tp_size * k_pad > _MAX_GATHERED_TOP_K:
            return None
        top_k = _opt_tensor(sp, "top_k")
        top_p = _opt_tensor(sp, "top_p")
        temps = _opt_tensor(sp, "temperatures")
        do_sample = _opt_tensor(sp, "do_sample")
        freq = _opt_tensor(sp, "frequency_penalties")
        pres = _opt_tensor(sp, "presence_penalties")
        rep = _opt_tensor(sp, "repetition_penalties")
        slot_ids = _opt_tensor(sp, "penalty_slot_ids")
        init_mask = _opt_tensor(sp, "penalty_init_mask")
        if any(
            not _ok_device(t, device) for t in (top_k, top_p, temps, do_sample, freq, pres, rep, slot_ids, init_mask)
        ):
            return None
        if slot_ids is not None and (
            penalty_table is None
            or penalty_table.ndim != 2
            or penalty_table.size(1) != local_logits.size(1)
            or penalty_table.dtype != torch.int16
            or not penalty_table.is_contiguous()
            or penalty_table.device != device
            or slot_ids.numel() < batch_size
            or slot_ids.dtype != torch.int32
        ):
            return None

        seed = self.ensure_seed(device, tp_rank, tp_size)
        pos_i32 = 1 if positions.dtype == torch.int32 else 0
        pen_ptr = penalty_table.data_ptr() if penalty_table is not None else 0
        all_cpu = all(
            t is None or t.device.type == "cpu" for t in (top_k, top_p, temps, do_sample, freq, pres, rep, slot_ids)
        )
        svg_bucket = batch_size
        bucket_logits = local_logits
        for cand in _SVG_BATCH_BUCKETS:
            if batch_size <= cand:
                svg_bucket = cand
                break
        if svg_bucket > batch_size:
            need_bytes = (
                local_logits.storage_offset() + svg_bucket * query_width * local_logits.size(1)
            ) * local_logits.element_size()
            if local_logits.untyped_storage().nbytes() >= need_bytes:
                bucket_logits = torch.as_strided(
                    local_logits,
                    (svg_bucket * query_width, local_logits.size(1)),
                    (local_logits.size(1), 1),
                    local_logits.storage_offset(),
                )
            else:
                svg_bucket = batch_size
        key: _SvgKey = (svg_bucket, query_width, k_pad, bucket_logits.data_ptr(), pos_i32, pen_ptr)
        entry = self._entries.get(key)
        if entry is None:
            if len(self._entries) >= _MAX_SVG_ENTRIES:
                return None
            entry = self._allocate_entry(bucket_logits, svg_bucket, query_width, k_pad, tp_size, pos_i32)
            self._entries[key] = entry
        else:
            self._entries.move_to_end(key)

        step = self.next_step()
        pen_max_slots = penalty_table.size(0) if penalty_table is not None else 0
        if all_cpu:
            if len(self._param_scratch) < entry.param_bytes:
                self._param_scratch = bytearray(entry.param_bytes)
            _pack_params_into_buffer(
                self._param_scratch,
                entry.param_offsets,
                top_k,
                top_p,
                temps,
                do_sample,
                freq,
                pres,
                rep,
                slot_ids,
                batch_size,
                query_width,
                k_pad,
                pen_max_slots,
                seed,
                step,
                bucket_batch=svg_bucket,
            )
            slot = self._param_seq & (_RING_SLOTS - 1)
            self._param_seq += 1
            prev_ev = self._param_events[slot]
            prev_dev = self._param_event_devices[slot]
            if prev_ev is not None:
                prev_ev.synchronize()
            self._param_events[slot] = None
            self._param_event_devices[slot] = None
            pin_buf = self._param_pin_ring[slot]
            if pin_buf is None or pin_buf.numel() < entry.param_bytes:
                pin_buf = torch.empty((max(2048, entry.param_bytes),), dtype=torch.uint8, device="cpu", pin_memory=True)
                self._param_pin_ring[slot] = pin_buf
            ev = prev_ev if (prev_ev is not None and prev_dev == device) else _new_device_event(device)
            pin_view = pin_buf.narrow(0, 0, entry.param_bytes)
            pin_view.copy_(torch.frombuffer(self._param_scratch, dtype=torch.uint8, count=entry.param_bytes))
            dma_enqueued = False
            try:
                entry.param_blob.copy_(pin_view, non_blocking=True)
                dma_enqueued = True
            finally:
                if dma_enqueued:
                    _record_device_event(ev, device)
                    self._param_events[slot] = ev
                    self._param_event_devices[slot] = device
        else:
            slot_ids_arg = _to_device_nonblocking(slot_ids, device)
            if slot_ids_arg is not None and svg_bucket > batch_size:
                if (
                    self._padded_slot_buf is None
                    or self._padded_slot_buf.device != device
                    or self._padded_slot_buf.numel() < svg_bucket
                ):
                    self._padded_slot_buf = torch.full(
                        (max(_MAX_SVG_BATCH, svg_bucket),), -1, dtype=torch.int32, device=device
                    )
                slot_pad = self._padded_slot_buf.narrow(0, 0, svg_bucket)
                slot_pad.narrow(0, 0, batch_size).copy_(slot_ids_arg.narrow(0, 0, batch_size), non_blocking=True)
                slot_pad.narrow(0, batch_size, svg_bucket - batch_size).fill_(-1)
                slot_ids_arg = slot_pad
            ops.deepseek_v41_sample_verify_pack_params(
                _to_device_nonblocking(top_k, device),
                _to_device_nonblocking(top_p, device),
                _to_device_nonblocking(temps, device),
                _to_device_nonblocking(do_sample, device),
                _to_device_nonblocking(freq, device),
                _to_device_nonblocking(pres, device),
                _to_device_nonblocking(rep, device),
                slot_ids_arg,
                svg_bucket,
                query_width,
                k_pad,
                pen_max_slots,
                seed & 0xFFFFFFFF,
                (seed >> 32) & 0xFFFFFFFF,
                step & 0xFFFFFFFF,
                (step >> 32) & 0xFFFFFFFF,
                0,
                entry.top_k,
                entry.top_p,
                entry.temps,
                entry.rng_meta,
                entry.ds_m,
                entry.ds_b,
                entry.freq_b,
                entry.pres_b,
                entry.rep_b,
                entry.slot_b,
            )
        draft_c = draft_ids if draft_ids.is_contiguous() else draft_ids.contiguous()
        entry.draft_ids[:batch_size].copy_(draft_c, non_blocking=draft_c.device != device)
        pos_c = positions if positions.is_contiguous() else positions.contiguous()
        entry.positions[: batch_size * query_width].copy_(pos_c, non_blocking=pos_c.device != device)

        if entry.graph is None:
            try:
                captured = self._capture(
                    entry, bucket_logits, penalty_table, svg_bucket, query_width, k_pad, tp_rank, tp_size
                )
            except BaseException:
                self._entries.pop(key, None)
                raise
            if not captured:
                self._entries.pop(key, None)
                return None

        entry.graph.replay()
        if svg_bucket == batch_size:
            return _SvgResult(entry.out_verify_tokens, entry.out_bwin, entry.slot_b)
        return _SvgResult(
            entry.out_verify_tokens[:batch_size],
            entry.out_bwin[:batch_size],
            entry.slot_b[:batch_size],
        )

    def _capture(
        self,
        entry: _SvgEntry,
        local_logits: torch.Tensor,
        penalty_table: torch.Tensor | None,
        batch_size: int,
        query_width: int,
        k_pad: int,
        tp_rank: int,
        tp_size: int,
    ) -> bool:
        import xllm_runtime

        device = local_logits.device
        dev_idx = device.index if device.index is not None else torch.musa.current_device()
        caller = torch.musa.current_stream(device)
        saved_logits = local_logits.clone()
        caller.synchronize()
        if self._capture_stream is None:
            self._capture_stream = torch.musa.Stream(device=device)
        if self._pool is None:
            self._pool = torch.musa.graph_pool_handle()
        cap_stream = self._capture_stream
        ok = True
        with torch.musa.device(device), torch.musa.stream(cap_stream), xllm_runtime.DeviceCaptureGuard(dev_idx):
            try:
                local_logits.copy_(saved_logits)
                if not self._run_body(
                    entry, local_logits, penalty_table, batch_size, query_width, k_pad, tp_rank, tp_size
                ):
                    ok = False
                cap_stream.synchronize()
                if ok:
                    local_logits.copy_(saved_logits)
                    cap_stream.synchronize()
                    graph = torch.musa.MUSAGraph()
                    with torch.musa.graph(graph, pool=self._pool, stream=cap_stream, capture_error_mode="thread_local"):
                        ok = self._run_body(
                            entry, local_logits, penalty_table, batch_size, query_width, k_pad, tp_rank, tp_size
                        )
                    cap_stream.synchronize()
                    if ok:
                        finalize_fn = getattr(xllm_runtime, "finalize_dsv41_custom_allreduce_graphs", None)
                        if callable(finalize_fn):
                            finalize_fn()
                        entry.graph = graph
            finally:
                local_logits.copy_(saved_logits)
                cap_stream.synchronize()
        if ok and tp_rank == 0:
            logger.info(
                f"DSV4.1 sample verify graph captured: batch={batch_size} q={query_width} k_pad={k_pad} "
                f"world={tp_size} pen_tbl={int(penalty_table is not None)} entries={len(self._entries)}"
            )
        return ok


class DeepseekV41SampleVerifyRunner:
    """Runs DSV4.1 speculative verification and cache commit inside Python forward."""

    def __init__(self) -> None:
        self._svg = _SampleVerifyGraphCache()
        self._penalty_table: torch.Tensor | None = None
        self._next_tokens_pin_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._branch_wins_pin_ring: list[torch.Tensor | None] = [None] * _RING_SLOTS
        self._d2h_events: list[object | None] = [None] * _RING_SLOTS
        self._d2h_event_devices: list[torch.device | None] = [None] * _RING_SLOTS
        self._d2h_seq = 0
        self._logged_markers: dict[str, int] = {}
        self._eager_rng_step = 0
        self._greedy_out_cache: dict[tuple[int, int, torch.dtype, torch.device], tuple[torch.Tensor, torch.Tensor]] = {}

    def _next_eager_step(self) -> int:
        self._eager_rng_step += 1
        return self._eager_rng_step

    def reset(self) -> None:
        """Reset captured SVG graphs while retaining `_penalty_table`.

        Master owns request slot IDs and reinitializes reused slots explicitly via
        `penalty_init_mask`, so keeping the table avoids dropping active request counts.
        """
        for ev in self._d2h_events:
            if ev is not None and hasattr(ev, "synchronize"):
                ev.synchronize()
        self._d2h_events = [None] * _RING_SLOTS
        self._d2h_event_devices = [None] * _RING_SLOTS
        self._greedy_out_cache.clear()
        self._svg.reset()

    def _log_limited(self, key: str, msg: str, tp_rank: int, limit: int = 4) -> None:
        if tp_rank != 0:
            return
        count = self._logged_markers.get(key, 0)
        if count < limit:
            self._logged_markers[key] = count + 1
            logger.info(msg)

    def _prepare_penalty_table(
        self,
        sp: object,
        batch_size: int,
        vocab_local: int,
        vocab_offset: int,
        device: torch.device,
        *,
        need_slot_ids_dev: bool = True,
    ) -> torch.Tensor | None:
        if (
            self._penalty_table is None
            or self._penalty_table.size(1) != vocab_local
            or self._penalty_table.device != device
        ):
            if self._penalty_table is not None:
                self._svg.reset()
            self._penalty_table = torch.zeros(
                (_PENALTY_TABLE_MAX_SLOTS, vocab_local), dtype=torch.int16, device=device
            )
            logger.info(
                f"DSV4.1 penalty table allocated: slots={_PENALTY_TABLE_MAX_SLOTS} "
                f"v_local={vocab_local} bytes={_PENALTY_TABLE_MAX_SLOTS * vocab_local * 2}"
            )
        slot_ids = _opt_tensor(sp, "penalty_slot_ids")
        if slot_ids is None or slot_ids.numel() < batch_size:
            return None
        slot_slice = slot_ids.narrow(0, 0, batch_size)
        if slot_slice.device.type == "cpu":
            slot_list = slot_slice.tolist()
            min_slot = min(slot_list)
            max_slot = max(slot_list)
            if min_slot < 0 or max_slot >= _PENALTY_TABLE_MAX_SLOTS:
                raise ValueError(
                    f"DSV4.1 penalty slot_id out of range [{min_slot}, {max_slot}] "
                    f"for max_slots={_PENALTY_TABLE_MAX_SLOTS}"
                )
        init_mask = _opt_tensor(sp, "penalty_init_mask")
        needs_init = False
        if init_mask is not None:
            if init_mask.numel() < batch_size or init_mask.dtype != torch.uint8:
                raise ValueError(
                    f"DSV4.1 penalty_init_mask must be uint8 with at least {batch_size} elements, "
                    f"got dtype={init_mask.dtype} numel={init_mask.numel()}"
                )
            init_slice = init_mask.narrow(0, 0, batch_size)
            needs_init = True if init_slice.device.type != "cpu" else any(init_slice.tolist())
        if not needs_init:
            if not need_slot_ids_dev:
                return None
            return slot_slice.to(device=device, dtype=torch.int32, non_blocking=True).contiguous()
        slot_ids_dev = slot_slice.to(device=device, dtype=torch.int32, non_blocking=True).contiguous()
        assert init_mask is not None
        init_mask_dev = init_mask.narrow(0, 0, batch_size).to(device=device, non_blocking=True).contiguous()
        u_ids = _opt_tensor(sp, "unique_token_ids")
        u_cnts = _opt_tensor(sp, "unique_token_counts")
        u_lens = _opt_tensor(sp, "unique_token_ids_lens")
        u_ids_dev = (
            u_ids.to(device=device, non_blocking=True).contiguous()
            if (u_ids is not None and u_ids.numel() > 0)
            else None
        )
        u_cnts_dev = (
            u_cnts.to(device=device, non_blocking=True).contiguous()
            if (u_ids_dev is not None and u_cnts is not None)
            else None
        )
        u_lens_dev = (
            u_lens.to(device=device, non_blocking=True).contiguous()
            if (u_ids_dev is not None and u_lens is not None)
            else None
        )
        ops.deepseek_v41_penalty_table_init_slots(
            self._penalty_table,
            slot_ids_dev,
            init_mask_dev,
            u_ids_dev,
            u_cnts_dev,
            u_lens_dev,
            batch_size,
            vocab_offset,
        )
        return slot_ids_dev

    def _update_penalty_table_accepted(
        self,
        slot_ids_dev: torch.Tensor | None,
        next_tokens_dev: torch.Tensor,
        batch_size: int,
        vocab_offset: int,
    ) -> None:
        if (
            slot_ids_dev is None
            or self._penalty_table is None
            or next_tokens_dev.ndim != 2
            or next_tokens_dev.size(0) != batch_size
            or next_tokens_dev.dtype != torch.int64
        ):
            return
        ops.deepseek_v41_penalty_table_update_accepted(
            self._penalty_table,
            slot_ids_dev,
            next_tokens_dev.contiguous(),
            batch_size,
            next_tokens_dev.size(1),
            vocab_offset,
        )

    def _enqueue_outputs_d2h(
        self,
        next_tokens_dev: torch.Tensor,
        branch_wins_dev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, object | None]:
        """Copy verify outputs into the next pinned ring slot.

        Returned CPU tensors are single-step borrowed views into the ring;
        callers must finish consuming them before the ring wraps (serialized
        under synchronous verify execution and `!enable_schedule_overlap()`).
        """
        if next_tokens_dev.device.type != "musa":
            return next_tokens_dev.cpu(), (None if branch_wins_dev is None else branch_wins_dev.cpu()), None
        device = next_tokens_dev.device
        slot = self._d2h_seq & (_RING_SLOTS - 1)
        self._d2h_seq += 1
        prev_ev = self._d2h_events[slot]
        prev_dev = self._d2h_event_devices[slot]
        if prev_ev is not None:
            prev_ev.synchronize()
        self._d2h_events[slot] = None
        self._d2h_event_devices[slot] = None
        # Allocate pinned buffers and target-device Event before emitting any
        # non_blocking D2H copy so an exception cannot leave DMA untracked.
        next_elems = next_tokens_dev.numel()
        next_buf = self._next_tokens_pin_ring[slot]
        if next_buf is None or next_buf.numel() < next_elems:
            next_buf = torch.empty((max(256, next_elems),), dtype=torch.int64, device="cpu", pin_memory=True)
            self._next_tokens_pin_ring[slot] = next_buf
        win_buf: torch.Tensor | None = None
        win_elems = 0
        if branch_wins_dev is not None:
            win_elems = branch_wins_dev.numel()
            win_buf = self._branch_wins_pin_ring[slot]
            if win_buf is None or win_buf.numel() < win_elems:
                win_buf = torch.empty((max(64, win_elems),), dtype=torch.int64, device="cpu", pin_memory=True)
                self._branch_wins_pin_ring[slot] = win_buf
        ev = prev_ev if (prev_ev is not None and prev_dev == device) else _new_device_event(device)
        next_pin_view = next_buf.narrow(0, 0, next_elems).view(next_tokens_dev.shape)
        win_pin_view: torch.Tensor | None = (
            win_buf.narrow(0, 0, win_elems).view(branch_wins_dev.shape)
            if (win_buf is not None and branch_wins_dev is not None)
            else None
        )
        dma_enqueued = False
        try:
            next_pin_view.copy_(next_tokens_dev, non_blocking=True)
            dma_enqueued = True
            if win_pin_view is not None and branch_wins_dev is not None:
                win_pin_view.copy_(branch_wins_dev, non_blocking=True)
        finally:
            if dma_enqueued:
                _record_device_event(ev, device)
                self._d2h_events[slot] = ev
                self._d2h_event_devices[slot] = device
        return next_pin_view, win_pin_view, ev

    def _finalize_and_pack_output(
        self,
        model: _SampleVerifyTargetModel,
        state: DeepseekV41AttentionStep,
        hidden: torch.Tensor,
        aux_hidden: torch.Tensor,
        next_tokens_cpu: torch.Tensor,
        branch_wins_cpu: torch.Tensor | None,
        branch_wins_dev: torch.Tensor | None,
        embeddings: torch.Tensor | None,
        out_logprobs: torch.Tensor | None,
        out_top_logprobs: torch.Tensor | None,
        out_top_tokens: torch.Tensor | None,
        *,
        is_tree_mode: bool,
        deferred_emb_copy: bool,
        query_width: int,
    ) -> V2ModelOutput:
        if is_tree_mode and branch_wins_cpu is not None and branch_wins_dev is not None:
            if not state.is_graph_warmup and deferred_emb_copy and embeddings is not None:
                if any(int(val) >= 2 for val in branch_wins_cpu.tolist()):
                    if not embeddings.is_contiguous():
                        embeddings = embeddings.contiguous()
                    ops.deepseek_v41_apply_tree_2b_emb_copy(embeddings, branch_wins_dev, query_width)
            if state.tree is not None:
                model.finish_dsv41_tree_verify(state.tree.journal.request_ids, next_tokens_cpu, branch_wins_cpu)
        elif not state.is_graph_warmup and state.verify is not None:
            model.finish_target_verify(state.verify.request_ids, next_tokens_cpu)
        return V2ModelOutput(
            hidden_states=hidden,
            aux_hidden_states=aux_hidden,
            # Single-step borrowed pinned view; valid until next verify step wraps the ring.
            verified_next_tokens=next_tokens_cpu,
            verified_embeddings=embeddings,
            verified_logprobs=out_logprobs,
            verified_top_logprobs=out_top_logprobs,
            verified_top_tokens=out_top_tokens,
        )

    def _copy_outputs_to_cpu(
        self,
        next_tokens_dev: torch.Tensor,
        branch_wins_dev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        next_cpu, win_cpu, ev = self._enqueue_outputs_d2h(next_tokens_dev, branch_wins_dev)
        if ev is not None:
            ev.synchronize()
        return next_cpu, win_cpu

    def try_verify(
        self,
        model: _SampleVerifyTargetModel,
        raw_output: object,
        positions: torch.Tensor,
        state: DeepseekV41AttentionStep | None,
        *,
        is_graph_output: bool = False,
    ) -> V2ModelOutput | None:
        if state is None or not state.is_spec_verify or state.sampling is None:
            return None
        sampling_input = state.sampling
        draft_ids = _opt_tensor(sampling_input, "verify_draft_token_ids")
        if draft_ids is None or draft_ids.ndim != 2:
            return None
        sp = getattr(sampling_input, "parameters", None)
        if sp is None:
            return None
        batch_size = int(draft_ids.size(0))
        num_spec = int(draft_ids.size(1))
        query_width = num_spec + 1
        if batch_size <= 0 or state.query_lengths != (query_width,) * batch_size:
            return None
        total_rows = batch_size * query_width
        if (
            draft_ids.dtype != torch.int64
            or positions.numel() != total_rows
            or positions.dtype not in (torch.int32, torch.int64)
        ):
            return None
        verify_tree = bool(getattr(sampling_input, "verify_tree", False))
        if verify_tree != (state.tree is not None):
            raise RuntimeError(
                f"dsv41_tree_verify mismatch: verify_tree={verify_tree} state.tree={state.tree is not None}"
            )
        is_tree_mode = verify_tree

        hidden: torch.Tensor | None = None
        aux_hidden: torch.Tensor | None = None
        precomp_greedy: torch.Tensor | None = None
        precomp_local: torch.Tensor | None = None
        if isinstance(raw_output, V2ModelOutput):
            hidden = raw_output.hidden_states
            aux_hidden = raw_output.aux_hidden_states
            precomp_greedy = raw_output.precomputed_greedy_tokens
            precomp_local = raw_output.precomputed_local_logits
        elif isinstance(raw_output, tuple) and len(raw_output) == 2:
            hidden, aux_hidden = raw_output
        else:
            return None
        if hidden is None or aux_hidden is None or aux_hidden.ndim != 2 or aux_hidden.size(0) != total_rows:
            return None

        tp_rank = int(getattr(model.cfg, "tp_rank", 0))
        tp_size = int(getattr(model.cfg, "tp_size", 1))
        device = hidden.device

        sampling_mode = int(getattr(sp, "sampling_mode", _SAMPLING_MODE_GREEDY))
        logprobs = bool(getattr(sp, "logprobs", False))
        use_beam_search = bool(getattr(sp, "use_beam_search", False))
        is_embeddings = bool(getattr(sp, "is_embeddings", False))
        all_valid_small_topk = bool(getattr(sp, "all_valid_small_topk", False))
        max_top_k = int(getattr(sp, "max_top_k", -1))
        top_k = _opt_tensor(sp, "top_k")
        top_p = _opt_tensor(sp, "top_p")
        temperatures = _opt_tensor(sp, "temperatures")
        do_sample = _opt_tensor(sp, "do_sample")
        freq = _opt_tensor(sp, "frequency_penalties")
        pres = _opt_tensor(sp, "presence_penalties")
        rep = _opt_tensor(sp, "repetition_penalties")
        u_ids = _opt_tensor(sp, "unique_token_ids")
        u_cnts = _opt_tensor(sp, "unique_token_counts")
        u_lens = _opt_tensor(sp, "unique_token_ids_lens")
        slot_ids = _opt_tensor(sp, "penalty_slot_ids")
        init_mask = _opt_tensor(sp, "penalty_init_mask")
        filter_mask = _opt_tensor(sp, "filter_mask")
        filter_bitmask = _opt_tensor(sp, "filter_bitmask")
        logprob_token_ids = _opt_tensor(sp, "logprob_token_ids")

        use_gpu_penalty_table = (
            slot_ids is not None
            and _ok_device(slot_ids, device)
            and slot_ids.numel() >= batch_size
            and slot_ids.dtype == torch.int32
            and _ok_device(init_mask, device)
            and _ok_device(freq, device)
            and _ok_device(pres, device)
            and _ok_device(rep, device)
        )
        no_penalties = u_ids is None and freq is None and pres is None and rep is None
        unsupported_common = (
            use_beam_search or is_embeddings or filter_mask is not None or filter_bitmask is not None
        )
        if unsupported_common or (sampling_mode != _SAMPLING_MODE_GREEDY and logprob_token_ids is not None):
            if slot_ids is not None:
                raise RuntimeError(
                    "V41_PENALTY_TABLE_GATE_MISMATCH: penalty_slot_ids set with unsupported sampling constraint"
                )
            return None

        next_tokens_dev: torch.Tensor | None = None
        branch_wins_dev: torch.Tensor | None = None
        embeddings: torch.Tensor | None = None
        out_logprobs: torch.Tensor | None = None
        out_top_logprobs: torch.Tensor | None = None
        out_top_tokens: torch.Tensor | None = None
        slot_ids_dev: torch.Tensor | None = None
        deferred_emb_copy = False
        vocab_offset = 0

        if sampling_mode != _SAMPLING_MODE_GREEDY:
            small_topk_ok = (
                not logprobs
                and all_valid_small_topk
                and 1 <= max_top_k <= _MAX_SMALL_TOP_K
                and top_k is not None
                and do_sample is not None
                and all(_ok_device(t, device) for t in (top_k, top_p, temperatures, do_sample))
            )
            if not small_topk_ok:
                if slot_ids is not None:
                    raise RuntimeError(
                        f"V41_PENALTY_TABLE_GATE_MISMATCH: max_top_k={max_top_k} "
                        f"all_valid_small_topk={all_valid_small_topk} logprobs={logprobs}"
                    )
                return None

            if slot_ids is not None and not use_gpu_penalty_table:
                raise RuntimeError(
                    "V41_PENALTY_TABLE_GATE_MISMATCH: penalty_slot_ids set but GPU penalty table gate failed"
                )

            if no_penalties or use_gpu_penalty_table:
                if precomp_local is not None and precomp_local.ndim == 2 and precomp_local.size(0) == total_rows:
                    is_static_local = is_graph_output and precomp_local.is_contiguous()
                    local_logits = precomp_local if is_static_local else precomp_local.contiguous()
                else:
                    local_logits = model.project_local_lm_head(hidden).contiguous()
                    is_static_local = False
                k_pad = min(_MAX_SMALL_TOP_K, (max_top_k + 1) & ~1)
                eager_supported = (
                    query_width == _SVG_QUERY_WIDTH
                    and tp_size * k_pad <= _MAX_GATHERED_TOP_K
                    and local_logits.dtype == torch.bfloat16
                    and device.type in ("musa", "cpu")
                )
                if not eager_supported:
                    if slot_ids is not None:
                        raise RuntimeError(
                            f"V41_PENALTY_TABLE_GATE_MISMATCH: unsupported eager verify "
                            f"(q={query_width} world={tp_size} k_pad={k_pad} "
                            f"dtype={local_logits.dtype} device={device})"
                        )
                    return None
                vocab_local = int(local_logits.size(1))
                vocab_offset = tp_rank * vocab_local if tp_size > 1 else 0
                try_svg = is_static_local and not state.is_graph_warmup
                if use_gpu_penalty_table:
                    slot_ids_dev = self._prepare_penalty_table(
                        sp, batch_size, vocab_local, vocab_offset, device, need_slot_ids_dev=not try_svg
                    )
                svg_out = None
                if try_svg:
                    svg_out = self._svg.run(
                        local_logits,
                        draft_ids,
                        positions,
                        sp,
                        batch_size,
                        query_width,
                        max_top_k,
                        tp_rank,
                        tp_size,
                        self._penalty_table if use_gpu_penalty_table else None,
                    )
                if svg_out is not None:
                    next_tokens_dev = svg_out.next_tokens
                    if is_tree_mode:
                        branch_wins_dev = svg_out.branch_b_wins
                    if use_gpu_penalty_table:
                        slot_ids_dev = svg_out.slot_ids_dev
                    # Kick off async D2H immediately after SVG replay so host waits
                    # on D2H completion while GPU finishes embedding preslice + penalty update.
                    next_tokens_cpu, branch_wins_cpu, d2h_event = self._enqueue_outputs_d2h(
                        next_tokens_dev, branch_wins_dev
                    )
                    d2h_synced = False
                    try:
                        embeddings = _preslice_tp8_verify_embeddings(
                            aux_hidden,
                            batch_size,
                            query_width,
                            tp_rank,
                            tp_size,
                            clone_fallback=False,
                            allow_preslice=is_tree_mode,
                        )
                        if not embeddings.is_contiguous():
                            embeddings = embeddings.contiguous()
                        deferred_emb_copy = is_tree_mode
                        self._update_penalty_table_accepted(slot_ids_dev, next_tokens_dev, batch_size, vocab_offset)
                        if d2h_event is not None:
                            d2h_synced = True
                            d2h_event.synchronize()
                    finally:
                        if not d2h_synced and d2h_event is not None:
                            d2h_event.synchronize()
                    self._log_limited(
                        "svg",
                        f"DSV4.1 sample verify graph active: batch={batch_size} q={query_width} "
                        f"max_k={max_top_k} pen_tbl={int(use_gpu_penalty_table)} tree={int(is_tree_mode)}",
                        tp_rank,
                    )
                    return self._finalize_and_pack_output(
                        model,
                        state,
                        hidden,
                        aux_hidden,
                        next_tokens_cpu,
                        branch_wins_cpu,
                        branch_wins_dev,
                        embeddings,
                        out_logprobs,
                        out_top_logprobs,
                        out_top_tokens,
                        is_tree_mode=is_tree_mode,
                        deferred_emb_copy=deferred_emb_copy,
                        query_width=query_width,
                    )
                else:
                    if use_gpu_penalty_table and slot_ids_dev is None and slot_ids is not None:
                        slot_ids_dev = (
                            slot_ids.narrow(0, 0, batch_size)
                            .to(device=device, dtype=torch.int32, non_blocking=True)
                            .contiguous()
                        )
                    if use_gpu_penalty_table and self._penalty_table is not None and slot_ids_dev is not None:
                        packed = torch.empty((total_rows, k_pad * 2), dtype=torch.int32, device=device)
                        ops.deepseek_v41_local_penalty_topk_table_bf16_out(
                            local_logits,
                            vocab_offset,
                            k_pad,
                            self._penalty_table,
                            slot_ids_dev,
                            _to_device_f32_batch(freq, batch_size, device),
                            _to_device_f32_batch(pres, batch_size, device),
                            _to_device_f32_batch(rep, batch_size, device),
                            _repeat_rows(temperatures, query_width, device),
                            batch_size,
                            query_width,
                            packed,
                        )
                    else:
                        packed = ops.deepseek_v41_local_penalty_topk_bf16(
                            local_logits,
                            vocab_offset,
                            k_pad,
                            None,
                            None,
                            None,
                            None,
                            None,
                            None,
                            _repeat_rows(temperatures, query_width, device),
                        )
                    if tp_size == 1:
                        gathered = packed.view(1, total_rows, k_pad, 2)
                    else:
                        packed_2d = packed.view(total_rows, k_pad * 2)
                        gathered_raw = distributed.try_ipc_allgather(packed_2d, world_size=tp_size)
                        if gathered_raw is None:
                            gathered_raw = distributed.tp_all_gather(packed_2d, dim=0, world_size=tp_size)
                        gathered = gathered_raw.view(tp_size, total_rows, k_pad, 2)
                    seed = self._svg.ensure_seed(device, tp_rank, tp_size) ^ self._next_eager_step()
                    _, sparse_ids, sparse_probs = ops.deepseek_v41_merge_topk_topp_sample(
                        gathered,
                        _repeat_rows(top_k, query_width, device),
                        _repeat_rows(top_p, query_width, device),
                        _repeat_rows(do_sample, query_width, device),
                        None,
                        _u64_to_i64(seed),
                    )
                    embeddings = _preslice_tp8_verify_embeddings(
                        aux_hidden,
                        batch_size,
                        query_width,
                        tp_rank,
                        tp_size,
                        clone_fallback=True,
                        allow_preslice=is_tree_mode,
                    )
                    bwin = torch.zeros((batch_size,), dtype=torch.int64, device=device)
                    draft_ids_c = draft_ids.contiguous()
                    positions_c = positions.contiguous()
                    next_tokens_dev = ops.deepseek_v41_sparse_tree_2b_rejection_verify(
                        draft_ids_c,
                        sparse_ids.view(batch_size, query_width, k_pad),
                        sparse_probs.view(batch_size, query_width, k_pad),
                        positions_c,
                        do_sample.to(device=device, non_blocking=True),
                        None,
                        None,
                        bwin,
                        embeddings,
                        0,
                        _u64_to_i64(seed ^ EAGER_SEED_MIX),
                    )
                    if is_tree_mode:
                        branch_wins_dev = bwin
            else:
                if any(not _ok_device(t, device) for t in (u_ids, u_cnts, u_lens, freq, pres, rep)):
                    return None
                if is_tree_mode and query_width != _SVG_QUERY_WIDTH:
                    return None
                fast_out = model.project_fast_topk_sample(
                    hidden,
                    max_top_k,
                    _to_device_contiguous(u_ids, device),
                    _to_device_contiguous(u_cnts, device),
                    _to_device_contiguous(u_lens, device),
                    _to_device_contiguous(freq, device),
                    _to_device_contiguous(pres, device),
                    _to_device_contiguous(rep, device),
                    _to_device_contiguous(temperatures, device),
                    _to_device_contiguous(top_k, device),
                    _to_device_contiguous(top_p, device),
                    _to_device_contiguous(do_sample, device),
                )
                if fast_out is None:
                    return None
                sample_tokens, sparse_ids, sparse_probs = fast_out
                sparse_k = int(sparse_ids.size(-1))
                sparse_ids_3d = sparse_ids.view(batch_size, query_width, sparse_k)
                sparse_probs_3d = sparse_probs.view(batch_size, query_width, sparse_k)
                if is_tree_mode:
                    embeddings = _preslice_tp8_verify_embeddings(
                        aux_hidden, batch_size, query_width, tp_rank, tp_size
                    )
                    bwin = torch.zeros((batch_size,), dtype=torch.int64, device=device)
                    seed = self._svg.ensure_seed(device, tp_rank, tp_size) ^ self._next_eager_step()
                    draft_ids_c = draft_ids.contiguous()
                    positions_c = positions.contiguous()
                    next_tokens_dev = ops.deepseek_v41_sparse_tree_2b_rejection_verify(
                        draft_ids_c,
                        sparse_ids_3d,
                        sparse_probs_3d,
                        positions_c,
                        do_sample.to(device=device, non_blocking=True),
                        None,
                        None,
                        bwin,
                        embeddings,
                        0,
                        _u64_to_i64(seed),
                    )
                    branch_wins_dev = bwin
                else:
                    bonus_tokens = sample_tokens.view(batch_size, query_width).select(1, num_spec)
                    u_acc = torch.rand((batch_size, num_spec), dtype=torch.float32, device=device)
                    u_rec = torch.rand((batch_size, num_spec), dtype=torch.float32, device=device)
                    next_tokens_dev = ops.deepseek_v41_sparse_rejection_verify(
                        draft_ids,
                        sparse_ids_3d,
                        sparse_probs_3d,
                        bonus_tokens,
                        do_sample.to(device=device, non_blocking=True),
                        u_acc,
                        u_rec,
                    )
                    embeddings = aux_hidden.view(batch_size, query_width, aux_hidden.size(-1))
        else:
            if not no_penalties:
                return None
            if is_tree_mode:
                logits_full: torch.Tensor | None = None
                if not logprobs and precomp_greedy is not None and precomp_greedy.numel() == total_rows:
                    greedy_tokens = precomp_greedy.reshape(batch_size, query_width)
                elif not logprobs:
                    proj = model.project_greedy_tokens(hidden)
                    if proj is None:
                        proj = model.compute_logits(hidden, None).argmax(dim=-1).to(torch.int64)
                    greedy_tokens = proj.reshape(batch_size, query_width)
                else:
                    logits_full = model.compute_logits(hidden, None, allow_fp8=False)
                    greedy_tokens = logits_full.argmax(dim=-1).to(torch.int64).reshape(batch_size, query_width)
                draft_ids_c = draft_ids if draft_ids.is_contiguous() else draft_ids.contiguous()
                greedy_tokens_c = greedy_tokens if greedy_tokens.is_contiguous() else greedy_tokens.contiguous()
                positions_c = positions if positions.is_contiguous() else positions.contiguous()
                if not logprobs:
                    cache_key = (batch_size, query_width, greedy_tokens_c.dtype, greedy_tokens_c.device)
                    cached_pair = self._greedy_out_cache.get(cache_key)
                    if cached_pair is None:
                        cached_pair = (
                            torch.empty((batch_size, query_width), dtype=greedy_tokens_c.dtype, device=greedy_tokens_c.device),
                            torch.empty((batch_size,), dtype=greedy_tokens_c.dtype, device=greedy_tokens_c.device),
                        )
                        self._greedy_out_cache[cache_key] = cached_pair
                    next_tokens_dev, branch_wins_dev = cached_pair
                    ops.deepseek_v41_tree_2b_greedy_verify(
                        draft_ids_c,
                        greedy_tokens_c,
                        positions_c,
                        next_tokens_dev,
                        branch_wins_dev,
                        None,
                        None,
                    )
                    # Overlap async D2H of verified tokens/branch winners with TP8 embedding preslice.
                    next_tokens_cpu, branch_wins_cpu, d2h_event = self._enqueue_outputs_d2h(
                        next_tokens_dev, branch_wins_dev
                    )
                    d2h_synced = False
                    try:
                        embeddings = _preslice_tp8_verify_embeddings(
                            aux_hidden,
                            batch_size,
                            query_width,
                            tp_rank,
                            tp_size,
                            clone_fallback=False,
                            allow_preslice=True,
                        )
                        if not embeddings.is_contiguous():
                            embeddings = embeddings.contiguous()
                        if d2h_event is not None:
                            d2h_synced = True
                            d2h_event.synchronize()
                    finally:
                        if not d2h_synced and d2h_event is not None:
                            d2h_event.synchronize()
                    return self._finalize_and_pack_output(
                        model,
                        state,
                        hidden,
                        aux_hidden,
                        next_tokens_cpu,
                        branch_wins_cpu,
                        branch_wins_dev,
                        embeddings,
                        out_logprobs,
                        out_top_logprobs,
                        out_top_tokens,
                        is_tree_mode=True,
                        deferred_emb_copy=True,
                        query_width=query_width,
                    )
                next_tokens_dev = torch.empty_like(greedy_tokens_c)
                branch_wins_dev = torch.empty((batch_size,), dtype=greedy_tokens_c.dtype, device=greedy_tokens_c.device)
                target_rows = torch.empty_like(greedy_tokens_c)
                ops.deepseek_v41_tree_2b_greedy_verify(
                    draft_ids_c,
                    greedy_tokens_c,
                    positions_c,
                    next_tokens_dev,
                    branch_wins_dev,
                    None,
                    target_rows,
                )
                flat_rows = target_rows.flatten()
                embeddings = _preslice_tp8_verify_embeddings(
                    aux_hidden, batch_size, query_width, tp_rank, tp_size, flat_rows=flat_rows
                )
                if logits_full is not None:
                    log_probs_full = torch.log_softmax(logits_full, dim=-1, dtype=torch.float32)
                    chosen_lp = log_probs_full.gather(1, greedy_tokens.reshape(-1, 1))
                    out_logprobs = (
                        chosen_lp.index_select(0, flat_rows)
                        .reshape_as(next_tokens_dev)
                        .masked_fill(next_tokens_dev.lt(0), 0.0)
                    )
                    max_top_lp = int(getattr(sp, "max_top_logprobs", 0))
                    if max_top_lp > 0:
                        top_vals, top_idx = log_probs_full.topk(max_top_lp, dim=-1)
                        out_top_logprobs = top_vals.index_select(0, flat_rows).reshape(
                            batch_size, query_width, max_top_lp
                        )
                        out_top_tokens = top_idx.index_select(0, flat_rows).reshape_as(out_top_logprobs)
            else:
                if logprobs:
                    return None
                if precomp_greedy is not None and precomp_greedy.numel() == total_rows:
                    greedy_tokens = precomp_greedy.reshape(batch_size, query_width)
                else:
                    proj = model.project_greedy_tokens(hidden)
                    if proj is None:
                        proj = model.compute_logits(hidden, None).argmax(dim=-1).to(torch.int64)
                    greedy_tokens = proj.reshape(batch_size, query_width)
                next_tokens_dev = _greedy_linear_verify(draft_ids, greedy_tokens)
                embeddings = aux_hidden.view(batch_size, query_width, aux_hidden.size(-1))

        assert next_tokens_dev is not None
        self._update_penalty_table_accepted(slot_ids_dev, next_tokens_dev, batch_size, vocab_offset)
        next_tokens_cpu, branch_wins_cpu = self._copy_outputs_to_cpu(next_tokens_dev, branch_wins_dev)
        return self._finalize_and_pack_output(
            model,
            state,
            hidden,
            aux_hidden,
            next_tokens_cpu,
            branch_wins_cpu,
            branch_wins_dev,
            embeddings,
            out_logprobs,
            out_top_logprobs,
            out_top_tokens,
            is_tree_mode=is_tree_mode,
            deferred_emb_copy=deferred_emb_copy,
            query_width=query_width,
        )
