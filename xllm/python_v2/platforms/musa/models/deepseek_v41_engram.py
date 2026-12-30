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

import ctypes
import os
import sys
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from scripts.logger import logger
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_verify import Dsv41CacheRows, swa_cache_rows
from xllm.python_v2.platforms.musa.models.base import lookup_state_tensor
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import parse_bool_env
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication
from xllm.python_v2.platforms.musa.ops.distributed.communication import tp_all_gather

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

    from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
        DeepseekV41AttentionStep,
    )
    from xllm.python_v2.platforms.musa.models.deepseek_v41 import DeepseekV41Config

_BLOCK = 32
_PROJECTION_ROWS = 512
_IMAGE_SENTINEL = 129264
_LOGGED_ENGRAM_MARKERS: set[str] = set()


def _ue8m0_factors(scale: torch.Tensor) -> torch.Tensor:
    exponent = scale.view(torch.uint8).to(torch.int32)
    # E8M0 zero is 2**-127, an F32 subnormal. Exponent 255 represents NaN.
    bits = torch.where(exponent == 0, 0x00400000, exponent << 23)
    return torch.where(exponent == 255, 0x7FC00000, bits).view(torch.float32)


def _fp8_values(weight: torch.Tensor) -> torch.Tensor:
    return weight.view(torch.float8_e4m3fn).to(torch.float32)


def _require_bytes(value: torch.Tensor, shape: tuple[int, ...], key: str) -> None:
    if value.device.type != "cpu" or value.shape != shape or value.element_size() != 1 or not value.is_contiguous():
        raise ValueError(f"Engram {key} must be contiguous CPU byte storage of shape {shape}")


_LIBC_MADVISE: object | None = None
_LIBC_MADVISE_INIT: bool = False


def _clone_host_hugepage(src: torch.Tensor) -> torch.Tensor:
    """Clone a large CPU table with pre-fault MADV_HUGEPAGE so Linux backs it with 2 MiB THP."""
    global _LIBC_MADVISE, _LIBC_MADVISE_INIT
    if src.device.type != "cpu" or src.nbytes < (2 << 20) or not sys.platform.startswith("linux"):
        return src.clone()
    dst = torch.empty(src.shape, dtype=src.dtype, device="cpu")
    try:
        if not _LIBC_MADVISE_INIT:
            _LIBC_MADVISE_INIT = True
            libc = ctypes.CDLL("libc.so.6")
            fn = libc.madvise
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            fn.restype = ctypes.c_int
            _LIBC_MADVISE = fn
        if _LIBC_MADVISE is not None:
            page = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 4096
            ptr = int(dst.data_ptr())
            aligned = ptr & ~(page - 1)
            rc = _LIBC_MADVISE(ctypes.c_void_p(aligned), int(dst.nbytes) + (ptr - aligned), 14)
            if rc == 0 and "ENGRAM_THP_PREFAULT" not in _LOGGED_ENGRAM_MARKERS:
                _LOGGED_ENGRAM_MARKERS.add("ENGRAM_THP_PREFAULT")
                logger.info(f"V41_PY_ENGRAM_THP_PREFAULT_ACTIVE bytes={dst.nbytes}")
    except Exception:
        pass
    dst.copy_(src)
    return dst


def _weight(state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict], key: str) -> torch.Tensor:
    tensor = lookup_state_tensor(state_dicts, key)
    if tensor is None:
        raise ValueError(f"Missing DSV4.1 Engram checkpoint tensor {key}")
    return tensor


@dataclass(frozen=True, slots=True)
class _HostTable:
    rows: torch.Tensor
    scales: torch.Tensor
    row_start: int

    def gather(self, hashes: torch.Tensor) -> torch.Tensor:
        row_ids = (hashes.to(torch.int64) - self.row_start).flatten()
        values = _fp8_values(self.rows.index_select(0, row_ids)).unflatten(-1, (-1, _BLOCK))
        factors = _ue8m0_factors(self.scales.index_select(0, row_ids))
        return (values * factors.unsqueeze(-1)).to(torch.bfloat16).reshape(hashes.shape[0], -1)


class _EngramInjection(nn.Module):
    def __init__(self, *, projection: torch.Tensor, query_weight: torch.Tensor, key_weight: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("projection", projection, persistent=False)
        self.register_buffer("query_weight", query_weight, persistent=False)
        self.register_buffer("key_weight", key_weight, persistent=False)
        self.register_buffer("local_weight", None, persistent=False)
        self.register_buffer("local_scale", None, persistent=False)
        self.register_buffer("_proj_fp8_t", None, persistent=False)
        self.register_buffer("_proj_col_scale", None, persistent=False)

    @torch.no_grad()
    def enable_fp8_projection(self) -> None:
        if (
            self.projection is None
            or self.projection.numel() == 0
            or self.projection.device.type != "musa"
            or self.projection.dtype != torch.bfloat16
            or (self.projection.size(0) % 16) != 0
            or (self.projection.size(1) % 16) != 0
            or not (
                hasattr(torch.ops, "xllm_ops")
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
            )
        ):
            return
        rows, width = self.projection.shape
        q_rows = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=self.projection.device)
        col_scale = torch.empty((1, rows), dtype=torch.float32, device=self.projection.device)
        for s in range(0, rows, 4096):
            e = min(rows, s + 4096)
            wf = self.projection.narrow(0, s, e - s).float()
            sc = (wf.abs().amax(dim=1, keepdim=True) / 448.0).clamp_min(1.0e-12)
            q_rows.narrow(0, s, e - s).copy_((wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn))
            col_scale.narrow(1, s, e - s).copy_(sc.t())
        self._proj_fp8_t = q_rows.t()
        self._proj_col_scale = col_scale.contiguous()
        # Release BF16 projection after FP8 prepack to save ~314 MB/layer HBM.
        self.projection = torch.empty(0, dtype=self.projection.dtype, device=self.projection.device)

    def forward(self, hidden: torch.Tensor, embedding: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        if self.local_weight is not None and embedding.size(1) == self.local_weight.size(1):
            kv = ops.deepseek_v41_engram_projection(embedding, self.local_weight, self.local_scale)
            reduced: torch.Tensor | None = None
            if kv.device.type == "musa" and kv.dtype == torch.bfloat16 and kv.size(0) <= 384:
                custom_ar = getattr(sys.modules.get("xllm_runtime"), "dsv41_allreduce_tp", None)
                if custom_ar is not None:
                    reduced = custom_ar(kv)
            if reduced is not None:
                kv = reduced
            else:
                communication.tp_all_reduce(kv)
        elif (
            self._proj_fp8_t is not None
            and self._proj_col_scale is not None
            and embedding.device.type == "musa"
            and embedding.dtype == torch.bfloat16
            and embedding.size(0) > 0
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
        ):
            m_rows = embedding.size(0)
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(embedding.contiguous())
            kv = torch._scaled_mm(
                xf,
                self._proj_fp8_t,
                scale_a=xs,
                scale_b=self._proj_col_scale,
                out_dtype=torch.bfloat16,
            )[:m_rows]
            if "ENGRAM_FP8_PROJ" not in _LOGGED_ENGRAM_MARKERS:
                _LOGGED_ENGRAM_MARKERS.add("ENGRAM_FP8_PROJ")
                logger.info(f"V41_PY_ENGRAM_FP8_PROJ_ACTIVE rows={m_rows}")
        else:
            activation, *_ = ops.deepseek_v41_block32_qdq(embedding)
            kv = F.linear(activation, self.projection)
        if hidden.size(0) <= _PROJECTION_ROWS:
            return ops.deepseek_v41_engram_gate(hidden, kv, self.query_weight, self.key_weight, active)
        out = torch.empty_like(hidden)
        for off in range(0, hidden.size(0), _PROJECTION_ROWS):
            n = min(hidden.size(0) - off, _PROJECTION_ROWS)
            out.narrow(0, off, n).copy_(
                ops.deepseek_v41_engram_gate(
                    hidden.narrow(0, off, n),
                    kv.narrow(0, off, n),
                    self.query_weight,
                    self.key_weight,
                    active.narrow(0, off, n),
                )
            )
        return out


@dataclass(frozen=True, slots=True)
class StagedEngramHistory:
    """Device-staged Q6 Engram history writes committed with the winning branch."""

    history: torch.Tensor
    slots: torch.Tensor
    mapped: torch.Tensor


@dataclass(slots=True)
class _AsyncEngramState:
    """In-flight 2-layer CPU Engram LUT gather overlapped with target prefill layers."""

    handle: int
    rows: int
    local_cols: int
    device: torch.device

    def take(self, index: int) -> torch.Tensor:
        out = torch.empty((self.rows, self.local_cols), dtype=torch.bfloat16, device=self.device)
        handle = self.handle
        if index == 1:
            self.handle = 0
        ops.deepseek_v41_engram_cpu_lut_gather_layer_finish(handle, index, out)
        return out

    def cancel(self) -> None:
        if self.handle != 0:
            handle = self.handle
            self.handle = 0
            ops.deepseek_v41_engram_cpu_lut_gather_cancel(handle)


@dataclass(frozen=True, slots=True)
class DeepseekV41EngramStep:
    # CPU hash indices select only the rank-local Embedding rows. The mask
    # stays on the accelerator for the gate.
    hashes: torch.Tensor
    active: torch.Tensor
    is_spec_verify: bool = False
    staged_history: StagedEngramHistory | None = None
    gathered: tuple[torch.Tensor, torch.Tensor] | None = None
    async_state: _AsyncEngramState | None = None


class DeepseekV41Engram(nn.Module):
    """Own target Engram weights and rolling history for one Python model rank."""

    def __init__(
        self,
        cfg: DeepseekV41Config,
        *,
        sidecar_path: str | Path,
        device: torch.device,
        is_pd_decode: bool = False,
    ) -> None:
        super().__init__()
        from safetensors.torch import load_file

        self._device = torch.device(device)
        self._layer_ids = tuple(cfg.engram_layer_ids)
        self._layer_index = {layer_id: index for index, layer_id in enumerate(self._layer_ids)}
        self._row_counts = tuple(cfg.engram_num_embeddings)
        self._depth = cfg.engram_max_ngram_size - 1
        self._head_dim = cfg.engram_head_dim
        self._tp_size = cfg.tp_size
        self._tp_rank = cfg.tp_rank
        self._hidden_size = cfg.hidden_size
        self._hc_mult = cfg.hc_mult
        heads = cfg.engram_n_heads
        columns = self._depth * heads
        layer_count = len(self._layer_ids)
        # The paged Engram hash kernel specializes these three dimensions.
        if (
            (layer_count, self._depth, heads) != (2, 3, 8)
            or len(self._layer_index) != layer_count
            or self._layer_ids[0] < 0
            or self._layer_ids[0] >= self._layer_ids[1]
        ):
            raise ValueError(
                "DSV4.1 MUSA Engram expects two strictly ascending layers, ngrams 2–4, and eight heads per ngram"
            )
        if self._head_dim <= 0 or self._head_dim % _BLOCK or len(self._row_counts) != layer_count:
            raise ValueError("Engram requires block32 head width and one table size per configured layer")
        if self._tp_size <= 0 or columns % self._tp_size or not 0 <= cfg.tp_rank < self._tp_size:
            raise ValueError("Engram requires equally partitioned hash heads over the TP group")
        if not 0 <= cfg.engram_pad_token_id < cfg.vocab_size:
            raise ValueError("Engram pad token is outside the configured tokenizer vocabulary")

        assets = load_file(sidecar_path, device="cpu")
        expected_shapes = {
            "layer_ids": (layer_count,),
            "token_map": (cfg.vocab_size,),
            "multipliers": (layer_count, self._depth + 1),
            "primes": (layer_count, self._depth, heads),
            "offsets": (layer_count, columns),
        }
        for key, shape in expected_shapes.items():
            tensor = assets.get(key)
            if tensor is None or tensor.dtype != torch.int64 or tensor.shape != shape:
                raise ValueError(f"Engram sidecar tensor {key} must have int64 shape {shape}")
        if tuple(assets["layer_ids"].tolist()) != self._layer_ids:
            raise ValueError("Engram sidecar layer IDs disagree with model configuration")
        token_map = assets["token_map"]
        if int(token_map.min()) < 0 or int(token_map.max()) + 1 != cfg.engram_compressed_vocab_size:
            raise ValueError("Engram sidecar token map disagrees with the compressed vocabulary")
        buckets = assets["primes"].flatten(1)
        ends = buckets.cumsum(dim=1)
        if bool((buckets <= 0).any()) or not torch.equal(assets["offsets"], ends - buckets):
            raise ValueError("Engram sidecar has invalid table bucket offsets")
        if any(
            used > capacity or used > torch.iinfo(torch.int32).max
            for used, capacity in zip(ends[:, -1].tolist(), self._row_counts, strict=True)
        ):
            raise ValueError("Engram sidecar bucket rows exceed configured table sizes or int32 hash indices")
        self._local_heads = columns // self._tp_size
        self._head_start = cfg.tp_rank * self._local_heads
        self._row_starts = tuple(assets["offsets"][:, self._head_start].tolist())
        self._row_sizes = tuple(buckets.narrow(1, self._head_start, self._local_heads).sum(dim=1).tolist())
        self._pad_id = int(token_map[cfg.engram_pad_token_id])
        self._projection_width = columns * self._head_dim
        self._shard_limit = 0
        if (
            self._tp_size == 8
            and self._projection_width == 6144
            and self._hidden_size == 5120
            and self._hc_mult == 4
            and cfg.dp_size == 1
        ):
            self._shard_limit = 384
        for key in ("token_map", "multipliers", "primes", "offsets"):
            self.register_buffer(f"_{key}", assets[key].to(self._device).contiguous(), persistent=False)

        self._tables: tuple[_HostTable, ...] = ()
        self._injections = nn.ModuleList()
        self._history: torch.Tensor | None = None
        self._history_swa: torch.Tensor | None = None
        self._is_pd_decode = bool(is_pd_decode)
        self._history_pinned_pool: dict[int, list[tuple[torch.Tensor, object]]] = {}
        self._history_pin_pool_enabled = self._is_pd_decode

    @torch.no_grad()
    def load_weights(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict]) -> None:
        tables = []
        injections = []
        for index, layer_id in enumerate(self._layer_ids):
            prefix = f"layers.{layer_id}.engram."
            table = _weight(state_dicts, prefix + "embed.weight")
            scale = _weight(state_dicts, prefix + "embed.scale")
            rows, width = self._row_counts[index], self._head_dim
            _require_bytes(table, (rows, width), prefix + "embed.weight")
            _require_bytes(scale, (rows, width // _BLOCK), prefix + "embed.scale")
            row_start, row_count = self._row_starts[index], self._row_sizes[index]
            # StateDict's bare from_blob views outlive neither its mmap nor
            # load_model(). Own one rank's byte slice, in pageable host memory,
            # advised with MADV_HUGEPAGE before first-touch so 12 GB/rank tables
            # are backed by 2 MiB transparent hugepages immediately.
            rows_src = table.narrow(0, row_start, row_count).view(torch.uint8)
            scale_src = scale.narrow(0, row_start, row_count).view(torch.uint8)
            tables.append(
                _HostTable(
                    _clone_host_hugepage(rows_src),
                    _clone_host_hugepage(scale_src),
                    row_start,
                )
            )
            projection = self._load_projection(state_dicts, prefix)
            query_weight = self._load_norm(state_dicts, prefix + "q_weight")
            key_weight = self._load_norm(state_dicts, prefix + "k_weight")
            injection = _EngramInjection(projection=projection, query_weight=query_weight, key_weight=key_weight)
            if self._device.type == "musa" and parse_bool_env("XLLM_DSV41_ENGRAM_FP8_PROJ", True):
                injection.enable_fp8_projection()
            if self._shard_limit:
                # All ranks need the full BF16 matrix for prefill. Verify uses
                # only this rank's original FP8 columns and their block scales.
                width = self._projection_width // self._tp_size
                start = self._tp_rank * width
                weight = _weight(state_dicts, prefix + "wkv.weight").narrow(1, start, width)
                scale = _weight(state_dicts, prefix + "wkv.scale").narrow(1, start // _BLOCK, width // _BLOCK)
                injection.local_weight = weight.view(torch.uint8).contiguous().to(self._device, copy=True)
                injection.local_scale = _ue8m0_factors(scale.contiguous()).to(self._device)
            injections.append(injection)
        self._tables = tuple(tables)
        self._injections = nn.ModuleList(injections)

    def _load_projection(
        self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict], prefix: str
    ) -> torch.Tensor:
        weight = _weight(state_dicts, prefix + "wkv.weight")
        scale = _weight(state_dicts, prefix + "wkv.scale")
        rows = (self._hc_mult + 1) * self._hidden_size
        width = self._projection_width
        _require_bytes(weight, (rows, width), prefix + "wkv.weight")
        _require_bytes(scale, ((rows + _BLOCK - 1) // _BLOCK, width // _BLOCK), prefix + "wkv.scale")
        if bool((scale.view(torch.uint8) == 255).any()):
            raise ValueError(f"UE8M0 NaN in {prefix}wkv.scale")
        projection = torch.empty((rows, width), dtype=torch.bfloat16, device=self._device)
        # Decode aligned row chunks on CPU. The deployed matrix otherwise
        # creates multiple full-size FP32 intermediates on every rank.
        for start in range(0, rows, _PROJECTION_ROWS):
            count = min(rows - start, _PROJECTION_ROWS)
            factors = _ue8m0_factors(scale.narrow(0, start // _BLOCK, (count + _BLOCK - 1) // _BLOCK))
            factors = factors.repeat_interleave(_BLOCK, dim=0)[:count].unsqueeze(-1)
            values = _fp8_values(weight.narrow(0, start, count)).unflatten(-1, (-1, _BLOCK))
            projection.narrow(0, start, count).copy_((values * factors).flatten(1).to(torch.bfloat16))
        return projection

    def _load_norm(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict], key: str) -> torch.Tensor:
        tensor = _weight(state_dicts, key)
        if tensor.shape != (self._hc_mult, self._hidden_size) or tensor.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"Invalid DSV4.1 Engram gate norm tensor {key}")
        return tensor.to(device=self._device, dtype=torch.bfloat16, copy=True).contiguous()

    def _upload_engram_history_async(self, values: tuple[int, ...], device: torch.device) -> torch.Tensor:
        count = len(values)
        cap = 64 if count <= 64 else (1 << (count - 1).bit_length())
        uploads = self._history_pinned_pool.get(cap)
        if uploads is None:
            while len(self._history_pinned_pool) >= 16:
                self._history_pinned_pool.pop(next(iter(self._history_pinned_pool)))
            uploads = []
            self._history_pinned_pool[cap] = uploads
        reused = False
        for staged, completed in uploads:
            if completed.query():
                reused = True
                break
        else:
            staged = torch.empty((cap,), dtype=torch.int64, device="cpu", pin_memory=True)
            completed = torch.musa.Event()
        view = staged[:count]
        view.copy_(torch.tensor(values, dtype=torch.int64))
        pair_data = view.to(device, non_blocking=True).reshape(-1, 2)
        completed.record(torch.musa.current_stream(device))
        if not reused and len(uploads) < 8:
            uploads.append((staged, completed))
        if "ENGRAM_HIST_PINPOOL" not in _LOGGED_ENGRAM_MARKERS:
            _LOGGED_ENGRAM_MARKERS.add("ENGRAM_HIST_PINPOOL")
            logger.info(f"V41_MK_ENGRAM_HIST_PINPOOL_ACTIVE count={count} cap={cap}")
        return pair_data

    def _ensure_history(self, attention_step: DeepseekV41AttentionStep) -> torch.Tensor:
        swa = attention_step.caches[0].swa
        if self._history_swa is not swa:
            self._history = torch.zeros(swa.shape[0] * swa.shape[1], dtype=torch.int32, device=swa.device)
            self._history_swa = swa
            self._history_pinned_pool.clear()
        history = self._history
        assert history is not None
        if attention_step.engram_history:
            if len(attention_step.engram_history) % 2:
                raise ValueError("Engram restored history must contain complete (slot, token) pairs")
            if getattr(self, "_history_pin_pool_enabled", False) and history.device.type == "musa":
                pair_data = self._upload_engram_history_async(attention_step.engram_history, history.device)
            else:
                pair_data = history.new_tensor(attention_step.engram_history, dtype=torch.int64).reshape(-1, 2)
            slots, tokens = pair_data.unbind(dim=1)
            mapped = self._token_map.index_select(0, tokens.clamp(0, self._token_map.numel() - 1))
            mapped = mapped.masked_fill(tokens == _IMAGE_SENTINEL, -1)
            # Sequences sharing a prefix can restore the same underlying slot.
            # That slot denotes the same original token for every sequence.
            history.index_copy_(0, slots, mapped.to(torch.int32))
        return history

    def prepare(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attention_step: DeepseekV41AttentionStep,
        *,
        stage_in_journal: bool = True,
        keep_device_hashes: bool = False,
    ) -> DeepseekV41EngramStep:
        if not self._tables:
            raise RuntimeError("Load DSV4.1 Engram weights before executing requests")
        widths = attention_step.query_lengths
        starts = tuple(total - width for total, width in zip(attention_step.context_lengths, widths, strict=True))
        if positions.ndim == 2 and positions.shape[0] == 1:
            positions = positions[0]
        if not widths or input_ids.ndim != 1 or positions.shape != input_ids.shape or input_ids.numel() != sum(widths):
            raise ValueError("Engram requires flat token IDs and matching packed logical positions")
        lookback = attention_step.engram_lookback_token_ids
        lookback_positions = attention_step.engram_lookback_positions
        if lookback is None:
            lookback = input_ids.new_empty((len(widths), 0))
        else:
            if (
                lookback.shape != (len(widths), self._depth)
                or lookback_positions is None
                or lookback_positions.shape != (len(widths),)
            ):
                raise ValueError("Engram needs one scheduler lookback row and start position per request")
            # Speculative preparation can shift the query start. Reject stale
            # hints so the hash reads the matching tokens from the history ring.
            current = lookback_positions == lookback_positions.new_tensor(starts)
            lookback = torch.where(current.unsqueeze(1), lookback, -1)
        swa = attention_step.caches[0].swa
        history = self._ensure_history(attention_step)

        if attention_step.tree is not None and self._tp_size == 8 and input_ids.device.type == "musa":
            return self._prepare_q6(
                input_ids,
                positions,
                attention_step,
                lookback,
                history,
                swa.shape[1],
                stage_in_journal=stage_in_journal,
                keep_device_hashes=keep_device_hashes,
            )

        def hash_path(
            ids: torch.Tensor, path_positions: torch.Tensor, request: int, start: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return ops.deepseek_v41_paged_engram_hash_native(
                ids,
                path_positions,
                attention_step.swa_table.narrow(0, request, 1),
                history,
                self._token_map,
                self._multipliers,
                self._primes,
                self._offsets,
                self._pad_id,
                swa.shape[1],
                start,
                lookback.narrow(0, request, 1),
            )

        hashes = []
        masks = []
        start_row = 0
        tree = attention_step.tree
        for request, (width, start) in enumerate(zip(widths, starts, strict=True)):
            request_ids = input_ids.narrow(0, start_row, width)
            request_positions = positions.narrow(0, start_row, width)
            if tree is None:
                scope = nullcontext()
                if attention_step.verify is not None:
                    table = attention_step.swa_table.narrow(0, request, 1)
                    writes = swa_cache_rows(history, table, start, width, swa.shape[1])
                    scope = attention_step.verify.stage(request, (writes,))
                with scope:
                    ids, active = hash_path(request_ids, request_positions, request, start)
            else:
                plan = tree.requests[request]
                path_hashes = []
                path_masks = []
                table = attention_step.swa_table.narrow(0, request, 1)
                for path, rows in enumerate(plan.paths):
                    path_width = len(rows)
                    writes = swa_cache_rows(history, table, start, path_width, swa.shape[1])
                    with tree.journal.stage(request, (writes,), path=path):
                        path_ids, path_active = hash_path(
                            plan.select(request_ids, path),
                            plan.select(request_positions, path),
                            request,
                            start,
                        )
                    path_hashes.append(path_ids)
                    path_masks.append(path_active)
                ids, active = plan.combine(path_hashes), plan.combine(path_masks)
            hashes.append(ids.narrow(2, self._head_start, self._local_heads))
            masks.append(active)
            start_row += width
        packed_hashes = hashes[0] if len(hashes) == 1 else torch.cat(hashes)
        packed_masks = masks[0] if len(masks) == 1 else torch.cat(masks)
        if (
            input_ids.device.type == "musa"
            and len(self._tables) == 2
            and hasattr(torch.ops, "xllm_ops")
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_cpu_lut_gather_2layers")
        ):
            dev_hashes = packed_hashes.contiguous()
            local_cols = self._local_heads * self._head_dim
            t0, t1 = self._tables[0], self._tables[1]
            if (
                not attention_step.is_spec_verify
                and dev_hashes.size(0) >= 64
                and hasattr(torch.ops.xllm_ops, "deepseek_v41_engram_cpu_lut_gather_2layers_start")
            ):
                handle = ops.deepseek_v41_engram_cpu_lut_gather_2layers_start(
                    dev_hashes, t0.rows, t0.scales, t0.row_start, t1.rows, t1.scales, t1.row_start
                )
                if "ENGRAM_ASYNC_PREFILL" not in _LOGGED_ENGRAM_MARKERS:
                    _LOGGED_ENGRAM_MARKERS.add("ENGRAM_ASYNC_PREFILL")
                    logger.info(f"V41_PY_ENGRAM_ASYNC_PREFILL_ACTIVE rows={dev_hashes.size(0)}")
                return DeepseekV41EngramStep(
                    dev_hashes,
                    packed_masks,
                    attention_step.is_spec_verify,
                    async_state=_AsyncEngramState(handle, dev_hashes.size(0), local_cols, input_ids.device),
                )
            stacked = torch.empty((2, dev_hashes.size(0), local_cols), dtype=torch.bfloat16, device=input_ids.device)
            ops.deepseek_v41_engram_cpu_lut_gather_2layers(
                dev_hashes, t0.rows, t0.scales, t0.row_start, t1.rows, t1.scales, t1.row_start, stacked[0], stacked[1]
            )
            if "ENGRAM_PREFILL_CPP_LUT" not in _LOGGED_ENGRAM_MARKERS:
                _LOGGED_ENGRAM_MARKERS.add("ENGRAM_PREFILL_CPP_LUT")
                logger.info(f"V41_PY_ENGRAM_PREFILL_CPP_LUT_ACTIVE rows={dev_hashes.size(0)}")
            return DeepseekV41EngramStep(
                dev_hashes,
                packed_masks,
                attention_step.is_spec_verify,
                gathered=(stacked[0], stacked[1]),
            )
        return DeepseekV41EngramStep(packed_hashes.cpu(), packed_masks, attention_step.is_spec_verify)

    def _prepare_q6(
        self,
        ids: torch.Tensor,
        positions: torch.Tensor,
        state: DeepseekV41AttentionStep,
        lookback: torch.Tensor,
        history: torch.Tensor,
        page_size: int,
        *,
        stage_in_journal: bool = True,
        keep_device_hashes: bool = False,
    ) -> DeepseekV41EngramStep:
        tree = state.tree
        assert tree is not None
        if len(self._tables) != 2:
            raise RuntimeError("Load both DSV4.1 Engram shards before running Q6 verify")
        rows = ids.numel()
        t0, t1 = self._tables[0], self._tables[1]
        local_cols = self._local_heads * self._head_dim
        hashes = torch.empty((rows, len(self._layer_ids), self._local_heads), dtype=torch.int32, device=ids.device)
        active = torch.empty((rows,), dtype=torch.bool, device=ids.device)
        mapped = torch.empty((rows,), dtype=torch.int32, device=ids.device)
        slots = torch.empty((rows,), dtype=torch.int64, device=ids.device)
        stacked = torch.empty((2, rows, local_cols), dtype=torch.bfloat16, device=ids.device)
        lookback_arg = lookback if lookback is not None and lookback.numel() > 0 else None
        lookback_pos_arg = state.engram_lookback_positions if lookback_arg is not None else None
        ops.deepseek_v41_w6r_engram_tree_q6_refresh(
            ids,
            positions,
            state.swa_table,
            history,
            self._token_map,
            self._multipliers,
            self._primes,
            self._offsets,
            lookback_arg,
            lookback_pos_arg,
            self._pad_id,
            self._head_start,
            page_size,
            t0.rows,
            t0.scales,
            t0.row_start,
            t1.rows,
            t1.scales,
            t1.row_start,
            hashes,
            active,
            mapped,
            slots,
            stacked[0],
            stacked[1],
        )
        staged_history: StagedEngramHistory | None = None
        if stage_in_journal:
            # Rejected branches never reach the ring. The ordinary journal commits the winner.
            for request, plan in enumerate(tree.requests):
                row_slice = slice(6 * request, 6 * request + 6)
                for path, branch in enumerate(plan.paths):
                    ready = tuple(range(1, len(branch) + 1))
                    targets = Dsv41CacheRows(history, plan.select(slots[row_slice], path), ready)
                    with tree.journal.stage(request, (), path=path) as pending:
                        pending.append((targets, plan.select(mapped[row_slice], path)))
        else:
            staged_history = StagedEngramHistory(history, slots, mapped)
        out_hashes = hashes if keep_device_hashes else hashes.cpu()
        return DeepseekV41EngramStep(
            out_hashes,
            active,
            state.is_spec_verify,
            gathered=(stacked[0], stacked[1]),
            staged_history=staged_history,
        )

    def inject_partitioned(self, layer_id: int, hidden: torch.Tensor, step: DeepseekV41EngramStep) -> torch.Tensor:
        """Exchange rank-owned hash heads for all heads of the local prefill rows."""
        index = self._layer_index[layer_id]
        count = step.hashes.size(0)
        width = (count + self._tp_size - 1) // self._tp_size
        if hidden.shape != (width, self._hc_mult, self._hidden_size) or hidden.dtype != torch.bfloat16:
            raise ValueError("Engram needs one padded BF16 residual shard")
        if step.gathered is not None:
            embedding = step.gathered[index]
        elif step.async_state is not None:
            embedding = step.async_state.take(index)
        else:
            embedding = self._tables[index].gather(step.hashes.select(1, index))
        padding = width * self._tp_size - count
        if padding:
            embedding = F.pad(embedding, (0, 0, 0, padding))
        if hidden.device.type != "cpu" and embedding.device != hidden.device:
            embedding = embedding.pin_memory().to(hidden.device, non_blocking=True)
        send = embedding.view(self._tp_size, width, -1)
        received = torch.empty_like(send)
        torch.distributed.all_to_all_single(received, send, group=communication.tp_group(hidden.device))
        local = received.transpose(0, 1).reshape(width, self._projection_width)
        start = self._tp_rank * width
        active = step.active[start : start + width]
        if active.numel() < width:
            active = F.pad(active, (0, width - active.numel()))
        injection = self._injections[index]
        chunk_rows = 2048 if getattr(injection, "_proj_fp8_t", None) is not None else _PROJECTION_ROWS
        if width <= chunk_rows:
            return injection(hidden, local, active)
        out = torch.empty_like(hidden)
        for off in range(0, width, chunk_rows):
            n = min(width - off, chunk_rows)
            out.narrow(0, off, n).copy_(
                injection(hidden.narrow(0, off, n), local.narrow(0, off, n), active.narrow(0, off, n))
            )
        return out

    def inject(self, layer_id: int, hidden: torch.Tensor, step: DeepseekV41EngramStep) -> torch.Tensor:
        index = self._layer_index[layer_id]
        if hidden.shape != (step.hashes.shape[0], self._hc_mult, self._hidden_size) or hidden.dtype != torch.bfloat16:
            raise ValueError("Engram injection requires packed BF16 mHC residuals")
        pre_gathered = step.gathered[index] if step.gathered is not None else None
        if pre_gathered is None and step.async_state is not None:
            pre_gathered = step.async_state.take(index)
        chunks = []
        for start in range(0, hidden.shape[0], _PROJECTION_ROWS):
            count = min(hidden.shape[0] - start, _PROJECTION_ROWS)
            if pre_gathered is not None:
                embedding = pre_gathered.narrow(0, start, count)
            else:
                hashes = step.hashes.narrow(0, start, count).select(1, index)
                embedding = self._tables[index].gather(hashes)
                if hidden.device.type != "cpu":
                    embedding = embedding.pin_memory().to(hidden.device, non_blocking=True)
            sharded = step.is_spec_verify and 0 < hidden.size(0) <= self._shard_limit
            if self._tp_size > 1 and not sharded:
                embedding = tp_all_gather(embedding, dim=1, world_size=self._tp_size)
            chunks.append(
                self._injections[index](hidden.narrow(0, start, count), embedding, step.active.narrow(0, start, count))
            )
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)
