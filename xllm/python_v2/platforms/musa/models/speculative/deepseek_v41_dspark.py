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
"""Pure-SWA DeepSeek-V4.1 DSpark proposal and accepted-context projection."""

from __future__ import annotations

import gc
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python_v2.model_executor.forward_context import get_execution_context
from xllm.python_v2.model_executor.model_input import LayerSynchronizer, ModelInput
from xllm.python_v2.platforms.musa.deepseek_v41_verify_replay import fused_attn_ar_mhc_post_norm
from xllm.python_v2.platforms.musa.models.base import PyModelBase, lookup_state_tensor
from xllm.python_v2.platforms.musa.models.deepseek_v41 import (
    DeepseekV41Config,
    DeepseekV41MoE,
    build_rope_table,
    mhc_meta_overlap_context,
)
from xllm.python_v2.platforms.musa.models.deepseek_v41_config import MAX_FUSED_MHC_ROWS, as_bool, parse_bool_env
from xllm.python_v2.platforms.musa.ops import deepseek_v41_ops as ops
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.linear import ColumnParallelLinear, RowParallelLinear
from xllm.python_v2.platforms.musa.ops.normalization import RMSNorm
from xllm.python_v2.utils.utils import merge_text_config

if TYPE_CHECKING:
    from xllm_weight_loader import StateDict

MIN_PROPOSAL_WIDTH = 1
MAX_PROPOSAL_WIDTH = 5
_SWA_SLOT = 5
_NATIVE_CACHE_SLOTS = 12
_BLOCK_SCALE = 32
# Unify draft tree graph table width to 1280 (= max_position_embeddings / 128 = 163840 / 128)
# so >41K contexts never trigger ~1s live recaptures; swa_draft_read uses O(1) modular indexing.
_DRAFT_GRAPH_TABLE_COLS = 1280
_DRAFT_GRAPH_LONG_TABLE_COLS = 1280
_DRAFT_GRAPH_MAX_BATCH = 64
_WCTX_LOCAL_CAP_LIMIT = 384
_DRAFT_PAD_TO_CAPTURED_BUCKET = parse_bool_env("XLLM_DSV41_DRAFT_PAD_TO_CAPTURED_BUCKET", True)
_LOGGED_DRAFT_MARKERS: set[str] = set()


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _wctx_startup_precapture_buckets(max_rows: int) -> tuple[int, ...]:
    base: tuple[int, ...] = (12, 24, 48, 64, 96)
    raw = os.getenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", "")
    if raw:
        max_bucket = 0
        for part in raw.split(","):
            part = part.strip()
            if part.isdigit():
                max_bucket = max(max_bucket, int(part))
        if max_bucket > 32:
            base = (12, 24, 48, 64, 96, 128, 160, 192, 256, 320, 384)
        elif max_bucket > 16:
            base = (12, 24, 48, 64, 96, 128, 160, 192)
    return tuple(b for b in base if b <= max_rows)


@dataclass(frozen=True)
class DeepseekV41DsparkConfig(DeepseekV41Config):
    """The checkpoint's dedicated draft layers and proposal width."""

    proposal_width: int = 5
    n_draft_layers: int = 3
    markov_rank: int = 256
    enable_confidence_head: bool = False

    @classmethod
    def from_dict(cls, config: Mapping[str, object]) -> DeepseekV41DsparkConfig:
        text = merge_text_config(config)
        base = DeepseekV41Config.from_dict({key: value for key, value in text.items() if key != "text_config"})
        width = int(text.get("proposal_width", text.get("num_speculative_tokens", 5)))
        layers = int(text.get("n_draft_layers", text.get("dspark_num_layers", base.num_nextn_predict_layers)))
        return cls(
            **{
                **base.__dict__,
                "n_layers": layers,
                "n_draft_layers": layers,
                "n_routed_experts": base.dspark_n_routed_experts,
                "n_activated_experts": base.dspark_num_experts_per_tok,
                "n_hash_layers": 0,
                "engram_layer_ids": (),
                "engram_num_embeddings": (),
                "compress_ratios": (),
                "first_k_dense_replace": 0,
                "proposal_width": width,
                "markov_rank": int(text.get("markov_rank", base.dspark_markov_rank)),
                "enable_confidence_head": as_bool(
                    text.get("enable_confidence_head", False), name="enable_confidence_head"
                ),
            },
        )

    def validate(self) -> None:
        if self.n_draft_layers <= 0:
            raise ValueError("DSV4.1 DSpark needs at least one draft layer")
        super().validate()
        if not MIN_PROPOSAL_WIDTH <= self.proposal_width <= MAX_PROPOSAL_WIDTH:
            raise ValueError(
                f"DSV4.1 DSpark proposal width must be {MIN_PROPOSAL_WIDTH}..{MAX_PROPOSAL_WIDTH}, "
                f"got {self.proposal_width}"
            )
        if (
            self.o_groups <= 0
            or self.o_groups % self.tp_size
            or self.n_heads % self.o_groups
            or self.vocab_size % self.tp_size
            or self.hidden_size % self.tp_size
        ):
            raise ValueError("DSV4.1 DSpark head, output group and vocabulary geometry must divide across TP")
        if not self.dspark_target_layer_ids or self.markov_rank <= 0:
            raise ValueError("DSV4.1 DSpark requires target capture layers and a positive Markov rank")
        if self.hc_mult != 4:
            raise ValueError("DSV4.1 DSpark mHC kernels require four residual streams")


@dataclass(frozen=True, slots=True)
class DsparkSwaMetadata:
    caches: tuple[torch.Tensor, ...]
    block_table: torch.Tensor
    previous_contexts: torch.Tensor
    query_width: int
    tree_verify: bool = False
    fused_linear_draft: bool = False
    suffix_draft_tokens: tuple[int, ...] = ()
    is_graph_warmup: bool = False


def bind_dspark_swa_caches(caches: Sequence[object], count: int, head_dim: int) -> tuple[torch.Tensor, ...]:
    if len(caches) != count:
        raise ValueError(f"DSV4.1 DSpark requires {count} draft caches, got {len(caches)}")
    result = []
    for layer, entry in enumerate(caches):
        if not isinstance(entry, tuple) or len(entry) != _NATIVE_CACHE_SLOTS:
            raise ValueError(f"Invalid native DSpark cache tuple for layer {layer}")
        cache = entry[_SWA_SLOT]
        if not isinstance(cache, torch.Tensor):
            raise ValueError(f"DSV4.1 DSpark SWA cache is missing for layer {layer}")
        # The framework stores a singleton KV-head axis. SWA ops use [pages, page_size, head_dim].
        if cache.ndim == 4 and cache.shape[2] == 1:
            cache = cache.squeeze(2)
        if cache.ndim != 3 or cache.shape[2] != head_dim or cache.dtype != torch.bfloat16:
            raise ValueError(f"Invalid DSV4.1 DSpark SWA cache for layer {layer}: {tuple(cache.shape)}, {cache.dtype}")
        result.append(cache)
    return tuple(result)


def _commit_context(cache: torch.Tensor, slots: torch.Tensor, values: torch.Tensor) -> None:
    slots = slots.contiguous()
    values = values.contiguous()
    if slots.numel() <= 48:
        ops.deepseek_v41_scatter_small_cache_native(cache, slots, values)
    elif slots.numel() <= 512:
        ops.deepseek_v41_scatter_prefill_cache_native(cache, slots, values)
    else:
        # Prefill can wrap the ring many times. Stable sorting makes the latest write win.
        indices = slots.long()
        order = indices.argsort(stable=True)
        sorted_slots = indices.index_select(0, order)
        active = (sorted_slots >= 0) & (sorted_slots < cache.size(0) * cache.size(1))
        active[:-1] &= sorted_slots[:-1] != sorted_slots[1:]
        latest = order[active]
        cache.view(-1, cache.size(-1)).index_copy_(
            0,
            indices.index_select(0, latest),
            values.index_select(0, latest),
        )


def _qdq(hidden: torch.Tensor) -> torch.Tensor:
    quantized, *_ = ops.deepseek_v41_block32_qdq(hidden.reshape(-1, hidden.shape[-1]).contiguous())
    return quantized.reshape_as(hidden)


def _dequantize_draft_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError("DSV4.1 DSpark FP8 weight and scale must be matrices")
    rows, columns = weight.shape
    scale_shape = ((rows + _BLOCK_SCALE - 1) // _BLOCK_SCALE, (columns + _BLOCK_SCALE - 1) // _BLOCK_SCALE)
    if (
        weight.dtype not in (torch.float8_e4m3fn, torch.uint8)
        or scale.element_size() != 1
        or scale.shape != scale_shape
    ):
        raise ValueError("DSV4.1 DSpark block32 FP8 weight and UE8M0 scale are incompatible")
    exponents = scale.contiguous().view(torch.uint8).to(torch.int32)
    if (exponents == 255).any():
        raise ValueError("DSV4.1 DSpark UE8M0 scale must not contain NaNs")
    bits = torch.where(exponents == 0, 0x00400000, exponents << 23)
    factors = bits.view(torch.float32).repeat_interleave(_BLOCK_SCALE, 0).repeat_interleave(_BLOCK_SCALE, 1)
    values = weight.contiguous().view(torch.float8_e4m3fn).float()
    return (values * factors[:rows, :columns]).to(torch.bfloat16)


class _DraftWeightLoader:
    def __init__(self, state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict], rank: int, world: int) -> None:
        self.state_dicts = state_dicts
        self.rank = rank
        self.world = world

    def lookup(self, *keys: str) -> torch.Tensor | None:
        for key in keys:
            value = lookup_state_tensor(self.state_dicts, key)
            if value is not None:
                return value
        return None

    def _require(self, *keys: str) -> torch.Tensor:
        value = self.lookup(*keys)
        if value is None:
            raise KeyError(f"DSV4.1 DSpark checkpoint missing {' or '.join(keys)}")
        return value

    def _copy(self, parameter: torch.Tensor, value: torch.Tensor, key: str, shard_dim: int | None) -> None:
        if shard_dim is not None:
            width = parameter.shape[shard_dim]
            if value.ndim != parameter.ndim or value.shape[shard_dim] != width * self.world:
                raise ValueError(f"DSV4.1 DSpark {key} cannot be sharded over {self.world} TP ranks")
            value = value.narrow(shard_dim, self.rank * width, width)
        if value.shape != parameter.shape:
            raise ValueError(f"DSV4.1 DSpark {key} has shape {tuple(value.shape)}, expected {tuple(parameter.shape)}")
        parameter.copy_(value)

    def copy(self, parameter: torch.Tensor, *keys: str, shard_dim: int | None = None) -> None:
        self._copy(parameter, self._require(*keys), keys[0], shard_dim)

    def copy_dense(self, parameter: torch.Tensor, key: str, shard_dim: int | None = None) -> None:
        # The donor dequantizes the original checkpoint grid before slicing across TP.
        weight = _dequantize_draft_weight(self._require(f"{key}.weight"), self._require(f"{key}.scale"))
        self._copy(parameter, weight, key, shard_dim)


class _DsparkAttention(nn.Module):
    def __init__(self, cfg: DeepseekV41DsparkConfig, device: torch.device, sparse_path: str) -> None:
        super().__init__()
        self.cfg = cfg
        self.heads = cfg.n_heads // cfg.tp_size
        self.groups = cfg.o_groups // cfg.tp_size
        self.group_width = self.heads * cfg.head_dim // self.groups
        self.sparse_path = sparse_path
        kwargs = {"device": device, "dtype": torch.bfloat16, "bias": False}
        self.q_lora = nn.Linear(cfg.hidden_size, cfg.q_lora_rank, **kwargs)
        self.q_proj = nn.Linear(cfg.q_lora_rank, self.heads * cfg.head_dim, **kwargs)
        self.kv_proj = nn.Linear(cfg.hidden_size, cfg.head_dim, **kwargs)
        self.wo_a = nn.Linear(self.group_width, self.groups * cfg.o_lora_rank, **kwargs)
        self.wo_b = RowParallelLinear(self.groups * cfg.o_lora_rank, cfg.hidden_size, cfg.tp_size, **kwargs)
        self.q_norm = RMSNorm(cfg.q_lora_rank, cfg.rms_norm_eps, dtype=torch.bfloat16, device=device)
        self.kv_norm = RMSNorm(cfg.head_dim, cfg.rms_norm_eps, dtype=torch.bfloat16, device=device)
        self.sink = nn.Parameter(torch.empty(self.heads, dtype=torch.float32, device=device))
        self._qkv_weight: torch.Tensor | None = None
        self._w5t_fast_attn = (
            device.type == "musa"
            and self.heads == 8
            and self.groups == 1
        )

    def load_weights(self, loader: _DraftWeightLoader, prefix: str) -> None:
        loader.copy_dense(self.q_lora.weight, f"{prefix}wq_a")
        loader.copy_dense(self.q_proj.weight, f"{prefix}wq_b", shard_dim=0)
        loader.copy_dense(self.kv_proj.weight, f"{prefix}wkv")
        loader.copy_dense(self.wo_a.weight, f"{prefix}wo_a", shard_dim=0)
        loader.copy_dense(self.wo_b.weight, f"{prefix}wo_b", shard_dim=1)
        loader.copy(self.q_norm.weight, f"{prefix}q_norm.weight")
        loader.copy(self.kv_norm.weight, f"{prefix}kv_norm.weight")
        loader.copy(self.sink, f"{prefix}attn_sink", f"{prefix}attn_sink.weight", shard_dim=0)
        if (
            self.q_lora.weight.device == self.kv_proj.weight.device
            and self.q_lora.weight.dtype == self.kv_proj.weight.dtype
            and self.q_lora.weight.shape[1] == self.kv_proj.weight.shape[1]
        ):
            q_rows = self.q_lora.weight.size(0)
            packed_qkv = torch.cat((self.q_lora.weight, self.kv_proj.weight), dim=0).contiguous()
            self._qkv_weight = packed_qkv
            self.q_lora.weight.data = packed_qkv[:q_rows]
            self.kv_proj.weight.data = packed_qkv[q_rows:]

    def _rope_qdq(
        self, hidden: torch.Tensor, positions: torch.Tensor, rope: torch.Tensor, inverse: bool
    ) -> torch.Tensor:
        if hidden.shape[-1] == 512 and rope.shape[1] == 64 and 6 <= hidden.shape[0] <= 384:
            return ops.deepseek_v41_rope_table_qdq(hidden.contiguous(), positions, rope, inverse)
        return _qdq(ops.deepseek_v41_rope_table(hidden.contiguous(), positions, rope, inverse))

    def context_kv(self, hidden: torch.Tensor, positions: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
        key = self.kv_norm(self.kv_proj(_qdq(hidden)))
        return self._rope_qdq(key, positions, rope, False)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        rope: torch.Tensor,
        metadata: DsparkSwaMetadata,
        cache: torch.Tensor,
        *,
        skip_tp8_allreduce: bool = False,
    ) -> torch.Tensor:
        use_w5t_fast = (
            self._w5t_fast_attn
            and self._qkv_weight is not None
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and 0 < hidden.size(0) <= 320
            and rope.dtype == torch.float32
            and rope.size(1) <= 64
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_rope_tail64_inplace")
        )
        if use_w5t_fast:
            assert self._qkv_weight is not None
            qkv = F.linear(hidden, self._qkv_weight)
            qr, current_kv = ops.deepseek_v41_qkv_norm_rope(
                qkv,
                self.q_norm.weight,
                self.kv_norm.weight,
                positions,
                rope,
                self.q_norm.eps,
            )
            query = self.q_proj(qr).view(-1, self.heads, self.cfg.head_dim)
            query = ops.deepseek_v41_rope_tail64_inplace(query.contiguous(), positions, rope, False)
            if "W5T_DRAFT_FAST_ATTN" not in _LOGGED_DRAFT_MARKERS:
                _LOGGED_DRAFT_MARKERS.add("W5T_DRAFT_FAST_ATTN")
                logger.info(f"V41_PY_W5T_DRAFT_FAST_ATTN_ACTIVE rows={hidden.size(0)}")
        else:
            qr = self.q_norm(self.q_lora(_qdq(hidden)))
            query = self.q_proj(_qdq(qr)).view(-1, self.heads, self.cfg.head_dim)
            query = ops.deepseek_v41_rope_table(query, positions, rope, False)
            current_kv = self.context_kv(hidden, positions, rope)
        # The whole anchor/noise block is visible. The proposal's current KV stays temporary.
        if metadata.block_table.size(0) == 1:
            rows, picks = ops.deepseek_v41_swa_draft_read(
                cache, current_kv, metadata.block_table, metadata.previous_contexts, self.cfg.window_size
            )
        else:
            rows, picks = ops.deepseek_v41_swa_draft_read_batched(
                cache, current_kv, metadata.block_table, metadata.previous_contexts, self.cfg.window_size
            )
        sparse_attention = (
            ops.deepseek_v41_mate_sparse_attention
            if metadata.block_table.size(0) == 1
            else ops.deepseek_v41_mate_sparse_attention_prepared
        )
        attended = sparse_attention(query, rows, picks, self.sink, self.cfg.head_dim**-0.5, self.sparse_path)
        if use_w5t_fast:
            rotated = ops.deepseek_v41_rope_tail64_inplace(attended.contiguous(), positions, rope, True)
            low = F.linear(rotated.view(hidden.shape[0], -1), self.wo_a.weight)
            if skip_tp8_allreduce and self.cfg.tp_size > 1:
                return F.linear(low, self.wo_b.weight)
            return self.wo_b(low)
        grouped = self._rope_qdq(attended, positions, rope, True).view(-1, self.groups, self.group_width)
        if self.groups == 1:
            low = F.linear(grouped.squeeze(1), self.wo_a.weight)
        else:
            weight = self.wo_a.weight.view(self.groups, self.cfg.o_lora_rank, self.group_width)
            low = torch.bmm(grouped.transpose(0, 1), weight.transpose(1, 2)).transpose(0, 1)
        projected_in = _qdq(low.reshape(hidden.shape[0], -1))
        if skip_tp8_allreduce and self.cfg.tp_size > 1:
            return F.linear(projected_in, self.wo_b.weight)
        return self.wo_b(projected_in)


class _DraftHyperConnection(nn.Module):
    def __init__(self, cfg: DeepseekV41DsparkConfig, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        mix_count = cfg.hc_mult * (cfg.hc_mult + 2)
        kwargs = {"device": device, "dtype": torch.float32}
        self._wmma_max_rows = 0
        self._wmma_splits = 64
        if (
            device.type == "musa"
            and cfg.hc_mult == 4
            and (cfg.hidden_size * cfg.hc_mult) % 32 == 0
        ):
            self._wmma_max_rows = 320
            self._wmma_splits = 16
        self.register_buffer("fn_wmma", None, persistent=False)
        self.fn = nn.Parameter(
            torch.empty(
                mix_count,
                cfg.hc_mult * cfg.hidden_size,
                dtype=torch.bfloat16,
                device=device,
            )
        )
        self.scale = nn.Parameter(torch.empty(3, **kwargs))
        self.base = nn.Parameter(torch.empty(mix_count, **kwargs))

    def load_weights(self, loader: _DraftWeightLoader, prefix: str) -> None:
        loader.copy(self.fn, f"{prefix}_fn")
        loader.copy(self.scale, f"{prefix}_scale")
        loader.copy(self.base, f"{prefix}_base")
        if self._wmma_max_rows > 0:
            self.fn_wmma = F.pad(self.fn.data.detach().bfloat16(), (0, 0, 0, 8)).contiguous()

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self.fn_wmma is not None
            and hidden.device.type == "musa"
            and 0 < hidden.size(0) <= self._wmma_max_rows
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mhc_prenorm_native")
        ):
            if "DRAFT_WMMA_MHC_META" not in _LOGGED_DRAFT_MARKERS:
                _LOGGED_DRAFT_MARKERS.add("DRAFT_WMMA_MHC_META")
                logger.info(f"V41_PY_DRAFT_WMMA_MHC_META_ACTIVE rows={hidden.size(0)} splits={self._wmma_splits}")
            return ops.deepseek_v41_mhc_prenorm_native(
                hidden.flatten(1),
                self.fn_wmma,
                self.scale,
                self.base,
                self.cfg.rms_norm_eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
                self._wmma_splits,
            )
        return ops.deepseek_v41_mhc_dot_sinkhorn_native(
            hidden.flatten(1),
            self.fn,
            self.scale,
            self.base,
            self.cfg.rms_norm_eps,
            self.cfg.hc_sinkhorn_iters,
            self.cfg.hc_eps,
        )


class _DraftLayer(nn.Module):
    def __init__(self, cfg: DeepseekV41DsparkConfig, layer_id: int, device: torch.device, sparse_path: str) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_id = layer_id
        self.input_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=torch.bfloat16, device=device)
        self.ffn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=torch.bfloat16, device=device)
        self.attention = _DsparkAttention(cfg, device, sparse_path)
        self.attn_hc = _DraftHyperConnection(cfg, device)
        self.ffn_hc = _DraftHyperConnection(cfg, device)
        eager_shared_bf16 = device.type == "musa"
        self.moe = DeepseekV41MoE(cfg, layer_id, torch.bfloat16, device, eager_shared_bf16=eager_shared_bf16)
        self._fused_ar_mhc = (
            device.type == "musa"
            and cfg.tp_size == 8
            and cfg.ep_size == 8
        )
        self._fused_ar_max_m = MAX_FUSED_MHC_ROWS
        self._fuse_pre_norm = device.type == "musa"
        self._mhc_meta_overlap = device.type == "musa"

    def load_weights(self, loader: _DraftWeightLoader, prefix: str) -> None:
        self.attention.load_weights(loader, f"{prefix}attn.")
        loader.copy(self.input_norm.weight, f"{prefix}attn_norm.weight")
        loader.copy(self.ffn_norm.weight, f"{prefix}ffn_norm.weight")
        self.attn_hc.load_weights(loader, f"{prefix}hc_attn")
        self.ffn_hc.load_weights(loader, f"{prefix}hc_ffn")
        _, missing = self.moe.load_weights(loader.state_dicts, prefix=prefix)
        if missing:
            raise KeyError(f"DSV4.1 DSpark {prefix} missing MoE tensors: {missing[:4]}")

    def forward(
        self,
        hidden: torch.Tensor,
        carried_pre: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        rope: torch.Tensor,
        metadata: DsparkSwaMetadata,
        *,
        precomputed_input_norm: torch.Tensor | None = None,
        next_norm_spec: tuple[torch.Tensor, float] | None = None,
        allow_fused: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        use_fused = allow_fused and self._fused_ar_mhc and hidden.size(0) <= self._fused_ar_max_m
        attn_meta_join: tuple[object, object] | None = None
        if use_fused and self._mhc_meta_overlap and hidden.device.type == "musa":
            main_stream = torch.musa.current_stream(hidden.device)
            mhc_side, mhc_fork, mhc_join = mhc_meta_overlap_context(hidden.device)
            if mhc_side != main_stream:
                hidden_c = hidden.contiguous()
                mhc_fork.record(main_stream)
                mhc_side.wait_event(mhc_fork)
                hidden_c.record_stream(mhc_side)
                with torch.musa.stream(mhc_side):
                    attn_pre, attn_post, attn_comb = self.attn_hc(hidden_c)
                mhc_join.record(mhc_side)
                attn_meta_join = (main_stream, mhc_join)
                hidden = hidden_c
        if attn_meta_join is None:
            attn_pre, attn_post, attn_comb = self.attn_hc(hidden)
        if precomputed_input_norm is not None:
            attn_in = precomputed_input_norm
        elif use_fused and self._fuse_pre_norm and hasattr(torch.ops.xllm_ops, "deepseek_v41_mhc_pre_norm"):
            attn_in = ops.deepseek_v41_mhc_pre_norm(hidden, carried_pre, self.input_norm.weight, self.input_norm.eps)
        else:
            mixed = ops.deepseek_v4_hc_pre_combine(hidden, carried_pre, None)
            attn_in = self.input_norm(mixed)
        attended = self.attention(
            attn_in,
            positions,
            rope,
            metadata,
            metadata.caches[self.layer_id],
            skip_tp8_allreduce=use_fused,
        )
        if attn_meta_join is not None:
            main_stream, mhc_join = attn_meta_join
            main_stream.wait_event(mhc_join)
            attn_pre.record_stream(main_stream)
            attn_post.record_stream(main_stream)
            attn_comb.record_stream(main_stream)
        ffn_in: torch.Tensor | None = None
        if use_fused:
            fused_attn = fused_attn_ar_mhc_post_norm(
                attended,
                hidden,
                attn_post,
                attn_comb,
                attn_pre,
                self.ffn_norm.weight,
                self.cfg.rms_norm_eps,
            )
            if fused_attn is not None:
                hidden, ffn_in = fused_attn
            else:
                distributed.tp_all_reduce(attended)
                hidden = ops.deepseek_v4_hc_post(attended, hidden, attn_post, attn_comb, None)
        else:
            hidden = ops.deepseek_v4_hc_post(attended, hidden, attn_post, attn_comb, None)
        ffn_meta_joined = True
        ffn_meta_join_ctx: tuple[object, object] | None = None
        if use_fused and self._mhc_meta_overlap and hidden.device.type == "musa":
            main_stream = torch.musa.current_stream(hidden.device)
            mhc_side, mhc_fork, mhc_join = mhc_meta_overlap_context(hidden.device)
            if mhc_side != main_stream:
                hidden_c = hidden.contiguous()
                mhc_fork.record(main_stream)
                mhc_side.wait_event(mhc_fork)
                hidden_c.record_stream(mhc_side)
                with torch.musa.stream(mhc_side):
                    ffn_pre, ffn_post, ffn_comb = self.ffn_hc(hidden_c)
                mhc_join.record(mhc_side)
                ffn_meta_join_ctx = (main_stream, mhc_join)
                ffn_meta_joined = False
                hidden = hidden_c
        if ffn_meta_join_ctx is None:
            ffn_pre, ffn_post, ffn_comb = self.ffn_hc(hidden)

        def _join_ffn_meta() -> None:
            nonlocal ffn_meta_joined
            if not ffn_meta_joined and ffn_meta_join_ctx is not None:
                ms, ev = ffn_meta_join_ctx
                ms.wait_event(ev)
                ffn_pre.record_stream(ms)
                ffn_post.record_stream(ms)
                ffn_comb.record_stream(ms)
                ffn_meta_joined = True

        if ffn_in is None:
            mixed = ops.deepseek_v4_hc_pre_combine(hidden, attn_pre, None)
            ffn_in = self.ffn_norm(mixed)
        if use_fused:
            next_w, next_eps = next_norm_spec if next_norm_spec is not None else (None, self.cfg.rms_norm_eps)
            fused_ffn = self.moe.forward_fused_mhc(
                ffn_in,
                input_ids,
                -1,
                hidden,
                ffn_post,
                ffn_comb,
                ffn_pre if next_w is not None else None,
                next_w,
                next_eps,
                is_spec_verify=True,
                before_ar_join=_join_ffn_meta,
            )
            if fused_ffn is not None:
                return fused_ffn[0], ffn_pre, fused_ffn[1]
        _join_ffn_meta()
        routed = self.moe(ffn_in, input_ids, is_spec_verify=True)
        return ops.deepseek_v4_hc_post(routed, hidden, ffn_post, ffn_comb, None), ffn_pre, None


def _caches_match(cached: Sequence[torch.Tensor], live: Sequence[torch.Tensor]) -> bool:
    if len(cached) != len(live):
        return False
    return all(
        (
            cached_tensor.data_ptr(),
            tuple(cached_tensor.shape),
            tuple(cached_tensor.stride()),
            cached_tensor.dtype,
            cached_tensor.device,
        )
        == (
            live_tensor.data_ptr(),
            tuple(live_tensor.shape),
            tuple(live_tensor.stride()),
            live_tensor.dtype,
            live_tensor.device,
        )
        for cached_tensor, live_tensor in zip(cached, live, strict=True)
    )


def _sync_graph_entry(device: torch.device, stream: object | None) -> None:
    if device.type != "musa":
        return
    torch.musa.current_stream(device).synchronize()
    if stream is not None:
        stream.synchronize()


@dataclass(slots=True)
class _WctxGraphEntry:
    captured: torch.Tensor
    positions: torch.Tensor
    slots: torch.Tensor
    caches: tuple[torch.Tensor, ...]
    graph: object
    stream: object
    output: torch.Tensor
    use_local_cap: bool
    loc_off: int


@dataclass(slots=True)
class _DraftTreeGraphEntry:
    tokens: torch.Tensor
    positions: torch.Tensor
    table: torch.Tensor
    previous_contexts: torch.Tensor
    caches: tuple[torch.Tensor, ...]
    graph: object
    stream: object
    tree_out: torch.Tensor
    table_stage: torch.Tensor | None = None


def _snap_draft_capture_batch(batch: int) -> int:
    if batch <= 16:
        return batch
    raw = os.getenv("XLLM_DSV41_PRECAPTURE_DP1_BUCKETS", "")
    configured: list[int] = []
    for part in raw.replace("\t", ",").replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part, 10)
        except ValueError:
            break
        if 1 <= val <= _DRAFT_GRAPH_MAX_BATCH:
            configured.append(val)
    schedule = (
        tuple(sorted(set(configured)))
        if configured
        else (*range(1, 17), 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64)
    )
    for bucket in schedule:
        if bucket >= batch:
            return bucket
    return min(_DRAFT_GRAPH_MAX_BATCH, ((batch + 3) // 4) * 4)


def _wctx_bucket_rows(rows: int, max_rows: int) -> int:
    for bucket in (6, 12, 24, 48, 64, 96, 128, 160, 192, 256, 320, 384):
        if rows <= bucket:
            return min(bucket, max_rows)
    return max_rows


def _dsv41_allgather(tensor: torch.Tensor) -> torch.Tensor | None:
    try:
        import xllm_runtime
    except ImportError:
        return None
    fn = getattr(xllm_runtime, "dsv41_allgather", None)
    if fn is None:
        return None
    return fn(tensor.contiguous())


def _dsv41_allreduce_tp(tensor: torch.Tensor) -> torch.Tensor | None:
    try:
        import xllm_runtime
    except ImportError:
        return None
    fn = getattr(xllm_runtime, "dsv41_allreduce_tp", None)
    if fn is None:
        return None
    return fn(tensor.contiguous())


class DeepseekV41DsparkModel(nn.Module):
    """Independent draft decoder over accepted target context stored in three SWA caches."""

    def __init__(
        self,
        cfg: DeepseekV41DsparkConfig,
        device: torch.device,
        sparse_path: str,
        *,
        enable_wctx_graph: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.embed_tokens: nn.Module | None = None
        self.main_projection = nn.Linear(
            len(cfg.dspark_target_layer_ids) * cfg.hidden_size,
            cfg.hidden_size,
            bias=False,
            dtype=torch.bfloat16,
            device=device,
        )
        self.main_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=torch.bfloat16, device=device)
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=torch.bfloat16, device=device)
        self.layers = nn.ModuleList(
            _DraftLayer(cfg, layer_idx, device, sparse_path) for layer_idx in range(cfg.n_draft_layers)
        )
        self._rope_table: torch.Tensor | None = None
        self._main_proj_shard: torch.Tensor | None = None
        self._kv3_weight: torch.Tensor | None = None
        self._kv3_norm_weights: torch.Tensor | None = None
        self._wctx_graphs: dict[tuple[int, int, torch.dtype, torch.dtype, torch.dtype], _WctxGraphEntry] = {}
        self._wctx_stream: object | None = None
        self._wctx_pool: object | None = None
        self._w6s_fast_wctx = device.type == "musa"
        self._w5t_tp8_wctx = device.type == "musa" and cfg.tp_size == 8
        self._w5u_wmma_wctx = device.type == "musa"
        self._wctx_graph_enabled = device.type == "musa" and enable_wctx_graph
        self._wctx_graph_max_rows = 384
        self._w6t_fast_wctx_stage = device.type == "musa"
        self._original_attn_qdq = True

    def _prepare_fast_wctx(self) -> None:
        if self.device.type != "musa":
            return
        if self._w5t_tp8_wctx and self.cfg.tp_size == 8 and self.main_projection.in_features % 8 == 0:
            k_loc = self.main_projection.in_features // 8
            self._main_proj_shard = self.main_projection.weight.narrow(
                1, self.cfg.tp_rank * k_loc, k_loc
            ).contiguous()
        if self._w6s_fast_wctx and len(self.layers) == 3:
            self._kv3_weight = torch.cat(
                [layer.attention.kv_proj.weight for layer in self.layers], dim=0
            ).contiguous()
            self._kv3_norm_weights = torch.stack(
                [layer.attention.kv_norm.weight for layer in self.layers], dim=0
            ).contiguous()

    def reset_graphs(self) -> None:
        for entry in self._wctx_graphs.values():
            _sync_graph_entry(self.device, entry.stream)
            entry.graph.reset()
        self._wctx_graphs.clear()
        self._wctx_pool = None

    def _run_fast_wctx(
        self,
        cap_in: torch.Tensor,
        pos_in: torch.Tensor,
        sl_in: torch.Tensor,
        swa_caches: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        rows = cap_in.size(0)
        if (
            self._w5t_tp8_wctx
            and self._main_proj_shard is not None
            and cap_in.dtype == torch.bfloat16
            and (rows <= _WCTX_LOCAL_CAP_LIMIT or cap_in.size(1) == self._main_proj_shard.size(1))
        ):
            k_loc = self._main_proj_shard.size(1)
            if cap_in.size(1) == k_loc and cap_in.is_contiguous():
                cap_loc = cap_in
            else:
                cap_loc = cap_in.narrow(1, self.cfg.tp_rank * k_loc, k_loc).contiguous()
            w5u_max_rows = _WCTX_LOCAL_CAP_LIMIT
            if (
                self._w5u_wmma_wctx
                and rows <= w5u_max_rows
                and (self._main_proj_shard.size(0) % 16) == 0
                and (k_loc % 32) == 0
            ):
                part = ops.deepseek_v41_w5u_wmma_bf16_gemm(cap_loc, self._main_proj_shard, 0).contiguous()
            else:
                part = F.linear(cap_loc, self._main_proj_shard).contiguous()
            reduced = _dsv41_allreduce_tp(part)
            if reduced is not None:
                proj_raw = reduced
            else:
                distributed.tp_all_reduce(part)
                proj_raw = part
        else:
            proj_raw = self.main_projection(cap_in)
        projected = self.main_norm(proj_raw)
        rope = self._rope()
        if (
            self._w6s_fast_wctx
            and self._kv3_weight is not None
            and self._kv3_norm_weights is not None
            and 1 <= rows <= 384
            and projected.dtype == torch.bfloat16
            and rope.size(1) == 64
            and len(swa_caches) == 3
        ):
            kv_all = F.linear(projected, self._kv3_weight)
            ops.deepseek_v41_w6s_draft_kv_norm_rope_qdq_scatter_3L(
                kv_all,
                self._kv3_norm_weights,
                pos_in,
                rope,
                sl_in,
                swa_caches[0],
                swa_caches[1],
                swa_caches[2],
                self.cfg.rms_norm_eps,
                self._original_attn_qdq,
            )
        else:
            for layer, cache in zip(self.layers, swa_caches, strict=True):
                values = layer.attention.context_kv(projected, pos_in, rope)
                _commit_context(cache, sl_in, values)
        return projected

    def _rope(self) -> torch.Tensor:
        if self._rope_table is None:
            max_pos = min(self.cfg.max_position_embeddings, 163840)
            self._rope_table = build_rope_table(
                max_pos, self.cfg.qk_rope_head_dim, self.cfg.rope_theta
            ).to(self.device)
        return self._rope_table

    def _capture_wctx_bucket(
        self,
        bucket_rows: int,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        swa_caches: tuple[torch.Tensor, ...],
        *,
        copy_live_inputs: bool,
    ) -> _WctxGraphEntry:
        import xllm_runtime

        key = (bucket_rows, target_hidden.size(1), target_hidden.dtype, positions.dtype, slots.dtype)
        old = self._wctx_graphs.get(key)
        if old is not None:
            _sync_graph_entry(self.device, old.stream)
            old.graph.reset()
        local_cap_limit = _WCTX_LOCAL_CAP_LIMIT
        use_local_cap = self._w5t_tp8_wctx and self._main_proj_shard is not None and bucket_rows <= local_cap_limit
        loc_k = (
            self._main_proj_shard.size(1)
            if use_local_cap and self._main_proj_shard is not None
            else target_hidden.size(1)
        )
        loc_off = self.cfg.tp_rank * loc_k if use_local_cap else 0
        cap_buf = torch.zeros((bucket_rows, loc_k), dtype=target_hidden.dtype, device=target_hidden.device)
        pos_buf = torch.zeros((bucket_rows,), dtype=positions.dtype, device=positions.device)
        sl_buf = torch.full((bucket_rows,), -1, dtype=slots.dtype, device=slots.device)
        rows = target_hidden.size(0)
        if copy_live_inputs:
            src_cap = (
                target_hidden.narrow(1, loc_off, loc_k)
                if (use_local_cap and target_hidden.size(1) != loc_k)
                else target_hidden
            )
            cap_buf[:rows].copy_(src_cap)
            pos_buf[:rows].copy_(positions)
            sl_buf[:rows].copy_(slots)
        caller = torch.musa.current_stream()
        if self._wctx_stream is None:
            self._wctx_stream = torch.musa.Stream()
        cap_stream = self._wctx_stream
        caller.synchronize()
        cap_stream.synchronize()
        if self._wctx_pool is None:
            self._wctx_pool = torch.musa.graph_pool_handle()
        dev_idx = self.device.index if self.device.index is not None else torch.musa.current_device()
        graph = torch.musa.MUSAGraph()
        with torch.musa.stream(cap_stream), xllm_runtime.DeviceCaptureGuard(dev_idx):
            self._run_fast_wctx(cap_buf, pos_buf, sl_buf, swa_caches)
            cap_stream.synchronize()
            with torch.musa.graph(
                graph,
                pool=self._wctx_pool,
                stream=cap_stream,
                capture_error_mode="relaxed",
            ):
                out_buf = self._run_fast_wctx(cap_buf, pos_buf, sl_buf, swa_caches)
            cap_stream.synchronize()
            xllm_runtime.finalize_dsv41_custom_allreduce_graphs()
        entry = _WctxGraphEntry(
            cap_buf, pos_buf, sl_buf, swa_caches, graph, cap_stream, out_buf, use_local_cap, loc_off
        )
        logger.info(
            f"V41_PY_WCTX_GRAPH_CAPTURED bucket={bucket_rows} rows={rows if copy_live_inputs else 0} "
            f"local_cap={int(use_local_cap)}"
        )
        self._wctx_graphs[key] = entry
        return entry

    @torch.inference_mode()
    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        caches: Sequence[object],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor:
        local_width = (
            self._main_proj_shard.size(1)
            if self._w5t_tp8_wctx
            and self._main_proj_shard is not None
            and layer_synchronizer is None
            and target_hidden.size(0) <= 512
            else -1
        )
        if (
            target_hidden.ndim != 2
            or target_hidden.size(1) not in (self.main_projection.in_features, local_width)
            or positions.ndim != 1
            or slots.ndim != 1
            or positions.shape != slots.shape
            or target_hidden.size(0) != positions.numel()
        ):
            raise ValueError("DSV4.1 DSpark accepted-context captures, positions and slots must align")
        swa_caches = bind_dspark_swa_caches(caches, len(self.layers), self.cfg.head_dim)
        rows = target_hidden.size(0)
        if (
            layer_synchronizer is None
            and self._wctx_graph_enabled
            and self._w6s_fast_wctx
            and self._kv3_weight is not None
            and 1 <= rows <= self._wctx_graph_max_rows
            and (
                target_hidden.size(1) == self.main_projection.in_features
                or (
                    self._w5t_tp8_wctx
                    and self._main_proj_shard is not None
                    and target_hidden.size(1) == self._main_proj_shard.size(1)
                    and _wctx_bucket_rows(rows, self._wctx_graph_max_rows) <= _WCTX_LOCAL_CAP_LIMIT
                )
            )
            and target_hidden.device.type == "musa"
            and target_hidden.dtype == torch.bfloat16
            and not torch.musa.is_current_stream_capturing()
        ):
            bucket_rows = _wctx_bucket_rows(rows, self._wctx_graph_max_rows)
            key = (bucket_rows, target_hidden.size(1), target_hidden.dtype, positions.dtype, slots.dtype)
            entry = self._wctx_graphs.get(key)
            caches_match = entry is not None and _caches_match(entry.caches, swa_caches)
            local_cap_limit = _WCTX_LOCAL_CAP_LIMIT
            use_local_cap = self._w5t_tp8_wctx and self._main_proj_shard is not None and bucket_rows <= local_cap_limit
            loc_k = self._main_proj_shard.size(1) if use_local_cap and self._main_proj_shard is not None else target_hidden.size(1)
            loc_off = self.cfg.tp_rank * loc_k if use_local_cap else 0
            if entry is None or not caches_match:
                entry = self._capture_wctx_bucket(
                    bucket_rows, target_hidden, positions, slots, swa_caches, copy_live_inputs=True
                )
                if bucket_rows == 6:
                    for pre_bucket in _wctx_startup_precapture_buckets(self._wctx_graph_max_rows):
                        pre_key = (
                            pre_bucket,
                            target_hidden.size(1),
                            target_hidden.dtype,
                            positions.dtype,
                            slots.dtype,
                        )
                        pre_entry = self._wctx_graphs.get(pre_key)
                        pre_match = pre_entry is not None and _caches_match(pre_entry.caches, swa_caches)
                        if not pre_match:
                            self._capture_wctx_bucket(
                                pre_bucket, target_hidden, positions, slots, swa_caches, copy_live_inputs=False
                            )
                entry.graph.replay()
                return entry.output[:rows]
            if (
                self._w6t_fast_wctx_stage
                and target_hidden.is_contiguous()
                and positions.is_contiguous()
                and slots.is_contiguous()
                and (loc_k % 8) == 0
                and (loc_off % 8) == 0
            ):
                stage_off = 0 if (entry.use_local_cap and target_hidden.size(1) == loc_k) else loc_off
                ops.deepseek_v41_w6t_wctx_stage_inputs(
                    target_hidden,
                    positions,
                    slots,
                    entry.captured,
                    entry.positions,
                    entry.slots,
                    stage_off,
                )
            else:
                src_cap = (
                    target_hidden.narrow(1, loc_off, loc_k)
                    if (entry.use_local_cap and target_hidden.size(1) != loc_k)
                    else target_hidden
                )
                entry.captured[:rows].copy_(src_cap)
                entry.positions[:rows].copy_(positions)
                entry.slots[:rows].copy_(slots)
                if rows < bucket_rows:
                    entry.positions[rows:].zero_()
                    entry.slots[rows:].fill_(-1)
            entry.graph.replay()
            return entry.output[:rows]
        if layer_synchronizer is None and (self._w5t_tp8_wctx or self._w6s_fast_wctx) and rows <= 512:
            return self._run_fast_wctx(target_hidden, positions, slots, swa_caches)
        projected = self.main_norm(self.main_projection(_qdq(target_hidden)))
        rope = self._rope()
        for layer_id, (layer, cache) in enumerate(zip(self.layers, swa_caches, strict=True)):
            values = layer.attention.context_kv(projected, positions, rope)
            _commit_context(cache, slots, values)
            if layer_synchronizer is not None and layer_synchronizer.record_event(layer_id) is False:
                raise RuntimeError(f"DSV4.1 DSpark context write interrupted at layer {layer_id}")
        return projected

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: DsparkSwaMetadata,
        *,
        allow_fused: bool = False,
    ) -> torch.Tensor:
        if self.embed_tokens is None:
            raise RuntimeError("DSV4.1 DSpark draft embedding must be loaded or shared before the first proposal")
        hidden = self.embed_tokens(input_ids.long())
        if self.cfg.tp_size > 1 and hidden.shape[-1] != self.cfg.hidden_size:
            gathered = _dsv41_allgather(hidden) if allow_fused and hidden.device.type == "musa" else None
            if gathered is not None:
                hidden = gathered.transpose(0, 1).reshape(hidden.size(0), self.cfg.hidden_size)
            else:
                hidden = distributed.tp_all_gather(hidden, dim=-1, world_size=self.cfg.tp_size)
        if (
            allow_fused
            and hidden.device.type == "musa"
            and hidden.dtype == torch.bfloat16
            and self.cfg.hc_mult == 4
            and (hidden.size(1) % 8) == 0
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_draft_init_mhc_hidden_pre")
        ):
            hidden, carried_pre = ops.deepseek_v41_draft_init_mhc_hidden_pre(hidden)
        else:
            hidden = hidden.unsqueeze(1).expand(-1, self.cfg.hc_mult, -1).contiguous()
            carried_pre = torch.zeros(hidden.shape[:2], dtype=torch.float32, device=hidden.device)
            carried_pre[:, 0] = 1.0
        rope = self._rope()
        carried_norm: torch.Tensor | None = None
        num_layers = len(self.layers)
        for idx, layer in enumerate(self.layers):
            next_norm_spec: tuple[torch.Tensor, float] | None = None
            if allow_fused:
                if idx + 1 < num_layers:
                    next_norm_spec = (self.layers[idx + 1].input_norm.weight, self.cfg.rms_norm_eps)
                else:
                    next_norm_spec = (self.norm.weight, self.cfg.rms_norm_eps)
            hidden, carried_pre, carried_norm = layer(
                hidden,
                carried_pre,
                input_ids,
                positions,
                rope,
                metadata,
                precomputed_input_norm=carried_norm,
                next_norm_spec=next_norm_spec,
                allow_fused=allow_fused,
            )
        if carried_norm is not None:
            return carried_norm
        return self.norm(ops.deepseek_v4_hc_pre_combine(hidden, carried_pre, None))


class DeepseekV41DsparkForCausalLM(PyModelBase):
    """Python draft body plus checkpoint-owned LM and Markov heads."""

    _head_fp8_t: torch.Tensor | None = None
    _head_col_scale: torch.Tensor | None = None

    def __init__(
        self,
        config: Mapping[str, object],
        dtype: object = None,
        device: object = None,
    ) -> None:
        super().__init__()
        merged = merge_text_config(config)
        self.cfg = DeepseekV41DsparkConfig.from_dict(merged)
        self.cfg.validate()
        resolved_dtype = self.resolve_dtype(dtype or merged.get("dtype") or merged.get("torch_dtype"))
        if resolved_dtype != torch.bfloat16:
            raise ValueError("DSV4.1 DSpark requires BF16 activations")
        self.device = torch.device(device if device is not None else str(merged.get("device", "musa")))
        sparse_path = str(merged.get("dspark_sparse_attention_path") or "")
        if self.device.type == "musa" and not sparse_path:
            raise ValueError("DSV4.1 DSpark requires dspark_sparse_attention_path on MUSA")
        if self.device.type == "musa" and self.cfg.dp_size != 1:
            raise NotImplementedError("DSV4.1 DSpark Python draft currently requires TP attention with DP size 1")
        self.enable_disagg_pd = bool(merged.get("enable_disagg_pd", False))
        self.instance_role = str(merged.get("instance_role", "DEFAULT")).upper()
        is_pd_prefill = self.enable_disagg_pd and self.instance_role == "PREFILL"
        self.model = DeepseekV41DsparkModel(
            self.cfg,
            self.device,
            sparse_path,
            enable_wctx_graph=not is_pd_prefill,
        )
        self.lm_head: nn.Module | None = None
        self.markov_embed = nn.Embedding(
            self.cfg.vocab_size, self.cfg.markov_rank, dtype=torch.bfloat16, device=self.device
        )
        self.markov_head = nn.Linear(
            self.cfg.markov_rank,
            self.cfg.vocab_size,
            bias=False,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.confidence_head = (
            nn.Linear(
                self.cfg.hidden_size + self.cfg.markov_rank,
                1,
                bias=False,
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.cfg.enable_confidence_head
            else None
        )
        self._loaded = False
        self._markov_head_shard: torch.Tensor | None = None
        self._head_fp8_t: torch.Tensor | None = None
        self._head_col_scale: torch.Tensor | None = None
        self._tree_graphs: OrderedDict[tuple[int, int, bool], _DraftTreeGraphEntry] = OrderedDict()
        self._tree_graph_stream: object | None = None
        self._tree_graph_pool: object | None = None
        self._ring_cols_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}
        self._tree_conf_margin = _parse_float_env("XLLM_DSV41_TREE_CONF_MARGIN", 0.65)
        self._tree_d1_bias = _parse_float_env("XLLM_DSV41_TREE_D1_BIAS", 2.0)

    def reset_graphs(self) -> None:
        for entry in self._tree_graphs.values():
            _sync_graph_entry(self.device, entry.stream)
            entry.graph.reset()
        self._tree_graphs.clear()
        self._tree_graph_pool = None
        self.model.reset_graphs()

    @property
    def draft_query_width(self) -> int:
        return self.cfg.proposal_width

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if input_embedding is not None:
            raise ValueError("DSV4.1 DSpark proposal uses draft embeddings and takes target hidden through context KV")
        if input_ids.ndim != 1 or positions.shape != input_ids.shape or not input_ids.numel():
            raise ValueError("DSV4.1 DSpark proposal needs nonempty token and position vectors of the same size")
        if not self._loaded:
            raise RuntimeError("DSV4.1 DSpark draft checkpoint has not been loaded")
        metadata = get_execution_context(DsparkSwaMetadata)
        if metadata is None or metadata.block_table.shape[0] * metadata.query_width != input_ids.numel():
            raise ValueError("DSV4.1 DSpark proposal width and SWA metadata disagree with the input rows")
        return self.model(input_ids, positions, metadata)

    def can_execute_graph(self, inputs: ModelInput) -> bool:
        del inputs
        # The first draft route runs eagerly. Capture requires persistent draft SWA metadata.
        return False

    def can_propose_tree_fused(self, input_ids: torch.Tensor, metadata: DsparkSwaMetadata) -> bool:
        return (
            self._loaded
            and (metadata.tree_verify or metadata.fused_linear_draft)
            and self.lm_head is not None
            and self._markov_head_shard is not None
            and metadata.query_width == 5
            and self.cfg.tp_size == 8
            and input_ids.device.type == "musa"
        )

    def _copy_graph_ring_table(
        self,
        target: torch.Tensor,
        source: torch.Tensor,
        stage: torch.Tensor | None = None,
    ) -> None:
        if source.size(1) == target.size(1):
            target.copy_(source)
            return
        key = (target.size(1), source.size(1), source.device)
        cols = self._ring_cols_cache.get(key)
        if cols is None:
            cols = torch.arange(target.size(1), dtype=torch.int64, device=source.device).remainder(source.size(1))
            self._ring_cols_cache[key] = cols
        if source.dtype == target.dtype:
            torch.index_select(source, 1, cols, out=target)
        elif stage is not None and stage.dtype == source.dtype and stage.shape == target.shape:
            torch.index_select(source, 1, cols, out=stage)
            target.copy_(stage)
        else:
            target.copy_(source.index_select(1, cols))

    def _project_draft_local_logits(self, hidden: torch.Tensor, batch: int) -> torch.Tensor:
        assert self.lm_head is not None
        m_rows = hidden.size(0)
        if (
            self._head_fp8_t is not None
            and self._head_col_scale is not None
            and m_rows > 0
            and hidden.dtype == torch.bfloat16
            and hidden.device.type == "musa"
            and hasattr(torch.ops.xllm_ops, "deepseek_v41_mk_bf16_to_rowwise_fp8_pad16")
        ):
            xf, xs = ops.deepseek_v41_mk_bf16_to_rowwise_fp8_pad16(hidden)
            out = torch._scaled_mm(
                xf,
                self._head_fp8_t,
                scale_a=xs,
                scale_b=self._head_col_scale,
                out_dtype=torch.bfloat16,
            )
            return out[:m_rows].view(batch, 5, -1)
        head_weight = self.lm_head.weight
        if 0 < m_rows < 16:
            h_pad = torch.zeros((16, hidden.size(1)), dtype=hidden.dtype, device=hidden.device)
            h_pad[:m_rows].copy_(hidden)
            return F.linear(h_pad, head_weight)[:m_rows].view(batch, 5, -1)
        return F.linear(hidden, head_weight).view(batch, 5, -1)

    def propose_tree_2b_fused(self, hidden: torch.Tensor, anchor_tokens: torch.Tensor) -> torch.Tensor:
        """Compute 2-branch DSpark [a0..a4, b0, b1, flags] without full-vocab all-gather."""
        import xllm_runtime

        assert self.lm_head is not None
        assert self._markov_head_shard is not None
        batch = anchor_tokens.size(0)
        local_logits = self._project_draft_local_logits(hidden, batch)
        vocab_offset = self.cfg.tp_rank * local_logits.size(2)
        world = self.cfg.tp_size
        markov_embed = self.markov_embed.weight
        markov_head_shard = self._markov_head_shard
        fp32_logits = False
        conf_margin = getattr(self, "_tree_conf_margin", 0.65)
        d1_bias = getattr(self, "_tree_d1_bias", 2.0)

        prev_buf = anchor_tokens.to(torch.int64).clone()
        prev_alt = torch.empty((batch,), dtype=torch.int64, device=hidden.device)
        out_ids = torch.empty((batch, 8), dtype=torch.int64, device=hidden.device)
        packed_buf = torch.empty((batch, 4), dtype=torch.int32, device=hidden.device)
        margin0 = torch.empty((batch,), dtype=torch.float32, device=hidden.device)
        best_depth = torch.empty((batch,), dtype=torch.int32, device=hidden.device)

        def _allgather_packed() -> torch.Tensor:
            gathered = xllm_runtime.dsv41_allgather(packed_buf)
            if gathered is not None:
                return gathered.view(world, batch, 4)
            return distributed.tp_all_gather(packed_buf.unsqueeze(0), dim=0, world_size=world).view(world, batch, 4)

        def _reduce_argmax(prev_target: torch.Tensor, step_col: int) -> None:
            if not xllm_runtime.dsv41_allgather_argmax(packed_buf, prev_target, out_ids, step_col):
                ops.deepseek_v41_dspark_reduce_tp_argmax_packed(_allgather_packed(), prev_target, out_ids, step_col)

        # Step k=0: Top-2 -> a0 (col 0) & b0 (col 5) + margin0
        ops.deepseek_v41_w8o_dspark_markov_local_pack_top2(
            local_logits.select(1, 0),
            prev_buf,
            markov_embed,
            markov_head_shard,
            vocab_offset,
            fp32_logits,
            packed_buf,
        )
        ops.deepseek_v41_w8o_dspark_reduce_tp_top2_packed(
            _allgather_packed(), prev_buf, prev_alt, out_ids, conf_margin, margin0
        )
        ops.deepseek_v41_w8o_dspark_markov_local_pack_top2(
            local_logits.select(1, 1),
            prev_buf,
            markov_embed,
            markov_head_shard,
            vocab_offset,
            fp32_logits,
            packed_buf,
        )
        ops.deepseek_v41_w8t_dspark_reduce_tp_top2_depth1(
            _allgather_packed(), margin0, prev_buf, prev_alt, best_depth, out_ids, conf_margin, d1_bias
        )
        for step_k in range(2, 5):
            ops.deepseek_v41_dspark_markov_local_pack_argmax(
                local_logits.select(1, step_k),
                prev_buf,
                markov_embed,
                markov_head_shard,
                vocab_offset,
                fp32_logits,
                packed_buf,
            )
            _reduce_argmax(prev_buf, step_k)
        ops.deepseek_v41_w8t_dspark_markov_local_pack_argmax_sel(
            local_logits,
            best_depth,
            prev_alt,
            markov_embed,
            markov_head_shard,
            vocab_offset,
            fp32_logits,
            packed_buf,
        )
        _reduce_argmax(prev_alt, 6)
        return out_ids

    def propose_linear_fused(self, hidden: torch.Tensor, anchor_tokens: torch.Tensor) -> torch.Tensor:
        """Compute greedy linear DSpark [a0..a4] without full-vocab all-gather."""
        import xllm_runtime

        assert self.lm_head is not None
        assert self._markov_head_shard is not None
        batch = anchor_tokens.size(0)
        if batch > 1:
            hidden_k = hidden.view(batch, 5, -1).transpose(0, 1).contiguous().view(batch * 5, -1)
            local_logits_k = self._project_draft_local_logits(hidden_k, batch).view(5, batch, -1)
        else:
            local_logits_k = self._project_draft_local_logits(hidden, batch).view(5, batch, -1)
        vocab_offset = self.cfg.tp_rank * local_logits_k.size(2)
        world = self.cfg.tp_size
        markov_embed = self.markov_embed.weight
        markov_head_shard = self._markov_head_shard
        fp32_logits = False

        prev_buf = anchor_tokens.to(torch.int64).clone()
        out_ids = torch.empty((batch, 5), dtype=torch.int64, device=hidden.device)
        packed_buf = torch.empty((batch, 4), dtype=torch.int32, device=hidden.device)

        def _allgather_packed() -> torch.Tensor:
            gathered = xllm_runtime.dsv41_allgather(packed_buf)
            if gathered is not None:
                return gathered.view(world, batch, 4)
            return distributed.tp_all_gather(packed_buf.unsqueeze(0), dim=0, world_size=world).view(world, batch, 4)

        def _reduce_argmax(prev_target: torch.Tensor, step_col: int) -> None:
            if not xllm_runtime.dsv41_allgather_argmax(packed_buf, prev_target, out_ids, step_col):
                ops.deepseek_v41_dspark_reduce_tp_argmax_packed(_allgather_packed(), prev_target, out_ids, step_col)

        for step_k in range(5):
            ops.deepseek_v41_dspark_markov_local_pack_argmax(
                local_logits_k[step_k],
                prev_buf,
                markov_embed,
                markov_head_shard,
                vocab_offset,
                fp32_logits,
                packed_buf,
            )
            _reduce_argmax(prev_buf, step_k)
        return out_ids

    def _replay_padded_tree_graph(
        self,
        padded_key: tuple[int, int, bool],
        padded_entry: _DraftTreeGraphEntry,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: DsparkSwaMetadata,
    ) -> torch.Tensor:
        batch = metadata.block_table.size(0)
        bucket_batch = padded_key[0]
        pad_reqs = bucket_batch - batch
        qw = metadata.query_width
        self._tree_graphs.move_to_end(padded_key)
        padded_entry.tokens.narrow(0, 0, batch * qw).copy_(input_ids)
        padded_entry.tokens.narrow(0, batch * qw, pad_reqs * qw).zero_()
        padded_entry.positions.narrow(0, 0, batch * qw).copy_(positions)
        pad_pos = torch.arange(qw, dtype=positions.dtype, device=positions.device).repeat(pad_reqs)
        padded_entry.positions.narrow(0, batch * qw, pad_reqs * qw).copy_(pad_pos)
        self._copy_graph_ring_table(
            padded_entry.table.narrow(0, 0, batch),
            metadata.block_table,
            padded_entry.table_stage.narrow(0, 0, batch) if padded_entry.table_stage is not None else None,
        )
        padded_entry.table.narrow(0, batch, pad_reqs).zero_()
        padded_entry.previous_contexts.narrow(0, 0, batch).copy_(metadata.previous_contexts)
        padded_entry.previous_contexts.narrow(0, batch, pad_reqs).zero_()
        padded_entry.graph.replay()
        return padded_entry.tree_out.narrow(0, 0, batch)

    def forward_tree_2b(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: DsparkSwaMetadata,
    ) -> torch.Tensor:
        """Run fused Draft + sharded LM head + packed Markov tree/linear (graphed for B=1..16)."""
        batch = metadata.block_table.size(0)
        raw_cols = metadata.block_table.size(1)
        if raw_cols <= _DRAFT_GRAPH_TABLE_COLS:
            table_cols = _DRAFT_GRAPH_TABLE_COLS
        elif raw_cols <= _DRAFT_GRAPH_LONG_TABLE_COLS:
            table_cols = _DRAFT_GRAPH_LONG_TABLE_COLS
        else:
            table_cols = ((raw_cols + 127) // 128) * 128
        is_tree = metadata.tree_verify
        use_graph = (
            1 <= batch <= _DRAFT_GRAPH_MAX_BATCH
            and input_ids.device.type == "musa"
            and not torch.musa.is_current_stream_capturing()
        )
        if not use_graph:
            hidden = self.model(input_ids, positions, metadata, allow_fused=True)
            anchors = input_ids.view(batch, metadata.query_width).select(1, 0)
            return self.propose_tree_2b_fused(hidden, anchors) if is_tree else self.propose_linear_fused(hidden, anchors)

        key = (batch, table_cols, is_tree)
        entry = self._tree_graphs.get(key)
        caches_match = entry is not None and _caches_match(entry.caches, metadata.caches)
        if (
            (entry is None or not caches_match)
            and not metadata.is_graph_warmup
            and batch > 16
            and _DRAFT_PAD_TO_CAPTURED_BUCKET
        ):
            padded_key: tuple[int, int, bool] | None = None
            padded_entry: _DraftTreeGraphEntry | None = None
            for cand_key, cand_entry in self._tree_graphs.items():
                cand_b, cand_cols, cand_tree = cand_key
                if (
                    batch < cand_b <= _DRAFT_GRAPH_MAX_BATCH
                    and cand_cols == table_cols
                    and cand_tree == is_tree
                    and _caches_match(cand_entry.caches, metadata.caches)
                    and (padded_key is None or cand_b < padded_key[0])
                ):
                    padded_key = cand_key
                    padded_entry = cand_entry
            if padded_key is not None and padded_entry is not None:
                return self._replay_padded_tree_graph(padded_key, padded_entry, input_ids, positions, metadata)
        if entry is None or not caches_match:
            import xllm_runtime

            cap_batch = (
                _snap_draft_capture_batch(batch)
                if (not metadata.is_graph_warmup and batch > 16 and _DRAFT_PAD_TO_CAPTURED_BUCKET)
                else batch
            )
            cap_key = (cap_batch, table_cols, is_tree)
            existing_cap = self._tree_graphs.get(cap_key)
            if existing_cap is not None:
                _sync_graph_entry(self.device, existing_cap.stream)
                existing_cap.graph.reset()
                del self._tree_graphs[cap_key]
            qw = metadata.query_width
            tok_buf = torch.zeros((cap_batch * qw,), dtype=torch.int64, device=input_ids.device)
            pos_buf = torch.zeros((cap_batch * qw,), dtype=torch.int64, device=positions.device)
            tbl_buf = torch.zeros((cap_batch, table_cols), dtype=torch.int64, device=metadata.block_table.device)
            ctx_buf = torch.zeros((cap_batch,), dtype=torch.int64, device=metadata.previous_contexts.device)
            tok_buf.narrow(0, 0, batch * qw).copy_(input_ids)
            pos_buf.narrow(0, 0, batch * qw).copy_(positions)
            if cap_batch > batch:
                pad_pos = torch.arange(qw, dtype=positions.dtype, device=positions.device).repeat(cap_batch - batch)
                pos_buf.narrow(0, batch * qw, (cap_batch - batch) * qw).copy_(pad_pos)
            tbl_stage = (
                torch.empty((cap_batch, table_cols), dtype=metadata.block_table.dtype, device=metadata.block_table.device)
                if metadata.block_table.dtype != tbl_buf.dtype
                else None
            )
            self._copy_graph_ring_table(
                tbl_buf.narrow(0, 0, batch),
                metadata.block_table,
                tbl_stage.narrow(0, 0, batch) if tbl_stage is not None else None,
            )
            ctx_buf.narrow(0, 0, batch).copy_(metadata.previous_contexts)
            static_meta = DsparkSwaMetadata(
                metadata.caches, tbl_buf, ctx_buf, qw, is_tree, not is_tree
            )

            def _body() -> torch.Tensor:
                hidden = self.model(tok_buf, pos_buf, static_meta, allow_fused=True)
                anchors = tok_buf.view(cap_batch, qw).select(1, 0)
                return (
                    self.propose_tree_2b_fused(hidden, anchors)
                    if is_tree
                    else self.propose_linear_fused(hidden, anchors)
                )

            caller = torch.musa.current_stream()
            if self._tree_graph_stream is None:
                self._tree_graph_stream = torch.musa.Stream()
            cap_stream = self._tree_graph_stream
            caller.synchronize()
            cap_stream.synchronize()
            max_entries = 192
            while max_entries > 0 and len(self._tree_graphs) >= max_entries:
                evicted_key, evicted_entry = self._tree_graphs.popitem(last=False)
                _sync_graph_entry(self.device, evicted_entry.stream)
                evicted_entry.graph.reset()
                if self.cfg.tp_rank == 0:
                    logger.info(f"V41_PY_DRAFT_GRAPH_LRU_EVICT key={evicted_key} cap={max_entries}")
            if self._tree_graph_pool is None:
                self._tree_graph_pool = torch.musa.graph_pool_handle()
            dev_idx = self.device.index if self.device.index is not None else torch.musa.current_device()
            graph = torch.musa.MUSAGraph()
            with torch.musa.stream(cap_stream), xllm_runtime.DeviceCaptureGuard(dev_idx):
                for _ in range(2):
                    _body()
                    cap_stream.synchronize()
                with torch.musa.graph(
                    graph,
                    pool=self._tree_graph_pool,
                    stream=cap_stream,
                    capture_error_mode="relaxed",
                ):
                    tree_out = _body()
                cap_stream.synchronize()
                xllm_runtime.finalize_dsv41_custom_allreduce_graphs()
            graph._dsv41_capture_inputs = (tok_buf, pos_buf, tbl_buf, ctx_buf, static_meta)
            entry = _DraftTreeGraphEntry(
                tok_buf, pos_buf, tbl_buf, ctx_buf, metadata.caches, graph, cap_stream, tree_out, tbl_stage
            )
            logger.info(
                f"V41_PY_DRAFT_TREE_GRAPH_CAPTURED batch={cap_batch} real_batch={batch} table_cols={table_cols} "
                f"raw_cols={raw_cols} tree={int(is_tree)}"
            )
            self._tree_graphs[cap_key] = entry
            entry.graph.replay()
            return entry.tree_out.narrow(0, 0, batch) if cap_batch > batch else entry.tree_out

        self._tree_graphs.move_to_end(key)
        entry.tokens.copy_(input_ids)
        entry.positions.copy_(positions)
        self._copy_graph_ring_table(entry.table, metadata.block_table, entry.table_stage)
        entry.previous_contexts.copy_(metadata.previous_contexts)
        entry.graph.replay()
        return entry.tree_out

    @torch.inference_mode()
    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        caches: Sequence[object],
        layer_synchronizer: LayerSynchronizer | None,
    ) -> torch.Tensor:
        if not self._loaded:
            raise RuntimeError("DSV4.1 DSpark draft checkpoint has not been loaded")
        return self.model.write_context_kv(target_hidden, positions, slots, caches, layer_synchronizer)

    @torch.no_grad()
    def dspark_markov_bias(self, previous: torch.Tensor) -> torch.Tensor:
        return self.markov_head(self.markov_embed(previous.long()))

    def has_dspark_confidence_head(self) -> bool:
        return self.confidence_head is not None

    @torch.inference_mode()
    def dspark_confidence_probs(self, hidden: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        if self.confidence_head is None:
            raise RuntimeError("DSV4.1 DSpark confidence head is disabled")
        features = torch.cat((hidden, self.markov_embed(previous.long())), dim=-1)
        return self.confidence_head(features).squeeze(-1).float().sigmoid()

    @torch.no_grad()
    def load_weights(
        self,
        state_dicts: Sequence[Mapping[str, torch.Tensor] | StateDict],
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        tp_rank = self.cfg.tp_rank if tp_rank is None else tp_rank
        tp_size = self.cfg.tp_size if tp_size is None else tp_size
        if tp_rank != self.cfg.tp_rank or tp_size != self.cfg.tp_size:
            raise ValueError("DSV4.1 DSpark checkpoint TP rank/size disagrees with the model")
        loader = _DraftWeightLoader(state_dicts, tp_rank, tp_size)
        final = f"mtp.{self.cfg.n_draft_layers - 1}"
        if loader.lookup("mtp.0.embed.weight", "embed.weight") is not None:
            embedding = nn.Embedding(
                self.cfg.vocab_size,
                self.cfg.hidden_size // tp_size,
                dtype=torch.bfloat16,
                device=self.device,
            )
            loader.copy(embedding.weight, "mtp.0.embed.weight", "embed.weight", shard_dim=1)
            self.model.embed_tokens = embedding
        if loader.lookup(f"{final}.head.weight", "head.weight") is not None:
            head = ColumnParallelLinear(
                self.cfg.hidden_size,
                self.cfg.vocab_size // tp_size,
                tp_size,
                gather_output=True,
                dtype=torch.bfloat16,
                device=self.device,
            )
            loader.copy(head.weight, f"{final}.head.weight", "head.weight", shard_dim=0)
            self.lm_head = head
        loader.copy_dense(self.model.main_projection.weight, "mtp.0.main_proj")
        loader.copy(self.model.main_norm.weight, "mtp.0.main_norm.weight")
        loader.copy(self.model.norm.weight, f"{final}.norm.weight")
        loader.copy(self.markov_embed.weight, f"{final}.markov_head.embed.weight")
        loader.copy(self.markov_head.weight, f"{final}.markov_head.head.weight")
        if tp_size > 1 and self.markov_head.weight.size(0) % tp_size == 0:
            local_v = self.markov_head.weight.size(0) // tp_size
            self._markov_head_shard = self.markov_head.weight.narrow(0, tp_rank * local_v, local_v).contiguous()
        else:
            self._markov_head_shard = self.markov_head.weight
        if self.confidence_head is not None:
            loader.copy(self.confidence_head.weight, f"{final}.confidence_head.proj.weight")
        for layer_id, layer in enumerate(self.model.layers):
            layer.load_weights(loader, f"mtp.{layer_id}.")
        is_native_fp4 = any(getattr(layer.moe, "_is_native_fp4", False) for layer in self.model.layers)
        if (
            self.lm_head is not None
            and parse_bool_env("XLLM_DSV41_MK_DRAFT_FP8_HEAD", not is_native_fp4)
            and self.device.type == "musa"
            and self.lm_head.weight.dtype == torch.bfloat16
            and self.lm_head.weight.size(0) % 16 == 0
            and self.lm_head.weight.size(1) % 16 == 0
        ):
            wf = self.lm_head.weight.to(torch.float32)
            sc = (wf.abs().max(dim=1, keepdim=True).values / 448.0).clamp_min(1.0e-12)
            q = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self._head_fp8_t = q.t()
            self._head_col_scale = sc.t().contiguous()
            if self.cfg.tp_rank == 0:
                logger.info(
                    f"V41_PY_MK_DRAFT_FP8_HEAD_READY N={self.lm_head.weight.size(0)} K={self.lm_head.weight.size(1)}"
                )
        self.model._prepare_fast_wctx()
        if self.device.type == "musa":
            if is_native_fp4:
                from xllm.python_v2.platforms.musa.ops.mate.deepseek_v41 import warmup_fp4_kernels

                first_moe = self.model.layers[0].moe
                warmup_fp4_kernels(
                    self.device,
                    down_input_scale=first_moe._fp4_down_input_scale,
                    gu_so_path=first_moe._fp4_gu_so,
                    dn_so_path=first_moe._fp4_dn_so,
                )
            else:
                from xllm.python_v2.platforms.musa.ops.mate.deepseek_v41 import warmup_w4a8_masked_gemm

                # Draft still uses eager execution, so the pipeline may skip graph warmup.
                warmup_w4a8_masked_gemm()
        gc.collect()
        if self.device.type == "musa" and hasattr(torch.musa, "empty_cache"):
            torch.musa.empty_cache()
        self._loaded = True


__all__ = [
    "DeepseekV41DsparkConfig",
    "DeepseekV41DsparkForCausalLM",
    "DeepseekV41DsparkModel",
    "DsparkSwaMetadata",
    "bind_dspark_swa_caches",
]
