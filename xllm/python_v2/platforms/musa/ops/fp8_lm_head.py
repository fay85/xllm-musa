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

"""MUSA 128x128 block-FP8 target and compact draft LM heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.logger import logger
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.tilelang.fp8 import fp8_linear

_BLOCK_SIZE = 128
_FP8_E4M3_MAX = 448.0


def get_musa_mtp_lm_head_config() -> tuple[bool, str, bool]:
    op = getattr(torch.ops.xllm_ops, "musa_mtp_lm_head_config", None)
    if op is None:
        return False, "", False
    enable_draft, vocab_path, enable_target = op()
    return bool(enable_draft), str(vocab_path), bool(enable_target)


def musa_skip_lm_head_gather() -> bool:
    op = getattr(torch.ops.xllm_ops, "musa_skip_lm_head_gather", None)
    if op is None:
        return False
    return bool(op())


@torch.no_grad()
def quantize_weight_block_fp8(
    weight_bf16: torch.Tensor, *, chunk_rows: int = 8192
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a [N, K] BF16 matrix into 128x128 block-FP8 + FP32 scales."""
    if weight_bf16.ndim != 2:
        raise ValueError("FP8 LM head quantization expects a 2D weight matrix")
    rows, cols = weight_bf16.shape
    if rows == 0 or cols == 0 or rows % _BLOCK_SIZE != 0 or cols % _BLOCK_SIZE != 0:
        raise ValueError(f"FP8 LM head shape {tuple(weight_bf16.shape)} must be positive multiples of {_BLOCK_SIZE}")
    chunk_rows = max(_BLOCK_SIZE, (chunk_rows // _BLOCK_SIZE) * _BLOCK_SIZE)
    q_weight = torch.empty((rows, cols), dtype=torch.float8_e4m3fn, device=weight_bf16.device)
    q_scales = torch.empty((rows // _BLOCK_SIZE, cols // _BLOCK_SIZE), dtype=torch.float32, device=weight_bf16.device)
    k_blocks = cols // _BLOCK_SIZE
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        n_blocks = (r1 - r0) // _BLOCK_SIZE
        block = (
            weight_bf16.narrow(0, r0, r1 - r0).contiguous().view(n_blocks, _BLOCK_SIZE, k_blocks, _BLOCK_SIZE).float()
        )
        amax = block.abs().amax(dim=(1, 3)).clamp_min(1e-10)
        scale = amax / _FP8_E4M3_MAX
        quant = (block / scale[:, None, :, None]).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        q_weight.narrow(0, r0, r1 - r0).copy_(quant.view(r1 - r0, cols))
        q_scales.narrow(0, r0 // _BLOCK_SIZE, n_blocks).copy_(scale)
    return q_weight, q_scales


def load_draft_vocab_ids(path: str, vocab_size: int, tp_size: int) -> torch.Tensor:
    """Load sorted unique draft token IDs, aligned cleanly across TP shards."""
    with open(path, encoding="utf-8") as handle:
        tokens = [int(tok) for tok in handle.read().split()]
    if not tokens:
        raise ValueError(f"MTP draft vocab file {path} is empty")
    for token_id in tokens:
        if not 0 <= token_id < vocab_size:
            raise ValueError(f"MTP draft vocab id {token_id} is outside [0, {vocab_size}) in {path}")
    unique_tokens = sorted(set(tokens))
    if len(unique_tokens) != len(tokens):
        raise ValueError(f"Duplicate token id in MTP draft vocab file {path}")
    align = _BLOCK_SIZE * max(1, tp_size)
    kept = (len(unique_tokens) // align) * align
    if kept <= 0:
        raise ValueError(f"MTP draft vocab count {len(unique_tokens)} is smaller than alignment {align}")
    if kept < len(unique_tokens):
        logger.warning(
            "MTP draft vocab: truncating global ids from %d to %d (multiple of %d)",
            len(unique_tokens),
            kept,
            align,
        )
        unique_tokens = unique_tokens[:kept]
    return torch.tensor(unique_tokens, dtype=torch.long)


class MusaFP8TargetLMHead(nn.Module):
    """FP8 GEMM LM head with Top-K BF16 rescoring on the active target shard."""

    def __init__(
        self,
        bf16_weight: torch.Tensor,
        *,
        tp_size: int,
        rescore_top_k: int = 8,
    ) -> None:
        super().__init__()
        if bf16_weight.ndim != 2 or bf16_weight.dtype != torch.bfloat16 or not bf16_weight.is_contiguous():
            raise ValueError("MusaFP8TargetLMHead requires a contiguous BF16 [local_vocab, hidden] weight")
        self.tp_size = tp_size
        self.rescore_top_k = rescore_top_k
        # Borrow the model's loaded BF16 lm_head.weight without duplicating it.
        self.register_buffer("bf16_weight", bf16_weight, persistent=False)
        weight_fp8, weight_scale = quantize_weight_block_fp8(bf16_weight)
        self.register_buffer("weight_fp8", weight_fp8)
        self.register_buffer("weight_scale", weight_scale)

    def forward(self, hidden: torch.Tensor, *, skip_gather: bool = False) -> torch.Tensor:
        if hidden.shape[0] == 0:
            cols = self.weight_fp8.shape[0] * (self.tp_size if self.tp_size > 1 and not skip_gather else 1)
            return hidden.new_empty((0, cols))
        hidden = hidden.contiguous()
        logits = fp8_linear(hidden, self.weight_fp8, self.weight_scale)
        if self.rescore_top_k > 0 and logits.device.type == "musa" and hidden.dtype == torch.bfloat16:
            torch.ops.xllm_ops.rescore_top_logits(hidden, self.bf16_weight, logits, self.rescore_top_k)
        if self.tp_size > 1 and not skip_gather:
            logits = distributed.tp_all_gather(logits, dim=-1, world_size=self.tp_size)
        return logits


class MusaCompactFP8DraftLMHead(nn.Module):
    """Balanced-sharded FP8 compact-vocab draft LM head for greedy argmax."""

    def __init__(
        self,
        local_bf16_weight: torch.Tensor,
        *,
        tp_size: int,
        global_ids: torch.Tensor | None,
        use_fp8: bool,
    ) -> None:
        super().__init__()
        self.tp_size = tp_size
        self.use_fp8 = use_fp8 and (
            local_bf16_weight.shape[0] % _BLOCK_SIZE == 0 and local_bf16_weight.shape[1] % _BLOCK_SIZE == 0
        )
        if global_ids is not None:
            self.register_buffer("global_ids", global_ids.contiguous())
        else:
            self.global_ids = None
        if self.use_fp8:
            weight_fp8, weight_scale = quantize_weight_block_fp8(local_bf16_weight)
            self.register_buffer("weight_fp8", weight_fp8)
            self.register_buffer("weight_scale", weight_scale)
            self.weight_bf16 = None
        else:
            self.register_buffer("weight_bf16", local_bf16_weight.contiguous())
            self.weight_fp8 = None
            self.weight_scale = None

    @classmethod
    def from_full_weight(
        cls,
        full_weight: torch.Tensor,
        *,
        tp_rank: int,
        tp_size: int,
        device: torch.device,
        vocab_path: str,
        use_fp8: bool,
    ) -> MusaCompactFP8DraftLMHead:
        vocab_size = full_weight.shape[0]
        if vocab_path:
            global_ids_cpu = load_draft_vocab_ids(vocab_path, vocab_size, tp_size)
            local_count = global_ids_cpu.numel() // tp_size
            local_ids = global_ids_cpu.narrow(0, tp_rank * local_count, local_count).contiguous()
            if full_weight.device.type == "cpu":
                local_bf16 = full_weight.index_select(0, local_ids).to(device=device, dtype=torch.bfloat16)
            else:
                local_bf16 = full_weight.index_select(0, local_ids.to(full_weight.device)).to(
                    device=device, dtype=torch.bfloat16
                )
            global_ids = global_ids_cpu.to(device=device, dtype=torch.long)
        else:
            local_count = vocab_size // tp_size
            local_bf16 = full_weight.narrow(0, tp_rank * local_count, local_count).to(
                device=device, dtype=torch.bfloat16
            )
            global_ids = None
        return cls(local_bf16, tp_size=tp_size, global_ids=global_ids, use_fp8=use_fp8)

    def greedy_tokens(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.use_fp8:
            logits = fp8_linear(hidden, self.weight_fp8, self.weight_scale)
        else:
            logits = F.linear(hidden, self.weight_bf16)
        compact_ids = distributed.tp_argmax(logits, self.tp_size)
        if self.global_ids is not None:
            return self.global_ids.index_select(0, compact_ids)
        return compact_ids
