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

"""Qwen4 decoder and parallel topology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .weights import gqa_head_split


@dataclass
class Qwen4Config:
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    max_position_embeddings: int
    vocab_size: int
    layer_types: list[str]
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    num_experts: int
    num_experts_per_tok: int
    norm_topk_prob: bool
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    tp_size: int
    tp_rank: int
    dp_size: int
    dp_rank: int
    world_size: int
    moe_tp_size: int
    moe_tp_rank: int
    ep_size: int
    ep_rank: int
    sequence_parallel_enabled: bool

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Qwen4Config:
        def pick(*keys: str, default: Any = None) -> Any:
            for key in keys:
                if key in d and d[key] is not None:
                    return d[key]
            return default

        n_layers = int(pick("n_layers", "num_hidden_layers", default=0))
        interval = int(pick("full_attention_interval", default=4))
        layer_types = list(pick("layer_types", default=[]))
        if not layer_types:
            layer_types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n_layers)]
        if len(layer_types) != n_layers:
            raise ValueError("layer_types must contain one entry per hidden layer")

        hidden_size = int(pick("hidden_size", default=0))
        n_heads = int(pick("n_heads", "num_attention_heads", default=0))
        tp_size = int(pick("tp_size", default=1))
        dp_size = int(pick("dp_size", default=1))
        world_size = int(pick("world_size", default=tp_size * dp_size))
        ep_size = int(pick("ep_size", default=1))
        num_experts = int(pick("num_experts", "n_routed_experts", default=0))
        return cls(
            hidden_size=hidden_size,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=int(pick("n_kv_heads", "num_key_value_heads", default=0)),
            head_dim=int(pick("head_dim", default=hidden_size // n_heads)),
            rms_norm_eps=float(pick("rms_norm_eps", default=1e-6)),
            max_position_embeddings=int(pick("max_position_embeddings", default=262144)),
            vocab_size=int(pick("vocab_size", default=248320)),
            layer_types=layer_types,
            linear_conv_kernel_dim=int(pick("linear_conv_kernel_dim", default=4)),
            linear_key_head_dim=int(pick("linear_key_head_dim", default=128)),
            linear_value_head_dim=int(pick("linear_value_head_dim", default=128)),
            linear_num_key_heads=int(pick("linear_num_key_heads", default=16)),
            linear_num_value_heads=int(pick("linear_num_value_heads", default=32)),
            num_experts=num_experts,
            num_experts_per_tok=int(pick("num_experts_per_tok", default=0)),
            norm_topk_prob=bool(pick("norm_topk_prob", default=True)),
            moe_intermediate_size=int(pick("moe_intermediate_size", default=0)),
            shared_expert_intermediate_size=int(pick("shared_expert_intermediate_size", default=0)),
            tp_size=tp_size,
            tp_rank=int(pick("tp_rank", default=0)),
            dp_size=dp_size,
            dp_rank=int(pick("dp_rank", default=0)),
            world_size=world_size,
            moe_tp_size=int(pick("moe_tp_size", default=world_size // max(ep_size, 1))),
            moe_tp_rank=int(pick("moe_tp_rank", default=0)),
            ep_size=ep_size,
            ep_rank=int(pick("ep_rank", default=0)),
            sequence_parallel_enabled=bool(pick("sequence_parallel_enabled", default=False)),
        )

    def validate(self) -> None:
        if self.world_size != self.dp_size * self.tp_size or self.world_size != self.ep_size * self.moe_tp_size:
            raise ValueError("Qwen4 requires matching attention and expert groups")
        for size, rank in (
            (self.tp_size, self.tp_rank),
            (self.dp_size, self.dp_rank),
            (self.ep_size, self.ep_rank),
            (self.moe_tp_size, self.moe_tp_rank),
        ):
            if not 0 <= rank < size:
                raise ValueError("Invalid Qwen4 parallel rank")
        if self.sequence_parallel_enabled and self.ep_size != self.world_size:
            raise ValueError("Qwen4 FlashComm requires one expert partition per rank")
        if self.num_experts % self.ep_size or self.moe_intermediate_size % self.moe_tp_size:
            raise ValueError("Qwen4 experts cannot be divided across the configured ranks")
        if self.linear_num_key_heads % self.tp_size or self.linear_num_value_heads % self.tp_size:
            raise ValueError("Qwen4 GDN heads must be divisible by TP size")
        self.head_split()

    def head_split(self) -> tuple[int, int]:
        return gqa_head_split(self.n_heads, self.n_kv_heads, self.tp_size)
