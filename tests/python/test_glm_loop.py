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

"""GLM Loop sharded attention and reduction precision on CPU."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch


def test_sharded_verify_merges_only_live_bank_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch_npu", sys.modules.get("torch_npu", ModuleType("torch_npu")))
    from xllm.python.attention.backend import LayerCache
    from xllm.python.models import glm_loop

    monkeypatch.setattr(glm_loop, "in_acl_graph", lambda: True)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[3, 8], [3, 1], [0, 0]], dtype=torch.int32),
        kv_seq_lens=torch.tensor([4, 5, 1]),
        slot_mapping=torch.tensor([15, 4, -1]),
    )
    layout = glm_loop.KVShardLayout(physical_dim=2, dcp_size=2, dcp_rank=0)
    batch = glm_loop._ShardedKvBatch.build(metadata, layout, preserve_local_kv=True)

    def gather(tensor: torch.Tensor, **_: object) -> torch.Tensor:
        return torch.cat((tensor, tensor + 10), dim=0)

    monkeypatch.setattr(glm_loop.distributed, "all_gather", gather, raising=False)
    bank = torch.arange(8).view(4, 2, 1, 1)
    latent = torch.tensor([[100], [200], [300]])
    key, rotary = batch.materialize(LayerCache(key=bank, value=bank + 50), (latent, latent + 50))
    torch.testing.assert_close(key[[3, 11, 12], 0], torch.tensor([100, 100, 200]))
    torch.testing.assert_close(rotary[[3, 11, 12], 0], torch.tensor([150, 150, 250]))

    # The current token is visible to both verify rows. The padding lane
    # contributes nothing even when an empty bank returns NaN.
    prefix = key[[3, 11, 16]].to(torch.bfloat16)
    window = torch.tensor([[20.0], [float("nan")], [float("nan")]], dtype=prefix.dtype)
    prefix_lse = torch.tensor([[3.0], [1.0], [0.0]]).log()
    window_lse = torch.tensor([[0.0], [-torch.inf], [-torch.inf]])
    merged = glm_loop._merge_banks(prefix, prefix_lse, window, window_lse)
    torch.testing.assert_close(merged, torch.tensor([[80.0], [100.0], [0.0]], dtype=prefix.dtype))


def test_moe_rounds_after_tp_reduction(monkeypatch: pytest.MonkeyPatch) -> None:
    if "torch_npu" not in sys.modules:
        monkeypatch.setitem(sys.modules, "torch_npu", ModuleType("torch_npu"))

    from xllm.python.models import glm_loop

    cfg = {"n_routed_experts": 2, "num_experts_per_tok": 1, "routed_scaling_factor": 1.0}
    moe = glm_loop._MoE(cfg, torch.device("cpu"), rank=0, size=2)
    moe.gate = torch.zeros((2, 1))
    moe.correction = torch.tensor([1.0, 0.0])
    moe.shared = torch.nn.Identity()
    moe.shared.forward = lambda x: torch.ones_like(x)
    hidden = torch.zeros((1, 1), dtype=torch.bfloat16)

    monkeypatch.setattr(moe, "_experts_forward", lambda rows, groups: torch.full_like(rows, 2**-8))

    def tp_all_reduce(value: torch.Tensor) -> None:
        if value is not attention_output:
            assert value.dtype == torch.float32
            # Rank 0 plus its peer contribute one BF16 ULP above 1.0.
            value.add_(2**-8)

    attention_output = torch.zeros_like(hidden)
    monkeypatch.setattr(glm_loop.distributed, "tp_all_reduce", tp_all_reduce)
    layer = SimpleNamespace(
        size=2,
        shared_ep_across_tp_groups=False,
        ordered_ffn_reduce=False,
        attn=lambda *args: (attention_output, None),
        input_norm=torch.nn.Identity(),
        mlp=moe,
        post_norm=torch.nn.Identity(),
    )
    result, _ = glm_loop._DecoderLayer.forward(layer, hidden, None, None, None, None, None, [], None)
    torch.testing.assert_close(result, torch.full_like(hidden, 1 + 2**-7), rtol=0, atol=0)
