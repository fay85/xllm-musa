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
"""Config parsing for the DSV4.1 python_v2 route."""

from __future__ import annotations

import pytest

from xllm.python_v2.platforms.musa.models.deepseek_v41 import DeepseekV41Config

_BASE = {
    "hidden_size": 5120,
    "n_layers": 4,
    "n_heads": 64,
    "head_dim": 512,
    "vocab_size": 129280,
}


def test_defaults_match_the_documented_geometry() -> None:
    cfg = DeepseekV41Config.from_dict(_BASE)
    assert cfg.n_routed_experts == 384
    assert cfg.index_n_heads == 32
    assert cfg.moe_intermediate_size == 2304
    assert cfg.rms_norm_eps == pytest.approx(1e-20)
    cfg.validate()


def test_missing_required_field_is_rejected() -> None:
    broken = dict(_BASE)
    del broken["head_dim"]
    with pytest.raises(ValueError, match="missing required fields"):
        DeepseekV41Config.from_dict(broken)


def test_nested_text_config_is_flattened() -> None:
    cfg = DeepseekV41Config.from_dict({"text_config": _BASE})
    assert cfg.hidden_size == 5120


def test_engram_requires_a_pad_token() -> None:
    cfg = DeepseekV41Config.from_dict({**_BASE, "engram_layer_ids": [1], "engram_num_embeddings": [1000]})
    with pytest.raises(ValueError, match="engram_pad_token_id"):
        cfg.validate()
    ok = DeepseekV41Config.from_dict(
        {**_BASE, "engram_layer_ids": [1], "engram_num_embeddings": [1000], "engram_pad_token_id": 128799}
    )
    ok.validate()
    assert ok.has_engram(1) and not ok.has_engram(0)


def test_compress_ratio_is_per_layer() -> None:
    cfg = DeepseekV41Config.from_dict({**_BASE, "compress_ratios": [0, 1, 2, 0]})
    cfg.validate()
    assert [cfg.compress_ratio(layer_idx) for layer_idx in range(4)] == [0, 1, 2, 0]


def test_partial_compress_ratios_are_rejected() -> None:
    cfg = DeepseekV41Config.from_dict({**_BASE, "compress_ratios": [0, 1]})
    with pytest.raises(ValueError, match="cover every layer"):
        cfg.validate()


def test_tensor_parallel_topology_is_enforced() -> None:
    cfg = DeepseekV41Config.from_dict({**_BASE, "n_heads": 63, "tp_size": 4})
    with pytest.raises(ValueError, match="not divisible by tp_size"):
        cfg.validate()


def test_moe_layer_selection() -> None:
    cfg = DeepseekV41Config.from_dict(_BASE)
    assert all(cfg.is_moe_layer(layer_idx) for layer_idx in range(4))
