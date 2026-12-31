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

"""Regression tests for MegaMHC packed-weight cache invalidation on in-place reload."""

from __future__ import annotations

import ctypes
import types
from collections.abc import Mapping, Sequence

import pytest
import torch

from xllm.python_v2.platforms.musa.models import deepseek_v41 as d41


class _DummyModule:
    def __init__(self) -> None:
        self.weight = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))

    def load_weights(
        self, state_dicts: Sequence[Mapping[str, torch.Tensor]]
    ) -> tuple[int, list[str]]:
        del state_dicts
        return 0, []


def _make_fake_runtime() -> tuple[d41._MegaMhcRuntime, list[tuple[int, float]]]:
    rt = object.__new__(d41._MegaMhcRuntime)
    rt.so_path = "<test_megamhc>"
    rt._packed_cache = {}
    rt._scratch = {(0, 1234): (2048, torch.empty(1), torch.empty(1), torch.empty(1))}
    observed: list[tuple[int, float]] = []

    def _fake_prepare(
        fn_ptr: ctypes.c_void_p, packed_ptr: ctypes.c_void_p, stream_ptr: ctypes.c_void_p
    ) -> int:
        del packed_ptr, stream_ptr
        val = float(ctypes.c_float.from_address(int(fn_ptr.value or 0)).value)
        observed.append((int(fn_ptr.value or 0), val))
        return 0

    rt._prepare_weights = _fake_prepare
    return rt, observed


def _make_fake_layer(rt: d41._MegaMhcRuntime | None) -> types.SimpleNamespace:
    layer = types.SimpleNamespace(
        attention=_DummyModule(),
        moe=_DummyModule(),
        input_norm=_DummyModule(),
        ffn_norm=_DummyModule(),
        _bf16_prefill=False,
        _wmma_max_rows=0,
        _megamhc=rt,
    )
    for part in ("attn", "ffn"):
        setattr(layer, f"hc_{part}_fn", torch.nn.Parameter(torch.zeros((24, 20480), dtype=torch.float32)))
        setattr(layer, f"hc_{part}_scale", torch.nn.Parameter(torch.zeros(3, dtype=torch.float32)))
        setattr(layer, f"hc_{part}_base", torch.nn.Parameter(torch.zeros(24, dtype=torch.float32)))
    return layer


def _make_layer_sd(layer_id: int, val: float) -> list[dict[str, torch.Tensor]]:
    sd: dict[str, torch.Tensor] = {
        f"layers.{layer_id}.attn_norm.weight": torch.zeros(4, dtype=torch.bfloat16),
        f"layers.{layer_id}.ffn_norm.weight": torch.zeros(4, dtype=torch.bfloat16),
    }
    for part in ("attn", "ffn"):
        sd[f"layers.{layer_id}.hc_{part}_fn"] = torch.full((24, 20480), val, dtype=torch.float32)
        sd[f"layers.{layer_id}.hc_{part}_scale"] = torch.zeros(3, dtype=torch.float32)
        sd[f"layers.{layer_id}.hc_{part}_base"] = torch.zeros(24, dtype=torch.float32)
    return [sd]


def test_megamhc_packed_cache_invalidated_on_inplace_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    rt, observed = _make_fake_runtime()
    monkeypatch.setattr(d41, "_MEGAMHC_CACHE", {"<test_megamhc>": rt})

    layer0 = _make_fake_layer(rt)
    unrelated_layer = _make_fake_layer(rt)
    loader = object.__new__(d41.DeepseekV41ForCausalLM)

    # Initial load of layer 0 and an unrelated layer 2.
    missing: list[str] = []
    loader._load_attention(_make_layer_sd(0, 1.0), 0, layer0, missing)
    loader._load_attention(_make_layer_sd(2, 9.0), 2, unrelated_layer, missing)
    assert missing == []

    id_attn_before = id(layer0.hc_attn_fn)
    ptr_attn_before = int(layer0.hc_attn_fn.data_ptr())
    id_ffn_before = id(layer0.hc_ffn_fn)
    ptr_ffn_before = int(layer0.hc_ffn_fn.data_ptr())
    scratch_before = dict(rt._scratch)

    p_attn_1 = rt._get_packed(layer0.hc_attn_fn, 0)
    p_ffn_1 = rt._get_packed(layer0.hc_ffn_fn, 0)
    p_unrel_1 = rt._get_packed(unrelated_layer.hc_attn_fn, 0)
    assert p_attn_1 is not None and p_ffn_1 is not None and p_unrel_1 is not None
    assert [v for _, v in observed] == [1.0, 1.0, 9.0]

    # Repeated cache lookup before reload must hit with zero redundant repacks.
    assert rt._get_packed(layer0.hc_attn_fn, 0) is p_attn_1
    assert rt._get_packed(layer0.hc_ffn_fn, 0) is p_ffn_1
    assert len(observed) == 3

    # Reload with hc_attn_fn omitted from state_dict must NOT evict the cached entry.
    partial_sd = _make_layer_sd(0, 5.0)
    partial_sd[0].pop("layers.0.hc_attn_fn")
    missing_partial: list[str] = []
    loader._load_attention(partial_sd, 0, layer0, missing_partial)
    assert missing_partial == ["layers.0.hc_attn_fn"]
    assert rt._get_packed(layer0.hc_attn_fn, 0) is p_attn_1
    assert len(observed) == 3

    # In-place reload of layer 0 with new weights (2.0).
    loader._load_attention(_make_layer_sd(0, 2.0), 0, layer0, missing)
    assert id(layer0.hc_attn_fn) == id_attn_before
    assert int(layer0.hc_attn_fn.data_ptr()) == ptr_attn_before
    assert id(layer0.hc_ffn_fn) == id_ffn_before
    assert int(layer0.hc_ffn_fn.data_ptr()) == ptr_ffn_before

    # Unrelated packed cache entry and scratch storage must remain intact.
    assert rt._get_packed(unrelated_layer.hc_attn_fn, 0) is p_unrel_1
    assert rt._scratch == scratch_before

    # Affected tensors must be repacked exactly once with updated 2.0 contents.
    p_attn_2 = rt._get_packed(layer0.hc_attn_fn, 0)
    p_ffn_2 = rt._get_packed(layer0.hc_ffn_fn, 0)
    assert p_attn_2 is not None and p_attn_2 is not p_attn_1
    assert p_ffn_2 is not None and p_ffn_2 is not p_ffn_1
    assert [v for _, v in observed] == [1.0, 1.0, 9.0, 2.0, 2.0]

    # Subsequent hits after reload must reuse the refreshed packed cache (zero redundant repacks).
    assert rt._get_packed(layer0.hc_attn_fn, 0) is p_attn_2
    assert rt._get_packed(layer0.hc_ffn_fn, 0) is p_ffn_2
    assert len(observed) == 5


def test_megamhc_cross_layer_consumer_sees_reloaded_next_layer_fn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layer i passes next_layer.hc_attn_fn into the shared MegaMHC runtime; reloading layer i+1 must evict it."""
    shared_rt, observed = _make_fake_runtime()
    monkeypatch.setattr(d41, "_MEGAMHC_CACHE", {"<shared_megamhc>": shared_rt})

    # Simulate consumer layer0 holding shared_rt while layer1._megamhc is None (worst-case cross-layer wiring).
    layer0 = _make_fake_layer(shared_rt)
    layer1 = _make_fake_layer(None)
    loader = object.__new__(d41.DeepseekV41ForCausalLM)

    missing: list[str] = []
    loader._load_attention(_make_layer_sd(1, 3.0), 1, layer1, missing)
    assert missing == []

    # Layer 0 packs layer1.hc_attn_fn via its runtime reference.
    p1 = layer0._megamhc._get_packed(layer1.hc_attn_fn, 0)
    assert p1 is not None
    assert [v for _, v in observed] == [3.0]

    # Reload layer 1 in-place with 4.0; layer 0's shared runtime must see the eviction.
    loader._load_attention(_make_layer_sd(1, 4.0), 1, layer1, missing)
    p2 = layer0._megamhc._get_packed(layer1.hc_attn_fn, 0)
    assert p2 is not None and p2 is not p1
    assert [v for _, v in observed] == [3.0, 4.0]
    assert layer0._megamhc._get_packed(layer1.hc_attn_fn, 0) is p2
    assert len(observed) == 2


def test_megamhc_reload_absent_runtime_no_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(d41, "_MEGAMHC_CACHE", {"<missing_so>": None})
    layer = _make_fake_layer(None)
    loader = object.__new__(d41.DeepseekV41ForCausalLM)

    missing: list[str] = []
    loaded1 = loader._load_attention(_make_layer_sd(0, 1.5), 0, layer, missing)
    loaded2 = loader._load_attention(_make_layer_sd(0, 2.5), 0, layer, missing)
    assert missing == []
    assert loaded1 == 8 and loaded2 == 8
    assert float(layer.hc_attn_fn[0, 0].item()) == 2.5
    assert float(layer.hc_ffn_fn[0, 0].item()) == 2.5
