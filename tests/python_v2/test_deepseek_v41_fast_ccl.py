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

"""Unit tests for DeepSeek-V4.1 high-throughput MUSA collectives (Fast-CCL & B=64 AR+mHC)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from xllm.python_v2.platforms.musa import deepseek_v41_comm as comm_mod
from xllm.python_v2.platforms.musa.models import deepseek_v41_config as cfg_mod
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed


class _FakeMusaTensor:
    """Lightweight stand-in for a MUSA tensor to test guard logic on CPU-only hosts."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.bfloat16,
        device_type: str = "musa",
        device_index: int = 0,
        contiguous: bool = True,
        ptr: int = 0x1000000,
        alias_group: object | None = None,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.device = SimpleNamespace(type=device_type, index=device_index)
        self._contiguous = contiguous
        self._ptr = ptr
        self._alias_group = alias_group if alias_group is not None else object()
        n = 1
        for d in shape:
            n *= d
        self._numel = n
        self._elem_size = torch.empty((), dtype=dtype).element_size()

    def numel(self) -> int:
        return self._numel

    @property
    def nbytes(self) -> int:
        return self._numel * self._elem_size

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def contiguous(self) -> _FakeMusaTensor:
        return self


def test_b64_fused_mhc_row_limits() -> None:
    """MAX_FUSED_MHC_ROWS covers B=64 Q6 (384 rows) and up to 408 rows."""
    assert cfg_mod.MAX_FUSED_MHC_ROWS == 408
    assert cfg_mod.MAX_FUSED_MHC_ROWS >= 384


def test_env_toggles_and_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("XLLM_DSV41_FAST_AG", raising=False)
    monkeypatch.delenv("XLLM_DSV41_FAST_RS", raising=False)
    monkeypatch.delenv("XLLM_DSV41_FAST_AG_MIN_BYTES", raising=False)
    monkeypatch.delenv("XLLM_DSV41_FAST_AG_MAX_BYTES", raising=False)
    monkeypatch.delenv("XLLM_DSV41_FAST_RS_MIN_BYTES", raising=False)
    monkeypatch.delenv("XLLM_DSV41_FAST_RS_MAX_BYTES", raising=False)
    monkeypatch.delenv("XLLM_DSV41_FAST_CCL_BUF_BYTES", raising=False)

    assert comm_mod.fast_ag_enabled() is True
    assert comm_mod.fast_rs_enabled() is True
    assert comm_mod.fast_ag_min_bytes() == comm_mod.DEFAULT_FAST_AG_MIN_BYTES
    assert comm_mod.fast_ag_max_bytes() == comm_mod.DEFAULT_FAST_AG_MAX_BYTES
    assert comm_mod.fast_rs_min_bytes() == comm_mod.DEFAULT_FAST_RS_MIN_BYTES
    assert comm_mod.fast_rs_max_bytes() == comm_mod.DEFAULT_FAST_RS_MAX_BYTES
    assert comm_mod.fast_ccl_buffer_bytes() == comm_mod.DEFAULT_FAST_CCL_BUF_BYTES

    monkeypatch.setenv("XLLM_DSV41_FAST_AG", "0")
    monkeypatch.setenv("XLLM_DSV41_FAST_RS", "false")
    monkeypatch.setenv("XLLM_DSV41_FAST_RS_MIN_BYTES", str(8 * 1024 * 1024))
    monkeypatch.setenv("XLLM_DSV41_FAST_CCL_BUF_BYTES", str(1024))
    assert comm_mod.fast_ag_enabled() is False
    assert comm_mod.fast_rs_enabled() is False
    assert comm_mod.fast_rs_min_bytes() == 8 * 1024 * 1024
    # Buffer size clamps safely to >= 16 MiB and 256B alignment.
    assert comm_mod.fast_ccl_buffer_bytes() == 16 * 1024 * 1024


def test_can_use_fast_ag_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(comm_mod, "_is_stream_capturing", lambda _dev: False)
    # 8K packed FP8+gate: 1024 x 5184 uint8 = 5.0625 MiB per rank
    inp = _FakeMusaTensor((1024, 5184), dtype=torch.uint8, ptr=0x2000000)
    out = _FakeMusaTensor((8192, 5184), dtype=torch.uint8, ptr=0x3000000)
    assert comm_mod.can_use_fast_ag(
        out, inp, world_size=8, min_bytes=128 * 1024, max_bytes=32 * 1024 * 1024
    )

    # Rejects async_op, non-TP8, CPU, unaligned pointer, alias, size out-of-range, stream capture
    assert not comm_mod.can_use_fast_ag(
        out, inp, world_size=8, min_bytes=128 * 1024, max_bytes=32 * 1024 * 1024, async_op=True
    )
    assert not comm_mod.can_use_fast_ag(
        out, inp, world_size=4, min_bytes=128 * 1024, max_bytes=32 * 1024 * 1024
    )
    cpu_in = _FakeMusaTensor((1024, 5184), dtype=torch.uint8, device_type="cpu")
    cpu_out = _FakeMusaTensor((8192, 5184), dtype=torch.uint8, device_type="cpu")
    assert not comm_mod.can_use_fast_ag(
        cpu_out, cpu_in, world_size=8, min_bytes=128 * 1024, max_bytes=32 * 1024 * 1024
    )
    unaligned = _FakeMusaTensor((1024, 5184), dtype=torch.uint8, ptr=0x2000004)
    assert not comm_mod.can_use_fast_ag(
        out, unaligned, world_size=8, min_bytes=128 * 1024, max_bytes=32 * 1024 * 1024
    )
    aliased_out = _FakeMusaTensor((8192, 5184), dtype=torch.uint8, ptr=0x2000000)
    assert not comm_mod.can_use_fast_ag(
        aliased_out, inp, world_size=8, min_bytes=128 * 1024, max_bytes=32 * 1024 * 1024
    )
    # Real torch.Tensor overlap check (ensures no C++-only tensor methods are called)
    real_base = torch.empty((16,), dtype=torch.uint8)
    assert comm_mod._tensors_overlap(real_base[:8], real_base[4:12])
    assert not comm_mod._tensors_overlap(real_base[:8], real_base[8:16])
    assert not comm_mod.can_use_fast_ag(
        out, inp, world_size=8, min_bytes=8 * 1024 * 1024, max_bytes=32 * 1024 * 1024
    )
    monkeypatch.setattr(comm_mod, "_is_stream_capturing", lambda _dev: True)
    assert not comm_mod.can_use_fast_ag(
        out, inp, world_size=8, min_bytes=128 * 1024, max_bytes=32 * 1024 * 1024
    )


def test_can_use_fast_rs_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(comm_mod, "_is_stream_capturing", lambda _dev: False)
    # 8K BF16 H=5120: 10 MiB/rank output, 80 MiB input
    inp_8k = _FakeMusaTensor((8192, 5120), dtype=torch.bfloat16, ptr=0x4000000)
    out_8k = _FakeMusaTensor((1024, 5120), dtype=torch.bfloat16, ptr=0x10000000)
    assert comm_mod.can_use_fast_rs(
        out_8k,
        inp_8k,
        world_size=8,
        op=dist.ReduceOp.SUM,
        min_bytes=512 * 1024,
        max_bytes=12 * 1024 * 1024,
    )
    # Unaligned 8200 tokens (1025 rows/rank): safe because 1025*5120 % 8 == 0
    inp_8200 = _FakeMusaTensor((8200, 5120), dtype=torch.bfloat16, ptr=0x4000000)
    out_8200 = _FakeMusaTensor((1025, 5120), dtype=torch.bfloat16, ptr=0x10000000)
    assert comm_mod.can_use_fast_rs(
        out_8200,
        inp_8200,
        world_size=8,
        op=dist.ReduceOp.SUM,
        min_bytes=512 * 1024,
        max_bytes=12 * 1024 * 1024,
    )
    # 16K (20 MiB/rank) exceeds default 12 MiB crossover -> falls back to MCCL
    inp_16k = _FakeMusaTensor((16384, 5120), dtype=torch.bfloat16, ptr=0x4000000)
    out_16k = _FakeMusaTensor((2048, 5120), dtype=torch.bfloat16, ptr=0x20000000)
    assert not comm_mod.can_use_fast_rs(
        out_16k,
        inp_16k,
        world_size=8,
        op=dist.ReduceOp.SUM,
        min_bytes=512 * 1024,
        max_bytes=12 * 1024 * 1024,
    )
    # Rejects FP32, non-SUM op, stream capture
    inp_f32 = _FakeMusaTensor((8192, 5120), dtype=torch.float32, ptr=0x4000000)
    out_f32 = _FakeMusaTensor((1024, 5120), dtype=torch.float32, ptr=0x20000000)
    assert not comm_mod.can_use_fast_rs(
        out_f32,
        inp_f32,
        world_size=8,
        op=dist.ReduceOp.SUM,
        min_bytes=512 * 1024,
        max_bytes=64 * 1024 * 1024,
    )
    assert not comm_mod.can_use_fast_rs(
        out_8k,
        inp_8k,
        world_size=8,
        op=dist.ReduceOp.MAX,
        min_bytes=512 * 1024,
        max_bytes=12 * 1024 * 1024,
    )
    monkeypatch.setattr(comm_mod, "_is_stream_capturing", lambda _dev: True)
    assert not comm_mod.can_use_fast_rs(
        out_8k,
        inp_8k,
        world_size=8,
        op=dist.ReduceOp.SUM,
        min_bytes=512 * 1024,
        max_bytes=12 * 1024 * 1024,
    )


def test_prefill_context_dispatches_and_restores_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_dev = SimpleNamespace(type="musa", index=0)
    fake_tp_grp = SimpleNamespace(size=lambda: 8)
    other_grp = SimpleNamespace(size=lambda: 8)

    calls: list[str] = []

    class _FakeComm:
        rank = 0

        def all_gather(self, output: object, inp: object) -> None:
            calls.append("fast_ag")

        def reduce_scatter(self, output: object, inp: object, *, max_blocks: int | None = None) -> None:
            calls.append(f"fast_rs:{max_blocks}")

    orig_ag = lambda out, inp, group=None, async_op=False: calls.append("orig_ag")
    orig_rs = lambda out, inp, op=dist.ReduceOp.SUM, group=None, async_op=False: calls.append("orig_rs")
    orig_ipc_ag = lambda val, *, output=None, world_size=8, max_bytes=0: (calls.append("orig_ipc_ag"), None)[1]

    monkeypatch.setattr(dist, "all_gather_into_tensor", orig_ag)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", orig_rs)
    monkeypatch.setattr(distributed, "try_ipc_allgather", orig_ipc_ag)
    monkeypatch.setattr(distributed, "named_group", lambda name, dev: fake_tp_grp if name == "tp" else None)
    monkeypatch.setattr(comm_mod, "has_fast_ccl_ops", lambda: True)
    monkeypatch.setattr(comm_mod, "_is_stream_capturing", lambda _dev: False)
    monkeypatch.setattr(comm_mod, "_get_or_init_comm", lambda _dev, _grp: _FakeComm())

    ag_in = _FakeMusaTensor((1024, 5184), dtype=torch.uint8, ptr=0x2000000)
    ag_out = _FakeMusaTensor((8192, 5184), dtype=torch.uint8, ptr=0x10000000)
    rs_in = _FakeMusaTensor((8192, 5120), dtype=torch.bfloat16, ptr=0x20000000)
    rs_out = _FakeMusaTensor((1024, 5120), dtype=torch.bfloat16, ptr=0x30000000)

    with pytest.raises(RuntimeError, match="boom"):
        with comm_mod.prefill_fast_collectives_context(fake_dev, tp_size=8, enabled=True):
            # Matching TP8 calls hit Fast-CCL
            dist.all_gather_into_tensor(ag_out, ag_in, group=fake_tp_grp)
            dist.reduce_scatter_tensor(rs_out, rs_in, group=fake_tp_grp)
            # Non-TP group or async_op delegates to original MCCL
            dist.all_gather_into_tensor(ag_out, ag_in, group=other_grp)
            dist.reduce_scatter_tensor(rs_out, rs_in, group=fake_tp_grp, async_op=True)
            # Small try_ipc_allgather (<128 KiB) delegates to original IPC AG
            small_in = _FakeMusaTensor((16, 64), dtype=torch.uint8, ptr=0x6000000)
            distributed.try_ipc_allgather(small_in, world_size=8)
            raise RuntimeError("boom")

    assert calls == ["fast_ag", f"fast_rs:{comm_mod.DEFAULT_FAST_RS_BLOCKS}", "orig_ag", "orig_rs", "orig_ipc_ag"]
    assert dist.all_gather_into_tensor is orig_ag
    assert dist.reduce_scatter_tensor is orig_rs
    assert distributed.try_ipc_allgather is orig_ipc_ag
    assert comm_mod._ACTIVE_PATCH_DEPTH == 0


def test_prefill_context_disabled_is_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_ag = dist.all_gather_into_tensor
    orig_rs = dist.reduce_scatter_tensor
    orig_ipc = distributed.try_ipc_allgather
    with comm_mod.prefill_fast_collectives_context(torch.device("cpu"), tp_size=8, enabled=True):
        assert dist.all_gather_into_tensor is orig_ag
        assert dist.reduce_scatter_tensor is orig_rs
        assert distributed.try_ipc_allgather is orig_ipc
