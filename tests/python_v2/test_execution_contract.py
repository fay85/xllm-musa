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
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from tests.python_v2.test_dflash_pipeline import _capture, _inputs
from xllm.python_v2.model_executor.execution_pipeline import ExecutionPipeline, SingleModelExecutionPipeline
from xllm.python_v2.model_executor.forward_context import (
    ForwardContext,
    get_execution_context,
    get_forward_context,
    set_forward_context,
)
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import DpExecutionContext, ModelInput
from xllm.python_v2.model_executor.runner import Runner, RunnerConfig
from xllm.python_v2.platforms.npu.ops.distributed import communication as distributed
from xllm.python_v2.platforms.npu.runners.acl_graph import AclGraphRunner
from xllm.python_v2.platforms.npu.runners.factory import NpuRunnerBackendFactory


def test_tp_all_reduce_uses_native_owner_without_skipping_or_repeating_reduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.platforms.musa.ops import sequence_parallel as sp
    from xllm.python_v2.platforms.musa.ops.distributed import communication

    value = torch.zeros(1)
    group = Mock()
    group.size.return_value = 2
    group.rank.return_value = 1
    native = Mock(side_effect=lambda tensor: tensor.add_(2))
    fallback = Mock(side_effect=lambda tensor, *, group: tensor.add_(3))
    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(tp_all_reduce=native))
    monkeypatch.setattr(communication, "_group", lambda name, device: group)
    monkeypatch.setattr(communication.dist, "all_reduce", fallback)

    communication.tp_all_reduce(value)
    assert value.item() == 2
    fallback.assert_not_called()

    value.zero_()
    native.side_effect = None
    native.return_value = None
    communication.tp_all_reduce(value)
    assert value.item() == 3
    fallback.assert_called_once_with(value, group=group)

    fallback.reset_mock()
    native.side_effect = RuntimeError("native reduction failed")
    with pytest.raises(RuntimeError, match="native reduction failed"):
        communication.tp_all_reduce(value)
    fallback.assert_not_called()

    native.reset_mock()
    reducer = Mock(side_effect=lambda tensor: (tensor.add_(5), True)[1])
    monkeypatch.setattr(communication, "_TP_REDUCERS", {("cpu", group): reducer})
    value.zero_()
    communication.tp_all_reduce(value)
    assert value.item() == 5
    native.assert_not_called()
    fallback.assert_not_called()

    reducer.side_effect = RuntimeError("IPC reduction failed")
    with pytest.raises(RuntimeError, match="IPC reduction failed"):
        communication.tp_all_reduce(value)
    native.assert_not_called()
    fallback.assert_not_called()

    monkeypatch.setattr(communication.dist, "get_backend", lambda group: "gloo")
    fallback.side_effect = lambda tensor, *, group: tensor.mul_(2)
    for total in (0, 1, 3):
        full = torch.arange(1, total * 2 + 1).reshape(total, 2)
        shard = sp.sp_shard(full, sp.sp_local_rows(total, 2), tp_rank=1)
        scattered = sp.sp_reduce_scatter(full, tp_size=2)
        assert torch.equal(scattered, shard * 2)
        assert scattered.untyped_storage().nbytes() == scattered.numel() * scattered.element_size()
    with pytest.raises(ValueError):
        sp.sp_shard(torch.ones(1), local_rows=0, tp_rank=0)
    with pytest.raises(ValueError):
        sp.sp_reduce_scatter(torch.tensor(1), tp_size=2)


def test_gdn_verify_fp8_model_admission_keeps_measured_batch_boundary() -> None:
    from xllm.python_v2.platforms.musa.ops.tilelang.gdn_verify_norm_fp8 import can_fuse_gdn_verify_norm_fp8

    supported = {"tp_size": 2, "requests": 16, "width": 4, "head_geometry": (8, 24, 128, 128)}
    assert can_fuse_gdn_verify_norm_fp8(**supported)
    assert can_fuse_gdn_verify_norm_fp8(**{**supported, "requests": 32})
    for change in (
        {"requests": 8},
        {"requests": 15},
        {"width": 8},
        {"tp_size": 4},
        {"head_geometry": (4, 12, 128, 128)},
    ):
        assert not can_fuse_gdn_verify_norm_fp8(**{**supported, **change})


def test_tp_communicator_initialization_releases_partial_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import all_reduce_norm

    failure = RuntimeError("peer IPC open failed")
    ipc = Mock()
    ipc.allocate.side_effect = (101, 102)
    ipc.handle.side_effect = (b"signals", b"staging")
    ipc.open.side_effect = (201, failure)
    group = Mock()
    group.rank.return_value = 0
    group.size.return_value = 2
    host_group = Mock()
    destroy_group = Mock()
    barrier = Mock()

    def exchange(values: list[object], value: str | bytes, *, group: object) -> None:
        del group
        values[:] = [value, value if isinstance(value, str) else b"peer-" + value]

    monkeypatch.setattr(all_reduce_norm, "_communicators", {})
    monkeypatch.setattr(all_reduce_norm, "_MusaIpc", lambda: ipc)
    monkeypatch.setattr(all_reduce_norm, "tp_group", lambda device: group)
    monkeypatch.setattr(torch, "musa", SimpleNamespace(device=lambda device: nullcontext()), raising=False)
    monkeypatch.setattr(torch.ops.xllm_ops, "tp_norm_signal_size", lambda: 64, raising=False)
    monkeypatch.setattr(all_reduce_norm.dist, "new_group", lambda **kwargs: host_group)
    monkeypatch.setattr(all_reduce_norm.dist, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(all_reduce_norm.dist, "all_gather_object", exchange)
    monkeypatch.setattr(all_reduce_norm.dist, "destroy_process_group", destroy_group)
    monkeypatch.setattr(all_reduce_norm.dist, "barrier", barrier)

    with pytest.raises(RuntimeError, match="peer IPC open failed") as caught:
        all_reduce_norm.get_tp_all_reduce_norm(SimpleNamespace(type="musa", index=0), 128, 2, 1)

    assert caught.value is failure
    ipc.close.assert_called_once_with(201)
    assert [call.args[0] for call in ipc.free.call_args_list] == [101, 102]
    destroy_group.assert_called_once_with(host_group)
    barrier.assert_not_called()
    assert not all_reduce_norm._communicators


def test_tp_projection_output_reuses_storage_outside_graph_capture() -> None:
    from xllm.python_v2.platforms.musa.ops.distributed.all_reduce_norm import (
        MusaAllReduceNorm,
        prepare_tp_norm_inputs,
    )
    from xllm.python_v2.platforms.musa.ops.linear import RowParallelLinear

    communicator = MusaAllReduceNorm.__new__(MusaAllReduceNorm)
    communicator.world_size = 4
    communicator.max_rows = 4
    communicator._staging_slot = 0
    communicator._input_buffers = [torch.empty(4, 8, dtype=torch.bfloat16) for _ in range(2)]
    projection = RowParallelLinear(8, 8, 1, dtype=torch.bfloat16, device="cpu", reduce_results=False)
    x = torch.arange(16, dtype=torch.bfloat16).reshape(2, 8) / 16
    with torch.no_grad():
        projection.weight.copy_(torch.arange(64, dtype=torch.bfloat16).reshape(8, 8) / 64)
        expected = projection(x)
        output = communicator.projection_output(2)
        actual = projection(x, output=output)
        assert actual.data_ptr() == communicator._input_buffers[0].data_ptr()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert communicator.projection_output(4).data_ptr() == actual.data_ptr()
        communicator._staging_slot = 1
        assert communicator.projection_output(2).data_ptr() == communicator._input_buffers[1].data_ptr()
        communicator._staging_slot = 0
        assert communicator.projection_output(5) is None
        with prepare_tp_norm_inputs() as registration:
            assert communicator.projection_output(2).data_ptr() == actual.data_ptr()
        with registration.capture():
            assert communicator.projection_output(2) is None
            captured = projection(x, output=communicator.projection_output(2))
            assert captured.data_ptr() != actual.data_ptr()
            torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        assert communicator.projection_output(2).data_ptr() == actual.data_ptr()

    # TP2 keeps fixed IPC ping-pong buffers during capture and only resets touched communicators.
    from xllm.python_v2.platforms.musa.ops.distributed import all_reduce_norm

    tp2_active = MusaAllReduceNorm.__new__(MusaAllReduceNorm)
    tp2_active.world_size = 2
    tp2_active.max_rows = 4
    tp2_active._staging_slot = 0
    tp2_active._staging_slots = [torch.zeros(2, dtype=torch.int64) for _ in range(2)]
    tp2_active._input_buffers = [torch.empty(4, 8, dtype=torch.bfloat16) for _ in range(2)]

    tp2_other = MusaAllReduceNorm.__new__(MusaAllReduceNorm)
    tp2_other.world_size = 2
    tp2_other.max_rows = 4
    tp2_other._staging_slot = 1
    tp2_other._staging_slots = [torch.zeros(2, dtype=torch.int64) for _ in range(2)]
    tp2_other._input_buffers = [torch.empty(4, 8, dtype=torch.bfloat16) for _ in range(2)]

    orig_comms = dict(all_reduce_norm._communicators)
    try:
        all_reduce_norm._communicators = {("a", object()): tp2_active, ("b", object()): tp2_other}
        with prepare_tp_norm_inputs() as registration:
            p_warm = tp2_active.projection_output(2)
            assert p_warm is not None and p_warm.data_ptr() == tp2_active._input_buffers[0].data_ptr()
            tp2_active._staging_slot = 1
        with registration.capture():
            assert tp2_active._staging_slot == 0
            assert tp2_other._staging_slot == 1
            p_cap = tp2_active.projection_output(2)
            assert p_cap is not None and p_cap.data_ptr() == tp2_active._input_buffers[0].data_ptr()
        tp2_active._exchange = Mock(return_value=[True, False])
        assert not registration.all_ranks_ok(True)
        tp2_active._exchange.assert_called_once_with(True)
        tp2_active._exchange.return_value = [True, True]
        assert not registration.all_ranks_ok(False)
        assert registration.all_ranks_ok(True)
        # Odd-count capture ending with skip_end_barrier=True must be rejected.
        with prepare_tp_norm_inputs() as registration:
            registration.track_ping_pong_warmup(tp2_active)
        with pytest.raises(RuntimeError, match="odd call count"), registration.capture():
            registration.record_ping_pong_capture(tp2_active, skip_end_barrier=True)
        # Odd-count capture ending with skip_end_barrier=False is allowed.
        with prepare_tp_norm_inputs() as registration:
            registration.track_ping_pong_warmup(tp2_active)
        with registration.capture():
            registration.record_ping_pong_capture(tp2_active, skip_end_barrier=False)
    finally:
        all_reduce_norm._communicators = orig_comms


def test_tp_norm_cache_incompatible_capacity_keeps_unfused_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import all_reduce_norm

    device = SimpleNamespace(type="musa", index=0)
    group = Mock()
    group.size.return_value = 2
    cached = SimpleNamespace(hidden=128, max_rows=4, _staging_slots=[1, 2], _reduce_inplace=Mock())
    register_reducer = Mock()
    monkeypatch.setattr(all_reduce_norm, "_communicators", {(str(device), group): cached})
    monkeypatch.setattr(all_reduce_norm, "tp_group", lambda device: group)
    monkeypatch.setattr(all_reduce_norm, "register_tp_reducer", register_reducer)

    assert all_reduce_norm.get_tp_all_reduce_norm(device, 128, 2, 4) is cached
    assert all_reduce_norm.get_tp_all_reduce_norm(device, 256, 2, 4) is None
    assert all_reduce_norm.get_tp_all_reduce_norm(device, 128, 2, 5) is None
    cached._staging_slots = []
    assert all_reduce_norm.get_tp_all_reduce_norm(device, 128, 2, 4) is None
    assert list(all_reduce_norm._communicators.values()) == [cached]
    register_reducer.assert_called_once_with(device, group, cached._reduce_inplace)


def test_tp_norm_runner_initializes_model_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.models import qwen3_5
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    class _TpNormModel(nn.Module):
        initialize_tp_norm = qwen3_5.Qwen3_5ForCausalLM.initialize_tp_norm

        def __init__(self) -> None:
            super().__init__()
            self.device = torch.device("cpu")
            self.cfg = SimpleNamespace(attention_bias=False, hidden_size=128, tp_size=2)
            self.model = SimpleNamespace(
                layers=[
                    SimpleNamespace(layer_type="full_attention", self_attn=SimpleNamespace(o_proj=Mock())),
                    SimpleNamespace(layer_type="linear_attention", linear_attn=SimpleNamespace(out_proj=Mock())),
                ]
            )

    communicator = object()
    initialize = Mock(return_value=communicator)
    monkeypatch.setattr(qwen3_5, "get_tp_all_reduce_norm", initialize)
    factory = MusaRunnerBackendFactory()
    for prefill, requests, expected_rows in ((64, 2, 64), (16, 16, 64), (16, 2, 32)):
        model = _TpNormModel()
        config = RunnerConfig(
            torch.device("cpu"),
            model_config={"max_tokens_per_batch": prefill},
            max_seqs_per_batch=requests,
            query_width=4,
            graph_capture_sizes=(4, 8, 32),
        )
        eager, graph = factory.create(model, (), config)
        initialize.assert_called_with(model.device, 128, 2, expected_rows)
        assert eager.model is model and graph is None
        assert all(layer._tp_norm is communicator for layer in model.model.layers)
        assert model.model.layers[0].self_attn.o_proj.reduce_results is False
        assert model.model.layers[1].linear_attn.out_proj.reduce_results is False
    initialize.reset_mock()
    factory.create(nn.Identity(), (), RunnerConfig(torch.device("cpu")))
    initialize.assert_not_called()


@dataclass
class _Mask:
    active: torch.Tensor


class _MaskBuilder:
    metadata_type = _Mask

    def __init__(self) -> None:
        self.allocations = 0
        self.addresses: list[int] = []

    def build(self, input_batch: InputBatch, metadata: object | None) -> _Mask:
        return _Mask(torch.ones(input_batch.num_tokens_after_padding, dtype=torch.bool))

    def allocate_persistent(self, input_batch: InputBatch, metadata: object | None) -> _Mask:
        self.allocations += 1
        return _Mask(torch.zeros(input_batch.num_tokens_after_padding, dtype=torch.bool))

    def update_persistent(self, persistent_metadata: object, input_batch: InputBatch, metadata: object | None) -> None:
        assert isinstance(persistent_metadata, _Mask)
        persistent_metadata.active.zero_()
        persistent_metadata.active[: input_batch.num_tokens].fill_(True)
        self.addresses.append(persistent_metadata.active.data_ptr())


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
    ) -> torch.Tensor:
        self.calls += 1
        metadata = get_execution_context(_Mask)
        mask = 1 if metadata is None else metadata.active
        return (input_ids + positions) * mask


def test_typed_context_scope_and_duplicate_registration() -> None:
    outer = _Mask(torch.tensor([True]))
    inner = _Mask(torch.tensor([False]))
    with set_forward_context(ForwardContext({_Mask: outer})):
        assert get_execution_context(_Mask) is outer
        with pytest.raises(RuntimeError, match="inner failure"), set_forward_context(ForwardContext({_Mask: inner})):
            assert get_execution_context(_Mask) is inner
            raise RuntimeError("inner failure")
        assert get_execution_context(_Mask) is outer
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(get_forward_context)
            with pytest.raises(RuntimeError, match="requires a forward context"):
                future.result()
    with pytest.raises(RuntimeError, match="requires a forward context"):
        get_forward_context()
    with pytest.raises(ValueError, match="unique context types"):
        Runner(_Model(), (_MaskBuilder(), _MaskBuilder()), RunnerConfig(torch.device("cpu")), NpuRunnerBackendFactory())
    batch = _inputs().input_batch
    with pytest.raises(ValueError, match="Query boundaries"):
        replace(batch, query_start_loc=(0, 3, 8))
    dummy = replace(
        batch,
        input_ids=torch.tensor([0], dtype=torch.int64),
        positions=torch.tensor([0], dtype=torch.int64),
        num_reqs=0,
        num_tokens=1,
        num_tokens_after_padding=1,
        num_scheduled_tokens=(),
        num_computed_tokens=(),
        query_start_loc=(0,),
        is_prefilling=(),
        is_padding=None,
        is_dummy=True,
    )
    assert dummy.num_tokens == 1
    assert dummy.query_start_loc == (0,)


def test_graph_metadata_addresses_and_padding_across_steps() -> None:
    builder = _MaskBuilder()
    runner = Runner(
        _Model(),
        (builder,),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(_capture),
    )
    with torch.no_grad():
        for requests, offset in ((3, 0), (4, 2), (3, 5)):
            inputs = _inputs(requests, width=1, offset=offset)
            runner.warmup(inputs)
            output = runner.execute(inputs)
            assert output.shape == (requests,)
            torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
            assert runner.last_graph_rows == 4
    assert builder.allocations == 1
    assert len(builder.addresses) >= 3 and len(set(builder.addresses)) == 1
    ragged = _inputs(requests=2, width=2)
    ragged_batch = replace(ragged.input_batch, num_scheduled_tokens=(1, 3), query_start_loc=(0, 1, 4))
    runner.execute(replace(ragged, input_batch=ragged_batch))
    assert runner.execution_mode == "eager"


def test_configured_graph_capture_bucket_covers_smaller_batches() -> None:
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    config = RunnerConfig(
        torch.device("cpu"),
        enable_graph=True,
        max_seqs_per_batch=4,
        graph_capture_sizes=(4,),
    )
    for factory in (NpuRunnerBackendFactory(_capture), MusaRunnerBackendFactory(_capture)):
        pipeline = SingleModelExecutionPipeline(_Model(), (_MaskBuilder(),), config, factory)
        pipeline.warmup(_inputs(requests=4, width=1))
        assert pipeline.runner.graph_runner is not None
        assert pipeline.runner.graph_runner.captured_token_capacities == (4,)

        with torch.no_grad():
            for requests in (1, 2, 3, 4, 5):
                inputs = _inputs(requests=requests, width=1)
                output = pipeline.execute(inputs)
                assert output.shape == (requests,)
                torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
                assert pipeline.runner.execution_mode == ("graph" if requests <= 4 else "eager")
                assert pipeline.runner.last_graph_rows == (4 if requests <= 4 else None)


def test_configured_graph_capture_buckets_use_token_rows() -> None:
    config = RunnerConfig(
        torch.device("cpu"),
        enable_graph=True,
        max_seqs_per_batch=4,
        graph_capture_sizes=(16,),
        query_width=4,
    )
    pipeline = SingleModelExecutionPipeline(
        _Model(),
        (_MaskBuilder(),),
        config,
        NpuRunnerBackendFactory(_capture),
    )
    pipeline.warmup(_inputs(requests=4, width=4))
    assert pipeline.runner.last_graph_rows == 16

    with torch.no_grad():
        for requests in (1, 2, 4):
            inputs = _inputs(requests=requests, width=4)
            output = pipeline.execute(inputs)
            assert output.shape == (inputs.input_ids.numel(),)
            torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
            assert pipeline.runner.execution_mode == "graph"
            assert pipeline.runner.last_graph_rows == 16


def test_configured_graph_capture_requires_all_buckets() -> None:
    config = RunnerConfig(
        torch.device("cpu"),
        enable_graph=True,
        max_seqs_per_batch=4,
        graph_capture_sizes=(1, 2, 4),
    )
    pipeline = SingleModelExecutionPipeline(
        _Model(),
        (_MaskBuilder(),),
        config,
        NpuRunnerBackendFactory(_capture),
    )

    with pytest.raises(RuntimeError, match=r"missing=\[4\]"):
        pipeline.warmup((_inputs(requests=1, width=1), _inputs(requests=2, width=1)))


def test_musa_independent_dp_uses_local_graph_without_peers() -> None:
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    config = RunnerConfig(
        torch.device("cpu"),
        {"dp_size": 4, "dp_rank": 1, "independent_dp": True},
        enable_graph=True,
        max_seqs_per_batch=8,
        graph_capture_sizes=(1, 2),
    )
    runner = Runner(_Model(), (_MaskBuilder(),), config, MusaRunnerBackendFactory(_capture))
    inputs = replace(
        _inputs(1, width=1),
        metadata=None,
        dp_context=DpExecutionContext((0, 1, 0, 0), (False, True, False, False)),
    )
    prefill = replace(inputs, input_batch=replace(inputs.input_batch, is_prefilling=(True,)))
    runner.warmup(prefill)
    assert runner.execution_mode == "eager"
    runner.warmup(inputs)
    assert runner.last_graph_rows == 1
    mixed = replace(inputs, dp_context=DpExecutionContext((0, 1, 8, 0), (False, True, False, False)))
    torch.testing.assert_close(runner.execute(mixed), inputs.input_ids + inputs.positions)
    assert runner.execution_mode == "graph" and runner.last_graph_rows == 1
    runner.execute(replace(mixed, dp_context=DpExecutionContext((0, 1, 8, 0), (False,) * 4)))
    assert runner.execution_mode == "eager"


def test_musa_coupled_dp_uses_group_shape_and_honors_peer_veto(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import communication
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    peer_ready = True
    monkeypatch.setattr(communication, "dp_all_true", lambda value, **kwargs: value and peer_ready)
    config = RunnerConfig(
        torch.device("cpu"),
        {"dp_size": 2, "dp_rank": 0, "ep_size": 2},
        enable_graph=True,
        max_seqs_per_batch=4,
    )
    runner = Runner(_Model(), (_MaskBuilder(),), config, MusaRunnerBackendFactory(_capture))
    inputs = replace(_inputs(1, width=1), metadata=None, dp_context=DpExecutionContext((1, 2), (True, True)))
    runner.warmup(inputs)
    assert runner.last_graph_rows == 2
    peer_ready = False
    torch.testing.assert_close(runner.execute(inputs), inputs.input_ids + inputs.positions)
    assert runner.execution_mode == "eager"


def test_musa_request_state_caches_are_shared_but_graph_inputs_are_private() -> None:
    from xllm.python_v2.platforms.musa.execution_metadatas.ple_metadata import PleMetadataBuilder
    from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadataBuilder
    from xllm.python_v2.platforms.musa.ops.cache import Qwen4LayerCache, normalize_layer_caches

    config = {
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "ple_layer_ids": [1],
        "hidden_size": 4,
        "hc_mult": 2,
        "ple_embed_dim": 8,
        "indexer_head_dim": 16,
    }
    tokens = torch.zeros(3, 1, 2, dtype=torch.long)
    conv = torch.zeros(3, 1, 9, 8, dtype=torch.bfloat16)
    index = torch.zeros(2, 8, 1, 16, dtype=torch.bfloat16)
    key = torch.zeros_like(index)
    native = [
        (None, None, None, conv, None) + (None,) * 7,
        (key, key, index, None, None) + (None,) * 7,
    ]
    with pytest.raises(NotImplementedError, match="index"):
        normalize_layer_caches(native)
    caches = normalize_layer_caches(
        native, cache_type=Qwen4LayerCache, request_states={0: {"ple_tokens": tokens, "ple_conv": conv}}
    )
    ple = PleMetadataBuilder(config)
    qsa = QsaMetadataBuilder(config)
    ple.bind_kv_caches(caches)
    qsa.bind_kv_caches(caches)
    batch = _inputs(2, width=1).input_batch
    eager = ple.build(batch, None).caches[0]
    first = ple.allocate_persistent(batch, None).caches[0]
    second = ple.allocate_persistent(batch, None).caches[0]
    assert eager.embedding is None and eager.staging is None
    assert first.tokens.data_ptr() == tokens.data_ptr() == second.tokens.data_ptr()
    assert first.convolution.data_ptr() == conv.data_ptr()
    assert first.embedding.data_ptr() != second.embedding.data_ptr()
    assert first.staging.data_ptr() != second.staging.data_ptr()

    dense = qsa.allocate_persistent(batch, None)
    sparse = qsa.allocate_persistent(batch, None)
    assert dense.index[1] is sparse.index[1] is index
    attention = SimpleNamespace(kv_seq_lens=torch.tensor([2049, 16]), graph_scheduler=object(), max_query_len=1)
    dense.sparse = False
    sparse.sparse = True
    dense.prepare_decode(attention)
    assert attention.graph_scheduler is not None and dense.complete is None
    sparse.prepare_decode(attention)
    assert attention.graph_scheduler is None and sparse.complete.tolist() == [512, 4]
    complete = sparse.complete
    attention.kv_seq_lens.add_(4)
    sparse.prepare_decode(attention)
    assert sparse.complete is complete and complete.tolist() == [513, 5]
    assert not dense.requires_sparse(4096, 2048)
    assert sparse.requires_sparse(1, 2048)

    verify = qsa.allocate_persistent(batch, None)
    verify.sparse = True
    attention.max_query_len = 3
    attention.block_table = torch.tensor([[3, 2], [1, 0]], dtype=torch.int32)
    attention.kv_seq_lens = torch.tensor([9, 3], dtype=torch.int32)
    verify.prepare_decode(attention)
    lengths, table, groups = verify.row_lengths, verify.row_table, verify.complete
    assert lengths.tolist() == [7, 8, 9, 1, 2, 3]
    assert groups.tolist() == [1, 2, 2, 0, 0, 0]
    assert table.tolist() == [[3, 2]] * 3 + [[1, 0]] * 3
    attention.kv_seq_lens.copy_(torch.tensor([3, 10]))
    attention.block_table.copy_(torch.tensor([[0, 1], [2, 3]]))
    verify.prepare_decode(attention)
    assert lengths.tolist() == [1, 2, 3, 8, 9, 10]
    assert groups.tolist() == [0, 0, 0, 2, 2, 2]
    assert table.tolist() == [[0, 1]] * 3 + [[2, 3]] * 3


def test_musa_qwen4_graph_masks_warmup_but_not_replay() -> None:
    from xllm.python_v2.platforms.musa.attention_metadata_view import AttentionMetadataView
    from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4ForCausalLM
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    class CaptureModel(_Model):
        graph_capture_input = staticmethod(Qwen4ForCausalLM.graph_capture_input)

    class RecordingBuilder(_MaskBuilder):
        def update_persistent(self, persistent_metadata, input_batch, metadata):
            seen.append(metadata)
            super().update_persistent(persistent_metadata, input_batch, metadata)

    slots = torch.tensor([1, 2], dtype=torch.int32)
    live = AttentionMetadataView(
        slot_mapping=slots,
        block_table=None,
        kv_seq_lens=slots,
        linear_state_indices=slots,
        linear_state_read_indices=slots,
        linear_state_write_indices=slots,
        has_initial_state=slots > 0,
    )
    seen = []
    inputs = replace(_inputs(2, width=1), metadata=live)
    config = RunnerConfig(torch.device("cpu"), {}, enable_graph=True, max_seqs_per_batch=2)
    runner = Runner(CaptureModel(), (RecordingBuilder(),), config, MusaRunnerBackendFactory(_capture))
    runner.warmup(inputs)
    runner.warmup(inputs)
    for scratch in seen:
        assert scratch.slot_mapping.tolist() == [-1, -1]
        assert scratch.linear_state_indices.tolist() == [0, 0]
        assert scratch.linear_state_read_indices is scratch.linear_state_write_indices is None
        assert scratch.has_initial_state is None
    assert len(seen) == 2
    runner.execute(inputs)
    assert runner.execution_mode == "graph"
    assert seen[-1] is live and slots.tolist() == [1, 2]


def test_musa_graph_variants_require_separate_warmup() -> None:
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    class VariantModel(_Model):
        def graph_variant(self, inputs: ModelInput) -> int:
            return inputs.input_batch.num_computed_tokens[0]

    config = RunnerConfig(torch.device("cpu"), {}, enable_graph=True, max_seqs_per_batch=1)
    runner = Runner(VariantModel(), (_MaskBuilder(),), config, MusaRunnerBackendFactory(_capture))
    first = _inputs(1, width=1)
    second = replace(first, input_batch=replace(first.input_batch, num_computed_tokens=(8,)))

    runner.warmup(first)
    runner.execute(first)
    assert runner.execution_mode == "graph"
    runner.execute(second)
    assert runner.execution_mode == "eager"
    runner.warmup(second)
    runner.execute(second)
    assert runner.execution_mode == "graph"

    class MultiVariantModel(VariantModel):
        def graph_warmup_variants(self, inputs: ModelInput) -> tuple[int, ...]:
            return (self.graph_variant(first), self.graph_variant(second))

        def prepare_graph_inputs(self, tokens, contexts, variant):
            prepared.append(variant)

    prepared: list[int] = []
    runner = Runner(MultiVariantModel(), (_MaskBuilder(),), config, MusaRunnerBackendFactory(_capture))
    runner.warmup(first)
    assert sorted(prepared) == sorted([first.input_batch.num_computed_tokens[0], 8])
    prepared.clear()
    for inputs in (first, second, first):
        runner.execute(inputs)
        assert runner.execution_mode == "graph"
    assert prepared == [first.input_batch.num_computed_tokens[0], 8, first.input_batch.num_computed_tokens[0]]


def test_musa_partial_warmup_validates_dispatched_buckets_and_explicit_sizes() -> None:
    from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory

    config = RunnerConfig(
        torch.device("cpu"),
        {"graph_capture_sizes_inferred": True},
        enable_graph=True,
        max_seqs_per_batch=4,
        graph_capture_sizes=(1, 2, 4),
    )
    pipeline = SingleModelExecutionPipeline(_Model(), (_MaskBuilder(),), config, MusaRunnerBackendFactory(_capture))
    warmup = (_inputs(1, width=1), _inputs(2, width=1))
    pipeline.warmup(warmup)
    for size, mode in ((2, "graph"), (3, "eager")):
        inputs = _inputs(size, width=1, offset=3)
        torch.testing.assert_close(pipeline.execute(inputs), inputs.input_ids + inputs.positions)
        assert pipeline.runner.execution_mode == mode
    explicit = replace(config, model_config={})
    strict = SingleModelExecutionPipeline(_Model(), (_MaskBuilder(),), explicit, MusaRunnerBackendFactory(_capture))
    with pytest.raises(RuntimeError, match=r"missing=\[4\]"):
        strict.warmup(warmup)


def test_unwarmed_graph_execution_falls_back_to_eager() -> None:
    model = _Model()
    runner = Runner(
        model,
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(_capture),
    )
    inputs = _inputs(requests=2, width=1)

    output = runner.execute(inputs)
    torch.testing.assert_close(output, inputs.input_ids + inputs.positions)
    assert runner.execution_mode == "eager"
    assert model.calls == 1

    runner.warmup(inputs)
    runner.execute(inputs)
    assert runner.execution_mode == "graph"
    assert model.calls == 3


def test_musa_draft_output_survives_target_replay_and_reset() -> None:
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("MUSA device unavailable")
    pytest.importorskip("xllm_export")
    from xllm.python_v2.model_executor.model_output import DraftProposal, ModelOutput
    from xllm.python_v2.platforms.musa.runners.musa_graph import MusaGraphRunner

    class Draft(nn.Module):
        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> ModelOutput:
            return ModelOutput(draft_proposal=DraftProposal((input_ids + positions)[:, None]))

    device = torch.device("musa", 0)
    config = RunnerConfig(device, enable_graph=True, max_seqs_per_batch=2)
    target = MusaGraphRunner(_Model(), (), config)
    draft = MusaGraphRunner(Draft(), (), config)
    inputs = _inputs(requests=2, width=1)
    tokens = inputs.input_ids.to(device)
    positions = inputs.positions.to(device)
    batch = replace(inputs.input_batch, input_ids=tokens, positions=positions)
    inputs = replace(inputs, input_ids=tokens, positions=positions, input_batch=batch)

    target.warmup(inputs)
    draft.warmup(inputs)
    target_graph = next(iter(target._entries.values())).graph
    draft_graph = next(iter(draft._entries.values())).graph
    assert target_graph.pool() != draft_graph.pool()
    expected = tokens + positions
    proposal = draft.execute(inputs).draft_proposal.token_ids
    tokens.add_(7)
    torch.testing.assert_close(target.execute(inputs), tokens + positions)
    torch.testing.assert_close(proposal[:, 0], expected)
    target.reset_graphs()
    torch.testing.assert_close(draft.execute(inputs).draft_proposal.token_ids[:, 0], tokens + positions)
    draft.reset_graphs()


def test_graph_host_load_precedes_capture_and_replay() -> None:
    from xllm.python_v2.platforms.musa.executor import _LayerLoadContext
    from xllm.python_v2.platforms.musa.runners.musa_graph import MusaGraphRunner

    cache = torch.zeros(1)

    class CacheModel(nn.Module):
        def forward(
            self, input_ids: torch.Tensor, positions: torch.Tensor, input_embedding: torch.Tensor | None = None
        ) -> torch.Tensor:
            assert get_forward_context().layer_load_context is None
            return input_ids + positions + cache

    runner = MusaGraphRunner(CacheModel(), (), RunnerConfig(torch.device("cpu"), enable_graph=True), _capture)
    for step, value in enumerate((11, 23)):
        synchronizer = Mock()
        synchronizer.size.return_value = 2

        def wait(event_index: int, loaded_value: int = value) -> bool:
            assert event_index == 0
            cache.fill_(loaded_value)
            return True

        synchronizer.synchronize_layer.side_effect = wait
        context = _LayerLoadContext(synchronizer, 2, event_count=1)
        inputs = replace(_inputs(requests=1, width=1), layer_load_context=context)
        output = runner.warmup(inputs) if step == 0 else runner.execute(inputs)
        torch.testing.assert_close(output, inputs.input_ids + inputs.positions + value, check_dtype=False)
        context.synchronize_layer(0)
        context.synchronize_layer(1)
        synchronizer.synchronize_layer.assert_called_once_with(0)
        assert all(entry.inputs.layer_load_context is None for entry in runner._entries.values())


def test_host_load_abort_stops_graph_and_draft_execution() -> None:
    from xllm.python_v2.platforms.musa.executor import _LayerLoadContext
    from xllm.python_v2.platforms.musa.runners.musa_graph import MusaGraphRunner

    model = _Model()
    capture = Mock(wraps=_capture)
    runner = MusaGraphRunner(model, (), RunnerConfig(torch.device("cpu"), enable_graph=True), capture)
    synchronizer = Mock()
    synchronizer.size.return_value = 2
    synchronizer.synchronize_layer.return_value = False
    inputs = replace(_inputs(requests=1, width=1), layer_load_context=_LayerLoadContext(synchronizer, 1, 1))
    with pytest.raises(RuntimeError, match="load interrupted at event 0"):
        runner.warmup(inputs)
    capture.assert_not_called()

    runner.warmup(replace(inputs, layer_load_context=None))
    calls = model.calls
    with pytest.raises(RuntimeError, match="load interrupted at event 0"):
        runner.execute(inputs)
    assert model.calls == calls

    with pytest.raises(RuntimeError, match="load interrupted at event 1"):
        _LayerLoadContext(synchronizer, 1).synchronize_event(1)
    assert synchronizer.synchronize_layer.call_args.args == (1,)


def test_replay_updates_registered_graph_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    fake_stream = _FakeStream(events)
    monkeypatch.setattr(
        torch,
        "npu",
        _FakeNpu(fake_stream, events),
        raising=False,
    )
    runner = AclGraphRunner(
        _Model(),
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True),
        _capture,
    )
    runner._update_stream = fake_stream
    runner._replay_done_event = _FakeEvent(events)
    graph = SimpleNamespace(replay=lambda: events.append("replay"))
    entry = SimpleNamespace(graph=graph, tasks=(_FakeTask(events),))
    runner._replay(entry)  # noqa: SLF001 - direct coverage of the task-update branch
    assert events == ["replay", "wait", "begin", "update", "end", "record", "record"]


class _FakeStream:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def wait_event(self, event: object) -> None:
        del event
        self.events.append("wait")

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        del exc_type, exc, traceback


class _FakeEvent:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def record(self, stream: object) -> None:
        del stream
        self.events.append("record")


class _FakeTask:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.handle = object()
        self.event = _FakeEvent(events)

    def update(self) -> None:
        self.events.append("update")


class _FakeNpu:
    def __init__(self, stream: _FakeStream, events: list[str]) -> None:
        self._stream = stream
        self.events = events

    def stream(self, stream: object) -> object:
        del stream
        return self._stream

    def current_stream(self) -> _FakeStream:
        return self._stream

    def graph_task_update_begin(self, stream: object, handle: object) -> None:
        del stream, handle
        self.events.append("begin")

    def graph_task_update_end(self, stream: object) -> None:
        del stream
        self.events.append("end")


def test_capture_and_replay_failures_are_not_retried_as_eager() -> None:
    model = _Model()

    def fail_capture(forward: object) -> object:
        forward()
        raise RuntimeError("capture failed")

    runner = Runner(
        model,
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(fail_capture),
    )
    inputs = _inputs(requests=2, width=1)
    with pytest.raises(RuntimeError, match="capture failed"):
        runner.warmup(inputs)
    assert model.calls == 1
    graph = Mock()
    graph.replay.side_effect = RuntimeError("replay failed")
    runner = Runner(
        model,
        (),
        RunnerConfig(torch.device("cpu"), enable_graph=True, max_seqs_per_batch=4),
        NpuRunnerBackendFactory(lambda forward: (graph, forward())),
    )
    runner.warmup(inputs)
    with pytest.raises(RuntimeError, match="replay failed"):
        runner.execute(inputs)
    assert model.calls == 2


class _PeerPipeline(ExecutionPipeline):
    def __init__(self, config: RunnerConfig, factory: NpuRunnerBackendFactory) -> None:
        super().__init__(config, factory)
        self.first_runner = self.register_runner(_Model(), ())
        self.second_runner = self.register_runner(_Model(), ())

    def execute(self, inputs: ModelInput) -> torch.Tensor:
        return self.first_runner.execute(inputs) + self.second_runner.execute(inputs)


def test_pipeline_registers_peer_runners_explicitly_and_single_stage_is_opt_in() -> None:
    config = RunnerConfig(torch.device("cpu"))
    pipeline = _PeerPipeline(config, NpuRunnerBackendFactory())
    assert len(pipeline.runners) == 2
    assert all(type(runner) is Runner for runner in pipeline.runners)
    assert not hasattr(pipeline, "entry_runner")
    inputs = _inputs(requests=1, width=1)
    torch.testing.assert_close(pipeline.execute(inputs), 2 * (inputs.input_ids + inputs.positions))

    single = SingleModelExecutionPipeline(_Model(), (), config, NpuRunnerBackendFactory())
    assert isinstance(single, SingleModelExecutionPipeline)
    assert len(single.runners) == 1
    assert single.runners[0] is single.runner
    torch.testing.assert_close(single.execute(inputs), inputs.input_ids + inputs.positions)


def test_dp_dummy_uses_the_group_wide_graph_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(distributed, "dp_all_true", lambda value, **kwargs: value)
    runner = Runner(
        _Model(),
        (_MaskBuilder(),),
        RunnerConfig(
            torch.device("cpu"),
            {"dp_size": 2, "dp_rank": 0},
            enable_graph=True,
            max_seqs_per_batch=4,
        ),
        NpuRunnerBackendFactory(_capture),
    )
    real = _inputs(requests=4, width=1)
    real = replace(
        real,
        dp_context=DpExecutionContext((4, 4), (True, True)),
    )
    runner.warmup(real)

    source = _inputs(requests=2, width=1)
    dummy_batch = replace(
        source.input_batch,
        num_reqs=0,
        num_scheduled_tokens=(),
        num_computed_tokens=(),
        query_start_loc=(0,),
        is_prefilling=(),
        is_dummy=True,
    )
    dummy = replace(
        source,
        input_batch=dummy_batch,
        dp_context=DpExecutionContext((2, 4), (True, True)),
    )

    with torch.no_grad():
        output = runner.execute(dummy)

    assert runner.execution_mode == "graph"
    assert output.shape == (2,)
    torch.testing.assert_close(output, dummy.input_ids + dummy.positions)


def test_ipc_all_gather_and_tp_argmax_warmup_capture_and_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xllm.python_v2.platforms.musa.ops.distributed import all_reduce_norm, communication
    from xllm.python_v2.platforms.musa.ops.tilelang import distributed_argmax

    group = Mock()
    group.size.return_value = 2
    group.rank.return_value = 0
    monkeypatch.setattr(communication, "_group", lambda name, device: group)
    monkeypatch.setattr(communication, "_is_musa_device", lambda device: True)
    monkeypatch.setattr(communication.dist, "get_backend", lambda group: "mccl")

    all_reduce_fallback = Mock(side_effect=AssertionError("MCCL dist.all_reduce must not run"))
    monkeypatch.setattr(communication.dist, "all_reduce", all_reduce_fallback)

    def fake_all_gather(outputs: list[torch.Tensor], value: torch.Tensor, *, group: object) -> None:
        del group
        outputs[0].copy_(value)
        outputs[1].copy_(value + 1)

    all_gather_fallback = Mock(side_effect=fake_all_gather)
    monkeypatch.setattr(communication.dist, "all_gather", all_gather_fallback)

    def gather_into(output: torch.Tensor, value: torch.Tensor, *, group: object) -> None:
        fake_all_gather(list(output.chunk(group.size())), value, group=group)

    tensor_gather = Mock(side_effect=gather_into)
    monkeypatch.setattr(communication.dist, "all_gather_into_tensor", tensor_gather)

    def fake_pack(dtype: str, local_vocab: int):
        del dtype, local_vocab

        def _run(values: torch.Tensor, indices: torch.Tensor, packed: torch.Tensor) -> None:
            packed[:, 0] = values.to(torch.float32).view(torch.int32)
            packed[:, 1] = indices.to(torch.int32)

        return _run

    def fake_select(tp_size: int, local_vocab: int):
        del tp_size

        def _run(candidates: torch.Tensor, tokens: torch.Tensor) -> None:
            tokens.copy_(candidates[1, :, 1].to(torch.int64) + local_vocab)

        return _run

    monkeypatch.setattr(distributed_argmax, "pack_candidates_kernel", fake_pack)
    monkeypatch.setattr(distributed_argmax, "select_candidate_kernel", fake_select)

    communicator = all_reduce_norm.MusaAllReduceNorm.__new__(all_reduce_norm.MusaAllReduceNorm)
    communicator.device = torch.device("cpu")
    communicator.rank = 0
    communicator.world_size = 2
    communicator.hidden = 16
    communicator.max_rows = 4
    communicator._staging_slot = 0
    communicator._staging_slots = []
    communicator._partials = torch.zeros(8, dtype=torch.int64)
    communicator._signals = torch.zeros(8, dtype=torch.int64)
    monkeypatch.setattr(communication, "_TP_REDUCERS", {("cpu", group): communicator._reduce_inplace})

    def fake_xllm_tp_all_reduce(
        rank_data: torch.Tensor,
        partials: torch.Tensor,
        signals: torch.Tensor,
        x: torch.Tensor,
        rank: int,
        world_size: int,
    ) -> torch.Tensor:
        del rank_data, partials, signals, rank
        out = x.clone()
        if world_size == 4:
            if out[:, 5:512].any():
                out[:, 512:] = out[:, :512].repeat(1, 3)
            else:
                out[:, 15:20] = out[:, :5]
                out[:, 15] += 1
            return out
        # Simulate rank 1 contribution for shard gather (all ones in cols 0..7) vs argmax.
        if torch.equal(out[:, :8], torch.ones_like(out[:, :8])):
            out[:, 8:] = out[:, :8] + 2
        else:
            out[:, 5] = torch.tensor([10.0, 20.0], dtype=torch.bfloat16)
            out[:, 6] = 3
        return out

    monkeypatch.setattr(torch.ops.xllm_ops, "tp_all_reduce", fake_xllm_tp_all_reduce, raising=False)

    shard = torch.ones((2, 8), dtype=torch.bfloat16)
    logits = torch.tensor(
        [
            [1.0, 5.0, 2.0, 0.0],
            [0.0, 1.0, 4.0, 2.0],
        ],
        dtype=torch.bfloat16,
    )

    # 1. Warmup + capture path exercises IPC without touching dist.all_reduce.
    with all_reduce_norm.prepare_tp_norm_inputs() as registration:
        warm_gathered = communication.all_gather(shard, dim=-1, world_size=2)
        warm_tokens = communication.tp_argmax(logits, 2)
    assert warm_gathered.shape == (2, 16)
    assert warm_tokens.tolist() == [6, 7]
    assert all_gather_fallback.call_count == 1
    tensor_gather.assert_called_once()
    tensor_gather.reset_mock()
    all_reduce_fallback.assert_not_called()

    all_gather_fallback.reset_mock()
    with registration.capture():
        captured_gathered = communication.all_gather(shard, dim=-1, world_size=2)
        captured_tokens = communication.tp_argmax(logits, 2)
    torch.testing.assert_close(captured_gathered[:, :8], shard)
    torch.testing.assert_close(captured_gathered[:, 8:], shard + 2)
    assert captured_tokens.tolist() == [7, 7]
    tensor_gather.assert_not_called()
    all_gather_fallback.assert_not_called()
    all_reduce_fallback.assert_not_called()

    # 2. Pre-capture validation fails fast if IPC is unsupported for the call.
    with all_reduce_norm.prepare_tp_norm_inputs():
        with pytest.raises(RuntimeError, match="all_gather requires IPC TP reduction support"):
            communication.all_gather(torch.ones((5, 8), dtype=torch.bfloat16), dim=-1, world_size=2)
        with pytest.raises(RuntimeError, match="tp_argmax requires IPC TP reduction support"):
            communication.tp_argmax(torch.ones((5, 4), dtype=torch.bfloat16), 2)

    communicator.world_size = 4
    communicator.hidden = 2048
    communicator.max_rows = 2049
    group.size.return_value = 4
    wide_shard = torch.arange(1, 2050, dtype=torch.bfloat16)[:, None].expand(-1, 512)
    wide_logits = logits.repeat(1025, 1)[:2049]
    with all_reduce_norm.prepare_tp_norm_inputs() as registration:
        communication.all_gather(wide_shard, dim=-1, world_size=4)
        communication.tp_argmax(wide_logits, 4)
    all_gather_fallback.reset_mock()
    tensor_gather.reset_mock()
    with registration.capture():
        gathered = communication.all_gather(wide_shard, dim=-1, world_size=4)
        tokens = communication.tp_argmax(wide_logits, 4)
    tensor_gather.assert_not_called()
    torch.testing.assert_close(gathered, wide_shard.repeat(1, 4))
    torch.testing.assert_close(tokens, 3 * wide_logits.shape[1] + wide_logits.argmax(-1))
    all_gather_fallback.assert_not_called()
    all_reduce_fallback.assert_not_called()

    # 3. Registered reducer returning False must not fall back to dist.all_reduce,
    #    and must fail fast instead of hitting MCCL during graph capture.
    class _RejectingCommunicator:
        def __init__(self) -> None:
            self.hidden = 16
            self.max_rows = 4
            self.rank = 0
            self.world_size = 2

        def reduce(self, tensor: torch.Tensor) -> bool:
            del tensor
            return False

    rejector = _RejectingCommunicator()
    group.size.return_value = 2
    monkeypatch.setattr(communication, "_TP_REDUCERS", {("cpu", group): rejector.reduce})
    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(tp_all_reduce=lambda tensor: None))

    tensor_gather.reset_mock()
    all_gather_fallback.reset_mock()
    eager_gathered = communication.all_gather(shard, dim=-1, world_size=2)
    eager_tokens = communication.tp_argmax(logits, 2)
    assert eager_gathered.shape == (2, 16)
    assert eager_tokens.tolist() == [6, 7]
    assert all_gather_fallback.call_count == 1
    tensor_gather.assert_called_once()
    tensor_gather.reset_mock()
    all_reduce_fallback.assert_not_called()

    variable = communication.group_all_gather_variable(shard[:1], (1, 0), "tp")
    assert torch.equal(variable, shard[:1])
    tensor_gather.assert_called_once()
    tensor_gather.reset_mock()
    row = communication.group_all_gather(shard[:1], dim=1, group_name="tp")
    assert torch.equal(row, torch.cat([shard[:1], shard[:1] + 1], dim=1))
    tensor_gather.assert_called_once()
    tensor_gather.reset_mock()
    all_gather_fallback.reset_mock()
    monkeypatch.setattr(all_reduce_norm, "is_graph_capture_active", lambda: True)
    with pytest.raises(RuntimeError, match="all_gather IPC TP reducer rejected call"):
        communication.all_gather(shard, dim=-1, world_size=2)
    with pytest.raises(RuntimeError, match="tp_argmax IPC TP reducer rejected call"):
        communication.tp_argmax(logits, 2)
    tensor_gather.assert_not_called()
    all_gather_fallback.assert_not_called()
    all_reduce_fallback.assert_not_called()
