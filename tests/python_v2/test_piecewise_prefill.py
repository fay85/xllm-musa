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

import sys
import types
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from scripts.logger import logger
from xllm.python_v2.model_executor.input_batch import InputBatch
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import ModelOutput
from xllm.python_v2.model_executor.runner import Runner, RunnerConfig
from xllm.python_v2.platforms.musa.piecewise_session import active_piecewise_session
from xllm.python_v2.platforms.musa.runners.musa_graph import _trim_graph_output
from xllm.python_v2.platforms.musa.runners.piecewise_graph import MusaPiecewisePrefillRunner


class _Stream:
    def __init__(self, device: object | None = None) -> None:
        del device

    def synchronize(self) -> None:
        return None

    def wait_stream(self, other: object) -> None:
        del other


class _StreamContext:
    def __init__(self, stream: object) -> None:
        del stream

    def __enter__(self) -> _StreamContext:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        del exc_type, exc, tb
        return False


class _Graph:
    def capture_begin(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    def capture_end(self) -> None:
        return None

    def replay(self) -> None:
        return None

    def reset(self) -> None:
        return None


class _Guard:
    def __init__(self, index: int) -> None:
        del index

    def __enter__(self) -> _Guard:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        del exc_type, exc, tb
        return False


class _SplitModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.token_rows: list[int] = []
        self.replay_rows: list[int] = []

    def forward(self, tokens: torch.Tensor, positions: torch.Tensor, embedding: torch.Tensor | None) -> ModelOutput:
        del positions, embedding
        self.token_rows.append(int(tokens.shape[0]))
        hidden = torch.zeros(tokens.shape[0], 2)
        session = active_piecewise_session()
        if session is not None:
            rows = self.replay_rows

            def replay(contexts: object, num_tokens: int) -> None:
                del contexts
                rows.append(num_tokens)

            session.run_eager(replay, {}, session.capture_num_tokens, hidden)
        return ModelOutput(hidden_states=hidden)


def _config(max_tokens: int) -> RunnerConfig:
    return RunnerConfig(
        device=torch.device("cpu"),
        model_config={"enable_prefill_piecewise_graph": True, "max_tokens_for_graph_mode": max_tokens, "cp_size": 1},
    )


def _runner(monkeypatch, max_tokens: int, stride: int, model: nn.Module | None = None) -> MusaPiecewisePrefillRunner:
    monkeypatch.setenv("XLLM_MUSA_PREFILL_GRAPH_STRIDE", str(stride))
    monkeypatch.setenv("XLLM_MUSA_PREFILL_GRAPH_MAX_ENTRIES", "4")
    runner = MusaPiecewisePrefillRunner(nn.Identity() if model is None else model, (), _config(max_tokens))
    runner._enabled = True
    return runner


def _inputs(num_tokens: int) -> ModelInput:
    ids = torch.arange(num_tokens, dtype=torch.int32)
    positions = torch.arange(num_tokens, dtype=torch.int32)
    batch = InputBatch(
        input_ids=ids,
        positions=positions,
        num_reqs=1,
        num_tokens=num_tokens,
        num_scheduled_tokens=(num_tokens,),
        num_computed_tokens=(0,),
        query_start_loc=(0, num_tokens),
        is_prefilling=(True,),
        num_tokens_after_padding=num_tokens,
    )
    return ModelInput(
        ids,
        positions,
        batch,
        metadata=SimpleNamespace(is_prefill=True, is_spec_verify=False, is_chunked_prefill=False),
    )


@contextmanager
def _stub_musa_capture():
    created = not hasattr(torch, "musa")
    if created:
        torch.musa = types.SimpleNamespace()
    runtime = types.ModuleType("xllm_runtime")
    runtime.DeviceCaptureGuard = _Guard
    with (
        patch.object(torch.musa, "Stream", _Stream, create=True),
        patch.object(torch.musa, "stream", lambda stream: _StreamContext(stream), create=True),
        patch.object(torch.musa, "current_stream", lambda device=None: _Stream(), create=True),
        patch.object(torch.musa, "current_device", lambda: 0, create=True),
        patch.object(torch.musa, "synchronize", lambda device=None: None, create=True),
        patch.object(torch.musa, "graph_pool_handle", lambda: object(), create=True),
        patch.object(torch.musa, "MUSAGraph", _Graph, create=True),
        patch.dict(sys.modules, {"xllm_runtime": runtime}),
    ):
        yield
    if created:
        del torch.musa


def test_bucket_stays_within_the_token_cap(monkeypatch) -> None:
    runner = _runner(monkeypatch, max_tokens=128, stride=256)

    assert runner._bucket(100) == 128
    assert runner.can_execute(_inputs(100))
    assert runner._bucket(200) is None
    assert not runner.can_execute(_inputs(200))

    wide = _runner(monkeypatch, max_tokens=300, stride=256)
    assert wide._bucket(200) == 256
    assert wide._bucket(257) == 300


def test_stride_above_the_cap_warns_once(monkeypatch) -> None:
    messages: list[str] = []
    monkeypatch.setattr(logger, "warning", lambda message, *args, **kwargs: messages.append(str(message)))
    monkeypatch.setattr(
        "xllm.python_v2.platforms.musa.runners.piecewise_graph.prefill_piecewise_enabled",
        lambda config: True,
    )
    monkeypatch.setenv("XLLM_MUSA_PREFILL_GRAPH_STRIDE", "256")
    MusaPiecewisePrefillRunner(nn.Identity(), (), _config(128))

    assert any("clamped to the token cap" in message for message in messages)


def test_runner_reset_reaches_the_eager_backend() -> None:
    calls: list[str] = []

    class _Backend:
        last_graph_rows = None

        def __init__(self, name: str) -> None:
            self._name = name

        def can_execute(self, inputs: ModelInput) -> bool:
            del inputs
            return False

        def warmup(self, inputs: ModelInput) -> ModelOutput:
            del inputs
            raise AssertionError(self._name)

        def reset_graphs(self) -> None:
            calls.append(self._name)

        def execute(self, inputs: ModelInput) -> ModelOutput:
            del inputs
            raise AssertionError(self._name)

    class _Factory:
        def create(self, model: nn.Module, builders: object, config: RunnerConfig) -> tuple[_Backend, _Backend]:
            del model, builders, config
            return _Backend("eager"), _Backend("graph")

    runner = Runner(nn.Identity(), (), RunnerConfig(device=torch.device("cpu")), _Factory())
    runner.reset_graphs()

    assert calls == ["graph", "eager"]


def test_capture_warms_the_bucket_and_trims_the_output(monkeypatch) -> None:
    model = _SplitModel()
    runner = _runner(monkeypatch, max_tokens=64, stride=8, model=model)
    output = None
    with _stub_musa_capture():
        output = runner.execute(_inputs(5))

    assert model.token_rows == [8, 8, 8]
    assert model.replay_rows == [5, 5, 5, 5]
    entry = next(iter(runner._entries.values()))
    assert len(entry.segments) == len(entry.eager_ops) + 1
    assert isinstance(output, ModelOutput)
    assert output.hidden_states is not None
    assert output.hidden_states.shape[0] == 5

    runner.reset_graphs()
    assert len(runner._entries) == 0


def test_trim_hides_bucket_rows_on_tuples() -> None:
    trimmed = _trim_graph_output((torch.arange(8), torch.arange(8)), _inputs(5), 1)

    assert trimmed[0].shape[0] == 5
    assert trimmed[1].shape[0] == 5
