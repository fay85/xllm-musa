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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from xllm.python import distributed as legacy_distributed
from xllm.python import registry as legacy_registry
from xllm.python.distributed import collectives
from xllm.python.model_executor.model_output import ModelOutput
from xllm.python_v2 import python_v2_executor, registry, runtime
from xllm.python_v2.model_executor.model_output import DraftProposal
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.model_executor.runtime_input import RuntimeInput
from xllm.python_v2.platforms.npu import executor as npu_executor
from xllm.python_v2.platforms.npu.ops.cache import LayerCache


class _FakeModelExecutor:
    def __init__(self) -> None:
        self.caches: tuple[LayerCache, ...] = ()
        self.inputs: object | None = None
        self.warmup_inputs: object | None = None
        self.graph_capture_validated = False
        self.graphs_reset = False

    def bind_kv_caches(self, caches: tuple[LayerCache, ...]) -> None:
        self.caches = caches

    def execute_model(self, inputs: object) -> V2ModelOutput:
        self.inputs = inputs
        return V2ModelOutput(
            draft_proposal=DraftProposal(torch.tensor([[1, 2]]), torch.ones(1, 2, 1)),
            hidden_states=torch.zeros(1, 4),
        )

    def warmup_one(self, inputs: object) -> V2ModelOutput:
        self.warmup_inputs = inputs
        return V2ModelOutput(hidden_states=torch.ones(1, 4))

    def validate_graph_capture(self) -> None:
        self.graph_capture_validated = True

    def reset_graphs(self) -> None:
        self.graphs_reset = True


class _FakePlatformExecutor:
    def __init__(self, output: object) -> None:
        self.output = output
        self.request: RuntimeInput | None = None
        self.caches: object | None = None
        self.device_only_enabled: bool | None = None
        self.reset_count = 0
        self.warmup_inputs: object | None = None

    def bind_kv_caches(self, kv_caches: object) -> None:
        self.caches = kv_caches

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        return kv_page_size == 16

    def set_device_only_decode_inputs(self, enabled: bool) -> None:
        self.device_only_enabled = enabled

    def reset_graphs(self) -> None:
        self.reset_count += 1

    def warmup(self, inputs: object) -> None:
        self.warmup_inputs = inputs

    def execute(self, inputs: RuntimeInput) -> object:
        self.request = inputs
        return self.output


class _OpaqueMetadata:
    def __getattr__(self, name: str) -> object:
        raise AssertionError(f"common facade inspected opaque metadata attribute {name!r}")


def _metadata() -> SimpleNamespace:
    zeros = torch.zeros(1, dtype=torch.int32)
    return SimpleNamespace(
        slot_mapping=zeros,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        kv_seq_lens=torch.ones(1, dtype=torch.int32),
        linear_state_indices=None,
        linear_state_read_indices=None,
        linear_state_write_indices=None,
        has_initial_state=None,
        num_accepted_tokens=None,
        q_cu_seq_lens=None,
        q_cu_seq_lens_host_values=None,
        kv_seq_lens_host_values=(1,),
        new_cache_slots_host_values=(0,),
        is_prefill=False,
        is_chunked_prefill=False,
        is_spec_verify=False,
        use_dflash_proposal_attention=False,
        is_dummy=False,
        dp_execution_token_counts=(1,),
        dp_is_decode=(True,),
    )


def _input_batch_metadata() -> SimpleNamespace:
    return SimpleNamespace(
        num_reqs=1,
        num_tokens=1,
        num_scheduled_tokens=(1,),
        num_computed_tokens=(0,),
        query_start_loc=(0, 1),
        is_prefilling=(False,),
    )


def _runtime_input(*, metadata: object | None = None) -> RuntimeInput:
    tokens = torch.tensor([7], dtype=torch.int64)
    return RuntimeInput(
        input_ids=tokens,
        positions=torch.tensor([0]),
        metadata=_metadata() if metadata is None else metadata,
        input_batch_metadata=_input_batch_metadata(),
    )


def test_model_registry_uses_the_embedded_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    detect_device = Mock(side_effect=AssertionError("embedded runtime already selected a platform"))
    initialize_runtime = Mock()
    resolve_class = Mock(return_value=nn.Identity)
    monkeypatch.setattr(legacy_registry.current_platform, "device_type", detect_device)
    monkeypatch.setattr(runtime, "initialize_runtime", initialize_runtime)
    monkeypatch.setattr(registry, "get_model_class", resolve_class)
    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(platform="musa"))

    assert legacy_registry.get_model_class("deepseek_v41", "python_v2") is nn.Identity
    initialize_runtime.assert_called_once_with("musa")
    resolve_class.assert_called_once_with("musa", "deepseek_v41")
    detect_device.assert_not_called()


def test_musa_runtime_bridge_exposes_named_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python_v2.platforms.musa import runtime as musa_runtime
    from xllm.python_v2.platforms.npu import runtime as npu_runtime

    tp = object()
    groups = {name: object() for name in ("dp", "moe_ep", "moe_tp", "pp", "dcp")}
    monkeypatch.setattr(legacy_distributed, "tp_group", lambda _device: tp)
    monkeypatch.setattr(collectives, "named_group", lambda name, _device: groups.get(name))
    assert python_v2_executor._runtime_distributed_groups({"device": "musa:0"}, musa_runtime) == {
        "tp": tp,
        **groups,
    }
    assert python_v2_executor._runtime_distributed_groups({"device": "npu:0"}, npu_runtime) == {
        "tp": tp,
        "dp": groups["dp"],
    }
    npu_moe = {"device": "privateuseone:0", "num_experts": 8}
    assert python_v2_executor._runtime_distributed_groups(npu_moe, npu_runtime) == {
        "tp": tp,
        "dp": groups["dp"],
        "moe_ep": groups["moe_ep"],
        "moe_tp": groups["moe_tp"],
    }


def test_common_executor_preserves_opaque_data_and_delegates(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_output = object()
    platform_executor = _FakePlatformExecutor(sentinel_output)
    captured: dict[str, object] = {}

    def create_executor(
        model: object,
        config: dict[str, object],
        max_seqs: int,
        graph_limit: int | None,
        *,
        distributed_groups: object,
    ) -> object:
        captured.update(
            model=model,
            config=config,
            max_seqs=max_seqs,
            graph_limit=graph_limit,
            distributed_groups=distributed_groups,
        )
        return platform_executor

    runtime = SimpleNamespace(create_executor=create_executor)
    requested_platforms: list[str] = []

    def initialize_runtime(platform: str) -> SimpleNamespace:
        requested_platforms.append(platform)
        return runtime

    monkeypatch.setattr(python_v2_executor, "initialize_runtime", initialize_runtime)
    groups = {"tp": object()}
    monkeypatch.setattr(python_v2_executor, "_runtime_distributed_groups", lambda config, runtime: groups)
    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(platform="fake-platform"))
    model = nn.Identity()
    adapter = python_v2_executor.PythonV2Executor(model, {}, 4, 8)

    with pytest.raises(ValueError, match="does not match native runtime platform"):
        python_v2_executor.PythonV2Executor(model, {"platform": "other-platform"}, 4, 8)

    assert requested_platforms == ["fake-platform"]
    assert adapter.platform == "fake-platform"
    assert captured["model"] is model
    assert captured["max_seqs"] == 4
    assert captured["graph_limit"] == 8
    assert captured["distributed_groups"] is groups

    caches = [object()]
    adapter.bind_kv_caches(caches)
    assert platform_executor.caches is caches

    hidden, positions, slots = torch.zeros(1, 4), torch.tensor([0]), torch.tensor([0])
    synchronizer = object()
    write_context_kv = Mock(return_value=hidden)
    monkeypatch.setattr(model, "write_context_kv", write_context_kv, raising=False)
    assert adapter.write_context_kv(hidden, positions, slots, synchronizer)
    write_context_kv.assert_called_once_with(hidden, positions, slots, caches, synchronizer)
    assert adapter.supports_device_only_decode_inputs(16)
    assert not adapter.supports_unscaled_fp8_kv_cache()
    monkeypatch.setattr(platform_executor, "supports_unscaled_fp8_kv_cache", lambda: True, raising=False)
    assert adapter.supports_unscaled_fp8_kv_cache()
    adapter.set_device_only_decode_inputs(True)
    assert platform_executor.device_only_enabled
    adapter.reset_graphs()
    assert platform_executor.reset_count == 1
    model_input = object()
    adapter.warmup(model_input)  # type: ignore[arg-type]
    assert platform_executor.warmup_inputs is model_input

    opaque = _OpaqueMetadata()
    output = adapter.execute(
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([0]),
        opaque,
        input_batch_metadata=object(),
        sampling_input=object(),
    )

    assert output is sentinel_output
    assert platform_executor.request is not None
    assert platform_executor.request.metadata is opaque
    assert platform_executor.request.input_batch_metadata is not None


def test_common_executor_converts_stage_output_for_cpp(monkeypatch: pytest.MonkeyPatch) -> None:
    platform_executor = _FakePlatformExecutor(
        V2ModelOutput(
            draft_proposal=DraftProposal(torch.tensor([[3, 4]]), torch.ones(1, 2, 1)),
            hidden_states=torch.zeros(1, 4),
        )
    )
    runtime = SimpleNamespace(create_executor=lambda *args, **kwargs: platform_executor)
    monkeypatch.setattr(python_v2_executor, "initialize_runtime", lambda platform: runtime)
    monkeypatch.setattr(python_v2_executor, "_runtime_distributed_groups", lambda config, runtime: {})
    adapter = python_v2_executor.PythonV2Executor(nn.Identity(), {"platform": "npu", "model_type": "qwen3_5_text"}, 4)

    output = adapter.execute(
        torch.tensor([7], dtype=torch.int64),
        torch.tensor([0]),
        _metadata(),
        input_batch_metadata=_input_batch_metadata(),
    )

    assert isinstance(output, ModelOutput)
    assert output.draft_token_ids.tolist() == [[3, 4]]
    torch.testing.assert_close(output.draft_logits, torch.ones(1, 2, 1))


def test_npu_executor_maps_batch_metadata_and_output(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    captured_config: dict[str, object] = {}

    def from_model(model: object, config: dict[str, object], **kwargs: object) -> _FakeModelExecutor:
        del model, kwargs
        captured_config.update(config)
        return fake

    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", from_model)
    executor = npu_executor.NpuExecutor(
        nn.Identity(),
        {"model_type": "qwen3_5_text", "enable_graph": True},
        4,
    )
    assert captured_config["max_seqs_per_batch"] == 4

    key = torch.zeros(1, dtype=torch.float32)
    conv = torch.zeros(1, dtype=torch.float32)
    ssm = torch.zeros(1, dtype=torch.float32)
    executor.bind_kv_caches([(key, key, None, conv, ssm) + (None,) * 7])
    assert fake.caches[0].conv is conv
    assert fake.caches[0].ssm is ssm

    output = executor.execute(_runtime_input())
    assert isinstance(output, V2ModelOutput)
    assert output.draft_proposal is not None
    assert output.draft_proposal.token_ids.tolist() == [[1, 2]]
    torch.testing.assert_close(output.draft_proposal.draft_probs, torch.ones(1, 2, 1))
    assert fake.inputs is not None
    assert fake.inputs.dp_context is not None
    assert fake.inputs.dp_context.token_counts == (1,)
    assert fake.inputs.dp_context.is_decode == (True,)

    warmup_output = executor.execute(
        RuntimeInput(
            input_ids=torch.tensor([7], dtype=torch.int64),
            positions=torch.tensor([0]),
            metadata=_metadata(),
            is_graph_warmup=True,
            input_batch_metadata=_input_batch_metadata(),
        )
    )
    assert isinstance(warmup_output, V2ModelOutput)
    torch.testing.assert_close(warmup_output.hidden_states, torch.ones(1, 4))
    assert fake.warmup_inputs is not None
    assert not fake.graph_capture_validated

    executor.execute(_runtime_input())
    assert fake.graph_capture_validated


def test_npu_executor_rejects_dcp_kv_shard_metadata() -> None:
    metadata = _metadata()
    metadata.has_kv_shard = True
    metadata.kv_split_size = 2
    with pytest.raises(NotImplementedError, match="DCP KV-shard"):
        npu_executor._attention_metadata_view(metadata)


def test_npu_executor_graph_disabled_warmup_executes_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()

    def from_model(model: object, config: dict[str, object], **kwargs: object) -> _FakeModelExecutor:
        del model, config, kwargs
        return fake

    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", from_model)
    executor = npu_executor.NpuExecutor(
        nn.Identity(),
        {"model_type": "qwen3_5_text", "enable_graph": False},
        4,
    )
    output = executor.execute(
        RuntimeInput(
            input_ids=torch.tensor([7], dtype=torch.int64),
            positions=torch.tensor([0]),
            metadata=_metadata(),
            is_graph_warmup=True,
            input_batch_metadata=_input_batch_metadata(),
        )
    )
    assert isinstance(output, V2ModelOutput)
    assert fake.inputs is not None
    assert fake.warmup_inputs is None


def test_npu_executor_resolves_dflash_draft_query_width(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    captured: dict[str, object] = {}

    def from_model(model: object, config: dict[str, object], **kwargs: object) -> _FakeModelExecutor:
        del model, kwargs
        captured.update(config)
        return fake

    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", from_model)
    npu_executor.NpuExecutor(
        nn.Identity(),
        {
            "model_type": "DFlashDraftModel",
            "is_draft_engine": True,
            "num_speculative_tokens": 15,
        },
        4,
    )

    assert captured["query_width"] == 16


def test_npu_executor_accepts_base_only_adapter_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", lambda *args, **kwargs: fake)
    executor = npu_executor.NpuExecutor(nn.Identity(), {"model_type": "qwen3_5_text"}, 4)
    request = RuntimeInput(
        input_ids=torch.tensor([7], dtype=torch.int64),
        positions=torch.tensor([0]),
        metadata=_metadata(),
        input_batch_metadata=_input_batch_metadata(),
        adapter_ids=[0],
        q_seq_lens=[1],
    )
    assert isinstance(executor.execute(request), V2ModelOutput)


def test_npu_executor_rejects_active_adapter_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeModelExecutor()
    monkeypatch.setattr(npu_executor.ModelExecutor, "from_model", lambda *args, **kwargs: fake)
    executor = npu_executor.NpuExecutor(nn.Identity(), {"model_type": "qwen3_5_text"}, 4)
    request = RuntimeInput(
        input_ids=torch.tensor([7], dtype=torch.int64),
        positions=torch.tensor([0]),
        metadata=_metadata(),
        input_batch_metadata=_input_batch_metadata(),
        adapter_ids=[7],
        q_seq_lens=[1],
    )
    with pytest.raises(NotImplementedError, match="LoRA routing"):
        executor.execute(request)


def test_legacy_output_forwards_draft_tree_verify_contract() -> None:
    tokens = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.int64)
    verify_positions = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int64)

    tree_out = python_v2_executor._legacy_output(
        V2ModelOutput(
            draft_proposal=DraftProposal(
                token_ids=tokens,
                verify_positions=verify_positions,
                tree_verify=True,
            )
        )
    )
    assert isinstance(tree_out, ModelOutput)
    assert tree_out.draft_tree_verify is True
    assert tree_out.draft_verify_positions is verify_positions
    assert tree_out.draft_token_ids is tokens

    linear_out = python_v2_executor._legacy_output(
        V2ModelOutput(
            draft_proposal=DraftProposal(
                token_ids=tokens,
                verify_positions=None,
                tree_verify=False,
            )
        )
    )
    assert isinstance(linear_out, ModelOutput)
    assert linear_out.draft_tree_verify is None
    assert linear_out.draft_verify_positions is None

    plain_out = python_v2_executor._legacy_output(V2ModelOutput(hidden_states=torch.zeros((1, 4))))
    assert isinstance(plain_out, ModelOutput)
    assert plain_out.draft_tree_verify is None
    assert plain_out.draft_verify_positions is None


def test_musa_graph_trims_verify_positions_to_verify_width() -> None:
    from xllm.python_v2.platforms.musa.runners.musa_graph import _trim_graph_output

    output = V2ModelOutput(
        draft_proposal=DraftProposal(
            token_ids=torch.arange(20, dtype=torch.int64).view(4, 5),
            verify_positions=torch.arange(24, dtype=torch.int64),
            tree_verify=True,
        )
    )
    inputs = SimpleNamespace(input_batch=SimpleNamespace(num_tokens=10, num_reqs=2, is_dummy=False))
    trimmed = _trim_graph_output(output, inputs, query_width=5)
    assert isinstance(trimmed, V2ModelOutput)
    assert trimmed.draft_proposal is not None
    assert trimmed.draft_proposal.token_ids.shape == (2, 5)
    assert trimmed.draft_proposal.verify_positions is not None
    assert trimmed.draft_proposal.verify_positions.tolist() == list(range(12))


def test_legacy_output_forwards_verified_outputs_and_hidden_layout() -> None:
    next_tokens = torch.tensor([[1, 2, 3, -1, -1, -1]], dtype=torch.int64)
    embeddings = torch.zeros((1, 6, 8), dtype=torch.bfloat16)
    logprobs = torch.zeros((1, 6), dtype=torch.float32)
    top_logprobs = torch.zeros((1, 6, 2), dtype=torch.float32)
    top_tokens = torch.zeros((1, 6, 2), dtype=torch.int64)
    layout = SimpleNamespace(kind="SHARDED", global_rows=6, row_offsets=[0, 6])

    legacy = python_v2_executor._legacy_output(
        V2ModelOutput(
            hidden_states=torch.zeros((6, 8)),
            hidden_layout=layout,
            verified_next_tokens=next_tokens,
            verified_embeddings=embeddings,
            verified_logprobs=logprobs,
            verified_top_logprobs=top_logprobs,
            verified_top_tokens=top_tokens,
        )
    )
    assert isinstance(legacy, ModelOutput)
    assert legacy.hidden_layout is layout
    assert legacy.verified_next_tokens is next_tokens
    assert legacy.verified_embeddings is embeddings
    assert legacy.verified_logprobs is logprobs
    assert legacy.verified_top_logprobs is top_logprobs
    assert legacy.verified_top_tokens is top_tokens
