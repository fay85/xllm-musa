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

"""Execution-contract tests for the official Qwen3.5 model."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest
import torch
import torch.nn as nn

from xllm.python.attention.backend import LayerCache
from xllm.python.layers.cuda.qwen3_5.decoder_layer import CudaQwen3_5DecoderLayer
from xllm.python.layers.npu.qwen3_5 import decoder_layer as npu_decoder_module
from xllm.python.layers.npu.qwen3_5 import gated_delta_net
from xllm.python.layers.npu.qwen3_5.decoder_layer import NpuQwen3_5DecoderLayer
from xllm.python.layers.npu.qwen3_5.gated_delta_net import NpuQwen3_5GatedDeltaNet
from xllm.python.layers.npu.qwen3_5.gdn_metadata import (
    GdnDecodeMetadata,
    GdnMetadata,
    GdnPrefillMetadata,
    GdnSpecVerifyMetadata,
    GdnStateCache,
)
from xllm.python.layers.npu.qwen3_5.gdn_metadata_builder import (
    Qwen3_5GdnMetadataBuilder,
)
from xllm.python.layers.sequence_parallel_metadata import SpMetadata
from xllm.python.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from xllm.python.model_executor.input_batch import InputBatch


def _input_batch(
    token_counts: tuple[int, ...],
    *,
    token_capacity: int | None = None,
) -> InputBatch:
    num_tokens = sum(token_counts)
    query_start_loc = [0]
    for token_count in token_counts:
        query_start_loc.append(query_start_loc[-1] + token_count)
    batch = InputBatch.from_runtime(
        torch.zeros(num_tokens, dtype=torch.int32),
        torch.arange(num_tokens, dtype=torch.int32),
        SimpleNamespace(
            num_reqs=len(token_counts),
            num_tokens=num_tokens,
            num_scheduled_tokens=list(token_counts),
            num_computed_tokens=[0] * len(token_counts),
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=query_start_loc,
            is_prefilling=[True] * len(token_counts),
        ),
        is_dummy=False,
    )
    if token_capacity is None:
        return batch
    return batch.bind_graph_inputs(
        torch.zeros(token_capacity, dtype=torch.int32),
        torch.arange(token_capacity, dtype=torch.int32),
        torch.arange(token_capacity) >= num_tokens,
    )


def _gdn_cache(checkpoint_stride: int = 4) -> LayerCache:
    return LayerCache(
        key=None,
        value=None,
        conv=torch.zeros(
            8,
            checkpoint_stride + 2,
            16,
            dtype=torch.bfloat16,
        ),
        ssm=torch.zeros(
            8 * checkpoint_stride,
            2,
            4,
            4,
            dtype=torch.float32,
        ),
    )


def _builder() -> Qwen3_5GdnMetadataBuilder:
    builder = Qwen3_5GdnMetadataBuilder(
        layer_ids=(0,),
        num_value_heads=2,
        key_head_dim=4,
        value_head_dim=4,
        conv_dim=16,
    )
    builder.bind_layer_caches([_gdn_cache()])
    return builder


def _metadata(
    *,
    read_indices: torch.Tensor | None,
    write_indices: torch.Tensor,
    is_prefill: bool,
    is_chunked_prefill: bool = False,
    is_spec_verify: bool = False,
    has_initial_state: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    q_cu_seq_lens: torch.Tensor | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        linear_state_indices=write_indices,
        linear_state_read_indices=read_indices,
        has_initial_state=has_initial_state,
        q_cu_seq_lens=q_cu_seq_lens,
        is_prefill=is_prefill,
        is_chunked_prefill=is_chunked_prefill,
        is_spec_verify=is_spec_verify,
        num_accepted_tokens=num_accepted_tokens,
    )


def test_gdn_prefill_builder_materializes_operator_ready_metadata() -> None:
    metadata = _metadata(
        read_indices=torch.tensor([5, 7], dtype=torch.int64),
        write_indices=torch.tensor([9, 11], dtype=torch.int64),
        is_prefill=True,
        has_initial_state=torch.tensor([True, False]),
    )

    gdn_metadata = _builder().build(_input_batch((129, 1)), metadata)

    assert isinstance(gdn_metadata, GdnPrefillMetadata)
    torch.testing.assert_close(
        gdn_metadata.conv_read_indices,
        torch.tensor([5, -1], dtype=torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.conv_write_indices,
        torch.tensor([9, 11], dtype=torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.ssm_read_indices,
        torch.tensor([20, -1], dtype=torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.ssm_write_indices,
        torch.tensor([36, 44], dtype=torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.cu_seqlens,
        torch.tensor([0, 129, 130], dtype=torch.int32),
    )
    assert gdn_metadata.num_matrices == 6
    assert gdn_metadata.state_caches[0].conv_state is not None


def test_gdn_prefill_builder_reuses_materialized_cu_seqlens() -> None:
    cu_seqlens = torch.tensor([0, 2, 3], dtype=torch.int32)
    metadata = _metadata(
        read_indices=torch.tensor([1, 2], dtype=torch.int32),
        write_indices=torch.tensor([1, 2], dtype=torch.int32),
        is_prefill=True,
        has_initial_state=torch.tensor([True, True]),
        q_cu_seq_lens=cu_seqlens,
    )

    gdn_metadata = _builder().build(_input_batch((2, 1)), metadata)

    assert isinstance(gdn_metadata, GdnPrefillMetadata)
    assert gdn_metadata.cu_seqlens is cu_seqlens


@pytest.mark.parametrize(
    ("config_override", "dtype", "error"),
    (
        ({"linear_conv_kernel_dim": 3}, torch.bfloat16, "convolution width 4"),
        ({"linear_key_head_dim": 64}, torch.bfloat16, "head dimension 128"),
        ({}, torch.float16, "BF16 model weights"),
    ),
)
def test_gdn_layer_rejects_unsupported_kernel_config_at_construction(
    config_override: dict[str, object],
    dtype: torch.dtype,
    error: str,
) -> None:
    config = SimpleNamespace(
        rms_norm_eps=1e-6,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    for name, value in config_override.items():
        setattr(config, name, value)

    with pytest.raises(NotImplementedError, match=error):
        NpuQwen3_5GatedDeltaNet(config, 0, dtype, torch.device("cpu"))


@pytest.mark.parametrize(
    ("cache_overrides", "error"),
    [
        ({"conv": None}, "state cache is missing"),
        ({"conv": torch.zeros(8, 6, 17, dtype=torch.bfloat16)}, "Conv cache has invalid geometry"),
        ({"ssm": torch.zeros(32, 3, 4, 4)}, "SSM cache has invalid geometry"),
        ({"conv": torch.zeros(8, 6, 16)}, "state cache has invalid dtype"),
        ({"conv": torch.zeros(8, 5, 16, dtype=torch.bfloat16)}, "Conv history has invalid geometry"),
    ],
)
def test_gdn_builder_validates_cache_binding_once(cache_overrides: dict[str, object], error: str) -> None:
    builder = Qwen3_5GdnMetadataBuilder(
        layer_ids=(0,),
        num_value_heads=2,
        key_head_dim=4,
        value_head_dim=4,
        conv_dim=16,
    )
    cache = replace(_gdn_cache(), **cache_overrides)
    with pytest.raises(ValueError, match=error):
        builder.bind_layer_caches([cache])


def test_gdn_builder_is_registered_only_for_npu_linear_attention() -> None:
    base_config: dict[str, object] = {
        "n_layers": 1,
        "layer_types": ["linear_attention"],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 2,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "dtype": "bfloat16",
    }

    assert Qwen3_5GdnMetadataBuilder.from_config({**base_config, "device": "cuda"}) is None
    assert (
        Qwen3_5GdnMetadataBuilder.from_config(
            {
                **base_config,
                "device": "npu",
                "layer_types": ["full_attention"],
                "cp_size": 2,
            }
        )
        is None
    )
    assert isinstance(
        Qwen3_5GdnMetadataBuilder.from_config({**base_config, "device": "npu"}),
        Qwen3_5GdnMetadataBuilder,
    )


def test_gdn_builder_derives_empty_cpp_layer_types_from_interval() -> None:
    builder = Qwen3_5GdnMetadataBuilder.from_config(
        {
            "device": "npu",
            "n_layers": 4,
            "layer_types": [],
            "full_attention_interval": 4,
            "dtype": "bfloat16",
        }
    )

    assert isinstance(builder, Qwen3_5GdnMetadataBuilder)
    assert builder._layer_ids == (0, 1, 2)


def test_gdn_prefill_builder_materializes_empty_dp_execution_row() -> None:
    input_batch = InputBatch.from_runtime(
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        SimpleNamespace(
            num_reqs=0,
            num_tokens=1,
            num_scheduled_tokens=[],
            num_computed_tokens=[],
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=[0],
            is_prefilling=[],
        ),
        is_dummy=True,
    )
    metadata = _metadata(
        read_indices=torch.tensor([0], dtype=torch.int32),
        write_indices=torch.tensor([0], dtype=torch.int32),
        is_prefill=True,
        has_initial_state=torch.tensor([False]),
    )

    gdn_metadata = _builder().build(input_batch, metadata)

    assert isinstance(gdn_metadata, GdnPrefillMetadata)
    torch.testing.assert_close(
        gdn_metadata.conv_read_indices,
        torch.tensor([-1], dtype=torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.conv_write_indices,
        torch.tensor([0], dtype=torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.cu_seqlens,
        torch.tensor([0, 1], dtype=torch.int32),
    )


def test_gdn_graph_builder_updates_stable_decode_buffers() -> None:
    builder = _builder()
    input_batch = _input_batch((1, 1), token_capacity=4)
    initial_metadata = _metadata(
        read_indices=None,
        write_indices=torch.tensor([1, 2], dtype=torch.int32),
        is_prefill=False,
    )
    gdn_metadata = builder.allocate_persistent(input_batch, initial_metadata)
    assert isinstance(gdn_metadata, GdnDecodeMetadata)
    read_pointer = gdn_metadata.read_state_indices.data_ptr()
    write_pointer = gdn_metadata.write_state_indices.data_ptr()

    builder.update_persistent(
        gdn_metadata,
        input_batch,
        _metadata(
            read_indices=None,
            write_indices=torch.tensor([4, 6], dtype=torch.int64),
            is_prefill=False,
        ),
    )

    assert gdn_metadata.read_state_indices.data_ptr() == read_pointer
    assert gdn_metadata.write_state_indices.data_ptr() == write_pointer
    assert gdn_metadata.read_state_indices.tolist() == [4, 6, 0, 0]
    assert gdn_metadata.write_state_indices.tolist() == [4, 6, 0, 0]


def test_gdn_eager_decode_preserves_scheduler_slots() -> None:
    indices = torch.tensor([3, 7], dtype=torch.int64)

    gdn_metadata = _builder().build(
        _input_batch((1, 1)),
        _metadata(
            read_indices=None,
            write_indices=indices,
            is_prefill=False,
        ),
    )

    assert isinstance(gdn_metadata, GdnDecodeMetadata)
    torch.testing.assert_close(
        gdn_metadata.read_state_indices,
        indices.to(torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.write_state_indices,
        indices.to(torch.int32),
    )


def test_gdn_spec_verify_takes_precedence_over_chunked_prefill() -> None:
    write_indices = torch.tensor([5, 9], dtype=torch.int64)
    num_accepted_tokens = torch.tensor([4, 2], dtype=torch.int64)

    gdn_metadata = _builder().build(
        _input_batch((4, 4)),
        _metadata(
            read_indices=None,
            write_indices=write_indices,
            is_prefill=False,
            is_chunked_prefill=True,
            is_spec_verify=True,
            num_accepted_tokens=num_accepted_tokens,
        ),
    )

    assert isinstance(gdn_metadata, GdnSpecVerifyMetadata)
    torch.testing.assert_close(
        gdn_metadata.read_state_indices,
        write_indices.to(torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.write_state_indices,
        write_indices.to(torch.int32),
    )
    torch.testing.assert_close(
        gdn_metadata.num_accepted_tokens,
        num_accepted_tokens.to(torch.int32),
    )


def test_gdn_prefill_layer_consumes_builder_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = NpuQwen3_5GatedDeltaNet.__new__(NpuQwen3_5GatedDeltaNet)
    nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.cfg = SimpleNamespace(sequence_parallel_enabled=False)
    layer.value_dim = 4
    layer.out_proj = nn.Identity()
    layer.conv1d_weight = nn.Parameter(torch.zeros(4, 16, dtype=torch.bfloat16))
    layer.A_log = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    layer.dt_bias = nn.Parameter(torch.zeros(2, dtype=torch.float32))
    layer.norm_weight = nn.Parameter(torch.zeros(2, 4, dtype=torch.bfloat16))

    hidden = torch.zeros(3, 4, dtype=torch.bfloat16)
    mixed_qkv = torch.zeros(3, 16, dtype=torch.bfloat16)
    a = torch.zeros(3, 2, dtype=torch.bfloat16)
    b = torch.zeros(3, 2, dtype=torch.bfloat16)
    z = torch.zeros(3, 2, 4, dtype=torch.bfloat16)
    kernel_output = torch.zeros(3, 4, dtype=torch.bfloat16)
    kernel = MagicMock(return_value=kernel_output)

    monkeypatch.setattr(
        layer,
        "_project_prefill_inputs",
        MagicMock(return_value=(mixed_qkv, a, b, z)),
    )
    monkeypatch.setattr(
        gated_delta_net.kernels,
        "mega_gdn_prefill",
        kernel,
        raising=False,
    )

    conv_state = torch.zeros(4, 3, 16, dtype=torch.bfloat16)
    ssm_state = torch.zeros(4, 2, 4, 4, dtype=torch.float32)
    conv_read = torch.tensor([1], dtype=torch.int32)
    conv_write = torch.tensor([2], dtype=torch.int32)
    ssm_read = torch.tensor([4], dtype=torch.int32)
    ssm_write = torch.tensor([8], dtype=torch.int32)
    cu_seqlens = torch.tensor([0, 3], dtype=torch.int32)
    context = ForwardContext(
        attention_backend=MagicMock(),
        device=torch.device("cpu"),
        metadata=None,
        layer_caches=[],
        execution_contexts={
            GdnMetadata: GdnPrefillMetadata(
                state_caches={0: GdnStateCache(conv_state, ssm_state)},
                conv_read_indices=conv_read,
                conv_write_indices=conv_write,
                ssm_read_indices=ssm_read,
                ssm_write_indices=ssm_write,
                cu_seqlens=cu_seqlens,
                num_matrices=6,
            )
        },
    )

    with forward_context(context):
        output = layer(hidden)

    args = kernel.call_args.args
    assert args[5] is conv_state
    assert args[8] is conv_read
    assert args[9] is conv_write
    assert args[10] is ssm_read
    assert args[11] is ssm_write
    assert args[12] is ssm_state
    assert args[13] is cu_seqlens
    assert args[15] == 6
    torch.testing.assert_close(output, kernel_output)


@pytest.mark.parametrize("sequence_parallel", [False, None])
def test_gdn_decode_layer_consumes_only_typed_metadata(
    monkeypatch: pytest.MonkeyPatch,
    sequence_parallel: bool | None,
) -> None:
    layer = NpuQwen3_5GatedDeltaNet.__new__(NpuQwen3_5GatedDeltaNet)
    nn.Module.__init__(layer)
    layer.layer_id = 0
    layer.cfg = SimpleNamespace()
    if sequence_parallel is not None:
        layer.cfg.sequence_parallel_enabled = sequence_parallel
    layer.value_dim = 4
    layer.out_proj = nn.Identity()
    read_indices = torch.tensor([2, 3], dtype=torch.int32)
    write_indices = torch.tensor([5, 7], dtype=torch.int32)
    conv_state = torch.zeros(4, 3, 16, dtype=torch.bfloat16)
    ssm_state = torch.zeros(4, 1, 4, 4, dtype=torch.float32)
    decode_call: dict[str, torch.Tensor] = {}

    def _decode(
        _self: NpuQwen3_5GatedDeltaNet,
        hidden: torch.Tensor,
        actual_conv_state: torch.Tensor,
        actual_ssm_state: torch.Tensor,
        actual_read_indices: torch.Tensor,
        actual_write_indices: torch.Tensor,
    ) -> torch.Tensor:
        decode_call["conv_state"] = actual_conv_state
        decode_call["ssm_state"] = actual_ssm_state
        decode_call["read"] = actual_read_indices
        decode_call["write"] = actual_write_indices
        return hidden

    monkeypatch.setattr(
        NpuQwen3_5GatedDeltaNet,
        "_decode",
        _decode,
    )
    context = ForwardContext(
        attention_backend=MagicMock(),
        device=torch.device("cpu"),
        metadata=None,
        layer_caches=[],
        execution_contexts={
            GdnMetadata: GdnDecodeMetadata(
                state_caches={0: GdnStateCache(conv_state, ssm_state)},
                read_state_indices=read_indices,
                write_state_indices=write_indices,
            )
        },
    )
    hidden = torch.randn(2, 4)

    with forward_context(context):
        if sequence_parallel is None:
            with pytest.raises(AttributeError, match="sequence_parallel_enabled"):
                layer(hidden)
            return
        output = layer(hidden)

    assert decode_call["conv_state"] is conv_state
    assert decode_call["ssm_state"] is ssm_state
    assert decode_call["read"] is read_indices
    assert decode_call["write"] is write_indices
    torch.testing.assert_close(output, hidden)


@pytest.mark.parametrize(
    ("decoder_cls", "sequence_parallel"),
    [(CudaQwen3_5DecoderLayer, False), (NpuQwen3_5DecoderLayer, False), (NpuQwen3_5DecoderLayer, True)],
)
@pytest.mark.parametrize("layer_type", ["linear_attention", "full_attention"])
def test_qwen_decoder_waits_for_layer_load_before_compute(
    decoder_cls: type[nn.Module],
    sequence_parallel: bool,
    layer_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    layer = decoder_cls.__new__(decoder_cls)
    nn.Module.__init__(layer)
    layer.layer_id = 3
    layer.layer_type = layer_type
    layer.cfg = SimpleNamespace(
        hidden_size=4,
        is_moe_layer=lambda layer_id: True,
        sequence_parallel_enabled=sequence_parallel,
    )
    synchronize = MagicMock()

    def normalize(hidden: torch.Tensor) -> torch.Tensor:
        synchronize.assert_called_once_with(layer.layer_id)
        return hidden

    layer.input_layernorm = MagicMock(side_effect=normalize)
    layer.post_attention_layernorm = MagicMock(side_effect=lambda hidden, residual: (hidden, residual))
    layer.linear_attn = nn.Identity()
    layer.self_attn = MagicMock(side_effect=lambda positions, hidden: hidden)
    layer.mlp = nn.Identity()
    if sequence_parallel:
        monkeypatch.setattr(npu_decoder_module, "sp_all_gather", lambda hidden, layout: hidden)
    context = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=None,
        layer_caches=[],
        execution_contexts={SpMetadata: SpMetadata.from_execution_rows(4, 2, 0)},
        layer_load_context=SimpleNamespace(synchronize_layer=synchronize),
    )
    hidden = torch.ones(2, 4)
    with forward_context(context):
        output, residual = layer(hidden, None, torch.arange(4))
    synchronize.assert_called_once_with(3)
    torch.testing.assert_close(output, hidden)
    torch.testing.assert_close(residual, hidden)


def test_streaming_parameter_bindings_preserve_shape_and_storage_aliases() -> None:
    from xllm.python.model_loader.weight_streaming import (
        LayerWeightBinding,
        apply_weight_references,
    )

    layer = nn.Module()
    layer.first = nn.Linear(4, 4, bias=False)
    layer.second = nn.Linear(4, 4, bias=False)
    layer.second.weight = layer.first.weight
    layer.register_parameter("unused_weight", nn.Parameter(torch.empty(0), requires_grad=False))
    layer.register_buffer("weight_scale", torch.ones(4))
    layer.register_buffer("unused_scale", torch.empty(0))
    layer.register_buffer("scratch", torch.zeros(4))
    binding = LayerWeightBinding(layer, ("weight_scale", "unused_scale"))
    binding.release_to_placeholders()
    assert layer.first.weight.is_meta
    assert layer.second.weight is layer.first.weight
    assert layer.first.weight.shape == (4, 4)
    assert layer.weight_scale.is_meta
    assert not layer.scratch.is_meta
    binding.allocate_for_loading(torch.device("cpu"))
    assert not layer.first.weight.is_meta
    assert layer.second.weight is layer.first.weight
    assert not layer.weight_scale.is_meta
    assert torch.count_nonzero(layer.weight_scale) == 0
    original = binding.tensors()
    assert len(original) == 3
    assert original[0].data_ptr() == original[1].data_ptr()
    binding.release_to_placeholders()
    assert layer.first.weight.is_meta
    assert layer.first.weight.shape == (4, 4)
    assert layer.weight_scale.is_meta
    assert not layer.scratch.is_meta
    apply_weight_references(binding.prepare(original))
    assert layer.first.weight.data_ptr() == layer.second.weight.data_ptr()
    torch.testing.assert_close(layer.first.weight, original[0])
    assert layer.weight_scale is original[2]


def test_model_uses_generic_layer_progress_without_rolling_control(monkeypatch) -> None:
    from xllm.python.model_executor.forward_context import (
        ForwardContext,
        forward_context,
        record_layer_event,
        wait_for_layer_load,
    )
    from xllm.python.models import qwen3_5

    class Layer(nn.Module):
        def __init__(self, layer_id: int) -> None:
            super().__init__()
            self.layer_id = layer_id
            self.weight = nn.Parameter(torch.ones(4))
            self.fail = False

        def forward(
            self, hidden: torch.Tensor, residual: torch.Tensor | None, positions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            wait_for_layer_load(self.layer_id)
            if self.fail:
                raise RuntimeError("layer failed")
            return hidden + self.weight, residual

    class Progress:
        def __init__(self) -> None:
            self.calls: list[tuple[str, int]] = []

        def wait_layer(self, layer_id: int) -> None:
            self.calls.append(("wait", layer_id))

        def record_layer(self, layer_id: int) -> None:
            self.calls.append(("record", layer_id))

    model = qwen3_5.Qwen3_5Model.__new__(qwen3_5.Qwen3_5Model)
    nn.Module.__init__(model)
    model.cfg = SimpleNamespace(sequence_parallel_enabled=False)
    model._comm_policy = None
    model.embed_tokens = nn.Embedding(8, 4)
    model.layers = nn.ModuleList([Layer(i) for i in range(4)])
    model.norm = lambda hidden, residual: (hidden, residual)
    model.aux_hidden_capture = SimpleNamespace(
        create_buffer=lambda hidden: None,
        capture_layer=lambda *args: None,
        finalize=lambda hidden, buffer: hidden,
    )
    monkeypatch.setattr(qwen3_5, "record_layer_event", record_layer_event)
    progress = Progress()
    pd = SimpleNamespace(record_event=MagicMock(return_value=True))
    context = ForwardContext(
        attention_backend=None,
        device=torch.device("cpu"),
        metadata=SimpleNamespace(),
        layer_caches=[],
        layer_synchronizer=pd,
        weight_stream_synchronizer=progress,
    )
    hidden = torch.zeros(2, 4)
    with forward_context(context):
        output = model(None, torch.arange(2), inputs_embeds=hidden)
    torch.testing.assert_close(output, torch.full((2, 4), 4.0))
    assert progress.calls == [item for i in range(4) for item in (("wait", i), ("record", i))]
    assert pd.record_event.call_args_list == [call(i) for i in range(4)]
    progress.calls.clear()
    model.layers[2].fail = True
    with forward_context(context), pytest.raises(RuntimeError, match="layer failed"):
        model(None, torch.arange(2), inputs_embeds=hidden)
    assert progress.calls == [("wait", 0), ("record", 0), ("wait", 1), ("record", 1), ("wait", 2)]


def test_streaming_model_reuses_prepared_weight_bindings() -> None:
    from xllm.python.model_loader.weight_streaming import LayerWeightBinding
    from xllm.python.models import qwen3_5

    layer1 = nn.Linear(4, 4, bias=False)
    layer1.register_buffer("weight_scale", torch.ones(4))
    layer2 = nn.Linear(4, 4, bias=False)
    layer2.register_buffer("weight_scale", torch.ones(4))
    resident = nn.Linear(4, 4, bias=False)
    resident_weight = resident.weight
    binding1 = LayerWeightBinding(layer1, ("weight_scale",))
    binding2 = LayerWeightBinding(layer2, ("weight_scale",))
    slot_views1 = [
        binding1.tensors(),
        [torch.full_like(tensor, 2) for tensor in binding1.tensors()],
        [torch.full_like(tensor, 3) for tensor in binding1.tensors()],
    ]
    slot_views2 = [
        binding2.tensors(),
        [torch.full_like(tensor, 4) for tensor in binding2.tensors()],
        [torch.full_like(tensor, 5) for tensor in binding2.tensors()],
    ]
    binding1.release_to_placeholders()
    binding2.release_to_placeholders()
    storage = MagicMock()
    model = qwen3_5.Qwen3_5ForCausalLM.__new__(qwen3_5.Qwen3_5ForCausalLM)
    nn.Module.__init__(model)
    model.model = nn.Module()
    model.model.layers = nn.ModuleList([resident, layer1, layer2])
    model.model._weight_storage = storage
    model.model._weight_bindings = {1: binding1, 2: binding2}
    binder = model.prepare_streamed_weight_bindings({1: slot_views1, 2: slot_views2})
    assert model.model._weight_storage is None
    assert not model.model._weight_bindings

    binder([0, 1])
    l1_slot0_param = layer1.weight
    l2_slot1_param = layer2.weight
    assert layer1.weight.data_ptr() == slot_views1[0][0].data_ptr()
    assert layer1.weight_scale is slot_views1[0][1]
    assert layer2.weight.data_ptr() == slot_views2[1][0].data_ptr()
    assert layer2.weight_scale is slot_views2[1][1]

    # Arbitrary per-layer slots across 3 slots; unchanged layer keeps its exact Parameter.
    binder([2, 1])
    l1_slot2_param = layer1.weight
    assert not storage.mock_calls
    assert resident.weight is resident_weight
    assert layer1.weight.data_ptr() == slot_views1[2][0].data_ptr()
    assert layer1.weight_scale is slot_views1[2][1]
    assert layer2.weight is l2_slot1_param
    inputs = torch.ones(1, 4)
    torch.testing.assert_close(layer1(inputs), torch.nn.functional.linear(inputs, slot_views1[2][0]))

    binder([0, 2])
    assert layer1.weight is l1_slot0_param
    assert layer1.weight_scale is slot_views1[0][1]
    assert layer2.weight.data_ptr() == slot_views2[2][0].data_ptr()
    binder([2, 1])
    assert layer1.weight is l1_slot2_param
    assert layer2.weight is l2_slot1_param


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, True),
        ({"dtype": "float32"}, True),
        ({"weight_quant_method": "w8a8_dynamic"}, True),
        ({"quantize_type": "w8a8_dynamic"}, True),
        ({"num_experts": 8}, True),
        ({"ep_size": 2}, True),
        ({"sequence_parallel_enabled": True}, True),
    ],
)
def test_qwen_rolling_weight_capability(overrides: dict, expected: bool) -> None:
    import xllm.python.models.qwen3_5 as qwen3_5

    config = {"sequence_parallel_enabled": False, **overrides}
    assert qwen3_5.Qwen3_5ForCausalLM.supports_rolling_weight(config) is expected


def test_qwen_streaming_loads_layers_from_meta_placeholders() -> None:
    from xllm.python.model_loader.weight_streaming import LayerWeightBinding
    from xllm.python.models import qwen3_5

    class ToyLayer(nn.Module):
        def __init__(self, layer_id: int) -> None:
            super().__init__()
            self.layer_id = layer_id
            self.weight = nn.Parameter(torch.ones(4, 4))
            self.nz_calls = 0

        def load_weights(self, weights, context) -> None:
            del context
            weights.load_tensor(self.weight, "weight")

        def prepare_weights_nz(self) -> None:
            self.nz_calls += 1

    class FakeStateDict:
        def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
            self._tensors = tensors

        def has(self, name: str) -> bool:
            return name in self._tensors

        def get_tensor(self, name: str) -> torch.Tensor:
            return self._tensors[name]

    model = qwen3_5.Qwen3_5ForCausalLM.__new__(qwen3_5.Qwen3_5ForCausalLM)
    nn.Module.__init__(model)
    model.cfg = SimpleNamespace(
        tp_size=1,
        tp_rank=0,
        dp_size=1,
        dp_rank=0,
        world_size=1,
        moe_tp_size=1,
        moe_tp_rank=0,
        ep_size=1,
        ep_rank=0,
        tie_word_embeddings=False,
    )
    model.dtype = torch.float32
    model.device = torch.device("cpu")
    model.model = nn.Module()
    model.model.embed_tokens = SimpleNamespace(weight=nn.Parameter(torch.zeros(8, 4)))
    model.model.norm = SimpleNamespace(weight=nn.Parameter(torch.zeros(4)))
    model.lm_head = SimpleNamespace(weight=nn.Parameter(torch.zeros(8, 4)))
    model.model.layers = nn.ModuleList([ToyLayer(i) for i in range(3)])
    model.model._weight_bindings = {}
    for layer_id in (1, 2):
        binding = LayerWeightBinding(model.model.layers[layer_id])
        binding.release_to_placeholders()
        model.model._weight_bindings[layer_id] = binding

    assert not model.model.layers[0].weight.is_meta
    assert model.model.layers[1].weight.is_meta
    assert model.model.layers[2].weight.is_meta

    staged: dict[int, list[torch.Tensor]] = {}
    order: list[int] = []

    def append_layer(layer_id: int, weights: list[torch.Tensor]) -> None:
        assert all(not w.is_meta for w in weights)
        # Future streamed layers must still be meta placeholders when layer_id stages.
        for later_id in range(layer_id + 1, 3):
            assert model.model.layers[later_id].weight.is_meta
        # Earlier streamed layers must already have been released back to meta.
        for earlier_id in range(1, layer_id):
            assert model.model.layers[earlier_id].weight.is_meta
        order.append(layer_id)
        staged[layer_id] = [w.clone() for w in weights]

    model.model._weight_storage = SimpleNamespace(append_layer=append_layer)
    tensors = {
        "model.embed_tokens.weight": torch.full((8, 4), 1.0),
        "model.norm.weight": torch.full((4,), 2.0),
        "lm_head.weight": torch.full((8, 4), 3.0),
        "model.layers.0.weight": torch.full((4, 4), 10.0),
        "model.layers.1.weight": torch.full((4, 4), 11.0),
        "model.layers.2.weight": torch.full((4, 4), 12.0),
    }
    model.load_weights([FakeStateDict(tensors)])

    assert order == [0, 1, 2]
    assert not model.model.layers[0].weight.is_meta
    assert model.model.layers[1].weight.is_meta
    assert model.model.layers[2].weight.is_meta
    torch.testing.assert_close(model.model.layers[0].weight, tensors["model.layers.0.weight"])
    torch.testing.assert_close(staged[1][0], tensors["model.layers.1.weight"])
    torch.testing.assert_close(staged[2][0], tensors["model.layers.2.weight"])
