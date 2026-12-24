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

"""Platform-neutral C++ entry for python_v2 executors."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn

from xllm.python.model_executor.model_output import ModelOutput
from xllm.python_v2.model_executor.dit.exceptions import (
    InvalidRequestError,
    NumericalOverflowError,
    ResourceExhaustedError,
)
from xllm.python_v2.model_executor.dit.types import DiTPipelineOutput
from xllm.python_v2.model_executor.model_input import ModelInput
from xllm.python_v2.model_executor.model_output import DraftProposal as V2DraftProposal
from xllm.python_v2.model_executor.model_output import ModelOutput as V2ModelOutput
from xllm.python_v2.model_executor.runtime_input import (
    PlatformExecutor,
    RequestStateBindable,
    RequestStates,
    RuntimeInput,
)
from xllm.python_v2.runtime import initialize_runtime

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def _legacy_output(output: object) -> object:
    if isinstance(output, V2ModelOutput):
        proposal = output.draft_proposal
        draft_token_ids = output.draft_token_ids if hasattr(output, "draft_token_ids") else None
        draft_logits = output.draft_logits if hasattr(output, "draft_logits") else None
        draft_verify_positions: torch.Tensor | None = None
        draft_tree_verify: bool | None = None
        if isinstance(proposal, V2DraftProposal):
            draft_token_ids = proposal.token_ids
            draft_logits = proposal.draft_probs
            draft_verify_positions = proposal.verify_positions
            draft_tree_verify = True if proposal.tree_verify else None
        return ModelOutput(
            draft_token_ids=draft_token_ids,
            draft_logits=draft_logits,
            draft_verify_positions=draft_verify_positions,
            draft_tree_verify=draft_tree_verify,
            draft_confidence_probs=output.draft_confidence_probs,
            hidden_states=output.hidden_states,
            residual=getattr(output, "residual", None),
            aux_hidden_states=getattr(output, "aux_hidden_states", None),
            mtp_topk_indices=getattr(output, "mtp_topk_indices", None),
            aux_hidden_restore_index=getattr(output, "aux_hidden_restore_index", None),
            precomputed_greedy_tokens=getattr(output, "precomputed_greedy_tokens", None),
            hidden_layout=getattr(output, "hidden_layout", None),
            verified_next_tokens=getattr(output, "verified_next_tokens", None),
            verified_embeddings=getattr(output, "verified_embeddings", None),
            verified_logprobs=getattr(output, "verified_logprobs", None),
            verified_top_logprobs=getattr(output, "verified_top_logprobs", None),
            verified_top_tokens=getattr(output, "verified_top_tokens", None),
        )
    if isinstance(output, tuple):
        return tuple(_legacy_output(value) for value in output)
    return output


def _runtime_distributed_groups(config: dict[str, object]) -> dict[str, object]:
    """Resolve C++-initialized legacy process groups for the platform adapter."""
    from xllm.python import distributed as legacy_distributed
    from xllm.python.distributed.collectives import named_group

    device = str(config.get("device", "npu"))
    accessors = (
        ("tp", lambda: legacy_distributed.tp_group(device)),
        ("dp", lambda: named_group("dp", device)),
        ("cp", lambda: named_group("cp", device)),
    )
    if device.split(":")[0] in ("npu", "privateuseone") and int(config.get("num_experts") or 0) > 0:
        accessors += (
            ("moe_ep", lambda: named_group("moe_ep", device)),
            ("moe_tp", lambda: named_group("moe_tp", device)),
        )
    if config.get("platform") == "musa":
        accessors += (("moe_ep", lambda: named_group("moe_ep", device)),)
    groups: dict[str, object] = {}
    for name, accessor in accessors:
        try:
            group = accessor()
        except RuntimeError:
            continue
        if group is not None:
            groups[name] = group
    return groups


class PythonV2Executor:
    """Package opaque C++ arguments and dispatch to the selected platform."""

    def __init__(
        self,
        model: nn.Module,
        config: dict[str, object],
        max_seqs_per_batch: int,
        acl_graph_decode_batch_size_limit: int | None = None,
    ) -> None:
        config = dict(config)
        platform = _resolve_platform(config)
        config["platform"] = platform
        config.setdefault("device", platform)
        runtime = initialize_runtime(platform)
        distributed_groups = _runtime_distributed_groups(config)
        create_executor = getattr(runtime, "create_executor", None)
        if not callable(create_executor):
            raise RuntimeError(f"python_v2 platform runtime {platform!r} does not create executors")
        self.platform = platform
        self.model = model
        self._layer_caches: Sequence[object] | None = None
        self.executor: PlatformExecutor = create_executor(
            model,
            config,
            max_seqs_per_batch,
            acl_graph_decode_batch_size_limit,
            distributed_groups=distributed_groups,
        )

    def supports_request_state_binding(self) -> bool:
        return isinstance(self.executor, RequestStateBindable) and self.executor.supports_request_state_binding()

    def bind_kv_caches(self, kv_caches: Sequence[object], *, request_states: RequestStates | None = None) -> None:
        if request_states:
            if not isinstance(self.executor, RequestStateBindable):
                raise ValueError("Executor does not accept additional request state")
            self.executor.bind_kv_caches(kv_caches, request_states=request_states)
        else:
            self.executor.bind_kv_caches(kv_caches)
        self._layer_caches = kv_caches

    @torch.inference_mode()
    def write_context_kv(
        self,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
        layer_synchronizer: object | None,
    ) -> bool:
        """Use the C++ cache tuples expected by the draft model."""
        if self._layer_caches is None:
            message = "KV caches must be bound before writing draft context"
            raise RuntimeError(message)
        write_context = cast("Callable[..., torch.Tensor | None]", self.model.write_context_kv)
        return write_context(target_hidden, positions, slots, self._layer_caches, layer_synchronizer) is not None

    def supports_device_only_decode_inputs(self, kv_page_size: int) -> bool:
        return self.executor.supports_device_only_decode_inputs(kv_page_size)

    def supports_unscaled_fp8_kv_cache(self) -> bool:
        supports = getattr(self.executor, "supports_unscaled_fp8_kv_cache", None)
        return bool(supports()) if callable(supports) else False

    def set_device_only_decode_inputs(self, enabled: bool) -> None:
        self.executor.set_device_only_decode_inputs(enabled)

    def reset_graphs(self) -> None:
        self.executor.reset_graphs()

    @torch.inference_mode()
    def warmup(self, inputs: ModelInput) -> None:
        self.executor.warmup(inputs)

    @torch.inference_mode()
    def execute(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        metadata: object,
        input_embedding: torch.Tensor | None = None,
        layer_synchronizer: object | None = None,
        expert_load_data: torch.Tensor | None = None,
        eplb_decode_token_mask: torch.Tensor | None = None,
        is_graph_warmup: bool = False,
        input_batch_metadata: object | None = None,
        layer_load_synchronizer: object | None = None,
        layers_per_event: int = 1,
        draft_load_event_index: int | None = None,
        multimodal_inputs: object | None = None,
        sampling_input: object | None = None,
        mtp_draft_step: int = 0,
        adapter_ids: object | None = None,
        q_seq_lens: object | None = None,
        pcp_step_info: object | None = None,
    ) -> object:
        request = RuntimeInput(
            input_ids=input_ids,
            positions=positions,
            metadata=metadata,
            input_embedding=input_embedding,
            layer_synchronizer=layer_synchronizer,
            expert_load_data=expert_load_data,
            eplb_decode_token_mask=eplb_decode_token_mask,
            is_graph_warmup=is_graph_warmup,
            input_batch_metadata=input_batch_metadata,
            layer_load_synchronizer=layer_load_synchronizer,
            layers_per_event=layers_per_event,
            draft_load_event_index=draft_load_event_index,
            multimodal_inputs=multimodal_inputs,
            sampling_input=sampling_input,
            mtp_draft_step=mtp_draft_step,
            adapter_ids=adapter_ids,
            q_seq_lens=q_seq_lens,
            pcp_step_info=pcp_step_info,
        )
        return _legacy_output(self.executor.execute(request))


_DIT_GROUP_NAMES: tuple[str, ...] = (
    "dit_tp",
    "dit_sp",
    "dit_cfg",
    "dit_vae",
    "dit_text_encoder_tp",
    "dit_ep",
    "dit_moe_tp",
)


def _runtime_dit_distributed_groups(device: str) -> dict[str, object]:
    """Resolve C++-initialized DiT process groups for the platform adapter."""
    from xllm.python.distributed.collectives import named_group

    groups: dict[str, object] = {}
    for name in _DIT_GROUP_NAMES:
        group = named_group(name, device)
        if group is not None:
            groups[name] = group
    return groups


def _resolve_platform(config: dict[str, object]) -> str:
    native_platform = getattr(sys.modules.get("xllm_runtime"), "platform", None)
    platform = str(config.get("platform", native_platform) or "").strip()
    if not platform:
        raise ValueError("python_v2 platform must be provided by config or native runtime")
    if native_platform is not None and platform != native_platform:
        raise ValueError(f"python_v2 platform {platform!r} does not match native runtime platform {native_platform!r}")
    return platform


_DIT_RUNTIME_EXCEPTION_MAP: tuple[tuple[type[Exception], str], ...] = (
    (ResourceExhaustedError, "ResourceExhaustedError"),
    (InvalidRequestError, "InvalidRequestError"),
    (NumericalOverflowError, "NumericalOverflowError"),
)


def _dit_runtime_output(output: object) -> object:
    """Convert DiTPipelineOutput into xllm_dit_runtime.DiTForwardOutput at the C++ ABI boundary."""
    if not isinstance(output, DiTPipelineOutput):
        return output
    runtime_module = sys.modules.get("xllm_dit_runtime")
    forward_output_cls = getattr(runtime_module, "DiTForwardOutput", None)
    if forward_output_cls is None:
        return output
    result = forward_output_cls()
    result.tensors = list(output.tensors)
    result.audio_tensors = list(output.audio_tensors)
    result.encoded_video = bool(output.encoded_video)
    return result


def _translate_dit_runtime_exception(error: Exception) -> Exception | None:
    """Map only explicit recoverable DiT domain exceptions to xllm_dit_runtime types at call time."""
    runtime_module = sys.modules.get("xllm_dit_runtime")
    if runtime_module is None:
        return None
    for domain_type, runtime_attr in _DIT_RUNTIME_EXCEPTION_MAP:
        if isinstance(error, domain_type):
            runtime_exc_type = getattr(runtime_module, runtime_attr, None)
            if isinstance(runtime_exc_type, type) and issubclass(runtime_exc_type, Exception):
                return runtime_exc_type(str(error))
            return None
    return None


class PythonV2DiTExecutor:
    """Package C++ PyDiTExecutor config and dispatch to the selected platform."""

    def __init__(self, config: dict[str, object]) -> None:
        config = dict(config)
        platform = _resolve_platform(config)
        config["platform"] = platform
        config.setdefault("device", platform)
        runtime = initialize_runtime(platform)
        distributed_groups = _runtime_dit_distributed_groups(str(config["device"]))
        create_dit_executor = getattr(runtime, "create_dit_executor", None)
        if not callable(create_dit_executor):
            raise RuntimeError(f"python_v2 platform runtime {platform!r} does not create DiT executors")
        self.platform = platform
        self.executor = create_dit_executor(config, distributed_groups=distributed_groups)

    @classmethod
    def create(cls, config: dict[str, object]) -> PythonV2DiTExecutor:
        return cls(config)

    @torch.inference_mode()
    def execute(self, request: object) -> object:
        try:
            output = self.executor.execute(request)
        except (ResourceExhaustedError, InvalidRequestError, NumericalOverflowError) as err:
            translated = _translate_dit_runtime_exception(err)
            if translated is not None:
                raise translated from err
            raise
        return _dit_runtime_output(output)


__all__ = ["PythonV2DiTExecutor", "PythonV2Executor"]
