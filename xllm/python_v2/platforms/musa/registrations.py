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

from xllm.python_v2.model_executor.dit.registry import DiTPipelineRegistration, register_dit_pipeline
from xllm.python_v2.model_executor.execution_pipeline import create_single_model_pipeline
from xllm.python_v2.platforms.musa.execution_metadatas.deepseek_v41_attention_metadata import (
    DeepseekV41AttentionMetadataBuilder,
)
from xllm.python_v2.platforms.musa.execution_metadatas.dflash2_candidate_metadata import DFlash2CandidateMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.dspark_swa_metadata import DsparkSwaMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.gdn_metadata import (
    InplaceVerifyGdnMetadataBuilder,
    Qwen4GdnMetadataBuilder,
)
from xllm.python_v2.platforms.musa.execution_metadatas.mtp_draft_metadata import MtpDraftMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.paged_attention_metadata import PagedAttentionMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.planned_paged_attention_metadata import (
    PlannedPagedAttentionMetadataBuilder,
)
from xllm.python_v2.platforms.musa.execution_metadatas.ple_metadata import PleMetadataBuilder
from xllm.python_v2.platforms.musa.execution_metadatas.qsa_metadata import QsaMetadataBuilder
from xllm.python_v2.platforms.musa.models.deepseek_v41 import DeepseekV41ForCausalLM
from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5ForCausalLM
from xllm.python_v2.platforms.musa.models.qwen3_5_vl import Qwen3_5ForConditionalGeneration
from xllm.python_v2.platforms.musa.models.qwen4 import Qwen4ForCausalLM, Qwen4ForConditionalGeneration
from xllm.python_v2.platforms.musa.models.speculative.deepseek_v41_dspark import (
    DeepseekV41DsparkForCausalLM,
)
from xllm.python_v2.platforms.musa.models.speculative.qwen3_5_mtp import Qwen3_5MtpForCausalLM
from xllm.python_v2.platforms.musa.models.speculative.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from xllm.python_v2.platforms.musa.models.speculative.qwen4_mtp import Qwen4MtpForCausalLM
from xllm.python_v2.platforms.musa.pipelines.dflash2_pipeline import create_dflash2_pipeline
from xllm.python_v2.platforms.musa.pipelines.dit.qwen_image_21_factory import create_qwen_image_21_pipeline
from xllm.python_v2.platforms.musa.pipelines.dspark_pipeline import create_dspark_pipeline
from xllm.python_v2.platforms.musa.pipelines.qwen3_5_mtp_pipeline import create_qwen3_5_mtp_pipeline
from xllm.python_v2.platforms.musa.pipelines.qwen4_mtp_pipeline import Qwen4MtpExecutionPipeline
from xllm.python_v2.platforms.musa.pipelines.qwen4_pipeline import create_qwen4_pipeline
from xllm.python_v2.platforms.musa.runners.factory import MusaRunnerBackendFactory
from xllm.python_v2.registry import ModelResource, PipelineRegistration

QWEN3_5_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_5_text", "qwen3_5_moe_text", "Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM"),
    models=(
        ModelResource(
            name="main",
            model_class=Qwen3_5ForCausalLM,
            metadata_builder_classes=(PagedAttentionMetadataBuilder, InplaceVerifyGdnMetadataBuilder),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_single_model_pipeline,
)
QWEN3_5_VL_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_5", "qwen3_5_moe", "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"),
    models=(
        ModelResource(
            name="main",
            model_class=Qwen3_5ForConditionalGeneration,
            metadata_builder_classes=(PagedAttentionMetadataBuilder, InplaceVerifyGdnMetadataBuilder),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_single_model_pipeline,
)
QWEN3_5_MTP_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_5_mtp", "qwen3_5_moe_mtp", "Qwen3_5MtpForCausalLM", "Qwen3_5MoeMtpForCausalLM"),
    models=(
        ModelResource(
            name="draft",
            model_class=Qwen3_5MtpForCausalLM,
            metadata_builder_classes=(PagedAttentionMetadataBuilder, MtpDraftMetadataBuilder),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_qwen3_5_mtp_pipeline,
)
QWEN4_MTP_REGISTRATION = PipelineRegistration(
    model_types=("qwen4_moe_mtp",),
    models=(
        ModelResource(
            name="draft",
            model_class=Qwen4MtpForCausalLM,
            metadata_builder_classes=(PagedAttentionMetadataBuilder, QsaMetadataBuilder, MtpDraftMetadataBuilder),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=Qwen4MtpExecutionPipeline,
)
DFLASH2_REGISTRATION = PipelineRegistration(
    model_types=("qwen3_dflash2", "DFlash2DraftModel", "DFlash2Qwen3Model"),
    models=(
        ModelResource(
            name="draft",
            model_class=DFlash2Qwen3ForCausalLM,
            metadata_builder_classes=(PlannedPagedAttentionMetadataBuilder,),
        ),
    ),
    metadata_builder_classes=(DFlash2CandidateMetadataBuilder,),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_dflash2_pipeline,
)
DEEPSEEK_V41_REGISTRATION = PipelineRegistration(
    model_types=("deepseek_v41", "DeepseekV41ForCausalLM"),
    models=(
        ModelResource(
            name="main",
            model_class=DeepseekV41ForCausalLM,
            metadata_builder_classes=(DeepseekV41AttentionMetadataBuilder,),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_single_model_pipeline,
)
DEEPSEEK_V41_DSPARK_REGISTRATION = PipelineRegistration(
    model_types=("deepseek_v41_dspark", "DeepseekV41DsparkForCausalLM"),
    models=(
        ModelResource(
            name="draft",
            model_class=DeepseekV41DsparkForCausalLM,
            metadata_builder_classes=(DsparkSwaMetadataBuilder,),
        ),
    ),
    metadata_builder_classes=(),
    backend_factory=MusaRunnerBackendFactory,
    pipeline_factory=create_dspark_pipeline,
)
MUSA_REGISTRATIONS: tuple[PipelineRegistration, ...] = (
    *(
        PipelineRegistration(
            model_types=names,
            models=(
                ModelResource(
                    name="main",
                    model_class=model,
                    metadata_builder_classes=(
                        PagedAttentionMetadataBuilder,
                        Qwen4GdnMetadataBuilder,
                        QsaMetadataBuilder,
                        PleMetadataBuilder,
                    ),
                ),
            ),
            metadata_builder_classes=(),
            backend_factory=MusaRunnerBackendFactory,
            pipeline_factory=create_qwen4_pipeline,
        )
        for names, model in (
            (("qwen4_moe_text", "Qwen4MoeForCausalLM"), Qwen4ForCausalLM),
            (("qwen4_moe", "Qwen4MoeForConditionalGeneration"), Qwen4ForConditionalGeneration),
        )
    ),
    QWEN3_5_REGISTRATION,
    QWEN3_5_VL_REGISTRATION,
    QWEN3_5_MTP_REGISTRATION,
    QWEN4_MTP_REGISTRATION,
    DFLASH2_REGISTRATION,
    DEEPSEEK_V41_REGISTRATION,
    DEEPSEEK_V41_DSPARK_REGISTRATION,
)

QWEN_IMAGE_21_DIT_REGISTRATION = DiTPipelineRegistration(
    pipeline_names=("QwenImage21Pipeline",),
    pipeline_factory=create_qwen_image_21_pipeline,
)
MUSA_DIT_REGISTRATIONS: tuple[DiTPipelineRegistration, ...] = (QWEN_IMAGE_21_DIT_REGISTRATION,)

_MUSA_DIT_PIPELINES_REGISTERED = False


def register_musa_dit_pipelines() -> None:
    """Register all MUSA python_v2 DiT pipeline factories (idempotent)."""
    global _MUSA_DIT_PIPELINES_REGISTERED
    if _MUSA_DIT_PIPELINES_REGISTERED:
        return
    for registration in MUSA_DIT_REGISTRATIONS:
        register_dit_pipeline("musa", registration)
    _MUSA_DIT_PIPELINES_REGISTERED = True


__all__ = ["MUSA_DIT_REGISTRATIONS", "MUSA_REGISTRATIONS", "register_musa_dit_pipelines"]
