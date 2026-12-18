# Copyright 2025-2026 The xLLM Authors.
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

"""Multimodal serving wrapper for the GLM Loop checkpoint."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import torch

from xllm.python import distributed
from xllm.python.models.glm5_next_vl import Glm5NextVisionConfig, Glm5NextVisionModel
from xllm.python.models.glm_loop import GlmLoopForCausalLM, _NamedStateDict
from xllm.python.models.multimodal import (
    EncoderOutputs,
    EncoderTokenCounts,
    MultimodalData,
    MultimodalInputs,
    encode_batched_vision,
    merge_multimodal_embeddings,
)


class GlmLoopForConditionalGeneration(GlmLoopForCausalLM):
    cache_multimodal_embeddings = True

    def __init__(self, config: dict) -> None:
        root = json.loads((Path(config["model_path"]) / "config.json").read_text())
        vision_config = root["vision_config"]
        text_config = root["text_config"]
        if not text_config["rope_parameters"].get("mrope_section"):
            raise ValueError("GLM Loop vision requires mRoPE sections in text_config")
        if vision_config["out_hidden_size"] != text_config["hidden_size"]:
            raise ValueError("GLM Loop vision projection must match the language model hidden size")
        super().__init__(config)

        vision_args = Glm5NextVisionConfig.from_dict(vision_config)
        vision_args.attention_bias = vision_config["attention_bias"]
        vision_args.tp_size = self.size
        vision_args.tp_rank = self.rank
        # GLM-5.x uses unclipped SwiGLU in the vision tower and merger.
        vision_args.swiglu_limit = None
        vision_args.fp32_rotary = True
        self.vision_model = Glm5NextVisionModel(vision_args, dtype=torch.bfloat16, device=self.device)
        self.cpu_video_encoder = os.environ.get("XLLM_GLM_LOOP_CPU_VIDEO_ENCODER") == "1"
        self.video_encoder = None
        if self.cpu_video_encoder and self.rank == 0:
            cpu_args = replace(vision_args, tp_size=1, tp_rank=0, reference_math=True)
            self.video_encoder = Glm5NextVisionModel(cpu_args, dtype=torch.bfloat16, device=torch.device("cpu"))

    def _encode_video_on_cpu(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        if self.video_encoder is not None:
            output = self.video_encoder(pixels.to("cpu", dtype=torch.bfloat16), grid.cpu()).pooler_output
            features = output.to(self.device)
        else:
            merge_size = self.vision_model.cfg.spatial_merge_size
            features = torch.zeros(
                (pixels.shape[0] // merge_size**2, self.vision_model.cfg.out_hidden_size),
                device=self.device,
                dtype=torch.bfloat16,
            )
        if self.size > 1:
            distributed.tp_all_reduce(features)
        return features

    def _encode(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixels.to(dtype=self.vision_model.dtype), grid).pooler_output

    def encode_multimodal(self, data: MultimodalData, token_counts: EncoderTokenCounts) -> EncoderOutputs:
        if not self.cpu_video_encoder or not token_counts.get("video"):
            return encode_batched_vision(self._encode, data, token_counts)
        outputs = encode_batched_vision(self._encode, data, {"image": token_counts.get("image", [])})
        outputs.update(encode_batched_vision(self._encode_video_on_cpu, data, {"video": token_counts["video"]}))
        return outputs

    def prepare_multimodal_inputs(self, input_ids: torch.Tensor, data: MultimodalData) -> MultimodalInputs:
        embeddings = self.model.embed_tokens(input_ids.flatten())
        return MultimodalInputs(merge_multimodal_embeddings(embeddings, data))

    @torch.no_grad()
    def load_weights(self, state_dicts: list[_NamedStateDict], tp_rank: int, tp_size: int) -> None:
        self.vision_model.load_weights(state_dicts, prefix="model.visual.")
        if self.video_encoder is not None:
            self.video_encoder.load_weights(state_dicts, prefix="model.visual.")
        super().load_weights(state_dicts, tp_rank, tp_size)
