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

"""QwenImage21Pipeline for MUSA python_v2.

Admission validation boundary with C++ Master
(``xllm/models/dit/pipelines/qwen_image_21_validator.{h,cpp}``):
- C++ Master enforces cross-platform admission limits and budgets before
  scheduling: 32-aligned output/condition dimensions in [32, 32768], steps in
  [2, 1000], at most 4 condition images, VAE parallel width, transmitted
  input/output byte budgets, 2D unbatched ``prompt_embed``/``latent`` shapes &
  standard float dtypes (float32/bfloat16/float16), external prompt metadata
  (``prompt_embeds_mask`` right-padding, ``image_pad_mask``,
  ``input_image_sizes``, 8192 RoPE), and the 512 MiB dense attention mask
  budget for ``python_v2``.
- This Python pipeline owns tokenizer / MRoPE capacity, target-dtype cast
  finiteness, and FP32 schedule monotonicity, while mirroring the shared
  guards above so direct Python callers remain protected. Keep shared constants
  in sync.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from scripts.logger import logger
from xllm.python_v2.model_executor.dit.exceptions import InvalidRequestError, NumericalOverflowError
from xllm.python_v2.model_executor.dit.types import DiTPipelineOutput
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.config import (
    QwenImage21ProcessorConfig,
    QwenImage21TextEncoderConfig,
    QwenImage21TransformerConfig,
    QwenImage21VaeConfig,
)
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.processor import (
    _MAX_TEXT_ENCODER_ROPE_POSITIONS,
    QwenImage21PromptTokens,
    TokenizerLike,
    prepare_qwen_image_21_prompt_tokens,
    preprocess_condition_images_for_vlm,
    validate_qwen_image_21_tokenizer,
)
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.text_encoder import QwenImage21TextEncoder
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.transformer import (
    ImageShape,
    PrefixKVCache,
    QwenImage21Transformer2DModel,
    SequenceLayout,
    UlyssesContext,
    validate_dense_attention_mask_budget,
    validate_ulysses_head_partition,
)
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.vae import AutoencoderKLQwenImage21
from xllm.python_v2.platforms.musa.models.dit.schedulers.flow_match_euler import (
    FlowMatchEulerDiscreteScheduler,
    FlowMatchEulerDiscreteSchedulerConfig,
)
from xllm.python_v2.platforms.musa.models.dit.schedulers.flow_match_euler import (
    combine_cfg_noise as combine_cfg_noise,
)
from xllm.python_v2.platforms.musa.ops.distributed import communication as distributed
from xllm.python_v2.platforms.musa.ops.distributed.dit_ipc import DitIpcWorkspace, get_dit_ipc_workspace


@dataclass
class QwenImage21PromptInput:
    """Validated prompt embeddings and masks for one CFG branch."""

    embeddings: torch.Tensor
    valid_mask: torch.Tensor
    image_mask: torch.Tensor


@dataclass(frozen=True)
class _CfgExecutionPlan:
    cfg_size: int
    cfg_rank: int
    use_cfg: bool

    def __post_init__(self) -> None:
        if self.cfg_size not in (1, 2) or not 0 <= self.cfg_rank < self.cfg_size:
            raise ValueError(f"Invalid CFG topology: cfg_rank={self.cfg_rank}, cfg_size={self.cfg_size}")

    @property
    def positive(self) -> bool:
        return self.cfg_rank == 0

    @property
    def negative(self) -> bool:
        return self.use_cfg and (self.cfg_size == 1 or self.cfg_rank == 1)


def is_valid_qwen_image_21_image_size(width: int, height: int) -> bool:
    return 32 <= width <= 32768 and 32 <= height <= 32768 and width % 32 == 0 and height % 32 == 0


def calculate_dimensions(target_area: float, ratio: float) -> tuple[int, int]:
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    # Match C++ std::round (half away from zero) for positive dimensions.
    aligned_w = int(math.floor(width / 32.0 + 0.5)) * 32
    aligned_h = int(math.floor(height / 32.0 + 0.5)) * 32
    return aligned_w, aligned_h


def resize_rgba_like_pil(image: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Resize a [1, 3|4, H, W] uint8 image with PIL Lanczos on CPU."""
    cpu_img = image.to(device=torch.device("cpu"), dtype=torch.uint8).contiguous()
    if cpu_img.ndim != 4 or cpu_img.shape[0] != 1 or cpu_img.shape[1] not in (3, 4):
        raise ValueError(f"Expected [1, 3|4, H, W] uint8 image, got {tuple(cpu_img.shape)}")
    if cpu_img.shape[2] == height and cpu_img.shape[3] == width:
        return cpu_img
    channels = int(cpu_img.shape[1])
    hwc = cpu_img.squeeze(0).permute(1, 2, 0).contiguous().numpy()
    mode = "RGBA" if channels == 4 else "RGB"
    resized = Image.fromarray(hwc, mode=mode).resize((width, height), resample=Image.Resampling.LANCZOS)
    resized_np = np.array(resized, dtype=np.uint8, copy=True)
    return torch.from_numpy(resized_np).permute(2, 0, 1).unsqueeze(0).contiguous()


def pack_latents(latent: torch.Tensor) -> torch.Tensor:
    if latent.ndim != 5 or latent.shape[2] != 1:
        raise ValueError(f"pack_latents expects [B, C, 1, H, W], got {tuple(latent.shape)}")
    return latent.flatten(2).transpose(1, 2).contiguous()


def unpack_latents(latent: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if latent.ndim != 3 or height <= 0 or width <= 0 or latent.shape[1] != height * width:
        raise ValueError(f"unpack_latents shape mismatch: {tuple(latent.shape)} for {(height, width)}")
    return latent.transpose(1, 2).reshape(latent.shape[0], latent.shape[2], 1, height, width)


MIN_QWEN_IMAGE_21_INFERENCE_STEPS = 2
MAX_QWEN_IMAGE_21_INFERENCE_STEPS = 1000


def validate_qwen_image_21_generation(params: Any) -> None:
    width = int(params.width)
    height = int(params.height)
    if not is_valid_qwen_image_21_image_size(width, height):
        raise InvalidRequestError(
            f"QwenImage21 output width/height must be multiples of 32 in [32, 32768], got {(width, height)}"
        )
    steps = int(params.num_inference_steps)
    if steps < MIN_QWEN_IMAGE_21_INFERENCE_STEPS or steps > MAX_QWEN_IMAGE_21_INFERENCE_STEPS:
        raise InvalidRequestError(
            f"QwenImage21 num_inference_steps must be in "
            f"[{MIN_QWEN_IMAGE_21_INFERENCE_STEPS}, {MAX_QWEN_IMAGE_21_INFERENCE_STEPS}], got {steps}"
        )
    true_cfg_scale = float(params.true_cfg_scale)
    if (
        int(params.num_images_per_prompt) != 1
        or int(params.seed) < 0
        or not math.isfinite(true_cfg_scale)
        or true_cfg_scale < 1.0
    ):
        raise InvalidRequestError("QwenImage21 requires num_images_per_prompt=1, seed>=0, and finite true_cfg_scale>=1")


_SUPPORTED_EXTERNAL_FLOAT_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16, torch.float16)


def _cast_and_validate_finite_tensor(
    tensor: torch.Tensor,
    *,
    target_dtype: torch.dtype | None,
    label: str,
) -> torch.Tensor:
    if tensor.dtype not in _SUPPORTED_EXTERNAL_FLOAT_DTYPES:
        raise InvalidRequestError(f"{label} must use float32, bfloat16, or float16, got {tensor.dtype}")
    casted = tensor if target_dtype is None or tensor.dtype == target_dtype else tensor.to(dtype=target_dtype)
    if not bool(torch.isfinite(casted).all().item()):
        raise InvalidRequestError(f"{label} must remain finite in {casted.dtype}")
    return casted


def read_qwen_image_21_prompt(
    source: Any,
    sizes: Sequence[tuple[int, int]],
    *,
    target_dtype: torch.dtype | None = None,
    validate_budget: Callable[[int, bool], None] | None = None,
    check_finite: bool = True,
) -> QwenImage21PromptInput:
    """Validate and parse an external NamedTensor prompt_embed / negative_prompt_embed."""
    name = str(source.name)
    tensor: torch.Tensor = source.tensor
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 3 or tensor.shape[0] != 1 or tensor.shape[2] != 4096 or tensor.shape[1] <= 0:
        raise InvalidRequestError(f"{name} must be [1, L, 4096] or [L, 4096], got {tuple(tensor.shape)}")
    if tensor.dtype not in _SUPPORTED_EXTERNAL_FLOAT_DTYPES:
        raise InvalidRequestError(f"{name} must use float32, bfloat16, or float16, got {tensor.dtype}")

    length = int(tensor.shape[1])
    parameters: Mapping[str, object] = source.parameters if hasattr(source, "parameters") else {}

    def _parse_int_sequence(raw: object, param_name: str) -> list[int]:
        if not isinstance(raw, (list, tuple)):
            raise InvalidRequestError(f"{name} parameter {param_name} must be an integer sequence")
        parsed: list[int] = []
        for elem in raw:
            if not isinstance(elem, int) or isinstance(elem, bool):
                raise InvalidRequestError(f"{name} parameter {param_name} must contain only integers")
            parsed.append(elem)
        return parsed

    def _read_mask(param_name: str, default_value: int, *, required: bool) -> list[int]:
        if param_name not in parameters:
            if required:
                raise InvalidRequestError(f"{name} is missing required {param_name}")
            return [default_value] * length
        values = _parse_int_sequence(parameters[param_name], param_name)
        if len(values) != length:
            raise InvalidRequestError(f"{name} parameter {param_name} must have length {length}")
        if any(v not in (0, 1) for v in values):
            raise InvalidRequestError(f"{name} parameter {param_name} must contain only 0/1")
        return values

    valid = _read_mask("prompt_embeds_mask", 1, required=False)
    image = _read_mask("image_pad_mask", 0, required=bool(sizes))

    expected_sizes: list[int] = []
    slot_counts: list[int] = []
    for width, height in sizes:
        expected_sizes.extend((width, height))
        slot_counts.append((width // 32) * (height // 32))

    if "input_image_sizes" in parameters:
        declared_ints = _parse_int_sequence(parameters["input_image_sizes"], "input_image_sizes")
        if declared_ints != expected_sizes:
            raise InvalidRequestError(f"{name} input_image_sizes must match resized condition images in [w, h] order")
    elif sizes:
        raise InvalidRequestError(f"{name} requires input_image_sizes for externally encoded condition images")

    if valid[0] != 1:
        raise InvalidRequestError(f"{name} must be nonempty and right-padded")

    padding = False
    block = 0
    consumed = 0
    position = 0
    for i in range(length):
        if (padding and valid[i]) or (image[i] and not valid[i]):
            raise InvalidRequestError(f"{name} contains left/interior padding or a padded image slot")
        padding = padding or (valid[i] == 0)
        if image[i]:
            if block >= len(slot_counts):
                raise InvalidRequestError(f"{name} has too many image slots")
            consumed += 1
            if consumed == slot_counts[block]:
                position += max(sizes[block][0], sizes[block][1]) // 16
                consumed = 0
                block += 1
        else:
            if consumed != 0:
                raise InvalidRequestError(f"{name} splits an image block with a text token")
            position += 1

    if block != len(slot_counts) or consumed != 0:
        raise InvalidRequestError(f"{name} image slots do not match the condition-image latent grid")
    if position >= 8192:
        raise InvalidRequestError(f"{name} exceeds the reference RoPE position range")
    if validate_budget is not None:
        validate_budget(length, padding)

    embeddings = (
        _cast_and_validate_finite_tensor(tensor, target_dtype=target_dtype, label=name) if check_finite else tensor
    )
    return QwenImage21PromptInput(
        embeddings=embeddings,
        valid_mask=torch.tensor(valid, dtype=torch.bool).unsqueeze(0),
        image_mask=torch.tensor(image, dtype=torch.bool).unsqueeze(0),
    )


def validate_qwen_image_21_pipeline_config(
    *,
    transformer_config: QwenImage21TransformerConfig,
    vae_config: QwenImage21VaeConfig,
    scheduler_config: FlowMatchEulerDiscreteSchedulerConfig,
    text_encoder_config: QwenImage21TextEncoderConfig | None = None,
    tokenizer: TokenizerLike | None = None,
    processor_config: QwenImage21ProcessorConfig | None = None,
    global_rank: int = 0,
    world_size: int = 1,
    tp_size: int = 1,
    sp_size: int = 1,
    sp_rank: int = 0,
    sp_mode: str = "ulysses",
    cfg_size: int = 1,
    cfg_rank: int = 0,
    dp_size: int = 1,
    vae_size: int = 1,
    text_encoder_tp_size: int = 1,
    enable_vae_tiling: bool = False,
    condition_image_area: int = 1048576,
    max_requests_per_batch: int = 1,
) -> None:
    """Validate Qwen-Image-2.1 topology and component invariants before weight loading or pipeline init."""
    if max_requests_per_batch != 1:
        raise ValueError(f"QwenImage21 only supports max_requests_per_batch=1, got {max_requests_per_batch}")
    if cfg_size not in (1, 2):
        raise ValueError(f"QwenImage21 supports cfg_size=1 or 2, got {cfg_size}")
    if tp_size != 1:
        raise ValueError(f"QwenImage21 requires tp_size=1, got {tp_size}")
    if dp_size != 1:
        raise ValueError(f"QwenImage21 requires dp_size=1, got {dp_size}")
    if sp_size <= 0:
        raise ValueError(f"sp_size must be positive, got {sp_size}")
    normalized_sp_mode = sp_mode.strip().lower()
    if normalized_sp_mode not in ("ulysses", f"ulysses{sp_size}ring1"):
        raise ValueError(
            f"QwenImage21 only supports sp_mode='ulysses' (or 'ulysses{sp_size}ring1' for sp_size={sp_size}), "
            f"got sp_mode={sp_mode!r} with sp_size={sp_size}"
        )
    validate_ulysses_head_partition(transformer_config.num_heads, sp_size)
    if world_size != cfg_size * sp_size:
        raise ValueError(f"world_size ({world_size}) must equal cfg_size * sp_size ({cfg_size} * {sp_size})")
    if vae_size <= 0 or world_size % vae_size != 0:
        raise ValueError(f"vae_size ({vae_size}) must divide world_size ({world_size})")
    if text_encoder_tp_size <= 0 or world_size % text_encoder_tp_size != 0:
        raise ValueError(f"text_encoder_tp_size ({text_encoder_tp_size}) must divide world_size ({world_size})")
    if global_rank != cfg_rank * sp_size + sp_rank:
        raise ValueError(
            f"Expected SP-then-CFG rank order: global_rank={global_rank}, cfg_rank={cfg_rank}, "
            f"sp_rank={sp_rank}, sp_size={sp_size}"
        )
    if enable_vae_tiling and vae_size > 1:
        raise ValueError("VAE tiling cannot be enabled when vae_size > 1")
    if condition_image_area <= 0:
        raise ValueError("dit_vae_image_size must be positive")
    transformer_config.validate()
    vae_config.validate()
    if transformer_config.in_channels != 64 or transformer_config.out_channels != 64:
        raise ValueError("QwenImage21 requires 64-channel transformer latents")
    if transformer_config.context_in_dim != 4096 or vae_config.z_dim != 64:
        raise ValueError("QwenImage21 requires context_in_dim=4096 and vae.z_dim=64")
    if not (transformer_config.causal_condition and transformer_config.causal_block):
        raise ValueError("QwenImage21 requires causal_condition=True and causal_block=True")
    if vae_config.scale_factor_spatial != 16:
        raise ValueError(f"Expected QwenImage21 VAE spatial_scale=16, got {vae_config.scale_factor_spatial}")
    scheduler_config.validate()
    if scheduler_config.num_train_timesteps != 1000:
        raise ValueError(
            f"QwenImage21 requires scheduler num_train_timesteps=1000, got {scheduler_config.num_train_timesteps}"
        )
    if not scheduler_config.use_dynamic_shifting:
        raise ValueError("QwenImage21 requires scheduler use_dynamic_shifting=True")
    if scheduler_config.time_shift_type != "exponential":
        raise ValueError(
            f"QwenImage21 requires scheduler time_shift_type='exponential', got {scheduler_config.time_shift_type!r}"
        )
    if scheduler_config.invert_sigmas:
        raise ValueError("QwenImage21 requires scheduler invert_sigmas=False")
    if scheduler_config.shift_terminal is None or not (
        math.isfinite(scheduler_config.shift_terminal) and 0.0 < scheduler_config.shift_terminal < 1.0
    ):
        raise ValueError(
            f"QwenImage21 requires scheduler shift_terminal in (0, 1), got {scheduler_config.shift_terminal}"
        )
    if text_encoder_config is not None:
        text_encoder_config.validate()
        if text_encoder_config.hidden_size != transformer_config.context_in_dim:
            raise ValueError(
                f"QwenImage21 requires text_encoder hidden_size ({text_encoder_config.hidden_size}) == "
                f"transformer context_in_dim ({transformer_config.context_in_dim})"
            )
        vision_cfg = text_encoder_config.vision_config
        if vision_cfg.out_hidden_size != text_encoder_config.hidden_size:
            raise ValueError(
                f"QwenImage21 requires text_encoder vision out_hidden_size ({vision_cfg.out_hidden_size}) == "
                f"text_encoder hidden_size ({text_encoder_config.hidden_size})"
            )
        if vision_cfg.patch_size != 16 or vision_cfg.spatial_merge_size != 2:
            raise ValueError(
                "QwenImage21 requires text_encoder vision patch_size=16 and spatial_merge_size=2, "
                f"got patch_size={vision_cfg.patch_size}, spatial_merge_size={vision_cfg.spatial_merge_size}"
            )
        if vision_cfg.temporal_patch_size <= 0:
            raise ValueError(
                f"QwenImage21 vision temporal_patch_size must be positive, got {vision_cfg.temporal_patch_size}"
            )
        if processor_config is not None:
            processor_config.validate()
            if processor_config.patch_size != 16 or processor_config.merge_size != 2:
                raise ValueError(
                    "QwenImage21 requires processor patch_size=16 and merge_size=2, "
                    f"got patch_size={processor_config.patch_size}, merge_size={processor_config.merge_size}"
                )
            if processor_config.temporal_patch_size != vision_cfg.temporal_patch_size:
                raise ValueError(
                    f"QwenImage21 requires processor temporal_patch_size ({processor_config.temporal_patch_size}) == "
                    f"vision temporal_patch_size ({vision_cfg.temporal_patch_size})"
                )
        text_encoder_config.head_split(text_encoder_tp_size)
        if text_encoder_config.hidden_size % text_encoder_tp_size != 0:
            raise ValueError("Text encoder hidden_size must be divisible by text_encoder_tp_size")
        if text_encoder_config.intermediate_size % text_encoder_tp_size != 0:
            raise ValueError("Text encoder intermediate_size must be divisible by text_encoder_tp_size")
        if tokenizer is None:
            raise ValueError("QwenImage21 text_encoder requires a tokenizer")
        validate_qwen_image_21_tokenizer(tokenizer, text_encoder_config)


class QwenImage21Pipeline(nn.Module):
    """MUSA python_v2 Qwen-Image-2.1 pipeline (T2I, I2I, external embeds, SP/CFG/VAE/TE_TP)."""

    def __init__(
        self,
        *,
        transformer: QwenImage21Transformer2DModel,
        vae: AutoencoderKLQwenImage21,
        scheduler_config: FlowMatchEulerDiscreteSchedulerConfig,
        text_encoder: QwenImage21TextEncoder | None,
        tokenizer: TokenizerLike | None,
        processor_config: QwenImage21ProcessorConfig,
        device: torch.device,
        dtype: torch.dtype,
        vae_dtype: torch.dtype,
        global_rank: int = 0,
        world_size: int = 1,
        tp_size: int = 1,
        sp_size: int = 1,
        sp_rank: int = 0,
        sp_mode: str = "ulysses",
        cfg_size: int = 1,
        cfg_rank: int = 0,
        dp_size: int = 1,
        vae_size: int = 1,
        text_encoder_tp_size: int = 1,
        dit_sp_group: str = "dit_sp",
        dit_cfg_group: str = "dit_cfg",
        condition_image_area: int = 1048576,
        max_tokens_per_batch: int = 0,
        max_requests_per_batch: int = 1,
    ) -> None:
        super().__init__()
        validate_qwen_image_21_pipeline_config(
            transformer_config=transformer.config,
            vae_config=vae.config,
            scheduler_config=scheduler_config,
            text_encoder_config=text_encoder.config if text_encoder is not None else None,
            tokenizer=tokenizer,
            processor_config=processor_config,
            global_rank=global_rank,
            world_size=world_size,
            tp_size=tp_size,
            sp_size=sp_size,
            sp_rank=sp_rank,
            sp_mode=sp_mode,
            cfg_size=cfg_size,
            cfg_rank=cfg_rank,
            dp_size=dp_size,
            vae_size=vae_size,
            text_encoder_tp_size=text_encoder_tp_size,
            condition_image_area=condition_image_area,
            max_requests_per_batch=max_requests_per_batch,
        )

        self.transformer = transformer
        self.vae = vae
        self.text_encoder = text_encoder
        self._tokenizer = tokenizer
        self._scheduler_config = scheduler_config
        self._processor_config = processor_config
        self.device = device
        self.dtype = dtype
        self.vae_dtype = vae_dtype
        self.global_rank = global_rank
        self.is_driver = global_rank == 0
        self.world_size = world_size
        self.sp_size = sp_size
        self.sp_rank = sp_rank
        self.cfg_size = cfg_size
        self.cfg_rank = cfg_rank
        self.vae_size = vae_size
        self.text_encoder_tp_size = text_encoder_tp_size
        self._dit_sp_group = dit_sp_group
        self._dit_cfg_group = dit_cfg_group
        # Borrow process-group-scoped IPC caches (worker lifetime in xLLM; never closed per pipeline).
        self._sp_ipc: DitIpcWorkspace | None = (
            get_dit_ipc_workspace(dit_sp_group, device, role="sp") if sp_size > 1 and device.type == "musa" else None
        )
        self._cfg_ipc: DitIpcWorkspace | None = (
            get_dit_ipc_workspace(dit_cfg_group, device, role="cfg")
            if cfg_size == 2 and device.type == "musa"
            else None
        )
        self._condition_image_area = condition_image_area
        self._max_tokens_per_batch = max_tokens_per_batch
        self._stage_timing = os.environ.get("XLLM_QWEN21_STAGE_TIMING", "0").lower() in ("1", "true", "yes")

    def _exec_with_cfg(self, forward_fn: Callable[[bool], torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cfg_size == 1:
            return forward_fn(True), forward_fn(False)
        noise_pred = forward_fn(self.cfg_rank == 0)
        gathered = distributed.group_all_gather(noise_pred, dim=0, group_name=self._dit_cfg_group)
        pos, neg = gathered.chunk(2, dim=0)
        return pos, neg

    def _prepare_internal_prompt_tokens(
        self,
        request: Any,
        sizes: Sequence[tuple[int, int]],
        *,
        use_cfg: bool,
    ) -> tuple[QwenImage21PromptTokens, QwenImage21PromptTokens | None]:
        if self.text_encoder is None or self._tokenizer is None:
            raise RuntimeError("Internal text encoder is disabled; supply external prompt_embed tensors")
        prompts = list(request.prompts)
        negative_prompts = list(request.negative_prompts)
        if len(prompts) != 1:
            raise InvalidRequestError(f"QwenImage21 expects exactly 1 prompt, got {len(prompts)}")
        if use_cfg and len(negative_prompts) > 1:
            raise InvalidRequestError(f"QwenImage21 expects at most 1 negative prompt, got {len(negative_prompts)}")

        vocab_size = self.text_encoder.config.vocab_size
        max_te_positions = min(self.text_encoder.config.max_position_embeddings, _MAX_TEXT_ENCODER_ROPE_POSITIONS)
        pos_tokens = prepare_qwen_image_21_prompt_tokens(
            self._tokenizer,
            prompts[0],
            sizes,
            vocab_size=vocab_size,
            max_text_encoder_positions=max_te_positions,
        )
        if self._max_tokens_per_batch > 0 and len(pos_tokens.ids) > self._max_tokens_per_batch:
            raise InvalidRequestError(
                f"Prompt length {len(pos_tokens.ids)} exceeds max_tokens_per_batch {self._max_tokens_per_batch}"
            )
        neg_tokens: QwenImage21PromptTokens | None = None
        if use_cfg:
            neg_prompt = negative_prompts[0] if negative_prompts else " "
            neg_tokens = prepare_qwen_image_21_prompt_tokens(
                self._tokenizer,
                neg_prompt,
                sizes,
                vocab_size=vocab_size,
                max_text_encoder_positions=max_te_positions,
            )
            if self._max_tokens_per_batch > 0 and len(neg_tokens.ids) > self._max_tokens_per_batch:
                raise InvalidRequestError(
                    f"Negative prompt length {len(neg_tokens.ids)} exceeds "
                    f"max_tokens_per_batch {self._max_tokens_per_batch}"
                )
        return pos_tokens, neg_tokens

    def _encode_prompt_branch(
        self,
        branch: QwenImage21PromptTokens,
        *,
        vlm_inputs: tuple[torch.Tensor, torch.Tensor] | None,
        visual_out: torch.Tensor | None,
    ) -> QwenImage21PromptInput:
        if self.text_encoder is None:
            raise RuntimeError("Internal text encoder is disabled; supply external prompt_embed tensors")
        length = len(branch.ids)
        pixel_values = vlm_inputs[0] if vlm_inputs is not None else None
        image_grid_thw = vlm_inputs[1] if vlm_inputs is not None else None
        hidden = self.text_encoder.encode(
            branch.ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            visual_out=visual_out,
        )
        if hidden.shape != (length, 4096):
            raise RuntimeError(f"Unexpected text encoder hidden shape {tuple(hidden.shape)}, expected {(length, 4096)}")

        prompt_length = length - branch.drop_idx
        embeddings = hidden[branch.drop_idx : length].clone().unsqueeze(0).to(device=self.device, dtype=self.dtype)
        valid_mask = torch.ones((1, prompt_length), dtype=torch.bool)
        image_mask = torch.tensor(branch.image_mask[branch.drop_idx :], dtype=torch.bool).unsqueeze(0)
        return QwenImage21PromptInput(embeddings=embeddings, valid_mask=valid_mask, image_mask=image_mask)

    def _encode_condition_images(self, conditions_u8: Sequence[torch.Tensor]) -> torch.Tensor | None:
        if not conditions_u8:
            return None
        encoded: list[torch.Tensor] = []
        for condition in conditions_u8:
            image = condition
            if image.shape[1] == 3:
                alpha = torch.full((1, 1, image.shape[2], image.shape[3]), 255, dtype=image.dtype, device=image.device)
                image = torch.cat((image, alpha), dim=1)
            pixels = (
                (image.to(device=self.device, dtype=torch.float32) / 255.0 * 2.0 - 1.0).unsqueeze(2).to(self.vae_dtype)
            )
            latent = self.vae.normalize_latents(self.vae.encode_mode(pixels))
            encoded.append(pack_latents(latent).to(device=self.device, dtype=self.dtype))
        return torch.cat(encoded, dim=1)

    def _validate_initial_latents_metadata(self, request: Any, target_tokens: int) -> torch.Tensor | None:
        initial = getattr(request, "latents", None)
        if initial is None:
            return None
        expected = (1, target_tokens, 64)
        if tuple(initial.shape) != expected:
            raise InvalidRequestError(f"Initial latents must have shape {expected}, got {tuple(initial.shape)}")
        if initial.dtype not in _SUPPORTED_EXTERNAL_FLOAT_DTYPES:
            raise InvalidRequestError(f"Initial latents must use float32, bfloat16, or float16, got {initial.dtype}")
        return initial

    def _build_request_scheduler(self, target_tokens: int, num_steps: int) -> FlowMatchEulerDiscreteScheduler:
        scheduler = FlowMatchEulerDiscreteScheduler(self._scheduler_config)
        mu = scheduler.compute_mu(target_tokens)
        end = 1.0 / float(num_steps)
        sigmas = [float(1.0 + (end - 1.0) * i / float(num_steps - 1)) for i in range(num_steps)]
        try:
            scheduler.set_timesteps(num_steps, self.device, sigmas=sigmas, mu=mu)
        except ValueError as err:
            raise InvalidRequestError(str(err)) from err
        scheduler.set_begin_index(0)
        return scheduler

    def _prepare_initial_latents(
        self, initial: torch.Tensor | None, height: int, width: int, seed: int
    ) -> torch.Tensor:
        if initial is not None:
            return initial.to(device=self.device)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        noise = torch.randn(
            (1, 64, 1, height // 16, width // 16),
            generator=generator,
            dtype=self.dtype,
            device=torch.device("cpu"),
        )
        return pack_latents(noise).to(device=self.device, dtype=self.dtype)

    def _sync_for_timing(self) -> None:
        if self.device.type == "musa":
            torch.musa.synchronize(self.device)

    def _validate_vae_parallel_width(self, width: int, *, label: str) -> None:
        spatial_scale = self.vae.spatial_scale
        if self.vae_size > 1 and width // spatial_scale < self.vae_size:
            min_width = ((self.vae_size * spatial_scale + 31) // 32) * 32
            raise InvalidRequestError(
                f"QwenImage21 {label} width {width} is too narrow for vae_size={self.vae_size}; "
                f"requires width // {spatial_scale} >= {self.vae_size} (minimum 32-aligned width: {min_width})"
            )

    def _validate_attention_mask_budget(
        self,
        *,
        prompt_tokens: int,
        condition_tokens: int,
        target_tokens: int,
        has_padding: bool,
        allow_piecewise: bool,
    ) -> None:
        prefix_tokens = prompt_tokens + 3 * (condition_tokens // 4)
        validate_dense_attention_mask_budget(
            prefix_tokens=prefix_tokens,
            target_tokens=target_tokens,
            causal_block=self.transformer.config.causal_block,
            has_padding=has_padding,
            condition_tokens=condition_tokens,
            allow_piecewise=allow_piecewise,
            sp_size=self.sp_size,
        )

    def _run_denoising(
        self,
        *,
        initial_latents: torch.Tensor | None,
        positive: QwenImage21PromptInput | None,
        negative: QwenImage21PromptInput | None,
        plan: _CfgExecutionPlan,
        use_cfg: bool,
        true_cfg_scale: float,
        conditions_u8: Sequence[torch.Tensor],
        shapes: Sequence[ImageShape],
        height: int,
        width: int,
        scheduler: FlowMatchEulerDiscreteScheduler,
        seed: int,
        cache_enabled: bool,
        allow_piecewise: bool,
    ) -> tuple[torch.Tensor, float]:
        """Run DiT denoising in an isolated scope so prefix KV caches and layouts free before VAE decode."""

        def _init_branch(
            active: bool, prompt_in: QwenImage21PromptInput | None
        ) -> tuple[PrefixKVCache | None, SequenceLayout | None, UlyssesContext | None]:
            if not active:
                return None, None, None
            assert prompt_in is not None
            cache = PrefixKVCache(self.transformer.config.num_layers) if cache_enabled else None
            layout = self.transformer.prepare_layout(
                prompt_in.image_mask,
                prompt_in.valid_mask,
                shapes,
                self.device,
                allow_piecewise=allow_piecewise,
                sp_size=self.sp_size,
            )
            sp_ctx = (
                UlyssesContext(
                    layout,
                    group_name=self._dit_sp_group,
                    rank=self.sp_rank,
                    size=self.sp_size,
                    ipc=self._sp_ipc,
                )
                if self.sp_size > 1
                else None
            )
            return cache, layout, sp_ctx

        positive_cache, positive_layout, positive_sp = _init_branch(plan.positive, positive)
        negative_cache, negative_layout, negative_sp = _init_branch(plan.negative, negative)

        conditions = self._encode_condition_images(conditions_u8)
        latents = self._prepare_initial_latents(initial_latents, height, width, seed)

        timesteps = scheduler.timesteps

        dit_t0 = 0.0
        if self._stage_timing:
            self._sync_for_timing()
            dit_t0 = time.perf_counter()

        shard_sp = positive_sp if positive_sp is not None else negative_sp
        sharded_decode = False

        for step_idx in range(timesteps.shape[0]):
            decode = cache_enabled and step_idx > 0
            if (
                step_idx == 1
                and decode
                and self.sp_size > 1
                and shard_sp is not None
                and (not plan.positive or (positive_cache is not None and positive_cache.ready))
                and (not plan.negative or (negative_cache is not None and negative_cache.ready))
            ):
                # Keep decode latents SP-sharded across steps 1..N-1 and gather once after the loop.
                latents = shard_sp.layout.shard(latents, axis=1)
                sharded_decode = True
            model_input = (
                torch.cat((conditions, latents), dim=1) if (not decode and conditions is not None) else latents
            )
            timestep = timesteps[step_idx].expand(1).to(device=self.device, dtype=self.dtype) / float(
                self._scheduler_config.num_train_timesteps
            )

            def _forward_branch(
                is_positive: bool,
                *,
                step_input: torch.Tensor = model_input,
                step_t: torch.Tensor = timestep,
                step_sharded: bool = sharded_decode,
            ) -> torch.Tensor:
                if is_positive:
                    assert positive is not None and positive_layout is not None
                    return self.transformer(
                        step_input,
                        positive.embeddings,
                        step_t,
                        positive_layout,
                        cache=positive_cache,
                        sp=positive_sp,
                        sharded_io=step_sharded,
                    )
                assert negative is not None and negative_layout is not None
                return self.transformer(
                    step_input,
                    negative.embeddings,
                    step_t,
                    negative_layout,
                    cache=negative_cache,
                    sp=negative_sp,
                    sharded_io=step_sharded,
                )

            if use_cfg:
                if (
                    self.cfg_size == 2
                    and self._cfg_ipc is not None
                    and self._cfg_ipc.can_cfg_combine_euler_sample(latents)
                ):
                    cfg_ipc = self._cfg_ipc
                    local_noise = _forward_branch(self.cfg_rank == 0)
                    latents = scheduler.step_with_delta(
                        timesteps[step_idx],
                        lambda dt, ipc=cfg_ipc, s=latents, n=local_noise: ipc.cfg_combine_euler(
                            s, n, dt, true_cfg_scale
                        ),
                    )
                else:
                    if (
                        self.cfg_size == 1
                        and decode
                        and positive_cache is not None
                        and negative_cache is not None
                        and positive_cache.ready
                        and negative_cache.ready
                        and self.device.type == "musa"
                        and self.dtype == torch.bfloat16
                    ):
                        assert positive is not None and positive_layout is not None
                        assert negative is not None and negative_layout is not None
                        positive_noise, negative_noise = self.transformer.forward_decode_cfg_pair(
                            model_input,
                            positive.embeddings,
                            negative.embeddings,
                            timestep,
                            positive_layout,
                            negative_layout,
                            pos_cache=positive_cache,
                            neg_cache=negative_cache,
                            pos_sp=positive_sp,
                            neg_sp=negative_sp,
                            sharded_io=sharded_decode,
                        )
                    else:
                        positive_noise, negative_noise = self._exec_with_cfg(_forward_branch)
                    latents = scheduler.step_cfg(
                        positive_noise, negative_noise, true_cfg_scale, timesteps[step_idx], latents
                    ).to(device=self.device, dtype=self.dtype)
            else:
                noise = _forward_branch(True)
                latents = scheduler.step(noise, timesteps[step_idx], latents).to(device=self.device, dtype=self.dtype)

        if sharded_decode and shard_sp is not None:
            latents = shard_sp.gather_target(latents)

        dit_ms = 0.0
        if self._stage_timing:
            self._sync_for_timing()
            dit_ms = (time.perf_counter() - dit_t0) * 1000.0
        return latents, dit_ms

    def _parse_condition_images(
        self,
        request: Any,
        *,
        height: int,
        width: int,
        internal_prompt: bool,
    ) -> tuple[list[tuple[torch.Tensor, int, int]], list[tuple[int, int]], list[ImageShape], int]:
        media_entries = list(getattr(request, "media_sources", ()))
        if len(media_entries) > 4:
            raise InvalidRequestError(f"QwenImage21 supports at most 4 condition images, got {len(media_entries)}")

        pending_conditions: list[tuple[torch.Tensor, int, int]] = []
        sizes: list[tuple[int, int]] = []
        shapes: list[ImageShape] = []
        for source in media_entries:
            if str(source.modality) != "image":
                raise InvalidRequestError(f"Unsupported condition modality: {source.modality!r}")
            img = source.tensor
            if img.ndim != 4 or img.shape[0] != 1 or img.shape[1] not in (3, 4) or img.dtype != torch.uint8:
                raise InvalidRequestError(
                    f"Invalid condition image tensor: shape={tuple(img.shape)}, dtype={img.dtype}"
                )
            if img.shape[2] <= 0 or img.shape[3] <= 0:
                raise InvalidRequestError("Condition image dimensions must be positive")
            cond_w, cond_h = calculate_dimensions(
                float(self._condition_image_area), float(img.shape[3]) / float(img.shape[2])
            )
            if not is_valid_qwen_image_21_image_size(cond_w, cond_h):
                raise InvalidRequestError(
                    f"Resized condition image {(cond_w, cond_h)} must be 32-aligned in [32, 32768]"
                )
            if internal_prompt and max(cond_w, cond_h) > 200 * min(cond_w, cond_h):
                raise InvalidRequestError("QwenImage21 condition images require aspect ratio <= 200")
            self._validate_vae_parallel_width(cond_w, label="condition image")
            pending_conditions.append((img, cond_w, cond_h))
            sizes.append((cond_w, cond_h))
            shapes.append((1, cond_h // 16, cond_w // 16))
        shapes.append((1, height // 16, width // 16))
        condition_tokens = sum(shape[1] * shape[2] for shape in shapes[:-1])
        return pending_conditions, sizes, shapes, condition_tokens

    def _prepare_prompts(
        self,
        request: Any,
        *,
        plan: _CfgExecutionPlan,
        use_cfg: bool,
        internal_prompt: bool,
        pending_conditions: list[tuple[torch.Tensor, int, int]],
        sizes: list[tuple[int, int]],
        condition_tokens: int,
        target_tokens: int,
        allow_piecewise: bool,
        initial_latents: torch.Tensor | None,
    ) -> tuple[
        QwenImage21PromptInput | None,
        QwenImage21PromptInput | None,
        list[torch.Tensor],
        torch.Tensor | None,
        float,
    ]:
        encoder_ms = 0.0
        positive: QwenImage21PromptInput | None = None
        negative: QwenImage21PromptInput | None = None
        if internal_prompt:
            if self.text_encoder is None:
                raise InvalidRequestError(
                    "QwenImage21 requests without prompt_embed require --dit_enable_text_encoder=true"
                )
            # Validate and tokenize all active branches identically across all ranks before collectives.
            pos_tokens, neg_tokens = self._prepare_internal_prompt_tokens(request, sizes, use_cfg=use_cfg)
            for branch in (pos_tokens, neg_tokens):
                if branch is not None:
                    self._validate_attention_mask_budget(
                        prompt_tokens=len(branch.ids) - branch.drop_idx,
                        condition_tokens=condition_tokens,
                        target_tokens=target_tokens,
                        has_padding=False,
                        allow_piecewise=allow_piecewise,
                    )
            if initial_latents is not None:
                initial_latents = _cast_and_validate_finite_tensor(
                    initial_latents, target_dtype=self.dtype, label="Initial latents"
                )
            conditions_u8 = [resize_rgba_like_pil(img, cond_w, cond_h) for img, cond_w, cond_h in pending_conditions]
            pending_conditions.clear()
            if self._stage_timing:
                self._sync_for_timing()
                t0 = time.perf_counter()
            # When a text-encoder TP group spans across CFG ranks (sp_size not divisible by te_tp_size),
            # every rank in that group must execute each encoded branch in lockstep.
            te_spans_cfg = self.cfg_size == 2 and self.sp_size % self.text_encoder_tp_size != 0
            need_pos_encode = plan.positive or te_spans_cfg
            need_neg_encode = plan.negative or (use_cfg and te_spans_cfg)
            vlm_inputs = preprocess_condition_images_for_vlm(conditions_u8, self._processor_config)
            visual_out = (
                self.text_encoder.encode_vision(vlm_inputs[0], vlm_inputs[1])
                if (vlm_inputs is not None and (need_pos_encode or need_neg_encode))
                else None
            )
            if need_pos_encode:
                encoded = self._encode_prompt_branch(pos_tokens, vlm_inputs=vlm_inputs, visual_out=visual_out)
                if plan.positive:
                    positive = encoded
            if need_neg_encode:
                assert neg_tokens is not None
                encoded = self._encode_prompt_branch(neg_tokens, vlm_inputs=vlm_inputs, visual_out=visual_out)
                if plan.negative:
                    negative = encoded
            if self._stage_timing:
                self._sync_for_timing()
                encoder_ms = (time.perf_counter() - t0) * 1000.0
            return positive, negative, conditions_u8, initial_latents, encoder_ms

        # Validate external prompt sources (O(1) metadata & mask budget before O(N) isfinite) across all ranks.
        def _check_mask_budget(prompt_tokens: int, has_padding: bool) -> None:
            self._validate_attention_mask_budget(
                prompt_tokens=prompt_tokens,
                condition_tokens=condition_tokens,
                target_tokens=target_tokens,
                has_padding=has_padding,
                allow_piecewise=allow_piecewise,
            )

        def _read_external_metadata(name: str) -> QwenImage21PromptInput:
            source = request.get_tensor_source(name)
            if source is None:
                raise InvalidRequestError(f"Missing QwenImage21 {name}")
            return read_qwen_image_21_prompt(
                source,
                sizes,
                target_dtype=self.dtype,
                validate_budget=_check_mask_budget,
                check_finite=False,
            )

        parsed_pos = _read_external_metadata("prompt_embed")
        parsed_neg = _read_external_metadata("negative_prompt_embed") if use_cfg else None
        parsed_pos.embeddings = _cast_and_validate_finite_tensor(
            parsed_pos.embeddings, target_dtype=self.dtype, label="prompt_embed"
        )
        if parsed_neg is not None:
            parsed_neg.embeddings = _cast_and_validate_finite_tensor(
                parsed_neg.embeddings, target_dtype=self.dtype, label="negative_prompt_embed"
            )
        if initial_latents is not None:
            initial_latents = _cast_and_validate_finite_tensor(
                initial_latents, target_dtype=self.dtype, label="Initial latents"
            )
        if plan.positive:
            parsed_pos.embeddings = parsed_pos.embeddings.to(device=self.device)
            positive = parsed_pos
        if plan.negative:
            assert parsed_neg is not None
            parsed_neg.embeddings = parsed_neg.embeddings.to(device=self.device)
            negative = parsed_neg
        conditions_u8 = [resize_rgba_like_pil(img, cond_w, cond_h) for img, cond_w, cond_h in pending_conditions]
        pending_conditions.clear()
        return positive, negative, conditions_u8, initial_latents, encoder_ms

    @torch.inference_mode()
    def __call__(self, request: Any) -> object:
        if int(request.batch_size) != 1:
            raise InvalidRequestError(f"QwenImage21 only supports batch_size=1, got {request.batch_size}")
        params = request.generation_params
        validate_qwen_image_21_generation(params)

        height = int(params.height)
        width = int(params.width)
        num_steps = int(params.num_inference_steps)
        true_cfg_scale = float(params.true_cfg_scale)
        seed = int(params.seed)
        target_tokens = (height // 16) * (width // 16)
        self._validate_vae_parallel_width(width, label="output")

        has_prompt_embed = bool(request.has_tensor_source("prompt_embed"))
        has_neg_embed = bool(request.has_tensor_source("negative_prompt_embed"))
        internal_prompt = not has_prompt_embed and not has_neg_embed
        use_cfg = true_cfg_scale > 1.0 and (internal_prompt or has_neg_embed)
        plan = _CfgExecutionPlan(self.cfg_size, self.cfg_rank if use_cfg else 0, use_cfg)

        pending_conditions, sizes, shapes, condition_tokens = self._parse_condition_images(
            request,
            height=height,
            width=width,
            internal_prompt=internal_prompt,
        )
        allow_piecewise = self.sp_size == 1 or (target_tokens % self.sp_size == 0)

        # Validate O(1) metadata and schedule feasibility before O(N) isfinite, resizing, or collectives.
        initial_latents = self._validate_initial_latents_metadata(request, target_tokens)
        cache_enabled = True
        prompt_source = request.get_tensor_source("prompt_embed")
        if prompt_source is not None and "enable_prefix_kv_cache" in prompt_source.parameters:
            flag = prompt_source.parameters["enable_prefix_kv_cache"]
            if not isinstance(flag, bool):
                raise InvalidRequestError("enable_prefix_kv_cache parameter must be a bool")
            cache_enabled = flag
        scheduler = self._build_request_scheduler(target_tokens, num_steps)

        positive, negative, conditions_u8, initial_latents, encoder_ms = self._prepare_prompts(
            request,
            plan=plan,
            use_cfg=use_cfg,
            internal_prompt=internal_prompt,
            pending_conditions=pending_conditions,
            sizes=sizes,
            condition_tokens=condition_tokens,
            target_tokens=target_tokens,
            allow_piecewise=allow_piecewise,
            initial_latents=initial_latents,
        )

        latents, dit_ms = self._run_denoising(
            initial_latents=initial_latents,
            positive=positive,
            negative=negative,
            plan=plan,
            use_cfg=use_cfg,
            true_cfg_scale=true_cfg_scale,
            conditions_u8=conditions_u8,
            shapes=shapes,
            height=height,
            width=width,
            scheduler=scheduler,
            seed=seed,
            cache_enabled=cache_enabled,
            allow_piecewise=allow_piecewise,
        )
        # Release prompt embeddings, initial latents, and condition inputs before VAE decode.
        positive = None
        negative = None
        initial_latents = None
        conditions_u8.clear()

        unpacked = unpack_latents(latents, height // 16, width // 16).to(self.vae_dtype)
        dec_t0 = 0.0
        if self._stage_timing:
            self._sync_for_timing()
            dec_t0 = time.perf_counter()
        decoded = self.vae.decode(self.vae.denormalize_latents(unpacked)).squeeze(2)
        if self._stage_timing:
            self._sync_for_timing()
            decoder_ms = (time.perf_counter() - dec_t0) * 1000.0
            logger.info(
                "QWEN21_STAGE seed=%d sp_rank=%d cfg_rank=%d encoder_ms=%.2f dit_ms=%.2f decoder_ms=%.2f",
                seed,
                self.sp_rank,
                self.cfg_rank,
                encoder_ms,
                dit_ms,
                decoder_ms,
            )

        if not self.is_driver:
            return DiTPipelineOutput(tensors=[])
        if decoded.shape[1] != 4:
            raise RuntimeError(f"Expected 4-channel RGBA output from QwenImage21 VAE, got {tuple(decoded.shape)}")
        if not bool(torch.isfinite(decoded).all().item()):
            raise NumericalOverflowError("QwenImage21 VAE decoded output contains non-finite values (NaN/Inf)")
        image = (decoded / 2.0 + 0.5).clamp(0.0, 1.0).to(device=torch.device("cpu"), dtype=torch.float32).contiguous()
        return DiTPipelineOutput(tensors=[image])
