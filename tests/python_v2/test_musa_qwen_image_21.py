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

import gc
import math
import os
import sys
import types
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from xllm.python_v2.model_executor.dit import exceptions as dit_exceptions
from xllm.python_v2.model_executor.dit import registry as dit_registry_mod
from xllm.python_v2.model_executor.dit import types as dit_types
from xllm.python_v2.model_executor.dit.exceptions import ResourceExhaustedError
from xllm.python_v2.platforms.musa import runtime as musa_runtime_mod
from xllm.python_v2.platforms.musa.dit_executor import MusaDiTExecutor
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21 import transformer as transformer_mod
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.config import (
    QwenImage21ProcessorConfig,
    QwenImage21TextEncoderConfig,
    QwenImage21TransformerConfig,
    QwenImage21VaeConfig,
    VaeTilingConfig,
)
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.processor import (
    MAX_PROMPT_BYTES,
    prepare_qwen_image_21_prompt_tokens,
    preprocess_condition_images_for_vlm,
    validate_qwen_image_21_tokenizer,
)
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.text_encoder import QwenImage21TextEncoder
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.transformer import (
    PrefixKVCache,
    QwenImage21Transformer2DModel,
    SpSequenceLayout,
    UlyssesContext,
    _RmsNorm,
    _transformer_attention,
    apply_rotary,
    prepare_sequence_layout,
)
from xllm.python_v2.platforms.musa.models.dit.qwen_image_21.vae import AutoencoderKLQwenImage21
from xllm.python_v2.platforms.musa.models.dit.schedulers.flow_match_euler import (
    FlowMatchEulerDiscreteScheduler,
    FlowMatchEulerDiscreteSchedulerConfig,
)
from xllm.python_v2.platforms.musa.ops import vision as vision_mod
from xllm.python_v2.platforms.musa.ops.rotary import PartialRotaryEmbedding
from xllm.python_v2.platforms.musa.pipelines.dit import qwen_image_21 as pipeline_mod
from xllm.python_v2.platforms.musa.pipelines.dit import qwen_image_21_factory as factory_mod
from xllm.python_v2.python_v2_executor import PythonV2DiTExecutor


def _named(name: str, tensor: torch.Tensor, params: dict[str, object] | None = None) -> SimpleNamespace:
    return SimpleNamespace(name=name, tensor=tensor, parameters=params or {})


class _Request:
    def __init__(
        self, cfg: float, sources: dict[str, SimpleNamespace], media: list[SimpleNamespace] | None = None
    ) -> None:
        self.batch_size, self.prompts, self.negative_prompts = 1, ["a red cube"], [" "]
        self.generation_params = SimpleNamespace(
            width=32, height=32, num_inference_steps=2, true_cfg_scale=cfg, num_images_per_prompt=1, seed=7
        )
        self.media_sources, self._sources = media or [], sources
        self.latents = sources["latent"].tensor if "latent" in sources else None

    def has_tensor_source(self, name: str) -> bool:
        return name in self._sources

    def get_tensor_source(self, name: str) -> SimpleNamespace | None:
        return self._sources.get(name)


class _StubTokenizer:
    _SPECIAL: dict[str, int] = {
        "<|image_pad|>": 10,
        "<|im_start|>": 11,
        "<|im_end|>": 12,
        "<|vision_start|>": 13,
        "<|vision_end|>": 14,
    }

    def token_to_id(self, token: str) -> int | None:
        return self._SPECIAL.get(token)

    def encode(self, text: str) -> list[int]:
        tokens: list[int] = []
        idx = 0
        while idx < len(text):
            matched = next((tok for tok in self._SPECIAL if text.startswith(tok, idx)), None)
            if matched is not None:
                tokens.append(self._SPECIAL[matched])
                idx += len(matched)
            else:
                tokens.append(100 + (ord(text[idx]) % 20))
                idx += 1
        return tokens


_TINY_TRANSFORMER: dict[str, object] = dict(
    num_layers=1, num_attention_heads=2, attention_head_dim=16, mlp_ratio=1, axes_dims_rope=[4, 6, 6]
)
_TINY_VAE: dict[str, object] = dict(
    base_dim=4,
    decoder_base_dim=4,
    num_res_blocks=1,
    dim_mult=[1, 1, 1, 1, 1],
    attn_scales=[],
    latents_mean=[0.0] * 64,
    latents_std=[1.0] * 64,
)


def _tiny_te_dict(
    *,
    hidden_size: int = 4096,
    text_patch: dict[str, object] | None = None,
    vision_patch: dict[str, object] | None = None,
) -> dict[str, object]:
    text_cfg: dict[str, object] = {
        "hidden_size": hidden_size,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 32,
        "vocab_size": 256,
        "rope_scaling": {"mrope_interleaved": True, "mrope_section": [4, 2, 2]},
    }
    vision_cfg: dict[str, object] = {
        "depth": 1,
        "hidden_size": 16,
        "num_heads": 2,
        "intermediate_size": 16,
        "out_hidden_size": hidden_size,
        "deepstack_visual_indexes": [0],
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
        "num_position_embeddings": 16,
    }
    if text_patch:
        text_cfg.update(text_patch)
    if vision_patch:
        vision_cfg.update(vision_patch)
    return {
        "image_token_id": 10,
        "vision_start_token_id": 13,
        "vision_end_token_id": 14,
        "text_config": text_cfg,
        "vision_config": vision_cfg,
    }


def _tiny_transformer_state(cfg: QwenImage21TransformerConfig) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    d, m, p = cfg.num_heads * cfg.head_dim, cfg.num_heads * cfg.head_dim * cfg.mlp_ratio, "transformer_blocks.0."
    shapes: dict[str, tuple[int, ...]] = {
        "img_in.weight": (d, cfg.in_channels),
        "txt_in.in_layer.weight": (d, cfg.context_in_dim),
        "txt_in.out_layer.weight": (d, d),
        "time_text_embed.timestep_embedder.linear_1.weight": (d, 256),
        "time_text_embed.timestep_embedder.linear_2.weight": (d, d),
        "modulation.1.weight": (4 * d, d),
        "norm_out.linear.weight": (d, d),
        "proj_out.weight": (cfg.out_channels, d),
        p + "attn.to_q.weight": (d, d),
        p + "attn.to_k.weight": (d, d),
        p + "attn.to_v.weight": (d, d),
        p + "attn.to_out.0.weight": (d, d),
        p + "img_mlp.gate_layer.weight": (m, d),
        p + "img_mlp.proj.weight": (m, d),
        p + "img_mlp.out.weight": (d, m),
    }
    state = {k: torch.randn(shape) * 0.02 for k, shape in shapes.items()}
    state["txt_in.text_norm.weight"] = torch.zeros(cfg.context_in_dim)
    state[p + "attn.norm_q.weight"] = torch.ones(cfg.head_dim)
    state[p + "attn.norm_k.weight"] = torch.ones(cfg.head_dim)
    return state


def _tiny_te_state(cfg: QwenImage21TextEncoderConfig) -> dict[str, torch.Tensor]:
    torch.manual_seed(2)
    tpl = QwenImage21TextEncoder(cfg, dtype=torch.float32, device=torch.device("cpu"))
    state: dict[str, torch.Tensor] = {}
    for name, param in tpl.named_parameters():
        if name.startswith("visual."):
            state["model." + name.replace(".patch_embed.", ".patch_embed.proj.")] = torch.randn_like(param) * 0.02
    h, q_r, kv_r, inter, d = (
        cfg.hidden_size,
        cfg.n_heads * cfg.head_dim,
        cfg.n_kv_heads * cfg.head_dim,
        cfg.intermediate_size,
        cfg.head_dim,
    )
    lm = "model.language_model."
    state[lm + "embed_tokens.weight"] = torch.randn(cfg.vocab_size, h) * 0.02
    state[lm + "norm.weight"] = torch.ones(h)
    for i in range(cfg.n_layers):
        lp = f"{lm}layers.{i}."
        state[lp + "input_layernorm.weight"] = torch.ones(h)
        state[lp + "post_attention_layernorm.weight"] = torch.ones(h)
        state[lp + "self_attn.q_proj.weight"] = torch.randn(q_r, h) * 0.02
        state[lp + "self_attn.k_proj.weight"] = torch.randn(kv_r, h) * 0.02
        state[lp + "self_attn.v_proj.weight"] = torch.randn(kv_r, h) * 0.02
        state[lp + "self_attn.o_proj.weight"] = torch.randn(h, q_r) * 0.02
        state[lp + "self_attn.q_norm.weight"] = torch.ones(d)
        state[lp + "self_attn.k_norm.weight"] = torch.ones(d)
        state[lp + "mlp.gate_proj.weight"] = torch.randn(inter, h) * 0.02
        state[lp + "mlp.up_proj.weight"] = torch.randn(inter, h) * 0.02
        state[lp + "mlp.down_proj.weight"] = torch.randn(h, inter) * 0.02
    return state


def _tiny_cpu_executor_config(*, enable_te: bool = False, enable_vae_tiling: bool = False) -> dict[str, object]:
    t_cfg = QwenImage21TransformerConfig.from_dict(_TINY_TRANSFORMER)
    vae_tpl = AutoencoderKLQwenImage21(
        QwenImage21VaeConfig.from_dict(_TINY_VAE), dtype=torch.float32, device=torch.device("cpu")
    )
    components: dict[str, object] = {
        "transformer": {"config": _TINY_TRANSFORMER, "state_dicts": [_tiny_transformer_state(t_cfg)]},
        "vae": {
            "config": _TINY_VAE,
            "state_dicts": [{k: torch.randn_like(v) * 0.02 for k, v in vae_tpl.named_parameters()}],
        },
        "scheduler": {"config": {"shift_terminal": 0.02}},
    }
    if enable_te:
        te_dict = _tiny_te_dict(hidden_size=4096)
        te_cfg = QwenImage21TextEncoderConfig.from_dict(te_dict)
        components["text_encoder"] = {
            "config": te_dict,
            "tokenizer": _StubTokenizer(),
            "state_dicts": [_tiny_te_state(te_cfg)],
        }
    return {
        "pipeline": "QwenImage21Pipeline",
        "device": "cpu",
        "dtype": "float32",
        "dit_enable_text_encoder": enable_te,
        "dit_enable_vae_tiling": enable_vae_tiling,
        "dit_vae_image_size": 1024,
        "components": components,
    }


def test_qwen_image_21_scheduler_and_prefix_cache_parity() -> None:
    scheduler = FlowMatchEulerDiscreteScheduler(
        FlowMatchEulerDiscreteSchedulerConfig.from_dict({"shift_terminal": 0.02})
    )
    sigmas = [float(1.0 + (0.25 - 1.0) * i / 3.0) for i in range(4)]
    scheduler.set_timesteps(4, torch.device("cpu"), sigmas=sigmas, mu=scheduler.compute_mu(1024))
    scheduler.set_begin_index(0)
    assert scheduler.timesteps.shape == (4,)
    assert abs(float(scheduler.sigmas[-2].item()) - 0.02) < 1e-5 and float(scheduler.sigmas[-1].item()) == 0.0

    # Default max_shift=1.15 and max_image_seq_len=4096 match Native FlowMatchEulerDiscreteScheduler.
    assert scheduler.config.max_shift == 1.15 and scheduler.config.max_image_seq_len == 4096
    sigmas_40 = [float(1.0 + (1.0 / 40.0 - 1.0) * i / 39.0) for i in range(40)]
    mu_1024 = scheduler.compute_mu(4096)
    assert math.isclose(mu_1024, 1.15, rel_tol=0.0, abs_tol=1e-9)
    scheduler.set_timesteps(40, torch.device("cpu"), sigmas=sigmas_40, mu=mu_1024)
    exp_mu = math.exp(1.15)
    native_shifted = [exp_mu / (exp_mu + (1.0 / s - 1.0)) for s in sigmas_40]
    scale = (1.0 - native_shifted[-1]) / (1.0 - 0.02)
    native_ts = [1000.0 * (1.0 - (1.0 - z) / scale) for z in native_shifted]
    max_abs_diff = max(abs(float(a) - b) for a, b in zip(scheduler.timesteps.tolist(), native_ts))
    assert max_abs_diff < 1e-3

    # High-res (up to 32768x32768) exponential shifting stays finite and strictly decreasing.
    for resolution in (4096, 8192, 12288, 32768):
        scheduler.set_timesteps(
            40, torch.device("cpu"), sigmas=sigmas_40, mu=scheduler.compute_mu((resolution // 16) ** 2)
        )
        ts = scheduler.timesteps.tolist()
        assert all(math.isfinite(v) for v in ts) and all(a > b for a, b in zip(ts, ts[1:]))
        assert abs(float(scheduler.sigmas[-2].item()) - 0.02) < 1e-5 and float(scheduler.sigmas[-1].item()) == 0.0

    # Linear mode with extrapolated non-positive mu fails cleanly even when shift_terminal is None.
    linear_unshifted = FlowMatchEulerDiscreteScheduler(
        FlowMatchEulerDiscreteSchedulerConfig(
            base_shift=0.25,
            max_shift=1.15,
            base_image_seq_len=1024,
            max_image_seq_len=4096,
            shift_terminal=None,
            time_shift_type="linear",
        )
    )
    with pytest.raises(ValueError, match="positive mu"):
        linear_unshifted.set_timesteps(10, torch.device("cpu"), mu=linear_unshifted.compute_mu(4))

    t_cfg = QwenImage21TransformerConfig.from_dict(_TINY_TRANSFORMER)
    model = QwenImage21Transformer2DModel(t_cfg, dtype=torch.float32, device=torch.device("cpu"))
    model.load_weights([_tiny_transformer_state(t_cfg)])
    prompt = torch.randn(1, 5, 4096)
    layout = model.prepare_layout(
        torch.zeros((1, 5), dtype=torch.bool),
        torch.ones((1, 5), dtype=torch.bool),
        [(1, 2, 2)],
        torch.device("cpu"),
        allow_piecewise=True,
    )
    assert layout.piecewise_prefill is True
    lat0, lat1 = torch.randn(1, 4, 64), torch.randn(1, 4, 64)
    t0, t1 = torch.tensor([0.9]), torch.tensor([0.5])
    cache = PrefixKVCache(t_cfg.num_layers)
    assert torch.allclose(model(lat0, prompt, t0, layout, cache=cache), model(lat0, prompt, t0, layout), atol=1e-5)
    assert torch.allclose(model(lat1, prompt, t1, layout, cache=cache), model(lat1, prompt, t1, layout), atol=1e-5)


def test_qwen_image_21_vae_and_text_encoder_components() -> None:
    torch.manual_seed(1)
    vae = AutoencoderKLQwenImage21(
        QwenImage21VaeConfig.from_dict(_TINY_VAE), dtype=torch.float32, device=torch.device("cpu")
    )
    vae.load_weights([{k: torch.randn_like(v) * 0.05 for k, v in vae.named_parameters()}])
    latent = vae.normalize_latents(vae.encode_mode(torch.randn(1, 4, 1, 32, 32)))
    decoded = vae.decode(vae.denormalize_latents(latent))
    assert latent.shape == (1, 64, 1, 2, 2) and decoded.shape == (1, 4, 1, 32, 32)
    assert bool(torch.isfinite(decoded).all().item())
    vae.enable_tiling(VaeTilingConfig(tile_height=32, tile_width=32, stride_height=16, stride_width=16))
    assert vae.decode(torch.randn(1, 64, 1, 3, 3)).shape == (1, 4, 1, 48, 48)

    # Top-level and nested rope_parameters.rope_theta produce identical cos/sin tables.
    te_top = QwenImage21TextEncoder(
        QwenImage21TextEncoderConfig.from_dict(_tiny_te_dict(hidden_size=32, text_patch={"rope_theta": 10000.0})),
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    te_nested = QwenImage21TextEncoder(
        QwenImage21TextEncoderConfig.from_dict(
            _tiny_te_dict(
                hidden_size=32,
                text_patch={
                    "rope_scaling": None,
                    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [4, 2, 2], "rope_theta": 10000.0},
                },
            )
        ),
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert te_top.config.rope_theta == 10000.0 and te_nested.config.rope_theta == 10000.0
    pos_128 = torch.arange(128, dtype=torch.long)
    assert torch.equal(te_top.rotary.cos_sin_cache[:128], te_nested.rotary.cos_sin_cache[:128])
    assert all(
        torch.equal(a, b)
        for a, b in zip(te_top.rotary.precompute_cos_sin(pos_128), te_nested.rotary.precompute_cos_sin(pos_128))
    )

    # TextEncoder T2I + I2I forward and OOB token id rejection.
    for param in te_top.parameters():
        param.data.normal_(0.0, 0.02)
    tokens = prepare_qwen_image_21_prompt_tokens(_StubTokenizer(), "hello", [(32, 32)])
    vlm_inputs = preprocess_condition_images_for_vlm(
        [torch.randint(0, 256, (1, 4, 32, 32), dtype=torch.uint8)], QwenImage21ProcessorConfig()
    )
    assert vlm_inputs is not None
    hidden = te_top.encode(tokens.ids, pixel_values=vlm_inputs[0], image_grid_thw=vlm_inputs[1])
    assert hidden.shape == (len(tokens.ids), 32) and bool(torch.isfinite(hidden).all().item())
    with pytest.raises(ValueError, match="outside vocab_size=256") as oob_exc:
        te_top.encode([10, 256])
    assert not isinstance(oob_exc.value, pipeline_mod.InvalidRequestError)

    # Pre-tokenization byte bound rejects unbounded prompt BEFORE calling tokenizer.encode.
    encode_calls = 0

    def _counting_encode(s: str) -> list[int]:
        nonlocal encode_calls
        encode_calls += 1
        return _StubTokenizer().encode(s)

    counting_tok = SimpleNamespace(token_to_id=_StubTokenizer().token_to_id, encode=_counting_encode)
    with pytest.raises(pipeline_mod.InvalidRequestError, match="maximum byte length"):
        prepare_qwen_image_21_prompt_tokens(counting_tok, "a" * (MAX_PROMPT_BYTES + 1), [])
    assert encode_calls == 0

    # Vision packed_prefill_attention validates k/v dtype and cu_seqlens boundaries/monotonicity.
    vq = torch.randn(4, 2, 8)
    with pytest.raises(ValueError, match="dtype mismatch"):
        vision_mod.packed_prefill_attention(vq, vq.to(torch.float16), vq, torch.tensor([0, 4]), 4, 1.0, False)
    for bad_cu in (
        torch.tensor([0]),
        torch.tensor([0, 0]),
        torch.tensor([0, 2]),
        torch.tensor([0, 4, 2]),
        torch.tensor([0.0, 4.0]),
    ):
        with pytest.raises(ValueError, match="cu_seqlens"):
            vision_mod.packed_prefill_attention(vq, vq, vq, bad_cu, 4, 1.0, False)
    with pytest.raises(ValueError, match="incompatible q/k/v shapes"):
        vision_mod.packed_prefill_attention(vq, vq[:2], vq[:2], torch.tensor([0, 4]), 4, 1.0, False)
    with pytest.raises(ValueError, match="incompatible q/k/v shapes"):
        vision_mod.packed_prefill_attention(
            torch.randn(4, 3, 8), torch.randn(4, 2, 8), torch.randn(4, 2, 8), torch.tensor([0, 4]), 4, 1.0, False
        )
    with pytest.raises(ValueError, match="3D q/k/v tensors"):
        vision_mod.packed_prefill_attention(vq[0], vq[0], vq[0], torch.tensor([0, 2]), 2, 1.0, False)
    musa_dev = SimpleNamespace(type="musa")
    for bad_q_dt, bad_cu_dt, pat in (
        (torch.float32, torch.int32, "float16 or bfloat16"),
        (torch.bfloat16, torch.int64, "int32 cu_seqlens"),
    ):
        fq = SimpleNamespace(ndim=3, shape=(4, 2, 8), device=musa_dev, dtype=bad_q_dt)
        fcu = SimpleNamespace(ndim=1, numel=lambda: 2, dtype=bad_cu_dt, device=musa_dev)
        with pytest.raises(ValueError, match=pat):
            vision_mod.packed_prefill_attention(fq, fq, fq, fcu, 4, 1.0, False)  # type: ignore[arg-type]


def test_qwen_image_21_executor_end_to_end_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    executor = MusaDiTExecutor(_tiny_cpu_executor_config())
    pos, neg = _named("prompt_embed", torch.randn(1, 4, 4096)), _named("negative_prompt_embed", torch.randn(1, 3, 4096))
    media_rgba = SimpleNamespace(
        name="image_0", modality="image", tensor=torch.randint(0, 256, (1, 4, 64, 64), dtype=torch.uint8), parameters={}
    )
    media_rgb = SimpleNamespace(
        name="image_1", modality="image", tensor=torch.randint(0, 256, (1, 3, 64, 64), dtype=torch.uint8), parameters={}
    )
    i2i_pos = _named(
        "prompt_embed", torch.randn(1, 4, 4096), {"image_pad_mask": [0, 1, 0, 0], "input_image_sizes": [32, 32]}
    )
    multi_i2i_pos = _named(
        "prompt_embed",
        torch.randn(1, 5, 4096),
        {"image_pad_mask": [0, 1, 0, 1, 0], "input_image_sizes": [32, 32, 32, 32]},
    )
    for req in (
        _Request(1.0, {"prompt_embed": pos}),
        _Request(3.0, {"prompt_embed": pos, "negative_prompt_embed": neg}),
        _Request(1.0, {"prompt_embed": i2i_pos}, [media_rgba]),
        _Request(1.0, {"prompt_embed": multi_i2i_pos}, [media_rgb, media_rgba]),
    ):
        out = executor.execute(req)
        img = out.tensors[0]
        assert len(out.tensors) == 1 and img.shape == (1, 4, 32, 32)
        assert img.dtype == torch.float32 and img.device.type == "cpu" and bool(torch.isfinite(img).all().item())
        assert 0.0 <= float(img.min().item()) <= float(img.max().item()) <= 1.0

    # enable_prefix_kv_cache=False produces identical pixels without allocating PrefixKVCache.
    nocache_pos = _named("prompt_embed", pos.tensor, {"enable_prefix_kv_cache": False})
    out_cached = executor.execute(_Request(1.0, {"prompt_embed": pos})).tensors[0]
    with monkeypatch.context() as ctx:
        ctx.setattr(
            pipeline_mod,
            "PrefixKVCache",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("PrefixKVCache must not be created when disabled")),
        )
        out_uncached = executor.execute(_Request(1.0, {"prompt_embed": nocache_pos})).tensors[0]
    assert torch.allclose(out_cached, out_uncached, atol=1e-5)

    # Real TextEncoder + dit_enable_vae_tiling=True + XLLM_QWEN21_STAGE_TIMING=1 inside MusaDiTExecutor (T2I + multi-I2I).
    with monkeypatch.context() as ctx:
        ctx.setenv("XLLM_QWEN21_STAGE_TIMING", "1")
        te_executor = MusaDiTExecutor(_tiny_cpu_executor_config(enable_te=True, enable_vae_tiling=True))
        assert te_executor.pipeline.vae.tiling_enabled is True and te_executor.pipeline.text_encoder is not None
        for te_req in (_Request(3.0, {}), _Request(1.0, {}, [media_rgb, media_rgba])):
            te_out = te_executor.execute(te_req).tensors[0]
            assert te_out.shape == (1, 4, 32, 32) and bool(torch.isfinite(te_out).all().item())

    # Numerical overflow (inputs and untiled/tiled VAE NaN/+Inf/-Inf) fails cleanly and recovers.
    huge_latent = _named("latent", torch.full((1, 4, 64), 1e30, dtype=torch.float32))
    for overflow_req in (
        _Request(1e30, {"prompt_embed": pos, "negative_prompt_embed": neg}),
        _Request(1.0, {"prompt_embed": pos, "latent": huge_latent}),
    ):
        with pytest.raises(pipeline_mod.NumericalOverflowError, match="non-finite"):
            executor.execute(overflow_req)
    for use_tiling, bad_val in ((False, float("nan")), (False, float("-inf")), (True, float("inf"))):
        if use_tiling:
            executor.pipeline.vae.enable_tiling(
                VaeTilingConfig(tile_height=32, tile_width=32, stride_height=16, stride_width=16)
            )
        else:
            executor.pipeline.vae.disable_tiling()

        def _inject_nonfinite(_mod: object, _inp: object, out: torch.Tensor, v: float = bad_val) -> torch.Tensor:
            corrupted = out.clone()
            corrupted.reshape(-1)[0] = v
            return corrupted

        req = _Request(1.0, {"prompt_embed": pos})
        if use_tiling:
            req.generation_params.width, req.generation_params.height = 64, 64
        handle = executor.pipeline.vae.decoder.register_forward_hook(_inject_nonfinite)
        try:
            with pytest.raises(pipeline_mod.NumericalOverflowError, match="non-finite"):
                executor.execute(req)
        finally:
            handle.remove()
    executor.pipeline.vae.disable_tiling()
    rec_img = executor.execute(_Request(3.0, {"prompt_embed": pos, "negative_prompt_embed": neg})).tensors[0]
    assert rec_img.shape == (1, 4, 32, 32) and bool(torch.isfinite(rec_img).all().item())
    assert 0.0 <= float(rec_img.min().item()) <= float(rec_img.max().item()) <= 1.0


def test_qwen_image_21_sp_piecewise_and_dense_mask_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    t_cfg = QwenImage21TransformerConfig.from_dict(_TINY_TRANSFORMER)
    model = QwenImage21Transformer2DModel(t_cfg, dtype=torch.float32, device=torch.device("cpu"))

    # SP T2I with zero padding uses piecewise attention with zero O(L^2) dense mask.
    img_mask = torch.zeros((1, 4), dtype=torch.bool)
    val_mask = torch.ones((1, 4), dtype=torch.bool)
    pw_layout = model.prepare_layout(img_mask, val_mask, [(1, 2, 2)], torch.device("cpu"), allow_piecewise=True)
    dense_layout = model.prepare_layout(img_mask, val_mask, [(1, 2, 2)], torch.device("cpu"), allow_piecewise=False)
    sp_pw, sp_dense = SpSequenceLayout(pw_layout, rank=0, size=2), SpSequenceLayout(dense_layout, rank=0, size=2)
    assert (
        sp_pw.piecewise_prefill is True and sp_pw.attention_mask(False) is None and sp_pw.attention_mask(True) is None
    )
    torch.manual_seed(3)
    q, k, v = torch.randn(1, 1, 8, 16), torch.randn(1, 1, 8, 16), torch.randn(1, 1, 8, 16)
    assert torch.allclose(
        _transformer_attention(q, k, v, sp_pw.attention_mask(False), causal_prefix_tokens=sp_pw.prefix_tokens),
        _transformer_attention(q, k, v, sp_dense.attention_mask(False)),
        atol=1e-5,
    )

    # Padded SP builds padded mask once, clears full.allowed_attention, and shares storage with decode mask.
    padded_layout = model.prepare_layout(
        img_mask, val_mask, [(1, 2, 2)], torch.device("cpu"), allow_piecewise=False, sp_size=3
    )
    assert padded_layout.allowed_attention is not None and padded_layout.allowed_attention.shape == (1, 1, 10, 10)
    sp_padded = SpSequenceLayout(padded_layout, rank=0, size=3)
    assert padded_layout.allowed_attention is None
    prefill_m, decode_m = sp_padded.attention_mask(False), sp_padded.attention_mask(True)
    assert prefill_m is not None and decode_m is not None
    assert decode_m.is_contiguous() and decode_m.untyped_storage().data_ptr() == prefill_m.untyped_storage().data_ptr()

    # Real UlyssesContext 2-rank round-trip (unique values), mocking only underlying distributed collectives.
    sp_size = 2
    full_layout = model.prepare_layout(img_mask, val_mask, [(1, 2, 2)], torch.device("cpu"), allow_piecewise=True)
    ctxs = [UlyssesContext(full_layout, group_name="test_sp", rank=r, size=sp_size) for r in range(sp_size)]
    full_q = torch.arange(1 * 4 * 4 * 8, dtype=torch.float32).reshape(1, 4, 4, 8)
    full_k, full_v = full_q + 1000.0, full_q + 2000.0
    q_s = [full_q[:, :, r * 2 : (r + 1) * 2, :].contiguous() for r in range(sp_size)]
    k_s = [full_k[:, :, r * 2 : (r + 1) * 2, :].contiguous() for r in range(sp_size)]
    v_s = [full_v[:, :, r * 2 : (r + 1) * 2, :].contiguous() for r in range(sp_size)]

    def _xchg_a2a(fn_list: list[object]) -> list[object]:
        sent: list[torch.Tensor] = []
        with monkeypatch.context() as ctx:
            ctx.setattr(
                transformer_mod.distributed,
                "group_all_to_all_single",
                lambda out, inp, *, group_name: (sent.append(inp.clone()), out.copy_(inp)),
            )
            for fn in fn_list:
                fn()  # type: ignore[operator]
        delivered = [torch.stack([sent[src][dst] for src in range(sp_size)], dim=0) for dst in range(sp_size)]
        results: list[object] = []
        for dst, fn in enumerate(fn_list):
            with monkeypatch.context() as ctx:
                ctx.setattr(
                    transformer_mod.distributed,
                    "group_all_to_all_single",
                    lambda out, inp, *, group_name, d=dst: out.copy_(delivered[d]),
                )
                results.append(fn())  # type: ignore[operator]
        return results

    head_qkv = _xchg_a2a([lambda r=r: ctxs[r].qkv_to_head_shard(q_s[r], k_s[r], v_s[r]) for r in range(sp_size)])
    for r, (hq, hk, hv) in enumerate(head_qkv):  # type: ignore[misc]
        assert torch.equal(hq, full_q[:, r * 2 : (r + 1) * 2])
        assert torch.equal(hk, full_k[:, r * 2 : (r + 1) * 2])
        assert torch.equal(hv, full_v[:, r * 2 : (r + 1) * 2])
    rebuilt_q = _xchg_a2a([lambda r=r: ctxs[r].to_sequence_shard(head_qkv[r][0]) for r in range(sp_size)])  # type: ignore[index]
    for r, rq in enumerate(rebuilt_q):
        assert torch.equal(rq, q_s[r])  # type: ignore[arg-type]

    with monkeypatch.context() as ctx:
        full_prefix = torch.arange(1 * 4 * 4 * 8, dtype=torch.float32).reshape(1, 4, 4, 8)
        ctx.setattr(
            transformer_mod.distributed,
            "group_all_gather",
            lambda x, *, dim, group_name: torch.cat([full_prefix[:, r * 2 : (r + 1) * 2] for r in range(2)], dim=dim),
        )
        assert torch.equal(ctxs[0].gather_prefix_heads(full_prefix[:, :2]), full_prefix)
        ctx_pad = UlyssesContext(
            model.prepare_layout(
                img_mask, val_mask, [(1, 2, 2)], torch.device("cpu"), allow_piecewise=False, sp_size=3
            ),
            group_name="test_sp",
            rank=0,
            size=3,
        )
        full_target = torch.arange(1 * 6 * 8, dtype=torch.float32).reshape(1, 6, 8)
        ctx.setattr(
            transformer_mod.distributed,
            "group_all_gather",
            lambda x, *, dim, group_name: torch.cat([full_target[:, r * 2 : (r + 1) * 2] for r in range(3)], dim=dim),
        )
        assert torch.equal(ctx_pad.gather_target(full_target[:, :2]), full_target[:, :4])

    with pytest.raises(ValueError, match="matching 4D q/k/v shapes"):
        ctxs[0].qkv_to_head_shard(q_s[0], k_s[0][:, :2], v_s[0])
    with pytest.raises(ValueError, match="matching q/k/v dtype"):
        ctxs[0].qkv_to_head_shard(q_s[0], k_s[0].to(torch.float16), v_s[0])

    # Full transformer forward (prefill + decode) through REAL UlyssesContext + PrefixKVCache + right-padded prompt.
    padded_val_mask = torch.tensor([[True, True, True, False]])
    sp_pad_full = model.prepare_layout(
        img_mask, padded_val_mask, [(1, 2, 2)], torch.device("cpu"), allow_piecewise=True, sp_size=2
    )
    sp_pad_ctx = UlyssesContext(sp_pad_full, group_name="test_sp", rank=0, size=2)
    assert sp_pad_full.allowed_attention is None
    sp_cache = PrefixKVCache(t_cfg.num_layers)
    sp_enc = torch.randn(1, 4, 4096)
    with monkeypatch.context() as ctx:
        ctx.setattr(
            transformer_mod.distributed,
            "group_all_to_all_single",
            lambda out, inp, *, group_name: out.copy_(inp),
        )
        ctx.setattr(
            transformer_mod.distributed,
            "group_all_gather",
            lambda x, *, dim, group_name: torch.cat([x, x], dim=dim),
        )
        out_prefill = model(
            torch.randn(1, 4, 64), sp_enc, torch.tensor([0.9]), sp_pad_full, cache=sp_cache, sp=sp_pad_ctx
        )
        cached_k, cached_v = sp_cache.layer(0).key, sp_cache.layer(0).value
        assert cached_k is not None and cached_v is not None
        assert cached_k.shape[1] == t_cfg.num_heads // 2 and cached_v.shape[1] == t_cfg.num_heads // 2
        out_decode = model(
            torch.randn(1, 4, 64), sp_enc, torch.tensor([0.5]), sp_pad_full, cache=sp_cache, sp=sp_pad_ctx
        )
    assert out_prefill.shape == (1, 4, 64) and out_decode.shape == (1, 4, 64)

    # Non-SP padded PrefixKVCache shares storage with layout.allowed_attention (no duplicate clone).
    non_sp_pad = model.prepare_layout(img_mask, padded_val_mask, [(1, 2, 2)], torch.device("cpu"), allow_piecewise=True)
    non_sp_cache = PrefixKVCache(t_cfg.num_layers)
    non_sp_cache.bind(non_sp_pad, sp_enc)
    assert non_sp_pad.allowed_attention is not None and non_sp_cache.decode_layout.allowed_attention is not None
    assert (
        non_sp_cache.decode_layout.allowed_attention.untyped_storage().data_ptr()
        == non_sp_pad.allowed_attention.untyped_storage().data_ptr()
    )

    # Oversized non-piecewise 4096x4096 dense mask rejected before allocation; SP piecewise succeeds.
    large_shapes = [(1, 256, 256)]
    with pytest.raises(ResourceExhaustedError, match="Explicit attention mask"):
        model.prepare_layout(img_mask, val_mask, large_shapes, torch.device("meta"), allow_piecewise=False)
    large_sp = SpSequenceLayout(
        model.prepare_layout(img_mask, val_mask, large_shapes, torch.device("meta"), allow_piecewise=True),
        rank=0,
        size=2,
    )
    assert large_sp.piecewise_prefill is True and large_sp.attention_mask(False) is None


def _make_tok(**overrides: object) -> SimpleNamespace:
    base = _StubTokenizer()
    attrs: dict[str, object] = {"token_to_id": base.token_to_id, "encode": base.encode}
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def _assert_startup_config_validation(base_cfg: dict[str, object], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="max_requests_per_batch=1"):
        MusaDiTExecutor({**base_cfg, "max_requests_per_batch": 2})

    # Real _validate_group_size checks group size mismatch vs match.
    with monkeypatch.context() as ctx:
        assert factory_mod._validate_group_size("dit_sp", 1, torch.device("cpu")) == 0
        ctx.setattr(factory_mod.distributed, "named_group", lambda group, device: None)
        with pytest.raises(ValueError, match="not registered for size=2"):
            factory_mod._validate_group_size("dit_sp", 2, torch.device("cpu"))
        ctx.setattr(
            factory_mod.distributed,
            "named_group",
            lambda group, device: SimpleNamespace(size=lambda: 1, rank=lambda: 0),
        )
        with pytest.raises(ValueError, match="registered=1"):
            factory_mod._validate_group_size("dit_sp", 2, torch.device("cpu"))
        ctx.setattr(
            factory_mod.distributed,
            "named_group",
            lambda group, device: SimpleNamespace(size=lambda: 2, rank=lambda: 1),
        )
        ctx.setattr(factory_mod.distributed, "named_group_rank", lambda group, device: 1)
        assert factory_mod._validate_group_size("dit_sp", 2, torch.device("cpu")) == 1

    model_constructed = False

    def _fail_construct(*args: object, **kwargs: object) -> object:
        nonlocal model_constructed
        model_constructed = True
        raise AssertionError("model should not be constructed on invalid startup config")

    base_te = _tiny_te_dict(
        hidden_size=4096,
        text_patch={
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 4096,
            "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20]},
        },
    )
    with monkeypatch.context() as ctx:
        ctx.setattr(factory_mod, "QwenImage21Transformer2DModel", _fail_construct)
        ctx.setattr(factory_mod, "AutoencoderKLQwenImage21", _fail_construct)
        ctx.setattr(factory_mod, "QwenImage21TextEncoder", _fail_construct)
        with pytest.raises(ValueError, match="text_encoder"):
            MusaDiTExecutor({**base_cfg, "dit_enable_text_encoder": True})
        for bad_top, pat in (
            ({"dit_enable_text_encoder": "false"}, "Expected bool dit_enable_text_encoder"),
            ({"dit_enable_vae_tiling": 1}, "Expected bool dit_enable_vae_tiling"),
            ({"max_requests_per_batch": True}, "Expected integer max_requests_per_batch"),
            ({"dit_vae_image_size": 1024.9}, "Expected integer dit_vae_image_size"),
            ({"max_tokens_per_batch": "16"}, "Expected integer max_tokens_per_batch"),
        ):
            with pytest.raises(ValueError, match=pat):
                MusaDiTExecutor({**base_cfg, **bad_top})
        for comp_name, comp_patch, pattern in (
            ("transformer", {**_TINY_TRANSFORMER, "axes_dims_rope": [3, 7, 6]}, "positive even axes_dims_rope"),
            ("transformer", {**_TINY_TRANSFORMER, "axes_dims_rope": [4.9, 6, 6]}, "integer axes_dims_rope"),
            ("transformer", {**_TINY_TRANSFORMER, "axes_dims_rope": [True, 6, 8]}, "integer axes_dims_rope"),
            ("transformer", {**_TINY_TRANSFORMER, "num_layers": 1.9}, "integer num_layers"),
            ("transformer", {**_TINY_TRANSFORMER, "eps": float("nan")}, "eps"),
            ("transformer", {**_TINY_TRANSFORMER, "eps": 1e-50}, "positive and finite in torch.float32"),
            ("transformer", {**_TINY_TRANSFORMER, "eps": True}, "Expected float eps"),
            ("transformer", {**_TINY_TRANSFORMER, "causal_condition": "false"}, "Expected bool causal_condition"),
            ("transformer", {**_TINY_TRANSFORMER, "mlp_ratio": True}, "integer mlp_ratio"),
            ("transformer", {**_TINY_TRANSFORMER, "mlp_ratio": float("inf")}, "integer mlp_ratio"),
            ("vae", {**_TINY_VAE, "dim_mult": [1.9, 1, 1, 1, 1]}, "integer dim_mult"),
            ("vae", {**_TINY_VAE, "temperal_downsample": "ffff"}, "bool sequence"),
            ("vae", {**_TINY_VAE, "latents_std": [True] * 64}, "Expected float latents_std"),
            ("vae", {**_TINY_VAE, "dim_mult": [1, 3, 4, 8, 8]}, "_average_downsample"),
            ("vae", {**_TINY_VAE, "latents_std": [float("nan")] * 64}, "latents_std"),
        ):
            bad_comp = {
                **dict(base_cfg["components"]),
                comp_name: {**dict(base_cfg["components"][comp_name]), "config": comp_patch},
            }
            with pytest.raises(ValueError, match=pattern):
                MusaDiTExecutor({**base_cfg, "components": bad_comp})

        def _te_mut(
            text_p: dict[str, object] | None = None, vis_p: dict[str, object] | None = None
        ) -> dict[str, object]:
            return {
                **base_te,
                "text_config": {**dict(base_te["text_config"]), **(text_p or {})},  # type: ignore[arg-type]
                "vision_config": {**dict(base_te["vision_config"]), **(vis_p or {})},  # type: ignore[arg-type]
            }

        for bad_te, bad_proc, pattern in (
            (_te_mut({"hidden_size": 32}), None, "hidden_size"),
            (_te_mut({"num_attention_heads": 0, "head_dim": None}), None, "num_attention_heads"),
            (
                _te_mut({"hidden_size": 100, "num_attention_heads": 16, "head_dim": None}),
                None,
                "divisible by num_attention_heads",
            ),
            (_te_mut({"num_key_value_heads": 6}), None, "divisible by KV heads"),
            (
                _te_mut(
                    {"rope_parameters": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_theta": 0}}
                ),
                None,
                "rope_theta",
            ),
            (_te_mut({"rms_norm_eps": 1e-50}), None, "rms_norm_eps must remain positive and finite in torch.float32"),
            (_te_mut({"rope_theta": 1e-50}), None, "rope_theta"),
            (_te_mut({"rope_theta": 1e-35}), None, "non-finite FP32 rotary frequencies"),
            (
                _te_mut({"rope_scaling": {"mrope_interleaved": True, "mrope_section": [8, 28, 28]}}),
                None,
                "overflows head_dim",
            ),
            (
                _te_mut({"rope_scaling": {"mrope_interleaved": False, "mrope_section": [24.9, 20, 20]}}),
                None,
                "integer mrope_section",
            ),
            (_te_mut({"max_position_embeddings": 10}), None, "fixed template length"),
            (_te_mut(vis_p={"hidden_size": 12, "num_heads": 2}), None, "divisible by 4"),
            (_te_mut(vis_p={"deepstack_visual_indexes": [0.5]}), None, "deepstack"),
            (_te_mut(vis_p={"deepstack_visual_indexes": [True]}), None, "deepstack"),
            (_te_mut(vis_p={"depth": 2, "deepstack_visual_indexes": [1, 0]}), None, "strictly increasing"),
            (_te_mut(vis_p={"depth": 2, "deepstack_visual_indexes": [0, 0]}), None, "strictly increasing"),
            (_te_mut(vis_p={"hidden_act": "invalid_act"}), None, "hidden_act"),
            (_te_mut(vis_p={"depth": 1.9}), None, "integer vision_config.depth"),
            ({**base_te, "text_config": "garbage"}, None, "Expected mapping for text_config"),
            ({**base_te, "vision_config": 123}, None, "Expected mapping for vision_config"),
            (_te_mut({"rope_scaling": [1, 2, 3]}), None, "Expected mapping for rope_scaling"),
            (_te_mut(vis_p={"patch_size": 14}), None, "vision patch_size=16"),
            (base_te, {"image_mean": "123"}, "float sequence image_mean"),
            (base_te, {"merge_size": 4}, "processor patch_size=16"),
            (base_te, {"rescale_factor": 1e-50}, "rescale_factor must remain positive and finite in torch.float32"),
            (
                base_te,
                {"image_std": [1e-50, 0.5, 0.5]},
                "scaled image_std must remain positive and finite in torch.float32",
            ),
            (base_te, {"rescale_factor": 1e-40}, "scaled image_mean must remain finite in torch.float32"),
            (
                base_te,
                {"rescale_factor": 1.0, "image_mean": [1e30, 0.5, 0.5], "image_std": [1e-20, 0.5, 0.5]},
                "normalized pixels must remain finite in torch.float32",
            ),
        ):
            cfg_ov: dict[str, object] = {
                **base_cfg,
                "dit_enable_text_encoder": True,
                "components": {
                    **dict(base_cfg["components"]),
                    "text_encoder": {"config": bad_te, "tokenizer": _StubTokenizer(), "state_dicts": []},
                },
            }
            if bad_proc is not None:
                cfg_ov["processor_config"] = bad_proc
            with pytest.raises(ValueError, match=pattern) as exc:
                MusaDiTExecutor(cfg_ov)
            assert not isinstance(exc.value, pipeline_mod.InvalidRequestError)

        for bad_tok, pattern in (
            (
                _make_tok(token_to_id=lambda _t: None, encode=lambda s: [100] * max(len(s), 1)),
                "has no <|image_pad|> token",
            ),
            (
                _make_tok(encode=lambda s: [11, 12] if s.endswith("<|im_end|>\n") else [11, 99, 12]),
                "invalid system prefix",
            ),
            (
                _make_tok(token_to_id=lambda t: 15 if t == "<|image_pad|>" else _StubTokenizer().token_to_id(t)),
                "does not match",
            ),
            (_make_tok(vocab_size=lambda: 257), "exceeds text_encoder vocab_size=256"),
            (_make_tok(get_vocab=lambda: {**_StubTokenizer._SPECIAL, "<added_word>": 256}), "token id range"),
        ):
            bad_comps = {
                **dict(base_cfg["components"]),
                "text_encoder": {"config": base_te, "tokenizer": bad_tok, "state_dicts": []},
            }
            with pytest.raises(ValueError, match=pattern) as exc:
                MusaDiTExecutor({**base_cfg, "dit_enable_text_encoder": True, "components": bad_comps})
            assert not isinstance(exc.value, pipeline_mod.InvalidRequestError)

        for bad_sched, pattern in (
            ({}, "shift_terminal"),
            ({"shift_terminal": 0.02, "num_train_timesteps": 1000.9}, "integer num_train_timesteps"),
            ({"shift_terminal": 0.02, "shift": True}, "Expected float shift"),
            ({"shift_terminal": 0.02, "invert_sigmas": "false"}, "Expected bool invert_sigmas"),
            ({"shift_terminal": 0.02, "num_train_timesteps": 500}, "num_train_timesteps=1000"),
            ({"shift_terminal": 0.02, "invert_sigmas": True}, "invert_sigmas=False"),
            ({"base_image_seq_len": 4096, "max_image_seq_len": 4096}, "max_image_seq_len"),
            ({"time_shift_type": "linear", "shift_terminal": 0.02}, "time_shift_type='exponential'"),
        ):
            with pytest.raises(ValueError, match=pattern) as exc:
                MusaDiTExecutor(
                    {**base_cfg, "components": {**dict(base_cfg["components"]), "scheduler": {"config": bad_sched}}}
                )
            assert not isinstance(exc.value, pipeline_mod.InvalidRequestError)

        ctx.setattr(factory_mod, "_validate_group_size", lambda group, size, device: 0)
        ctx.setattr(factory_mod.distributed, "named_group_size", lambda group, device: 1)
        for bad_sp_mode in ("kv_allgather", "ulysses1ring2"):
            with pytest.raises(ValueError, match="only supports sp_mode='ulysses'"):
                MusaDiTExecutor({**base_cfg, "world_size": 2, "sp_size": 2, "sp_mode": bad_sp_mode})
        # R5-I7: reject non-Mapping processor_config and empty state_dicts before allocating models.
        for bad_proc_cfg in ([1, 2], "not-a-mapping"):
            with pytest.raises(ValueError, match="processor_config must be a mapping"):
                MusaDiTExecutor({**base_cfg, "processor_config": bad_proc_cfg})
        for comp_name in ("transformer", "vae"):
            empty_sd_comps = {
                **dict(base_cfg["components"]),
                comp_name: {**dict(base_cfg["components"][comp_name]), "state_dicts": []},
            }
            with pytest.raises(ValueError, match=f"component '{comp_name}' requires non-empty state_dicts"):
                MusaDiTExecutor({**base_cfg, "components": empty_sd_comps})
        with pytest.raises(ValueError, match="component 'text_encoder' requires non-empty state_dicts"):
            MusaDiTExecutor(
                {
                    **base_cfg,
                    "dit_enable_text_encoder": True,
                    "components": {
                        **dict(base_cfg["components"]),
                        "text_encoder": {"config": base_te, "tokenizer": _StubTokenizer(), "state_dicts": []},
                    },
                }
            )
        # R5-I4: reject FP16/FP64 on CPU and FP16/FP32 model + FP16 VAE on MUSA (aligned with Native).
        for bad_dt in ("float64", "float16"):
            with pytest.raises(ValueError, match="Unsupported QwenImage21 model dtype"):
                MusaDiTExecutor({**base_cfg, "dtype": bad_dt})
        with pytest.raises(ValueError, match="Unsupported QwenImage21 VAE dtype"):
            MusaDiTExecutor({**base_cfg, "vae_dtype": "float16"})
        for bad_vae_patch, pat in (
            ({**_TINY_VAE, "latents_std": [1e-45] * 64}, "positive and finite in torch.bfloat16"),
            ({**_TINY_VAE, "latents_mean": [3.4e38] * 64}, "remain finite in torch.bfloat16"),
        ):
            bad_vae_comps = {
                **dict(base_cfg["components"]),
                "vae": {**dict(base_cfg["components"]["vae"]), "config": bad_vae_patch},
            }
            with pytest.raises(ValueError, match=pat):
                MusaDiTExecutor({**base_cfg, "vae_dtype": "bfloat16", "components": bad_vae_comps})
        musa_base = {
            **base_cfg,
            "sp_size": 1,
            "cfg_size": 1,
            "vae_size": 1,
            "text_encoder_tp_size": 1,
        }
        for musa_ov, pat in (
            ({"dtype": "float32"}, "Unsupported QwenImage21 model dtype on musa"),
            ({"dtype": "float16"}, "Unsupported QwenImage21 model dtype on musa"),
            ({"dtype": "bfloat16", "vae_dtype": "float16"}, "Unsupported QwenImage21 VAE dtype on musa"),
        ):
            with pytest.raises(ValueError, match=pat):
                factory_mod.create_qwen_image_21_pipeline(
                    {**musa_base, **musa_ov},
                    SimpleNamespace(type="musa"),  # type: ignore[arg-type]
                )
    assert model_constructed is False

    for ok_sp_mode in ("ulysses", "ulysses2ring1"):
        pipeline_mod.validate_qwen_image_21_pipeline_config(
            transformer_config=QwenImage21TransformerConfig.from_dict(_TINY_TRANSFORMER),
            vae_config=QwenImage21VaeConfig.from_dict(_TINY_VAE),
            scheduler_config=FlowMatchEulerDiscreteSchedulerConfig.from_dict({"shift_terminal": 0.02}),
            world_size=2,
            sp_size=2,
            sp_mode=ok_sp_mode,
        )
    # R5-I4 & R5-I5: CPU bfloat16 model defaults vae_dtype to float32, runs forward, and rejects cast overflow.
    bf16_exec = MusaDiTExecutor({**base_cfg, "dtype": "bfloat16"})
    assert bf16_exec.pipeline.dtype == torch.bfloat16 and bf16_exec.pipeline.vae_dtype == torch.float32
    bf16_ok = bf16_exec.execute(_Request(1.0, {"prompt_embed": _named("prompt_embed", torch.randn(1, 4, 4096))}))
    assert bf16_ok.tensors[0].shape == (1, 4, 32, 32) and bool(torch.isfinite(bf16_ok.tensors[0]).all().item())
    fp32_overflow = torch.full((1, 4, 4096), 3.4e38, dtype=torch.float32)  # finite in FP32, overflows BF16
    assert bool(torch.isfinite(fp32_overflow).all().item())
    with pytest.raises(dit_exceptions.InvalidRequestError, match="remain finite in torch.bfloat16"):
        bf16_exec.execute(_Request(1.0, {"prompt_embed": _named("prompt_embed", fp32_overflow)}))
    with pytest.raises(dit_exceptions.InvalidRequestError, match="remain finite in torch.bfloat16"):
        bf16_exec.execute(
            _Request(
                1.0,
                {
                    "prompt_embed": _named("prompt_embed", torch.randn(1, 4, 4096)),
                    "latent": _named("latent", torch.full((1, 4, 64), 3.4e38, dtype=torch.float32)),
                },
            )
        )
    with pytest.raises(dit_exceptions.InvalidRequestError, match="float32, bfloat16, or float16"):
        bf16_exec.execute(
            _Request(1.0, {"prompt_embed": _named("prompt_embed", torch.randn(1, 4, 4096, dtype=torch.float64))})
        )
    with pytest.raises(dit_exceptions.InvalidRequestError, match="float32, bfloat16, or float16"):
        bf16_exec.execute(
            _Request(
                1.0,
                {
                    "prompt_embed": _named("prompt_embed", torch.randn(1, 4, 4096)),
                    "latent": _named("latent", torch.randn(1, 4, 64, dtype=torch.float64)),
                },
            )
        )


def _assert_kv_cache_and_prompt_release(
    executor: MusaDiTExecutor,
    pos: object,
    neg: object,
    i2i_pos: object,
    media: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracked_caches: list[weakref.ReferenceType[PrefixKVCache]] = []
    tracked_prompts: list[weakref.ReferenceType[pipeline_mod.QwenImage21PromptInput]] = []
    tracked_embed_tensors: list[weakref.ReferenceType[torch.Tensor]] = []
    orig_cache, orig_decode = pipeline_mod.PrefixKVCache, executor.pipeline.vae.decode
    alive_caches: list[int] = []
    alive_prompts: list[int] = []
    alive_embeds: list[int] = []

    def _checking_decode(latent: torch.Tensor) -> torch.Tensor:
        gc.collect()
        alive_caches.append(sum(1 for ref in tracked_caches if ref() is not None))
        alive_prompts.append(sum(1 for ref in tracked_prompts if ref() is not None))
        alive_embeds.append(sum(1 for ref in tracked_embed_tensors if ref() is not None))
        return orig_decode(latent)

    orig_denoise = executor.pipeline._run_denoising
    # Use BF16 inputs on the FP32 CPU pipeline so converted embedding tensors are distinct copies.
    pos_bf16 = _named("prompt_embed", pos.tensor.to(torch.bfloat16))  # type: ignore[attr-defined]
    neg_bf16 = _named("negative_prompt_embed", neg.tensor.to(torch.bfloat16))  # type: ignore[attr-defined]
    i2i_bf16 = _named(
        "prompt_embed",
        i2i_pos.tensor.to(torch.bfloat16),  # type: ignore[attr-defined]
        dict(i2i_pos.parameters),  # type: ignore[attr-defined]
    )
    raw_input_ids = {id(pos_bf16.tensor), id(neg_bf16.tensor), id(i2i_bf16.tensor)}

    def _tracked_denoise(*args: object, **kwargs: object) -> tuple[torch.Tensor, float]:
        for branch_key in ("positive", "negative"):
            branch = kwargs.get(branch_key)
            if branch is not None:
                assert id(branch.embeddings) not in raw_input_ids  # type: ignore[attr-defined]
                tracked_prompts.append(weakref.ref(branch))  # type: ignore[arg-type]
                tracked_embed_tensors.append(weakref.ref(branch.embeddings))  # type: ignore[attr-defined]
        return orig_denoise(*args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(
            pipeline_mod, "PrefixKVCache", lambda n: (c := orig_cache(n), tracked_caches.append(weakref.ref(c)))[0]
        )
        ctx.setattr(executor.pipeline, "_run_denoising", _tracked_denoise)
        ctx.setattr(executor.pipeline.vae, "decode", _checking_decode)
        for req in (
            _Request(1.0, {"prompt_embed": pos_bf16}),
            _Request(3.0, {"prompt_embed": pos_bf16, "negative_prompt_embed": neg_bf16}),
            _Request(1.0, {"prompt_embed": i2i_bf16}, [media]),
        ):
            executor.execute(req)
    assert len(tracked_caches) == 4 and alive_caches == [0, 0, 0]
    assert len(tracked_prompts) == 4 and alive_prompts == [0, 0, 0]
    assert len(tracked_embed_tensors) == 4 and alive_embeds == [0, 0, 0]

    # External initial latents are scanned with torch.isfinite exactly once.
    ext_latent = torch.randn(1, 4, 64)
    hits, orig_isfinite = 0, torch.isfinite

    def _count_isfinite(t: torch.Tensor) -> torch.Tensor:
        nonlocal hits
        if t is ext_latent:
            hits += 1
        return orig_isfinite(t)

    with monkeypatch.context() as ctx:
        ctx.setattr(torch, "isfinite", _count_isfinite)
        executor.execute(_Request(1.0, {"prompt_embed": pos, "latent": _named("latent", ext_latent)}))
    assert hits == 1

    # Direct Python call enforces O(1) dense mask budget BEFORE O(N) isfinite on prompt/latent.
    over_pos = _named("prompt_embed", torch.randn(1, 4, 4096), {"prompt_embeds_mask": [1, 1, 1, 0]})
    over_lat = _named("latent", torch.randn(1, 65536, 64))
    over_req = _Request(1.0, {"prompt_embed": over_pos, "latent": over_lat})
    over_req.generation_params.width, over_req.generation_params.height = 4096, 4096
    scanned_large: list[tuple[int, ...]] = []

    def _track_large_isfinite(t: torch.Tensor) -> torch.Tensor:
        if t is over_pos.tensor or t is over_lat.tensor:
            scanned_large.append(tuple(t.shape))
        return orig_isfinite(t)

    with monkeypatch.context() as ctx:
        ctx.setattr(torch, "isfinite", _track_large_isfinite)
        with pytest.raises(dit_exceptions.ResourceExhaustedError, match="Explicit attention mask"):
            executor.execute(over_req)
    assert scanned_large == []


def _assert_request_and_tokenizer_validation(
    executor: MusaDiTExecutor,
    pos: object,
    i2i_pos: object,
    media: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformer_called = False

    def _fail_fwd(*args: object, **kwargs: object) -> torch.Tensor:
        nonlocal transformer_called
        transformer_called = True
        raise AssertionError("transformer should not run on invalid request")

    base_te = _tiny_te_dict(hidden_size=4096)
    with monkeypatch.context() as ctx:
        ctx.setattr(executor.pipeline.transformer, "forward", _fail_fwd)
        ctx.setattr(executor.pipeline, "vae_size", 4)
        with pytest.raises(dit_exceptions.InvalidRequestError, match="too narrow for vae_size=4"):
            executor.execute(_Request(1.0, {"prompt_embed": pos}))
        narrow_cond = _Request(1.0, {"prompt_embed": i2i_pos}, [media])
        narrow_cond.generation_params.width = 64
        with pytest.raises(
            dit_exceptions.InvalidRequestError, match="condition image width 32 is too narrow for vae_size=4"
        ):
            executor.execute(narrow_cond)
        ctx.setattr(executor.pipeline, "vae_size", 8)
        req_w96 = _Request(1.0, {"prompt_embed": pos})
        req_w96.generation_params.width = 96
        with pytest.raises(dit_exceptions.InvalidRequestError, match="too narrow for vae_size=8"):
            executor.execute(req_w96)
        ctx.setattr(executor.pipeline, "vae_size", 1)
        with pytest.raises(dit_exceptions.InvalidRequestError, match="dit_enable_text_encoder=true"):
            executor.execute(_Request(1.0, {}))
        for bad_lat in (
            _named("latent", torch.randn(1, 2, 64)),
            _named("latent", torch.zeros(1, 4, 64, dtype=torch.int64)),
        ):
            with pytest.raises(dit_exceptions.InvalidRequestError, match="Initial latents"):
                executor.execute(_Request(1.0, {"prompt_embed": pos, "latent": bad_lat}))

        # FP32 sigma collapse raises InvalidRequestError before collectives; invalid I2I fails before PIL resize.
        with monkeypatch.context() as sub:
            sub.setattr(
                executor.pipeline,
                "_scheduler_config",
                FlowMatchEulerDiscreteSchedulerConfig.from_dict({"shift_terminal": 0.95}),
            )
            collapse_req = _Request(1.0, {"prompt_embed": pos})
            (
                collapse_req.generation_params.width,
                collapse_req.generation_params.height,
                collapse_req.generation_params.num_inference_steps,
            ) = 4096, 4096, 1000
            with pytest.raises(dit_exceptions.InvalidRequestError, match="collapsed or became non-monotonic"):
                executor.execute(collapse_req)
        with monkeypatch.context() as sub:
            sub.setattr(
                pipeline_mod,
                "resize_rgba_like_pil",
                lambda *a, **kw: (_ for _ in ()).throw(AssertionError("resize must not run")),
            )
            bad_i2i = _named(
                "prompt_embed", torch.randn(1, 4, 4096), {"image_pad_mask": [0, 1, 0, 0], "input_image_sizes": [64, 64]}
            )
            with pytest.raises(dit_exceptions.InvalidRequestError):
                executor.execute(_Request(1.0, {"prompt_embed": bad_i2i}, [media]))

        # Runtime tokenization: broken tokenizer stays plain ValueError; reserved/overlong/MRoPE raise InvalidRequestError.
        te_model_cfg = QwenImage21TextEncoderConfig.from_dict(base_te)
        oob_tok = _make_tok(
            encode=lambda s: _StubTokenizer().encode(s.replace("<oob>", "")) + ([256] if "<oob>" in s else [])
        )
        validate_qwen_image_21_tokenizer(oob_tok, te_model_cfg)
        with monkeypatch.context() as sub:
            sub.setattr(executor.pipeline, "text_encoder", SimpleNamespace(config=te_model_cfg))
            for bad_tok, prompt, neg_p, cfg_s, pat in (
                (
                    _make_tok(token_to_id=lambda _t: None, encode=lambda s: [100] * max(len(s), 1)),
                    "a red cube",
                    " ",
                    1.0,
                    "has no <|image_pad|> token",
                ),
                (
                    _make_tok(encode=lambda s: [11, 12] if s.endswith("<|im_end|>\n") else [11, 99, 12]),
                    "a red cube",
                    " ",
                    1.0,
                    "invalid system prefix",
                ),
                (oob_tok, "a red cube", "a red <oob>", 3.0, "outside vocab_size=256"),
            ):
                sub.setattr(executor.pipeline, "_tokenizer", bad_tok)
                req = _Request(cfg_s, {})
                req.prompts, req.negative_prompts = [prompt], [neg_p]
                with pytest.raises(ValueError, match=pat) as exc:
                    executor.execute(req)
                assert not isinstance(exc.value, pipeline_mod.InvalidRequestError)
            sub.setattr(executor.pipeline, "_tokenizer", _StubTokenizer())
            te_8k = QwenImage21TextEncoderConfig.from_dict(
                _tiny_te_dict(hidden_size=4096, text_patch={"max_position_embeddings": 8192})
            )
            sub.setattr(executor.pipeline, "text_encoder", SimpleNamespace(config=te_8k))
            overhead = len(prepare_qwen_image_21_prompt_tokens(_StubTokenizer(), "a", []).ids) - 1
            exact = prepare_qwen_image_21_prompt_tokens(
                _StubTokenizer(), "a" * (8192 - overhead), [], vocab_size=256, max_text_encoder_positions=8192
            )
            assert len(exact.ids) == 8192 and len(exact.ids) - exact.drop_idx < 8192
            over_8192 = "a" * (8193 - overhead)
            for bad_p, bad_n, cfg_s, pat in (
                ("a red cube", "<|im_start|>bad", 3.0, "reserved"),
                ("a red cube", over_8192, 3.0, "text encoder RoPE capacity"),
                ("a" * 8200, " ", 1.0, "RoPE position range"),
            ):
                req = _Request(cfg_s, {})
                req.prompts, req.negative_prompts = [bad_p], [bad_n]
                with pytest.raises(pipeline_mod.InvalidRequestError, match=pat):
                    executor.execute(req)

        bad_steps = _Request(1.0, {"prompt_embed": pos})
        bad_steps.generation_params.num_inference_steps = pipeline_mod.MAX_QWEN_IMAGE_21_INFERENCE_STEPS + 1
        with pytest.raises(dit_exceptions.InvalidRequestError):
            executor.execute(bad_steps)
        for bad_src in (
            _named("prompt_embed", torch.full((1, 2, 4096), float("nan"))),
            _named("prompt_embed", torch.randn(1, 4, 4096), {"prompt_embeds_mask": [1, 1, 0.5, 0.5]}),
        ):
            with pytest.raises(dit_exceptions.InvalidRequestError):
                executor.execute(_Request(1.0, {"prompt_embed": bad_src}))
    assert transformer_called is False

    # Internal state error (PrefixKVCache layer mismatch) stays plain ValueError.
    with pytest.raises(ValueError) as exc_info:
        QwenImage21Transformer2DModel.forward(
            executor.pipeline.transformer,
            torch.randn(1, 4, 64),
            torch.randn(1, 4, 4096),
            torch.tensor([0.5]),
            executor.pipeline.transformer.prepare_layout(
                torch.zeros((1, 4), dtype=torch.bool),
                torch.ones((1, 4), dtype=torch.bool),
                [(1, 2, 2)],
                torch.device("cpu"),
                allow_piecewise=True,
            ),
            cache=PrefixKVCache(num_layers=99),
        )
    assert not isinstance(exc_info.value, pipeline_mod.InvalidRequestError)


def _assert_registry_and_abi_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    dit_registry_mod.register_dit_pipeline(
        "musa",
        ("DummySecondDiTPipeline",),
        lambda cfg, dev: (lambda req: dit_types.DiTPipelineOutput(tensors=[torch.ones(1, 3, 2, 2)])),
    )
    try:
        dummy_out = MusaDiTExecutor({"pipeline": "DummySecondDiTPipeline", "device": "cpu"}).execute(_Request(1.0, {}))
        assert isinstance(dummy_out, dit_types.DiTPipelineOutput) and len(dummy_out.tensors) == 1
    finally:
        dit_registry_mod._DIT_PIPELINES.pop(("musa", "DummySecondDiTPipeline"), None)
    with pytest.raises(ValueError, match="Unsupported python_v2 DiT pipeline"):
        MusaDiTExecutor({"pipeline": "UnknownDiTPipeline", "device": "cpu"})
    with pytest.raises(ValueError, match="non-finite FP32 rotary frequencies"):
        PartialRotaryEmbedding(16, 16, 64, 1e-50, torch.float32, torch.device("cpu"))
    with pytest.raises(ValueError, match="positive and finite in torch.bfloat16"):
        AutoencoderKLQwenImage21(
            QwenImage21VaeConfig.from_dict({**_TINY_VAE, "latents_std": [1e-45] * 64}),
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
    for raw_target, expected_target in (
        ("musa -keys=musa,gpu -arch=mp_31", '{"kind":"musa","keys":["musa","gpu"],"arch":"mp_31"}'),
        (
            "musa -keys=musa -libs=cublas,cudnn -model=5000 -max_threads_per_block=1024",
            '{"kind":"musa","keys":["musa"],"libs":["cublas","cudnn"],"model":"5000","max_threads_per_block":1024}',
        ),
        ("musa -keys=musa, -arch=mp_31", "musa -keys=musa, -arch=mp_31"),
        ("musa -kind=llvm -arch=mp_31", "musa -kind=llvm -arch=mp_31"),
        ("musa -host=llvm -arch=mp_31", "musa -host=llvm -arch=mp_31"),
        ('musa -arch="mp_31"', 'musa -arch="mp_31"'),
        ('musa -arch=mp_31 -host="llvm -keys=cpu"', 'musa -arch=mp_31 -host="llvm -keys=cpu"'),
    ):
        with monkeypatch.context() as ctx:
            ctx.setenv("TILELANG_DEFAULT_TARGET", raw_target)
            musa_runtime_mod._normalize_tilelang_default_target()
            assert os.environ["TILELANG_DEFAULT_TARGET"] == expected_target

    fake_rt = types.ModuleType("xllm_dit_runtime")
    fake_rt.DiTForwardOutput = lambda: SimpleNamespace(tensors=[], audio_tensors=[], encoded_video=False)  # type: ignore[attr-defined]
    fake_rt.InvalidRequestError = type("InvalidRequestError", (Exception,), {})  # type: ignore[attr-defined]
    fake_rt.ResourceExhaustedError = type("ResourceExhaustedError", (Exception,), {})  # type: ignore[attr-defined]
    fake_rt.NumericalOverflowError = type("NumericalOverflowError", (Exception,), {})  # type: ignore[attr-defined]

    with monkeypatch.context() as ctx:
        ctx.setitem(sys.modules, "xllm_dit_runtime", fake_rt)
        wrapper = object.__new__(PythonV2DiTExecutor)
        wrapper.executor = SimpleNamespace(
            execute=lambda req: dit_types.DiTPipelineOutput(tensors=[torch.zeros(1, 3, 2, 2)], encoded_video=True)
        )
        abi_out = wrapper.execute(object())
        assert len(abi_out.tensors) == 1 and abi_out.encoded_video is True
        for domain_err, expected_cls in (
            (dit_exceptions.InvalidRequestError("bad arg"), fake_rt.InvalidRequestError),
            (dit_exceptions.ResourceExhaustedError("oom"), fake_rt.ResourceExhaustedError),
            (dit_exceptions.NumericalOverflowError("nan"), fake_rt.NumericalOverflowError),
        ):
            wrapper.executor = SimpleNamespace(execute=lambda req, e=domain_err: (_ for _ in ()).throw(e))
            with pytest.raises(expected_cls, match=str(domain_err)):
                wrapper.execute(object())
        wrapper.executor = SimpleNamespace(execute=lambda req: (_ for _ in ()).throw(ValueError("internal bug")))
        with pytest.raises(ValueError, match="internal bug") as plain_exc:
            wrapper.execute(object())
        assert not isinstance(plain_exc.value, fake_rt.InvalidRequestError)


def test_qwen_image_21_validation_and_kv_cache_release(monkeypatch: pytest.MonkeyPatch) -> None:
    base_cfg = _tiny_cpu_executor_config()
    _assert_startup_config_validation(base_cfg, monkeypatch)

    executor = MusaDiTExecutor(base_cfg)
    pos, neg = _named("prompt_embed", torch.randn(1, 4, 4096)), _named("negative_prompt_embed", torch.randn(1, 3, 4096))
    media = SimpleNamespace(
        name="image_0", modality="image", tensor=torch.randint(0, 256, (1, 4, 64, 64), dtype=torch.uint8), parameters={}
    )
    i2i_pos = _named(
        "prompt_embed", torch.randn(1, 4, 4096), {"image_pad_mask": [0, 1, 0, 0], "input_image_sizes": [32, 32]}
    )
    _assert_kv_cache_and_prompt_release(executor, pos, neg, i2i_pos, media, monkeypatch)
    _assert_request_and_tokenizer_validation(executor, pos, i2i_pos, media, monkeypatch)
    _assert_registry_and_abi_contract(monkeypatch)


def test_qwen_image_21_musa_interleaved_rope_matches_eager() -> None:
    pytest.importorskip("torch_musa")
    pytest.importorskip("triton")
    if not torch.musa.is_available():
        pytest.skip("MUSA device required")

    current = torch.musa.current_device()
    _check_musa_rope(torch.device("musa", current))
    if torch.musa.device_count() > 1:
        # Warm the kernels locally first, then dispatch with a different current device.
        _check_musa_rope(torch.device("musa", (current + 1) % torch.musa.device_count()))
        assert torch.musa.current_device() == current


def _check_musa_rope(device: torch.device) -> None:
    from xllm.python_v2.platforms.musa.ops.triton.qwen_image_rotary import (
        apply_interleaved_rope,
        fused_qk_norm_rope,
        fused_qk_norm_rope_pack,
        unpack_qkv_with_prefix,
    )

    layout = prepare_sequence_layout(torch.zeros((1, 17), dtype=torch.bool), None, [(1, 4, 4)], (16, 56, 56), device)
    shape = (1, layout.rope_cos.shape[0], 32, 128)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(42)).to(device=device, dtype=torch.bfloat16)
    # A strided view with the same values selects the eager reference even in inference mode.
    strided = torch.stack((x, x), dim=-1)[..., 0]
    with torch.inference_mode():
        expected = apply_rotary(strided, layout)
        actual = apply_interleaved_rope(x, layout.rope_cos, layout.rope_sin)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(apply_rotary(x, layout), expected, rtol=0, atol=0)

        generator = torch.Generator().manual_seed(43)
        qkv = torch.randn((1, shape[1], 3 * 4096), generator=generator).to(x)
        # Overflow the FP32 sum in one Q/K head while keeping adjacent heads finite.
        qkv.view(1, shape[1], 3, 32, 128)[:, 0, :2, 0].fill_(2e18)
        norms = [_RmsNorm(128, 1e-6, zero_centered=False, dtype=x.dtype, device=x.device) for _ in range(2)]
        for norm in norms:
            norm.weight.copy_(torch.randn(128, generator=generator))
        q, k, _ = qkv.chunk(3, dim=-1)
        outputs = fused_qk_norm_rope(qkv, norms[0].weight, norms[1].weight, layout.rope_cos, layout.rope_sin, 1e-6)
        # RMSNorm can make the strided Q/K views contiguous and eligible for Triton RoPE.
        with patch.object(transformer_mod, "_HAS_TRITON", False):
            for result, raw, norm in zip(outputs, (q, k), norms):
                reference = apply_rotary(norm(raw.view(shape)), layout)
                torch.testing.assert_close(result, reference, rtol=0, atol=0)

        with pytest.raises(ValueError, match="RoPE input"):
            apply_interleaved_rope(x.new_empty(1, 1, 4, 64), layout.rope_cos, layout.rope_sin)
        with pytest.raises(ValueError, match="q_weight"):
            fused_qk_norm_rope(qkv, norms[0].weight.float(), norms[1].weight, layout.rope_cos, layout.rope_sin, 1e-6)
        with pytest.raises(ValueError, match="cos"):
            fused_qk_norm_rope_pack(
                qkv, norms[0].weight, norms[1].weight, layout.rope_cos.cpu(), layout.rope_sin, 1e-6, 4, 0
            )

        # Compare the actual send layout, including unrotated V and a replicated prefix.
        value = qkv.chunk(3, dim=-1)[2].view(shape)
        joint = torch.stack([part.transpose(1, 2) for part in (*outputs, value)])
        for size, prefix_len in ((4, layout.prefix_tokens), (8, 0)):
            prefix, send = fused_qk_norm_rope_pack(
                qkv, norms[0].weight, norms[1].weight, layout.rope_cos, layout.rope_sin, 1e-6, size, prefix_len
            )
            expected_send = torch.stack(joint[:, :, :, prefix_len:].chunk(size, dim=2))
            assert send.is_contiguous()
            torch.testing.assert_close(prefix, joint[:, :, :, :prefix_len], rtol=0, atol=0)
            torch.testing.assert_close(send, expected_send, rtol=0, atol=0)

            # Distinct source rows exercise rank order. Decode keeps only the K/V prefix.
            heads = 32 // size
            rank = size - 1
            local = slice(rank * heads, (rank + 1) * heads)
            pq, pk, pv = (part[:, local] for part in prefix.unbind(0))
            if not prefix_len:
                pk, pv = (part[:, local, : layout.prefix_tokens].clone().contiguous() for part in joint[1:].unbind(0))
            else:
                with pytest.raises(ValueError, match="prefix_q"):
                    unpack_qkv_with_prefix(send, pq.transpose(1, 2).contiguous().transpose(1, 2), pk, pv)
                with pytest.raises(ValueError, match="Q prefix length"):
                    unpack_qkv_with_prefix(send, pq[:, :, :1].contiguous(), pk, pv)
                with pytest.raises(ValueError, match="packed QKV"):
                    unpack_qkv_with_prefix(send.expand(-1, -1, 2, -1, -1, -1), pq, pk, pv)
                # The unsharded send has 16 target tokens, but SP4 expects four per rank.
                sp = UlyssesContext(layout, group_name="test_sp", rank=rank, size=size)
                with pytest.raises(ValueError, match="Ulysses sequence layout"):
                    sp.exchange_qkv_with_prefix(send, pq, pk, pv)
            unpacked = unpack_qkv_with_prefix(send, pq, pk, pv)
            for index, result in enumerate(unpacked):
                length = prefix_len if index == 0 else layout.prefix_tokens
                expected = torch.cat([joint[index, :, local, :length], *expected_send[:, index].unbind(0)], dim=2)
                assert result.is_contiguous()
                torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_musa_decode_prefix_crosses_int32_offset() -> None:
    pytest.importorskip("torch_musa")
    pytest.importorskip("triton")
    if not torch.musa.is_available():
        pytest.skip("MUSA device required")
    torch.musa.empty_cache()
    # received (~4.00 GiB) and out (~4.06 GiB) are live together: ~8.1 GiB
    # plus allocator headroom for the 32 MiB prefix and framework context.
    if torch.musa.mem_get_info()[0] < 16 * 2**30:
        pytest.skip("Large Ulysses offset test requires 16 GiB of free MUSA memory")

    from xllm.python_v2.platforms.musa.ops.triton.qwen_image_rotary import unpack_qkv_with_prefix

    # SP4 decode fits in int32 before restoring K/V. The last V shard starts beyond it.
    tokens = 2**31 // (3 * 32 * 128)
    received = torch.zeros((4, 3, 1, 8, tokens, 128), device="musa", dtype=torch.bfloat16)
    received[-1, 2, 0, -1].fill_(3)
    prefix = received.new_full((1, 8, 16384, 128), 2)
    q, k, v = unpack_qkv_with_prefix(received, prefix[:, :, :0], prefix, prefix)
    assert received.numel() < 2**31 < q.numel() + k.numel() + v.numel()
    assert torch.equal(v[:, :, : prefix.shape[2]], prefix)
    assert torch.equal(v[0, -1, -tokens:], received[-1, 2, 0, -1])


def _run_ulysses_attention_ranks(
    attention: transformer_mod._Attention,
    sps: list[UlyssesContext],
    inputs: list[torch.Tensor],
    caches: list[PrefixKVCache],
    decode: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> list[torch.Tensor]:
    size = len(sps)
    sent: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])
    recv: list[list[torch.Tensor]] = [[], []]
    prefix_sent: list[torch.Tensor] = []
    prefix_full: torch.Tensor | None = None

    def _run_stage(stage: int) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for rank in range(size):
            call = 0

            def _a2a(out: torch.Tensor, inp: torch.Tensor, *, group_name: str, dst: int = rank) -> None:
                nonlocal call
                if stage == call < 2:
                    sent[call].append(inp.clone())
                out.copy_(recv[call][dst] if stage > call else inp)
                call += 1

            def _gather(x: torch.Tensor, *, dim: int, group_name: str) -> torch.Tensor:
                if stage == 1:
                    prefix_sent.append(x.clone())
                if stage == 2:
                    assert prefix_full is not None and dim == 1
                    return prefix_full
                return torch.cat([x] * size, dim=dim)

            with monkeypatch.context() as ctx:
                ctx.setattr(transformer_mod.distributed, "group_all_to_all_single", _a2a)
                ctx.setattr(transformer_mod.distributed, "group_all_gather", _gather)
                cache = caches[rank].layer(0) if (stage == 2 or decode) else None
                outputs.append(
                    attention(inputs[rank], sps[rank].layout.local(decode), cache=cache, decode=decode, sp=sps[rank])
                )
            assert call == 2
        return outputs

    for stage in range(2):
        _run_stage(stage)
        assert len(sent[stage]) == size
        recv[stage] = [torch.stack([sent[stage][src][dst] for src in range(size)], dim=0) for dst in range(size)]
    assert len(prefix_sent) == (0 if decode else size)
    prefix_full = torch.cat(prefix_sent, dim=1) if prefix_sent else None
    return _run_stage(2)


def test_musa_ulysses_attention_matches_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch_musa")
    pytest.importorskip("triton")
    if not torch.musa.is_available():
        pytest.skip("MUSA device required")

    from xllm.python_v2.platforms.musa.ops.triton import qwen_image_rotary as rotary

    device = torch.device("musa")
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.random.default_generator.manual_seed(42)
        attention = transformer_mod._Attention(32, 128, 1e-4, torch.bfloat16, torch.device("cpu"))
        attention.norm_q.weight.normal_()
        attention.norm_k.weight.normal_()
        attention.to(device)
        img_mask = torch.zeros(1, 17, dtype=torch.bool)
        # SP8 has four padding tokens. SP4 hits the fused unpack threshold exactly.
        for size, side in ((8, 6), (4, 64)):
            layout_args = (img_mask, None, [(1, side, side)], (16, 56, 56), device)
            full_ref = prepare_sequence_layout(*layout_args, allow_piecewise=True, sp_size=1)
            fulls = [prepare_sequence_layout(*layout_args, allow_piecewise=True, sp_size=size) for _ in range(size)]
            sps = [UlyssesContext(fulls[r], group_name="test_sp", rank=r, size=size) for r in range(size)]
            serial = PrefixKVCache(1)
            references, optimized = ([PrefixKVCache(1) for _ in range(size)] for _ in range(2))
            prompt = torch.zeros(1, full_ref.prefix_tokens, 4096, dtype=torch.bfloat16, device=device)
            for step in range(2):
                serial.bind(full_ref, prompt)
                for r in range(size):
                    references[r].bind(fulls[r], prompt, build_decode_layout=False)
                    optimized[r].bind(fulls[r], prompt, build_decode_layout=False)
                decode = optimized[0].ready
                assert decode == serial.ready == (step == 1) and all(b.ready == decode for b in references + optimized)
                tokens = full_ref.target_tokens if decode else full_ref.prefix_tokens + full_ref.target_tokens
                full_x = torch.randn(1, tokens, 4096, dtype=torch.bfloat16).to(device)
                inputs = [sp.layout.shard(full_x, axis=1) if decode else sp.layout.split_joint(full_x) for sp in sps]
                serial_out = attention(
                    full_x, serial.decode_layout if decode else full_ref, cache=serial.layer(0), decode=decode, sp=None
                )
                with monkeypatch.context() as eager:
                    eager.setattr(transformer_mod, "_HAS_TRITON", False)
                    expected = _run_ulysses_attention_ranks(attention, sps, inputs, references, decode, monkeypatch)
                # A silent fallback to eager would also pass the numerical comparison.
                exchange = sps[-1].exchange_packed_qkv if size == 8 else sps[-1].exchange_qkv_with_prefix
                with (
                    patch.object(rotary, "fused_qk_norm_rope_pack", wraps=rotary.fused_qk_norm_rope_pack) as pack,
                    patch.object(sps[-1], exchange.__name__, wraps=exchange) as transport,
                ):
                    actual = _run_ulysses_attention_ranks(attention, sps, inputs, optimized, decode, monkeypatch)
                assert pack.call_count == 3 * size and transport.called
                for r in range(size):
                    opt_kv, ref_kv = optimized[r].layer(0), references[r].layer(0)
                    torch.testing.assert_close(actual[r], expected[r], rtol=0, atol=0)
                    torch.testing.assert_close(opt_kv.key, ref_kv.key, rtol=0, atol=0)
                    torch.testing.assert_close(opt_kv.value, ref_kv.value, rtol=0, atol=0)
                prefix = 0 if decode else full_ref.prefix_tokens
                merged = torch.cat([o[:, prefix:] for o in actual], dim=1)[:, : full_ref.target_tokens]
                if not decode:
                    serial.mark_ready(prefix)
                    for r in range(size):
                        references[r].mark_ready(prefix)
                        optimized[r].mark_ready(prefix)
                        torch.testing.assert_close(actual[r][:, :prefix], actual[0][:, :prefix], rtol=0, atol=0)
                        # Both paths slice the prefix in forward. Check rank ownership independently.
                        value = attention.to_qkv(inputs[r]).chunk(3, dim=-1)[2].view(1, inputs[r].shape[1], 32, 128)
                        local_v = value[:, :prefix].chunk(size, dim=2)[r].transpose(1, 2)
                        torch.testing.assert_close(optimized[r].layer(0).value, local_v, rtol=0, atol=0)
                    merged = torch.cat((actual[0][:, :prefix], merged), dim=1)
                torch.testing.assert_close(merged, serial_out, rtol=1e-2, atol=1e-2)
