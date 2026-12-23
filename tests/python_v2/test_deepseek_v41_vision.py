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

from collections.abc import Sequence

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python_v2.platforms.musa.models.deepseek_v41_vision import DeepseekV41Vision, DeepseekV41VisionConfig
from xllm.python_v2.platforms.musa.models.multimodal import merge_multimodal_embeddings


@pytest.fixture
def vision() -> DeepseekV41Vision:
    cfg = DeepseekV41VisionConfig.from_dict(
        {
            "text_config": {"hidden_size": 2},
            "vision_config": {
                "num_hidden_layers": 1,
                "hidden_size": 4,
                "num_attention_heads": 1,
                "intermediate_size": 8,
                "patch_size": 2,
                "num_channels": 1,
                "downsample_ratio": 2,
            },
        }
    )
    model = DeepseekV41Vision(cfg, torch.float32, torch.device("cpu"))
    generator = torch.Generator().manual_seed(241)
    checkpoint = {}
    for name, parameter in model.named_parameters():
        key = name.replace("vision.patch_embed.", "vision.patch_embed.proj.", 1)
        value = torch.randn(parameter.shape, generator=generator) * 0.1
        if key == "vision.patch_embed.proj.weight":
            value = value.reshape(4, 1, 2, 2)
        checkpoint[f"model.{key}"] = value
    model.load_weights([checkpoint])
    torch.testing.assert_close(
        model.vision.patch_embed.weight, checkpoint["model.vision.patch_embed.proj.weight"].flatten(1)
    )
    return model


def test_vision_packs_adjacent_images_without_cross_attention(vision: DeepseekV41Vision) -> None:
    grids = torch.tensor([[1, 3, 5], [1, 3, 5], [1, 3, 3]])
    pixels = torch.randn(39, 1, 2, 2, generator=torch.Generator().manual_seed(24))
    packed = vision(pixels, grids)
    assert [features.shape for features in packed] == [(10, 2), (10, 2), (8, 2)]
    for expected, per_image, grid in zip(packed, pixels.split((15, 15, 9)), grids, strict=True):
        torch.testing.assert_close(vision(per_image.flatten(1), grid)[0], expected)


class _IdentityTower(nn.Module):
    def forward(self, patches: torch.Tensor, _grids: Sequence[tuple[int, int]]) -> torch.Tensor:
        return patches


def test_vision_aligns_channel_major_windows_and_preserves_pad_embeddings(vision: DeepseekV41Vision) -> None:
    vision.vision = _IdentityTower()
    patch_rows = torch.arange(36, dtype=torch.float32).reshape(9, 4) / 30
    image_features = vision(patch_rows, torch.tensor([3, 3]))[0]
    patch_map = patch_rows.T.reshape(1, 4, 3, 3)
    windows = F.unfold(F.pad(patch_map, (0, 1, 0, 1)), kernel_size=2, stride=2).squeeze(0).T
    aligned = vision.aligner.w2(F.gelu(vision.aligner.w1(windows)))
    expected_rows = torch.cat(
        (
            vision.image_start[None],
            aligned[:2],
            vision.image_newline[None],
            aligned[2:],
            vision.image_newline[None],
            vision.image_end[None],
        )
    )
    torch.testing.assert_close(image_features, expected_rows)
    text = torch.full((10, 2), 20.0)
    mask = torch.tensor([False, True, True, True, True, True, True, False, True, True])
    merged = merge_multimodal_embeddings(text, {"image|mask": mask, "image|embedding": image_features})
    torch.testing.assert_close(merged[mask], expected_rows)
    torch.testing.assert_close(merged[~mask], torch.full((2, 2), 20.0))


def test_vision_rejects_missing_checkpoint_weights(vision: DeepseekV41Vision) -> None:
    with pytest.raises(ValueError, match="Missing DSV4.1 vision weights.*image_start"):
        vision.load_weights([{}])


def test_vision_uint8_zero_copy_and_fused_res_norm(
    vision: DeepseekV41Vision, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from xllm.python_v2.platforms.musa.models import deepseek_v41_vision as vision_mod

    grids = torch.tensor([[1, 3, 5], [1, 3, 5], [1, 3, 3]])
    raw_u8 = torch.randint(0, 256, (39, 1, 2, 2), dtype=torch.uint8, generator=torch.Generator().manual_seed(99))
    norm_f32 = ((raw_u8.float() / 255.0) - 0.5) / 0.5
    expected = vision(norm_f32, grids)
    per_img_u8 = list(raw_u8.split((15, 15, 9), dim=0))
    got = vision(per_img_u8, grids)
    assert len(got) == len(expected)
    for out_item, exp_item in zip(got, expected, strict=True):
        torch.testing.assert_close(out_item, exp_item)

    def _ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * weight).to(x.dtype)

    def _fake_add_bias_rmsnorm(
        x: torch.Tensor, bias: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        x.add_(bias)
        return _ref_rmsnorm(x, weight, eps)

    def _fake_add_rmsnorm(
        x: torch.Tensor, addend: torch.Tensor, weight: torch.Tensor, eps: float
    ) -> torch.Tensor:
        x.add_(addend)
        return _ref_rmsnorm(x, weight, eps)

    def _fake_qkv_rope_split(
        qkv: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        batch: int,
        seq_len: int,
        heads: int,
        head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v = qkv.reshape(batch, seq_len, 3, heads, head_dim).unbind(dim=2)
        c = cos.reshape(1, seq_len, 1, -1)
        s = sin.reshape(1, seq_len, 1, -1)
        q1, q2 = q.float().chunk(2, dim=-1)
        k1, k2 = k.float().chunk(2, dim=-1)
        q_rot = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1).to(q.dtype).transpose(1, 2)
        k_rot = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1).to(k.dtype).transpose(1, 2)
        return q_rot, k_rot, v.transpose(1, 2)

    fake_ops = SimpleNamespace(
        deepseek_v41_vit_rmsnorm=_ref_rmsnorm,
        deepseek_v41_vit_add_bias_rmsnorm_inplace=_fake_add_bias_rmsnorm,
        deepseek_v41_mk_vit_add_rmsnorm_inplace=_fake_add_rmsnorm,
        deepseek_v41_vit_qkv_rope_split=_fake_qkv_rope_split,
        deepseek_v41_vit_bhsd_to_shd=lambda t: t.transpose(1, 2).reshape(t.size(0) * t.size(2), -1),
        deepseek_v41_vit_swiglu=lambda p: (
            F.silu(p.float().chunk(2, dim=-1)[0]) * p.float().chunk(2, dim=-1)[1]
        ).to(p.dtype),
    )
    patches = torch.randn(9, 4, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7))
    tower = vision.vision.to(dtype=torch.bfloat16)
    for m in tower.modules():
        if isinstance(m, vision_mod._VisionNorm):
            m.weight.data = m.weight.data.to(torch.float32)
    monkeypatch.setattr(vision_mod.torch.ops, "xllm_ops", SimpleNamespace(), raising=False)
    ref = tower(patches, [(3, 3)])
    monkeypatch.setattr(vision_mod.torch.ops, "xllm_ops", fake_ops, raising=False)
    monkeypatch.setattr(vision_mod.ops, "deepseek_v41_vit_add_bias_rmsnorm_inplace", _fake_add_bias_rmsnorm)
    monkeypatch.setattr(vision_mod.ops, "deepseek_v41_mk_vit_add_rmsnorm_inplace", _fake_add_rmsnorm)
    got_fused = tower(patches, [(3, 3)])
    torch.testing.assert_close(got_fused, ref, rtol=1e-2, atol=1e-2)
