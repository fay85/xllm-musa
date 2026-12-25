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

"""Contracts for the supported Python Joyo pipeline entry point."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import xllm.python.distributed as distributed

# tests/python/conftest.py replaces this package with a lightweight stub; point
# it at the source package so that the XVAE (through VaeParallelMixin) and the
# tests share the real collectives module.
distributed.__path__ = [str(Path(__file__).parents[2] / "xllm/python/distributed")]
from .conftest import load_source_module

collectives = load_source_module(
    Path(distributed.__path__[0]) / "collectives.py", "xllm.python.distributed.collectives"
)
sys.modules["xllm.python.distributed.collectives"] = collectives
distributed.collectives = collectives

from xllm.python.model_executor.dit_executor import DiTPipelineExecutor


@pytest.mark.parametrize("policy", ["FBCache", "TaylorSeer", "FBCacheTaylorSeer", "ResidualCache"])
def test_rejects_unsupported_cache_policy_before_component_loading(policy: str) -> None:
    with pytest.raises(ValueError, match="does not support dit_cache_policy"):
        DiTPipelineExecutor({"dit_cache_policy": policy})


def test_execute_calls_pipeline_with_request_only() -> None:
    request = SimpleNamespace(prompts=["a test video"], generation_params=SimpleNamespace(seed=0, guidance_scale=0.0))
    expected = SimpleNamespace(tensors=[], audio_tensors=[])
    seen = []

    def pipeline(value: object) -> object:
        seen.append(value)
        return expected

    executor = DiTPipelineExecutor.__new__(DiTPipelineExecutor)
    executor.pipeline = pipeline
    assert executor.execute(request) is expected
    assert seen == [request]


def test_component_precision_does_not_inherit_worker_vae_dtype() -> None:
    executor = DiTPipelineExecutor.__new__(DiTPipelineExecutor)
    executor.dtype = torch.float32
    executor.config = {}
    assert executor._resolve_component_dtype({"class_name": "JoyOV2Transformer3DModel", "config": {}}) == torch.bfloat16
    for name in ("AutoencoderKLXVAE", "AutoencoderKLXDAC"):
        assert executor._resolve_component_dtype({"class_name": name, "config": {"dtype": "bfloat16"}}) == torch.float32
    assert (
        executor._resolve_component_dtype(
            {"class_name": "JoyoTextEncoder", "config": {"text_config": {"dtype": "bfloat16"}}}
        )
        == torch.bfloat16
    )


def test_video_vae_override_preserves_audio_precision() -> None:
    executor = DiTPipelineExecutor.__new__(DiTPipelineExecutor)
    executor.config = {"vae_dtype": "bfloat16"}
    assert executor._resolve_component_dtype({"class_name": "AutoencoderKLXVAE", "config": {}}) == torch.bfloat16
    assert executor._resolve_component_dtype({"class_name": "AutoencoderKLXDAC", "config": {}}) == torch.float32


@pytest.mark.parametrize("supported", [False, True])
def test_fused_vae_rmsnorm_follows_the_device_support(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    """aclnnRmsNormChannels is selected only on supported devices."""
    import xllm.python.models.dit.autoencoders.common as common

    calls: list[float] = []

    def fused(value: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
        calls.append(eps)
        return torch.full_like(value, 7.0)

    kernels = SimpleNamespace(supports_rms_norm_channels=lambda device: supported, rms_norm_channels=fused)
    monkeypatch.setattr(common, "_kernels_checked", True)
    monkeypatch.setattr(common, "_kernels_module", kernels)

    gamma = torch.full((4, 1, 1, 1), 0.5)
    value = torch.randn(1, 4, 2, 3, 3)
    output = common.rms_norm_channels(value, gamma, scale=2.0, owner=SimpleNamespace(_gamma_flat=None))

    if supported:
        assert calls == [1e-12]
        assert torch.all(output == 7.0)
    else:
        assert calls == []
        expected = torch.nn.functional.normalize(value, dim=1, eps=1e-12) * 2.0 * gamma
        torch.testing.assert_close(output, expected)


def test_rms_norm_channels_supports_a3_or_a5(monkeypatch: pytest.MonkeyPatch) -> None:
    """A3 and A5 platform detection select support without real hardware."""
    monkeypatch.setattr(
        torch.ops,
        "xllm_ops",
        SimpleNamespace(
            rms_norm=object(),
            fused_add_rms_norm=object(),
            fused_add_gemma_rms_norm=object(),
            rms_norm_cast_va=object(),
            rms_norm_dynamic_quant=object(),
        ),
        raising=False,
    )
    import xllm.python.kernels_npu.normalization as normalization
    import xllm.python.platform as platform_module

    platform = SimpleNamespace(is_ascend_a5=lambda: False, is_ascend_a3=lambda: True)
    monkeypatch.setattr(platform_module, "current_platform", platform)
    assert normalization.supports_rms_norm_channels(torch.device("npu"))

    platform.is_ascend_a5 = lambda: True
    platform.is_ascend_a3 = lambda: False
    assert normalization.supports_rms_norm_channels(torch.device("npu"))


def test_platform_a3_detection_uses_soc_and_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Platform identifies A3 without depending on the native runtime module."""
    import xllm.python.platform as platform_module

    cases = (
        (250, "unused", None, True),
        (260, "unused", None, False),
        (None, "Ascend910_93", None, True),
        (None, "Ascend910B", "a2", False),
    )
    for version, device_name, generation, expected in cases:

        class TestPlatform(platform_module.Platform):
            pass

        monkeypatch.setattr(TestPlatform, "get_ascend_soc_version", classmethod(lambda cls, value=version: value))
        monkeypatch.setattr(
            TestPlatform, "get_device_name", classmethod(lambda cls, device_id=0, name=device_name: name)
        )
        monkeypatch.setattr(TestPlatform, "get_ascend_soc_generation", classmethod(lambda cls, value=generation: value))
        assert TestPlatform.is_ascend_a3() is expected


def _fused_vae_rmsnorm_recorder(monkeypatch: pytest.MonkeyPatch) -> list[torch.Tensor]:
    """Route the VAE RMSNorm to the fused kernel and record the flat gamma each call receives."""
    import xllm.python.models.dit.autoencoders.common as common

    seen: list[torch.Tensor] = []

    def fused(value: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
        seen.append(gamma.clone())
        return value

    kernels = SimpleNamespace(supports_rms_norm_channels=lambda device: True, rms_norm_channels=fused)
    monkeypatch.setattr(common, "_kernels_checked", True)
    monkeypatch.setattr(common, "_kernels_module", kernels)
    return seen


def test_fused_vae_rmsnorm_flat_gamma_follows_device_and_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """A same-dtype device move or an in-place weight reload must not reuse the cached flat gamma."""
    import xllm.python.models.dit.autoencoders.common as common

    seen = _fused_vae_rmsnorm_recorder(monkeypatch)
    gamma = torch.full((4, 1, 1, 1), 0.5)
    value = torch.randn(1, 4, 2, 3, 3)
    owner = SimpleNamespace(_gamma_flat=None)

    common.rms_norm_channels(value, gamma, scale=2.0, owner=owner)
    gamma.fill_(2.0)  # in-place reload keeps dtype and device
    common.rms_norm_channels(value, gamma, scale=2.0, owner=owner)
    assert [flat[0].item() for flat in seen] == [0.5, 2.0]

    common.rms_norm_channels(value.to("meta"), gamma.to("meta"), scale=2.0, owner=owner)
    assert seen[-1].device.type == "meta"


def test_xvae_rmsnorm_drops_flat_gamma_on_migration_and_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    """nn.Module.to() leaves plain attributes behind, so the module drops the cached flat gamma itself."""
    import xllm.python.models.dit.autoencoders.common as common
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import XVAERMSNorm

    seen = _fused_vae_rmsnorm_recorder(monkeypatch)
    norm = XVAERMSNorm(4)
    common.rms_norm_channels(torch.randn(1, 4, 2, 3, 3), norm.gamma, norm.scale, norm)
    assert norm._gamma_flat is not None and seen[-1].device.type == "cpu"

    reloaded = SimpleNamespace(has=lambda key: True, get_tensor=lambda key: torch.full((4, 1, 1, 1), 3.0))
    norm.load_weights([reloaded])
    assert norm._gamma_flat is None
    common.rms_norm_channels(torch.randn(1, 4, 2, 3, 3), norm.gamma, norm.scale, norm)
    assert torch.all(seen[-1] == 3.0)

    norm.to("meta")  # same dtype, another device
    assert norm._gamma_flat is None
    common.rms_norm_channels(torch.empty(1, 4, 2, 3, 3, device="meta"), norm.gamma, norm.scale, norm)
    assert seen[-1].device.type == "meta"


@pytest.mark.parametrize("transpose", [False, True])
def test_xdac_weight_norm_matches_native_sqrt_then_guard(transpose: bool) -> None:
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xdac import (
        WeightNormConv1d,
        WeightNormConvTranspose1d,
    )

    layer = WeightNormConvTranspose1d(2, 2, 3, 1) if transpose else WeightNormConv1d(2, 2, 3)
    with torch.no_grad():
        layer.weight_v.fill_(1e-5)
        layer.weight_g.fill_(0.5)
        layer.bias.zero_()
    value = torch.arange(10.0).reshape(1, 2, 5)
    norm = torch.linalg.vector_norm(layer.weight_v, dim=(1, 2), keepdim=True) + 1e-8
    weight = layer.weight_v * layer.weight_g / norm
    conv = torch.nn.functional.conv_transpose1d if transpose else torch.nn.functional.conv1d
    torch.testing.assert_close(layer(value), conv(value, weight, layer.bias), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("transpose", [False, True])
def test_xdac_manual_convolution_matches_native(transpose):
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xdac import _conv1d_manual, _conv_transpose1d_manual

    x, weight, bias = torch.randn(1, 2, 13), torch.randn(2, 2, 4), torch.randn(2)
    if transpose:
        actual = _conv_transpose1d_manual(x, weight, bias, 2, 1, 0)
        expected = torch.nn.functional.conv_transpose1d(x, weight, bias, 2, 1)
    else:
        actual = _conv1d_manual(x, weight, bias, 2, 1, 1)
        expected = torch.nn.functional.conv1d(x, weight, bias, 2, 1)
    torch.testing.assert_close(actual, expected)


def test_xvae_whole_frames_remove_uneven_tile_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.models.dit.autoencoders import xvae_streaming as streaming
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import AutoencoderKLXVAE

    # A miniature 4x4 grid with two short rows, like the 34x60 latent.
    vae = AutoencoderKLXVAE.__new__(AutoencoderKLXVAE)
    vae.vae_group = "dit_vae"
    vae.scale_factor_spatial = 2
    monkeypatch.setattr(vae, "_size", lambda device: 16)
    monkeypatch.setattr(vae, "_rank", lambda device: 0)
    latent = torch.empty(1, 4, 1, 6, 8)
    frames = torch.arange(3 * 12 * 16 * 3).reshape(3, 12, 16, 3).byte()
    tiles = [tile.contiguous() for row in frames.split([4, 4, 2, 2], dim=1) for tile in row.chunk(4, dim=2)]
    received = torch.cat([torch.nn.functional.pad(tile, (0, 0, 0, 0, 0, 4 - tile.size(1))) for tile in tiles])
    monkeypatch.setattr(collectives, "all_to_all", lambda *args: received)
    local = tiles[0].repeat(16, 1, 1, 1)
    assert torch.equal(streaming.assemble_frames(vae, local, latent), frames)
    monkeypatch.setattr(collectives, "recv", lambda buf, peer, group: tiles[peer][:1])
    assert torch.equal(streaming.assemble_frames(vae, local[:1], latent), frames[:1])

    # A world of two 4x4 VAE replicas must not enter the 4x8 exchange.
    vae.scale_factor_spatial = 32
    vae.scale_factor_temporal = 4
    vae.decoder = SimpleNamespace(tail_start=1)
    for size in (1, 2, 4, 8, 12, 16, 32, 48, 64):
        monkeypatch.setattr(vae, "_size", lambda device, n=size: n)
        assert streaming.supports_device_frames(vae, latent.device, 1088, 1920, 241, 24)
        assert not streaming.supports_device_frames(vae, latent.device, 1088, 1920, 128, 24)

    from xllm.python.models.dit.pipelines.joyo_v2_postprocess import _stripe_heights

    assert _stripe_heights(1088, 8, 2, True) == (288, 288, 256, 256)
    assert _stripe_heights(1088, 4, 2, True) == (544, 544)
    assert _stripe_heights(1088, 6, 2, True) == (384, 352, 352)
    assert _stripe_heights(704, 6, 2, True) == (256, 224, 224)
    assert _stripe_heights(448, 6, 2, True) == (160, 160, 128)


@pytest.mark.parametrize("frames", [24, 8, 1, 4])
def test_xvae_tail_conv_dispatch(monkeypatch: pytest.MonkeyPatch, frames: int) -> None:
    from xllm.python.models.dit.autoencoders import xvae_packed as packed

    x = torch.empty(1, 160, frames + 2, 7, 9, device="meta")
    w = torch.empty(160, 160, 3, 3, 3, device="meta")
    bias = torch.empty(160, device="meta")
    decoder = packed.PackedXVAEDecoder.__new__(packed.PackedXVAEDecoder)
    decoder.bias = {id(w): bias}
    calls = []
    monkeypatch.setattr(packed.kernels, "alloc", lambda shape, x: x.new_empty(shape))
    monkeypatch.setattr(packed.kernels, "ops", SimpleNamespace(xvae_conv=lambda *args: calls.append(args)))

    result = decoder._conv(x, w, bias)
    assert result.shape == (1, 160, frames, 5, 7)
    assert len(calls) == int(frames in (24, 8, 1))
    decoder.bias.clear()
    assert decoder._conv(x, w, bias).shape == result.shape
    assert len(calls) == int(frames in (24, 8, 1))


def test_xvae_maps_fit_three_resolutions() -> None:
    from xllm.python.models.dit.autoencoders.xvae_packed_kernels import get_maps

    keys = [(w * scale, r) for w in (15, 10, 6) for scale, r in ((1, 2), (2, 2), (4, 1))]
    maps = [get_maps("cpu", w, r) for w, r in keys]
    for (w, r), cached in zip(keys, maps, strict=True):
        assert get_maps("cpu", w, r) is cached


def test_xvae_attention_unpads_rank_major_tiles() -> None:
    from xllm.python.models.dit.autoencoders.xvae_packed import _kv_layout

    # Pack two independent planes on the three-host 6x8 grid. Padded
    # locations have no matching global index and must never enter attention.
    for height, width in ((34, 60), (22, 40), (14, 24)):
        planes = torch.arange(2 * height * width).view(2, height, width)
        index, h, w = _kv_layout(planes.device, 6, 8, 1, height, width)
        tiles = [
            torch.nn.functional.pad(tile, (0, w - tile.size(2), 0, h - tile.size(1)), value=-1)
            for row in planes.tensor_split(6, dim=1)
            for tile in row.tensor_split(8, dim=2)
        ]
        restored = torch.stack(tiles).flatten().index_select(0, index)
        assert torch.equal(restored, planes.flatten())


def test_xvae_cfg2_uses_only_the_output_vae_group(monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.models.dit.autoencoders import xvae_packed_kernels as kernels
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import AutoencoderKLXVAE
    from xllm.python.models.dit.pipelines import joyo_v2_postprocess as postprocess
    from xllm.python.models.dit.pipelines.joyo_v2_media import create_media_runtime
    from xllm.python.platform import Platform

    with torch.device("meta"):
        vae = AutoencoderKLXVAE({}, "dit_vae", torch.bfloat16)
    vae._rank = lambda device: 0
    audio = SimpleNamespace(
        sampling_rate=44100, hop_length=2048, compute_dtype=torch.float32, decoder_rates=[8, 8], out_channels=2
    )
    model = SimpleNamespace(
        device=torch.device("cpu"),
        vae=vae,
        audio_vae=audio,
        latent_channels=128,
        _cfg_world_size=2,
        transformer=SimpleNamespace(sp_size=16),
        _output_rank=False,
    )
    monkeypatch.setattr(Platform, "is_ascend_a3", lambda: True)
    backend = SimpleNamespace(Encoder=SimpleNamespace(convert_rgb=object()), ColorConverter=object)
    monkeypatch.setitem(sys.modules, "xllm_dit_runtime", SimpleNamespace(video_backend=backend))
    monkeypatch.setattr(postprocess.dist, "get_world_size", lambda: 32)
    monkeypatch.setattr(collectives, "named_group_ranks", lambda *_: tuple(range(16, 32)))
    assert not postprocess.VideoPostprocess(model, 217, backend).active

    model._output_rank = True
    vae._coords = lambda device: (0, 0, 4, 4)
    monkeypatch.setattr(collectives, "world_topology", lambda: [{"hostname": "one"}] * 16)
    group = object()
    monkeypatch.setattr(collectives, "named_group_ranks", lambda *_: tuple(range(16)))
    monkeypatch.setattr(collectives, "named_group", lambda *_: group)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(Stream=lambda **kwargs: None), raising=False)
    monkeypatch.setattr(kernels, "ops", SimpleNamespace(xvae_available=lambda: True))
    monkeypatch.setitem(
        sys.modules,
        "xllm.python.models.dit.autoencoders.xvae_packed",
        SimpleNamespace(TAIL=(1,), PackedXVAEDecoder=lambda vae, device, local: SimpleNamespace(local_group=local)),
    )
    monkeypatch.setattr(
        postprocess, "_Frames", lambda device, rank, chunks, pg, convert_rgb: SimpleNamespace(frames=pg)
    )
    monkeypatch.setattr(postprocess, "_AudioDecoder", lambda vae, rank, pg: pg)
    monkeypatch.setattr(
        postprocess.dist, "new_group", lambda ranks, *, use_local_synchronization: (ranks, use_local_synchronization)
    )
    reductions = []
    monkeypatch.setattr(postprocess.dist, "all_reduce", lambda ok, op, group: reductions.append(group))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    params = SimpleNamespace(num_videos_per_prompt=1)
    spec = dict(height=1088, width=1920, frames=241, fps=24, audio_length=217)
    cpu = create_media_runtime({"media_backend": "device"}, model.device)
    assert cpu.plan(model, params, **spec) is None
    device = SimpleNamespace(type="npu")
    host = create_media_runtime({"media_backend": "cpu"}, device)
    assert host.dual_stream and host.plan(model, params, **spec) is None
    with monkeypatch.context() as patch:
        patch.setattr(Platform, "is_ascend_a3", lambda: False)
        assert create_media_runtime({"media_backend": "device"}, device).plan(model, params, **spec) is None
    runtime = create_media_runtime({"media_backend": "device"}, device)
    encoder = runtime.plan(model, params, **spec)
    # A cached encoder must not capture subsequent multi-clip or short requests.
    assert runtime.plan(model, params, **{**spec, "frames": 128}) is None
    params.num_videos_per_prompt = 2
    assert runtime.plan(model, params, **spec) is None
    params.num_videos_per_prompt = 1
    assert runtime.plan(model, params, **spec) is encoder
    for height, width in ((704, 1280), (448, 768), (1088, 1920)):
        assert runtime.plan(model, params, **{**spec, "height": height, "width": width}) is encoder
    assert encoder.active and encoder.packed and not encoder.multi_host
    assert encoder.buffer.frames is group and reductions == [group]
    assert encoder.video.local_group is None  # no multi-host stripe exchange
    assert encoder.audio == (tuple(range(16)), True)

    # One missing encoder must disable both device routes for the whole group.
    with monkeypatch.context() as patch:
        patch.setattr(postprocess.dist, "all_reduce", lambda ok, op, group: ok.zero_())
        assert not postprocess.VideoPostprocess(model, 217, backend).enabled
    with monkeypatch.context() as patch:
        patch.setattr(backend, "Encoder", None)
        assert not postprocess.VideoPostprocess(model, 217, backend).enabled

    with monkeypatch.context() as patch:
        patch.setattr(backend, "ColorConverter", None)
        assert postprocess.VideoPostprocess(model, 217, backend).streaming
    with monkeypatch.context() as patch:
        patch.setattr(kernels, "ops", None)
        fallback = postprocess.VideoPostprocess(model, 217, backend)
        assert fallback.streaming and not fallback.packed

    # Neither the streaming decoder nor the 4x4 color fallback may encode
    # mono as stereo or reinterpret a different decoder layout.
    for obj, attr, value in (
        (audio, "out_channels", 1),
        (vae, "num_res_blocks", 1),
        (vae, "patch_size", 1),
        (vae, "out_channels", 1),
        (vae, "latent_channels", 64),
        (vae.decoder, "block_in_channels", [640, 640, 320, 160, 80]),
        (vae.decoder, "temporal_upsample", [True, True, False, False, False]),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, attr, value)
            encoder = postprocess.VideoPostprocess(model, 217, backend)
            assert encoder.active and not encoder.streaming and encoder.color is None

    monkeypatch.setattr(kernels.ops, "xvae_available", lambda: False)
    vae._coords = lambda device: (0, 0, 2, 4)
    monkeypatch.setattr(collectives, "named_group_ranks", lambda *_: tuple(range(8)))
    encoder = postprocess.VideoPostprocess(model, 217, backend)
    assert encoder.streaming and not encoder.packed and encoder.audio == (tuple(range(8)), True)

    # Use the shapes supported by the A3 operator for each spatial grid.
    from xllm.python.parallel.vae_parallel import vae_hw_grid

    monkeypatch.setattr(kernels.ops, "xvae_available", lambda: True)
    monkeypatch.setattr(postprocess.dist, "broadcast", lambda ok, src, group: None)
    for size in (8, 16, 32, 48, 64):
        ranks = tuple(range(size))
        vae._coords = lambda device, n=size: (0, 0, *vae_hw_grid(n))
        monkeypatch.setattr(collectives, "named_group_ranks", lambda *_, r=ranks: r)
        monkeypatch.setattr(
            collectives, "world_topology", lambda n=size: [{"hostname": str(i // 16)} for i in range(n)]
        )
        encoder = postprocess.VideoPostprocess(model, 217, backend)
        assert encoder.streaming and encoder.packed
        assert encoder.multi_host == (size > 16)
        assert encoder.audio == (ranks[:16], True)
        if size > 16:
            assert encoder.local_rows == 2


def test_xvae_batches_wait_only_for_new_frame_ranges() -> None:
    from xllm.python.models.dit.pipelines.joyo_v2_postprocess import _Frames

    # Eight ranks publish 24 frames in groups of three. x264 consumes four at a time.
    buf = _Frames.__new__(_Frames)
    buf.timeout = 25
    buf.frames = torch.arange(24)
    buf.ready = set(range(0, 24, 3))
    batches = []
    buf.consume(batches, 0, 24, 3)
    assert not buf.ready
    assert torch.equal(torch.cat(batches), buf.frames)


def test_xvae_video_tile_preserves_upsample_order() -> None:
    from xllm.python.models.dit.autoencoders import xvae_streaming as streaming
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import UpsampleBlock

    # Run the temporal then the spatial stage, as in the video decoder.
    temporal = UpsampleBlock(32, 16, True, vae_group=None)
    spatial = UpsampleBlock(16, 8, False, vae_group=None)
    x = torch.randn(1, 32, 3, 4, 5)
    with torch.inference_mode():
        tiled = streaming.upsample(temporal, x)
        reference = temporal(x)
        torch.testing.assert_close(tiled, reference, rtol=0, atol=0)
        torch.testing.assert_close(streaming.upsample(spatial, tiled), spatial(reference), rtol=0, atol=0)


@pytest.mark.parametrize(
    "heights,widths",
    [([18, 18, 16, 16], [30] * 4), ([12] * 4 + [10] * 2, [16] * 4 + [14] * 4)],
)
def test_xvae_balance_preserves_image(monkeypatch: pytest.MonkeyPatch, heights: list[int], widths: list[int]) -> None:
    from xllm.python.models.dit.autoencoders import xvae_streaming as streaming
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import UpsampleBlock

    # Doubling each 34 x 60 latent tile leaves uneven rows on 4 x 4 and both axes uneven on 6 x 8.
    rows, cols = len(heights), len(widths)
    block = UpsampleBlock(16, 8, False, vae_group="dit_vae")
    image = torch.arange(68 * 120).view(1, 1, 1, 68, 120)
    sent = {}

    def send(x: torch.Tensor, peer: int, group: str) -> None:
        sent[rank, peer] = x

    def recv(buf: torch.Tensor, peer: int, group: str) -> torch.Tensor:
        edge = sent.pop((peer, rank))
        assert edge.shape == buf.shape
        return edge

    monkeypatch.setattr(collectives, "send", send)
    monkeypatch.setattr(collectives, "recv", recv)
    monkeypatch.setattr(block, "_rank", lambda device: rank)
    monkeypatch.setattr(block, "_coords", lambda device: (row, col, rows, cols))
    # Visit senders before receivers, starting from the top left.
    for row, strip in enumerate(image.split(heights, dim=3)):
        for col, tile in enumerate(strip.split(widths, dim=4)):
            rank = row * cols + col
            result = streaming.balance_spatial(tile, block, 34, 60)
            expected = image.tensor_split(rows, dim=3)[row].tensor_split(cols, dim=4)[col]
            assert torch.equal(result, expected)
    assert not sent


def test_xvae_unloadable_encoder_uses_native_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.models.dit.pipelines import joyo_v2_postprocess as postprocess

    (tmp_path / "xllm_xvae_encoder.py").write_text('raise ImportError("undefined symbol")')
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "xllm_xvae_encoder", raising=False)
    assert postprocess._encoder_type.__wrapped__(tuple) is tuple


def test_xvae_failed_request_does_not_reuse_old_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import select

    from xllm.python.models.dit.pipelines.joyo_v2_postprocess import _Frames

    buf = _Frames.__new__(_Frames)
    buf.total_frames = 2
    buf.storage = torch.arange(buf.total_frames * 6)
    buf.warmed_sizes = set()
    buf.generation = 1
    buf.ready = {0}
    read_fd, write_fd = os.pipe()
    poll = select.select
    monkeypatch.setattr(select, "select", lambda r, w, e, timeout: poll(r, w, e, 0))
    with os.fdopen(read_fd, "rb") as buf.pipe, os.fdopen(write_fd, "wb", buffering=0) as writer:
        writer.write(buf._notice.pack(1, 0))
        buf.begin(2, 2)
        writer.write(buf._notice.pack(2, 1))
        batches = []
        with pytest.raises(TimeoutError, match="Missing NV12 frame 0"):
            buf.consume(batches, 0, 2, 1)
        assert not batches
        writer.write(buf._notice.pack(2, 0))
        buf.consume(batches, 0, 2, 1)
        assert torch.equal(torch.cat(batches), buf.frames[:2])


def test_xvae_streaming_conv_preserves_history() -> None:
    from xllm.python.models.dit.autoencoders import xvae_streaming as streaming
    from xllm.python.models.dit.autoencoders.autoencoder_kl_xvae import CausalConv3d

    conv = CausalConv3d(4, 4, (3, 3, 3), (1, 1, 1), (1, 1, 1), None)
    x = torch.randn(1, 4, 8, 5, 6)
    history = {}
    with torch.inference_mode():
        parts = [streaming.conv(conv, part, history) for part in x.split([3, 1, 4], dim=2)]
        torch.testing.assert_close(torch.cat(parts, dim=2), conv(x))


@pytest.mark.parametrize("nv12", [False, True])
def test_xvae_publish_uneven_stripes(monkeypatch: pytest.MonkeyPatch, nv12: bool) -> None:
    from xllm.python.models.dit.pipelines import joyo_v2_postprocess as post

    encoder = post.VideoPostprocess.__new__(post.VideoPostprocess)
    encoder.multi_host, encoder.remote, encoder.root_only = True, False, False
    encoder.heights = (6, 4, 4)
    encoder.cross = object()
    events = []
    encoder.transfer = SimpleNamespace(synchronize=lambda: events.append("sync"))
    encoder.host_rgb = torch.empty(2, 14, 4, 3)
    encoder.buffer = SimpleNamespace(
        frames=torch.zeros(3, 21, 4),
        notify=lambda start: events.append(start),
        publish=lambda frames, start: events.append(start),
    )
    encoder.color = SimpleNamespace(convert=lambda x: x) if nv12 else None
    frames = torch.arange(2 * 14 * 4 * 3).float().reshape(2, 14, 4, 3)
    if nv12:
        frames = frames.reshape(2, 42, 4)[:, :21]
        y, uv = frames.split([14, 7], dim=1)
        parts = [torch.cat((a, b), dim=1) for a, b in zip(y.split([6, 4, 4], 1), uv.split([3, 2, 2], 1), strict=True)]
    else:
        parts = frames.split(encoder.heights, 1)

    def receive(dst, group, group_src):
        events.append(group_src)
        return SimpleNamespace(wait=lambda: dst.copy_(parts[group_src]))

    monkeypatch.setattr(post.dist, "irecv", receive)
    encoder._publish_stripes(parts[0], 1)
    assert events[-4:] == [1, 2, "sync", 1]
    torch.testing.assert_close(encoder.buffer.frames[1:] if nv12 else encoder.host_rgb, frames)
