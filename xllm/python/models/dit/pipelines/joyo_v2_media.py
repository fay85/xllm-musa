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

"""Select the JoyOV2 output path independently of the denoising mesh."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING

import torch

from xllm.python.npu_streams import vae_audio_stream

if TYPE_CHECKING:
    from xllm_dit_runtime import DiTGenerationParams

    from xllm.python.models.dit.pipelines.joyo_v2 import JoyOV2Pipeline
    from xllm.python.models.dit.pipelines.joyo_v2_postprocess import VideoPostprocess


class AudioDecode:
    """Track the side-stream work for a single request, including the driver's wait."""

    def __init__(self, decoder, prepare: Callable[[], torch.Tensor]) -> None:
        self.decoder = decoder
        self.prepare = prepare
        self.samples = None
        self.ready = None
        self.wait_start = None
        self.wait_end = None

    def start(self) -> None:
        if self.samples is not None:
            return
        latent = self.prepare()
        side = vae_audio_stream(latent.device)
        side.wait_event(torch.npu.current_stream(latent.device).record_event())
        latent.record_stream(side)
        with torch.npu.stream(side):
            self.samples = self.decoder.decode(latent)
        self.ready = side.record_event()

    def join(self, measure: bool) -> torch.Tensor | None:
        # Some decoders do not invoke the head callback. In that case the
        # caller decodes audio after the video tensors have been released.
        if self.samples is None:
            return None
        main = torch.npu.current_stream(self.samples.device)
        if measure:
            self.wait_start = main.record_event()
        main.wait_event(self.ready)
        self.samples.record_stream(main)
        if measure:
            self.wait_end = main.record_event()
        return self.samples

    def wait_seconds(self) -> float:
        if self.wait_start is None:
            return 0.0
        return self.wait_start.elapsed_time(self.wait_end) / 1000.0


class MediaRuntime:
    """No encoder means distributed VAE tensors, optionally muxed later by FFmpeg."""

    def __init__(self, dual_stream: bool, backend: ModuleType | None = None) -> None:
        self.dual_stream = dual_stream
        self._backend = backend
        self._encoder: VideoPostprocess | None = None

    def plan(
        self,
        model: JoyOV2Pipeline,
        params: DiTGenerationParams,
        *,
        height: int,
        width: int,
        frames: int,
        fps: float,
        audio_length: int,
    ) -> VideoPostprocess | None:
        if self._backend is None or params.num_videos_per_prompt != 1 or not torch.distributed.is_initialized():
            return None

        from xllm.python.models.dit.pipelines.joyo_v2_postprocess import VideoPostprocess

        if not VideoPostprocess.supports_request(model, height, width, frames, fps):
            return None
        # The supported video shape, rate and model fix the audio length.
        # Cache group resources, never a request's writer or encoded bytes.
        if self._encoder is None:
            self._encoder = VideoPostprocess(model, audio_length, self._backend)
        return self._encoder if self._encoder.enabled else None


def create_media_runtime(config: dict, device: torch.device) -> MediaRuntime:
    # A CPU media backend can still overlap video and audio VAE on the NPU.
    dual_stream = device.type == "npu" and bool(config.get("vae_dual_stream", True))
    if not dual_stream or config.get("media_backend") != "device":
        return MediaRuntime(dual_stream)

    from xllm.python.platform import Platform

    if not Platform.is_ascend_a3():
        return MediaRuntime(dual_stream)

    from xllm_dit_runtime import video_backend

    return MediaRuntime(dual_stream, video_backend)
