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

"""Postprocessing for 241-frame video at 24 fps.

The output VAE group exchanges RGB tiles within each host and joins stripes
on the first host before chroma subsampling. Its ranks share about 721 MiB
of /dev/shm. The packed decoder requires the A3 XVAE ACLNN package on
every worker. Missing kernels select the streaming fallback for the group.

For multi-host VAE, set XLLM_XVAE_NV12_TRANSFER=1 on every worker to
halve stripe traffic using DVPP before transfer. The default keeps full-frame
swscale chroma filtering for pixel compatibility.

For one process per NPU with independent launchers, assign disjoint HCCL
listener ranges before exec. Use the local process index on the host, even
when every worker reports local_rank=0. For example, after reserving a free
range of 64 ports per process, use the following in the launch loop.

    export HCCL_IF_BASE_PORT=$((hccl_base + 64 * i))
    export ACL_OP_COMPILER_CACHE_MODE=enable
    export ACL_OP_COMPILER_CACHE_DIR="$cache_root/$soc/$cann_version"

Warm up each requested size once. The packed kernels use runtime tile
dimensions, but the remaining framework Conv3DV2 ops can still compile on
first use. Keep the cache on a writable volume across service restarts.

Optional encoder build, with the same environment as the main NPU build:

    cmake --build "$BUILD" --target xllm_xvae_encoder
    export PYTHONPATH="$BUILD/out:${PYTHONPATH:-}"

The private module requires static x264 0.164.3095. Omit its directory
from PYTHONPATH to keep the normal x264 pool. XLLM_XVAE_ENCODER_CPUS is
an optional comma-separated list of allowed CPU IDs for the video thread.
"""

from __future__ import annotations

import importlib.util
import math
import os
import secrets
import select
import struct
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from scripts.logger import logger
from xllm.python.distributed import collectives
from xllm.python.models.dit.autoencoders import xvae_streaming as streaming
from xllm.python.models.dit.pipelines.joyo_v2_media import AudioDecode
from xllm.python.npu_streams import vae_audio_stream
from xllm.python.parallel.vae_parallel import vae_extent

if TYPE_CHECKING:
    from xllm_dit_runtime import DiTForwardOutput

_MAX_PIXELS = max(h * w for h, w in streaming.DEVICE_SIZES)


@cache
def _encoder_type(default: type) -> type:
    if importlib.util.find_spec("xllm_xvae_encoder") is not None:
        try:
            from xllm_xvae_encoder import Encoder
        except (ImportError, OSError) as exc:
            logger.warning("Cannot load xllm_xvae_encoder, using the native x264 pool (%s)", exc)
        else:
            return Encoder
    return default


def _open_encoder(default: type, width: int, height: int):
    # This dedicated thread exits with the request. Never change the CPU mask
    # or memory policy of a model worker or a shared executor.
    cpus = os.environ.get("XLLM_XVAE_ENCODER_CPUS")
    if cpus:
        selected = {int(cpu) for cpu in cpus.split(",")}
        if not selected.issubset(os.sched_getaffinity(0)):
            raise ValueError("Video encoder CPU list exceeds the allowed CPU set")
        os.sched_setaffinity(0, selected)
    return _encoder_type(default)(width, height, 24, 44100)


class _Frames:
    """One private mapping per pipeline. Rank zero controls reuse between requests."""

    _notice = struct.Struct("<QB")

    def __init__(self, device, rank, chunks, group, convert_rgb):
        self.total_frames = sum(chunks)
        size = self.total_frames * _MAX_PIXELS * 3 // 2
        self.convert_rgb = convert_rgb
        self.generation = 0
        self.warmed_sizes: set[tuple[int, int]] = set()
        self.rank = rank
        self.ready = set()
        self.pipe = None
        self.frames = None
        # One nonce per group, never a shared hard-coded path. Only rank zero
        # creates the files. Remove both names once every rank holds a handle.
        key = torch.tensor([secrets.randbits(60)], device=device, dtype=torch.int64)
        dist.broadcast(key, 0, group=group)
        prefix = Path("/dev/shm") / f"xvae-{int(key.item()):015x}"
        notify = prefix.with_suffix(".fifo")
        created = False
        owned_pipe = False
        try:
            if rank == 0:
                try:
                    fd = os.open(prefix, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
                    created = True
                    try:
                        os.posix_fallocate(fd, 0, size)
                    finally:
                        os.close(fd)
                    os.mkfifo(notify, 0o600)
                    owned_pipe = True
                    self.pipe = os.fdopen(os.open(notify, os.O_RDWR | os.O_NONBLOCK), "rb", buffering=0)
                except OSError:
                    pass
            ok = torch.tensor([int(rank != 0 or self.pipe is not None)], device=device, dtype=torch.int32)
            dist.broadcast(ok, 0, group=group)
            if not ok.item():
                return
            try:
                if rank:
                    self.pipe = os.fdopen(os.open(notify, os.O_WRONLY | os.O_NONBLOCK), "wb", buffering=0)
                self.frames = torch.from_file(str(prefix), shared=True, size=size, dtype=torch.uint8).view(
                    self.total_frames, -1
                )
            except (OSError, RuntimeError):
                ok.zero_()
            dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
            if not ok.item():
                self.frames = None
        finally:
            if owned_pipe:
                notify.unlink()
            if created:
                prefix.unlink()
        if self.frames is not None:
            offset = 0
            for count in chunks:
                frames_per_rank = math.ceil(count / group.size())
                start = offset + frames_per_rank * rank
                if start < offset + count:
                    self.frames[start : min(start + frames_per_rank, offset + count)].zero_()
                offset += count
            self.storage = self.frames.view(-1)
            dist.barrier(group=group)

    def begin(self, height: int, width: int) -> None:
        # Reuse a single mapping and FIFO across resolutions. Frames must be
        # tightly packed for both swscale and x264, without a max-size stride.
        size = self.total_frames * height * width * 3 // 2
        self.frames = self.storage[:size].view(self.total_frames, height * 3 // 2, width)
        # Each rank enters encode once per request. A failed encoder can leave
        # both cached ranges and unread notifications from the previous video.
        self.timeout = 25 if (height, width) in self.warmed_sizes else 1200
        self.generation += 1
        self.ready.clear()

    def publish(self, rgb: torch.Tensor, start: int) -> None:
        self.convert_rgb(rgb, self.frames[start : start + len(rgb)])
        self.notify(start)

    def notify(self, start: int) -> None:
        # One atomic write below PIPE_BUF, even with multiple publishers.
        os.write(self.pipe.fileno(), self._notice.pack(self.generation, start))

    def consume(self, writer, base, count, frames_per_rank):
        index = base
        for start in range(base, base + count, 4):
            stop = min(start + 4, base + count)
            while index < stop:
                deadline = time.monotonic() + self.timeout
                while index not in self.ready:
                    timeout = deadline - time.monotonic()
                    if timeout <= 0 or not select.select([self.pipe], [], [], timeout)[0]:
                        raise TimeoutError(f"Missing NV12 frame {index}")
                    data = os.read(self.pipe.fileno(), self._notice.size * self.total_frames)
                    for generation, frame in self._notice.iter_unpack(data):
                        if generation > self.generation:
                            raise RuntimeError("XVAE frame publishers are out of sync")
                        if generation == self.generation:
                            self.ready.add(frame)
                self.ready.remove(index)
                index += frames_per_rank
            writer.append(self.frames[start:stop])


def _upsample(layer, weights, x):
    stride = layer.stride
    n = x.size(2)
    xt = x.transpose(1, 2).contiguous()
    y = torch.stack([torch.matmul(xt, w) for w in weights], 2)
    out = torch.cat((y[:, :1, :stride], y[:, 1:, :stride] + y[:, :-1, stride:], y[:, -1:, stride:]), 1)
    out = out.flatten(1, 2)[:, layer.padding : layer.padding + n * stride].transpose(1, 2).contiguous()
    return out + layer.bias.view(1, -1, 1)


class _AudioDecoder:
    def __init__(self, vae, rank, group):
        self.vae = vae
        self.rank = rank
        self.group = group
        self.weights = [
            [v.contiguous() for v in layer.upsample.weight_norm.unbind(2)] for layer in vae.decoder.layers[:2]
        ]
        # Two output convolutions span six samples per side. Each residual
        # stack adds 3 + 9 + 27. Round up at every transposed convolution.
        radius = 6
        for stride in reversed(vae.decoder_rates[4:]):
            radius = math.ceil((radius + 39) / stride) + 1
        self.context = 39 + radius + 3

    def decode(self, x):
        vae = self.vae
        d = vae.decoder
        length = x.size(-1)
        workers = self.group.size()
        begin = length * self.rank // workers
        end = length * (self.rank + 1) // workers
        y = d.first_conv(vae.post_quant_conv(x.to(vae.compute_dtype)))
        scale = 1
        for i, layer in enumerate(d.layers):
            up = layer.upsample
            y = layer.snake(y)
            if i < 2:
                y = _upsample(up, self.weights[i], y)
            elif (
                length * scale >= 8192
                and up.stride in (2, 4)
                and up.padding == up.stride // 2
                and up.output_padding == 0
            ):
                y = up._phase_conv(y, weight=up.weight_norm)
            else:
                y = up(y)
            scale *= up.stride
            if i == 3:
                left = max(0, begin * scale - self.context)
                right = min(y.size(-1), end * scale + self.context)
                y = y[:, :, left:right].contiguous()
                first = begin * scale - left
                last = end * scale - left
            elif i > 3:
                first *= up.stride
                last *= up.stride
            y = layer.res9(layer.res3(layer.res1(y)))
        y = d.out_conv1(d.out_snake1(y))
        y = torch.tanh(d.out_conv2(d.out_snake2(y)))[:, :, first:last]
        parts = [(length * (i + 1) // workers - length * i // workers) * vae.hop_length for i in range(workers)]
        size = max(parts)
        buf = y.new_zeros((2, size))
        buf[:, : parts[self.rank]].copy_(y.squeeze(0))
        gathered = y.new_empty((workers * 2, size))
        dist.all_gather_into_tensor(gathered, buf, group=self.group)
        if self.rank == 0:
            return torch.cat([row[:, :n] for row, n in zip(gathered.view(workers, 2, size), parts, strict=True)], dim=1)


def _host_width(ranks, cols):
    """Use host-local stripes only when every host owns complete consecutive rows."""
    topology = collectives.world_topology()
    if not topology:
        return 1
    hosts = [topology[r]["hostname"] for r in ranks]
    width = hosts.count(hosts[0])
    if width % cols or len(hosts) % width:
        return 1
    if any(len(set(hosts[i : i + width])) != 1 for i in range(0, len(hosts), width)):
        return 1
    return width


def _stripe_heights(height: int, rows: int, local_rows: int, balanced: bool) -> tuple[int, ...]:
    scale = 16 if balanced else 32
    length = height // scale
    return tuple(
        scale * (vae_extent(length, i + local_rows, rows)[0] - vae_extent(length, i, rows)[0])
        for i in range(0, rows, local_rows)
    )


class VideoPostprocess:
    """Frame streaming or device color conversion with host MP4 encoding."""

    @staticmethod
    def supports_request(model, height: int, width: int, frames: int, fps: float) -> bool:
        return streaming.supports_device_frames(model.vae, model.device, height, width, frames, fps)

    @property
    def enabled(self) -> bool:
        # Non-owner groups must skip decoding even if the owner uses raw frames.
        return not self.active or self.streaming or self.color is not None

    def __init__(self, model, audio_length: int, backend: ModuleType) -> None:
        device = model.device
        self.vae = model.vae
        ranks = collectives.named_group_ranks(self.vae.vae_group, device)
        # Decode once in the VAE group that owns the output rank.
        self.active = not ranks or 0 in ranks
        self.streaming = False
        self.packed = False
        self.buffer = None
        self.color = None
        self.host_rgb = None
        if not self.active or not ranks:
            return
        # Both MP4 paths expect stereo. The packed decoder also uses fixed block
        # indices and a fixed RGB patch layout. Leave other models to vae.decode().
        self.encoder = backend.Encoder
        supported = (
            self.encoder is not None
            and model.audio_vae.out_channels == 2
            and self.vae.latent_channels == 128
            and self.vae.out_channels == 3
            and self.vae.patch_size == 2
            and self.vae.num_res_blocks == 2
            and self.vae.decoder.block_in_channels == [1280, 1280, 640, 320, 160]
            and self.vae.decoder.temporal_upsample == [False, True, True, False, False]
        )
        group = collectives.named_group(self.vae.vae_group, device)
        self.rank = self.vae._rank(device)
        self._output_rank = model._output_rank
        self.vae_size = len(ranks)
        _, _, rows, cols = self.vae._coords(device)
        self.local_size = _host_width(ranks, cols)
        self.multi_host = self.vae_size > self.local_size
        self.remote = self.rank >= self.local_size
        self.root_only = self.multi_host and self.local_size == 1
        eligible = (
            supported
            and model.audio_vae.sampling_rate == 44100
            and audio_length == 217
            and model.audio_vae.hop_length == 2048
            and model.latent_channels == 128
            and self.vae.compute_dtype == torch.bfloat16
            and model.audio_vae.compute_dtype == torch.float32
            and tuple(model.audio_vae.decoder_rates[:2]) == (8, 8)
        )
        # Decide once for the entire VAE group before starting any decoder.
        packed = False
        if eligible and not self.root_only:
            from xllm.python.models.dit.autoencoders.xvae_packed_kernels import supports_grid

            # One cached encoder serves all supported resolutions.
            packed = all(supports_grid(rows, cols, h, w) for h, w in streaming.DEVICE_SIZES)
        color = supported and not self.multi_host and (rows, cols) == (4, 4) and backend.ColorConverter is not None
        nv12 = (
            packed
            and self.multi_host
            and backend.ColorConverter is not None
            and os.getenv("XLLM_XVAE_NV12_TRANSFER") == "1"
        )
        ok = torch.tensor([eligible, packed, color, nv12], device=device, dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group)
        eligible, packed, color, nv12 = ok.tolist()
        if not (eligible or color):
            return
        self.transfer = torch.npu.Stream(device=device)
        if eligible:
            self._setup(model, device, ranks, group, rows, cols, bool(packed))
        if self.streaming and nv12:
            self.color = backend.ColorConverter()
        elif self.buffer is None and color:
            self.color = backend.ColorConverter()
            self.audio_vae = model.audio_vae

    def _setup(self, model, device, ranks, group, rows, cols, packed):
        if packed:
            from xllm.python.models.dit.autoencoders.xvae_packed import TAIL, PackedXVAEDecoder

            self.chunks = TAIL
        else:
            # Bound per-rank activations for small VAE groups. Preserve causal
            # history across batches and discard transport padding on delivery.
            batch = min(24, self.local_size)
            self.chunks = tuple(min(batch, 241 - i) for i in range(0, 241, batch))
        size = self.local_size
        start = self.rank // size * size
        local_ranks = ranks[start : start + size]
        local = dist.new_group(local_ranks, use_local_synchronization=True) if self.multi_host else group
        if not self.remote:
            self.buffer = _Frames(device, self.rank, self.chunks, local, self.encoder.convert_rgb)
        ok = torch.tensor([int(self.remote or self.buffer.frames is not None)], device=device, dtype=torch.int32)
        if self.multi_host:
            dist.broadcast(ok, 0, group=group)
        if not ok.item():
            self.buffer = None
            return
        self.local_group = None
        if self.multi_host and not self.root_only:
            self.local_group = local
            self.rows = rows
            self.local_rows = size // cols
            self.balanced = rows > 1 and cols in (4, 8) and rows <= 8
            self.cross = dist.new_group(ranks[self.rank % size :: size], use_local_synchronization=True)
        self.packed = packed
        if packed:
            self.video = PackedXVAEDecoder(self.vae, device, self.local_group)
        # c10d hashes the local group count into new group names. Keep that
        # count aligned across hosts when a decoder is constructed again.
        audio_group = dist.new_group(local_ranks, use_local_synchronization=True)
        self.audio = None if self.remote else _AudioDecoder(model.audio_vae, self.rank, audio_group)
        self.streaming = True

    def run(self, latent: torch.Tensor, audio_latents: torch.Tensor, start: float) -> DiTForwardOutput:
        if self.streaming:
            result = self.encode(latent, audio_latents)
        else:
            result = self.encode_frames(latent, audio_latents)
        logger.info(
            "[joyo-dvpp] packed=%s vae_size=%d frames=241 nv12_transfer=%s time=%.3f s",
            self.packed,
            self.vae_size,
            self.multi_host and self.color is not None,
            time.perf_counter() - start,
        )
        return result

    def encode_frames(self, latent: torch.Tensor, audio_latents: torch.Tensor) -> DiTForwardOutput:
        """Convert whole frames on each device and overlap host encoding with the next XVAE chunk."""
        from xllm_dit_runtime import DiTForwardOutput

        result = DiTForwardOutput()
        group = self.vae.vae_group
        height, width = (dim * self.vae.scale_factor_spatial for dim in latent.shape[-2:])
        writer = self.encoder(width, height, 24, self.audio_vae.sampling_rate) if self._output_rank else None
        pending = deque()
        frames = 0
        device = latent.device
        stream = torch.npu.current_stream(device)

        def encode_video(chunk: torch.Tensor, ready: torch.npu.Event) -> None:
            torch.npu.set_device(device)
            with torch.inference_mode(), torch.npu.stream(self.transfer):
                self.transfer.wait_event(ready)
                chunk.record_stream(self.transfer)
                frames_cpu = chunk.cpu()
            writer.append(frames_cpu)

        def encode_audio(samples: torch.Tensor) -> None:
            torch.npu.set_device(device)
            with torch.inference_mode(), torch.npu.stream(vae_audio_stream(device)):
                samples = samples.squeeze(0).float().contiguous().cpu()
            writer.write_audio(samples)

        with ThreadPoolExecutor(max_workers=1) as video, ThreadPoolExecutor(max_workers=1) as audio:
            # XDAC is local. Only the output rank needs a waveform for the AAC stream.
            if writer is not None:
                waveform = AudioDecode(self.audio_vae, lambda: audio_latents)
                waveform.start()
                encoded_audio = audio.submit(encode_audio, waveform.samples)
            for rgb in streaming.decode_rgb_frames(self.vae, latent):
                if rgb is None:
                    continue
                # VPC copies outside torch stream ordering. Wait for RGB and the preceding
                # collective before allowing VPC to reuse any NV12 storage.
                stream.synchronize()
                local = self.color.convert(rgb)
                if local.size(0) > 1:
                    local = collectives.all_gather(local, 0, self.vae_size, group)
                if writer is None:
                    continue
                if len(pending) == 2:
                    pending.popleft().result()
                pending.append(video.submit(encode_video, local, stream.record_event()))
                frames += local.size(0)
            if writer is not None:
                for chunk in pending:
                    chunk.result()
                if frames != 241:
                    raise RuntimeError(f"Expected 241 frames, got {frames}")
                encoded_audio.result()
                result.tensors = [writer.finish()]
                result.encoded_video = True
        return result

    def _publish_stripes(self, rgb: torch.Tensor, start: int) -> None:
        if not self.multi_host or self.root_only:
            self.buffer.publish(rgb.cpu(), start)
            return
        if self.color is not None:
            # DVPP runs outside the torch stream. Only wait for this batch.
            self.transfer.synchronize()
            local = self.color.convert(rgb)
        else:
            local = rgb
        if self.remote:
            dist.send(local, group=self.cross, group_dst=0)
            return

        # Post both receives before copying the output host's own rows.
        received = []
        for host, height in enumerate(self.heights[1:], 1):
            rows = height * 3 // 2 if self.color is not None else height
            stripe = local.new_empty((len(local), rows, *local.shape[2:]))
            received.append((stripe, dist.irecv(stripe, group=self.cross, group_src=host)))

        if self.color is None:
            frames = self.host_rgb[: len(local)]
        else:
            frames = self.buffer.frames[start : start + len(local)]
        offset = 0
        for height, (stripe, work) in zip(self.heights, [(local, None), *received], strict=True):
            if work is not None:
                work.wait()
            for dst, src in zip(frames, stripe, strict=True):
                dst[offset : offset + height].copy_(src[:height], non_blocking=True)
                if self.color is not None:
                    # NV12 stores all Y rows before the interleaved UV plane.
                    uv = sum(self.heights) + offset // 2
                    dst[uv : uv + height // 2].copy_(src[height:], non_blocking=True)
            offset += height
        self.transfer.synchronize()
        if self.color is None:
            self.buffer.publish(frames, start)
        else:
            self.buffer.notify(start)

    def encode(self, latent, audio_latents):
        from xllm_dit_runtime import DiTForwardOutput

        device = latent.device
        main = torch.npu.current_stream(device)
        side = vae_audio_stream(device)
        height, width = (dim * self.vae.scale_factor_spatial for dim in latent.shape[-2:])
        if self.buffer is not None:
            self.buffer.begin(height, width)
        if self.local_group is not None and not self.remote:
            self.heights = _stripe_heights(height, self.rows, self.local_rows, self.balanced)
            if self.color is None and (self.host_rgb is None or self.host_rgb.shape[1:3] != (height, width)):
                batch = math.ceil(max(self.chunks) / self.local_size)
                self.host_rgb = torch.empty((batch, height, width, 3), dtype=torch.uint8, pin_memory=True)
        driver = self.rank == 0
        transfers, pending = deque(), deque()

        def audio_work(ready):
            torch.npu.set_device(device)
            with torch.inference_mode(), torch.npu.stream(side):
                side.wait_event(ready)
                audio_latents.record_stream(side)
                samples = self.audio.decode(audio_latents)
                if not driver:
                    side.synchronize()
                    return
                samples = samples.float().contiguous().cpu()
            created.result().write_audio(samples)

        def transfer(rgb, ready, base, n):
            torch.npu.set_device(device)
            frames_per_rank = math.ceil(n / self.local_size)
            loc = (self.rank % self.local_size) * frames_per_rank
            if loc >= n:
                return
            with torch.inference_mode(), torch.npu.stream(self.transfer):
                self.transfer.wait_event(ready)
                rgb.record_stream(self.transfer)
                self._publish_stripes(rgb[: n - loc], base + loc)
            if driver:
                if len(pending) == 3:
                    pending.popleft().result()
                pending.append(video.submit(self.buffer.consume, created.result(), base, n, frames_per_rank))

        with ThreadPoolExecutor(1) as video, ThreadPoolExecutor(1) as audio, ThreadPoolExecutor(1) as io:
            created = video.submit(_open_encoder, self.encoder, width, height) if driver else None
            aac = None

            def launch():
                nonlocal aac
                if not self.remote:
                    aac = audio.submit(audio_work, main.record_event())

            cursor = 0
            if self.packed:
                decoded = self.video.decode(latent, launch)
            else:
                decoded = streaming.decode_rgb_frames(
                    self.vae,
                    latent,
                    launch,
                    slice_frames=self.chunks[0],
                    local_group=self.local_group,
                    root_only=self.root_only,
                )
            for rgb, n in zip(decoded, self.chunks, strict=True):
                if rgb is not None:
                    if len(transfers) >= 3:
                        transfers.popleft().result()
                    transfers.append(io.submit(transfer, rgb, main.record_event(), cursor, n))
                cursor += n
            for f in transfers:
                f.result()
            for f in pending:
                f.result()
            if aac is not None:
                aac.result()
            result = DiTForwardOutput()
            if driver:
                result.tensors = [video.submit(created.result().finish).result()]
                self.buffer.warmed_sizes.add((height, width))
                result.encoded_video = True
            return result
