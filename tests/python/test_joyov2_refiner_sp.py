"""SP stage boundaries and output heads preserve packed model semantics."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


@pytest.fixture
def joyov2_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    from xllm.python import distributed

    monkeypatch.setattr(
        distributed,
        "__path__",
        [str(Path(__file__).parents[2] / "xllm/python/distributed")],
        raising=False,
    )
    from xllm.python.models.dit.transformers import common, joyo_v2

    monkeypatch.setattr(common, "_kernels_checked", True)
    monkeypatch.setattr(common, "_kernels_module", None)
    return joyo_v2


def test_mega_moe_ec_checkpoint_reload(joyov2_module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    from xllm.python.kernels_npu.moe import pack_expert_weight_nz

    monkeypatch.setattr(joyov2_module.kernels, "pack_expert_weight_nz", pack_expert_weight_nz, raising=False)
    weights = {
        "gate.weight": torch.randn(16, 32),
        "experts.w1": torch.randn(16, 32, 32),
        "experts.w2": torch.randn(16, 32, 16),
        "shared_expert.w1.weight": torch.randn(64, 32),
        "shared_expert.w2.weight": torch.randn(32, 32),
        "shared_expert.gate.weight": torch.randn(1, 32),
    }
    shard = SimpleNamespace(has=weights.__contains__, get_tensor=weights.__getitem__)
    for nz in (False, True):
        ff = joyov2_module.JoyOV2MoEFeedForward(32, 16, 16, 0.125, 32, 1.0, expert_weight_nz=nz, mega_moe_ec_ep=2)
        ff.bfloat16()
        ff.load_weights([shard], 0, 1)
        gate = torch.nn.functional.pad(weights["shared_expert.gate.weight"].bfloat16(), (0, 0, 0, 15))
        expected = pack_expert_weight_nz(gate.unsqueeze(0))[0] if nz else gate
        assert torch.equal(ff.shared_gate.weight, expected)
        saved = [p.detach().clone() for p in ff.parameters()]
        ff.load_weights([shard], 0, 1)
        assert all(torch.equal(a, b) for a, b in zip(saved, ff.parameters(), strict=True))
        original = weights.pop("shared_expert.gate.weight")
        weights["gate.weight"].neg_()
        with pytest.raises(RuntimeError, match="shared_expert.gate"):
            ff.load_weights([shard], 0, 1)
        assert all(torch.equal(a, b) for a, b in zip(saved, ff.parameters(), strict=True))
        weights["shared_expert.gate.weight"] = original
        ff._mega_moe_ec_rolling = True
        with pytest.raises(RuntimeError, match="rolling slots"):
            ff.load_weights([shard], 0, 1)


def test_mega_moe_ec_topology(joyov2_module: ModuleType) -> None:
    validate = joyov2_module._validate_mega_moe_ec_topology
    # A standalone host may lack SuperPod IDs but must have distinct physical devices.
    validate([[-1, -1, -1, 0, 17], [-1, -1, -1, 1, 17]], 2)
    with pytest.raises(RuntimeError, match="server"):
        validate([[-1, -1, -1, 0, 17], [-1, -1, -1, 1, 18]], 2)
    with pytest.raises(RuntimeError, match="server"):
        validate([[2, 1, -1, 0, 17], [3, 2, -1, 1, 17]], 2)
    with pytest.raises(RuntimeError, match="SuperPod"):
        validate([[2, 1, 0, 0, 17], [3, 1, 1, 1, 17]], 1)
    with pytest.raises(RuntimeError, match="physical NPU"):
        validate([[2, 1, 0, 0, 17], [2, 1, 0, 0, 17]], 2)
    with pytest.raises(RuntimeError, match="host-local"):
        validate([[2, 1, 0, 0, 17], [2, 2, 1, 1, 18]], 2)


@torch.no_grad()
def test_mega_moe_ec_peer_failure_and_reset(joyov2_module: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from contextlib import ExitStack
    from threading import Lock
    from unittest.mock import Mock

    j = joyov2_module
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    monkeypatch.setattr(j.collectives, "named_group", lambda *_: group)
    model = SimpleNamespace(
        training=False,
        sp_size=2,
        sp_group="dit_sp",
        top_p=0.5,
        routed_scaling_factor=1.0,
        use_mega_moe_ec=True,
        _mega_moe_ec_shape=(2, 16, 32, 16, 32),
        _mega_moe_ec_nz=True,
        _mega_moe_ec_lock=Lock(),
        _mega_moe_ec_group=group,
        _mega_moe_ec_window=None,
    )
    ids = torch.zeros(4, dtype=torch.long)
    mix = j.AttentionMeta((4,), ids, 2, ids, ids, (0, 4))
    meta = j.PackedAttentionMeta(mix, mix, None, mix)
    window = SimpleNamespace(missing_peer=-1, close=Mock())
    mismatch = True

    def reduce(values: torch.Tensor, **kwargs: object) -> None:
        values[0] = 1  # Another rank requested a rebuild.
        if mismatch:
            values[1] += 1

    def gather(output: torch.Tensor, local: torch.Tensor, **kwargs: object) -> None:
        output.copy_(local.new_tensor([-1, 0]))  # Only the other rank lacks a mapping.

    def open_window(*args: object) -> object:
        agree = args[-2]
        assert callable(agree) and agree((2, 16, 16, 1024), False)
        return window

    monkeypatch.setattr(dist, "all_reduce", reduce)
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    api = SimpleNamespace(open=open_window)
    monkeypatch.setitem(sys.modules, "xllm_runtime", SimpleNamespace(MegaMoEECWindow=api))
    prepare = j.JoyOV2Transformer3DModel.prepare_mega_moe_ec
    with pytest.raises(RuntimeError, match="same model"), ExitStack() as stack:
        prepare(model, meta, stack)
    mismatch = False
    with pytest.raises(RuntimeError, match="rank 1 to peer 0"), ExitStack() as stack:
        prepare(model, meta, stack)
    window.close.assert_called_once()
    assert model._mega_moe_ec_window is None


def test_ulysses_rejects_kv_heads_not_divisible_by_sp(
    joyov2_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def group_size(name: str, _device: torch.device) -> int:
        return 3 if name == joyov2_module.SP_GROUP else 1

    monkeypatch.setattr(joyov2_module.collectives, "named_group", lambda *_args: None)
    monkeypatch.setattr(joyov2_module.collectives, "named_group_size", group_size)
    config = {
        "hidden_size": 24,
        "num_attention_heads": 6,
        "num_kv_heads": 2,
        "head_dim": 4,
    }

    with pytest.raises(ValueError, match="attention and KV heads divisible"):
        joyov2_module.JoyOV2Transformer3DModel(
            config,
            sp_group=joyov2_module.SP_GROUP,
            device=torch.device("cpu"),
        )


def _check_refiner(rank: int, world: int, rendezvous: str, modulation: bool, mode: str) -> None:
    # The fresh Gloo worker uses the CPU reference kernels.
    import xllm.python

    xllm.python.kernels = None
    from xllm.python.models.dit.transformers.joyo_v2 import (
        AttentionMeta,
        JoyOV2Transformer3DModel,
        JoyOV2TransformerBlock,
        RopeMeta,
        _build_rope_tables,
    )
    from xllm.python.models.dit.transformers.joyo_v2 import (
        collectives as joyo_collectives,
    )
    from xllm.python.parallel import SequenceParallelMixin, sequence_parallel

    torch.set_num_threads(1)
    torch.manual_seed(17)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60))
    for module in {joyo_collectives, sequence_parallel.collectives}:
        module._groups[("dit_sp", "cpu")] = dist.group.WORLD
    model = JoyOV2Transformer3DModel.__new__(JoyOV2Transformer3DModel)
    torch.nn.Module.__init__(model)
    model._native_qkv_enabled = False
    model._rolling_weights = None
    SequenceParallelMixin.__init__(model, sp_group="dit_sp")
    model._native_qkv_enabled = False
    model._rolling_weights = None
    blocks = torch.nn.ModuleList(
        JoyOV2TransformerBlock(
            hidden_size=32,
            num_heads=8,
            num_kv_heads=4,
            head_dim=4,
            ffn_hidden_size=64,
            norm_eps=1e-6,
            sandwich_norm=True,
            modulation=modulation,
            use_moe=False,
            moe_hidden_size=32,
            num_experts=4,
            top_p=0.5,
            share_expert_dim=32,
            routed_scaling_factor=1.0,
            sp_group="dit_sp",
            sp_mode=mode,
        )
        for _ in range(2)
    )
    embedder = torch.nn.Linear(16, 32)
    with torch.no_grad():
        for parameter in blocks.parameters():
            parameter.uniform_(-0.2, 0.2)
        for lengths in ([5, 4], [1], [3, 1]):
            seqlens = torch.tensor(lengths, dtype=torch.int32)
            hidden = torch.randn(sum(lengths), 16)
            phase = torch.randn(sum(lengths), 2)
            freqs = torch.cat([phase.cos(), phase.sin()], dim=-1)
            timestep = torch.randn(len(lengths), 192) if modulation else None
            position_id = torch.zeros(3, sum(lengths), dtype=torch.int64)
            full_meta = AttentionMeta.from_rope_meta(RopeMeta(seqlens, position_id), 1, freqs=freqs)
            sp_meta = AttentionMeta.from_rope_meta(RopeMeta(seqlens, position_id), world, freqs=freqs)
            full_rope = _build_rope_tables(freqs, hidden.dtype)
            expected = embedder(hidden).unsqueeze(0)
            for block in blocks:
                expected = block(expected, timestep, full_rope, full_meta)

            def check_metadata(
                module: torch.nn.Module,
                args: tuple,
                kwargs: dict[str, torch.Tensor],
                *,
                expected_freqs: torch.Tensor = freqs,
                expected_valid_length: int = sum(lengths),
            ) -> None:
                local_hidden, _, local_rope, block_meta = args
                local_cos, local_sin = local_rope
                assert local_cos.size(0) == 1
                assert local_sin.size(0) == 1
                expected_cos, expected_sin = expected_freqs.chunk(2, dim=-1)
                expected_local_cos = torch.zeros_like(local_cos[0])
                expected_local_sin = torch.zeros_like(local_sin[0])
                global_start = rank * local_hidden.size(1)
                chunk_cos = expected_cos[global_start : global_start + local_hidden.size(1)]
                chunk_sin = expected_sin[global_start : global_start + local_hidden.size(1)]
                expected_local_cos[: chunk_cos.size(0)] = chunk_cos
                expected_local_sin[: chunk_sin.size(0)] = chunk_sin
                torch.testing.assert_close(local_cos[0], expected_local_cos, rtol=0, atol=0)
                torch.testing.assert_close(local_sin[0], expected_local_sin, rtol=0, atol=0)
                assert block_meta.sp_size == world
                assert block_meta.valid_length == expected_valid_length
                if modulation and world > 1:
                    assert kwargs["token_sample_ids"].numel() == local_hidden.size(1)

            embedded_lengths: list[int] = []

            def check_embedding(
                module: torch.nn.Module,
                args: tuple,
                *,
                observed: list[int] = embedded_lengths,
            ) -> None:
                observed.append(args[0].size(0))

            handles = [block.register_forward_pre_hook(check_metadata, with_kwargs=True) for block in blocks]
            embedding_handle = embedder.register_forward_pre_hook(check_embedding)
            with patch.object(model, "_gather", wraps=model._gather) as gather:
                actual = model._run_sp_stage(
                    blocks,
                    hidden,
                    timestep,
                    sp_meta,
                    embedder=embedder,
                )
            assert gather.call_count == (1 if world > 1 else 0)
            embedding_handle.remove()
            local_length = (sum(lengths) + world - 1) // world
            assert embedded_lengths == [local_length]
            assert actual.shape == (1, sum(lengths), 32)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

            # Mix uses the same full-sequence boundary without an embedder.
            embedded = embedder(hidden)
            with patch.object(model, "_gather", wraps=model._gather) as gather:
                actual = model._run_sp_stage(blocks, embedded, timestep, sp_meta)
            assert gather.call_count == (1 if world > 1 else 0)
            for handle in handles:
                handle.remove()
            assert actual.shape == (1, sum(lengths), 32)
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["ulysses"])
@pytest.mark.parametrize("world", [1, 4])
@pytest.mark.parametrize("modulation", [False, True])
def test_refiner_sp_matches_full_sequence(
    tmp_path: Path, joyov2_module: ModuleType, world: int, modulation: bool, mode: str
) -> None:
    mp.spawn(
        _check_refiner,
        args=(world, (tmp_path / "rendezvous").as_uri(), modulation, mode),
        nprocs=world,
        join=True,
    )


@pytest.mark.parametrize(
    ("lengths", "expected_ids"),
    [
        ([[2, 1], [7, 5], [1, 3]], [0, 1, *range(100, 107), 200, 2, *range(107, 112), 201, 202, 203]),
        ([[1], [1]], [0, 100]),
        ([[0, 2], [3, 4], [0, 1]], [100, 101, 102, 0, 1, 103, 104, 105, 106, 200]),
    ],
)
def test_full_modalities_preserve_sample_order(
    joyov2_module: ModuleType, lengths: list[list[int]], expected_ids: list[int]
) -> None:
    streams = [
        (torch.arange(sum(lens)).float() + stream * 100).unsqueeze(1).expand(-1, 3)
        for stream, lens in enumerate(lengths)
    ]
    packed = joyov2_module.JoyOV2Transformer3DModel._pack_modalities(streams, lengths)
    expected = torch.tensor(expected_ids).float().unsqueeze(1).expand(-1, 3)
    torch.testing.assert_close(packed, expected, rtol=0, atol=0)

    from xllm.python.models.dit.transformers.joyo_sp_output_layout import JoyoSPOutputLayout

    # Compare output ownership with independently labelled packed tokens,
    # including empty modalities, multiple samples and padding-only spans.
    for rank in range(4):
        layout = JoyoSPOutputLayout.from_lengths(lengths, 4, rank)
        actual_kinds = torch.full((layout.shard_rows,), -1, dtype=torch.int64)
        for modality, start, rows in layout.projection_segments:
            actual_kinds[start : start + rows] = modality
        expected_kinds = torch.full_like(actual_kinds, -1)
        start = rank * layout.shard_rows
        valid = max(0, min(layout.shard_rows, packed.size(0) - start))
        expected_kinds[:valid] = packed[start : start + valid, 0].to(torch.int64) // 100
        expected_kinds[expected_kinds == 0] = -1
        torch.testing.assert_close(actual_kinds, expected_kinds, rtol=0, atol=0)


def _check_sp_wrapper(rank: int, world: int, rendezvous: str) -> None:
    from xllm.python.parallel import SequenceParallelMixin, sequence_parallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=60))
    sequence_parallel.collectives._groups[("dit_sp", "cpu")] = dist.group.WORLD
    wrapper = SequenceParallelMixin(sp_group="dit_sp")

    def forward(local: dict[str, torch.Tensor]) -> dict[str, tuple[torch.Tensor, int]]:
        return {"x": (local["x"] + 5, -1)}

    # Includes a sequence shorter than SP, divisible lengths, and successive
    # requests with different padding so metadata cannot leak between calls.
    for length in (9, 1, 8, 3):
        x = torch.arange(3 * length).reshape(3, length).float()
        gathered, dim = wrapper.sequence_parallel_forward({"x": (x, -1)}, forward)["x"]
        assert dim == -1
        torch.testing.assert_close(gathered, x + 5, rtol=0, atol=0)
    dist.destroy_process_group()


def test_sp_wrapper_gathers_full_outputs(tmp_path: Path, joyov2_module: ModuleType) -> None:
    mp.spawn(_check_sp_wrapper, args=(4, (tmp_path / "wrapper").as_uri()), nprocs=4, join=True)


@pytest.mark.parametrize("has_audio", [True, False])
@torch.no_grad()
def test_rolling_refiner_cache_and_audio_residency(joyov2_module: ModuleType, has_audio: bool) -> None:
    config = {
        "hidden_size": 32,
        "num_attention_heads": 8,
        "num_kv_heads": 4,
        "head_dim": 4,
        "ffn_hidden_size": 64,
        "text_dim": 16,
        "latent_channels": 16,
        "num_layers": 1,
        "num_encoder_layers": 2,
        "mrope_section": [2, 0, 0],
    }
    model = joyov2_module.JoyOV2Transformer3DModel(config, dtype=torch.float32)
    for parameter in model.parameters():
        parameter.uniform_(-0.2, 0.2)

    def rope(length: int) -> tuple:
        return joyov2_module.RopeMeta(torch.tensor([length]), torch.zeros(3, length, dtype=torch.long))

    meta = joyov2_module.build_packed_attention_meta(
        joyov2_module.PackedRopeMeta(rope(3), rope(5), rope(2) if has_audio else None, rope(10 if has_audio else 8)),
        sp_size=1,
        compute_freqs=model.compute_freqs_cis,
    )
    pixels, text, timestep = torch.randn(5, 16), torch.randn(3, 16), torch.ones(1)
    audio = torch.randn(2, 16) if has_audio else None
    expected = model(pixels, text.clone(), timestep, meta, audio)
    repeat = (*model.noise_refiner, *model.transformer_blocks)
    initial = (*model.context_text_refiner, *repeat)
    device = SimpleNamespace(type="npu")
    with (
        patch.object(joyov2_module, "JoyORollingWeights") as factory,
        patch.object(torch.nn.Module, "to", autospec=True) as move,
    ):
        model.prepare_rolling_load(device, None, 2)
        move.assert_any_call(model.audio_refiner, device=device)
        assert factory.call_args.args[0] == initial

    loader = factory.return_value
    actual = model(pixels, text, timestep, meta, audio, preload_next_step=True)
    torch.testing.assert_close(actual, expected)
    loader.begin_step.assert_called_once_with(initial, next_blocks=repeat)
    assert tuple(call.args[0] for call in loader.wait_for.call_args_list) == initial
    loader.reset_mock()
    torch.testing.assert_close(model(pixels, text, timestep, meta, audio), expected)
    loader.begin_step.assert_called_once_with(repeat, next_blocks=())
    assert tuple(call.args[0] for call in loader.wait_for.call_args_list) == repeat

    model(pixels, text.clone(), timestep, meta, audio)
    loader.begin_step.assert_called_with(initial, next_blocks=())


def _check_local_model_projection(rank: int, world: int, rendezvous: str, mode: str) -> None:
    # The fresh Gloo worker uses the CPU reference kernels.
    import xllm.python

    xllm.python.kernels = None
    from xllm.python.models.dit.transformers import common, joyo_v2
    from xllm.python.parallel import sequence_parallel

    common._kernels_checked = True
    common._kernels_module = None

    torch.set_num_threads(1)
    torch.manual_seed(31)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=120))
    group = dist.group.WORLD
    cfg_group = None
    tp_group = None
    if mode == "packed_cfg":
        # Exercise local output heads with TP as well as duplicated refiners.
        sp_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        tp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        group = sp_groups[rank % 2]
        tp_group = tp_groups[rank // 2]
    if mode == "cfg_parallel":
        sp_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        cfg_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        group = sp_groups[rank // 2]
        cfg_group = cfg_groups[rank % 2]
    for module in {joyo_v2.collectives, sequence_parallel.collectives}:
        module._groups[("dit_sp", "cpu")] = group
        if cfg_group is not None:
            module._groups[("dit_cfg", "cpu")] = cfg_group
        if tp_group is not None:
            module._groups[("dit_ep", "cpu")] = group
            module._groups[("dit_tp", "cpu")] = tp_group
            module._groups[("dit_moe_tp", "cpu")] = tp_group
            module._group_members[("dit_sp", "cpu")] = [rank % 2, rank % 2 + 2]
            module._group_members[("dit_ep", "cpu")] = [rank % 2, rank % 2 + 2]
            module._group_members[("dit_tp", "cpu")] = [rank // 2 * 2, rank // 2 * 2 + 1]
            module._group_members[("dit_moe_tp", "cpu")] = [rank // 2 * 2, rank // 2 * 2 + 1]
    config = {
        "hidden_size": 32,
        "text_dim": 16,
        "latent_channels": 4,
        "num_attention_heads": 8,
        "num_kv_heads": 4,
        "head_dim": 4,
        "num_encoder_layers": 1,
        "num_layers": 1,
        "ffn_hidden_size": 64,
        "moe_hidden_size": 16,
        "share_expert_dim": 16,
        "num_experts": 4,
    }

    class GatherBeforeProjection(joyo_v2.JoyOV2Transformer3DModel):
        """Reference the original SP-refiner and gather-before-projection path."""

        def _refiner_meta(
            self, meta: joyo_v2.AttentionMeta, *, allow_local: bool
        ) -> tuple[joyo_v2.AttentionMeta, bool]:
            return meta, meta.sp_size == 1

        def _pack_refiner_outputs(
            self,
            streams: list[torch.Tensor],
            source_lengths: list[tuple[int, ...]],
            lengths: list[tuple[int, ...]],
            attn_meta: joyo_v2.AttentionMeta,
            source_replicated: tuple[bool, ...] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            # Reconstruct the original full gather/pack/scatter as an oracle.
            replicated = source_replicated if source_replicated is not None else (False,) * len(streams)
            full = [
                value[: sum(lens)]
                if is_rep
                else joyo_v2.collectives.gather(value.contiguous(), 0, attn_meta.sp_size, self.sp_group)[: sum(lens)]
                for value, lens, is_rep in zip(streams, source_lengths, replicated, strict=True)
            ]
            packed = self._pack_modalities(full, lengths)
            self._padding_lengths.clear()
            expected = self._scatter(packed, "x", 0).unsqueeze(0)
            freqs = self._scatter(attn_meta.freqs, "freqs", 0)
            ids = self._scatter(attn_meta.sample_ids, "sample_ids", 0)
            actual = super()._pack_refiner_outputs(streams, source_lengths, lengths, attn_meta, source_replicated)
            for value, wanted in zip(actual, (expected, freqs, ids), strict=True):
                torch.testing.assert_close(value, wanted, rtol=0, atol=0)
            return expected, freqs, ids

        def _project_sp_output(
            self,
            hidden: torch.Tensor,
            layout: joyo_v2.JoyoSPOutputLayout,
            lengths: list[tuple[int, ...]],
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            full = joyo_v2.collectives.gather(
                hidden.contiguous(),
                1,
                layout.world_size,
                self.sp_group,
            )[:, : layout.total]
            pixel, audio = self._unpack_modalities(full, lengths)
            pixel = self.proj_out_linear(self.proj_out_norm(pixel))
            if audio is not None:
                audio = self.audio_proj_out_linear(self.audio_proj_out_norm(audio))
            return pixel, audio

    reference = GatherBeforeProjection(config, sp_group="dit_sp", device=torch.device("cpu"), dtype=torch.float32)
    optimized = joyo_v2.JoyOV2Transformer3DModel(
        config, sp_group="dit_sp", device=torch.device("cpu"), dtype=torch.float32
    )
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.uniform_(-0.2, 0.2)
        optimized.load_state_dict(reference.state_dict())
    text_lens = (5, 3) if mode == "packed_cfg" else ((5,) if rank < 2 or mode != "cfg_parallel" else (3,))
    pixel_lens = (13,) * len(text_lens)
    audio_lens = (3,) * len(text_lens)
    text = torch.randn(sum(text_lens), 16)
    # Packed CFG mirrors the latent, while both branches keep separate text.
    pixel = torch.randn(13, 4).repeat(len(text_lens), 1)
    audio = torch.randn(3, 4).repeat(len(text_lens), 1)

    def meta(lengths: tuple[int, ...]) -> joyo_v2.RopeMeta:
        return joyo_v2.RopeMeta(
            torch.tensor(lengths, dtype=torch.int32), torch.zeros(3, sum(lengths), dtype=torch.int32), lens=lengths
        )

    mix_lens = tuple(t + p + a for t, p, a in zip(text_lens, pixel_lens, audio_lens))
    rope_meta = joyo_v2.PackedRopeMeta(meta(text_lens), meta(pixel_lens), meta(audio_lens), meta(mix_lens))
    attention = joyo_v2.build_packed_attention_meta(rope_meta, group.size(), optimized.compute_freqs_cis)
    try:
        with torch.inference_mode():
            # The second step reuses request-local text/layout metadata and
            # exercises independent DMD audio timesteps after a shared-timestep step.
            for step in range(2):
                timestep = torch.full((len(text_lens),), 0.2 + step * 0.1)
                audio_timestep = timestep + 0.15 if step else None
                expected = reference(
                    pixel + step * 0.01,
                    text,
                    timestep,
                    attention,
                    audio + step * 0.02,
                    audio_timestep=audio_timestep,
                )
                actual = optimized(
                    pixel + step * 0.01,
                    text,
                    timestep,
                    attention,
                    audio + step * 0.02,
                    audio_timestep=audio_timestep,
                )
                for result, wanted in zip(actual, expected, strict=True):
                    assert result.shape == wanted.shape
                    torch.testing.assert_close(result, wanted, rtol=2e-4, atol=1e-5)
                layout = optimized._refiner_mix_layout
                assert layout is not None and layout.source_replicated == (True, False, True)
                assert all(
                    piece.stream == 1 for pieces in (*layout.send_pieces, *layout.recv_pieces) for piece in pieces
                )
                cache = optimized._mix_rope_cache
                assert cache is not None and cache[0] is layout._metadata[0]
                if step == 0:
                    cached_rope = cache[3]
                else:
                    assert cache[3] is cached_rope
                if cfg_group is not None:
                    expected_cfg = joyo_v2.collectives.all_gather(expected[0], 0, 2, "dit_cfg")
                    actual_cfg = joyo_v2.collectives.all_gather(actual[0], 0, 2, "dit_cfg")
                    torch.testing.assert_close(actual_cfg, expected_cfg, rtol=2e-4, atol=1e-5)
            if mode == "no_cfg":
                # A new video-only request invalidates the previous AV plan.
                video_rope = joyo_v2.PackedRopeMeta(
                    meta(text_lens),
                    meta(pixel_lens),
                    None,
                    meta(tuple(t + p for t, p in zip(text_lens, pixel_lens))),
                )
                video_attention = joyo_v2.build_packed_attention_meta(
                    video_rope,
                    group.size(),
                    optimized.compute_freqs_cis,
                )
                timestep = torch.full((1,), 0.4)
                expected = reference(pixel, text, timestep, video_attention)
                actual = optimized(pixel, text, timestep, video_attention)
                assert optimized._refiner_mix_layout.source_replicated == (True, False)
                assert optimized._mix_rope_cache[3] is not cached_rope
                assert actual[1] is None and expected[1] is None
                torch.testing.assert_close(actual[0], expected[0], rtol=2e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["no_cfg", "packed_cfg", "cfg_parallel"])
def test_local_sp_projection_matches_reference_model(tmp_path: Path, joyov2_module: ModuleType, mode: str) -> None:
    mp.spawn(
        _check_local_model_projection,
        args=(4, (tmp_path / "local_layout_rendezvous").as_uri(), mode),
        nprocs=4,
        join=True,
    )


def test_joyo_sp_layout_replicated_streams_skip_remote_pieces(joyov2_module: ModuleType) -> None:
    from xllm.python.models.dit.transformers.joyo_sp_layout import JoyoSPLayout

    # Packed CFG with replicated text/audio and SP-sharded pixel.
    source_lengths = ((5, 3), (13,), (3,))
    target_lengths = ((5, 3), (13, 13), (3, 3))
    world = 4
    text = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    pixel = torch.arange(13 * 4, dtype=torch.float32).reshape(13, 4) + 100.0
    audio = torch.arange(3 * 4, dtype=torch.float32).reshape(3, 4) + 200.0
    expected = joyov2_module.JoyOV2Transformer3DModel._pack_modalities(
        [text, pixel, audio], [list(lens) for lens in target_lengths]
    )

    for rank in range(world):
        mixed = JoyoSPLayout(source_lengths, target_lengths, world, rank, source_replicated=(True, False, True))
        assert mixed.source_rows == (8, 4, 3)
        assert mixed._initial_transport.needs_all_to_all
        assert mixed._step_transport.needs_all_to_all
        for pieces in (*mixed.send_pieces, *mixed.recv_pieces):
            assert all(piece.stream == 1 for piece in pieces)

        # All-replicated layout performs pure local copies with zero all-to-all.
        local_only = JoyoSPLayout(source_lengths, target_lengths, world, rank, source_replicated=(True, True, True))
        assert not local_only._initial_transport.needs_all_to_all
        assert not local_only._step_transport.needs_all_to_all
        with patch.object(dist, "all_to_all_single", side_effect=AssertionError("unexpected all_to_all")):
            out0 = local_only.pack([text, pixel, audio], group=None)
            shard = local_only.shard_rows
            start = rank * shard
            valid = local_only.valid_rows
            torch.testing.assert_close(out0[0, :valid], expected[start : start + valid], rtol=0, atol=0)
            assert torch.count_nonzero(out0[0, valid:]) == 0

            # Step 1 updates pixel/audio while preserving step-0 cached text rows.
            pixel2 = pixel + 50.0
            audio2 = audio + 70.0
            expected2 = joyov2_module.JoyOV2Transformer3DModel._pack_modalities(
                [text, pixel2, audio2], [list(lens) for lens in target_lengths]
            )
            out1 = local_only.pack([text, pixel2, audio2], group=None)
            torch.testing.assert_close(out1[0, :valid], expected2[start : start + valid], rtol=0, atol=0)
            assert torch.count_nonzero(out1[0, valid:]) == 0


def _check_usp_local_short_refiners(rank: int, world: int, rendezvous: str, packed_cfg: bool) -> None:
    # The fresh Gloo worker uses the CPU reference kernels.
    import xllm.python

    xllm.python.kernels = None
    from xllm.python.models.dit.transformers import common, joyo_usp, joyo_v2
    from xllm.python.parallel import sequence_parallel

    common._kernels_checked = True
    common._kernels_module = None

    torch.set_num_threads(1)
    torch.manual_seed(43)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world, timeout=timedelta(seconds=120))
    u_groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    r_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
    for module in {joyo_v2.collectives, joyo_usp.collectives, sequence_parallel.collectives}:
        module._groups[("dit_sp", "cpu")] = dist.group.WORLD
        module._group_members[("dit_sp", "cpu")] = list(range(world))
        module._groups[("dit_ep", "cpu")] = dist.group.WORLD
        module._group_members[("dit_ep", "cpu")] = list(range(world))
        module._groups[("dit_usp_u", "cpu")] = u_groups[rank // 2]
        module._group_members[("dit_usp_u", "cpu")] = [rank // 2 * 2, rank // 2 * 2 + 1]
        module._groups[("dit_usp_r", "cpu")] = r_groups[rank % 2]
        module._group_members[("dit_usp_r", "cpu")] = [rank % 2, rank % 2 + 2]
    config = {
        "hidden_size": 32,
        "text_dim": 16,
        "latent_channels": 4,
        "num_attention_heads": 8,
        "num_kv_heads": 4,
        "head_dim": 4,
        "num_encoder_layers": 1,
        "num_layers": 1,
        "ffn_hidden_size": 64,
        "moe_hidden_size": 16,
        "share_expert_dim": 16,
        "num_experts": 4,
    }

    class ReferenceUSP(joyo_v2.JoyOV2Transformer3DModel):
        def _refiner_meta(
            self, meta: joyo_v2.AttentionMeta, *, allow_local: bool
        ) -> tuple[joyo_v2.AttentionMeta, bool]:
            return meta, meta.sp_size == 1

        def _pack_refiner_outputs(
            self,
            streams: list[torch.Tensor],
            source_lengths: list[tuple[int, ...]],
            lengths: list[tuple[int, ...]],
            attn_meta: joyo_v2.AttentionMeta,
            source_replicated: tuple[bool, ...] | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            full = [
                joyo_v2.collectives.gather(value.contiguous(), 0, attn_meta.sp_size, self.sp_group)[: sum(lens)]
                for value, lens in zip(streams, source_lengths, strict=True)
            ]
            packed = self._pack_modalities(full, lengths)
            self._padding_lengths.clear()
            return (
                self._scatter(packed, "x", 0).unsqueeze(0),
                self._scatter(attn_meta.freqs, "freqs", 0),
                self._scatter(attn_meta.sample_ids, "sample_ids", 0),
            )

        def _project_sp_output(
            self,
            hidden: torch.Tensor,
            layout: joyo_v2.JoyoSPOutputLayout,
            lengths: list[tuple[int, ...]],
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            full = joyo_v2.collectives.gather(hidden.contiguous(), 1, layout.world_size, self.sp_group)[
                :, : layout.total
            ]
            pixel, audio = self._unpack_modalities(full, lengths)
            pixel = self.proj_out_linear(self.proj_out_norm(pixel))
            if audio is not None:
                audio = self.audio_proj_out_linear(self.audio_proj_out_norm(audio))
            return pixel, audio

    sp_mode = "ulysses2ring2"
    reference = ReferenceUSP(
        config, sp_group="dit_sp", sp_mode=sp_mode, device=torch.device("cpu"), dtype=torch.float32
    )
    optimized = joyo_v2.JoyOV2Transformer3DModel(
        config, sp_group="dit_sp", sp_mode=sp_mode, device=torch.device("cpu"), dtype=torch.float32
    )
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.uniform_(-0.2, 0.2)
        optimized.load_state_dict(reference.state_dict())

    observed_sp: dict[str, list[int]] = {"text": [], "pixel": [], "audio": []}
    handles = [
        optimized.context_text_refiner[0].register_forward_pre_hook(
            lambda _m, args: observed_sp["text"].append(args[3].sp_size)
        ),
        optimized.noise_refiner[0].register_forward_pre_hook(
            lambda _m, args: observed_sp["pixel"].append(args[3].sp_size)
        ),
        optimized.audio_refiner[0].register_forward_pre_hook(
            lambda _m, args: observed_sp["audio"].append(args[3].sp_size)
        ),
    ]

    text_lens = (5, 3) if packed_cfg else (5,)
    pixel_lens = (13,) * len(text_lens)
    audio_lens = (3,) * len(text_lens)
    text = torch.randn(sum(text_lens), 16)
    pixel = torch.randn(13, 4).repeat(len(text_lens), 1)
    audio = torch.randn(3, 4).repeat(len(text_lens), 1)

    def meta(lengths: tuple[int, ...]) -> joyo_v2.RopeMeta:
        return joyo_v2.RopeMeta(
            torch.tensor(lengths, dtype=torch.int32), torch.zeros(3, sum(lengths), dtype=torch.int32), lens=lengths
        )

    mix_lens = tuple(t + p + a for t, p, a in zip(text_lens, pixel_lens, audio_lens))
    rope_meta = joyo_v2.PackedRopeMeta(meta(text_lens), meta(pixel_lens), meta(audio_lens), meta(mix_lens))
    attention = joyo_v2.build_packed_attention_meta(rope_meta, world, optimized.compute_freqs_cis)
    try:
        with torch.inference_mode():
            for step in range(2):
                timestep = torch.full((len(text_lens),), 0.25 + step * 0.1)
                expected = reference(pixel + step * 0.01, text, timestep, attention, audio + step * 0.02)
                actual = optimized(pixel + step * 0.01, text, timestep, attention, audio + step * 0.02)
                for result, wanted in zip(actual, expected, strict=True):
                    assert result.shape == wanted.shape
                    torch.testing.assert_close(result, wanted, rtol=2e-4, atol=1e-5)
            # Short text/audio refiners stay sp_size=1 (text runs once), noise stays SP4 USP.
            assert observed_sp["text"] == [1]
            assert observed_sp["audio"] == [1, 1]
            assert observed_sp["pixel"] == [world, world]
            assert optimized._refiner_mix_layout is not None
            assert optimized._refiner_mix_layout.source_replicated == (True, False, True)
    finally:
        for handle in handles:
            handle.remove()
        dist.destroy_process_group()


@pytest.mark.parametrize("packed_cfg", [False, True])
def test_usp_local_short_refiners_match_reference_model(
    tmp_path: Path, joyov2_module: ModuleType, packed_cfg: bool
) -> None:
    mp.spawn(
        _check_usp_local_short_refiners,
        args=(4, (tmp_path / "usp_refiner_rendezvous").as_uri(), packed_cfg),
        nprocs=4,
        join=True,
    )
