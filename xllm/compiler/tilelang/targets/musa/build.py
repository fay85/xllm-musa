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

"""Export the TileLang cache for dense Qwen 27B on MUSA MP31."""

from __future__ import annotations

import multiprocessing
import os
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

from scripts.logger import logger

# TileLang hashes the serialized target, including the order of its attributes.
MP31_TARGET = '{"kind":"musa","arch":"mp_31"}'


def _compile_qwen_27b(tp_size: int, cache: str, tmp_dir: str) -> None:
    os.environ.update(
        MUSA_VISIBLE_DEVICES="",
        TVM_FFI_DISABLE_TORCH_C_DLPACK="1",
        TILELANG_CACHE_DIR=cache,
        TILELANG_TMP_DIR=tmp_dir,
        TILELANG_DEFAULT_TARGET=MP31_TARGET,
    )
    # The source-tree launcher directory also contains a package named tilelang.
    compiler_dir = Path(__file__).resolve().parents[3]
    sys.path = [path for path in sys.path if Path(path).resolve() != compiler_dir]
    import torch
    from tilelang import is_cache_enabled

    if not is_cache_enabled():
        raise RuntimeError(
            "MUSA TileLang export requires disk caching. "
            "Clear TILELANG_DISABLE_CACHE and TileLang MUSA dump or assembly override settings."
        )

    from xllm.python_v2.platforms.musa.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForCausalLM
    from xllm.python_v2.platforms.musa.ops.tilelang.block_grouped_conv import precompile_block_conv
    from xllm.python_v2.platforms.musa.ops.tilelang.distributed_argmax import (
        pack_candidates_kernel,
        select_candidate_kernel,
    )
    from xllm.python_v2.platforms.musa.ops.tilelang.gated_delta_net import precompile_gdn_recurrence
    from xllm.python_v2.platforms.musa.ops.tilelang.paged_cache import precompile_paged_cache
    from xllm.python_v2.platforms.musa.ops.tilelang.selector import greedy_path_kernel

    profile = {
        "hidden_size": 5120,
        "n_layers": 64,
        "n_heads": 24,
        "n_kv_heads": 4,
        "head_dim": 256,
        "intermediate_size": 17408,
        "vocab_size": 248320,
        "linear_num_value_heads": 48,
        "rope_scaling_mrope_section": (11, 11, 10),
        "rope_scaling_mrope_interleaved": True,
        "tp_size": tp_size,
    }
    dflash2_block_size = 8
    for quant in ("", "fp8"):
        cfg = Qwen3_5Config.from_dict({**profile, "weight_quant_method": quant})
        for width in (1, 4, dflash2_block_size):
            Qwen3_5ForCausalLM.precompile_tilelang(
                cfg, dtype=torch.bfloat16, cache_dtype=torch.bfloat16, width=width, max_tokens=1024
            )
            precompile_gdn_recurrence(cfg, width, 16)
    local_vocab = cfg.vocab_size // tp_size
    pack_candidates_kernel("bfloat16", local_vocab)
    select_candidate_kernel(tp_size, local_vocab)

    precompile_paged_cache(32 // tp_size, 8 // tp_size, 128, torch.bfloat16, torch.bfloat16)
    # The draft convolution and selector are replicated across TP ranks.
    if tp_size == 2:
        base = torch.empty((2, 2, cfg.hidden_size), dtype=torch.bfloat16, device="meta")
        precompile_block_conv(base, group_size=16, block_size=dflash2_block_size, refine_rsqrt=True)
        greedy_path_kernel(dflash2_block_size - 1, 16)

        from xllm.python_v2.platforms.musa.ops.tilelang.vision_qkv_rope import vision_qkv_rotary_kernel

        # The 27B vision tower is replicated across TP ranks.
        vision_qkv_rotary_kernel(16, 72, "bfloat16", "bfloat16")


def build_kernels(output_root: Path, jobs: int | None = None) -> None:
    tp_sizes = (2, 4)
    with tempfile.TemporaryDirectory() as cache:
        tmp_dirs = [tempfile.mkdtemp(prefix=f"tp{tp}-", dir=cache) for tp in tp_sizes]
        with ProcessPoolExecutor(
            max_workers=min(jobs or len(tp_sizes), len(tp_sizes)),
            mp_context=multiprocessing.get_context("spawn"),
        ) as pool:
            list(pool.map(_compile_qwen_27b, tp_sizes, repeat(cache), tmp_dirs))

        kernels = list(Path(cache).glob("*/kernels/*/executable.so"))
        if not kernels:
            raise RuntimeError("TileLang produced no MUSA kernels")
        for library in kernels:
            source = library.parent
            shutil.copytree(source, output_root / source.relative_to(cache), dirs_exist_ok=True)
        logger.info("Packed %d MUSA TileLang kernels", len(kernels))
