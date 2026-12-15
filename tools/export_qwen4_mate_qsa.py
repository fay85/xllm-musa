# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""Build the BF16 MP31 Qwen4 MATE prefill op for FLASHINFER_OPS_PATH."""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType

import mate
import torch_musa

_OP_NAME = "qwen4_qsa_prefill_h16_hkv2_qinit"
_CLEAR_Q = """                    T.clear(q_shared)
                    T.copy(
                        q[
                            row_id,
"""
_SYNC_Q = """                    T.clear(q_shared)
                    # Clear and copy use different warp-to-row layouts.
                    T.sync_threads(14, 128)
                    T.copy(
                        q[
                            row_id,
"""

def _load_fixed_source(source: Path, temporary_dir: Path) -> ModuleType:
    code = source.read_text()
    if code.count(_CLEAR_Q) != 1:
        raise RuntimeError("MATE QSA producer layout differs from the validated source")
    patched = temporary_dir / "qsa_core_qinit.py"
    patched.write_text(code.replace(_CLEAR_Q, _SYNC_Q))
    loader = importlib.util.spec_from_file_location(
        "mate.qsa_kernels.tilelang.qsa_core_qinit", patched)
    if loader is None or loader.loader is None:
        raise RuntimeError(f"Cannot load {patched}")
    module = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(module)
    return module

def _export(ops_dir: Path) -> Path:
    if mate.__version__ != "0.2.8.post2":
        raise RuntimeError("This bundle was validated with MATE 0.2.8.post2")
    source = Path(mate.__file__).parent / "qsa_kernels" / "tilelang" / "qsa_core.py"
    destination = ops_dir / _OP_NAME / f"{_OP_NAME}.so"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="qwen4-qsa-", dir=destination.parent) as temp:
        temporary_dir = Path(temp)
        module = _load_fixed_source(source, temporary_dir)
        kernel = module._qsa_core_paged_prefill_kernel(
            block_n=64,
            scale=1.4426950408889634 / 16,
            predecode_physical_ids=True,
            direct_async_gather=True,
            kv_heads=2,
            gqa_group_size=8,
        )
        binary = temporary_dir / destination.name
        shutil.copyfile(Path(kernel._tilelang_cache_path) / "executable.so", binary)
        os.replace(binary, destination)
    return destination

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ops-dir", required=True, type=Path,
                        help="directory used as FLASHINFER_OPS_PATH")
    args = parser.parse_args()
    sys.stdout.write(f"{_export(args.ops_dir.resolve())}\n")

if __name__ == "__main__":
    main()
