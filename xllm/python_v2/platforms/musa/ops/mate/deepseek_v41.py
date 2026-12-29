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

"""W4A8 and native MXFP4 MoE GEMM provider resolution and bridge via MATE."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from functools import cache
from pathlib import Path

import torch

from scripts.logger import logger

_W4A8_ACTIVATION_RECIPE = (1, -1)
_FP4_GEMM_ARTIFACT_ID = "fbd1a6df72047350033cb4c524dd8145b8f18698"
_FP4_PACK_SPECS = (
    ("ragged-m256-hint0", "get_w4a8_ragged_asm_id", False),
    ("ragged-m256-hint1", "get_w4a8_ragged_asm_id", True),
    ("masked-m256-hint0", "get_w4a8_masked_asm_id", False),
    ("masked-m256-hint1", "get_w4a8_masked_asm_id", True),
)


@cache
def warmup_w4a8_masked_gemm() -> str:
    """Build the per-token S4FP8 kernel from the pinned MATE template."""
    from mate.jit.gemm.masked_moe_gemm_mixed_dtype import gen_masked_moe_gemm_mixed_dtype_spec

    spec = gen_masked_moe_gemm_mixed_dtype_spec(torch.bfloat16, _W4A8_ACTIVATION_RECIPE)
    return str(spec.build())


def w4a8_masked_gemm(
    input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    # The embedded Torch runtime needs xLLM's FP8 FFI tensor conversion and
    # stream guard. The kernel itself comes from the MATE compilation cache.
    return torch.ops.xllm_ops.deepseek_v41_w4a8_masked_gemm(
        input, input_scale, weight, weight_scale, counts, warmup_w4a8_masked_gemm(), True
    )


def _is_valid_fp4_mate_dir(path: Path) -> bool:
    progress = path / "provider-progress.json"
    if not progress.is_file():
        return False
    return all(
        (path / "provider" / pack / "launcher.so").is_file()
        and (path / "provider" / pack / "kernel.mubin").is_file()
        for pack, _, _ in _FP4_PACK_SPECS
    )


def _find_mate_gemm_kernel_map() -> Path:
    candidates: list[Path] = []
    env_dir = os.environ.get("MATE_MUBIN_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        candidates.append(p / "gemm" / _FP4_GEMM_ARTIFACT_ID / "kernel_map.json")
        candidates.append(p / _FP4_GEMM_ARTIFACT_ID / "kernel_map.json")
        candidates.append(p / "kernel_map.json")
    try:
        import mate_mubin

        pkg_root = Path(mate_mubin.__file__).resolve().parent
        candidates.append(pkg_root / "gemm" / _FP4_GEMM_ARTIFACT_ID / "kernel_map.json")
        candidates.extend(sorted(pkg_root.rglob("gemm/*/kernel_map.json")))
    except ImportError:
        pass
    candidates.append(Path("/opt/xllm/ops/mate_mubin/gemm") / _FP4_GEMM_ARTIFACT_ID / "kernel_map.json")
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate MATE gemm kernel_map.json to build DSV4.1 FP4 provider; "
        f"set XLLM_DSV41_FP4_MATE_DIR or MATE_MUBIN_DIR (searched {candidates})"
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_fp4_mate_provider(out_root: Path) -> str:
    out_root.mkdir(parents=True, exist_ok=True)
    lock_path = out_root / ".build.lock"
    with lock_path.open("w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        if _is_valid_fp4_mate_dir(out_root):
            return str(out_root)
        os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
        tmp_ws: str | None = None
        prev_ws = os.environ.get("MATE_WORKSPACE_BASE")
        if not prev_ws:
            tmp_ws = tempfile.mkdtemp(prefix="mate_fp4_mubin_ws_")
            os.environ["MATE_WORKSPACE_BASE"] = tmp_ws
        try:
            from mate.jit.mubin.gemm.dispatch import get_moe_gemm_mubin_dispatcher
            from mate.jit.mubin.gemm.types import MxScaleMode, TensorQuantMode
            from mate.jit.mubin.launcher import (
                gen_mubin_launcher_spec,
                render_gemm_mubin_launcher,
            )

            km_path = _find_mate_gemm_kernel_map()
            disp = get_moe_gemm_mubin_dispatcher(km_path)
            provider_out = out_root / "provider"
            provider_out.mkdir(parents=True, exist_ok=True)
            packs: dict[str, dict[str, str]] = {}
            for pack_name, fn_name, hint in _FP4_PACK_SPECS:
                asm_id = getattr(disp, fn_name)(
                    type_a=torch.float8_e4m3fn,
                    type_d=torch.bfloat16,
                    type_scale_b=torch.uint8,
                    tme_cache_hint_b=hint,
                    mx_scale=MxScaleMode.FP4_E8M0,
                    quant_tile=32,
                    alignment_m=256,
                    quant_mode_a=TensorQuantMode.CHANNEL,
                    quant_mode_b=TensorQuantMode.GROUP,
                )
                entry = disp.resolve_kernel_entry(asm_id)
                src_obj = km_path.parent / "mubin" / entry.file_name
                if not src_obj.is_file():
                    raise FileNotFoundError(f"Missing vendor FP4 mubin: {src_obj}")
                source = render_gemm_mubin_launcher(asm_id, entry.kernel_name)
                spec = gen_mubin_launcher_spec("gemm", entry.kernel_name, source)
                spec.aot_path = None
                spec.build(verbose=False)
                built_so = Path(spec.get_library_path())
                pdir = provider_out / pack_name
                pdir.mkdir(parents=True, exist_ok=True)
                dst_mubin = pdir / "kernel.mubin"
                dst_mu = pdir / "launcher.mu"
                dst_so = pdir / "launcher.so"
                shutil.copy2(src_obj, dst_mubin)
                dst_mu.write_text(source, encoding="utf-8")
                shutil.copy2(built_so, dst_so)
                packs[pack_name] = {
                    "launch": f"run_{entry.kernel_name}",
                    "kernel_name": entry.kernel_name,
                    "library": _sha256_file(dst_so),
                    "mubin": _sha256_file(dst_mubin),
                    "source": _sha256_file(dst_mu),
                }
            progress_tmp = out_root / "provider-progress.json.tmp"
            progress_tmp.write_text(json.dumps(packs, indent=2) + "\n", encoding="utf-8")
            os.replace(progress_tmp, out_root / "provider-progress.json")
            logger.info(f"V41_PY_FP4_MATE_PROVIDER_BUILT packs={len(packs)} dir={out_root}")
            return str(out_root)
        finally:
            if tmp_ws is not None:
                os.environ.pop("MATE_WORKSPACE_BASE", None)
                shutil.rmtree(tmp_ws, ignore_errors=True)


@cache
def resolve_fp4_mate_dir() -> str:
    """Locate a prebuilt MATE FP4FP8 gm3/gm4 provider or build one into cache."""
    candidates: list[Path] = []
    explicit = os.environ.get("XLLM_DSV41_FP4_MATE_DIR", "").strip()
    if explicit:
        explicit_path = Path(explicit)
        if _is_valid_fp4_mate_dir(explicit_path):
            return str(explicit_path)
        raise FileNotFoundError(
            f"XLLM_DSV41_FP4_MATE_DIR={explicit!r} does not contain a valid FP4 MATE provider"
        )
    ops_dir = os.environ.get("XLLM_DSV41_OPS_DIR", "").strip()
    if ops_dir:
        candidates.append(Path(ops_dir) / "fp4_mubin_provider")
    candidates.append(Path("/opt/xllm/ops/dsv41/fp4_mubin_provider"))
    for cand in candidates:
        if _is_valid_fp4_mate_dir(cand):
            return str(cand)
    cache_dir = Path(
        os.environ.get("XLLM_DSV41_FP4_MATE_CACHE_DIR", "").strip()
        or (Path.home() / ".cache" / "xllm" / "dsv41_fp4_mubin_provider")
    )
    if _is_valid_fp4_mate_dir(cache_dir):
        return str(cache_dir)
    return _build_fp4_mate_provider(cache_dir)


def warmup_fp4_kernels(
    device: torch.device,
    *,
    down_input_scale: float = 0.25,
    gu_so_path: str = "",
    dn_so_path: str = "",
) -> str:
    """Pre-load FP4-v4 decode symbols and resolve the MATE FP4FP8 prefill provider."""
    mate_dir = resolve_fp4_mate_dir()
    if (
        device.type == "musa"
        and hasattr(torch.ops, "xllm_ops")
        and hasattr(torch.ops.xllm_ops, "deepseek_v41_fp4_v2_available")
        and bool(torch.ops.xllm_ops.deepseek_v41_fp4_v2_available(gu_so_path, dn_so_path))
    ):
        anchor = torch.empty(1, dtype=torch.uint8, device=device)
        torch.ops.xllm_ops.deepseek_v41_fp4_v2_warmup(anchor, float(down_input_scale), gu_so_path, dn_so_path)
    return mate_dir


__all__ = [
    "resolve_fp4_mate_dir",
    "w4a8_masked_gemm",
    "warmup_fp4_kernels",
    "warmup_w4a8_masked_gemm",
]
