# Copyright 2026 The xLLM Authors. All Rights Reserved.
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

"""CMake entry and compiler adapters for the offline MUSA operator bundle."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.logger import logger
from xllm.core.kernels.musa import aot_bundle
from xllm.core.kernels.musa.aot_config import (
    COMPATIBLE_PINNED_VERSIONS,
    FA3_METADATA_BATCH_PER_WARP,
    FFI_SIGNATURES,
    FUSED_MOE_RECIPES,
    OPERATOR_RECIPES,
    PINNED_VERSIONS,
    PROFILE,
    SCHEMA_VERSION,
    fmha_forward_cache_configs,
    fmha_metadata_cache_configs,
    header_content,
)

_TRITON_COMPILER_HASHES = {
    "backends/mtgpu/compiler.py": ("1fd6922102a7e93c123026a19995965cc9a5c4fb9f985e9cbf52967a65eb1e02",),
    "_C/libtriton.so": (
        "d824a3a71db07db1d5bca3dc0e5fe6c1662a2b25a62b9b03bcc9aa49dac7b4a2",
        "8e1c31583f1f694e02a26787025cb8f9c0c814ad073a3b0c0d03139087ea04d7",
    ),
}
_MUSA_TILELANG_TARGET = {
    "kind": "musa",
    "arch": "mp_31",
    "thread_warp_size": 32,
    "max_num_threads": 1024,
}
_INPUT_FILES: set[Path] = set()


def _hash_input(path: Path) -> str:
    path = path.absolute()
    resolved = path.resolve(strict=True)
    _INPUT_FILES.update((path, resolved, path.parent, resolved.parent))
    return aot_bundle.hash_file(resolved)


def _hash_inputs(paths: dict[str, Path]) -> str:
    contents = {}
    hashes = {}
    for name, path in sorted(paths.items()):
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            raise RuntimeError(f"MUSA compiler input is not a file: {path}")
        if resolved not in hashes:
            hashes[resolved] = _hash_input(path)
        contents[name] = hashes[resolved]
    return hashlib.sha256(json.dumps(contents, sort_keys=True).encode()).hexdigest()


def _hash_tree(root: Path) -> str:
    if not root.is_dir():
        raise RuntimeError(f"MUSA compiler input directory is missing: {root}")
    _INPUT_FILES.update((root, root.parent))
    _INPUT_FILES.update(path for path in root.rglob("*") if path.is_dir() and "__pycache__" not in path.parts)
    return _hash_inputs(
        {
            path.relative_to(root).as_posix(): path
            for path in root.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
        }
    )


def _compiler_identity(command: str) -> dict[str, str]:
    compiler = shutil.which(command)
    if compiler is None:
        raise RuntimeError(f"MUSA operator compiler is missing: {command}")
    return {
        "version": subprocess.check_output([compiler, "--version"], text=True).strip(),
        "sha256": _hash_input(Path(compiler)),
    }


def _source_identity(mate_root: Path) -> dict[str, Any]:
    if os.getenv("MUSA_REPLACE_IR", "0") == "1" or os.getenv("TRITON_KERNEL_OVERRIDE", "0") == "1":
        raise RuntimeError("The versioned MUSA operator build does not accept compiler IR overrides")
    try:
        versions = {package: importlib.metadata.version(package) for package in PINNED_VERSIONS}
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError(
            "MUSA operator toolchain is incomplete; use an image with the pinned Triton-MUSA 3.2.0 compiler"
        ) from error
    if versions not in COMPATIBLE_PINNED_VERSIONS:
        raise RuntimeError(f"MUSA operator toolchain differs from the supported release: {versions}")
    for package in PINNED_VERSIONS:
        distribution = importlib.metadata.distribution(package)
        for path in distribution.files or ():
            if path.name == "METADATA" and path.parent.suffix == ".dist-info":
                _INPUT_FILES.add(Path(distribution.locate_file(path)))
    from mate.jit import cpp_ext

    musa_home = cpp_ext.get_musa_home()
    compiler = _compiler_identity(cpp_ext.get_mcc())
    compiler_version = compiler["version"]
    if "mcc version 5.1.0" not in compiler_version:
        raise RuntimeError(f"This operator recipe requires MUSA 5.1.0: {compiler_version}")
    digest = hashlib.sha256()
    # Hash package sources/headers, not just the distribution version: vendor
    # releases with the same version have shipped incompatible FFI signatures.
    for directory in ("jit", "gdn_kernels", "qsa_kernels", "data/csrc", "data/include", "data/mutlass/include"):
        tree = mate_root / directory
        if not tree.is_dir():
            raise RuntimeError(f"MATE compiler input is missing: {tree}")
        _INPUT_FILES.update((tree, tree.parent))
        _INPUT_FILES.update(path for path in tree.rglob("*") if path.is_dir() and "__pycache__" not in path.parts)
        for path in sorted(p for p in tree.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            digest.update(path.relative_to(mate_root).as_posix().encode())
            digest.update(bytes.fromhex(_hash_input(path)))
    import torch

    libraries = {
        path.name: path
        for pattern in ("libmusa.so*", "libmusart.so*", "libmudnn*.so*")
        for path in (musa_home / "lib").glob(pattern)
    }
    if "libmusa.so" not in libraries:
        for path in Path("/usr/lib/x86_64-linux-gnu").glob("libmusa.so*"):
            libraries.setdefault(path.name, path)
    mudnn_library = "libmudnncxx.so" if cpp_ext._musa_header_version(musa_home) >= 50100 else "libmudnn.so"
    for name in ("libmusa.so", "libmusart.so", mudnn_library):
        if name not in libraries:
            raise RuntimeError(f"MUSA operator runtime library is missing: {name}")
    packages = {}
    for package, directory in (
        ("apache-tvm-ffi", "tvm_ffi"),
        ("tilelang-musa", "tilelang"),
        ("mate-mubin", "mate_mubin"),
        ("triton", "triton"),
    ):
        root = Path(importlib.metadata.distribution(package).locate_file(directory))
        packages[package] = _hash_tree(root)
        if package == "triton":
            for filename, expected_hashes in _TRITON_COMPILER_HASHES.items():
                if not (root / filename).is_file() or _hash_input(root / filename) not in expected_hashes:
                    raise RuntimeError("Fused MoE AOT requires the pinned Triton-MUSA 3.2.0 compiler, not PyPI Triton")
    for package in ("torch", "torch_musa"):
        root = Path(importlib.metadata.distribution(package).locate_file(package))
        packages[package] = _hash_tree(root / "lib")
    replacement_source = os.getenv("TILELANG_REPLACE_MUSAC", "")
    toolchain = {
        "mcc": compiler,
        "tilelang_mcc": _compiler_identity(str(musa_home / "bin" / "mcc")),
        "cxx": _compiler_identity(cpp_ext.get_cxx()),
        "sdk_headers_sha256": _hash_tree(musa_home / "include"),
        "triton_libdevice_sha256": _hash_input(
            Path(os.getenv("MUSA_LIBDEVICE_PATH", str(musa_home / "mtgpu/bitcode/libdevice.31.bc")))
        ),
        "runtime_libraries_sha256": _hash_inputs(libraries),
        "packages_sha256": packages,
        "replacement_source_sha256": _hash_inputs({"source": Path(replacement_source)}) if replacement_source else "",
        "flags": {
            name: os.getenv(name, "")
            for name in (
                "MATE_EXTRA_CFLAGS",
                "MATE_EXTRA_MUSAFLAGS",
                "MATE_EXTRA_LDFLAGS",
                "TILELANG_MCC_EXTRA_ARGS",
                "TILELANG_OPT_LEVEL",
                "TILELANG_REPLACE_MUSAC",
                "ENABLE_MUSA_MMA",
                "DISABLE_SQMMA",
                "TRITON_DISABLE_LINE_INFO",
                "MUSA_ENABLE_LLC_OPT",
            )
        },
    }
    return {
        "versions": versions,
        "mate_sources_sha256": digest.hexdigest(),
        "compiler_version": compiler_version,
        "toolchain": toolchain,
        "architecture": "mp31",
        "cxx11_abi": torch.compiled_with_cxx11_abi(),
        "build_sha256": _hash_inputs(
            {
                **{
                    name: Path(__file__).parent / name
                    for name in (
                        "build.py",
                        "aot_config.py",
                        "aot_bundle.py",
                        "fmha_fwd_fp8_contig_gqa6_gate_quant.mu",
                    )
                },
                "build_mate_gdn_mtp_ckpt.py": Path(__file__).parent / "aot_builders/build_mate_gdn_mtp_ckpt.py",
                "build_mate_gemma_rmsnorm_fp8.py": Path(__file__).parent
                / "aot_builders/build_mate_gemma_rmsnorm_fp8.py",
                "gdn_prefill.py": Path(__file__).resolve().parents[3]
                / "python_v2/platforms/musa/ops/mate/gdn_prefill.py",
            }
        ),
        "dsv41_aot_sources_sha256": _hash_tree(Path(__file__).parent / "deepseek_v41/aot"),
        "fused_moe_source_sha256": _hash_input(Path(__file__).parent / "triton_kernel/fused_moe.py"),
        "profile": PROFILE,
        "operators": OPERATOR_RECIPES,
        "fused_moe_recipes": FUSED_MOE_RECIPES,
    }


def _build_fused_moe_kernels(output: Path, build: Path) -> list[dict[str, Any]]:
    import triton
    from triton.backends.compiler import AttrsDescriptor, GPUTarget
    from triton.compiler import ASTSource

    source = Path(__file__).parent / "triton_kernel/fused_moe.py"
    spec = importlib.util.spec_from_file_location("xllm_musa_fused_moe_source", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    function = module.fused_moe_kernel
    os.environ["TRITON_CACHE_DIR"] = str(build / "triton")
    records = []
    for recipe in FUSED_MOE_RECIPES:
        fp8 = recipe["fp8"]
        constants = {
            "BLOCK_SIZE_M": recipe["block_m"],
            "BLOCK_SIZE_N": recipe["block_n"],
            "BLOCK_SIZE_K": recipe["block_k"],
            "GROUP_SIZE_M": recipe["group_m"],
            "MUL_ROUTED_WEIGHT": recipe["stage"] == "down",
            "TOP_K": 1 if recipe["stage"] == "down" else 8,
            "USE_FP8": fp8,
        }
        types = ["*fp8e4nv" if fp8 else "*bf16"] * 2 + ["*bf16"] + ["*fp32"] * 3 + ["*i32"] * 3 + ["i32"] * 13
        signature = dict(zip(function.arg_names[:22], types, strict=True))
        aligned = (*range(11), 13, 14, 15, 16, 17, 18)
        attrs = AttrsDescriptor.from_dict(
            {"arg_properties": {"tt.divisibility": aligned, "tt.equal_to": ()}, "cls": "AttrsDescriptor"}
        )
        compiled = triton.compile(
            ASTSource(function, signature, constants, attrs),
            target=GPUTarget("musa", 31, 32),
            options={"num_warps": recipe["num_warps"], "num_stages": recipe["num_stages"]},
        )
        declaration = re.search(r"define mtgpu_kernel void @fused_moe_kernel\((.*)\) [^{\n]*\{", compiled.asm["llir"])
        if declaration is None or len(declaration[1].split(",")) != 22 or compiled.metadata.name != "fused_moe_kernel":
            raise RuntimeError("Compiled fused MoE kernel does not match the native 22-argument launch contract")
        binary = output / recipe["path"]
        binary.parent.mkdir(parents=True, exist_ok=True)
        temporary = binary.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_bytes(compiled.asm["mubin"])
        temporary.replace(binary)
        records.append(
            {
                **recipe,
                "function": compiled.metadata.name,
                "arity": 22,
                "threads_per_block": compiled.metadata.num_warps * 32,
                "shared_memory": compiled.metadata.shared,
                "sha512": aot_bundle.hash_file(binary, "sha512"),
            }
        )
    return records


def _moe_gemm_spec(recipe: dict[str, Any]) -> tuple[Any, Path]:
    """Compile a launcher for a checked, installed vendor kernel; never download."""
    import torch
    from mate.artifacts import KernelMapHash, load_kernel_map
    from mate.jit.mubin.gemm.dispatch import get_moe_gemm_mubin_dispatcher
    from mate.jit.mubin.gemm.types import TensorMajor, TensorQuantMode
    from mate.jit.mubin.launcher import gen_mubin_launcher_spec, render_gemm_mubin_launcher

    root = Path(importlib.metadata.distribution("mate-mubin").locate_file("mate_mubin/mubin/gemm"))
    maps = sorted(root.glob("*/kernel_map.json"))
    if len(maps) != 1:
        raise RuntimeError(
            f"The pinned MATE GEMM package requires exactly one kernel map in {root}; "
            f"found {len(maps)}: {[str(path) for path in maps]}"
        )
    if aot_bundle.hash_file(maps[0]) != KernelMapHash.GEMM:
        raise RuntimeError(f"The pinned, installed MATE GEMM kernel map is missing or corrupted: {maps[0]}")
    dispatcher = get_moe_gemm_mubin_dispatcher(maps[0])
    config = recipe["config"]
    fp8 = config["dtype"].startswith("fp8_")
    output_dtype = torch.float16 if config["dtype"].endswith("fp16") else torch.bfloat16
    options = {
        "type_a": torch.float8_e4m3fn if fp8 else output_dtype,
        "type_b": torch.float8_e4m3fn if fp8 else output_dtype,
        "type_d": output_dtype,
        "quant_tile": 128,
        "quant_mode_a": TensorQuantMode.GROUP if fp8 else TensorQuantMode.NO_QUANT,
        "quant_mode_b": TensorQuantMode.BLOCK if fp8 else TensorQuantMode.NO_QUANT,
    }
    if config["mode"] == "contiguous":
        asm_id = dispatcher.get_ragged_expert_layout_asm_id(**options, candidate_block_id=1, major_b=TensorMajor.K)
    else:
        select = dispatcher.get_masked_asm_id if config["mode"] == "masked" else dispatcher.get_ragged_asm_id
        asm_id = select(**options, alignment_m=config["alignment"], tme_cache_hint_b=False)
    # Resolve locally rather than using ensure_mubin_kernel_artifact, which may
    # fetch an uninstalled asset. The map pins both dispatch and file hashes.
    from mate.jit.mubin.gemm.dispatch import get_gemm_mubin_id_hash

    dispatch_hash = get_gemm_mubin_id_hash(asm_id)
    entries = {entry.dispatch_hash: entry for entry in load_kernel_map(maps[0])}
    entry = entries.get(dispatch_hash)
    if entry is None:
        raise RuntimeError(f"The pinned MATE release has no GEMM kernel for {config}")
    kernel = maps[0].parent / "mubin" / entry.file_name
    if not kernel.is_file() or aot_bundle.hash_file(kernel) != entry.file_hash:
        raise RuntimeError(f"The pinned MATE GEMM kernel is missing or corrupted: {kernel}")
    source = render_gemm_mubin_launcher(asm_id, entry.kernel_name)
    source = source.replace(f"run_{entry.kernel_name}", recipe["name"])
    return gen_mubin_launcher_spec("gemm", recipe["name"], source), kernel


def _build_gdn_operator(recipe: dict[str, Any], library: Path) -> dict[str, Any]:
    import tilelang
    import torch
    from mate.gdn_kernels.tilelang.gdn_kkt_solve import tilelang_kkt_solve

    kind = recipe["kind"]
    cfg = recipe["config"]
    options = {
        **cfg,
        "qkva_dtype": torch.bfloat16,
        "b_dtype": torch.float32,
        "seqlen_dtype": torch.int32,
        "accum_dtype": "float32",
    }
    # CMake supplies its host C++ compiler through CXX, including for export.
    if kind == "gdn_prefill":
        from xllm.python_v2.platforms.musa.ops.mate.gdn_prefill import synced_gdn_prefill_builder

        tilelang_fused_chunk_gdn_prefill = synced_gdn_prefill_builder()
        prefill_opts = dict(options)
        prefill_opts.setdefault("use_initial_state_mask", False)
        kernel = tilelang_fused_chunk_gdn_prefill(
            **prefill_opts,
            g_dtype=torch.float32,
            h0_dtype=torch.float32,
            ht_dtype=torch.float32,
            o_dtype=torch.bfloat16,
            use_state_indices=False,
        )
    elif kind == "gdn_mtp_ckpt":
        from mate.gdn_kernels.tilelang import gdn_mtp

        from xllm.core.kernels.musa.aot_builders.build_mate_gdn_mtp_ckpt import build_gdn_mtp_ckpt_kernel

        tile_v, _, ilp_rows = gdn_mtp._get_mtp_config(
            batch_size=cfg["rep_batch"],
            seq_len=cfg["seq_len"],
            num_v_heads=cfg["H"],
            v_dim=128,
            cache_intermediate_states=True,
            state_dtype="float32",
        )
        kernel = build_gdn_mtp_ckpt_kernel(
            seq_len=cfg["seq_len"],
            qk_head=cfg["Hg"],
            head=cfg["H"],
            tile_v=tile_v,
            ilp_rows=ilp_rows,
            target=json.loads(os.environ["TILELANG_DEFAULT_TARGET"]),
        )
    elif kind == "gemma_rmsnorm_fp8":
        from xllm.core.kernels.musa.aot_builders.build_mate_gemma_rmsnorm_fp8 import build_gemma_rmsnorm_fp8_kernel

        kernel = build_gemma_rmsnorm_fp8_kernel(
            hidden_size=cfg["hidden_size"],
            has_residual=cfg["has_residual"],
            write_normed=cfg["write_normed"],
            target=json.loads(os.environ["TILELANG_DEFAULT_TARGET"]),
        )
    else:
        kernel = tilelang_kkt_solve(**options)
    return _export_tilelang_operator(recipe, kernel, library)


def _build_qsa_prefill_operator(recipe: dict[str, Any], source: Path, library: Path) -> dict[str, Any]:
    """Export the musa-1111 Q initialization fix without modifying the MATE installation."""
    # Validated with MATE 0.2.8.post2. The Q producer uses a 128-thread
    # subgroup and must finish clearing q_shared before copying valid heads.
    barrier = recipe["q_init_barrier"]
    barrier_id, threads = barrier["id"], barrier["threads"]
    if not 0 <= barrier_id < 16 or threads != 128:
        raise ValueError(f"Invalid QSA Q initialization barrier: {barrier}")
    staging = re.compile(
        r"^(?P<indent>[ \t]+)T\.clear\(\s*q_shared\s*\)[ \t]*\n"
        r"(?P=indent)T\.copy\(\s*q\[\s*row_id\s*,",
        re.MULTILINE,
    )
    text = source.read_text()
    matches = list(staging.finditer(text))
    if len(matches) != 1:
        lines = text.splitlines()
        context = [
            "\n".join(lines[max(0, index - 1) : index + 5])
            for index, line in enumerate(lines)
            if "T.clear" in line and "q_shared" in line
        ]
        raise RuntimeError(
            f"{source}: expected one T.clear(q_shared) followed by T.copy(q[row_id, ...); "
            f"found {len(matches)}. Q staging context: {context}"
        )
    match = matches[0]
    copy_start = text.index("\n", match.start()) + 1
    synchronized = f"{match['indent']}T.sync_threads({barrier_id}, {threads})\n"
    patched = text[:copy_start] + synchronized + text[copy_start:]
    # Honor TILELANG_DEFAULT_TARGET (MP31) when no MUSA device is visible during AOT.
    patched, target_replacements = re.subn(r'target\s*=\s*"musa"', "target=None", patched)
    if target_replacements == 0:
        raise RuntimeError(f'{source}: expected target="musa" in QSA TileLang decorators')
    staged_source = library.parent / "qsa_core_qinit.py"
    aot_bundle.write_if_changed(staged_source, patched)
    spec = importlib.util.spec_from_file_location("mate.qsa_kernels.tilelang.qsa_core_qinit", staged_source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load the QSA prefill compiler source: {staged_source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    kernel = module._qsa_core_paged_prefill_kernel(**recipe["config"])
    return _export_tilelang_operator(recipe, kernel, library)


def _export_tilelang_operator(recipe: dict[str, Any], kernel: Any, library: Path) -> dict[str, Any]:
    output_indices = tuple(recipe.get("output_indices", ()))
    if len(set(output_indices)) != len(output_indices) or any(
        not 0 <= index < recipe["arity"] for index in output_indices
    ):
        raise ValueError(f"Invalid output indices for {recipe['name']}: {output_indices}")
    args = []
    for param in kernel.prim_func.params:
        if param in kernel.prim_func.buffer_map:
            args.append({"type": "DLTensor*"})
        elif str(param.dtype) == "int32":
            args.append({"type": "int"})
        elif str(param.dtype) in ("float32", "float64"):
            args.append({"type": "float"})
        else:
            raise RuntimeError(f"Unsupported TileLang parameter in {recipe['name']}: {param}")
    schema = {"type": "ffi.Function", "args": [{"type": "None"}, *args]}
    if tuple(kernel.adapter.result_idx or ()) != output_indices or schema != FFI_SIGNATURES[recipe["kind"]]:
        raise RuntimeError(f"MUSA operator TIR signature mismatch: {recipe['name']}: {schema}")
    library.parent.mkdir(parents=True, exist_ok=True)
    cached_library = getattr(kernel.adapter, "libpath", None)
    if cached_library is None:
        # The TileLang disk cache can fail its atomic rename and still leave
        # libpath unset. Export straight into the bundle workspace.
        kernel.adapter.get_exportable_executable().export_library(str(library))
    else:
        cached_path = Path(cached_library).resolve()
        cache_root = Path(os.environ["TILELANG_CACHE_DIR"]).resolve()
        if not cached_path.is_file() or not cached_path.is_relative_to(cache_root):
            raise RuntimeError(f"TileLang operator is not from this build's compiler cache: {cached_path}")
        shutil.copy2(cached_path, library)
    if not library.is_file():
        raise RuntimeError(f"TileLang did not write {library}; cache library was {cached_library}")
    return schema


def _metadata_spec(recipe: dict[str, Any]) -> Any:
    """Link parallel-built warp variants with one runtime-GQA metadata entry."""
    from mate.jit import env as jit_env
    from mate.jit.attention.fmha.fmha_get_metadata import gen_fmha_metadata_spec
    from mate.jit.utils import EXPORT_FUNC, TVM_HEADER

    name = recipe["name"]
    warps = recipe["config"]["num_warps"]
    helper = f"{name}_warps{warps[0]}"
    config = {**recipe["config"], "head_ratio": 1, "num_warps": warps[0], "func_name": helper}
    original = gen_fmha_metadata_spec(config)
    source = next(iter(original.generated_sources.values())).render()
    # MATE passes HeadRatio as a kernel argument, not a template parameter.
    # Keep its scheduling algorithm while sharing the device code across GQA.
    replacements = {
        "constexpr int HeadRatio = 1;": "const int32_t HeadRatio = num_heads_q / num_heads_kv;",
        f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({helper}, {helper});": "",
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise RuntimeError("Pinned MATE metadata source no longer matches the shared export adapter")
        source = source.replace(before, after)
    signature = re.search(rf"void {helper}\s*\((.*?)\)\s*\{{", source, re.DOTALL)
    if signature is None:
        raise RuntimeError("Pinned MATE metadata function declaration is missing")
    parameters = signature[1]
    arguments = ", ".join(parameter.split()[-1] for parameter in parameters.split(","))
    if len(parameters.split(",")) != recipe["arity"]:
        raise RuntimeError("Pinned MATE metadata argument count changed")
    sources = {}
    declarations = []
    cases = []
    warp_declaration = f"constexpr int NumWarps = {warps[0]};"
    if source.count(warp_declaration) != 1:
        raise RuntimeError("Pinned MATE metadata warp declaration changed")
    for count in warps:
        function = f"{name}_warps{count}"
        path = jit_env.MATE_GEN_SRC_DIR / f"{function}.mu"
        sources[path] = source.replace(helper, function).replace(warp_declaration, f"constexpr int NumWarps = {count};")
        declarations.append(f"void {function}({parameters});")
        cases.append(f"    case {count}: {function}({arguments}); return;")
    dispatcher = jit_env.MATE_GEN_SRC_DIR / f"{name}.cpp"
    batch_per_warp = FA3_METADATA_BATCH_PER_WARP
    sources[dispatcher] = (
        "#include <algorithm>\n#include <cstdint>\n"
        + TVM_HEADER
        + "using namespace tvm;\n"
        + "\n".join(declarations)
        + f"\nvoid {name}({parameters}) {{\n"
        + "  const int64_t num_warps = std::min<int64_t>(\n"
        + f"      (static_cast<int64_t>(batch_size) + {batch_per_warp - 1}) / {batch_per_warp}, {warps[-1]});\n"
        + "  switch (num_warps) {\n"
        + "\n".join(cases)
        + '\n    default: TVM_FFI_THROW(ValueError) << "Invalid MUSA metadata warp count";\n  }\n}\n'
        + EXPORT_FUNC.render(func_name=name)
    )
    return dataclasses.replace(original, sources=list(sources), generated_sources=sources)


_PAGED_MQA_SOURCE = r"""#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>
#include <musa_runtime.h>
#include <mutlass/device_kernel.h>
#include <cstdint>
#include "dsv41_mp31_bf16_paged_mqa.hpp"
#include "op_utils.hpp"

namespace ffi = tvm::ffi;
using namespace mute;

void @FUNCTION@(ffi::TensorView q,
             ffi::TensorView index_cache,
             ffi::TensorView block_table,
             ffi::TensorView head_weights,
             ffi::TensorView positions,
             ffi::TensorView cand_mask,
             ffi::TensorView out_logits,
             int64_t committed,
             int64_t ratio,
             int64_t has_cand,
             int64_t pos_is_i64,
             int64_t bt_is_i64,
             int64_t groups_per_req,
             int64_t num_mps) {
  constexpr uint32_t kNextN = @NEXT_N@;
  constexpr uint32_t kNumHeads = 32;
  constexpr uint32_t kHeadDim = 128;
  constexpr uint32_t kBlockKV = 64;
  constexpr uint32_t kNumWS = 4;
  constexpr uint32_t kStagesQ = 2;
  constexpr uint32_t kStagesK = 2;
  constexpr bool kExact = false;

  const int32_t total_q = static_cast<int32_t>(q.size(0));
  const int32_t batch_size = total_q / static_cast<int32_t>(kNextN);
  const int32_t num_pages = static_cast<int32_t>(index_cache.size(0));
  const int32_t page_size = static_cast<int32_t>(index_cache.size(1));
  const int32_t num_kv_blocks = num_pages * (page_size / static_cast<int32_t>(kBlockKV));
  const int32_t max_pages = static_cast<int32_t>(block_table.size(1));

  using Element = mutlass::bfloat16_t;
  auto stride_q = make_stride(int64_t(kHeadDim), _1{});
  auto stride_k = make_stride(int64_t(kHeadDim), _1{}, int64_t(kBlockKV) * int64_t(kHeadDim));
  auto stride_bt = make_stride(int64_t(block_table.stride(0)), _1{});
  auto stride_logits = make_stride(int64_t(out_logits.stride(0)), _1{});

  using Kernel = xllm::dsv41::paged_mqa::Mp31Bf16PagedMqaLogits<
      kNextN, kNumHeads, kHeadDim, kBlockKV, kNumWS, kStagesQ, kStagesK, kExact,
      decltype(stride_q), decltype(stride_k), decltype(stride_bt), decltype(stride_logits)>;

  typename Kernel::Arguments args = {
      .ptr_q = static_cast<Element const*>(q.data_ptr()),
      .stride_q = stride_q,
      .ptr_k = static_cast<Element const*>(index_cache.data_ptr()),
      .stride_k = stride_k,
      .ptr_hw_bf16 = static_cast<uint16_t const*>(head_weights.data_ptr()),
      .ptr_pos_i64 = pos_is_i64 ? static_cast<int64_t const*>(positions.data_ptr()) : nullptr,
      .ptr_pos_i32 = pos_is_i64 ? nullptr : static_cast<int32_t const*>(positions.data_ptr()),
      .ptr_cand = has_cand ? static_cast<uint8_t const*>(cand_mask.data_ptr()) : nullptr,
      .ptr_bt_i32 = bt_is_i64 ? nullptr : static_cast<int32_t const*>(block_table.data_ptr()),
      .ptr_bt_i64 = bt_is_i64 ? static_cast<int64_t const*>(block_table.data_ptr()) : nullptr,
      .stride_block_table = stride_bt,
      .ptr_logits = static_cast<float*>(out_logits.data_ptr()),
      .stride_logits = stride_logits,
      .batch_size = batch_size,
      .groups_per_req = static_cast<int32_t>(groups_per_req),
      .num_kv_blocks_total = num_kv_blocks,
      .committed = static_cast<int32_t>(committed),
      .max_pages = max_pages,
      .ratio = static_cast<int32_t>(ratio),
      .page_size = page_size,
  };

  TVM_FFI_ICHECK(ratio > 0 && groups_per_req > 0 && num_mps > 0);
  TVM_FFI_ICHECK(page_size > 0 && page_size % 64 == 0);
  TVM_FFI_ICHECK(total_q % kNextN == 0);
  check_mp31(q.device(), "dsv41_bf16_paged_mqa");
  ffi::MUSADeviceGuard device_guard(q.device().device_id);
  musaStream_t stream = get_stream(q.device());
  auto params = Kernel::to_underlying_arguments(args);
  mutlass::device_kernel<Kernel>
      <<<static_cast<uint32_t>(num_mps), Kernel::MaxThreadsPerBlock, Kernel::SharedStorageSize, stream>>>(params);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}

"""


def _dsv41_aot_include_paths() -> list[Path]:
    from mate.jit import env as jit_env

    paths = [
        Path(__file__).parent / "deepseek_v41/aot",
        Path(jit_env.MATE_INCLUDE_DIR),
        Path(jit_env.MUTLASS_INCLUDE_DIR),
        Path(jit_env.MATE_CSRC_DIR),
    ]
    include = Path(jit_env.MATE_CSRC_DIR) / "include"
    if include.is_dir():
        paths.append(include)
    return paths


def _dsv41_w4a8_source(
    function: str,
    parameters: str,
    block_m: int,
    block_n: int,
    stages_b: int,
    stages_a: int,
    scheduler_group: int,
    ragged: bool,
    fused: bool,
    kind: str,
) -> str:
    gemm_type = "MGroupedContiguous" if ragged else "MGroupedMasked"
    guard = kind != "dsv41_w4a8_masked_gemm" or block_m == 32 or stages_b == 4
    live_epilogue = ragged and (fused or block_m == 16)
    boolean = lambda value: "true" if value else "false"
    dim = (
        "const int64_t m = a.size(0), k = a.size(1), groups = b.size(0), n = b.size(1);"
        if ragged
        else "const int64_t groups = a.size(0), m = a.size(1), k = a.size(2), n = b.size(1);"
    )
    strides = (
        "auto stride_a = make_stride(a.stride(0), _1{}, m * a.stride(0));\n"
        "auto stride_scale_a = make_stride(scale_a.stride(0), _1{}, m * scale_a.stride(0));\n"
        "auto stride_d = make_stride(d.stride(0), _1{}, m * d.stride(0));"
        if ragged
        else "auto stride_a = make_stride(a.stride(1), _1{}, a.stride(0));\n"
        "auto stride_scale_a = make_stride(scale_a.stride(1), _1{}, scale_a.stride(0));\n"
        "auto stride_d = make_stride(d.stride(1), _1{}, d.stride(0));"
    )
    live = (
        "args.ptr_live_m = opt_live_m.has_value() ? "
        "reinterpret_cast<int32_t const*>(opt_live_m.value().data_ptr()) : nullptr;"
        if ragged
        else ""
    )
    activation = (
        "args.limit = static_cast<float>(limit); args.inv_scale = static_cast<float>(inv_scale);" if fused else ""
    )
    masked = "labels" if ragged else "masked_m"
    expected = "m" if ragged else "expected_m"
    tile_groups = "static_cast<int64_t>(1)" if ragged else "groups"
    element_d = "mutlass::float_e4m3_t" if fused else "mutlass::bfloat16_t"
    return f'''#include <algorithm>
#include <cstdint>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/musa/device_guard.h>
#include <tvm/ffi/function.h>
#include <mutlass/bfloat16.h>
#include <mutlass/device_kernel.h>
#include <mutlass/float8.h>
#include <mutlass/kernel_hardware_info.h>
#include <mute/tensor.hpp>
#include "dsv41_mp31_w4a8_gemm.hpp"
#include "op_utils.hpp"
namespace ffi = tvm::ffi;
void {function}({parameters}) {{
  using namespace mute;
  using A = mutlass::float_e4m3_t;
  using B = mute::int4_t;
  using D = {element_d};
  using Tile = mute::Shape<mute::Int<{block_m}>, mute::Int<{block_n}>, mute::Int<256>>;
  using Kernel = xllm::dsv41::Mp31MixedDtypeMoeGEMMS4FP8<A, B, float, mutlass::bfloat16_t, D, Tile,
      {stages_b}, {stages_a}, {scheduler_group}, mate::deep_gemm::GemmType::{gemm_type},
      {boolean(fused)}, {boolean(guard)}, {boolean(live_epilogue)}>;
  {dim}
  if (groups == 0 || m == 0 || n == 0 || k == 0) {{ return; }}
  {strides}
  auto stride_b = make_stride(b.stride(1) * 2, _1{{}}, b.stride(0) * 2);
  auto stride_scale_b = make_stride(scale_b.stride(1), _1{{}}, scale_b.stride(0));
  check_mp31(a.device(), "{function}");
  ffi::MUSADeviceGuard device_guard(a.device().device_id);
  const int mp_count = mutlass::KernelHardwareInfo::query_device_multiprocessor_count();
  const int64_t m_blocks = (m + {block_m} - 1) / {block_m};
  const int64_t n_blocks = (n + {block_n} - 1) / {block_n};
  const int64_t total_tiles = {tile_groups} * m_blocks * n_blocks;
  const int64_t max_grid = std::max<int64_t>(1, std::min<int64_t>(total_tiles, static_cast<int64_t>(65535)));
  const int launch_num_mps = static_cast<int>(
      num_mps > 0 ? std::min<int64_t>(num_mps, max_grid)
                  : std::min<int64_t>(mp_count, max_grid));
  musaStream_t stream = get_stream(a.device());
  typename Kernel::Arguments args{{}};
  args.ptr_a = reinterpret_cast<A const*>(a.data_ptr());
  args.ptr_b = reinterpret_cast<B const*>(b.data_ptr());
  args.ptr_scale_a = reinterpret_cast<float const*>(scale_a.data_ptr());
  args.ptr_scale_b = reinterpret_cast<mutlass::bfloat16_t const*>(scale_b.data_ptr());
  args.ptr_d = reinterpret_cast<D*>(d.data_ptr());
  args.ptr_masked_m = reinterpret_cast<int32_t const*>({masked}.data_ptr());
  {live}
  args.stride_a = stride_a; args.stride_b = stride_b;
  args.stride_scale_a = stride_scale_a; args.stride_scale_b = stride_scale_b; args.stride_d = stride_d;
  args.m = static_cast<int>(m); args.n = static_cast<int>(n); args.k = static_cast<int>(k);
  args.num_groups = static_cast<int>(groups); args.expected_m = static_cast<int>({expected});
  args.num_mps = launch_num_mps;
  {activation}
  auto params = Kernel::to_underlying_arguments(args);
  dim3 grid = Kernel::get_grid_shape(params);
  mutlass::device_kernel<Kernel><<<grid, Kernel::MaxThreadsPerBlock, Kernel::SharedStorageSize, stream>>>(params);
  MATE_CHECK_MUSA_KERNEL_LAUNCH();
}}
'''


def _dsv41_multi_spec(recipe: dict[str, Any]) -> Any:
    from mate.jit import env as jit_env
    from mate.jit.core import gen_jit_spec
    from mate.jit.utils import TVM_HEADER

    kind = recipe["kind"]
    name = recipe["function"]
    tensor = "ffi::TensorView"
    optional = "ffi::Optional<ffi::TensorView>"
    i64 = "int64_t"
    floating = "double"
    common = [(tensor, name) for name in ("a", "scale_a", "b", "scale_b", "d")]
    variants = {
        "dsv41_w4a8_masked_gemm": [(16, 256, 4, 2, 1), (32, 256, 3, 3, 4), (16, 128, 5, 5, 4), (16, 256, 3, 3, 4)],
        "dsv41_w4a8_masked_gu_swiglu": [(16, 128, 5, 5, 4), (16, 256, 4, 2, 4), (32, 256, 3, 3, 4)],
        "dsv41_w4a8_ragged_gu_swiglu": [(16, 128, 5, 5, 4), (16, 256, 4, 2, 4), (32, 256, 3, 3, 4)],
        "dsv41_w4a8_ragged_dn": [(16, 256, 4, 2, 1), (32, 256, 3, 3, 4)],
        "dsv41_bf16_paged_mqa": [1, 2],
    }
    paged = kind == "dsv41_bf16_paged_mqa"
    ragged = "ragged" in kind
    fused = "swiglu" in kind
    if paged:
        params = [
            (tensor, n)
            for n in ("q", "index_cache", "block_table", "head_weights", "positions", "cand_mask", "out_logits")
        ]
        params += [
            (i64, n) for n in ("committed", "ratio", "has_cand", "pos_is_i64", "bt_is_i64", "groups_per_req", "num_mps")
        ]
        selector = "next_n"
    else:
        params = common + [(tensor, "labels" if ragged else "masked_m")]
        params += [(optional, "opt_live_m")] if ragged else [(i64, "expected_m")]
        params += [(i64, "num_mps")]
        if fused:
            params += [(floating, "limit"), (floating, "inv_scale")]
        selector = "variant_id"
    declarations = []
    cases = []
    sources = {}
    arguments = ", ".join(n for _, n in params)
    parameter_text = ", ".join(f"{t} {n}" for t, n in params)
    for index, variant in enumerate(variants[kind]):
        value = variant if paged else index
        helper = f"{name}_variant_{value}"
        declarations.append(f"void {helper}({parameter_text});")
        cases.append(f"    case {value}: {helper}({arguments}); return;")
        path = jit_env.MATE_GEN_SRC_DIR / f"{helper}.mu"
        if paged:
            source = _PAGED_MQA_SOURCE.replace("@FUNCTION@", helper).replace("@NEXT_N@", str(value))
        else:
            m, n, stages_b, stages_a, groups = variant
            source = _dsv41_w4a8_source(helper, parameter_text, m, n, stages_b, stages_a, groups, ragged, fused, kind)
        sources[path] = source
    dispatcher = jit_env.MATE_GEN_SRC_DIR / f"{name}_dispatcher.cpp"
    sources[dispatcher] = (
        "#include <cstdint>\n#include <tvm/ffi/container/tensor.h>\n#include <tvm/ffi/function.h>\n"
        "#include <tvm/ffi/error.h>\n"
        + TVM_HEADER
        + "\nnamespace ffi = tvm::ffi;\n"
        + "\n".join(declarations)
        + f"\nvoid {name}({parameter_text}, int64_t {selector}) {{\n"
        + f"  switch ({selector}) {{\n"
        + "\n".join(cases)
        + '\n    default: TVM_FFI_THROW(ValueError) << "Invalid DSV41 kernel variant";\n  }\n}\n'
        + f"TVM_FFI_DLL_EXPORT_TYPED_FUNC({name}, {name});\n"
    )
    spec = gen_jit_spec(
        name=recipe["name"],
        sources=list(sources),
        extra_cuda_cflags=["-Od3", "-O3", "-std=c++17"],
        extra_include_paths=_dsv41_aot_include_paths(),
    )
    return dataclasses.replace(spec, generated_sources=sources)


def _attention_cache_specs(workspace: Path) -> list[Any]:
    from mate.jit import env as jit_env
    from mate.jit.attention.fmha.fmha_fwd import gen_fmha_fwd_spec
    from mate.jit.attention.fmha.fmha_get_metadata import gen_fmha_metadata_spec

    jit_env.MATE_GEN_SRC_DIR = workspace / "generated"
    # Python attention dispatches by native MATE cache key, outside the C++ FFI bundle.
    return [
        *(gen_fmha_fwd_spec(config) for config in fmha_forward_cache_configs()),
        *(gen_fmha_metadata_spec(config) for config in fmha_metadata_cache_configs()),
    ]


def _build_mate_operators(
    workspace: Path, jobs: int, cache_specs: list[Any]
) -> tuple[dict[str, Path], dict[str, dict[str, Path]]]:
    from mate.jit import build_jit_specs
    from mate.jit import env as jit_env
    from mate.jit.attention.fmha.fmha_combine import gen_fmha_fwd_combine_spec
    from mate.jit.attention.fmha.fmha_fwd import _get_fmha_fwd_extra_cuda_cflags, gen_fmha_fwd_spec
    from mate.jit.attention.fmha.fmha_utils import fmha_extra_include_paths
    from mate.jit.core import gen_jit_spec
    from mate.jit.gemm_ops import gen_gemm_ops_spec

    cache = jit_env.MATE_JIT_DIR
    jit_env.MATE_JIT_DIR = workspace / "compiled"
    generators = {
        "forward": gen_fmha_fwd_spec,
        "combine": gen_fmha_fwd_combine_spec,
    }
    specs = []
    assets = {}
    mate_recipes = [
        recipe
        for recipe in OPERATOR_RECIPES
        if recipe["kind"] in (*generators, "fp8_gate_quant_forward", "metadata", "bmm", "moe_gemm")
        or recipe["kind"].startswith("dsv41_")
    ]
    for recipe in mate_recipes:
        config = {**recipe["config"], "func_name": recipe["name"]}
        if recipe["kind"] in (
            "dsv41_w4a8_masked_gemm",
            "dsv41_w4a8_masked_gu_swiglu",
            "dsv41_w4a8_ragged_gu_swiglu",
            "dsv41_w4a8_ragged_dn",
            "dsv41_bf16_paged_mqa",
        ):
            original = _dsv41_multi_spec(recipe)
        elif recipe["kind"].startswith("dsv41_"):
            if recipe["kind"] == "dsv41_fp8_mqa_logits_out":
                from mate.jit.gemm.deep_gemm.deep_gemm_utils import DEEP_GEMM_CUDA_FLAGS

                flags = [*DEEP_GEMM_CUDA_FLAGS, "-fno-signed-zeros"]
            elif recipe["kind"] == "dsv41_fp4_v4_fast":
                flags = [
                    "-Od3",
                    "-O2",
                    "-DNDEBUG",
                    "-fno-strict-aliasing",
                    "-mllvm",
                    "-mtgpu-load-cluster-mutation=1",
                    "-mllvm",
                    "--num-dwords-of-load-in-mutation=64",
                    "-std=c++17",
                    "-Wno-deprecated-declarations",
                ]
            else:
                flags = ["-O3", "-std=c++17"]
            original = gen_jit_spec(
                name=recipe["name"],
                sources=[Path(__file__).parent / "deepseek_v41/aot" / f"{recipe['kind']}.mu"],
                extra_cuda_cflags=flags,
                extra_include_paths=_dsv41_aot_include_paths(),
            )
        elif recipe["kind"] == "moe_gemm":
            original, kernel = _moe_gemm_spec(recipe)
            assets[recipe["name"]] = {"kernel.o": kernel}
        elif recipe["kind"] == "bmm":
            original = gen_gemm_ops_spec()
        elif recipe["kind"] == "fp8_gate_quant_forward":
            original = gen_jit_spec(
                name=recipe["name"],
                sources=[Path(__file__).parent / "fmha_fwd_fp8_contig_gqa6_gate_quant.mu"],
                extra_cuda_cflags=_get_fmha_fwd_extra_cuda_cflags({"element": "mutlass::float_e4m3_t"}),
                extra_include_paths=fmha_extra_include_paths(),
            )
        elif recipe["kind"] == "metadata":
            original = _metadata_spec(recipe)
        else:
            original = generators[recipe["kind"]](config)
        specs.append(
            dataclasses.replace(
                original,
                name=recipe["name"],
                aot_path=None,
                extra_cflags=[*(original.extra_cflags or []), "-DTVM_FFI_DLL_EXPORT_INCLUDE_METADATA=1"],
                extra_cuda_cflags=[*(original.extra_cuda_cflags or []), "-DTVM_FFI_DLL_EXPORT_INCLUDE_METADATA=1"],
            )
        )
    build_jit_specs([*specs, *cache_specs], jobs=jobs, verbose=True, skip_prebuilt=False)
    for spec in cache_specs:
        destination = cache / spec.name / spec.jit_library_path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(spec.jit_library_path, destination)

    return {spec.name: spec.jit_library_path for spec in specs}, assets


def _build_bundle(output: Path, build: Path, header: Path, jobs: int, check_only: bool = False) -> None:
    if jobs < 1:
        raise ValueError("MUSA operator build jobs must be positive")
    if output == build or output in build.parents or build in output.parents:
        raise ValueError("MUSA bundle output and compiler workspace must be separate directories")
    if os.getenv("MATE_MUSA_ARCH_LIST", "3.1").strip() != "3.1":
        raise RuntimeError("The supported MUSA operator profile targets MP31; use MATE_MUSA_ARCH_LIST=3.1")
    os.environ["MATE_MUSA_ARCH_LIST"] = "3.1"
    os.environ["MATE_WORKSPACE_BASE"] = str(build.resolve())
    # The compiler profile is MP31 even when no device is visible during AOT.
    # Bare "musa" otherwise defaults to MP22 and disables TMA on this SDK.
    os.environ["TILELANG_DEFAULT_TARGET"] = json.dumps(_MUSA_TILELANG_TARGET)
    dist = importlib.metadata.distribution("mate")
    mate_root = Path(dist.locate_file("mate"))
    identity = _source_identity(mate_root)
    if not identity["cxx11_abi"]:
        raise RuntimeError("The pinned MUSA operator profile requires the C++11 ABI")
    bundle_id = aot_bundle.bundle_identity(identity)
    cache_dir = build.resolve() / "tilelang" / bundle_id
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "tmp").mkdir(parents=True, exist_ok=True)
    os.environ["TILELANG_CACHE_DIR"] = str(cache_dir)
    # TileLang writes the compiled library here before renaming it into the
    # cache. The directory is not created by default, so the rename fails and
    # the operator .so never lands in the bundle.
    os.environ["TILELANG_TMP_DIR"] = str(cache_dir / "tmp")
    workspace = build / bundle_id
    cache_specs = _attention_cache_specs(workspace)
    cache_libraries = [spec.jit_library_path for spec in cache_specs]
    _INPUT_FILES.update(cache_libraries)
    if check_only:
        if not (output / ".build.lock").is_file():
            raise RuntimeError(f"MUSA operator bundle has not been built: {output}")
        with (output / ".build.lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            if not all(path.is_file() for path in cache_libraries):
                raise RuntimeError("Incomplete MUSA attention cache")
            manifest = aot_bundle.validate_bundle(output, bundle_id)
            records = {record["name"]: record for record in manifest["operators"]}
            for recipe in OPERATOR_RECIPES:
                library = output / recipe["name"] / f"{recipe['name']}.so"
                aot_bundle.validate_export(
                    library,
                    recipe.get("function", recipe["name"]),
                    recipe["kind"],
                    records[recipe["name"]].get("tir_schema"),
                )
        logger.info("MUSA operator bundle verified without building: %s", bundle_id)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        aot_bundle.check_unmanaged_operators(output)
        if (output / "manifest.json").is_file() and all(path.is_file() for path in cache_libraries):
            try:
                manifest = aot_bundle.validate_bundle(output, bundle_id)
            except (OSError, ValueError, KeyError, RuntimeError):
                logger.info("MUSA operator bundle is stale or incomplete; rebuilding from pinned inputs.")
            else:
                records = {record["name"]: record for record in manifest["operators"]}
                for recipe in OPERATOR_RECIPES:
                    library = output / recipe["name"] / f"{recipe['name']}.so"
                    aot_bundle.validate_export(
                        library,
                        recipe.get("function", recipe["name"]),
                        recipe["kind"],
                        records[recipe["name"]].get("tir_schema"),
                    )
                aot_bundle.write_if_changed(
                    header,
                    header_content(
                        bundle_id,
                        manifest["operators"],
                        manifest["fused_moe_kernels"],
                        aot_bundle.hash_file(output / "manifest.json", "sha512"),
                    ),
                )
                logger.info("MUSA operator bundle verified: %s", bundle_id)
                return
        libraries, assets = _build_mate_operators(workspace, jobs, cache_specs)
        records = []
        for recipe in OPERATOR_RECIPES:
            name = recipe["name"]
            tir_schema = None
            if name not in libraries:
                library = workspace / "compiled" / name / f"{name}.so"
                if recipe["kind"] == "qsa_prefill":
                    tir_schema = _build_qsa_prefill_operator(
                        recipe, mate_root / "qsa_kernels/tilelang/qsa_core.py", library
                    )
                else:
                    tir_schema = _build_gdn_operator(recipe, library)
                libraries[name] = library
            records.append(
                aot_bundle.publish_operator(output, recipe, libraries[name], assets.get(name, {}), tir_schema)
            )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "profile": PROFILE,
            "bundle_id": bundle_id,
            "inputs": identity,
            "operators": records,
            "fused_moe_kernels": _build_fused_moe_kernels(output, build / bundle_id),
        }
        aot_bundle.write_if_changed(output / ".bundle-id", bundle_id + "\n")
        aot_bundle.write_if_changed(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        aot_bundle.validate_bundle(output, bundle_id)
        aot_bundle.write_if_changed(
            header,
            header_content(
                bundle_id,
                manifest["operators"],
                manifest["fused_moe_kernels"],
                aot_bundle.hash_file(output / "manifest.json", "sha512"),
            ),
        )
        logger.info(
            "Built and verified %d MUSA FFI operators and %d fused MoE kernels.", len(records), len(FUSED_MOE_RECIPES)
        )


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument(
        "--jobs", type=int, default=os.getenv("XLLM_MUSA_AOT_JOBS", os.getenv("MAX_JOBS", os.cpu_count() or 1))
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--stamp", type=Path)
    parser.add_argument("--depfile", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (args.stamp is None) != (args.depfile is None) or (args.check_only and args.stamp is not None):
        parser.error("--stamp and --depfile must be supplied together, only when building")
    _build_bundle(
        args.output_dir.resolve(), args.build_dir.resolve(), args.header.resolve(), args.jobs, args.check_only
    )
    if args.stamp is not None:
        # Track hashed compiler inputs, package inventories and published outputs.
        # Directory dependencies also invalidate additions/removals and unknown assets.
        dependencies = _INPUT_FILES | {args.output_dir.resolve(), Path(sys.executable).resolve()}
        dependencies.update(path for path in args.output_dir.resolve().rglob("*") if path.suffix != ".tmp")

        def _escape(path: Path) -> str:
            return (
                str(path.absolute())
                .replace("\\", "\\\\")
                .replace("$", "$$")
                .replace("#", "\\#")
                .replace(" ", "\\ ")
                .replace(":", "\\:")
            )

        aot_bundle.write_if_changed(
            args.depfile, _escape(args.stamp) + ": " + " ".join(_escape(path) for path in sorted(dependencies)) + "\n"
        )
        args.stamp.parent.mkdir(parents=True, exist_ok=True)
        args.stamp.touch()


if __name__ == "__main__":
    _main()
