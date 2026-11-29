# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Verify an archived 4.3.8 build layout and replay its CPU-only Ninja graph."""
import argparse
import hashlib
from importlib.metadata import distribution
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from replay_sources import MANIFEST

HERE = Path(__file__).resolve().parent
INPUTS = json.loads((HERE / "verified_build_inputs.json").read_text())
WORKSPACE = Path("/workspace/xllm-mt-main")
BUILD_REL = Path("build/cmake.linux-x86_64-cpython-310")
ELF_REL = Path("build/lib.linux-x86_64-cpython-310/xllm/xllm")
ALIASES = Path("/usr/local/lib/python3.10/dist-packages")
SDK = Path("/usr/local/musa")
MKL = Path("/opt/intel/oneapi/mkl/lib/intel64")


def digest(path):
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            hashed.update(block)
    return hashed.hexdigest()


def checked_hash(path, expected):
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch at {path}: expected {expected}, got {actual}")
    return actual


def verify_sources(source, variant):
    entry = MANIFEST["variants"][variant]
    expected = MANIFEST["common_source_sha256"] | entry["variant_source_sha256"]
    if len(expected) != entry["source_count"]:
        raise ValueError("The recorded source count is inconsistent")
    for name, sha in expected.items():
        path = source / name
        if not path.resolve(strict=True).is_relative_to(source):
            raise ValueError(f"Source path escapes the build workspace: {name}")
        checked_hash(path, sha)
    return {"source_count": len(expected), "measured_ELF_sha256": entry["measured_ELF_sha256"]}


def verify_toolchain(build, header):
    if platform.machine() != "x86_64" or sys.version_info[:2] != (3, 10):
        raise RuntimeError("Use the pinned amd64 image and its Python 3.10 environment")
    if list(Path("/dev").glob("mtgpu*")) or list(Path("/dev/dri").glob("renderD*")):
        raise RuntimeError("Do not expose GPU devices to the isolated build container")
    graph, rules = build / "build.sg438.ninja", build / "CMakeFiles/rules.ninja"
    graph_sha = checked_hash(graph, INPUTS["ninja_graph_sha256"])
    checked_hash(rules, INPUTS["ninja_rules_sha256"])
    checked_hash(header, INPUTS["compatibility_header_sha256"])
    graph_text = graph.read_text()
    if str(header) not in graph_text:
        raise ValueError("The compatibility header must be at its recorded path inside the build layout")
    native = {line.split(": ", 1)[0].split()[1] for line in graph_text.splitlines()
              if line.startswith("build xllm/") and ".o: " in line}
    if len(native) != INPUTS["native_objects_in_graph"]:
        raise ValueError("The replay graph differs from the recorded object layout")
    checked_hash(SDK / "bin/mcc", INPUTS["sdk_mcc_sha256"])
    checked_hash(SDK / "lib/clang/14.0.0/include/cuda_wrappers/new", INPUTS["sdk_cuda_new_header_sha256"])
    mapping = SDK / "tools/musamapping"
    if not (mapping / "mcc_wrapper").is_file():
        raise FileNotFoundError(mapping / "mcc_wrapper")
    torch = Path(distribution("torch").locate_file("torch")).resolve(strict=True)
    musa = Path(distribution("torch_musa").locate_file("torch_musa")).resolve(strict=True)
    ffi = torch.parent / "tvm_ffi"
    for name, canonical in (("torch", torch), ("torch_musa", musa), ("tvm_ffi", ffi)):
        if (ALIASES / name).resolve(strict=True) != canonical:
            raise ValueError(f"Legacy Ninja path for {name} does not bind to the selected wheel")
    checked_hash(torch / "share/cmake/Torch/TorchConfig.cmake", INPUTS["torch_config_sha256"])
    checked_hash(torch / "lib/libtorch_cpu.so", INPUTS["torch_cpu_so_sha256"])
    checked_hash(musa / "lib/libmusa_python.so", INPUTS["torch_musa_so_sha256"])
    checked_hash(ffi / "lib/libtvm_ffi.so", INPUTS["tvm_ffi_so_sha256"])
    ninja = Path(sys.prefix) / "bin/ninja"
    if not ninja.is_file():
        raise FileNotFoundError(ninja)
    search = [str(build / "musa_link_wrapper"), str(ninja.parent), str(SDK / "bin"), "/usr/bin", "/bin"]
    libs = [musa / "lib", torch / "lib", ffi / "lib", SDK / "lib", Path("/usr/local/openmpi/lib"), MKL]
    env = dict(os.environ, PATH=":".join(search), LD_PRELOAD="", OMP_NUM_THREADS="1",
               MUSA_HOME=str(SDK), CUDA_HOME=str(SDK), MUSAMAPPING_PATH=str(mapping),
               PYTORCH_INSTALL_PATH=str(torch), LIBTORCH_ROOT=str(torch),
               Torch_DIR=str(torch / "share/cmake/Torch"), TorchMusa_DIR=str(musa / "share/cmake/TorchMusa"),
               MUSA_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1",
               CPATH=f"{ffi / 'include'}:{ffi / '3rdparty/dlpack/include'}",
               TVM_FFI_LIB_DIR=str(ffi / "lib"),
               LIBRARY_PATH=f"{build / 'xllm/core/layers/musa'}:{SDK / 'lib'}:{MKL}",
               LD_LIBRARY_PATH=":".join(map(str, libs)))
    return graph, graph_sha, ninja, env


def build_from_archive(args, proof):
    source = args.source
    if source != WORKSPACE:
        raise ValueError(f"The archived graph was generated at {WORKSPACE}; mount an isolated copy there")
    if args.compatibility_header is None or args.compatibility_header.is_relative_to(source):
        raise ValueError("Supply the archived device placement-new header at its recorded mount path")
    build = source / BUILD_REL
    graph, graph_sha, ninja, env = verify_toolchain(build, args.compatibility_header)
    output = args.output
    if output is None or output.is_relative_to(source):
        raise ValueError("Use a new output directory outside the source workspace")
    output.mkdir()
    command = [str(ninja), "-C", str(build), "-f", graph.name, "-j", str(args.jobs)]
    planned = subprocess.run(command + ["-n", "-v", "xllm"], cwd=source, env=env,
                             capture_output=True, text=True, timeout=90)
    (output / "ninja-dry.log").write_text(planned.stdout + planned.stderr)
    planned.check_returncode()
    actions = sum(bool(re.match(r"^\[\d+/\d+\]", line)) for line in planned.stdout.splitlines())
    if "Re-running CMake" in planned.stdout:
        raise RuntimeError("The archived graph would regenerate. Restore its original dependency layout first.")
    proof.update(graph_sha256=graph_sha, planned_actions=actions, compiled=False)
    if args.mode == "build":
        with (output / "compile.log").open("xb") as log:
            subprocess.run(command + ["-v", "xllm"], cwd=source, env=env,
                           stdout=log, stderr=subprocess.STDOUT, timeout=1320, check=True)
        target = output / "xllm"
        shutil.copy2(source / ELF_REL, target)
        linked = subprocess.run(["ldd", str(target)], capture_output=True, text=True, env=env, check=True)
        (output / "ldd.txt").write_text(linked.stdout)
        if "not found" in linked.stdout:
            raise RuntimeError("The rebuilt ELF has unresolved runtime dependencies")
        proof.update(compiled=actions > 0, ELF_sha256=digest(target))
        proof["ELF_matches_measured"] = proof["ELF_sha256"] == proof["measured_ELF_sha256"]
    (output / "artifact.json").write_text(json.dumps(proof, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=INPUTS["variants"])
    parser.add_argument("--source", type=Path, default=WORKSPACE)
    parser.add_argument("--mode", choices=("sources", "dry-run", "build"), default="sources")
    parser.add_argument("--compatibility-header", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    args.source = args.source.resolve(strict=True)
    if args.output:
        args.output = args.output.resolve()
    if args.compatibility_header:
        args.compatibility_header = args.compatibility_header.absolute()
    proof = {"variant": args.variant, "mode": args.mode, **verify_sources(args.source, args.variant)}
    if args.mode != "sources":
        build_from_archive(args, proof)
    print(json.dumps(proof))


if __name__ == "__main__":
    main()
