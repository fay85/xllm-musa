# TorchMUSA 2.9 build

## Verified workspace layout

- PyTorch 2.9 source build: `/workspace/pytorch`
- TorchMUSA 2.9 source build: `/workspace/torch_musa`
- MUSA toolkit 5.1: `/workspace/MUSA_Toolkits_5.1.0/musa_toolkits_5.1.0`
- MCCL 2.3: `/workspace/MCCL_2.3.0/mccl`
- muDNN C++ runtime: `/usr/local/musa/lib/libmudnncxx.so`

The system Python installation still contains TorchMUSA 2.7. The 2.9 build
must not link libraries from `/usr/local/lib/python3.10/dist-packages/torch_musa`.

## Build

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa
bash scripts/build_torch_musa29.sh
```

The default outputs are:

```text
build/torch_musa29_out/xllm
build/torch_musa29_out/spawn_worker
```

To configure without compiling:

```bash
bash scripts/build_torch_musa29.sh --configure-only
```

To reuse an existing configured build:

```bash
bash scripts/build_torch_musa29.sh --build-only xllm spawn_worker
```

The script creates two private header overlays below the build directory. Both
exclude the PyTorch-bundled `google/protobuf` headers so xLLM continues to use
the ABI-compatible vcpkg protobuf headers. The generated TorchMUSA API remains
ahead of native PyTorch 2.9 to keep mapped CUDA/MUSA declarations consistent;
native PyTorch supplies headers missing from that compatibility tree. The
script also installs a linker shim that
rewrites system TorchMUSA 2.7, PyTorch, and MCCL paths to the selected 2.9
workspaces and appends the MUSA device libraries required by
`libmusa_kernels.so`.

## Runtime requirements

Use the same source-built libraries when launching:

```bash
export PYTHONPATH=/workspace/pytorch:/workspace/torch_musa
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export XLLM_MUSA_PYTHON_LIB=/workspace/torch_musa/torch_musa/lib/libmusa_python.so.2
export TORCH_MUSA_EXTENSION_SO=/workspace/torch_musa/torch_musa/_MUSAC.cpython-310-x86_64-linux-gnu.so
export XLLM_LD_LIBRARY_PATH=/workspace/torch_musa/torch_musa/lib:/workspace/MCCL_2.3.0/mccl/lib:/workspace/MUSA_Toolkits_5.1.0/musa_toolkits_5.1.0/lib:/workspace/pytorch/torch/lib:/usr/local/musa/lib
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:False
```

`expandable_segments:True` is incompatible with the Mate MegaMoE symmetric
IPC buffer. It fails at `musaIpcGetMemHandle` and must not be used when
`XLLM_DSV4_MUSA_MATE_FP8_MOE=1`.

## ABI check

```bash
LD_LIBRARY_PATH=/workspace/torch_musa/torch_musa/lib:/workspace/MCCL_2.3.0/mccl/lib:/workspace/MUSA_Toolkits_5.1.0/musa_toolkits_5.1.0/lib:/workspace/pytorch/torch/lib:/usr/local/musa/lib \
  ldd build/torch_musa29_out/xllm | \
  grep -E 'torch|musa|mccl|mudnn|not found'
```

The output must resolve PyTorch from `/workspace/pytorch`, TorchMUSA from
`/workspace/torch_musa`, and MCCL from `/workspace/MCCL_2.3.0`. Any system
TorchMUSA 2.7 path is a build failure.
