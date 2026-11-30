# MUSA Custom All-Reduce

This directory contains the standalone custom all-reduce runtime used by the
xLLM MUSA tensor/expert-parallel fast path. The default kernel is the
vLLM-style implementation validated by the high-performance xLLM Qwen MUSA
tree. The SGLang MP31 implementation remains available as a build-time
experimental backend. xLLM provides its own Torch dispatcher ABI, IPC
allocation helpers, process-group integration, and MCCL fallback.

The xLLM integration loads the compiled shared library at runtime through:

```bash
export XLLM_USE_CUSTOM_ALLREDUCE=1
export XLLM_CUSTOM_ALLREDUCE_SO=/path/to/libxllm_custom_ar.so
export XLLM_CUSTOM_ALLREDUCE_MAX_BYTES=8388608
export XLLM_CUSTOM_ALLREDUCE_GROUPS=tp
```

If `XLLM_USE_CUSTOM_ALLREDUCE` is not enabled, or if an input tensor is not
supported by the custom path, xLLM falls back to the normal c10d/MCCL all-reduce
backend.

## Build

Build inside the same MUSA + torch_musa environment used to run xLLM:

```bash
bash third_party/custom-all_reduce/build_custom_ar.sh
```

To build the experimental SGLang backend instead:

```bash
CUSTOM_AR_BACKEND=sglang bash third_party/custom-all_reduce/build_custom_ar.sh
```

The output is:

```text
build/libxllm_custom_ar.so
```

The current validated environment is:

```text
torch=2.7.1
torch_musa=2.7.1+0efe36f
```

## Runtime Use

Example:

```bash
export XLLM_USE_CUSTOM_ALLREDUCE=1
export XLLM_CUSTOM_ALLREDUCE_SO="$PWD/third_party/custom-all_reduce/build/libxllm_custom_ar.so"
export XLLM_CUSTOM_ALLREDUCE_MAX_BYTES=8388608
export XLLM_FORCE_SPAWN_LOCAL_WORKERS=1
bash run_xllm_musa.sh --background # plus the normal model/card arguments
```

The xLLM wrapper currently enables this path for TP and DeepSeek `moe_ep`
process groups. Other groups continue to use MCCL.

`XLLM_CUSTOM_ALLREDUCE_GROUPS` accepts exactly one of `tp` or `moe_ep` and
defaults to `tp`. The current service policy intentionally keeps only one
custom communicator active and leaves the other process group on MCCL. The
earlier SGLang single-process prototype deadlocked when both communicators were
active; multi-communicator stream ordering has not been validated yet.

The custom kernel also requires one local worker process per rank. The launcher
automatically enables `XLLM_FORCE_SPAWN_LOCAL_WORKERS=1` when custom allreduce
is requested and rejects an explicit single-process configuration. Four-card
DeepSeek testing showed non-deterministic rank hangs without this setting.

## Standalone Validation

Run the kernel correctness and latency comparison before enabling it in xLLM:

```bash
MUSA_VISIBLE_DEVICES=5,6 \
python3 -m torch.distributed.run --standalone --nproc_per_node=2 \
  third_party/custom-all_reduce/benchmark_custom_ar.py \
  --so third_party/custom-all_reduce/build/libxllm_custom_ar.so \
  --numel 4096 65536 1048576 --warmup 10 --iters 50
```

On 2026-07-23, the two-card BF16 test passed exact-value comparison. The
measured maximum-rank latency was 15.5/18.3/75.7 us for 8 KiB/128 KiB/2 MiB,
versus MCCL 52.0/62.8/165.4 us (2.18x to 3.42x). Four-card and end-to-end
DeepSeek validation are still required before enabling this path by default.

## Scope

Supported by the current xLLM wrapper:

- TP or `moe_ep` world size: 2, 4, 6, or 8
- dtype: float32, float16, or bfloat16
- weak-contiguous tensors
- tensor byte size aligned to 16 bytes
- tensor byte size below `XLLM_CUSTOM_ALLREDUCE_MAX_BYTES`

This is a single-node GPU IPC based implementation. It is not a full replacement
for MCCL/NCCL-style collectives.
