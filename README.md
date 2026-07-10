<!-- Copyright 2022 JD Co.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this project except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. -->

[English](./README.md) | [中文](./docs/project/README_zh.md)

<div align="center">
<img src="docs/assets/logo_with_llm.png" alt="xLLM" style="width:50%; height:auto;">
    
[![Document](https://img.shields.io/badge/Document-black?logo=html5&labelColor=grey&color=red)](https://docs.xllm-ai.com/) [![Docker](https://img.shields.io/badge/Docker-black?logo=docker&labelColor=grey&color=%231E90FF)](https://quay.io/repository/jd_xllm/xllm-ai?tab=tags) [![License](https://img.shields.io/badge/license-Apache%202.0-brightgreen?labelColor=grey)](https://opensource.org/licenses/Apache-2.0) [![report](https://img.shields.io/badge/Technical%20Report-red?logo=arxiv&logoColor=%23B31B1B&labelColor=%23F0EBEB&color=%23D42626)](https://arxiv.org/abs/2510.14686) [![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/jd-opensource/xllm)
    
</div>

---------------------

<p align="center">
| <a href="https://docs.xllm-ai.com/"><b>Documentation</b></a> | <a href="https://arxiv.org/abs/2510.14686"><b>Technical Report</b></a> |
</p>


### 📢 News
- 2026-06-13: 🎉 We day-0 support the [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) model, please refer to the [Deployment Document](https://github.com/jd-opensource/xllm/blob/preview/minimax-m3/testspace/run_minimax_m3.sh) for deployment.
- 2026-04-24: 🎉 We day-0 support the [DeepSeek-V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) model, please refer to the [Deployment Document](https://github.com/jd-opensource/xllm/blob/preview/deepseek-v4-mlu/testspace/run_deepseek_v4.sh) for deployment.
- 2026-02-12: 🎉 We day-0 support high-performance inference for the [GLM-5](https://github.com/zai-org/GLM-5) model, please refer to the [Deployment Document](https://github.com/zai-org/GLM-5/blob/main/example/ascend.md) for deployment.
- 2025-12-21: 🎉 We day-0 support high-performance inference for the [GLM-4.7](https://github.com/zai-org) model.
- 2025-12-08: 🎉 We day-0 support high-performance inference for the [GLM-4.6V](https://github.com/zai-org/GLM-V) model.
- 2025-12-05: 🎉 We now support high-performance inference for the [GLM-4.5/GLM-4.6](https://github.com/zai-org/GLM-4.5/blob/main/README_zh.md) series models.
- 2025-12-05: 🎉 We now support high-performance inference for the [VLM-R1](https://github.com/om-ai-lab/VLM-R1) model.
- 2025-12-05: 🎉 We build hybrid KV cache management based on [Mooncake](https://github.com/kvcache-ai/Mooncake), supporting global KV cache management with intelligent offloading and prefetching.
- 2025-10-16: 🎉 We recently have released our [xLLM Technical Report](https://arxiv.org/abs/2510.14686) on arXiv, providing comprehensive technical blueprints and implementation insights.

## Project Overview

**xLLM** is an **efficient LLM inference framework**, specifically optimized for **Chinese AI accelerators**, enabling enterprise-grade deployment with enhanced efficiency and reduced cost. The framework adopts a **service-engine decoupled** inference architecture, achieving breakthrough efficiency through several  technologies: at the service layer, including elastic scheduling of online/offline requests, dynamic PD disaggregation, a hybrid EPD mechanism for multimodal and high-availability fault tolerance; and at the engine layer, combined with technologies such as multi-stream parallel computing, graph fusion optimization, speculative inference, dynamic load balancing and global KV cache management. The overall architecture is shown below:

<div align="center">
<img src="docs/assets/xllm_arch.png" alt="xllm_arch" style="width:90%; height:auto;">
</div>

**xLLM** already supports efficient deployment of mainstream large models (such as *DeepSeek-V3.1*, *Qwen2/3*, etc.) on Chinese AI accelerators, empowering enterprises to implement high-performance, low-cost AI large model applications. xLLM has been fully deployed in JD.com’s real core retail businesses, covering a variety of scenarios including intelligent customer service, risk control, supply chain optimization, ad recommendation, and more.


## Core Features

**xLLM** delivers robust intelligent computing capabilities. By leveraging hardware system optimization and algorithm-driven decision control, it jointly accelerates the inference process, enabling high-throughput, low-latency distributed inference services.

**Full Graph Pipeline Execution Orchestration**
- Asynchronous decoupled scheduling at the requests scheduling layer, to reduce computational bubbles.
- Asynchronous parallelism of computation and communication at the model graph layer, overlapping computation and communication.
- Pipelining of heterogeneous computing units at the operator kernel layer, overlapping computation and memory access.

**Graph Optimization for Dynamic Shapes**
- Dynamic shape adaptation based on parameterization and multi-graph caching methods to enhance the flexibility of static graph.
- Controlled tensor memory pool to ensure address security and reusability.
- Integration and adaptation of performance-critical custom operators (e.g., *PageAttention*, *AllReduce*).

**Efficient Memory Optimization**
- Mapping management between discrete physical memory and continuous virtual memory.
- On-demand memory allocation to reduce memory fragmentation.
- Intelligent scheduling of memory pages to increase memory reusability.
- Adaptation of corresponding operators for domestic accelerators.

**Global KV Cache Management**
- Intelligent offloading and prefetching of KV in hierarchical caches.
- KV cache-centric distributed storage architecture.
- Intelligent KV routing among computing nodes.

**Algorithm-driven Acceleration**
- Speculative decoding optimization to improve efficiency through multi-core parallelism.
- Dynamic load balancing of MoE experts to achieve efficient adjustment of expert distribution.

---
## Hardware Support

| Hardware | Example | Remark          |
| -------- | ------- | --------------- |
| NPU      | A2, A3  | HDK Driver 25.2.0 + |
| MLU      |         |                 |
| ILU      | BI150   |                 |
| MUSA     | S5000   |                 |
| DCU      | BW1000  |                 |

Besides, please check the supported models on different hardwares at [Supported Models List](docs/en/supported_models.md).

---

## Quick Start

Please refer to [Quick Start](docs/en/getting_started/quick_start.md) for more details.

---

## Build on Moore Threads (MUSA)

This branch targets Moore Threads GPUs via the **CUDA-graph + MUSA** path (`USE_CUDA=1`, `XLLM_TORCH_MUSA=1`) and the Mate FlashInfer kernels.

### Prerequisites

- A MUSA development container with the `mcc` toolchain, `torch_musa`, and the Mate FlashInfer cached ops (`FLASHINFER_OPS_PATH`).
- Pre-built model weights for the target model (e.g. `Qwen3.5-27B`).

### Clone and build

```bash
git clone https://sh-code.mthreads.com/his-devtech/xllm-musa.git
cd xllm-musa

# 1. Fetch all submodules.
git submodule update --init --recursive

# 2. Apply MUSA-specific submodule build patches.
#    Idempotent: safe to re-run, and required after every fresh
#    `git submodule update`. See scripts/patches/ for what it does:
#      - etcd_cpp_apiv3: bump cmake_minimum_required to 3.5
#      - smhasher: bump cmake_minimum_required to 3.5 and add
#        `-Wno-register` for the MCC compiler
bash scripts/apply_musa_patches.sh

# 3. Build (CUDA-graph + MUSA, Ninja-based).
bash _build_cuda_graph_musa.sh
```

The resulting binary is at `build/lib.linux-x86_64-cpython-310/xllm/xllm`.

### Smoke test

After the build completes, validate end-to-end inference with the included probe (auto-starts the server, makes a chat-completions request, prints PASS/FAIL):

```bash
START_SERVER=1 STOP_SERVER=1 bash correctness_check.sh
```

### DeepSeek-V4-Flash on MUSA

This branch contains a functional MUSA fallback path for `DeepSeek-V4-Flash`.
The implementation focuses on model bring-up and correctness on Moore Threads
S5000. It is not yet a production fused-kernel implementation.

Main changes:

- Registers `deepseek_v4` for the MUSA build path.
- Adds MUSA DeepSeek-V4 attention, gate, and MoE layers:
  - `xllm/core/layers/musa/deepseek_v4_attention.*`
  - `xllm/core/layers/musa/deepseek_v4_gate.*`
  - `xllm/core/layers/musa/deepseek_v4_moe.*`
- Adds DeepSeek-V4 DSA/KV-cache metadata handling for the MUSA fallback path.
- Supports `DeepSeek-V4-Flash` packed FP4 experts:
  - FP4 expert weights stay packed as `int8`.
  - `F8_E8M0/ue8m0` scale tensors are converted to `float32` at load time.
  - Selected experts are unpacked and dequantized during MoE execution.
  - FP4 unpack/dequant now uses a fused MUSA/CUDA-compatible kernel by default.
- Adds SGLang-aligned MUSA MoE fast-path pieces:
  - fused sigmoid router top-k for DeepSeek-V4 gate;
  - fused route index generation (`moe_compute_index`);
  - fused top-k weighted combine (`moe_combine_result`);
  - fused clamped SwiGLU activation through `act_and_mul`;
  - fused FP4 weight unpack/dequant for selected experts.
- Adds MUSA FP8 fallback handling for normal linear weights.
- Extends `run_xllm_musa.sh` with multi-card launch options, model-type
  detection, and DeepSeek-V4 runtime defaults.

Current implementation notes:

- DeepSeek-V4 attention uses a torch fallback path with dense attention,
  compressed-KV fallback, SWA cache writes, and DSA metadata. It does not use a
  fused MUSA DSA/attention kernel yet.
- DeepSeek-V4 MoE now avoids CPU-side expert bucketing by default and uses
  fused MUSA/CUDA-compatible routing and combine kernels. For 64 or more input
  tokens, expert compute converts packed FP4/E8M0 weights and activations to
  blockwise FP8 and calls Mate MP31 `ragged_moe_gemm_8bit`; small-token decode
  keeps the internal FP4 grouped kernel to avoid conversion and padding cost.
- Debug rollback switches:
  - `XLLM_DSV4_MUSA_FUSED_TOPK=0` disables fused gate top-k.
  - `XLLM_DSV4_MUSA_FUSED_ROUTE=0` disables fused route/combine and returns to
    the older CPU bucketing fallback.
  - `XLLM_DSV4_MUSA_FUSED_FP4_UNPACK=0` disables fused FP4 unpack/dequant and
    returns to the older torch unpack fallback.
- Schedule overlap is disabled by default for DeepSeek-V4 because the current
  compressed-attention fallback keeps per-layer compressor history.

Example 4-card launch:

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

env XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1 \
  PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True \
  XLLM_BIN=/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa/build/lib.linux-x86_64-cpython-310/xllm/xllm \
  MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
  MODEL_NAME=DeepSeek-V4-Flash \
  FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
  MUSA_VISIBLE_DEVICES=2,5,6,7 \
  MAX_MEMORY_UTILIZATION=0.70 \
  MAX_SEQS_PER_BATCH=1 \
  MAX_CONCURRENT_REQUESTS=1 \
  bash run_xllm_musa.sh \
    --dp-size 1 \
    --ep-size 4 \
    --cp-size 1 \
    --port 8030 \
    --master-node-addr 127.0.0.1:9795
```

Use `--background` to keep the service running in the background:

```bash
env XLLM_DSV4_MUSA_COMPRESS_FALLBACK=1 \
  PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True \
  XLLM_BIN=/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa/build/lib.linux-x86_64-cpython-310/xllm/xllm \
  MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
  MODEL_NAME=DeepSeek-V4-Flash \
  FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
  MUSA_VISIBLE_DEVICES=2,5,6,7 \
  MAX_MEMORY_UTILIZATION=0.70 \
  bash run_xllm_musa.sh --background \
    --dp-size 1 \
    --ep-size 4 \
    --cp-size 1 \
    --port 8030 \
    --master-node-addr 127.0.0.1:9795
```

Validation request:

```bash
curl http://127.0.0.1:8030/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "DeepSeek-V4-Flash",
    "messages": [
      {"role": "user", "content": "北京是中国的什么城市？请用一句话回答。"}
    ],
    "max_tokens": 32,
    "temperature": 0
  }'
```

Fixed accuracy smoke for operator changes:

```bash
cd /data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa

env XLLM_BIN=/data/nfs_shared/jiaming.wang/test/fhxllm/xllm-musa/build/lib.linux-x86_64-cpython-310/xllm/xllm \
  MODEL_PATH=/data/nfs_shared/jiaming.wang/donwload/DeepSeek-V4-Flash \
  MODEL_NAME=DeepSeek-V4-Flash \
  FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
  MUSA_VISIBLE_DEVICES=2,5,6,7 \
  bash deepseek_v4_flash_accuracy_smoke.sh
```

By default the smoke script restarts xLLM for each fixed case
(`ISOLATE_CASES=1`). Set `ISOLATE_CASES=0` to reuse one service for the
selected cases; the default DeepSeek-V4 MUSA fences below are validated for
the fixed same-service smoke suite.

For DeepSeek-V4, `run_xllm_musa.sh` currently defaults
`XLLM_DSV4_MUSA_SYNC_LAYER_STAGES=0`,
`XLLM_DSV4_MUSA_SYNC_ATTENTION_STAGES=0`,
`XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC=0`,
`XLLM_DSV4_MUSA_OUTPUT_PROJ_CHUNK_TOKENS=128`,
`XLLM_DSV4_MUSA_FUSED_CACHE_GATHER=1`,
`XLLM_DSV4_MUSA_PAGED_DENSE_DECODE=1`,
`XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN=4096`,
`XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED=1`,
`XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED_MAX_TOTAL_LEN=512`, and
`XLLM_DSV4_MUSA_ATTENTION_SYNC_DELAY_US=2000`. These settings avoid serializing
every decoder stage and MoE collective, avoid attention-wide sync fences that
can rank-skew long prefill, and use the paged decode kernel to avoid
materializing gathered KV rows for decode when the effective attention length
is within the validated cap. Set `XLLM_DSV4_MUSA_SYNC_LAYER_STAGES=all` or
`XLLM_DSV4_MUSA_MOE_ALLREDUCE_SYNC=1` only while localizing asynchronous
failures. Set `XLLM_DSV4_MUSA_PAGED_DENSE_DECODE=0`
or `XLLM_DSV4_MUSA_FUSED_CACHE_GATHER=0` to return to the older gather/dense
attention path. `XLLM_DSV4_MUSA_FUSED_CACHE_SCATTER=1` enables the experimental
vectorized cache scatter kernel; leave it unset or set it to `0` to keep cache
writes on the generic scatter-by-slot kernel.

`XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT=1` prepares the DeepSeek-V4 paged KV
cache for Mate MP31 FlashMLA. It stores each 512-element model row as
`[V512, Kpe64]` in a 576-element cache row, where `Kpe` duplicates the RoPE
tail. The dedicated MUSA scatter kernel performs this packing while writing
new slots, and cache-capacity estimation accounts for the wider rows. Generic
gather fallback strips the extra 64 elements before dense attention.

Build and deploy Mate MP31 FlashMLA into the xLLM FFI op directory with:

```bash
MATE_ROOT=/workspace/mate \
FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
bash tools/mate_flashmla_ops/build_mate_flashmla_ops.sh
```

Enable the decode path with both layout and launch switches:

```bash
XLLM_DSV4_MUSA_FLASHMLA_CACHE_LAYOUT=1 \
XLLM_DSV4_MUSA_MATE_FLASHMLA=1 \
FLASHINFER_OPS_PATH=/workspace/mate_cached_ops \
bash run_xllm_musa.sh --model-path "$MODEL_PATH" --model-name DeepSeek-V4-Flash
```

xLLM keeps the model-required `block_size=128`. The bridge views each xLLM
page as two Mate 64-token pages. It
pads the model's 448-element NoPE query to Mate's 512-element latent query and
passes the final 64 query elements as RoPE. A 256-token full-prefix case is
covered by the kernel test, but the service fast path is limited to one
64-token Mate page by default. Mate's current non-ASM kernel derives its page
count from the cache extent, while xLLM uses a globally over-provisioned cache,
so the bridge first
compacts the active prefix pages with `index_select`. It clears rows after
`kv_len` in the final compact page because xLLM leaves unwritten cache rows
uninitialized and Mate can load masked value rows; without this step, inactive
NaNs contaminate the MLA value accumulator. Replace this temporary compact and
clear transfer with a fused MUSA cache-transfer kernel before treating the path
as fully performance optimized. Sliding-window decode, including a 256-token
sequence attending only to its final 128 tokens, remains on the existing paged
MUSA fallback. Supporting that case requires a fused cache-transfer kernel;
page-table remapping alone was not reliable with Mate's non-ASM path.

Mate launch remains opt-in. Decode segments containing compressed KV, and
sliding windows whose start is not 64-token aligned, continue through the
existing paged MUSA fallback. Set
`XLLM_DSV4_MUSA_MATE_FLASHMLA_STRICT=1` while validating module loading and FFI
launch failures. The module is expected at
`$FLASHINFER_OPS_PATH/mla_ops/mla_ops.so`. The 576-wide cache consumes more
memory; four-card validation used `MAX_MEMORY_UTILIZATION=0.8`.

`XLLM_DSV4_MUSA_MATE_FLASHMLA_MAX_KV_LEN` defaults to `64`. Larger values are
experimental: isolated 256-token decode can pass, but a service request whose
first decode starts in the second Mate page has reproduced a kernel hang. The
default therefore falls back to the paged MUSA kernel for `kv_len > 64`.

The direct Mate `mla` export is used by default. Set
`XLLM_DSV4_MUSA_MATE_FLASHMLA_DIRECT=0` only to diagnose Mate's
scheduler/combine interface; that interface can hang during repeated decode on
the current MP31 package. `XLLM_DSV4_MUSA_MATE_FLASHMLA_VERIFY=1` runs both
Mate and the existing paged kernel, logs per-call error statistics, and returns
the paged reference output. `XLLM_DSV4_MUSA_MATE_FLASHMLA_SYNC=1` synchronizes
the FFI stream for launch diagnosis. Neither diagnostic switch is a performance
configuration.

Paged decode also reads compressed KV pages directly instead of gathering the
full compressed history into a temporary dense tensor. Newly generated
compressed rows that have not been scattered yet are appended as a small dense
tail in the same attention launch. Set
`XLLM_DSV4_MUSA_PAGED_COMPRESSED_DECODE=0` to restore the gather+dense
compressed-KV path for A/B validation.

Default `smoke` cases:

- short Chinese QA: expects `首都`
- simple math extraction: expects `17`

The opt-in `long_decode` suite requests `max_tokens=256` and verifies that the
model returns the complete ordered sequence `1..128`. Run it with
`ACCURACY_SUITE=long_decode` or select
`ACCURACY_CASES=long_decode_count_1_to_128`.

The fused baseline uses:

- `fused`: `XLLM_DSV4_MUSA_FUSED_TOPK=1`,
  `XLLM_DSV4_MUSA_FUSED_ROUTE=1`,
  `XLLM_DSV4_MUSA_FUSED_FP4_UNPACK=1`; when
  `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=1`, this uses the tiled grouped FP4 kernel.

Use `--with-fallback` when you also want a second service for comparison.
Fallback mode enables grouped FP4 GEMM and
`XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_SERIAL=1` by default, so it compares the
tiled grouped kernel against the serial grouped reference kernels.

The grouped FP4 MoE path uses the Mate FP8 grouped GEMM bridge by default on
MUSA MP31:

```bash
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=1 \
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND=mate \
XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_MAX_TOKENS=0 \
XLLM_FP4_MOE_OPS_MATE_8BIT=1 \
XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS=64 \
XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS=0 \
XLLM_FP4_MOE_OPS_MATE_8BIT_VECTORIZED_WEIGHT_QUANT=1 \
bash deepseek_v4_flash_accuracy_smoke.sh
```

The Mate FP8 bridge is now the default grouped backend. Setting
`XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_BACKEND=internal` restores the xLLM kernel,
and `XLLM_FP4_MOE_OPS_MATE_8BIT=0` disables only the FP8 tensor-core stage.
The checkpoint remains in xLLM's packed FP4/E8M0 layout; the bridge gathers
active expert rows, converts FP4 weights to FP8 blockwise tensors, quantizes
activations to FP8, and calls Mate's `ragged_moe_gemm_8bit`. The service path
keeps a per-device FP8 weight workspace cache so large-token prefill does not
repeatedly allocate the W13/W2 FP8 conversion buffers.

The FP4-to-FP8 weight conversion is vectorized by native 32-element FP4 scale
groups. It loads each E8M0 scale once per group, decodes both nibbles of each
packed byte together, and preserves the original 128x128 blockwise FP8 scale.
Set `XLLM_FP4_MOE_OPS_MATE_8BIT_VECTORIZED_WEIGHT_QUANT=0` to restore the
scalar conversion kernel for A/B checks.

S5000 is an MP31 target. The installed MUSA toolchain exposes FP4 SQMMA
descriptor/load support only for MP32, and its FP4 SQMMA form is E2M1 x E2M1
rather than FP8 x E2M1. A true native packed-FP4 W4A8 Mutlass GEMM therefore
cannot be instantiated on this target. The current MP31 optimization keeps the
checkpoint packed in memory, vectorizes the required FP4-to-FP8 conversion,
then uses Mate's FP8 tensor-core grouped GEMM. Removing the global FP8
workspace would require a custom MP31 mainloop that decodes FP4 into FP8 in
register/shared memory before SQMMA.

The xLLM bridge checks the Mate8 token range before entering the external op.
Inputs below `XLLM_FP4_MOE_OPS_MATE_8BIT_MIN_TOKENS` or above a positive
`XLLM_FP4_MOE_OPS_MATE_8BIT_MAX_TOKENS` use the xLLM internal grouped kernel
instead of the external op's reference fallback. On Torch-MUSA, the internal
metadata and FP4 compute kernels run on the current MUSA stream so tensor
initialization, grouped MoE, and the following MCCL all-reduce are ordered
without device-wide fences. Mate8 W2 also uses a separate `[rows, hidden]`
output buffer when `hidden != 2 * intermediate`; buffer reuse is limited to
shape-compatible models.

This path keeps DeepSeek-V4-Flash expert weights in xLLM's packed FP4 layout
and computes grouped MoE directly from local expert ids and top-k weights. It
still has an internal grouped FP4 fallback for decode and other small-token
cases. The fallback uses tiled MUSA kernels with one block per
assignment/intermediate element for `w13` and one block per token/hidden
element for `w2`, with 256-thread reductions over the GEMM K dimension. This is
still not a full Mutlass tensor-core FP4 grouped GEMM because the current Mate
MP31 MoE GEMM registry exposes fp16/bf16/fp8 source types, not xLLM's FP4/E8M0
weight ABI. The serial grouped implementation is still available through
`XLLM_DSV4_MUSA_GROUPED_FP4_GEMM_SERIAL=1`. The older non-grouped fallback
repeatedly dequantizes selected experts and is too slow for the default smoke,
so it is opt-in.

Use the single-op benchmark to check the crossover after changing kernels:

```bash
MUSA_VISIBLE_DEVICES=5 \
LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/tvm_ffi/lib:/usr/local/lib/python3.10/dist-packages/torch_musa/lib:/usr/local/lib/python3.10/dist-packages/torch/lib:/usr/local/musa/lib:/usr/local/mudnn/lib:/workspace/MCCL_2.3.0/mccl/lib:/usr/local/openmpi/lib:${LD_LIBRARY_PATH:-} \
LD_PRELOAD=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/workspace/libmusa_backend_init.so \
python3 tools/fp4_moe_ops/bench_fp4_moe_paths.py \
  --case deepseek_like --case 64,7168,2048,8,4 --case 128,7168,2048,8,4 \
  --paths mate8-scalar mate8 --iters 2 --atol 1.0 --rtol 0.1
```

Observed on worker34028 GPU5 with the standalone op benchmark:

- Vectorized packed-FP4 conversion, `T=64, H=7168, I=2048`: `31.97 ms`
  scalar versus `12.67 ms` vectorized (`2.52x`), with identical fallback
  error statistics.
- Vectorized packed-FP4 conversion, `T=1024, H=7168, I=2048`: `45.48 ms`
  scalar versus `25.98 ms` vectorized (`1.75x`); scalar and vectorized
  outputs were bitwise equal.
- `T=1`: FP8 allclose passed with `max_rel=0.0568`, but was slower
  (`0.093x` vs fallback).
- `T=64`: FP8 allclose passed with `max_rel=0.0617` and was faster
  (`2.22x` vs fallback).
- `T=128`: FP8 allclose passed with `max_rel=0.0599` and was faster
  (`4.44x` vs fallback).

Service-level validation:

- The vectorized conversion path passed a 4-card fixed suite covering short
  QA, arithmetic, the `pt=3815` retrieval answer `7429`, and the 256-token
  ordered `1..128` decode.
- Short decode smoke passed with the Mate8 workspace cache enabled.
- Long-context retrieval with unbounded FP8 prefill passed:
  `pt=3815`, answer `7429`, latency `48.7s`.
- `ACCURACY_SUITE=all --with-fallback` passed for six fixed cases, and fused
  vs fallback canonical comparison passed for all cases.
- After the current-stream, token-range, and W2 output-shape fixes, the 4-card
  Mate8 service path passed all six fixed cases with MoE all-reduce fences
  disabled. The 3815-token retrieval case returned `7429` in 39.7 seconds.
- DeepSeek-V4 paged decode kernel test passed all four block-table/window/
  compressed-KV/sink cases on MUSA.
- DeepSeek-V4 cache ops test passed the vectorized scatter-cache path against
  the existing gather-cache readback path on MUSA.
- The opt-in FlashMLA cache-layout tests passed direct 512-to-576 packing and
  a Mate-vs-dense comparison at `head_dim=512`, `seqlen=256`, for a full
  prefix backed by an over-provisioned cache. A 4-card service run with
  Mate launch enabled passed short QA (`首都`), arithmetic (`17`), and the
  3815-token retrieval case (`7429`). Trace logging recorded actual Mate
  FlashMLA launches on eligible decode segments; compressed and unaligned
  segments used the paged fallback. After clearing inactive compact-page rows,
  the repeated `max_tokens=256` acceptance case also returned the complete
  ordered `1..128` sequence. The dedicated FlashMLA test covers model-scale
  inputs, repeated growing decode, 8/16 local heads, and NaN-filled inactive
  cache rows.
- Service all-suite also passed with paged decode enabled:
  `XLLM_DSV4_MUSA_PAGED_DENSE_DECODE=1`,
  `XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_MAX_TOTAL_LEN=4096`,
  `XLLM_DSV4_MUSA_PAGED_DENSE_DECODE_WARP_FUSED=1`.

The kernel API also exposes a Mate-style FP8 blockwise grouped GEMM wrapper:

- `kernel::MoeFp8BlockwiseGroupedGemmParams`
- `kernel::moe_fp8_blockwise_grouped_gemm`
- `cuda::moe_fp8_blockwise_grouped_gemm`

This wrapper calls Mate's `ragged_moe_gemm_8bit` through TVM FFI and expects
FP8 activations/weights plus fp32 block scales with granularity `(1,128,128)`.
The current DeepSeek-V4-Flash checkpoint is FP4-packed for routed experts, so
the FP8 wrapper is an operator path for future FP8 checkpoints or a separate
activation/weight quantization path; it is not automatically used by the FP4
model path.

By default it runs the `smoke` suite: short Chinese QA and simple math.
Reports are written under
`log/accuracy_smoke_<timestamp>/` as `fused.json`; `fallback.json` is written
when `--with-fallback` or `--fallback-only` is used.

The longer decode/context checks are still fixed, but are opt-in because the
current tiled grouped FP4 path can exceed the request timeout on those cases:

```bash
ACCURACY_SUITE=extended bash deepseek_v4_flash_accuracy_smoke.sh
```

`extended` includes short/structured multi-fact retrieval, a formatted
multi-fact answer, and a roughly 3.7k-token long-context retrieval for marker
`7429`; `ACCURACY_SUITE=all` runs both suites.

To compare against the older full fallback routing path as well:

```bash
FALLBACK_GROUPED_FP4_GEMM=0 \
FALLBACK_DISABLE_ALL_FUSED=1 \
bash deepseek_v4_flash_accuracy_smoke.sh --fallback-only
```

`FALLBACK_DISABLE_ALL_FUSED=1` also disables grouped FP4 and fused FP4 unpack,
and can be slow enough to exceed the default request timeout on
DeepSeek-V4-Flash.

Validation status on this branch:

- 4-card `ep_size=4`, fused baseline, same-service full accuracy suite passed
  on July 6, 2026 with `MUSA_VISIBLE_DEVICES=4,5,6,7` and
  `XLLM_DSV4_MUSA_GROUPED_FP4_GEMM=0`:
  `log/accuracy_defaults_all_4567_20260706_131501/fused.json`.
  The suite covered short QA (`首都`), simple math (`17`), one-token math,
  short multi-fact retrieval (`3142`), formatted multi-fact retrieval
  (`海松|Kim|3142`), and a 3815-token long-context retrieval that returned
  `7429`.
- 8-card `ep_size=8`: default baseline smoke passed on July 2, 2026:
  `short_qa_beijing` returned `首都`, and `simple_math_result_extract`
  returned `17`.
- Extended checks include the validated ~3.8k-token retrieval scale. An earlier
  7.6k-token variant also passed once but later hit request timeout, so it is
  not used as the default smoke case.
- Grouped FP4 is enabled by default. The Mate FP8 tensor-core backend handles
  prefill and larger batches, while the internal grouped FP4 kernel handles
  small-token decode and remains the rollback path.
- These checks validate the current fallback path for basic and several
  long-context cases; they are not a full performance or exhaustive accuracy
  certification.

### Known caveats on MUSA

- **Decode kernel routing**: the Tensor-Core decode path (`use_tensor_core=true`) is force-disabled on MUSA in `xllm/core/layers/cuda/base_attention_impl.cpp` (gated by `XLLM_TORCH_MUSA`). Mate's `paged_run` on the prefill URI throws `tvm::ffi::Error: Back optional access` for single-token decode shapes, so decode is routed through `run` on the dedicated `batch_decode_with_kv_cache_*` URI, matching the working 0526 reference path. Once Mate's paged-decode kernel handles `state.cu_seqlens_k == std::nullopt`, this gate can be removed to regain the Tensor-Core decode speedup.
- **DeepSeek-V4-Flash performance**: the MUSA path is currently a correctness
  fallback with partial operator fusion. FP4 expert compute now uses the Mate
  FP8 grouped tensor-core bridge for prefill, but direct FP4 Mutlass GEMM,
  attention/DSA, remaining KV-cache transfer, and Hyper-Connection still need
  further fused MUSA work for production performance.
- **`third_party/hccl_transfer`** ships an embedded `.git` but has no `.gitmodules` entry (carried over from upstream `xllm-git-master`). `git submodule update --init` will not fetch it; not required for the MUSA build.

---

## Contributing
Please refer to [CONTRIBUTING.md](.github/CONTRIBUTING.md) for contribution guidelines.

---

## Community & Support
If you encounter any issues along the way, you are welcomed to submit reproducible steps and log snippets in the project's Issues area, or contact the xLLM Core team directly via your internal Slack. In addition, we have established official WeChat groups. You can access the following QR code to join. Welcome to contact us!

<div align="center">
  <img src="docs/assets/wechat_qrcode.png" alt="qrcode3" width="50%" />
</div>

## Acknowledgment

This project was made possible thanks to the following open-source projects:  
- [ScaleLLM](https://github.com/vectorch-ai/ScaleLLM) - xLLM draws inspiration from ScaleLLM's graph construction method and references its runtime execution. 
- [Mooncake](https://github.com/kvcache-ai/Mooncake) - Build xLLM hybrid KV cache management based on Mooncake.
- [brpc](https://github.com/apache/brpc) - Build high-performance http service based on brpc.
- [tokenizers-cpp](https://github.com/mlc-ai/tokenizers-cpp) - Build C++ tokenizer based on tokenizers-cpp.
- [safetensors](https://github.com/huggingface/safetensors) - xLLM relies on the C binding safetensors capability.
- [Partial JSON Parser](https://github.com/promplate/partial-json-parser) - Implement xLLM's C++ JSON parser with insights from Python and Go implementations.
- [concurrentqueue](https://github.com/cameron314/concurrentqueue) - A fast multi-producer, multi-consumer lock-free concurrent queue for C++11.


Thanks to the following collaborating university laboratories:

- [THU-MIG](https://ise.thss.tsinghua.edu.cn/mig/projects.html) (School of Software, BNRist, Tsinghua University)
- USTC-Cloudlab (Cloud Computing Lab, University of Science and Technology of China)
- [Beihang-HiPO](https://github.com/buaa-hipo) (Beihang HiPO research group)
- PKU-DS-LAB (Data Structure Laboratory, Peking University)
- PKU-NetSys-LAB (NetSys Lab, Peking University)
- [TJU-TANKLab](https://flashserve.org/) (TANK Lab, Tianjin University)

Thanks to all the following [developers](https://github.com/jd-opensource/xllm/graphs/contributors) who have contributed to xLLM.

<a href="https://github.com/jd-opensource/xllm/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=jd-opensource/xllm" />
</a>

---

## License
[Apache License](LICENSE)

#### xLLM is provided by JD.com 
#### Thanks for your Contributions!

## Citation

If you think this repository is helpful to you, welcome to cite us:
```
@article{liu2025xllm,
  title={xLLM Technical Report},
  author={Liu, Tongxuan and Peng, Tao and Yang, Peijun and Zhao, Xiaoyang and Lu, Xiusheng and Huang, Weizhe and Liu, Zirui and Chen, Xiaoyu and Liang, Zhiwei and Xiong, Jun and others},
  journal={arXiv preprint arXiv:2510.14686},
  year={2025}
}
```
