#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build MATE FP8 MQA logits prefill indexer .so with caller-owned output buffer.

Compiles `mate_fp8_mqa_logits_h32_d128_q4_kv128_full_out.so` on CPU directly
from installed MATE headers (`mate/gemm/deep_gemm/mp31_fp8_mqa_logits.hpp` and
`mpxx_clean_logits.hpp`), exporting the exact TVM-FFI typed symbol expected by
`xllm/core/kernels/musa/deepseek_v41/deepseek_v41_indexer_score.cpp`:
  void fp8_mqa_logits_out(
      ffi::TensorView q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
      kv_scale, out, bool clean_logits)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("build_indexer_mate_out")

MQA_LOGITS_OUT_SOURCE = r"""
#include <musa_runtime.h>

#include <cstdint>

#include "mate/gemm/deep_gemm/mp31_fp8_mqa_logits.hpp"
#include "mate/gemm/deep_gemm/mpxx_clean_logits.hpp"
#include "mutlass/device_kernel.h"
#include "op_utils.hpp"

using namespace mute;

namespace {

void clean_mqa_logits(
  ffi::TensorView logits,
  ffi::TensorView cu_seq_len_k_start,
  ffi::TensorView cu_seq_len_k_end,
  int64_t         seq_len,
  int64_t         seq_len_kv,
  uint64_t        stride_kv
) {
  constexpr int kNextN    = 1;
  constexpr int kBlockKV  = 8192;
  constexpr int kNumWarps = 8;
  constexpr int kSmemSize = kBlockKV * sizeof(float);

  CHECK_MUSA(logits);
  CHECK_INPUT_TYPE(logits, dl_float32);
  CHECK_INPUT(cu_seq_len_k_start);
  CHECK_INPUT(cu_seq_len_k_end);
  CHECK_INPUT_TYPE(cu_seq_len_k_start, dl_int32);
  CHECK_INPUT_TYPE(cu_seq_len_k_end, dl_int32);
  CHECK_DEVICE(cu_seq_len_k_start, logits);
  CHECK_DEVICE(cu_seq_len_k_end, logits);

  musaDeviceProp dprops{};
  MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&dprops, logits.device().device_id));
  const int num_mps = dprops.multiProcessorCount;
  TVM_FFI_ICHECK(num_mps > 0) << "No available MUSA MPs";

  musaStream_t stream = get_stream(logits.device());
  mate::deep_gemm::mpxx_clean_logits<kNextN, kBlockKV, kNumWarps, float>
      <<<num_mps, kNumWarps * 32, kSmemSize, stream>>>(
          static_cast<uint32_t>(seq_len),
          static_cast<uint32_t>(seq_len_kv),
          stride_kv,
          static_cast<uint32_t const*>(cu_seq_len_k_start.data_ptr()),
          static_cast<uint32_t*>(cu_seq_len_k_end.data_ptr()),
          static_cast<float*>(logits.data_ptr()));
  MATE_MUSA_RUNTIME_CHECK(musaGetLastError());
}

}  // namespace

void fp8_mqa_logits_out(
  ffi::TensorView q,
  ffi::TensorView kv,
  ffi::TensorView weights,
  ffi::TensorView cu_seq_len_k_start,
  ffi::TensorView cu_seq_len_k_end,
  ffi::TensorView kv_scale,
  ffi::TensorView out,
  bool            clean_logits
) {
  CHECK_MUSA(q);
  CHECK_MUSA(kv);
  CHECK_INPUT(weights);
  CHECK_INPUT(cu_seq_len_k_start);
  CHECK_INPUT(cu_seq_len_k_end);
  CHECK_MUSA(kv_scale);
  CHECK_MUSA(out);
  CHECK_DIM(3, q);
  CHECK_DIM(2, kv);
  CHECK_DIM(2, weights);
  CHECK_DIM(1, cu_seq_len_k_start);
  CHECK_DIM(1, cu_seq_len_k_end);
  CHECK_DIM(1, kv_scale);
  CHECK_DIM(2, out);
  CHECK_INPUT_TYPE(q, dl_float8_e4m3fn);
  CHECK_INPUT_TYPE(kv, dl_float8_e4m3fn);
  CHECK_INPUT_TYPE(weights, dl_float32);
  CHECK_INPUT_TYPE(cu_seq_len_k_start, dl_int32);
  CHECK_INPUT_TYPE(cu_seq_len_k_end, dl_int32);
  CHECK_INPUT_TYPE(kv_scale, dl_float32);
  CHECK_INPUT_TYPE(out, dl_float32);
  CHECK_DEVICE(kv, q);
  CHECK_DEVICE(weights, q);
  CHECK_DEVICE(cu_seq_len_k_start, q);
  CHECK_DEVICE(cu_seq_len_k_end, q);
  CHECK_DEVICE(kv_scale, q);
  CHECK_DEVICE(out, q);

  ffi::MUSADeviceGuard device_guard(q.device().device_id);

  musaDeviceProp device_prop{};
  MATE_MUSA_RUNTIME_CHECK(musaGetDeviceProperties(&device_prop, q.device().device_id));

  musaStream_t stream = get_stream(q.device());

  const int64_t seq_len    = q.size(0);
  const int64_t num_heads  = q.size(1);
  const int64_t head_dim   = q.size(2);
  const int64_t seq_len_kv = kv.size(0);

  constexpr bool kIsCompressedLogits = false;
  constexpr int  kBlockKV            = 128;
  constexpr int  kBlockQ             = 4;
  constexpr int  kNumHeads           = 32;
  constexpr int  kHeadDim            = 128;

  TVM_FFI_ICHECK(num_heads == kNumHeads) << "Unexpected num_heads for this kernel";
  TVM_FFI_ICHECK(head_dim == kHeadDim) << "Unexpected head_dim for this kernel";
  TVM_FFI_ICHECK(kv.size(1) == head_dim) << "kv.shape[1] must match q.shape[2]";
  TVM_FFI_ICHECK(weights.size(0) == seq_len && weights.size(1) == num_heads)
      << "weights shape must be [seq_len, num_heads]";
  TVM_FFI_ICHECK(q.stride(-1) == 1) << "q must be contiguous at the last dimension";
  TVM_FFI_ICHECK(q.stride(1) == head_dim && q.stride(0) == num_heads * head_dim)
      << "q must be laid out as contiguous [seq_len, num_heads, head_dim]";
  TVM_FFI_ICHECK(weights.stride(1) == 1 && weights.stride(0) == num_heads)
      << "weights must be laid out as contiguous [seq_len, num_heads]";
  TVM_FFI_ICHECK(kv.stride(-1) == 1) << "kv must be contiguous at the last dimension";
  TVM_FFI_ICHECK(kv_scale.numel() == seq_len_kv) << "kv_scale.numel() must match kv.shape[0]";
  TVM_FFI_ICHECK(out.stride(1) == 1) << "out must be contiguous on the last dimension";

  auto ceil_div = [](int64_t a, int64_t b) -> int64_t { return (a + b - 1) / b; };
  auto align_to = [&](int64_t a, int64_t b) -> int64_t { return ceil_div(a, b) * b; };
  const int64_t aligned_seq_len = align_to(seq_len, int64_t(kBlockQ));
  const int64_t min_stride      = align_to(seq_len_kv + int64_t(kBlockKV), int64_t(8));
  TVM_FFI_ICHECK(out.size(0) >= aligned_seq_len) << "out.size(0) too small";
  TVM_FFI_ICHECK(out.stride(0) >= min_stride) << "out.stride(0) too small";

  const int32_t max_seq_kv_param = static_cast<int32_t>(seq_len_kv);

  auto stride_q      = make_stride(q.stride(1), _1{});
  auto stride_k      = make_stride(kv.stride(0), _1{});
  auto stride_sfk    = make_stride(kv_scale.stride(0), _0{});
  auto stride_w      = make_stride(_1{}, int64_t(seq_len) * num_heads);
  auto stride_logits = make_stride(out.stride(0), _1{});

  using Element      = mutlass::float_e4m3_t;
  using StrideQ      = decltype(stride_q);
  using StrideK      = decltype(stride_k);
  using StrideSFK    = decltype(stride_sfk);
  using StrideW      = decltype(stride_w);
  using StrideLogits = decltype(stride_logits);
  using Kernel       = mate::deep_gemm::Mp31Fp8NonPagedMqaLogits<kIsCompressedLogits,
                                                                 kBlockQ,
                                                                 kNumHeads,
                                                                 kHeadDim,
                                                                 kBlockKV,
                                                                 StrideQ,
                                                                 StrideK,
                                                                 StrideSFK,
                                                                 StrideW,
                                                                 StrideLogits,
                                                                 float>;

  const int64_t q_groups = ceil_div(seq_len, int64_t(kBlockQ));
  const int     num_mps  = device_prop.multiProcessorCount;
  TVM_FFI_ICHECK(num_mps > 0) << "No available MUSA MPs";

  typename Kernel::Arguments arguments{
      .q_group        = static_cast<int32_t>(q_groups),
      .seq_kv         = static_cast<int32_t>(seq_len_kv),
      .num_heads      = static_cast<int32_t>(num_heads),
      .head_dim       = static_cast<int32_t>(head_dim),
      .total_seq_q    = static_cast<int32_t>(seq_len),
      .ptr_q          = static_cast<Element const*>(q.data_ptr()),
      .stride_q       = stride_q,
      .ptr_k          = static_cast<Element const*>(kv.data_ptr()),
      .stride_k       = stride_k,
      .ptr_sfk        = static_cast<float*>(kv_scale.data_ptr()),
      .stride_sfk     = stride_sfk,
      .ptr_weights    = static_cast<float*>(weights.data_ptr()),
      .stride_weights = stride_w,
      .ptr_ks         = static_cast<int32_t*>(cu_seq_len_k_start.data_ptr()),
      .ptr_ke         = static_cast<int32_t*>(cu_seq_len_k_end.data_ptr()),
      .ptr_logits     = static_cast<float*>(out.data_ptr()),
      .stride_logits  = stride_logits,
      .max_seq_kv     = max_seq_kv_param,
  };

  auto params = Kernel::to_underlying_arguments(arguments);
  mutlass::device_kernel<Kernel>
      <<<static_cast<uint32_t>(num_mps), Kernel::MaxThreadsPerBlock,
         Kernel::SharedStorageSize, stream>>>(params);
  MATE_MUSA_RUNTIME_CHECK(musaGetLastError());

  if (clean_logits) {
    clean_mqa_logits(out,
                     cu_seq_len_k_start,
                     cu_seq_len_k_end,
                     seq_len,
                     seq_len_kv,
                     static_cast<uint64_t>(out.stride(0)));
  }
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp8_mqa_logits_out, fp8_mqa_logits_out);
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output directory (e.g. .../indexer_mate)")
    parser.add_argument(
        "--with-jit",
        action="store_true",
        help="Also compile standard returning-tensor mate_jit_fp8_mqa_logits_h32_d128_q4_kv128_full.so",
    )
    args = parser.parse_args()

    os.environ.setdefault("MATE_MUSA_ARCH_LIST", "3.1")
    tmp_ws: str | None = None
    if not os.environ.get("MATE_WORKSPACE_BASE"):
        tmp_ws = tempfile.mkdtemp(prefix="mate_mqa_out_ws_")
        os.environ["MATE_WORKSPACE_BASE"] = tmp_ws

    try:
        import torch
        import mate
        from mate.jit import env as jit_env
        from mate.jit.core import gen_jit_spec
        from mate.jit.utils import TVM_HEADER
        from mate.jit.gemm.deep_gemm.deep_gemm_utils import DEEP_GEMM_CUDA_FLAGS
        from mate.jit.gemm.deep_gemm.mqa_logits import (
            MqaLogitsJitConfig,
            gen_mqa_logits_spec,
        )

        args.output.mkdir(parents=True, exist_ok=True)
        dispatch_name = "mate_fp8_mqa_logits_h32_d128_q4_kv128_full_out"
        src_path = jit_env.MATE_GEN_SRC_DIR / "deep_gemm" / f"{dispatch_name}.mu"
        full_source = TVM_HEADER + MQA_LOGITS_OUT_SOURCE
        include_paths = [
            jit_env.MATE_INCLUDE_DIR,
            jit_env.MATE_CSRC_DIR,
            jit_env.MUTLASS_INCLUDE_DIR,
        ]
        spec = gen_jit_spec(
            dispatch_name,
            [src_path],
            extra_cuda_cflags=list(DEEP_GEMM_CUDA_FLAGS) + ["-fno-signed-zeros"],
            extra_include_paths=include_paths,
            generated_sources={src_path: full_source},
        )
        spec.aot_path = None
        built_so = spec.build(verbose=True)
        out_so = args.output / f"{dispatch_name}.so"
        shutil.copy2(built_so, out_so)
        logger.info("Compiled %s (%d bytes)", out_so, out_so.stat().st_size)

        outputs = {
            out_so.name: {
                "sha256": hashlib.sha256(out_so.read_bytes()).hexdigest(),
                "bytes": out_so.stat().st_size,
                "symbol": "__tvm_ffi_fp8_mqa_logits_out",
            }
        }

        if args.with_jit:
            cfg = MqaLogitsJitConfig(
                block_q=4,
                block_kv=128,
                num_heads=32,
                head_dim=128,
                compressed_logits=False,
                logits_dtype=torch.float32,
            )
            jit_spec = gen_mqa_logits_spec(cfg)
            jit_spec.aot_path = None
            jit_built = jit_spec.build(verbose=True)
            jit_so = args.output / "mate_jit_fp8_mqa_logits_h32_d128_q4_kv128_full.so"
            shutil.copy2(jit_built, jit_so)
            outputs[jit_so.name] = {
                "sha256": hashlib.sha256(jit_so.read_bytes()).hexdigest(),
                "bytes": jit_so.stat().st_size,
                "symbol": "__tvm_ffi_fp8_mqa_logits",
            }
            logger.info("Compiled %s (%d bytes)", jit_so, jit_so.stat().st_size)

        record = {
            "mate_source": str(Path(mate.__file__).resolve().parent),
            "arch": os.environ["MATE_MUSA_ARCH_LIST"],
            "libraries": outputs,
        }
        (args.output / "indexer_mate_build.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        if tmp_ws is not None:
            shutil.rmtree(tmp_ws, ignore_errors=True)


if __name__ == "__main__":
    main()
