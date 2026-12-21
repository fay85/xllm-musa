/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once
#include <cstdint>

namespace gdn_mm {

// TP8 and TP2 packed QKVZBA weights use the original [N, K] layout.
static inline bool use_native_projection(int32_t m, int32_t n, int32_t k) {
  if (n == 6176 && k == 2048 && (m == 1 || m == 8 || m == 48 || m == 96)) {
    return true;
  }
  return n == 2060 && k == 2560 &&
         (m == 1 || m == 2 || m == 4 || m == 8 || m == 16 || m == 32 ||
          m == 48 || m == 64 || m == 96);
}

struct MatMulSpec {
  bool is_ex = false;
  int32_t transb = 1;
  int32_t algo_id = -1;
  int32_t bm = 0, bn = 0, bk = 0, wsch = 0, sk = 1;
  int32_t swz = 0, dir = 0;
};

// Wave-11/12 Track H11+H12 deterministic MLU590-M9D (mtp_592) CNNL
// MatMul/MatMulEx selector Every entry verified on silicon (Card 1): ws == 0
// KB, sk == 1, has_t0-guarded for transb == 0, rel_rmse <= 5e-5 vs CNNL
// reference, and validated via interleaved Card-1 ABBA E2E (0 regressions).
static inline MatMulSpec select_mm_spec(int32_t M,
                                        int32_t N,
                                        int32_t K,
                                        bool has_t0) {
  MatMulSpec s;
  if (!has_t0 && use_native_projection(M, N, K)) {
    s.algo_id = (M == 48 && K == 2560) ? -1 : 7;
    return s;
  }
  // Qwen4 o_proj: N=2048, K=4096
  if (N == 2048 && K == 4096) {
    if (M >= 33 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 224 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 384 && M <= 448) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = -1;
      return s;
    }
    if (M >= 480 && M <= 512 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 256;
      s.bk = 128;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 8;
      s.dir = 1;
      return s;
    }
    if (M >= 513 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 128;
      s.wsch = 4;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 2048 && M <= 6144 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M > 6144 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = -1;
      return s;
    }
  }
  // Qwen3.8 o_proj: N=2560, K=6144
  if (N == 2560 && K == 6144) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 81 && M <= 112) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 128;
      s.bn = 320;
      s.bk = 512;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 113 && M <= 128) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
    if (M >= 129 && M <= 160) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 160;
      s.bn = 320;
      s.bk = 512;
      s.wsch = 2;
      s.sk = 1;
      return s;
    }
    if (M >= 161 && M <= 224) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 512;
      s.bn = 320;
      s.bk = 384;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 225 && M <= 319) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 256;
      s.bn = 320;
      s.bk = 384;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 320 && M <= 448) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 448;
      s.bn = 320;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 480 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 768;
      s.bn = 320;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 1792 && M <= 2560 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 256;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M > 2560 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  // Qwen4 in_proj_qkvz: N=12288, K=2048
  if (N == 12288 && K == 2048) {
    if (M >= 96 && M <= 127) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M == 128) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = -1;
      return s;
    }
    if (M >= 129 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 320 && M <= 448) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = -1;
      return s;
    }
    if (M >= 449 && M <= 512) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 513 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 9;
      return s;
    }
    if (M >= 2048 && M <= 6144 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 9;
      return s;
    }
    if (M > 6144) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = -1;
      return s;
    }
  }
  // Qwen4 in_proj_all: N=12352, K=2048
  if (N == 12352 && K == 2048) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 384 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 768) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
  }
  // Qwen3.8 in_proj_qkvz: N=16384, K=2560
  if (N == 16384 && K == 2560) {
    if (M >= 96 && M <= 144) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 10;
      return s;
    }
    if (M >= 145 && M <= 224) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 225 && M <= 319 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = -1;
      return s;
    }
    if (M >= 320 && M <= 448 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 8;
      s.dir = 1;
      return s;
    }
    if (M >= 480 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = -1;
      return s;
    }
    if (M >= 2048 && M <= 6144 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = -1;
      return s;
    }
    if (M > 6144 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.algo_id = 36;
      return s;
    }
  }
  // Qwen3.8-27B (D=5120, TP=1/2/4/8)
  if (N == 16480 && K == 5120) {
    if (M >= 96 && M <= 160) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 128;
      s.bn = 512;
      s.bk = 512;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 8;
      s.dir = 1;
      return s;
    }
    if (M >= 161 && M <= 224) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 192;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 320 && M <= 448) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 384;
      s.bn = 192;
      s.bk = 512;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M >= 3073 && M <= 6144) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 768;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M > 6144) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 9;
      return s;
    }
  }
  if (N == 5120 && K == 6144) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 161 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 640;
      s.bk = 192;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 321 && M <= 448 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 1;
      return s;
    }
    if (M >= 449 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 512;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 3073 && M <= 4096 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M >= 4097 && M <= 6144 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 768;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
  }
  if (N == 8240 && K == 5120) {
    if (M >= 192 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 256;
      s.bn = 256;
      s.bk = 512;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M >= 3073 && M <= 6144 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 768;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
  }
  if (N == 5120 && K == 3072) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 256;
      s.bn = 640;
      s.bk = 192;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 321 && M <= 448) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 512;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 449 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 768 && M <= 1536) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 3073 && M <= 6144 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 4120 && K == 5120) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 192 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 320;
      s.bn = 192;
      s.bk = 512;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536) {
      s.is_ex = true;
      s.transb = 1;
      s.algo_id = 39;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M >= 3073 && M <= 6144 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 768;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 1;
      return s;
    }
  }
  if (N == 5120 && K == 1536) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 640;
      s.bk = 192;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 512;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 1;
      s.dir = 1;
      return s;
    }
  }
  if (N == 2060 && K == 5120) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 96 && M <= 192) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 192;
      s.bn = 384;
      s.bk = 512;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 224 && M <= 320) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 256;
      s.bn = 192;
      s.bk = 512;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 9;
      return s;
    }
  }
  if (N == 5120 && K == 768) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
  }
  // Qwen3.8-Flash TP=2/4/8 & Qwen3.5-4B TP=1/2 & Qwen3.5-35B TP=2/4/8
  if (N == 8192 && K == 2560) {
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 256;
      s.bn = 512;
      s.bk = 128;
      s.wsch = 4;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = -1;
      return s;
    }
  }
  if (N == 2560 && K == 3072) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 224 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 320;
      s.bn = 320;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 1;
      s.dir = 0;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
    if (M >= 3073 && M <= 6144 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 768;
      s.bn = 320;
      s.bk = 320;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
  }
  if (N == 4096 && K == 2560) {
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 320;
      s.bn = 512;
      s.bk = 128;
      s.wsch = 4;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 448 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 256;
      s.bk = 128;
      s.wsch = 2;
      s.sk = 1;
      return s;
    }
  }
  if (N == 2560 && K == 1536) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 2048 && K == 2560) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M >= 448 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 256;
      s.bn = 512;
      s.bk = 128;
      s.wsch = 4;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
  }
  if (N == 2560 && K == 768) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
    if (M >= 224 && M <= 320) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
  }
  if (N == 12288 && K == 2560) {
    if (M >= 448 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 768;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
  }
  if (N == 2560 && K == 4096) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 96 && M <= 192) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 320;
      s.bn = 320;
      s.bk = 512;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 640;
      s.bk = 128;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
    if (M >= 3073 && M <= 6144) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 768;
      s.bn = 320;
      s.bk = 320;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M > 6144) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 768;
      s.bn = 320;
      s.bk = 320;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
  }
  if (N == 6144 && K == 2560) {
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 4;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
  }
  if (N == 2560 && K == 2048) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 4;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
  }
  if (N == 6144 && K == 2048) {
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 4;
      return s;
    }
  }
  if (N == 2048 && K == 2048) {
    if (M >= 224 && M <= 320) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
  }
  if (N == 3072 && K == 2048) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 384;
      s.bk = 192;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 1;
      s.dir = 1;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
  }
  if (N == 2048 && K == 1024) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
    if (M >= 224 && M <= 320) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
  }
  if (N == 1536 && K == 2048) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = -1;
      return s;
    }
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 6;
      return s;
    }
  }
  if (N == 2048 && K == 512) {
    if (M >= 96 && M <= 192 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 6;
      return s;
    }
  }
  // Wide-D Interp (D=1536, 3072, 3584, 4096, 6144, 7168)
  if (N == 16480 && K == 7168) {
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M >= 3073 && M <= 6144 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 768;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
  }
  if (N == 7168 && K == 6144) {
    if (M >= 224 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 384;
      s.bn = 448;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 640;
      s.bn = 448;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 768;
      s.bn = 448;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
  }
  if (N == 12352 && K == 6144) {
    if (M >= 224 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 384;
      s.bn = 320;
      s.bk = 384;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 6144 && K == 4096) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 256;
      s.bn = 768;
      s.bk = 192;
      s.wsch = 4;
      s.sk = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 12352 && K == 4096) {
    if (M >= 224 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 320;
      s.bn = 320;
      s.bk = 384;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
    if (M >= 448 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 640;
      s.bn = 320;
      s.bk = 320;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 0;
      return s;
    }
  }
  if (N == 10304 && K == 4096) {
    if (M >= 448 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 512;
      s.bn = 192;
      s.bk = 512;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 4096 && K == 4096) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 4;
      return s;
    }
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 448;
      s.bn = 512;
      s.bk = 128;
      s.wsch = 4;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 448 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
  }
  if (N == 3584 && K == 3072) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = -1;
      return s;
    }
    if (M >= 224 && M <= 320) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 256;
      s.bn = 448;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 448;
      s.bk = 192;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 1;
      s.dir = 0;
      return s;
    }
  }
  if (N == 3072 && K == 4096) {
    if (M >= 48 && M <= 80) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 96 && M <= 192) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 128;
      s.bn = 384;
      s.bk = 512;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 448 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 384;
      s.bk = 192;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 512;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      return s;
    }
  }
  // Wave-13 Track D13: Aligned Wide-D in_proj_qkvz (for Wide-D fused_ba, ws=0,
  // sk=1, bit-exact bk=256/v2 only)
  if (N == 16384 && K == 5120) {
    if (M >= 160 && M <= 224) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 225 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 448;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 1;
      return s;
    }
    if (M >= 321 && M <= 448 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 449 && M <= 640 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 9;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
    if (M > 6144 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 16384 && K == 7168) {
    if (M >= 1537 && M <= 6144 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 12288 && K == 4096) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 448;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 1;
      s.dir = 0;
      return s;
    }
    if (M >= 448 && M <= 640 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 640;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 1;
      s.dir = 1;
      return s;
    }
  }
  if (N == 12288 && K == 6144) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 1537 && M <= 3072 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  if (N == 10240 && K == 4096) {
    if (M >= 96 && M <= 192) {
      s.is_ex = false;
      s.transb = 1;
      s.algo_id = 7;
      return s;
    }
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 640;
      s.bk = 320;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = false;
      s.transb = 0;
      s.algo_id = 7;
      return s;
    }
  }
  // Wave-19 Track A19: Qwen3.8-27B TP=2/4 & Wide-D aligned in_proj_qkvz (ws=0,
  // sk=1, rel_rmse<=5e-5)
  if (N == 8192 && K == 5120) {
    if (M >= 224 && M <= 320 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 256;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 4;
      s.dir = 1;
      return s;
    }
  }
  if (N == 4096 && K == 5120) {
    if (M >= 448 && M <= 640) {
      s.is_ex = true;
      s.transb = 1;
      s.bm = 768;
      s.bn = 256;
      s.bk = 256;
      s.wsch = 1;
      s.sk = 1;
      s.swz = 8;
      s.dir = 0;
      return s;
    }
    if (M >= 768 && M <= 1536 && has_t0) {
      s.is_ex = true;
      s.transb = 0;
      s.bm = 384;
      s.bn = 512;
      s.bk = 256;
      s.wsch = 2;
      s.sk = 1;
      s.swz = 2;
      s.dir = 0;
      return s;
    }
  }
  s.is_ex = false;
  s.algo_id = -1;
  s.transb = (has_t0 && (M <= 64 || (K >= 4096 && M >= 1024))) ? 0 : 1;
  return s;
}

}  // namespace gdn_mm
