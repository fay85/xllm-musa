/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/deepseek_v41_megamhc.h"

#include <dlfcn.h>
#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch/utils.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <string>
#include <unordered_map>

#include "core/kernels/musa/musa_kernel_utils.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

using PrepareWeightsFn = int (*)(const void* weight, void* packed, void* stream);
using ForwardFn = int (*)(void* const* args,
                          int rows,
                          float rms_eps,
                          float norm_eps,
                          void* stream);
using ForwardPrepackedFn = int (*)(void* const* args,
                                   int rows,
                                   float rms_eps,
                                   float norm_eps,
                                   void* stream,
                                   const void* packed);
using ForwardDecodeFn = int (*)(void* const* args,
                                int rows,
                                float rms_eps,
                                float norm_eps,
                                void* stream,
                                void* arrivals);

struct MegaMhcLib {
  bool ready = false;
  void* handle = nullptr;
  PrepareWeightsFn prepare_weights = nullptr;
  ForwardFn forward = nullptr;
  ForwardPrepackedFn forward_prepacked = nullptr;
  ForwardDecodeFn forward_decode = nullptr;
};

const MegaMhcLib& load_megamhc_lib() {
  static MegaMhcLib lib = []() {
    MegaMhcLib out;
    const char* p = std::getenv("XLLM_DSV41_MEGAMHC_SO");
    if (p == nullptr || p[0] == '\0') {
      return out;
    }
    if (!std::filesystem::is_regular_file(p)) {
      LOG(WARNING) << "XLLM_DSV41_MEGAMHC_SO does not exist: " << p;
      return out;
    }
    out.handle = dlopen(p, RTLD_NOW | RTLD_LOCAL);
    if (out.handle == nullptr) {
      LOG(WARNING) << "Failed to dlopen XLLM_DSV41_MEGAMHC_SO=" << p
                   << " err=" << dlerror();
      return out;
    }
    out.prepare_weights = reinterpret_cast<PrepareWeightsFn>(
        dlsym(out.handle, "megamhc_prepare_weights"));
    out.forward = reinterpret_cast<ForwardFn>(
        dlsym(out.handle, "megamhc_forward"));
    out.forward_prepacked = reinterpret_cast<ForwardPrepackedFn>(
        dlsym(out.handle, "megamhc_forward_prepacked"));
    out.forward_decode = reinterpret_cast<ForwardDecodeFn>(
        dlsym(out.handle, "megamhc_forward_decode"));
    if (out.prepare_weights == nullptr || out.forward == nullptr ||
        out.forward_prepacked == nullptr) {
      LOG(WARNING) << "XLLM_DSV41_MEGAMHC_SO missing required symbols: " << p;
      return out;
    }
    out.ready = true;
    LOG(INFO) << "V41_MEGAMHC_LOADED so=" << p
              << " decode_1k=" << (out.forward_decode != nullptr);
    return out;
  }();
  return lib;
}

struct MegaMhcScratch {
  int64_t cap_rows = 0;
  torch::Tensor s14_bf16;
  torch::Tensor s15_f32;
  torch::Tensor s16_f32;
  torch::Tensor arrivals_u32;
  std::mutex mu;
};

MegaMhcScratch& scratch_for_device(int dev_idx) {
  static MegaMhcScratch table[16];
  CHECK_GE(dev_idx, 0);
  CHECK_LT(dev_idx, 16);
  return table[dev_idx];
}

const void* get_or_prepare_packed_weight(const MegaMhcLib& lib,
                                         const torch::Tensor& fn_fp32,
                                         musaStream_t stream) {
  static std::mutex mu;
  static std::unordered_map<uintptr_t, torch::Tensor> cache;
  const uintptr_t key =
      (static_cast<uintptr_t>(fn_fp32.device().index()) << 56) ^
      reinterpret_cast<uintptr_t>(fn_fp32.data_ptr());
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      return it->second.data_ptr();
    }
  }
  torch::Tensor packed =
      torch::empty({3, 24, 20480}, fn_fp32.options().dtype(torch::kBFloat16));
  const int rc = lib.prepare_weights(fn_fp32.data_ptr(), packed.data_ptr(),
                                     static_cast<void*>(stream));
  CHECK_EQ(rc, 0) << "megamhc_prepare_weights failed with MUSA err=" << rc;
  std::lock_guard<std::mutex> lock(mu);
  auto [it, _] = cache.emplace(key, std::move(packed));
  return it->second.data_ptr();
}

}  // namespace

bool deepseek_v41_megamhc_enabled() {
  return load_megamhc_lib().ready;
}

std::tuple<torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor,
           torch::Tensor>
deepseek_v41_megamhc_forward(const torch::Tensor& value,
                             const torch::Tensor& residual,
                             const torch::Tensor& attn_post,
                             const torch::Tensor& attn_comb,
                             const torch::Tensor& attn_pre,
                             const torch::Tensor& norm_weight,
                             double rms_norm_eps,
                             const torch::Tensor& next_fn_fp32,
                             const torch::Tensor& next_scale,
                             const torch::Tensor& next_base,
                             double hc_norm_eps,
                             int64_t sinkhorn_iters,
                             double sinkhorn_eps) {
  const MegaMhcLib& lib = load_megamhc_lib();
  CHECK(lib.ready) << "deepseek_v41_megamhc_forward called without libmegamhc.so";

  const torch::Tensor x = value.contiguous();
  const torch::Tensor res = residual.contiguous();
  const torch::Tensor pre = attn_pre.contiguous();
  const torch::Tensor post = attn_post.contiguous();
  const torch::Tensor comb = attn_comb.contiguous();
  const torch::Tensor fn = next_fn_fp32.contiguous();
  const torch::Tensor sc = next_scale.contiguous();
  const torch::Tensor bs = next_base.contiguous();
  const torch::Tensor nw = norm_weight.contiguous();

  const int64_t rows = x.size(0);
  CHECK_GE(rows, 1);
  CHECK_LE(rows, 65535);
  CHECK_EQ(x.scalar_type(), torch::kBFloat16);
  CHECK_EQ(res.scalar_type(), torch::kBFloat16);
  CHECK_EQ(nw.scalar_type(), torch::kBFloat16);
  CHECK_EQ(pre.scalar_type(), torch::kFloat32);
  CHECK_EQ(post.scalar_type(), torch::kFloat32);
  CHECK_EQ(comb.scalar_type(), torch::kFloat32);
  CHECK_EQ(fn.scalar_type(), torch::kFloat32);
  CHECK_EQ(sc.scalar_type(), torch::kFloat32);
  CHECK_EQ(bs.scalar_type(), torch::kFloat32);
  CHECK_EQ(x.size(1), 5120);
  CHECK_EQ(res.size(1), 4);
  CHECK_EQ(res.size(2), 5120);
  CHECK_EQ(fn.size(0), 24);
  CHECK_EQ(fn.size(1), 20480);
  CHECK_EQ(sinkhorn_iters, 20);
  CHECK_LT(std::abs(sinkhorn_eps - 1e-6), 1e-9);

  torch::DeviceGuard guard(x.device());
  const musaStream_t stream = current_musa_stream(x.device());
  auto bf16 = x.options().dtype(torch::kBFloat16);
  auto f32 = x.options().dtype(torch::kFloat32);

  torch::Tensor new_res = torch::empty({rows, 4, 5120}, bf16);
  torch::Tensor y = torch::empty({rows, 5120}, bf16);
  torch::Tensor new_pre = torch::empty({rows, 4}, f32);
  torch::Tensor new_post = torch::empty({rows, 4}, f32);
  torch::Tensor new_comb = torch::empty({rows, 4, 4}, f32);

  musaStreamCaptureStatus cap_status = musaStreamCaptureStatusNone;
  const bool capturing =
      (musaStreamIsCapturing(stream, &cap_status) == musaSuccess) &&
      (cap_status != musaStreamCaptureStatusNone);

  torch::Tensor tmp14, tmp15, tmp16, tmp_arr;
  void* s14_ptr = nullptr;
  void* s15_ptr = nullptr;
  void* s16_ptr = nullptr;
  void* arr_ptr = nullptr;

  static const bool enable_1k_decode =
      util::get_bool_env("XLLM_DSV41_MEGAMHC_DECODE", false);
  const bool use_1k_decode =
      enable_1k_decode && lib.forward_decode != nullptr && rows <= 32 &&
      !capturing;

  if (capturing) {
    tmp14 = torch::empty({rows, 5120}, bf16);
    tmp15 = torch::empty({rows, 20, 2}, f32);
    tmp16 = torch::empty({20, rows, 24}, f32);
    s14_ptr = tmp14.data_ptr();
    s15_ptr = tmp15.data_ptr();
    s16_ptr = tmp16.data_ptr();
  } else {
    auto& scratch = scratch_for_device(x.device().index());
    std::lock_guard<std::mutex> lock(scratch.mu);
    if (rows > scratch.cap_rows) {
      const int64_t new_cap = std::max<int64_t>(rows, 2048);
      scratch.s14_bf16 = torch::empty({new_cap, 5120}, bf16);
      scratch.s15_f32 = torch::empty({new_cap, 20, 2}, f32);
      scratch.s16_f32 = torch::empty({20, new_cap, 24}, f32);
      scratch.cap_rows = new_cap;
    }
    if (use_1k_decode && (!scratch.arrivals_u32.defined() ||
                          scratch.arrivals_u32.numel() < 32)) {
      scratch.arrivals_u32 =
          torch::zeros({32}, x.options().dtype(torch::kInt32));
    }
    s14_ptr = scratch.s14_bf16.data_ptr();
    s15_ptr = scratch.s15_f32.data_ptr();
    s16_ptr = scratch.s16_f32.data_ptr();
    if (use_1k_decode) {
      arr_ptr = scratch.arrivals_u32.data_ptr();
    }
  }

  void* args[17] = {
      x.data_ptr(),        res.data_ptr(),      pre.data_ptr(),
      post.data_ptr(),     comb.data_ptr(),     fn.data_ptr(),
      sc.data_ptr(),       bs.data_ptr(),       nw.data_ptr(),
      new_res.data_ptr(),  y.data_ptr(),        new_pre.data_ptr(),
      new_post.data_ptr(), new_comb.data_ptr(), s14_ptr,
      s15_ptr,             s16_ptr,
  };

  // Parameter order verified in megamhc.mu:
  //   arg2 (rms_eps)  -> megamhc_mix_finish HC RMS epsilon (1e-20f)
  //   arg3 (norm_eps) -> megamhc_norm_finish / projection_norm RMSNorm eps (1e-6f)
  int rc = 0;
  if (use_1k_decode) {
    rc = lib.forward_decode(args, static_cast<int>(rows),
                            static_cast<float>(hc_norm_eps),
                            static_cast<float>(rms_norm_eps),
                            static_cast<void*>(stream), arr_ptr);
    LOG_FIRST_N(INFO, 4) << "V41_MEGAMHC_DECODE_1K_ACTIVE rows=" << rows;
  } else if (!capturing && rows > 32) {
    const void* packed = get_or_prepare_packed_weight(lib, fn, stream);
    rc = lib.forward_prepacked(args, static_cast<int>(rows),
                               static_cast<float>(hc_norm_eps),
                               static_cast<float>(rms_norm_eps),
                               static_cast<void*>(stream), packed);
    LOG_FIRST_N(INFO, 4) << "V41_MEGAMHC_PREPACKED_ACTIVE rows=" << rows;
  } else {
    rc = lib.forward(args, static_cast<int>(rows),
                     static_cast<float>(hc_norm_eps),
                     static_cast<float>(rms_norm_eps),
                     static_cast<void*>(stream));
    LOG_FIRST_N(INFO, 4) << "V41_MEGAMHC_FORWARD_ACTIVE rows=" << rows;
  }
  CHECK_EQ(rc, 0) << "megamhc_forward failed with MUSA err=" << rc
                  << " rows=" << rows;
  return {new_res, y, new_pre, new_post, new_comb};
}

}  // namespace xllm::kernel::musa

