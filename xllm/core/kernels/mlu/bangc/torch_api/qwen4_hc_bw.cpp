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
#include "kernels/mlu/bangc/include/qwen4_hc_bw.h"

#include <aten/cnnl/cnnlHandle.h>
#include <cnnl.h>
#include <cnrt.h>
#include <glog/logging.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

#include "framework/core/MLUStream.h"
#include "kernels/mlu/bangc/src/qwen4_hc_bw/hc_dispatch.h"

namespace xllm::kernel::mlu::bangc {
namespace {

enum class SceneId : int32_t {
  REGULAR = 0,
  FIRST = 1,
  READY = 2,
  DRAFT_FULL = 3,
  DRAFT_POST = 4,
  MAIN_FINAL = 5,
  COMBINE_ONLY = 10,
};

bool supports_hc_bw_device(int32_t ordinal) {
  int32_t dev = ordinal;
  if (dev < 0) {
    if (cnrtGetDevice(&dev) != cnrtSuccess || dev < 0) {
      return false;
    }
  }
  int32_t clusters = 0;
  int32_t cores = 0;
  return cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, dev) ==
             cnrtSuccess &&
         cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, dev) ==
             cnrtSuccess &&
         clusters >= 8 && cores == 4;
}

struct CnnlMmPlan {
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  int32_t dev_idx = 0;
  bool out_bf16 = false;
  bool valid = false;
  size_t ws_size = 0;
  cnnlMatMulDescriptor_t desc = nullptr;
  cnnlMatMulAlgo_t algo = nullptr;
  cnnlTensorDescriptor_t a_desc = nullptr;
  cnnlTensorDescriptor_t b_desc = nullptr;
  cnnlTensorDescriptor_t c_desc = nullptr;
};

void destroy_cnnl_mm_plan(CnnlMmPlan* plan) {
  if (plan->algo != nullptr) {
    cnnlDestroyMatMulAlgo(plan->algo);
    plan->algo = nullptr;
  }
  if (plan->c_desc != nullptr) {
    cnnlDestroyTensorDescriptor(plan->c_desc);
    plan->c_desc = nullptr;
  }
  if (plan->b_desc != nullptr) {
    cnnlDestroyTensorDescriptor(plan->b_desc);
    plan->b_desc = nullptr;
  }
  if (plan->a_desc != nullptr) {
    cnnlDestroyTensorDescriptor(plan->a_desc);
    plan->a_desc = nullptr;
  }
  if (plan->desc != nullptr) {
    cnnlDestroyMatMulDescriptor(plan->desc);
    plan->desc = nullptr;
  }
}

constexpr int32_t kMmPlanCacheCap = 512;
CnnlMmPlan g_mm_plans[kMmPlanCacheCap];
int32_t g_mm_plan_count = 0;
std::mutex g_mm_plan_mu;

int32_t select_best_cnnl_algo_id(int64_t m,
                                 int64_t n,
                                 int64_t k,
                                 bool out_bf16) {
  if (k == 10240) {
    if (!out_bf16 && n == 324) {
      if (m >= 768 && m <= 1536) {
        return 9;
      }
    } else if (out_bf16 && n == 320) {
      if (m >= 1536) {
        return 7;
      }
    }
  } else if (k == 8192) {
    if (!out_bf16 && n == 260) {
      if (m >= 1536) {
        return 7;
      }
    } else if (out_bf16 && n == 256) {
      if (m >= 768 && m <= 3072) {
        return 9;
      }
    }
  } else if (k == 2560 && n == 2560 && out_bf16) {
    if (m >= 112 && m <= 192) {
      return 4;
    }
    if (m >= 448 && m <= 768) {
      return 4;
    }
    if (m >= 960 && m <= 4608) {
      return 7;
    }
  } else if (k == 2048 && n == 2048 && out_bf16) {
    if (m >= 33 && m <= 104) {
      return 7;
    }
    if (m >= 160 && m <= 400) {
      return 7;
    }
    if (m >= 448 && m <= 768) {
      return 6;
    }
  }
  return -1;
}

const CnnlMmPlan* get_cnnl_mm_nt_plan(cnnlHandle_t handle,
                                      int32_t dev_idx,
                                      int64_t m,
                                      int64_t n,
                                      int64_t k,
                                      bool out_bf16) {
  int32_t cnt = __atomic_load_n(&g_mm_plan_count, __ATOMIC_ACQUIRE);
  for (int32_t i = 0; i < cnt; ++i) {
    const CnnlMmPlan& p = g_mm_plans[i];
    if (p.m == m && p.n == n && p.k == k && p.dev_idx == dev_idx &&
        p.out_bf16 == out_bf16) {
      return p.valid ? &p : nullptr;
    }
  }
  std::lock_guard<std::mutex> lk(g_mm_plan_mu);
  cnt = g_mm_plan_count;
  for (int32_t i = 0; i < cnt; ++i) {
    const CnnlMmPlan& p = g_mm_plans[i];
    if (p.m == m && p.n == n && p.k == k && p.dev_idx == dev_idx &&
        p.out_bf16 == out_bf16) {
      return p.valid ? &p : nullptr;
    }
  }
  if (cnt >= kMmPlanCacheCap) {
    return nullptr;
  }

  CnnlMmPlan plan{};
  plan.m = m;
  plan.n = n;
  plan.k = k;
  plan.dev_idx = dev_idx;
  plan.out_bf16 = out_bf16;
  plan.valid = false;
  plan.ws_size = 0;

  cnnlDataType_t compute_dtype = CNNL_DTYPE_FLOAT;
  cnnlDataType_t out_dtype = out_bf16 ? CNNL_DTYPE_BFLOAT16 : CNNL_DTYPE_FLOAT;
  int32_t zero = 0;
  int32_t one = 1;
  int32_t a_dims[2] = {static_cast<int32_t>(m), static_cast<int32_t>(k)};
  int32_t b_dims[2] = {static_cast<int32_t>(n), static_cast<int32_t>(k)};
  int32_t c_dims[2] = {static_cast<int32_t>(m), static_cast<int32_t>(n)};

  bool ok =
      (cnnlCreateMatMulDescriptor(&plan.desc) == CNNL_STATUS_SUCCESS) &&
      (cnnlSetMatMulDescAttr(plan.desc,
                             CNNL_MATMUL_DESC_COMPUTE_TYPE,
                             &compute_dtype,
                             sizeof(compute_dtype)) == CNNL_STATUS_SUCCESS) &&
      (cnnlSetMatMulDescAttr(
           plan.desc, CNNL_MATMUL_ALLOW_TF32, &zero, sizeof(zero)) ==
       CNNL_STATUS_SUCCESS) &&
      (cnnlSetMatMulDescAttr(
           plan.desc, CNNL_MATMUL_DESC_TRANSA, &zero, sizeof(zero)) ==
       CNNL_STATUS_SUCCESS) &&
      (cnnlSetMatMulDescAttr(
           plan.desc, CNNL_MATMUL_DESC_TRANSB, &one, sizeof(one)) ==
       CNNL_STATUS_SUCCESS) &&
      (cnnlCreateTensorDescriptor(&plan.a_desc) == CNNL_STATUS_SUCCESS) &&
      (cnnlCreateTensorDescriptor(&plan.b_desc) == CNNL_STATUS_SUCCESS) &&
      (cnnlCreateTensorDescriptor(&plan.c_desc) == CNNL_STATUS_SUCCESS) &&
      (cnnlSetTensorDescriptor(
           plan.a_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_BFLOAT16, 2, a_dims) ==
       CNNL_STATUS_SUCCESS) &&
      (cnnlSetTensorDescriptor(
           plan.b_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_BFLOAT16, 2, b_dims) ==
       CNNL_STATUS_SUCCESS) &&
      (cnnlSetTensorDescriptor(
           plan.c_desc, CNNL_LAYOUT_ARRAY, out_dtype, 2, c_dims) ==
       CNNL_STATUS_SUCCESS) &&
      (cnnlCreateMatMulAlgo(&plan.algo) == CNNL_STATUS_SUCCESS);

  if (ok) {
    bool algo_ok = false;
    const int32_t pref_id = select_best_cnnl_algo_id(m, n, k, out_bf16);
    if (pref_id >= 0) {
      algo_ok = (cnnlInitialMatMulAlgo(handle,
                                       plan.desc,
                                       plan.a_desc,
                                       plan.b_desc,
                                       plan.c_desc,
                                       plan.c_desc,
                                       CNNL_MATMUL_ALGO_INIT_LIMITED_BY_ALGO_ID,
                                       pref_id,
                                       plan.algo,
                                       &plan.ws_size) == CNNL_STATUS_SUCCESS);
    }
    if (!algo_ok) {
      cnnlMatMulHeuristicResult_t hres = nullptr;
      int32_t ret_cnt = 0;
      algo_ok =
          (cnnlCreateMatMulHeuristicResult(&hres) == CNNL_STATUS_SUCCESS) &&
          (cnnlGetMatMulAlgoHeuristic(handle,
                                      plan.desc,
                                      plan.a_desc,
                                      plan.b_desc,
                                      plan.c_desc,
                                      plan.c_desc,
                                      nullptr,
                                      1,
                                      &hres,
                                      &ret_cnt) == CNNL_STATUS_SUCCESS) &&
          (ret_cnt >= 1) &&
          (cnnlGetMatMulHeuristicResult(hres, plan.algo, &plan.ws_size) ==
           CNNL_STATUS_SUCCESS);
      if (hres != nullptr) {
        cnnlDestroyMatMulHeuristicResult(hres);
      }
    }
    ok = algo_ok;
  }
  if (!ok) {
    destroy_cnnl_mm_plan(&plan);
    return nullptr;
  }
  plan.valid = true;
  g_mm_plans[cnt] = plan;
  __atomic_store_n(&g_mm_plan_count, cnt + 1, __ATOMIC_RELEASE);
  return &g_mm_plans[cnt];
}

bool exec_cnnl_mm_nt(cnnlHandle_t handle,
                     const CnnlMmPlan* plan,
                     const void* a_ptr,
                     const void* b_ptr,
                     void* c_ptr,
                     void* ws_ptr) {
  float alpha = 1.0f;
  float beta = 0.0f;
  return cnnlMatMul_v2(handle,
                       plan->desc,
                       plan->algo,
                       &alpha,
                       plan->a_desc,
                       a_ptr,
                       plan->b_desc,
                       b_ptr,
                       &beta,
                       plan->c_desc,
                       c_ptr,
                       ws_ptr,
                       plan->ws_size,
                       plan->c_desc,
                       c_ptr) == CNNL_STATUS_SUCCESS;
}

int64_t get_hybrid_cut(int32_t hidden_size, SceneId scene_id) {
  const bool is_final = (scene_id == SceneId::MAIN_FINAL);
  if (hidden_size == 2560) {
    if (scene_id == SceneId::FIRST) {
      return 513;
    }
    if (scene_id == SceneId::READY) {
      return 385;
    }
    if (is_final) {
      return 336;
    }
    return 384;
  }
  if (scene_id == SceneId::FIRST) {
    return 640;
  }
  if (scene_id == SceneId::DRAFT_FULL) {
    return 384;
  }
  if (is_final) {
    return 480;
  }
  return 513;
}

struct TransientWorkspace {
  torch::Tensor storage;
  void* ws_sumsq = nullptr;
  void* ws_down = nullptr;
  void* ws_j = nullptr;
};

TransientWorkspace allocate_hc_bw_workspace(const torch::Device& device,
                                            int32_t rank,
                                            bool need_j) {
  constexpr int64_t kMaxTile = 256;
  constexpr int64_t kSumsqElems = 2 * 8 * kMaxTile * 4;
  const int64_t down_elems = 18 * kMaxTile * static_cast<int64_t>(rank);
  const int64_t off_down = (kSumsqElems + 15) & ~int64_t{15};
  const int64_t off_j = (off_down + down_elems + 15) & ~int64_t{15};
  const int64_t total_elems = need_j ? (off_j + kSumsqElems) : off_j;
  TransientWorkspace ws;
  ws.storage = torch::empty(
      {total_elems},
      torch::TensorOptions().dtype(torch::kFloat32).device(device));
  auto* base = ws.storage.data_ptr<float>();
  ws.ws_sumsq = base;
  ws.ws_down = base + off_down;
  ws.ws_j = need_j ? (base + off_j) : nullptr;
  return ws;
}

void check_bf16_2d(const torch::Tensor& tensor,
                   const torch::Device& expected_device,
                   int64_t expected_cols,
                   const char* name) {
  CHECK(tensor.defined()) << name << " must be defined";
  CHECK(tensor.device().is_privateuseone()) << name << " must be on MLU";
  CHECK(tensor.device() == expected_device) << name << " device mismatch";
  CHECK_EQ(tensor.scalar_type(), torch::kBFloat16) << name << " must be BF16";
  CHECK_EQ(tensor.dim(), 2) << name << " must be 2D";
  CHECK_EQ(tensor.size(1), expected_cols) << name << " column count mismatch";
  CHECK_LE(tensor.size(0), std::numeric_limits<int32_t>::max())
      << name << " rows exceed INT32_MAX";
}

torch::Tensor pack_wram_lt16(const torch::Tensor& w_core) {
  const int64_t cores = w_core.size(0);
  const int64_t n = w_core.size(1);
  const int64_t k = w_core.size(2);
  return w_core.view({cores, n / 64, 16, 4, k})
      .permute({0, 2, 1, 3, 4})
      .contiguous();
}

int32_t run_hybrid_prefill(cnrtQueue_t stream,
                           const torch::Device& device,
                           const void* x_ptr,
                           const void* b_ptr,
                           const void* j_ptr,
                           const HcBwPackedWeights& weights,
                           void* y_ptr,
                           void* u_ptr,
                           void* j_new_ptr,
                           int64_t m,
                           int32_t j_stride,
                           int32_t mode,
                           bool is_final) {
  const int32_t hidden_size = weights.hidden_size;
  const int32_t rank = weights.rank;
  const int64_t width4 = static_cast<int64_t>(hidden_size) * 4;
  const int64_t n_out = is_final ? rank : (rank + 4);
  const int64_t n_bytes = m * width4 * 2;
  const int64_t off_a_b = (n_bytes + 63) & ~int64_t{63};
  const int64_t a_bytes = m * rank * 2;
  const int64_t off_d_b = (off_a_b + a_bytes + 63) & ~int64_t{63};
  const int64_t d_bytes = m * n_out * (is_final ? 2 : 4);

  const int32_t dev_idx = static_cast<int32_t>(device.index());
  cnnlHandle_t handle = torch_mlu::getCurrentHandle(dev_idx);
  const CnnlMmPlan* plan =
      get_cnnl_mm_nt_plan(handle, dev_idx, m, n_out, width4, is_final);
  if (plan != nullptr) {
    const int64_t off_ws_b = (off_d_b + d_bytes + 63) & ~int64_t{63};
    const int64_t total_b = off_ws_b + static_cast<int64_t>(plan->ws_size);
    torch::Tensor work = torch::empty(
        {total_b}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    auto* base = static_cast<uint8_t*>(work.data_ptr());
    void* n_ptr = base;
    void* a_ptr = base + off_a_b;
    void* d_ptr = base + off_d_b;
    void* ws_ptr = (plan->ws_size > 0) ? (base + off_ws_b) : nullptr;

    int32_t rc = hc_prefill_combnorm_launch(reinterpret_cast<void*>(stream),
                                            x_ptr,
                                            b_ptr,
                                            j_ptr,
                                            weights.norm_w_flat_f32.data_ptr(),
                                            y_ptr,
                                            n_ptr,
                                            static_cast<int32_t>(m),
                                            hidden_size,
                                            j_stride,
                                            mode);
    if (rc != 0) {
      return rc;
    }
    if (!exec_cnnl_mm_nt(
            handle, plan, n_ptr, weights.w_down_mm.data_ptr(), d_ptr, ws_ptr)) {
      return -2;
    }
    rc = hc_silu_jout_launch(reinterpret_cast<void*>(stream),
                             d_ptr,
                             a_ptr,
                             j_new_ptr,
                             static_cast<int32_t>(m),
                             rank,
                             is_final ? 1 : 0);
    if (rc != 0) {
      return rc;
    }
    return hc_up_readout_launch(reinterpret_cast<void*>(stream),
                                n_ptr,
                                a_ptr,
                                weights.w_up_unperm_packed.data_ptr(),
                                u_ptr,
                                static_cast<int32_t>(m),
                                hidden_size,
                                rank,
                                0);
  }

  const auto bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);
  torch::Tensor n_buf = torch::empty({m, width4}, bf16_opts);
  torch::Tensor a_buf = torch::empty({m, rank}, bf16_opts);
  int32_t rc = hc_prefill_combnorm_launch(reinterpret_cast<void*>(stream),
                                          x_ptr,
                                          b_ptr,
                                          j_ptr,
                                          weights.norm_w_flat_f32.data_ptr(),
                                          y_ptr,
                                          n_buf.data_ptr(),
                                          static_cast<int32_t>(m),
                                          hidden_size,
                                          j_stride,
                                          mode);
  if (rc != 0) {
    return rc;
  }
  torch::Tensor d_out =
      is_final ? torch::mm(n_buf, weights.w_down_mm)
               : torch::mm(n_buf, weights.w_down_mm, torch::kFloat);
  rc = hc_silu_jout_launch(reinterpret_cast<void*>(stream),
                           d_out.data_ptr(),
                           a_buf.data_ptr(),
                           j_new_ptr,
                           static_cast<int32_t>(m),
                           rank,
                           is_final ? 1 : 0);
  if (rc != 0) {
    return rc;
  }
  return hc_up_readout_launch(reinterpret_cast<void*>(stream),
                              n_buf.data_ptr(),
                              a_buf.data_ptr(),
                              weights.w_up_unperm_packed.data_ptr(),
                              u_ptr,
                              static_cast<int32_t>(m),
                              hidden_size,
                              rank,
                              0);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
allocate_yuj(int64_t m, int32_t hidden_size, const torch::TensorOptions& opts) {
  const int64_t width4 = static_cast<int64_t>(hidden_size) * 4;
  const int64_t n_y = m * width4;
  const int64_t off_u = (n_y + 31) & ~int64_t{31};
  const int64_t n_u = m * hidden_size;
  const int64_t off_j = (off_u + n_u + 31) & ~int64_t{31};
  torch::Tensor buf = torch::empty({off_j + m * 4}, opts);
  torch::Tensor y = buf.narrow(0, 0, n_y).view({m, width4});
  torch::Tensor u = buf.narrow(0, off_u, n_u).view({m, hidden_size});
  torch::Tensor j_new = buf.narrow(0, off_j, m * 4).view({m, 4});
  return {std::move(y), std::move(u), std::move(j_new)};
}

}  // namespace

bool supports_qwen4_hc_bw(int64_t hc_mult,
                          int64_t hidden_size,
                          int64_t rank,
                          double eps,
                          torch::ScalarType dtype,
                          int32_t device_ordinal) {
  if (hc_mult != 4 || dtype != torch::kBFloat16 ||
      std::abs(eps - 1e-6) > 1e-9) {
    return false;
  }
  if (!((hidden_size == 2048 && rank == 256) ||
        (hidden_size == 2560 && rank == 320))) {
    return false;
  }
  return supports_hc_bw_device(device_ordinal);
}

HcBwPackedWeights pack_qwen4_hc_bw_weights(const torch::Tensor& norm,
                                           const torch::Tensor& down,
                                           const torch::Tensor& up,
                                           const torch::Tensor& inject,
                                           bool is_final) {
  HcBwPackedWeights packed;
  if (!norm.defined() || !down.defined() || !up.defined() ||
      (!is_final && !inject.defined())) {
    return packed;
  }
  const torch::Device device = norm.device();
  if (!device.is_privateuseone() || down.device() != device ||
      up.device() != device || (!is_final && inject.device() != device) ||
      norm.scalar_type() != torch::kBFloat16 ||
      down.scalar_type() != torch::kBFloat16 ||
      up.scalar_type() != torch::kBFloat16 ||
      (!is_final && inject.scalar_type() != torch::kBFloat16)) {
    return packed;
  }
  if (down.dim() != 2 || down.size(1) % 4 != 0) {
    return packed;
  }
  const int64_t hidden_size = down.size(1) / 4;
  const int64_t rank = down.size(0);
  if (!supports_qwen4_hc_bw(/*hc_mult=*/4,
                            hidden_size,
                            rank,
                            /*eps=*/1e-6,
                            torch::kBFloat16,
                            device.index())) {
    return packed;
  }
  if (norm.numel() != 4 * hidden_size) {
    return packed;
  }
  if (up.dim() != 2 || up.size(0) != 4 * hidden_size || up.size(1) != rank) {
    return packed;
  }
  if (!is_final && (inject.dim() != 2 || inject.size(0) != 4 ||
                    inject.size(1) != 4 * hidden_size)) {
    return packed;
  }

  const torch::DeviceGuard device_guard(device);
  torch::NoGradGuard guard;
  const int64_t h_c = hidden_size / 32;
  const int64_t k_c = 4 * h_c;

  torch::Tensor norm_w_f32 = norm.detach()
                                 .to(torch::kFloat32)
                                 .view({4, 32, h_c})
                                 .permute({1, 0, 2})
                                 .contiguous();
  torch::Tensor w_di_raw =
      is_final ? down.detach().contiguous()
               : torch::cat({down.detach(), inject.detach()}, 0).contiguous();
  torch::Tensor w_down_core = down.detach()
                                  .view({rank, 4, 32, h_c})
                                  .permute({2, 0, 1, 3})
                                  .contiguous()
                                  .view({32, rank, k_c});
  torch::Tensor w_inj_core;
  if (!is_final) {
    w_inj_core = inject.detach()
                     .view({4, 4, 32, h_c})
                     .permute({2, 0, 1, 3})
                     .contiguous()
                     .view({32, 4, k_c});
  }
  torch::Tensor w_up_core = up.detach()
                                .view({4, 32, h_c, rank})
                                .permute({1, 0, 2, 3})
                                .contiguous()
                                .view({32, k_c, rank});
  torch::Tensor norm_w_flat_f32 =
      norm.detach().to(torch::kFloat32).reshape({-1}).contiguous();
  // Keep contiguous row-major [n_out, 4H] backing storage while presenting the
  // [4H, n_out] transposed view for both CNNL NT GEMM and torch::mm fallback.
  torch::Tensor w_down_mm = w_di_raw.t();
  torch::Tensor w_up_unperm_packed;
  if (hidden_size == 2560) {
    w_up_unperm_packed = pack_wram_lt16(w_up_core);
    std::vector<int64_t> p_even;
    std::vector<int64_t> p_odd;
    p_even.reserve(static_cast<size_t>(k_c));
    p_odd.reserve(static_cast<size_t>(k_c));
    for (int64_t s = 0; s < 4; ++s) {
      for (int64_t i = 0; i < 64; ++i) {
        p_even.emplace_back(s * 80 + i);
      }
    }
    for (int64_t s = 0; s < 4; ++s) {
      for (int64_t i = 64; i < 80; ++i) {
        p_even.emplace_back(s * 80 + i);
      }
    }
    for (int64_t s = 0; s < 4; ++s) {
      for (int64_t i = 16; i < 80; ++i) {
        p_odd.emplace_back(s * 80 + i);
      }
    }
    for (int64_t s = 0; s < 4; ++s) {
      for (int64_t i = 0; i < 16; ++i) {
        p_odd.emplace_back(s * 80 + i);
      }
    }
    std::vector<int64_t> pm_flat;
    pm_flat.reserve(static_cast<size_t>(32 * k_c));
    for (int64_t c = 0; c < 32; ++c) {
      const std::vector<int64_t>& src = (c & 1) ? p_odd : p_even;
      pm_flat.insert(pm_flat.end(), src.begin(), src.end());
    }
    torch::Tensor pm =
        torch::tensor(pm_flat, torch::TensorOptions().dtype(torch::kInt64))
            .view({32, k_c})
            .to(device);
    norm_w_f32 = norm_w_f32.view({32, k_c})
                     .gather(1, pm)
                     .view({32, 4, h_c})
                     .contiguous();
    w_down_core = w_down_core.gather(2, pm.unsqueeze(1).expand({32, rank, k_c}))
                      .contiguous();
    if (!is_final) {
      w_inj_core = w_inj_core.gather(2, pm.unsqueeze(1).expand({32, 4, k_c}))
                       .contiguous();
    }
    w_up_core = w_up_core.gather(1, pm.unsqueeze(2).expand({32, k_c, rank}))
                    .contiguous();
  }

  torch::Tensor w_down_packed = pack_wram_lt16(w_down_core);
  torch::Tensor w_up_packed = pack_wram_lt16(w_up_core);
  if (!w_up_unperm_packed.defined()) {
    w_up_unperm_packed = w_up_packed;
  }

  packed.hidden_size = static_cast<int32_t>(hidden_size);
  packed.rank = static_cast<int32_t>(rank);
  packed.is_final = is_final;
  packed.norm_w_f32 = std::move(norm_w_f32);
  packed.norm_w_flat_f32 = std::move(norm_w_flat_f32);
  packed.w_down_packed = std::move(w_down_packed);
  packed.w_inj_core = std::move(w_inj_core);
  packed.w_up_packed = std::move(w_up_packed);
  packed.w_up_unperm_packed = std::move(w_up_unperm_packed);
  packed.w_down_mm = std::move(w_down_mm);
  return packed;
}

HcBwDraftPackedWeights pack_qwen4_hc_bw_draft_weights(
    const HcBwPackedWeights& post,
    const torch::Tensor& pre_fc_norm_hidden,
    const torch::Tensor& pre_fc_norm_embedding,
    const torch::Tensor& fc_hidden,
    const torch::Tensor& fc_embedding) {
  HcBwDraftPackedWeights packed;
  if (!is_valid(post) || post.is_final || !pre_fc_norm_hidden.defined() ||
      !pre_fc_norm_embedding.defined() || !fc_hidden.defined() ||
      !fc_embedding.defined()) {
    return packed;
  }
  const torch::Device device = post.w_down_packed.device();
  if (!device.is_privateuseone() || pre_fc_norm_hidden.device() != device ||
      pre_fc_norm_embedding.device() != device ||
      fc_hidden.device() != device || fc_embedding.device() != device ||
      fc_hidden.scalar_type() != torch::kBFloat16 ||
      fc_embedding.scalar_type() != torch::kBFloat16) {
    return packed;
  }
  const int64_t hidden_size = post.hidden_size;
  if (pre_fc_norm_hidden.numel() != 4 * hidden_size ||
      pre_fc_norm_embedding.numel() != hidden_size || fc_hidden.dim() != 2 ||
      fc_hidden.size(0) != hidden_size || fc_hidden.size(1) != hidden_size ||
      fc_embedding.dim() != 2 || fc_embedding.size(0) != hidden_size ||
      fc_embedding.size(1) != hidden_size) {
    return packed;
  }

  const torch::DeviceGuard device_guard(device);
  torch::NoGradGuard guard;
  const int64_t nb = (hidden_size / 8) / 64;
  const int64_t k_core = hidden_size / 4;
  packed.post = post;
  packed.nh_scale_f32 =
      (1.0f + pre_fc_norm_hidden.detach().to(torch::kFloat32)).contiguous();
  packed.ne_scale_f32 =
      (1.0f + pre_fc_norm_embedding.detach().to(torch::kFloat32)).contiguous();
  packed.wh_c = fc_hidden.detach().contiguous();
  packed.we_c = fc_embedding.detach().contiguous();
  packed.wh_t = packed.wh_c.t();
  packed.we_t = packed.we_c.t();
  packed.wh_packed = packed.wh_c.view({8, nb, 16, 4, 4, k_core})
                         .permute({0, 4, 1, 2, 3, 5})
                         .contiguous();
  packed.we_packed = packed.we_c.view({8, nb, 16, 4, 4, k_core})
                         .permute({0, 4, 1, 2, 3, 5})
                         .contiguous();
  return packed;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_hc_bw_first(
    const torch::Tensor& embedding,
    const HcBwPackedWeights& weights) {
  CHECK(is_valid(weights) && !weights.is_final);
  const torch::Device device = weights.w_down_packed.device();
  check_bf16_2d(embedding, device, weights.hidden_size, "embedding");
  const torch::DeviceGuard device_guard(device);
  torch::Tensor e_contig = embedding.contiguous();
  const int64_t m = e_contig.size(0);
  auto [y, u, j_new] = allocate_yuj(m, weights.hidden_size, e_contig.options());
  if (m == 0) {
    return {std::move(y), std::move(u), std::move(j_new)};
  }
  const int32_t dev_idx = static_cast<int32_t>(device.index());
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();
  int32_t rc = 0;
  if (m >= get_hybrid_cut(weights.hidden_size, SceneId::FIRST)) {
    rc = run_hybrid_prefill(stream,
                            device,
                            e_contig.data_ptr(),
                            nullptr,
                            nullptr,
                            weights,
                            y.data_ptr(),
                            u.data_ptr(),
                            j_new.data_ptr(),
                            m,
                            /*j_stride=*/0,
                            /*mode=*/4,
                            /*is_final=*/false);
  } else {
    TransientWorkspace ws =
        allocate_hc_bw_workspace(device, weights.rank, /*need_j=*/true);
    rc = hc_first_launch(reinterpret_cast<void*>(stream),
                         e_contig.data_ptr(),
                         weights.norm_w_f32.data_ptr(),
                         weights.w_down_packed.data_ptr(),
                         weights.w_inj_core.data_ptr(),
                         weights.w_up_packed.data_ptr(),
                         y.data_ptr(),
                         u.data_ptr(),
                         j_new.data_ptr(),
                         ws.ws_sumsq,
                         ws.ws_down,
                         ws.ws_j,
                         static_cast<int32_t>(m),
                         weights.hidden_size,
                         weights.rank);
  }
  CHECK_EQ(rc, 0) << "qwen4_hc_bw_first failed with rc=" << rc;
  return {std::move(y), std::move(u), std::move(j_new)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_hc_bw_draft_full(
    const torch::Tensor& hidden_states,
    const torch::Tensor& embedding,
    const HcBwDraftPackedWeights& weights) {
  CHECK(is_valid(weights));
  const int32_t hidden_size = weights.post.hidden_size;
  const int32_t rank = weights.post.rank;
  const torch::Device device = weights.post.w_down_packed.device();
  check_bf16_2d(hidden_states, device, hidden_size * 4, "hidden_states");
  check_bf16_2d(embedding, device, hidden_size, "embedding");
  CHECK_EQ(hidden_states.size(0), embedding.size(0));
  const torch::DeviceGuard device_guard(device);
  torch::Tensor s_contig = hidden_states.contiguous();
  torch::Tensor e_contig = embedding.contiguous();
  const int64_t m = e_contig.size(0);
  auto [y, u, j_new] = allocate_yuj(m, hidden_size, e_contig.options());
  if (m == 0) {
    return {std::move(y), std::move(u), std::move(j_new)};
  }

  const int32_t dev_idx = static_cast<int32_t>(device.index());
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();
  constexpr int64_t kMegaCut = 32;
  int32_t rc = 0;
  if (m <= kMegaCut) {
    TransientWorkspace ws =
        allocate_hc_bw_workspace(device, rank, /*need_j=*/true);
    rc = hc_draft_full_mega_decode_launch(reinterpret_cast<void*>(stream),
                                          s_contig.data_ptr(),
                                          e_contig.data_ptr(),
                                          weights.nh_scale_f32.data_ptr(),
                                          weights.ne_scale_f32.data_ptr(),
                                          weights.wh_packed.data_ptr(),
                                          weights.we_packed.data_ptr(),
                                          weights.post.norm_w_f32.data_ptr(),
                                          weights.post.w_down_packed.data_ptr(),
                                          weights.post.w_inj_core.data_ptr(),
                                          weights.post.w_up_packed.data_ptr(),
                                          y.data_ptr(),
                                          u.data_ptr(),
                                          j_new.data_ptr(),
                                          ws.ws_sumsq,
                                          ws.ws_down,
                                          ws.ws_j,
                                          static_cast<int32_t>(m),
                                          hidden_size,
                                          rank);
    CHECK_EQ(rc, 0) << "hc_draft_full_mega_decode_launch failed with rc=" << rc;
    return {std::move(y), std::move(u), std::move(j_new)};
  }

  cnnlHandle_t handle = torch_mlu::getCurrentHandle(dev_idx);
  const CnnlMmPlan* plan_wh = get_cnnl_mm_nt_plan(
      handle, dev_idx, 4 * m, hidden_size, hidden_size, /*out_bf16=*/true);
  const CnnlMmPlan* plan_we = get_cnnl_mm_nt_plan(
      handle, dev_idx, m, hidden_size, hidden_size, /*out_bf16=*/true);
  if (plan_wh != nullptr && plan_we != nullptr) {
    const int64_t s_bytes = 4 * m * hidden_size * 2;
    const int64_t e_bytes = m * hidden_size * 2;
    const int64_t off_en = (s_bytes + 63) & ~int64_t{63};
    const int64_t off_sf = (off_en + e_bytes + 63) & ~int64_t{63};
    const int64_t off_ef = (off_sf + s_bytes + 63) & ~int64_t{63};
    const int64_t off_ws = (off_ef + e_bytes + 63) & ~int64_t{63};
    const size_t max_ws = std::max(plan_wh->ws_size, plan_we->ws_size);
    const int64_t total_b = off_ws + static_cast<int64_t>(max_ws);
    torch::Tensor work = torch::empty(
        {total_b}, torch::TensorOptions().dtype(torch::kUInt8).device(device));
    auto* base = static_cast<uint8_t*>(work.data_ptr());
    void* s_norm_p = base;
    void* e_norm_p = base + off_en;
    void* s_fc_p = base + off_sf;
    void* e_fc_p = base + off_ef;
    void* ws_p = (max_ws > 0) ? (base + off_ws) : nullptr;
    rc = hc_draft_prefc_norm_dual_launch(reinterpret_cast<void*>(stream),
                                         s_contig.data_ptr(),
                                         e_contig.data_ptr(),
                                         weights.nh_scale_f32.data_ptr(),
                                         weights.ne_scale_f32.data_ptr(),
                                         s_norm_p,
                                         e_norm_p,
                                         static_cast<int32_t>(m),
                                         hidden_size);
    CHECK_EQ(rc, 0) << "hc_draft_prefc_norm_dual_launch failed with rc=" << rc;
    CHECK(exec_cnnl_mm_nt(
        handle, plan_wh, s_norm_p, weights.wh_t.data_ptr(), s_fc_p, ws_p));
    CHECK(exec_cnnl_mm_nt(
        handle, plan_we, e_norm_p, weights.we_t.data_ptr(), e_fc_p, ws_p));
    if (m >= get_hybrid_cut(hidden_size, SceneId::DRAFT_FULL)) {
      rc = run_hybrid_prefill(stream,
                              device,
                              s_fc_p,
                              e_fc_p,
                              nullptr,
                              weights.post,
                              y.data_ptr(),
                              u.data_ptr(),
                              j_new.data_ptr(),
                              m,
                              /*j_stride=*/0,
                              /*mode=*/2,
                              /*is_final=*/false);
    } else {
      TransientWorkspace ws =
          allocate_hc_bw_workspace(device, rank, /*need_j=*/true);
      rc = hc_draft_post_launch(reinterpret_cast<void*>(stream),
                                s_fc_p,
                                e_fc_p,
                                weights.post.norm_w_f32.data_ptr(),
                                weights.post.w_down_packed.data_ptr(),
                                weights.post.w_inj_core.data_ptr(),
                                weights.post.w_up_packed.data_ptr(),
                                y.data_ptr(),
                                u.data_ptr(),
                                j_new.data_ptr(),
                                ws.ws_sumsq,
                                ws.ws_down,
                                ws.ws_j,
                                static_cast<int32_t>(m),
                                hidden_size,
                                rank);
    }
    CHECK_EQ(rc, 0) << "qwen4_hc_bw_draft_full post failed with rc=" << rc;
    return {std::move(y), std::move(u), std::move(j_new)};
  }

  torch::Tensor s_norm = torch::empty({4 * m, hidden_size}, e_contig.options());
  torch::Tensor e_norm = torch::empty({m, hidden_size}, e_contig.options());
  rc = hc_draft_prefc_norm_dual_launch(reinterpret_cast<void*>(stream),
                                       s_contig.data_ptr(),
                                       e_contig.data_ptr(),
                                       weights.nh_scale_f32.data_ptr(),
                                       weights.ne_scale_f32.data_ptr(),
                                       s_norm.data_ptr(),
                                       e_norm.data_ptr(),
                                       static_cast<int32_t>(m),
                                       hidden_size);
  CHECK_EQ(rc, 0) << "hc_draft_prefc_norm_dual_launch failed with rc=" << rc;
  torch::Tensor s_fc = torch::mm(s_norm, weights.wh_t);
  torch::Tensor e_fc = torch::mm(e_norm, weights.we_t);
  if (m >= get_hybrid_cut(hidden_size, SceneId::DRAFT_FULL)) {
    rc = run_hybrid_prefill(stream,
                            device,
                            s_fc.data_ptr(),
                            e_fc.data_ptr(),
                            nullptr,
                            weights.post,
                            y.data_ptr(),
                            u.data_ptr(),
                            j_new.data_ptr(),
                            m,
                            /*j_stride=*/0,
                            /*mode=*/2,
                            /*is_final=*/false);
  } else {
    TransientWorkspace ws =
        allocate_hc_bw_workspace(device, rank, /*need_j=*/true);
    rc = hc_draft_post_launch(reinterpret_cast<void*>(stream),
                              s_fc.data_ptr(),
                              e_fc.data_ptr(),
                              weights.post.norm_w_f32.data_ptr(),
                              weights.post.w_down_packed.data_ptr(),
                              weights.post.w_inj_core.data_ptr(),
                              weights.post.w_up_packed.data_ptr(),
                              y.data_ptr(),
                              u.data_ptr(),
                              j_new.data_ptr(),
                              ws.ws_sumsq,
                              ws.ws_down,
                              ws.ws_j,
                              static_cast<int32_t>(m),
                              hidden_size,
                              rank);
  }
  CHECK_EQ(rc, 0) << "qwen4_hc_bw_draft_full fallback failed with rc=" << rc;
  return {std::move(y), std::move(u), std::move(j_new)};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> qwen4_hc_bw_regular(
    const torch::Tensor& residual,
    const torch::Tensor& sublayer,
    const torch::Tensor& prev_inject,
    const HcBwPackedWeights& weights) {
  CHECK(is_valid(weights) && !weights.is_final);
  const torch::Device device = weights.w_down_packed.device();
  check_bf16_2d(residual, device, weights.hidden_size * 4, "residual");
  check_bf16_2d(sublayer, device, weights.hidden_size, "sublayer");
  check_bf16_2d(prev_inject, device, /*expected_cols=*/4, "prev_inject");
  const int64_t m = residual.size(0);
  CHECK_EQ(sublayer.size(0), m);
  CHECK_EQ(prev_inject.size(0), m);
  const torch::DeviceGuard device_guard(device);
  torch::Tensor x_contig = residual.contiguous();
  torch::Tensor b_contig = sublayer.contiguous();
  torch::Tensor j_contig =
      prev_inject.stride(1) == 1 ? prev_inject : prev_inject.contiguous();
  const int32_t j_stride = static_cast<int32_t>(j_contig.stride(0));
  auto [y, u, j_new] = allocate_yuj(m, weights.hidden_size, x_contig.options());
  if (m == 0) {
    return {std::move(y), std::move(u), std::move(j_new)};
  }
  const int32_t dev_idx = static_cast<int32_t>(device.index());
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();
  int32_t rc = 0;
  if (m >= get_hybrid_cut(weights.hidden_size, SceneId::REGULAR)) {
    rc = run_hybrid_prefill(stream,
                            device,
                            x_contig.data_ptr(),
                            b_contig.data_ptr(),
                            j_contig.data_ptr(),
                            weights,
                            y.data_ptr(),
                            u.data_ptr(),
                            j_new.data_ptr(),
                            m,
                            j_stride,
                            /*mode=*/0,
                            /*is_final=*/false);
  } else {
    TransientWorkspace ws =
        allocate_hc_bw_workspace(device, weights.rank, /*need_j=*/true);
    rc = hc_regular_launch(reinterpret_cast<void*>(stream),
                           x_contig.data_ptr(),
                           b_contig.data_ptr(),
                           j_contig.data_ptr(),
                           weights.norm_w_f32.data_ptr(),
                           weights.w_down_packed.data_ptr(),
                           weights.w_inj_core.data_ptr(),
                           weights.w_up_packed.data_ptr(),
                           y.data_ptr(),
                           u.data_ptr(),
                           j_new.data_ptr(),
                           ws.ws_sumsq,
                           ws.ws_down,
                           ws.ws_j,
                           static_cast<int32_t>(m),
                           weights.hidden_size,
                           weights.rank,
                           j_stride);
  }
  CHECK_EQ(rc, 0) << "qwen4_hc_bw_regular failed with rc=" << rc;
  return {std::move(y), std::move(u), std::move(j_new)};
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_hc_bw_ready(
    const torch::Tensor& residual,
    const HcBwPackedWeights& weights) {
  CHECK(is_valid(weights) && !weights.is_final);
  const torch::Device device = weights.w_down_packed.device();
  check_bf16_2d(residual, device, weights.hidden_size * 4, "residual");
  const torch::DeviceGuard device_guard(device);
  torch::Tensor x_contig = residual.contiguous();
  const int64_t m = x_contig.size(0);
  const int64_t n_u = m * weights.hidden_size;
  const int64_t off_j = (n_u + 31) & ~int64_t{31};
  torch::Tensor buf = torch::empty({off_j + m * 4}, x_contig.options());
  torch::Tensor u =
      buf.narrow(/*dim=*/0, /*start=*/0, n_u).view({m, weights.hidden_size});
  torch::Tensor j_new =
      buf.narrow(/*dim=*/0, /*start=*/off_j, m * 4).view({m, 4});
  if (m == 0) {
    return {std::move(u), std::move(j_new)};
  }
  const int32_t dev_idx = static_cast<int32_t>(device.index());
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();
  int32_t rc = 0;
  if (m >= get_hybrid_cut(weights.hidden_size, SceneId::READY)) {
    rc = run_hybrid_prefill(stream,
                            device,
                            x_contig.data_ptr(),
                            nullptr,
                            nullptr,
                            weights,
                            nullptr,
                            u.data_ptr(),
                            j_new.data_ptr(),
                            m,
                            /*j_stride=*/0,
                            /*mode=*/3,
                            /*is_final=*/false);
  } else {
    TransientWorkspace ws =
        allocate_hc_bw_workspace(device, weights.rank, /*need_j=*/true);
    rc = hc_ready_launch(reinterpret_cast<void*>(stream),
                         x_contig.data_ptr(),
                         weights.norm_w_f32.data_ptr(),
                         weights.w_down_packed.data_ptr(),
                         weights.w_inj_core.data_ptr(),
                         weights.w_up_packed.data_ptr(),
                         u.data_ptr(),
                         j_new.data_ptr(),
                         ws.ws_sumsq,
                         ws.ws_down,
                         ws.ws_j,
                         static_cast<int32_t>(m),
                         weights.hidden_size,
                         weights.rank);
  }
  CHECK_EQ(rc, 0) << "qwen4_hc_bw_ready failed with rc=" << rc;
  return {std::move(u), std::move(j_new)};
}

torch::Tensor qwen4_hc_bw_combine_only(const torch::Tensor& residual,
                                       const torch::Tensor& sublayer,
                                       const torch::Tensor& prev_inject) {
  CHECK(residual.defined() && residual.dim() == 2 &&
        residual.device().is_privateuseone());
  const torch::Device device = residual.device();
  const int64_t width4 = residual.size(1);
  CHECK_EQ(width4 % 4, 0);
  const int32_t hidden_size = static_cast<int32_t>(width4 / 4);
  check_bf16_2d(residual, device, width4, "residual");
  check_bf16_2d(sublayer, device, hidden_size, "sublayer");
  check_bf16_2d(prev_inject, device, /*expected_cols=*/4, "prev_inject");
  const int64_t m = residual.size(0);
  CHECK_EQ(sublayer.size(0), m);
  CHECK_EQ(prev_inject.size(0), m);
  const torch::DeviceGuard device_guard(device);
  torch::Tensor x_in =
      residual.stride(1) == 1 ? residual : residual.contiguous();
  torch::Tensor b_in =
      sublayer.stride(1) == 1 ? sublayer : sublayer.contiguous();
  torch::Tensor j_in =
      prev_inject.stride(1) == 1 ? prev_inject : prev_inject.contiguous();
  torch::Tensor y = torch::empty({m, width4}, x_in.options());
  if (m == 0) {
    return y;
  }
  const int32_t dev_idx = static_cast<int32_t>(device.index());
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();
  const int32_t rc =
      hc_combine_only_launch(reinterpret_cast<void*>(stream),
                             x_in.data_ptr(),
                             b_in.data_ptr(),
                             j_in.data_ptr(),
                             y.data_ptr(),
                             static_cast<int32_t>(m),
                             hidden_size,
                             static_cast<int32_t>(x_in.stride(0)),
                             static_cast<int32_t>(b_in.stride(0)),
                             static_cast<int32_t>(j_in.stride(0)));
  CHECK_EQ(rc, 0) << "qwen4_hc_bw_combine_only failed with rc=" << rc;
  return y;
}

std::tuple<torch::Tensor, torch::Tensor> qwen4_hc_bw_final(
    const torch::Tensor& residual,
    const torch::Tensor& sublayer,
    const torch::Tensor& prev_inject,
    const HcBwPackedWeights& weights) {
  CHECK(is_valid(weights) && weights.is_final);
  const torch::Device device = weights.w_down_packed.device();
  const int64_t width4 = static_cast<int64_t>(weights.hidden_size) * 4;
  check_bf16_2d(residual, device, width4, "residual");
  check_bf16_2d(sublayer, device, weights.hidden_size, "sublayer");
  check_bf16_2d(prev_inject, device, /*expected_cols=*/4, "prev_inject");
  const int64_t m = residual.size(0);
  CHECK_EQ(sublayer.size(0), m);
  CHECK_EQ(prev_inject.size(0), m);
  const torch::DeviceGuard device_guard(device);
  torch::Tensor x_contig = residual.contiguous();
  torch::Tensor b_contig = sublayer.contiguous();
  torch::Tensor j_contig =
      prev_inject.stride(1) == 1 ? prev_inject : prev_inject.contiguous();
  const int64_t n_y = m * width4;
  const int64_t off_u = (n_y + 31) & ~int64_t{31};
  torch::Tensor buf =
      torch::empty({off_u + m * weights.hidden_size}, x_contig.options());
  torch::Tensor y = buf.narrow(/*dim=*/0, /*start=*/0, n_y).view({m, width4});
  torch::Tensor u =
      buf.narrow(/*dim=*/0, /*start=*/off_u, m * weights.hidden_size)
          .view({m, weights.hidden_size});
  if (m == 0) {
    return {std::move(y), std::move(u)};
  }
  const int32_t dev_idx = static_cast<int32_t>(device.index());
  const int32_t j_stride = static_cast<int32_t>(j_contig.stride(0));
  cnrtQueue_t stream = torch_mlu::getCurrentMLUStream(dev_idx).stream();
  int32_t rc = 0;
  if (m >= get_hybrid_cut(weights.hidden_size, SceneId::MAIN_FINAL)) {
    rc = run_hybrid_prefill(stream,
                            device,
                            x_contig.data_ptr(),
                            b_contig.data_ptr(),
                            j_contig.data_ptr(),
                            weights,
                            y.data_ptr(),
                            u.data_ptr(),
                            nullptr,
                            m,
                            j_stride,
                            /*mode=*/0,
                            /*is_final=*/true);
  } else {
    TransientWorkspace ws =
        allocate_hc_bw_workspace(device, weights.rank, /*need_j=*/false);
    rc = hc_final_launch(reinterpret_cast<void*>(stream),
                         x_contig.data_ptr(),
                         b_contig.data_ptr(),
                         j_contig.data_ptr(),
                         weights.norm_w_f32.data_ptr(),
                         weights.w_down_packed.data_ptr(),
                         weights.w_up_packed.data_ptr(),
                         y.data_ptr(),
                         u.data_ptr(),
                         ws.ws_sumsq,
                         ws.ws_down,
                         static_cast<int32_t>(m),
                         weights.hidden_size,
                         weights.rank,
                         j_stride,
                         /*packed=*/0);
  }
  CHECK_EQ(rc, 0) << "qwen4_hc_bw_final failed with rc=" << rc;
  return {std::move(y), std::move(u)};
}

}  // namespace xllm::kernel::mlu::bangc
