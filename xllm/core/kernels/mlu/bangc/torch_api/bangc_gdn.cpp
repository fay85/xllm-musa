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

#include "kernels/mlu/bangc/include/bangc_gdn.h"

#include <cnnl.h>
#include <cnrt.h>
#include <framework/core/MLUStream.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "kernels/mlu/bangc/include/w8a8_linear.h"
#include "kernels/mlu/bangc/src/gdn/gdn_mm_select.h"
#include "kernels/mlu/bangc/src/gdn/launch.h"
#include "kernels/mlu/bangc/torch_api/tensor_checks.h"

namespace xllm::kernel::mlu::bangc {
namespace {

constexpr int64_t kHeadDim = 128;
constexpr int64_t kMaxValueHeads = 128;
constexpr int32_t kMaxPinnedStarts = 4096;
constexpr int64_t kFlatScratchBytes = 64LL * 1024LL * 1024LL;
constexpr int64_t kMatMulWsBytes = 16LL * 1024LL * 1024LL;
constexpr int64_t kCachedOnesElems = 4096;

inline size_t align256(size_t value) { return (value + 255ULL) & ~255ULL; }

inline const void* tensor_ptr_or_null(const torch::Tensor& tensor) {
  return tensor.defined() ? tensor.const_data_ptr() : nullptr;
}

inline bool is_queue_capturing(cnrtQueue_t queue) {
  cnrtQueueCaptureStatus_t status = cnrtQueueCaptureStatusNone;
  return (cnrtQueueIsCapturing(queue, &status) == cnrtSuccess) &&
         (status != cnrtQueueCaptureStatusNone);
}

int32_t pick_k_blk(int32_t hidden_size) {
  if (hidden_size <= 0 || (hidden_size % 64 != 0)) {
    return 0;
  }
  if (hidden_size <= 2048) {
    return hidden_size;
  }
  if ((hidden_size / 2) <= 2048 && (hidden_size % 128 == 0)) {
    return hidden_size / 2;
  }
  if (hidden_size % 1280 == 0) {
    return 1280;
  }
  constexpr std::array<int32_t, 8> kCandidates = {
      1024, 768, 640, 512, 384, 256, 128, 64};
  for (int32_t cand : kCandidates) {
    if (hidden_size % cand == 0) {
      return cand;
    }
  }
  return 0;
}

torch::Tensor pack_w_ba_wram(const torch::Tensor& w_ba) {
  const int64_t n_ba = w_ba.size(0);
  const int64_t hidden_size = w_ba.size(1);
  if (w_ba.scalar_type() != torch::kBFloat16 || hidden_size <= 0 ||
      (hidden_size % 64 != 0)) {
    return torch::Tensor();
  }
  const torch::TensorOptions opts = w_ba.options();
  if (n_ba == 96 && hidden_size == 2560) {
    const int64_t half_d = hidden_size / 2;
    torch::Tensor w_a = w_ba.narrow(/*dim=*/0, /*start=*/0, /*length=*/64)
                            .reshape({16, 4 * hidden_size});
    torch::Tensor w_b_tail =
        w_ba.narrow(/*dim=*/0, /*start=*/64, /*length=*/32);
    torch::Tensor w_b =
        torch::cat({w_b_tail.narrow(/*dim=*/1, /*start=*/0, /*length=*/half_d),
                    w_b_tail.narrow(
                        /*dim=*/1, /*start=*/half_d, /*length=*/half_d)},
                   /*dim=*/0)
            .reshape({16, 4 * half_d});
    return torch::cat({w_a, w_b}, /*dim=*/1).contiguous();
  }
  if (n_ba <= 64 && (64 * hidden_size * 2 <= 480 * 1024)) {
    if (n_ba == 64) {
      return w_ba.contiguous();
    }
    torch::Tensor out = torch::zeros({64, hidden_size}, opts);
    out.narrow(/*dim=*/0, /*start=*/0, /*length=*/n_ba).copy_(w_ba);
    return out;
  }
  if (n_ba <= 96 && hidden_size > 2560 && hidden_size <= 7168 &&
      (hidden_size % 256 == 0)) {
    const int64_t half_d = hidden_size / 2;
    if (n_ba <= 32) {
      torch::Tensor pad = torch::zeros({32, hidden_size}, opts);
      pad.narrow(/*dim=*/0, /*start=*/0, /*length=*/n_ba).copy_(w_ba);
      return torch::cat({pad.narrow(/*dim=*/1, /*start=*/0, /*length=*/half_d),
                         pad.narrow(
                             /*dim=*/1, /*start=*/half_d, /*length=*/half_d)},
                        /*dim=*/0)
          .contiguous();
    }
    const int64_t n_pad = (n_ba <= 64) ? 64 : 96;
    torch::Tensor pad = torch::zeros({n_pad, hidden_size}, opts);
    pad.narrow(/*dim=*/0, /*start=*/0, /*length=*/n_ba).copy_(w_ba);
    torch::Tensor top = pad.narrow(/*dim=*/0, /*start=*/0, /*length=*/64);
    torch::Tensor s0 = top.narrow(/*dim=*/1, /*start=*/0, /*length=*/half_d);
    torch::Tensor s1 =
        top.narrow(/*dim=*/1, /*start=*/half_d, /*length=*/half_d);
    if (n_ba <= 64) {
      return torch::stack({s0, s1}, /*dim=*/0).contiguous();
    }
    torch::Tensor bot = pad.narrow(/*dim=*/0, /*start=*/64, /*length=*/32);
    torch::Tensor s2 =
        torch::cat({bot.narrow(/*dim=*/1, /*start=*/0, /*length=*/half_d),
                    bot.narrow(/*dim=*/1, /*start=*/half_d, /*length=*/half_d)},
                   /*dim=*/0);
    return torch::stack({s0, s1, s2}, /*dim=*/0).contiguous();
  }
  return torch::Tensor();
}

class MatMulKey final {
 public:
  int32_t dev;
  int32_t m;
  int32_t n;
  int32_t k;
  int32_t has_t0;
  bool operator==(const MatMulKey& other) const {
    return dev == other.dev && m == other.m && n == other.n && k == other.k &&
           has_t0 == other.has_t0;
  }
};

class MatMulKeyHash final {
 public:
  size_t operator()(const MatMulKey& key) const {
    uint64_t h =
        static_cast<uint64_t>(static_cast<uint32_t>(key.m)) * 2654435761ULL;
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.n)) * 2246822519ULL +
         0x9e3779b9ULL + (h << 6) + (h >> 2);
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(key.k)) * 3266489917ULL +
         0x9e3779b9ULL + (h << 6) + (h >> 2);
    const uint32_t tag =
        static_cast<uint32_t>((key.dev << 1) | (key.has_t0 & 1));
    h ^= static_cast<uint64_t>(tag) * 668265263ULL;
    return static_cast<size_t>(h);
  }
};

struct MatMulPlan {
  bool is_ex = false;
  int32_t transb = 1;
  cnnlTensorDescriptor_t a_desc = nullptr;
  cnnlTensorDescriptor_t b_desc = nullptr;
  cnnlTensorDescriptor_t c_desc = nullptr;
  cnnlMatMulDescriptor_t mm_desc = nullptr;
  cnnlMatMulAlgo_t algo = nullptr;
  cnnlMatMulExDescriptor_t ex_desc = nullptr;
  cnnlMatMulExAlgo_t ex_algo = nullptr;
  size_t ws_size = 0;
  bool valid = false;
};

struct CnnlDevCtx {
  std::mutex mu;
  cnnlHandle_t handle = nullptr;
  cnrtQueue_t copy_queue = nullptr;
  cnrtNotifier_t starts_evt = nullptr;
  int32_t* h_starts_pinned = nullptr;
  torch::Tensor flat_scratch;
  torch::Tensor mm_ws;
  torch::Tensor ones_i32;
  torch::Tensor ones_bool;
  std::unordered_map<MatMulKey, MatMulPlan, MatMulKeyHash> plans;
};

CnnlDevCtx& get_cnnl_ctx(int32_t dev_id, cnrtQueue_t queue) {
  thread_local cnrtQueue_t tls_queue = nullptr;
  thread_local CnnlDevCtx* tls_ctx = nullptr;
  if (tls_ctx != nullptr && tls_queue == queue) {
    return *tls_ctx;
  }
  static std::mutex ctx_map_mu;
  static std::unordered_map<cnrtQueue_t, std::unique_ptr<CnnlDevCtx>> ctx_map;
  std::lock_guard<std::mutex> lock(ctx_map_mu);
  std::unique_ptr<CnnlDevCtx>& slot = ctx_map[queue];
  if (!slot) {
    slot = std::make_unique<CnnlDevCtx>();
    CHECK_EQ(cnrtSetDevice(static_cast<int>(dev_id)), cnrtSuccess);
    CHECK_EQ(cnnlCreate(&slot->handle), CNNL_STATUS_SUCCESS);
    CHECK_EQ(cnnlSetQueue(slot->handle, queue), CNNL_STATUS_SUCCESS);
  }
  tls_queue = queue;
  tls_ctx = slot.get();
  return *tls_ctx;
}

void ensure_dev_buffers(CnnlDevCtx& ctx,
                        const torch::Device& device,
                        bool capturing) {
  if (ctx.flat_scratch.defined() || capturing) {
    return;
  }
  std::lock_guard<std::mutex> lock(ctx.mu);
  if (ctx.flat_scratch.defined()) {
    return;
  }
  const torch::TensorOptions u8_opts =
      torch::TensorOptions().dtype(torch::kUInt8).device(device);
  ctx.flat_scratch = torch::empty({kFlatScratchBytes}, u8_opts);
  ctx.mm_ws = torch::empty({kMatMulWsBytes}, u8_opts);
  ctx.ones_i32 =
      torch::ones({kCachedOnesElems},
                  torch::TensorOptions().dtype(torch::kInt32).device(device));
  ctx.ones_bool =
      torch::ones({kCachedOnesElems},
                  torch::TensorOptions().dtype(torch::kBool).device(device));
}

void ensure_copy_ctx(CnnlDevCtx& ctx, int32_t dev_id) {
  if (ctx.copy_queue != nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(ctx.mu);
  if (ctx.copy_queue != nullptr) {
    return;
  }
  CHECK_EQ(cnrtSetDevice(static_cast<int>(dev_id)), cnrtSuccess);
  CHECK_EQ(cnrtQueueCreate(&ctx.copy_queue), cnrtSuccess);
  CHECK_EQ(cnrtNotifierCreateWithFlags(&ctx.starts_evt,
                                       CNRT_NOTIFIER_DISABLE_TIMING),
           cnrtSuccess);
  CHECK_EQ(
      cnrtHostMalloc(reinterpret_cast<void**>(&ctx.h_starts_pinned),
                     static_cast<size_t>(kMaxPinnedStarts) * sizeof(int32_t)),
      cnrtSuccess);
}

bool init_plan_from_spec(CnnlDevCtx& ctx,
                         int32_t m,
                         int32_t n,
                         int32_t k,
                         const gdn_mm::MatMulSpec& spec,
                         size_t max_ws_bytes,
                         MatMulPlan& plan) {
  plan = MatMulPlan{};
  plan.is_ex = spec.is_ex;
  plan.transb = spec.transb;
  int dims_a[2] = {static_cast<int>(m), static_cast<int>(k)};
  int dims_b[2] = {spec.transb ? static_cast<int>(n) : static_cast<int>(k),
                   spec.transb ? static_cast<int>(k) : static_cast<int>(n)};
  int dims_c[2] = {static_cast<int>(m), static_cast<int>(n)};

  if (cnnlCreateTensorDescriptor(&plan.a_desc) != CNNL_STATUS_SUCCESS ||
      cnnlCreateTensorDescriptor(&plan.b_desc) != CNNL_STATUS_SUCCESS ||
      cnnlCreateTensorDescriptor(&plan.c_desc) != CNNL_STATUS_SUCCESS) {
    return false;
  }
  cnnlSetTensorDescriptor(
      plan.a_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_BFLOAT16, 2, dims_a);
  cnnlSetTensorDescriptor(
      plan.b_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_BFLOAT16, 2, dims_b);
  cnnlSetTensorDescriptor(
      plan.c_desc, CNNL_LAYOUT_ARRAY, CNNL_DTYPE_BFLOAT16, 2, dims_c);

  cnnlDataType_t compute_type = CNNL_DTYPE_FLOAT;

  if (!spec.is_ex) {
    int32_t transa = 0;
    int32_t transb = spec.transb;
    int32_t use_beta = 0;
    if (cnnlCreateMatMulDescriptor(&plan.mm_desc) != CNNL_STATUS_SUCCESS ||
        cnnlCreateMatMulAlgo(&plan.algo) != CNNL_STATUS_SUCCESS) {
      return false;
    }
    cnnlSetMatMulDescAttr(plan.mm_desc,
                          CNNL_MATMUL_DESC_COMPUTE_TYPE,
                          &compute_type,
                          sizeof(compute_type));
    cnnlSetMatMulDescAttr(
        plan.mm_desc, CNNL_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cnnlSetMatMulDescAttr(
        plan.mm_desc, CNNL_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    cnnlSetMatMulDescAttr(
        plan.mm_desc, CNNL_MATMUL_USE_BETA, &use_beta, sizeof(use_beta));

    if (spec.algo_id >= 0) {
      const cnnlStatus_t st =
          cnnlInitialMatMulAlgo(ctx.handle,
                                plan.mm_desc,
                                plan.a_desc,
                                plan.b_desc,
                                plan.c_desc,
                                plan.c_desc,
                                CNNL_MATMUL_ALGO_INIT_LIMITED_BY_ALGO_ID,
                                spec.algo_id,
                                plan.algo,
                                &plan.ws_size);
      if (st == CNNL_STATUS_SUCCESS && plan.ws_size <= max_ws_bytes) {
        plan.valid = true;
        return true;
      }
    } else {
      cnnlMatMulHeuristicResult_t hres = nullptr;
      cnnlCreateMatMulHeuristicResult(&hres);
      int ret_cnt = 0;
      const cnnlStatus_t st = cnnlGetMatMulAlgoHeuristic(ctx.handle,
                                                         plan.mm_desc,
                                                         plan.a_desc,
                                                         plan.b_desc,
                                                         plan.c_desc,
                                                         plan.c_desc,
                                                         nullptr,
                                                         1,
                                                         &hres,
                                                         &ret_cnt);
      if (st == CNNL_STATUS_SUCCESS && ret_cnt > 0) {
        cnnlGetMatMulHeuristicResult(hres, plan.algo, &plan.ws_size);
        if (plan.ws_size <= max_ws_bytes) {
          plan.valid = true;
        }
      }
      if (hres != nullptr) {
        cnnlDestroyMatMulHeuristicResult(hres);
      }
      if (plan.valid) {
        return true;
      }
    }
    return false;
  }

  if (cnnlCreateMatMulExDescriptor(&plan.ex_desc) != CNNL_STATUS_SUCCESS ||
      cnnlCreateMatMulExAlgo(&plan.ex_algo) != CNNL_STATUS_SUCCESS) {
    return false;
  }
  cnnlSetMatMulExDescAttrBase(plan.ex_desc,
                              CNNL_MATMUL_OP_N,
                              spec.transb ? CNNL_MATMUL_OP_T : CNNL_MATMUL_OP_N,
                              false,
                              CNNL_MATMUL_EPI_NONE);
  cnnlSetMatMulExDescAttr(plan.ex_desc,
                          CNNL_MATMUL_EX_DESC_COMPUTE_TYPE,
                          &compute_type,
                          sizeof(compute_type));
  cnnlSetMatMulExDescAttr(plan.ex_desc,
                          CNNL_MATMUL_EX_PREF_MAX_WORKSPACE_BYTES,
                          &max_ws_bytes,
                          sizeof(max_ws_bytes));

  if (spec.bm > 0) {
    const cnnlStatus_t st = cnnlSetMatMulExAlgo(ctx.handle,
                                                plan.ex_desc,
                                                plan.a_desc,
                                                plan.b_desc,
                                                plan.c_desc,
                                                plan.c_desc,
                                                spec.bm,
                                                spec.bn,
                                                spec.bk,
                                                spec.wsch,
                                                spec.sk,
                                                plan.ex_algo,
                                                &plan.ws_size);
    if (st == CNNL_STATUS_SUCCESS && plan.ws_size <= max_ws_bytes) {
      if (spec.swz > 0) {
        const cnnlGemmRasterOrder_t ro = (spec.dir == 1)
                                             ? CNNL_GEMM_RASTER_ALONG_M
                                             : CNNL_GEMM_RASTER_ALONG_N;
        if (cnnlSetMatMulExAlgoSwizzle(
                ctx.handle, spec.swz, ro, plan.ex_algo) !=
            CNNL_STATUS_SUCCESS) {
          return false;
        }
      }
      plan.valid = true;
      return true;
    }
  } else if (spec.algo_id >= 0) {
    const cnnlStatus_t st =
        cnnlInitialMatMulExAlgo(ctx.handle,
                                plan.ex_desc,
                                plan.a_desc,
                                plan.b_desc,
                                plan.c_desc,
                                plan.c_desc,
                                CNNL_MATMUL_ALGO_INIT_LIMITED_BY_ALGO_ID,
                                spec.algo_id,
                                plan.ex_algo,
                                &plan.ws_size);
    if (st == CNNL_STATUS_SUCCESS && plan.ws_size <= max_ws_bytes) {
      plan.valid = true;
      return true;
    }
  }
  return false;
}

void destroy_mm_plan(MatMulPlan& plan) {
  if (plan.algo != nullptr) {
    cnnlDestroyMatMulAlgo(plan.algo);
    plan.algo = nullptr;
  }
  if (plan.mm_desc != nullptr) {
    cnnlDestroyMatMulDescriptor(plan.mm_desc);
    plan.mm_desc = nullptr;
  }
  if (plan.ex_algo != nullptr) {
    cnnlDestroyMatMulExAlgo(plan.ex_algo);
    plan.ex_algo = nullptr;
  }
  if (plan.ex_desc != nullptr) {
    cnnlDestroyMatMulExDescriptor(plan.ex_desc);
    plan.ex_desc = nullptr;
  }
  if (plan.a_desc != nullptr) {
    cnnlDestroyTensorDescriptor(plan.a_desc);
    plan.a_desc = nullptr;
  }
  if (plan.b_desc != nullptr) {
    cnnlDestroyTensorDescriptor(plan.b_desc);
    plan.b_desc = nullptr;
  }
  if (plan.c_desc != nullptr) {
    cnnlDestroyTensorDescriptor(plan.c_desc);
    plan.c_desc = nullptr;
  }
  plan.valid = false;
}

const MatMulPlan* get_or_create_mm_plan(CnnlDevCtx& ctx,
                                        int32_t dev_id,
                                        int32_t m,
                                        int32_t n,
                                        int32_t k,
                                        bool has_t0,
                                        size_t max_ws_bytes) {
  const MatMulKey key{dev_id, m, n, k, has_t0 ? 1 : 0};
  std::lock_guard<std::mutex> lock(ctx.mu);
  auto it = ctx.plans.find(key);
  if (it != ctx.plans.end()) {
    return it->second.valid ? &it->second : nullptr;
  }
  MatMulPlan plan;
  const gdn_mm::MatMulSpec spec = gdn_mm::select_mm_spec(m, n, k, has_t0);
  if (!init_plan_from_spec(ctx, m, n, k, spec, max_ws_bytes, plan)) {
    destroy_mm_plan(plan);
    gdn_mm::MatMulSpec fallback;
    fallback.is_ex = false;
    fallback.transb = 1;
    fallback.algo_id = -1;
    if (!init_plan_from_spec(ctx, m, n, k, fallback, max_ws_bytes, plan)) {
      destroy_mm_plan(plan);
    }
  }
  auto res = ctx.plans.emplace(key, plan);
  return res.first->second.valid ? &res.first->second : nullptr;
}

inline void exec_mm_plan(CnnlDevCtx& ctx,
                         const MatMulPlan* plan,
                         const void* a_ptr,
                         const void* w_nk,
                         const void* w_kn,
                         void* c_ptr,
                         void* mm_ws_ptr) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  const void* b_ptr = plan->transb ? w_nk : w_kn;
  void* ws = (plan->ws_size > 0) ? mm_ws_ptr : nullptr;
  if (!plan->is_ex) {
    CHECK_EQ(cnnlMatMul_v2(ctx.handle,
                           plan->mm_desc,
                           plan->algo,
                           &alpha,
                           plan->a_desc,
                           a_ptr,
                           plan->b_desc,
                           b_ptr,
                           &beta,
                           plan->c_desc,
                           c_ptr,
                           ws,
                           plan->ws_size,
                           plan->c_desc,
                           c_ptr),
             CNNL_STATUS_SUCCESS);
  } else {
    CHECK_EQ(cnnlMatMulEx_v2(ctx.handle,
                             plan->ex_desc,
                             plan->ex_algo,
                             &alpha,
                             plan->a_desc,
                             a_ptr,
                             plan->b_desc,
                             b_ptr,
                             &beta,
                             plan->c_desc,
                             c_ptr,
                             ws,
                             plan->ws_size,
                             plan->c_desc,
                             c_ptr),
             CNNL_STATUS_SUCCESS);
  }
}

void check_ssm_cache_shape(const torch::Tensor& ssm_cache, int64_t hv) {
  TORCH_CHECK(
      ssm_cache.dim() == 4,
      "BangC GDN expects 4D ssm_cache [num_slots, hv, 128, 128], got dim=",
      ssm_cache.dim());
  TORCH_CHECK(ssm_cache.size(1) == hv,
              "BangC GDN ssm_cache value_heads mismatch: got ",
              ssm_cache.size(1),
              ", expected ",
              hv);
  TORCH_CHECK(ssm_cache.size(2) == kHeadDim,
              "BangC GDN ssm_cache head_v_dim mismatch: got ",
              ssm_cache.size(2),
              ", expected ",
              kHeadDim);
  TORCH_CHECK(ssm_cache.size(3) == kHeadDim,
              "BangC GDN ssm_cache head_k_dim mismatch: got ",
              ssm_cache.size(3),
              ", expected ",
              kHeadDim);
}

void check_index_tensor(const torch::Tensor& tensor,
                        const torch::Device& device,
                        int64_t rank,
                        const char* name) {
  TORCH_CHECK(tensor.dim() == rank, "BangC GDN expects ", rank, "D ", name);
  TORCH_CHECK(
      tensor.device() == device && (tensor.scalar_type() == torch::kInt32 ||
                                    tensor.scalar_type() == torch::kInt64),
      "BangC GDN expects int32 or int64 ",
      name,
      " on ",
      device);
}

void check_index_vector(const torch::Tensor& tensor,
                        const torch::Device& device,
                        int64_t length,
                        const char* name) {
  check_index_tensor(tensor, device, /*rank=*/1, name);
  TORCH_CHECK(tensor.size(0) == length,
              "BangC GDN ",
              name,
              " length mismatch: expected ",
              length);
}

bool try_compute_n_lead_from_cpu(const std::optional<torch::Tensor>& starts_cpu,
                                 int32_t batch_size,
                                 int32_t& n_lead_out) {
  if (!starts_cpu.has_value() || !starts_cpu->defined()) {
    return false;
  }
  const torch::Tensor& tensor = *starts_cpu;
  if (!tensor.device().is_cpu() ||
      tensor.numel() < static_cast<int64_t>(batch_size) + 1) {
    return false;
  }
  torch::Tensor contig = tensor.is_contiguous() ? tensor : tensor.contiguous();
  int32_t n_lead = 0;
  if (contig.scalar_type() == torch::kInt32) {
    const int32_t* p = contig.const_data_ptr<int32_t>();
    while (n_lead < batch_size && (p[n_lead + 1] - p[n_lead]) == 1) {
      ++n_lead;
    }
    n_lead_out = n_lead;
    return true;
  }
  if (contig.scalar_type() == torch::kInt64) {
    const int64_t* p = contig.const_data_ptr<int64_t>();
    while (n_lead < batch_size && (p[n_lead + 1] - p[n_lead]) == 1) {
      ++n_lead;
    }
    n_lead_out = n_lead;
    return true;
  }
  return false;
}

void run_prefill_592_seg(cnrtQueue_t queue,
                         const torch::Device& device,
                         void* y_ptr,
                         const void* qkv_ptr,
                         int64_t qkv_stride,
                         const void* z_ptr,
                         int64_t z_stride,
                         const void* b_ptr,
                         int64_t b_stride,
                         const void* a_ptr,
                         int64_t a_stride,
                         const int32_t* starts_ptr,
                         const int64_t* conv_indices_ptr,
                         const int64_t* slots_ptr,
                         int64_t slots_stride0,
                         const int32_t* accepted_ptr,
                         const bool* initial_ptr,
                         void* conv_cache_ptr,
                         int64_t conv_stride0,
                         float* state_cache_ptr,
                         int32_t num_slots,
                         int64_t state_stride0,
                         const GdnCommWeights& w,
                         int32_t b_seg,
                         int32_t t_seg,
                         int32_t t_offset,
                         uint8_t* scratch_rem_ptr,
                         size_t scratch_rem_bytes) {
  const int32_t hk = w.key_heads;
  const int32_t hv = w.value_heads;
  const int32_t conv_ch = w.conv_channels;

  const bool ba_already_contig = (b_stride == static_cast<int64_t>(hv) &&
                                  a_stride == static_cast<int64_t>(hv));
  const size_t p_sz = align256(static_cast<size_t>(t_seg) *
                               static_cast<size_t>(conv_ch) * 2ULL);
  const size_t b_sz = ba_already_contig
                          ? 0ULL
                          : align256(static_cast<size_t>(t_seg) *
                                     static_cast<size_t>(hv) * 2ULL);
  const size_t a_sz = b_sz;

  const int32_t total_chunks_ub =
      (b_seg == 1) ? ((t_seg + 63) / 64) : ((t_seg + 63) / 64 + b_seg - 1);
  const int32_t nh = b_seg * hk;
  const int32_t nhv = b_seg * hv;
  const int32_t npairs = nhv >> 1;
  const bool is_even_pair = ((hv % (2 * hk)) == 0) && (hv <= 128);
  const bool short_ctx = (total_chunks_ub <= 2 * b_seg) && (hv <= 128);
  const bool use_fused_paired =
      is_even_pair && (npairs >= 25 || (short_ctx && npairs >= 17));
  const bool use_fused_3to1 = (hv == 3 * hk && hv <= 128 && nh >= 22);
  const bool use_fused_single = (!use_fused_paired && !use_fused_3to1) &&
                                (hv <= 128 && (nhv == 32 || short_ctx));

  size_t ws_sz = 0;
  size_t o_fb_sz = 0;
  if (!(use_fused_paired || use_fused_3to1 || use_fused_single)) {
    const int64_t ws_chunks = std::max<int64_t>(
        total_chunks_ub, static_cast<int64_t>((t_seg + 63) / 64 + b_seg));
    ws_sz = static_cast<size_t>(ws_chunks) * static_cast<size_t>(hv) *
                (2ULL * 64 * 128 * 2 + 64 * 64 * 2 + 2 * 64 * 4) +
            static_cast<size_t>(ws_chunks) * static_cast<size_t>(hk) *
                (2ULL * 64 * 128 * 2) +
            4096ULL;
    if (nhv <= 16) {
      o_fb_sz =
          static_cast<size_t>(t_seg) * static_cast<size_t>(hv) * 128ULL * 2ULL;
    }
  } else if (use_fused_single && nhv <= 16) {
    o_fb_sz =
        static_cast<size_t>(t_seg) * static_cast<size_t>(hv) * 128ULL * 2ULL;
  }
  ws_sz = align256(ws_sz);
  o_fb_sz = align256(o_fb_sz);
  const size_t need = p_sz + b_sz + a_sz + ws_sz + o_fb_sz;

  torch::Tensor transient_buf;
  uint8_t* base_ptr = nullptr;
  if (scratch_rem_ptr != nullptr && need <= scratch_rem_bytes) {
    base_ptr = scratch_rem_ptr;
  } else {
    transient_buf = torch::empty(
        {static_cast<int64_t>(need)},
        torch::TensorOptions().dtype(torch::kUInt8).device(device));
    base_ptr = transient_buf.data_ptr<uint8_t>();
  }

  void* packed_ptr = base_ptr;
  void* b_pack_ptr =
      ba_already_contig ? nullptr : static_cast<void*>(base_ptr + p_sz);
  void* a_pack_ptr =
      ba_already_contig ? nullptr : static_cast<void*>(base_ptr + p_sz + b_sz);
  void* ws_ptr =
      (ws_sz > 0) ? static_cast<void*>(base_ptr + p_sz + b_sz + a_sz) : nullptr;
  void* o_fb_ptr =
      (o_fb_sz > 0) ? static_cast<void*>(base_ptr + p_sz + b_sz + a_sz + ws_sz)
                    : nullptr;

  launch_gdn_conv1d_silu_packed(packed_ptr,
                                b_pack_ptr,
                                a_pack_ptr,
                                conv_cache_ptr,
                                qkv_ptr,
                                b_ptr,
                                a_ptr,
                                starts_ptr,
                                conv_indices_ptr,
                                accepted_ptr,
                                initial_ptr,
                                w.conv_w.const_data_ptr(),
                                b_seg,
                                t_seg,
                                t_offset,
                                hk,
                                hv,
                                qkv_stride,
                                b_stride,
                                a_stride,
                                conv_stride0,
                                queue);

  const void* mr_b_ptr = ba_already_contig ? b_ptr : b_pack_ptr;
  const void* mr_a_ptr = ba_already_contig ? a_ptr : a_pack_ptr;
  const int32_t rc = launch_gdn_prefill_592(reinterpret_cast<void*>(queue),
                                            packed_ptr,
                                            mr_a_ptr,
                                            mr_b_ptr,
                                            w.a_log.const_data_ptr(),
                                            w.dt_bias.const_data_ptr(),
                                            z_ptr,
                                            w.norm_w.const_data_ptr(),
                                            state_cache_ptr,
                                            slots_ptr,
                                            accepted_ptr,
                                            initial_ptr,
                                            starts_ptr,
                                            /*chunk_indices=*/nullptr,
                                            y_ptr,
                                            o_fb_ptr,
                                            ws_ptr,
                                            total_chunks_ub,
                                            b_seg,
                                            hk,
                                            hv,
                                            t_seg,
                                            num_slots,
                                            w.wflags,
                                            w.gate_id,
                                            t_offset,
                                            z_stride,
                                            slots_stride0,
                                            state_stride0);
  CHECK_EQ(rc, 0) << "launch_gdn_prefill_592 failed with rc=" << rc;
}

}  // namespace

bool gdn_is_supported(const torch::Device& device) {
  return detail::supports_mtp592_union8(device);
}

bool gdn_supports_heads(int64_t key_heads,
                        int64_t value_heads,
                        int64_t key_dim,
                        int64_t value_dim) {
  return key_dim == kHeadDim && value_dim == kHeadDim && key_heads > 0 &&
         value_heads > 0 && value_heads <= kMaxValueHeads &&
         value_heads % key_heads == 0;
}

void check_gdn_cache(const torch::Tensor& ssm_cache,
                     const torch::Device& device,
                     int64_t value_heads) {
  CHECK(ssm_cache.defined() && ssm_cache.device() == device)
      << "BangC GDN requires ssm_cache on " << device;
  CHECK_EQ(ssm_cache.scalar_type(), torch::kFloat32)
      << "BangC GDN requires float32 ssm_cache";
  CHECK(ssm_cache.is_contiguous()) << "BangC GDN requires contiguous ssm_cache";
  check_ssm_cache_shape(ssm_cache, value_heads);
}

void check_gdn_prefill_metadata(const torch::Tensor& tokens_tensor,
                                int64_t requests,
                                const torch::Tensor& has_initial,
                                const torch::Tensor& cu_seqlens,
                                const torch::Tensor& chunk_indices) {
  const torch::Device device = tokens_tensor.device();
  const int64_t tokens = tokens_tensor.size(0);
  TORCH_CHECK(has_initial.defined() && has_initial.dim() == 1,
              "gdn_prefill expects 1D has_initial");
  TORCH_CHECK(has_initial.size(0) == requests,
              "gdn_prefill has_initial length mismatch");
  CHECK(has_initial.device() == device &&
        has_initial.scalar_type() == torch::kBool)
      << "gdn_prefill expects bool has_initial on " << device;
  check_index_vector(cu_seqlens, device, requests + 1, "cu_seqlens");
  TORCH_CHECK(requests != 0 || tokens == 0,
              "gdn_prefill expects tokens == 0 when slots is empty");
  if (chunk_indices.defined() && chunk_indices.numel() > 0) {
    TORCH_CHECK(chunk_indices.dim() == 2 && chunk_indices.size(1) == 2,
                "gdn_prefill expects chunk_indices shape [num_chunks, 2]");
    TORCH_CHECK(
        chunk_indices.size(0) >= (tokens + 63) / 64,
        "gdn_prefill chunk_indices length is smaller than ceil(tokens/64)");
  }
}

void check_gdn_spec_metadata(const torch::Tensor& tokens_tensor,
                             int64_t requests,
                             int64_t width,
                             const torch::Tensor& cu_seqlens,
                             const torch::Tensor& num_accepted) {
  const int64_t tokens = tokens_tensor.size(0);
  if (requests == 0) {
    TORCH_CHECK(tokens == 0,
                "gdn_spec_verify expects tokens == 0 when slot_table is empty");
  } else {
    TORCH_CHECK(width >= 1 && width <= 4,
                "gdn_spec_verify supports slot_table width in [1, 4], got ",
                width);
    TORCH_CHECK(tokens <= requests * width,
                "gdn_spec_verify packed token count exceeds requests * width");
  }
  check_index_vector(
      cu_seqlens, tokens_tensor.device(), requests + 1, "cu_seqlens");
  check_index_vector(
      num_accepted, tokens_tensor.device(), requests, "num_accepted");
}

GdnCommWeights pack_gdn_recurrence_weights(const torch::Tensor& conv1d_w,
                                           const torch::Tensor& a_log,
                                           const torch::Tensor& dt_bias,
                                           const torch::Tensor& norm_w,
                                           int64_t hidden_size,
                                           int64_t key_heads,
                                           int64_t value_heads,
                                           GdnGateType gate_type) {
  CHECK(gdn_supports_heads(key_heads, value_heads, kHeadDim, kHeadDim))
      << "Unsupported BangC GDN head config (Hk, Hv): " << key_heads << ", "
      << value_heads;
  CHECK(conv1d_w.defined() && a_log.defined() && dt_bias.defined() &&
        norm_w.defined())
      << "BangC GDN recurrence weights must be defined";
  const torch::Device device = conv1d_w.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  CHECK(a_log.device() == device && dt_bias.device() == device &&
        norm_w.device() == device)
      << "BangC GDN recurrence weights must reside on " << device;
  torch::DeviceGuard guard(device);

  const int32_t hk = static_cast<int32_t>(key_heads);
  const int32_t hv = static_cast<int32_t>(value_heads);
  const int32_t conv_ch = (2 * hk + hv) * static_cast<int32_t>(kHeadDim);
  const int32_t val_size = hv * static_cast<int32_t>(kHeadDim);
  CHECK_GT(hidden_size, 0);
  CHECK_LE(hidden_size, std::numeric_limits<int32_t>::max());
  CHECK_EQ(conv1d_w.numel(), static_cast<int64_t>(conv_ch) * 4);
  CHECK_EQ(a_log.numel(), hv);
  CHECK_EQ(dt_bias.numel(), hv);
  CHECK_EQ(norm_w.numel(), kHeadDim);

  auto as_bf16 = [](const torch::Tensor& tensor) -> torch::Tensor {
    if (tensor.scalar_type() == torch::kBFloat16 && tensor.is_contiguous()) {
      return tensor;
    }
    return tensor.to(torch::kBFloat16).contiguous();
  };
  auto as_contig_w = [](const torch::Tensor& tensor) -> torch::Tensor {
    if (tensor.scalar_type() == torch::kBFloat16 ||
        tensor.scalar_type() == torch::kFloat32) {
      return tensor.is_contiguous() ? tensor : tensor.contiguous();
    }
    return tensor.to(torch::kBFloat16).contiguous();
  };

  GdnCommWeights packed;
  packed.conv_w = as_bf16(conv1d_w).reshape({conv_ch, 4}).contiguous();
  packed.conv_w_t = packed.conv_w.t().contiguous();
  packed.a_log = as_contig_w(a_log).reshape({hv});
  packed.dt_bias = as_contig_w(dt_bias).reshape({hv});
  packed.norm_w = as_contig_w(norm_w).reshape({kHeadDim});

  const int32_t a_f32 = (packed.a_log.scalar_type() == torch::kFloat32) ? 1 : 0;
  const int32_t dt_f32 =
      (packed.dt_bias.scalar_type() == torch::kFloat32) ? 1 : 0;
  const int32_t nw_f32 =
      (packed.norm_w.scalar_type() == torch::kFloat32) ? 1 : 0;

  packed.hidden_size = static_cast<int32_t>(hidden_size);
  packed.conv_channels = conv_ch;
  packed.value_size = val_size;
  packed.key_heads = hk;
  packed.value_heads = hv;
  packed.proj_stride = conv_ch + val_size + 2 * hv;
  packed.qkvz_stride = conv_ch + val_size;
  packed.gate_id = static_cast<int32_t>(gate_type);
  packed.wflags = (a_f32 << 0) | (dt_f32 << 1) | (nw_f32 << 2);
  return packed;
}

GdnCommWeights pack_gdn_comm_weights(const torch::Tensor& in_proj_qkv_w,
                                     const torch::Tensor& in_proj_z_w,
                                     const torch::Tensor& in_proj_b_w,
                                     const torch::Tensor& in_proj_a_w,
                                     const torch::Tensor& o_proj_w,
                                     const torch::Tensor& conv1d_w,
                                     const torch::Tensor& a_log,
                                     const torch::Tensor& dt_bias,
                                     const torch::Tensor& norm_w,
                                     int64_t key_heads,
                                     int64_t value_heads,
                                     GdnGateType gate_type) {
  CHECK(gdn_supports_heads(key_heads, value_heads, kHeadDim, kHeadDim))
      << "Unsupported BangC GDN head config (Hk, Hv): " << key_heads << ", "
      << value_heads;
  const torch::Device device = in_proj_qkv_w.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  torch::DeviceGuard guard(device);

  const int32_t hk = static_cast<int32_t>(key_heads);
  const int32_t hv = static_cast<int32_t>(value_heads);
  const int32_t conv_ch = (2 * hk + hv) * static_cast<int32_t>(kHeadDim);
  const int32_t val_size = hv * static_cast<int32_t>(kHeadDim);
  const int32_t hidden_size = static_cast<int32_t>(in_proj_qkv_w.size(1));
  const int32_t n_qkvz = conv_ch + val_size;

  CHECK_EQ(in_proj_qkv_w.dim(), 2);
  CHECK_EQ(in_proj_qkv_w.size(0), conv_ch);
  CHECK_EQ(in_proj_z_w.sizes(), torch::IntArrayRef({val_size, hidden_size}));
  CHECK_EQ(in_proj_b_w.sizes(), torch::IntArrayRef({hv, hidden_size}));
  CHECK_EQ(in_proj_a_w.sizes(), torch::IntArrayRef({hv, hidden_size}));
  CHECK_EQ(o_proj_w.sizes(), torch::IntArrayRef({hidden_size, val_size}));
  CHECK_EQ(conv1d_w.numel(), static_cast<int64_t>(conv_ch) * 4);
  CHECK_EQ(a_log.numel(), hv);
  CHECK_EQ(dt_bias.numel(), hv);
  CHECK_EQ(norm_w.numel(), kHeadDim);

  auto as_bf16 = [](const torch::Tensor& tensor) -> torch::Tensor {
    if (tensor.scalar_type() == torch::kBFloat16 && tensor.is_contiguous()) {
      return tensor;
    }
    return tensor.to(torch::kBFloat16).contiguous();
  };
  auto as_contig_w = [](const torch::Tensor& tensor) -> torch::Tensor {
    if (tensor.scalar_type() == torch::kBFloat16 ||
        tensor.scalar_type() == torch::kFloat32) {
      return tensor.is_contiguous() ? tensor : tensor.contiguous();
    }
    return tensor.to(torch::kBFloat16).contiguous();
  };

  torch::Tensor w_qkv = as_bf16(in_proj_qkv_w);
  torch::Tensor w_z = as_bf16(in_proj_z_w);
  torch::Tensor w_b = as_bf16(in_proj_b_w);
  torch::Tensor w_a = as_bf16(in_proj_a_w);
  torch::Tensor w_o = as_bf16(o_proj_w);

  torch::Tensor w_in_all =
      torch::cat({w_qkv, w_z, w_b, w_a}, /*dim=*/0).contiguous();
  torch::Tensor w_qkvz = w_in_all.narrow(/*dim=*/0, /*start=*/0, n_qkvz);
  torch::Tensor w_ba = w_in_all.narrow(/*dim=*/0, /*start=*/n_qkvz, 2 * hv);

  GdnCommWeights packed;
  packed.in_proj_all_w = w_in_all;
  packed.in_proj_all_w_t = w_in_all.t().contiguous();
  packed.in_proj_qkvz_w = w_qkvz;
  packed.in_proj_qkvz_w_t = w_qkvz.t().contiguous();
  packed.o_proj_w = w_o;
  packed.o_proj_w_t = w_o.t().contiguous();
  packed.w_ba_packed = pack_w_ba_wram(w_ba);

  const int32_t k_blk_cand = pick_k_blk(hidden_size);
  const int32_t k_sub_o = val_size / 4;
  const bool can_oproj_k =
      (k_sub_o > 0) &&
      ((k_sub_o <= 1024) || ((k_sub_o % 128 == 0) && (k_sub_o / 2 <= 1024)));
  const bool can_lnip =
      (n_qkvz > 0) && (n_qkvz % (32 * 64) == 0) && (hidden_size > 0) &&
      (hidden_size % 256 == 0) && (hidden_size <= 16384) && (k_blk_cand > 0) &&
      (hidden_size % k_blk_cand == 0) && (hv > 0) && (hv <= 64);
  const bool can_oproj = (hidden_size > 0) && (hidden_size % (8 * 64) == 0) &&
                         (val_size > 0) && (val_size % (4 * 64) == 0) &&
                         can_oproj_k;

  packed.can_small_t = (can_lnip && can_oproj) ? 1 : 0;
  packed.ba_combined = (2 * hv <= 64) ? 1 : 0;
  packed.lnip_k_blk = 0;
  packed.t128_k_blk = 0;

  if (packed.can_small_t != 0) {
    const int32_t k_blk = k_blk_cand;
    const int32_t ks = hidden_size / k_blk;
    const int32_t tpc = (n_qkvz / 64) / 32;
    packed.lnip_k_blk = k_blk;
    packed.w_qkvz_packed = w_qkvz.view({32, tpc, 64, ks, k_blk})
                               .permute({1, 3, 0, 2, 4})
                               .contiguous();
    if (hidden_size == 2560 && (n_qkvz % (32 * 128) == 0)) {
      packed.t128_k_blk = 320;
      const int32_t tpc128 = (n_qkvz / 128) / 32;
      packed.w_qkvz_t128 = w_qkvz.view({32, tpc128, 2, 16, 4, 8, 320})
                               .permute({5, 1, 0, 3, 2, 4, 6})
                               .contiguous();
    } else if (hidden_size == 2048 && (n_qkvz % (32 * 64) == 0)) {
      packed.t128_k_blk = 512;
      packed.w_qkvz_t128 = w_qkvz.view({32, tpc, 64, 4, 512})
                               .permute({3, 1, 0, 2, 4})
                               .contiguous();
    }
    if (packed.ba_combined != 0) {
      torch::Tensor w_b_pad = torch::zeros({64, hidden_size}, w_ba.options());
      w_b_pad.narrow(/*dim=*/0, /*start=*/0, /*length=*/2 * hv).copy_(w_ba);
      packed.w_b_packed = w_b_pad.view({64, 4, hidden_size / 4})
                              .permute({1, 0, 2})
                              .contiguous();
      packed.w_a_packed = packed.w_b_packed;
    } else {
      torch::Tensor w_b_pad = torch::zeros({64, hidden_size}, w_ba.options());
      w_b_pad.narrow(/*dim=*/0, /*start=*/0, /*length=*/hv)
          .copy_(w_ba.narrow(/*dim=*/0, /*start=*/0, /*length=*/hv));
      packed.w_b_packed = w_b_pad.view({64, 4, hidden_size / 4})
                              .permute({1, 0, 2})
                              .contiguous();
      torch::Tensor w_a_pad = torch::zeros({64, hidden_size}, w_ba.options());
      w_a_pad.narrow(/*dim=*/0, /*start=*/0, /*length=*/hv)
          .copy_(w_ba.narrow(/*dim=*/0, /*start=*/hv, /*length=*/hv));
      packed.w_a_packed = w_a_pad.view({64, 4, hidden_size / 4})
                              .permute({1, 0, 2})
                              .contiguous();
    }
    const int32_t tpc_o = (hidden_size / 64) / 8;
    const int32_t ks_o = (k_sub_o <= 1024) ? 1 : 2;
    const int32_t k_blk_o = (k_sub_o <= 1024) ? k_sub_o : (k_sub_o / 2);
    packed.w_o_packed = w_o.view({8, tpc_o, 64, 4, ks_o, k_blk_o})
                            .permute({1, 4, 0, 3, 2, 5})
                            .contiguous();
  }

  packed.conv_w = as_bf16(conv1d_w).reshape({conv_ch, 4}).contiguous();
  packed.conv_w_t = packed.conv_w.t().contiguous();
  packed.a_log = as_contig_w(a_log).reshape({hv});
  packed.dt_bias = as_contig_w(dt_bias).reshape({hv});
  packed.norm_w = as_contig_w(norm_w).reshape({kHeadDim});

  const int32_t a_f32 = (packed.a_log.scalar_type() == torch::kFloat32) ? 1 : 0;
  const int32_t dt_f32 =
      (packed.dt_bias.scalar_type() == torch::kFloat32) ? 1 : 0;
  const int32_t nw_f32 =
      (packed.norm_w.scalar_type() == torch::kFloat32) ? 1 : 0;

  packed.hidden_size = hidden_size;
  packed.conv_channels = conv_ch;
  packed.value_size = val_size;
  packed.key_heads = hk;
  packed.value_heads = hv;
  packed.proj_stride = conv_ch + val_size + 2 * hv;
  packed.qkvz_stride = conv_ch + val_size;
  packed.gate_id = static_cast<int32_t>(gate_type);
  packed.wflags = (a_f32 << 0) | (dt_f32 << 1) | (nw_f32 << 2);

  const bool has_mega_raw_w =
      packed.in_proj_qkvz_w.defined() && packed.o_proj_w.defined() &&
      (packed.ba_combined != 0) && ((hidden_size & 511) == 0) &&
      ((n_qkvz & 63) == 0) && ((val_size & 255) == 0) &&
      ((val_size / 4) <= 2048);
  if (packed.can_small_t == 0 && has_mega_raw_w) {
    if (hidden_size <= 2560 && packed.w_ba_packed.defined()) {
      packed.w_ba_rm = packed.w_ba_packed;
    } else {
      torch::Tensor rm = torch::zeros({64, hidden_size}, w_ba.options());
      rm.narrow(/*dim=*/0, /*start=*/0, /*length=*/2 * hv).copy_(w_ba);
      packed.w_ba_rm = rm;
    }
  }
  packed.can_try_p1 = ((packed.can_small_t != 0) || has_mega_raw_w) ? 1 : 0;

  return packed;
}

bool GdnDecodePlan::try_normalize(const torch::Tensor& raw_reads,
                                  const torch::Tensor& raw_writes,
                                  int64_t capacity,
                                  torch::Tensor& reads,
                                  torch::Tensor& writes) {
  if (!raw_reads.defined() || !raw_writes.defined() ||
      !raw_reads.device().is_privateuseone() ||
      raw_reads.device() != raw_writes.device()) {
    return false;
  }
  const int64_t batch = raw_reads.numel();
  if (batch == 0 || batch > kGdnPlanRows || capacity <= 0 ||
      (batch > 64 && capacity > kGdnBitmapSlots) ||
      capacity > std::numeric_limits<int32_t>::max() ||
      raw_reads.scalar_type() != torch::kInt32 ||
      raw_writes.scalar_type() != torch::kInt32 || !raw_reads.is_contiguous() ||
      !raw_writes.is_contiguous()) {
    return false;
  }
  CHECK(raw_reads.dim() == 1 && raw_reads.sizes() == raw_writes.sizes());
  const torch::DeviceGuard device_guard(raw_reads.device());
  const auto opts = raw_reads.options().dtype(torch::kInt64);
  writes_ = torch::empty({batch}, opts);
  if (batch == kGdnPackedRows) {
    effective_reads_ = torch::empty({kGdnPackedSize}, opts);
    reads_ = effective_reads_.narrow(/*dim=*/0, kGdnReadsOffset, batch);
    conflict_ =
        effective_reads_.narrow(/*dim=*/0, kGdnConflictOffset, /*length=*/1)
            .view(torch::kInt32);
  } else {
    reads_ = torch::empty({batch}, opts);
    effective_reads_ = torch::empty({batch}, opts);
    conflict_ = torch::empty({}, raw_reads.options());
  }
  launch_gdn_decode_plan(
      raw_reads.const_data_ptr<int32_t>(),
      raw_writes.const_data_ptr<int32_t>(),
      reads_.data_ptr<int64_t>(),
      writes_.data_ptr<int64_t>(),
      effective_reads_.data_ptr<int64_t>(),
      conflict_.data_ptr<int32_t>(),
      static_cast<int32_t>(batch),
      static_cast<int32_t>(capacity),
      torch_mlu::getCurMLUStream(raw_reads.device().index()));
  reads = reads_;
  writes = writes_;
  return true;
}

torch::Tensor GdnDecodePlan::prepare(const torch::Tensor& reads,
                                     const torch::Tensor& writes,
                                     torch::Tensor& conv,
                                     torch::Tensor& state) {
  CHECK(reads.defined() && writes.defined() && conv.defined() &&
        state.defined());
  CHECK(conv.device().is_privateuseone());
  const int64_t batch = reads.numel();
  CHECK_GT(batch, 0);
  CHECK_LE(batch, 512);
  CHECK_EQ(reads.scalar_type(), torch::kInt64);
  CHECK_EQ(writes.scalar_type(), torch::kInt64);
  CHECK(conv.is_contiguous() && state.is_contiguous());
  CHECK_EQ(conv.size(0), state.size(0));
  CHECK(conv.device() == state.device() && reads.device() == conv.device() &&
        writes.device() == conv.device());
  const torch::DeviceGuard device_guard(conv.device());
  if (!reads.is_same(reads_) || !writes.is_same(writes_)) {
    CHECK(reads.dim() == 1 && reads.sizes() == writes.sizes());
    CHECK(reads.is_contiguous() && writes.is_contiguous());
    reads_ = reads;
    writes_ = writes;
    // Ignore in-place and padded rows. A different row may still read
    // their destinations. Invalid sources use the original slot-zero copy.
    auto sources = torch::where(reads == writes, -1, reads);
    auto hazard = (sources.unsqueeze(1) == writes.unsqueeze(0)).any() |
                  (sources == 0).any();
    conflict_ = hazard.to(torch::kInt32);
    effective_reads_ = torch::where(hazard, writes, reads);
  }
  if (batch == kGdnPackedRows && effective_reads_.numel() == kGdnPackedSize &&
      conv.dim() == 3 && conv.size(1) == 3 && conv.size(2) == 1280 &&
      state.dim() == 4 && state.size(1) == 6) {
    return effective_reads_;
  }
  // A single K8/V16 row snapshots all heads before any cache writes.
  if (batch == 1 && conv.dim() == 3 && conv.size(1) == 3 &&
      conv.size(2) == 4096 && state.dim() == 4 && state.size(1) == 16) {
    return reads;
  }
  // B1/2/4/8, K2/V6 has at most two values per IPU. The direct decode
  // kernel snapshots both inputs before the first cache update.
  if ((batch == 1 || batch == 2 || batch == 4 || batch == 8) &&
      conv.dim() == 3 && conv.size(1) == 3 && conv.size(2) == 1280 &&
      state.dim() == 4 && state.size(1) == 6) {
    return reads;
  }
  launch_gdn_stage_conflicts(conv.data_ptr(),
                             conv.stride(0) * conv.element_size(),
                             state.data_ptr(),
                             state.stride(0) * state.element_size(),
                             reads.const_data_ptr<int64_t>(),
                             writes.const_data_ptr<int64_t>(),
                             conflict_.const_data_ptr<int32_t>(),
                             batch,
                             torch_mlu::getCurMLUStream(conv.device().index()));
  return effective_reads_.narrow(0, 0, batch);
}

std::tuple<torch::Tensor, torch::Tensor> GdnDecodePlan::prepare_inline(
    const torch::Tensor& reads,
    const torch::Tensor& writes) {
  CHECK(reads.defined() && writes.defined());
  CHECK(reads.device().is_privateuseone() && writes.device() == reads.device());
  const int64_t batch = reads.numel();
  CHECK_GT(batch, 0);
  CHECK_LE(batch, kGdnPlanRows);
  CHECK_EQ(reads.scalar_type(), torch::kInt64);
  CHECK_EQ(writes.scalar_type(), torch::kInt64);
  const torch::DeviceGuard device_guard(reads.device());
  if (!reads.is_same(reads_) || !writes.is_same(writes_)) {
    CHECK(reads.dim() == 1 && reads.sizes() == writes.sizes());
    CHECK(reads.is_contiguous() && writes.is_contiguous());
    reads_ = reads;
    writes_ = writes;
    torch::Tensor sources = torch::where(reads == writes, -1, reads);
    torch::Tensor hazard = (sources.unsqueeze(1) == writes.unsqueeze(0)).any() |
                           (sources == 0).any();
    conflict_ = hazard.to(torch::kInt32);
    effective_reads_ = torch::where(hazard, writes, reads);
  }
  return {reads_, conflict_};
}

std::tuple<torch::Tensor, std::optional<torch::Tensor>> gdn_comm_forward(
    const torch::Tensor& x,
    const std::optional<torch::Tensor>& residual,
    const std::optional<torch::Tensor>& input_norm_w,
    double rms_norm_eps,
    const GdnCommWeights& weights,
    torch::Tensor conv_cache,
    torch::Tensor ssm_cache,
    const torch::Tensor& conv_indices,
    const torch::Tensor& slots,
    const std::optional<torch::Tensor>& starts,
    const std::optional<torch::Tensor>& accepted,
    const std::optional<torch::Tensor>& initial,
    GdnPhase phase,
    int32_t fixed_query,
    const std::optional<torch::Tensor>& starts_cpu,
    const torch::Tensor& decode_read_indices) {
  const torch::Device device = x.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  torch::DeviceGuard guard(device);

  CHECK_EQ(x.dim(), 2) << "BangC GDN expects 2D input x [T, D]";
  CHECK_EQ(x.size(1), weights.hidden_size)
      << "BangC GDN input hidden_size mismatch";
  check_gdn_cache(ssm_cache, device, weights.value_heads);
  CHECK(conv_cache.defined() && conv_cache.device() == device)
      << "BangC GDN requires conv_cache on " << device;
  CHECK_EQ(conv_cache.scalar_type(), torch::kBFloat16)
      << "BangC GDN requires bfloat16 conv_cache";
  CHECK(conv_cache.is_contiguous())
      << "BangC GDN requires contiguous conv_cache";
  CHECK_EQ(conv_cache.dim(), 3)
      << "BangC GDN expects 3D conv_cache [num_slots, state_len, C]";
  CHECK_EQ(conv_cache.size(2), weights.conv_channels)
      << "BangC GDN conv_cache channel mismatch";
  CHECK_GE(conv_cache.size(1), 3)
      << "BangC GDN conv_cache state_len must be >= 3";

  const bool has_input_norm =
      input_norm_w.has_value() && input_norm_w->defined();
  const int32_t num_tokens = static_cast<int32_t>(x.size(0));
  const int32_t batch_size = static_cast<int32_t>(conv_indices.numel());
  const torch::TensorOptions bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);

  torch::Tensor x_c = (x.scalar_type() == torch::kBFloat16 && x.is_contiguous())
                          ? x
                          : x.to(torch::kBFloat16).contiguous();

  if (num_tokens == 0 || batch_size == 0) {
    torch::Tensor out =
        torch::empty({num_tokens, weights.hidden_size}, bf16_opts);
    std::optional<torch::Tensor> res_out_opt = std::nullopt;
    if (has_input_norm) {
      if (residual.has_value() && residual->defined()) {
        res_out_opt = (x_c + residual->to(torch::kBFloat16)).contiguous();
      } else {
        res_out_opt = x_c.clone();
      }
    }
    if (phase == GdnPhase::PREFILL && num_tokens == 0 && batch_size > 0 &&
        ssm_cache.size(0) > 0 && initial.has_value() && initial->defined()) {
      torch::Tensor slots_1d =
          (slots.dim() == 2 ? slots.select(/*dim=*/1, /*index=*/0) : slots)
              .to(torch::kInt64)
              .contiguous();
      torch::Tensor init_b = initial->to(torch::kBool).contiguous();
      torch::Tensor valid_reset = (slots_1d > 0) &
                                  (slots_1d < ssm_cache.size(0)) &
                                  init_b.logical_not();
      torch::Tensor safe_idx =
          torch::where(valid_reset, slots_1d, torch::zeros_like(slots_1d));
      torch::Tensor orig = ssm_cache.index_select(/*dim=*/0, safe_idx);
      torch::Tensor updated =
          torch::where(valid_reset.view({batch_size, 1, 1, 1}),
                       torch::zeros_like(orig),
                       orig);
      ssm_cache.index_copy_(/*dim=*/0, safe_idx, updated);
    }
    return {out, res_out_opt};
  }

  const int32_t dev_id = static_cast<int32_t>(device.index());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(dev_id);
  const bool capturing = is_queue_capturing(queue);
  CnnlDevCtx& ctx = get_cnnl_ctx(dev_id, queue);
  ensure_dev_buffers(ctx, device, capturing);

  uint8_t* scratch = ctx.flat_scratch.defined()
                         ? ctx.flat_scratch.data_ptr<uint8_t>()
                         : nullptr;
  const size_t scratch_bytes = ctx.flat_scratch.defined()
                                   ? static_cast<size_t>(kFlatScratchBytes)
                                   : 0ULL;
  void* mm_ws_ptr = ctx.mm_ws.defined()
                        ? static_cast<void*>(ctx.mm_ws.data_ptr<uint8_t>())
                        : nullptr;
  const size_t mm_ws_bytes =
      ctx.mm_ws.defined() ? static_cast<size_t>(kMatMulWsBytes) : 0ULL;

  // Mega reads either index width directly. Other GDN kernels require int64.
  const bool indices_i32 = !decode_read_indices.defined() &&
                           conv_indices.scalar_type() == torch::kInt32 &&
                           slots.scalar_type() == torch::kInt32;
  const torch::ScalarType index_type =
      indices_i32 ? torch::kInt32 : torch::kInt64;
  torch::Tensor conv_ids = conv_indices.to(index_type).contiguous();
  const bool shared_ids = slots.dim() == 1 && slots.is_contiguous() &&
                          conv_indices.is_contiguous() &&
                          slots.scalar_type() == conv_indices.scalar_type() &&
                          slots.numel() == conv_indices.numel() &&
                          slots.data_ptr() == conv_indices.data_ptr();
  torch::Tensor slots_2d =
      shared_ids ? conv_ids : slots.to(index_type).contiguous();
  if (slots_2d.dim() == 1) {
    slots_2d = slots_2d.unsqueeze(/*dim=*/1);
  }
  auto prepare_i64_indices = [&]() {
    if (indices_i32) {
      conv_ids = conv_ids.to(torch::kInt64);
      slots_2d = shared_ids ? conv_ids.unsqueeze(/*dim=*/1)
                            : slots_2d.to(torch::kInt64);
    }
  };
  CHECK_EQ(slots_2d.dim(), 2);
  CHECK_EQ(slots_2d.size(0), batch_size);
  CHECK_LE(slots_2d.size(1), std::numeric_limits<int32_t>::max());

  torch::Tensor starts_i32;
  if (starts.has_value() && starts->defined()) {
    CHECK_EQ(starts->device(), device);
    CHECK_GE(starts->numel(), static_cast<int64_t>(batch_size) + 1);
    starts_i32 =
        (starts->scalar_type() == torch::kInt32 && starts->is_contiguous())
            ? *starts
            : starts->to(torch::kInt32).contiguous();
  }

  torch::Tensor accepted_i32;
  if (accepted.has_value() && accepted->defined()) {
    CHECK_EQ(accepted->device(), device);
    CHECK_GE(accepted->numel(), batch_size);
    accepted_i32 =
        (accepted->scalar_type() == torch::kInt32 && accepted->is_contiguous())
            ? *accepted
            : accepted->to(torch::kInt32).contiguous();
  } else if (ctx.ones_i32.defined() && batch_size <= kCachedOnesElems) {
    accepted_i32 = ctx.ones_i32.narrow(/*dim=*/0, /*start=*/0, batch_size);
  } else {
    accepted_i32 =
        torch::ones({batch_size},
                    torch::TensorOptions().dtype(torch::kInt32).device(device));
  }

  torch::Tensor initial_i8;
  if (initial.has_value() && initial->defined()) {
    CHECK_EQ(initial->device(), device);
    CHECK_GE(initial->numel(), batch_size);
    if ((initial->scalar_type() == torch::kBool ||
         initial->scalar_type() == torch::kInt8) &&
        initial->is_contiguous()) {
      initial_i8 = *initial;
    } else {
      initial_i8 = initial->to(torch::kBool).contiguous();
    }
  } else if (ctx.ones_bool.defined() && batch_size <= kCachedOnesElems) {
    initial_i8 = ctx.ones_bool.narrow(/*dim=*/0, /*start=*/0, batch_size);
  } else {
    initial_i8 =
        torch::ones({batch_size},
                    torch::TensorOptions().dtype(torch::kBool).device(device));
  }

  torch::Tensor residual_in;
  torch::Tensor in_norm_w_c;
  int32_t in_nw_f32 = 0;
  const float eps_f32 = static_cast<float>(rms_norm_eps);
  if (has_input_norm) {
    in_norm_w_c =
        (input_norm_w->scalar_type() == torch::kBFloat16 ||
         input_norm_w->scalar_type() == torch::kFloat32)
            ? (input_norm_w->is_contiguous() ? *input_norm_w
                                             : input_norm_w->contiguous())
            : input_norm_w->to(torch::kBFloat16).contiguous();
    CHECK_EQ(in_norm_w_c.numel(), weights.hidden_size)
        << "BangC GDN input_norm_w length mismatch";
    in_nw_f32 = (in_norm_w_c.scalar_type() == torch::kFloat32) ? 1 : 0;
    if (residual.has_value() && residual->defined()) {
      residual_in = (residual->scalar_type() == torch::kBFloat16 &&
                     residual->is_contiguous())
                        ? *residual
                        : residual->to(torch::kBFloat16).contiguous();
    } else {
      // Layer 0 (no prior residual): residual_out = x + 0 = x.
      residual_in = torch::zeros_like(x_c);
    }
  }

  const bool is_dec = (phase == GdnPhase::DECODE);
  const bool is_ver = (phase == GdnPhase::VERIFY);
  const bool is_decver = is_dec || is_ver;
  const bool is_mix = (phase == GdnPhase::MIXED);

  const int32_t fq_resolved =
      is_dec ? ((fixed_query > 0) ? fixed_query : 1)
             : (is_ver ? ((fixed_query > 0)
                              ? fixed_query
                              : static_cast<int32_t>(slots_2d.size(1)))
                       : 0);
  const bool uniform_ver =
      is_ver && (fq_resolved >= 1) &&
      (num_tokens == static_cast<int64_t>(batch_size) * fq_resolved);
  CHECK(!is_dec || num_tokens == static_cast<int64_t>(batch_size) * fq_resolved)
      << "BangC GDN decode requires num_tokens == batch_size * fixed_query";
  const int32_t decver_fq =
      is_ver ? (uniform_ver ? fq_resolved : 0) : fq_resolved;
  CHECK(!is_ver || uniform_ver || starts_i32.defined())
      << "BangC GDN non-uniform verify phase requires starts";

  const int64_t* decode_reads = nullptr;
  bool packed_plan = false;
  if (decode_read_indices.defined()) {
    CHECK(is_dec && !has_input_norm && fq_resolved == 1 && batch_size <= 512 &&
          weights.value_heads <= 64 && ssm_cache.size(0) == conv_cache.size(0));
    packed_plan = batch_size == kGdnPackedRows && weights.key_heads == 2 &&
                  weights.value_heads == 6 &&
                  decode_read_indices.numel() == kGdnPackedSize;
    CHECK(decode_read_indices.device() == device &&
          decode_read_indices.scalar_type() == torch::kInt64 &&
          decode_read_indices.is_contiguous() &&
          (packed_plan || decode_read_indices.numel() == batch_size));
    decode_reads = decode_read_indices.const_data_ptr<int64_t>();
    if (packed_plan) {
      if (weights.gate_id == static_cast<int32_t>(GdnGateType::SIGMOID) &&
          slots_2d.stride(0) == 1) {
        decode_reads += kGdnTaggedOffset;
      } else {
        launch_gdn_stage_conflicts(
            conv_cache.data_ptr(),
            conv_cache.stride(0) * conv_cache.element_size(),
            ssm_cache.data_ptr(),
            ssm_cache.stride(0) * ssm_cache.element_size(),
            decode_reads + kGdnReadsOffset,
            conv_ids.const_data_ptr<int64_t>(),
            reinterpret_cast<const int32_t*>(decode_reads + kGdnConflictOffset),
            batch_size,
            queue);
      }
    }
    // The snapshot decode kernel requires slots_stride0 == 1, and the SiLU
    // fused output projection uses a recurrence kernel without snapshot mode.
    const bool snapshot_candidate =
        !packed_plan && conv_cache.size(1) == 3 &&
        ((batch_size == 1 && weights.key_heads == 8 &&
          weights.value_heads == 16) ||
         ((batch_size == 1 || batch_size == 2 || batch_size == 4 ||
           batch_size == 8) &&
          weights.key_heads == 2 && weights.value_heads == 6));
    const bool has_fused_snapshot =
        (batch_size == 8 && weights.key_heads == 2 &&
         weights.value_heads == 6) ||
        (batch_size == 1 && weights.key_heads == 8 &&
         weights.value_heads == 16);
    if (snapshot_candidate &&
        (slots_2d.stride(0) != 1 ||
         (has_fused_snapshot &&
          weights.gate_id != static_cast<int32_t>(GdnGateType::SIGMOID)))) {
      const int64_t* writes = conv_ids.const_data_ptr<int64_t>();
      launch_gdn_stage_conflicts(
          conv_cache.data_ptr(),
          conv_cache.stride(0) * conv_cache.element_size(),
          ssm_cache.data_ptr(),
          ssm_cache.stride(0) * ssm_cache.element_size(),
          decode_reads,
          writes,
          /*conflict=*/nullptr,
          batch_size,
          queue);
      decode_reads = writes;
    }
  }
  const bool use_decver_path = is_decver;

  const int64_t conv_s0 = conv_cache.stride(0);
  const int64_t state_s0 = ssm_cache.stride(0);
  const int64_t slots_s0 = slots_2d.stride(0);

  const void* w_ba_packed_ptr = tensor_ptr_or_null(weights.w_ba_packed);
  const void* w_ba_rm_ptr = tensor_ptr_or_null(weights.w_ba_rm);
  const void* w_qkvz_packed_ptr = tensor_ptr_or_null(weights.w_qkvz_packed);
  const void* w_b_packed_ptr = tensor_ptr_or_null(weights.w_b_packed);
  const void* w_a_packed_ptr = tensor_ptr_or_null(weights.w_a_packed);
  const void* w_o_packed_ptr = tensor_ptr_or_null(weights.w_o_packed);
  const void* w_qkvz_t128_ptr = tensor_ptr_or_null(weights.w_qkvz_t128);

  // =========================================================================
  // PATH 1: Small-T (T <= 32) Fused 0 -> 6 (Mega-GDN & 2/3-Kernel Small-T)
  // =========================================================================
  const int64_t td_prod = static_cast<int64_t>(num_tokens) *
                          static_cast<int64_t>(weights.hidden_size);
  const bool p1_wided_win =
      (!is_ver) && (td_prod <= 229376LL) &&
      ((weights.qkvz_stride == 4096) ||
       (weights.hidden_size <= 5120 &&
        (num_tokens <= 18 || weights.qkvz_stride <= 8192)));

  if (has_input_norm && use_decver_path && (weights.can_try_p1 != 0) &&
      num_tokens <= 32 &&
      ((td_prod <= 81920LL) || (weights.hidden_size <= 3584) || p1_wided_win)) {
    const size_t qkvz_bytes =
        align256(static_cast<size_t>(num_tokens) *
                 static_cast<size_t>(weights.qkvz_stride) * 2ULL);
    const size_t ba_row_stride = 64ULL;
    const size_t b_bytes =
        align256(static_cast<size_t>(num_tokens) * ba_row_stride * 2ULL);
    const size_t a_bytes = (weights.ba_combined != 0) ? 0ULL : b_bytes;
    const size_t y_bytes =
        align256(static_cast<size_t>(num_tokens) *
                 static_cast<size_t>(weights.value_size) * 2ULL);
    const size_t qkv_ws_bytes =
        is_ver ? align256(static_cast<size_t>(num_tokens) *
                          static_cast<size_t>(weights.conv_channels) * 2ULL)
               : 0ULL;
    const size_t p1_need =
        qkvz_bytes + b_bytes + a_bytes + y_bytes + qkv_ws_bytes;

    torch::Tensor p1_trans;
    uint8_t* p_cur = nullptr;
    if (scratch != nullptr && p1_need <= scratch_bytes) {
      p_cur = scratch;
    } else {
      p1_trans = torch::empty(
          {static_cast<int64_t>(p1_need)},
          torch::TensorOptions().dtype(torch::kUInt8).device(device));
      p_cur = p1_trans.data_ptr<uint8_t>();
    }
    void* qkvz_ws = p_cur;
    p_cur += qkvz_bytes;
    void* b_ws = p_cur;
    p_cur += b_bytes;
    void* a_ws = (weights.ba_combined != 0) ? b_ws : static_cast<void*>(p_cur);
    p_cur += a_bytes;
    void* y_ws = p_cur;
    p_cur += y_bytes;
    void* qkv_conv_ws = is_ver ? static_cast<void*>(p_cur) : nullptr;

    // PATH 1A: 1-Kernel Mega-GDN (Stages 0 -> 6 in one single Union8 kernel)
    const bool try_mega_dec =
        (!is_ver && fq_resolved == 1 && batch_size <= 32 &&
         batch_size * weights.value_heads > 0);
    const bool is_ver2s_shape =
        (qkv_conv_ws != nullptr &&
         ((batch_size >= 4) || (batch_size == 3 && fq_resolved >= 3)) &&
         (batch_size * weights.key_heads >= 32));
    const bool try_mega_ver2s =
        (uniform_ver && fq_resolved <= 8 && batch_size <= 32 &&
         num_tokens <= 32 && is_ver2s_shape &&
         (fq_resolved <= 4 ||
          (weights.value_heads <= 32 &&
           (weights.value_heads / weights.key_heads) <= 3)));
    const bool try_mega_ver =
        (uniform_ver && fq_resolved <= 8 && batch_size <= 32 &&
         num_tokens <= 32 && !is_ver2s_shape &&
         batch_size * weights.value_heads > 0);

    if (try_mega_dec || try_mega_ver || try_mega_ver2s) {
      torch::Tensor out =
          torch::empty({num_tokens, weights.hidden_size}, bf16_opts);
      torch::Tensor res_out =
          torch::empty({num_tokens, weights.hidden_size}, bf16_opts);
      bool mega_ok = false;
      if (try_mega_dec) {
        mega_ok =
            try_launch_gdn_mega_dec_592(out.data_ptr(),
                                        res_out.data_ptr(),
                                        qkvz_ws,
                                        b_ws,
                                        a_ws,
                                        y_ws,
                                        conv_cache.data_ptr(),
                                        ssm_cache.data_ptr(),
                                        x_c.const_data_ptr(),
                                        residual_in.const_data_ptr(),
                                        in_norm_w_c.const_data_ptr(),
                                        w_qkvz_packed_ptr,
                                        w_b_packed_ptr,
                                        w_a_packed_ptr,
                                        w_o_packed_ptr,
                                        weights.in_proj_qkvz_w.const_data_ptr(),
                                        w_ba_rm_ptr,
                                        weights.o_proj_w.const_data_ptr(),
                                        conv_ids.const_data_ptr(),
                                        slots_2d.const_data_ptr(),
                                        indices_i32,
                                        accepted_i32.const_data_ptr(),
                                        initial_i8.const_data_ptr(),
                                        weights.conv_w.const_data_ptr(),
                                        weights.a_log.const_data_ptr(),
                                        weights.dt_bias.const_data_ptr(),
                                        weights.norm_w.const_data_ptr(),
                                        batch_size,
                                        weights.hidden_size,
                                        weights.key_heads,
                                        weights.value_heads,
                                        weights.lnip_k_blk,
                                        eps_f32,
                                        in_nw_f32,
                                        weights.ba_combined,
                                        weights.gate_id,
                                        weights.wflags,
                                        conv_s0,
                                        state_s0,
                                        slots_s0,
                                        queue);
      } else if (try_mega_ver2s) {
        mega_ok = try_launch_gdn_mega_ver2s_592(
            out.data_ptr(),
            res_out.data_ptr(),
            qkvz_ws,
            b_ws,
            a_ws,
            y_ws,
            qkv_conv_ws,
            conv_cache.data_ptr(),
            ssm_cache.data_ptr(),
            x_c.const_data_ptr(),
            residual_in.const_data_ptr(),
            in_norm_w_c.const_data_ptr(),
            w_qkvz_packed_ptr,
            w_b_packed_ptr,
            w_a_packed_ptr,
            w_o_packed_ptr,
            weights.in_proj_qkvz_w.const_data_ptr(),
            w_ba_rm_ptr,
            weights.o_proj_w.const_data_ptr(),
            conv_ids.const_data_ptr(),
            slots_2d.const_data_ptr(),
            indices_i32,
            accepted_i32.const_data_ptr(),
            initial_i8.const_data_ptr(),
            weights.conv_w.const_data_ptr(),
            weights.a_log.const_data_ptr(),
            weights.dt_bias.const_data_ptr(),
            weights.norm_w.const_data_ptr(),
            batch_size,
            fq_resolved,
            weights.hidden_size,
            weights.key_heads,
            weights.value_heads,
            weights.lnip_k_blk,
            eps_f32,
            in_nw_f32,
            weights.ba_combined,
            weights.gate_id,
            weights.wflags,
            conv_s0,
            state_s0,
            slots_s0,
            queue);
      } else {
        mega_ok =
            try_launch_gdn_mega_ver_592(out.data_ptr(),
                                        res_out.data_ptr(),
                                        qkvz_ws,
                                        b_ws,
                                        a_ws,
                                        y_ws,
                                        conv_cache.data_ptr(),
                                        ssm_cache.data_ptr(),
                                        x_c.const_data_ptr(),
                                        residual_in.const_data_ptr(),
                                        in_norm_w_c.const_data_ptr(),
                                        w_qkvz_packed_ptr,
                                        w_b_packed_ptr,
                                        w_a_packed_ptr,
                                        w_o_packed_ptr,
                                        weights.in_proj_qkvz_w.const_data_ptr(),
                                        w_ba_rm_ptr,
                                        weights.o_proj_w.const_data_ptr(),
                                        conv_ids.const_data_ptr(),
                                        slots_2d.const_data_ptr(),
                                        indices_i32,
                                        accepted_i32.const_data_ptr(),
                                        initial_i8.const_data_ptr(),
                                        weights.conv_w.const_data_ptr(),
                                        weights.a_log.const_data_ptr(),
                                        weights.dt_bias.const_data_ptr(),
                                        weights.norm_w.const_data_ptr(),
                                        batch_size,
                                        fq_resolved,
                                        weights.hidden_size,
                                        weights.key_heads,
                                        weights.value_heads,
                                        weights.lnip_k_blk,
                                        eps_f32,
                                        in_nw_f32,
                                        weights.ba_combined,
                                        weights.gate_id,
                                        weights.wflags,
                                        conv_s0,
                                        state_s0,
                                        slots_s0,
                                        queue);
      }
      if (mega_ok) {
        return {out, res_out};
      }
    }

    // PATH 1B: 2-kernel (LN+InProj -> Fused Dec+OProj) or 3-kernel fallback
    if ((weights.can_small_t != 0) && num_tokens <= 32 && td_prod <= 81920LL) {
      prepare_i64_indices();
      torch::Tensor out =
          torch::empty({num_tokens, weights.hidden_size}, bf16_opts);
      torch::Tensor res_out =
          torch::empty({num_tokens, weights.hidden_size}, bf16_opts);

      launch_gdn_fused_ln_inproj(qkvz_ws,
                                 b_ws,
                                 a_ws,
                                 res_out.data_ptr(),
                                 x_c.const_data_ptr(),
                                 residual_in.const_data_ptr(),
                                 in_norm_w_c.const_data_ptr(),
                                 w_qkvz_packed_ptr,
                                 w_b_packed_ptr,
                                 w_a_packed_ptr,
                                 num_tokens,
                                 weights.hidden_size,
                                 weights.qkvz_stride,
                                 weights.lnip_k_blk,
                                 eps_f32,
                                 in_nw_f32,
                                 weights.ba_combined,
                                 queue);

      const int32_t iv = is_ver ? 1 : 0;
      const uint16_t* qkv_p = reinterpret_cast<const uint16_t*>(qkvz_ws);
      const void* z_p = qkv_p + weights.conv_channels;
      const uint16_t* b_p = reinterpret_cast<const uint16_t*>(b_ws);
      const void* a_p =
          (weights.ba_combined != 0)
              ? static_cast<const void*>(b_p + weights.value_heads)
              : a_ws;
      const int64_t qkv_s = static_cast<int64_t>(weights.qkvz_stride);

      if ((iv == 0) && fq_resolved == 1 && batch_size <= 32 &&
          (batch_size * weights.value_heads >= 32)) {
        if (try_launch_gdn_fused_dec_oproj_592(out.data_ptr(),
                                               w_o_packed_ptr,
                                               weights.hidden_size,
                                               y_ws,
                                               conv_cache.data_ptr(),
                                               ssm_cache.data_ptr(),
                                               qkv_p,
                                               z_p,
                                               b_p,
                                               a_p,
                                               conv_ids.const_data_ptr(),
                                               slots_2d.const_data_ptr(),
                                               accepted_i32.const_data_ptr(),
                                               initial_i8.const_data_ptr(),
                                               weights.conv_w.const_data_ptr(),
                                               weights.a_log.const_data_ptr(),
                                               weights.dt_bias.const_data_ptr(),
                                               weights.norm_w.const_data_ptr(),
                                               batch_size,
                                               weights.key_heads,
                                               weights.value_heads,
                                               weights.gate_id,
                                               weights.wflags,
                                               qkv_s,
                                               qkv_s,
                                               /*b_stride=*/64,
                                               /*a_stride=*/64,
                                               conv_s0,
                                               state_s0,
                                               slots_s0,
                                               queue)) {
          return {out, res_out};
        }
      }

      bool launched_2s = false;
      if (uniform_ver && qkv_conv_ws != nullptr &&
          ((batch_size >= 4 && fq_resolved <= 4) ||
           (batch_size == 3 && fq_resolved >= 3 && fq_resolved <= 4)) &&
          batch_size <= 256) {
        launched_2s =
            try_launch_gdn_verify_2stage_592(y_ws,
                                             qkv_conv_ws,
                                             conv_cache.data_ptr(),
                                             ssm_cache.data_ptr(),
                                             qkv_p,
                                             z_p,
                                             b_p,
                                             a_p,
                                             tensor_ptr_or_null(starts_i32),
                                             conv_ids.const_data_ptr(),
                                             slots_2d.const_data_ptr(),
                                             accepted_i32.const_data_ptr(),
                                             initial_i8.const_data_ptr(),
                                             weights.conv_w.const_data_ptr(),
                                             weights.conv_w_t.const_data_ptr(),
                                             weights.a_log.const_data_ptr(),
                                             weights.dt_bias.const_data_ptr(),
                                             weights.norm_w.const_data_ptr(),
                                             batch_size,
                                             fq_resolved,
                                             weights.key_heads,
                                             weights.value_heads,
                                             weights.gate_id,
                                             weights.wflags,
                                             qkv_s,
                                             qkv_s,
                                             /*b_stride=*/64,
                                             /*a_stride=*/64,
                                             conv_s0,
                                             state_s0,
                                             slots_s0,
                                             queue);
      }
      if (!launched_2s) {
        launch_gdn_decode_verify_v0(y_ws,
                                    conv_cache.data_ptr(),
                                    ssm_cache.data_ptr(),
                                    qkv_p,
                                    z_p,
                                    b_p,
                                    a_p,
                                    tensor_ptr_or_null(starts_i32),
                                    conv_ids.const_data_ptr(),
                                    slots_2d.const_data_ptr(),
                                    accepted_i32.const_data_ptr(),
                                    initial_i8.const_data_ptr(),
                                    weights.conv_w.const_data_ptr(),
                                    weights.a_log.const_data_ptr(),
                                    weights.dt_bias.const_data_ptr(),
                                    weights.norm_w.const_data_ptr(),
                                    batch_size,
                                    decver_fq,
                                    iv,
                                    weights.key_heads,
                                    weights.value_heads,
                                    weights.gate_id,
                                    weights.wflags,
                                    qkv_s,
                                    qkv_s,
                                    /*b_stride=*/64,
                                    /*a_stride=*/64,
                                    conv_s0,
                                    state_s0,
                                    slots_s0,
                                    queue);
      }
      launch_gdn_fast_oproj(out.data_ptr(),
                            y_ws,
                            w_o_packed_ptr,
                            num_tokens,
                            weights.hidden_size,
                            weights.value_size,
                            queue);
      return {out, res_out};
    }
  }

  // =========================================================================
  // PATH 2: Mid/Large Decode/Verify, ALL Prefill/Mixed, & ALL 1 -> 6 Calls
  // =========================================================================
  prepare_i64_indices();
  const int32_t n_ba = 2 * weights.value_heads;
  const bool use_fused_ba =
      has_input_norm && (w_ba_packed_ptr != nullptr) && (num_tokens > 1) &&
      ((weights.hidden_size == 2560 && (num_tokens > 32 || n_ba <= 64)) ||
       (weights.hidden_size == 2048) ||
       (weights.hidden_size >= 3072 && num_tokens >= 129));
  const bool want_t128_lnip =
      has_input_norm && can_launch_gdn_fused_ln_inproj_t128(
                            weights.in_proj_qkvz_w.const_data_ptr(),
                            w_qkvz_t128_ptr,
                            w_b_packed_ptr,
                            w_a_packed_ptr,
                            num_tokens,
                            weights.hidden_size,
                            weights.qkvz_stride,
                            weights.value_heads,
                            weights.t128_k_blk,
                            weights.ba_combined);
  const bool ba_separate = use_fused_ba || want_t128_lnip;
  const int32_t n_in = ba_separate ? weights.qkvz_stride : weights.proj_stride;
  const void* w_in_nk = ba_separate ? weights.in_proj_qkvz_w.const_data_ptr()
                                    : weights.in_proj_all_w.const_data_ptr();
  // Keep the native [N,K] layout for these direct decode projections.
  // The plan cache key includes the availability of the [K,N] alternative.
  const bool prefer_native =
      decode_reads != nullptr && !ba_separate &&
      gdn_mm::use_native_projection(num_tokens, n_in, weights.hidden_size);
  const void* w_in_kn =
      prefer_native ? nullptr
                    : (ba_separate ? weights.in_proj_qkvz_w_t.const_data_ptr()
                                   : weights.in_proj_all_w_t.const_data_ptr());

  const size_t x_norm_bytes =
      has_input_norm ? align256(static_cast<size_t>(num_tokens) *
                                static_cast<size_t>(weights.hidden_size) * 2ULL)
                     : 0ULL;
  const size_t ba_bytes = ba_separate
                              ? align256(static_cast<size_t>(num_tokens) *
                                         static_cast<size_t>(n_ba) * 2ULL)
                              : 0ULL;
  const size_t xn_ba_need = x_norm_bytes + ba_bytes;
  const size_t proj_bytes = align256(static_cast<size_t>(num_tokens) *
                                     static_cast<size_t>(n_in) * 2ULL);
  const size_t y_bytes =
      align256(static_cast<size_t>(num_tokens) *
               static_cast<size_t>(weights.value_size) * 2ULL);
  const size_t qkv_ws_bytes =
      is_ver ? align256(static_cast<size_t>(num_tokens) *
                        static_cast<size_t>(weights.conv_channels) * 2ULL)
             : 0ULL;
  const size_t rest_need = proj_bytes + y_bytes + qkv_ws_bytes;

  torch::Tensor xn_ba_trans;
  uint8_t* p_xn = nullptr;
  bool xn_in_scratch = false;
  if (xn_ba_need > 0) {
    if (scratch != nullptr && xn_ba_need <= scratch_bytes) {
      p_xn = scratch;
      xn_in_scratch = true;
    } else {
      xn_ba_trans = torch::empty(
          {static_cast<int64_t>(xn_ba_need)},
          torch::TensorOptions().dtype(torch::kUInt8).device(device));
      p_xn = xn_ba_trans.data_ptr<uint8_t>();
    }
  } else {
    xn_in_scratch = (scratch != nullptr);
  }
  void* x_norm_ptr = has_input_norm ? static_cast<void*>(p_xn) : nullptr;
  const void* in_proj_act_ptr = has_input_norm
                                    ? static_cast<const void*>(x_norm_ptr)
                                    : x_c.const_data_ptr();
  void* ba_ptr =
      ba_separate ? static_cast<void*>(p_xn + x_norm_bytes) : nullptr;

  torch::Tensor out =
      torch::empty({num_tokens, weights.hidden_size}, bf16_opts);
  torch::Tensor res_out;
  if (has_input_norm) {
    res_out = torch::empty({num_tokens, weights.hidden_size}, bf16_opts);
  }

  torch::Tensor pre_trans;
  uint8_t* scratch_rem_ptr = nullptr;
  size_t scratch_rem_bytes = 0;
  void* proj_ptr = nullptr;
  void* y_ptr = nullptr;
  void* qkv_ws_ptr = nullptr;
  auto init_proj_bufs = [&]() {
    uint8_t* p_cur = nullptr;
    if (xn_in_scratch && scratch != nullptr &&
        (xn_ba_need + rest_need <= scratch_bytes)) {
      p_cur = scratch + xn_ba_need;
      scratch_rem_ptr = scratch + xn_ba_need + rest_need;
      scratch_rem_bytes = scratch_bytes - (xn_ba_need + rest_need);
    } else {
      pre_trans = torch::empty(
          {static_cast<int64_t>(rest_need)},
          torch::TensorOptions().dtype(torch::kUInt8).device(device));
      p_cur = pre_trans.data_ptr<uint8_t>();
      if (xn_in_scratch && scratch != nullptr) {
        scratch_rem_ptr = scratch + xn_ba_need;
        scratch_rem_bytes = scratch_bytes - xn_ba_need;
      }
    }
    proj_ptr = p_cur;
    p_cur += proj_bytes;
    y_ptr = p_cur;
    p_cur += y_bytes;
    qkv_ws_ptr = is_ver ? static_cast<void*>(p_cur) : nullptr;
  };

  bool used_t128_lnip = false;
  if (want_t128_lnip) {
    init_proj_bufs();
    void* a_out_ptr =
        static_cast<void*>(reinterpret_cast<uint16_t*>(ba_ptr) +
                           static_cast<int64_t>(num_tokens) *
                               static_cast<int64_t>(weights.value_heads));
    used_t128_lnip = try_launch_gdn_fused_ln_inproj_t128(
        proj_ptr,
        ba_ptr,
        a_out_ptr,
        res_out.data_ptr(),
        x_norm_ptr,
        x_c.const_data_ptr(),
        residual_in.const_data_ptr(),
        in_norm_w_c.const_data_ptr(),
        weights.in_proj_qkvz_w.const_data_ptr(),
        w_qkvz_t128_ptr,
        w_b_packed_ptr,
        w_a_packed_ptr,
        num_tokens,
        weights.hidden_size,
        weights.qkvz_stride,
        weights.value_heads,
        weights.t128_k_blk,
        eps_f32,
        in_nw_f32,
        weights.ba_combined,
        queue);
  }

  if (has_input_norm && !used_t128_lnip) {
    if (use_fused_ba) {
      launch_gemma_rmsnorm_residual_ba(x_norm_ptr,
                                       res_out.data_ptr(),
                                       ba_ptr,
                                       x_c.const_data_ptr(),
                                       residual_in.const_data_ptr(),
                                       in_norm_w_c.const_data_ptr(),
                                       w_ba_packed_ptr,
                                       num_tokens,
                                       weights.hidden_size,
                                       n_ba,
                                       eps_f32,
                                       in_nw_f32,
                                       queue);
    } else {
      CHECK(weights.hidden_size <= 16384 && (weights.hidden_size % 32) == 0)
          << "BangC GDN generic Gemma RMSNorm requires hidden_size <= 16384 "
             "and "
             "64B-aligned (hidden_size % 32 == 0), got "
          << weights.hidden_size;
      launch_gemma_rmsnorm_residual(x_norm_ptr,
                                    res_out.data_ptr(),
                                    x_c.const_data_ptr(),
                                    residual_in.const_data_ptr(),
                                    in_norm_w_c.const_data_ptr(),
                                    num_tokens,
                                    weights.hidden_size,
                                    eps_f32,
                                    in_nw_f32,
                                    queue);
    }
  }

  const bool need_mixed_split =
      (!use_decver_path && is_mix && batch_size > 1 && fq_resolved == 0);
  const bool use_t128_oproj =
      can_launch_gdn_oproj_t128(weights.o_proj_w.const_data_ptr(),
                                num_tokens,
                                weights.hidden_size,
                                weights.value_size);

  bool have_cpu_n_lead = false;
  int32_t cpu_n_lead = 0;
  bool do_mixed_dtoh = false;
  if (need_mixed_split && !capturing) {
    have_cpu_n_lead =
        try_compute_n_lead_from_cpu(starts_cpu, batch_size, cpu_n_lead);
    if (!have_cpu_n_lead && !capturing) {
      do_mixed_dtoh = true;
    }
  }

  // Per-stream CNNL handle is bound to `queue` once in get_cnnl_ctx.

  bool starts_dtoh_issued = false;
  if (do_mixed_dtoh && (batch_size + 1 <= kMaxPinnedStarts)) {
    CHECK(starts_i32.defined()) << "BangC GDN mixed phase requires starts";
    ensure_copy_ctx(ctx, dev_id);
    CHECK_EQ(cnrtPlaceNotifier(ctx.starts_evt, queue), cnrtSuccess);
    CHECK_EQ(cnrtQueueWaitNotifier(
                 ctx.starts_evt, ctx.copy_queue, CNRT_NOTIFIER_WAIT_DEFAULT),
             cnrtSuccess);
    CHECK_EQ(
        cnrtMemcpyAsync(ctx.h_starts_pinned,
                        starts_i32.data_ptr(),
                        static_cast<size_t>(batch_size + 1) * sizeof(int32_t),
                        ctx.copy_queue,
                        cnrtMemcpyDevToHost),
        cnrtSuccess);
    starts_dtoh_issued = true;
  }

  const size_t plan_ws_cap =
      (mm_ws_bytes > 0) ? mm_ws_bytes : static_cast<size_t>(kMatMulWsBytes);
  const MatMulPlan* plan_in = nullptr;
  const MatMulPlan* plan_o = nullptr;
  if (!used_t128_lnip) {
    plan_in = get_or_create_mm_plan(ctx,
                                    dev_id,
                                    num_tokens,
                                    n_in,
                                    weights.hidden_size,
                                    w_in_kn != nullptr,
                                    plan_ws_cap);
    CHECK(plan_in != nullptr)
        << "BangC GDN failed to create CNNL in_proj MatMul plan";
  }
  if (!use_t128_oproj) {
    plan_o = get_or_create_mm_plan(ctx,
                                   dev_id,
                                   num_tokens,
                                   weights.hidden_size,
                                   weights.value_size,
                                   weights.o_proj_w_t.defined(),
                                   plan_ws_cap);
    CHECK(plan_o != nullptr)
        << "BangC GDN failed to create CNNL o_proj MatMul plan";
  }

  if (!want_t128_lnip) {
    init_proj_bufs();
  }

  torch::Tensor mm_ws_trans;
  void* active_mm_ws = mm_ws_ptr;
  if (!used_t128_lnip || !use_t128_oproj) {
    const size_t max_mm_ws =
        std::max(used_t128_lnip ? static_cast<size_t>(0) : plan_in->ws_size,
                 use_t128_oproj ? static_cast<size_t>(0) : plan_o->ws_size);
    if (max_mm_ws > mm_ws_bytes) {
      mm_ws_trans = torch::empty(
          {static_cast<int64_t>(max_mm_ws)},
          torch::TensorOptions().dtype(torch::kUInt8).device(device));
      active_mm_ws = mm_ws_trans.data_ptr<uint8_t>();
    }
  }

  // Stage (1)+(2): Tuned CNNL MatMul / MatMulEx
  if (!used_t128_lnip) {
    exec_mm_plan(ctx,
                 plan_in,
                 in_proj_act_ptr,
                 w_in_nk,
                 w_in_kn,
                 proj_ptr,
                 active_mm_ws);
  }

  const uint16_t* proj_u16 = reinterpret_cast<const uint16_t*>(proj_ptr);
  const void* qkv = proj_u16;
  const void* z = proj_u16 + weights.conv_channels;
  const void* b_in =
      ba_separate ? ba_ptr
                  : static_cast<const void*>(proj_u16 + weights.conv_channels +
                                             weights.value_size);
  const void* a_in =
      ba_separate
          ? static_cast<const void*>(
                reinterpret_cast<const uint16_t*>(ba_ptr) +
                static_cast<int64_t>(num_tokens) *
                    static_cast<int64_t>(weights.value_heads))
          : static_cast<const void*>(proj_u16 + weights.conv_channels +
                                     weights.value_size + weights.value_heads);
  const int64_t qkv_s = static_cast<int64_t>(n_in);
  const int64_t ba_s = ba_separate ? static_cast<int64_t>(weights.value_heads)
                                   : static_cast<int64_t>(n_in);

  bool fused_dec_oproj_done = false;
  if (use_decver_path) {
    const int32_t iv = is_ver ? 1 : 0;
    bool launched_fast = false;
    if ((iv == 0) && fq_resolved == 1) {
      if (batch_size <= 64 && (batch_size > 32 || !has_input_norm)) {
        if (weights.hidden_size != 5120 && w_o_packed_ptr != nullptr) {
          fused_dec_oproj_done = try_launch_gdn_fused_dec_oproj_v2(
              out.data_ptr(),
              w_o_packed_ptr,
              weights.hidden_size,
              y_ptr,
              conv_cache.data_ptr(),
              ssm_cache.data_ptr(),
              qkv,
              z,
              b_in,
              a_in,
              conv_ids.const_data_ptr(),
              slots_2d.const_data_ptr(),
              accepted_i32.const_data_ptr(),
              initial_i8.const_data_ptr(),
              weights.conv_w.const_data_ptr(),
              weights.conv_w_t.const_data_ptr(),
              weights.a_log.const_data_ptr(),
              weights.dt_bias.const_data_ptr(),
              weights.norm_w.const_data_ptr(),
              batch_size,
              weights.key_heads,
              weights.value_heads,
              weights.gate_id,
              weights.wflags,
              qkv_s,
              qkv_s,
              ba_s,
              ba_s,
              conv_s0,
              state_s0,
              slots_s0,
              queue,
              decode_reads);
        }
        launched_fast = fused_dec_oproj_done;
      }
      if (!launched_fast) {
        launched_fast =
            try_launch_gdn_decode_v2(y_ptr,
                                     conv_cache.data_ptr(),
                                     ssm_cache.data_ptr(),
                                     qkv,
                                     z,
                                     b_in,
                                     a_in,
                                     conv_ids.const_data_ptr(),
                                     slots_2d.const_data_ptr(),
                                     accepted_i32.const_data_ptr(),
                                     initial_i8.const_data_ptr(),
                                     weights.conv_w.const_data_ptr(),
                                     weights.conv_w_t.const_data_ptr(),
                                     weights.a_log.const_data_ptr(),
                                     weights.dt_bias.const_data_ptr(),
                                     weights.norm_w.const_data_ptr(),
                                     batch_size,
                                     weights.key_heads,
                                     weights.value_heads,
                                     weights.gate_id,
                                     weights.wflags,
                                     qkv_s,
                                     qkv_s,
                                     ba_s,
                                     ba_s,
                                     conv_s0,
                                     state_s0,
                                     slots_s0,
                                     queue,
                                     decode_reads,
                                     packed_plan);
      }
    } else if (uniform_ver && qkv_ws_ptr != nullptr && fq_resolved <= 4 &&
               batch_size <= 256) {
      launched_fast =
          try_launch_gdn_verify_2stage_592(y_ptr,
                                           qkv_ws_ptr,
                                           conv_cache.data_ptr(),
                                           ssm_cache.data_ptr(),
                                           qkv,
                                           z,
                                           b_in,
                                           a_in,
                                           tensor_ptr_or_null(starts_i32),
                                           conv_ids.const_data_ptr(),
                                           slots_2d.const_data_ptr(),
                                           accepted_i32.const_data_ptr(),
                                           initial_i8.const_data_ptr(),
                                           weights.conv_w.const_data_ptr(),
                                           weights.conv_w_t.const_data_ptr(),
                                           weights.a_log.const_data_ptr(),
                                           weights.dt_bias.const_data_ptr(),
                                           weights.norm_w.const_data_ptr(),
                                           batch_size,
                                           fq_resolved,
                                           weights.key_heads,
                                           weights.value_heads,
                                           weights.gate_id,
                                           weights.wflags,
                                           qkv_s,
                                           qkv_s,
                                           ba_s,
                                           ba_s,
                                           conv_s0,
                                           state_s0,
                                           slots_s0,
                                           queue);
    }
    if (!launched_fast) {
      CHECK(decode_reads == nullptr)
          << "Direct decode requires the fused decode kernel";
      launch_gdn_decode_verify_v0(y_ptr,
                                  conv_cache.data_ptr(),
                                  ssm_cache.data_ptr(),
                                  qkv,
                                  z,
                                  b_in,
                                  a_in,
                                  tensor_ptr_or_null(starts_i32),
                                  conv_ids.const_data_ptr(),
                                  slots_2d.const_data_ptr(),
                                  accepted_i32.const_data_ptr(),
                                  initial_i8.const_data_ptr(),
                                  weights.conv_w.const_data_ptr(),
                                  weights.a_log.const_data_ptr(),
                                  weights.dt_bias.const_data_ptr(),
                                  weights.norm_w.const_data_ptr(),
                                  batch_size,
                                  decver_fq,
                                  iv,
                                  weights.key_heads,
                                  weights.value_heads,
                                  weights.gate_id,
                                  weights.wflags,
                                  qkv_s,
                                  qkv_s,
                                  ba_s,
                                  ba_s,
                                  conv_s0,
                                  state_s0,
                                  slots_s0,
                                  queue);
    }
  } else {
    CHECK(starts_i32.defined())
        << "BangC GDN prefill/mixed phase requires starts (cu_seqlens)";
    int32_t n_lead = 0;
    if (have_cpu_n_lead) {
      n_lead = cpu_n_lead;
    } else if (do_mixed_dtoh) {
      if (starts_dtoh_issued) {
        CHECK_EQ(cnrtQueueSync(ctx.copy_queue), cnrtSuccess);
        const int32_t* bounds = ctx.h_starts_pinned;
        while (n_lead < batch_size &&
               (bounds[n_lead + 1] - bounds[n_lead]) == 1) {
          ++n_lead;
        }
      } else {
        std::vector<int32_t> bounds(static_cast<size_t>(batch_size) + 1);
        CHECK_EQ(cnrtMemcpyAsync(
                     bounds.data(),
                     starts_i32.data_ptr(),
                     static_cast<size_t>(batch_size + 1) * sizeof(int32_t),
                     queue,
                     cnrtMemcpyDevToHost),
                 cnrtSuccess);
        CHECK_EQ(cnrtQueueSync(queue), cnrtSuccess);
        while (n_lead < batch_size &&
               (bounds[n_lead + 1] - bounds[n_lead]) == 1) {
          ++n_lead;
        }
      }
    }

    const int32_t num_slots = static_cast<int32_t>(ssm_cache.size(0));
    const int32_t* starts_p = starts_i32.const_data_ptr<int32_t>();
    const int64_t* cidx_p = conv_ids.const_data_ptr<int64_t>();
    const int64_t* slots_p = slots_2d.const_data_ptr<int64_t>();
    const int32_t* acc_p = accepted_i32.const_data_ptr<int32_t>();
    const bool* init_p = static_cast<const bool*>(initial_i8.const_data_ptr());
    float* state_p = ssm_cache.data_ptr<float>();

    if (0 < n_lead && n_lead < batch_size) {
      if (!try_launch_gdn_decode_v2(y_ptr,
                                    conv_cache.data_ptr(),
                                    ssm_cache.data_ptr(),
                                    qkv,
                                    z,
                                    b_in,
                                    a_in,
                                    cidx_p,
                                    slots_p,
                                    acc_p,
                                    init_p,
                                    weights.conv_w.const_data_ptr(),
                                    weights.conv_w_t.const_data_ptr(),
                                    weights.a_log.const_data_ptr(),
                                    weights.dt_bias.const_data_ptr(),
                                    weights.norm_w.const_data_ptr(),
                                    n_lead,
                                    weights.key_heads,
                                    weights.value_heads,
                                    weights.gate_id,
                                    weights.wflags,
                                    qkv_s,
                                    qkv_s,
                                    ba_s,
                                    ba_s,
                                    conv_s0,
                                    state_s0,
                                    slots_s0,
                                    queue)) {
        launch_gdn_decode_verify_v0(y_ptr,
                                    conv_cache.data_ptr(),
                                    ssm_cache.data_ptr(),
                                    qkv,
                                    z,
                                    b_in,
                                    a_in,
                                    starts_p,
                                    cidx_p,
                                    slots_p,
                                    acc_p,
                                    init_p,
                                    weights.conv_w.const_data_ptr(),
                                    weights.a_log.const_data_ptr(),
                                    weights.dt_bias.const_data_ptr(),
                                    weights.norm_w.const_data_ptr(),
                                    n_lead,
                                    /*fixed_q=*/1,
                                    /*is_verify=*/0,
                                    weights.key_heads,
                                    weights.value_heads,
                                    weights.gate_id,
                                    weights.wflags,
                                    qkv_s,
                                    qkv_s,
                                    ba_s,
                                    ba_s,
                                    conv_s0,
                                    state_s0,
                                    slots_s0,
                                    queue);
      }

      const uint16_t* qkv_u16 = static_cast<const uint16_t*>(qkv);
      const uint16_t* z_u16 = static_cast<const uint16_t*>(z);
      const uint16_t* b_u16 = static_cast<const uint16_t*>(b_in);
      const uint16_t* a_u16 = static_cast<const uint16_t*>(a_in);
      uint16_t* y_u16 = static_cast<uint16_t*>(y_ptr);

      run_prefill_592_seg(
          queue,
          device,
          y_u16 + static_cast<int64_t>(n_lead) * weights.value_size,
          qkv_u16 + static_cast<int64_t>(n_lead) * qkv_s,
          qkv_s,
          z_u16 + static_cast<int64_t>(n_lead) * qkv_s,
          qkv_s,
          b_u16 + static_cast<int64_t>(n_lead) * ba_s,
          ba_s,
          a_u16 + static_cast<int64_t>(n_lead) * ba_s,
          ba_s,
          starts_p + n_lead,
          cidx_p + n_lead,
          slots_p + static_cast<int64_t>(n_lead) * slots_s0,
          slots_s0,
          acc_p + n_lead,
          init_p + n_lead,
          conv_cache.data_ptr(),
          conv_s0,
          state_p,
          num_slots,
          state_s0,
          weights,
          batch_size - n_lead,
          num_tokens - n_lead,
          n_lead,
          scratch_rem_ptr,
          scratch_rem_bytes);
    } else {
      run_prefill_592_seg(queue,
                          device,
                          y_ptr,
                          qkv,
                          qkv_s,
                          z,
                          qkv_s,
                          b_in,
                          ba_s,
                          a_in,
                          ba_s,
                          starts_p,
                          cidx_p,
                          slots_p,
                          slots_s0,
                          acc_p,
                          init_p,
                          conv_cache.data_ptr(),
                          conv_s0,
                          state_p,
                          num_slots,
                          state_s0,
                          weights,
                          batch_size,
                          num_tokens,
                          /*t_offset=*/0,
                          scratch_rem_ptr,
                          scratch_rem_bytes);
    }
  }

  // Stage (6): Fast o_proj / zero-repack T128 o_proj / Tuned CNNL MatMul
  if (!fused_dec_oproj_done) {
    if (num_tokens <= 32 && w_o_packed_ptr != nullptr &&
        static_cast<int64_t>(num_tokens) *
                static_cast<int64_t>(weights.hidden_size) <=
            262144LL &&
        (weights.hidden_size <= 3584 || weights.value_size > 4096)) {
      launch_gdn_fast_oproj(out.data_ptr(),
                            y_ptr,
                            w_o_packed_ptr,
                            num_tokens,
                            weights.hidden_size,
                            weights.value_size,
                            queue);
    } else if (!use_t128_oproj ||
               !try_launch_gdn_oproj_t128(out.data_ptr(),
                                          y_ptr,
                                          weights.o_proj_w.const_data_ptr(),
                                          num_tokens,
                                          weights.hidden_size,
                                          weights.value_size,
                                          queue)) {
      if (plan_o == nullptr) {
        plan_o = get_or_create_mm_plan(ctx,
                                       dev_id,
                                       num_tokens,
                                       weights.hidden_size,
                                       weights.value_size,
                                       weights.o_proj_w_t.defined(),
                                       plan_ws_cap);
        CHECK(plan_o != nullptr)
            << "BangC GDN failed to create fallback CNNL o_proj MatMul plan";
        const size_t active_mm_ws_bytes =
            mm_ws_trans.defined() ? static_cast<size_t>(mm_ws_trans.numel())
                                  : mm_ws_bytes;
        if (plan_o->ws_size > active_mm_ws_bytes) {
          mm_ws_trans = torch::empty(
              {static_cast<int64_t>(plan_o->ws_size)},
              torch::TensorOptions().dtype(torch::kUInt8).device(device));
          active_mm_ws = mm_ws_trans.data_ptr<uint8_t>();
        }
      }
      exec_mm_plan(ctx,
                   plan_o,
                   y_ptr,
                   weights.o_proj_w.const_data_ptr(),
                   weights.o_proj_w_t.const_data_ptr(),
                   out.data_ptr(),
                   active_mm_ws);
    }
  }

  if (has_input_norm) {
    return {out, res_out};
  }
  return {out, std::nullopt};
}

torch::Tensor gdn_recurrence_forward(
    const torch::Tensor& qkv,
    const torch::Tensor& z,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const GdnCommWeights& weights,
    torch::Tensor conv_cache,
    torch::Tensor ssm_cache,
    const torch::Tensor& conv_indices,
    const torch::Tensor& slots,
    const std::optional<torch::Tensor>& starts,
    const std::optional<torch::Tensor>& accepted,
    const std::optional<torch::Tensor>& initial,
    GdnPhase phase,
    int32_t fixed_query,
    const std::optional<torch::Tensor>& starts_cpu,
    const torch::Tensor& decode_read_indices) {
  CHECK(qkv.defined() && z.defined() && b.defined() && a.defined() &&
        conv_indices.defined() && slots.defined())
      << "BangC GDN recurrence inputs must be defined";
  const torch::Device device = qkv.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  CHECK(z.device() == device && b.device() == device && a.device() == device &&
        conv_indices.device() == device && slots.device() == device)
      << "BangC GDN recurrence inputs must reside on " << device;
  CHECK(weights.conv_w.defined() && weights.conv_w.device() == device)
      << "BangC GDN weights must reside on " << device;
  torch::DeviceGuard guard(device);

  CHECK_EQ(qkv.dim(), 2) << "BangC GDN expects 2D qkv [T, C]";
  CHECK_EQ(qkv.size(1), weights.conv_channels)
      << "BangC GDN qkv channel mismatch";
  CHECK_EQ(z.dim(), 2) << "BangC GDN expects 2D z [T, V]";
  CHECK_EQ(z.size(0), qkv.size(0));
  CHECK_EQ(z.size(1), weights.value_size) << "BangC GDN z channel mismatch";
  CHECK_EQ(b.dim(), 2) << "BangC GDN expects 2D b [T, Hv]";
  CHECK_EQ(b.size(0), qkv.size(0));
  CHECK_EQ(b.size(1), weights.value_heads) << "BangC GDN b head mismatch";
  CHECK_EQ(a.dim(), 2) << "BangC GDN expects 2D a [T, Hv]";
  CHECK_EQ(a.size(0), qkv.size(0));
  CHECK_EQ(a.size(1), weights.value_heads) << "BangC GDN a head mismatch";

  check_gdn_cache(ssm_cache, device, weights.value_heads);
  CHECK(conv_cache.defined() && conv_cache.device() == device)
      << "BangC GDN requires conv_cache on " << device;
  CHECK_EQ(conv_cache.scalar_type(), torch::kBFloat16)
      << "BangC GDN requires bfloat16 conv_cache";
  CHECK(conv_cache.is_contiguous())
      << "BangC GDN requires contiguous conv_cache";
  CHECK_EQ(conv_cache.dim(), 3)
      << "BangC GDN expects 3D conv_cache [num_slots, state_len, C]";
  CHECK_EQ(conv_cache.size(2), weights.conv_channels)
      << "BangC GDN conv_cache channel mismatch";
  CHECK_GE(conv_cache.size(1), 3)
      << "BangC GDN conv_cache state_len must be >= 3";

  CHECK_LE(qkv.size(0), std::numeric_limits<int32_t>::max());
  CHECK_LE(conv_indices.numel(), std::numeric_limits<int32_t>::max());
  CHECK_LE(ssm_cache.size(0), std::numeric_limits<int32_t>::max());
  const int32_t num_tokens = static_cast<int32_t>(qkv.size(0));
  const int32_t batch_size = static_cast<int32_t>(conv_indices.numel());
  const torch::TensorOptions bf16_opts =
      torch::TensorOptions().dtype(torch::kBFloat16).device(device);

  if (num_tokens == 0 || batch_size == 0) {
    torch::Tensor y = torch::empty({num_tokens, weights.value_size}, bf16_opts);
    if (phase == GdnPhase::PREFILL && num_tokens == 0 && batch_size > 0 &&
        ssm_cache.size(0) > 0 && initial.has_value() && initial->defined()) {
      CHECK_EQ(initial->device(), device);
      CHECK_GE(initial->numel(), batch_size);
      CHECK(slots.dim() == 1 || (slots.dim() == 2 && slots.size(1) > 0));
      CHECK_EQ(slots.size(0), batch_size);
      torch::Tensor slots_1d =
          (slots.dim() == 2 ? slots.select(/*dim=*/1, /*index=*/0) : slots)
              .to(torch::kInt64)
              .contiguous();
      torch::Tensor init_b = initial->to(torch::kBool)
                                 .reshape({-1})
                                 .narrow(/*dim=*/0, /*start=*/0, batch_size)
                                 .contiguous();
      torch::Tensor valid_reset = (slots_1d > 0) &
                                  (slots_1d < ssm_cache.size(0)) &
                                  init_b.logical_not();
      torch::Tensor safe_idx =
          torch::where(valid_reset, slots_1d, torch::zeros_like(slots_1d));
      torch::Tensor orig = ssm_cache.index_select(/*dim=*/0, safe_idx);
      torch::Tensor updated =
          torch::where(valid_reset.view({batch_size, 1, 1, 1}),
                       torch::zeros_like(orig),
                       orig);
      ssm_cache.index_copy_(/*dim=*/0, safe_idx, updated);
    }
    return y;
  }

  auto as_row_bf16 = [](const torch::Tensor& tensor) -> torch::Tensor {
    if (tensor.scalar_type() == torch::kBFloat16 && tensor.stride(0) >= 0 &&
        tensor.stride(1) == 1) {
      return tensor;
    }
    return tensor.to(torch::kBFloat16).contiguous();
  };
  torch::Tensor qkv_c = as_row_bf16(qkv);
  torch::Tensor z_c = as_row_bf16(z);
  torch::Tensor b_c = as_row_bf16(b);
  torch::Tensor a_c = as_row_bf16(a);

  const int32_t dev_id = static_cast<int32_t>(device.index());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(dev_id);
  const bool capturing = is_queue_capturing(queue);
  CnnlDevCtx& ctx = get_cnnl_ctx(dev_id, queue);
  ensure_dev_buffers(ctx, device, capturing);

  uint8_t* scratch = ctx.flat_scratch.defined()
                         ? ctx.flat_scratch.data_ptr<uint8_t>()
                         : nullptr;
  const size_t scratch_bytes = ctx.flat_scratch.defined()
                                   ? static_cast<size_t>(kFlatScratchBytes)
                                   : 0ULL;

  torch::Tensor conv_ids = conv_indices.to(torch::kInt64).contiguous();
  const bool shared_ids = slots.dim() == 1 && slots.is_contiguous() &&
                          conv_indices.is_contiguous() &&
                          slots.scalar_type() == conv_indices.scalar_type() &&
                          slots.numel() == conv_indices.numel() &&
                          slots.data_ptr() == conv_indices.data_ptr();
  torch::Tensor slots_2d =
      shared_ids ? conv_ids : slots.to(torch::kInt64).contiguous();
  if (slots_2d.dim() == 1) {
    slots_2d = slots_2d.unsqueeze(/*dim=*/1);
  }
  CHECK_EQ(slots_2d.dim(), 2);
  CHECK_EQ(slots_2d.size(0), batch_size);
  CHECK_LE(slots_2d.size(1), std::numeric_limits<int32_t>::max());

  torch::Tensor starts_i32;
  if (starts.has_value() && starts->defined()) {
    CHECK_EQ(starts->device(), device);
    CHECK_GE(starts->numel(), static_cast<int64_t>(batch_size) + 1);
    starts_i32 =
        (starts->scalar_type() == torch::kInt32 && starts->is_contiguous())
            ? *starts
            : starts->to(torch::kInt32).contiguous();
  }

  torch::Tensor accepted_i32;
  if (accepted.has_value() && accepted->defined()) {
    CHECK_EQ(accepted->device(), device);
    CHECK_GE(accepted->numel(), batch_size);
    accepted_i32 =
        (accepted->scalar_type() == torch::kInt32 && accepted->is_contiguous())
            ? *accepted
            : accepted->to(torch::kInt32).contiguous();
  } else if (ctx.ones_i32.defined() && batch_size <= kCachedOnesElems) {
    accepted_i32 = ctx.ones_i32.narrow(/*dim=*/0, /*start=*/0, batch_size);
  } else {
    accepted_i32 =
        torch::ones({batch_size},
                    torch::TensorOptions().dtype(torch::kInt32).device(device));
  }

  torch::Tensor initial_i8;
  if (initial.has_value() && initial->defined()) {
    CHECK_EQ(initial->device(), device);
    CHECK_GE(initial->numel(), batch_size);
    if ((initial->scalar_type() == torch::kBool ||
         initial->scalar_type() == torch::kInt8) &&
        initial->is_contiguous()) {
      initial_i8 = *initial;
    } else {
      initial_i8 = initial->to(torch::kBool).contiguous();
    }
  } else if (ctx.ones_bool.defined() && batch_size <= kCachedOnesElems) {
    initial_i8 = ctx.ones_bool.narrow(/*dim=*/0, /*start=*/0, batch_size);
  } else {
    initial_i8 =
        torch::ones({batch_size},
                    torch::TensorOptions().dtype(torch::kBool).device(device));
  }

  const bool is_dec = (phase == GdnPhase::DECODE);
  const bool is_ver = (phase == GdnPhase::VERIFY);
  const bool is_decver = is_dec || is_ver;
  const bool is_mix = (phase == GdnPhase::MIXED);

  const int32_t fq_resolved =
      is_dec ? ((fixed_query > 0) ? fixed_query : 1)
             : (is_ver ? ((fixed_query > 0)
                              ? fixed_query
                              : static_cast<int32_t>(slots_2d.size(1)))
                       : 0);
  const bool uniform_ver =
      is_ver && (fq_resolved >= 1) &&
      (num_tokens == static_cast<int64_t>(batch_size) * fq_resolved);
  CHECK(!is_dec || num_tokens == static_cast<int64_t>(batch_size) * fq_resolved)
      << "BangC GDN decode requires num_tokens == batch_size * fixed_query";
  const int32_t decver_fq =
      is_ver ? (uniform_ver ? fq_resolved : 0) : fq_resolved;
  CHECK(!is_ver || uniform_ver || starts_i32.defined())
      << "BangC GDN non-uniform verify phase requires starts";

  const int64_t* decode_reads = nullptr;
  bool packed_plan = false;
  if (decode_read_indices.defined()) {
    CHECK(is_dec && fq_resolved == 1 && batch_size <= 512 &&
          weights.value_heads <= 64 && ssm_cache.size(0) == conv_cache.size(0));
    packed_plan = batch_size == kGdnPackedRows && weights.key_heads == 2 &&
                  weights.value_heads == 6 &&
                  decode_read_indices.numel() == kGdnPackedSize;
    CHECK(decode_read_indices.device() == device &&
          decode_read_indices.scalar_type() == torch::kInt64 &&
          decode_read_indices.is_contiguous() &&
          (packed_plan || decode_read_indices.numel() == batch_size));
    decode_reads = decode_read_indices.const_data_ptr<int64_t>();
    if (packed_plan) {
      if (weights.gate_id == static_cast<int32_t>(GdnGateType::SIGMOID) &&
          slots_2d.stride(0) == 1) {
        decode_reads += kGdnTaggedOffset;
      } else {
        launch_gdn_stage_conflicts(
            conv_cache.data_ptr(),
            conv_cache.stride(0) * conv_cache.element_size(),
            ssm_cache.data_ptr(),
            ssm_cache.stride(0) * ssm_cache.element_size(),
            decode_reads + kGdnReadsOffset,
            conv_ids.const_data_ptr<int64_t>(),
            reinterpret_cast<const int32_t*>(decode_reads + kGdnConflictOffset),
            batch_size,
            queue);
      }
    }
    const bool snapshot_candidate =
        !packed_plan && conv_cache.size(1) == 3 &&
        ((batch_size == 1 && weights.key_heads == 8 &&
          weights.value_heads == 16) ||
         ((batch_size == 1 || batch_size == 2 || batch_size == 4 ||
           batch_size == 8) &&
          weights.key_heads == 2 && weights.value_heads == 6));
    if (snapshot_candidate && slots_2d.stride(0) != 1) {
      const int64_t* writes = conv_ids.const_data_ptr<int64_t>();
      launch_gdn_stage_conflicts(
          conv_cache.data_ptr(),
          conv_cache.stride(0) * conv_cache.element_size(),
          ssm_cache.data_ptr(),
          ssm_cache.stride(0) * ssm_cache.element_size(),
          decode_reads,
          writes,
          /*conflict=*/nullptr,
          batch_size,
          queue);
      decode_reads = writes;
    }
  }

  const int64_t conv_s0 = conv_cache.stride(0);
  const int64_t state_s0 = ssm_cache.stride(0);
  const int64_t slots_s0 = slots_2d.stride(0);
  const int64_t qkv_s = qkv_c.stride(0);
  const int64_t z_s = z_c.stride(0);
  const int64_t b_s = b_c.stride(0);
  const int64_t a_s = a_c.stride(0);

  torch::Tensor y = torch::empty({num_tokens, weights.value_size}, bf16_opts);
  void* y_ptr = y.data_ptr();

  if (is_decver) {
    const int32_t iv = is_ver ? 1 : 0;
    bool launched_fast = false;
    if ((iv == 0) && fq_resolved == 1) {
      launched_fast =
          try_launch_gdn_decode_v2(y_ptr,
                                   conv_cache.data_ptr(),
                                   ssm_cache.data_ptr(),
                                   qkv_c.const_data_ptr(),
                                   z_c.const_data_ptr(),
                                   b_c.const_data_ptr(),
                                   a_c.const_data_ptr(),
                                   conv_ids.const_data_ptr(),
                                   slots_2d.const_data_ptr(),
                                   accepted_i32.const_data_ptr(),
                                   initial_i8.const_data_ptr(),
                                   weights.conv_w.const_data_ptr(),
                                   weights.conv_w_t.const_data_ptr(),
                                   weights.a_log.const_data_ptr(),
                                   weights.dt_bias.const_data_ptr(),
                                   weights.norm_w.const_data_ptr(),
                                   batch_size,
                                   weights.key_heads,
                                   weights.value_heads,
                                   weights.gate_id,
                                   weights.wflags,
                                   qkv_s,
                                   z_s,
                                   b_s,
                                   a_s,
                                   conv_s0,
                                   state_s0,
                                   slots_s0,
                                   queue,
                                   decode_reads,
                                   packed_plan);
    } else if (uniform_ver && fq_resolved <= 4 && batch_size <= 256) {
      const size_t qkv_ws_bytes =
          align256(static_cast<size_t>(num_tokens) *
                   static_cast<size_t>(weights.conv_channels) * 2ULL);
      torch::Tensor qkv_ws_trans;
      void* qkv_ws_ptr = nullptr;
      if (scratch != nullptr && qkv_ws_bytes <= scratch_bytes) {
        qkv_ws_ptr = scratch;
      } else {
        qkv_ws_trans = torch::empty(
            {static_cast<int64_t>(qkv_ws_bytes)},
            torch::TensorOptions().dtype(torch::kUInt8).device(device));
        qkv_ws_ptr = qkv_ws_trans.data_ptr();
      }
      launched_fast =
          try_launch_gdn_verify_2stage_592(y_ptr,
                                           qkv_ws_ptr,
                                           conv_cache.data_ptr(),
                                           ssm_cache.data_ptr(),
                                           qkv_c.const_data_ptr(),
                                           z_c.const_data_ptr(),
                                           b_c.const_data_ptr(),
                                           a_c.const_data_ptr(),
                                           tensor_ptr_or_null(starts_i32),
                                           conv_ids.const_data_ptr(),
                                           slots_2d.const_data_ptr(),
                                           accepted_i32.const_data_ptr(),
                                           initial_i8.const_data_ptr(),
                                           weights.conv_w.const_data_ptr(),
                                           weights.conv_w_t.const_data_ptr(),
                                           weights.a_log.const_data_ptr(),
                                           weights.dt_bias.const_data_ptr(),
                                           weights.norm_w.const_data_ptr(),
                                           batch_size,
                                           fq_resolved,
                                           weights.key_heads,
                                           weights.value_heads,
                                           weights.gate_id,
                                           weights.wflags,
                                           qkv_s,
                                           z_s,
                                           b_s,
                                           a_s,
                                           conv_s0,
                                           state_s0,
                                           slots_s0,
                                           queue);
    }
    if (!launched_fast) {
      CHECK(decode_reads == nullptr) << "Direct decode requires the 592 kernel";
      launch_gdn_decode_verify_v0(y_ptr,
                                  conv_cache.data_ptr(),
                                  ssm_cache.data_ptr(),
                                  qkv_c.const_data_ptr(),
                                  z_c.const_data_ptr(),
                                  b_c.const_data_ptr(),
                                  a_c.const_data_ptr(),
                                  tensor_ptr_or_null(starts_i32),
                                  conv_ids.const_data_ptr(),
                                  slots_2d.const_data_ptr(),
                                  accepted_i32.const_data_ptr(),
                                  initial_i8.const_data_ptr(),
                                  weights.conv_w.const_data_ptr(),
                                  weights.a_log.const_data_ptr(),
                                  weights.dt_bias.const_data_ptr(),
                                  weights.norm_w.const_data_ptr(),
                                  batch_size,
                                  decver_fq,
                                  iv,
                                  weights.key_heads,
                                  weights.value_heads,
                                  weights.gate_id,
                                  weights.wflags,
                                  qkv_s,
                                  z_s,
                                  b_s,
                                  a_s,
                                  conv_s0,
                                  state_s0,
                                  slots_s0,
                                  queue);
    }
    return y;
  }

  CHECK(starts_i32.defined())
      << "BangC GDN prefill/mixed phase requires starts (cu_seqlens)";
  int32_t n_lead = 0;
  const bool need_mixed_split = (is_mix && batch_size > 1 && fq_resolved == 0);
  if (need_mixed_split && !capturing) {
    if (!try_compute_n_lead_from_cpu(starts_cpu, batch_size, n_lead)) {
      std::vector<int32_t> bounds(static_cast<size_t>(batch_size) + 1);
      CHECK_EQ(cnrtMemcpyAsync(
                   bounds.data(),
                   starts_i32.data_ptr(),
                   (static_cast<size_t>(batch_size) + 1) * sizeof(int32_t),
                   queue,
                   cnrtMemcpyDevToHost),
               cnrtSuccess);
      CHECK_EQ(cnrtQueueSync(queue), cnrtSuccess);
      while (n_lead < batch_size &&
             (bounds[n_lead + 1] - bounds[n_lead]) == 1) {
        ++n_lead;
      }
    }
  }

  const int32_t num_slots = static_cast<int32_t>(ssm_cache.size(0));
  const int32_t* starts_p = starts_i32.const_data_ptr<int32_t>();
  const int64_t* cidx_p = conv_ids.const_data_ptr<int64_t>();
  const int64_t* slots_p = slots_2d.const_data_ptr<int64_t>();
  const int32_t* acc_p = accepted_i32.const_data_ptr<int32_t>();
  const bool* init_p = static_cast<const bool*>(initial_i8.const_data_ptr());
  float* state_p = ssm_cache.data_ptr<float>();

  if (0 < n_lead && n_lead < batch_size) {
    if (!try_launch_gdn_decode_v2(y_ptr,
                                  conv_cache.data_ptr(),
                                  ssm_cache.data_ptr(),
                                  qkv_c.const_data_ptr(),
                                  z_c.const_data_ptr(),
                                  b_c.const_data_ptr(),
                                  a_c.const_data_ptr(),
                                  cidx_p,
                                  slots_p,
                                  acc_p,
                                  init_p,
                                  weights.conv_w.const_data_ptr(),
                                  weights.conv_w_t.const_data_ptr(),
                                  weights.a_log.const_data_ptr(),
                                  weights.dt_bias.const_data_ptr(),
                                  weights.norm_w.const_data_ptr(),
                                  n_lead,
                                  weights.key_heads,
                                  weights.value_heads,
                                  weights.gate_id,
                                  weights.wflags,
                                  qkv_s,
                                  z_s,
                                  b_s,
                                  a_s,
                                  conv_s0,
                                  state_s0,
                                  slots_s0,
                                  queue)) {
      launch_gdn_decode_verify_v0(y_ptr,
                                  conv_cache.data_ptr(),
                                  ssm_cache.data_ptr(),
                                  qkv_c.const_data_ptr(),
                                  z_c.const_data_ptr(),
                                  b_c.const_data_ptr(),
                                  a_c.const_data_ptr(),
                                  starts_p,
                                  cidx_p,
                                  slots_p,
                                  acc_p,
                                  init_p,
                                  weights.conv_w.const_data_ptr(),
                                  weights.a_log.const_data_ptr(),
                                  weights.dt_bias.const_data_ptr(),
                                  weights.norm_w.const_data_ptr(),
                                  n_lead,
                                  /*fixed_q=*/1,
                                  /*is_verify=*/0,
                                  weights.key_heads,
                                  weights.value_heads,
                                  weights.gate_id,
                                  weights.wflags,
                                  qkv_s,
                                  z_s,
                                  b_s,
                                  a_s,
                                  conv_s0,
                                  state_s0,
                                  slots_s0,
                                  queue);
    }
    const uint16_t* qkv_u16 =
        static_cast<const uint16_t*>(qkv_c.const_data_ptr());
    const uint16_t* z_u16 = static_cast<const uint16_t*>(z_c.const_data_ptr());
    const uint16_t* b_u16 = static_cast<const uint16_t*>(b_c.const_data_ptr());
    const uint16_t* a_u16 = static_cast<const uint16_t*>(a_c.const_data_ptr());
    uint16_t* y_u16 = static_cast<uint16_t*>(y_ptr);

    run_prefill_592_seg(
        queue,
        device,
        y_u16 + static_cast<int64_t>(n_lead) * weights.value_size,
        qkv_u16 + static_cast<int64_t>(n_lead) * qkv_s,
        qkv_s,
        z_u16 + static_cast<int64_t>(n_lead) * z_s,
        z_s,
        b_u16 + static_cast<int64_t>(n_lead) * b_s,
        b_s,
        a_u16 + static_cast<int64_t>(n_lead) * a_s,
        a_s,
        starts_p + n_lead,
        cidx_p + n_lead,
        slots_p + static_cast<int64_t>(n_lead) * slots_s0,
        slots_s0,
        acc_p + n_lead,
        init_p + n_lead,
        conv_cache.data_ptr(),
        conv_s0,
        state_p,
        num_slots,
        state_s0,
        weights,
        batch_size - n_lead,
        num_tokens - n_lead,
        n_lead,
        scratch,
        scratch_bytes);
  } else {
    run_prefill_592_seg(queue,
                        device,
                        y_ptr,
                        qkv_c.const_data_ptr(),
                        qkv_s,
                        z_c.const_data_ptr(),
                        z_s,
                        b_c.const_data_ptr(),
                        b_s,
                        a_c.const_data_ptr(),
                        a_s,
                        starts_p,
                        cidx_p,
                        slots_p,
                        slots_s0,
                        acc_p,
                        init_p,
                        conv_cache.data_ptr(),
                        conv_s0,
                        state_p,
                        num_slots,
                        state_s0,
                        weights,
                        batch_size,
                        num_tokens,
                        /*t_offset=*/0,
                        scratch,
                        scratch_bytes);
  }
  return y;
}

bool supports_gdn_recurrence_quant(const GdnCommWeights& weights,
                                   int64_t batch_size,
                                   GdnPhase phase,
                                   int32_t fixed_query,
                                   const torch::Tensor& smooth) {
  const int32_t hk = weights.key_heads;
  const int32_t hv = weights.value_heads;
  const bool valid_hk = (hk == 2 || hk == 4 || hk == 8 || hk == 16);
  const int32_t group_heads = valid_hk ? (hv / hk) : 0;
  const bool valid_gh = valid_hk && (hv == hk * group_heads) &&
                        (group_heads == 2 || group_heads == 3);
  if (phase != GdnPhase::DECODE || fixed_query > 1 || !valid_gh ||
      !weights.conv_w_t.defined() || !weights.a_log.defined() ||
      !weights.dt_bias.defined() || !weights.norm_w.defined() ||
      !gdn_is_supported(weights.conv_w_t.device())) {
    return false;
  }
  const int64_t q_groups = 32 / hk;
  const int64_t max_waves = (group_heads == 3) ? 16 : 32;
  if (batch_size <= 16 || batch_size > kGdnPlanRows ||
      (batch_size % q_groups) != 0 || (batch_size / q_groups) > max_waves) {
    return false;
  }
  if (smooth.defined() &&
      (smooth.device() != weights.conv_w_t.device() ||
       smooth.scalar_type() != torch::kFloat32 || !smooth.is_contiguous() ||
       smooth.numel() != weights.value_size)) {
    return false;
  }
  return true;
}

std::tuple<torch::Tensor, torch::Tensor> gdn_recurrence_quant_forward(
    const torch::Tensor& qkv,
    const torch::Tensor& z,
    const torch::Tensor& b,
    const torch::Tensor& a,
    const GdnCommWeights& weights,
    torch::Tensor conv_cache,
    torch::Tensor ssm_cache,
    const torch::Tensor& conv_indices,
    const torch::Tensor& slots,
    const std::optional<torch::Tensor>& accepted,
    const std::optional<torch::Tensor>& initial,
    const torch::Tensor& smooth,
    const torch::Tensor& decode_read_indices,
    const torch::Tensor& conflict_flag) {
  CHECK(qkv.defined() && z.defined() && b.defined() && a.defined() &&
        conv_indices.defined() && slots.defined())
      << "BangC GDN quantized recurrence inputs must be defined";
  const torch::Device device = qkv.device();
  CHECK(gdn_is_supported(device))
      << "BangC GDN kernels require MLU590 (mtp_592) with at least 8 clusters";
  CHECK(z.device() == device && b.device() == device && a.device() == device &&
        conv_indices.device() == device && slots.device() == device)
      << "BangC GDN quantized recurrence inputs must reside on " << device;
  CHECK(weights.conv_w_t.defined() && weights.conv_w_t.device() == device)
      << "BangC GDN weights must reside on " << device;
  torch::DeviceGuard guard(device);

  CHECK_EQ(qkv.dim(), 2) << "BangC GDN expects 2D qkv [B, C]";
  CHECK_EQ(qkv.size(1), weights.conv_channels);
  CHECK_EQ(z.dim(), 2);
  CHECK_EQ(z.size(0), qkv.size(0));
  CHECK_EQ(z.size(1), weights.value_size);
  CHECK_EQ(b.dim(), 2);
  CHECK_EQ(b.size(0), qkv.size(0));
  CHECK_EQ(b.size(1), weights.value_heads);
  CHECK_EQ(a.dim(), 2);
  CHECK_EQ(a.size(0), qkv.size(0));
  CHECK_EQ(a.size(1), weights.value_heads);

  check_gdn_cache(ssm_cache, device, weights.value_heads);
  CHECK(conv_cache.defined() && conv_cache.device() == device);
  CHECK_EQ(conv_cache.scalar_type(), torch::kBFloat16);
  CHECK(conv_cache.is_contiguous());
  CHECK_EQ(conv_cache.dim(), 3);
  CHECK_EQ(conv_cache.size(2), weights.conv_channels);
  CHECK_GE(conv_cache.size(1), 3);

  CHECK_LE(conv_indices.numel(), std::numeric_limits<int32_t>::max());
  const int32_t batch_size = static_cast<int32_t>(conv_indices.numel());
  CHECK_EQ(qkv.size(0), batch_size);
  CHECK(supports_gdn_recurrence_quant(
      weights, batch_size, GdnPhase::DECODE, /*fixed_query=*/1, smooth));
  if (smooth.defined()) {
    CHECK_EQ(smooth.device(), device);
  }

  auto as_row_bf16 = [](const torch::Tensor& tensor) -> torch::Tensor {
    if (tensor.scalar_type() == torch::kBFloat16 && tensor.stride(0) >= 0 &&
        tensor.stride(1) == 1) {
      return tensor;
    }
    return tensor.to(torch::kBFloat16).contiguous();
  };
  torch::Tensor qkv_c = as_row_bf16(qkv);
  torch::Tensor z_c = as_row_bf16(z);
  torch::Tensor b_c = as_row_bf16(b);
  torch::Tensor a_c = as_row_bf16(a);

  const int32_t dev_id = static_cast<int32_t>(device.index());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(dev_id);
  const bool capturing = is_queue_capturing(queue);
  CnnlDevCtx& ctx = get_cnnl_ctx(dev_id, queue);
  ensure_dev_buffers(ctx, device, capturing);

  torch::Tensor conv_ids = conv_indices.to(torch::kInt64).contiguous();
  CHECK(slots.dim() == 1 || (slots.dim() == 2 && slots.size(1) == 1))
      << "BangC GDN quantized decode expects 1D [B] or 2D [B, 1] slots";
  CHECK_EQ(slots.size(0), batch_size);
  const bool shared_ids = slots.dim() == 1 && slots.is_contiguous() &&
                          conv_indices.is_contiguous() &&
                          slots.scalar_type() == conv_indices.scalar_type() &&
                          slots.numel() == conv_indices.numel() &&
                          slots.data_ptr() == conv_indices.data_ptr();
  torch::Tensor slots_1d =
      shared_ids
          ? conv_ids
          : (slots.dim() == 2 ? slots.select(/*dim=*/1, /*index=*/0) : slots)
                .to(torch::kInt64)
                .contiguous();
  CHECK_EQ(slots_1d.dim(), 1);
  CHECK_EQ(slots_1d.size(0), batch_size);

  torch::Tensor accepted_i32;
  if (accepted.has_value() && accepted->defined()) {
    CHECK_EQ(accepted->device(), device);
    CHECK_GE(accepted->numel(), batch_size);
    accepted_i32 =
        (accepted->scalar_type() == torch::kInt32 && accepted->is_contiguous())
            ? *accepted
            : accepted->to(torch::kInt32).contiguous();
  } else if (ctx.ones_i32.defined() && batch_size <= kCachedOnesElems) {
    accepted_i32 = ctx.ones_i32.narrow(/*dim=*/0, /*start=*/0, batch_size);
  } else {
    accepted_i32 =
        torch::ones({batch_size},
                    torch::TensorOptions().dtype(torch::kInt32).device(device));
  }

  torch::Tensor initial_i8;
  if (initial.has_value() && initial->defined()) {
    CHECK_EQ(initial->device(), device);
    CHECK_GE(initial->numel(), batch_size);
    if ((initial->scalar_type() == torch::kBool ||
         initial->scalar_type() == torch::kInt8) &&
        initial->is_contiguous()) {
      initial_i8 = *initial;
    } else {
      initial_i8 = initial->to(torch::kBool).contiguous();
    }
  } else if (ctx.ones_bool.defined() && batch_size <= kCachedOnesElems) {
    initial_i8 = ctx.ones_bool.narrow(/*dim=*/0, /*start=*/0, batch_size);
  } else {
    initial_i8 =
        torch::ones({batch_size},
                    torch::TensorOptions().dtype(torch::kBool).device(device));
  }

  const int64_t* decode_reads = nullptr;
  const int32_t* conflict_ptr = nullptr;
  CHECK(!conflict_flag.defined() || decode_read_indices.defined())
      << "conflict_flag requires decode_read_indices";
  if (decode_read_indices.defined()) {
    CHECK_EQ(ssm_cache.size(0), conv_cache.size(0));
    CHECK(decode_read_indices.device() == device &&
          decode_read_indices.scalar_type() == torch::kInt64 &&
          decode_read_indices.is_contiguous() &&
          decode_read_indices.numel() == batch_size);
    decode_reads = decode_read_indices.const_data_ptr<int64_t>();
    if (conflict_flag.defined()) {
      CHECK(conflict_flag.device() == device &&
            conflict_flag.scalar_type() == torch::kInt32 &&
            conflict_flag.is_contiguous() && conflict_flag.numel() >= 1);
      conflict_ptr = conflict_flag.const_data_ptr<int32_t>();
    }
  }

  constexpr int64_t kQuantWsFloats = 32 * 32;
  torch::Tensor quant_ws_trans;
  float* quant_ws_ptr = nullptr;
  if (ctx.flat_scratch.defined()) {
    quant_ws_ptr =
        reinterpret_cast<float*>(ctx.flat_scratch.data_ptr<uint8_t>());
  } else {
    quant_ws_trans = torch::empty(
        {kQuantWsFloats},
        torch::TensorOptions().dtype(torch::kFloat32).device(device));
    quant_ws_ptr = quant_ws_trans.data_ptr<float>();
  }

  torch::Tensor y_q =
      torch::empty({batch_size, weights.value_size},
                   torch::TensorOptions().dtype(torch::kInt8).device(device));
  torch::Tensor y_scale = torch::empty(
      {batch_size},
      torch::TensorOptions().dtype(torch::kFloat32).device(device));

  const bool launched = try_launch_gdn_decode_592_quant(
      y_q.data_ptr(),
      y_scale.data_ptr<float>(),
      smooth.defined() ? smooth.const_data_ptr<float>() : nullptr,
      quant_ws_ptr,
      conv_cache.data_ptr(),
      ssm_cache.data_ptr(),
      qkv_c.const_data_ptr(),
      z_c.const_data_ptr(),
      b_c.const_data_ptr(),
      a_c.const_data_ptr(),
      conv_ids.const_data_ptr(),
      slots_1d.const_data_ptr(),
      accepted_i32.const_data_ptr(),
      initial_i8.const_data_ptr(),
      weights.conv_w_t.const_data_ptr(),
      weights.a_log.const_data_ptr(),
      weights.dt_bias.const_data_ptr(),
      weights.norm_w.const_data_ptr(),
      batch_size,
      weights.key_heads,
      weights.value_heads,
      weights.gate_id,
      weights.wflags,
      qkv_c.stride(0),
      z_c.stride(0),
      b_c.stride(0),
      a_c.stride(0),
      conv_cache.stride(0),
      ssm_cache.stride(0),
      /*slots_stride0=*/1,
      queue,
      decode_reads,
      conflict_ptr);
  CHECK(launched) << "try_launch_gdn_decode_592_quant failed";
  return {y_q, y_scale};
}

torch::Tensor gdn_prefill_heads(const torch::Tensor& qkv,
                                const torch::Tensor& z,
                                const torch::Tensor& a,
                                const torch::Tensor& b,
                                const GdnCommWeights& weights,
                                torch::Tensor conv,
                                torch::Tensor state,
                                const torch::Tensor& slots,
                                const torch::Tensor& starts,
                                const torch::Tensor& initial) {
  CHECK(qkv.defined() && z.defined() && a.defined() && b.defined() &&
        conv.defined() && state.defined() && slots.defined() &&
        starts.defined() && initial.defined() && weights.conv_w.defined());
  const torch::Device device = qkv.device();
  CHECK(gdn_is_supported(device))
      << "gdn_prefill_heads requires a supported MLU device";
  CHECK(z.device() == device && a.device() == device && b.device() == device &&
        conv.device() == device && state.device() == device &&
        slots.device() == device && starts.device() == device &&
        initial.device() == device && weights.conv_w.device() == device);
  torch::DeviceGuard guard(device);
  CHECK(qkv.dim() == 2 && z.dim() == 2 && a.dim() == 2 && b.dim() == 2);
  CHECK_EQ(conv.dim(), 3);
  CHECK_EQ(slots.dim(), 1);
  CHECK(qkv.is_contiguous() && z.is_contiguous() && a.is_contiguous() &&
        b.is_contiguous() && conv.is_contiguous());
  CHECK(qkv.scalar_type() == torch::kBFloat16 &&
        z.scalar_type() == torch::kBFloat16 &&
        a.scalar_type() == torch::kBFloat16 &&
        b.scalar_type() == torch::kBFloat16 &&
        conv.scalar_type() == torch::kBFloat16);
  check_gdn_cache(state, device, weights.value_heads);
  const int64_t tokens = qkv.size(0);
  const int64_t requests = slots.size(0);
  CHECK_EQ(z.size(0), tokens);
  CHECK_EQ(a.size(0), tokens);
  CHECK_EQ(b.size(0), tokens);
  CHECK_EQ(qkv.size(1), weights.conv_channels);
  CHECK_EQ(z.size(1), weights.value_heads * kHeadDim);
  CHECK_EQ(a.size(1), weights.value_heads);
  CHECK_EQ(b.size(1), weights.value_heads);
  CHECK_EQ(conv.size(1), 3);
  CHECK_EQ(conv.size(2), weights.conv_channels);
  CHECK_EQ(initial.numel(), requests);
  CHECK_EQ(starts.numel(), requests + 1);
  CHECK_LE(tokens, std::numeric_limits<int32_t>::max());
  CHECK_LE(requests, std::numeric_limits<int32_t>::max());
  CHECK_LE(state.size(0), std::numeric_limits<int32_t>::max());
  torch::Tensor output = torch::empty_like(z);
  if (requests == 0 || tokens == 0) {
    if (requests > 0) {
      torch::Tensor ids = slots.to(torch::kInt64).contiguous();
      torch::Tensor init = initial.to(torch::kBool).contiguous();
      torch::Tensor reset_mask = (ids > 0) & (~init);
      torch::Tensor reset_slots = ids.masked_select(reset_mask);
      if (reset_slots.numel() > 0) {
        state.index_fill_(/*dim=*/0, reset_slots, 0);
      }
    }
    return output;
  }
  torch::Tensor ids = slots.to(torch::kInt64).contiguous();
  torch::Tensor offsets = starts.to(torch::kInt32).contiguous();
  torch::Tensor init = initial.to(torch::kBool).contiguous();
  torch::Tensor accepted = torch::ones_like(ids, torch::kInt32);
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(device.index());
  run_prefill_592_seg(queue,
                      device,
                      output.data_ptr(),
                      qkv.data_ptr(),
                      qkv.stride(0),
                      z.data_ptr(),
                      z.stride(0),
                      b.data_ptr(),
                      b.stride(0),
                      a.data_ptr(),
                      a.stride(0),
                      offsets.data_ptr<int32_t>(),
                      ids.data_ptr<int64_t>(),
                      ids.data_ptr<int64_t>(),
                      ids.stride(0),
                      accepted.data_ptr<int32_t>(),
                      init.data_ptr<bool>(),
                      conv.data_ptr(),
                      conv.stride(0),
                      state.data_ptr<float>(),
                      state.size(0),
                      state.stride(0),
                      weights,
                      requests,
                      tokens,
                      0,
                      nullptr,
                      0);
  return output;
}

bool supports_gdn_w8a8_inproj(const torch::Tensor& x,
                              const torch::Tensor& w_qkvz,
                              const torch::Tensor& w_qkvz_scale,
                              const torch::Tensor& smooth,
                              const torch::Tensor& w_ba) {
  if (!x.defined() || !w_qkvz.defined() || !w_qkvz_scale.defined() ||
      !w_ba.defined() || !x.device().is_privateuseone()) {
    return false;
  }
  const torch::Device device = x.device();
  if (!gdn_is_supported(device)) {
    return false;
  }
  if (x.dim() != 2 || w_qkvz.dim() != 2 || w_ba.dim() != 2 ||
      x.scalar_type() != torch::kBFloat16 ||
      w_qkvz.scalar_type() != torch::kInt8 ||
      w_qkvz_scale.scalar_type() != torch::kFloat32 ||
      w_ba.scalar_type() != torch::kBFloat16 || w_qkvz.device() != device ||
      w_qkvz_scale.device() != device || w_ba.device() != device ||
      !w_qkvz.is_contiguous() || !w_qkvz_scale.is_contiguous() ||
      !w_ba.is_contiguous()) {
    return false;
  }
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t n_qkvz = w_qkvz.size(0);
  const int64_t n_ba = w_ba.size(0);
  if (rows <= 0 || rows > 128 || hidden <= 0 || hidden > 2048 ||
      hidden % 128 != 0 || n_qkvz < 2048 || n_qkvz > 8192 ||
      n_qkvz % 2048 != 0 || n_ba <= 0 || n_ba > 64 || n_ba % 4 != 0 ||
      w_qkvz.size(1) != hidden || w_ba.size(1) != hidden ||
      w_qkvz_scale.numel() != n_qkvz) {
    return false;
  }
  if (smooth.defined() &&
      (smooth.device() != device || smooth.scalar_type() != torch::kFloat32 ||
       !smooth.is_contiguous() || smooth.numel() != hidden)) {
    return false;
  }
  return true;
}

std::tuple<torch::Tensor, torch::Tensor> gdn_w8a8_inproj_forward(
    const torch::Tensor& x,
    const torch::Tensor& w_qkvz,
    const torch::Tensor& w_qkvz_scale,
    const torch::Tensor& smooth,
    const torch::Tensor& w_ba) {
  CHECK(supports_gdn_w8a8_inproj(x, w_qkvz, w_qkvz_scale, smooth, w_ba));
  const torch::Device device = x.device();
  const torch::DeviceGuard guard(device);
  torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const int64_t rows = x_c.size(0);
  const int64_t hidden = x_c.size(1);
  const int64_t n_qkvz = w_qkvz.size(0);
  const int64_t n_ba = w_ba.size(0);

  torch::Tensor out_qkvz = torch::empty({rows, n_qkvz}, x_c.options());
  torch::Tensor out_ba = torch::empty({rows, n_ba}, x_c.options());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(device.index());
  CHECK(launch_gdn_w8a8_inproj(
      x_c.data_ptr(),
      w_qkvz.data_ptr(),
      w_qkvz_scale.data_ptr<float>(),
      smooth.defined() ? smooth.data_ptr<float>() : nullptr,
      w_ba.data_ptr(),
      out_qkvz.data_ptr(),
      out_ba.data_ptr(),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(hidden),
      static_cast<int32_t>(n_qkvz),
      static_cast<int32_t>(n_ba),
      queue));
  return {out_qkvz, out_ba};
}

bool supports_w8a8_fused_linear(const torch::Tensor& x,
                                const torch::Tensor& w,
                                const torch::Tensor& w_scale,
                                const torch::Tensor& smooth) {
  if (!x.defined() || !w.defined() || !w_scale.defined() ||
      !x.device().is_privateuseone()) {
    return false;
  }
  const torch::Device device = x.device();
  if (!gdn_is_supported(device)) {
    return false;
  }
  if (x.dim() != 2 || w.dim() != 2 || x.scalar_type() != torch::kBFloat16 ||
      w.scalar_type() != torch::kInt8 ||
      w_scale.scalar_type() != torch::kFloat32 || w.device() != device ||
      w_scale.device() != device || !w.is_contiguous() ||
      !w_scale.is_contiguous()) {
    return false;
  }
  const int64_t rows = x.size(0);
  const int64_t hidden = x.size(1);
  const int64_t out_cols = w.size(0);
  if (rows <= 0 || rows > 16 || hidden <= 0 || hidden > 4096 ||
      hidden % 128 != 0 || out_cols <= 0 ||
      out_cols > std::numeric_limits<int32_t>::max() || out_cols % 64 != 0 ||
      w.size(1) != hidden || w_scale.numel() != out_cols) {
    return false;
  }
  if (smooth.defined() &&
      (smooth.device() != device || smooth.scalar_type() != torch::kFloat32 ||
       !smooth.is_contiguous() || smooth.numel() != hidden)) {
    return false;
  }
  return true;
}

torch::Tensor w8a8_fused_linear_forward(const torch::Tensor& x,
                                        const torch::Tensor& w,
                                        const torch::Tensor& w_scale,
                                        const torch::Tensor& smooth) {
  CHECK(supports_w8a8_fused_linear(x, w, w_scale, smooth));
  const torch::Device device = x.device();
  const torch::DeviceGuard guard(device);
  torch::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const int64_t rows = x_c.size(0);
  const int64_t hidden = x_c.size(1);
  const int64_t out_cols = w.size(0);
  torch::Tensor out = torch::empty({rows, out_cols}, x_c.options());
  cnrtQueue_t queue = torch_mlu::getCurMLUStream(device.index());
  CHECK(launch_w8a8_fused_linear(
      x_c.data_ptr(),
      w.data_ptr(),
      w_scale.data_ptr<float>(),
      smooth.defined() ? smooth.data_ptr<float>() : nullptr,
      out.data_ptr(),
      static_cast<int32_t>(rows),
      static_cast<int32_t>(hidden),
      static_cast<int32_t>(out_cols),
      queue));
  return out;
}

}  // namespace xllm::kernel::mlu::bangc
