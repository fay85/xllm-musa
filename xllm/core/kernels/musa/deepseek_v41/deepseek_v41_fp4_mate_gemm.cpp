/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include <glog/logging.h>
#include <musa_runtime_api.h>
#include <torch/utils.h>

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>

#include "core/kernels/musa/deepseek_v41/deepseek_v41_fp4_mate.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "core/util/env_var.h"

namespace xllm::kernel::musa {
namespace {

struct Fp4MateProvider {
  std::string root;
  std::array<std::string, 2> ragged_mubin;
  std::array<ffi::Function, 2> ragged_fn;
  std::array<std::string, 2> masked_mubin;
  std::array<ffi::Function, 2> masked_fn;
  bool has_masked = false;

  explicit Fp4MateProvider(const std::string& dir) : root(dir) {
    const std::string progress_path = root + "/provider-progress.json";
    std::ifstream stream(progress_path);
    CHECK(stream.good()) << "Missing FP4 MATE provider-progress.json: "
                         << progress_path;
    const auto record = nlohmann::json::parse(stream);
    for (int i = 0; i < 2; ++i) {
      const std::string rkey = "ragged-m256-hint" + std::to_string(i);
      const std::string rsym = record.at(rkey).at("launch").get<std::string>();
      const std::string rbase = root + "/provider/" + rkey;
      ragged_mubin[i] = rbase + "/kernel.mubin";
      ragged_fn[i] = get_function_from_file(rbase + "/launcher.so", rsym);
    }
    if (record.contains("masked-m256-hint0") &&
        record.contains("masked-m256-hint1")) {
      for (int i = 0; i < 2; ++i) {
        const std::string mkey = "masked-m256-hint" + std::to_string(i);
        const std::string msym =
            record.at(mkey).at("launch").get<std::string>();
        const std::string mbase = root + "/provider/" + mkey;
        masked_mubin[i] = mbase + "/kernel.mubin";
        masked_fn[i] = get_function_from_file(mbase + "/launcher.so", msym);
      }
      has_masked = true;
    }
  }
};

const Fp4MateProvider& get_fp4_mate_provider(const std::string& dir) {
  static std::mutex mu;
  static std::map<std::string, std::unique_ptr<Fp4MateProvider>> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dir);
  if (it != cache.end()) {
    return *it->second;
  }
  auto ptr = std::make_unique<Fp4MateProvider>(dir);
  const auto* raw = ptr.get();
  cache.emplace(dir, std::move(ptr));
  return *raw;
}

const ffi::Function& get_fp4_m32_fn(const std::string& so_path) {
  static std::mutex mu;
  static std::map<std::string, ffi::Function> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(so_path);
  if (it != cache.end()) {
    return it->second;
  }
  auto [inserted, _] = cache.emplace(
      so_path, get_function_from_file(so_path, "native_fp4_masked"));
  return inserted->second;
}

const ffi::Function& get_fp4_v2_fn(const std::string& so_path,
                                   const char* symbol) {
  static std::mutex mu;
  static std::map<std::string, ffi::Function> cache;
  const std::string key = so_path + "::" + symbol;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  auto [inserted, _] = cache.emplace(key, get_function_from_file(so_path, symbol));
  return inserted->second;
}

int64_t cached_fp4_v2_sm_count(int dev_idx) {
  static const int64_t override_sm =
      util::get_int_env("XLLM_DSV41_FP4_V2_SM_COUNT", 0);
  if (override_sm > 0) {
    return override_sm;
  }
  static std::mutex mu;
  static std::map<int, int64_t> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(dev_idx);
  if (it != cache.end()) {
    return it->second;
  }
  int mp = 0;
  if (musaDeviceGetAttribute(&mp, musaDevAttrMultiProcessorCount, dev_idx) !=
          musaSuccess ||
      mp <= 0) {
    mp = 60;
  }
  cache.emplace(dev_idx, static_cast<int64_t>(mp));
  return static_cast<int64_t>(mp);
}

const torch::Tensor& cached_fp4_v2_scalar_f32(const torch::Device& dev,
                                              float val) {
  static std::mutex mu;
  static std::map<std::pair<int, uint32_t>, torch::Tensor> cache;
  uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(uint32_t));
  const auto key = std::make_pair(static_cast<int>(dev.index()), bits);
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) {
    return it->second;
  }
  torch::DeviceGuard guard(dev);
  auto [inserted, _] = cache.emplace(
      key, torch::full({1}, val,
                       torch::TensorOptions().device(dev).dtype(torch::kFloat32)));
  return inserted->second;
}

}  // namespace

torch::Tensor deepseek_v41_fp4_masked_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_res_p16,
    const torch::Tensor& weight_epi,
    const torch::Tensor& counts,
    const std::string& mate_dir,
    const std::string& m32_so_path,
    int64_t expected_tokens_per_expert) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(input_scale.dim(), 3);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight_res.dim(), 3);
  CHECK_EQ(weight_epi.dim(), 2);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(input.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.scalar_type(), torch::kInt8);
  CHECK_EQ(weight_res.scalar_type(), torch::kUInt8);
  CHECK_EQ(weight_epi.scalar_type(), torch::kFloat32);
  CHECK_EQ(counts.scalar_type(), torch::kInt32);

  const int64_t e = input.size(0);
  const int64_t cap = input.size(1);
  const int64_t k = input.size(2);
  const int64_t n = weight.size(1);
  CHECK_GT(e, 0);
  CHECK_GT(cap, 0);
  CHECK_EQ(k % 32, 0);
  CHECK_EQ(weight.size(0), e);
  CHECK_EQ(weight.size(2) * 2, k);
  CHECK_EQ(input_scale.size(0), e);
  CHECK_EQ(input_scale.size(1), cap);
  CHECK_EQ(input_scale.size(2), 1);
  CHECK_EQ(weight_res.size(0), e);
  CHECK_EQ(weight_res.size(1), n);
  CHECK_EQ(weight_res.size(2) * 32, k);
  CHECK_EQ(weight_epi.size(0), e);
  CHECK_EQ(weight_epi.size(1), n);
  CHECK_EQ(counts.size(0), e);
  for (const auto& t :
       {input, input_scale, weight, weight_res, weight_epi, counts}) {
    CHECK_EQ(t.device(), input.device());
    CHECK(t.is_contiguous());
  }

  torch::DeviceGuard guard(input.device());
  torch::Tensor out =
      torch::empty({e, cap, n}, input.options().dtype(torch::kBFloat16));

  static const int64_t m32_max_cap =
      util::get_int_env("XLLM_DSV41_FP4_M32_MAX_CAP", 0);
  const bool use_m32 = !m32_so_path.empty() && m32_max_cap > 0 &&
                       cap <= m32_max_cap && (cap % 32) == 0 &&
                       (n % 256) == 0 && (k % 128) == 0 && e <= 256 &&
                       weight_res_p16.defined();
  if (use_m32) {
    const int64_t expected_rcols = ((k / 32 + 15) / 16) * 16;
    CHECK_EQ(weight_res_p16.scalar_type(), torch::kUInt8);
    CHECK(weight_res_p16.is_contiguous());
    CHECK_EQ(weight_res_p16.size(0), e);
    CHECK_EQ(weight_res_p16.size(1), n);
    CHECK_EQ(weight_res_p16.size(2), expected_rcols);
    const ffi::Function& run = get_fp4_m32_fn(m32_so_path);
    TvmffiStreamGuard stream(input.device());
    run(to_ffi_tensor(input),
        to_ffi_tensor(weight),
        to_ffi_tensor(input_scale),
        to_ffi_tensor(weight_res_p16),
        to_ffi_tensor(weight_epi),
        to_ffi_tensor(counts),
        to_ffi_tensor(out));
    LOG_FIRST_N(INFO, 4) << "V41_FP4_M32_MASKED_ACTIVE E=" << e
                         << " cap=" << cap << " N=" << n << " K=" << k;
    return out;
  }

  CHECK(!mate_dir.empty())
      << "FP4 masked GEMM requires either XLLM_DSV41_FP4_M32_SO (with "
         "XLLM_DSV41_FP4_M32_MAX_CAP>0) or XLLM_DSV41_FP4_MATE_DIR";
  const Fp4MateProvider& provider = get_fp4_mate_provider(mate_dir);
  CHECK(provider.has_masked)
      << "FP4 MATE provider lacks masked-m256-hint{0,1}: " << mate_dir;
  const int64_t eff_expected =
      expected_tokens_per_expert > 0 ? expected_tokens_per_expert : cap;
  const int hint = (eff_expected <= 256) ? 1 : 0;
  TvmffiStreamGuard stream(input.device());
  provider.masked_fn[hint](ffi::String(provider.masked_mubin[hint]),
                           to_ffi_tensor(input),
                           to_ffi_tensor(weight),
                           to_ffi_tensor(out),
                           to_ffi_tensor(input_scale),
                           to_ffi_tensor(weight_res),
                           to_ffi_tensor(weight_epi),
                           to_ffi_tensor(counts),
                           nullptr,
                           nullptr,
                           nullptr);
  LOG_FIRST_N(INFO, 4) << "V41_FP4_MATE_GM4_MASKED_ACTIVE E=" << e
                       << " cap=" << cap << " N=" << n << " K=" << k
                       << " hint=" << hint;
  return out;
}

torch::Tensor deepseek_v41_fp4_ragged_gemm(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_epi,
    const torch::Tensor& labels,
    const std::string& mate_dir) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK(!mate_dir.empty()) << "FP4 ragged GEMM requires XLLM_DSV41_FP4_MATE_DIR";
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(input_scale.dim(), 2);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight_res.dim(), 3);
  CHECK_EQ(weight_epi.dim(), 2);
  CHECK_EQ(labels.dim(), 1);
  CHECK_EQ(input.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.scalar_type(), torch::kInt8);
  CHECK_EQ(weight_res.scalar_type(), torch::kUInt8);
  CHECK_EQ(weight_epi.scalar_type(), torch::kFloat32);
  CHECK_EQ(labels.scalar_type(), torch::kInt32);

  const int64_t m = input.size(0);
  const int64_t k = input.size(1);
  const int64_t e = weight.size(0);
  const int64_t n = weight.size(1);
  CHECK_EQ(m % 256, 0)
      << "MATE gm3 FP4FP8 ragged GEMM requires M % 256 == 0, got " << m;
  CHECK_EQ(labels.size(0), m);
  CHECK_EQ(input_scale.size(0), m);
  CHECK_EQ(input_scale.size(1), 1);
  CHECK_EQ(weight.size(2) * 2, k);
  CHECK_EQ(weight_res.size(0), e);
  CHECK_EQ(weight_res.size(1), n);
  CHECK_EQ(weight_res.size(2) * 32, k);
  CHECK_EQ(weight_epi.size(0), e);
  CHECK_EQ(weight_epi.size(1), n);
  for (const auto& t :
       {input, input_scale, weight, weight_res, weight_epi, labels}) {
    CHECK_EQ(t.device(), input.device());
    CHECK(t.is_contiguous());
  }

  torch::DeviceGuard guard(input.device());
  const Fp4MateProvider& provider = get_fp4_mate_provider(mate_dir);
  const int hint = (m <= 256 * e) ? 1 : 0;
  torch::Tensor out =
      torch::empty({m, n}, input.options().dtype(torch::kBFloat16));
  TvmffiStreamGuard stream(input.device());
  provider.ragged_fn[hint](ffi::String(provider.ragged_mubin[hint]),
                           to_ffi_tensor(input),
                           to_ffi_tensor(weight),
                           to_ffi_tensor(out),
                           to_ffi_tensor(input_scale),
                           to_ffi_tensor(weight_res),
                           to_ffi_tensor(weight_epi),
                           to_ffi_tensor(labels),
                           nullptr,
                           nullptr,
                           nullptr);
  LOG_FIRST_N(INFO, 4) << "V41_FP4_MATE_GM3_RAGGED_ACTIVE E=" << e
                       << " M=" << m << " N=" << n << " K=" << k
                       << " hint=" << hint;
  return out;
}

bool deepseek_v41_fp4_try_routed_swiglu_so(const torch::Tensor& src_bf16,
                                           torch::Tensor& out_q_fp8,
                                           torch::Tensor& out_s_f32,
                                           double limit) {
  static const std::string so_path = []() {
    const char* p = std::getenv("XLLM_DSV41_FP4_ROUTED_SWIGLU_SO");
    return (p != nullptr && p[0] != '\0') ? std::string(p) : std::string();
  }();
  if (so_path.empty() || src_bf16.dim() != 2 || src_bf16.size(1) != 4608 ||
      std::abs(limit - 10.0) > 1e-5) {
    return false;
  }
  static const ffi::Function fn =
      get_function_from_file(so_path, "routed_swiglu_fp8_rowwise_quant");
  torch::DeviceGuard guard(src_bf16.device());
  TvmffiStreamGuard stream(src_bf16.device());
  torch::Tensor s1d = out_s_f32.view({src_bf16.size(0)});
  fn(to_ffi_tensor(src_bf16), to_ffi_tensor(out_q_fp8), to_ffi_tensor(s1d));
  LOG_FIRST_N(INFO, 4) << "V41_FP4_V0522_ROUTED_SWIGLU_SO_ACTIVE rows="
                       << src_bf16.size(0) << " so=" << so_path;
  return true;
}

torch::Tensor deepseek_v41_fp4_v2_masked_gu_swiglu(
    const torch::Tensor& input,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_epi,
    const torch::Tensor& counts,
    double limit,
    double down_input_scale,
    const std::string& gu_so_path) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK(!gu_so_path.empty());
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(input_scale.dim(), 3);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight_res.dim(), 3);
  CHECK_EQ(weight_epi.dim(), 2);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(input.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK(weight.scalar_type() == torch::kInt8 ||
        weight.scalar_type() == torch::kUInt8);
  CHECK_EQ(weight_res.scalar_type(), torch::kUInt8);
  CHECK_EQ(weight_epi.scalar_type(), torch::kFloat32);
  CHECK_EQ(counts.scalar_type(), torch::kInt32);
  CHECK_GT(down_input_scale, 0.0);

  const int64_t e = input.size(0);
  const int64_t cap = input.size(1);
  CHECK_GT(e, 0);
  CHECK_LE(e, 96);
  CHECK_GT(cap, 0);
  CHECK_EQ(input.size(2), 5120);
  CHECK_EQ(input_scale.size(0), e);
  CHECK_EQ(input_scale.size(1), cap);
  CHECK_EQ(input_scale.size(2), 1);
  CHECK_EQ(weight.size(0), e);
  CHECK_EQ(weight.size(1), 4608);
  CHECK_EQ(weight.size(2), 2560);
  CHECK_EQ(weight_res.size(0), e);
  CHECK_EQ(weight_res.size(1), 4608);
  CHECK_EQ(weight_res.size(2), 160);
  CHECK_EQ(weight_epi.size(0), e);
  CHECK_EQ(weight_epi.size(1), 4608);
  CHECK_EQ(counts.size(0), e);
  for (const auto& t :
       {input, input_scale, weight, weight_res, weight_epi, counts}) {
    CHECK_EQ(t.device(), input.device());
    CHECK(t.is_contiguous());
  }

  torch::DeviceGuard guard(input.device());
  torch::Tensor out = torch::empty(
      {e, cap, 2304}, input.options().dtype(torch::kFloat8_e4m3fn));
  const int64_t sm_count = cached_fp4_v2_sm_count(input.device().index());
  const ffi::Function& run = get_fp4_v2_fn(gu_so_path, "fp4_v2_moe_gu_swiglu");
  TvmffiStreamGuard stream(input.device());
  run(to_ffi_tensor(input),
      to_ffi_tensor(input_scale),
      to_ffi_tensor(weight),
      to_ffi_tensor(weight_res),
      to_ffi_tensor(weight_epi),
      to_ffi_tensor(out),
      to_ffi_tensor(counts),
      cap,
      sm_count,
      limit,
      1.0 / down_input_scale);
  LOG_FIRST_N(INFO, 4) << "V41_FP4_V2_GU_SWIGLU_ACTIVE E=" << e
                       << " cap=" << cap << " sm=" << sm_count
                       << " limit=" << limit
                       << " down_scale=" << down_input_scale;
  return out;
}

torch::Tensor deepseek_v41_fp4_v2_masked_dn(
    const torch::Tensor& input,
    double down_input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_res,
    const torch::Tensor& weight_epi,
    const torch::Tensor& counts,
    const std::string& dn_so_path) {
  CHECK(input.defined() && input.device().type() == torch::kPrivateUse1);
  CHECK(!dn_so_path.empty());
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight_res.dim(), 3);
  CHECK_EQ(weight_epi.dim(), 2);
  CHECK_EQ(counts.dim(), 1);
  CHECK_EQ(input.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK(weight.scalar_type() == torch::kInt8 ||
        weight.scalar_type() == torch::kUInt8);
  CHECK_EQ(weight_res.scalar_type(), torch::kUInt8);
  CHECK_EQ(weight_epi.scalar_type(), torch::kFloat32);
  CHECK_EQ(counts.scalar_type(), torch::kInt32);
  CHECK_GT(down_input_scale, 0.0);

  const int64_t e = input.size(0);
  const int64_t cap = input.size(1);
  CHECK_GT(e, 0);
  CHECK_LE(e, 96);
  CHECK_GT(cap, 0);
  CHECK_EQ(input.size(2), 2304);
  CHECK_EQ(weight.size(0), e);
  CHECK_EQ(weight.size(1), 5120);
  CHECK_EQ(weight.size(2), 1152);
  CHECK_EQ(weight_res.size(0), e);
  CHECK_EQ(weight_res.size(1), 5120);
  CHECK_EQ(weight_res.size(2), 72);
  CHECK_EQ(weight_epi.size(0), e);
  CHECK_EQ(weight_epi.size(1), 5120);
  CHECK_EQ(counts.size(0), e);
  for (const auto& t : {input, weight, weight_res, weight_epi, counts}) {
    CHECK_EQ(t.device(), input.device());
    CHECK(t.is_contiguous());
  }

  torch::DeviceGuard guard(input.device());
  torch::Tensor out =
      torch::empty({e, cap, 5120}, input.options().dtype(torch::kBFloat16));
  const torch::Tensor& scale_scalar = cached_fp4_v2_scalar_f32(
      input.device(), static_cast<float>(down_input_scale));
  const int64_t sm_count = cached_fp4_v2_sm_count(input.device().index());
  const ffi::Function& run = get_fp4_v2_fn(dn_so_path, "fp4_v2_moe_dn");
  TvmffiStreamGuard stream(input.device());
  run(to_ffi_tensor(input),
      to_ffi_tensor(scale_scalar),
      to_ffi_tensor(weight),
      to_ffi_tensor(weight_res),
      to_ffi_tensor(weight_epi),
      to_ffi_tensor(out),
      to_ffi_tensor(counts),
      cap,
      sm_count);
  LOG_FIRST_N(INFO, 4) << "V41_FP4_V2_DN_ACTIVE E=" << e << " cap=" << cap
                       << " sm=" << sm_count
                       << " down_scale=" << down_input_scale;
  return out;
}

void deepseek_v41_fp4_v2_warmup(const torch::Device& dev,
                                double down_input_scale,
                                const std::string& gu_so_path,
                                const std::string& dn_so_path) {
  torch::DeviceGuard guard(dev);
  (void)get_fp4_v2_fn(gu_so_path, "fp4_v2_moe_gu_swiglu");
  (void)get_fp4_v2_fn(dn_so_path, "fp4_v2_moe_dn");
  (void)cached_fp4_v2_sm_count(dev.index());
  (void)cached_fp4_v2_scalar_f32(dev, static_cast<float>(down_input_scale));
}

}  // namespace xllm::kernel::musa

