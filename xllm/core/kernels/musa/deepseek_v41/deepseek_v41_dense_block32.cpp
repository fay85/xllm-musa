#include <map>
#include <mutex>
/* Copyright 2026 The xLLM Authors. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0
==============================================================================*/

#include "core/kernels/musa/deepseek_v41/deepseek_v41_dense_block32.h"

#include <glog/logging.h>

#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

#include <nlohmann/json.hpp>

#include "core/kernels/musa/deepseek_v41/v13_musa_kernels.h"
#include "core/kernels/musa/musa_dsv4_ops_api.h"
#include "core/kernels/musa/musa_aot_kernel.h"
#include <tvm/ffi/extra/stl.h>

#include "core/kernels/musa/musa_ops_api.h"
#include "core/kernels/musa/musa_tvmffi_stream.h"
#include "torch_musa/csrc/core/MUSAGuard.h"

namespace xllm::kernel::musa {
namespace {

std::string prequant_shape_directory(const std::string& directory,
                                     int64_t rows,
                                     int64_t columns,
                                     int64_t hidden,
                                     int64_t splits) {
  return directory + "/m" + std::to_string(rows) + "_n" +
         std::to_string(columns) + "_k" + std::to_string(hidden) + "_s" +
         std::to_string(splits);
}

// The shipped Mate 0.2.7 contiguous gm1-nt FP8 ssgemm objects (the same
// artifact the MoE path launches in musa_moe_gemm.cpp).
constexpr const char* kMateGemmArtifactId =
    "fbd1a6df72047350033cb4c524dd8145b8f18698";
constexpr std::array<const char*, 3> kMateGemmKernels = {
    "e4m3e4m3bf16bf16ssgemm_gm1_nt_tce_512_256x256B128_"
    "epilogue_group_block_128_persis_stage2_stable",
    "e4m3e4m3bf16bf16ssgemm_gm1_nt_tce_256_128x256B128_"
    "epilogue_group_block_128_persis_stage4_stable",
    "e4m3e4m3bf16bf16ssgemm_gm1_nt_tce_256_256x128B128_"
    "epilogue_group_block_128_persis_stage4_stable",
};

// Direct launcher for shipped MATE 0.2.7 gm1_nt FP8 block128 mubins under
// FLASHINFER_OPS_PATH / MATE_MUBIN_DIR (avoids legacy xllm_mate_moe_contiguous
// alias absent from runtime-dsv41-vlm-py312-4.3.10).
torch::Tensor launch_mate_gm1_fp8(const torch::Tensor& input,
                                  const torch::Tensor& input_scale,
                                  const torch::Tensor& weights_3d,
                                  const torch::Tensor& weight_scale_3d,
                                  const torch::Tensor& tokens) {
  static const bool mate_gm1_direct = []() {
    const char* h = std::getenv("XLLM_DSV41_HYBRID_MATE_DENSE_PREFILL");
    if (h != nullptr && h[0] == '1' && h[1] == '\0') return true;
    const char* d = std::getenv("XLLM_DSV41_MATE_GM1_DIRECT");
    if (d != nullptr && d[0] == '1' && d[1] == '\0') return true;
    return false;
  }();
  if (!mate_gm1_direct) {
    return contiguous_moe_gemm_fp8(
        input, input_scale, weights_3d, weight_scale_3d, tokens, torch::kBFloat16);
  }
  const int64_t rows = input.size(0);
  const int64_t n = weights_3d.size(1);
  if (rows == 0 || n == 0) {
    return torch::empty({rows, n}, input.options().dtype(torch::kBFloat16));
  }
  const int64_t tiles256 = ((rows + 255) / 256) * ((n + 255) / 256);
  const int idx = (tiles256 >= 36) ? 0 : 1;
  const char* name = kMateGemmKernels[idx];

  static std::mutex fn_mu;
  static std::array<std::optional<ffi::Function>, 3> fn_cache;
  static std::array<std::string, 3> obj_cache;
  const ffi::Function* fn_ptr = nullptr;
  const std::string* obj_ptr = nullptr;
  {
    std::lock_guard<std::mutex> lk(fn_mu);
    if (!fn_cache[idx].has_value()) {
      const char* ops = std::getenv("FLASHINFER_OPS_PATH");
      const char* mubin = std::getenv("MATE_MUBIN_DIR");
      CHECK(ops != nullptr && *ops != '\0' && mubin != nullptr &&
            *mubin != '\0')
          << "FLASHINFER_OPS_PATH and MATE_MUBIN_DIR must be set for MATE FP8 dense";
      const std::string func_name = std::string("run_") + name;
      const std::string so_path =
          std::string(ops) + "/" + func_name + "/" + func_name + ".so";
      obj_cache[idx] = std::string(mubin) + "/gemm/" + kMateGemmArtifactId +
                       "/mubin/" + name + ".o";
      fn_cache[idx] = get_function_from_file(so_path, func_name);
    }
    fn_ptr = &(*fn_cache[idx]);
    obj_ptr = &obj_cache[idx];
  }

  torch::Tensor output =
      torch::empty({rows, n}, input.options().dtype(torch::kBFloat16));
  TvmffiStreamGuard stream_guard(input.device());
  (*fn_ptr)(*obj_ptr,
            to_ffi_tensor_view(input),
            to_ffi_tensor_view(weights_3d),
            to_ffi_tensor_view(output),
            to_ffi_optional_tensor(std::optional<torch::Tensor>(input_scale)),
            to_ffi_optional_tensor(
                std::optional<torch::Tensor>(weight_scale_3d)),
            /*scale_b1=*/to_ffi_optional_tensor(std::nullopt),
            to_ffi_optional_tensor(std::optional<torch::Tensor>(tokens)),
            /*signal=*/to_ffi_optional_tensor(std::nullopt),
            /*output_scale=*/to_ffi_optional_tensor(std::nullopt),
            /*num_target_mp=*/std::optional<int64_t>());
  LOG_FIRST_N(INFO, 2) << "V41_HYBRID_MATE_GM1_DIRECT_ACTIVE rows=" << rows
                       << " N=" << n << " kernel=" << name;
  return output;
}

}  // namespace

bool deepseek_v41_dense_prequant_shape_exported(int64_t rows,
                                                int64_t columns,
                                                int64_t hidden,
                                                int64_t splits,
                                                const std::string& directory) {
  if (directory.empty() || rows <= 0 || rows > 48) {
    return false;
  }
  const std::string shape_directory =
      prequant_shape_directory(directory, rows, columns, hidden, splits);
  // The asset layout is static for a process lifetime, so both outcomes are
  // memoized: the hot decode path must not issue filesystem probes (NFS).
  static std::mutex mutex;
  static std::unordered_set<std::string> exported;
  static std::unordered_set<std::string> missing;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (exported.count(shape_directory) != 0) {
      return true;
    }
    if (missing.count(shape_directory) != 0) {
      return false;
    }
  }
  const bool present = std::filesystem::is_directory(
      std::filesystem::path(shape_directory));
  {
    std::lock_guard<std::mutex> lock(mutex);
    (present ? exported : missing).insert(shape_directory);
  }
  return present;
}

bool deepseek_v41_dense_block32_fused_available(const std::string& directory) {
  if (directory.empty()) {
    return false;
  }
  static std::mutex mutex;
  static std::unordered_set<std::string> available;
  static std::unordered_set<std::string> absent;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (available.count(directory) != 0) {
      return true;
    }
    if (absent.count(directory) != 0) {
      return false;
    }
  }
  const bool present = std::filesystem::is_regular_file(
      std::filesystem::path(directory) / "manifest.json");
  {
    std::lock_guard<std::mutex> lock(mutex);
    (present ? available : absent).insert(directory);
  }
  return present;
}

bool deepseek_v41_dense_mate_available(const std::string& directory) {
  if (directory.empty()) {
    return false;
  }
  static std::mutex mutex;
  static std::unordered_set<std::string> available;
  static std::unordered_set<std::string> absent;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (available.count(directory) != 0) {
      return true;
    }
    if (absent.count(directory) != 0) {
      return false;
    }
  }
  bool present = false;
  try {
    const char* ops = std::getenv("FLASHINFER_OPS_PATH");
    const char* mubin = std::getenv("MATE_MUBIN_DIR");
    if (ops != nullptr && *ops != '\0' && mubin != nullptr &&
        *mubin != '\0') {
      std::ifstream file(directory + "/manifest.json");
      if (file.good()) {
        nlohmann::json manifest;
        file >> manifest;
        present = manifest.contains("kernels") &&
                  manifest.at("kernels").contains("quant128");
        if (present) {
          for (const char* name : kMateGemmKernels) {
            const std::string launcher =
                std::string(ops) + "/run_" + name + "/run_" + name + ".so";
            const std::string object =
                std::string(mubin) + "/gemm/" + kMateGemmArtifactId +
                "/mubin/" + name + ".o";
            if (::access(launcher.c_str(), R_OK) != 0 ||
                ::access(object.c_str(), R_OK) != 0) {
              present = false;
              break;
            }
          }
        }
      }
    }
  } catch (const std::exception&) {
    present = false;
  }
  {
    std::lock_guard<std::mutex> lock(mutex);
    (present ? available : absent).insert(directory);
  }
  return present;
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
deepseek_v41_dense_mate_requantize(const torch::Tensor& weight,
                                   const torch::Tensor& weight_scale) {
  CHECK(weight.defined() && weight_scale.defined());
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(weight_scale.dim(), 2);
  const int64_t n = weight.size(0);
  const int64_t k = weight.size(1);
  if (n % 128 != 0 || k % 128 != 0) {
    return std::nullopt;
  }
  CHECK_EQ(weight_scale.size(0), n / 32);
  CHECK_EQ(weight_scale.size(1), k / 32);
  CHECK(weight.is_contiguous() && weight_scale.is_contiguous());
  // The MATE kernel computes (a * a_scale) @ (wq * s128)^T, so wq * s128
  // must equal the true weight w_orig * s32: dequantize per 32-block first,
  // then divide by the 128-window max scale. All scales are powers of two,
  // so the composite ratio is exact; s128 is the max of the 16 sub-scales,
  // so values only shrink (the clamp is a safety net, never hit in
  // practice).
  const torch::Tensor values =
      weight.to(torch::kFloat32).view({n / 128, 4, 32, k / 128, 4, 32});
  const torch::Tensor blocks =
      weight_scale.view({n / 128, 4, 1, k / 128, 4, 1});
  const torch::Tensor scale128 =
      weight_scale.view({n / 128, 4, k / 128, 4})
          .amax(c10::IntArrayRef({1, 3}), /*keepdim=*/true);
  const torch::Tensor requantized =
      ((values * blocks) / scale128.unsqueeze(2).unsqueeze(-1))
          .clamp(-448.0, 448.0);
  return std::make_pair(
      requantized.view({n, k}).to(torch::kFloat8_e4m3fn).contiguous(),
      scale128.view({n / 128, k / 128}).contiguous());
}

torch::Tensor deepseek_v41_dense_mate_block32(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const std::string& directory) {
  CHECK(input.defined() && weight.defined() && weight_scale.defined());
  CHECK_EQ(input.device().type(), torch::kPrivateUse1);
  CHECK_EQ(input.device(), weight.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(input.size(1), weight.size(1));
  CHECK_GT(input.size(0), 0);
  CHECK_EQ(weight.size(0) % 128, 0);
  CHECK_EQ(weight.size(1) % 128, 0);
  CHECK_EQ(weight_scale.size(0), weight.size(0) / 128);
  CHECK_EQ(weight_scale.size(1), weight.size(1) / 128);
  CHECK(input.is_contiguous() && weight.is_contiguous() &&
         weight_scale.is_contiguous());
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK(!directory.empty());
  c10::musa::MUSAGuard guard(input.device().index());
  const auto quantized = deepseek_v41_dense_mate_quantize(input, directory);
  return deepseek_v41_dense_mate_block32_quantized(
      quantized.first, quantized.second, weight, weight_scale, directory);
}

// Wave 5D-7 (Claude R33)
std::pair<torch::Tensor, torch::Tensor> deepseek_v41_dense_mate_quantize(
    const torch::Tensor& input,
    const std::string& directory) {
  CHECK(input.defined());
  CHECK_EQ(input.device().type(), torch::kPrivateUse1);
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(input.dim(), 2);
  CHECK_GT(input.size(0), 0);
  CHECK_EQ(input.size(1) % 128, 0);
  CHECK(input.is_contiguous());
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK(!directory.empty());
  c10::musa::MUSAGuard guard(input.device().index());
  const int64_t rows = input.size(0);
  const int64_t hidden = input.size(1);
  const torch::Tensor quantized = torch::empty(
      {rows, hidden}, input.options().dtype(torch::kFloat8_e4m3fn));
  const torch::Tensor input_scale = torch::empty(
      {rows, hidden / 128}, input.options().dtype(torch::kFloat32));
  void* input_pointer = input.data_ptr();
  void* quantized_pointer = quantized.data_ptr();
  void* scale_pointer = input_scale.data_ptr();
  int32_t hidden_i32 = static_cast<int32_t>(hidden);
  std::array<void*, 4> quant_arguments = {&input_pointer,
                                          &quantized_pointer,
                                          &scale_pointer,
                                          &hidden_i32};
  launch_musa_aot_kernel(
      input.device(),
      directory,
      "quant128",
      {static_cast<uint32_t>(rows), static_cast<uint32_t>(hidden / 128), 1},
      quant_arguments.data());
  return std::make_pair(quantized, input_scale);
}

torch::Tensor deepseek_v41_dense_mate_block32_quantized(
    const torch::Tensor& quantized,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const std::string& directory) {
  CHECK(quantized.defined() && input_scale.defined() && weight.defined() &&
        weight_scale.defined());
  CHECK_EQ(quantized.device().type(), torch::kPrivateUse1);
  CHECK_EQ(quantized.device(), weight.device());
  CHECK_EQ(quantized.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(quantized.dim(), 2);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(quantized.size(1), weight.size(1));
  CHECK_GT(quantized.size(0), 0);
  CHECK_EQ(weight.size(0) % 128, 0);
  CHECK_EQ(weight.size(1) % 128, 0);
  CHECK_EQ(weight_scale.size(0), weight.size(0) / 128);
  CHECK_EQ(weight_scale.size(1), weight.size(1) / 128);
  CHECK_EQ(input_scale.size(0), quantized.size(0));
  CHECK_EQ(input_scale.size(1), quantized.size(1) / 128);
  CHECK(quantized.is_contiguous() && input_scale.is_contiguous() &&
        weight.is_contiguous() && weight_scale.is_contiguous());
  CHECK(!directory.empty());
  c10::musa::MUSAGuard guard(quantized.device().index());
  const int64_t rows = quantized.size(0);
  static std::mutex tok_mu;
  static std::map<std::pair<int32_t, int64_t>, torch::Tensor> tok_cache;
  torch::Tensor tokens;
  {
    std::lock_guard<std::mutex> lk(tok_mu);
    auto key = std::make_pair(static_cast<int32_t>(quantized.device().index()), rows);
    auto it = tok_cache.find(key);
    if (it == tok_cache.end()) {
      it = tok_cache
               .emplace(key,
                        torch::full({1},
                                    static_cast<int64_t>(rows),
                                    torch::TensorOptions()
                                        .dtype(torch::kInt32)
                                        .device(quantized.device())))
               .first;
    }
    tokens = it->second;
  }
  return launch_mate_gm1_fp8(quantized,
                             input_scale,
                             weight.unsqueeze(0),
                             weight_scale.unsqueeze(0),
                             tokens);
}

torch::Tensor deepseek_v41_dense_mate_prequant_fp8(
    const torch::Tensor& quantized,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale) {
  CHECK_EQ(quantized.dim(), 2);
  CHECK_EQ(quantized.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK(quantized.is_contiguous() && input_scale.is_contiguous() &&
        weight.is_contiguous() && weight_scale.is_contiguous());
  c10::musa::MUSAGuard guard(quantized.device().index());
  const int64_t rows = quantized.size(0);
  static std::mutex tok_mu;
  static std::map<std::pair<int32_t, int64_t>, torch::Tensor> tok_cache;
  torch::Tensor tokens;
  {
    std::lock_guard<std::mutex> lk(tok_mu);
    auto key = std::make_pair(static_cast<int32_t>(quantized.device().index()), rows);
    auto it = tok_cache.find(key);
    if (it == tok_cache.end()) {
      it = tok_cache
               .emplace(key,
                        torch::full({1},
                                    static_cast<int64_t>(rows),
                                    torch::TensorOptions()
                                        .dtype(torch::kInt32)
                                        .device(quantized.device())))
               .first;
    }
    tokens = it->second;
  }
  return launch_mate_gm1_fp8(quantized,
                             input_scale,
                             weight.unsqueeze(0),
                             weight_scale.unsqueeze(0),
                             tokens);
}

torch::Tensor deepseek_v41_dense_mate_grouped_prequant_fp8(
    const torch::Tensor& quantized,
    const torch::Tensor& input_scale,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    int64_t groups,
    int64_t rows) {
  CHECK_EQ(quantized.dim(), 2);
  CHECK_EQ(quantized.size(0), groups * rows);
  CHECK_EQ(quantized.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(input_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight.size(0), groups);
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK(quantized.is_contiguous() && input_scale.is_contiguous() &&
        weight.is_contiguous() && weight_scale.is_contiguous());
  c10::musa::MUSAGuard guard(quantized.device().index());
  static std::mutex gtok_mu;
  static std::map<std::tuple<int32_t, int64_t, int64_t>, torch::Tensor> gtok_cache;
  torch::Tensor tokens;
  {
    std::lock_guard<std::mutex> lk(gtok_mu);
    auto key = std::make_tuple(
        static_cast<int32_t>(quantized.device().index()), groups, rows);
    auto it = gtok_cache.find(key);
    if (it == gtok_cache.end()) {
      it = gtok_cache
               .emplace(key,
                        torch::full({groups},
                                    static_cast<int64_t>(rows),
                                    torch::TensorOptions()
                                        .dtype(torch::kInt32)
                                        .device(quantized.device())))
               .first;
    }
    tokens = it->second;
  }
  return launch_mate_gm1_fp8(quantized,
                             input_scale,
                             weight,
                             weight_scale,
                             tokens)
      .view({groups, rows, weight.size(1)});
}

torch::Tensor deepseek_v41_dense_mate_grouped_fp8(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    const std::string& directory) {
  CHECK(input.defined() && weight.defined() && weight_scale.defined());
  CHECK_EQ(input.device().type(), torch::kPrivateUse1);
  CHECK_EQ(input.device(), weight.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(input.dim(), 3);
  CHECK_EQ(weight.dim(), 3);
  CHECK_EQ(weight_scale.dim(), 3);
  const int64_t groups = input.size(0);
  const int64_t rows = input.size(1);
  const int64_t hidden = input.size(2);
  CHECK_EQ(weight.size(0), groups);
  CHECK_EQ(weight.size(2), hidden);
  CHECK_GT(groups, 0);
  CHECK_GT(rows, 0);
  CHECK_EQ(weight.size(1) % 128, 0);
  CHECK_EQ(hidden % 128, 0);
  CHECK(input.is_contiguous() && weight.is_contiguous() &&
        weight_scale.is_contiguous());
  c10::musa::MUSAGuard guard(input.device().index());
  const int64_t total_rows = groups * rows;
  const torch::Tensor flat = input.view({total_rows, hidden});
  const torch::Tensor quantized = torch::empty(
      {total_rows, hidden}, input.options().dtype(torch::kFloat8_e4m3fn));
  const torch::Tensor input_scale = torch::empty(
      {total_rows, hidden / 128}, input.options().dtype(torch::kFloat32));
  void* input_pointer = flat.data_ptr();
  void* quantized_pointer = quantized.data_ptr();
  void* scale_pointer = input_scale.data_ptr();
  int32_t hidden_i32 = static_cast<int32_t>(hidden);
  std::array<void*, 4> quant_arguments = {&input_pointer,
                                          &quantized_pointer,
                                          &scale_pointer,
                                          &hidden_i32};
  launch_musa_aot_kernel(
      input.device(),
      directory,
      "quant128",
      {static_cast<uint32_t>(total_rows), static_cast<uint32_t>(hidden / 128), 1},
      quant_arguments.data());
  static std::mutex gtok_mu;
  static std::map<std::tuple<int32_t, int64_t, int64_t>, torch::Tensor> gtok_cache;
  torch::Tensor tokens;
  {
    std::lock_guard<std::mutex> lk(gtok_mu);
    auto key = std::make_tuple(
        static_cast<int32_t>(input.device().index()), groups, rows);
    auto it = gtok_cache.find(key);
    if (it == gtok_cache.end()) {
      it = gtok_cache
               .emplace(key,
                        torch::full({groups},
                                    static_cast<int64_t>(rows),
                                    torch::TensorOptions()
                                        .dtype(torch::kInt32)
                                        .device(input.device())))
               .first;
    }
    tokens = it->second;
  }
  return launch_mate_gm1_fp8(quantized,
                             input_scale,
                             weight,
                             weight_scale,
                             tokens)
      .view({groups, rows, weight.size(1)});
}

torch::Tensor deepseek_v41_dense_block32(const torch::Tensor& input,
                                         const torch::Tensor& weight,
                                         const torch::Tensor& weight_scale,
                                         const std::string& directory) {
  CHECK(input.defined() && weight.defined() && weight_scale.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.device(), weight.device());
  CHECK_EQ(input.device(), weight_scale.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(weight_scale.dim(), 2);
  CHECK(input.is_contiguous() && weight.is_contiguous() &&
        weight_scale.is_contiguous());
  CHECK_EQ(input.size(1), weight.size(1));
  CHECK_GT(input.size(0), 0);
  CHECK_EQ(weight.size(0) % 32, 0);
  CHECK_EQ(weight.size(1) % 128, 0);
  CHECK_EQ(weight_scale.size(0), weight.size(0) / 32);
  CHECK_EQ(weight_scale.size(1), weight.size(1) / 32);
  // Wave 5W-1: Fast vectorized FP8->BF16 dequant + muBLAS BF16 Tensor Core GEMM!
  static const bool w5w_prefill_bf16 = []() {
    const char* e = std::getenv("XLLM_DSV41_W5W_PREFILL_BF16_DENSE");
    return !(e && e[0] == '0');
  }();
  static const bool w5w_prefill_qdq = []() {
    const char* e = std::getenv("XLLM_DSV41_W5W_PREFILL_BF16_QDQ");
    return (e && e[0] == '1');
  }();
  if (w5w_prefill_bf16 &&
      (reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15) == 0) {
    c10::musa::MUSAGuard guard(input.device().index());
    torch::Tensor act = input;
    if (w5w_prefill_qdq) {
      act = std::get<0>(deepseek_v41_block32_qdq(input));
    }
    static const int64_t w6c_cache_max_mb = []() {
      const char* e = std::getenv("XLLM_DSV41_W6C_CACHE_BF16_MAX_MB");
      return (e && e[0]) ? std::stoll(e) : int64_t{0};
    }();
    if (w6c_cache_max_mb > 0) {
      struct Bf16WeightCache {
        std::mutex mu;
        std::map<std::tuple<int32_t, const void*, const void*, int64_t, int64_t>,
                 torch::Tensor> entries;
        std::map<int32_t, int64_t> bytes_used;
      };
      static Bf16WeightCache cache;
      const int32_t dev_i = input.device().index();
      const auto key = std::make_tuple(
          dev_i, weight.data_ptr(), weight_scale.data_ptr(),
          weight.size(0), weight.size(1));
      torch::Tensor cached_w;
      {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.entries.find(key);
        if (it != cache.entries.end()) {
          cached_w = it->second;
        }
      }
      if (!cached_w.defined()) {
        torch::Tensor w_bf16 =
            v13_w5w_dequant_fp8_b32_to_bf16(weight, weight_scale);
        const int64_t w_bytes = w_bf16.numel() * 2;
        const int64_t max_bytes = w6c_cache_max_mb * int64_t{1024 * 1024};
        std::lock_guard<std::mutex> lk(cache.mu);
        if (cache.bytes_used[dev_i] + w_bytes <= max_bytes) {
          const int64_t prev_gb = cache.bytes_used[dev_i] / (int64_t{1024} * 1024 * 1024);
          cache.entries.emplace(key, w_bf16);
          cache.bytes_used[dev_i] += w_bytes;
          const int64_t cur_gb = cache.bytes_used[dev_i] / (int64_t{1024} * 1024 * 1024);
          if (cur_gb > prev_gb || cache.entries.size() <= 4) {
            LOG(INFO) << "V41_W6C_BF16_WEIGHT_CACHE_INSERT dev=" << dev_i
                      << " entries=" << cache.entries.size()
                      << " used_mb=" << (cache.bytes_used[dev_i] / (1024 * 1024));
          }
        } else {
          LOG_FIRST_N(INFO, 2) << "V41_W6C_BF16_WEIGHT_CACHE_FULL dev=" << dev_i
                               << " used_mb=" << (cache.bytes_used[dev_i] / (1024 * 1024))
                               << " cap_mb=" << w6c_cache_max_mb
                               << " missed_mb=" << (w_bytes / (1024 * 1024));
        }
        return torch::linear(act, w_bf16);
      }
      return torch::linear(act, cached_w);
    }
    torch::Tensor w_bf16 =
        v13_w5w_dequant_fp8_b32_to_bf16(weight, weight_scale);
    return torch::linear(act, w_bf16);
  }
  CHECK_LE(input.size(0), 512);
  CHECK_LE(input.size(0) * weight.size(0), std::numeric_limits<int32_t>::max());
  CHECK(!directory.empty());
  // Offline Triton compilation uses the same pointer alignment
  // specialization as the reference JIT. Contiguity alone does not guarantee
  // an aligned view.
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight_scale.data_ptr()) % 16, 0);
  c10::musa::MUSAGuard guard(input.device().index());
  const int32_t splits = weight.size(1) % 512 == 0 ? 16 : 4;
  int32_t rows = static_cast<int32_t>(input.size(0));
  int32_t columns = static_cast<int32_t>(weight.size(0));
  int32_t hidden = static_cast<int32_t>(weight.size(1));
  int32_t elements = rows * columns;
  const torch::Tensor partials = torch::empty(
      {splits, rows, columns}, input.options().dtype(torch::kFloat32));
  torch::Tensor output = torch::empty({rows, columns}, input.options());
  void* input_pointer = input.data_ptr();
  void* weight_pointer = weight.data_ptr();
  void* scale_pointer = weight_scale.data_ptr();
  void* partial_pointer = partials.data_ptr();
  void* output_pointer = output.data_ptr();
  std::array<void*, 7> arguments = {&input_pointer,
                                    &weight_pointer,
                                    &scale_pointer,
                                    &partial_pointer,
                                    &rows,
                                    &columns,
                                    &hidden};
  launch_musa_aot_kernel(input.device(),
                         directory,
                         "split" + std::to_string(splits),
                         {static_cast<uint32_t>((columns + 31) / 32),
                          static_cast<uint32_t>(splits),
                          static_cast<uint32_t>((rows + 31) / 32)},
                         arguments.data());
  std::array<void*, 3> reduction = {
      &partial_pointer, &output_pointer, &elements};
  launch_musa_aot_kernel(input.device(),
                         directory,
                         "reduce" + std::to_string(splits),
                         {static_cast<uint32_t>((elements + 255) / 256), 1, 1},
                         reduction.data());
  return output;
}

torch::Tensor deepseek_v41_dense_prequant_block32(
    const torch::Tensor& input,
    const torch::Tensor& weight,
    const torch::Tensor& weight_scale,
    int64_t splits,
    const std::string& directory) {
  CHECK(input.defined() && weight.defined() && weight_scale.defined());
  CHECK(input.device().type() == torch::kPrivateUse1);
  CHECK_EQ(input.device(), weight.device());
  CHECK_EQ(input.device(), weight_scale.device());
  CHECK_EQ(input.scalar_type(), torch::kBFloat16);
  CHECK_EQ(weight.scalar_type(), torch::kFloat8_e4m3fn);
  CHECK_EQ(weight_scale.scalar_type(), torch::kFloat32);
  CHECK_EQ(input.dim(), 2);
  CHECK_EQ(weight.dim(), 2);
  CHECK_EQ(weight_scale.dim(), 2);
  CHECK(input.is_contiguous() && weight.is_contiguous() &&
        weight_scale.is_contiguous());
  CHECK_EQ(input.size(1), weight.size(1));
  CHECK_GT(input.size(0), 0);
  CHECK_LE(input.size(0), 48);
  CHECK_GT(weight.size(0), 0);
  CHECK_GT(weight.size(1), 0);
  CHECK_GT(splits, 0);
  CHECK_LE(splits, 32);
  CHECK_EQ(splits & (splits - 1), 0);
  CHECK_EQ(weight.size(0) % 32, 0);
  CHECK_EQ(weight.size(1) % (32 * splits), 0);
  CHECK_EQ(weight_scale.size(0), weight.size(0) / 32);
  CHECK_EQ(weight_scale.size(1), weight.size(1) / 32);
  CHECK_LE(input.size(0) * weight.size(0), std::numeric_limits<int32_t>::max());
  CHECK(!directory.empty());
  torch::DeviceGuard guard(input.device());
  // Offline Triton compilation uses the same pointer alignment specialization
  // as the reference JIT. Contiguity alone does not guarantee an aligned view.
  CHECK_EQ(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16, 0);
  CHECK_EQ(reinterpret_cast<uintptr_t>(weight_scale.data_ptr()) % 16, 0);
  const int64_t rows = input.size(0);
  const int64_t columns = weight.size(0);
  const int64_t hidden = weight.size(1);
  const std::string shape_directory = prequant_shape_directory(
      directory, rows, columns, hidden, splits);
  const torch::Tensor quantized =
      torch::empty_like(input, input.options().dtype(torch::kFloat8_e4m3fn));
  const torch::Tensor input_scale =
      torch::empty({rows, hidden / 32}, input.options().dtype(torch::kFloat32));
  const torch::Tensor partials = torch::empty(
      {splits, rows, columns}, input.options().dtype(torch::kFloat32));
  torch::Tensor output = torch::empty({rows, columns}, input.options());
  void* input_pointer = input.data_ptr();
  void* quantized_pointer = quantized.data_ptr();
  void* input_scale_pointer = input_scale.data_ptr();
  void* weight_pointer = weight.data_ptr();
  void* weight_scale_pointer = weight_scale.data_ptr();
  void* partial_pointer = partials.data_ptr();
  void* output_pointer = output.data_ptr();
  std::array<void*, 3> quant_arguments = {
      &input_pointer, &quantized_pointer, &input_scale_pointer};
  launch_musa_aot_kernel(
      input.device(),
      shape_directory,
      "quant",
      {static_cast<uint32_t>((rows * hidden / 32 + 15) / 16), 1, 1},
      quant_arguments.data());
  std::array<void*, 5> gemm_arguments = {&quantized_pointer,
                                         &weight_pointer,
                                         &input_scale_pointer,
                                         &weight_scale_pointer,
                                         &partial_pointer};
  launch_musa_aot_kernel(
      input.device(),
      shape_directory,
      "gemm",
      {static_cast<uint32_t>(columns / 32), static_cast<uint32_t>(splits), 1},
      gemm_arguments.data());
  int32_t elements = static_cast<int32_t>(rows * columns);
  std::array<void*, 3> reduction = {
      &partial_pointer, &output_pointer, &elements};
  launch_musa_aot_kernel(input.device(),
                         shape_directory,
                         "reduce",
                         {static_cast<uint32_t>((elements + 255) / 256), 1, 1},
                         reduction.data());
  return output;
}

}  // namespace xllm::kernel::musa
