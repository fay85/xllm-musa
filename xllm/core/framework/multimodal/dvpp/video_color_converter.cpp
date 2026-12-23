/* Copyright 2026 The xLLM Authors.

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

#include "core/framework/multimodal/dvpp/video_color_converter.h"

#include <acl/acl_rt.h>
#include <acl/dvpp/hi_dvpp.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace xllm {
namespace {
void check_dvpp(int32_t status, const char* operation) {
  if (status != 0) {
    throw std::runtime_error(std::string(operation) +
                             " failed, status=" + std::to_string(status));
  }
}

using DvppBuffer = std::unique_ptr<void, decltype(&hi_mpi_dvpp_free)>;

DvppBuffer allocate_buffer(int32_t device, uint32_t bytes) {
  void* buffer = nullptr;
  check_dvpp(hi_mpi_dvpp_malloc(device, &buffer, bytes), "hi_mpi_dvpp_malloc");
  return DvppBuffer(buffer, &hi_mpi_dvpp_free);
}

// One channel per worker. VPC requires DVPP-allocated input and output.
class DvppVideoColorConverter final : public VideoFrameConverter {
 public:
  DvppVideoColorConverter() {
    check_dvpp(aclrtGetDevice(&device_), "aclrtGetDevice");
    check_dvpp(hi_mpi_sys_init(), "hi_mpi_sys_init");
    try {
      hi_vpc_chn_attr attr{};
      check_dvpp(hi_mpi_vpc_create_chn(device_, &attr),
                 "hi_mpi_vpc_create_chn");
      open_ = true;
      check_dvpp(hi_mpi_sys_set_chn_csc_matrix(
                     HI_ID_VPC, device_, HI_CSC_MATRIX_BT601_NARROW, nullptr),
                 "BT.601");
      rgb_ = allocate_buffer(device_, kRgbBytes);
      nv12_ = allocate_buffer(device_, kNv12Bytes);
    } catch (...) {
      close();
      throw;
    }
  }
  ~DvppVideoColorConverter() override { close(); }
  DvppVideoColorConverter(const DvppVideoColorConverter&) = delete;
  DvppVideoColorConverter& operator=(const DvppVideoColorConverter&) = delete;

  torch::Tensor convert(const torch::Tensor& rgb) override {
    if (!(open_ && rgb.device().type() == torch::DeviceType::PrivateUse1 &&
          rgb.get_device() == device_ && rgb.scalar_type() == torch::kUInt8 &&
          rgb.is_contiguous() && rgb.dim() == 4 && rgb.size(1) > 0 &&
          rgb.size(1) <= kHeight && rgb.size(1) % 2 == 0 && rgb.size(2) > 0 &&
          rgb.size(2) <= kWidth && rgb.size(2) % 16 == 0 && rgb.size(3) == 3)) {
      throw std::invalid_argument(
          "Expected contiguous NPU RGB frames [T,H,W,3] with even H and "
          "16-aligned W");
    }
    const uint32_t width = static_cast<uint32_t>(rgb.size(2));
    const uint32_t height = static_cast<uint32_t>(rgb.size(1));
    const uint32_t rgb_bytes = height * width * 3;
    const uint32_t nv12_bytes = rgb_bytes / 2;
    torch::Tensor output =
        torch::empty({rgb.size(0), height * 3 / 2, width}, rgb.options());
    hi_vpc_pic_info src{rgb_.get(),
                        rgb_bytes,
                        width,
                        height,
                        width * 3,
                        height,
                        HI_PIXEL_FORMAT_RGB_888};
    hi_vpc_pic_info dst{nv12_.get(),
                        nv12_bytes,
                        width,
                        height,
                        width,
                        height,
                        HI_PIXEL_FORMAT_YUV_SEMIPLANAR_420};
    for (int64_t i = 0; i < rgb.size(0); ++i) {
      check_dvpp(aclrtMemcpy(rgb_.get(),
                             rgb_bytes,
                             rgb.data_ptr<uint8_t>() + i * rgb_bytes,
                             rgb_bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE),
                 "Copy RGB");
      uint32_t task = 0;
      check_dvpp(hi_mpi_vpc_convert_color_to_yuv420(
                     device_, &src, &dst, &task, kTimeoutMs),
                 "Convert RGB to NV12");
      check_dvpp(hi_mpi_vpc_get_process_result(device_, task, kTimeoutMs),
                 "Wait for NV12");
      check_dvpp(aclrtMemcpy(output.data_ptr<uint8_t>() + i * nv12_bytes,
                             nv12_bytes,
                             nv12_.get(),
                             nv12_bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE),
                 "Copy NV12");
    }
    return output;
  }

 private:
  void close() {
    if (open_) {
      hi_mpi_vpc_destroy_chn(device_);
    }
    nv12_.reset();
    rgb_.reset();
    hi_mpi_sys_exit();
  }
  static constexpr uint32_t kWidth = 1920;
  static constexpr uint32_t kHeight = 1088;
  static constexpr uint32_t kRgbBytes = kWidth * kHeight * 3;
  static constexpr uint32_t kNv12Bytes = kRgbBytes / 2;
  static constexpr int32_t kTimeoutMs = 5000;
  int32_t device_ = -1;
  bool open_ = false;
  DvppBuffer rgb_{nullptr, &hi_mpi_dvpp_free};
  DvppBuffer nv12_{nullptr, &hi_mpi_dvpp_free};
};
}  // namespace

std::unique_ptr<VideoFrameConverter> VideoFrameConverter::create() {
  return std::make_unique<DvppVideoColorConverter>();
}
}  // namespace xllm
