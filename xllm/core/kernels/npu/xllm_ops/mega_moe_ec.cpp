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

// The model owns a private HCCL communicator. Only the overlap kernel
// touches its windows after initialization.
#include <pybind11/pybind11.h>

#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

#ifdef XLLM_ENABLE_MEGA_MOE_EC
#include <c10/util/strides.h>
#include <dlfcn.h>
#include <hccl/hccl.h>
#include <hccl/hccl_mc2.h>
#include <pybind11/stl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "mega_moe_ec_window.h"
#endif

namespace xllm::kernel::npu {
#ifdef XLLM_ENABLE_MEGA_MOE_EC
namespace {
namespace ec = ::mega_moe_ec;
namespace py = pybind11;
using Geometry = std::array<uint32_t, 5>;
extern "C" int rtGetC2cCtrlAddr(uint64_t*, uint32_t*);

void check_hccl(HcclResult result, const char* operation) {
  TORCH_CHECK(result == HCCL_SUCCESS,
              operation,
              " failed: ",
              static_cast<int32_t>(result));
}

// Some CANN releases export the IPC query only through the framework DSO.
using GetRemote = HcclResult (*)(HcclComm, uint64_t, void**, uint64_t*);
GetRemote remote_query() {
  static auto query = [] {
    auto* lib = dlopen("libhccl.so", RTLD_NOW | RTLD_LOCAL);
    auto* sym = lib ? dlsym(lib, "HcclGetRemoteIpcHcclBuf") : nullptr;
    return reinterpret_cast<GetRemote>(sym);
  }();
  return query;
}

// Symmetric addresses must reference the original window. EXEC_NPU_CMD
// takes ownership of each aclTensor descriptor and releases it after launch.
aclTensor* nd_view(void* data, aclDataType dtype, torch::IntArrayRef shape) {
  const auto strides = c10::contiguous_strides(shape);
  const auto* dims = shape.data();
  const auto rank = shape.size();
  static const auto create =
      aclnn::detail::get_op_api_func<aclnn::detail::AclCreateTensorFn>(
          "aclCreateTensor");
  CHECK(create != nullptr);
  auto* view = create(
      dims, rank, dtype, strides.data(), 0, ACL_FORMAT_ND, dims, rank, data);
  CHECK(view != nullptr);
  return view;
}

std::mutex window_mutex;

class Window final {
 public:
  static ec::Request model(const Geometry& shape,
                           uint32_t tokens = 0,
                           uint32_t capacity = 0,
                           float scale = 0) {
    const auto& [ep, experts, hidden, intermediate, width] = shape;
    return {ep, experts, hidden, intermediate, width, tokens, capacity, scale};
  }

  static bool runtime_available() {
    static const bool ready =
        aclnn::detail::get_op_api_func_addr("aclnnMegaMoeEcOverlap") &&
        aclnn::detail::get_op_api_func_addr(
            "aclnnMegaMoeEcOverlapGetWorkspaceSize") &&
        remote_query() != nullptr;
    return ready;
  }

  static bool supports(const Geometry& shape) {
    return ec::SupportsModel(model(shape)) && runtime_available();
  }

  // Report failed queries to every rank before any rank enters HCCL init.
  static std::array<int64_t, 4> topology() {
    const auto device = c10_npu::getCurrentNPUStream().device_index();
    const auto query = [device](aclrtDevAttr attr) -> int64_t {
      int64_t value = -1;
      if (aclrtGetDeviceInfo(device, attr, &value) != ACL_SUCCESS ||
          value == UINT32_MAX) {
        return -1;
      }
      return value;
    };
    int32_t physical = -1;
    if (aclrtGetPhyDevIdByLogicDevId(device, &physical) != ACL_SUCCESS) {
      physical = -1;
    }
    return {query(ACL_DEV_ATTR_SUPER_POD_ID),
            query(ACL_DEV_ATTR_SUPER_POD_SERVER_ID),
            query(ACL_DEV_ATTR_SUPER_POD_DEVICE_ID),
            physical};
  }

  static std::shared_ptr<Window> open(const Geometry& shape,
                                      uint32_t tokens,
                                      uint32_t capacity,
                                      float scale,
                                      int32_t rank,
                                      const std::shared_ptr<Window>& cached,
                                      const py::function& agree,
                                      const py::function& exchange) {
    const auto request = model(shape, tokens, capacity, scale);
    ec::WorldLayout layout{};
    if (!ec::PlanWorld(request, layout)) {
      return nullptr;
    }
    TORCH_CHECK_VALUE(runtime_available(),
                      "MegaMoE EC requires the fused HCCL operator and "
                      "HcclGetRemoteIpcHcclBuf");
    const int32_t world = static_cast<int32_t>(request.epSize);
    TORCH_CHECK_VALUE(rank >= 0 && rank < world, "Invalid MegaMoE EC rank");
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto offsets = py::make_tuple(
        layout.rows, layout.stride, layout.pitch, layout.windowBytes);
    bool needs_window = true;
    if (cached) {
      py::gil_scoped_release release;
      std::lock_guard<std::mutex> lock(window_mutex);
      if (active_ == cached.get()) {
        TORCH_CHECK_VALUE(!cached->in_use_, "MegaMoE EC window is busy");
        TORCH_CHECK_VALUE(
            stream.device_index() == cached->stream_->device_index(),
            "MegaMoE EC window cannot migrate between devices");
        // The agreement collective must follow the old stream on every rank.
        if (cached->stream_ != stream) {
          cached->drain();
        }
        needs_window = cached->rank_ != rank ||
                       cached->request_.epSize != request.epSize ||
                       layout.windowBytes > cached->allocated_bytes_;
      }
    }
    const bool rebuild = agree(offsets, needs_window).cast<bool>();
    if (cached && !rebuild) {
      std::lock_guard<std::mutex> lock(window_mutex);
      TORCH_CHECK_VALUE(
          !needs_window && active_ == cached.get() && !cached->in_use_,
          "MegaMoE EC window is incompatible, closed or busy");
      cached->stream_ = stream;
      cached->request_ = request;
      cached->layout_ = layout;
      cached->in_use_ = true;
      return cached;
    }
    if (cached) {
      py::gil_scoped_release release;
      cached->close();
    }
    // Reserve before the collective. Never hold a native mutex across Python.
    auto owner = std::make_shared<Window>();
    {
      std::lock_guard<std::mutex> lock(window_mutex);
      TORCH_CHECK_VALUE(!orphaned_,
                        "An unclosed HCCL session requires worker restart");
      TORCH_CHECK_VALUE(!active_, "MegaMoE EC window already active");
      active_ = owner.get();
    }
    HcclRootInfo root{};
    if (rank == 0) {
      check_hccl(HcclGetRootInfo(&root), "HcclGetRootInfo");
    }
    auto uid =
        exchange(py::bytes(reinterpret_cast<const char*>(&root), sizeof(root)))
            .cast<std::string>();
    TORCH_CHECK_VALUE(uid.size() == sizeof(root), "Invalid HCCL root info");
    std::memcpy(&root, uid.data(), sizeof(root));

    py::gil_scoped_release release;
    owner->request_ = request;
    owner->layout_ = layout;
    owner->rank_ = rank;
    try {
      owner->initialize(root, stream);
    } catch (...) {
      owner->close();
      throw;
    }
    std::lock_guard<std::mutex> lock(window_mutex);
    owner->in_use_ = owner->missing_peer_ < 0;
    return owner;
  }

  void initialize(const HcclRootInfo& root, const c10_npu::NPUStream& stream) {
    const uint32_t world = request_.epSize;
    constexpr uint64_t mib = 1ULL << 20;
    // Configure only this communicator. Keep the SP group free for control.
    const uint64_t needed = layout_.windowBytes + ec::kControlBytes;
    HcclCommConfig config;
    HcclCommConfigInit(&config);
    config.hcclBufferSize = (needed + mib - 1) / mib;
    check_hccl(HcclCommInitRootInfoConfig(world, &root, rank_, &config, &comm_),
               "HcclCommInitRootInfoConfig");

    // Populate AIV full-mesh resources without launching an AllToAllV.
    constexpr uint8_t aiv = 4, all_to_all_v = 8;
    char algorithm[] = "AlltoAll=level0:fullmesh;level1:pairwise";
    void* args = nullptr;
    check_hccl(HcclKfcAllocOpArgs(&args), "HcclKfcAllocOpArgs");
    std::unique_ptr<void, decltype(&HcclKfcFreeOpArgs)> guard(
        args, HcclKfcFreeOpArgs);
    check_hccl(HcclKfcOpArgsSetCommEngine(args, aiv), "SetCommEngine");
    check_hccl(HcclKfcOpArgsSetAlgConfig(args, algorithm), "SetAlgConfig");
    void* context = nullptr;
    check_hccl(HcclCreateOpResCtx(comm_, all_to_all_v, args, &context),
               "HcclCreateOpResCtx");
    TORCH_CHECK(context, "Missing HCCL resource context");
    uint32_t length = 0;
    TORCH_CHECK(rtGetC2cCtrlAddr(&sync_, &length) == 0 && sync_,
                "Missing A3 control address");

    std::vector<int64_t> table(world + 2);
    table[0] = rank_;
    table[1] = world;
    auto get_remote = remote_query();
    for (uint32_t i = 0; i < world; ++i) {
      void* base = nullptr;
      uint64_t bytes = 0;
      auto result = i == rank_ ? HcclGetHcclBuffer(comm_, &base, &bytes)
                               : get_remote(comm_, i, &base, &bytes);
      if (result != HCCL_SUCCESS || !base || bytes < needed) {
        missing_peer_ = i;
        return;
      }
      allocated_bytes_ = std::min(allocated_bytes_, bytes - ec::kControlBytes);
      table[i + 2] = reinterpret_cast<int64_t>(base);
    }
    auto* local = reinterpret_cast<uint8_t*>(table[rank_ + 2]);
    TORCH_CHECK(aclrtMemset(local, ec::kControlBytes, 0, ec::kControlBytes) ==
                    ACL_SUCCESS,
                "Cannot initialize HCCL window control area");
    window_ = local + ec::kControlBytes;
    peer_table_ = torch::tensor(table, torch::kInt64).to(stream.device());
    stream_ = stream;
  }

  void finish() {
    std::lock_guard<std::mutex> lock(window_mutex);
    // The fused kernel fences its peer reads. Reuse on the same stream needs no
    // host wait.
    in_use_ = false;
  }

  void close() {
    std::lock_guard<std::mutex> lock(window_mutex);
    if (active_ != this) {
      return;
    }
    if (stream_) {
      drain();
    }
    peer_table_ = torch::Tensor();
    window_ = nullptr;
    stream_.reset();
    auto status = comm_ ? HcclCommDestroy(comm_) : HCCL_SUCCESS;
    comm_ = nullptr;
    active_ = nullptr;
    in_use_ = false;
    orphaned_ = status != HCCL_SUCCESS;
    TORCH_CHECK_VALUE(
        status == HCCL_SUCCESS, "MegaMoE EC HCCL destroy failed: ", status);
  }

  ~Window() {
    // Only explicit close may destroy the communicator collectively.
    std::lock_guard<std::mutex> lock(window_mutex);
    if (active_ == this) {
      active_ = nullptr;
      orphaned_ = comm_ != nullptr;
    }
  }

  static const Window& current() {
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK_VALUE(active_ && active_->in_use_ && active_->stream_ == stream,
                      "MegaMoE EC requires its active request stream");
    return *active_;
  }

  void check_tensor(const torch::Tensor& t,
                    torch::ScalarType dtype,
                    torch::IntArrayRef shape) const {
    TORCH_CHECK_VALUE(t.device().is_privateuseone() &&
                          t.get_device() == stream_->device_index() &&
                          t.is_contiguous() && t.scalar_type() == dtype &&
                          t.sizes() == shape,
                      "MegaMoE EC expected contiguous ",
                      dtype,
                      " ",
                      shape,
                      " on NPU ",
                      static_cast<int32_t>(stream_->device_index()));
  }

  aclTensor* window_view(uint64_t offset,
                         torch::IntArrayRef shape,
                         aclDataType type = ACL_BF16) const {
    return nd_view(window_ + offset, type, shape);
  }

  // Packed B retains logical ND dimensions in the generated ACLNN contract.
  // In particular the default 3-D NCL descriptor would be wrong for expert B.
  void check_weight(const torch::Tensor& w,
                    int64_t n,
                    int64_t k,
                    int64_t local = 0) const {
    constexpr int64_t block = ec::kBlock;
    const int64_t packed[] = {local, n / block, k / block, block, block};
    const torch::IntArrayRef shape(packed);
    check_tensor(w, torch::kBFloat16, local ? shape : shape.slice(1));
  }

  ec::Request request_{};
  ec::WorldLayout layout_{};
  int64_t rank_ = 0;
  torch::Tensor peer_table_;
  uint64_t sync_ = 0;
  int32_t missing_peer_ = -1;

 private:
  void drain() const {
    const auto status =
        aclrtSynchronizeStream(stream_->stream(/*need_empty=*/true));
    TORCH_CHECK_VALUE(status == ACL_SUCCESS,
                      "MegaMoE EC stream synchronization failed: ",
                      status);
  }

  static inline Window* active_ = nullptr;
  static inline bool orphaned_ = false;
  uint64_t allocated_bytes_ = UINT64_MAX;
  bool in_use_ = false;
  HcclComm comm_ = nullptr;
  uint8_t* window_ = nullptr;
  std::optional<c10_npu::NPUStream> stream_;
};
}  // namespace

void bind_mega_moe_ec_window(py::module_& module) {
  py::class_<Window, std::shared_ptr<Window>>(module, "MegaMoEECWindow")
      .def_static("supports", &Window::supports)
      .def_static("topology", &Window::topology)
      .def_static("open", &Window::open)
      .def_readonly("missing_peer", &Window::missing_peer_)
      .def("finish", &Window::finish, py::call_guard<py::gil_scoped_release>())
      .def("close", &Window::close, py::call_guard<py::gil_scoped_release>());
}
#else
void bind_mega_moe_ec_window(pybind11::module_& /*unused*/) {}
#endif

torch::Tensor mega_moe_ec(const torch::Tensor& x,
                          const torch::Tensor& router,
                          const torch::Tensor& offsets,
                          const torch::Tensor& columns,
                          const torch::Tensor& w1,
                          const torch::Tensor& w2,
                          const torch::Tensor& sw1,
                          const torch::Tensor& sw2,
                          const torch::Tensor& gate) {
#ifndef XLLM_ENABLE_MEGA_MOE_EC
  TORCH_CHECK_NOT_IMPLEMENTED(false,
                              "MegaMoE EC requires an xLLM build with the "
                              "MegaMoeEcOverlap HCCL operator");
#else
  std::lock_guard<std::mutex> lock(window_mutex);
  const auto& session = Window::current();
  const auto& r = session.request_;
  const int64_t local = r.experts / r.epSize;
  const auto& layout = session.layout_;
  const int64_t rows = layout.rows;
  session.check_tensor(x, torch::kBFloat16, {rows, r.hidden});
  session.check_tensor(offsets, torch::kFloat32, {1, r.validTokens});
  session.check_tensor(columns, torch::kInt64, {r.capacity});
  session.check_weight(router, r.experts, r.hidden);
  session.check_weight(w1, 2 * r.intermediate, r.hidden, local);
  session.check_weight(w2, r.hidden, r.intermediate, local);
  session.check_weight(sw1, 2 * r.width, r.hidden);
  session.check_weight(sw2, r.hidden, r.width);
  session.check_weight(gate, ec::kGateWidth, r.hidden);
  auto output = torch::empty_like(x);
  const int64_t sync = static_cast<int64_t>(session.sync_);
  const int64_t nz = 1;
  const double scale = r.routedScale;

  auto* projection =
      nd_view(router.data_ptr(), ACL_BF16, {r.experts, r.hidden});
  auto* scores = session.window_view(0, {rows + layout.pitch, r.experts});
  auto* published = session.window_view(layout.published, {rows, r.hidden});
  auto* positions = session.window_view(
      layout.positions, {local, r.epSize * layout.stride}, ACL_INT32);
  auto* bank = session.window_view(layout.bank, {local * r.capacity, r.hidden});
  auto* routed_up =
      nd_view(w1.data_ptr(), ACL_BF16, {local, 2 * r.intermediate, r.hidden});
  auto* routed_down =
      nd_view(w2.data_ptr(), ACL_BF16, {local, r.hidden, r.intermediate});
  auto* shared_up = nd_view(sw1.data_ptr(), ACL_BF16, {2 * r.width, r.hidden});
  auto* shared_down = nd_view(sw2.data_ptr(), ACL_BF16, {r.hidden, r.width});
  auto* shared_gate =
      nd_view(gate.data_ptr(), ACL_BF16, {ec::kGateWidth, r.hidden});
  EXEC_NPU_CMD(aclnnMegaMoeEcOverlap,
               x,
               projection,
               offsets,
               columns,
               routed_up,
               routed_down,
               shared_up,
               shared_down,
               shared_gate,
               session.peer_table_,
               sync,
               nz,
               session.rank_,
               scale,
               scores,
               published,
               positions,
               bank,
               output);
  return output;
#endif
}
}  // namespace xllm::kernel::npu
