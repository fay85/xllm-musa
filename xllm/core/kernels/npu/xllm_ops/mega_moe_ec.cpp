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

// Own the request's SHMEM window and launch the three EC kernels on xLLM's
// current NPU stream.
#include <pybind11/pybind11.h>

#include "core/kernels/npu/xllm_ops/xllm_ops_api.h"

#ifdef XLLM_ENABLE_MEGA_MOE_EC
#include <c10/util/strides.h>
#include <dlfcn.h>
#include <pybind11/stl.h>
#include <shmem.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"
#include "core/kernels/npu/aclnn/pytorch_npu_helper.hpp"
#include "mega_moe_ec_world.h"
#endif

namespace xllm::kernel::npu {
#ifdef XLLM_ENABLE_MEGA_MOE_EC
namespace {
namespace ec = ::mega_moe_ec;
namespace py = pybind11;
using Geometry = std::array<uint32_t, 5>;
constexpr uint64_t kHeapReserve = 64ULL << 20;

// Loading the regular xLLM extension must also work on hosts without SHMEM.
class Shmem final {
 private:
  // RUNPATH only covers direct loads. Load the bundled dependency first.
  [[maybe_unused]] void* utils_ =
      dlopen("libshmem_utils.so", RTLD_NOW | RTLD_LOCAL);
  void* handle_ = dlopen("libshmem.so", RTLD_NOW | RTLD_LOCAL);

  template <typename Fn>
  Fn symbol(const char* name) const {
    return handle_ ? reinterpret_cast<Fn>(dlsym(handle_, name)) : nullptr;
  }

 public:
  decltype(&aclshmemx_get_uniqueid) unique_id =
      symbol<decltype(unique_id)>("aclshmemx_get_uniqueid");
  decltype(&aclshmemx_set_attr_uniqueid_args) set_args =
      symbol<decltype(set_args)>("aclshmemx_set_attr_uniqueid_args");
  decltype(&aclshmemx_init_attr) init =
      symbol<decltype(init)>("aclshmemx_init_attr");
  decltype(&aclshmem_malloc) allocate =
      symbol<decltype(allocate)>("aclshmem_malloc");
  decltype(&aclshmem_free) release = symbol<decltype(release)>("aclshmem_free");
  decltype(&aclshmem_finalize) finalize =
      symbol<decltype(finalize)>("aclshmem_finalize");
  decltype(&shmemx_get_ffts_config) sync =
      symbol<decltype(sync)>("util_get_ffts_config");

  decltype(&aclshmem_team_split_2d) split =
      symbol<decltype(split)>("aclshmem_team_split_2d");
  decltype(&aclshmem_team_destroy) destroy =
      symbol<decltype(destroy)>("aclshmem_team_destroy");
  decltype(&aclshmem_team_n_pes) size =
      symbol<decltype(size)>("aclshmem_team_n_pes");
  decltype(&aclshmem_team_my_pe) rank =
      symbol<decltype(rank)>("aclshmem_team_my_pe");
  decltype(&aclshmem_team_translate_pe) translate =
      symbol<decltype(translate)>("aclshmem_team_translate_pe");
  decltype(&aclshmem_ptr) ptr = symbol<decltype(ptr)>("aclshmem_ptr");

  bool available() const {
    return unique_id && set_args && init && allocate && release && finalize &&
           sync && split && destroy && size && rank && translate && ptr;
  }
};

const Shmem& comm() {
  static const Shmem api;
  return api;
}

bool has_operator(const char* name) {
  const std::string query = std::string(name) + "GetWorkspaceSize";
  return aclnn::detail::get_op_api_func_addr(name) &&
         aclnn::detail::get_op_api_func_addr(query.c_str());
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

// SHMEM admits one active window per process. The Python request owns it.
// The three kernels borrow it only while holding this lock.
std::mutex window_mutex;

class Window final {
 public:
  static ec::Request model(const Geometry& shape) {
    const auto& [ep, experts, hidden, intermediate, width] = shape;
    return {ep, experts, hidden, intermediate, width, 0, 0, 0, 0.0f};
  }

  static void check_runtime() {
    static const bool ready = comm().available() &&
                              has_operator("aclnnMegaMoeEcPublish") &&
                              has_operator("aclnnMegaMoeEcGlobalExperts") &&
                              has_operator("aclnnMegaMoeEcFinalize");
    TORCH_CHECK_VALUE(ready,
                      "MegaMoE EC requires SHMEM and all three EC kernels");
  }

  static bool supports(const Geometry& shape) {
    if (!ec::SupportsModel(model(shape))) {
      return false;
    }
    check_runtime();
    return true;
  }

  static std::unique_ptr<Window> open(const Geometry& shape,
                                      uint32_t tokens,
                                      uint32_t capacity,
                                      float scale,
                                      bool nz,
                                      int32_t rank,
                                      uint32_t edp,
                                      const py::function& exchange) {
    auto request = model(shape);
    request.validTokens = tokens;
    request.capacity = capacity;
    request.routedScale = scale;
    ec::WorldLayout layout{};
    if (!ec::PlanWorld(request, edp, layout)) {
      return nullptr;
    }
    check_runtime();
    const int32_t ep = static_cast<int32_t>(request.epSize);
    const int32_t world = ep * static_cast<int32_t>(edp);
    TORCH_CHECK_VALUE(rank >= 0 && rank < world, "Invalid MegaMoE EC rank");
    // Reserve before the collective. Never hold a native mutex across Python.
    auto owner = std::make_unique<Window>();
    {
      std::lock_guard<std::mutex> lock(window_mutex);
      TORCH_CHECK_VALUE(!active_, "MegaMoE EC window already active");
      active_ = owner.get();
    }
    const auto& api = comm();
    aclshmemx_uniqueid_t id{};
    if (rank == 0) {
      CHECK_EQ(api.unique_id(&id), 0);
    }
    const auto wire = py::bytes(reinterpret_cast<const char*>(&id), sizeof(id));
    const auto offsets = py::make_tuple(
        layout.rows, layout.stride, layout.pitch, layout.windowBytes);
    const auto uid = exchange(wire, offsets).cast<std::string>();
    TORCH_CHECK_VALUE(uid.size() == sizeof(id), "Invalid SHMEM unique ID");
    std::memcpy(&id, uid.data(), sizeof(id));

    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(window_mutex);
    const auto stream = c10_npu::getCurrentNPUStream();
    owner->request_ = request;
    owner->layout_ = layout;
    owner->weight_nz_ = nz;
    aclshmemx_init_attr_t attr{};
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    CHECK_EQ(api.set_args(
                 rank, world, layout.windowBytes + kHeapReserve, &id, &attr),
             0);
    CHECK_EQ(api.init(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr), 0);
    owner->stream_ = stream;
    owner->rank_ = rank;
    owner->edp_ = edp;
    if (edp > 1) {
      CHECK_EQ(
          api.split(ACLSHMEM_TEAM_WORLD, ep, &owner->team_, &owner->replicas_),
          0);
    }
    CHECK_EQ(api.size(owner->team_), ep);
    CHECK_EQ(api.rank(owner->team_), rank % ep);
    for (int32_t i = 0; i < ep; ++i) {
      CHECK_EQ(api.translate(owner->team_, i, ACLSHMEM_TEAM_WORLD),
               rank / ep * ep + i);
    }
    owner->window_ = static_cast<uint8_t*>(api.allocate(layout.windowBytes));
    CHECK(owner->window_ != nullptr)
        << "SHMEM allocation failed for " << layout.windowBytes << " bytes";
    for (int32_t peer = 0; peer < world; ++peer) {
      CHECK(api.ptr(owner->window_, peer) != nullptr)
          << "Missing SHMEM mapping for rank " << peer;
    }
    CHECK_NE(api.sync(), 0);
    return owner;
  }

  void close() {
    std::lock_guard<std::mutex> lock(window_mutex);
    if (active_ != this) {
      return;
    }
    active_ = nullptr;
    if (stream_) {
      // Submit pending torch_npu work before waiting for the last device read
      // from SHMEM. Only drain the queue once, when closing the request.
      CHECK_EQ(aclrtSynchronizeStream(stream_->stream(/*need_empty=*/true)),
               ACL_SUCCESS);
      if (replicas_ != ACLSHMEM_TEAM_INVALID) {
        comm().destroy(replicas_);
      }
      if (team_ != ACLSHMEM_TEAM_WORLD && team_ != ACLSHMEM_TEAM_INVALID) {
        comm().destroy(team_);
      }
      if (window_) {
        comm().release(window_);
      }
      CHECK_EQ(comm().finalize(), 0);
    }
  }
  ~Window() { close(); }

  static const Window& current() {
    const auto stream = c10_npu::getCurrentNPUStream();
    TORCH_CHECK_VALUE(active_ && active_->window_ && active_->stream_ == stream,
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

  // Fresh descriptors for each launch. Their backing storage stays in SHMEM.
  aclTensor* scores() const {
    return nd_view(
        window_, ACL_BF16, {layout_.rows + layout_.pitch, ec::kExperts});
  }
  aclTensor* published() const {
    return nd_view(
        window_ + layout_.published, ACL_BF16, {layout_.rows, ec::kHidden});
  }
  aclTensor* positions() const {
    return nd_view(
        window_ + layout_.positions,
        ACL_INT32,
        {ec::kExperts / request_.epSize, request_.epSize * layout_.stride});
  }
  aclTensor* bank() const {
    return nd_view(
        window_ + layout_.bank,
        ACL_BF16,
        {ec::kExperts / request_.epSize * request_.capacity, ec::kHidden});
  }

  // Packed B retains logical ND dimensions in the generated ACLNN contract.
  // In particular the default 3-D NCL descriptor would be wrong for expert B.
  void check_weight(const torch::Tensor& w,
                    int64_t n,
                    int64_t k,
                    int64_t local = 0) const {
    constexpr int64_t block = ec::kBlock;
    const int64_t packed[] = {local, n / block, k / block, block, block};
    const int64_t dense[] = {local, n, k};
    const torch::IntArrayRef shape =
        weight_nz_ ? torch::IntArrayRef(packed) : torch::IntArrayRef(dense);
    check_tensor(w, torch::kBFloat16, local ? shape : shape.slice(1));
  }

  ec::Request request_{};
  ec::WorldLayout layout_{};
  int64_t rank_ = 0;
  int64_t edp_ = 1;
  aclshmem_team_t team_ = ACLSHMEM_TEAM_WORLD;
  int64_t weight_nz_ = 0;

 private:
  static inline Window* active_ = nullptr;
  aclshmem_team_t replicas_ = ACLSHMEM_TEAM_INVALID;
  uint8_t* window_ = nullptr;
  std::optional<c10_npu::NPUStream> stream_;
};
}  // namespace

void bind_mega_moe_ec_window(py::module_& module) {
  py::class_<Window>(module, "MegaMoEECWindow")
      .def_static("supports", &Window::supports)
      .def_static("open", &Window::open)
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
                              "three EC operators and SHMEM");
#else
  std::lock_guard<std::mutex> lock(window_mutex);
  const auto& session = Window::current();
  const auto& r = session.request_;
  const int64_t local = r.experts / r.epSize;
  const int64_t rows = session.layout_.rows;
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
  auto activation = torch::empty({rows, r.width}, x.options());
  const int64_t sync = static_cast<int64_t>(comm().sync());
  const int64_t nz = session.weight_nz_;
  const int64_t rank = session.rank_;
  const int64_t edp = session.edp_;
  const int64_t team = session.team_;
  const int64_t tokens = r.validTokens;
  const double scale = r.routedScale;

  auto* projection =
      nd_view(router.data_ptr(), ACL_BF16, {r.experts, r.hidden});
  auto* scores = session.scores();
  auto* published = session.published();
  EXEC_NPU_CMD(
      aclnnMegaMoeEcPublish, x, projection, sync, nz, scores, published);

  scores = session.scores();
  published = session.published();
  auto* positions = session.positions();
  auto* bank = session.bank();
  auto* routed_up =
      nd_view(w1.data_ptr(), ACL_BF16, {local, 2 * r.intermediate, r.hidden});
  auto* routed_down =
      nd_view(w2.data_ptr(), ACL_BF16, {local, r.hidden, r.intermediate});
  auto* shared_up = nd_view(sw1.data_ptr(), ACL_BF16, {2 * r.width, r.hidden});
  EXEC_NPU_CMD(aclnnMegaMoeEcGlobalExperts,
               x,
               scores,
               published,
               offsets,
               columns,
               routed_up,
               routed_down,
               shared_up,
               sync,
               nz,
               rank,
               edp,
               positions,
               bank,
               activation);

  scores = session.scores();
  positions = session.positions();
  bank = session.bank();
  auto* shared_down = nd_view(sw2.data_ptr(), ACL_BF16, {r.hidden, r.width});
  auto* shared_gate =
      nd_view(gate.data_ptr(), ACL_BF16, {ec::kGateWidth, r.hidden});
  EXEC_NPU_CMD(aclnnMegaMoeEcFinalize,
               activation,
               scores,
               positions,
               bank,
               shared_down,
               shared_gate,
               sync,
               nz,
               rank,
               edp,
               team,
               tokens,
               scale,
               output);
  return output;
#endif
}
}  // namespace xllm::kernel::npu
