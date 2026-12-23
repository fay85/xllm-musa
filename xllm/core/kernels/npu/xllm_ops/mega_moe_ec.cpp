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

// Own the model's SHMEM window and launch the three EC kernels on xLLM's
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

// One model owns the symmetric heap. Only an active request may launch kernels.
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

  // Report failed queries to every rank before any rank enters SHMEM init.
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
                                      bool nz,
                                      int32_t rank,
                                      uint32_t edp,
                                      const std::shared_ptr<Window>& cached,
                                      const py::function& agree,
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
    const auto stream = c10_npu::getCurrentNPUStream();
    const auto offsets = py::make_tuple(
        layout.rows, layout.stride, layout.pitch, layout.windowBytes);
    bool needs_heap = true;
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
        needs_heap = cached->rank_ != rank || cached->edp_ != edp ||
                     cached->request_.epSize != request.epSize ||
                     cached->weight_nz_ != nz ||
                     layout.windowBytes > cached->allocated_bytes_;
      }
    }
    const bool rebuild = agree(offsets, needs_heap).cast<bool>();
    if (cached && !rebuild) {
      std::lock_guard<std::mutex> lock(window_mutex);
      TORCH_CHECK_VALUE(
          !needs_heap && active_ == cached.get() && !cached->in_use_,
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
                        "An unclosed SHMEM session requires worker restart");
      TORCH_CHECK_VALUE(!active_, "MegaMoE EC window already active");
      active_ = owner.get();
    }
    const auto& api = comm();
    aclshmemx_uniqueid_t id{};
    if (rank == 0) {
      CHECK_EQ(api.unique_id(&id), 0);
    }
    const auto wire = py::bytes(reinterpret_cast<const char*>(&id), sizeof(id));
    const auto uid = exchange(wire).cast<std::string>();
    TORCH_CHECK_VALUE(uid.size() == sizeof(id), "Invalid SHMEM unique ID");
    std::memcpy(&id, uid.data(), sizeof(id));

    py::gil_scoped_release release;
    std::lock_guard<std::mutex> lock(window_mutex);
    owner->request_ = request;
    owner->layout_ = layout;
    owner->allocated_bytes_ = layout.windowBytes;
    owner->weight_nz_ = nz;
    aclshmemx_init_attr_t attr{};
    attr.option_attr.data_op_engine_type = ACLSHMEM_DATA_OP_MTE;
    CHECK_EQ(api.set_args(
                 rank, world, layout.windowBytes + kHeapReserve, &id, &attr),
             0);
    const auto status = api.init(ACLSHMEMX_INIT_WITH_UNIQUEID, &attr);
    TORCH_CHECK_VALUE(status == 0,
                      "MegaMoE EC SHMEM MTE init failed on rank ",
                      rank,
                      " with status ",
                      status);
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
    CHECK_NE(api.sync(), 0);
    // Report failures without unwinding locally: SHMEM free is collective.
    for (int32_t peer = 0; peer < world; ++peer) {
      if (!api.ptr(owner->window_, peer)) {
        owner->missing_peer_ = peer;
        break;
      }
    }
    owner->in_use_ = owner->missing_peer_ < 0;
    return owner;
  }

  void finish() {
    std::lock_guard<std::mutex> lock(window_mutex);
    // K3 fences its peer reads. Reuse on the same stream needs no host wait.
    in_use_ = false;
  }

  void close() {
    std::lock_guard<std::mutex> lock(window_mutex);
    if (active_ != this) {
      return;
    }
    int32_t status = 0;
    if (stream_) {
      drain();
      if (replicas_ != ACLSHMEM_TEAM_INVALID) {
        comm().destroy(replicas_);
      }
      if (team_ != ACLSHMEM_TEAM_WORLD && team_ != ACLSHMEM_TEAM_INVALID) {
        comm().destroy(team_);
      }
      if (window_) {
        comm().release(window_);
      }
      window_ = nullptr;
      status = comm().finalize();
      stream_.reset();
    }
    active_ = nullptr;
    in_use_ = false;
    allocated_bytes_ = 0;
    orphaned_ = status != 0;
    TORCH_CHECK_VALUE(
        status == 0, "MegaMoE EC SHMEM finalize failed: ", status);
  }

  ~Window() {
    // GC and interpreter shutdown are not collective. Never touch ACL here.
    std::lock_guard<std::mutex> lock(window_mutex);
    if (active_ == this) {
      active_ = nullptr;
      orphaned_ = orphaned_ || stream_.has_value();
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
  uint64_t allocated_bytes_ = 0;
  bool in_use_ = false;
  aclshmem_team_t replicas_ = ACLSHMEM_TEAM_INVALID;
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
