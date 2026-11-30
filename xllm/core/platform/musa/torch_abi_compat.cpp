// MUSA host-compile compatibility for the torch_musa CUDA-compatible headers.
//
// The mcc wrapper intentionally uses torch_musa's generated CUDA-compatible
// headers for ordinary C++ files.  In the current container those headers can
// still emit two pre-2.9 Torch symbol spellings while libtorch is 2.9:
//   * c10::SymInt::sym_ne(SymInt const&)
//   * at::_ops::multinomial::call(Tensor const&, long, ...)
// Keep this shim local to the MUSA graph build.  It only supplies the old ABI
// entry points and forwards them to symbols exported by the installed Torch;
// it does not alter tensor semantics or the eager/Graph execution paths.

#include <torch/version.h>

// Torch 2.7 exports the legacy entry points directly. Defining the forwarding
// shim there would introduce references to the newer 2.9-only ABI instead.
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9)

#include <ATen/core/Tensor.h>
#include <ATen/ops/multinomial_ops.h>
#include <c10/core/SymBool.h>
#include <c10/core/SymInt.h>
#include <musa_runtime_api.h>

#include <cstdint>
#include <optional>

namespace {

using SymNeSlowPath = c10::SymBool (*)(const c10::SymInt*,
                                       const c10::SymInt*) ;

extern "C" c10::SymBool torch_sym_ne_slow_path(
    const c10::SymInt* self,
    const c10::SymInt* other) asm("_ZNK3c106SymInt16sym_ne_slow_pathERKS0_");

extern "C" at::Tensor torch_multinomial_symint(
    const at::Tensor& self,
    c10::SymInt num_samples,
    bool replacement,
    std::optional<at::Generator> generator)
    asm("_ZN2at4_ops11multinomial4callERKNS_6TensorEN3c106SymIntEbSt8optionalINS_9GeneratorEE");

// PyTorch's CUDA-compatible 2.9 headers still expose the CUDA 2.9 ABI after
// musamapping, while TorchMUSA 2.9 keeps the older no-argument graph
// constructor and one-argument SetDevice implementation.
extern "C" void torch_musa_graph_default_ctor(void* self)
    asm("_ZN2at4musa9MUSAGraphC1Ev");
extern "C" musaError_t torch_musa_set_device_native(int8_t device)
    asm("_ZN3c104musa9SetDeviceEa");

// MCCL 2.28 calls the runtime spelling, but MUSA 5.1 only exports the
// equivalent driver entry point. Both APIs exchange the same capture-mode
// enum in place and use matching success/error values.
extern "C" int musa_driver_exchange_capture_mode(void* mode)
    asm("muThreadExchangeStreamCaptureMode");

}  // namespace

// Keep the exact old member symbol expected by objects compiled through the
// compatibility headers.  `maybe_as_int()` is public and handles the common
// concrete-index case without calling the removed member symbol.
extern "C" c10::SymBool torch_sym_ne_legacy(const c10::SymInt* self,
                                             const c10::SymInt* other)
    asm("_ZNK3c106SymInt6sym_neERKS0_");

extern "C" c10::SymBool torch_sym_ne_legacy(const c10::SymInt* self,
                                             const c10::SymInt* other) {
  const auto lhs = self->maybe_as_int();
  const auto rhs = other->maybe_as_int();
  if (lhs.has_value() && rhs.has_value()) {
    return c10::SymBool(*lhs != *rhs);
  }
  auto slow_path = static_cast<SymNeSlowPath>(&torch_sym_ne_slow_path);
  return slow_path(self, other);
}

// Keep the old int64_t overload expected by generated TensorBody.h and route
// it to Torch 2.9's SymInt schema.
extern "C" at::Tensor torch_multinomial_legacy(
    const at::Tensor& self,
    int64_t num_samples,
    bool replacement,
    std::optional<at::Generator> generator)
    asm("_ZN2at4_ops11multinomial4callERKNS_6TensorElbSt8optionalINS_9GeneratorEE");

extern "C" at::Tensor torch_multinomial_legacy(
    const at::Tensor& self,
    int64_t num_samples,
    bool replacement,
    std::optional<at::Generator> generator) {
  return torch_multinomial_symint(
      self, c10::SymInt(num_samples), replacement, generator);
}

extern "C" void torch_musa_graph_bool_ctor(void* self, bool keep_graph)
    asm("_ZN2at4musa9MUSAGraphC1Eb");

extern "C" void torch_musa_graph_bool_ctor(void* self, bool keep_graph) {
  (void)keep_graph;
  torch_musa_graph_default_ctor(self);
}

extern "C" musaError_t torch_musa_set_device_compat(int8_t device, bool force)
    asm("_ZN3c104musa9SetDeviceEab");

extern "C" musaError_t torch_musa_set_device_compat(int8_t device,
                                                      bool force) {
  (void)force;
  return torch_musa_set_device_native(device);
}

extern "C" musaError_t musaThreadExchangeStreamCaptureMode(
    musaStreamCaptureMode* mode) {
  return static_cast<musaError_t>(musa_driver_exchange_capture_mode(mode));
}

#endif
