// Adapted from: https://github.com/vllm-project/vllm/blob/v0.8.2/csrc/custom_all_reduce.cu
#include "torch_musa/csrc/aten/musa/Exceptions.h"
#include "torch_musa/csrc/core/MUSAGuard.h"
#include "torch_musa/csrc/core/MUSAStream.h"
#include <torch/all.h>

#include <cstdio>
#include <cstdlib>

#include "custom_all_reduce.muh"

// Fake pointer type, must match fptr_t type in ops.h.
// We use this type alias to indicate when pointers are passed in as int64_t.
using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

fptr_t
init_custom_ar(const std::vector<fptr_t>& fake_ipc_ptrs, torch::Tensor& rank_data, int64_t rank, bool full_nvlink) {
  int world_size = fake_ipc_ptrs.size();
  if (world_size > 8) throw std::invalid_argument("world size > 8 is not supported");
  if (world_size % 2 != 0) throw std::invalid_argument("Odd num gpus is not supported for now");
  if (rank < 0 || rank >= world_size) throw std::invalid_argument("invalid rank passed in");

  sglang::Signal* ipc_ptrs[8];
  for (int i = 0; i < world_size; i++) {
    ipc_ptrs[i] = reinterpret_cast<sglang::Signal*>(fake_ipc_ptrs[i]);
  }
  return (fptr_t) new sglang::CustomAllreduce(
      ipc_ptrs, rank_data.data_ptr(), rank_data.numel(), rank, world_size, full_nvlink);
}

/**
 * Make sure tensor t's data lies completely within ((char)t.data_ptr()) +
 * t.numel() * t.element_size(). This is slightly weaker than t.is_contiguous()
 * because it allows transpose of contiguous slice (i.e. slicing the first
 * dimension). Currently, we require this because stride information is not
 * passed into the kernels and we treat input tensors as flat.
 *
 * Examples
 * A = torch.zeros(3, 3, 3)
 * 1. A: OK
 * 2. A[1:]: OK
 * 3. A.permute(2, 0, 1): OK
 * 4. A[1:].permute(2, 0, 1): OK
 * 5. A[None].expand(2, -1, -1, -1): Not OK
 * 6. A[:, 1:, 1:]: Not OK
 */
bool _is_weak_contiguous(torch::Tensor& t) {
  return t.is_contiguous() ||
         (t.storage().nbytes() - t.storage_offset() * t.element_size() == t.numel() * t.element_size());
}

/**
 * Performs an out-of-place allreduce and stores result in out.
 *
 * If _reg_buffer is null, assumes inp.data_ptr() is already IPC-registered.
 * Otherwise, _reg_buffer is assumed to be IPC-registered and inp is first
 * copied into _reg_buffer.
 */
void all_reduce(fptr_t _fa, torch::Tensor& inp, torch::Tensor& out, fptr_t _reg_buffer, int64_t reg_buffer_sz_bytes) {
  auto fa = reinterpret_cast<sglang::CustomAllreduce*>(_fa);
  const at::musa::OptionalMUSAGuard device_guard(device_of(inp));
  auto stream = c10::musa::getCurrentMUSAStream().stream();

  TORCH_CHECK_EQ(inp.scalar_type(), out.scalar_type());
  TORCH_CHECK_EQ(inp.numel(), out.numel());
  TORCH_CHECK(_is_weak_contiguous(out));
  TORCH_CHECK(_is_weak_contiguous(inp));
  const auto input_size = inp.numel() * inp.element_size();

  static const bool trace_capture_streams =
      std::getenv("XLLM_CUSTOM_ALLREDUCE_TRACE_CAPTURE_STREAMS") != nullptr;
  if (fa->algorithm_ == 3 || fa->algorithm_ == 4 ||
      trace_capture_streams) {
    // Decode collectives are small and need the Graph-safe one-stage kernel,
    // while large prefill collectives are substantially faster with the
    // optimized two-shot kernel.  Keep the historical unlimited behavior when
    // the threshold is absent/invalid so existing launchers remain unchanged.
    static const size_t graph_one_stage_max_bytes = []() {
      const char* value =
          std::getenv("SGLANG_CUSTOM_ALLREDUCE_GRAPH_1STAGE_MAX_BYTES");
      if (value == nullptr) {
        return std::numeric_limits<size_t>::max();
      }
      char* end = nullptr;
      const unsigned long long parsed = std::strtoull(value, &end, 10);
      if (end == value || *end != '\0' || parsed == 0) {
        return std::numeric_limits<size_t>::max();
      }
      return static_cast<size_t>(std::min<unsigned long long>(
          parsed, std::numeric_limits<size_t>::max()));
    }();
    musaStreamCaptureStatus capture_status;
    AT_MUSA_CHECK(musaStreamIsCapturing(stream, &capture_status));
    fa->graph_one_stage_current_call_ =
        (fa->algorithm_ == 3 || fa->algorithm_ == 4) &&
        capture_status == musaStreamCaptureStatusActive &&
        static_cast<size_t>(input_size) <= graph_one_stage_max_bytes;
    if (trace_capture_streams && fa->rank_ == 0 &&
        capture_status == musaStreamCaptureStatusActive) {
      std::fprintf(stderr,
                   "[CUSTOM_AR_CAPTURE_STREAM] handle=%p graph_one_stage=%d "
                   "round=%u stream=%p numel=%lld bytes=%lld max_bytes=%zu\n",
                   static_cast<void*>(fa),
                   fa->graph_one_stage_current_call_ ? 1 : 0,
                   static_cast<unsigned int>(fa->round + 1),
                   static_cast<void*>(stream),
                   static_cast<long long>(inp.numel()),
                   static_cast<long long>(input_size),
                   graph_one_stage_max_bytes);
    }
  }

  auto reg_buffer = reinterpret_cast<void*>(_reg_buffer);
  if (reg_buffer) {
    TORCH_CHECK_LE(input_size, reg_buffer_sz_bytes);
    AT_MUSA_CHECK(musaMemcpyAsync(reg_buffer, inp.data_ptr(), input_size, musaMemcpyDeviceToDevice, stream));
  } else {
    reg_buffer = inp.data_ptr();
  }
  switch (out.scalar_type()) {
    case at::ScalarType::Float: {
      fa->allreduce<float>(
          stream, reinterpret_cast<float*>(reg_buffer), reinterpret_cast<float*>(out.data_ptr()), out.numel());
      break;
    }
    case at::ScalarType::Half: {
      fa->allreduce<half>(
          stream, reinterpret_cast<half*>(reg_buffer), reinterpret_cast<half*>(out.data_ptr()), out.numel());
      break;
    }
#if (__MUSA_ARCH__ >= 220 || !defined(__MUSA_ARCH__)) || (__MUSA_ARCH__ >= 220 || !defined(__MUSA_ARCH__))
    case at::ScalarType::BFloat16: {
      fa->allreduce<__mt_bfloat16>(
          stream,
          reinterpret_cast<__mt_bfloat16*>(reg_buffer),
          reinterpret_cast<__mt_bfloat16*>(out.data_ptr()),
          out.numel());
      break;
    }
#endif
    default:
      throw std::runtime_error("custom allreduce only supports float32, float16 and bfloat16");
  }
}

void dispose(fptr_t _fa) {
  delete reinterpret_cast<sglang::CustomAllreduce*>(_fa);
}

void set_algorithm(fptr_t _fa, int64_t algorithm) {
  TORCH_CHECK(
      algorithm >= 0 && algorithm <= 4,
      "custom allreduce algorithm must be 0 (auto), 1 (one-stage), "
      "2 (optimized two-shot), 3 (Graph-only one-stage), or "
      "4 (Graph warp8 one-stage with eager generic one-stage)");
  reinterpret_cast<sglang::CustomAllreduce*>(_fa)->algorithm_ =
      static_cast<int>(algorithm);
}

int64_t meta_size() {
  return sizeof(sglang::Signal);
}

void register_buffer(fptr_t _fa, const std::vector<fptr_t>& fake_ipc_ptrs) {
  auto fa = reinterpret_cast<sglang::CustomAllreduce*>(_fa);
  TORCH_CHECK(fake_ipc_ptrs.size() == fa->world_size_);
  void* ipc_ptrs[8];
  for (int i = 0; i < fake_ipc_ptrs.size(); i++) {
    ipc_ptrs[i] = reinterpret_cast<void*>(fake_ipc_ptrs[i]);
  }
  fa->register_buffer(ipc_ptrs);
}

// Use vector<int64_t> to represent byte data for python binding compatibility.
std::tuple<std::vector<int64_t>, std::vector<int64_t>> get_graph_buffer_ipc_meta(fptr_t _fa) {
  auto fa = reinterpret_cast<sglang::CustomAllreduce*>(_fa);
  auto [handle, offsets] = fa->get_graph_buffer_ipc_meta();
  std::vector<int64_t> bytes(handle.begin(), handle.end());
  return std::make_tuple(bytes, offsets);
}

// Use vector<int64_t> to represent byte data for python binding compatibility.
void register_graph_buffers(
    fptr_t _fa, const std::vector<std::vector<int64_t>>& handles, const std::vector<std::vector<int64_t>>& offsets) {
  auto fa = reinterpret_cast<sglang::CustomAllreduce*>(_fa);
  std::vector<std::string> bytes;
  bytes.reserve(handles.size());
  for (int i = 0; i < handles.size(); i++) {
    bytes.emplace_back(handles[i].begin(), handles[i].end());
  }
  bytes.reserve(handles.size());
  fa->register_graph_buffers(bytes, offsets);
}

std::tuple<fptr_t, torch::Tensor> allocate_shared_buffer_and_handle(
    int64_t size) {
  TORCH_CHECK_GT(size, 0);
  void* buffer = nullptr;
  AT_MUSA_CHECK(musaMalloc(&buffer, static_cast<size_t>(size)));
  AT_MUSA_CHECK(musaMemset(buffer, 0, static_cast<size_t>(size)));

  auto handle = torch::empty(
      {static_cast<int64_t>(sizeof(musaIpcMemHandle_t))},
      torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  AT_MUSA_CHECK(musaIpcGetMemHandle(
      reinterpret_cast<musaIpcMemHandle_t*>(handle.data_ptr()), buffer));
  return std::make_tuple(reinterpret_cast<fptr_t>(buffer), handle);
}

fptr_t open_mem_handle(torch::Tensor& mem_handle) {
  TORCH_CHECK(mem_handle.device().is_cpu());
  TORCH_CHECK_EQ(mem_handle.scalar_type(), torch::kUInt8);
  TORCH_CHECK_EQ(mem_handle.numel(), sizeof(musaIpcMemHandle_t));
  void* ipc_ptr = nullptr;
  AT_MUSA_CHECK(musaIpcOpenMemHandle(
      &ipc_ptr,
      *reinterpret_cast<const musaIpcMemHandle_t*>(mem_handle.data_ptr()),
      musaIpcMemLazyEnablePeerAccess));
  return reinterpret_cast<fptr_t>(ipc_ptr);
}

void free_shared_buffer(fptr_t buffer) {
  if (buffer != 0) {
    AT_MUSA_CHECK(musaFree(reinterpret_cast<void*>(buffer)));
  }
}
