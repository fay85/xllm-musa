#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>
namespace {
// Pass descriptors by value. No device scratch or host lifetime dependency.
struct Row {
  const void* src;
  void* dst;
  size_t bytes;
};
struct Pack {
  Row items[96];
};
template <typename T>
__device__ void copy_row(const Row& r) {
  const size_t start = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t stride = gridDim.x * blockDim.x;
  const auto* src = static_cast<const T*>(r.src);
  auto* dst = static_cast<T*>(r.dst);
  const size_t n = r.bytes / sizeof(T);
  for (size_t i = start; i < n; i += stride) {
    dst[i] = src[i];
  }
  const size_t tail = start + n * sizeof(T);
  if (tail < r.bytes) {
    static_cast<unsigned char*>(r.dst)[tail] =
        static_cast<const unsigned char*>(r.src)[tail];
  }
}

__global__ void move_rows(Pack rows) {
  const Row r = rows.items[blockIdx.y];
  const uintptr_t alignment =
      reinterpret_cast<uintptr_t>(r.src) | reinterpret_cast<uintptr_t>(r.dst);
  if ((alignment & 15) == 0) {
    copy_row<uint4>(r);
  } else if ((alignment & 7) == 0) {
    copy_row<uint2>(r);
  } else {
    copy_row<unsigned char>(r);
  }
}
}  // namespace
extern "C" int xllm_musa_pull_rows(void** src,
                                   void** dst,
                                   size_t* bytes,
                                   size_t n,
                                   void* handle) {
  auto stream = reinterpret_cast<musaStream_t>(handle);
  for (size_t first = 0; first < n; first += 96) {
    Pack rows{};
    const unsigned count = n - first < 96 ? n - first : 96;
    size_t max_bytes = 0;
    for (unsigned i = 0; i < count; ++i) {
      size_t j = first + i;
      rows.items[i] = {src[j], dst[j], bytes[j]};
      if (bytes[j] > max_bytes) max_bytes = bytes[j];
    }
    unsigned x = max_bytes > 262144 ? 64 : (max_bytes + 4095) / 4096;
    move_rows<<<dim3(x, count), 256, 0, stream>>>(rows);
    auto err = musaGetLastError();
    if (err != musaSuccess) return int(err);
  }
  return 0;
}
