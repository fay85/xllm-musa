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
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdlib>
#include <string>
#include <unordered_map>

#include "torch_musa/csrc/core/MUSAStream.h"

// Debug only. Register before graph capture. A mapped file survives a failed
// graph replay without polling the failed device or issuing D2H inside capture.
namespace xllm::kernel::musa {
namespace {
constexpr int kRoutes = 216;
constexpr int kWords = 2048;
constexpr int kSlots = 128;
constexpr int kLayers = 40;
struct ProbeFile {
  int32_t* device = nullptr;
  int32_t* step = nullptr;
  std::unordered_map<const void*, int> layers;
};
ProbeFile& route_file() {
  static ProbeFile f;
  return f;
}

// One writer per layer and worker on the decode compute stream. Output is
// observational only. Do not alter input values, even for a rejected route.
__global__ void route_snapshot(const uint16_t* hidden,
                               const uint16_t* router,
                               const int* ids,
                               const int* forward,
                               const int* reverse,
                               const int* counts,
                               const int64_t* sorted,
                               int* file,
                               int layer,
                               int tokens) {
  __shared__ int serial;
  const int i = threadIdx.x;
  if (i == 0) {
    serial = file[layer] + (router != nullptr);
    if (router) file[layer] = serial;
  }
  __syncthreads();
  int* row = file + kWords + ((serial % kSlots) * kLayers + layer) * kWords;
  if (router) {
    if (i == 0) {
      row[0] = serial;
      row[1] = layer;
      row[2] = tokens;
      row[3] = 0;
      row[4] = 0;
    }
    if (i < tokens * 8) row[16 + i] = ids[i];
    // One flag per token, reduced over all hidden features and gate scores.
    if (i < tokens) {
      int bad_h = 0, bad_r = 0;
      for (int j = 0; j < 2048; ++j)
        bad_h += ((hidden[i * 2048 + j] & 0x7f80) == 0x7f80);
      for (int j = 0; j < 256; ++j)
        bad_r += ((router[i * 256 + j] & 0x7f80) == 0x7f80);
      row[256 + i] = bad_h;
      row[288 + i] = bad_r;
    }
    __syncthreads();
    if (i == 0) row[3] = serial;
  } else {
    if (i < kRoutes) {
      row[320 + i] = ids[i];
      row[544 + i] = forward[i];
      row[768 + i] = reverse[i];
      row[1024 + 2 * i] = static_cast<int>(sorted[i]);
      row[1025 + 2 * i] = static_cast<int>(sorted[i] >> 32);
    }
    row[1472 + i] = counts[i];
    __syncthreads();
    if (i == 0) row[4] = serial;
  }
}
// One GPU counter per worker. Graph replay orders these kernels on the target
// stream. Reserve header words 64..127 for counts and 128..511 for first hits.
// Never overwrite the first nonfinite observation of a stage, even after a
// route ring wraps. No host-side synchronization or tensor allocation.
__global__ void qwen4_trace_step(int* state, int* host, int bs) {
  host[64] = ++state[0];
  host[80 + bs] = ++state[16 + bs];
}
// L0 only. Freeze row statistics for the whole first affected forward.
// Header words [320,1920) hold ten slots of 160 words (39 rows max).
__global__ void qwen4_trace_hc(const uint16_t* x,
                               int rows,
                               int width,
                               int stage,
                               int slot,
                               int* state,
                               int* host) {
  const int step = state[0];
  const int frozen = atomicAdd(state + 48, 0);
  if (frozen && frozen != step) return;
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ int bad, largest, unequal, nans;
  if (!tid) {
    bad = 0;
    largest = 0;
    unequal = 0;
    nans = 0;
  }
  __syncthreads();
  int n = 0, m = 0, d = 0, nan_count = 0;
  for (int j = tid; j < width; j += blockDim.x) {
    int idx = r * width + j;
    if (stage == 14) {
      int id = reinterpret_cast<const int*>(x)[idx];
      n += (id < 0 || id >= 256);
      m = id > m ? id : m;
    } else {
      int v = x[idx] & 0x7fff;
      if (v >= 0x7f80) {
        ++n;
        nan_count += (v > 0x7f80);
      } else
        m = v > m ? v : m;
      if (stage == 0 && width == 8192) d += (x[idx] != x[r * width + j % 2048]);
    }
  }
  if (n) atomicAdd(&bad, n);
  if (nan_count) atomicAdd(&nans, nan_count);
  if (d) atomicAdd(&unequal, d);
  atomicMax(&largest, m);
  __syncthreads();
  if (tid == 0) {
    int* p = host + 320 + 160 * slot;
    if (!r) {
      p[0] = step;
      p[1] = rows;
      p[2] = width;
      p[3] = stage;
    }
    p[4 + 4 * r] = bad;
    p[5 + 4 * r] = largest;
    p[6 + 4 * r] = unequal;
    p[7 + 4 * r] = nans;
    if (bad && atomicCAS(state + 48, 0, step) == 0) host[120] = step;
  }
}
__global__ void qwen4_trace_stage_kernel(const uint16_t* x,
                                         int rows,
                                         int width,
                                         int stage,
                                         int layer,
                                         int* state,
                                         int* host) {
  const int row = blockIdx.x;
  if (row == 0 && threadIdx.x == 0) {
    host[96 + stage] = ++state[1 + stage];
  }
  int first = width;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    const uint16_t v = x[row * width + j];
    if ((v & 0x7f80) == 0x7f80) {
      first = j;
      break;
    }
  }
  if (first < width && atomicCAS(state + 32 + stage, 0, 1) == 0) {
    int* hit = host + 128 + stage * 12;
    hit[1] = layer;
    hit[2] = rows;
    hit[3] = row;
    hit[4] = first;
    const auto bits = x[row * width + first];
    hit[5] = (bits & 127) != 0 ? 1 : ((bits & 0x8000) ? 3 : 2);
    hit[6] = stage;
    hit[0] = state[0];
  }
}
}  // namespace
void trace_qwen4_stage(const void* module, const torch::Tensor& x, int stage) {
  auto& f = route_file();
  const auto it = f.layers.find(module);
  if (it == f.layers.end() || stage < 0 || stage >= 15) return;
  if (stage >= 8 && it->second != 0) return;
  if (x.scalar_type() != (stage == 14 ? torch::kInt32 : torch::kBFloat16) ||
      !x.is_contiguous() || x.dim() < 2 || x.size(0) < 3 || x.size(0) > 39 ||
      x.size(0) % 3 != 0) {
    LOG_FIRST_N(WARNING, 4)
        << "[QWEN4_STAGE_DIAG] unsupported stage=" << stage
        << " shape=" << x.sizes() << " dtype=" << x.scalar_type()
        << " contiguous=" << x.is_contiguous();
    return;
  }
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  if (stage == 0 && it->second == 0)
    qwen4_trace_step<<<1, 1, 0, stream>>>(f.step, f.device, x.size(0) / 3);
  constexpr int slots[] = {0, -1, 6, -1, -1, 7, -1, -1, 1, 2, 3, 5, 4, 8, 9};
  if (it->second == 0 && slots[stage] >= 0) {
    qwen4_trace_hc<<<x.size(0), 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x.data_ptr()),
        x.size(0),
        x.numel() / x.size(0),
        stage,
        slots[stage],
        f.step,
        f.device);
    CHECK_EQ(musaGetLastError(), musaSuccess);
  }
  if (stage >= 8) return;
  qwen4_trace_stage_kernel<<<x.size(0), 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(x.data_ptr()),
      x.size(0),
      x.numel() / x.size(0),
      stage,
      it->second,
      f.step,
      f.device);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}

void register_qwen4_route_probe(const void* module, int layer) {
  if (layer < 0 || layer >= kLayers) return;
  auto& f = route_file();
  if (!f.device) {
    const char* dir = std::getenv("TMPDIR");
    CHECK(dir && dir[0] == '/');
    const auto path =
        std::string(dir) + "/qwen4-route-" + std::to_string(getpid()) + ".bin";
    const int fd =
        open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    CHECK_GE(fd, 0);
    const size_t size = sizeof(int32_t) * kWords * (1 + kLayers * kSlots);
    CHECK_EQ(ftruncate(fd, size), 0);
    auto* host = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    CHECK_NE(host, MAP_FAILED);
    CHECK_EQ(musaHostRegister(host, size, musaHostRegisterMapped), musaSuccess);
    void* mapped = nullptr;
    CHECK_EQ(musaHostGetDevicePointer(&mapped, host, 0), musaSuccess);
    // Graph nodes retain the mapping until worker exit.
    f.device = static_cast<int*>(mapped);
    CHECK_EQ(musaMalloc(reinterpret_cast<void**>(&f.step), 64 * sizeof(int)),
             musaSuccess);
    CHECK_EQ(musaMemset(f.step, 0, 64 * sizeof(int)), musaSuccess);
    LOG(INFO) << "[QWEN4_ROUTE_DIAG] mapped " << path;
  }
  f.layers.emplace(module, layer);
}
void record_qwen4_route(const void* module,
                        const torch::Tensor& hidden,
                        const torch::Tensor& router,
                        const torch::Tensor& ids,
                        const torch::Tensor& forward,
                        const torch::Tensor& reverse,
                        const torch::Tensor& counts,
                        const torch::Tensor& sorted) {
  auto& f = route_file();
  const auto it = f.layers.find(module);
  if (it == f.layers.end()) return;
  const int tokens = hidden.size(0);
  CHECK_EQ(tokens, 27);
  CHECK_EQ(hidden.size(1), 2048);
  CHECK(hidden.is_contiguous() && hidden.scalar_type() == torch::kBFloat16);
  CHECK_EQ(ids.numel(), kRoutes);
  CHECK(ids.is_contiguous());
  if (router.defined()) {
    CHECK(router.is_contiguous() && router.scalar_type() == torch::kBFloat16);
    CHECK_EQ(router.numel(), tokens * 256);
  } else {
    CHECK_EQ(counts.numel(), 256);
    CHECK_EQ(forward.numel(), kRoutes);
    CHECK_EQ(reverse.numel(), kRoutes);
    CHECK_EQ(sorted.numel(), kRoutes);
    CHECK(forward.is_contiguous() && reverse.is_contiguous() &&
          sorted.is_contiguous() && counts.is_contiguous());
  }
  const musaStream_t stream = c10::musa::getCurrentMUSAStream().stream();
  route_snapshot<<<1, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t*>(hidden.data_ptr()),
      router.defined() ? reinterpret_cast<const uint16_t*>(router.data_ptr())
                       : nullptr,
      ids.data_ptr<int>(),
      forward.defined() ? forward.data_ptr<int>() : nullptr,
      reverse.defined() ? reverse.data_ptr<int>() : nullptr,
      counts.defined() ? counts.data_ptr<int>() : nullptr,
      sorted.defined() ? sorted.data_ptr<int64_t>() : nullptr,
      f.device,
      it->second,
      tokens);
  CHECK_EQ(musaGetLastError(), musaSuccess);
}
}  // namespace xllm::kernel::musa
