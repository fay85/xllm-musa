/* Copyright 2026 The xLLM Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/jd-opensource/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstddef>
#include <cstdint>

namespace xllm::kernel::musa {

// Describes one strided-to-contiguous pack job:
// For i in [0, count): copies elem_bytes from (src_addr + i * src_stride)
// to (dst_addr + i * elem_bytes).
struct KvStridedPackJob {
  uint64_t src_addr = 0;
  uint64_t dst_addr = 0;
  uint64_t src_stride = 0;
  uint32_t elem_bytes = 0;
  uint32_t count = 0;
};

// Returns true once the per-device stream and at least 256 KiB of pinned
// job storage are ready. Larger submissions may grow the buffer.
bool warmup_kv_strided_pack(int32_t device_id);

// The caller must finish producer writes before submitting jobs: the pack
// stream is non-blocking and does not wait on the producer stream. Success
// means the packed buffers are ready for RDMA. A launch failure still drains
// the descriptor copy. A failed sync disables this device's pack context;
// discard the result and establish device completion before reusing buffers.
bool launch_kv_strided_pack(int32_t device_id,
                            const KvStridedPackJob* host_jobs,
                            size_t num_jobs,
                            void* device_jobs_buf,
                            size_t device_jobs_capacity_bytes);

}  // namespace xllm::kernel::musa
