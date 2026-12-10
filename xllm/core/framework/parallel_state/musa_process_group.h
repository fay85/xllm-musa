/* Copyright 2025-2026 The xLLM Authors.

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

#include <musa_runtime_api.h>
#include <torch_musa/csrc/distributed/ProcessGroupMCCL.h>
#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string_view>

#include "core/framework/parallel_state/musa/musa_custom_all_reduce.h"
#include "core/framework/parallel_state/process_group.h"

namespace xllm {

class ProcessGroupImpl : public ProcessGroup {
 public:
  ProcessGroupImpl(int32_t global_rank,
                   int32_t world_size,
                   int32_t rank_size,
                   int32_t port,
                   bool trans,
                   const std::string& host,
                   const std::string& group_name,
                   const torch::Device& device)
      : ProcessGroup(global_rank, world_size, device) {
    c10::intrusive_ptr<c10d::ProcessGroupMCCL::Options> pg_options =
        c10d::ProcessGroupMCCL::Options::create();
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    pg_options->group_name = group_name;
#endif
    int32_t rank = global_rank;
    if (world_size != rank_size) {
      auto [local_rank, group_ranks] =
          get_group_rank(world_size, global_rank, rank_size, trans);
      rank = local_rank;
    }

    auto store = create_tcp_store(host, port, rank);
    pg_ = std::make_unique<c10d::ProcessGroupMCCL>(
        store, rank, rank_size, pg_options);
    custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
        rank, rank_size, group_name, device, store);
  }

  // The caller already resolved this rank's position inside group_ranks.
  ProcessGroupImpl(int32_t global_rank,
                   int32_t local_rank,
                   const std::vector<int32_t>& group_ranks,
                   int32_t world_size,
                   int32_t rank_size,
                   int32_t port,
                   const std::string& host,
                   const std::string& group_name,
                   const torch::Device& device)
      : ProcessGroup(global_rank, world_size, device) {
    c10::intrusive_ptr<c10d::ProcessGroupMCCL::Options> pg_options =
        c10d::ProcessGroupMCCL::Options::create();
#if TORCH_VERSION_MAJOR > 2 || \
    (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 7)
    pg_options->group_name = group_name;
#endif
    // Multi-node DiT subgroups living entirely on a single node (e.g. rank_size=1
    // or node-1 text_encoder_tp=8 / vae=8) must bind TCPStore on 127.0.0.1 rather
    // than node-0's master host.
    std::string store_host = host;
    bool all_same_node = (rank_size <= 1);
    if (rank_size <= 1) {
      store_host = "127.0.0.1";
    } else if (!group_ranks.empty()) {
      int32_t local_devs = 0;
      if (musaGetDeviceCount(&local_devs) == musaSuccess && local_devs > 0) {
        const int32_t my_node = global_rank / local_devs;
        all_same_node = true;
        for (int32_t r : group_ranks) {
          if (r / local_devs != my_node) {
            all_same_node = false;
            break;
          }
        }
        if (all_same_node) {
          store_host = "127.0.0.1";
        }
      }
    }
    auto store = create_tcp_store(store_host, port, local_rank);
    pg_ = std::make_unique<c10d::ProcessGroupMCCL>(
        store, local_rank, rank_size, pg_options);
    // Explicit CP ranks take this constructor. Prefill PCP broadcasts and
    // allgathers on cp_group, and those collectives use this all-reduce.
    if (group_name == "cp_group" || group_name == "text_encoder_tp_group") {
      custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
          local_rank, rank_size, group_name, device, store);
    } else if (group_name == "tp_group" && all_same_node && rank_size > 1) {
      custom_all_reduce_ = std::make_unique<MusaCustomAllReduce>(
          local_rank, rank_size, "dit_tp_group", device, store);
    }
    if (group_name == "sp_group" || group_name == "vae_group" ||
        group_name == "cfg_group") {
      init_sp_ipc(local_rank, rank_size, group_name, device, store);
    }
  }

  ~ProcessGroupImpl() override {
    if (sp_ipc_handle_.enabled) {
      const c10::DeviceGuard guard(device());
      for (int32_t peer = 0; peer < sp_ipc_handle_.world_size; ++peer) {
        if (peer == sp_ipc_handle_.rank) {
          continue;
        }
        if (sp_ipc_handle_.peer_staging[peer] != nullptr) {
          musaIpcCloseMemHandle(sp_ipc_handle_.peer_staging[peer]);
        }
        if (sp_ipc_handle_.peer_signals[peer] != nullptr) {
          musaIpcCloseMemHandle(sp_ipc_handle_.peer_signals[peer]);
        }
      }
      if (sp_ipc_handle_.local_staging != nullptr) {
        musaFree(sp_ipc_handle_.local_staging);
      }
      if (sp_ipc_handle_.peer_signals[sp_ipc_handle_.rank] != nullptr) {
        musaFree(sp_ipc_handle_.peer_signals[sp_ipc_handle_.rank]);
      }
      sp_ipc_handle_ = MusaSpIpcHandle{};
    }
  }

  const MusaSpIpcHandle* sp_ipc_handle() const override {
    return sp_ipc_handle_.enabled ? &sp_ipc_handle_ : nullptr;
  }

  std::optional<torch::Tensor> allreduce_custom(
      torch::Tensor& input,
      const std::optional<torch::Tensor>& output = std::nullopt) {
    if (custom_all_reduce_) {
      return custom_all_reduce_->allreduce(input, output);
    }
    return std::nullopt;
  }

  std::optional<torch::Tensor> allreduce_tp_custom(torch::Tensor& input) {
    if (custom_all_reduce_) {
      return custom_all_reduce_->allreduce_tp(input);
    }
    return std::nullopt;
  }

  bool custom_allreduce_enabled() const {
    return custom_all_reduce_ != nullptr && custom_all_reduce_->enabled();
  }

  void long_prefill_host_barrier() {
    CHECK(custom_all_reduce_ != nullptr);
    custom_all_reduce_->long_prefill_host_barrier();
  }

  void broadcast_host_metadata(torch::Tensor& tensor, int32_t root_rank) {
    CHECK(custom_all_reduce_ != nullptr);
    custom_all_reduce_->broadcast_host_metadata(tensor, root_rank);
  }

 private:
  static std::string read_node_id() {
    std::ifstream f("/proc/sys/kernel/random/boot_id");
    std::string id;
    if (f && std::getline(f, id) && !id.empty()) {
      return id;
    }
    char host[256] = {};
    if (gethostname(host, sizeof(host) - 1) == 0) {
      return std::string(host);
    }
    return {};
  }

  void init_sp_ipc(int32_t local_rank,
                   int32_t rank_size,
                   const std::string& group_name,
                   const torch::Device& device,
                   const c10::intrusive_ptr<c10d::Store>& store) {
    const char* disable_env = std::getenv("XLLM_DIT_DISABLE_SP_IPC");
    if (disable_env != nullptr && std::string_view(disable_env) == "1") {
      return;
    }
    if (rank_size != 2 && rank_size != 4 && rank_size != 8) {
      return;
    }
    CHECK(store != nullptr);
    const std::string prefix = "xllm_sp_ipc/" + group_name + "/";
    // 1) Verify every rank in sp_group is on the same physical host with P2P.
    const std::string my_node = read_node_id();
    const int32_t my_dev = static_cast<int32_t>(device.index());
    std::string meta = my_node + "|" + std::to_string(my_dev);
    std::vector<uint8_t> meta_bytes(meta.begin(), meta.end());
    store->set(prefix + "meta/" + std::to_string(local_rank), meta_bytes);
    std::vector<std::string> meta_keys;
    meta_keys.reserve(rank_size);
    for (int32_t i = 0; i < rank_size; ++i) {
      meta_keys.emplace_back(prefix + "meta/" + std::to_string(i));
    }
    store->wait(meta_keys);
    bool local_ok = !my_node.empty();
    for (int32_t i = 0; i < rank_size && local_ok; ++i) {
      auto b = store->get(meta_keys[i]);
      std::string peer_meta(b.begin(), b.end());
      auto sep = peer_meta.rfind('|');
      if (sep == std::string::npos) {
        local_ok = false;
        break;
      }
      std::string peer_node = peer_meta.substr(0, sep);
      int32_t peer_dev = std::stoi(peer_meta.substr(sep + 1));
      if (peer_node != my_node) {
        local_ok = false;
        break;
      }
      if (i != local_rank) {
        if (peer_dev == my_dev) {
          local_ok = false;
          break;
        }
        int can_access = 0;
        if (musaDeviceCanAccessPeer(&can_access, my_dev, peer_dev) !=
                musaSuccess ||
            can_access == 0) {
          local_ok = false;
          break;
        }
      }
    }
    store->set(prefix + "p2p_ok/" + std::to_string(local_rank),
               std::vector<uint8_t>{static_cast<uint8_t>(local_ok ? 1 : 0)});
    std::vector<std::string> ok_keys;
    ok_keys.reserve(rank_size);
    for (int32_t i = 0; i < rank_size; ++i) {
      ok_keys.emplace_back(prefix + "p2p_ok/" + std::to_string(i));
    }
    store->wait(ok_keys);
    for (int32_t i = 0; i < rank_size; ++i) {
      auto v = store->get(ok_keys[i]);
      if (v.empty() || v[0] == 0) {
        LOG(INFO) << "[MUSA_SP_IPC] disabled (multi-node or no P2P) for "
                  << group_name << " world_size=" << rank_size;
        return;
      }
    }

    // 2) Allocate symmetric signal (64 KiB) + staging IPC buffers.
    const c10::DeviceGuard guard(device);
    constexpr int64_t kSignalBytes = 65536;
    const bool is_vae = (group_name == "vae_group");
    const bool is_cfg = (group_name == "cfg_group");
    const bool large_sp = (!is_vae && !is_cfg && rank_size <= 4);
    const int64_t kSlotBytes =
        is_cfg ? (2LL * 1024 * 1024)
               : (is_vae ? (16LL * 1024 * 1024)
                         : (large_sp ? (144LL * 1024 * 1024)
                                     : (64LL * 1024 * 1024)));
    // sp_group: 160 MiB for SP8 (2x(60+20) MiB), 288 MiB for SP4/SP2 (2x(108+36) MiB,
    // unlocking CFG2xSP4 2048x2048 direct push without MCCL fallback);
    // vae_group: 2x16 MiB; cfg_group: 2x2 MiB ping-pong slots for 2-rank noise exchange.
    const int64_t kStagingBytes =
        (is_cfg || is_vae) ? (2 * kSlotBytes)
                           : (large_sp ? (288LL * 1024 * 1024)
                                       : (160LL * 1024 * 1024));
    void* local_sig = nullptr;
    void* local_buf = nullptr;
    musaIpcMemHandle_t sig_h{};
    musaIpcMemHandle_t buf_h{};
    bool alloc_ok =
        (musaMalloc(&local_sig, kSignalBytes) == musaSuccess) &&
        (musaMemset(local_sig, 0, kSignalBytes) == musaSuccess) &&
        (musaIpcGetMemHandle(&sig_h, local_sig) == musaSuccess) &&
        (musaMalloc(&local_buf, kStagingBytes) == musaSuccess) &&
        (musaMemset(local_buf, 0, kStagingBytes) == musaSuccess) &&
        (musaIpcGetMemHandle(&buf_h, local_buf) == musaSuccess);
    musaDeviceSynchronize();

    store->set(prefix + "alloc_ok/" + std::to_string(local_rank),
               std::vector<uint8_t>{static_cast<uint8_t>(alloc_ok ? 1 : 0)});
    std::vector<std::string> alloc_keys;
    alloc_keys.reserve(rank_size);
    for (int32_t i = 0; i < rank_size; ++i) {
      alloc_keys.emplace_back(prefix + "alloc_ok/" + std::to_string(i));
    }
    store->wait(alloc_keys);
    bool all_alloc = alloc_ok;
    for (int32_t i = 0; i < rank_size; ++i) {
      auto v = store->get(alloc_keys[i]);
      if (v.empty() || v[0] == 0) {
        all_alloc = false;
      }
    }
    if (!all_alloc) {
      if (local_buf != nullptr) musaFree(local_buf);
      if (local_sig != nullptr) musaFree(local_sig);
      LOG(WARNING) << "[MUSA_SP_IPC] allocation failed; falling back to MCCL";
      return;
    }

    const auto* sig_bytes = reinterpret_cast<const uint8_t*>(&sig_h);
    const auto* buf_bytes = reinterpret_cast<const uint8_t*>(&buf_h);
    store->set(prefix + "sig/" + std::to_string(local_rank),
               std::vector<uint8_t>(sig_bytes, sig_bytes + sizeof(sig_h)));
    store->set(prefix + "buf/" + std::to_string(local_rank),
               std::vector<uint8_t>(buf_bytes, buf_bytes + sizeof(buf_h)));
    std::vector<std::string> sig_keys, buf_keys;
    sig_keys.reserve(rank_size);
    buf_keys.reserve(rank_size);
    for (int32_t i = 0; i < rank_size; ++i) {
      sig_keys.emplace_back(prefix + "sig/" + std::to_string(i));
      buf_keys.emplace_back(prefix + "buf/" + std::to_string(i));
    }
    store->wait(sig_keys);
    store->wait(buf_keys);

    MusaSpIpcHandle handle;
    handle.rank = local_rank;
    handle.world_size = rank_size;
    handle.staging_bytes = kSlotBytes;
    handle.total_staging_bytes = kStagingBytes;
    handle.local_staging = local_buf;
    bool open_ok = true;
    for (int32_t i = 0; i < rank_size; ++i) {
      if (i == local_rank) {
        handle.peer_signals[i] = local_sig;
        handle.peer_staging[i] = local_buf;
        continue;
      }
      auto sb = store->get(sig_keys[i]);
      auto bb = store->get(buf_keys[i]);
      if (sb.size() != sizeof(musaIpcMemHandle_t) ||
          bb.size() != sizeof(musaIpcMemHandle_t)) {
        open_ok = false;
        break;
      }
      musaIpcMemHandle_t peer_sh{}, peer_bh{};
      std::memcpy(&peer_sh, sb.data(), sizeof(peer_sh));
      std::memcpy(&peer_bh, bb.data(), sizeof(peer_bh));
      void* p_sig = nullptr;
      void* p_buf = nullptr;
      if (musaIpcOpenMemHandle(&p_sig, peer_sh,
                               musaIpcMemLazyEnablePeerAccess) != musaSuccess ||
          musaIpcOpenMemHandle(&p_buf, peer_bh,
                               musaIpcMemLazyEnablePeerAccess) != musaSuccess) {
        if (p_sig != nullptr) musaIpcCloseMemHandle(p_sig);
        if (p_buf != nullptr) musaIpcCloseMemHandle(p_buf);
        open_ok = false;
        break;
      }
      handle.peer_signals[i] = p_sig;
      handle.peer_staging[i] = p_buf;
    }

    store->set(prefix + "open_ok/" + std::to_string(local_rank),
               std::vector<uint8_t>{static_cast<uint8_t>(open_ok ? 1 : 0)});
    std::vector<std::string> open_keys;
    open_keys.reserve(rank_size);
    for (int32_t i = 0; i < rank_size; ++i) {
      open_keys.emplace_back(prefix + "open_ok/" + std::to_string(i));
    }
    store->wait(open_keys);
    bool all_open = open_ok;
    for (int32_t i = 0; i < rank_size; ++i) {
      auto v = store->get(open_keys[i]);
      if (v.empty() || v[0] == 0) {
        all_open = false;
      }
    }
    if (!all_open) {
      for (int32_t i = 0; i < rank_size; ++i) {
        if (i == local_rank) continue;
        if (handle.peer_signals[i] != nullptr) {
          musaIpcCloseMemHandle(handle.peer_signals[i]);
        }
        if (handle.peer_staging[i] != nullptr) {
          musaIpcCloseMemHandle(handle.peer_staging[i]);
        }
      }
      musaFree(local_buf);
      musaFree(local_sig);
      LOG(WARNING) << "[MUSA_SP_IPC] open failed; falling back to MCCL";
      return;
    }

    handle.enabled = true;
    sp_ipc_handle_ = handle;
    LOG(INFO) << "[MUSA_SP_IPC] enabled group=" << group_name
              << " rank=" << local_rank << " world_size=" << rank_size
              << " staging_mb=" << (kStagingBytes / (1024 * 1024));
  }

  std::unique_ptr<MusaCustomAllReduce> custom_all_reduce_;
  MusaSpIpcHandle sp_ipc_handle_;
};

}  // namespace xllm
