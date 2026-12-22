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

#include <atomic>
#include <condition_variable>
#include <etcd/SyncClient.hpp>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/registration_lifecycle.h"

namespace xllm {

class EtcdWatchStream;
class EtcdMemberLease;

struct EtcdWatchEvent {
  bool is_put;
  std::string key;
  std::string value;
  std::string previous_key;
  std::string previous_value;
  int64_t revision;
};

struct EtcdEntry {
  std::string key;
  std::string value;
  int64_t create_revision = 0;
  int64_t mod_revision = 0;
};

struct EtcdPrefixSnapshot {
  int64_t revision = 0;
  std::vector<EtcdEntry> entries;
};

enum class EtcdLookupStatus : int8_t {
  kFound,
  kNotFound,
  kError,
};

class EtcdClient {
 public:
  explicit EtcdClient(const std::string& etcd_addr,
                      const std::string& etcd_namespace = "");
  EtcdClient(const std::string& etcd_addr,
             const std::string& username,
             const std::string& password,
             const std::string& etcd_namespace = "");
  ~EtcdClient();

  // A prefix watch replays from a successful snapshot. Callbacks cannot
  // replace a stream from its own dispatch thread.
  void watch_prefix(const std::string& prefix,
                    int64_t from_revision,
                    std::function<void(const EtcdWatchEvent&)> changed,
                    std::function<void()> failed);

  void stop_watch();

  // Configure before the first registration. The wakeup owns no client.
  void set_registration_wakeup(std::function<void()> wakeup) {
    registration_wakeup_ = std::move(wakeup);
  }

  bool register_instance(const std::string& key,
                         const std::string& value,
                         const int ttl,
                         int64_t* registration_revision = nullptr);
  // Removes the registration before the lease expires. A worker failure uses
  // this so remote watchdogs observe the missing key immediately.
  bool withdraw_registration(const std::string& key);
  RegistrationLookupState lookup_registration(const std::string& key);

  // kNotFound is an authoritative deletion. kError preserves the last view.
  EtcdLookupStatus get_master_service(const std::string& key,
                                      std::string* address,
                                      int64_t* snapshot_revision);
  void watch_master(const std::string& key,
                    int64_t from_revision,
                    std::function<void(bool disconnected)> notify);

  bool get_prefix_snapshot(const std::string& key_prefix,
                           EtcdPrefixSnapshot* snapshot);

  EtcdLookupStatus get_entry(const std::string& key, EtcdEntry* entry);

 private:
  std::string namespaced_key(const std::string& logical_key) const;
  void initialize_timeouts_and_ping();
  bool create_registration(const std::string& key,
                           const std::string& value,
                           int64_t lease_id,
                           int64_t* registration_revision);
  void monitor_registration_ownership();
  std::shared_ptr<xllm::EtcdMemberLease> make_keep_alive(
      const std::string& key,
      int32_t ttl,
      int64_t lease_id,
      const std::shared_ptr<std::atomic<bool>>& failed,
      int64_t* renewed_ttl = nullptr);

  // Configure once before publishing the client. Changing a shared RPC
  // timeout while another thread is proving ownership would race its read.
  etcd::SyncClient client_;
  etcd::SyncClient registry_client_;
  std::string etcd_addr_;
  std::string etcd_namespace_prefix_;
  // Master and prefix streams have independent replacement owners.
  std::mutex master_watch_mutex_;
  std::unique_ptr<EtcdWatchStream> master_watch_;
  std::mutex watchers_mutex_;
  std::unordered_map<std::string, std::unique_ptr<EtcdWatchStream>> watchers_;
  std::function<void()> registration_wakeup_;
  std::mutex keep_alives_mutex_;
  struct Registration {
    std::shared_ptr<xllm::EtcdMemberLease> keep_alive;
    std::shared_ptr<std::atomic<bool>> keep_alive_failed;
    int32_t ttl;
    std::string value;
    RegistrationLeaseDeadline ownership;
  };
  // The monitor does no RPC and holds only this mutex. No network operation
  // may run under it, so an unavailable registry cannot stall self-fencing.
  std::unordered_map<std::string, Registration> keep_alives_;
  std::condition_variable ownership_cv_;
  std::thread ownership_thread_;
  bool stopping_ = false;
};

}  // namespace xllm
