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

#include "etcd_client.h"

#include <glog/logging.h>

#include <etcd/Client.hpp>
#include <etcd/Response.hpp>
#include <etcd/v3/Transaction.hpp>
#include <exception>
#include <limits>
#include <nlohmann/json.hpp>

#include "xllm/core/common/etcd_channel.h"
#include "xllm/core/common/etcd_member_lease.h"
#include "xllm/core/common/etcd_utils.h"
#include "xllm/core/common/etcd_watch_stream.h"

namespace xllm {
namespace {

// A short point read leaves time for another ownership check before expiry.
// Create/delete transactions and full member snapshots need more headroom.
constexpr std::chrono::seconds kLookupTimeout{1};
constexpr std::chrono::seconds kRegistryTimeout{5};

}  // namespace

EtcdClient::EtcdClient(const std::string& etcd_addr,
                       const std::string& etcd_namespace)
    : client_(etcd_addr, xllm::etcd_channel_arguments()),
      registry_client_(etcd_addr, xllm::etcd_channel_arguments()),
      etcd_addr_(etcd_addr),
      etcd_namespace_prefix_(normalize_etcd_namespace(etcd_namespace)) {
  initialize_timeouts_and_ping();
}

EtcdClient::EtcdClient(const std::string& etcd_addr,
                       const std::string& username,
                       const std::string& password,
                       const std::string& etcd_namespace)
    : client_(etcd_addr,
              username,
              password,
              xllm::kEtcdAuthTokenTtlSeconds,
              xllm::etcd_channel_arguments()),
      registry_client_(etcd_addr,
                       username,
                       password,
                       xllm::kEtcdAuthTokenTtlSeconds,
                       xllm::etcd_channel_arguments()),
      etcd_addr_(etcd_addr),
      etcd_namespace_prefix_(normalize_etcd_namespace(etcd_namespace)) {
  initialize_timeouts_and_ping();
}

void EtcdClient::initialize_timeouts_and_ping() {
  client_.set_grpc_timeout(
      std::chrono::seconds(kMinRegistrationLeaseTtlSeconds));
  const auto response = client_.put(namespaced_key("XLLM_PING"), "PING");
  if (!response.is_ok()) {
    LOG(FATAL) << "etcd connect to etcd server failed: "
               << response.error_message();
  }
  client_.set_grpc_timeout(kLookupTimeout);
  registry_client_.set_grpc_timeout(kRegistryTimeout);
}

std::string EtcdClient::namespaced_key(const std::string& logical_key) const {
  if (etcd_namespace_prefix_.empty()) {
    return logical_key;
  }
  return etcd_namespace_prefix_ + logical_key;
}

EtcdClient::~EtcdClient() {
  {
    std::lock_guard<std::mutex> lock(keep_alives_mutex_);
    stopping_ = true;
    ownership_cv_.notify_all();
  }
  if (ownership_thread_.joinable()) {
    ownership_thread_.join();
  }
  stop_watch();
  keep_alives_.clear();
}

void EtcdClient::monitor_registration_ownership() {
  std::unique_lock<std::mutex> lock(keep_alives_mutex_);
  while (!stopping_) {
    const auto now = RegistrationLeaseDeadline::Clock::now();
    for (const auto& [key, registration] : keep_alives_) {
      CHECK(!registration.ownership.expired(now))
          << "registration lifecycle=SELF_FENCE reason=OWNERSHIP_DEADLINE "
          << "key=" << key
          << " lease_id=" << registration.keep_alive->lease_id();
    }
    ownership_cv_.wait_for(
        lock, std::chrono::milliseconds(100), [this]() { return stopping_; });
  }
}

void EtcdClient::watch_prefix(
    const std::string& prefix,
    int64_t from_revision,
    std::function<void(const EtcdWatchEvent&)> changed,
    std::function<void()> failed) {
  const size_t ns = etcd_namespace_prefix_.size();
  auto deliver = [ns, changed = std::move(changed)](
                     const etcdserverpb::WatchResponse& response) {
    for (const auto& event : response.events()) {
      const auto& kv = event.kv();
      const auto& prev = event.prev_kv();
      const bool put = event.type() == mvccpb::Event::PUT;
      const int64_t revision = put && kv.create_revision() > 0
                                   ? kv.create_revision()
                                   : kv.mod_revision();
      changed({put,
               kv.key().size() >= ns ? kv.key().substr(ns) : "",
               kv.value(),
               prev.key().size() >= ns ? prev.key().substr(ns) : "",
               prev.value(),
               revision > 0 ? revision : response.header().revision()});
    }
  };
  auto watch = std::make_unique<EtcdWatchStream>(
      client_.grpc_channel(),
      client_.current_auth_token(),
      namespaced_key(prefix),
      from_revision,
      std::move(deliver),
      [prefix, from_revision, failed = std::move(failed)](
          const char* reason, int64_t compact_revision) {
        LOG_EVERY_N(WARNING, 10)
            << "prefix_watch prefix=" << prefix << " reason=" << reason
            << " from_revision=" << from_revision
            << " compact_revision=" << compact_revision;
        failed();
      },
      true);
  std::lock_guard<std::mutex> lock(watchers_mutex_);
  watchers_[prefix].swap(watch);
}

void EtcdClient::stop_watch() {
  {
    std::lock_guard<std::mutex> lock(master_watch_mutex_);
    master_watch_.reset();
  }
  decltype(watchers_) retired;
  std::lock_guard<std::mutex> lock(watchers_mutex_);
  watchers_.swap(retired);
}

EtcdLookupStatus EtcdClient::get_master_service(const std::string& key,
                                                std::string* address,
                                                int64_t* snapshot_revision) {
  // Keep discovery independent of the longer registration lease timeout.
  grpc::ClientContext context;
  const auto token = client_.current_auth_token();
  if (!token.empty()) {
    context.AddMetadata("token", token);
  }
  context.set_deadline(std::chrono::system_clock::now() + kLookupTimeout);
  etcdserverpb::RangeRequest request;
  request.set_key(namespaced_key(key));
  etcdserverpb::RangeResponse response;
  auto stub = etcdserverpb::KV::NewStub(client_.grpc_channel());
  const auto status = stub->Range(&context, request, &response);
  if (!status.ok() || response.header().revision() <= 0 ||
      response.header().revision() == std::numeric_limits<int64_t>::max()) {
    LOG_EVERY_N(WARNING, 10)
        << "master_read key=" << key << " grpc_code=" << status.error_code();
    return EtcdLookupStatus::kError;
  }
  *snapshot_revision = response.header().revision();
  if (response.kvs_size() == 0) {
    address->clear();
    return EtcdLookupStatus::kNotFound;
  }
  *address = response.kvs(0).value();
  return EtcdLookupStatus::kFound;
}

void EtcdClient::watch_master(const std::string& key,
                              int64_t from_revision,
                              std::function<void(bool)> notify) {
  std::lock_guard<std::mutex> lock(master_watch_mutex_);
  master_watch_ = std::make_unique<EtcdWatchStream>(
      client_.grpc_channel(),
      client_.current_auth_token(),
      namespaced_key(key),
      from_revision,
      [notify](const auto&) { notify(false); },
      [notify, from_revision](const char* reason, int64_t compact_revision) {
        LOG_EVERY_N(WARNING, 10) << "master_watch reason=" << reason
                                 << " from_revision=" << from_revision
                                 << " compact_revision=" << compact_revision;
        notify(true);
      });
}

RegistrationLookupState EtcdClient::lookup_registration(
    const std::string& key) {
  int64_t lease_id = 0;
  int32_t ttl = 0;
  std::shared_ptr<xllm::EtcdMemberLease> current_keep_alive;
  std::shared_ptr<std::atomic<bool>> keep_alive_failed;
  std::string expected_value;
  {
    std::lock_guard<std::mutex> lock(keep_alives_mutex_);
    const auto it = keep_alives_.find(key);
    if (it == keep_alives_.end()) {
      return RegistrationLookupState::kMissing;
    }
    current_keep_alive = it->second.keep_alive;
    keep_alive_failed = it->second.keep_alive_failed;
    ttl = it->second.ttl;
    lease_id = current_keep_alive->lease_id();
    expected_value = it->second.value;
  }
  const auto response = client_.get(namespaced_key(key));
  if (!response.is_ok()) {
    if (response.error_code() == etcdv3::ERROR_KEY_NOT_FOUND) {
      return RegistrationLookupState::kMissing;
    }
    LOG(ERROR) << "etcd membership lookup unavailable, key=" << key
               << ", error=" << response.error_message();
    return RegistrationLookupState::kUnavailable;
  }
  if (response.value().lease() != lease_id ||
      response.value().as_string() != expected_value) {
    return RegistrationLookupState::kMissing;
  }
  const auto ttl_started = RegistrationLeaseDeadline::Clock::now();
  const auto ttl_response = client_.leasetimetolive(lease_id);
  if (!ttl_response.is_ok()) {
    return RegistrationLookupState::kUnavailable;
  }
  {
    std::lock_guard<std::mutex> lock(keep_alives_mutex_);
    const auto it = keep_alives_.find(key);
    if (it == keep_alives_.end() ||
        it->second.keep_alive != current_keep_alive ||
        !it->second.ownership.refresh(
            ttl_started,
            std::chrono::seconds(ttl_response.value().ttl()),
            RegistrationLeaseDeadline::Clock::now())) {
      return RegistrationLookupState::kMissing;
    }
  }
  // A failed renewal stops the worker. Reconnect only the exact
  // still-owned lease; do not create a new lease/incarnation or revive an
  // expired owner. This is a control-plane operation, not a model retry.
  if (keep_alive_failed->load(std::memory_order_acquire)) {
    auto replacement_failed = std::make_shared<std::atomic<bool>>(false);
    const auto renewal_started = RegistrationLeaseDeadline::Clock::now();
    int64_t renewed_ttl = 0;
    auto replacement =
        make_keep_alive(key, ttl, lease_id, replacement_failed, &renewed_ttl);
    if (!replacement) {
      LOG_EVERY_N(WARNING, 10) << "etcd lease reconnect failed, key=" << key
                               << ", lease_id=" << lease_id;
      return RegistrationLookupState::kUnavailable;
    }
    {
      std::lock_guard<std::mutex> lock(keep_alives_mutex_);
      const auto it = keep_alives_.find(key);
      if (it == keep_alives_.end() ||
          it->second.keep_alive != current_keep_alive ||
          !it->second.ownership.refresh(
              renewal_started,
              std::chrono::seconds(renewed_ttl),
              RegistrationLeaseDeadline::Clock::now())) {
        return RegistrationLookupState::kMissing;
      }
      it->second.keep_alive = std::move(replacement);
      it->second.keep_alive_failed = std::move(replacement_failed);
    }
    current_keep_alive->retire();
    LOG(INFO) << "registration lifecycle=RENEWING key=" << key
              << " lease_id=" << lease_id;
  }
  return RegistrationLookupState::kPresent;
}

bool EtcdClient::get_prefix_snapshot(const std::string& key_prefix,
                                     EtcdPrefixSnapshot* snapshot) {
  auto response = registry_client_.ls(namespaced_key(key_prefix));
  if (!response.is_ok()) {
    LOG(ERROR) << "etcd ls " << key_prefix
               << " failed: " << response.error_message();
    return false;
  }
  if (snapshot == nullptr) {
    return true;
  }
  if (response.index() <= 0 ||
      response.index() == std::numeric_limits<int64_t>::max()) {
    return false;
  }
  snapshot->revision = response.index();
  snapshot->entries.clear();
  snapshot->entries.reserve(response.keys().size());
  const size_t ns_len = etcd_namespace_prefix_.size();
  for (int i = 0; i < static_cast<int>(response.keys().size()); ++i) {
    const std::string& raw_key = response.key(i);
    const etcd::Value& val = response.value(i);
    EtcdEntry entry;
    entry.key = raw_key.size() >= ns_len ? raw_key.substr(ns_len) : raw_key;
    entry.value = val.as_string();
    entry.create_revision = val.created_index();
    entry.mod_revision = val.modified_index();
    snapshot->entries.emplace_back(std::move(entry));
  }
  return true;
}

EtcdLookupStatus EtcdClient::get_entry(const std::string& key,
                                       EtcdEntry* entry) {
  const auto response = client_.get(namespaced_key(key));
  if (!response.is_ok()) {
    if (response.error_code() == etcdv3::ERROR_KEY_NOT_FOUND) {
      return EtcdLookupStatus::kNotFound;
    }
    LOG(ERROR) << "etcd get " << key << " failed: " << response.error_message();
    return EtcdLookupStatus::kError;
  }
  if (entry != nullptr) {
    const size_t ns_len = etcd_namespace_prefix_.size();
    const std::string& raw_key = response.value().key();
    entry->key = raw_key.size() >= ns_len ? raw_key.substr(ns_len) : raw_key;
    entry->value = response.value().as_string();
    entry->create_revision = response.value().created_index();
    entry->mod_revision = response.value().modified_index();
  }
  return EtcdLookupStatus::kFound;
}

std::shared_ptr<xllm::EtcdMemberLease> EtcdClient::make_keep_alive(
    const std::string& key,
    int32_t ttl,
    int64_t lease_id,
    const std::shared_ptr<std::atomic<bool>>& failed,
    int64_t* renewed_ttl) {
  return EtcdMemberLease::start(
      client_.grpc_channel(),
      client_.current_auth_token(),
      ttl,
      lease_id,
      [key, ttl, failed, wakeup = registration_wakeup_] {
        failed->store(true, std::memory_order_release);
        LOG(WARNING) << "etcd keepalive failed, key=" << key
                     << ", ttl_seconds=" << ttl;
        if (wakeup) {
          wakeup();
        }
      },
      renewed_ttl);
}

bool EtcdClient::create_registration(const std::string& key,
                                     const std::string& value,
                                     int64_t lease_id,
                                     int64_t* registration_revision) {
  const auto full_key = namespaced_key(key);
  etcdv3::Transaction transaction;
  transaction.add_compare_create(full_key, 0);
  transaction.add_success_put(full_key, value, lease_id);
  const auto response = registry_client_.txn(transaction);
  int64_t revision = response.is_ok() ? response.index() : 0;
  if (!response.is_ok()) {
    // The server may have committed before the reply was lost. Accept
    // only this grant's original create, never another owner's key.
    const auto read = client_.get(full_key);
    if (!read.is_ok() || read.value().lease() != lease_id ||
        read.value().as_string() != value ||
        read.value().created_index() <= 0 ||
        read.value().created_index() != read.value().modified_index()) {
      LOG(ERROR) << "etcd create " << key
                 << " failed: " << response.error_message();
      return false;
    }
    revision = read.value().created_index();
    LOG(INFO) << "registration outcome=CONFIRMED_AFTER_ERROR key=" << key
              << " lease_id=" << lease_id << " revision=" << revision;
  }
  if (registration_revision != nullptr) {
    *registration_revision = revision;
  }
  return true;
}

bool EtcdClient::register_instance(const std::string& key,
                                   const std::string& value,
                                   const int ttl,
                                   int64_t* registration_revision) {
  const auto registration_started = RegistrationLeaseDeadline::Clock::now();
  auto failed = std::make_shared<std::atomic<bool>>(false);
  auto keep_alive = make_keep_alive(key, ttl, /*lease_id=*/0, failed);
  if (!keep_alive || failed->load(std::memory_order_acquire)) {
    LOG(ERROR) << "etcd lease grant failed, key=" << key;
    return false;
  }
  int64_t revision = 0;
  if (!create_registration(key, value, keep_alive->lease_id(), &revision) ||
      revision <= 0) {
    return false;
  }
  if (registration_revision) {
    *registration_revision = revision;
  }

  std::shared_ptr<xllm::EtcdMemberLease> old_keep_alive;
  {
    std::lock_guard<std::mutex> lock(keep_alives_mutex_);
    auto it = keep_alives_.find(key);
    if (it != keep_alives_.end()) {
      old_keep_alive = it->second.keep_alive;
    }
    keep_alives_.insert_or_assign(
        key,
        Registration{keep_alive,
                     failed,
                     ttl,
                     value,
                     RegistrationLeaseDeadline(registration_started,
                                               std::chrono::seconds(ttl)),
                     revision});
    if (!ownership_thread_.joinable()) {
      ownership_thread_ =
          std::thread([this]() { monitor_registration_ownership(); });
    }
  }
  if (old_keep_alive != nullptr) {
    old_keep_alive->retire();
  }

  return true;
}

bool EtcdClient::withdraw_registration(const std::string& key) {
  std::shared_ptr<xllm::EtcdMemberLease> keep_alive;
  int64_t revision = 0;
  {
    std::lock_guard<std::mutex> lock(keep_alives_mutex_);
    auto it = keep_alives_.find(key);
    if (it == keep_alives_.end()) {
      return true;
    }
    keep_alive = it->second.keep_alive;
    revision = it->second.revision;
    keep_alives_.erase(it);
    ownership_cv_.notify_all();
  }
  if (keep_alive != nullptr) {
    keep_alive->retire();
  }
  // A delayed shutdown must not delete the replacement at the same key.
  const auto full_key = namespaced_key(key);
  etcdv3::Transaction transaction;
  transaction.add_compare_mod(full_key, revision);
  transaction.add_success_delete(full_key);
  const auto response = registry_client_.txn(transaction);
  if (!response.is_ok()) {
    LOG(ERROR) << "etcd withdraw " << key
               << " failed: " << response.error_message();
    return false;
  }
  return true;
}

}  // namespace xllm
