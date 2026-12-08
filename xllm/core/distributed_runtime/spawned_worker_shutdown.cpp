/* Copyright 2026 The xLLM Authors.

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

#include "core/distributed_runtime/spawned_worker_shutdown.h"

#include <glog/logging.h>
#include <sys/wait.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <thread>
#include <utility>

#include "core/util/python_runtime.h"

namespace xllm {
namespace {

constexpr auto kReapPollInterval = std::chrono::milliseconds(20);
constexpr auto kForceReapBudget = std::chrono::seconds(1);
// Reserve time before the 30s terminal SIGALRM so post-worker host cleanup
// (e.g., ATB communicator release and embedded Python / atexit teardown) can
// finish cleanly even after reaping a stuck worker with SIGKILL.
constexpr auto kPostWorkerCleanupReserve = std::chrono::seconds(7);

}  // namespace

SpawnedWorkerShutdown::SpawnedWorkerShutdown(std::vector<pid_t> owned_children,
                                             std::chrono::milliseconds timeout)
    : children_(std::move(owned_children)),
      deadline_(
          std::max(shutdown_wait_deadline(timeout, kPostWorkerCleanupReserve),
                   shutdown_wait_deadline(std::min<std::chrono::milliseconds>(
                       timeout,
                       kForceReapBudget)))) {
  signal_remaining(SIGTERM);
}

void SpawnedWorkerShutdown::signal_remaining(int32_t signal) {
  reap_exited();
  for (const pid_t pid : children_) {
    if (::kill(pid, signal) != 0 && errno != ESRCH) {
      LOG(ERROR) << "Failed to send signal " << signal
                 << " to spawn worker pid " << pid << ", errno: " << errno;
      clean_ = false;
    }
  }
}

void SpawnedWorkerShutdown::reap_exited() {
  std::erase_if(children_, [this](const pid_t pid) {
    CHECK_GT(pid, 0);
    int32_t status = 0;
    pid_t result;
    do {
      result = ::waitpid(pid, &status, WNOHANG);
    } while (result < 0 && errno == EINTR);
    if (result == pid) {
      if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        LOG(INFO) << "Spawn worker(pid=" << pid
                  << ") exited with status: " << status;
      } else {
        LOG(ERROR) << "Spawn worker(pid=" << pid
                   << ") exited with status: " << status;
        clean_ = false;
      }
    } else if (result < 0 && errno != ECHILD) {
      LOG(ERROR) << "waitpid failed for spawn worker pid " << pid
                 << ", errno: " << errno;
      clean_ = false;
    }
    return result != 0;
  });
}

void SpawnedWorkerShutdown::reap_until(
    std::chrono::steady_clock::time_point deadline) {
  while (!children_.empty()) {
    reap_exited();
    const auto now = std::chrono::steady_clock::now();
    if (children_.empty() || now >= deadline) {
      return;
    }
    std::this_thread::sleep_until(std::min(deadline, now + kReapPollInterval));
  }
}

bool SpawnedWorkerShutdown::wait() {
  reap_until(deadline_ - kForceReapBudget);
  if (!children_.empty()) {
    LOG(ERROR) << "Graceful shutdown timed out for " << children_.size()
               << " spawned workers; sending SIGKILL";
    clean_ = false;
    signal_remaining(SIGKILL);
    reap_until(deadline_);
    for (const pid_t pid : children_) {
      LOG(ERROR) << "Could not reap spawn worker pid " << pid
                 << " before the shutdown deadline";
    }
  }
  return clean_;
}

}  // namespace xllm
