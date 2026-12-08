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

#include "platform/torch_profiler.h"

#include <ATen/record_function.h>
#include <cxxabi.h>
#include <dlfcn.h>
#include <glog/logging.h>
#include <torch/csrc/autograd/profiler.h>
#include <torch/csrc/profiler/unwind/unwind.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xllm {
namespace {

namespace tp = torch::profiler::impl;
namespace ap = torch::autograd::profiler;

tp::ActivityType gpu_activity_type() {
#if defined(USE_MUSA)
  return tp::ActivityType::PrivateUse1;
#else
  return tp::ActivityType::CUDA;
#endif
}

// Build the destination path for a worker's Chrome trace. Mirrors the
// ".pt.trace.json" suffix produced by torch.profiler's tensorboard handler so
// the file is recognized by the usual viewers (Perfetto, chrome://tracing,
// TensorBoard).
std::string make_trace_path(const std::string& profile_dir, int32_t rank) {
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto ts =
      std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
  const std::string file_name = "xllm_rank" + std::to_string(rank) + "_" +
                                std::to_string(::getpid()) + "_" +
                                std::to_string(ts) + ".pt.trace.json";
  if (profile_dir.empty()) {
    return file_name;
  }
  return (std::filesystem::path(profile_dir) / file_name).string();
}

// Kineto stores C++ call stacks through the same debug-handle/post-processing
// path used by its JIT profiler.  Keep the address collection on the hot path
// and defer symbolization until the trace is being finalized.
class NativeCallstackStore {
 public:
  void begin() {
    std::lock_guard<std::mutex> lock(mu_);
    if (callback_ != 0) {
      at::removeCallback(callback_);
      callback_ = 0;
    }
    stacks_.clear();
    ids_.clear();
    formatted_.clear();
    stacks_.emplace_back();
    ++epoch_;
  }

  void end() {
    std::lock_guard<std::mutex> lock(mu_);
    if (callback_ != 0) {
      at::removeCallback(callback_);
      callback_ = 0;
    }
    stacks_.clear();
    ids_.clear();
    formatted_.clear();
    ++epoch_;
  }

  uint64_t epoch() const {
    std::lock_guard<std::mutex> lock(mu_);
    return epoch_;
  }

  void set_callback(at::CallbackHandle callback) {
    std::lock_guard<std::mutex> lock(mu_);
    callback_ = callback;
  }

  int64_t intern(const std::vector<void*>& frames) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = ids_.find(frames);
    if (it != ids_.end()) {
      return it->second;
    }
    const int64_t id = static_cast<int64_t>(stacks_.size());
    stacks_.push_back(frames);
    ids_.emplace(frames, id);
    return id;
  }

  void populate(int64_t id, std::vector<std::string>& stack) {
    if (id <= 0 || !stack.empty()) {
      return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (formatted_.empty()) {
      symbolize_locked();
    }
    if (static_cast<size_t>(id) < formatted_.size()) {
      stack = formatted_[static_cast<size_t>(id)];
    }
  }

 public:
  struct Hash {
    size_t operator()(const std::vector<void*>& frames) const noexcept {
      size_t h = frames.size();
      for (void* frame : frames) {
        h ^= std::hash<void*>{}(frame) + 0x9e3779b97f4a7c15ULL + (h << 6) +
             (h >> 2);
      }
      return h;
    }
  };

 private:
  static std::string demangle(const char* name) {
    if (name == nullptr || *name == '\0') {
      return {};
    }
    int status = 0;
    char* value = abi::__cxa_demangle(name, nullptr, nullptr, &status);
    if (status != 0 || value == nullptr) {
      return name;
    }
    std::string result(value);
    std::free(value);
    return result;
  }

  void symbolize_locked() {
    std::vector<void*> addresses;
    std::unordered_map<void*, size_t> indexes;
    for (size_t i = 1; i < stacks_.size(); ++i) {
      for (void* address : stacks_[i]) {
        if (address != nullptr &&
            indexes.emplace(address, addresses.size()).second) {
          addresses.push_back(address);
        }
      }
    }
    formatted_.resize(stacks_.size());
    if (addresses.empty()) {
      return;
    }
    const auto symbols =
        torch::unwind::symbolize(addresses, torch::unwind::Mode::fast);
    for (size_t i = 1; i < stacks_.size(); ++i) {
      auto& output = formatted_[i];
      for (void* address : stacks_[i]) {
        auto index = indexes.find(address);
        if (index == indexes.end() || index->second >= symbols.size()) {
          continue;
        }
        std::string function = symbols[index->second].funcname;
        std::string file = symbols[index->second].filename;
        if (function.empty() || function == "??") {
          Dl_info info{};
          if (dladdr(address, &info) != 0) {
            function = demangle(info.dli_sname);
            if (file.empty() && info.dli_fname != nullptr) {
              file = info.dli_fname;
            }
          }
        }
        if (function.empty()) {
          function = "??";
        }
        std::string frame = function;
        if (!file.empty()) {
          frame += " (" + file;
          if (symbols[index->second].lineno > 0) {
            frame += ":" + std::to_string(symbols[index->second].lineno);
          }
          frame += ")";
        }
        output.push_back(std::move(frame));
      }
    }
  }

  mutable std::mutex mu_;
  at::CallbackHandle callback_ = 0;
  uint64_t epoch_ = 0;
  std::unordered_map<std::vector<void*>, int64_t, Hash> ids_;
  std::vector<std::vector<void*>> stacks_;
  std::vector<std::vector<std::string>> formatted_;
};

NativeCallstackStore& callstacks() {
  static NativeCallstackStore store;
  return store;
}

thread_local uint64_t callstack_epoch = 0;
thread_local std::
    unordered_map<std::vector<void*>, int64_t, NativeCallstackStore::Hash>
        callstack_cache;

int64_t intern_callstack(const std::vector<void*>& frames) {
  const uint64_t epoch = callstacks().epoch();
  if (callstack_epoch != epoch) {
    callstack_cache.clear();
    callstack_epoch = epoch;
  }
  auto it = callstack_cache.find(frames);
  if (it != callstack_cache.end()) {
    return it->second;
  }
  const int64_t id = callstacks().intern(frames);
  callstack_cache.emplace(frames, id);
  return id;
}

}  // namespace

TorchProfiler& TorchProfiler::get_instance() {
  static TorchProfiler instance;
  return instance;
}

TorchProfiler::~TorchProfiler() {
  if (running_) {
    // Best-effort: drop the trace rather than write it during teardown.
    try {
      ap::disableProfiler();
    } catch (const std::exception& e) {
      LOG(WARNING) << "disableProfiler during shutdown failed: " << e.what();
    }
    callstacks().end();
    running_ = false;
  }
}

bool TorchProfiler::start() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (running_) {
    LOG(WARNING)
        << "Torch profiler is already running, ignoring start request.";
    return true;
  }

  try {
    const std::set<tp::ActivityType> activities = {tp::ActivityType::CPU,
                                                   gpu_activity_type()};
    const tp::ProfilerConfig config(tp::ProfilerState::KINETO,
                                    /*report_input_shapes=*/false,
                                    /*profile_memory=*/false,
                                    /*with_stack=*/true,
                                    /*with_flops=*/false,
                                    /*with_modules=*/false);
    ap::prepareProfiler(config, activities);
    callstacks().begin();
    std::unordered_set<at::RecordScope> scopes = {at::RecordScope::FUNCTION,
                                                  at::RecordScope::USER_SCOPE};
    // Kineto records debug_handle_ from its own start callback. Registering
    // globally puts this callback ahead of Kineto on every worker thread, so
    // the handle is already populated when the event is materialized.
    auto callback = at::addGlobalCallback(
        at::RecordFunctionCallback(
            [](const at::RecordFunction& function)
                -> std::unique_ptr<at::ObserverContext> {
              if (function.debugHandle() > 0) {
                return nullptr;
              }
              const auto frames = torch::unwind::unwind();
              const auto handle = intern_callstack(frames);
              const_cast<at::RecordFunction&>(function).setDebugHandle(handle);
              return nullptr;
            },
            [](const at::RecordFunction&, at::ObserverContext*) {})
            .scopes(scopes));
    callstacks().set_callback(callback);
    ap::enableProfilerWithEventPostProcess(
        config,
        activities,
        [](int64_t debug_handle,
           std::vector<std::string>& jit_stack,
           std::vector<std::string>& /*jit_modules*/) {
          callstacks().populate(debug_handle, jit_stack);
        },
        scopes);
  } catch (const std::exception& e) {
    callstacks().end();
    LOG(ERROR) << "Failed to start torch profiler: " << e.what();
    return false;
  }

  running_ = true;
  LOG(INFO) << "Torch profiler started (in-process Kineto). The trace will be "
               "written on /stop_profile; no external profiler is required.";
  return true;
}

bool TorchProfiler::stop(const std::string& profile_dir, int32_t rank) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!running_) {
    LOG(WARNING) << "Torch profiler is not running, ignoring stop request.";
    return true;
  }
  running_ = false;

  const std::string path = make_trace_path(profile_dir, rank);
  try {
    if (!profile_dir.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(profile_dir, ec);
      if (ec) {
        LOG(WARNING) << "Failed to create profile dir '" << profile_dir
                     << "': " << ec.message();
      }
    }
    auto result = ap::disableProfiler();
    callstacks().end();
    if (result == nullptr) {
      LOG(ERROR) << "disableProfiler returned no result; no trace written.";
      return false;
    }
    result->save(path);
  } catch (const std::exception& e) {
    LOG(ERROR) << "Failed to stop torch profiler / save trace: " << e.what();
    return false;
  }

  LOG(INFO) << "Torch profiler stopped. Trace written to: "
            << std::filesystem::absolute(path).string();
  return true;
}

bool TorchProfiler::is_running() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return running_;
}

}  // namespace xllm
