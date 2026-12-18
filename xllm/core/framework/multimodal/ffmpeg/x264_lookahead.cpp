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

// Private CPython extension. Do not link these wrappers into the server.
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <torch/extension.h>
#include <unistd.h>
#include <x264_config.h>

#include <atomic>
#include <memory>
#include <string_view>
#include <thread>

#include "core/framework/multimodal/ffmpeg/nv12_mp4_encoder.h"

static_assert(std::string_view(X264_POINTVER) == "0.164.3095",
              "The private lookahead module requires x264 0.164.3095");

// Keep the eight independent x264 low resolution stripes and their original
// callback. Each stripe has one mailbox. The 34 frame workers still use x264's
// own pool.
namespace {
using Fn = void* (*)(void*);
extern "C" {
int __real_x264_8_threadpool_init(void**, int);
void __real_x264_8_threadpool_run(void*, Fn, void*);
void* __real_x264_8_threadpool_wait(void*, void*);
void __real_x264_8_threadpool_delete(void*);
}
struct alignas(128) Slot {
  std::atomic<int> phase{0};
  void* result = nullptr;
  Fn fn = nullptr;
  void* arg = nullptr;
  std::thread worker;
  int poll(int prev) {
    int s;
    for (int tries = 0; tries < 240000; tries++) {
      s = phase.load(std::memory_order_acquire);
      if (s != prev) return s;
      asm volatile("yield");
    }
    phase.wait(prev, std::memory_order_acquire);
    return phase.load(std::memory_order_acquire);
  }
  void change(int i) {
    phase.store(i, std::memory_order_release);
    phase.notify_one();
  }
  void start() {
    worker = std::thread([this]() {
      int last = 0;
      while (true) {
        // Even = free generation, odd = new work. -1 stops the worker.
        int stage = poll(last);
        if (stage == -1) break;
        result = fn(arg);
        last = stage + 1;
        change(last);
      }
    });
  }
  ~Slot() {
    if (worker.joinable()) {
      const auto value = phase.load(std::memory_order_acquire);
      if (value % 2 != 0) poll(value);
      change(-1);
      worker.join();
    }
  }
};
struct Pool {
  Slot slots[8];
  int seq[8]{}, cursor = 0;
  Pool() {
    for (auto& s : slots) s.start();
  }
  void send(Fn f, void* a) {
    int k = cursor;
    while (slots[k].arg) k = (k + 1) % 8;
    auto& s = slots[k];
    cursor = (k + 1) % 8;
    s.fn = f;
    s.arg = a;
    s.change(++seq[k]);
  }
  void* join(void* a) {
    for (int k = 0; k < 8; k++) {
      auto& s = slots[k];
      if (s.arg == a) {
        s.poll(seq[k]++);
        s.arg = nullptr;
        return s.result;
      }
    }
    return nullptr;
  }
};
std::atomic<Pool*> active{nullptr};
// This version opens the frame pool before the lookahead pool. Never
// replace the frame pool, even if it happens to use eight workers.
thread_local bool expecting_lookahead = false;
}  // namespace

extern "C" int __wrap_x264_8_threadpool_init(void** out, int n) {
  const bool lookahead = expecting_lookahead;
  expecting_lookahead = !lookahead && n == 34;
  if (lookahead && n == 8 && active.load() == nullptr) {
    try {
      auto pool = std::make_unique<Pool>();
      Pool* expected = nullptr;
      if (active.compare_exchange_strong(expected, pool.get())) {
        *out = pool.release();
        return 0;
      }
    } catch (const std::exception&) {
      // Thread creation failed. Fall through to the native pool.
    }
  }
  return __real_x264_8_threadpool_init(out, n);
}
extern "C" void __wrap_x264_8_threadpool_run(void* p, Fn f, void* a) {
  if (p && p == active.load())
    static_cast<Pool*>(p)->send(f, a);
  else
    __real_x264_8_threadpool_run(p, f, a);
}
extern "C" void* __wrap_x264_8_threadpool_wait(void* p, void* a) {
  if (p && p == active.load()) {
    return static_cast<Pool*>(p)->join(a);
  }
  return __real_x264_8_threadpool_wait(p, a);
}
extern "C" void __wrap_x264_8_threadpool_delete(void* p) {
  if (p && p == active.load()) {
    auto* h = active.exchange(nullptr);
    delete h;
  } else
    __real_x264_8_threadpool_delete(p);
}

namespace py = pybind11;
PYBIND11_MODULE(xllm_xvae_encoder, m) {
  m.def("lookahead_active", [] { return active.load() != nullptr; });
  using Release = py::call_guard<py::gil_scoped_release>;
  using Encoder = xllm::Nv12Mp4Encoder;
  py::class_<Encoder>(m, "Encoder", py::module_local())
      .def(py::init([](int w, int h, int fps, int rate) {
             // Use first touch on the dedicated video thread and its children.
             // Restricted containers may disallow this optional system call.
             (void)syscall(SYS_set_mempolicy, MPOL_DEFAULT, nullptr, 0);
             expecting_lookahead = false;
             return std::make_unique<Encoder>(w, h, fps, rate);
           }),
           Release())
      .def("append", &Encoder::append, Release())
      .def("write_audio", &Encoder::write_audio, Release())
      .def("finish", &Encoder::finish, Release());
}
