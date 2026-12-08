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

#pragma once

#include <chrono>
#include <cstdint>

namespace xllm {

// Starts the 30-second process-wide terminal teardown deadline. Idempotent and
// async-signal-safe: the first call starts the deadline and later calls do not
// extend it. Call it as soon as the quit request is observed, before stopping
// owners; do not reset it in later cleanup stages.
// The deadline owns SIGALRM for the rest of the process: arming installs the
// handler and alarm(), replacing any previous SIGALRM disposition or pending
// timer. A host that calls this must not use SIGALRM/ITIMER_REAL afterwards.
// Handler installation failure hard-exits 1.
void arm_shutdown_deadline();

// Computes the absolute wait deadline for a shutdown step, bounded by both
// `timeout` and the armed process-wide ITIMER_REAL budget minus `reserve`
// (clamped to at least the 100ms terminal exit margin). Returns `now + timeout`
// before arm_shutdown_deadline(), or `now` if reading the armed timer fails.
std::chrono::steady_clock::time_point shutdown_wait_deadline(
    std::chrono::milliseconds timeout,
    std::chrono::milliseconds reserve = std::chrono::milliseconds(100));

// Records that a worker shutdown failed (for example, abnormal exit, wait
// error, or forced SIGKILL) so exit_without_python_teardown() reports exit
// code 1 even if the failure occurs before arm_shutdown_deadline().
void record_terminal_shutdown_failure();

// Runs multiprocessing's exit-priority finalizers, terminates remaining daemon
// multiprocessing children (matching multiprocessing.util._exit_function()),
// waits within a bounded timeout for children to exit, then closes this
// process's tracker pipe, flushes logs/stdio and hard-exits. Non-daemon
// children or unresponsive daemons remaining after the bounded wait, a recorded
// worker shutdown failure, tracker wait errors, a five-second tracker timeout
// or an abnormal reaped tracker exit set the process exit code to 1. ECHILD
// releases local tracker state without inferring an exit status; another
// process's tracker can remain alive. An absent interpreter requires no Python
// cleanup; unregistered processes are not stopped.
// This is the only Python cleanup entry point: it never returns a result that
// can be retried or replaced. All interpreter users must already have stopped;
// call only at terminal process exit, not between owner lifetimes. Callers arm
// the deadline before owner teardown; this function does not restart it.
// Keeps CPython alive and skips global/static destructors: global pybind11
// objects cannot be destroyed safely without the GIL. Not signal-safe.
[[noreturn]] void exit_without_python_teardown(int32_t exit_code);

}  // namespace xllm
