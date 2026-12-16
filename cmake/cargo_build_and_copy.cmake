# Copyright 2026 The xLLM Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Build a Rust crate into a persistent CARGO_TARGET_DIR and copy the produced
# library into the build tree while holding a process-scoped advisory lock.
# This prevents concurrent CI builds sharing XLLM_CACHE_ROOT from overwriting or
# truncating the artifact in the window between cargo exiting and copying.

foreach(_req IN ITEMS CARGO_EXECUTABLE CARGO_TARGET_DIR CARGO_WORKING_DIR CARGO_BUILT_LIB OUTPUT_LIB)
  if(NOT DEFINED ${_req} OR "${${_req}}" STREQUAL "")
    message(FATAL_ERROR "cargo_build_and_copy.cmake: missing required variable ${_req}")
  endif()
endforeach()

set(_cargo_args_list "")
if(DEFINED CARGO_ARGS_CSV AND NOT "${CARGO_ARGS_CSV}" STREQUAL "")
  string(REPLACE "," ";" _cargo_args_list "${CARGO_ARGS_CSV}")
endif()

file(MAKE_DIRECTORY "${CARGO_TARGET_DIR}")
file(LOCK "${CARGO_TARGET_DIR}/.xllm_cargo_copy.lock" GUARD PROCESS RESULT_VARIABLE _lock_rc)
if(NOT _lock_rc EQUAL 0)
  message(WARNING "Could not acquire Cargo cache lock in ${CARGO_TARGET_DIR} (${_lock_rc}); proceeding unlocked")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "CARGO_TARGET_DIR=${CARGO_TARGET_DIR}"
    "${CARGO_EXECUTABLE}" ${_cargo_args_list}
  WORKING_DIRECTORY "${CARGO_WORKING_DIR}"
  RESULT_VARIABLE _cargo_rc
)
if(NOT _cargo_rc EQUAL 0)
  message(FATAL_ERROR "Cargo build failed (exit ${_cargo_rc}) for ${OUTPUT_LIB}")
endif()

if(NOT EXISTS "${CARGO_BUILT_LIB}")
  message(FATAL_ERROR "Expected cargo output not found: ${CARGO_BUILT_LIB}")
endif()

get_filename_component(_out_dir "${OUTPUT_LIB}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")
execute_process(
  COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${CARGO_BUILT_LIB}" "${OUTPUT_LIB}"
  RESULT_VARIABLE _copy_rc
)
if(NOT _copy_rc EQUAL 0)
  message(FATAL_ERROR "Failed to copy ${CARGO_BUILT_LIB} -> ${OUTPUT_LIB} (exit ${_copy_rc})")
endif()
