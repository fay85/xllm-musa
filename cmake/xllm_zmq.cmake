# Copyright 2026 The xLLM Authors. Licensed under Apache-2.0.

# Service and Engine use the same gitlink, including non-recursive Service
# checkouts. Only initialize an absent checkout. Never reset local work.
function(xllm_add_zeromq)
  if(XLLM_ZMQ_INCLUDE_DIR OR XLLM_ZMQ_LIBRARY)
    if(NOT XLLM_ZMQ_INCLUDE_DIR OR NOT XLLM_ZMQ_LIBRARY OR
       NOT EXISTS "${XLLM_ZMQ_INCLUDE_DIR}/zmq.h" OR
       NOT EXISTS "${XLLM_ZMQ_LIBRARY}" OR IS_DIRECTORY "${XLLM_ZMQ_LIBRARY}")
      message(FATAL_ERROR
        "Offline ZeroMQ requires both XLLM_ZMQ_INCLUDE_DIR containing zmq.h "
        "and XLLM_ZMQ_LIBRARY pointing to a library file.")
    endif()
    cmake_path(ABSOLUTE_PATH XLLM_ZMQ_INCLUDE_DIR)
    cmake_path(ABSOLUTE_PATH XLLM_ZMQ_LIBRARY)
    add_library(xllm::zmq UNKNOWN IMPORTED)
    set_target_properties(xllm::zmq PROPERTIES
      IMPORTED_LOCATION "${XLLM_ZMQ_LIBRARY}"
      INTERFACE_INCLUDE_DIRECTORIES "${XLLM_ZMQ_INCLUDE_DIR}"
      INTERFACE_LINK_LIBRARIES Threads::Threads)
    return()
  endif()

  file(REAL_PATH "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." xllm_root)
  set(source_dir "${xllm_root}/third_party/libzmq")
  if(EXISTS "${xllm_root}/.git")
    set(submodule git -C "${xllm_root}" submodule)
    execute_process(COMMAND ${submodule} status -- third_party/libzmq
                    OUTPUT_VARIABLE status COMMAND_ERROR_IS_FATAL ANY)
    if(status MATCHES "^-")
      execute_process(COMMAND ${submodule} update --init --checkout -- third_party/libzmq
                      COMMAND_ERROR_IS_FATAL ANY)
    elseif(NOT status MATCHES "^ ")
      message(FATAL_ERROR "Align third_party/libzmq with the xLLM gitlink before building.")
    endif()
  endif()
  if(NOT EXISTS "${source_dir}/CMakeLists.txt")
    message(FATAL_ERROR "Missing ${source_dir}. Initialize the libzmq submodule, "
                        "provide an offline ZeroMQ library or set XLLM_ENABLE_ZMQ=OFF.")
  endif()

  # libzmq 4.3.5 uses pre-3.0 CMake policies. Keep its options local so
  # sibling libraries retain their own shared-library and test settings.
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
  set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
  set(CMAKE_POLICY_DEFAULT_CMP0126 NEW)
  set(BUILD_STATIC ON)
  set(BUILD_SHARED OFF)
  set(BUILD_TESTS OFF)
  set(ZMQ_BUILD_TESTS OFF)
  set(WITH_PERF_TOOL OFF)
  set(WITH_DOCS OFF)
  set(WITH_LIBBSD OFF)
  set(WITH_LIBSODIUM OFF)
  set(ENABLE_CURVE OFF)
  set(ENABLE_DRAFTS OFF)
  set(ENABLE_WS OFF)
  set(ENABLE_CPACK OFF)
  set(ENABLE_CLANG OFF)
  add_subdirectory("${source_dir}" "${CMAKE_CURRENT_BINARY_DIR}/third_party/libzmq"
                   EXCLUDE_FROM_ALL)
  add_library(xllm::zmq ALIAS libzmq-static)
endfunction()
