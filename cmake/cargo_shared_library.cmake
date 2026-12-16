include("${CMAKE_CURRENT_LIST_DIR}/cargo_common.cmake")

# inspired by https://github.com/abseil/abseil-cpp
# cc_library()
# CMake function to imitate Bazel's cc_library rule.
function(cargo_shared_library)
  _xllm_define_cargo_library(SHARED ${ARGN})
endfunction()
