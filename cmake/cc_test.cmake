include(CMakeParseArguments)

# inspired by https://github.com/abseil/abseil-cpp
# cc_test()
# CMake function to imitate Bazel's cc_test rule.
#
# Parameters:
# NAME: name of target (see Usage below)
# SRCS: List of source files for the binary
# DEPS: List of other libraries to be linked in to the binary targets
# COPTS: List of private compile options
# LINKOPTS: List of link options
# ARGS: Command line arguments to test case
# ENVIRONMENT: Environment entries applied to each registered case
# RUN_SERIAL: Prevent each case from overlapping other CTest cases
# NPU_EXCLUSIVE: Prevent NPU cases from overlapping other NPU tests via CTest
#                RESOURCE_GROUPS while allowing CPU_ONLY tests to run in parallel
# COST: Optional CTest LPT scheduling weight (higher values start earlier)
# GTEST_SUITE: Register a whole suite as one CTest entry, retaining GTest XML
# GROUPED: Register non-death cases as one CTest entry via grouped_gtest.py,
#          automatically isolating *DeathTest and EXPECT/ASSERT_{DEATH,DEBUG_DEATH,EXIT} cases
# ISOLATE_CASES: Additional GTest filter patterns to isolate when GROUPED is set
# SHARDS: Optional GTest shard count (>1) for large GROUPED targets
#
# Usage:
# cc_library(
#   NAME
#     awesome
#   HDRS
#     "a.h"
#   SRCS
#     "a.cc"
# )
#
# cc_test(
#   NAME
#     awesome_test
#   SRCS
#     "awesome_test.cc"
#   DEPS
#     :awesome
#     GTest::gmock
# )
#
function(cc_test)
  if(NOT BUILD_TESTING)
    return()
  endif()

  cmake_parse_arguments(
    CC_TEST # prefix
    "CPU_ONLY;RUN_SERIAL;NPU_EXCLUSIVE;GROUPED" # options
    "NAME;GTEST_SUITE;TIMEOUT;SHARDS;COST" # one value args
    "SRCS;COPTS;LINKOPTS;DEPS;INCLUDES;ARGS;DATA;ENVIRONMENT;ISOLATE_CASES" # multi value args
    ${ARGN}
  )

  if(CC_TEST_RUN_SERIAL AND CC_TEST_NPU_EXCLUSIVE)
    message(FATAL_ERROR
      "cc_test(${CC_TEST_NAME}) cannot combine RUN_SERIAL and NPU_EXCLUSIVE")
  endif()
  if(CC_TEST_CPU_ONLY AND CC_TEST_NPU_EXCLUSIVE)
    message(FATAL_ERROR
      "cc_test(${CC_TEST_NAME}) cannot combine CPU_ONLY and NPU_EXCLUSIVE")
  endif()
  if(DEFINED CC_TEST_COST AND NOT "${CC_TEST_COST}" MATCHES "^-?[0-9]+(\\.[0-9]+)?$")
    message(FATAL_ERROR
      "cc_test(${CC_TEST_NAME}) COST must be a number, got '${CC_TEST_COST}'")
  endif()
  if(CC_TEST_GROUPED AND CC_TEST_GTEST_SUITE)
    message(FATAL_ERROR
      "cc_test(${CC_TEST_NAME}) cannot combine GROUPED and GTEST_SUITE")
  endif()
  if(CC_TEST_ISOLATE_CASES AND NOT CC_TEST_GROUPED)
    message(FATAL_ERROR
      "cc_test(${CC_TEST_NAME}) ISOLATE_CASES requires GROUPED")
  endif()
  if(DEFINED CC_TEST_SHARDS)
    if(NOT CC_TEST_GROUPED)
      message(FATAL_ERROR
        "cc_test(${CC_TEST_NAME}) SHARDS requires GROUPED")
    endif()
    if(NOT "${CC_TEST_SHARDS}" MATCHES "^[1-9][0-9]*$")
      message(FATAL_ERROR
        "cc_test(${CC_TEST_NAME}) SHARDS must be a positive integer")
    endif()
  endif()

  # place test data in build directory
  if(CC_TEST_DATA)
    foreach(data ${CC_TEST_DATA})
      configure_file(${data} ${CMAKE_CURRENT_BINARY_DIR}/${data} COPYONLY)
    endforeach()
  endif()

  set(_CC_TEST_SRCS "")
  set(_CC_TEST_INCLUDE_DIRS ${CC_TEST_INCLUDES})
  list(APPEND _CC_TEST_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR})

  # xllm test sources live under tests and often include private headers
  # from the mirrored production source directory.
  if(DEFINED XLLM_TESTS_DIR)
    list(APPEND _CC_TEST_INCLUDE_DIRS
      ${PROJECT_SOURCE_DIR}/xllm
      ${XLLM_TESTS_DIR}
      ${XLLM_TESTS_DIR}/core
    )
  endif()

  foreach(src IN LISTS CC_TEST_SRCS)
    if(IS_ABSOLUTE "${src}")
      list(APPEND _CC_TEST_SRCS "${src}")
      get_filename_component(src_dir "${src}" DIRECTORY)
      list(APPEND _CC_TEST_INCLUDE_DIRS "${src_dir}")
      continue()
    endif()

    set(src_path "${CMAKE_CURRENT_SOURCE_DIR}/${src}")
    if(EXISTS "${src_path}")
      list(APPEND _CC_TEST_SRCS "${src}")
      get_filename_component(src_dir "${src_path}" DIRECTORY)
      list(APPEND _CC_TEST_INCLUDE_DIRS "${src_dir}")
      if(DEFINED XLLM_TESTS_DIR)
        file(RELATIVE_PATH xllm_test_src_dir "${XLLM_TESTS_DIR}" "${src_dir}")
        if(NOT xllm_test_src_dir MATCHES "^\\.\\.")
          list(APPEND _CC_TEST_INCLUDE_DIRS
            "${PROJECT_SOURCE_DIR}/xllm/${xllm_test_src_dir}"
          )
        endif()
      endif()
      continue()
    endif()

    list(APPEND _CC_TEST_SRCS "${src}")
  endforeach()

  list(REMOVE_DUPLICATES _CC_TEST_INCLUDE_DIRS)

  add_executable(${CC_TEST_NAME})
  target_sources(${CC_TEST_NAME} PRIVATE ${_CC_TEST_SRCS})
  target_include_directories(${CC_TEST_NAME}
    PUBLIC 
      "$<BUILD_INTERFACE:${COMMON_INCLUDE_DIRS}>" 
      ${_CC_TEST_INCLUDE_DIRS}
  )

  target_compile_options(${CC_TEST_NAME}
    PRIVATE ${CC_TEST_COPTS}
  )

  target_link_libraries(${CC_TEST_NAME}
    PUBLIC ${CC_TEST_DEPS}
    PRIVATE ${CC_TEST_LINKOPTS}
  )

  if(USE_NPU AND NOT CC_TEST_CPU_ONLY)
    target_sources(${CC_TEST_NAME} PRIVATE
      "${PROJECT_SOURCE_DIR}/tests/npu_test_environment.cpp"
    )
    set(COMMON_LIBS ascendcl Python::Python torch_npu torch_python)
    target_link_libraries(${CC_TEST_NAME} PRIVATE ${COMMON_LIBS})
  endif()

  add_dependencies(all_tests ${CC_TEST_NAME})

  if(CC_TEST_GTEST_SUITE)
    set(_cc_test_${CC_TEST_NAME}_tests ${CC_TEST_GTEST_SUITE})
    add_test(NAME ${CC_TEST_GTEST_SUITE}
      COMMAND "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/build_support/grouped_gtest.py"
        --binary "$<TARGET_FILE:${CC_TEST_NAME}>"
        --suite "${CC_TEST_GTEST_SUITE}"
        --output-root "${CMAKE_BINARY_DIR}/Testing/GTest"
        -- ${CC_TEST_ARGS})
    set_tests_properties(${CC_TEST_GTEST_SUITE} PROPERTIES
      WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
      SKIP_RETURN_CODE 77)
  elseif(CC_TEST_GROUPED)
    set(_cc_test_scan_contents "")
    foreach(source IN LISTS _CC_TEST_SRCS)
      get_filename_component(source_path "${source}" ABSOLUTE
        BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_path}")
      file(READ "${source_path}" source_contents)
      string(APPEND _cc_test_scan_contents "${source_contents}\n")
    endforeach()
    set(_cc_test_isolated_cases "")
    set(_cc_test_active_cases 0)
    set(_cc_test_auto_isolated_cases 0)
    if(_cc_test_scan_contents MATCHES "DeathTest|(EXPECT|ASSERT)_(DEATH|DEBUG_DEATH|EXIT)")
      string(REPLACE "\r\n" "\n" _cc_test_code "${_cc_test_scan_contents}")
      string(REGEX REPLACE "(^|\n)[ \t]*//[^\n]*" "\\1" _cc_test_code "${_cc_test_code}")
      string(REGEX REPLACE
        "(TYPED_TEST_P|TYPED_TEST|TEST_F|TEST_P|TEST)[\r\n\t ]*\\([\r\n\t ]*([A-Za-z0-9_]+)[\r\n\t ]*,[\r\n\t ]*([A-Za-z0-9_]+)[\r\n\t ]*\\)"
        "\\1(\\2, \\3)" _cc_test_code "${_cc_test_code}")
      string(REGEX MATCHALL
        "(^|\n)[ \t]*(TYPED_TEST_P|TYPED_TEST|TEST_F|TEST_P|TEST)\\(([A-Za-z0-9_]+), ([A-Za-z0-9_]+)\\)"
        _cc_test_decls "${_cc_test_code}")
      list(LENGTH _cc_test_decls _cc_test_decl_count)
      if(_cc_test_decl_count GREATER 0)
        list(GET _cc_test_decls 0 _cc_test_first_decl)
        string(FIND "${_cc_test_code}" "${_cc_test_first_decl}" _cc_test_start_pos)
        string(SUBSTRING "${_cc_test_code}" ${_cc_test_start_pos} -1 _cc_test_rem)
        math(EXPR _cc_test_last_idx "${_cc_test_decl_count} - 1")
        foreach(_cc_test_idx RANGE 0 ${_cc_test_last_idx})
          list(GET _cc_test_decls ${_cc_test_idx} _cc_test_decl)
          string(LENGTH "${_cc_test_decl}" _cc_test_decl_len)
          string(SUBSTRING "${_cc_test_rem}" ${_cc_test_decl_len} -1 _cc_test_after_decl)
          if(_cc_test_idx LESS _cc_test_last_idx)
            math(EXPR _cc_test_next_idx "${_cc_test_idx} + 1")
            list(GET _cc_test_decls ${_cc_test_next_idx} _cc_test_next_decl)
            string(FIND "${_cc_test_after_decl}" "${_cc_test_next_decl}" _cc_test_body_len)
            string(SUBSTRING "${_cc_test_after_decl}" 0 ${_cc_test_body_len} _cc_test_body)
            string(SUBSTRING "${_cc_test_after_decl}" ${_cc_test_body_len} -1 _cc_test_rem)
          else()
            set(_cc_test_body "${_cc_test_after_decl}")
          endif()
          string(REGEX MATCH
            "(TYPED_TEST_P|TYPED_TEST|TEST_F|TEST_P|TEST)\\(([A-Za-z0-9_]+), ([A-Za-z0-9_]+)\\)"
            _cc_test_unused "${_cc_test_decl}")
          set(_cc_test_macro "${CMAKE_MATCH_1}")
          set(_cc_test_suite "${CMAKE_MATCH_2}")
          set(_cc_test_case "${CMAKE_MATCH_3}")
          if(_cc_test_suite MATCHES "^DISABLED_" OR _cc_test_case MATCHES "^DISABLED_")
            continue()
          endif()
          math(EXPR _cc_test_active_cases "${_cc_test_active_cases} + 1")
          if(_cc_test_suite MATCHES "DeathTest"
             OR _cc_test_body MATCHES "(EXPECT|ASSERT)_(DEATH(_IF_SUPPORTED)?|DEBUG_DEATH|EXIT)[\r\n\t ]*\\(")
            if(_cc_test_macro STREQUAL "TEST_P")
              set(_cc_test_pat "*/${_cc_test_suite}.${_cc_test_case}/*")
            elseif(_cc_test_macro STREQUAL "TYPED_TEST")
              set(_cc_test_pat "${_cc_test_suite}/*.${_cc_test_case}")
            elseif(_cc_test_macro STREQUAL "TYPED_TEST_P")
              set(_cc_test_pat "*/${_cc_test_suite}/*.${_cc_test_case}")
            else()
              set(_cc_test_pat "${_cc_test_suite}.${_cc_test_case}")
            endif()
            list(APPEND _cc_test_isolated_cases "${_cc_test_pat}")
            math(EXPR _cc_test_auto_isolated_cases "${_cc_test_auto_isolated_cases} + 1")
          endif()
        endforeach()
      endif()
    endif()
    if(CC_TEST_ISOLATE_CASES)
      list(APPEND _cc_test_isolated_cases ${CC_TEST_ISOLATE_CASES})
    endif()
    if(_cc_test_isolated_cases)
      list(REMOVE_DUPLICATES _cc_test_isolated_cases)
    endif()
    set(_cc_test_${CC_TEST_NAME}_tests "")
    foreach(_cc_test_iso_case IN LISTS _cc_test_isolated_cases)
      add_test(NAME "${_cc_test_iso_case}"
        COMMAND "$<TARGET_FILE:${CC_TEST_NAME}>" "--gtest_filter=${_cc_test_iso_case}" ${CC_TEST_ARGS})
      set_tests_properties("${_cc_test_iso_case}" PROPERTIES
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
      list(APPEND _cc_test_${CC_TEST_NAME}_tests "${_cc_test_iso_case}")
    endforeach()
    if(NOT (_cc_test_active_cases GREATER 0
            AND _cc_test_auto_isolated_cases EQUAL _cc_test_active_cases))
      set(_cc_test_num_shards 1)
      if(DEFINED CC_TEST_SHARDS AND CC_TEST_SHARDS GREATER 1)
        set(_cc_test_num_shards ${CC_TEST_SHARDS})
      endif()
      math(EXPR _cc_test_last_shard "${_cc_test_num_shards} - 1")
      foreach(_cc_test_shard RANGE 0 ${_cc_test_last_shard})
        if(_cc_test_num_shards GREATER 1)
          set(_cc_test_entry_name "${CC_TEST_NAME}_shard_${_cc_test_shard}")
        else()
          set(_cc_test_entry_name "${CC_TEST_NAME}")
        endif()
        set(_cc_test_grouped_cmd
          "${Python_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/build_support/grouped_gtest.py"
          --binary "$<TARGET_FILE:${CC_TEST_NAME}>"
          --name "${_cc_test_entry_name}"
          --output-root "${CMAKE_BINARY_DIR}/Testing/GTest"
        )
        if(_cc_test_isolated_cases)
          string(JOIN ":" _cc_test_exclude_filter ${_cc_test_isolated_cases})
          list(APPEND _cc_test_grouped_cmd --exclude "${_cc_test_exclude_filter}")
        endif()
        list(APPEND _cc_test_grouped_cmd -- ${CC_TEST_ARGS})
        add_test(NAME "${_cc_test_entry_name}" COMMAND ${_cc_test_grouped_cmd})
        set_tests_properties("${_cc_test_entry_name}" PROPERTIES
          WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
          SKIP_RETURN_CODE 77)
        if(_cc_test_num_shards GREATER 1)
          set_property(TEST "${_cc_test_entry_name}" APPEND PROPERTY ENVIRONMENT
            "GTEST_TOTAL_SHARDS=${_cc_test_num_shards}"
            "GTEST_SHARD_INDEX=${_cc_test_shard}")
        endif()
        list(APPEND _cc_test_${CC_TEST_NAME}_tests "${_cc_test_entry_name}")
      endforeach()
    endif()
  else()
    set(_cc_test_scan_contents "")
    foreach(source IN LISTS _CC_TEST_SRCS)
      get_filename_component(source_path "${source}" ABSOLUTE
        BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_path}")
      file(READ "${source_path}" source_contents)
      string(APPEND _cc_test_scan_contents "${source_contents}\n")
    endforeach()
    # Keep source-line boundaries for modern GoogleTest discovery. Normalize
    # only multiline macro declarations for older CMake versions.
    string(REGEX REPLACE
      "(TYPED_TEST_P|TYPED_TEST|TEST_F|TEST_P|TEST)[\r\n\t ]*\\([\r\n\t ]*([A-Za-z0-9_]+)[\r\n\t ]*,[\r\n\t ]*([A-Za-z0-9_]+)[\r\n\t ]*\\)"
      "\\1(\\2, \\3)" _cc_test_scan_contents "${_cc_test_scan_contents}")
    set(_cc_test_scan_file "${CMAKE_CURRENT_BINARY_DIR}/${CC_TEST_NAME}_gtest_scan.txt")
    file(WRITE "${_cc_test_scan_file}" "${_cc_test_scan_contents}")
    gtest_add_tests(
      TARGET ${CC_TEST_NAME}
      SOURCES "${_cc_test_scan_file}"
      SKIP_DEPENDENCY
      EXTRA_ARGS ${CC_TEST_ARGS}
      TEST_LIST _cc_test_${CC_TEST_NAME}_tests
    )
  endif()

  if(CC_TEST_CPU_ONLY)
    set_tests_properties(${_cc_test_${CC_TEST_NAME}_tests}
      PROPERTIES LABELS cpu)
  endif()

  if(CC_TEST_ENVIRONMENT)
    set_property(TEST ${_cc_test_${CC_TEST_NAME}_tests}
      APPEND PROPERTY ENVIRONMENT ${CC_TEST_ENVIRONMENT})
  endif()
  set_property(TEST ${_cc_test_${CC_TEST_NAME}_tests}
    APPEND PROPERTY LABELS "target:${CC_TEST_NAME}")

  if(_cc_test_${CC_TEST_NAME}_tests)
    if(CC_TEST_RUN_SERIAL)
      set_tests_properties(${_cc_test_${CC_TEST_NAME}_tests}
        PROPERTIES RUN_SERIAL TRUE)
    elseif(CC_TEST_NPU_EXCLUSIVE)
      if(USE_NPU AND XLLM_ENABLE_NPU_RESOURCE_GROUPS)
        if(DEFINED XLLM_NPU_CTEST_SLOTS AND NOT "${XLLM_NPU_CTEST_SLOTS}" STREQUAL "")
          if(NOT "${XLLM_NPU_CTEST_SLOTS}" MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR
              "XLLM_NPU_CTEST_SLOTS must be a positive integer, got '${XLLM_NPU_CTEST_SLOTS}'")
          endif()
          set(_cc_test_npu_slots "${XLLM_NPU_CTEST_SLOTS}")
        else()
          set(_cc_test_npu_slots 48)
        endif()
        set_tests_properties(${_cc_test_${CC_TEST_NAME}_tests}
          PROPERTIES RESOURCE_GROUPS "npu_slot:${_cc_test_npu_slots}")
      else()
        set_tests_properties(${_cc_test_${CC_TEST_NAME}_tests}
          PROPERTIES RUN_SERIAL TRUE)
      endif()
    elseif(USE_NPU AND XLLM_ENABLE_NPU_RESOURCE_GROUPS AND NOT CC_TEST_CPU_ONLY)
      set_tests_properties(${_cc_test_${CC_TEST_NAME}_tests}
        PROPERTIES RESOURCE_GROUPS "npu_slot:1")
    endif()
  endif()

  if(NOT DEFINED CC_TEST_COST AND _cc_test_${CC_TEST_NAME}_tests)
    if(CC_TEST_NPU_EXCLUSIVE)
      set(CC_TEST_COST 300)
    elseif(NOT CC_TEST_CPU_ONLY AND CC_TEST_GROUPED)
      set(CC_TEST_COST 30)
    elseif(NOT CC_TEST_CPU_ONLY)
      set(CC_TEST_COST 15)
    elseif(CC_TEST_GROUPED)
      set(CC_TEST_COST 5)
    endif()
  endif()
  if(DEFINED CC_TEST_COST AND _cc_test_${CC_TEST_NAME}_tests)
    set_tests_properties(${_cc_test_${CC_TEST_NAME}_tests}
      PROPERTIES COST ${CC_TEST_COST})
  endif()

  # A hung case otherwise stalls the whole parallel batch until CTest's 1500s
  # default, which can outlast the CI job budget.  Fail it early instead so the
  # log names the culprit.
  #
  # Two carve-outs: a grouped GTEST_SUITE registers every case as one CTest
  # entry, so a default would become a shared budget for a whole multi-device
  # suite -- those keep the CTest default.  And an explicit TIMEOUT 0 means
  # "no timeout" in CTest, so it must pass through rather than be defaulted.
  if(NOT DEFINED CC_TEST_TIMEOUT AND NOT CC_TEST_GTEST_SUITE)
    set(CC_TEST_TIMEOUT 300)
  endif()
  if(CC_TEST_TIMEOUT AND _cc_test_${CC_TEST_NAME}_tests)
    set_tests_properties(${_cc_test_${CC_TEST_NAME}_tests}
      PROPERTIES TIMEOUT ${CC_TEST_TIMEOUT})
  endif()
endfunction()
