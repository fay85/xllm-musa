include_guard(GLOBAL)
include(CMakeParseArguments)

function(_xllm_normalize_cargo_path raw_path out_var)
  string(STRIP "${raw_path}" _p)
  if(_p STREQUAL "")
    set(${out_var} "" PARENT_SCOPE)
    return()
  endif()
  if(_p MATCHES "^~(/|$)")
    if(DEFINED ENV{HOME} AND NOT "$ENV{HOME}" STREQUAL "")
      string(REGEX REPLACE "^~" "$ENV{HOME}" _p "${_p}")
    else()
      set(${out_var} "" PARENT_SCOPE)
      return()
    endif()
  endif()
  get_filename_component(_p "${_p}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
  set(${out_var} "${_p}" PARENT_SCOPE)
endfunction()

function(_xllm_resolve_cargo_target_dir lib_name out_var)
  # Persist CARGO_TARGET_DIR per crate under XLLM_CARGO_TARGET_DIR or XLLM_CACHE_ROOT
  # so clean CI workspaces reuse compiled Rust dependencies across runs without
  # intra-build lock contention.
  set(_target_dir "${CMAKE_CURRENT_BINARY_DIR}")
  set(_cache_candidate "")
  if(DEFINED ENV{XLLM_CARGO_TARGET_DIR})
    string(STRIP "$ENV{XLLM_CARGO_TARGET_DIR}" _env_override)
    string(TOLOWER "${_env_override}" _env_lower)
    if(NOT _env_lower MATCHES "^(|0|false|no|none|off)$")
      _xllm_normalize_cargo_path("${_env_override}" _norm_root)
      if(NOT _norm_root STREQUAL "")
        set(_cache_candidate "${_norm_root}/${lib_name}")
      endif()
    endif()
  elseif(DEFINED ENV{XLLM_CACHE_ROOT} AND NOT "$ENV{XLLM_CACHE_ROOT}" STREQUAL "")
    _xllm_normalize_cargo_path("$ENV{XLLM_CACHE_ROOT}" _norm_root)
    if(NOT _norm_root STREQUAL "")
      set(_cache_candidate "${_norm_root}/cargo_target/${lib_name}")
    endif()
  endif()

  if(NOT _cache_candidate STREQUAL "")
    execute_process(
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${_cache_candidate}"
      RESULT_VARIABLE _mkdir_rc
      ERROR_QUIET
    )
    if(_mkdir_rc EQUAL 0)
      string(MD5 _probe_hash "${CMAKE_CURRENT_BINARY_DIR}")
      string(RANDOM LENGTH 8 _probe_rand)
      set(_probe_file "${_cache_candidate}/.xllm_cargo_write_probe_${_probe_hash}_${_probe_rand}")
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E touch "${_probe_file}"
        RESULT_VARIABLE _touch_rc
        ERROR_QUIET
      )
      if(_touch_rc EQUAL 0)
        file(REMOVE "${_probe_file}")
        set(_target_dir "${_cache_candidate}")
      else()
        message(WARNING "Cargo cache dir ${_cache_candidate} is not writable; using ${CMAKE_CURRENT_BINARY_DIR}")
      endif()
    else()
      message(WARNING "Failed to create Cargo cache dir ${_cache_candidate}; using ${CMAKE_CURRENT_BINARY_DIR}")
    endif()
  endif()

  set(${out_var} "${_target_dir}" PARENT_SCOPE)
endfunction()

function(_xllm_define_cargo_library lib_type)
  cmake_parse_arguments(
    CARGO # prefix
    "" # options
    "NAME" # one value args
    "HDRS" # multi value args
    ${ARGN}
  )

  string(REPLACE "-" "_" LIB_NAME ${CARGO_NAME})

  # figure out the target triple
  if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
      set(LIB_TARGET "x86_64-pc-windows-msvc")
    else()
      set(LIB_TARGET "i686-pc-windows-msvc")
    endif()
  elseif(ANDROID)
    if(ANDROID_SYSROOT_ABI STREQUAL "x86")
      set(LIB_TARGET "i686-linux-android")
    elseif(ANDROID_SYSROOT_ABI STREQUAL "x86_64")
      set(LIB_TARGET "x86_64-linux-android")
    elseif(ANDROID_SYSROOT_ABI STREQUAL "arm")
      set(LIB_TARGET "arm-linux-androideabi")
    elseif(ANDROID_SYSROOT_ABI STREQUAL "arm64")
      set(LIB_TARGET "aarch64-linux-android")
    endif()
  elseif(IOS)
    set(LIB_TARGET "universal")
  elseif(CMAKE_SYSTEM_NAME STREQUAL Darwin)
    set(LIB_TARGET "x86_64-apple-darwin")
  else()
    if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
      set(LIB_TARGET "aarch64-unknown-linux-gnu")
    elseif(CMAKE_SIZEOF_VOID_P EQUAL 8)
      set(LIB_TARGET "x86_64-unknown-linux-gnu")
    else()
      set(LIB_TARGET "i686-unknown-linux-gnu")
    endif()
  endif()

  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(LIB_BUILD_TYPE "debug")
  else()
    set(LIB_BUILD_TYPE "release")
  endif()

  if(IOS)
    set(CARGO_ARGS "lipo")
  else()
    set(CARGO_ARGS "build")
    list(APPEND CARGO_ARGS "--target" ${LIB_TARGET})
  endif()

  if(${LIB_BUILD_TYPE} STREQUAL "release")
    list(APPEND CARGO_ARGS "--release")
  endif()

  file(GLOB_RECURSE LIB_SOURCES "*.rs")

  _xllm_resolve_cargo_target_dir("${LIB_NAME}" _CARGO_TARGET_DIR)
  set(CARGO_ENV_COMMAND ${CMAKE_COMMAND} -E env "CARGO_TARGET_DIR=${_CARGO_TARGET_DIR}")

  if(lib_type STREQUAL "STATIC")
    set(_CARGO_ARTIFACT_NAME
      "${CMAKE_STATIC_LIBRARY_PREFIX}${LIB_NAME}${CMAKE_STATIC_LIBRARY_SUFFIX}")
  elseif(lib_type STREQUAL "SHARED")
    set(_CARGO_ARTIFACT_NAME
      "${CMAKE_SHARED_LIBRARY_PREFIX}${LIB_NAME}${CMAKE_SHARED_LIBRARY_SUFFIX}")
  else()
    message(FATAL_ERROR "Unsupported cargo library type: ${lib_type}")
  endif()

  set(_CARGO_LIB_SUBDIR "${LIB_TARGET}/${LIB_BUILD_TYPE}")
  set(_CARGO_BUILT_LIB "${_CARGO_TARGET_DIR}/${_CARGO_LIB_SUBDIR}/${_CARGO_ARTIFACT_NAME}")
  set(LIB_FILE
    "${CMAKE_CURRENT_BINARY_DIR}/${_CARGO_LIB_SUBDIR}/${_CARGO_ARTIFACT_NAME}")

  message(STATUS "running: ${CARGO_ENV_COMMAND} ${CARGO_EXECUTABLE} ARGS ${CARGO_ARGS}")

  set(_CARGO_DEPENDS ${LIB_SOURCES})
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml")
    list(APPEND _CARGO_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml")
  endif()
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
    list(APPEND _CARGO_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
  endif()

  if("${_CARGO_TARGET_DIR}" STREQUAL "${CMAKE_CURRENT_BINARY_DIR}")
    add_custom_command(
      OUTPUT ${LIB_FILE}
      COMMAND ${CARGO_ENV_COMMAND} ${CARGO_EXECUTABLE} ARGS ${CARGO_ARGS}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      DEPENDS ${_CARGO_DEPENDS}
      COMMENT "Building cargo library ${LIB_FILE}"
    )
  else()
    string(REPLACE ";" "," _CARGO_ARGS_CSV "${CARGO_ARGS}")
    add_custom_command(
      OUTPUT ${LIB_FILE}
      COMMAND "${CMAKE_COMMAND}"
        "-DCARGO_EXECUTABLE=${CARGO_EXECUTABLE}"
        "-DCARGO_TARGET_DIR=${_CARGO_TARGET_DIR}"
        "-DCARGO_WORKING_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
        "-DCARGO_BUILT_LIB=${_CARGO_BUILT_LIB}"
        "-DOUTPUT_LIB=${LIB_FILE}"
        "-DCARGO_ARGS_CSV=${_CARGO_ARGS_CSV}"
        -P "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cargo_build_and_copy.cmake"
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      DEPENDS ${_CARGO_DEPENDS}
      COMMENT "Building cargo library ${LIB_FILE} (cached target dir: ${_CARGO_TARGET_DIR})"
      VERBATIM
    )
  endif()
  add_custom_target(${CARGO_NAME}_target ALL DEPENDS ${LIB_FILE})

  add_library(${CARGO_NAME} ${lib_type} IMPORTED GLOBAL)
  add_dependencies(${CARGO_NAME} ${CARGO_NAME}_target)
  if(lib_type STREQUAL "STATIC")
    set_target_properties(${CARGO_NAME} PROPERTIES
      IMPORTED_LOCATION ${LIB_FILE}
    )
    target_sources(${CARGO_NAME} INTERFACE ${CARGO_HDRS})
  else()
    set_target_properties(${CARGO_NAME} PROPERTIES
      IMPORTED_LOCATION ${LIB_FILE}
      INTERFACE_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}
      IMPORTED_NO_SONAME TRUE
    )
  endif()
endfunction()
