include(cc_library)

include(GNUInstallDirs)

include(ProcessorCount)
ProcessorCount(_MUSA_AOT_DEFAULT_JOBS)
if(DEFINED ENV{MAX_JOBS})
  set(_MUSA_AOT_DEFAULT_JOBS "$ENV{MAX_JOBS}")
elseif(NOT _MUSA_AOT_DEFAULT_JOBS)
  set(_MUSA_AOT_DEFAULT_JOBS 1)
endif()
set(XLLM_MUSA_AOT_JOBS "${_MUSA_AOT_DEFAULT_JOBS}" CACHE STRING "Parallel jobs for MATE operator AOT")
if(NOT XLLM_MUSA_AOT_JOBS MATCHES "^[1-9][0-9]*$")
  message(FATAL_ERROR "XLLM_MUSA_AOT_JOBS must be a positive integer")
endif()
if(NOT XLLM_MUSA_OPS_OUTPUT_DIRECTORY)
  message(FATAL_ERROR "XLLM_MUSA_OPS_OUTPUT_DIRECTORY must be set by the runtime target")
endif()
set(_MUSA_OPS_INCLUDE_ROOT "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_MUSA_OPS_HEADER "${_MUSA_OPS_INCLUDE_ROOT}/core/kernels/musa/musa_aot_config.h")
set(_MUSA_OPS_STAMP "${CMAKE_CURRENT_BINARY_DIR}/aot/bundle.stamp")
set(_MUSA_OPS_DEPFILE "${CMAKE_CURRENT_BINARY_DIR}/aot/bundle.d")
set(_MUSA_OPS_ENV "${CMAKE_CURRENT_BINARY_DIR}/aot/build_environment.txt")
set(_MUSA_OPS_ENV_CONTENT "")
foreach(_env_name MATE_MUSA_ARCH_LIST MUSA_HOME MUSA_LIBDEVICE_PATH
    MUSA_REPLACE_IR TRITON_KERNEL_OVERRIDE TILELANG_REPLACE_MUSAC
    MATE_EXTRA_CFLAGS MATE_EXTRA_MUSAFLAGS MATE_EXTRA_LDFLAGS
    TILELANG_MCC_EXTRA_ARGS TILELANG_OPT_LEVEL ENABLE_MUSA_MMA DISABLE_SQMMA
    TRITON_DISABLE_LINE_INFO MUSA_ENABLE_LLC_OPT)
  string(APPEND _MUSA_OPS_ENV_CONTENT "${_env_name}=$ENV{${_env_name}}\n")
endforeach()
file(GENERATE OUTPUT "${_MUSA_OPS_ENV}" CONTENT "${_MUSA_OPS_ENV_CONTENT}")
option(
  XLLM_MUSA_EXTERNAL_OPS
  "Use external prebuilt FLASHINFER_OPS_PATH ops and generate header-only musa_aot_config.h"
  ON)
set(_MUSA_AOT_EXTRA_ARGS "")
if(XLLM_MUSA_EXTERNAL_OPS)
  list(APPEND _MUSA_AOT_EXTRA_ARGS --header-only)
endif()
# The depfile records toolchain/package inputs and bundle assets. Build flags
# are configure-time inputs, like the host/device compiler configuration.
add_custom_command(OUTPUT "${_MUSA_OPS_STAMP}"
  COMMAND "${CMAKE_COMMAND}" -E env "CXX=${CMAKE_CXX_COMPILER}"
    "${Python_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/build.py"
    --output-dir "${XLLM_MUSA_OPS_OUTPUT_DIRECTORY}"
    --build-dir "${CMAKE_CURRENT_BINARY_DIR}/aot"
    --header "${_MUSA_OPS_HEADER}"
    --jobs "${XLLM_MUSA_AOT_JOBS}"
    --stamp "${_MUSA_OPS_STAMP}"
    --depfile "${_MUSA_OPS_DEPFILE}"
    ${_MUSA_AOT_EXTRA_ARGS}
  BYPRODUCTS "${_MUSA_OPS_HEADER}"
  DEPFILE "${_MUSA_OPS_DEPFILE}"
  DEPENDS build.py aot_config.py aot_bundle.py triton_kernel/fused_moe.py
    "${_MUSA_OPS_ENV}"
  COMMENT "Build and verify the versioned MUSA attention, GDN and MoE bundle"
  VERBATIM)
add_custom_target(musa_aot_ops DEPENDS "${_MUSA_OPS_STAMP}")

add_custom_target(musa_aot_ops_check
  COMMAND "${CMAKE_COMMAND}" -E env "CXX=${CMAKE_CXX_COMPILER}"
    "${Python_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/build.py"
    --output-dir "${XLLM_MUSA_OPS_OUTPUT_DIRECTORY}"
    --build-dir "${CMAKE_CURRENT_BINARY_DIR}/aot"
    --header "${_MUSA_OPS_HEADER}"
    --check-only
  COMMENT "Verify the existing MUSA operator bundle without building"
  VERBATIM)
if(BUILD_TESTING)
  add_test(NAME musa_aot_ops_check COMMAND "${CMAKE_COMMAND}" -E env
    "CXX=${CMAKE_CXX_COMPILER}" "${Python_EXECUTABLE}" -B
    "${CMAKE_CURRENT_SOURCE_DIR}/build.py"
    --output-dir "${XLLM_MUSA_OPS_OUTPUT_DIRECTORY}"
    --build-dir "${CMAKE_CURRENT_BINARY_DIR}/aot"
    --header "${_MUSA_OPS_HEADER}" --check-only)
  set_tests_properties(musa_aot_ops_check PROPERTIES LABELS cpu RUN_SERIAL TRUE)
endif()

add_library(xllm_musa_ops INTERFACE)
add_library(xllm::musa_ops ALIAS xllm_musa_ops)
add_dependencies(xllm_musa_ops musa_aot_ops)
target_include_directories(xllm_musa_ops INTERFACE "${_MUSA_OPS_INCLUDE_ROOT}")
# Native installs keep libraries in libdir; wheels keep the bundle adjacent.
set(_MUSA_RUNTIME_INSTALL_DIR "${CMAKE_INSTALL_FULL_BINDIR}")
if(GENERATE_SO)
  set(_MUSA_RUNTIME_INSTALL_DIR "${CMAKE_INSTALL_FULL_LIBDIR}")
endif()
file(RELATIVE_PATH _MUSA_OPS_INSTALL_RELATIVE_DIR
  "${_MUSA_RUNTIME_INSTALL_DIR}" "${CMAKE_INSTALL_FULL_LIBDIR}/musa_ops")
target_compile_definitions(xllm_musa_ops INTERFACE
  "XLLM_MUSA_INSTALL_OPS_RELATIVE_DIR=\"${_MUSA_OPS_INSTALL_RELATIVE_DIR}\"")

install(DIRECTORY "${XLLM_MUSA_OPS_OUTPUT_DIRECTORY}/"
  DESTINATION "${CMAKE_INSTALL_LIBDIR}/musa_ops"
  COMPONENT musa_ops
  PATTERN ".build.lock" EXCLUDE
  PATTERN "*.tmp" EXCLUDE)

# Host FFI bridges and native MUSA kernels.
include_directories(${CMAKE_CURRENT_LIST_DIR})
include_directories(${CMAKE_CURRENT_LIST_DIR}/deepseek_v41)
include_directories(${CMAKE_CURRENT_LIST_DIR}/../cuda)
include_directories(${CMAKE_CURRENT_LIST_DIR}/../cuda/moe)

set(_TORCH_MUSA_KERNEL_HDRS
  musa_ops_api.h
  musa_ops_library.h
  skinny_gemm.cuh
  mrope.h
  musa_kernel_utils.h
  musa_fp8_quant_utils.cuh
  musa_aot_kernel.h
  deepseek_v41/deepseek_v41_attention_quant.h
  deepseek_v41/deepseek_v41_swa_decode_read.h
  deepseek_v41/deepseek_v41_decoder_graph_inputs.h
  deepseek_v41/deepseek_v41_engram_gate.h
  deepseek_v41/deepseek_v41_engram_gather.h
  deepseek_v41/deepseek_v41_engram_hash.h
  deepseek_v41/deepseek_v41_pair_pool.h
  deepseek_v41/deepseek_v41_prefix_restore.h
  deepseek_v41/deepseek_v41_dense_block32.h
  deepseek_v41/deepseek_v41_indexer_score.h
  deepseek_v41/deepseek_v41_mhc_prenorm.h
  deepseek_v41/deepseek_v41_sparse_attention.h
  deepseek_v41/deepseek_v41_w4a8.h
  deepseek_v41/deepseek_v41_fp4_accum.cuh
  deepseek_v41/v13_musa_kernels.h
  deepseek_v4_dsa_rope.h
  deepseek_v4_fp8_roundtrip.h
  deepseek_v4_indexer_metadata.h
  musa_tvmffi_stream.h
  gdn_ops.h
  gdn_int8_checkpoint.h
  llm_decode_metadata_update.h
  attention_runner.h
  global_capture_instance.h
  piecewise_graphs.h
  ${CMAKE_CURRENT_LIST_DIR}/../cuda/moe/moe_topk.cuh
  ${CMAKE_CURRENT_LIST_DIR}/../cuda/moe/moe_topk_sigmoid_kernels.cuh
  ${CMAKE_CURRENT_LIST_DIR}/../cuda/moe/moe_topk_softmax_kernels.cuh
)

set(_TORCH_MUSA_KERNEL_SRCS
  attention_decode.cpp
  gdn_decode.cu
  gdn_prefill.cpp
  causal_conv1d.cu
  gemma_norm.cu
  activation.cu
  custom_all_reduce_ops.cu
  rope.cu
  mrope.cu
  gdn_state_commit.cu
  gdn_int8_checkpoint.cu
  ../cuda/block_copy.cu
  ../cuda/reshape_paged_cache.cu
  musa_ops_library.cpp
  ../cuda/moe/moe_fused_topk.cu
  random_sample.cpp
  rejection_sample.cu
  replace_token.cu
  fused_qknorm_rope.cu
  # Block-wise FP8 GEMM through the source-built MATE BMM operator.
  fp8_block_gemm.cpp
  musa_moe_gemm.cpp
  musa_fused_moe_aot.cpp
  moe_align.cu
  moe_combine_indexed.cu
  ../cuda/moe/moe_compute_index.cu
  ../cuda/moe/moe_combine.cu
  # Fused per-token-group FP8 activation quant (MUSA-native intrinsics)
  fp8_act_quant.cu
  # Unscaled BF16 projection-view to contiguous FP8 query in one launch.
  fp8_query_cast.cu
  # BF16 GEMM for small-row, small-column projections
  skinny_gemm.cu
  # Block-scaled FP8 GEMM for at most 8 rows on MP31
  fp8_skinny_gemm.cu
  # Exact re-scoring of the best logits of an approximate LM head
  logits_rescore.cu
  # MTP greedy acceptance, next-draft inputs and draft paged-KV metadata
  mtp_draft_metadata.cu
  # Multi-block argmax over large logit rows
  row_argmax.cu
  # Mate FFI helpers
  musa_tvmffi_stream.cpp
  llm_decode_metadata_update.cu
  # Piecewise prefill graph capture and replay runners
  attention_runner.cpp
  global_capture_instance.cpp
  piecewise_graphs.cpp
  deepseek_v4_sp_pad.cu
  deepseek_v4_hc_pre.cu
  deepseek_v4_hc_head.cu
  deepseek_v4_wo_a_m1.cu
  deepseek_v4_compress_c4_prepare.cu
  deepseek_v4_rope_hadamard.cu
  deepseek_v4_q_rmsnorm_rope.cu
  deepseek_v4_mega_moe_pre_dispatch.cu
  deepseek_v4_masked_swiglu_quant.cu
  deepseek_v4_fp8_moe_metadata.cu
  deepseek_v4_gate_bf16_fp32.cpp
  deepseek_v4_masked_fp8_moe_gemm.cpp
  deepseek_v4_fp8_moe_gemv.cu
  deepseek_v4_dsa_rope.cu
  deepseek_v4_gate_gemv.cu
  deepseek_v4_gate_topk.cu
  deepseek_v41/deepseek_v41_gate_topk.cu
  deepseek_v41/deepseek_v41_engram_gate.cu
  deepseek_v41/deepseek_v41_attention_quant.cu
  deepseek_v41/deepseek_v41_swa_decode_read.cu
  deepseek_v41/deepseek_v41_decoder_graph_inputs.cu
  deepseek_v41/deepseek_v41_fp4.cu
  deepseek_v41/deepseek_v41_fp4_mate.cu
  deepseek_v41/deepseek_v41_fp4_mate_gemm.cpp
  deepseek_v41/deepseek_v41_megamhc.cpp
  deepseek_v41/deepseek_v41_partition_gemm.cpp
  deepseek_v41/deepseek_v41_w4a8.cu
  deepseek_v41/deepseek_v41_w4a8_gemm.cpp
  deepseek_v41/deepseek_v41_mhc_prenorm.cpp
  deepseek_v41/deepseek_v41_mhc_prenorm_reduce.cu
  musa_aot_kernel.cpp
  deepseek_v41/deepseek_v41_dense_block32.cpp
  deepseek_v41/deepseek_v41_indexer_score.cpp
  deepseek_v41/deepseek_v41_indexer_topk.cu
  deepseek_v41/deepseek_v41_engram_gather.cpp
  deepseek_v41/deepseek_v41_engram_hash.cpp
  deepseek_v41/deepseek_v41_pair_pool.cu
  deepseek_v41/deepseek_v41_prefix_restore.cu
  deepseek_v41/deepseek_v41_sparse_attention.cpp
  deepseek_v41/deepseek_v41_decode_moe.cu
  deepseek_v41/v13_musa_kernels.cu
  deepseek_v4_shared_expert_gate.cu
  deepseek_v4_fp8_roundtrip.cu
  deepseek_v4_dsa_cache_ops.cu
  deepseek_v4_indexer_metadata.cu
  deepseek_v4_compress_batch.cu
  deepseek_v4_mate_partition_metadata.cu
  deepseek_v4_dsa_attention.cu
)

set(_DSV4_ROLE_KERNEL_SOURCES
  deepseek_v4_dsa_attention.cu
  deepseek_v4_fp8_moe_metadata.cu
)
set(_DSV4_ROLE_KERNEL_MANIFEST "role=${XLLM_DSV4_PD_ROLE}\n")
foreach(_DSV4_SOURCE IN LISTS _DSV4_ROLE_KERNEL_SOURCES)
  if(XLLM_DSV4_PD_ROLE STREQUAL "decode")
    list(REMOVE_ITEM _TORCH_MUSA_KERNEL_SRCS "${_DSV4_SOURCE}")
    set(_DSV4_ROLE_SOURCE
        "${CMAKE_SOURCE_DIR}/tools/pd_guard_20261006/decode_overlay/xllm/core/kernels/musa/${_DSV4_SOURCE}")
    list(APPEND _TORCH_MUSA_KERNEL_SRCS "${_DSV4_ROLE_SOURCE}")
  else()
    set(_DSV4_ROLE_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/${_DSV4_SOURCE}")
  endif()
  file(SHA256 "${_DSV4_ROLE_SOURCE}" _DSV4_SOURCE_SHA256)
  string(APPEND _DSV4_ROLE_KERNEL_MANIFEST
         "source=${_DSV4_ROLE_SOURCE} sha256=${_DSV4_SOURCE_SHA256}\n")
endforeach()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/dsv4_pd_kernel_selection.txt"
     "${_DSV4_ROLE_KERNEL_MANIFEST}")


# Enable fast-math for fp8_act_quant.cu only, without changing
# floating-point flags for the other kernels in this library.
set_source_files_properties(
  fp8_act_quant.cu
  PROPERTIES
    COMPILE_OPTIONS "-ffast-math"
)

cc_library(
  NAME
    cuda_kernels
  HDRS
    ${_TORCH_MUSA_KERNEL_HDRS}
  SRCS
    ${_TORCH_MUSA_KERNEL_SRCS}
  DEPS
    tvm_ffi
    OpenSSL::Crypto
    torch
    :util
    :platform
    musa
    musart
    xllm_musa_ops
)

# The custom all-reduce registration lives in this library. parallel_state
# calls it, and this directory is configured after parallel_state.
if(TARGET parallel_state)
  target_link_libraries(parallel_state PUBLIC cuda_kernels)
endif()

# Host-side FFI bridges stay on C++; only .cu kernels use the MUSA compiler.
target_include_directories(cuda_kernels BEFORE PRIVATE
  "$<TARGET_PROPERTY:xllm_musa_ops,INTERFACE_INCLUDE_DIRECTORIES>")
target_compile_options(cuda_kernels PRIVATE
  "$<$<COMPILE_LANGUAGE:CUDA>:${_XLLM_MUSIFY_COPTS}>")
