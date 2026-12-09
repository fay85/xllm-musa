include(cc_library)

# MUSA kernel build - uses FlashInfer/Mate path with mcc_wrapper
include_directories(${CMAKE_CURRENT_LIST_DIR})
include_directories(${CMAKE_CURRENT_LIST_DIR}/../cuda)
include_directories(${CMAKE_CURRENT_LIST_DIR}/../cuda/moe)

set(_TORCH_MUSA_KERNEL_HDRS
  musa_ops_api.h
  dit_rope.h
  dit_smallm_bf16_gemm.h
  dit_fp8_mutlass_gemm.h
  dit_fp8.h
  dit_adaln_fused.h
  dit_vae.h
  skinny_gemm.cuh
  mrope.h
  musa_kernel_utils.h
  musa_fp8_quant_utils.cuh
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
  attention_prefill.cpp
  gdn_decode.cu
  gdn_prefill.cpp
  causal_conv1d.cu
  gemma_norm.cu
  activation.cu
  custom_all_reduce_ops.cu
  rope.cu
  dit_rope.cu
  dit_smallm_bf16_gemm.cu
  dit_fp8_mutlass_gemm.cu
  dit_fp8.cu
  dit_fp8_gemm.cpp
  dit_adaln_fused.cu
  dit_vae.cu
  mrope.cu
  gdn_state_commit.cu
  gdn_int8_checkpoint.cu
  ../cuda/block_copy.cu
  ../cuda/norm.cu
  ../cuda/reshape_paged_cache.cu
  ../cuda/moe/moe_fused_topk.cu
  random_sample.cpp
  rejection_sample.cu
  replace_token.cu
  fused_qknorm_rope.cu
  # Native block-wise FP8 GEMM (mate/muDNN groupwise)
  fp8_block_gemm.cpp
  # Mate masked grouped GEMM used by the Qwen3.5 routed experts.
  musa_moe_gemm.cpp
  # MP31 AOT fused-MoE decode dataflow.
  musa_fused_moe_aot.cpp
  # Graph-safe expert histogram/prefix/placement used by Qwen3.5 routing.
  ../cuda/moe/moe_compute_index.cu
  ../cuda/moe/moe_combine.cu
  # MUSA-only indexed combine for expert-major GEMM output.
  moe_combine_indexed.cu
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
  dit_fp8.cu
  dit_rope.cu
  dit_adaln_fused.cu
  dit_vae.cu
  PROPERTIES
    COMPILE_OPTIONS "-ffast-math"
)


# Portable MUTLASS/MATE discovery & build rules for dit_smallm_bf16_gemm.cu
set(XLLM_MUTLASS_INCLUDE_DIR "" CACHE PATH "Path to MUTLASS include dir (containing mutlass/mutlass.h)")
set(XLLM_MATE_INCLUDE_DIR "" CACHE PATH "Path to MATE include dir (containing mate/common/mma_mp31_sqmma.hpp)")

if(DEFINED ENV{MATE_HOME} AND NOT "$ENV{MATE_HOME}" STREQUAL "")
  if(NOT XLLM_MUTLASS_INCLUDE_DIR AND EXISTS "$ENV{MATE_HOME}/data/mutlass/include/mutlass/mutlass.h")
    set(XLLM_MUTLASS_INCLUDE_DIR "$ENV{MATE_HOME}/data/mutlass/include")
  endif()
  if(NOT XLLM_MATE_INCLUDE_DIR AND EXISTS "$ENV{MATE_HOME}/data/include/mate/common/mma_mp31_sqmma.hpp")
    set(XLLM_MATE_INCLUDE_DIR "$ENV{MATE_HOME}/data/include")
  endif()
endif()

if(NOT XLLM_MUTLASS_INCLUDE_DIR OR NOT XLLM_MATE_INCLUDE_DIR)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  set(_XLLM_PY_BIN "${Python3_EXECUTABLE}")
  if(NOT _XLLM_PY_BIN)
    find_program(_XLLM_PY_BIN NAMES python3 python)
  endif()
  if(_XLLM_PY_BIN)
    execute_process(
      COMMAND "${_XLLM_PY_BIN}" -c
        "import os, mate; d=os.path.join(os.path.dirname(mate.__file__),'data'); print(os.path.join(d,'mutlass','include')); print(os.path.join(d,'include'))"
      OUTPUT_VARIABLE _XLLM_MATE_DIRS
      RESULT_VARIABLE _XLLM_MATE_RC
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
    if(_XLLM_MATE_RC EQUAL 0 AND _XLLM_MATE_DIRS)
      string(REPLACE "\n" ";" _XLLM_MATE_LIST "${_XLLM_MATE_DIRS}")
      list(LENGTH _XLLM_MATE_LIST _XLLM_MATE_LEN)
      if(_XLLM_MATE_LEN GREATER_EQUAL 2)
        list(GET _XLLM_MATE_LIST 0 _XLLM_PY_MUTLASS)
        list(GET _XLLM_MATE_LIST 1 _XLLM_PY_MATE)
        if(NOT XLLM_MUTLASS_INCLUDE_DIR AND EXISTS "${_XLLM_PY_MUTLASS}/mutlass/mutlass.h")
          set(XLLM_MUTLASS_INCLUDE_DIR "${_XLLM_PY_MUTLASS}")
        endif()
        if(NOT XLLM_MATE_INCLUDE_DIR AND EXISTS "${_XLLM_PY_MATE}/mate/common/mma_mp31_sqmma.hpp")
          set(XLLM_MATE_INCLUDE_DIR "${_XLLM_PY_MATE}")
        endif()
      endif()
    endif()
  endif()
endif()

if(EXISTS "${XLLM_MUTLASS_INCLUDE_DIR}/mutlass/mutlass.h" AND
   EXISTS "${XLLM_MATE_INCLUDE_DIR}/mate/common/mma_mp31_sqmma.hpp")
  message(STATUS "xLLM Small-M BF16 GEMM: MUTLASS enabled (${XLLM_MUTLASS_INCLUDE_DIR})")
  set_source_files_properties(
    dit_smallm_bf16_gemm.cu
    dit_fp8_mutlass_gemm.cu
    PROPERTIES
      COMPILE_DEFINITIONS "XLLM_HAS_MUTLASS=1"
      INCLUDE_DIRECTORIES "${XLLM_MUTLASS_INCLUDE_DIR};${XLLM_MATE_INCLUDE_DIR}"
      COMPILE_OPTIONS
        "-Od3;-fno-strict-aliasing;-fno-signed-zeros;-mllvm;-mtgpu-load-cluster-mutation=1;-mllvm;--num-dwords-of-load-in-mutation=64"
  )
else()
  message(STATUS "xLLM Small-M BF16 GEMM: MUTLASS headers not found; compiling fallback stub.")
endif()

cc_library(
  NAME
    cuda_kernels
  HDRS
    ${_TORCH_MUSA_KERNEL_HDRS}
  SRCS
    ${_TORCH_MUSA_KERNEL_SRCS}
  COPTS
    ${_XLLM_MUSIFY_COPTS}
  DEPS
    tvm_ffi
    torch
    :util
    :platform
    musa
    musart
)

# The custom all-reduce registration lives in this library. parallel_state
# calls it, and this directory is configured after parallel_state.
if(TARGET parallel_state)
  target_link_libraries(parallel_state PUBLIC cuda_kernels)
endif()
