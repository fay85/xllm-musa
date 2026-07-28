include(cc_test)

add_subdirectory(moe)
add_subdirectory(xattention)

cc_test(
  NAME
    activation_test
  SRCS
    activation_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)

option(XLLM_ENABLE_BLOCK_COPY_TEST
       "Build and register the expensive CUDA block_copy_test"
       OFF)

if(XLLM_ENABLE_BLOCK_COPY_TEST)
  cc_test(
    NAME
      block_copy_test
    SRCS
      block_copy_test.cpp
    DEPS
      :cuda_kernels
      torch
      GTest::gtest_main
      glog::glog
  )
endif()

cc_test(
  NAME
    fused_qknorm_rope_test
  SRCS
    fused_qknorm_rope_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
)

cc_test(
  NAME
    fused_gdn_decode_test
  SRCS
    fused_gdn_decode_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)

cc_test(
  NAME
    deepseek_v4_paged_attention_decode_test
  SRCS
    deepseek_v4_paged_attention_decode_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)

if(XLLM_TORCH_MUSA)
  # The standalone test embeds Python only to obtain correctly keyed
  # PrivateUse1 tensors from torch_musa; product kernels do not depend on this.
  target_link_libraries(deepseek_v4_paged_attention_decode_test PRIVATE
    musa_python
    torch_python
  )
endif()

cc_test(
  NAME
    deepseek_v4_paged_compressed_attention_decode_test
  SRCS
    deepseek_v4_paged_compressed_attention_decode_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)

cc_test(
  NAME
    deepseek_v4_cache_ops_test
  SRCS
    deepseek_v4_cache_ops_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)

if(XLLM_TORCH_MUSA)
  # Standalone tests must import torch_musa before creating PrivateUse1
  # tensors; linking the Python bridge mirrors the paged-attention gtest.
  target_link_libraries(deepseek_v4_cache_ops_test PRIVATE
    musa_python
    torch_python
  )
  # torch_musa's Python bridge carries a transitive `-ltorch_python` entry,
  # while the Torch package in this container exposes the library below
  # `${TORCH_INSTALL_PREFIX}/lib` but does not add that directory to the
  # standalone test link search path.  Keep the fix scoped to the MUSA test;
  # CUDA/NPU builds retain their existing dependency graph.
  target_link_directories(deepseek_v4_cache_ops_test PRIVATE
    "${TORCH_INSTALL_PREFIX}/lib"
  )
endif()

cc_test(
  NAME
    deepseek_v4_flashmla_cache_layout_test
  SRCS
    deepseek_v4_flashmla_cache_layout_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)

cc_test(
  NAME
    scatter_by_slot_test
  SRCS
    scatter_by_slot_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)

cc_test(
  NAME
    cutlass_scaled_mm_test
  SRCS
    cutlass_scaled_mm_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)
target_link_libraries(cutlass_scaled_mm_test PRIVATE brpc)

cc_test(
  NAME
    fp8_quant_test
  SRCS
    fp8_quant_test.cpp
  DEPS
    :cuda_kernels
    torch
    GTest::gtest_main
    glog::glog
)
target_link_libraries(fp8_quant_test PRIVATE brpc)
