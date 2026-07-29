include(cc_test)

cc_test(
  NAME
    moe_fused_topk_test
  SRCS
    moe_topk_test.cu
  DEPS
    :cuda_kernels
    GTest::gtest_main
)

if(XLLM_TORCH_MUSA)
  # Standalone tests must import torch_musa before creating PrivateUse1
  # tensors. Keep the Python bridge scoped to this MUSA-only gtest.
  target_link_libraries(moe_fused_topk_test PRIVATE
    musa_python
    torch_python
  )
  target_link_directories(moe_fused_topk_test PRIVATE
    "${TORCH_INSTALL_PREFIX}/lib"
  )
endif()
