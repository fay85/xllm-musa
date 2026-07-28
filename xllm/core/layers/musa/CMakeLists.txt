include(cc_library)

if(XLLM_TORCH_MUSA AND NOT USE_MUSA)
  cc_library(
    NAME
      deepseek_v4_musa_layers
    HDRS
      deepseek_v4_attention.h
      $<$<BOOL:${XLLM_ENABLE_MUSA_DEEP_EP}>:deepseek_v4_deep_ep.h>
      deepseek_v4_gate.h
      deepseek_v4_moe.h
    SRCS
      deepseek_v4_attention.cpp
      $<$<BOOL:${XLLM_ENABLE_MUSA_DEEP_EP}>:deepseek_v4_deep_ep.cpp>
      deepseek_v4_gate.cpp
      deepseek_v4_moe.cpp
    DEPS
      :common_layers
      :kv_cache
      :state_dict
      :model
      :parallel_state
      :kernels
      $<$<BOOL:${XLLM_ENABLE_MUSA_DEEP_EP}>:${CMAKE_DL_LIBS}>
      torch
  )
  if(XLLM_ENABLE_MUSA_DEEP_EP)
    add_dependencies(deepseek_v4_musa_layers xllm_musa_deep_ep_plugin)
    target_compile_definitions(deepseek_v4_musa_layers
                               PRIVATE XLLM_MUSA_DEEP_EP=1)
    target_include_directories(deepseek_v4_musa_layers
                               PRIVATE "${XLLM_MUSA_DEEP_EP_INCLUDE_DIR}")
  endif()
  return()
endif()

cc_library(
  NAME
    musa_layers
  HDRS
    ../cuda/flashinfer_workspace.h
    musa_layer_base.h
    musa_qwen3_decoder_layer_impl.h
    musa_lm_head_impl.h
    attention.h
    musa_mlp.h 
  SRCS
    ../cuda/flashinfer_workspace.cpp
    musa_qwen3_decoder_layer_impl.cpp
    musa_lm_head_impl.cpp
    attention.cpp
    musa_mlp.cpp
  DEPS
    "-Wl,--whole-archive"
    "-Wl,--no-whole-archive"
    kv_cache
    state_dict
    model
    common
    torch
    torch_musa
    MTTOplib
)
