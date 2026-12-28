include(cc_library)

cc_library(
  NAME
    xllm_ops
  HDRS
    xllm_ops_api.h
    ../utils.h
  SRCS
    replace_token.cpp
    xvae.cpp
    rejection_sample.cpp
    dsa_kv_offloading.cpp
    kda_replayssm.cpp
    laser_attention.cpp
    mega_moe_ec.cpp
    top_k_top_p.cpp
    quant_matmul.cpp
    quantize.cpp
    quant_dynamic.cpp
    dequant_swiglu_quant.cpp
    dequant_situ_quant.cpp
    compressor.cpp
    hc_post.cpp
    quant_lightning_indexer.cpp
    lightning_indexer.cpp
    key_pool.cpp
    pool_key_indexer.cpp
    hc_pre_inv_rms.cpp
    hc_pre_sinkhorn.cpp
    hc_pre.cpp
    quant_lightning_indexer_metadata.cpp
    quant_lightning_indexer_v2_metadata.cpp
    quant_lightning_indexer_v2.cpp
    sparse_attn_sharedkv_metadata.cpp
    npu_inplace_partial_rotary_mul.cpp
    scatter_nd_update.cpp
    reshape_and_cache_a5.cpp
    moe_gating_top_k_hash.cpp
    sparse_attn_sharedkv.cpp
    smla_va.cpp
    x_flash_attention.cpp
    sparse_flash_attention_lse.cpp
    mla_preprocess.cpp
    ../utils.cpp
    beam_search.cpp
    npu_mega_chunk_gdn.cpp
    npu_mega_gdn_prefill.cpp
    mega_gdn_inproj_nd_decode.cpp
    npu_mega_gdn_decode.cpp
    npu_sigmoid_mul.cpp
    npu_mega_gdn_mtp_decode.cpp
    layer_norm_fwd.cpp
    grouped_matmul_weight_nz_qwen.cpp
    gamma_add_rms_norm.cpp
    rms_norm_cast.cpp
    engram_int8_lookup_cpu.cpp
  INCLUDES
    ${PROJECT_SOURCE_DIR}/third_party/xllm_ops/build/autogen
  DEPS
    atb
    Python::Python
    torch_npu
    gflags::gflags
    nlohmann_json::nlohmann_json
    opapi
    ${NPU_RUNTIME_SO}
    spdlog::spdlog
)

# Only a matching fused OPP exports the HCCL window layout.
cmake_path(CONVERT "$ENV{ASCEND_CUSTOM_OPP_PATH}" TO_CMAKE_PATH_LIST ec_vendors)
find_path(ec_headers mega_moe_ec_window.h
  PATHS ${ec_vendors} "$ENV{ASCEND_OPP_PATH}/vendors/custom_xllm_math"
  PATH_SUFFIXES op_api/include/aclnnop NO_DEFAULT_PATH NO_CACHE)
if(ec_headers)
  set_source_files_properties(mega_moe_ec.cpp PROPERTIES
    COMPILE_DEFINITIONS XLLM_ENABLE_MEGA_MOE_EC
    COMPILE_OPTIONS "-isystem;${ec_headers}")
  target_link_libraries(xllm_ops PUBLIC hccl hcomm)
endif()
