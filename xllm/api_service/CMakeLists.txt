include(cc_library)

# Standalone JSON preprocessors shared with xllm-service. Keep this target free
# of engine config/runtime dependencies (such as :config or :master).
cc_library(
  NAME
    chat_json_parser
  HDRS
    chat_json_parser.h
    serving_mode.h
  SRCS
    chat_json_parser.cpp
  DEPS
    glog::glog
    nlohmann_json::nlohmann_json
    proto::xllm_proto
)

cc_library(
  NAME
    api_service
  HDRS
    api_service.h
    api_service_impl.h
    call.h
    http_auth.h
    http_request_body.h
    public_error.h
    request_id.h
    request_admission.h
    completion_json_parser.h
    completion_service_impl.h
    chat_service_impl.h
    anthropic_service_impl.h
    anthropic_stream_utils.h
    sample_service_impl.h
    embedding_service_impl.h
    encoder_service_impl.h
    audio_generation_service_impl.h
    image_generation_service_impl.h
    text_generation_service_impl.h
    video_generation_service_impl.h
    rerank_service_impl.h
    qwen3_rerank_service_impl.h
    non_stream_call.h
    multipart_parser.h
    service_impl_factory.h
    stream_call.h
    models_service_impl.h
    per_request_metrics.h
    stream_output_parser.h
    stream_tool_args.h
    tool_parser_request_params.h
    mm_service_utils.h
    speech_to_text_service_impl.h
    embedding_output_builder.h
    utils.h
  SRCS
    api_service.cpp
    completion_json_parser.cpp
    service_impl_factory.cpp
    call.cpp
    request_id.cpp
    request_admission.cpp
    rpc_request_metrics.cpp
    completion_service_impl.cpp
    chat_service_impl.cpp
    anthropic_service_impl.cpp
    anthropic_stream_utils.cpp
    sample_service_impl.cpp
    embedding_service_impl.cpp
    encoder_service_impl.cpp
    audio_generation_service_impl.cpp
    image_generation_service_impl.cpp
    text_generation_service_impl.cpp
    video_generation_service_impl.cpp
    models_service_impl.cpp
    per_request_metrics.cpp
    rerank_service_impl.cpp
    multipart_parser.cpp
    speech_to_text_service_impl.cpp
    stream_output_parser.cpp
    qwen3_rerank_service_impl.cpp
    embedding_output_builder.cpp
    mm_service_utils.cpp
  DEPS
    :chat_json_parser
    :multimodal_preprocess_service
    :master
    :runtime
    :request
    :request_timing
    :observability
    :config
    :chat_template
    :chat_template_base
    :util
    :multimodal
    :lora
    glog::glog
    proto::xllm_proto
    absl::flat_hash_set
    absl::random_random
    absl::hash
    :function_call
    :reasoning
    torch
    $<$<BOOL:${USE_NPU}>:torch_npu>
)

cc_library(
  NAME multimodal_preprocess_service
  HDRS multimodal_preprocess_service_impl.h
  SRCS multimodal_preprocess_service_impl.cpp
  DEPS :processors :multimodal proto::xllm_proto brpc
)

# The API/master archive cycle reaches batch before the DiT output callbacks
# can be resolved in request. Rescan the complete cycle for both serving and
# request-factory tests.
find_package(OpenSSL REQUIRED)
target_link_libraries(api_service PRIVATE OpenSSL::Crypto)
set_property(TARGET api_service PROPERTY LINK_INTERFACE_MULTIPLICITY 5)
