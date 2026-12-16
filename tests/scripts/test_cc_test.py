import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(shutil.which("cmake") and shutil.which("ctest"), "CMake and CTest are required")
class CpuOnlyTestRegistrationTest(unittest.TestCase):
    def test_multiline_cases_are_registered_and_refreshed_after_source_changes(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            test_source = source / "multiline_test.cpp"
            declarations = """#define TEST(...)
#define TEST_F(...)
#define TEST_P(...)
#define TYPED_TEST(...)
#define TYPED_TEST_P(...)
TEST(
    MultilineSuite,
    Basic)
TEST_F(MultilineFixture,
       Fixture)
TEST_P(MultilineParam,
       Parameter)
TYPED_TEST(MultilineTyped,
           Typed)
TYPED_TEST_P(MultilineTypedParam,
             TypedParameter)
TEST(DisabledSuite,
     DISABLED_Basic)
int main() { return 0; }
"""
            test_source.write_bytes(declarations.replace("\n", "\r\n").replace("    ", "\t").encode())
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(multiline_test_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
include(cc_test)
set(BUILD_TESTING ON)
add_custom_target(all_tests)
cc_test(NAME multiline_test CPU_ONLY RUN_SERIAL SRCS multiline_test.cpp ENVIRONMENT "EXAMPLE=value")
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            expected = {
                "MultilineSuite.Basic",
                "MultilineFixture.Fixture",
                "*/MultilineParam.Parameter/*",
                "MultilineTyped/*.Typed",
                "*/MultilineTypedParam/*.TypedParameter",
                "DisabledSuite.Basic",
            }
            for updated in (False, True):
                with self.subTest(updated=updated):
                    if updated:
                        with test_source.open("a") as output:
                            output.write("TEST(MultilineSuite,\n     AddedAfterConfigure)\n")
                        expected.add("MultilineSuite.AddedAfterConfigure")
                        subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True, text=True)
                    result = subprocess.run(
                        ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    tests = {test["name"]: test for test in json.loads(result.stdout)["tests"]}
                    self.assertEqual(set(tests), expected)
                    for name, test in tests.items():
                        properties = {item["name"]: item["value"] for item in test["properties"]}
                        self.assertEqual(properties["LABELS"], ["cpu", "target:multiline_test"])
                        self.assertEqual(properties["ENVIRONMENT"], ["EXAMPLE=value"])
                        self.assertTrue(properties["RUN_SERIAL"])
                        self.assertEqual(properties.get("DISABLED", False), name == "DisabledSuite.Basic")

    def test_cpu_only_preserves_cases_without_npu_bootstrap(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            (source / "tests").mkdir()
            (source / "tests/npu_test_environment.cpp").touch()
            (source / "cpu_test.cpp").write_text("TEST(CpuSuite, Basic) {}\n")
            (source / "npu_test.cpp").write_text("TEST(NpuSuite, Basic) {}\n")
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(cc_test_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
include(cc_test)
set(BUILD_TESTING ON)
set(USE_NPU ON)
add_custom_target(all_tests)
add_library(Python::Python INTERFACE IMPORTED)
cc_test(NAME cpu_test CPU_ONLY SRCS cpu_test.cpp ENVIRONMENT "EXAMPLE=value")
cc_test(NAME npu_test SRCS npu_test.cpp)
foreach(target cpu_test npu_test)
  get_target_property(sources ${{target}} SOURCES)
  get_target_property(libraries ${{target}} LINK_LIBRARIES)
  file(WRITE "${{CMAKE_BINARY_DIR}}/${{target}}.sources" "${{sources}}")
  file(WRITE "${{CMAKE_BINARY_DIR}}/${{target}}.libraries" "${{libraries}}")
endforeach()
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            self.assertNotIn("npu_test_environment.cpp", (build / "cpu_test.sources").read_text())
            self.assertIn("npu_test_environment.cpp", (build / "npu_test.sources").read_text())
            cpu_libraries = (build / "cpu_test.libraries").read_text()
            npu_libraries = (build / "npu_test.libraries").read_text()
            for library in ("ascendcl", "Python::Python", "torch_npu", "torch_python"):
                self.assertNotIn(library, cpu_libraries)
                self.assertIn(library, npu_libraries)
            result = subprocess.run(
                ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
                check=True,
                capture_output=True,
                text=True,
            )
            tests = {test["name"]: test for test in json.loads(result.stdout)["tests"]}
            self.assertEqual(set(tests), {"CpuSuite.Basic", "NpuSuite.Basic"})
            properties = {item["name"]: item["value"] for item in tests["CpuSuite.Basic"]["properties"]}
            self.assertEqual(properties["LABELS"], ["cpu", "target:cpu_test"])
            self.assertEqual(properties["ENVIRONMENT"], ["EXAMPLE=value"])

    def test_target_selection_preserves_runtime_environment_and_serial_policy(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            (source / "oracle.cpp").write_text(
                "#include <cstdlib>\n#include <cstring>\n"
                "#define TEST(...)\nTEST(OracleSuite, Environment)\n"
                'int main() { const char* value = std::getenv("ORACLE_THREADS"); '
                'return value && std::strcmp(value, "1") == 0 ? 0 : 1; }\n'
            )
            (source / "unrelated.cpp").write_text(
                "#define TEST(...)\nTEST(OtherSuite, MustNotRun)\nint main() { return 1; }\n"
            )
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(test_runtime_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
include(cc_test)
set(BUILD_TESTING ON)
add_custom_target(all_tests)
cc_test(NAME oracle_test CPU_ONLY RUN_SERIAL SRCS oracle.cpp ENVIRONMENT "ORACLE_THREADS=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
cc_test(NAME oracle_test_extra SRCS unrelated.cpp)
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True, text=True)
            result = subprocess.run(
                ["ctest", "--test-dir", str(build), "-L", "^target:oracle_test$", "--no-tests=error", "-V"],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("100% tests passed, 0 tests failed out of 1", result.stdout)
            result = subprocess.run(
                ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
                check=True,
                capture_output=True,
                text=True,
            )
            tests = {test["name"]: test for test in json.loads(result.stdout)["tests"]}
            properties = {item["name"]: item["value"] for item in tests["OracleSuite.Environment"]["properties"]}
            self.assertEqual(properties["ENVIRONMENT"], ["ORACLE_THREADS=1", "OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1"])
            self.assertEqual(properties["LABELS"], ["cpu", "target:oracle_test"])
            self.assertTrue(properties["RUN_SERIAL"])
            missing = subprocess.run(
                ["ctest", "--test-dir", str(build), "-L", "^target:missing$", "--no-tests=error"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(missing.returncode, 0)

    def test_kpool_cases_have_automatic_runtime_requirements(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(kpool_runtime_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
set(BUILD_TESTING ON)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${{CMAKE_BINARY_DIR}}/package/xllm")
add_custom_target(all_tests)
add_library(GTest::gtest_main INTERFACE IMPORTED)
add_library(glog::glog INTERFACE IMPORTED)
add_subdirectory("{repo_root / "tests/core/kernels/mlu/kpool"}" kpool)
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            result = subprocess.run(
                ["ctest", "--test-dir", str(build), "-L", "^target:kpool_kernel_test$", "--show-only=json-v1"],
                check=True,
                capture_output=True,
                text=True,
            )
            tests = json.loads(result.stdout)["tests"]
            self.assertGreater(len(tests), 4)
            for test in tests:
                with self.subTest(test=test["name"]):
                    properties = {item["name"]: item["value"] for item in test["properties"]}
                    self.assertTrue(properties["RUN_SERIAL"])
                    self.assertIn("OMP_NUM_THREADS=1", properties["ENVIRONMENT"])
                    self.assertIn("MKL_NUM_THREADS=1", properties["ENVIRONMENT"])
                    self.assertTrue(properties["ENVIRONMENT"][0].startswith(f"PYTHONPATH={build}/package:"))

    def test_text_processing_targets_do_not_bootstrap_npu(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        targets = (
            "partial_json_parser_test",
            "qwen25_detector_test",
            "qwen3_coder_detector_test",
            "kimik2_detector_test",
            "deepseekv3_detector_test",
            "glm45_detector_test",
            "glm47_detector_test",
            "deepseekv32_detector_test",
            "chat_template_test",
            "jinja_chat_template_test",
            "deepseek_v32_cpp_template_test",
            "deepseek_v4_cpp_template_test",
            "fast_tokenizer_test",
            "rwkv_tokenizer_test",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            (source / "tests").mkdir()
            (source / "tests/npu_test_environment.cpp").touch()
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(text_processing_test_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
set(BUILD_TESTING ON)
set(USE_NPU ON)
set(XLLM_TESTS_DIR "{repo_root / "tests"}")
add_custom_target(all_tests)
foreach(dependency GTest::gtest GTest::gtest_main glog::glog nlohmann_json::nlohmann_json Python::Python)
  add_library(${{dependency}} INTERFACE IMPORTED)
endforeach()
add_subdirectory("{repo_root / "tests/function_call"}" function_call)
add_subdirectory("{repo_root / "tests/core/framework/chat_template"}" chat_template)
add_subdirectory("{repo_root / "tests/core/framework/tokenizer"}" tokenizer)
foreach(target {" ".join(targets)})
  get_target_property(sources ${{target}} SOURCES)
  file(WRITE "${{CMAKE_BINARY_DIR}}/${{target}}.sources" "${{sources}}")
endforeach()
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            for target in targets:
                with self.subTest(target=target):
                    self.assertNotIn("npu_test_environment.cpp", (build / f"{target}.sources").read_text())
            result = subprocess.run(
                ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
                check=True,
                capture_output=True,
                text=True,
            )
            tests = json.loads(result.stdout)["tests"]
            self.assertTrue(tests)
            for test in tests:
                with self.subTest(test=test["name"]):
                    properties = {item["name"]: item["value"] for item in test["properties"]}
                    self.assertIn("cpu", properties.get("LABELS", []))

    def test_cpu_indices_preserve_serial_rules_and_other_npu_targets(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        cpu_target = "qwen3_5_gated_delta_net_indices_test"
        cpu_layer_targets = (
            "npu_attention_test",
            "deepseek_v4_eplb_load_utils_test",
            "deepseek_v4_eplb_test",
            "npu_deepseek_v4_indexer_test",
        )
        npu_targets = ("npu_linear_w8a8_dynamic_test",)
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            (source / "tests").mkdir()
            (source / "tests/npu_test_environment.cpp").touch()
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(indices_test_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
set(BUILD_TESTING ON)
set(USE_NPU ON)
set(XLLM_TESTS_DIR "{repo_root / "tests"}")
add_custom_target(all_tests)
foreach(dependency GTest::gtest_main glog::glog Python::Python)
  add_library(${{dependency}} INTERFACE IMPORTED)
endforeach()
add_subdirectory("{repo_root / "xllm/core/layers/npu_torch"}" production_npu_torch)
add_subdirectory("{repo_root / "tests/core/layers/npu_torch"}" npu_torch)
foreach(target {cpu_target} {" ".join(cpu_layer_targets + npu_targets)})
  get_target_property(sources ${{target}} SOURCES)
  file(WRITE "${{CMAKE_BINARY_DIR}}/${{target}}.sources" "${{sources}}")
  get_target_property(links ${{target}} LINK_LIBRARIES)
  file(WRITE "${{CMAKE_BINARY_DIR}}/${{target}}.links" "${{links}}")
endforeach()
if(TARGET qwen3_5_gdn_indices)
  get_target_property(links qwen3_5_gdn_indices LINK_LIBRARIES)
  file(WRITE "${{CMAKE_BINARY_DIR}}/indices_library.links" "${{links}}")
endif()
get_target_property(links npu_torch_layers LINK_LIBRARIES)
file(WRITE "${{CMAKE_BINARY_DIR}}/npu_layers.links" "${{links}}")
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            self.assertNotIn("npu_test_environment.cpp", (build / f"{cpu_target}.sources").read_text())
            self.assertEqual(
                (build / f"{cpu_target}.links").read_text().split(";"),
                [":qwen3_5_gdn_indices", "glog::glog", "torch", "GTest::gtest_main"],
            )
            self.assertEqual((build / "indices_library.links").read_text().split(";"), ["torch", "glog::glog"])
            self.assertIn(":qwen3_5_gdn_indices", (build / "npu_layers.links").read_text().split(";"))
            for target in cpu_layer_targets:
                with self.subTest(target=target):
                    self.assertNotIn("npu_test_environment.cpp", (build / f"{target}.sources").read_text())
            for target in npu_targets:
                with self.subTest(target=target):
                    self.assertIn("npu_test_environment.cpp", (build / f"{target}.sources").read_text())
            result = subprocess.run(
                ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
                check=True,
                capture_output=True,
                text=True,
            )
            tests = json.loads(result.stdout)["tests"]
            indices_tests = [test for test in tests if test["name"].startswith("Qwen3_5GatedDeltaNetIndices")]
            self.assertTrue(indices_tests)
            for test in tests:
                with self.subTest(test=test["name"]):
                    properties = {item["name"]: item["value"] for item in test["properties"]}
                    if test in indices_tests:
                        self.assertIn("cpu", properties.get("LABELS", []))
                        self.assertTrue(properties.get("RUN_SERIAL"))
                    elif test["name"].startswith(
                        (
                            "AttentionTest.",
                            "DeepseekV4EplbTest.",
                            "DeepseekV4EplbLoadUtilsTest.",
                            "DeepseekV4IndexerTest.",
                        )
                    ):
                        self.assertIn("cpu", properties.get("LABELS", []))
                        self.assertFalse(properties.get("RUN_SERIAL", False))
                    else:
                        self.assertNotIn("cpu", properties.get("LABELS", []))

    def test_host_metadata_targets_preserve_device_test_bootstrap(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        cpu_targets = (
            "api_service_test",
            "completion_json_parser_test",
            "request_id_test",
            "request_admission_test",
            "anthropic_json_test",
            "anthropic_stream_utils_test",
            "usage_json_test",
            "models_service_impl_test",
            "config_json_test",
            "reshard_planner_test",
            "pd_topology_guard_test",
            "json_object_grammar_test",
            "mtp_prefix_cache_test",
            "block_test",
            "request_params_test",
            "dit_request_params_test",
            "kv_cache_estimation_test",
            "npu_cp_plan_test",
            "hf_model_loader_test",
            "prefix_test",
            "linear_state_prefix_cache_test",
            "eplb_policy_test",
            "util_test",
            "profile_graph_warmup_test",
            "cola_utils_test",
            "common_test",
            "context_parallel_topology_test",
            "collective_communicator_policy_test",
            "cp_group_ranks_test",
            "npu_dp_ep_padding_test",
            "npu_cp_capability_test",
            "cache_layout_builder_test",
            "draft_validation_test",
            "eplb_options_test",
            "eplb_utils_test",
            "eplb_aggregator_test",
            "expert_weight_buffer_shm_test",
            "eplb_manager_test",
            "sequence_stop_output_test",
            "linear_state_restore_test",
            "worker_json_object_overlap_test",
            "concurrent_block_manager_test",
            "stopping_checker_test",
            "sequence_kv_state_test",
            "sequence_generated_tokens_test",
            "sequence_mrope_positions_test",
            "sequence_mtp_bootstrap_test",
            "request_prefix_cache_tokens_test",
            "sample_slot_test",
            "state_dict_utils_test",
            "mapping_npu_test",
            "acl_graph_bucket_policy_test",
            "anthropic_service_test",
            "openai_service_test",
            "mm_service_utils_test",
            "sample_service_impl_test",
            "spawn_worker_protocol_test",
            "push_route_test",
            "kv_transfer_completion_test",
            "llm_request_factory_test",
            "vlm_request_factory_test",
            "dit_media_sources_test",
            "dit_request_test",
            "dit_batch_test",
            "encoder_cache_test",
            "embedding_cache_test",
            "causal_lm_test",
            "model_registry_test",
            "host_kv_transfer_test",
            "kv_cache_store_test",
            "compressed_tensors_test",
            "rotary_embedding_util_test",
            "dsa_topk_share_plan_test",
            "deepseek_v4_cp_split_test",
            "deepseek_v4_eplb_load_utils_test",
            "deepseek_v4_eplb_test",
            "cp_context_builder_test",
            "deepseek_v4_rotary_embedding_test",
            "dflash2_grouped_conv_test",
        )
        device_targets = (
            "basic_host_kv_transfer_test",
            "hierarchy_kv_cache_transfer_test",
            "sampler_filter_mask_test",
            "batch_test",
            "kv_cache_test",
            "scheduler_test",
            "decode_input_builder_test",
            "mtp_async_input_builder_test",
            "eplb_executor_test",
            "npu_linear_state_lifecycle_test",
            "worker_hierarchy_kv_cache_transfer_test",
            "mtp_host_offload_test",
            "acl_graph_executor_test",
            "worker_service_test",
            "py_causal_lm_test",
            "attention_metadata_builder_test",
            "npu_linear_w8a8_dynamic_test",
            "npu_xllm_ops_test",
            "glm5_next_moe_test",
            "mtp_prepare_next_draft_test",
            "fused_gdn_gating_wrapper_test",
        )
        cpu_targets += (
            "embedding_receive_pool_test",
            "embedding_receive_coordinator_test",
            "embedding_delivery_manager_test",
            "linear_prefix_admission_policy_test",
            "mm_embedding_roundtrip_test",
            "mtp_async_state_test",
            "dit_tensor_sources_test",
            "npu_deepseek_v4_indexer_test",
        )
        self.assertTrue(set(cpu_targets).isdisjoint(device_targets))
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            (source / "tests").mkdir()
            (source / "tests/npu_test_environment.cpp").touch()
            for relative_source in (
                "speculative/mtp_async_state.cpp",
                "speculative/draft_config.cpp",
                "speculative/speculative_cache_utils.cpp",
                "speculative/mtp_execution_policy.cpp",
                "speculative/dflash_async_input_builder.cpp",
            ):
                test_source = source / "xllm/core/framework" / relative_source
                test_source.parent.mkdir(parents=True, exist_ok=True)
                test_source.touch()
            for relative_source in (
                "encoder_executor.cpp",
                "embedding_send_pool.cpp",
                "dit_executor.cpp",
                "decode_graph_bucket.cpp",
            ):
                runtime_source = source / "xllm/core/runtime" / relative_source
                runtime_source.parent.mkdir(parents=True, exist_ok=True)
                runtime_source.touch()
            for relative_source in (
                "async_response_processor.cpp",
                "profile/decode_graph_warmup_plan.cpp",
            ):
                scheduler_source = source / "xllm/core/scheduler" / relative_source
                scheduler_source.parent.mkdir(parents=True, exist_ok=True)
                scheduler_source.touch()
            for relative_source in (
                "core/distributed_runtime/spawn_worker_server/spawn_worker_server_signal.cpp",
                "core/framework/kv_cache_transfer/kv_cache_store.cpp",
                "core/distributed_runtime/spawn_worker_server/spawn_worker_server_signal.cpp",
                "models/dit/utils/lanczos_resample.cpp",
                "core/layers/common/attention_mask.cpp",
            ):
                production_source = source / "xllm" / relative_source
                production_source.parent.mkdir(parents=True, exist_ok=True)
                production_source.touch()
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.24)
project(host_metadata_test_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
set(BUILD_TESTING ON)
set(USE_NPU ON)
set(XLLM_TESTS_DIR "{repo_root / "tests"}")
add_custom_target(all_tests)
add_custom_target(brpc-static)
foreach(dependency runtime batch request request_timing kv_cache block block_hasher
    provider_contract prefix_cache prefix_cache_journal)
  add_library(${{dependency}} STATIC IMPORTED)
  set_target_properties(${{dependency}} PROPERTIES IMPORTED_LOCATION "${{CMAKE_BINARY_DIR}}/lib${{dependency}}.a")
endforeach()
foreach(dependency GTest::gtest GTest::gtest_main glog::glog Python::Python
    proto::xllm_proto nlohmann_json::nlohmann_json absl::strings absl::time
    absl::synchronization absl::random_random OpenSSL::SSL OpenSSL::Crypto
    leveldb::leveldb protobuf::libprotobuf Folly::folly Boost::serialization
    spdlog::spdlog gflags::gflags pybind11::embed)
  add_library(${{dependency}} INTERFACE IMPORTED)
endforeach()
add_subdirectory("{repo_root / "xllm/core/layers/npu"}" production_npu)
foreach(directory api_service core/common core/distributed_runtime core/framework core/runtime core/util
    core/scheduler models core/layers core/kernels/npu)
  add_subdirectory("{repo_root / "tests"}/${{directory}}" "${{directory}}")
endforeach()
foreach(target {" ".join(cpu_targets + device_targets)})
  get_target_property(sources ${{target}} SOURCES)
  file(WRITE "${{CMAKE_BINARY_DIR}}/${{target}}.sources" "${{sources}}")
endforeach()
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            for target in cpu_targets:
                with self.subTest(target=target):
                    self.assertNotIn("npu_test_environment.cpp", (build / f"{target}.sources").read_text())
            for target in device_targets:
                with self.subTest(target=target):
                    self.assertIn("npu_test_environment.cpp", (build / f"{target}.sources").read_text())

    def test_grouped_isolates_death_and_explicit_cases_and_preserves_properties(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            build = source / "build"
            test_source = source / "grouped_test.cpp"
            test_source.write_text(
                "#define TEST(s, c) void s##_##c()\n"
                "#define TEST_F(s, c) void s##_##c()\n"
                "#define TEST_P(s, c) void s##_##c()\n"
                "#define EXPECT_DEATH(stmt, msg) ((void)0)\n"
                "#define ASSERT_DEATH(stmt, msg) ((void)0)\n"
                "#define ASSERT_EXIT(stmt, pred, msg) ((void)0)\n"
                "TEST(Alpha, Normal) {}\n"
                "TEST_F(Alpha,\n       ExplicitIso) {}\n"
                'TEST(Alpha, InlineDeath) { EXPECT_DEATH(0, ""); }\n'
                'TEST(Alpha, InlineExit) { ASSERT_EXIT(0, 0, ""); }\n'
                'TEST_P(ParamSuite, ParamDeath) { ASSERT_DEATH(0, ""); }\n'
                "TEST(AlphaDeathTest, SuiteDeath) {}\n"
                'TEST(Alpha, DISABLED_DeathSkipped) { EXPECT_DEATH(0, ""); }\n'
                "int main() { return 0; }\n"
            )
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(grouped_test_contract LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
include(cc_test)
set(BUILD_TESTING ON)
set(Python_EXECUTABLE "python3")
add_custom_target(all_tests)
cc_test(
  NAME grouped_test
  GROUPED
  RUN_SERIAL
  SRCS grouped_test.cpp
  ISOLATE_CASES "Alpha.ExplicitIso"
  ENVIRONMENT "EXAMPLE=value"
)
"""
            )
            subprocess.run(["cmake", "-S", str(source), "-B", str(build)], check=True, capture_output=True, text=True)
            subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True, text=True)
            result = subprocess.run(
                ["ctest", "--test-dir", str(build), "--show-only=json-v1"],
                check=True,
                capture_output=True,
                text=True,
            )
            tests = {test["name"]: test for test in json.loads(result.stdout)["tests"]}
            isolated = {
                "Alpha.InlineDeath",
                "Alpha.InlineExit",
                "*/ParamSuite.ParamDeath/*",
                "AlphaDeathTest.SuiteDeath",
                "Alpha.ExplicitIso",
            }
            self.assertEqual(set(tests), isolated | {"grouped_test"})
            grouped_cmd = tests["grouped_test"]["command"]
            self.assertIn("grouped_gtest.py", grouped_cmd[1])
            self.assertIn("--name", grouped_cmd)
            exclude_idx = grouped_cmd.index("--exclude")
            excluded = set(grouped_cmd[exclude_idx + 1].split(":"))
            self.assertEqual(excluded, isolated)
            for name, test in tests.items():
                props = {item["name"]: item["value"] for item in test["properties"]}
                self.assertEqual(props["LABELS"], ["target:grouped_test"])
                self.assertEqual(props["ENVIRONMENT"], ["EXAMPLE=value"])
                self.assertTrue(props["RUN_SERIAL"])
                self.assertEqual(props["TIMEOUT"], 300)
                if name == "grouped_test":
                    self.assertEqual(props["SKIP_RETURN_CODE"], 77)
                else:
                    self.assertIn(f"--gtest_filter={name}", test["command"])

            # SHARDS splits grouped execution while preserving ENVIRONMENT.
            sharded_build = source / "sharded_build"
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(sharded_grouped LANGUAGES CXX)
enable_testing()
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
include(cc_test)
set(BUILD_TESTING ON)
set(Python_EXECUTABLE "python3")
add_custom_target(all_tests)
cc_test(NAME sharded_test GROUPED SHARDS 2 SRCS grouped_test.cpp ENVIRONMENT "EXAMPLE=value")
"""
            )
            subprocess.run(
                ["cmake", "-S", str(source), "-B", str(sharded_build)], check=True, capture_output=True, text=True
            )
            sharded_res = subprocess.run(
                ["ctest", "--test-dir", str(sharded_build), "--show-only=json-v1"],
                check=True,
                capture_output=True,
                text=True,
            )
            sharded = {test["name"]: test for test in json.loads(sharded_res.stdout)["tests"]}
            self.assertIn("sharded_test_shard_0", sharded)
            self.assertIn("sharded_test_shard_1", sharded)
            for idx in (0, 1):
                props = {item["name"]: item["value"] for item in sharded[f"sharded_test_shard_{idx}"]["properties"]}
                self.assertIn("GTEST_TOTAL_SHARDS=2", props["ENVIRONMENT"])
                self.assertIn(f"GTEST_SHARD_INDEX={idx}", props["ENVIRONMENT"])
                self.assertIn("EXAMPLE=value", props["ENVIRONMENT"])

            # Reject invalid option combinations.
            bad_build = source / "bad_build"
            (source / "CMakeLists.txt").write_text(
                f"""cmake_minimum_required(VERSION 3.18)
project(bad_grouped LANGUAGES CXX)
enable_testing()
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
include(cc_test)
set(BUILD_TESTING ON)
add_custom_target(all_tests)
cc_test(NAME bad_test SRCS grouped_test.cpp ISOLATE_CASES "Alpha.Normal")
"""
            )
            bad = subprocess.run(["cmake", "-S", str(source), "-B", str(bad_build)], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("ISOLATE_CASES requires GROUPED", bad.stderr)

    def test_npu_exclusive_resource_groups_and_cost(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            (source / "tests").mkdir()
            (source / "tests/npu_test_environment.cpp").touch()
            (source / "excl_test.cpp").write_text("TEST(ExclSuite, Basic) {}\n")
            (source / "par_test.cpp").write_text("TEST(ParSuite, Basic) {}\n")
            (source / "cpu_test.cpp").write_text("TEST(CpuSuite, Basic) {}\n")
            cmake_body = f"""cmake_minimum_required(VERSION 3.18)
project(resource_groups_test LANGUAGES CXX)
enable_testing()
include(GoogleTest)
list(APPEND CMAKE_MODULE_PATH "{repo_root / "cmake"}")
include(cc_test)
set(BUILD_TESTING ON)
set(USE_NPU ON)
set(XLLM_TESTS_DIR "{source / "tests"}")
add_custom_target(all_tests)
foreach(dependency GTest::gtest_main glog::glog Python::Python)
  add_library(${{dependency}} INTERFACE IMPORTED)
endforeach()
cc_test(NAME excl_test NPU_EXCLUSIVE SRCS excl_test.cpp DEPS GTest::gtest_main)
cc_test(NAME par_test SRCS par_test.cpp COST 120 DEPS GTest::gtest_main)
cc_test(NAME cpu_test CPU_ONLY SRCS cpu_test.cpp DEPS GTest::gtest_main)
"""
            (source / "CMakeLists.txt").write_text(cmake_body)

            def _props_by_target(build_dir: Path, *extra_args: str) -> dict[str, dict[str, object]]:
                subprocess.run(
                    ["cmake", "-S", str(source), "-B", str(build_dir), *extra_args],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                res = subprocess.run(
                    ["ctest", "--test-dir", str(build_dir), "--show-only=json-v1"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                by_tgt: dict[str, dict[str, object]] = {}
                for test in json.loads(res.stdout)["tests"]:
                    props = {item["name"]: item["value"] for item in test["properties"]}
                    by_tgt[next(lbl.split(":", 1)[1] for lbl in props["LABELS"] if lbl.startswith("target:"))] = props
                return by_tgt

            by_tgt_on = _props_by_target(
                source / "build_on", "-DXLLM_ENABLE_NPU_RESOURCE_GROUPS=ON", "-DXLLM_NPU_CTEST_SLOTS=16"
            )
            self.assertFalse(by_tgt_on["excl_test"].get("RUN_SERIAL", False))
            self.assertEqual(
                by_tgt_on["excl_test"]["RESOURCE_GROUPS"], [{"requirements": [{"slots": 16, ".type": "npu_slot"}]}]
            )
            self.assertEqual(by_tgt_on["excl_test"]["COST"], 300)
            self.assertEqual(
                by_tgt_on["par_test"]["RESOURCE_GROUPS"], [{"requirements": [{"slots": 1, ".type": "npu_slot"}]}]
            )
            self.assertEqual(by_tgt_on["par_test"]["COST"], 120)
            self.assertNotIn("RESOURCE_GROUPS", by_tgt_on["cpu_test"])

            by_tgt_off = _props_by_target(source / "build_off", "-DXLLM_ENABLE_NPU_RESOURCE_GROUPS=OFF")
            self.assertTrue(by_tgt_off["excl_test"].get("RUN_SERIAL"))
            self.assertNotIn("RESOURCE_GROUPS", by_tgt_off["par_test"])

            bad_cases = [
                ("serial_excl", "RUN_SERIAL NPU_EXCLUSIVE", [], "cannot combine RUN_SERIAL and NPU_EXCLUSIVE"),
                ("cpu_excl", "CPU_ONLY NPU_EXCLUSIVE", [], "cannot combine CPU_ONLY and NPU_EXCLUSIVE"),
                ("bad_cost", "COST nope", [], "COST must be a number"),
                (
                    "zero_slots",
                    "NPU_EXCLUSIVE",
                    ["-DXLLM_ENABLE_NPU_RESOURCE_GROUPS=ON", "-DXLLM_NPU_CTEST_SLOTS=0"],
                    "XLLM_NPU_CTEST_SLOTS must be a positive integer",
                ),
            ]
            base_cmake = cmake_body.rsplit("cc_test(NAME excl_test", 1)[0]
            for label, flags, extra_args, expected_err in bad_cases:
                with self.subTest(bad_case=label):
                    bad_src = source / f"bad_{label}"
                    bad_src.mkdir()
                    (bad_src / "excl_test.cpp").write_text("TEST(BadSuite, Basic) {}\n")
                    (bad_src / "CMakeLists.txt").write_text(f"{base_cmake}cc_test(NAME b {flags} SRCS excl_test.cpp)\n")
                    bad_res = subprocess.run(
                        ["cmake", "-S", str(bad_src), "-B", str(bad_src / "b"), *extra_args],
                        capture_output=True,
                        text=True,
                    )
                    self.assertNotEqual(bad_res.returncode, 0)
                    self.assertIn(expected_err, bad_res.stderr)


if __name__ == "__main__":
    unittest.main()
