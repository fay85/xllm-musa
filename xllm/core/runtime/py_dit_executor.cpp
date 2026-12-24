/* Copyright 2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "core/runtime/py_dit_executor.h"

#include <Python.h>
#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <algorithm>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/load_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/platform/platform.h"
#include "core/runtime/py_dit_types.h"
#include "core/runtime/py_runtime_module.h"
#include "core/util/json_reader.h"
#include "models/py_model_helper.h"

namespace py = pybind11;
namespace xllm {
namespace {
constexpr const char* kGroupKinds[] =
    {"tp", "sp", "cfg", "vae", "text_encoder_tp", "ep", "moe_tp"};

void clear_python_object(py::object& object) {
  if (!object) {
    return;
  }
  if (!Py_IsInitialized()) {
    // CPython has already torn down its GIL; leaking at process exit beats
    // decref'ing during static destruction.
    (void)object.release();
    return;
  }
  py::gil_scoped_acquire gil;
  object = py::object();
}

std::string resolve_text_encoder_class_name(const nlohmann::json& config) {
  if (config.contains("_class_name") && config.at("_class_name").is_string()) {
    return config.at("_class_name").get<std::string>();
  }
  if (config.contains("architectures") &&
      config.at("architectures").is_array() &&
      !config.at("architectures").empty() &&
      config.at("architectures")[0].is_string()) {
    return config.at("architectures")[0].get<std::string>();
  }
  if (config.contains("model_type") && config.at("model_type").is_string()) {
    return config.at("model_type").get<std::string>();
  }
  LOG(FATAL) << "text_encoder config is missing _class_name, architectures, or "
                "model_type";
  return "";
}

}  // namespace

PyDiTExecutor::PyDiTExecutor(const DiTModelContext& context)
    : context_(context),
      parallel_args_(context.get_parallel_args()),
      options_(context.get_tensor_options()),
      device_(options_.device()),
      dtype_(dtype_to_string(options_)),
      model_type_(context.model_type()),
      use_v2_(ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl())) {
  CHECK(context.get_dit_config().selected_policy == PolicyType::None)
      << "The Python DiT backend does not support DiT cache policies; use "
         "None.";
  ensure_python_interpreter();
  py::gil_scoped_acquire gil;
  ensure_xllm_runtime_module();
  ensure_xllm_dit_runtime_module();
  register_python_process_groups();
}

PyDiTExecutor::~PyDiTExecutor() { clear_python_object(py_executor_); }

void PyDiTExecutor::register_python_process_groups() {
  const std::string device_str = c10::str(device_);
  const int32_t global_rank = parallel_args_.rank();
  const int32_t global_world_size = parallel_args_.world_size();

  // Register all recorded layouts, including explicit singleton groups.
  // Every worker must create these groups in the same order.
  std::vector<std::pair<std::string, const std::vector<std::vector<int32_t>>*>>
      to_register;
  for (const char* kind : kGroupKinds) {
    const std::string group_name = std::string("dit_") + kind;
    auto it = parallel_args_.python_group_layouts_.find(group_name);
    if (it != parallel_args_.python_group_layouts_.end()) {
      to_register.emplace_back(group_name, &it->second);
    }
  }
  if (to_register.empty()) {
    return;
  }

  CHECK(!parallel_args_.python_rendezvous_host_.empty())
      << "python DiT backend requires the rendezvous endpoint on ParallelArgs";
  CHECK_GT(parallel_args_.python_rendezvous_port_, 0);
  py::object init_group =
      py::module_::import("xllm.python.distributed").attr("init_group");
  // DiT ranks can reach Python registration at different times during loading.
  py::object group_timeout = py::module_::import("datetime")
                                 .attr("timedelta")(py::arg("minutes") = 30);

  for (const auto& [group_name, layout] : to_register) {
    // Rank of this process inside the group that contains it.
    int32_t rank_in_group = -1;
    for (const auto& ranks : *layout) {
      auto found = std::find(ranks.begin(), ranks.end(), global_rank);
      if (found != ranks.end()) {
        rank_in_group = static_cast<int32_t>(found - ranks.begin());
        break;
      }
    }
    CHECK_GE(rank_in_group, 0)
        << "python group layout " << group_name
        << " does not contain global rank " << global_rank;
    init_group(py::str(group_name),
               parallel_args_.python_rendezvous_host_,
               parallel_args_.python_rendezvous_port_,
               py::cast(*layout),
               rank_in_group,
               device_str,
               global_rank,
               global_world_size,
               py::arg("timeout") = group_timeout);
  }
}

void PyDiTExecutor::load_model(std::unique_ptr<DiTModelLoader> loader) {
  py::gil_scoped_acquire gil;
  ensure_xllm_weight_loader_module();
  py::object json_loads = py::module_::import("json").attr("loads");
  py::dict config;
  config["pipeline"] = model_type_;
  config["platform"] = py::str(Platform::type_str());
  config["device"] = c10::str(device_);
  config["dtype"] = (use_v2_ && loader->get_torch_dtype().empty())
                        ? std::string("auto")
                        : dtype_;
  config["global_rank"] = py::int_(parallel_args_.rank());
  config["media_backend"] = MultimodalConfig::get_instance().media_backend();
  config["world_size"] = py::int_(parallel_args_.world_size());
  config["tp_size"] = py::int_(parallel_args_.tp_size());
  config["sp_size"] = py::int_(parallel_args_.sp_size());
  config["cfg_size"] = py::int_(parallel_args_.cfg_size());
  config["dp_size"] = py::int_(parallel_args_.dp_size());
  config["vae_size"] = py::int_(parallel_args_.vae_size());
  config["text_encoder_tp_size"] =
      py::int_(parallel_args_.text_encoder_tp_size());
#if defined(USE_NPU)
  const auto& load_config = LoadConfig::get_instance();
  // -1 selects auto; the native DiT pipelines floor the slot count at two.
  if (load_config.enable_rolling_load()) {
    config["rolling_load_slots"] =
        py::int_(std::max(load_config.rolling_load_num_rolling_slots(), 2));
  }
#endif
  config["dit_tp_group"] = py::str("dit_tp");
  config["dit_cfg_group"] = py::str("dit_cfg");
  config["dit_sp_group"] = py::str("dit_sp");
  config["sp_mode"] = py::str(parallel_args_.sp_mode());
  config["dit_vae_group"] = py::str("dit_vae");
  config["dit_ep_group"] = py::str("dit_ep");
  config["dit_moe_tp_group"] = py::str("dit_moe_tp");

  // A Python VAE keeps its component precision unless the user overrides it.
  const auto& dit_config = DiTConfig::get_instance();
  const auto& vae_dtype = dit_config.dit_vae_dtype();
  if (vae_dtype != "auto") {
    config["vae_dtype"] = py::str(vae_dtype);
  }
  config["vae_dual_stream"] = py::bool_(dit_config.dit_vae_dual_stream());
  config["vae_tail_slice"] = py::int_(dit_config.dit_vae_tail_slice());
  config["dit_enable_text_encoder"] =
      py::bool_(dit_config.dit_enable_text_encoder());
  config["dit_enable_vae_tiling"] =
      py::bool_(dit_config.dit_enable_vae_tiling());
  config["dit_vae_image_size"] = py::int_(dit_config.dit_vae_image_size());
  config["max_tokens_per_batch"] =
      py::int_(SchedulerConfig::get_instance().max_tokens_per_batch());
  config["max_requests_per_batch"] =
      py::int_(dit_config.max_requests_per_batch());

  config["dit_text_encoder_tp_group"] = "dit_text_encoder_tp";
  config["model_path"] = py::str(loader->model_root_path());
  config["dit_cache_policy"] = py::str(dit_config.dit_cache_policy());
  config["dit_attention_backend"] = py::str(dit_config.dit_attention_backend());
  config["dit_laser_min_seq_len"] = py::int_(dit_config.dit_laser_min_seq_len());
  py::dict components;
  // StateDict wrappers borrow from these loaders only during synchronous
  // create.
  std::vector<std::unique_ptr<DiTFolderLoader>> held_loaders;
  std::shared_ptr<Tokenizer> tokenizer;
  const bool load_text_encoder =
      !use_v2_ || dit_config.dit_enable_text_encoder();
  if (load_text_encoder && loader->has_component("text_encoder")) {
    if (loader->has_component("tokenizer")) {
      auto tokenizer_loader = loader->take_component_loader("tokenizer");
      tokenizer = tokenizer_loader->tokenizer();
    }
  }
  if (loader->has_component("processor")) {
    auto processor_loader = loader->take_component_loader("processor");
    const std::string processor_path = processor_loader->model_weights_path();
    config["processor_path"] = py::str(processor_path);
    const std::string preprocessor_config_path =
        processor_path + "/preprocessor_config.json";
    if (std::filesystem::exists(preprocessor_config_path)) {
      JsonReader reader;
      CHECK(reader.parse(preprocessor_config_path))
          << "Failed to parse " << preprocessor_config_path;
      config["processor_config"] = json_loads(reader.data().dump());
    }
    if (load_text_encoder && loader->has_component("text_encoder") &&
        tokenizer == nullptr) {
      tokenizer = processor_loader->tokenizer();
    }
  }
  for (const char* name :
       {"transformer", "vae", "audio_vae", "scheduler", "text_encoder"}) {
    if (!loader->has_component(name)) {
      continue;
    }
    const std::string_view component_name(name);
    if (component_name == "text_encoder" && !load_text_encoder) {
      continue;
    }
    auto component = loader->take_component_loader(name);
    py::dict spec;
    const nlohmann::json& component_json = component->component_config();
    spec["config"] = json_loads(component_json.dump());
    spec["weights_path"] = py::str(component->model_weights_path());
    if (component_name == "text_encoder") {
      if (tokenizer == nullptr) {
        tokenizer = component->tokenizer();
      }
      CHECK(tokenizer != nullptr) << "DiT text tokenizer is not loaded";
      spec["tokenizer"] = py::cast(tokenizer);
      spec["class_name"] = use_v2_
                               ? resolve_text_encoder_class_name(component_json)
                               : std::string("JoyoTextEncoder");
    } else {
      CHECK(component_json.contains("_class_name"))
          << name << " config is missing _class_name";
      spec["class_name"] = component_json.at("_class_name").get<std::string>();
    }
    if (component_name != "scheduler") {
      py::list weights;
      for (const auto& state : component->get_state_dicts()) {
        weights.append(
            py::cast(PyStateDict(state.get()), py::return_value_policy::move));
      }
      spec["state_dicts"] = weights;
    }
    components[name] = spec;
    held_loaders.emplace_back(std::move(component));
  }
  config["components"] = components;
  if (use_v2_) {
    py_executor_ = py::module_::import("xllm.python_v2.python_v2_executor")
                       .attr("PythonV2DiTExecutor")
                       .attr("create")(config);
  } else {
    py_executor_ =
        py::module_::import("xllm.python.model_executor.dit_executor")
            .attr("DiTPipelineExecutor")
            .attr("create")(config);
  }
}

DiTForwardOutput PyDiTExecutor::forward(const DiTForwardInput& input) {
  torch::NoGradGuard no_grad;
  COUNTER_INC(num_model_execution_total_eager);
  py::gil_scoped_acquire gil;
  CHECK(py_executor_) << "Python DiT executor is not initialized";
  // Copy the envelope so any Python reference remains valid; Tensor storage is
  // shared.
  try {
    return py_executor_
        .attr("execute")(py::cast(input, py::return_value_policy::copy))
        .cast<DiTForwardOutput>();
  } catch (py::error_already_set& error) {
    // Translate only dedicated request-level exception types registered on
    // xllm_dit_runtime so internal ValueError/RuntimeError bugs propagate.
    py::dict modules = py::module_::import("sys").attr("modules");
    const py::str mod_name("xllm_dit_runtime");
    if (modules.contains(mod_name)) {
      py::object runtime_mod = modules[mod_name];
      std::optional<StatusCode> code;
      FailureReason reason = FailureReason::UNSPECIFIED;
      if (py::hasattr(runtime_mod, "ResourceExhaustedError") &&
          error.matches(runtime_mod.attr("ResourceExhaustedError"))) {
        code = StatusCode::RESOURCE_EXHAUSTED;
        reason = FailureReason::INVALID_PARAMETER;
      } else if (py::hasattr(runtime_mod, "InvalidRequestError") &&
                 error.matches(runtime_mod.attr("InvalidRequestError"))) {
        code = StatusCode::INVALID_ARGUMENT;
      } else if (py::hasattr(runtime_mod, "NumericalOverflowError") &&
                 error.matches(runtime_mod.attr("NumericalOverflowError"))) {
        code = StatusCode::UNKNOWN;
      }
      if (code.has_value()) {
        const std::string message =
            error.value() ? py::str(error.value()).cast<std::string>()
                          : std::string(error.what());
        LOG(WARNING) << "Python DiT request failed with status code "
                     << static_cast<int32_t>(*code) << ": " << message;
        DiTForwardOutput output;
        output.error_status = Status(*code, message, reason);
        return output;
      }
    }
    throw;
  }
}

}  // namespace xllm
