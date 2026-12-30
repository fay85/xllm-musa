/* Copyright 2025-2026 The xLLM Authors.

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

#include "models/llm/py_causal_lm.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <pybind11/stl.h>
#include <torch/python.h>

#include <algorithm>
#include <boost/algorithm/string/predicate.hpp>
#include <memory>
#include <stdexcept>
#include <string>

#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/eplb_config.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/config/kernel_config.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/config/scheduler_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/model/model_output.h"
#include "core/framework/model_loader.h"
#include "core/framework/parallel_state/parallel_state.h"
#include "core/framework/parallel_state/process_group.h"
#include "core/framework/quant_args.h"
#include "core/framework/sampling/sampling_params.h"
#include "core/framework/state_dict/state_dict.h"
#include "core/framework/weight_streaming/weight_stream_runtime.h"
#include "core/platform/platform.h"
#include "core/util/env_var.h"
#include "core/util/pybind_helper.h"
#include "core/util/scope_guard.h"
#include "core/util/utils.h"
#include "models/llm/lora_bootstrap.h"
#include "models/py_model_helper.h"

#if defined(USE_MUSA)
#include "core/framework/parallel_state/musa/dsv41_custom_all_reduce.h"
#include "core/framework/parallel_state/musa/independent_dp.h"
#endif

#if defined(USE_NPU)
#include "core/framework/parallel_state/context_parallel_topology.h"
#include "core/framework/parallel_state/mega_moe_comm_resource.h"
#include "core/kernels/npu/npu_ops_api.h"
#include "core/kernels/npu/utils.h"
#include "platform/npu/npu_layer_synchronizer.h"
#endif

namespace py = pybind11;

namespace xllm {

namespace detail {

int64_t python_mega_moe_max_num_tokens_per_rank(int64_t max_seqs_per_batch,
                                                int64_t num_speculative_tokens,
                                                int64_t dp_size) {
  CHECK_GT(max_seqs_per_batch, 0);
  CHECK_GT(dp_size, 0);

  const int64_t speculative_width = num_speculative_tokens + 1;
  const int64_t global_rows = max_seqs_per_batch * speculative_width;
  // The cap sizes the HCCL AllToAll buffer and is fixed once at startup, so it
  // must cover the worst-case gather of every execution path the model may take
  // at runtime, regardless of the static graph switch:
  //   - ACL Graph gathers a balanced DP-local shape: ceil(global_rows/dp_size)
  //     rows per rank, i.e. ((global_rows + dp_size - 1) / dp_size) * dp_size
  //     total.
  //   - Eager's compact gather sums each rank's real count; up to dp_size-1
  //     other ranks can be simultaneously empty (contributing their floored
  //     dummy row from dp_execution_token_counts) while one rank carries the
  //     full global_rows budget, i.e. global_rows + dp_size - 1 total.
  // A graph batch can fall back to eager per-batch, so the cap cannot assume
  // the graph layout. The eager bound dominates the balanced graph bound for
  // all dp_size (ceil(global_rows/dp_size)*dp_size <= global_rows + dp_size -
  // 1), so a single eager formula covers both.
  return global_rows + dp_size - 1;
}

int64_t python_qwen3_5_mega_moe_max_num_tokens_per_rank(
    int64_t max_tokens_per_batch,
    int64_t max_seqs_per_batch,
    int64_t num_speculative_tokens) {
  CHECK_GT(max_tokens_per_batch, 0);
  CHECK_GT(max_seqs_per_batch, 0);

  const int64_t speculative_width = num_speculative_tokens + 1;
  const int64_t max_decode_tokens = max_seqs_per_batch * speculative_width;
  // Qwen3.5 uses MegaMoe for both prefill and sequence-parallel decode. It does
  // not gather DP tokens before dispatch, so no empty-rank dummy rows are
  // added.
  return std::max(max_tokens_per_batch, max_decode_tokens);
}

}  // namespace detail

PyCausalLM::PyCausalLM(const ModelContext& context, bool is_vlm)
    : model_args_(context.get_model_args()),
      options_(context.get_tensor_options()),
      device_(context.get_tensor_options().device()),
      enable_mla_(context.get_model_args().enable_mla()),
      weight_quant_method_(context.get_quant_args().quant_method()) {
  const ParallelArgs& parallel_args = context.get_parallel_args();
  tp_group_ = parallel_args.tp_group_;
  cp_size_ = parallel_args.cp_size();
  cp_rank_ = parallel_args.cp_rank();
  pp_size_ = parallel_args.pp_size();
  pp_rank_ = parallel_args.pp_rank();
  layerwise_split_size_ = parallel_args.layerwise_split_size();
  kv_split_size_ = parallel_args.kv_split_size_effective();
  kv_split_rank_ = parallel_args.kv_split_rank();
  // tp_group_ and cp_group_ are already the final, orthogonally-split groups:
  // the collective communicator narrows tp_group_ to world/(dp*cp) and builds a
  // separate cp_group_ over the cp-strided ranks. Read each dimension from its
  // own group instead of carving CP back out of tp_group_. TP and CP are
  // orthogonal: a rank can shard both attention heads (TP) and sequence tokens
  // (CP) at once, so both dimensions may be > 1 simultaneously.
  tp_size_ = (tp_group_ != nullptr) ? tp_group_->world_size()
                                    : parallel_args.tp_size();
  if (tp_size_ <= 0) {
    throw std::invalid_argument("Python model TP size must be positive");
  }
  if (tp_group_ == nullptr && tp_size_ > 1) {
    throw std::invalid_argument(
        "Python model TP requires a C++ TP group for backbone collectives");
  }
  tp_rank_ = (tp_group_ != nullptr) ? tp_group_->rank() : 0;
  dp_group_ = parallel_args.dp_local_process_group_;
  dp_size_ = (dp_group_ != nullptr) ? dp_group_->world_size() : 1;
  dp_rank_ = (dp_group_ != nullptr) ? dp_group_->rank() : 0;
  ep_size_ = parallel_args.ep_size();

  CHECK(parallel_args.moe_tp_group_ != nullptr);
  moe_tp_group_ = parallel_args.moe_tp_group_;
  if (ep_size_ > 1) {
    CHECK(parallel_args.moe_ep_group_ != nullptr);
    moe_ep_group_ = parallel_args.moe_ep_group_;
  }
  moe_tp_size_ = (moe_tp_group_ != nullptr) ? moe_tp_group_->world_size() : 1;
  moe_tp_rank_ = (moe_tp_group_ != nullptr) ? moe_tp_group_->rank() : 0;
  ep_rank_ = (moe_ep_group_ != nullptr) ? moe_ep_group_->rank() : 0;
  if (EPLBConfig::get_instance().enable_eplb()) {
    CHECK(parallel_args.eplb_group_ != nullptr)
        << "Python EPLB requires a dedicated EPLB process group.";
    eplb_group_ = parallel_args.eplb_group_;
    if (moe_ep_group_ != nullptr) {
      CHECK_EQ(eplb_group_->rank(), moe_ep_group_->rank())
          << "EPLB and MoE EP groups must use the same rank ordering.";
      CHECK_EQ(eplb_group_->world_size(), moe_ep_group_->world_size())
          << "EPLB and MoE EP groups must use the same world size.";
    }
  }

#if defined(USE_NPU)
  const auto& kernel_config = KernelConfig::get_instance();
  enable_quantized_all_reduce_ = kernel_config.enable_quantized_all_reduce();
  if (enable_quantized_all_reduce_) {
    CHECK_LE(tp_size_, 8)
        << "enable_quantized_all_reduce requires TP size <= 8, got " << tp_size_
        << ".";
  }
  if (enable_quantized_all_reduce_ && kernel_config.enable_flashcomm1()) {
    LOG(WARNING) << "Quantized TP AllReduce is incompatible with FlashComm1; "
                    "disabling quantized TP AllReduce.";
    enable_quantized_all_reduce_ = false;
  }
  if (enable_quantized_all_reduce_) {
    CHECK(kernel::npu::is_ascend_a2())
        << "enable_quantized_all_reduce is supported only on Atlas A2; "
           "Atlas A3 and other devices must use BF16 AllReduce.";
  }
  const auto& eplb_config = EPLBConfig::get_instance();
  const auto& model_type = model_args_.model_type();
  const bool is_glm_mega_moe_model = model_type == "glm_moe_dsa" ||
                                     model_type == "glm5_next" ||
                                     model_type == "glm5_next_text";
  // GLM5.2 AllToAllV EPLv2 geometry admission (mirrors the Python-side
  // validate_glm52_ep_config; fail at startup instead of computing wrong).
  if (model_type == "glm_moe_dsa" &&
      eplb_config.expert_parallel_degree() == 2) {
    CHECK_GT(ep_size_, 1) << "GLM5.2 AllToAllV EPLv2 requires EP > 1.";
    CHECK_EQ(ep_size_, parallel_args.world_size())
        << "GLM5.2 AllToAllV EPLv2 requires EP == world size.";
    CHECK_EQ(moe_tp_size_, 1) << "GLM5.2 AllToAllV EPLv2 requires MoE TP == 1.";
    if (cp_size_ > 1) {
      CHECK(!kernel_config.enable_mega_moe())
          << "GLM5.2 CP AllToAllV EPLv2 does not support enable_mega_moe.";
    }
    CHECK(!eplb_config.enable_eplb())
        << "GLM5.2 AllToAllV EPLv2 does not support EPLB.";
  }
  const bool is_qwen3_5_mega_moe_model =
      model_type == "qwen3_5_moe" || model_type == "qwen3_5_moe_text";
  const bool is_dsv41_mega_moe_model = model_type == "deepseek_v41";
  const bool enable_glm_mega_moe = kernel_config.enable_mega_moe() &&
                                   is_glm_mega_moe_model && ep_size_ > 1 &&
                                   eplb_config.expert_parallel_degree() == 2 &&
                                   !eplb_config.enable_eplb();
  const bool enable_dsv41_mega_moe =
      kernel_config.enable_mega_moe() && is_dsv41_mega_moe_model &&
      ep_size_ > 1 && ep_size_ == parallel_args.world_size() &&
      moe_tp_size_ == 1 && eplb_config.expert_parallel_degree() == 2 &&
      !eplb_config.enable_eplb();
  const bool dsv41_pcp_mega_moe = enable_dsv41_mega_moe && cp_size_ > 1;
  if (dsv41_pcp_mega_moe) {
    const auto& quant = context.get_quant_args();
    const bool is_a3 = kernel::npu::is_ascend_a3();
    CHECK(is_a3) << "V4.1 PCP MegaMoE requires Ascend A3, is_ascend_a3="
                 << is_a3;
    CHECK_EQ(tp_size_, 1) << "V4.1 PCP MegaMoE requires attention TP1";
    CHECK_EQ(kv_split_size_, 1) << "V4.1 PCP MegaMoE requires KV split 1";
    CHECK(boost::iequals(quant.quantize_type(), kQuantMethodW4a8Dynamic))
        << "V4.1 PCP MegaMoE requires dynamic W4A8, quantize_type="
        << quant.quantize_type();
    CHECK_EQ(quant.moe_weight_bits(), 4)
        << "V4.1 PCP MegaMoE requires 4-bit routed experts";
    CHECK_EQ(quant.quant_method(), kQuantMethodAscendInt4)
        << "V4.1 PCP MegaMoE requires Ascend INT4 weights";
  }
  const bool enable_qwen3_5_mega_moe =
      kernel_config.enable_mega_moe() && is_qwen3_5_mega_moe_model;
  if (kernel_config.enable_mega_moe() && !enable_glm_mega_moe &&
      (model_type == "glm5_next" || model_type == "glm5_next_text")) {
    LOG(WARNING) << "GLM-5.3 MegaMoE requested=true, effective=false: ep_size="
                 << ep_size_ << ", expert_parallel_degree="
                 << eplb_config.expert_parallel_degree()
                 << ", enable_eplb=" << eplb_config.enable_eplb()
                 << "; requires EP > 1, expert_parallel_degree=2 and EPLB off.";
  }
  if (enable_qwen3_5_mega_moe) {
    CHECK_GT(tp_size_, 1)
        << "Qwen3.5 MegaMoe sequence parallelism requires attention TP > 1.";
    CHECK_GT(dp_size_, 1)
        << "Qwen3.5 MegaMoe sequence parallelism requires DP > 1.";
    CHECK_EQ(cp_size_, 1)
        << "Qwen3.5 MegaMoe sequence parallelism requires CP == 1.";
    CHECK_EQ(moe_tp_size_, 1)
        << "Qwen3.5 MegaMoe sequence parallelism requires MoE TP == 1.";
    CHECK_EQ(ep_size_, parallel_args.world_size())
        << "Qwen3.5 MegaMoe sequence parallelism requires EP == world size.";
  }
  const bool enable_mega_moe =
      enable_glm_mega_moe || enable_dsv41_mega_moe || enable_qwen3_5_mega_moe;
  if (enable_mega_moe) {
    CHECK(moe_ep_group_ != nullptr)
        << "Python MegaMoE requires a MoE EP process group.";
    CHECK(kernel::npu::has_mega_moe())
        << "Python MegaMoE requires aclnnMegaMoe.";
    MegaMoeCommSpec comm_spec;
    comm_spec.group_name = moe_ep_group_->hccl_comm_name(/*init_comm=*/true);
    comm_spec.hccl_comm = moe_ep_group_->hccl_comm();
    comm_spec.ep_world_size = moe_ep_group_->world_size();
    comm_spec.device_index = device_.index();
    if (enable_qwen3_5_mega_moe) {
      comm_spec.max_num_tokens_per_rank =
          detail::python_qwen3_5_mega_moe_max_num_tokens_per_rank(
              static_cast<int64_t>(
                  SchedulerConfig::get_instance().max_tokens_per_batch()),
              static_cast<int64_t>(
                  SchedulerConfig::get_instance().max_seqs_per_batch()),
              static_cast<int64_t>(model_args_.num_speculative_tokens()));
    } else if (model_type == "glm5_next" || model_type == "glm5_next_text") {
      // One DP rank can own every scheduled sequence. TP then splits those
      // rows, and MegaMoE is invoked on the padded per-TP-rank shard.
      const int64_t max_seqs = static_cast<int64_t>(
          SchedulerConfig::get_instance().max_seqs_per_batch());
      CHECK_GT(max_seqs, 0);
      const int64_t speculative_width =
          static_cast<int64_t>(model_args_.num_speculative_tokens()) + 1;
      const int64_t token_rows = max_seqs * speculative_width;
      int64_t per_rank_rows = (token_rows + tp_size_ - 1) / tp_size_;
      // PCP zigzag padding can make one local shard twice the global row count.
      if (cp_size_ > 1) {
        per_rank_rows *= 2;
      }
      // Prefill also uses MegaMoE. Per-sequence zigzag padding contributes
      // fewer than two extra rows per CP rank before TP source sharding.
      const int64_t max_tokens = static_cast<int64_t>(
          SchedulerConfig::get_instance().max_tokens_per_batch());
      const int64_t cp_rows = (max_tokens + cp_size_ - 1) / cp_size_ +
                              (cp_size_ > 1 ? 2 * max_seqs : 0);
      per_rank_rows =
          std::max(per_rank_rows, (cp_rows + tp_size_ - 1) / tp_size_);
      comm_spec.max_num_tokens_per_rank = per_rank_rows;
    } else if (dsv41_pcp_mega_moe) {
      // PCP tiles the EP-wide source extent, independent of the batch budget.
      constexpr int64_t kPcpMegaMoeTileTokens = 2048;
      comm_spec.max_num_tokens_per_rank = kPcpMegaMoeTileTokens;
    } else if (is_dsv41_mega_moe_model) {
      // EPLv2 routes the TP-local prefill rows through MegaMoE. The scheduler
      // token budget is global to the DP batch, so TP bounds each rank's source
      // rows; the runtime falls back to AllToAllV if an actual step exceeds it.
      const int64_t max_tokens = static_cast<int64_t>(
          SchedulerConfig::get_instance().max_tokens_per_batch());
      CHECK_GT(max_tokens, 0);
      comm_spec.max_num_tokens_per_rank =
          (max_tokens + tp_size_ - 1) / tp_size_;
    } else {
      const int64_t dp_factor =
          std::max(static_cast<int64_t>(dp_size_), int64_t{1});
      comm_spec.max_num_tokens_per_rank =
          detail::python_mega_moe_max_num_tokens_per_rank(
              static_cast<int64_t>(
                  SchedulerConfig::get_instance().max_seqs_per_batch()),
              static_cast<int64_t>(model_args_.num_speculative_tokens()),
              dp_factor);
    }
    mega_moe_comm_resource_ =
        moe_ep_group_->acquire_mega_moe_comm_resource(comm_spec);
    CHECK(mega_moe_comm_resource_ != nullptr)
        << "Failed to acquire Python MegaMoE communication resource.";
    if (dsv41_pcp_mega_moe) {
      // CANN arch22 A3 quantized dispatch uses two windows. Each holds
      // expert counts, quantized inputs, BF16 results, scales and sync space.
      constexpr int64_t kMiB = 1 << 20;
      const int64_t counts =
          int64_t{ep_size_} * (ep_size_ + 1) * 128 * sizeof(int32_t);
      const int64_t payload =
          comm_spec.max_num_tokens_per_rank *
          model_args_.num_experts_per_tok() *
          (3 * model_args_.hidden_size() + 512 + sizeof(float));
      const int64_t window =
          (counts + payload + kMiB / 2 + 10 * kMiB) / kMiB + 1;
      const int64_t ccl_bytes = mega_moe_comm_resource_->ccl_buffer_size();
      CHECK_GE(ccl_bytes, 2 * window * kMiB)
          << "Insufficient HCCL buffer for V4.1 PCP MegaMoE.";
      LOG(INFO) << "V4.1 W4A8 PCP MegaMoE tile_tokens="
                << comm_spec.max_num_tokens_per_rank
                << " ccl_bytes=" << ccl_bytes;
    }
  }
#endif

  ensure_python_interpreter();
  py::gil_scoped_acquire gil;
  // deepseek_v4 and deepseek_v41 python models own their TP/moe_tp/EP splits
  // internally, so PyCausalLM must not init those process groups here. The
  // DSpark drafts are V4-family drafts and own their splits the same way.
  const bool is_deepseek_v4 =
      model_args_.model_type() == "deepseek_v4" ||
      model_args_.model_type() == "deepseek_v41" ||
      util::is_deepseek_v4_dspark_model_type(model_args_.model_type());
  // V4.1 FC1 and EPLv2 use Python source-TP/expert collectives. Native
  // all-reduce ownership alone does not create their Python process groups.
  // Resolve capability before creating these groups. Keep the effective
  // switch in the same config dict passed to the Python model below.
  bool uses_v41_flashcomm1 = false;
  bool uses_v41_eplv2 = false;
  model_config_ = build_model_config(context);
  parallel_config_ = build_parallel_config(parallel_args);
#if defined(USE_NPU)
  if (model_args_.model_type() == "deepseek_v41" &&
      (KernelConfig::get_instance().enable_flashcomm1() ||
       EPLBConfig::get_instance().expert_parallel_degree() == 2)) {
    py::object v41_model =
        py::module_::import("xllm.python.models.deepseek_v41")
            .attr("DeepseekV41ForCausalLM");
    uses_v41_flashcomm1 = v41_model
                              .attr(/*key=*/"configure_flashcomm1")(
                                  model_config_, parallel_config_)
                              .cast<bool>();
    if (EPLBConfig::get_instance().expert_parallel_degree() == 2) {
      uses_v41_eplv2 = v41_model
                           .attr(/*key=*/"configure_expert_parallel")(
                               model_config_, parallel_config_)
                           .cast<bool>();
    }
  }
#endif
  // The MUSA Python target and draft use Python TP and EP collectives.
  const bool uses_musa_v41_python =
      Platform::is_musa() &&
      ModelConfig::is_python_v2_model_impl(
          ModelConfig::get_instance().model_impl()) &&
      util::is_deepseek_v41_family_model_type(model_args_.model_type());
  const bool uses_v41_python_collectives =
      uses_v41_flashcomm1 || uses_v41_eplv2 || uses_musa_v41_python;
  const bool needs_python_process_group = !is_deepseek_v4 ||
                                          uses_v41_python_collectives ||
                                          dp_size_ > 1 || cp_size_ > 1;
  if (needs_python_process_group) {
    py::object init_process_group =
        py::module_::import("xllm.python.distributed")
            .attr("init_process_group");
    CHECK(!parallel_args.python_rendezvous_host_.empty());
    CHECK_GT(parallel_args.python_rendezvous_port_, 0);
    const int32_t global_rank = parallel_args.rank();
    const int32_t global_world_size = parallel_args.world_size();
    if ((!is_deepseek_v4 || uses_v41_python_collectives) && tp_size_ > 1) {
      init_process_group("tp",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         tp_rank_,
                         tp_size_,
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         global_rank / tp_size_);
    }
    if (dp_size_ > 1) {
      init_process_group("dp",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         dp_rank_,
                         dp_size_,
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         global_rank % (global_world_size / dp_size_));
    }
    if (!is_deepseek_v4 && moe_tp_size_ > 1) {
      init_process_group("moe_tp",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         moe_tp_rank_,
                         moe_tp_size_,
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         global_rank / moe_tp_size_);
    }
    if ((!is_deepseek_v4 || uses_v41_python_collectives) && ep_size_ > 1) {
      init_process_group("moe_ep",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         ep_rank_,
                         ep_size_,
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         global_rank % moe_tp_size_);
    }
    if (cp_size_ > 1) {
      const int32_t cp_group_index =
          (global_rank / (cp_size_ * tp_size_)) * tp_size_ +
          global_rank % tp_size_;
      init_process_group("cp",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         cp_rank_,
                         cp_size_,
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         cp_group_index,
                         tp_size_);
    }
    if (pp_size_ > 1) {
      const int32_t pp_stride = static_cast<int32_t>(tp_size_);
      const int32_t pp_group_index =
          static_cast<int32_t>(dp_rank_ * pp_stride + tp_rank_);
      init_process_group("pp",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         pp_rank_,
                         pp_size_,
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         pp_group_index,
                         pp_stride);
    }
    const int32_t kv_split_size = parallel_args.kv_split_size_effective();
#if defined(USE_NPU)
    if (!is_deepseek_v4 && enable_mla_ && kv_split_size > 1 &&
        kv_split_size < cp_size_ && cp_size_ % kv_split_size == 0) {
      const parallel_state::ContextParallelTopology topology(
          global_rank, global_world_size, dp_size_, cp_size_, kv_split_size);
      CHECK_EQ(topology.tp_size(), tp_size_)
          << "Prefill KV owner topology must match attention TP";
      CHECK_EQ(topology.dcp_rank(), kv_split_rank_)
          << "Prefill KV owner topology must match KV cache shard ownership";
      init_process_group("prefill_kv_owner",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         topology.dcp_rank(),
                         topology.dcp_size(),
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         topology.dcp_group_index(),
                         py::none(),
                         py::cast(topology.all_dcp_group_ranks()));
      LOG(INFO) << "Registered prefill KV owner group: rank=" << global_rank
                << " cp_size=" << cp_size_ << " kv_split_size=" << kv_split_size
                << " owner=" << topology.dcp_rank()
                << " group_index=" << topology.dcp_group_index();
    }
#endif
    if (!is_deepseek_v4 && cp_size_ == 1 && kv_split_size > 1) {
      CHECK_EQ(tp_size_ % kv_split_size, 0);
      const int32_t dcp_stride = tp_size_ / kv_split_size;
      const int32_t dcp_rank = parallel_args.kv_split_rank();
      const auto& dcp_topology = parallel_args.dcp_topology_;
      const int32_t dcp_group_index =
          dcp_topology.has_value()
              ? dcp_topology->group_index
              : dp_rank_ * dcp_stride + tp_rank_ % dcp_stride;
      init_process_group(
          "dcp",
          parallel_args.python_rendezvous_host_,
          parallel_args.python_rendezvous_port_,
          dcp_rank,
          kv_split_size,
          c10::str(device_),
          global_rank,
          global_world_size,
          dcp_group_index,
          dcp_topology.has_value() ? py::none() : py::cast(dcp_stride),
          dcp_topology.has_value() ? py::cast(dcp_topology->group_ranks)
                                   : py::none());
    }
    if (!is_deepseek_v4 && layerwise_split_size_ > 1) {
      CHECK_EQ(tp_size_ % layerwise_split_size_, 0)
          << "layerwise_split_size must divide Python attention TP size";
      const int32_t layerwise_group_index =
          (global_rank / tp_size_) * (tp_size_ / layerwise_split_size_) +
          tp_rank_ / layerwise_split_size_;
      layerwise_split_rank_ = tp_rank_ % layerwise_split_size_;
      parallel_config_["layerwise_split_rank"] = layerwise_split_rank_;
      init_process_group("layerwise",
                         parallel_args.python_rendezvous_host_,
                         parallel_args.python_rendezvous_port_,
                         layerwise_split_rank_,
                         layerwise_split_size_,
                         c10::str(device_),
                         global_rank,
                         global_world_size,
                         layerwise_group_index);
    }
  }
  std::string module_name = context.get_model_args().model_type().empty()
                                ? std::string("Qwen3ForCausalLM")
                                : context.get_model_args().model_type();
  // Keep the internal Python class-resolution key behind this typed bridge.
  if (is_vlm && module_name == "glm5_next") {
    module_name = "glm5_next_vl";
  } else if (is_vlm && module_name == "glm_loop") {
    module_name = "glm_loop_vl";
  }

  py::module_ registry = py::module_::import("xllm.python.registry");
  py::object model_cls = registry.attr("get_model_class")(
      py::str(module_name), py::str(context.get_model_impl()));
  model_config_["is_multimodal"] = is_vlm;
  model_config_["weight_streaming_active"] = false;
  if (const auto& streaming = context.weight_streaming_config()) {
    py::dict streaming_config = model_config_.attr(/*key=*/"copy")();
    streaming_config.attr(/*key=*/"update")(parallel_config_);
    const bool model_supports_rolling =
        py::hasattr(model_cls, "supports_rolling_weight") &&
        model_cls.attr(/*key=*/"supports_rolling_weight")(streaming_config)
            .cast<bool>();
    if (!model_supports_rolling) {
      throw std::invalid_argument(
          "model adapter does not support weight streaming for this "
          "configuration");
    }
    weight_stream_runtime_ = std::make_shared<WeightStreamRuntime>(
        device_,
        static_cast<int32_t>(model_args_.n_layers()),
        streaming->resident_prefix_layers,
        streaming->buffer_layers);
    model_config_["weight_streaming_active"] = true;
    model_config_["weight_streaming_resident_prefix_layers"] =
        streaming->resident_prefix_layers;
    model_config_["weight_streaming_storage"] =
        py::cast(weight_stream_runtime_);
  }
  py_model_ = registry.attr(/*key=*/"construct_model")(
      model_cls, model_config_, parallel_config_, context.get_model_impl());
  py_model_.attr("eval")();
#if defined(USE_NPU)
  if (enable_quantized_all_reduce_ &&
      model_config_.contains(/*key=*/"sequence_parallel_enabled") &&
      model_config_["sequence_parallel_enabled"].cast<bool>()) {
    LOG(WARNING) << "Quantized TP AllReduce is incompatible with sequence "
                    "parallelism; disabling quantized TP AllReduce.";
    enable_quantized_all_reduce_ = false;
  }
  if (enable_quantized_all_reduce_) {
    LOG(INFO) << "Quantized TP AllReduce enabled: tp_size=" << tp_size_
              << ", min_numel="
              << KernelConfig::get_instance().quantized_all_reduce_min_numel();
  }
#endif

  // Python models do not pass through the C++ CausalLM base ctors, so arm the
  // LoRA runtime (registry + hot-swap executor) here. No-op unless
  // --enable_lora is set; the Python side reads the same adapter ids.
  bootstrap_lora_runtime(context);
}

std::shared_ptr<WeightForwardContext> PyCausalLM::prepare_weight_forward(
    ModelInputParams& params) {
  if (!weight_stream_runtime_) {
    return nullptr;
  }
  auto context = weight_stream_runtime_->submit();
  params.weight_forward_context = context;
  return context;
}

bool PyCausalLM::cache_multimodal_embeddings() const {
  py::gil_scoped_acquire gil;
  return model_config_["is_multimodal"].cast<bool>() &&
         py_model_.attr(/*key=*/"cache_multimodal_embeddings").cast<bool>();
}

// The executor calls this under the GIL, on its serial forward path.
void PyCausalLM::rebind_streamed_weights_for_forward(
    const WeightForwardContext& context) {
  const auto& layer_slots = context.layer_slots();
  if (bound_streamed_layer_slots_ == layer_slots) {
    return;
  }
  streamed_weight_bindings_(py::cast(layer_slots));
  bound_streamed_layer_slots_ = layer_slots;
}

PyCausalLM::~PyCausalLM() {
  if (weight_stream_runtime_) {
    try {
      weight_stream_runtime_->close();
    } catch (const std::exception& error) {
      LOG(ERROR) << "Weight streaming teardown failed: " << error.what();
    }
  }
  // Deterministic release of a DP-shared Engram host table before the Python
  // model is dropped. The Python side owns the shared segments and exposes
  // ``close_host_offload``; it runs no collective, so it is safe here.
  // Best-effort only: a failure (or an interpreter already finalizing) must not
  // abort teardown -- the mappings die with the process regardless.
  if (py_model_ && Py_IsInitialized() && !python_is_finalizing()) {
    py::gil_scoped_acquire gil;
    try {
      if (py::hasattr(py_model_, "close_host_offload")) {
        py_model_.attr("close_host_offload")();
      }
    } catch (const py::error_already_set& e) {
      LOG(WARNING) << "PyCausalLM close_host_offload failed: " << e.what();
    } catch (...) {
      // A destructor must not propagate: anything the Python call threw beyond
      // error_already_set (e.g. std::bad_alloc) would otherwise run into
      // std::terminate. Best-effort only -- never rethrow.
      LOG(WARNING)
          << "PyCausalLM close_host_offload failed with a non-Python exception";
    }
  }
  clear_python_object(streamed_weight_bindings_);
  clear_python_object(py_model_);
  clear_python_object(model_config_);
  clear_python_object(parallel_config_);
#if defined(USE_NPU)
  mega_moe_comm_resource_.reset();
#endif
}

py::dict PyCausalLM::build_model_config(const ModelContext& context) const {
  const auto& speculative_runtime_config =
      context.get_speculative_runtime_config();
  py::dict d;
  PyDictVisitor visitor(d);
  visit_properties(model_args_, visitor);
  d["dtype"] = dtype_to_string(options_);
  // Expose the loader's quantization contract before Python validates EPLv2.
  const auto& quant_args = context.get_quant_args();
  d["weight_quant_method"] = weight_quant_method_;
  d["quantize_type"] = quant_args.quantize_type();
  d["quant_method"] = quant_args.quant_method();
  d["moe_weight_bits"] = quant_args.moe_weight_bits();
  d["quant_group_size"] = quant_args.group_size();
  d["quant_version"] = quant_args.quant_version();
  d["device"] = c10::str(device_);
#if defined(USE_MUSA)
  d["platform"] = Platform::type_str();
  d["independent_dp"] =
      musa::supports_independent_dp(context, context.get_parallel_args());
  d["kv_page_size"] = KVCacheConfig::get_instance().block_size();
  d["kv_cache_dtype"] = KVCacheConfig::get_instance().kv_cache_dtype();
  d["max_seqs_per_batch"] =
      SchedulerConfig::get_instance().max_seqs_per_batch();
  d["max_tokens_per_batch"] =
      SchedulerConfig::get_instance().max_tokens_per_batch();
  if (util::is_deepseek_v41_model_type(model_args_.model_type())) {
    d["dsv41_target_sparse_attention_path"] =
        util::get_string_env("XLLM_DSV41_TARGET_MATE_SPARSE_SO");
    d["dsv41_replicated_attention"] = true;
    d["dsv41_engram_hash_state_path"] =
        util::get_string_env("XLLM_DSV41_ENGRAM_HASH_STATE");
  }
  if (util::is_deepseek_v41_dspark_model_type(model_args_.model_type())) {
    d["dspark_sparse_attention_path"] =
        util::get_string_env("XLLM_DSV41_MATE_SPARSE_SO");
  }
#endif
  d["enable_disagg_pd"] = DisaggPDConfig::get_instance().enable_disagg_pd();
  d["instance_role"] = DisaggPDConfig::get_instance().instance_role();
  d["enable_prefix_cache"] =
      KVCacheConfig::get_instance().enable_prefix_cache();
  d["enable_eplb"] = EPLBConfig::get_instance().enable_eplb();
  const auto& multimodal_config = MultimodalConfig::get_instance();
  d["use_ctc"] = multimodal_config.use_ctc();
  d["enable_mm_encoder_dp"] = multimodal_config.enable_mm_encoder_dp();
  d["enable_mm_encoder_profile"] =
      multimodal_config.enable_mm_encoder_profile();
  d["mm_encoder_parallel_mode"] = multimodal_config.mm_encoder_parallel_mode();
  d["mm_encoder_imbalance_threshold"] =
      multimodal_config.mm_encoder_imbalance_threshold();
  d["mm_encoder_sp_min_patches"] =
      multimodal_config.mm_encoder_sp_min_patches();
  d["redundant_experts_num"] =
      EPLBConfig::get_instance().redundant_experts_num();
  d["eplb_use_decode_only_load"] =
      EPLBConfig::get_instance().eplb_use_decode_only_load();
  // Checkpoint directory: python models use it to discover side-car files
  // shipped with the weights (e.g. optional/quarot.safetensors).
  d["model_path"] = context.model_weights_path();
  d["enable_static_kernel"] =
      ExecutionConfig::get_instance().enable_static_kernel();
  d["static_kernel_cache_dir"] =
      ExecutionConfig::get_instance().static_kernel_cache_dir();
  d["disable_graph_warmup"] =
      ExecutionConfig::get_instance().disable_graph_warmup();
  d["requires_framework_kpool_tail"] =
      uses_npu_compressed_kpool_tail(model_args_);
  d["is_draft_engine"] = speculative_runtime_config.is_draft_engine;
  d["dflash_xfia_enabled"] = speculative_runtime_config.dflash_xfia_enabled;
  // A *target* whose transient capture cannot ride the graph is pinned to
  // eager: the plain capture returns a tuple, and that tuple has to survive
  // the model's graph path. The opt-in flag lets such a target publish the
  // capture through the runner's persistent aux buffer instead, so the graph
  // can be captured.
  const bool allow_graph_aux_hidden_states =
      ExecutionConfig::get_instance().enable_graph_aux_hidden_states();
  // That incompatibility is a per-model property, not a universal one: only
  // the deepseek_v41 family (CSA2 backend + fused-ops graph-task-update path)
  // fails to replay the transient tuple. Every other capture target - e.g.
  // the glm5_next DFlash2 draft tap - allocates its fresh per-forward buffer
  // inside the graph's private memory pool at fixed addresses, and the runner
  // replays the tuple fine. Scope the aux-capture eager gate to the v41 family
  // so the gate never spills onto models whose capture coexists with the
  // graph; the flag alone (or an empty layer set) forces nothing. The family
  // predicate (not a bare string) covers future v41-variant spellings that
  // share the CSA2 stack.
  bool requires_eager_execution =
      model_args_.requires_eager_execution() ||
      (!model_args_.layers_to_capture().empty() &&
       util::is_deepseek_v41_family_model_type(model_args_.model_type()) &&
       !allow_graph_aux_hidden_states);
  // GLM5.2 degree-2 EPLv2 decode admits the fixed-capacity MC2 transport
  // (graph-capturable) inside the HCCL window; the Python executor gates
  // capture on the same policy and over-capacity steps stay on the
  // variable-length AllToAllV transport, which remains eager-only.
  d["enable_schedule_overlap"] =
      SchedulerConfig::get_instance().enable_schedule_overlap();
  d["enable_graph"] = requires_eager_execution
                          ? false
                          : ExecutionConfig::get_instance().enable_graph();
  // Bridge the aux-capture graph opt-in to the Python model: the graph-capable
  // target reads this to publish its capture through a persistent buffer
  // instead of returning the tuple the graph runner cannot accept.
  d["enable_graph_aux_hidden_states"] = allow_graph_aux_hidden_states;
  // Engram host-offload switches, forwarded as the raw JSON string; the Python
  // executor parses/validates it (xllm/python/models/engram_config.py).
  d["engram_config"] = ModelConfig::get_instance().engram_config();
  d["enable_swa_bounded_replay"] =
      ModelConfig::get_instance().enable_swa_bounded_replay();
  d["pp_size"] = pp_size_;
#if defined(USE_MUSA)
  d["pp_rank"] = pp_rank_;
#endif
  d["load_format"] = std::string("safetensors");
#if defined(USE_NPU)
  d["enable_fused_mc2"] = KernelConfig::get_instance().enable_fused_mc2() > 0;
  if (model_args_.model_type() == "deepseek_v41") {
    d["enable_flashcomm1"] = KernelConfig::get_instance().enable_flashcomm1();
    d["flashcomm1_min_prefill_tokens"] =
        KernelConfig::get_instance().flashcomm1_min_prefill_tokens();
  } else if (KernelConfig::get_instance().enable_flashcomm1()) {
    // Leave the key absent by default for models that enable SP themselves.
    d["enable_flashcomm1"] = true;
  }
  d["enable_dsa_cp"] = KernelConfig::get_instance().enable_dsa_cp() &&
                       !speculative_runtime_config.is_draft_engine;
  // KDA CP prefill switch for glm5_next (the two-pass scheme is the only
  // shipped implementation); the Python model gate reads it at build time.
  // Missing key = true (non-NPU builds do not emit it; the Python gate then
  // declines via the CP-ops availability branch and takes the legacy path).
  d["enable_kda_cp"] = KernelConfig::get_instance().enable_kda_cp();
  d["mmrs_comm_mode"] = KernelConfig::get_instance().mmrs_comm_mode();
  const auto& eplb_config = EPLBConfig::get_instance();
  if (model_args_.model_type() == "glm_moe_dsa" ||
      model_args_.model_type() == "deepseek_v41" ||
      model_args_.model_type() == "glm5_next" ||
      model_args_.model_type() == "glm5_next_text" ||
      is_qwen3_5_target_model_type(model_args_.model_type())) {
    d["enable_eplb"] = eplb_config.enable_eplb();
  }
  if (mega_moe_comm_resource_ != nullptr) {
    d["enable_mega_moe"] = true;
    d["enable_eplb"] = eplb_config.enable_eplb();
    d["mega_moe_context"] = mega_moe_comm_resource_->context_tensor();
    d["mega_moe_ccl_buffer_size"] = mega_moe_comm_resource_->ccl_buffer_size();
    d["mega_moe_num_max_tokens_per_rank"] =
        mega_moe_comm_resource_->max_num_tokens_per_rank();
  }
#endif
  return d;
}

py::dict PyCausalLM::build_parallel_config(
    const ParallelArgs& parallel_args) const {
  py::dict d;
  PyDictVisitor visitor(d);
  visit_properties(parallel_args, visitor);
  d["python_rendezvous_host"] = parallel_args.python_rendezvous_host_;
  d["python_rendezvous_port"] = parallel_args.python_rendezvous_port_;
  d["has_mapping_data"] = !parallel_args.mapping_data().empty();
  d["tp_size"] = tp_size_;
  d["tp_rank"] = tp_rank_;
  d["dp_size"] = dp_size_;
  d["dp_rank"] = dp_rank_;
  d["moe_tp_size"] = moe_tp_size_;
  d["moe_tp_rank"] = moe_tp_rank_;
  d["ep_size"] = ep_size_;
  d["ep_rank"] = ep_rank_;
  d["cp_rank"] = cp_rank_;
  d["layerwise_split_rank"] = layerwise_split_rank_;
  d["kv_split_rank"] = kv_split_rank_;
  d["dcp_size"] = kv_split_size_;
#if defined(USE_NPU)
  if (model_args_.model_type() == "glm_moe_dsa" ||
      model_args_.model_type() == "glm_moe_dsa_mtp" ||
      model_args_.model_type() == "deepseek_v41" ||
      model_args_.model_type() == "glm5_next" ||
      model_args_.model_type() == "glm5_next_text" ||
      is_qwen3_5_target_model_type(model_args_.model_type()) ||
      mega_moe_comm_resource_ != nullptr) {
    d["expert_parallel_degree"] =
        EPLBConfig::get_instance().expert_parallel_degree();
  }
#endif
  return d;
}

void PyCausalLM::load_model(std::unique_ptr<ModelLoader> loader) {
  const auto& state_dicts = loader->get_state_dicts();
  load_d2t(state_dicts);
  py::gil_scoped_acquire gil;
  ensure_xllm_weight_loader_module();

  py::list py_state_dicts;
  for (const auto& sd : state_dicts) {
    py_state_dicts.append(
        py::cast(PyStateDict(sd.get()), py::return_value_policy::move));
  }

  py_model_.attr(/*key=*/"load_weights")(py_state_dicts);
  if (weight_stream_runtime_) {
    auto& runtime = *weight_stream_runtime_;
    runtime.seal_and_allocate_buffers();
    const size_t slots = runtime.slot_count();
    const int32_t first_layer = runtime.first_streamed_layer();
    // Python prepares reference-only per-(layer, slot) bindings; per-forward
    // slot assignment stays Native in each WeightForwardContext.
    py::dict layer_slot_views;
    for (int32_t layer = first_layer; layer < model_args_.n_layers(); ++layer) {
      py::list per_slot;
      for (size_t slot = 0; slot < slots; ++slot) {
        per_slot.append(py::cast(runtime.layer_slot_weights(layer, slot)));
      }
      layer_slot_views[py::int_(layer)] = std::move(per_slot);
    }
    streamed_weight_bindings_ =
        py_model_.attr("prepare_streamed_weight_bindings")(layer_slot_views);
    bound_streamed_layer_slots_.assign(
        static_cast<size_t>(model_args_.n_layers() - first_layer), 0);
    streamed_weight_bindings_(py::cast(bound_streamed_layer_slots_));
  }
  const std::string& reference_model_path =
      loader->reference_model_weights_path();
  if (!reference_model_path.empty()) {
    // Quantized reference models (e.g. QuaRot) transform the residual basis the
    // draft trained against; fuse that transform into the draft's weights.
    py_model_.attr("adapt_weights_for_reference_model")(
        py::str(reference_model_path));
  }
  if (py::hasattr(py_model_, "profile_vision_encoder")) {
    PyCausalLM* previous_instance = active_instance();
    set_active_instance(this);
    ScopeGuard restore_active(
        [previous_instance]() { set_active_instance(previous_instance); });
    torch::DeviceGuard device_guard(device_);
    torch::NoGradGuard no_grad;
    py_model_.attr("profile_vision_encoder")();
  }
}

ModelOutput PyCausalLM::forward(const torch::Tensor& tokens,
                                const torch::Tensor& positions,
                                std::vector<KVCache>& kv_caches,
                                const ModelInputParams& parameters) {
  LOG(FATAL) << "PyCausalLM::forward() must not be called directly. "
             << "Python model forward goes through PyExecutorImpl.";
  return ModelOutput(torch::Tensor());
}

torch::Tensor PyCausalLM::logits(const torch::Tensor& hidden_states,
                                 const torch::Tensor& seleted_idxes) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  py::object selected = optional_tensor(seleted_idxes);
  py::object out = py_model_.attr("compute_logits")(hidden_states, selected);
  return out.cast<torch::Tensor>();
}

torch::Tensor PyCausalLM::logits(const torch::Tensor& hidden_states,
                                 const torch::Tensor& seleted_idxes,
                                 torch::Tensor& out_hidden) {
  if (Platform::is_musa() && seleted_idxes.defined()) {
    torch::NoGradGuard no_grad;
    py::gil_scoped_acquire gil;
    if (py::hasattr(py_model_, "select_hidden_rows")) {
      py::object selected_obj =
          py_model_.attr("select_hidden_rows")(hidden_states, seleted_idxes);
      out_hidden = selected_obj.cast<torch::Tensor>();
      return py_model_.attr("compute_logits")(selected_obj, py::none())
          .cast<torch::Tensor>();
    }
  }
  // Expose the selected hidden rows for the speculative-decode (MTP) draft
  // input, and project via lm_head on those already-selected rows so Python's
  // compute_logits does not do the same index_select a second time.
  if (seleted_idxes.defined()) {
    torch::Tensor idxes = seleted_idxes.to(
        torch::dtype(torch::kLong).device(hidden_states.device()));
    out_hidden = hidden_states.index_select(/*dim=*/0, idxes);
    return logits(out_hidden, /*seleted_idxes=*/torch::Tensor());
  }
  out_hidden = hidden_states;
  return logits(hidden_states, seleted_idxes);
}

torch::Tensor PyCausalLM::greedy_tokens(const torch::Tensor& hidden_states,
                                        const torch::Tensor& seleted_idxes,
                                        torch::Tensor& out_hidden) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "project_greedy_tokens")) {
    return torch::Tensor();
  }
  if (seleted_idxes.defined()) {
    torch::Tensor idxes = seleted_idxes.to(
        torch::dtype(torch::kLong).device(hidden_states.device()));
    out_hidden = hidden_states.index_select(/*dim=*/0, idxes);
  } else {
    out_hidden = hidden_states;
  }
  PyCausalLM* previous_instance = PyCausalLM::active_instance();
  PyCausalLM::set_active_instance(this);
  class ActiveInstanceGuard final {
   public:
    explicit ActiveInstanceGuard(PyCausalLM* previous) : previous_(previous) {}
    ~ActiveInstanceGuard() { PyCausalLM::set_active_instance(previous_); }

   private:
    PyCausalLM* previous_;
  } instance_guard(previous_instance);
  py::object out = py_model_.attr("project_greedy_tokens")(out_hidden);
  if (out.is_none()) {
    return torch::Tensor();
  }
  return out.cast<torch::Tensor>();
}

bool PyCausalLM::fast_topk_sample(const torch::Tensor& hidden_states,
                                  const torch::Tensor& selected_idxes,
                                  const SamplingParameters& sampling_params,
                                  int64_t max_top_k,
                                  torch::Tensor& out_hidden,
                                  torch::Tensor& out_next_tokens,
                                  torch::Tensor& out_sparse_ids,
                                  torch::Tensor& out_sparse_probs) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "project_fast_topk_sample")) {
    return false;
  }
  if (selected_idxes.defined()) {
    torch::Tensor idxes = selected_idxes.to(
        torch::dtype(torch::kLong).device(hidden_states.device()));
    out_hidden = hidden_states.index_select(/*dim=*/0, idxes);
  } else {
    out_hidden = hidden_states;
  }
  PyCausalLM* previous_instance = PyCausalLM::active_instance();
  PyCausalLM::set_active_instance(this);
  class ActiveInstanceGuard final {
   public:
    explicit ActiveInstanceGuard(PyCausalLM* previous) : previous_(previous) {}
    ~ActiveInstanceGuard() { PyCausalLM::set_active_instance(previous_); }

   private:
    PyCausalLM* previous_;
  } instance_guard(previous_instance);
  py::object out = py_model_.attr("project_fast_topk_sample")(
      out_hidden,
      max_top_k,
      optional_tensor(sampling_params.unique_token_ids),
      optional_tensor(sampling_params.unique_token_counts),
      optional_tensor(sampling_params.unique_token_ids_lens),
      optional_tensor(sampling_params.frequency_penalties),
      optional_tensor(sampling_params.presence_penalties),
      optional_tensor(sampling_params.repetition_penalties),
      optional_tensor(sampling_params.temperatures),
      optional_tensor(sampling_params.top_k),
      optional_tensor(sampling_params.top_p),
      optional_tensor(sampling_params.do_sample));
  if (out.is_none()) {
    return false;
  }
  py::tuple result = out.cast<py::tuple>();
  if (result.size() != 3) {
    return false;
  }
  out_next_tokens = result[0].cast<torch::Tensor>();
  out_sparse_ids = result[1].cast<torch::Tensor>();
  out_sparse_probs = result[2].cast<torch::Tensor>();
  return out_next_tokens.defined() && out_sparse_ids.defined() &&
         out_sparse_probs.defined();
}

torch::Tensor PyCausalLM::dspark_markov_bias(
    const torch::Tensor& previous_token_ids) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  return py_model_.attr("dspark_markov_bias")(previous_token_ids)
      .cast<torch::Tensor>();
}

void PyCausalLM::finish_target_verify(
    const std::vector<std::string>& request_ids,
    const torch::Tensor& accepted_tokens) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  py_model_.attr("finish_target_verify")(request_ids, accepted_tokens);
}

bool PyCausalLM::supports_tree_verify() const {
  if (!Platform::is_musa()) {
    return false;
  }
  py::gil_scoped_acquire gil;
  if (py::hasattr(py_model_, "supports_tree_verify")) {
    return py_model_.attr("supports_tree_verify")().cast<bool>();
  }
  return false;
}

DFlash2CandidateOutput PyCausalLM::dflash2_candidates(
    const torch::Tensor& hidden_states,
    const torch::Tensor& unary_logits,
    const torch::Tensor& anchor_token_ids) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  py::tuple output = py_model_
                         .attr("dflash2_candidates")(
                             hidden_states, unary_logits, anchor_token_ids)
                         .cast<py::tuple>();
  DFlash2CandidateOutput candidates;
  candidates.candidate_ids = output[0].cast<torch::Tensor>();
  candidates.edge_logits = output[1].cast<torch::Tensor>();
  return candidates;
}

void PyCausalLM::prepare_expert_weight(int32_t layer_id,
                                       const std::vector<int32_t>& expert_ids) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "prepare_expert_weight")) {
    last_prepare_expert_weight_ok_[layer_id] = true;
    return;
  }
  const bool prepare_ok =
      py_model_.attr("prepare_expert_weight")(layer_id, expert_ids)
          .cast<bool>();
  last_prepare_expert_weight_ok_[layer_id] = prepare_ok;
}

void PyCausalLM::start_expert_weight_transfer(int32_t layer_id) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "start_expert_weight_transfer")) {
    return;
  }
  set_active_instance(this);
  py_model_.attr("start_expert_weight_transfer")(layer_id);
}

void PyCausalLM::update_expert_weight(int32_t layer_id) {
  torch::NoGradGuard no_grad;
  py::gil_scoped_acquire gil;
  if (!py::hasattr(py_model_, "update_expert_weight")) {
    return;
  }
  set_active_instance(this);
  py_model_.attr("update_expert_weight")(layer_id);
}

bool PyCausalLM::last_prepare_expert_weight_ok(int32_t layer_id) const {
  const auto result = last_prepare_expert_weight_ok_.find(layer_id);
  return result == last_prepare_expert_weight_ok_.end() || result->second;
}

thread_local PyCausalLM* PyCausalLM::active_instance_ = nullptr;

PyCausalLM* PyCausalLM::active_instance() { return active_instance_; }

void PyCausalLM::set_active_instance(PyCausalLM* py_causal_lm) {
  active_instance_ = py_causal_lm;
}

void PyCausalLM::tp_all_reduce(torch::Tensor& tensor) {
  if (tp_group_ == nullptr) {
    return;
  }
#if defined(USE_NPU)
  // TP==1 has no communication to shrink; skip the quantize/dequantize
  // round-trip to avoid its numerical error entirely.
  if (enable_quantized_all_reduce_ && tp_size_ > 1) {
    kernel::npu::quantized_all_reduce(
        tensor,
        *tp_group_,
        KernelConfig::get_instance().quantized_all_reduce_min_numel());
    return;
  }
#endif
  tp_group_->allreduce(tensor);
}

torch::Tensor PyCausalLM::tp_all_gather(const torch::Tensor& tensor,
                                        int64_t dim) {
  if (tp_group_ == nullptr) {
    return tensor;
  }
  auto gathered = tp_group_->allgather_base_sync(tensor);
  const int64_t world_size = tp_group_->world_size();
  const int64_t ndim = tensor.dim();
  if (dim < 0) {
    dim += ndim;
  }
  CHECK(dim >= 0 && dim < ndim)
      << "tensor-parallel gather dimension out of range: " << dim;
  std::vector<int64_t> permutation;
  permutation.reserve(static_cast<size_t>(ndim + 1));
  for (int64_t index = 1; index <= dim; ++index) {
    permutation.push_back(index);
  }
  permutation.push_back(0);
  for (int64_t index = dim + 1; index < ndim + 1; ++index) {
    permutation.push_back(index);
  }
  gathered = gathered.permute(permutation);
  auto output_shape = tensor.sizes().vec();
  output_shape[dim] *= world_size;
  return gathered.reshape(output_shape).contiguous();
}

torch::Tensor PyCausalLM::tp_all_to_all(const torch::Tensor& tensor,
                                        int64_t world_size) {
  CHECK(tp_group_ != nullptr)
      << "TP all-to-all requires its native process group";
  CHECK_EQ(world_size, tp_group_->world_size())
      << "TP all-to-all world-size mismatch";
  CHECK_EQ(world_size, tp_size_) << "TP all-to-all topology mismatch";
  CHECK_GT(tensor.dim(), 0);
  CHECK_EQ(tensor.size(0) % tp_group_->world_size(), 0);
  torch::Tensor input = tensor.contiguous();
  torch::Tensor output = torch::empty_like(input);
  tp_group_->all_to_all_single(output, input);
  return output;
}

torch::Tensor PyCausalLM::dp_all_gather(
    const torch::Tensor& tensor,
    const std::vector<int32_t>& execution_token_counts) {
  return parallel_state::gather(tensor, dp_group_, execution_token_counts);
}

void PyCausalLM::moe_tp_all_reduce(torch::Tensor& tensor) {
  if (moe_tp_group_ != nullptr) {
    moe_tp_group_->allreduce(tensor);
  }
}

void PyCausalLM::moe_ep_all_reduce(torch::Tensor& tensor) {
  if (moe_ep_group_ != nullptr) {
    moe_ep_group_->allreduce(tensor);
  }
}

#if defined(USE_MUSA)
void PyCausalLM::dsv41_b4q6_moe_ep_ipc_sum(torch::Tensor& tensor) {
  // The private replay fixes one full eight-rank TP/EP domain on one host.
  CHECK(tp_group_ != nullptr && moe_ep_group_ != nullptr);
  CHECK_EQ(dp_size_, 1);
  CHECK_EQ(cp_size_, 1);
  CHECK_EQ(moe_tp_size_, 1);
  CHECK_EQ(tp_group_->world_size(), 8);
  CHECK_EQ(moe_ep_group_->world_size(), tp_group_->world_size());
  CHECK_EQ(moe_ep_group_->rank(), tp_group_->rank());
  CHECK(tensor.device() == device_);
  CHECK(tensor.is_contiguous());
  CHECK_EQ(tensor.scalar_type(), torch::kFloat32);
  CHECK_EQ(tensor.dim(), 2);
  CHECK_GE(tensor.size(0), 1);
  CHECK_LE(tensor.size(0), 160);
  CHECK_EQ(tensor.size(1), model_args_.hidden_size());
  const std::optional<torch::Tensor> reduced =
      dsv41_allreduce_tp_custom(tp_group_, tensor);
  CHECK(reduced.has_value()) << "Fixed B4/Q6 EP sum requires TP8 IPC";
  tensor.copy_(*reduced);
}

torch::Tensor PyCausalLM::dsv41_b4q6_indexer_ipc_gather(torch::Tensor& picks) {
  CHECK(tp_group_ != nullptr);
  CHECK_EQ(dp_size_, 1);
  CHECK_EQ(cp_size_, 1);
  CHECK_EQ(tp_group_->world_size(), 8);
  CHECK(picks.device() == device_);
  CHECK(picks.is_contiguous());
  CHECK_EQ(picks.scalar_type(), torch::kInt32);
  CHECK_EQ(picks.dim(), 2);
  CHECK_GE(picks.size(0), 1);
  CHECK_LE(picks.size(0), 32);
  const std::optional<torch::Tensor> gathered =
      dsv41_allgather_custom(tp_group_, picks);
  CHECK(gathered.has_value()) << "Fixed B4/Q6 indexer gather requires TP8 IPC";
  return gathered->view({8 * picks.size(0), picks.size(1)});
}

std::optional<std::pair<torch::Tensor, torch::Tensor>>
PyCausalLM::dsv41_allreduce_mhc_post_norm(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (tp_group_ == nullptr) {
    return std::nullopt;
  }
  return dsv41_allreduce_mhc_post_norm_custom(tp_group_,
                                              input,
                                              opt_addend,
                                              residual,
                                              h_post,
                                              h_comb,
                                              h_pre,
                                              norm_w,
                                              eps);
}

namespace {
bool can_use_dsv41_w4a8_combine_ar_mhc(ProcessGroup* tp_group,
                                       ProcessGroup* moe_ep_group,
                                       int32_t dp_size,
                                       int32_t cp_size,
                                       int32_t moe_tp_size) {
  return tp_group != nullptr && moe_ep_group != nullptr && dp_size == 1 &&
         cp_size == 1 && moe_tp_size == 1 &&
         moe_ep_group->world_size() == tp_group->world_size() &&
         moe_ep_group->rank() == tp_group->rank();
}
}  // namespace

std::optional<std::pair<torch::Tensor, torch::Tensor>>
PyCausalLM::dsv41_w4a8_combine_ar_mhc(
    const torch::Tensor& expert_output,
    const torch::Tensor& expert_ids,
    const torch::Tensor& route_rows,
    const torch::Tensor& route_weights,
    int64_t first_expert,
    const std::optional<torch::Tensor>& opt_addend,
    const torch::Tensor& residual,
    const torch::Tensor& h_post,
    const torch::Tensor& h_comb,
    const std::optional<torch::Tensor>& h_pre,
    const std::optional<torch::Tensor>& norm_w,
    double eps) {
  if (!can_use_dsv41_w4a8_combine_ar_mhc(
          tp_group_, moe_ep_group_, dp_size_, cp_size_, moe_tp_size_)) {
    return std::nullopt;
  }
  return dsv41_w4a8_combine_ar_mhc_custom(tp_group_,
                                          expert_output,
                                          expert_ids,
                                          route_rows,
                                          route_weights,
                                          first_expert,
                                          opt_addend,
                                          residual,
                                          h_post,
                                          h_comb,
                                          h_pre,
                                          norm_w,
                                          eps);
}

int64_t PyCausalLM::dsv41_w4a8_combine_ar_mhc_max_rows(
    int64_t hidden_size) const {
  if (!can_use_dsv41_w4a8_combine_ar_mhc(
          tp_group_, moe_ep_group_, dp_size_, cp_size_, moe_tp_size_)) {
    return 0;
  }
  return dsv41_fused_mhc_max_rows_custom(tp_group_, hidden_size);
}

bool PyCausalLM::dsv41_allgather_argmax(torch::Tensor& packed_in,
                                        torch::Tensor& prev_out,
                                        torch::Tensor& tokens_out,
                                        int64_t step_col) {
  if (tp_group_ == nullptr) {
    return false;
  }
  return dsv41_allgather_argmax_custom(
      tp_group_, packed_in, prev_out, tokens_out, step_col);
}

std::optional<torch::Tensor> PyCausalLM::dsv41_allreduce_tp(
    torch::Tensor& input) {
  if (tp_group_ == nullptr) {
    return std::nullopt;
  }
  return dsv41_allreduce_tp_custom(tp_group_, input);
}

std::optional<torch::Tensor> PyCausalLM::dsv41_allgather(
    torch::Tensor& input,
    const std::optional<torch::Tensor>& output) {
  if (tp_group_ == nullptr) {
    return std::nullopt;
  }
  return dsv41_allgather_custom(tp_group_, input, output);
}
#endif

std::string PyCausalLM::moe_ep_comm_name() {
  // Callers probe this to decide whether the MC2 all-to-all kernels can run;
  // an absent group must read as "unavailable" (empty string), never throw.
  if (moe_ep_group_ == nullptr) {
    return std::string();
  }
  return moe_ep_group_->hccl_comm_name(/*init_comm=*/true);
}

int64_t PyCausalLM::moe_ep_rank() {
  // Ranks are fixed when the parallel groups are built; probing this for the
  // MC2 kernels must never throw, so an absent EP group reads as rank 0.
  return ep_rank_;
}

void PyCausalLM::eplb_batch_isend_irecv(const py::list& operation_types,
                                        const py::list& tensors,
                                        const py::list& remote_ranks) {
  CHECK_EQ(operation_types.size(), tensors.size())
      << "EPLB P2P operation types and tensors must align.";
  CHECK_EQ(operation_types.size(), remote_ranks.size())
      << "EPLB P2P operation types and remote ranks must align.";
  if (tensors.size() == 0) {
    return;
  }
  CHECK(eplb_group_ != nullptr)
      << "EPLB P2P transfer requires a dedicated EPLB process group.";
#if defined(USE_NPU)
  CHECK(eplb_p2p_work_ == nullptr) << "EPLB P2P transfer is already in flight.";
  std::vector<std::string> native_operation_types =
      operation_types.cast<std::vector<std::string>>();
  std::vector<torch::Tensor> native_tensors =
      tensors.cast<std::vector<torch::Tensor>>();
  std::vector<int64_t> native_remote_ranks =
      remote_ranks.cast<std::vector<int64_t>>();
  eplb_p2p_work_ = eplb_group_->batch_isend_irecv(
      native_operation_types, native_tensors, native_remote_ranks);
  CHECK(eplb_p2p_work_ != nullptr)
      << "EPLB P2P transfer returned no work handle.";
#else
  LOG(FATAL) << "EPLB P2P transfer is supported only on NPU.";
#endif
}

void PyCausalLM::eplb_wait_batch_isend_irecv() {
#if defined(USE_NPU)
  if (eplb_p2p_work_ == nullptr) {
    return;
  }
  CHECK(eplb_p2p_work_->wait()) << "EPLB P2P transfer failed.";
  eplb_p2p_work_.reset();
#else
  LOG(FATAL) << "EPLB P2P transfer is supported only on NPU.";
#endif
}

void PyCausalLM::share_lm_head(CausalLM& target_model) {
  py::gil_scoped_acquire gil;
  py_model_.attr(/*key=*/"share_lm_head")(
      dynamic_cast<PyCausalLM&>(target_model).py_model_);
}

void PyCausalLM::share_embed_tokens(CausalLM& target_model) {
  py::gil_scoped_acquire gil;
  py_model_.attr(/*key=*/"share_embed_tokens")(
      dynamic_cast<PyCausalLM&>(target_model).py_model_);
}

}  // namespace xllm
