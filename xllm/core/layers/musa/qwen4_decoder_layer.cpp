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

#include "layers/musa/qwen4_decoder_layer.h"

#include <glog/logging.h>
#include <musa_runtime.h>
#include <torch_musa/csrc/core/MUSAStream.h>

#include "util/env_var.h"
namespace xllm::kernel::musa {
void register_qwen4_route_probe(const void*, int);
void trace_qwen4_stage(const void*, const torch::Tensor&, int);
}

namespace {
struct Qwen4DecodeProf {
  bool enabled = false;
  int calls = 0;
  double ple_ms = 0, hc_ms = 0, gdn_ms = 0, qsa_ms = 0, moe_ms = 0;
  int gdn_cnt = 0, qsa_cnt = 0, n_tokens = 0;
  musaEvent_t e0 = nullptr, e1 = nullptr;
  Qwen4DecodeProf() {
    const char* env = std::getenv("XLLM_QWEN4_DECODE_PROFILE");
    enabled = (env != nullptr && env[0] == '1');
  }
  void ensure_events() {
    if (!e0) {
      musaEventCreate(&e0);
      musaEventCreate(&e1);
    }
  }
  double elapsed(musaStream_t s) {
    musaEventRecord(e1, s);
    musaEventSynchronize(e1);
    float ms = 0.0f;
    musaEventElapsedTime(&ms, e0, e1);
    return static_cast<double>(ms);
  }
};
Qwen4DecodeProf& qwen4_prof() {
  static thread_local Qwen4DecodeProf p;
  return p;
}
bool qwen4_prof_active(const torch::Device& dev,
                       const xllm::ModelInputParams& ip) {
  auto& p = qwen4_prof();
  if (!p.enabled || !ip.is_spec_verify) return false;
  musaStreamCaptureStatus st = musaStreamCaptureStatusNone;
  musaStreamIsCapturing(c10::musa::getCurrentMUSAStream(dev.index()), &st);
  return st == musaStreamCaptureStatusNone;
}
}  // namespace

#include <algorithm>
#include <vector>

#include "core/framework/config/disagg_pd_config.h"
#include "core/kernels/musa/attention_runner.h"
#include "core/kernels/musa/global_capture_instance.h"
#include "core/layers/musa/pcp_context.h"
#include "layers/musa/normalized_hidden_states.h"

namespace xllm {
namespace layer {
namespace {

// PCP splits token rows. Qwen4 QSA has no context-parallel kernel, matching
// vLLM, so attention and PLE run on the gathered sequence and the result is
// sliced back to this rank. GDN already continues the recurrent state.
torch::Tensor pcp_full_token_axis(const torch::Tensor& local,
                                  const musa_pcp::Context& context) {
  if (local.dim() <= 1) {
    return musa_pcp::gather_rows(local, context);
  }
  const int64_t token_dim = local.dim() - 1;
  auto token_first = local.transpose(0, token_dim).contiguous();
  auto gathered = musa_pcp::gather_rows(token_first, context);
  return gathered.transpose(0, token_dim).contiguous();
}

torch::Tensor& step_tokens_storage() {
  static torch::Tensor tokens;
  return tokens;
}

}  // namespace

void bind_qwen4_step_tokens(const torch::Tensor& tokens) {
  step_tokens_storage() = tokens;
}

const torch::Tensor& qwen4_step_tokens() { return step_tokens_storage(); }

Qwen4DecoderLayerImpl::Qwen4DecoderLayerImpl(const ModelContext& context,
                                             int32_t layer_id)
    : layer_id_(layer_id) {
  const auto& args = context.get_model_args();
  const auto& quant_args = context.get_quant_args();
  const auto& parallel_args = context.get_parallel_args();
  const auto& options = context.get_tensor_options();
  full_attention_ = is_full_attention_layer(args, layer_id_);
  CHECK_GT(args.hc_count(), 1);
  CHECK_GT(args.hc_lowrank(), 0);

  std::vector<int32_t> ple_layers = args.ple_layer_ids();
  std::sort(ple_layers.begin(), ple_layers.end());
  ple_layers.erase(std::unique(ple_layers.begin(), ple_layers.end()),
                   ple_layers.end());
  for (size_t index = 0; index < ple_layers.size(); ++index) {
    if (ple_layers[index] == layer_id_ + 1) {
      ple_ = register_module(
          "ple", Qwen4PLE(args, static_cast<int32_t>(index), options));
      break;
    }
  }

  attn_hc_ = register_module("attn_hyper_connection",
                             Qwen4GatedResidual(args.hc_count(),
                                                args.hidden_size(),
                                                args.hc_lowrank(),
                                                args.rms_norm_eps(),
                                                /*use_combine=*/true,
                                                options));
  mlp_hc_ = register_module("mlp_hyper_connection",
                            Qwen4GatedResidual(args.hc_count(),
                                               args.hidden_size(),
                                               args.hc_lowrank(),
                                               args.rms_norm_eps(),
                                               /*use_combine=*/true,
                                               options));
  if (full_attention_) {
    CHECK_GT(args.indexer_n_heads(), 0)
        << "Qwen4 full_attention layers are Qwen Sparse Attention";
    self_attn_ = register_module(
        "self_attn",
        Qwen4QSA(args, quant_args, parallel_args, options, layer_id_));
  } else {
    linear_attn_ = register_module(
        "linear_attn",
        Qwen3_5GatedDeltaNet(args, quant_args, parallel_args, options));
  }
  moe_ = register_module("mlp",
                         Qwen3_5FusedMoE(args,
                                         FusedMoEArgs{.is_gated = true},
                                         quant_args,
                                         parallel_args,
                                         options));
  if ((util::get_bool_env("XLLM_QWEN4_ROUTE_DIAG", false) ||
       util::get_bool_env("XLLM_QWEN4_STAGE_DIAG", false)) &&
      args.model_type() != "qwen4_moe_mtp") {
    kernel::musa::register_qwen4_route_probe(moe_.get(), layer_id_);
    if (layer_id_ == 0 && util::get_bool_env("XLLM_QWEN4_STAGE_DIAG", false))
      kernel::musa::register_qwen4_route_probe(attn_hc_.get(), layer_id_);
  }
}

void Qwen4DecoderLayerImpl::load_state_dict(const StateDict& state_dict) {
  if (ple_) {
    ple_->load_state_dict(state_dict.get_dict_with_prefix("ple."));
  }
  attn_hc_->load_state_dict(
      state_dict.get_dict_with_prefix("attn_hyper_connection."));
  mlp_hc_->load_state_dict(
      state_dict.get_dict_with_prefix("mlp_hyper_connection."));
  if (full_attention_) {
    self_attn_->load_state_dict(state_dict.get_dict_with_prefix("self_attn."));
  } else {
    linear_attn_->load_state_dict(
        state_dict.get_dict_with_prefix("linear_attn."));
  }
  moe_->load_state_dict(state_dict.get_dict_with_prefix("mlp."));
}

void Qwen4DecoderLayerImpl::verify_loaded_weights(
    const std::string& prefix) const {
  if (ple_) {
    ple_->verify_loaded_weights(prefix + "ple.");
  }
  attn_hc_->verify_loaded_weights(prefix + "attn_hyper_connection.");
  mlp_hc_->verify_loaded_weights(prefix + "mlp_hyper_connection.");
  if (full_attention_) {
    self_attn_->verify_loaded_weights(prefix + "self_attn.");
  } else {
    linear_attn_->verify_loaded_weights(prefix + "linear_attn.");
  }
  moe_->verify_loaded_weights();
}

torch::Tensor Qwen4DecoderLayerImpl::forward(
    torch::Tensor& x,
    std::optional<torch::Tensor>& residual,
    torch::Tensor& positions,
    const AttentionMetadata& attn_metadata,
    KVCache& kv_cache,
    const ModelInputParams& input_params,
    const torch::Tensor& mrope_cos_sin) {
  (void)residual;
  (void)mrope_cos_sin;
  const auto& cu = input_params.attention.host.q_cu_seq_lens;
  musa_pcp::Context* pcp = attn_metadata.pcp_context;
  const bool pcp_rows = pcp != nullptr && x.size(0) != pcp->row_offsets.back();
  static const bool diag = util::get_bool_env("XLLM_QWEN4_STAGE_DIAG", false);
  const bool verify_diag = diag && input_params.is_spec_verify;
  auto trace_stage = [&](const torch::Tensor& t, int stage) {
    if (verify_diag) kernel::musa::trace_qwen4_stage(moe_.get(), t, stage);
  };
  trace_stage(x, 0);
  const bool prof_on = qwen4_prof_active(x.device(), input_params);
  musaStream_t prof_stream =
      prof_on ? c10::musa::getCurrentMUSAStream(x.device().index()).stream()
              : nullptr;
  if (prof_on) {
    auto& p = qwen4_prof();
    p.ensure_events();
    if (p.gdn_cnt + p.qsa_cnt == 0) p.n_tokens = static_cast<int>(x.size(0));
    musaEventRecord(p.e0, prof_stream);
  }
  if (ple_) {
    if (attn_metadata.enable_cuda_graph &&
        (input_params.meta.batch_forward_type.is_decode() ||
         input_params.is_spec_verify)) {
      x = ple_->forward_decode_graph(x, kv_cache.get_ple_state());
    } else if (xllm::kernel::musa::has_padded_piecewise_rows()) {
      const auto& slot_ids = input_params.embedding.linear_state_ids;
      CHECK_EQ(slot_ids.size(), 1);
      if (xllm::runtime::musa::GlobalCaptureInstance::get_instance()
              .is_capturing()) {
        using xllm::kernel::musa::piecewise_runner_tensor;
        auto output = torch::empty_like(x);
        auto input = piecewise_runner_tensor(x);
        auto out = piecewise_runner_tensor(output);
        const auto tokens = qwen4_step_tokens();
        const auto ple_cache = kv_cache.get_ple_state();
        const auto read_indices =
            input_params.embedding.linear_state_read_indices;
        xllm::kernel::musa::prefill_with_optional_piecewise_capture(
            [this, input, out, tokens, positions, ple_cache, read_indices](
                const xllm::kernel::musa::AttentionReplayParams& replay) {
              const auto* live_slots = musa_pcp::single_checkpoint_slots();
              CHECK(live_slots != nullptr);
              const int64_t live_rows = replay.actual_num_tokens;
              CHECK_GT(live_rows, 0);
              CHECK_GE(input.size(0), live_rows);
              CHECK_GE(out.size(0), live_rows);
              auto live_input = input.narrow(0, 0, live_rows);
              auto live_out = out.narrow(0, 0, live_rows);
              auto live_tokens = tokens;
              if (live_tokens.defined() && live_tokens.numel() > live_rows) {
                live_tokens = live_tokens.reshape({-1}).narrow(0, 0, live_rows);
              }
              auto live_positions = positions;
              if (live_positions.defined()) {
                if (live_positions.dim() == 1 &&
                    live_positions.size(0) > live_rows) {
                  live_positions = live_positions.narrow(0, 0, live_rows);
                } else if (live_positions.dim() >= 2 &&
                           live_positions.size(-1) > live_rows) {
                  live_positions = live_positions.narrow(-1, 0, live_rows);
                }
              }
              if (ple_cache.defined()) {
                // PD needs the serialized PLE row even when the next chunk
                // switches to eager execution. Never reuse capture-time IDs.
                CHECK_EQ(live_slots->size(), 1);
                CHECK(replay.attn_metadata != nullptr);
                const auto& lengths = replay.attn_metadata->kv_seq_lens_vec;
                CHECK_EQ(lengths.size(), 1);
                CHECK(read_indices.defined());
                CHECK_EQ(read_indices.numel(), 1);
                live_out.copy_(
                    ple_->forward_with_cache(live_input,
                                             live_tokens,
                                             {},
                                             live_positions,
                                             *live_slots,
                                             {read_indices.item<int32_t>()},
                                             {0, lengths.front()},
                                             ple_cache,
                                             /*is_spec_verify=*/false));
                return std::make_tuple(out, std::nullopt);
              }
              live_out.copy_(ple_->forward(live_input,
                                           live_tokens,
                                           {},
                                           live_positions,
                                           /*is_spec_verify=*/false,
                                           *live_slots));
              return std::make_tuple(out, std::nullopt);
            },
            output);
        x = std::move(output);
      } else {
        x = ple_->warmup_prefill(
            x, qwen4_step_tokens(), cu, positions, slot_ids);
      }
    } else if (pcp_rows) {
      auto full_x = musa_pcp::gather_rows(x, *pcp);
      auto full_positions = pcp_full_token_axis(positions, *pcp);
      const std::vector<int32_t> full_cu = {
          0, static_cast<int32_t>(full_x.size(0))};
      // The gathered rows are one sequence; keep its live linear-state slot so
      // the interior checkpoint plan resolves for this rank.
      const auto& all_slots = input_params.embedding.linear_state_ids;
      const std::vector<int32_t> slot_ids =
          all_slots.size() == 1 ? all_slots : std::vector<int32_t>{};
      const torch::Tensor ple_cache = kv_cache.get_ple_state();
      torch::Tensor full_out;
      if (ple_cache.defined()) {
        full_out = ple_->forward_with_cache(
            full_x,
            qwen4_step_tokens(),
            full_cu,
            full_positions,
            slot_ids,
            input_params.embedding.linear_state_read_ids,
            input_params.attention.host.kv_seq_lens,
            ple_cache,
            /*is_spec_verify=*/false);
      } else {
        full_out = ple_->forward(full_x,
                                 qwen4_step_tokens(),
                                 full_cu,
                                 full_positions,
                                 /*is_spec_verify=*/false,
                                 slot_ids);
      }
      x = musa_pcp::shard_rows(full_out, *pcp, /*dim=*/0);
    } else {
      // Packed verify owns one PLE history. Take its live rows directly
      // instead of interpreting the builder's cumulative host lengths twice.
      const auto& slot_ids = input_params.embedding.linear_state_ids;
      const torch::Tensor ple_cache = kv_cache.get_ple_state();
      if (ple_cache.defined()) {
        x = ple_->forward_with_cache(
            x,
            qwen4_step_tokens(),
            cu,
            positions,
            slot_ids,
            input_params.embedding.linear_state_read_ids,
            input_params.attention.host.kv_seq_lens,
            ple_cache,
            input_params.is_spec_verify,
            input_params.meta.is_graph_warmup);
      } else if (input_params.is_spec_verify) {
        x = ple_->forward(
            x, qwen4_step_tokens(), {}, positions, true, slot_ids);
      } else {
        x = ple_->forward(
            x, qwen4_step_tokens(), cu, positions, false, slot_ids);
      }
    }
  }
  if (prof_on) {
    auto& p = qwen4_prof();
    p.ple_ms += p.elapsed(prof_stream);
    musaEventRecord(p.e0, prof_stream);
  }
  if (ple_) trace_stage(x, 1);
  auto attention = attn_hc_->mix(x);
  trace_stage(attention.block_input, 2);
  if (prof_on) {
    auto& p = qwen4_prof();
    p.hc_ms += p.elapsed(prof_stream);
    musaEventRecord(p.e0, prof_stream);
  }
  torch::Tensor attention_out;
  if (full_attention_) {
    if (pcp_rows) {
      auto full_input = musa_pcp::gather_rows(attention.block_input, *pcp);
      auto full_positions = pcp_full_token_axis(positions, *pcp);
      const int32_t n = static_cast<int32_t>(full_input.size(0));
      const std::vector<int32_t> full_cu = {0, n};
      AttentionMetadata full_meta = attn_metadata;
      full_meta.pcp_context = nullptr;
      if (pcp->global_slot_mapping.defined() &&
          pcp->global_slot_mapping.numel() == n) {
        full_meta.slot_mapping = pcp->global_slot_mapping;
      }
      if (pcp->batch_size == 1 && !input_params.attention.host.kv_seq_lens.empty()) {
        const int32_t total_kv = input_params.attention.host.kv_seq_lens[0];
        const int32_t history = std::max(0, total_kv - n);
        full_meta.is_prefill = history == 0;
        full_meta.is_chunked_prefill = history > 0;
        full_meta.max_query_len = n;
        full_meta.max_seq_len = total_kv;
        full_meta.total_kv_len = total_kv;
        full_meta.q_seq_lens_vec = {n};
        full_meta.kv_seq_lens_vec = {total_kv};
        const auto idx_opt = torch::TensorOptions()
                                 .dtype(torch::kInt32)
                                 .device(full_input.device());
        full_meta.q_cu_seq_lens = torch::tensor(std::vector<int32_t>{0, n}, idx_opt);
        full_meta.kv_cu_seq_lens = torch::tensor(std::vector<int32_t>{0, total_kv}, idx_opt);
        full_meta.q_seq_lens = torch::tensor(std::vector<int32_t>{n}, idx_opt);
        full_meta.kv_seq_lens = torch::tensor(std::vector<int32_t>{total_kv}, idx_opt);
        full_meta.fa3_metadata.fa3_scheduler_metadata = torch::Tensor();
      }
      auto full_out = self_attn_->forward(
          full_input, full_positions, full_cu, kv_cache, full_meta);
      attention_out = musa_pcp::shard_rows(full_out, *pcp, /*dim=*/0);
    } else {
      attention_out = self_attn_->forward(
          attention.block_input, positions, cu, kv_cache, attn_metadata);
    }
  } else if (pcp_rows) {
    // Rank 0's prefix matches a single-GPU prefill of the same tokens. The
    // Mate continuation on rank 1 does not match the tail of that prefill
    // (Qwen4 has 32 value heads; the Qwen3.8 handoff stays on its own path).
    // Both ranks gather so the collective stays paired. Rank 0 then runs only
    // its prefix. Rank 1 reruns the whole sequence and keeps its own tail, so
    // the spliced output is the full-sequence result and its recurrent state
    // is the one decode reads.
    auto full_input = musa_pcp::gather_rows(attention.block_input, *pcp);
    AttentionMetadata meta = attn_metadata;
    meta.pcp_context = nullptr;
    NormalizedHiddenStates normed;
    const bool synchronize_mate_prefill =
        DisaggPDConfig::get_instance().enable_disagg_pd();
    if (pcp->cp_rank == 0) {
      normed.values = attention.block_input;
      attention_out = linear_attn_->forward(
          normed, meta, kv_cache, input_params, synchronize_mate_prefill);
    } else {
      const int32_t n = static_cast<int32_t>(full_input.size(0));
      int32_t history = 0;
      if (!attn_metadata.kv_seq_lens_vec.empty()) {
        history = attn_metadata.kv_seq_lens_vec[0] - n;
        if (history < 0) {
          history = 0;
        }
      }
      meta.is_prefill = history == 0;
      meta.is_chunked_prefill = history > 0;
      meta.max_query_len = n;
      meta.max_seq_len = history + n;
      meta.total_kv_len = history + n;
      meta.q_seq_lens_vec = {n};
      meta.kv_seq_lens_vec = {history + n};
      const auto idx_opt = torch::TensorOptions()
                               .dtype(torch::kInt32)
                               .device(full_input.device());
      meta.q_cu_seq_lens = torch::tensor(std::vector<int32_t>{0, n}, idx_opt);
      meta.kv_cu_seq_lens =
          torch::tensor(std::vector<int32_t>{0, history + n}, idx_opt);
      meta.q_seq_lens = torch::tensor(std::vector<int32_t>{n}, idx_opt);
      meta.kv_seq_lens =
          torch::tensor(std::vector<int32_t>{history + n}, idx_opt);
      meta.has_initial_states = torch::full({1},
                                            history > 0,
                                            torch::TensorOptions()
                                                .dtype(torch::kBool)
                                                .device(full_input.device()));
      normed.values = full_input;
      auto full_out = linear_attn_->forward(
          normed, meta, kv_cache, input_params, synchronize_mate_prefill);
      attention_out = musa_pcp::shard_rows(full_out, *pcp, /*dim=*/0);
    }
  } else {
    NormalizedHiddenStates normed;
    normed.values = attention.block_input;
    const bool synchronize_mate_prefill =
        DisaggPDConfig::get_instance().enable_disagg_pd();
    attention_out = linear_attn_->forward(normed,
                                          attn_metadata,
                                          kv_cache,
                                          input_params,
                                          synchronize_mate_prefill);
  }
  if (prof_on) {
    auto& p = qwen4_prof();
    double ms = p.elapsed(prof_stream);
    if (full_attention_) {
      p.qsa_ms += ms;
      p.qsa_cnt++;
    } else {
      p.gdn_ms += ms;
      p.gdn_cnt++;
    }
    musaEventRecord(p.e0, prof_stream);
  }
  trace_stage(attention_out, full_attention_ ? 4 : 3);
  auto mlp = mlp_hc_->combine_and_mix(
      attention.streams, attention_out, attention.injection);
  if (prof_on) {
    auto& p = qwen4_prof();
    p.hc_ms += p.elapsed(prof_stream);
    musaEventRecord(p.e0, prof_stream);
  }
  trace_stage(mlp.block_input, 5);
  auto mlp_out = moe_->forward(mlp.block_input, input_params);
  trace_stage(mlp_out, 6);
  if (prof_on) {
    auto& p = qwen4_prof();
    p.moe_ms += p.elapsed(prof_stream);
    musaEventRecord(p.e0, prof_stream);
  }
  if (next_attn_hc_ != nullptr) {
    x = mlp_hc_->combine_and_prenorm_next(
        mlp.streams, mlp_out, mlp.injection, next_attn_hc_);
  } else {
    x = mlp_hc_->combine(mlp.streams, mlp_out, mlp.injection);
  }
  if (prof_on) {
    auto& p = qwen4_prof();
    p.hc_ms += p.elapsed(prof_stream);
    if (p.gdn_cnt + p.qsa_cnt >= 40) {
      p.calls++;
      if (p.calls <= 120 || (p.calls % 5 == 0)) {
        double tot = p.ple_ms + p.hc_ms + p.gdn_ms + p.qsa_ms + p.moe_ms;
        LOG(INFO) << "[QWEN4_DECODE_PROF] call=" << p.calls
                  << " N=" << p.n_tokens
                  << " verify=" << input_params.is_spec_verify
                  << " total_ms=" << tot << " PLE=" << p.ple_ms
                  << " HC=" << p.hc_ms << " GDN30=" << p.gdn_ms
                  << " QSA10=" << p.qsa_ms << " MoE40=" << p.moe_ms;
      }
      p.ple_ms = p.hc_ms = p.gdn_ms = p.qsa_ms = p.moe_ms = 0;
      p.gdn_cnt = p.qsa_cnt = 0;
    }
  }
  trace_stage(x, 7);
  return x;
}

}  // namespace layer
}  // namespace xllm
