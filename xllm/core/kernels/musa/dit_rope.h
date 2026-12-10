/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#pragma once

#include <torch/torch.h>

#include <cstdint>
#include <utility>

namespace xllm::kernel::musa {

// Q/K are single-batch BSHD BF16. Cosine and sine are FP32 per-token
// tables, so text and arbitrary image-block positions share this path.
std::pair<torch::Tensor, torch::Tensor> dit_interleaved_rope_bf16(
    const torch::Tensor& query,
    const torch::Tensor& key,
    const torch::Tensor& cosine,
    const torch::Tensor& sine);

// Fused QKV split + QK RMSNorm (FP32 stats) + FP32 interleaved RoPE +
// BHSD scatter directly into preallocated k_dst / v_dst at [:, :, kv_offset:].
// Returns q_out [B, 32, S, 128] contiguous BF16.
torch::Tensor dit_fused_qkv_qknorm_rope_kv_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset,
    float eps);


torch::Tensor dit_fused_qkv_qknorm_rope_kv_pair_bf16(
    const torch::Tensor& projected_pair,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cos_pos,
    const torch::Tensor& sin_pos,
    const torch::Tensor& cos_neg,
    const torch::Tensor& sin_neg,
    torch::Tensor& k_pos,
    torch::Tensor& v_pos,
    int64_t kv_offset_pos,
    torch::Tensor& k_neg,
    torch::Tensor& v_neg,
    int64_t kv_offset_neg,
    float eps);

// Wave 3A: Fused QKV split + QK RMSNorm + FP32 interleaved RoPE + direct pack
// into packed Ulysses All-to-All send buffer [P, 3, H_loc, S_loc, 128] BF16.
torch::Tensor dit_fused_qkv_qknorm_rope_sp_pack_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    int64_t sp_size,
    float eps);

// Wave 3A: Unpack All-to-All recv buffer [P, 3, H_loc, S_loc, 128] BF16 into
// q_out [1, H_loc, P*S_loc, 128] and preallocated head-sharded k_dst/v_dst
// [1, H_loc, kv_len, 128] at kv_offset.
torch::Tensor dit_sp_unpack_qkv_to_kvcache_bf16(
    const torch::Tensor& recv_buf,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset);

// Wave 3A: Pack head-sharded attention output [1, H_loc, P*S_loc, 128] BF16
// (arbitrary BHSD/BSHD strides with stride(-1)==1) into All-to-All send buffer
// [P, H_loc, S_loc, 128] contiguous BF16.
torch::Tensor dit_sp_pack_attn_out_bf16(
    const torch::Tensor& attn_out,
    int64_t sp_size);


// Wave 3A MTLink IPC fast-path: write packed QKV directly into preallocated
// local IPC staging buffer [P, 3, H_loc, S_loc, 128] BF16 (0 allocations).
void dit_fused_qkv_qknorm_rope_sp_pack_into_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    int64_t sp_size,
    float eps,
    void* dst_staging,
    int64_t dst_staging_bytes);

// Wave 3A MTLink IPC fast-path: single-kernel lock-free barrier + cyclic P2P
// pull over MTLink directly into q_out [1, H_loc, P*S_loc, 128] and
// preallocated head-sharded k_dst/v_dst [1, H_loc, kv_len, 128] at kv_offset.
torch::Tensor dit_sp_ipc_pull_unpack_qkv_to_kvcache_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset);

// Wave 3A MTLink IPC fast-path: pack attention output [1, H_loc, P*S_loc, 128]
// directly into preallocated local IPC staging [P, H_loc, S_loc, 128] BF16.
void dit_sp_pack_attn_out_into_bf16(
    const torch::Tensor& attn_out,
    int64_t sp_size,
    void* dst_staging,
    int64_t dst_staging_bytes);

// Wave 3A MTLink IPC fast-path: single-kernel lock-free barrier + cyclic P2P
// pull over MTLink directly into BSHD [1, S_loc, (P*H_loc)*128] BF16
// (eliminates both MCCL All-to-All and dit_bhsd_to_bshd_bf16).
torch::Tensor dit_sp_ipc_pull_attn_out_bshd_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    int64_t slot_bytes,
    const torch::TensorOptions& options);


// Wave 3B MTLink 2-slot P2P PUSH fast-path: write packed QKV directly to
// peers' slot-0 staging [P, 3, H_loc, S_loc, 128], then 1-barrier local unpack.
void dit_fused_qkv_qknorm_rope_sp_push_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t slot_bytes,
    float eps);

torch::Tensor dit_sp_ipc_unpack_local_qkv_bf16(
    void* const* peer_signals,
    void* local_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset);

void dit_sp_pack_attn_out_push_bf16(
    const torch::Tensor& attn_out,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t slot_bytes);

torch::Tensor dit_sp_ipc_unpack_local_attn_out_bshd_bf16(
    void* const* peer_signals,
    void* local_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t s_loc,
    int64_t h_loc,
    int64_t slot_bytes,
    const torch::TensorOptions& options);

// Wave 3B 2D Sparse Attention Mode 1: 2x2 Uniform Spatial KV-Pooling on 128x128.
// Keeps prefix [0, prefix) exact and avg-pools [prefix, prefix+16384) -> 4096.
std::pair<torch::Tensor, torch::Tensor> dit_2d_pool2x2_kv_bf16(
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    int64_t prefix);

// Wave 3B 2D Sparse Attention Mode 2/3/4: 16-tile (4x4 of 32x32) Local-Halo
// (mode 2: 48x48 + 880 global; mode 3: 64x64 + 768; mode 4: 40x40 + 924).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
dit_2d_sparse_pack_qkv_bf16(
    const torch::Tensor& q_target,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    int64_t prefix,
    int32_t mode);

torch::Tensor dit_2d_sparse_unpack_out_bf16(const torch::Tensor& out_tiles);


// Wave 4A: Zero-Unpack Direct-Push MTLink P2P SP IPC (16B coalesced cyclic ring)
void dit_fused_qkv_qknorm_rope_sp_direct_push_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t qkv_base_bytes,
    int64_t k_rel_bytes,
    int64_t v_rel_bytes,
    int64_t kv_len,
    int64_t prefix,
    float eps);

void dit_sp_ipc_barrier_prefix_copy_bf16(
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    const torch::Tensor& k_prefix_src,
    const torch::Tensor& v_prefix_src,
    void* local_k_dst,
    void* local_v_dst,
    int64_t kv_len,
    int64_t prefix,
    int64_t h_loc);

void dit_sp_attn_out_direct_push_bshd_bf16(
    const torch::Tensor& attn_out,
    void* const* peer_staging,
    int32_t rank,
    int32_t sp_size,
    int64_t out_base_bytes);

void dit_sp_ipc_barrier_phase(
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    const torch::Device& device,
    int32_t num_blocks = 1,
    void* raw_stream = nullptr);

// Wave 6 Track 1: High-throughput SP Direct Push V2 (token-tiled STWT bursts,
// peer-interleaved scheduling, parallel prefix copy, NO_CFI 1-CTA / fused leader barrier).
// sync_mode: 0 = fast (1cta_ZERO / Fused NOF+ZERO), 1 = safe (1cta_post stream-drain + 1-thr flushInv_byp).
void dit_fused_qkv_qknorm_rope_sp_direct_push_v2_bf16(
    const torch::Tensor& projected,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    const torch::Tensor& k_prefix_src,
    const torch::Tensor& v_prefix_src,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t qkv_base_bytes,
    int64_t k_rel_bytes,
    int64_t v_rel_bytes,
    int64_t kv_len,
    int64_t prefix,
    float eps,
    int32_t sync_mode);

void dit_sp_attn_out_direct_push_bshd_v2_bf16(
    const torch::Tensor& attn_out,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t out_base_bytes,
    int32_t sync_mode);

// Wave 4A Blueprint A1: Dual-Stream 2-Head-Group SP IPC kernels
void dit_fused_qkv_qknorm_rope_sp_pack_group_into_bf16(
    const torch::Tensor& projected_group,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& cosine,
    const torch::Tensor& sine,
    int64_t sp_size,
    int64_t h_half,
    float eps,
    void* dst_staging,
    int64_t dst_staging_bytes);

void dit_sp_ipc_pull_unpack_qkv_group_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t slot_offset_bytes,
    int64_t s_loc,
    int64_t h_half,
    int64_t h_offset,
    torch::Tensor& q_out_group,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset,
    int32_t num_blocks,
    void* raw_stream);

void dit_sp_pack_attn_out_group_into_bf16(
    const torch::Tensor& attn_out_group,
    int64_t sp_size,
    void* dst_staging,
    int64_t dst_staging_bytes);

void dit_sp_ipc_pull_attn_out_group_bshd_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t slot_offset_bytes,
    int64_t s_loc,
    int64_t h_loc,
    int64_t h_half,
    int64_t h_offset,
    torch::Tensor& out_bshd,
    int32_t num_blocks,
    void* raw_stream);


// Wave 4A-v2: Zero-Pack mm_out(IPC) + Fused 8-Peer-MLP Pull+QKNorm+RoPE + Cyclic Pull AttnOut
torch::Tensor dit_sp_ipc_zpull_qknorm_rope_unpack_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t qkv_slot_offset_bytes,
    int64_t s_loc,
    int64_t h_loc,
    const torch::Tensor& q_norm_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& full_cosine,
    const torch::Tensor& full_sine,
    torch::Tensor& k_dst,
    torch::Tensor& v_dst,
    int64_t kv_offset,
    float eps);

torch::Tensor dit_sp_ipc_pull_attn_out_bshd_phase_bf16(
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int32_t sp_size,
    int32_t phase,
    int64_t out_slot_offset_bytes,
    int64_t s_loc,
    int64_t h_loc,
    const torch::TensorOptions& options);


// Wave 4B Track B2: Zero-Tint 2-Call Native FA Split KV Pack & Fused LSE Merge
// mode 10: 48x48 local + 4x4 strided global (880 tokens, bias=+ln(16))
// mode 11: 48x48 local + 2x2 strided global (3520 tokens, bias=+ln(4))
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
dit_2d_sparse_pack_qkv_split_bf16(
    const torch::Tensor& q_target,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    int64_t prefix,
    int32_t mode);

torch::Tensor dit_2d_sparse_lse_merge_unpack_out_bf16(
    const torch::Tensor& out_loc,
    const torch::Tensor& lse_loc,
    const torch::Tensor& out_glb,
    const torch::Tensor& lse_glb,
    float glb_lse_bias);

// Wave 8 Track B4: 2-Rank CFG P2P IPC direct exchange + fused CFG combine &
// Euler update (replaces 42ms MCCL AllGather in CFG2xSP4 with 1-CTA <5us P2P,
// 2 ping-pong slots, 100% MUSA Graph capture-safe).
std::pair<torch::Tensor, torch::Tensor> dit_cfg_ipc_exchange_bf16(
    const torch::Tensor& local_noise,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int64_t slot_bytes);

torch::Tensor dit_cfg_ipc_combine_euler_bf16(
    const torch::Tensor& sample,
    const torch::Tensor& local_noise,
    const torch::Tensor& delta_sigma,
    float cfg_scale,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int64_t slot_bytes);

// Wave 8 Track A3+B4: 2-Rank CFG P2P IPC combine + in-place FP32 latent
// accumulation + BF16 output (100% MUSA Graph capture-safe).
torch::Tensor dit_cfg_ipc_combine_euler_fp32_acc_bf16(
    torch::Tensor& latents_f32,
    const torch::Tensor& local_noise,
    const torch::Tensor& delta_sigma,
    float cfg_scale,
    void* const* peer_staging,
    void* const* peer_signals,
    int32_t rank,
    int64_t slot_bytes);

}  // namespace xllm::kernel::musa
