#pragma once
#include <torch/torch.h>
#include <cstdlib>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace xllm::kernel::musa {

torch::Tensor v13_gather_cache_vec4(const torch::Tensor& cache,
                                    const torch::Tensor& block_table,
                                    int64_t sequence_index,
                                    int64_t kv_len);

torch::Tensor v13_gather_cache_visible_vec4(const torch::Tensor& cache,
                                            const torch::Tensor& block_table,
                                            const torch::Tensor& visible,
                                            int64_t capacity);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_prenorm_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const std::string& library_directory,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps);

torch::Tensor v13_shared_swiglu_qdq_split(const torch::Tensor& gate_up,
                                          double limit);

std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_split2(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    int64_t q_dim,
    double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mhc_bf16_rms_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& raw_mixes_bf16,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps);

std::pair<torch::Tensor, torch::Tensor> v13_paged_engram_hash(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const std::optional<torch::Tensor>& lookback);

// W4-B: Fused inverse RoPE + (optional block32 QDQ) + transpose [N,64,512] -> [8*N,4096]
// + exact quant128 power-of-two FP8 quantization for wo_a grouped MATE FP8 GEMM.
std::pair<torch::Tensor, torch::Tensor> v13_out_rope_transpose_quant128_fp8(
    const torch::Tensor& attention,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    bool do_block32_qdq);

// W4-B: Fused transpose [8,N,1024] BF16 -> [N,8192] FP8 + exact quant128 power-of-two scale
// for o_b MATE FP8 GEMM (zero intermediate BF16 transpose copy).
std::pair<torch::Tensor, torch::Tensor> v13_transpose_quant128_fp8(
    const torch::Tensor& low_grouped);

// Wave 5A (Claude R25): one-launch fused paged-index commit/gather/ring-read.
void v13_paged_scatter_commit(const torch::Tensor& cache,
                              const torch::Tensor& table,
                              const torch::Tensor& values,
                              const torch::Tensor& rows,
                              int64_t rows_ratio);

torch::Tensor v13_paged_gather(const torch::Tensor& cache,
                               const torch::Tensor& table,
                               int64_t committed,
                               const torch::Tensor& visible,
                               int64_t capacity);

torch::Tensor v13_paged_ring_read(const torch::Tensor& cache,
                                  const torch::Tensor& table,
                                  int64_t previous,
                                  int64_t window);
void v13_paged_ring_read_into(const torch::Tensor& cache,
                              const torch::Tensor& table,
                              int64_t previous,
                              int64_t window,
                              torch::Tensor output);

// Wave 5A: Fused ViT BF16 kernels (RMSNorm fp32-weight, QKV+2D-RoPE+BSHD->BHSD, SwiGLU).
torch::Tensor v13_vit_rmsnorm(const torch::Tensor& x,
                              const torch::Tensor& weight_fp32,
                              double eps = 1e-6);

torch::Tensor v13_vit_add_bias_rmsnorm_inplace(torch::Tensor& x,
                                               const torch::Tensor& bias_bf16,
                                               const torch::Tensor& weight_fp32,
                                               double eps = 1e-6);

torch::Tensor v13_mk_vit_add_rmsnorm_inplace(torch::Tensor& x,
                                             const torch::Tensor& add_bf16,
                                             const torch::Tensor& weight_fp32,
                                             double eps = 1e-6);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_vit_qkv_rope_split(const torch::Tensor& qkv,
                       const torch::Tensor& cos_fp32,
                       const torch::Tensor& sin_fp32,
                       int64_t batch,
                       int64_t seq_len,
                       int64_t heads,
                       int64_t head_dim);

torch::Tensor v13_vit_swiglu(const torch::Tensor& projected);

// Wave 5B-1: Fused BF16->FP32 MoE Gate GEMV + Vision-Bias-Aware TopK.
torch::Tensor v13_dsv41_gate_gemv_bf16_fp32(const torch::Tensor& input,
                                            const torch::Tensor& weight_bf16);

std::tuple<torch::Tensor, torch::Tensor> v13_dsv41_gate_topk_vbias(
    const torch::Tensor& logits,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    int64_t topk,
    bool normalize,
    double scale);

// Wave 5B-2: Fused Decode mHC + RMSNorm kernels (M <= 96).
torch::Tensor v13_mhc_pre_combine_rmsnorm(const torch::Tensor& residual,
                                          const torch::Tensor& carried_pre,
                                          const torch::Tensor& norm_weight,
                                          double eps);

torch::Tensor v13_mhc_post_fast(const torch::Tensor& value,
                                const torch::Tensor& residual,
                                const torch::Tensor& post,
                                const torch::Tensor& comb);

std::tuple<torch::Tensor, torch::Tensor> v13_mhc_post_and_pre_norm(
    const torch::Tensor& value,
    const torch::Tensor& residual,
    const torch::Tensor& attn_post,
    const torch::Tensor& attn_comb,
    const torch::Tensor& attn_pre,
    const torch::Tensor& norm_weight,
    double eps);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mhc_dot_sinkhorn_decode(const torch::Tensor& residual_flat,
                            const torch::Tensor& fn_bf16,
                            const torch::Tensor& scale,
                            const torch::Tensor& base,
                            double norm_eps,
                            int64_t sinkhorn_iters,
                            double sinkhorn_eps);

// Wave 5B-4: Skinny M<=24 FP8-E4M3 block32 x BF16 GEMV (2x less HBM reads!).
torch::Tensor v13_fp8_block32_gemm_bf16(const torch::Tensor& input_bf16,
                                        const torch::Tensor& weight_fp8,
                                        const torch::Tensor& scale_fp32);

// Wave 5B-6: TP8-sharded fused DSpark Markov greedy argmax.
std::tuple<torch::Tensor, torch::Tensor> v13_dspark_markov_local_argmax(
    const torch::Tensor& base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits);

torch::Tensor v13_dspark_reduce_tp_argmax(const torch::Tensor& gathered_vals,
                                          const torch::Tensor& gathered_idxs);

// Wave 5C-OPT6: Zero-overhead local-shard Markov argmax directly into [B, 4] int32
// IPC-aligned packet, and fused global TP argmax directly from [world, B, 4] packet!
void v13_dspark_markov_local_pack_argmax(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out);

// Shared W10E_TREE_2L batch-range gate matching dspark_worker_impl / dspark_native
inline int32_t w10e_tree_2l_active_for_batch(int64_t num_reqs, int64_t per_req_q) {
  static const bool w10e_en = []() {
    const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L");
    return e != nullptr && e[0] == '1';
  }();
  static const bool w8o_en = []() {
    const char* e = std::getenv("XLLM_DSV41_W8O_TREE_2B");
    return e != nullptr && e[0] == '1';
  }();
  static const int64_t min_b = []() {
    const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MIN_B");
    return (e && e[0]) ? std::stoll(e) : int64_t{1};
  }();
  static const int64_t max_b = []() {
    const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_MAX_B");
    return (e && e[0]) ? std::stoll(e) : int64_t{16};
  }();
  static const int64_t q10_max_b = []() {
    const char* e = std::getenv("XLLM_DSV41_W10E_TREE_2L_Q10_MAX_B");
    return (e && e[0]) ? std::stoll(e) : int64_t{0};
  }();
  if (!w10e_en || !w8o_en || num_reqs <= 0) return 0;
  if (per_req_q == 10) {
    return (q10_max_b > 0 && num_reqs >= min_b && num_reqs <= max_b &&
            num_reqs <= q10_max_b && (num_reqs * 10 <= 128))
               ? 1
               : 0;
  }
  static const bool mk_ng_t2l = []() {
    const char* e = std::getenv("XLLM_DSV41_MK_NG_TREE2L");
    return e == nullptr || !(e[0] == '0' && e[1] == '\0');
  }();
  if (per_req_q == 6 || per_req_q == 8) {
    const int64_t eff_min_b = mk_ng_t2l ? int64_t{1} : min_b;
    return (num_reqs >= eff_min_b && num_reqs <= max_b) ? 1 : 0;
  }
  return 0;
}

// W8O_TREE_2B_KERNELS: Free-Markov Top-2 local pack + TP reduce, Indexer score fixup, R1 scatter starts
void v13_mk_dspark_markov_local_pack_top4(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out);

void v13_mk_dspark_reduce_tp_top4_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& top4_out);

inline int32_t& v13_mk_dspark_wide_variant_tls() {
  static thread_local int32_t v = 0;
  return v;
}

void v13_w8o_dspark_markov_local_pack_top2(
    const torch::Tensor& local_base_logits,
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out);

// W8T_KERNEL_DECLS
void v13_w8o_dspark_reduce_tp_top2_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_out,
    torch::Tensor& tokens_out,
    float low_conf_margin = 0.0f,
    const std::optional<torch::Tensor>& margin0_out = std::nullopt);

// W10E_REDUCE_TP_TOP2_LEAF1_DECL
void v13_w10e_dspark_reduce_tp_top2_leaf1(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& tokens_out,
    float t1_margin);

void v13_w8t_dspark_reduce_tp_top2_depth1(
    const torch::Tensor& gathered_packed,
    const torch::Tensor& margin0_in,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_inout,
    torch::Tensor& best_depth_out,
    torch::Tensor& tokens_out,
    float low_conf_margin,
    float d1_margin_bias);

// W9R_TREE3B_Q10_DECL
void v13_w9r_dspark_reduce_tp_top2_depth1_3b(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_out,
    torch::Tensor& prev_alt_d1_out,
    torch::Tensor& tokens_out);

void v13_w8t_dspark_markov_local_pack_argmax_sel(
    const torch::Tensor& local_logits_3d,  // [B, 5, v_local]
    const torch::Tensor& best_depth_in,    // [B] int32 (0 -> k=1, 1 -> k=2)
    const torch::Tensor& prev_ids,
    const torch::Tensor& markov_embed,
    const torch::Tensor& markov_head_shard,
    int64_t vocab_offset,
    bool fp32_logits,
    torch::Tensor& packed_out);

// Wave 9Y: Zero-sync single-graph Q=8 Hybrid Tree+Chained (a5, a6) + 1-kernel Fused pub+mat + fast idx_hw
void v13_w9y_build_chained_pass2_q8(
    const torch::Tensor& in_tokens,
    const torch::Tensor& in_positions,
    const torch::Tensor& pass1_ids,
    torch::Tensor& out_tokens2,
    torch::Tensor& out_positions2);

void v13_w9y_dspark_reduce_tp_top2_depth1_prob(
    const torch::Tensor& gathered_packed,
    const torch::Tensor& margin0_in,
    torch::Tensor& prev_main_inout,
    torch::Tensor& prev_alt_inout,
    torch::Tensor& best_depth_out,
    torch::Tensor& tokens_out,
    torch::Tensor& prod_p_out,
    torch::Tensor& eff_p01_out,
    float low_conf_margin,
    float d1_margin_bias);

void v13_w9y_dspark_reduce_tp_prob_chain(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_main_inout,
    torch::Tensor& tokens_out,
    torch::Tensor& prod_p_inout,
    const torch::Tensor& eff_p01_in,
    int64_t col,
    bool finalize_flag,
    float chain_ratio);

void v13_w9z_fused_pair_pool_pub_scatter(
    const torch::Tensor& fused_kv_gate,
    const torch::Tensor& swa_table,
    torch::Tensor& value_state,
    torch::Tensor& score_state,
    const torch::Tensor& positions,
    const torch::Tensor& comp_norm_weight,
    const torch::Tensor& wk_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& rope_table,
    torch::Tensor& key_cache,
    const torch::Tensor& key_table,
    torch::Tensor& idx_cache,
    const torch::Tensor& idx_table,
    int64_t swa_block_size,
    int64_t num_reqs,
    int64_t per_req_q,
    double comp_eps,
    double idx_eps);

void v13_w9y_fused_pub_key_idx_scatter(
    const torch::Tensor& all_lat,
    const torch::Tensor& wk_weight,
    const torch::Tensor& k_norm_weight,
    const torch::Tensor& rope_starts,
    const torch::Tensor& scatter_starts,
    const torch::Tensor& rope_table,
    torch::Tensor& key_cache,
    const torch::Tensor& key_table,
    torch::Tensor& idx_cache,
    const torch::Tensor& idx_table,
    int64_t rows_ratio,
    int64_t num_reqs,
    int64_t rows_per_req,
    double norm_eps);

torch::Tensor v13_w9y_idx_hw_gemm_bf16(
    const torch::Tensor& hidden_bf16,
    const torch::Tensor& scaled_hw_bf16);

void v13_w8r_assemble_tree_step(
    const torch::Tensor& dspark_in,       // [B, 7 or 8] int64
    const torch::Tensor& suf_in,          // [B, K] int64 or empty
    const torch::Tensor& suf_mode_in,     // [B] int32 (0=dspark, 1=hybrid_suf_tree, 2=linear_suf) or empty
    torch::Tensor& out_draft,             // [B, K] int64
    torch::Tensor& positions_inout,       // [B * (K+1)] or [3, B * (K+1)] int32/int64
    int64_t K,
    bool always_tree_dspark);

// Wave 9X: Fast vectorized int32<->uint16 pack/unpack (-1 <-> 65535) for 2x smaller topk_ag
torch::Tensor v13_w9x_pack_i32_to_u16(const torch::Tensor& src_i32);
torch::Tensor v13_w9x_unpack_u16_to_i32(const torch::Tensor& src_u16);
std::pair<torch::Tensor, torch::Tensor> v13_w9x_split_2cols_bf16(
    const torch::Tensor& cat_bf16, int64_t cols0);

void v13_w8o_tree_2b_fix_idx_scores(
    const torch::Tensor& local_q,
    const torch::Tensor& index_cache,
    const torch::Tensor& req_index_tables,
    const torch::Tensor& local_w,
    const torch::Tensor& positions_all,
    torch::Tensor& local_scores,
    int64_t tok0,
    int64_t local_toks,
    int64_t per_req_q,
    int64_t ratio,
    int64_t committed,
    int64_t table_req_base);

torch::Tensor v13_w8o_linear_scatter_starts(
    const torch::Tensor& positions,
    int64_t num_reqs,
    int64_t per_req_q);

// Wave 5I: 1-block-per-row local vocab shard argmax -> packed [M, 4] int32 (float_bits, global_idx, 0, 0)
torch::Tensor v13_local_argmax_pack_bf16(
    const torch::Tensor& local_logits,
    int64_t vocab_offset,
    const torch::Tensor& skip_flag = torch::Tensor());

void v13_dspark_reduce_tp_argmax_packed(
    const torch::Tensor& gathered_packed,
    torch::Tensor& prev_out,
    torch::Tensor& tokens_out,
    int64_t step_col);

// Wave 5F-3: Fused RMSNorm(qr, key) + RoPE(key) and 1-warp/head in-place tail RoPE!
std::tuple<torch::Tensor, torch::Tensor> v13_rmsnorm_split2_rope_key(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps);

void v13_rope_tail64_inplace(torch::Tensor& data,
                             const torch::Tensor& positions,
                             const torch::Tensor& rope_table,
                             bool inverse);

// Wave 5F-4: Fused shared-expert BF16 GEMV + SwiGLU and W2 GEMV + Add-Inplace (M <= 24)!
torch::Tensor v13_shared_w13_swiglu_bf16(const torch::Tensor& input,
                                         const torch::Tensor& w13_bf16,
                                         double swiglu_limit);

void v13_shared_w2_add_inplace_bf16(const torch::Tensor& mid,
                                    const torch::Tensor& w2_bf16,
                                    torch::Tensor& routed_inout);

// Wave 5K-1: Pure-MUSA non-inplace shared W2 BF16 GEMV (for zero-muBLAS side-stream overlap!)
torch::Tensor v13_shared_w2_bf16(const torch::Tensor& mid,
                                 const torch::Tensor& w2_bf16);

// Wave 5F-5: 1-KERNEL FUSED mHC post_combine + pre_combine + RMSNorm + next-mHC meta+Sinkhorn!
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
v13_mhc_post_norm_and_meta(const torch::Tensor& value,
                           const torch::Tensor& residual,
                           const torch::Tensor& attn_post,
                           const torch::Tensor& attn_comb,
                           const torch::Tensor& attn_pre,
                           const torch::Tensor& norm_weight,
                           double eps,
                           const torch::Tensor& next_fn_bf16,
                           const torch::Tensor& next_fn_fp32,
                           const torch::Tensor& next_scale,
                           const torch::Tensor& next_base,
                           double next_norm_eps,
                           int64_t sinkhorn_iters,
                           double sinkhorn_eps,
                           bool use_fp32_fn = false);

// Wave 5N-2: 1-kernel fused permute+split for 2-layer batched Engram AllGather output
// gathered: [world * 2 * q_rows, local_cols] BF16 (local_cols % 8 == 0)
// returns: {layer0 [q_rows, world * local_cols], layer1 [q_rows, world * local_cols]} BF16
std::pair<torch::Tensor, torch::Tensor> v13_engram_unpack_2layers(
    const torch::Tensor& gathered,
    int64_t world,
    int64_t q_rows,
    int64_t local_cols);

// Wave 5O-4: Direct paged-index BF16 scorer for q=1 (zero mat_idx, zero AOT q6 overhead!)
torch::Tensor v13_indexer_score_paged_q1_bf16(
    const torch::Tensor& query,        // [1, 32, 128] BF16
    const torch::Tensor& index_cache,  // [num_pages, page_size, 128] BF16
    const torch::Tensor& index_table,  // [1, max_pages] int32/int64
    const torch::Tensor& head_weights, // [1, 32] BF16
    const torch::Tensor& position,     // [1] int32/int64
    int64_t committed,
    int64_t ratio);

// Wave 5O-5: Fused compressor BF16 -> {FP32 values, FP32 scores} in 1 kernel for M<=6
std::pair<torch::Tensor, torch::Tensor> v13_compressor_kv_gate_fp32(
    const torch::Tensor& input_bf16,    // [M, K] BF16
    const torch::Tensor& kv_w_fp32,     // [N, K] FP32
    const torch::Tensor& gate_w_fp32);  // [N, K] FP32

// Wave 5P-1: Exact-FP32 register-tiled BF16 GEMV for skinny decode (M<=6, K%8==0)
torch::Tensor v13_w5p_bf16_gemv_f32(
    const torch::Tensor& input_bf16,   // [M, K] BF16 (M<=6)
    const torch::Tensor& weight_bf16); // [N, K] BF16 -> [M, N] BF16

// Wave 5P-1b: Exact-FP32 register-tiled BF16->FP32 GEMV for MoE Gate (M<=6, N<=512, K%8==0)
torch::Tensor v13_w5p_bf16_gemv_f32_out(
    const torch::Tensor& input_bf16,   // [M, K] BF16 (M<=6)
    const torch::Tensor& weight_bf16); // [N, K] BF16 -> [M, N] FP32

// Wave 5P-1c: Fused 288-CTA exact-FP32 shared W13 + SwiGLU (12.8us on S5000!)
torch::Tensor v13_w5p_shared_w13_swiglu_bf16(
    const torch::Tensor& input_bf16,   // [M, K] BF16 (M<=6)
    const torch::Tensor& w13_bf16,     // [2*N_half, K] BF16
    double swiglu_limit);

// Wave 5P-1d: Subwarp-8 exact-FP32 shared W2 GEMV (11.3us on S5000 for K=288!)
torch::Tensor v13_w5p_shared_w2_bf16(
    const torch::Tensor& mid_bf16,     // [M, K] BF16 (M<=6)
    const torch::Tensor& w2_bf16);     // [N, K] BF16 -> [M, N] BF16

// Wave 5Q-1: Fast 60-block BF16 split-K mHC dot + Sinkhorn meta (18.3us cold HBM for M<=8!)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_w5q_mhc_prenorm_meta_bf16(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn_bf16,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps,
    int64_t splits = 60);

// Wave 5R-3: Single-kernel draft mHC hidden expand [M, H] -> [M, 4, H] + pre_mix [M, 4] ([1,0,0,0])
std::pair<torch::Tensor, torch::Tensor> v13_draft_init_mhc_hidden_pre(
    const torch::Tensor& hidden_2d);

// Wave 5R-7 / 5Y-3: 1-kernel fused int32 decode engram hash (supports optional lookback_ids!)
constexpr int64_t kW5rEngramHashSmallMaxTokens = 128;

std::pair<torch::Tensor, torch::Tensor> v13_w5r_engram_hash_small_i32(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t start,
    const std::optional<torch::Tensor>& lookback_ids = std::nullopt,
    int64_t batch_reqs = 1);

// Wave 6R-3: 1-kernel batched Engram hash outputting ONLY this rank's local heads!
std::pair<torch::Tensor, torch::Tensor> v13_w6r_engram_hash_batched_local_i32(
    const torch::Tensor& ids,
    const torch::Tensor& positions,
    const torch::Tensor& table,
    torch::Tensor& history,
    const torch::Tensor& token_map,
    const torch::Tensor& multipliers,
    const torch::Tensor& primes,
    const torch::Tensor& offsets,
    int64_t pad_id,
    int64_t block_size,
    int64_t num_reqs,
    int64_t per_req_q,
    const int64_t* starts,
    int64_t h_start,
    int64_t l_heads,
    const std::optional<torch::Tensor>& lookback_ids);

// Wave 5Y-3a: 1-kernel sequential last-writer-wins Engram history restore (zero argsort/nonzero!)
void v13_w5y_engram_restore_history_i32(
    const torch::Tensor& pairs_i32,
    const torch::Tensor& token_map,
    torch::Tensor& history);

// Wave 5U: Zero-muBLAS MP31 BF16 Hardware WMMA (m8n16k16) skinny GEMMs!
torch::Tensor v13_w5u_wmma_bf16_gemm(
    const torch::Tensor& input_bf16,   // [M, K] BF16 (M<=24, K%32==0)
    const torch::Tensor& weight_bf16,  // [N, K] BF16 (N%16==0)
    int64_t split_k = 0);              // 0=8w direct, 4=4w SplitK=4

// W6I-1: MP31 WMMA FP8-E4M3 block32-scaled weight -> BF16 GEMM (0.5x HBM, TileM=8/16/24)
torch::Tensor v13_w6i_wmma_fp8_b32_gemm(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_fp8,
    const torch::Tensor& weight_scale_f32);

torch::Tensor v13_w5u_wmma_gate_bf16_f32(
    const torch::Tensor& input_bf16,   // [M, K] BF16 (M<=16, K%32==0)
    const torch::Tensor& weight_bf16); // [N, K] BF16 (N%16==0) -> [M, N] FP32

// Wave 6L-5: 2-kernel fused 80-CTA TileN=16 SplitK=10 WMMA Gate + bit-exact TopK-3 (DSpark draft!)
std::tuple<torch::Tensor, torch::Tensor> v13_w6l_wmma_gate_topk3_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale);

// Wave 6K-2: 2-kernel fused 120-CTA TileN=32 SplitK=10 WMMA Gate + bit-exact TopK-6 + Vbias!
std::tuple<torch::Tensor, torch::Tensor> v13_w6k_wmma_gate_topk6_vbias_bf16(
    const torch::Tensor& input_bf16,
    const torch::Tensor& weight_bf16,
    const torch::Tensor& bias,
    const torch::Tensor& vision_bias,
    const torch::Tensor& input_ids,
    int64_t image_token_id,
    bool normalize,
    double scale);

torch::Tensor v13_w9q_sqmma_qb_rope_m16(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_bf16,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table);

torch::Tensor v13_w9s_sqmma_idx_qb_bf16(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_bf16);
// Wave 9T: Exact-BF16 TME+SQMMA Dense Suite (M=1..128, BIT0 verified)
std::tuple<torch::Tensor, torch::Tensor> v13_w9t_sqmma_qkva_norm_rope_bf16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_qkva_bf16,
    const torch::Tensor& w_q_norm,
    const torch::Tensor& w_kv_norm,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps);

torch::Tensor v13_w9t_sqmma_woa_bf16(
    const torch::Tensor& val_bf16,
    const torch::Tensor& w_woa_bf16);

torch::Tensor v13_w9t_sqmma_ob_bf16(
    const torch::Tensor& low_bf16,
    const torch::Tensor& w_ob_bf16);

torch::Tensor v13_w9t_sqmma_shared_w13_swiglu_bf16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w13_bf16,
    double swiglu_limit);

// Wave 9V: MP31 Hardware W8A16 (BF16 x per-row INT8, F32BF16S8_SS) TME+SQMMA Suite (M=1..128)
std::tuple<torch::Tensor, torch::Tensor> v13_w9v_w8a16_qkva_norm_rope(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w_qkva_i8,
    const torch::Tensor& s_qkva_f32,
    const torch::Tensor& w_q_norm,
    const torch::Tensor& w_kv_norm,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps);

torch::Tensor v13_w9v_w8a16_qb_rope(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_i8,
    const torch::Tensor& s_qb_f32,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table);

torch::Tensor v13_w9v_w8a16_idx_qb(
    const torch::Tensor& qr_bf16,
    const torch::Tensor& w_qb_i8,
    const torch::Tensor& s_qb_f32);

torch::Tensor v13_w9v_w8a16_woa(
    const torch::Tensor& val_bf16,
    const torch::Tensor& w_woa_i8,
    const torch::Tensor& s_woa_f32);

torch::Tensor v13_w9v_w8a16_ob(
    const torch::Tensor& low_bf16,
    const torch::Tensor& w_ob_i8,
    const torch::Tensor& s_ob_f32);

torch::Tensor v13_w9v_w8a16_shared_w13_swiglu(
    const torch::Tensor& x_bf16,
    const torch::Tensor& w13_i8,
    const torch::Tensor& s13_f32,
    double swiglu_limit);

torch::Tensor v13_w9v_w8a16_shared_w2(
    const torch::Tensor& mid_bf16,
    const torch::Tensor& w2_i8,
    const torch::Tensor& s2_f32);



torch::Tensor v13_w5u_wmma_shared_w13_swiglu_bf16(
    const torch::Tensor& input_bf16,   // [M, K] BF16 (M<=96, K%32==0)
    const torch::Tensor& w13_bf16,     // [2*N_half, K] BF16 (N%16==0)
    double swiglu_limit);

torch::Tensor v13_w5u_wmma_shared_w2_bf16(
    const torch::Tensor& mid_bf16,     // [M, K] BF16 (M<=96, K%32==0)
    const torch::Tensor& w2_bf16);     // [N, K] BF16 (N%16==0) -> [M, N] BF16

// Wave 5V-2: 6.79us MP31 Hardware BF16 WMMA mHC prenorm meta (2.7x faster than 18.4us MATE!)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_w5v_wmma_mhc_prenorm_meta(
    const torch::Tensor& residual_flat,
    const torch::Tensor& fn_bf16_pad32,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    double norm_eps,
    int64_t sinkhorn_iters,
    double sinkhorn_eps,
    int64_t splits = 64);

// Wave 5W-1: Vectorized FP8-E4M3FN block-32 -> BF16 dequant (eliminates 93ms Triton split in prefill!)
torch::Tensor v13_w5w_dequant_fp8_b32_to_bf16(
    const torch::Tensor& weight_fp8,
    const torch::Tensor& weight_scale_f32);

// Wave 6J-2: Single-launch batched dual-cache (index + key) vectorized paged scatter across all requests!
void v13_w6j_batched_paged_scatter_2caches(
    torch::Tensor& cache_a,
    const torch::Tensor& table_a,
    const torch::Tensor& vals_a,
    torch::Tensor& cache_b,
    const torch::Tensor& table_b,
    const torch::Tensor& vals_b,
    const torch::Tensor& rows,
    int64_t rows_ratio,
    int64_t num_reqs,
    int64_t rows_per_req);

// Wave 6M-3 / 6N-1: MP31 Hardware FP8 E4M3 m16n16k32 WMMA for decode attention!
std::tuple<torch::Tensor, torch::Tensor> v13_w6n_bf16_to_fp8_b32(
    const torch::Tensor& x);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
v13_w6m_rmsnorm_split2_rope_key_qfp8(
    const torch::Tensor& qkv_a,
    const torch::Tensor& w_q,
    const torch::Tensor& w_kv,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t q_dim,
    double eps);

torch::Tensor v13_w6m_hw_fp8_qb_rope_bf16(
    const torch::Tensor& qr_fp8,
    const torch::Tensor& qr_sc,
    const torch::Tensor& qb_fp8,
    const torch::Tensor& qb_sc,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    int64_t M,
    int64_t head_dim);

std::tuple<torch::Tensor, torch::Tensor> v13_w6m_inv_rope_tail64_to_fp8_b32(
    const torch::Tensor& attention,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table);

std::tuple<torch::Tensor, torch::Tensor> v13_w6m_hw_fp8_woa_to_fp8_b32(
    const torch::Tensor& val_fp8,
    const torch::Tensor& val_sc,
    const torch::Tensor& woa_fp8,
    const torch::Tensor& woa_sc,
    int64_t M);

torch::Tensor v13_w6m_hw_fp8_gemm_bf16(
    const torch::Tensor& a_fp8,
    const torch::Tensor& a_sc,
    const torch::Tensor& w_fp8,
    const torch::Tensor& w_sc,
    int64_t M);

// Wave 6R-4: SplitK=2 MP31 HW FP8 m16n16k32 WMMA -> BF16 (112 CTAs for qkv_a N=1792!)
torch::Tensor v13_w6r_hw_fp8_gemm_sk2_bf16(
    const torch::Tensor& a_fp8,
    const torch::Tensor& a_sc,
    const torch::Tensor& w_fp8,
    const torch::Tensor& w_sc,
    int64_t M);

// Wave 6M-4: High-occupancy 8KB-smem 3-grid paged indexer scorer with optional cand_mask skip!
torch::Tensor v13_w6m_indexer_score_paged_cand_bf16(
    const torch::Tensor& query,
    const torch::Tensor& index_cache,
    const torch::Tensor& index_table,
    const torch::Tensor& head_weights,
    const torch::Tensor& position,
    int64_t committed,
    int64_t ratio,
    const torch::Tensor& cand_mask,
    const torch::Tensor& out_opt = torch::Tensor{});

// Wave 6M-5: Fast coalesced [B, H, S, D] -> [B*S, H*D] ViT transpose!
torch::Tensor v13_vit_bhsd_to_shd(const torch::Tensor& x_bhsd);
torch::Tensor v13_vit_bhsd_to_shd_pad(const torch::Tensor& x_bhsd, int64_t padded_rows);
torch::Tensor v13_mk_u8_to_bf16_norm_lut(const torch::Tensor& u8_gpu);

// Wave 6S-3: Fused 3-layer Draft context KV RMSNorm + RoPE(tail64) + QDQ(block32) + SWA scatter!
// Replaces 9 separate kernels (3x norm + 3x rope_qdq + 3x scatter) with 1 single launch!
void v13_w6s_draft_kv_norm_rope_qdq_scatter_3L(
    const torch::Tensor& kv_all,
    const torch::Tensor& norm_weights_3l,
    const torch::Tensor& positions,
    const torch::Tensor& rope_table,
    const torch::Tensor& slots,
    const torch::Tensor& cache0,
    const torch::Tensor& cache1,
    const torch::Tensor& cache2,
    double epsilon,
    bool do_qdq);

// Wave 6T-3: Single-kernel wctx pre-graph staging (copies cap_loc, positions, slots + pads slots=-1!)
void v13_w6t_wctx_stage_inputs(
    const torch::Tensor& src_cap,
    const torch::Tensor& src_pos,
    const torch::Tensor& src_slots,
    torch::Tensor& dst_cap,
    torch::Tensor& dst_pos,
    torch::Tensor& dst_slots,
    int64_t col_offset);

// Wave 8W: Build [B*10] chained Pass-2 DSpark inputs [anchor, a0..a4, noise*4] on GPU (2 us)
void v13_w8w_build_chained_pass2_inputs(
    const torch::Tensor& in_tokens,
    const torch::Tensor& in_positions,
    const torch::Tensor& pass1_ids,
    torch::Tensor& out_tokens2,
    torch::Tensor& out_positions2);

// Wave 8X: Reduce TP-gathered top2 packed [world, B, 4], write argmax to prev_out & tokens_out[:, col],
// and track min(top1 - top2) margin across steps into min_margin_buf; write milli-margin to out_margin_col if >=0.
void v13_w8x_dspark_reduce_tp_min_margin(
    const torch::Tensor& gathered,
    torch::Tensor& prev_out,
    torch::Tensor& tokens_out,
    torch::Tensor& min_margin_buf,
    int64_t col,
    int64_t out_margin_col);

// Wave 9G: Fast 1-warp-per-128-col BF16 -> float8_e4m3fn + [M, K/128] FP32 scale (~2.5us)
std::tuple<torch::Tensor, torch::Tensor> v13_w9g_bf16_to_fp8_b128(
    const torch::Tensor& x);

// Fused non-greedy TP-sharded penalty + temperature + exact local top-K.
// Mutates `local_logits` ([M, V_local] BF16) in-place with exact BF16-rounded
// freq/pres/rep penalties and temperature scaling, then extracts exact local
// top-k_out pairs {float_bits, global_id} into [M, k_out, 2] int32
// (deterministic ascending global_id tie-break).
torch::Tensor v13_local_penalty_topk_bf16(
    torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& unique_token_ids,
    const torch::Tensor& unique_token_counts,
    const torch::Tensor& unique_token_ids_lens,
    const torch::Tensor& frequency_penalties,
    const torch::Tensor& presence_penalties,
    const torch::Tensor& repetition_penalties,
    const torch::Tensor& temperatures);

// Fused TP-gathered top-K merge + FP32 softmax + top-P filter + sampling.
// Input `gathered` is [world, M, k_in, 2] int32 ({float_bits, global_id}) with
// world * k_in <= 2048. Returns {next_tokens [M] int64, sparse_ids [M, k_in]
// int32, sparse_probs [M, k_in] fp32}.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_merge_topk_topp_sample(
    const torch::Tensor& gathered,
    const torch::Tensor& top_k,
    const torch::Tensor& top_p,
    const torch::Tensor& do_sample,
    const torch::Tensor& uniform_rand,
    uint64_t rng_seed = 0);

// Wave 4B: Vectorized pack/unpack of [L, H] uint8 FP8 + [L, K] f32 weights + [L, K] i64 ids
// into a single [L, H + K*8] uint8 buffer for 1-collective pure-MCCL Early MoE AllGather.
torch::Tensor v13_mk_pack_fp8_gate_u8(
    const torch::Tensor& fp8_in,
    const torch::Tensor& weights_f32,
    const torch::Tensor& indices_i64);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> v13_mk_unpack_fp8_gate_u8(
    const torch::Tensor& packed_all,
    int64_t hidden_cols,
    int64_t topk);

// Fused sparse speculative rejection verify.
// Supports both greedy draft (draft_sparse_ids empty: p_acc = p_t(dt)) and
// lossless stochastic draft (draft_sparse_ids/probs [B, n_spec, K_d]:
// p_acc = min(1, p_t(dt)/q_d(dt)), residual = norm(max(0, p_t - q_d))).
// Inputs: draft_token_ids [B, n_spec] int64, sparse_ids [B, n_spec+1, K] int32,
// sparse_probs [B, n_spec+1, K] fp32, bonus_token_ids [B, 1] int64,
// do_sample [B] bool, u_acc [B, n_spec] fp32, u_rec [B, n_spec] fp32.
// Returns accepted_tokens [B, n_spec+1] int64 (rejected tail filled with -1).
torch::Tensor v13_sparse_rejection_verify(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& bonus_token_ids,
    const torch::Tensor& do_sample,
    const torch::Tensor& u_acc,
    const torch::Tensor& u_rec,
    const torch::Tensor& draft_sparse_ids = torch::Tensor(),
    const torch::Tensor& draft_sparse_probs = torch::Tensor());

// Lossless non-greedy sparse Tree-2B / Tree-2L rejection verification.
// Uses exact coupled division-free 2-child sampling (u < p(a) -> A;
// b != a && u < p(a) + p(b) -> B; else norm(p(x) * 1[x not in {a, b}])) and
// emits exact bwin codes {0, 2, 3, 13, 14, 23} + embeddings_inout row copies
// matching deepseek_v4_tree_2b_greedy_verify_tokens 1-to-1.
// `is_tree_2l_override`: <0 uses w10e_tree_2l_active_for_batch(B, Q); 0/1 forces mode.
torch::Tensor v13_sparse_tree_2b_rejection_verify(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const torch::Tensor& do_sample,
    const torch::Tensor& u_acc,
    const torch::Tensor& u_rec,
    torch::Tensor& branch_b_win_out,
    torch::Tensor& embeddings_inout,
    int32_t is_tree_2l_override = -1,
    uint64_t rng_seed = 0);

// =============================================================================
// Wave 2 MegaKernels: Rowwise FP8 + Fused ViT/SwiGLU + Graph-safe Late128 SWA
// =============================================================================
std::pair<torch::Tensor, torch::Tensor> v13_mk_bf16_to_rowwise_fp8_pad16(
    const torch::Tensor& x_bf16);

std::pair<torch::Tensor, torch::Tensor> v13_mk_vit_rmsnorm_rowwise_fp8_pad16(
    const torch::Tensor& x_bf16,
    const torch::Tensor& weight_bf16,
    double eps);

std::pair<torch::Tensor, torch::Tensor> v13_mk_vit_add_bias_rmsnorm_rowwise_fp8_pad16(
    torch::Tensor& x_inout,
    const std::optional<torch::Tensor>& y_bf16,
    const std::optional<torch::Tensor>& bias_bf16,
    const torch::Tensor& norm_w_bf16,
    double eps);

std::pair<torch::Tensor, torch::Tensor> v13_mk_swiglu_rowwise_fp8_pad16(
    const torch::Tensor& gate_up_bf16,
    int64_t valid_rows,
    double limit = 0.0);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mk_vit_qkv_bias_rope_split(const torch::Tensor& qkv_padded,
                               const torch::Tensor& bias_bf16,
                               const torch::Tensor& cos_all,
                               const torch::Tensor& sin_all,
                               int64_t batch,
                               int64_t seq_len,
                               int64_t heads,
                               int64_t head_dim);

void v13_mk_swa_commit_by_positions(torch::Tensor& cache_swa,
                                    const torch::Tensor& swa_table,
                                    const torch::Tensor& positions,
                                    const torch::Tensor& current_kv);

torch::Tensor v13_mk_late128_concat_picks(const torch::Tensor& comp_picks,
                                          int64_t base_rows,
                                          int64_t comp_limit);

std::pair<torch::Tensor, torch::Tensor>
v13_mk_out_rope_transpose_rowwise_fp8_pad16(const torch::Tensor& attention,
                                            const torch::Tensor& positions,
                                            const torch::Tensor& table);

std::pair<torch::Tensor, torch::Tensor>
v13_mk_grouped_ptrs_transpose_rowwise_fp8_pad16(
    const std::vector<torch::Tensor>& group_outs,
    int64_t valid_rows);

torch::Tensor v13_mk_out_rope_transpose_bf16_pad16(
    const torch::Tensor& attention,
    const torch::Tensor& positions,
    const torch::Tensor& table);

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
v13_mk_mhc_post_pre_norm_fp8(
    const torch::Tensor& value,
    const torch::Tensor& residual,
    const torch::Tensor& attn_post,
    const torch::Tensor& attn_comb,
    const torch::Tensor& attn_pre,
    const torch::Tensor& norm_weight,
    double eps,
    double fp8_scale);

// Wave 4D: expose W10E Tree-2L batch/Q activation check for SampleVerifyGraph.
int32_t v13_w10e_tree_2l_active_for_batch(int64_t B, int64_t Q);

// Wave 4D: Zero-allocation static-output kernels for SampleVerifyGraph (Philox-4x32-10 TP8 RNG).
void v13_local_topk_temp_bf16_out(
    torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& temperatures,
    torch::Tensor& packed_out);

// Wave 5D: GPU-resident local-shard penalty table kernels.
// `penalty_table` is [max_slots, V_local] int16 storing uint16 counts
// (0=unseen, 1=prompt-only count=0, 2..65535=generated count=e-1).
void v13_w5_penalty_table_init_slots(
    torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids,
    const torch::Tensor& init_mask,
    const torch::Tensor& unique_token_ids,
    const torch::Tensor& unique_token_counts,
    const torch::Tensor& unique_token_ids_lens,
    int64_t B,
    int64_t vocab_offset);

void v13_local_penalty_topk_table_bf16_out(
    torch::Tensor& local_logits,
    int64_t vocab_offset,
    int64_t k_out,
    const torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids_b,
    const torch::Tensor& freq_pen_b,
    const torch::Tensor& pres_pen_b,
    const torch::Tensor& rep_pen_b,
    const torch::Tensor& temperatures,
    int64_t B,
    int64_t Q,
    torch::Tensor& packed_out);

void v13_w5_penalty_table_update_accepted(
    torch::Tensor& penalty_table,
    const torch::Tensor& slot_ids_b,
    const torch::Tensor& next_tokens_2d,
    int64_t B,
    int64_t Q,
    int64_t vocab_offset);

// Wave 5D: Pack GPU-resident seq-level SamplingParameters directly into static
// SampleVerifyGraph device buffers in 1 single kernel (~3 us, zero D2H / H2D).
void v13_w5_svg_pack_params(
    const torch::Tensor& top_k_b,
    const torch::Tensor& top_p_b,
    const torch::Tensor& temps_b,
    const torch::Tensor& do_sample_b,
    const torch::Tensor& freq_b,
    const torch::Tensor& pres_b,
    const torch::Tensor& rep_b,
    const torch::Tensor& slot_b,
    int64_t B,
    int64_t Q,
    int64_t k_pad,
    int64_t pen_max_slots,
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t step_lo,
    uint32_t step_hi,
    int32_t is_tree_2l,
    torch::Tensor& out_top_k,
    torch::Tensor& out_top_p,
    torch::Tensor& out_temps,
    torch::Tensor& out_rng_meta,
    torch::Tensor& out_ds_m,
    torch::Tensor& out_ds_b,
    torch::Tensor& out_freq_b,
    torch::Tensor& out_pres_b,
    torch::Tensor& out_rep_b,
    torch::Tensor& out_slot_b);

void v13_merge_topk_topp_sample_philox_out(
    const torch::Tensor& gathered,
    const torch::Tensor& top_k,
    const torch::Tensor& top_p,
    const torch::Tensor& do_sample,
    const torch::Tensor& rng_meta,
    torch::Tensor& out_next_tokens,
    torch::Tensor& out_sparse_ids,
    torch::Tensor& out_sparse_probs);

void v13_sparse_tree_2b_rejection_verify_philox_out(
    const torch::Tensor& draft_token_ids,
    const torch::Tensor& sparse_ids,
    const torch::Tensor& sparse_probs,
    const torch::Tensor& positions,
    const torch::Tensor& do_sample,
    const torch::Tensor& rng_meta,
    torch::Tensor& out_next_tokens,
    torch::Tensor& out_branch_b_win);

// Apply Tree-2B/Tree-2L embedding row copies when any branch B won (bwin >= 2).
void v13_apply_tree_2b_emb_copy(
    torch::Tensor& embeddings_inout,
    const torch::Tensor& branch_b_win,
    int32_t Q);

// Unit-test helper: generate `count` Philox-4x32-10 uniforms in [0, 1).
torch::Tensor v13_w4_philox_u01_batch(
    const torch::Tensor& rng_meta,
    int64_t count,
    uint32_t stream_tag);

// Wave 4D: Fused 1-launch graph input copy+pad+ring kernels (0 allocations).
bool v13_w4_decode_graph_update_inputs(
    torch::Tensor& dst_tokens,
    const torch::Tensor& src_tokens,
    torch::Tensor& dst_positions,
    const torch::Tensor& src_positions,
    torch::Tensor& dst_swa_table,
    const torch::Tensor& src_swa_table,
    torch::Tensor& dst_ratio1_table,
    const torch::Tensor& src_ratio1_table,
    torch::Tensor& dst_ratio2_table,
    const torch::Tensor& src_ratio2_table);

bool v13_w4_draft_graph_update_inputs(
    torch::Tensor& dst_tokens,
    const torch::Tensor& src_tokens,
    torch::Tensor& dst_positions,
    const torch::Tensor& src_positions,
    torch::Tensor& dst_table,
    const torch::Tensor& src_table,
    torch::Tensor& dst_prev_ctx,
    const std::vector<int64_t>& prev_contexts);

}  // namespace xllm::kernel::musa

