# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compile-time operator configurations and native ABI definitions."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

PROFILE = "bf16_attention_h256_gqa3_6_8_metadata_shared32warps_gdn_h128_hq4_8_16_hv12_24_32_48_rmsnorm_fp8_qsa_prefill_bmm_moe_decode_fp8_gate_quant_aot_dsv41_w4a8_fp4_v4_sqmma_indexer_gdn_mtp_ckpt_v2"
SCHEMA_VERSION = 7
# MATE 0.2.8.post2: jit/attention/fmha/fmha_get_metadata.py::_fmha_get_metadata
# selects min(ceil(batch / 31), 32). data/include/mate/attention/fmha/metadata.hpp
# reserves the boundary lane; metadata_kern.j2 launches another CTA per 992 rows.
FA3_METADATA_BATCH_PER_WARP = 31
FA3_METADATA_MAX_WARPS = 32
PINNED_VERSIONS = {
    "mate": "0.2.8.post2",
    "mate-mubin": "0.2.8.post2",
    "apache-tvm-ffi": "0.1.11.post1+musa.1",
    "tilelang-musa": "0.1.12+musa.5",
    "torch": "2.9.1",
    "torch_musa": "2.9.1",
    "triton": "3.2.0",
}
COMPATIBLE_PINNED_VERSIONS = (
    PINNED_VERSIONS,
    {
        **PINNED_VERSIONS,
        "torch": "2.9.0.post1",
        "torch_musa": "2.9.0.post1",
        "triton": "3.2.0+musa4.3.10",
    },
)

_TENSOR = {"type": "DLTensor*"}
_OPTIONAL_TENSOR = {"type": "Optional", "args": [_TENSOR]}
_INT = {"type": "int"}
_OPTIONAL_INT = {"type": "Optional", "args": [_INT]}
_FLOAT = {"type": "float"}
_BOOL = {"type": "bool"}
_NONE = {"type": "None"}
# Match the actual TVM-FFI types, including return values and Optional arguments.
FFI_SIGNATURES = {
    "dsv41_w4a8_masked_gemm": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 6, *[_INT] * 3]},
    "dsv41_w4a8_masked_gu_swiglu": {
        "type": "ffi.Function",
        "args": [_NONE, *[_TENSOR] * 6, *[_INT] * 2, *[_FLOAT] * 2, _INT],
    },
    "dsv41_w4a8_ragged_gu_swiglu": {
        "type": "ffi.Function",
        "args": [_NONE, *[_TENSOR] * 6, _OPTIONAL_TENSOR, _INT, *[_FLOAT] * 2, _INT],
    },
    "dsv41_w4a8_ragged_dn": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 6, _OPTIONAL_TENSOR, *[_INT] * 2]},
    "dsv41_fp8_mqa_logits_out": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 7, _BOOL]},
    "dsv41_bf16_paged_mqa": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 7, *[_INT] * 8]},
    "dsv41_bf16_sqmma_gate": {
        "type": "ffi.Function",
        "args": [_NONE, *[_TENSOR] * 4, *[_OPTIONAL_TENSOR] * 2, *[_TENSOR] * 2, *[_INT] * 2, _BOOL, _FLOAT],
    },
    "dsv41_bf16_sqmma_qb_rope": {
        "type": "ffi.Function",
        "args": [_NONE, *[_TENSOR] * 2, *[_OPTIONAL_TENSOR] * 2, _TENSOR],
    },
    "dsv41_bf16_sqmma_woa": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 3, _OPTIONAL_TENSOR]},
    "dsv41_bf16_sqmma_ob": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 3]},
    "dsv41_bf16_sqmma_qkva_norm_rope": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 9, _INT, _FLOAT]},
    "dsv41_fp4_v4_fast": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 7, *[_INT] * 2, *[_FLOAT] * 2]},
    "forward": {
        "type": "ffi.Function",
        "args": [
            {"type": "ffi.Array", "args": [{"type": "Any"}]},
            *[_TENSOR] * 3,
            *[_OPTIONAL_TENSOR] * 8,
            *[_OPTIONAL_INT] * 2,
            *[_OPTIONAL_TENSOR] * 9,
            _FLOAT,
            _BOOL,
            _INT,
            _INT,
            _INT,
            _FLOAT,
            _INT,
            _INT,
            *[_OPTIONAL_TENSOR] * 2,
            *[_TENSOR] * 2,
            *[_INT] * 2,
            *[_OPTIONAL_TENSOR] * 2,
            _BOOL,
        ],
    },
    "fp8_gate_quant_forward": {
        "type": "ffi.Function",
        "args": [_NONE, *[_TENSOR] * 5, _INT, _FLOAT, *[_TENSOR] * 4],
    },
    "metadata": {
        "type": "ffi.Function",
        "args": [
            _NONE,
            *[_INT] * 8,
            *[_OPTIONAL_TENSOR] * 5,
            _INT,
            _INT,
            _OPTIONAL_TENSOR,
            _TENSOR,
            *[_INT] * 4,
        ],
    },
    "combine": {
        "type": "ffi.Function",
        "args": [
            _NONE,
            _OPTIONAL_TENSOR,
            _OPTIONAL_TENSOR,
            _OPTIONAL_INT,
            *[_TENSOR] * 4,
            _OPTIONAL_TENSOR,
            _INT,
        ],
    },
    "gdn_prefill": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 12]},
    "gdn_kkt_fixed": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 3, _INT]},
    "gdn_kkt_varlen": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 4]},
    "gdn_mtp_ckpt": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 7, _FLOAT, *[_TENSOR] * 4]},
    "gemma_rmsnorm_fp8": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 6, _FLOAT]},
    "qsa_prefill": {"type": "ffi.Function", "args": [_NONE, *[_TENSOR] * 5]},
    "bmm": {
        "type": "ffi.Function",
        "args": [
            _NONE,
            *[_TENSOR] * 3,
            *[{"type": "std::optional", "args": [_TENSOR]}] * 3,
            *[{"type": "std::tuple", "args": [_INT, _INT]}] * 2,
            *[_BOOL] * 3,
        ],
    },
    "moe_gemm": {
        "type": "ffi.Function",
        "args": [
            _NONE,
            {"type": "std::string"},
            *[_TENSOR] * 3,
            *[{"type": "std::optional", "args": [_TENSOR]}] * 6,
            {"type": "std::optional", "args": [_INT]},
        ],
    },
}


def _forward_config(ratio: int, mode: str) -> dict[str, Any]:
    """Describe only the signatures called by xLLM, not MATE's entire AOT sweep."""
    paged = mode != "dense"
    return {
        **dict.fromkeys(
            (
                "has_seqused_q",
                "has_kv_batch_idx",
                "has_leftpad_k",
                "has_q_descale",
                "has_k_descale",
                "has_v_descale",
                "has_softcap",
                "is_append_kv",
                "has_learnable_sink",
                "is_local",
                "enable_cp",
                "is_rotary",
                "is_rotary_interleaved",
                "has_seqlens_rotary",
                "has_attention_chunk",
                "has_qv",
                "only_qv",
            ),
            False,
        ),
        "has_cu_seqlens_q": True,
        "has_cu_seqlens_k": not paged,
        # xLLM writes projected K/V into its paged cache before attention;
        # this is not MATE's append-KV API.
        "has_cu_seqlens_k_new": False,
        "has_seqused_k": paged,
        "paged_kv": paged,
        "is_causal": True,
        "is_packgqa": paged,
        "head_ratio": ratio,
        "element": "mutlass::bfloat16_t",
        "use_lsu_load_k": not paged,
        "use_lsu_load_v": False,
        "tile_m": 32 if paged else 192,
        "tile_n": 64,
        "stages_k": 1,
        "stages_v": 1,
        "head_dim_qk": 256,
        "head_dim_vo": 256,
        "consumers_qk": 1 if paged else 3,
        "consumers_pv": 1 if paged else 3,
        "tile_head_dim": 0,
        "is_even_headdim": True,
        "has_metadata": paged,
    }


def fmha_forward_cache_configs() -> Iterator[dict[str, Any]]:
    """BF16 H128 GQA4 attention with a local window of (2047, 7)."""
    for mode in ("dense", "decode"):
        paged = mode == "decode"
        base = _forward_config(4, mode)
        # Short KV sequences fit inside the window. PackGQA switches off beyond 256 queries.
        for tile_m in (16, 32, 64, 128, 192, 256):
            consumers = max(1, tile_m // 64)
            local_masks = (False, True) if paged and tile_m <= 32 else (tile_m > 32,)
            for local in local_masks:
                for packed in (True, False) if tile_m == 256 else (True,):
                    for metadata in (True, False) if paged else (False,):
                        yield {
                            **base,
                            "head_dim_qk": 128,
                            "head_dim_vo": 128,
                            "is_causal": False,
                            "is_local": local,
                            "is_packgqa": packed,
                            "has_metadata": metadata,
                            "tile_m": tile_m,
                            "stages_k": 3,
                            "stages_v": 3,
                            "consumers_qk": consumers,
                            "consumers_pv": consumers,
                        }


def _metadata_config(mask: str, packed: bool) -> dict[str, Any]:
    return {
        "has_cu_seqlens_q": True,
        "has_cu_seqlens_k": False,
        "has_seqused_q": False,
        "has_seqused_k": True,
        "has_cu_seqlens_k_new": False,
        "has_leftpad_k": False,
        "is_causal": mask == "causal",
        "is_local": mask == "local",
        "is_packgqa": packed,
        "element": "mutlass::bfloat16_t",
        "element_size": 2,
        "sort": True,
    }


def fmha_metadata_cache_configs() -> Iterator[dict[str, Any]]:
    for mask, packed in (("causal", True), ("full", True), ("local", True), ("local", False)):
        yield {**_metadata_config(mask, packed), "head_ratio": 4, "num_warps": 1}


def _operator_recipes() -> list[dict[str, Any]]:
    recipes = []
    for ratio in (3, 6, 8):
        for mode, label in (("dense", "PrefillFwd"), ("decode", "Fwd")):
            recipes.append(
                {
                    "name": f"xllm_mate_fmha_{mode}_bf16_h256_gqa{ratio}_v1",
                    "constant": f"kFa3{label}UriGqa{ratio}",
                    "kind": "forward",
                    "config": _forward_config(ratio, mode),
                    "arity": 39,
                }
            )
    recipes.append(
        {
            "name": "xllm_mate_fmha_metadata_decode_bf16_v2",
            "constant": "kFa3MetadataUri",
            "kind": "metadata",
            "config": {
                **_metadata_config("causal", packed=True),
                "head_ratios": [3, 6, 8],
                "num_warps": list(range(1, FA3_METADATA_MAX_WARPS + 1)),
            },
            "arity": 21,
        }
    )
    for splits in (16, 32, 64, 128):
        recipes.append(
            {
                "name": f"xllm_mate_fmha_combine_bf16_splits{splits}_v1",
                "constant": f"kFa3FwdCombine{splits}Uri",
                "kind": "combine",
                "config": {
                    "element": "mutlass::bfloat16_t",
                    "has_cu_seqlens_q": True,
                    "has_seqused_q": False,
                    "has_metadata": True,
                    "tile_m": 16,
                    "tile_n": 64,
                    "max_splits": splits,
                },
                "arity": 9,
            }
        )
    for value_heads in (32, 48):
        for is_varlen, label in ((False, "Fixed"), (True, "Varlen")):
            suffix = "varlen_strided" if is_varlen else "strided"
            common = {"H": value_heads, "Hg": 16, "DK": 128, "chunk_size": 64, "is_varlen": is_varlen}
            recipes.extend(
                [
                    {
                        "name": f"mate_kkt_solve_{suffix}_hq16_hv{value_heads}_bf16",
                        "constant": f"kGdnKkt{label}UriHv{value_heads}",
                        "function": "main",
                        "kind": "gdn_kkt_varlen" if is_varlen else "gdn_kkt_fixed",
                        "config": common,
                        "arity": 4,
                    },
                    {
                        "name": f"mate_gdn_prefill_full_{suffix}_hq16_hv{value_heads}_bf16",
                        "constant": f"kGdnPrefill{label}UriHv{value_heads}",
                        "function": "main",
                        "kind": "gdn_prefill",
                        "config": {
                            **common,
                            "DV": 128,
                            "scale": 128**-0.5,
                            "use_initial_state": True,
                            "store_final_state": True,
                            "is_log_space": True,
                        },
                        "arity": 10,
                    },
                ]
            )
    for q_heads, value_heads in ((8, 24), (4, 12)):
        head_tag = f"Hq{q_heads}"
        for is_varlen, label in ((False, "Fixed"), (True, "Varlen")):
            suffix = "varlen_strided" if is_varlen else "strided"
            common = {"H": value_heads, "Hg": q_heads, "DK": 128, "chunk_size": 64, "is_varlen": is_varlen}
            recipes.extend(
                [
                    {
                        "name": f"mate_kkt_solve_{suffix}_hq{q_heads}_hv{value_heads}_bf16",
                        "constant": f"kGdnKkt{label}Uri{head_tag}Hv{value_heads}",
                        "function": "main",
                        "kind": "gdn_kkt_varlen" if is_varlen else "gdn_kkt_fixed",
                        "config": common,
                        "arity": 4,
                    },
                    {
                        "name": f"mate_gdn_prefill_full_{suffix}_hq{q_heads}_hv{value_heads}_bf16",
                        "constant": f"kGdnPrefill{label}Uri{head_tag}Hv{value_heads}",
                        "function": "main",
                        "kind": "gdn_prefill",
                        "config": {
                            **common,
                            "DV": 128,
                            "scale": 128**-0.5,
                            "use_initial_state": True,
                            "store_final_state": True,
                            "is_log_space": True,
                            "use_initial_state_mask": False,
                        },
                        "arity": 12,
                    },
                ]
            )
    for q_heads, value_heads in ((16, 48), (8, 24), (4, 12)):
        for is_varlen, label in ((False, "Fixed"), (True, "Varlen")):
            suffix = "varlen_strided" if is_varlen else "strided"
            common = {"H": value_heads, "Hg": q_heads, "DK": 128, "chunk_size": 64, "is_varlen": is_varlen}
            recipes.append(
                {
                    "name": f"mate_gdn_prefill_full_{suffix}_mask_hq{q_heads}_hv{value_heads}_bf16",
                    "constant": f"kGdnPrefill{label}MaskUriHq{q_heads}Hv{value_heads}",
                    "function": "main",
                    "kind": "gdn_prefill",
                    "config": {
                        **common,
                        "DV": 128,
                        "scale": 128**-0.5,
                        "use_initial_state": True,
                        "store_final_state": True,
                        "is_log_space": True,
                        "use_initial_state_mask": True,
                    },
                    "arity": 12,
                }
            )
        # Only emit distinct MATE 0.2.8.post2 _get_mtp_config tile buckets per (Hq, Hv).
        if (q_heads, value_heads) == (16, 48):
            mtp_buckets = (("", 1, ""), ("_b2", 2, "B2"), ("_b4", 4, "B4"))
        elif (q_heads, value_heads) == (8, 24):
            mtp_buckets = (("", 1, ""), ("_b4", 4, "B4"))
        else:
            mtp_buckets = (("", 1, ""),)
        for seq_len in (2, 3, 4):
            for bucket_suffix, rep_batch, bucket_const in mtp_buckets:
                recipes.append(
                    {
                        "name": f"mate_gdn_mtp_checkpoint_hq{q_heads}_hv{value_heads}_bf16_t{seq_len}{bucket_suffix}",
                        "constant": f"kGdnMtpCkptUriHq{q_heads}Hv{value_heads}T{seq_len}{bucket_const}",
                        "function": "main",
                        "kind": "gdn_mtp_ckpt",
                        "config": {"Hg": q_heads, "H": value_heads, "seq_len": seq_len, "rep_batch": rep_batch},
                        "arity": 12,
                    }
                )
    for has_residual in (False, True):
        for write_normed in (False, True):
            r_flag = 1 if has_residual else 0
            wn_flag = 1 if write_normed else 0
            recipes.append(
                {
                    "name": f"mate_gemma_rmsnorm_fp8_h5120_r{r_flag}_wn{wn_flag}",
                    "constant": f"kGemmaRmsNormFp8UriH5120R{r_flag}Wn{wn_flag}",
                    "function": "main",
                    "kind": "gemma_rmsnorm_fp8",
                    "config": {"hidden_size": 5120, "has_residual": has_residual, "write_normed": write_normed},
                    "arity": 7,
                }
            )
    recipes.append(
        {
            "name": "gemm_ops",
            "constant": "kBmmUri",
            "function": "bmm",
            "kind": "bmm",
            "config": {},
            "arity": 11,
        }
    )
    recipes.append(
        {
            "name": "xllm_mate_fmha_fp8_contig_gqa6_gate_quant_v1",
            "constant": "kFa3Fp8ContigGqa6GateQuantUri",
            "function": "fmha_fwd_fp8_contig_gqa6_gate_quant",
            "kind": "fp8_gate_quant_forward",
            "config": {
                "element": "mutlass::float_e4m3_t",
                "head_dim": 256,
                "head_ratio": 6,
                "is_causal": True,
            },
            "arity": 11,
        }
    )
    for dtype in ("bf16", "fp16", "fp8_bf16", "fp8_fp16"):
        for mode in ("ragged", "masked", "contiguous"):
            alignments = (128,) if mode == "contiguous" else (128, 256)
            for alignment in alignments:
                name = f"xllm_mate_moe_{mode}_{dtype}_m{alignment}"
                recipes.append(
                    {
                        "name": name,
                        "constant": "kMoe" + "".join(part.title() for part in name.split("_")[3:]),
                        "kind": "moe_gemm",
                        "config": {"dtype": dtype, "mode": mode, "alignment": alignment},
                        "arity": 11,
                        "assets": ["kernel.o"],
                    }
                )
    recipes.append(
        {
            "name": "qwen4_qsa_prefill_h16_hkv2_qinit",
            "constant": "kQwen4QsaPrefillUri",
            "function": "main",
            "kind": "qsa_prefill",
            "output_indices": [4],
            "q_init_barrier": {"id": 14, "threads": 128},
            "config": {
                "block_n": 64,
                "scale": 1.4426950408889634 / 16,
                "predecode_physical_ids": True,
                "direct_async_gather": True,
                "kv_heads": 2,
                "gqa_group_size": 8,
            },
            "arity": 5,
        }
    )
    recipes.extend(
        [
            {
                "name": "xllm_dsv41_w4a8_masked_gemm",
                "constant": "kDsv41W4a8MaskedGemmUri",
                "function": "dsv41_w4a8_masked_gemm",
                "kind": "dsv41_w4a8_masked_gemm",
                "config": {},
                "arity": 9,
            },
            {
                "name": "xllm_dsv41_w4a8_masked_gu_swiglu",
                "constant": "kDsv41W4a8MaskedGuSwigluUri",
                "function": "dsv41_w4a8_masked_gu_swiglu",
                "kind": "dsv41_w4a8_masked_gu_swiglu",
                "config": {},
                "arity": 11,
            },
            {
                "name": "xllm_dsv41_w4a8_ragged_gu_swiglu",
                "constant": "kDsv41W4a8RaggedGuSwigluUri",
                "function": "dsv41_w4a8_ragged_gu_swiglu",
                "kind": "dsv41_w4a8_ragged_gu_swiglu",
                "config": {},
                "arity": 11,
            },
            {
                "name": "xllm_dsv41_w4a8_ragged_dn",
                "constant": "kDsv41W4a8RaggedDnUri",
                "function": "dsv41_w4a8_ragged_dn",
                "kind": "dsv41_w4a8_ragged_dn",
                "config": {},
                "arity": 9,
            },
            {
                "name": "xllm_dsv41_fp8_mqa_logits_out",
                "constant": "kDsv41Fp8MqaLogitsOutUri",
                "function": "fp8_mqa_logits_out",
                "kind": "dsv41_fp8_mqa_logits_out",
                "config": {},
                "arity": 8,
            },
            {
                "name": "xllm_dsv41_bf16_paged_mqa",
                "constant": "kDsv41Bf16PagedMqaUri",
                "function": "dsv41_bf16_paged_mqa",
                "kind": "dsv41_bf16_paged_mqa",
                "config": {},
                "arity": 15,
            },
            {
                "name": "xllm_dsv41_bf16_sqmma_gate",
                "constant": "kDsv41Bf16SqmmaGateUri",
                "function": "dsv41_bf16_sqmma_gate",
                "kind": "dsv41_bf16_sqmma_gate",
                "config": {},
                "arity": 12,
            },
            {
                "name": "xllm_dsv41_bf16_sqmma_qb_rope",
                "constant": "kDsv41Bf16SqmmaQbRopeUri",
                "function": "dsv41_bf16_sqmma_qb_rope",
                "kind": "dsv41_bf16_sqmma_qb_rope",
                "config": {},
                "arity": 5,
            },
            {
                "name": "xllm_dsv41_bf16_sqmma_woa",
                "constant": "kDsv41Bf16SqmmaWoaUri",
                "function": "dsv41_bf16_sqmma_woa",
                "kind": "dsv41_bf16_sqmma_woa",
                "config": {},
                "arity": 4,
            },
            {
                "name": "xllm_dsv41_bf16_sqmma_ob",
                "constant": "kDsv41Bf16SqmmaObUri",
                "function": "dsv41_bf16_sqmma_ob",
                "kind": "dsv41_bf16_sqmma_ob",
                "config": {},
                "arity": 3,
            },
            {
                "name": "xllm_dsv41_bf16_sqmma_qkva_norm_rope",
                "constant": "kDsv41Bf16SqmmaQkvaNormRopeUri",
                "function": "dsv41_bf16_sqmma_qkva_norm_rope",
                "kind": "dsv41_bf16_sqmma_qkva_norm_rope",
                "config": {},
                "arity": 11,
            },
            {
                "name": "xllm_dsv41_fp4_v4_fast",
                "constant": "kDsv41Fp4V4FastUri",
                "function": "fp4_v2_moe_gu_swiglu",
                "kind": "dsv41_fp4_v4_fast",
                "config": {},
                "arity": 11,
            },
        ]
    )
    return recipes


OPERATOR_RECIPES = _operator_recipes()
TILELANG_OPERATOR_KINDS = (
    "gdn_prefill",
    "gdn_kkt_fixed",
    "gdn_kkt_varlen",
    "gdn_mtp_ckpt",
    "gemma_rmsnorm_fp8",
    "qsa_prefill",
)


def _fused_moe_recipes() -> list[dict[str, Any]]:
    recipes = []
    for fp8 in (False, True):
        for batch in range(1, 9):
            if fp8:
                block_m, block_n, block_k, group_m, warps = (
                    (32, 32, 128, 64, 4) if batch == 1 else (16, 64, 128, 32, 4) if batch <= 4 else (32, 64, 128, 64, 4)
                )
            else:
                block_m, block_n, block_k, group_m, warps = (
                    (32, 32, 128, 1, 4) if batch == 1 else (16, 64, 64, 32, 4) if batch <= 3 else (32, 64, 128, 1, 8)
                )
            for stage in ("gate", "down"):
                recipes.append(
                    {
                        "path": f"xllm_musa_fused_moe_{'fp8' if fp8 else 'bf16'}_aot/b{batch}_{stage}.mubin",
                        "batch_size": batch,
                        "fp8": fp8,
                        "stage": stage,
                        "block_m": block_m,
                        "block_n": block_n,
                        "block_k": block_k,
                        "group_m": group_m,
                        "num_warps": warps,
                        "num_stages": 1,
                    }
                )
    return recipes


FUSED_MOE_RECIPES = _fused_moe_recipes()


def header_content(
    bundle_id: str,
    operators: list[dict[str, Any]],
    fused_moe_kernels: list[dict[str, Any]],
    manifest_sha512: str,
) -> str:
    lines = [
        "// Copyright 2026 The xLLM Authors. All Rights Reserved.",
        "// Generated by xllm/core/kernels/musa/build.py; do not edit.",
        "#pragma once",
        "#include <array>",
        "#include <cstdint>",
        "namespace xllm::kernel::musa::aot {",
        f'inline constexpr const char* kBundleId = "{bundle_id}";',
    ]
    lines.extend(f'inline constexpr const char* {r["constant"]} = "{r["name"]}";' for r in OPERATOR_RECIPES)
    metadata = [r for r in OPERATOR_RECIPES if r["kind"] == "metadata"]
    if (
        len(metadata) != 1
        or metadata[0]["config"]["head_ratios"] != [3, 6, 8]
        or metadata[0]["config"]["num_warps"] != list(range(1, FA3_METADATA_MAX_WARPS + 1))
    ):
        raise ValueError("MUSA FA3 shared metadata requires GQA3/6/8 and every warp tier in order")
    lines.append(f"inline constexpr std::array<const char*, {len(OPERATOR_RECIPES)}> kOperatorUris = {{")
    lines.extend(f"  {r['constant']}," for r in OPERATOR_RECIPES)
    lines.append("};")
    tilelang = [r for r in OPERATOR_RECIPES if r["kind"] in TILELANG_OPERATOR_KINDS]
    lines.append(f"inline constexpr std::array<const char*, {len(tilelang)}> kTileLangOperatorUris = {{")
    lines.extend(f"  {r['constant']}," for r in tilelang)
    lines.append("};")
    artifacts = {"manifest.json": manifest_sha512}
    for record in operators:
        name = record["name"]
        artifacts[f"{name}/{name}.so"] = record["sha512"]
        artifacts.update({f"{name}/{filename}": digest for filename, digest in record["assets"].items()})
    artifacts.update({record["path"]: record["sha512"] for record in fused_moe_kernels})
    lines.extend(
        [
            "struct Artifact {",
            "  const char* path;",
            "  const char* sha512;",
            "};",
            f"inline constexpr std::array<Artifact, {len(artifacts)}> kArtifacts = {{{{",
        ]
    )
    lines.extend(f'  {{"{path}", "{digest}"}},' for path, digest in sorted(artifacts.items()))
    lines.append("}};")
    moe = [r for r in OPERATOR_RECIPES if r["kind"] == "moe_gemm"]
    lines.extend(
        [
            "struct MoeGemmConfig {",
            "  const char* uri;",
            "  const char* mode;",
            "  bool fp8;",
            "  bool fp16;",
            "  int64_t alignment;",
            "};",
            f"inline constexpr std::array<MoeGemmConfig, {len(moe)}> kMoeGemmOperators = {{{{",
        ]
    )
    for recipe in moe:
        config = recipe["config"]
        fp8 = "true" if config["dtype"].startswith("fp8_") else "false"
        fp16 = "true" if config["dtype"].endswith("fp16") else "false"
        lines.append(f'  {{{recipe["constant"]}, "{config["mode"]}", {fp8}, {fp16}, {config["alignment"]}}},')
    lines.append("}};")
    lines.extend(
        [
            "struct FusedMoeKernel {",
            "  const char* path;",
            "  int64_t batch_size;",
            "  int64_t block_m;",
            "  int64_t block_n;",
            "  bool use_fp8;",
            "  bool down;",
            "  uint32_t threads_per_block;",
            "  uint32_t shared_memory;",
            "};",
            f"inline constexpr std::array<FusedMoeKernel, {len(fused_moe_kernels)}> kFusedMoeKernels = {{{{",
        ]
    )
    for record in fused_moe_kernels:
        fp8 = "true" if record["fp8"] else "false"
        down = "true" if record["stage"] == "down" else "false"
        lines.append(
            f'  {{"{record["path"]}", {record["batch_size"]}, {record["block_m"]}, '
            f"{record['block_n']}, {fp8}, {down}, {record['threads_per_block']}, {record['shared_memory']}}},"
        )
    lines.append("}};")
    # Both stages reuse token IDs and expert IDs packed with GATE's block_m.
    kernel_indices = {
        (record["fp8"], record["batch_size"], record["stage"]): index for index, record in enumerate(fused_moe_kernels)
    }
    for fp8, batch in sorted({(record["fp8"], record["batch_size"]) for record in fused_moe_kernels}):
        gate = kernel_indices[fp8, batch, "gate"]
        down = kernel_indices[fp8, batch, "down"]
        lines.append(
            f"static_assert(kFusedMoeKernels[{gate}].block_m == kFusedMoeKernels[{down}].block_m, "
            '"MoE shared token packing requires matching gate/down block_m");'
        )
    lines.extend(["}  // namespace xllm::kernel::musa::aot", ""])
    return "\n".join(lines)
