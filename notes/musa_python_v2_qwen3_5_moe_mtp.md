<!--
  Suggested PR Title:
  feat: enable MUSA python_v2 Qwen3.5 MoE (BF16/FP8) and MTP reusing Qwen4MoE.

  Compare URL:
  https://github.com/fay85/xllm-musa/compare/xllm_main...feat/pyv2-qwen35-moe-mtp
-->

## Description

### Goal

Enable **Qwen3.5/Qwen3.6 MoE** models (verified end-to-end on `Qwen3.6-35B-A3B`) on MUSA `python_v2` with minimal, adaptation-focused changes supporting:

- **Precisions**: both **BF16** and block-scaled **FP8** (`128x128`)
- **Backends**: both **`llm`** (`qwen3_5_moe_text`) and **`vlm`** (`qwen3_5_moe`)
- **Speculative Decoding**: **MTP** (`qwen3_5_moe_mtp`) with MUSA Graph enabled

Kernel/scheduler performance tuning is intentionally kept out of scope and deferred to separate follow-up PRs.

### Layered Design & Key Changes

To maintain strict separation of concerns (**high cohesion, low coupling**) between cross-backend core code and MUSA-specific execution, changes are organized into two cleanly isolated layers:

#### 1. Core Framework / Config Layer (Cross-Backend Boundary — Minimal & Guarded)

- **MUSA-scoped `python_v2` speculative gate**: Update `ModelConfig::validate_python_speculative_decode()` strictly inside `#if defined(USE_MUSA)` to reuse `is_qwen3_5_target_model_type(model_type)` (`qwen3_5`, `qwen3_5_text`, `qwen3_5_moe`, `qwen3_5_moe_text`) instead of hardcoding dense-only strings, leaving `speculative_config.h` and all non-MUSA backends untouched.

#### 2. MUSA Backend Layer (`platforms/musa` & `kernels/musa` — Reuse-First, Zero Duplication)

- **Unified MoE config validation, `decode_capacity`, & `Qwen4MoE` reuse**:
  - Extend `Qwen3_5Config` with optional MoE geometry, `decode_capacity` (`num_speculative_tokens`, `max_seqs_per_batch`, `max_tokens_per_batch`, inherited by `Qwen4Config` so Qwen3.5/3.6 MoE small-batch decode/verify activates `fused_decode_rows` / `qwen4_moe_decode_fused`), EP1 and all-layer/`norm_topk_prob=True` guards, `shared_expert` TP divisibility, and FP8 `128x128` block alignment + `num_experts_per_tok <= 16` validation; remove the `num_experts=0` workaround and duplicate fields/checks in `Qwen4Config`.
  - Instantiate `Qwen4MoE` in `Qwen3_5DecoderLayer` when `cfg.is_moe` is enabled, bind its `tp_norm` communicator, and validate BF16 3D expert tensor shape and dtype in `Qwen4MoE.load_experts()`.
  - Because `Qwen3_5ForConditionalGeneration` (`vlm`) and `Qwen3_5MtpForCausalLM` (`mtp`) inherit from `Qwen3_5ForCausalLM`, both VLM multimodal and MTP draft paths gain MoE support automatically with zero duplicated model code.
- **Self-contained MoE weight loading & FP8 precompilation**:
  - Encapsulate MoE checkpoint loading in `Qwen3_5Model._load_moe()`: TP-shard `shared_expert.{gate,up,down}_proj` to match `Qwen4MoE`, dequantize FP8 `shared_expert` weights when present (with `ceil(dim / 128)` tail-block slicing), upcast `bfloat16` per-expert `weight_scale_inv` tensors to `float32` as emitted by `Qwen3.6-35B-A3B-FP8`, and delegate routed experts to `Qwen4MoE.load_experts()`.
  - Guard the dense `intermediate_size` FP8 TileLang quantize precompile when `cfg.is_moe` is true (where `intermediate_size == 0`) and invoke `precompile_fp8_moe()` instead.
- **Registration & GDN kernel geometry**:
  - Register `qwen3_5_moe_text`, `qwen3_5_moe`, and `qwen3_5_moe_mtp` in MUSA `python_v2` pipeline registrations.
  - Add TP2/TP4 GDN head geometries `(8, 16)` and `(4, 8)` to MUSA AOT generation (updating `PROFILE` cache key and `test_musa_ops.py` expected `gdn_mtp_ckpt` recipe count `18 -> 27`) and native GDN prefill dispatch.

### Verification & Test Results

#### Unit Tests & Static Checks (Reusing Existing Targets per `AGENTS.md#test-scope`)

- **Pre-commit**: `ruff check`, `ruff format`, `codespell`, `clang-format`, `commit-msg` — all **Passed**.
- **C++ gtest (`config_json_test`)**: Full `config_json_test` suite rebuilt on `8b4b37fc1` — **58/58 PASSED** (18 test suites, including `ModelConfigValidationTest` and `SpeculativeConfigTest`).
- **Python pytest (`tests/python_v2/test_qwen3_5_target.py` & `tests/python_v2/test_musa_ops.py`)**: Consolidated Qwen3.5 MoE coverage into a single test case (`test_qwen3_5_moe_reuses_qwen4_moe_and_preserves_qwen4_config`, respecting `AGENTS.md#test-scope`: `0` new test files, `1` net test case, `167` net test lines `<= 250`) covering TP=2 BF16/FP8 `_load_moe` (cross-128-block non-unit FP8 `shared_expert` dequantization, `[gate, up]` expert packing order, `bfloat16 -> float32` expert scale upcast, BF16 3D shape/dtype rejection, FP8 `top-k > 16` rejection), `decode_capacity` / `fused_decode_rows` routing thresholds across BF16 and FP8, `Qwen3_5ForConditionalGeneration` (VLM), `Qwen3_5MtpForCausalLM` (MTP), `Qwen4Config` compatibility, and MUSA registrations (**3/3 PASSED**); updated `test_musa_ops.py` AOT `gdn_mtp_ckpt` count (`18 -> 27`), `(8, 16, 3)` `2:1` head-ratio GDN checkpoint verification, and `(16, 32)` masked prefill (**9/9 PASSED** on 2x MTT S5000 with rebuilt `xllm_export`).

#### End-to-End Real Hardware Verification (MTT S5000, Rebased `8b4b37fc1` + `939acbb0b`, MUSA SDK `4.3.10`, Host Driver `3.3.10-server`, `TP=2`, `MTP k=3`, `MUSA Graph=true`)

Configured with `max_seqs_per_batch=8` (`decode_capacity=32` for BF16) and `max_seqs_per_batch=16` (`decode_capacity=64` for FP8) to exercise `fused_decode_rows` / `qwen4_moe_decode_fused` along with upstream `44d9cd8b4` and `b6dc2b9de`:

| Model / Precision | Backend | Decode Config (`decode_capacity`) | Multimodal Image+Text | GSM-8K 100-Sample (`err=0`) |
|---|---|---|---|---:|
| `Qwen3.6-35B-A3B` (BF16) | `llm` | `TP=2, max_seqs=8, k=3 (32)` | N/A | **98/100 (98.00%)** in 51.3s |
| `Qwen3.6-35B-A3B` (BF16) | `vlm` | `TP=2, max_seqs=8, k=3 (32)` | Red square check (`' red'`) | **98/100 (98.00%)** in 47.0s |
| `Qwen3.6-35B-A3B-FP8` | `llm` | `TP=2, max_seqs=16, k=3 (64)` | N/A | **98/100 (98.00%)** in 36.1s |
| `Qwen3.6-35B-A3B-FP8` | `vlm` | `TP=2, max_seqs=16, k=3 (64)` | Red square check (`' Red'`) | **97/100 (97.00%)** in 32.0s |

#### Qwen4 MoE Regression Verification (`Qwen4-35B-A3B-FP8`, `Qwen4-35B-A3B` BF16, & Existing Qwen4 Unit Tests)

To confirm strict backward compatibility with `Qwen4_MoE` on `8b4b37fc1` + `939acbb0b` (`Qwen4Config` inherits shared MoE validation and `decode_capacity` from `Qwen3_5Config`; `ops/qwen4_moe.py` runtime execution paths are untouched and only `Qwen4MoE.load_experts()`'s BF16 branch adds upfront 3D shape/dtype validation matching the FP8 branch):

- **Real checkpoint config parsing**: Verified `Qwen4Config.from_dict()` on `Qwen4-35B-A3B-FP8/config.json` across `TP=1`, `TP=2`, and `qwen4_mtp_config()` (`num_experts=256`, `num_experts_per_tok=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `fp8=True`, `weight_quant_method=""`).
- **End-to-end real hardware smoke (`Qwen4-35B-A3B-FP8`, MTT S5000, `TP=2`, `--backend=llm`, `MTP k=3`, `block_size=128`, `max_seqs_per_batch=16`, `graph_capture_sizes=1,2,4,8,16`, `MUSA Graph=true`)**: Booted cleanly through TP=2 weight loading, TileLang precompile, and graph warmup (`decode_capacity=64`); **4/4** smoke prompts (math, Python coding, Chinese QA, reasoning) completed with `finish=stop` and accurate answers (`1.84s–3.47s`).
- **`Qwen4-35B-A3B` BF16 real-GPU verification** *(no BF16 `Qwen4-35B-A3B` checkpoint is hosted on local NFS)*:
  - Verified BF16 `Qwen4Config.from_dict()` (`fp8=False`, `decode_capacity=32`, `fused_decode_rows=32`), `Qwen4ForCausalLM` construction with exact `Qwen4-35B-A3B` MoE geometry (`256` experts, `hidden=2048`, `moe_intermediate=512`, `shared=512`), `Qwen4MoE.load_experts()` BF16 validation path, and real-GPU prefill vs `qwen4_moe_decode_fused` forward numerical parity (`max_abs=0.5391` on both paths).
- **Existing Qwen4 & GDN GPU unit tests (2x MTT S5000 with rebuilt `xllm_export` on `8b4b37fc1` + `939acbb0b`)**:
  - `tests/python_v2/test_execution_contract.py -k qwen4`: **1/1 PASSED** (`test_musa_qwen4_graph_masks_warmup_but_not_replay`).
  - `tests/python_v2/test_mtp_draft_scheduler.py`: **5/5 PASSED** (including GPU tests `test_qwen4_tp_draft_selects_sparse_graph_with_idle_dp_peer` and `test_qsa_draft_prefix_finalizes_like_serial_writes`).
  - `tests/python_v2/test_musa_ops.py` (GDN + Qwen4 suite): **9/9 PASSED** (`test_gdn_verify_swap_hazard_bounds_and_aot_recipes` with 27 AOT recipes, `test_gdn_update_verify_metadata_ckpt_write_and_mtp_verify_ckpt` including `(8, 16, 3)`, `test_musa_gdn_prefill_mask_clears_nan_inf_initial_state`, 2-GPU TP `test_qwen4_tp_hc_graph_replay_and_moe_reduction` covering BF16+FP8 MoE + HC + MUSA Graph, `test_qwen4_moe_bf16_topk_and_assignment_order`, QSA x2, GDN verify, and PLE prefetch).

## Related Issues

N/A

## Change Type

- [ ] Bug fix
- [x] New feature
- [ ] Performance improvement
- [ ] Refactor
- [ ] Documentation
- [x] Test
- [ ] Build or CI

## Pull Request Checklist

### PR Title and Commit Messages

- [x] The PR title and each commit message follow the xLLM commit format: `<type>: <subject>`.

### Pre-commit Checks

- [x] I have installed `pre-commit` by running `pip install pre-commit` or an equivalent command.
- [x] I have installed the hooks with `pre-commit install`.
- [x] I have run `pre-commit run --all-files` and fixed any reported issues.

### Self Review

- [x] I have self-reviewed the code according to `.agents/skills/code-review/references/custom-code-style.md`, especially code written or assisted by AI.
- [x] I have rebased this PR onto the latest `xllm_main` branch (`8b4b37fc1`).

### Build and Test Coverage

- [x] Tests follow `AGENTS.md#test-scope` (reused existing `tests/core/framework/config/config_json_test.cpp` and `tests/python_v2/test_qwen3_5_target.py` without adding new test targets).
- [ ] CUDA: `python setup.py build test` has passed on a CUDA machine. *(Not applicable — core gate change is guarded by `#if defined(USE_MUSA)`; remaining changes are MUSA-only.)*
- [ ] NPU: `python setup.py build test` has passed on an NPU machine. *(Not applicable — MUSA-only backend adaptation.)*
- [ ] MLU: `python setup.py build test` has passed on an MLU machine. *(Not applicable — MUSA-only backend adaptation.)*
- [x] MUSA: Full `xllm` + `xllm_export` build on `8b4b37fc1`, `config_json_test` (58/58), `test_qwen3_5_target.py` MoE tests (3/3), `test_execution_contract.py` (1/1), `test_mtp_draft_scheduler.py` (5/5), `test_musa_ops.py` GDN+Qwen4 suite (9/9), MTT S5000 2x2 matrix (`BF16/FP8 x llm/vlm` + MTP `decode_capacity=32/64`), `Qwen4-35B-A3B-FP8` TP=2 smoke (4/4), and `Qwen4-35B-A3B` BF16 GPU forward parity verified.

## Review Revisions & Post-Rebase Updates (Commit Breakdown)

The branch is organized into **2 code commits** (plus this documentation note commit on `fay85/xllm-musa`):

1. **Commit 1 — `feat: enable MUSA python_v2 Qwen3.5 MoE (BF16/FP8) and MTP reusing Qwen4MoE.`** (squashed initial feature + MR `#1489` review fixes):
   - **MUSA-scoped speculative gate (`xllm/core/framework/config/model_config.cpp`)**: Kept `speculative_config.h` at **0 diff** vs `main` so cross-backend VLM Disaggregated PD / service-routing admission (`SpeculativeConfig::is_qwen3_5_mtp_or_dflash2`, consumed solely by `vlm_speculative_pd_transfer_support()` in `master.cpp`; recommended to rename with an explicit `for_vlm_pd` qualifier in a follow-up cleanup) is completely untouched, while single-instance MUSA `python_v2` LLM (`qwen3_5_moe_text`) and VLM (`qwen3_5_moe`) MTP are admitted inside `#if defined(USE_MUSA)` via `is_qwen3_5_target_model_type(model_type)` in `ModelConfig::validate_python_speculative_decode()`.
   - **BF16 expert tensor validation (`xllm/python_v2/platforms/musa/ops/qwen4_moe.py`)**: Added upfront 3D shape (`ndim == 3`, even `gate_up_proj` dim-1) and post-shard `shape`/`dtype` checks in `Qwen4MoE.load_experts()` BF16 branch, matching the existing FP8 branch validation.
   - **Upfront MoE config guards (`models/qwen3_5.py` & `models/qwen4.py`)**:
     - Reject unsupported `decoder_sparse_step != 1`, non-empty `mlp_only_layers`, and `norm_topk_prob=False` in `Qwen3_5Config.from_dict()`.
     - Reject `fp8 and num_experts_per_tok > 16` in `Qwen3_5Config.validate()` to fail fast on the `k <= 16` kernel limit of `fused_moe_preprocess_fp8` / `fused_moe_preprocess_fp8_sqmma`.
     - Guard `or not cfg.is_moe` in `Qwen4Config.from_dict()` when `num_experts=0` is explicitly passed.
   - **FP8 `shared_expert` tail-block dequantization (`models/qwen3_5.py`)**: Use `ceil(dim / 128)` scale shape and `[:rows, :cols]` slicing in `_load_moe()` when `shared_expert_intermediate_size` is not divisible by 128.
   - **Test consolidation & value assertions (`tests/python_v2/test_qwen3_5_target.py` & `tests/python_v2/test_musa_ops.py`)**: Consolidated MoE unit checks into one test function within `AGENTS.md#test-scope` budget; verified cross-128-block non-unit FP8 `shared_expert` dequantization values, `[gate, up]` packing order (`gate_up[0, ::128, 0]`, avoiding CPU `Float8_e4m3fn` `index_cpu`), BF16 error paths, AOT `gdn_mtp_ckpt` count `18 -> 27`, `(8, 16, 3)` `2:1` GDN checkpoint verification, and updated `(16, 32)` masked prefill comment.

2. **Commit 2 — `bugfix: support decode_capacity in Qwen3_5Config for MUSA fused MoE decode.`** (alignment with newly merged upstream commit `44d9cd8b4`):
   - **Background**: Upstream `44d9cd8b4` introduced static per-instance `decode_capacity = requests * (num_speculative_tokens + 1)` on `Qwen4Config` to drive `ops/qwen4_projection.py::fused_decode_rows(cfg)` (`getattr(cfg, "decode_capacity", 0)`), selecting a single consistent reduction path across all decode and `(k + 1)`-wide MTP verify buckets (`qwen4_moe_decode_fused` when `decode_capacity <= 32` for TP2 BF16 or `<= 64` for TP2 FP8, otherwise `_routed_musa`). Without `decode_capacity` on `Qwen3_5Config`, Qwen3.5/3.6 MoE silently received `0` and skipped `qwen4_moe_decode_fused`.
   - **Fix**: Moved `num_speculative_tokens: int = 0`, `max_seqs_per_batch: int = 0`, `max_tokens_per_batch: int = 256`, and `@property def decode_capacity(self) -> int` (with non-negative validation in `validate()` and a transition comment noting consumption by `fused_decode_rows(cfg)` via `Qwen4MoE`) to base class `Qwen3_5Config`, parsed them in `Qwen3_5Config.from_dict()`, and removed the duplicate declarations from subclass `Qwen4Config`.
   - **Verification**: Added white-box `decode_capacity` and `fused_decode_rows(cfg)` assertions in `test_qwen3_5_target.py` (verified via `pytest`, `ruff`, and `clang-format 20.1.6`) covering TP=2 BF16 (`8 x 4 = 32` active vs `16 x 4 = 64 -> 0` fallback), FP8 (`16 x 4 = 64` active), and `Qwen4Config.from_dict` inheritance.

## Reviewer Notes

- **Blast radius**: Non-MUSA backends are unaffected (`model_config.cpp` change is strictly inside `#if defined(USE_MUSA)`, and `speculative_config.h` has 0 diff), and `ops/qwen4_moe.py` runtime execution paths are untouched (only BF16 `load_experts()` adds 3D shape/dtype validation).
- **Module layering & dependency inversion follow-up (`models/qwen4` vs `models/qwen3_5` vs `ops/qwen4_moe`)**:
  - *Current state*: `ops/qwen4_moe.py::Qwen4MoE` has zero imports from `models/` (the import graph `models/qwen4.py -> models/qwen3_5.py -> ops/qwen4_moe.py` is a strict DAG), so there is no circular import. However, `Qwen4MoE(cfg)` currently consumes the full model config object via duck-typing (including `getattr(cfg, "decode_capacity", 0)` via `ops/qwen4_projection.py::fused_decode_rows(cfg)`), coupling an `ops/` module implicitly to model/scheduling config attributes.
  - *Planned follow-up (`refactor:` PR)*: Extract a model-neutral operator module (e.g., `ops/qwen_moe.py`) taking an explicit narrow operator config (`hidden_size`, `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size`, `tp_size`, `fp8`, `fused_decode_rows`) computed at the `models/` boundary, eliminating `getattr` duck-typing and implicit `Qwen4Config`/`Qwen3_5Config` coupling in `ops/`.
- **Scope discipline**: This PR is intentionally limited to clean model/precision/backend adaptation. Follow-up kernel and scheduling optimizations will be submitted in separate, focused PRs.
- **VLM cold-start note**: On first cold boot with `--backend=vlm`, vision FA3 kernel warmup (`head_dim=72, causal=False`) adds ~60-90s once per shared cache; warm starts complete normally across 4xTP2 instances.
