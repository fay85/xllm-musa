#!/usr/bin/env bash
# Launch 8-rank single-node DeepSeek-V4.1-Flash VLM (Wave 5Z2) inside runtime container.
#
# Usage:
#   bash start_vlm_wave5z2.sh <LOG_DIR> <HOST_IP> <PORT> <MASTER_PORT>
#
# Optional env overrides:
#   MODEL                (default: /data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt)
#   MODEL_ID             (default: DeepSeek-V4.1-Flash-1017-W4AFP8-mt)
#   XLLM_BIN_DIR         (default: /tmp/xllm_vlm_wave5z2_bin)
#   DENSE_PREQUANT_DIR   (default: /data/nfs_shared/jiaming.wang/dsv41_flash_opt/assets/dense_prequant_fused)
set -euo pipefail

OUT="${1:?Usage: $0 <LOG_DIR> <HOST_IP> <PORT> <MASTER_PORT>}"
HOST_IP="${2:?Usage: $0 <LOG_DIR> <HOST_IP> <PORT> <MASTER_PORT>}"
PORT="${3:?Usage: $0 <LOG_DIR> <HOST_IP> <PORT> <MASTER_PORT>}"
MASTER_PORT="${4:?Usage: $0 <LOG_DIR> <HOST_IP> <PORT> <MASTER_PORT>}"

MODEL="${MODEL:-/data/nfs_shared/models/DeepSeek-V4.1-Flash-1017-W4AFP8-mt}"
MODEL_ID="${MODEL_ID:-DeepSeek-V4.1-Flash-1017-W4AFP8-mt}"
XLLM_BIN_DIR="${XLLM_BIN_DIR:-/tmp/xllm_vlm_wave5z2_bin}"
XLLM_BIN="${XLLM_BIN_DIR}/xllm"
DENSE_PREQUANT_DIR="${DENSE_PREQUANT_DIR:-/data/nfs_shared/jiaming.wang/dsv41_flash_opt/assets/dense_prequant_fused}"

mkdir -p "${OUT}"

# ---------------------------------------------------------------------------
# 1. Base runtime & MUSA / MCCL environment
# ---------------------------------------------------------------------------
source /opt/xllm/runtime_env.sh single
export LD_LIBRARY_PATH="${XLLM_BIN_DIR}:${LD_LIBRARY_PATH}"
export LD_PRELOAD="/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so:/opt/xllm/lib/libmusa_backend_init.so"
export PYTHONPATH=""

export MUSA_MODULE_LOADING=EAGER
export MUSA_DEVICE_ORDER=PCI_BUS_ID
export TORCH_MUSA_ARCH_LIST=31
export TORCH_MCCL_ENABLE_MONITORING=0
export TORCH_MCCL_ASYNC_ERROR_HANDLING=0
export MTHREADS_DRIVER_CAPABILITIES=all
export PYTORCH_MUSA_ALLOC_CONF=expandable_segments:False
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export TOKENIZERS_PARALLELISM=true
export XLLM_FAST_TOKENIZER_PARALLEL_ENCODE=1
export XLLM_PROCESS_GROUP_ASYNC_TIMEOUT_SECONDS=120
export XLLM_MUSA_PYTHON_LIB=/usr/local/lib/python3.10/dist-packages/torch_musa/lib/libmusa_python.so
export XLLM_TILELANG_LIB=/usr/local/lib/python3.10/dist-packages/tilelang/lib/libtilelang.so

# ---------------------------------------------------------------------------
# 2. MUSA collectives (1-barrier fused IPC AR/AG/RS) & FA3
# ---------------------------------------------------------------------------
export XLLM_MUSA_NATIVE_COLLECTIVES_TP_ONLY=1
export XLLM_MUSA_NATIVE_SYNC_COLLECTIVES=1
export XLLM_MUSA_POOL_COMPUTE_STREAM=1
export XLLM_MUSA_ENABLE_TP_CUSTOM_AR=1
export XLLM_MUSA_CUSTOM_AR_IN_GRAPH=1
export XLLM_MUSA_CUSTOM_AR_STATIC_GRAPH_BUF=1
export XLLM_MUSA_CUSTOM_AR_FUSED_1BARRIER=1
export XLLM_MUSA_CUSTOM_AG_FUSED_1BARRIER=1
export XLLM_MUSA_CUSTOM_RS_FUSED_1BARRIER=1
export XLLM_MUSA_CUSTOM_AR_FLUSH_MODE=4
export XLLM_MUSA_CUSTOM_AR_SMALL_THREADS=64
export XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BYTES=65536
export XLLM_MUSA_CUSTOM_AR_SMALL_MAX_BLOCKS=60
export XLLM_USE_FA3=1
export XLLM_USE_FA3_DECODE=1
export XLLM_PACKED_PREFILL_PIECEWISE=0
export XLLM_PIECEWISE_CAPTURE_FA3=1
export XLLM_SPEC_VERIFY_LARGE_BATCH_EAGER=0

# ---------------------------------------------------------------------------
# 3. Model assets & core native V4.1 / VLM settings
# ---------------------------------------------------------------------------
export XLLM_DSV41_EXPERT_FORMAT=w4afp8_mt
export XLLM_DSV41_DSPARK_NATIVE=1
export XLLM_DSV41_MODEL_NONDEFAULT_STREAM=1
export XLLM_DSV41_SINGLE_NODE_HYBRID=1
export XLLM_DSV41_MAX_CONCURRENT_PREFILLS=1
export XLLM_DSV41_MUSA_ATTENTION_QUANT=original_qdq
export XLLM_DSV41_OWNER_DEEPEP_LL=0
export XLLM_DSV4_DFLASH_FP8_LM_HEAD=0
export XLLM_DSV41_ENGRAM_CPU_OFFLOAD=1
export XLLM_DSV41_ENGRAM_HASH_STATE=/opt/xllm/v41_assets/engram_hash_state.native
export XLLM_DSV41_MATE_MHC_DIR=/opt/xllm/v41_assets/mhc
export XLLM_DSV41_PREFILL_MATE_FP8_INDEXER_SO=/opt/xllm/v41_assets/indexer_mate/mate_fp8_mqa_logits_h32_d128_q4_kv128_full_out.so
export XLLM_DSV41_TARGET_MATE_SPARSE_SO=/opt/xllm/v41_assets/sparse_h64_028/libdeepseek_v41_sparse_h64_bf16.so
export XLLM_DSV41_MATE_SPARSE_SO=/opt/xllm/v41_assets/sparse_h8_028/libdeepseek_v41_sparse_h8_bf16.so
export XLLM_DSV41_INDEXER_AOT_DIR=/opt/xllm/v41_assets/indexer_aot
export XLLM_DSV41_DENSE_PREQUANT_DIR="${DENSE_PREQUANT_DIR}"
export XLLM_DSV41_DECODE_PREQUANT_DIR=/opt/xllm/v41_assets/dense_prequant_tp1
export XLLM_DSV41_MATE_MUBIN_ENABLE=0
export XLLM_DSV41_MHC_PRENORM_BIG_TILE=1
export XLLM_DSV41_PREFILL_ALLOC_WARMUP=1
export XLLM_VLM_DEFAULT_PROCESSOR_CACHE_ITEMS=2048

# ---------------------------------------------------------------------------
# 4. Prefill & Prefix-Cache restore optimizations
# ---------------------------------------------------------------------------
export XLLM_DSV41_BOUNDED_PREFILL_REPLAY=1
export XLLM_DSV41_SKIP_INTERMEDIATE_CED=1
export XLLM_DSV41_PREFILL_QUERY_PARTITION=1
export XLLM_DSV41_PREFILL_RESIDUAL_PARTITION=1
export XLLM_DSV41_PREFILL_CONTEXT_KV_PARTITION=1
export XLLM_DSV41_PREFILL_COMPRESSOR_PROJECTION_PARTITION=1
export XLLM_DSV41_PREFILL_GATE_ROW_PARTITION=1
export XLLM_DSV41_PREFILL_SHARED_ROW_PARTITION=0
export XLLM_DSV41_PREFILL_COMPACT_EXPERTS=0
export XLLM_DSV41_PREFILL_FP8_EP_GATHER=1
export XLLM_DSV41_PREFILL_BF16_EP_REDUCE=1
export XLLM_DSV41_PREFILL_CACHE_READ_REUSE=1
export XLLM_DSV41_PREFILL_CUSTOM_ALLREDUCE=0
export XLLM_DSV41_PREFILL_IPC_SMALL_COLL=0
export XLLM_DSV41_PREFILL_DIRECT_ROPE_TABLE=1
export XLLM_DSV41_PREFILL_FUSED_SWA_COMMIT=1
export XLLM_DSV41_PREFILL_WIDE_SWA_COMMIT=1
export XLLM_DSV41_PREFILL_GATE_BF16_FP32=1
export XLLM_DSV41_PREFILL_MHC_FUSED_REDUCE=1
export XLLM_DSV41_PREFILL_MHC_FAST_FUSE=0
export XLLM_DSV41_PREFILL_PARALLEL_SWIGLU=1
export XLLM_DSV41_PREFILL_RAGGED_M256=1
export XLLM_DSV41_PREFILL_RAGGED_M256_MIN_ROWS=3072
export XLLM_DSV41_RAGGED_MIN_ROWS=256
export XLLM_DSV41_RAGGED_ASYNC_ITEM=1
export XLLM_DSV41_RAGGED_VEC8=1
export XLLM_DSV41_PREFILL_ROPE_QDQ=1
export XLLM_DSV41_PREFILL_ALLOW_16384=1
export XLLM_DSV41_PREFILL_ALLOW_32768=1
export XLLM_DSV41_PREFILL_ROW_LIMIT=16384
export XLLM_DSV41_PREFILL_OUTPUT_ROPE_INPLACE=1
export XLLM_DSV41_PREFILL_OUTPUT_ROPE_V2=1
export XLLM_DSV41_PREFILL_OUT_ROPE_TRANSPOSE=1
export XLLM_DSV41_FUSED_OB_TRANSPOSE_QUANT=1
export XLLM_DSV41_PREFILL_SHARED_RS_OVERLAP=1
export XLLM_DSV41_PREFILL_FFI_SYNC=0
export XLLM_DSV41_PREFILL_TAIL_FUSED=1
export XLLM_DSV41_ZEROCOPY_PREFILL_TAIL=1
export XLLM_DSV41_SKIP_DUMMY_RING_CAT=1
export XLLM_DSV41_WIDE_PREFILL_COMMIT=1
export XLLM_DSV41_COMPRESSOR_NO_TILE=1
export XLLM_DSV41_LOCAL_COMPRESSOR_PUBLISH=1
export XLLM_DSV41_FUSED_COMPRESSOR_PROJ=1
export XLLM_DSV41_PAD_NON_MULT8_PREFILL=1
export XLLM_DSV41_FAST_NON_MULT8_SPLIT=0
export XLLM_DSV41_ATTN_QUANT_V2=1
export XLLM_DSV41_KEY_ROPE_VEC8=1
export XLLM_DSV41_Q_EMPTY=1
export XLLM_DSV41_WOA_MATE_FP8=0
export XLLM_DSV41_FUSED_OUT_PROJ_FP8=0
export XLLM_DSV41_LATE_SHARED_OVERLAP=0
export XLLM_DSV41_OVERLAP_INPUT_AG_GATE=0
export XLLM_DSV41_PREFILL_EP_DYNAMIC_BALANCE=1
export XLLM_DSV41_EP_BALANCE_CACHE_SLOTS=20
export XLLM_DSV41_EP_BALANCE_MAX_EXPERTS=20
export XLLM_DSV41_EP_BALANCE_AG_ROUNDS=1
export XLLM_DSV41_EP_BALANCE_SKEW_THRESH=384
export XLLM_DSV41_EP_BALANCE_MISS_SKEW_THRESH=4096
export XLLM_DSV41_EP_BALANCE_MIN_GAIN=256
export XLLM_DSV41_EP_BALANCE_MISS_MIN_GAIN=1536
export XLLM_DSV41_PREFILL_BUDDY_EXPERTS=0
export XLLM_DSV41_W5W_PREFILL_BF16_DENSE=1
export XLLM_DSV41_W5W_PREFILL_BF16_QDQ=1
export XLLM_DSV41_W5Y_FAST_RESTORE_HISTORY=1

# ---------------------------------------------------------------------------
# 5. Decode / Spec-Verify / DSpark Draft & Wave 5P-5Z2 fused kernels
# ---------------------------------------------------------------------------
export XLLM_DSV41_ATTENTION_MULTI_STREAM=1
export XLLM_DSV41_ATTENTION_NUM_STREAMS=2
export XLLM_DSV41_BATCHED_DECODE=1
export XLLM_DSV41_BATCHED_INDEXER_SCORE=1
export XLLM_DSV41_FULL_DECODE_GRAPH=1
export XLLM_DSV41_FULL_DRAFT_GRAPH=1
export XLLM_DSV41_STATIC_DRAFT=1
export XLLM_DSV41_DRAFT_CUSTOM_AR=1
export XLLM_DSV41_DRAFT_SMALL_COMMIT=1
export XLLM_DSV41_DRAFT_FUSED_MARKOV_GRAPH=1
export XLLM_DSV41_DRAFT_MARKOV_GRAPH=0
export XLLM_DSV41_DRAFT_MARKOV_TCU_BATCHED=0
export XLLM_DSV41_DRAFT_GREEDY_LOCAL_HEAD=1
export XLLM_DSV41_TARGET_GREEDY_LOCAL_HEAD=1
export XLLM_DSV4_FAST_GREEDY_VERIFY=1

export XLLM_DSV41_REPLICATED_ATTENTION=1
export XLLM_DSV41_SHARED_EXPERT_TP=0
export XLLM_DSV41_PRECAPTURE_DP1_BUCKETS=
export XLLM_DSV41_PRECAPTURE_DP1_CAPS=
export XLLM_DSV41_DP1_GRAPH_BUCKET_PAD=1
export XLLM_DSV41_PAD_DECODE_POW2=1
export XLLM_DSV41_GRAPH_ONLY_POW2=1
export XLLM_DSV41_DECODE_3072_BUCKET=1
export XLLM_DSV41_DECODE_21504_BUCKET=1
export XLLM_DSV41_DECODE_41216_BUCKET=1

export XLLM_DSV41_DECODE_TP8_SLICE=1
export XLLM_DSV41_DECODE_SHARED_TP8=1
export XLLM_DSV41_DECODE_SHARED_TP8_OVERLAP=0
export XLLM_DSV41_DECODE_TP8_MAX_ROWS=128
export XLLM_DSV41_DECODE_TP8_SKIP_QDQ=1
export XLLM_DSV41_DECODE_TP8_FP8_GEMM=0
export XLLM_DSV41_DP8_BATCHED_DECODE=1
export XLLM_DSV41_CUSTOM_RS_BF16=1
export XLLM_DSV41_DP_FP8_PACKED_GATHER=1
export XLLM_DSV41_DP_IPC_ALLGATHER=1
export XLLM_DSV41_DIRECT_BF16_COMBINE=1
export XLLM_DSV41_DECODE_DIRECT_BF16_MOE=1
export XLLM_DSV41_DECODE_BF16_SKIP_QDQ=1
export XLLM_DSV41_STRIDED_EXPERTS=1

export XLLM_DSV41_DECODE_CACHE_READ_REUSE=1
export XLLM_DSV41_DECODE_REUSE_PACKED_KV=1
export XLLM_DSV41_DECODE_DIRECT_PAGED_KEY_READ=1
export XLLM_DSV41_DECODE_EP_CUSTOM_AR=1
export XLLM_DSV41_DECODE_FFN_TAIL_GRAPH=0
export XLLM_DSV41_DECODE_FUSED_SWA_READ=1
export XLLM_DSV41_DECODE_MHC_FUSED_REDUCE=1
export XLLM_DSV41_DECODE_MHC_FAST_FUSE=1
export XLLM_DSV41_MHC_DECODE_USE_V13_META=0
export XLLM_DSV41_V13_MHC_META=1
export XLLM_DSV41_MHC_PREFILL_SPLITS=4
export XLLM_DSV41_MHC_PREFILL_BF16_GEMM=0
export XLLM_DSV41_MHC_FUSE_PRE_NORM=1
export XLLM_DSV41_MHC_FUSE_MID_NORM=1
export XLLM_DSV41_MHC_FUSE_POST=1
export XLLM_DSV41_MHC_FUSED_FP8=1
export XLLM_DSV41_DECODE_MHC_CROSS_LAYER=1
export XLLM_DSV41_DECODE_MHC_FUSED_META_NORM=0
export XLLM_DSV41_MHC_META_FUSED_FP32=0
export XLLM_DSV41_DECODE_MHC_META_OVERLAP=1
export XLLM_DSV41_DECODE_AR_MHC_FUSED=1
export XLLM_DSV41_DECODE_W4A8_AR_MHC_FUSED=0
export XLLM_DSV41_DECODE_W4A8_FAST_INT4=0
export XLLM_DSV41_DECODE_PACKED_QKV=0
export XLLM_DSV41_DECODE_PACKED_SHARED_GATE_UP=0
export XLLM_DSV41_DECODE_SHARED_FUSED_GEMV=0
export XLLM_DSV41_DECODE_PURE_SHARED_OVERLAP=0
export XLLM_DSV41_SHARED_FUSED_SWIGLU=1
export XLLM_DSV41_DECODE_ROPE_QDQ=1
export XLLM_DSV41_DECODE_FUSED_ROPE=1
export XLLM_DSV41_DIRECT_ROPE_TABLE=1
export XLLM_DSV41_GATHER_BF16_BITS=1
export XLLM_DSV41_CUSTOM_AR_BF16=1
export XLLM_DSV41_VEC4_GATHER_CACHE=1
export XLLM_DSV41_FUSED_SPEC_SNAPSHOT=1
export XLLM_DSV41_GATE_CACHE_FP32_WEIGHT=1
export XLLM_DSV41_GATE_SIMT=0
export XLLM_DSV41_GATE_BF16_FP32=1
export XLLM_DSV41_DECODE_FUSED_GATE=0
export XLLM_DSV41_DECODE_FUSED_GATE_VBIAS=1
export XLLM_DSV41_HC_METADATA_WARP=1
export XLLM_DSV41_MHC_SMALL_BATCH_FUSION=1
export XLLM_DSV41_PARALLEL_GATE_TOPK=1

# Indexer / TopK / Sparse selection
export XLLM_DSV41_INDEXER_LONG_RADIX=1
export XLLM_DSV41_INDEXER_MAX_SELECT_WIDTH=32768
export XLLM_DSV41_INDEXER_PLAN_FUSED=1
export XLLM_DSV41_SHORT_CONTEXT_INDEXER=1
export XLLM_DSV41_SHORT_UNPAD_TOPK=1
export XLLM_DSV41_PAGED_INDEXER_SCORE_Q1=1
export XLLM_DSV41_NATIVE_RADIX_TOPK=1
export XLLM_DSV41_TP_SHARD_DECODE_INDEXER=1
export XLLM_DSV41_TP_SHARD_DECODE_INDEXER_ALL=1

# Verify & W4A8
export XLLM_DSV41_SPEC_SELECTIVE_COMMIT=1
export XLLM_DSV41_VERIFY_CUSTOM_AR=1
export XLLM_DSV41_VERIFY_FUSED_INDEX_FILTER=1
export XLLM_DSV41_VERIFY_FUSED_SWA_READ=1
export XLLM_DSV41_VERIFY_MERGE_GATE_ROUTES=1
export XLLM_DSV41_VERIFY_NORMALIZED_PICKS=1
export XLLM_DSV41_VERIFY_PACKED_COMPRESSED_READ=1
export XLLM_DSV41_VERIFY_QKV_PROJECTION_OVERLAP=1
export XLLM_DSV41_VERIFY_SHARED_EXPERT_OVERLAP=1
export XLLM_DSV41_VERIFY_SKINNY_PROJECTION=1
export XLLM_DSV41_W4A8_STATIC_ACTIVATION=1
export XLLM_DSV41_W4A8_VALID_PREFIX_SWIGLU=1

# Engram & Wctx
export XLLM_DSV41_FAST_ENGRAM_HASH=1
export XLLM_DSV41_FAST_ENGRAM_HASH_SMALL=0
export XLLM_DSV41_ENGRAM_CPU_PARALLEL=1
export XLLM_DSV41_ASYNC_ENGRAM_PREFILL=1
export XLLM_DSV41_ENGRAM_TILED_HOIST=0
export XLLM_DSV41_ENGRAM_CPU_LUT_DEQUANT=1
export XLLM_DSV41_WCTX_NO_SYNC=1
export XLLM_DSV41_WCTX_NO_SYNC_BATCH=0
export XLLM_DSV41_WCTX_GRAPH=1
export XLLM_DSV41_WCTX_C1_FAST=1

# Wave 5P-5Z2 feature toggles
export XLLM_DSV41_W5P_FAST_GEMV=0
export XLLM_DSV41_W5P_AR_MHC_SPLIT=1
export XLLM_DSV41_W5Q_FAST_MHC_META=0
export XLLM_DSV41_W5Q_GRAPH_GREEDY_HEAD=1
export XLLM_DSV41_W5Q_FAST_W4A8_QUANT=0
export XLLM_DSV41_W5Q_MULTIBLOCK_SELECT=1
export XLLM_DSV41_W5Q_FAST_IDX_HW=1
export XLLM_DSV41_W5R_ZERO_COPY_AUX_HIDDEN=1
export XLLM_DSV41_W5R_FAST_DECODE_ENGRAM_HASH=1
export XLLM_DSV41_W5R_FAST_COMBINE=1
export XLLM_DSV41_W5R_FAST_DRAFT_MARKOV=0
export XLLM_DSV41_W5R_SINGLE_SELECT=0
export XLLM_DSV41_W5S_HW_FP8_W4A8=1
export XLLM_DSV41_W5S_FAST_IDX_KEY=1
export XLLM_DSV41_W5S_DRAFT_NO_CLONE=1
export XLLM_DSV41_W5T_FAST_GATE_GEMV=1
export XLLM_DSV41_W5T_TP8_WCTX_PROJ=1
export XLLM_DSV41_W5T_DRAFT_FAST_ATTN=1
export XLLM_DSV41_W5U_WMMA_WCTX_PROJ=1
export XLLM_DSV41_W5V_WMMA_INDEXER_Q1=1
export XLLM_DSV41_W5V_LAZY_DYN_VIS=1
export XLLM_DSV41_W5V_SKIP_ALLFIT_CANDIDATES=1
export XLLM_DSV41_W5V_ZERO_FREE_DISPATCH=1
export XLLM_DSV41_W5V_WMMA_MHC_META=1
export XLLM_DSV41_W5V_WMMA_MHC_SPLITS=16
export XLLM_DSV41_W5V_MHC_SIDE_LOW_PRIO=1
export XLLM_DSV41_W5V_AR_MHC_FLUSH_MODE=4
export XLLM_DSV41_W5X_WMMA_MHC_1KERNEL=0
export XLLM_DSV41_W5Z_WMMA_IDX_MAX_GRID=0
export XLLM_DSV41_W5Z2_FUSED3_SELECT=0

# ---------------------------------------------------------------------------
# 6. Launch 8 ranks (dp=1, tp=8, ep=8, DSpark=5, Prefix Cache ON)
# ---------------------------------------------------------------------------
for rank in 0 1 2 3 4 5 6 7; do
  MTHREADS_VISIBLE_DEVICES="${rank}" nohup setsid "${XLLM_BIN}" \
    --enable_native_service_adapter=true \
    --backend=vlm \
    --task=generate \
    --model_impl=native \
    --nnodes=8 \
    --dp_size=1 \
    --ep_size=8 \
    --cp_size=1 \
    --communication_backend=mccl \
    --block_size=128 \
    --max_memory_utilization=0.85 \
    --kv_cache_dtype=auto \
    --enable_prefix_cache=true \
    --enable_in_batch_prefix_cache=false \
    --max_tokens_per_batch=32768 \
    --max_seqs_per_batch=16 \
    --max_concurrent_requests=32 \
    --num_request_handling_threads=8 \
    --num_response_handling_threads=8 \
    --max_tokens_per_chunk_for_prefill=4096 \
    --enable_chunked_prefill=true \
    --prefill_scheduling_memory_usage_threshold=0.95 \
    --host_blocks_factor=0 \
    --enable_shm=true \
    --enable_schedule_overlap=false \
    --num_speculative_tokens=5 \
    --enable_graph=false \
    --enable_disagg_pd=false \
    --kv_split_size=1 \
    --enable_online_profile=false \
    --enable_service_routing=false \
    --speculative_algorithm=DSpark \
    --instance_role=DEFAULT \
    --model="${MODEL}" \
    --model_id="${MODEL_ID}" \
    --host="${HOST_IP}" \
    --port="${PORT}" \
    --master_node_addr="${HOST_IP}:${MASTER_PORT}" \
    --node_rank="${rank}" \
    --draft_model="${MODEL}" \
    > "${OUT}/rank${rank}.log" 2>&1 < /dev/null &
done

for i in $(seq 1 120); do
  sleep 3
  if ! pgrep -f "${XLLM_BIN}" >/dev/null; then
    echo "XLLM_VLM_DIED at $((i*3))s"
    tail -n 35 "${OUT}/rank0.log"
    exit 1
  fi
  if curl -sf "http://${HOST_IP}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "XLLM_VLM_WAVE5Z2_READY at $((i*3))s"
    exit 0
  fi
done

echo "TIMEOUT waiting for http://${HOST_IP}:${PORT}/v1/models"
tail -n 35 "${OUT}/rank0.log"
exit 1
