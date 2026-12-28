#!/usr/bin/env bash
# Wave6 Module-Sys-Async deterministic launcher config (CPU/static; does NOT launch vLLM).
# Sourced by run_wave6_outer.sh / run_wave6_inner.sh / run_k2.sh / run_k3.sh.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GOTO_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false

ARM="${ARM:-k2}"
case "${ARM}" in
  k2|baseline_k2)
    ARM="k2"
    NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-2}"
    CAPTURE_SIZES="${CAPTURE_SIZES:-3,64,192}"
    MAX_CAPTURE_SIZE="${MAX_CAPTURE_SIZE:-192}"
    DRAFT_PREWARM_DEFAULT="3,64,192"
    ;;
  k3|candidate_k3)
    ARM="k3"
    NUM_SPEC_TOKENS="${NUM_SPEC_TOKENS:-3}"
    CAPTURE_SIZES="${CAPTURE_SIZES:-4,64,256}"
    MAX_CAPTURE_SIZE="${MAX_CAPTURE_SIZE:-256}"
    DRAFT_PREWARM_DEFAULT="3,4,64,192,256"
    ;;
  *) echo "ERROR: ARM='${ARM}' unsupported (expected k2 or k3)" >&2; exit 2 ;;
esac
export ARM NUM_SPEC_TOKENS CAPTURE_SIZES MAX_CAPTURE_SIZE

source /workspace/musa_env.sh
export MUSA_VISIBLE_DEVICES=0,1,2,3 MTHREADS_VISIBLE_DEVICES=0,1,2,3 CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="/workspace/tmp/pid_$$"
mkdir -p "${TMPDIR}"
export MUSA_EXECUTION_TIMEOUT=3000000
export TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor TRITON_CACHE_DIR=/workspace/.cache/triton
export VLLM_DISABLE_SHARED_EXPERTS_STREAM=1 VLLM_USE_DEEP_GEMM_E8M0=0
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_USE_BREAKABLE_CUDAGRAPH=0
export QWEN4_TMPDIR_PER_PID=1

# ---- Deterministic launch/runtime parameters (overridable via environment) ----
export PORT="${PORT:-8000}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-69632}"
# NOTE: with --kv-cache-memory set, vLLM skips memory profiling and IGNORES
# gpu_memory_utilization for KV sizing. But request_memory() still validates
# util * total_memory <= init free memory (45.5-45.8 GiB observed); 0.96*47.9=45.98
# would FAIL that check. Keep 0.935 (validated in phase5); ceiling ~0.950.
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.935}"
export KV_DTYPE="${KV_DTYPE:-fp8_e4m3}"
export KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-31250000000}"
# Canonical vLLM flag is --kv-cache-memory-bytes; --kv-cache-memory is an
# unambiguous argparse prefix alias and was parse-tested OK in this build.
export KV_CACHE_MEMORY_FLAG="${KV_CACHE_MEMORY_FLAG:---kv-cache-memory}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
export BLOCK_SIZE="${BLOCK_SIZE:-32}"
export STREAM_INTERVAL="${STREAM_INTERVAL:-8}"
export MODEL_PATH="${MODEL_PATH:-/workspace/models/Qwen4-35B-A3B-W4A16}"
export SERVED_MODEL="${SERVED_MODEL:-Qwen4-35B-A3B}"
export CHAT_TEMPLATE="${CHAT_TEMPLATE:-/workspace/models/Qwen4-35B-A3B/tokenizer-compat/chat_template.jinja}"
export NUMA_PINNER="${NUMA_PINNER:-/workspace/qwen4_moe_plugin/track_e_system/numa_pin_vllm.py}"
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB:-128}"

# Async scheduling toggle: auto (omit flag; build default auto-enables True for MTP),
# 1/true/on -> --async-scheduling, 0/false/off -> --no-async-scheduling.
export ASYNC_SCHEDULING="${ASYNC_SCHEDULING:-auto}"

# ---- Positive switches (FastMoE/C/F/Y/I/W/D2/K/J1/J2/J3/HH/AA) ----
export QWEN4_PLE_SYNC_LOOKUP=1
export QWEN4_PLE_PINNED=0
export QWEN4_TRITON_PLE_NGRAM=1 QWEN4_FUSED_GEMMA_NORM=1 QWEN4_LOCAL_ARGMAX=1
export QWEN4_S4000_W4A16=1 QWEN4_FAST_MOE=1 QWEN4_FAST_MOE_MAX_M="${QWEN4_FAST_MOE_MAX_M:-2048}"
export QWEN4_FAST_MOE_PREWARM_M="${QWEN4_FAST_MOE_PREWARM_M:-3,4,5,64,192,256,320}"
export QWEN4_DP_LOCAL_ARGMAX=1 QWEN4_FAST_GDN=1 QWEN4_TRACKF_HC_FUSED=1
export QWEN4_HC_LANE_PACKED=1 QWEN4_FAST_TOKENIZER=1
export QWEN4_MUSA_GRAPH_SYNC=1
export QWEN4_MUSA_GRAPH_SYNC_MODE=target_only
export MCCL_GRAPH_REGISTER=1 MUSA_ENABLE_LLC_OPT=1
export QWEN4_MTP_DRAFT_W4A16=1 QWEN4_MTP_DRAFT_FC_LOCAL=1
export QWEN4_MTP_DRAFT_W4A16_MAX_M="${QWEN4_MTP_DRAFT_W4A16_MAX_M:-2048}"
export QWEN4_MTP_DRAFT_W4A16_PREWARM_M="${QWEN4_MTP_DRAFT_W4A16_PREWARM_M:-${DRAFT_PREWARM_DEFAULT}}"
export QWEN4_TRACK_I_FUSED_SMALL=1 QWEN4_LOCAL_ARGMAX_1D=1 QWEN4_TRACK_W_ROUTER_FUSION=1
export QWEN4_QSA_DYNAMIC_INDEXER=1 QWEN4_QSA_SPARSE_KV=1
export QWEN4_QSA_KV8BIT=1
export QWEN4_QSA_KV8BIT_STORE="${QWEN4_QSA_KV8BIT_STORE:-native}"
export QWEN4_TRACKF_QSA_EPILOGUE="${QWEN4_TRACKF_QSA_EPILOGUE:-1}"
export QWEN4_QSA_INPLACE_DRAFT_METADATA="${QWEN4_QSA_INPLACE_DRAFT_METADATA:-1}"

# ---- Phase5 integrated tracks (new Track env flags) ----
export QWEN4_QSA_INDEXER_J3="${QWEN4_QSA_INDEXER_J3:-1}"
export QWEN4_HC_LANE2="${QWEN4_HC_LANE2:-1}"
export QWEN4_QSA_SPARSE_WMMA="${QWEN4_QSA_SPARSE_WMMA:-1}"
export QWEN4_SHARE_QSA_TOPK_BUFFER="${QWEN4_SHARE_QSA_TOPK_BUFFER:-1}"
export QWEN4_MTP_DRAFT_FREE_BF16="${QWEN4_MTP_DRAFT_FREE_BF16:-0}"
export QWEN4_QSA_DISABLE_ROPE_POS_CACHE="${QWEN4_QSA_DISABLE_ROPE_POS_CACHE:-1}"
export QWEN4_QSA_ALLOW_MROPE="${QWEN4_QSA_ALLOW_MROPE:-1}"

# Optional MCCL channel caps (default OFF). World1 allreduce test showed NO
# thread reduction from these caps (202 threads in every case) and they can
# throttle TP4 collective channel parallelism, so keep off in production.
if [ "${MCCL_THREAD_CAPS:-0}" = "1" ]; then
  export MCCL_MIN_NCHANNELS="${MCCL_MIN_NCHANNELS:-1}"
  export MCCL_MAX_NCHANNELS="${MCCL_MAX_NCHANNELS:-1}"
  export MCCL_MIN_P2P_NCHANNELS="${MCCL_MIN_P2P_NCHANNELS:-1}"
  export MCCL_MAX_P2P_NCHANNELS="${MCCL_MAX_P2P_NCHANNELS:-1}"
  export MCCL_SOCKET_NTHREADS="${MCCL_SOCKET_NTHREADS:-1}"
  export MCCL_NSOCKS_PERTHREAD="${MCCL_NSOCKS_PERTHREAD:-1}"
fi

# ---- Obsolete / negative switches (must not be inherited) ----
unset QWEN4_QSA_SHORT_FAST QWEN4_QSA_SHARED_KV QWEN4_QSA_IDX_SHORT_MIN \
      QWEN4_QSA_FAST_MAX_SEQ QWEN4_QSA_FUSED_QKNORM QWEN4_QSA_DENSE \
      QWEN4_S4000_W4A16_DEBUG QWEN4_MOE_FORCE_GEMV \
      QWEN4_DISABLE_MP22_FUSED_MOE VLLM_QWEN4_PROFILE_LAYERS \
      QWEN4_PROFILE_LAYERS QWEN4_LOCAL_ARGMAX_FUSED \
      QWEN4_MTP_DRAFT_TOPK QWEN4_DRAFT_EOS_MASK || true
