#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/wave6_sys_async_env.sh"

SPEC_JSON="$(printf '{"method":"mtp","num_speculative_tokens":%d}' "${NUM_SPEC_TOKENS}")"
COMP_JSON="$(printf '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[%s],"max_cudagraph_capture_size":%d,"custom_ops":["all"]}' "${CAPTURE_SIZES}" "${MAX_CAPTURE_SIZE}")"

ASYNC_ARGS=()
case "$(printf '%s' "${ASYNC_SCHEDULING}" | tr '[:upper:]' '[:lower:]')" in
  auto|"") ;;
  1|true|yes|on) ASYNC_ARGS=(--async-scheduling) ;;
  0|false|no|off) ASYNC_ARGS=(--no-async-scheduling) ;;
  *) echo "ERROR: ASYNC_SCHEDULING='${ASYNC_SCHEDULING}' invalid (auto|1|0)" >&2; exit 2 ;;
esac

KV_MEM_ARGS=()
if [ -n "${KV_CACHE_MEMORY_BYTES:-}" ]; then
  KV_MEM_ARGS=("${KV_CACHE_MEMORY_FLAG}" "${KV_CACHE_MEMORY_BYTES}")
fi

VLLM_CMD=(
  vllm serve "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL}"
  --trust-remote-code
  --chat-template "${CHAT_TEMPLATE}"
  --language-model-only
  --tensor-parallel-size 4
  --dtype bfloat16
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --block-size "${BLOCK_SIZE}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --attention-config.backend FLASH_ATTN
  --generation-config vllm
  --override-generation-config '{"temperature":0}'
  --default-chat-template-kwargs '{"reasoning_effort":"off"}'
  --disable-custom-all-reduce
  --stream-interval "${STREAM_INTERVAL}"
  --hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}'
  --speculative-config "${SPEC_JSON}"
  --compilation-config "${COMP_JSON}"
  --kernel-config '{"enable_jit_warmup": false}'
  --kv-cache-dtype "${KV_DTYPE}"
  "${KV_MEM_ARGS[@]}"
  "${ASYNC_ARGS[@]}"
  --host 0.0.0.0
  --port "${PORT}"
)

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "WAVE6_DRY_RUN arm=${ARM} async=${ASYNC_SCHEDULING} kv_mem=${KV_CACHE_MEMORY_BYTES} util=${GPU_MEM_UTIL}"
  echo "SPEC_JSON=${SPEC_JSON}"
  echo "COMP_JSON=${COMP_JSON}"
  echo "ASYNC_ARGS=${ASYNC_ARGS[*]:-<omitted>}"
  printf '%q ' "${VLLM_CMD[@]}"
  printf '\n'
  env | grep -E '^(ARM=|ASYNC_|QWEN4_|MUSA_|MCCL_|VLLM_|OMP_|MKL_|TORCHINDUCTOR_|TRITON_|TOKENIZERS_|KV_|GPU_|MAX_|BLOCK_|STREAM_|PORT=)' | sort
  exit 0
fi

exec "${VLLM_CMD[@]}"
