#!/usr/bin/env bash
# Wave6 k3 launcher wrapper (read-only overlay over shared track_cfg_k3 launcher).
# Does not edit shared scripts; exports overrides that track_cfg_k3/cfg_env.sh
# honors via ${VAR:-default}. Does NOT start vLLM when DRY_RUN=1.
set -euo pipefail
export ARM=k3
# MTP k=3 (3 draft tokens, target/draft-prefill q_len=4) graph + prefill coverage.
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
export QWEN4_FAST_MOE_MAX_M="${QWEN4_FAST_MOE_MAX_M:-2048}"
export QWEN4_MTP_DRAFT_W4A16_MAX_M="${QWEN4_MTP_DRAFT_W4A16_MAX_M:-2048}"
# Mandatory graph capture Ms: 4,64,256. 3,192 are harmless k2 leftovers;
# 320 matches legacy target list; 2048 covers eager full prefill chunks.
# Workspace per rank is ~0.1 GiB for these (target+draft share the module cache).
export QWEN4_FAST_MOE_PREWARM_M="${QWEN4_FAST_MOE_PREWARM_M:-3,4,5,64,192,256,320,2048}"
export QWEN4_MTP_DRAFT_W4A16_PREWARM_M="${QWEN4_MTP_DRAFT_W4A16_PREWARM_M:-3,4,64,192,256,320}"
if [ "${DRY_RUN:-0}" = "1" ]; then
  exec bash /workspace/qwen4_moe_plugin/track_cfg_k3/run_cfg_inner.sh
fi
exec bash /workspace/qwen4_moe_plugin/track_cfg_k3/run_cfg_outer.sh
