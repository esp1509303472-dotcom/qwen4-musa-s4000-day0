#!/usr/bin/env bash
# FP8 QSA KV launch override snippet for 64-concurrent x 68K on 4x S4000 (TP4 W4A16).
# This is a SNIPPET (not executed by FP8 QSA KV). Main thread applies it in the service launcher.
#
# CRITICAL CAPACITY RESULTS (exact vllm accounting, validated against step14 log):
#   fp8 main KV (--kv-cache-dtype fp8_e4m3) + BF16 side caches, util 0.90,
#     max-model-len 69632, block_size aligned 288->576:
#       WITHOUT QWEN4_PLE_PINNED: 7752 blocks, 56.25x @ 69632 = 3,916,547 tokens
#         -> BELOW 64*(65536+1536)=4,292,608 and 64*69632=4,456,448 (NOT enough)
#       WITH QWEN4_PLE_PINNED=1 (removes 9.537 GiB/card PLE UVA device snapshot):
#         10,567 blocks, 76.57x @ 69632 = 5,331,893 tokens -> comfortably >= 64x
#   util0.92 alone without pin: 58.28x / 4,058,334 tokens (still short)
#   side-cache fp8 alone without pin: 59.55x / 4,146,636 tokens (still short;
#     and MUSA indexer fp8 Triton path currently fails compilation - keep side BF16)
#
# Isolation note: FP8 QSA KV did not edit shared plugin files. Main thread must add
# this env-gated hook in qwen4_moe_plugin_impl/__init__.py register() BEFORE the
# QSA short-KV install block (so QSA short-KV wrapper wraps our hook and BF16 fast path is
# preserved; QSA short-KV's fp8 guard falls back into our 8-bit path):
#
#   if os.environ.get("QWEN4_QSA_KV8BIT", "0").strip().lower() in ("1","true","yes","on"):
#       try:
#           import sys as _sys
#           _kdir = "/workspace/qwen4_moe_plugin/track_k_8bit_kv"
#           if _kdir not in _sys.path:
#               _sys.path.insert(0, _kdir)
#           import patch_qsa_kv8bit as _trackk_kv8
#           _trackk_kv8.install()
#       except Exception:
#           logger.exception("qwen4_moe_plugin: failed to install FP8 QSA KV 8-bit QSA KV hook")
#
# Environment overrides (add to current step14 launcher env):
export QWEN4_PLE_PINNED=1                 # REQUIRED for >=64x68K at util0.90 (10.24GB/card saved)
export QWEN4_QSA_KV8BIT=1                 # env-gated bitwise uint8 e4m3 QSA hook (MUSA-safe)
export QWEN4_QSA_KV8BIT_STORE=triton      # triton (validated) or native (C++ reshape_and_cache_flash fp8, byte-exact)
export QWEN4_QSA_SHARED_KV=0              # QSA short-KV fast path rejects fp8; avoids stale 544/288 warmup
unset QWEN4_TRACKF_QSA_EPILOGUE          # HC/QSA QSA epilogue writes BF16 KV; incompatible with fp8
# keep QWEN4_QSA_SHORT_FAST=1 (QSA short-KV patch installs its wrapper; fp8 guard falls back to our hook),
# QWEN4_QSA_IDX_SHORT_MIN=0 (installed inside QSA short-KV SHARED_KV block only; side caches stay BF16),
# QWEN4_FAST_GDN=1, QWEN4_S4000_W4A16=1, QWEN4_TRACKF_HC_FUSED=1, MTP flags, etc. unchanged.
#
# vllm serve flag changes relative to step14 (all other flags unchanged):
#   --max-model-len 40960            -> --max-model-len 69632
#   --gpu-memory-utilization 0.78    -> --gpu-memory-utilization 0.90
#   add: --kv-cache-dtype fp8_e4m3
#   keep: --block-size 32 (auto-aligned to 576 for fp8 main + BF16 GDN state)
#   keep: --max-num-seqs 64 --max-num-batched-tokens 4096 --tensor-parallel-size 4 --dtype bfloat16
#   keep: --hf-overrides '{"text_config":{"mamba_ssm_dtype":"bfloat16"}}' (GDN BF16 state=282,624B)
#   keep: --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
#
# Block/page compatibility at fp8 block_size=576:
#   * QSA backend supports block sizes MultipleOf(16): 576 OK.
#   * QSACompressedKeyCache asserts block_size % compress_ratio == 0: 576 % 4 == 0 (144 states).
#   * QSAKeyStateCache CircularBufferSpec capacity=8 asserts block_size % 8 == 0: 576 % 8 == 0.
#   * mamba_block_size = 576 (align mode), multiple of 8; mamba page padded to 294,912 B (same as BF16).
#   * main page = 576 * 512 B = 294,912 B (identical to BF16 288*1024); compressed page 36,864 B;
#     bytes/block=11*(294,912+36,864)=3,649,536 B (vs BF16 3,446,784 B, +5.9%).
#   * QSA short-KV guard: patch_qsa_shared_kv.py line ~124 rejects kv_cache_dtype not in
#     ("auto","bfloat16") -> fp8 always falls back to original/our hook (no wrong results). Its
#     warmup fallback only knows page_sizes=(544,288); if QWEN4_QSA_SHARED_KV=1 is left on it
#     wastes compile on 544/288, so set SHARED_KV=0. qsa_shared_kv kernel itself accepts any
#     multiple of16, so 576 is valid if QSA short-KV is later extended to fp8 (add 576 to warm list).
#   * Triton sparse QSA: BF16 page576 warmup works. J2 qsa_sparse_kv.py / qsa_packed_kv.py fp8 branches
#     (keys.to(query.dtype) / values.to(tl.float16) on float8 tensors) FAIL on MUSA with the same
#     ld.lld non-PIC __mt_tt_f32_to_e4m3 relocation error (log_test_j2_compat.txt). J2 page
#     validation accepts any multiple of16 (576 OK), but its fp8 branch must be switched to
#     uint8 + bitwise e4m3 decode (qsa_kv8bit.e4m3_to_bf16 or qsa8_sparse_attention_j2_compat).
#   * dynamic QSA indexer / --attention-config.indexer_kv_dtype fp8: on MUSA the indexer fp8 path also uses
#     torch.float8_e4m3fn Triton loads; do NOT enable until J1 uses bitwise uint8 decode.
#     Keeping side caches BF16 is the validated configuration.
