#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KDIR="${ROOT}/src/qwen4_musa/kernels"
OUTDIR="${QWEN4_MUSA_BUILD_DIR:-${ROOT}/build}"
ARCH="${MUSA_OFFLOAD_ARCH:-mp_22}"

MCC="${MCC:-$(command -v mcc || echo /usr/local/musa/bin/mcc)}"
if [ ! -x "${MCC}" ]; then
  echo "ERROR: mcc compiler not found (set MCC=/path/to/mcc)" >&2
  exit 1
fi

mkdir -p "${OUTDIR}"
FLAGS=(-x musa -O3 "--offload-arch=${ARCH}" -shared -fPIC)

build_lib() {
  local src="$1"
  local out="$2"
  shift 2
  echo "[build] ${out} <- ${src} $*"
  "${MCC}" "${FLAGS[@]}" "$@" "${KDIR}/${src}" -o "${OUTDIR}/${out}"
}

# Standard builds
build_lib "moe_w4a16_bm8.mu"      "libqwen4_fast_moe.so"
build_lib "moe_epilogue.mu"       "libqwen4_moe_epilogue.so"
build_lib "router_fusion.mu"      "libqwen4_router_fusion.so"
build_lib "shared_expert_small.mu" "libqwen4_shared_small.so"
build_lib "gdn_decode_bf16.cu"    "libfused_gdn_decode.so"
build_lib "hc_fused_small.mu"     "libhc_fused_small.so"
build_lib "hc_fused_large.mu"     "libhc_fused_large.so"
build_lib "hc_wmma_lane.mu"       "libhc_wmma_lane.so"
build_lib "qsa_epilogue_fp8.mu"   "libqsa_epilogue_fp8.so"
build_lib "qsa_score_wmma.mu"     "libqsa_score_wmma.so"
build_lib "qsa_sparse_wmma.mu"    "libqsa_sparse_wmma.so" -ffast-math
build_lib "qsa_cache_update.mu"   "libqsa_cache_update.so"
build_lib "draft_prenorm.mu"      "libdraft_prenorm.so"

# Barrier-class-aligned builds (eliminates ~19 us transition stalls on mp_22)
build_lib "moe_w4a16_bm8.mu"      "libqwen4_fast_moe_aligned.so"      -DMUSA_BARRIER_ALIGN=1
build_lib "router_fusion.mu"      "libqwen4_router_fusion_aligned.so" -DMUSA_BARRIER_ALIGN=1
build_lib "shared_expert_small.mu" "libqwen4_shared_small_aligned.so" -DMUSA_BARRIER_ALIGN=1
build_lib "hc_fused_large.mu"     "libhc_fused_large_aligned.so"      -DMUSA_BARRIER_ALIGN=1
build_lib "qsa_epilogue_fp8.mu"   "libqsa_epilogue_fp8_aligned.so"    -DMUSA_BARRIER_ALIGN=1
build_lib "qsa_sparse_wmma.mu"    "libqsa_sparse_wmma_aligned.so"     -DMUSA_BARRIER_ALIGN=1 -ffast-math

echo "[build] done: ${OUTDIR}"
ls -lh "${OUTDIR}"/*.so
