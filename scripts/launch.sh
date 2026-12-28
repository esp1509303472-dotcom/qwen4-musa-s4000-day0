#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/serve_env.sh"

gpus_all_zero() {
  local out
  out="$(mthreads-gmi 2>&1)" || { echo "ERROR: mthreads-gmi failed" >&2; return 1; }
  python3 - "${out}" <<'PY'
import re, sys
vals = {}
for line in sys.argv[1].splitlines():
    m = re.match(r"^\s*(\d+)\s+\S.*?\|\s*\d+%\s+(\d+)MiB", line)
    if m:
        vals[int(m.group(1))] = int(m.group(2))
bad = {i: vals.get(i) for i in range(4) if vals.get(i) != 0}
if sorted(vals.keys()) != [0, 1, 2, 3] or bad:
    print(f"ERROR: GPUs 0-3 not idle/0MiB: {vals}", file=sys.stderr)
    sys.exit(1)
print("[launch] GPUs 0-3 verified at 0 MiB")
PY
}

if [ "${DRY_RUN:-0}" = "1" ]; then
  exec bash "${HERE}/serve_inner.sh"
fi

if [ ! -e "${MODEL_PATH}" ]; then
  echo "ERROR: MODEL_PATH not found: ${MODEL_PATH}" >&2
  echo "       Run scripts/convert_w4a16.py first or set MODEL_PATH=/path/to/Qwen4-35B-A3B-W4A16" >&2
  exit 1
fi

if [ ! -d "${QWEN4_MUSA_BUILD_DIR}" ] || [ ! -f "${QWEN4_MUSA_BUILD_DIR}/libqwen4_fast_moe.so" ]; then
  echo "ERROR: compiled libraries missing in ${QWEN4_MUSA_BUILD_DIR}; run ./build.sh first" >&2
  exit 1
fi

if [ -n "${SERVER_LOG:-}" ]; then
  mkdir -p "$(dirname "${SERVER_LOG}")"
  exec >>"${SERVER_LOG}" 2>&1
fi

echo "[launch] arm=${ARM} model=${MODEL_PATH} port=${PORT} util=${GPU_MEM_UTIL} kv=${KV_DTYPE} max_len=${MAX_MODEL_LEN}"

if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
  gpus_all_zero
fi

if [ "${DISABLE_NUMA_PIN:-0}" = "1" ]; then
  exec bash "${HERE}/serve_inner.sh"
fi

exec python3 "${NUMA_PINNER}" -- bash "${HERE}/serve_inner.sh"
