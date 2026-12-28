#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/cfg_env.sh"

STOP_OLD_SERVICE="${STOP_OLD_SERVICE:-1}"
STOP_TIMEOUT_S="${STOP_TIMEOUT_S:-180}"
FORCE_KILL_OLD="${FORCE_KILL_OLD:-0}"

port_listening() {
  ss -ltnH "( sport = :${PORT} )" 2>/dev/null | grep -q .
}

port_listener_pids() {
  ss -ltnpH "( sport = :${PORT} )" 2>/dev/null \
    | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u
}

cmdline_of() {
  local pid="$1"
  tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true
}

gpus_all_zero() {
  local out
  out="$(mthreads-gmi 2>&1)" || { echo "ERROR: mthreads-gmi failed" >&2; return 1; }
  python3 - "${out}" <<'PY'
import re, sys
raw = sys.argv[1]
vals = {}
for line in raw.splitlines():
    m = re.match(r"^\s*(\d+)\s+\S.*?\|\s*\d+%\s+(\d+)MiB", line)
    if m:
        vals[int(m.group(1))] = int(m.group(2))
bad = {i: vals.get(i) for i in range(4) if vals.get(i) != 0}
if sorted(vals.keys()) != [0, 1, 2, 3] or bad:
    print(f"ERROR: GPUs not idle/0MiB: {vals}", file=sys.stderr)
    sys.exit(1)
print("GPUs 0-3 verified 0MiB via mthreads-gmi")
PY
}

stop_old_service() {
  local pids=() pid cmd
  mapfile -t pids < <(port_listener_pids || true)
  if [ "${#pids[@]}" -eq 0 ]; then
    echo "[cfg_outer] no listener on port ${PORT}; skipping stop"
    return 0
  fi
  echo "[cfg_outer] port ${PORT} listener pid(s): ${pids[*]}"
  for pid in "${pids[@]}"; do
    cmd="$(cmdline_of "${pid}")"
    echo "[cfg_outer] pid=${pid} cmd=${cmd}"
    if [[ "${cmd}" != *"vllm"* || "${cmd}" != *"serve"* ]]; then
      echo "ERROR: port ${PORT} owned by non-vllm process pid=${pid}; refusing to kill" >&2
      exit 3
    fi
  done
  if [ "${STOP_OLD_SERVICE}" != "1" ]; then
    echo "ERROR: port ${PORT} busy and STOP_OLD_SERVICE!=1; stop it externally first" >&2
    exit 3
  fi
  for pid in "${pids[@]}"; do
    echo "[cfg_outer] sending SIGTERM to old vllm serve pid=${pid}"
    kill -TERM "${pid}" 2>/dev/null || true
  done
  local deadline=$((SECONDS + STOP_TIMEOUT_S))
  while [ "${SECONDS}" -lt "${deadline}" ]; do
    if ! port_listening && gpus_all_zero >/dev/null 2>&1; then
      echo "[cfg_outer] old service stopped and all 4 GPUs at 0MiB"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: old service did not stop cleanly within ${STOP_TIMEOUT_S}s" >&2
  if [ "${FORCE_KILL_OLD}" = "1" ]; then
    for pid in "${pids[@]}"; do
      if kill -0 "${pid}" 2>/dev/null; then
        cmd="$(cmdline_of "${pid}")"
        if [[ "${cmd}" == *"vllm"* && "${cmd}" == *"serve"* ]]; then
          echo "[cfg_outer] SIGKILL verified old vllm serve pid=${pid}"
          kill -KILL "${pid}" 2>/dev/null || true
        fi
      fi
    done
  fi
  exit 4
}

if [ -n "${SERVER_LOG:-}" ]; then
  mkdir -p "$(dirname "${SERVER_LOG}")"
  exec >>"${SERVER_LOG}" 2>&1
fi

echo "[cfg_outer] arm=${ARM} port=${PORT} spec_tokens=${NUM_SPEC_TOKENS} capture_sizes=[${CAPTURE_SIZES}] max_capture=${MAX_CAPTURE_SIZE}"
echo "[cfg_outer] util=${GPU_MEM_UTIL} kv_dtype=${KV_DTYPE} max_model_len=${MAX_MODEL_LEN} sparse_logits_mb=${VLLM_SPARSE_INDEXER_MAX_LOGITS_MB}"
echo "[cfg_outer] draft_prewarm_M=${QWEN4_MTP_DRAFT_W4A16_PREWARM_M} fast_moe_prewarm_M=${QWEN4_FAST_MOE_PREWARM_M}"
echo "[cfg_outer] date=$(date -Is) host=$(hostname)"

for path in "${NUMA_PINNER}" "${MODEL_PATH}" "${CHAT_TEMPLATE}" "${HERE}/run_cfg_inner.sh"; do
  if [ ! -e "${path}" ]; then
    echo "ERROR: required path missing: ${path}" >&2
    exit 1
  fi
done

stop_old_service

# Refuse to touch the GPUs if any other vllm serve process (other port) is alive.
if pgrep -af "vllm serve" >/dev/null 2>&1; then
  echo "ERROR: another vllm serve process is still running:" >&2
  pgrep -af "vllm serve" >&2 || true
  echo "ERROR: refusing to launch; not killing processes outside port ${PORT}" >&2
  exit 5
fi

# Verify all four GPUs at 0MiB via mthreads-gmi before launch.
if ! gpus_all_zero; then
  echo "ERROR: GPUs are not all at 0MiB; refusing to launch (another process may be using the GPUs)" >&2
  exit 6
fi

exec python3 "${NUMA_PINNER}" -- bash "${HERE}/run_cfg_inner.sh"
